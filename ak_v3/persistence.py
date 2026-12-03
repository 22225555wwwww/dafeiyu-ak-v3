"""Crash-safe atomic persistence primitives for host/container power and disk resilience.

Every write uses tempfile + flush + fsync + chmod(0o644) + atomic os.replace +
parent directory fsync, with automatic .bak fallback and corrupt-file quarantine.
"""

from __future__ import annotations

import copy
import errno
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any

_FILE_MODE = 0o644


def _fsync_dir(directory: Path) -> None:
    """Fsync a directory so rename/unlink metadata survives sudden power loss."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        dir_fd = os.open(str(directory), flags)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError as exc:
        # Some virtual filesystems do not support fsync on directory descriptors.
        if exc.errno not in (errno.EINVAL, errno.EBADF, errno.EROFS):
            raise
    finally:
        os.close(dir_fd)


def _is_orphan_temp(path: Path) -> bool:
    name = path.name
    return name.endswith(".tmp") or name.startswith("tmp") or name.startswith(".tmp")


def sweep_orphan_temps(directory: Path, *, recursive: bool = True) -> int:
    """Delete stale ``*.tmp`` and ``tmp*`` orphan files safely on startup.

    Returns the number of removed orphan files.
    """
    root = Path(directory)
    if not root.exists() or not root.is_dir():
        return 0

    removed = 0
    touched_dirs: set[Path] = set()
    entries = root.rglob("*") if recursive else root.iterdir()
    for candidate in list(entries):
        try:
            if candidate.is_symlink() or not candidate.is_file():
                continue
            if not _is_orphan_temp(candidate):
                continue
            candidate.unlink(missing_ok=True)
            removed += 1
            touched_dirs.add(candidate.parent)
        except OSError:
            continue

    for parent in touched_dirs:
        _fsync_dir(parent)
    return removed


def _write_temp_and_replace(path: Path, data: bytes) -> None:
    """Write ``data`` to a sibling temp file, fsync, chmod 0o644, and replace ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, _FILE_MODE)
        os.replace(tmp_path, path)
        tmp_path = None
        _fsync_dir(path.parent)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _backup_path_for(path: Path) -> Path:
    return path.with_name(f"{path.name}.bak")


def _quarantine_corrupt(path: Path) -> Path | None:
    """Move a corrupt file aside to ``<name>.corrupt.<ts>`` for post-mortem forensics."""
    ts = int(time.time() * 1000)
    candidate = path.with_name(f"{path.name}.corrupt.{ts}")
    suffix = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.name}.corrupt.{ts}.{suffix}")
        suffix += 1
    try:
        os.replace(path, candidate)
        _fsync_dir(path.parent)
        return candidate
    except OSError:
        return None


def _try_parse_json(path: Path) -> tuple[bool, Any]:
    try:
        raw = path.read_bytes()
    except OSError:
        return False, None
    if not raw.strip():
        return False, None
    try:
        text = raw.decode("utf-8")
        return True, json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False, None


def atomic_write_bytes(path: Path, data: bytes, *, save_backup: bool = True) -> None:
    """Crash-safe atomic write with optional ``.bak`` snapshot of the previous valid file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if save_backup and target.is_file():
        try:
            previous = target.read_bytes()
        except OSError:
            previous = b""
        if previous:
            _write_temp_and_replace(_backup_path_for(target), previous)

    _write_temp_and_replace(target, data)


def atomic_write_json(path: Path, obj: Any, *, indent: int | None = 2) -> None:
    """Crash-safe JSON persistence preserving the last known-good ``.bak`` file."""
    target = Path(path)
    encoded = (json.dumps(obj, ensure_ascii=False, indent=indent) + "\n").encode("utf-8")

    save_backup = True
    if target.is_file():
        valid_prev, _ = _try_parse_json(target)
        if not valid_prev:
            # Never persist a corrupted primary file into .bak.
            save_backup = False

    atomic_write_bytes(target, encoded, save_backup=save_backup)


def read_json_safe(path: Path, default: Any = None) -> Any:
    """Read JSON with automatic corrupt-file quarantine and ``.bak`` recovery."""
    target = Path(path)
    if target.is_file():
        ok, parsed = _try_parse_json(target)
        if ok:
            return parsed
        _quarantine_corrupt(target)

    backup = _backup_path_for(target)
    if backup.is_file():
        ok, parsed = _try_parse_json(backup)
        if ok:
            return parsed

    return copy.deepcopy(default)


def append_jsonl_safe(path: Path, obj: dict[str, Any]) -> None:
    """Append a single JSON object line with ``fsync`` durability."""
    if not isinstance(obj, dict):
        raise TypeError("append_jsonl_safe expects a dict object")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    existed = target.exists()
    line = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    with target.open("ab") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())
    if not existed:
        os.chmod(target, _FILE_MODE)
        _fsync_dir(target.parent)


def read_jsonl_safe(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Read JSONL records while gracefully skipping corrupted or truncated lines."""
    target = Path(path)
    if not target.is_file():
        return []
    if limit is not None and limit <= 0:
        return []

    records: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                records.append(parsed)

    if limit is not None:
        return records[-limit:]
    return records

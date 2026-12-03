#!/usr/bin/env python3
"""Sync passive dataset from remote host, build gridded annotation queue, or export training bundle."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ak_v3.dataset.pipeline import (
    append_annotation_entries,
    build_annotation_queue,
    export_training_bundle,
    normalize_subagent_annotation,
)


def _ensure_readable_tree(root: Path) -> None:
    if not root.exists():
        return
    root.chmod(0o755)
    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        try:
            dp.chmod(0o755)
        except OSError:
            pass
        for d in dirnames:
            try:
                (dp / d).chmod(0o755)
            except OSError:
                pass
        for f in filenames:
            try:
                (dp / f).chmod(0o644)
            except OSError:
                pass


def sync_from_remote(
    dataset_root: Path,
    *,
    host: str,
    user: str,
    remote_dir: str,
    ssh_key: str,
) -> None:
    dataset_root.mkdir(parents=True, exist_ok=True)
    _ensure_readable_tree(dataset_root)
    ssh_cmd = f"ssh -i {ssh_key} -o ConnectTimeout=8 -o StrictHostKeyChecking=no"
    cmd = [
        "rsync",
        "-rtz",
        "--no-perms",
        "--chmod=Du=rwx,Dg=rx,Do=rx,Fu=rw,Fg=r,Fo=r",
        "--stats",
        "-e",
        ssh_cmd,
        f"{user}@{host}:{remote_dir.rstrip('/')}/",
        f"{dataset_root}/",
    ]
    subprocess.run(cmd, check=True)
    _ensure_readable_tree(dataset_root)


def main() -> int:
    parser = argparse.ArgumentParser(description="Dafeiyu M1 Dataset Sync, Queue Builder & Exporter")
    parser.add_argument("--dataset-root", type=Path, default=REPO_ROOT / "datasets")
    parser.add_argument("--sync", action="store_true", help="Rsync raw frames from remote dataset directory")
    parser.add_argument("--prepare-queue", action="store_true", help="Generate 0..1000 gridded frames + work/queue.jsonl")
    parser.add_argument("--relabel-discarded", action="store_true", help="Include previously discarded items in queue")
    parser.add_argument("--force-regrid", action="store_true", help="Regenerate clean gridded previews even if cached")
    parser.add_argument("--dedup-threshold", type=float, default=0.0, help="Cross-frame MAD visual dedup threshold (0=off)")
    parser.add_argument("--queue-file", type=Path, default=None, help="Override queue.jsonl path for prepare/apply")
    parser.add_argument("--apply-raw", type=Path, default=None, help="Normalize & append raw subagent annotation JSON")
    parser.add_argument("--annotator", default="gemini_flash")
    parser.add_argument("--export", action="store_true", help="Export cls/det/grounding bundle and dafeiyu_v1_dataset.zip")
    parser.add_argument("--export-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--only-approved", action="store_true")
    parser.add_argument("--host", default=os.environ.get("REMOTE_HOST", "127.0.0.1"))
    parser.add_argument("--user", default=os.environ.get("REMOTE_USER", os.environ.get("USER", "user")))
    parser.add_argument("--remote-dir", default=os.environ.get("DATASET_REMOTE_DIR", "/data/dafeiyu_dataset"))
    parser.add_argument("--ssh-key", default=os.environ.get("SSH_KEY_PATH", str(Path.home() / ".ssh" / "id_ed25519")))
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    if not (args.sync or args.prepare_queue or args.apply_raw or args.export):
        parser.print_help()
        return 1

    if args.sync:
        sync_from_remote(
            root,
            host=args.host,
            user=args.user,
            remote_dir=args.remote_dir,
            ssh_key=args.ssh_key,
        )
        print(f"[sync] synced dataset into {root}")

    queue_file = (args.queue_file or (root / "work" / "queue.jsonl")).resolve()

    if args.prepare_queue:
        queue = build_annotation_queue(
            root,
            limit=args.limit,
            write_queue_file=True,
            relabel_discarded=args.relabel_discarded,
            force_regrid=args.force_regrid,
            dedup_threshold=args.dedup_threshold,
            queue_path=queue_file,
        )
        print(f"[queue] prepared {len(queue)} unlabeled items at {queue_file}")

    if args.apply_raw:
        raw_doc = json.loads(args.apply_raw.read_text(encoding="utf-8"))
        raw_items = raw_doc.get("items", []) if isinstance(raw_doc, dict) else list(raw_doc)
        queue_by_id = {}
        if queue_file.is_file():
            for line in queue_file.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip():
                    row = json.loads(line)
                    queue_by_id[row["id"]] = row
        entries = []
        scene_counts = {}
        needs_review = 0
        for raw_item in raw_items:
            if not isinstance(raw_item, dict):
                continue
            item_id = str(raw_item.get("id") or "").strip()
            q_item = queue_by_id.get(item_id)
            if q_item is None:
                continue
            norm = normalize_subagent_annotation(raw_item, q_item, snap_to_mark=False, annotator=args.annotator)
            entries.append(norm)
            scene_counts[norm["scene"]] = scene_counts.get(norm["scene"], 0) + 1
            if norm["needs_review"]:
                needs_review += 1
        saved = append_annotation_entries(root, entries)
        print(
            json.dumps(
                {
                    "labeled": saved,
                    "needs_review": needs_review,
                    "scenes": scene_counts,
                    "labels_path": str(root / "annotations" / "labels.jsonl"),
                },
                ensure_ascii=False,
            )
        )

    if args.export:
        out_dir = (args.export_dir or (root / "export")).resolve()
        summary = export_training_bundle(
            root,
            out_dir,
            val_ratio=args.val_ratio,
            only_approved=args.only_approved,
        )
        print("[export]", json.dumps(summary, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

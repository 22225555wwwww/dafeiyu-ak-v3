"""SSD-friendly buffered passive dataset recorder for Dafeiyu v4 training."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import threading
from typing import Any
import uuid

import cv2
import numpy as np

from ak_v3.contracts import SCREEN_HEIGHT, SCREEN_WIDTH
from ak_v3.persistence import atomic_write_json
from ak_v3.timeutil import now_iso, now_local

from .ontology import ONTOLOGY_VERSION, ontology_metadata

logger = logging.getLogger("ak_v3.dataset.recorder")

_THUMB_SIZE = (64, 36)  # 16:9 grayscale thumbnail for visual dedup
_DARK_MEAN_THRESHOLD = 8.0
_DARK_STD_THRESHOLD = 6.0


@dataclass
class _QueuedRecord:
    date_str: str
    files: list[tuple[str, bytes]]
    manifest_entry: dict[str, Any]
    is_transition: bool


def _normalize_bgr_frame(frame: Any) -> np.ndarray | None:
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    if frame.ndim == 2:
        bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.ndim == 3 and frame.shape[2] >= 3:
        bgr = np.ascontiguousarray(frame[:, :, :3])
    else:
        return None
    if bgr.shape[:2] != (SCREEN_HEIGHT, SCREEN_WIDTH):
        bgr = cv2.resize(bgr, (SCREEN_WIDTH, SCREEN_HEIGHT), interpolation=cv2.INTER_AREA)
    return bgr


def _grayscale_thumb(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, _THUMB_SIZE, interpolation=cv2.INTER_AREA)


def _is_nearly_dark(thumb: np.ndarray) -> bool:
    return float(thumb.mean()) < _DARK_MEAN_THRESHOLD and float(thumb.std()) < _DARK_STD_THRESHOLD


def _encode_jpeg(bgr: np.ndarray, quality: int) -> bytes | None:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok or buf is None:
        return None
    return buf.tobytes()


class PassiveDatasetRecorder:
    """Buffers deduplicated observations and action transitions in RAM before batch-writing to disk."""

    def __init__(
        self,
        base_dir: Path | str,
        *,
        enabled: bool = True,
        flush_batch_size: int = 20,
        flush_interval_s: float = 30.0,
        max_pending: int = 80,
        dedup_threshold: float = 3.5,
        jpeg_quality: int = 88,
        max_total_mb: int = 4096,
    ) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.enabled = bool(enabled)
        self.flush_batch_size = max(1, int(flush_batch_size))
        self.flush_interval_s = max(0.5, float(flush_interval_s))
        self.max_pending = max(1, int(max_pending))
        self.dedup_threshold = max(0.0, float(dedup_threshold))
        self.jpeg_quality = max(40, min(100, int(jpeg_quality)))
        self.max_total_bytes = max(1, int(max_total_mb)) * 1024 * 1024

        self._queue_lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._pending: deque[_QueuedRecord] = deque()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()

        self._last_thumb: np.ndarray | None = None
        self._last_thumb_rich: bool = False
        self._frames_saved = 0
        self._transitions_saved = 0
        self._dedup_skipped = 0
        self._bytes_written = 0
        self._quota_reached = False
        self._meta_written = False
        self._closed = False
        self._worker: threading.Thread | None = None
        self._sampler: threading.Thread | None = None

        if self.enabled:
            try:
                self._scan_existing_bytes()
                self._ensure_meta()
            except Exception as exc:
                logger.warning("Dataset recorder initialization warning: %s", exc)
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="dafeiyu-dataset-flusher",
                daemon=True,
            )
            self._worker.start()

    def _scan_existing_bytes(self) -> None:
        raw_root = self.base_dir / "raw"
        if not raw_root.is_dir():
            return
        total = 0
        for path in raw_root.rglob("*"):
            try:
                if path.is_file() and not path.is_symlink():
                    total += path.stat().st_size
            except OSError:
                continue
        self._bytes_written = total
        if self._bytes_written >= self.max_total_bytes:
            self._quota_reached = True

    def _ensure_meta(self) -> None:
        if self._meta_written:
            return
        meta_path = self.base_dir / "dataset_meta.json"
        if meta_path.is_file():
            self._meta_written = True
            return
        self.base_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            **ontology_metadata(),
            "created_at": now_iso(timespec="seconds"),
            "max_total_mb": self.max_total_bytes // (1024 * 1024),
        }
        atomic_write_json(meta_path, payload)
        self._meta_written = True

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=self.flush_interval_s)
            self._wake_event.clear()
            if self._stop_event.is_set():
                break
            try:
                self.flush()
            except Exception as exc:
                logger.warning("Background dataset flush failed: %s", exc)

    def start_background_sampler(
        self,
        capture_fn: Callable[[], np.ndarray | None],
        *,
        interval_s: float = 3.0,
        source_fn: Callable[[], str] | None = None,
    ) -> None:
        """Start a low-overhead daemon thread polling frames during MAA/autonomous runs."""
        if not self.enabled or self._closed or self._quota_reached:
            return
        with self._queue_lock:
            if self._sampler is not None and self._sampler.is_alive():
                return

        poll_interval = max(0.05, float(interval_s))

        def _sampler_loop() -> None:
            while not self._stop_event.is_set() and not self._quota_reached:
                try:
                    frame = capture_fn()
                    if frame is not None:
                        src = "bg_sampler"
                        if source_fn is not None:
                            try:
                                src = str(source_fn() or "bg_sampler")
                            except Exception:
                                src = "bg_sampler"
                        self.record_observation(frame, source=src)
                except Exception as exc:
                    logger.debug("Background sampler tick error: %s", exc)
                if self._stop_event.wait(timeout=poll_interval):
                    break

        sampler = threading.Thread(
            target=_sampler_loop,
            name="dafeiyu-dataset-sampler",
            daemon=True,
        )
        with self._queue_lock:
            if self._closed or not self.enabled or self._quota_reached:
                return
            self._sampler = sampler
        sampler.start()

    def _enqueue(self, item: _QueuedRecord) -> None:
        should_wake = False
        with self._queue_lock:
            if self._closed or not self.enabled or self._quota_reached:
                return
            while len(self._pending) >= self.max_pending:
                self._pending.popleft()
            self._pending.append(item)
            should_wake = len(self._pending) >= self.flush_batch_size
        if should_wake:
            self._wake_event.set()

    @staticmethod
    def _new_id(prefix: str) -> str:
        stamp = now_local().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        return f"{prefix}_{stamp}_{uuid.uuid4().hex[:6]}"

    def record_observation(
        self,
        frame_bgr: np.ndarray | None,
        *,
        source: str = "ui_observe",
        scene_hint: str = "",
        ocr_lines: list[str] | None = None,
        marks_summary: list[dict[str, Any]] | None = None,
        stage_code: str = "",
        extra: dict[str, Any] | None = None,
        allow_dark: bool = False,
    ) -> str | None:
        """Buffer a visually deduplicated single-frame observation for dataset building."""
        if not self.enabled or self._closed or self._quota_reached:
            return None
        try:
            bgr = _normalize_bgr_frame(frame_bgr)
            if bgr is None:
                return None
            thumb = _grayscale_thumb(bgr)
            if not allow_dark and _is_nearly_dark(thumb):
                with self._queue_lock:
                    self._dedup_skipped += 1
                return None

            has_rich_meta = bool(ocr_lines or marks_summary or scene_hint)
            with self._queue_lock:
                if self._quota_reached or self._closed:
                    return None
                if self._last_thumb is not None:
                    diff = float(np.mean(np.abs(thumb.astype(np.float32) - self._last_thumb.astype(np.float32))))
                    # Allow rich-metadata observations to supersede a visually identical empty bg snapshot.
                    if diff < self.dedup_threshold and not (has_rich_meta and not self._last_thumb_rich):
                        self._dedup_skipped += 1
                        return None
                self._last_thumb = thumb
                self._last_thumb_rich = has_rich_meta

            jpeg = _encode_jpeg(bgr, self.jpeg_quality)
            if not jpeg:
                return None

            frame_id = self._new_id("obs")
            date_str = now_local().strftime("%Y-%m-%d")
            rel_img = f"frames/{frame_id}.jpg"
            entry: dict[str, Any] = {
                "record_type": "observation",
                "id": frame_id,
                "timestamp": now_iso(timespec="milliseconds"),
                "ontology_version": ONTOLOGY_VERSION,
                "source": str(source or "ui_observe"),
                "image_path": f"raw/{date_str}/{rel_img}",
                "scene_hint": str(scene_hint or ""),
                "stage_code": str(stage_code or "").strip().upper(),
                "ocr_lines": [str(line) for line in (ocr_lines or ())[:24]],
                "marks_summary": list(marks_summary or ())[:30],
                "extra": dict(extra or {}),
            }
            self._enqueue(
                _QueuedRecord(
                    date_str=date_str,
                    files=[(rel_img, jpeg)],
                    manifest_entry=entry,
                    is_transition=False,
                )
            )
            return frame_id
        except Exception as exc:
            logger.warning("Failed to record observation: %s", exc)
            return None

    def record_transition(
        self,
        before_bgr: np.ndarray | None,
        after_bgr: np.ndarray | None,
        *,
        tool: str,
        actions: list[dict[str, Any]] | tuple[dict[str, Any], ...],
        ok: bool,
        changed: bool | None = None,
        global_delta: float = 0.0,
        ocr_before: list[str] | None = None,
        ocr_after: list[str] | None = None,
        stage_code: str = "",
        intent: str = "",
        extra: dict[str, Any] | None = None,
    ) -> str | None:
        """Buffer an action trajectory triplet (before frame, after frame, action outcome)."""
        if not self.enabled or self._closed or self._quota_reached:
            return None
        try:
            before_norm = _normalize_bgr_frame(before_bgr)
            after_norm = _normalize_bgr_frame(after_bgr)
            if before_norm is None or after_norm is None:
                return None

            before_jpg = _encode_jpeg(before_norm, self.jpeg_quality)
            after_jpg = _encode_jpeg(after_norm, self.jpeg_quality)
            if not before_jpg or not after_jpg:
                return None

            # Keep observation dedup state fresh with the post-action frame.
            after_thumb = _grayscale_thumb(after_norm)
            with self._queue_lock:
                self._last_thumb = after_thumb
                self._last_thumb_rich = bool(ocr_after or extra)

            rec_id = self._new_id("act")
            date_str = now_local().strftime("%Y-%m-%d")
            before_rel = f"frames/{rec_id}_before.jpg"
            after_rel = f"frames/{rec_id}_after.jpg"
            entry: dict[str, Any] = {
                "record_type": "transition",
                "id": rec_id,
                "timestamp": now_iso(timespec="milliseconds"),
                "ontology_version": ONTOLOGY_VERSION,
                "tool": str(tool or "ui_act"),
                "intent": str(intent or ""),
                "stage_code": str(stage_code or "").strip().upper(),
                "actions": list(actions or ()),
                "ok": bool(ok),
                "changed": changed,
                "global_delta": round(float(global_delta), 3),
                "before_image_path": f"raw/{date_str}/{before_rel}",
                "after_image_path": f"raw/{date_str}/{after_rel}",
                "ocr_before": [str(line) for line in (ocr_before or ())[:20]],
                "ocr_after": [str(line) for line in (ocr_after or ())[:20]],
                "extra": dict(extra or {}),
            }
            self._enqueue(
                _QueuedRecord(
                    date_str=date_str,
                    files=[(before_rel, before_jpg), (after_rel, after_jpg)],
                    manifest_entry=entry,
                    is_transition=True,
                )
            )
            return rec_id
        except Exception as exc:
            logger.warning("Failed to record transition: %s", exc)
            return None

    def flush(self) -> int:
        """Write all buffered observations and transitions to disk in batched writes."""
        if not self.enabled:
            return 0
        with self._flush_lock:
            with self._queue_lock:
                if not self._pending:
                    return 0
                batch = list(self._pending)
                self._pending.clear()

            try:
                self._ensure_meta()
            except Exception as exc:
                logger.warning("Failed to write dataset_meta.json: %s", exc)
                return 0

            written_records = 0
            manifest_lines_by_day: dict[str, list[str]] = {}
            frames_delta = 0
            transitions_delta = 0
            bytes_delta = 0
            quota_hit = False

            try:
                for rec in batch:
                    if self._quota_reached or quota_hit:
                        break
                    try:
                        line = (
                            json.dumps(
                                rec.manifest_entry,
                                ensure_ascii=False,
                                separators=(",", ":"),
                                default=str,
                            )
                            + "\n"
                        )
                    except (TypeError, ValueError) as exc:
                        logger.warning("Dataset manifest serialization failed: %s", exc)
                        continue

                    projected = sum(len(data) for _, data in rec.files) + len(line.encode("utf-8"))
                    if self._bytes_written + bytes_delta + projected > self.max_total_bytes:
                        quota_hit = True
                        break

                    day_dir = self.base_dir / "raw" / rec.date_str
                    frames_dir = day_dir / "frames"
                    try:
                        frames_dir.mkdir(parents=True, exist_ok=True)
                        for rel_path, payload in rec.files:
                            target = day_dir / rel_path
                            target.write_bytes(payload)
                            bytes_delta += len(payload)
                            frames_delta += 1
                        manifest_lines_by_day.setdefault(rec.date_str, []).append(line)
                        written_records += 1
                        if rec.is_transition:
                            transitions_delta += 1
                    except OSError as exc:
                        logger.warning("Dataset frame write failed: %s", exc)

                for date_str, lines in manifest_lines_by_day.items():
                    manifest_path = self.base_dir / "raw" / date_str / "manifest.jsonl"
                    blob = "".join(lines).encode("utf-8")
                    try:
                        manifest_path.parent.mkdir(parents=True, exist_ok=True)
                        with manifest_path.open("ab") as handle:
                            handle.write(blob)
                        bytes_delta += len(blob)
                    except OSError as exc:
                        logger.warning("Dataset manifest append failed: %s", exc)
            finally:
                with self._queue_lock:
                    self._frames_saved += frames_delta
                    self._transitions_saved += transitions_delta
                    self._bytes_written += bytes_delta
                    if quota_hit or self._bytes_written >= self.max_total_bytes:
                        self._quota_reached = True

            return written_records

    def stats(self) -> dict[str, Any]:
        """Return live statistics about buffered and persisted passive dataset records."""
        with self._queue_lock:
            return {
                "enabled": self.enabled,
                "base_dir": str(self.base_dir),
                "queued": len(self._pending),
                "frames_saved": self._frames_saved,
                "transitions_saved": self._transitions_saved,
                "dedup_skipped": self._dedup_skipped,
                "bytes_written": self._bytes_written,
                "quota_reached": self._quota_reached,
                "max_total_mb": self.max_total_bytes // (1024 * 1024),
                "ontology_version": ONTOLOGY_VERSION,
            }

    def close(self) -> None:
        """Stop background sampler/flusher and flush remaining buffered records."""
        with self._queue_lock:
            if self._closed:
                return
            self._closed = True
            sampler = self._sampler
        self._stop_event.set()
        self._wake_event.set()
        if sampler is not None and sampler.is_alive():
            sampler.join(timeout=2.0)
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=3.0)
        # Re-drain anything left in pending queue directly.
        if self.enabled:
            try:
                self.flush()
            except Exception as exc:
                logger.warning("Final dataset flush failed: %s", exc)

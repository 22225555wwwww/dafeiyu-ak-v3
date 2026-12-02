"""M1 dataset preprocessing, subagent normalization, and YOLO/Grounding export pipeline."""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import math
from pathlib import Path
import random
import re
import shutil
from typing import Any
import uuid
import zipfile

import cv2
import numpy as np

from ak_v3.contracts import SCREEN_HEIGHT, SCREEN_WIDTH
from ak_v3.persistence import atomic_write_json
from ak_v3.timeutil import now_iso

from .ontology import DETECTION_CLASSES, ONTOLOGY_VERSION, SCENE_CLASSES, ontology_metadata

logger = logging.getLogger("ak_v3.dataset.pipeline")

_SCENE_SET = frozenset(SCENE_CLASSES)
_DET_TO_ID = {name: idx for idx, name in enumerate(DETECTION_CLASSES)}
_GRID_STEP = 100
_MAX_BOX_AREA_RATIO = 0.75
_DARK_FRAME_MEAN_THRESHOLD = 12.0
_DEDUP_THUMB_SIZE = (64, 36)
_NON_CLICKABLE_INFO_CLASSES = frozenset(
    {
        "star_filled",
        "star_empty",
        "lock_icon",
        "refund_badge",
        "red_dot",
    }
)
_BOX_PALETTE: tuple[tuple[int, int, int], ...] = (
    (66, 214, 150),
    (80, 180, 255),
    (255, 195, 65),
    (245, 115, 165),
    (165, 140, 255),
    (95, 235, 235),
)


def clamp_xyxy(box: list[int | float] | tuple[int | float, ...]) -> list[int] | None:
    """Clamp a pixel [x1, y1, x2, y2] box to 1280x720 and reject degenerate boxes."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        floats = tuple(float(v) for v in box)
        if not all(math.isfinite(f) for f in floats):
            return None
        x1, y1, x2, y2 = (int(round(f)) for f in floats)
    except (TypeError, ValueError, OverflowError):
        return None
    x1, x2 = max(0, min(SCREEN_WIDTH, min(x1, x2))), max(0, min(SCREEN_WIDTH, max(x1, x2)))
    y1, y2 = max(0, min(SCREEN_HEIGHT, min(y1, y2))), max(0, min(SCREEN_HEIGHT, max(y1, y2)))
    if (x2 - x1) < 2 or (y2 - y1) < 2:
        return None
    return [x1, y1, x2, y2]


def box_1000_to_xyxy(box_2d: list[int | float] | tuple[int | float, ...]) -> list[int] | None:
    """Convert Gemini [ymin, xmin, ymax, xmax] normalized 0..1000 box into 1280x720 [x1, y1, x2, y2]."""
    if not isinstance(box_2d, (list, tuple)) or len(box_2d) != 4:
        return None
    try:
        ymin, xmin, ymax, xmax = (float(v) for v in box_2d)
        if not all(math.isfinite(v) for v in (ymin, xmin, ymax, xmax)):
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    return clamp_xyxy(
        [
            xmin * SCREEN_WIDTH / 1000.0,
            ymin * SCREEN_HEIGHT / 1000.0,
            xmax * SCREEN_WIDTH / 1000.0,
            ymax * SCREEN_HEIGHT / 1000.0,
        ]
    )


def xyxy_to_box_1000(box: list[int | float] | tuple[int | float, ...]) -> list[int]:
    """Convert pixel [x1, y1, x2, y2] into [ymin, xmin, ymax, xmax] scaled 0..1000."""
    clamped = clamp_xyxy(box)
    if clamped is None:
        return [0, 0, 0, 0]
    x1, y1, x2, y2 = clamped
    return [
        max(0, min(1000, int(round(y1 * 1000.0 / SCREEN_HEIGHT)))),
        max(0, min(1000, int(round(x1 * 1000.0 / SCREEN_WIDTH)))),
        max(0, min(1000, int(round(y2 * 1000.0 / SCREEN_HEIGHT)))),
        max(0, min(1000, int(round(x2 * 1000.0 / SCREEN_WIDTH)))),
    ]


def _parse_mark_id(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return raw
    txt = str(raw).strip().lstrip("mM#")
    if txt.isdigit():
        return int(txt)
    return None


def render_gridded_image(
    src_path: Path | str,
    dst_path: Path | str,
    marks_summary: list[dict[str, Any]] | None = None,
    *,
    draw_marks: bool = False,
) -> Path:
    """Render a non-destructive 0..1000 cyan coordinate grid preview (no OCR boxes by default)."""
    src = Path(src_path)
    dst = Path(dst_path)
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError(f"Unable to read source image: {src}")
    if img.shape[:2] != (SCREEN_HEIGHT, SCREEN_WIDTH):
        img = cv2.resize(img, (SCREEN_WIDTH, SCREEN_HEIGHT), interpolation=cv2.INTER_AREA)

    overlay = img.copy()
    for tick in range(_GRID_STEP, 1000, _GRID_STEP):
        x = int(round(tick * SCREEN_WIDTH / 1000.0))
        y = int(round(tick * SCREEN_HEIGHT / 1000.0))
        cv2.line(overlay, (x, 0), (x, SCREEN_HEIGHT - 1), (0, 220, 220), 1)
        cv2.line(overlay, (0, y), (SCREEN_WIDTH - 1, y), (0, 220, 220), 1)
    canvas = cv2.addWeighted(overlay, 0.28, img, 0.72, 0)

    for tick in range(_GRID_STEP, 1000, _GRID_STEP):
        x = int(round(tick * SCREEN_WIDTH / 1000.0))
        y = int(round(tick * SCREEN_HEIGHT / 1000.0))
        cv2.putText(canvas, str(tick), (min(SCREEN_WIDTH - 42, x + 3), 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, str(tick), (4, max(18, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

    if draw_marks:
        for idx, mark in enumerate((marks_summary or ())[:30]):
            if not isinstance(mark, dict):
                continue
            box = clamp_xyxy(mark.get("box") or ())
            if box is None:
                continue
            x1, y1, x2, y2 = box
            mid = _parse_mark_id(mark.get("id"))
            tag = f"m{mid}" if mid is not None else f"m{idx}"
            color = (255, 190, 40)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
            cv2.putText(
                canvas,
                tag,
                (x1 + 2, max(14, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )

    dst.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok or buf is None:
        raise RuntimeError(f"Failed to encode gridded preview: {dst}")
    dst.write_bytes(buf.tobytes())
    return dst


def load_latest_annotations(dataset_root: Path | str) -> dict[str, dict[str, Any]]:
    """Load `annotations/labels.jsonl`, merging latest revision per item_id."""
    root = Path(dataset_root)
    labels_path = root / "annotations" / "labels.jsonl"
    merged: dict[str, dict[str, Any]] = {}
    if not labels_path.is_file():
        return merged
    for line in labels_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        item_id = str(row.get("id") or "").strip()
        if item_id:
            merged[item_id] = row
    return merged


def append_annotation_entries(dataset_root: Path | str, entries: list[dict[str, Any]]) -> int:
    """Append normalized annotation entries to `annotations/labels.jsonl`."""
    if not entries:
        return 0
    root = Path(dataset_root)
    labels_path = root / "annotations" / "labels.jsonl"
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n" for entry in entries]
    payload = "".join(lines).encode("utf-8")
    with labels_path.open("ab") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.write(payload)
            handle.flush()
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return len(lines)


def _iter_raw_items(dataset_root: Path) -> list[dict[str, Any]]:
    raw_root = dataset_root / "raw"
    if not raw_root.is_dir():
        return []
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for manifest_path in sorted(raw_root.glob("*/manifest.jsonl")):
        for raw_line in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            rtype = rec.get("record_type")
            if rtype == "observation":
                item_id = str(rec.get("id") or "").strip()
                img_rel = str(rec.get("image_path") or "").strip()
                if not item_id or item_id in seen_ids or not img_rel:
                    continue
                if not (dataset_root / img_rel).is_file():
                    continue
                seen_ids.add(item_id)
                items.append(
                    {
                        "id": item_id,
                        "record_type": "observation",
                        "image_path": img_rel,
                        "source": str(rec.get("source") or ""),
                        "stage_code": str(rec.get("stage_code") or ""),
                        "scene_hint": str(rec.get("scene_hint") or ""),
                        "ocr_lines": list(rec.get("ocr_lines") or ()),
                        "marks_summary": list(rec.get("marks_summary") or ()),
                        "timestamp": str(rec.get("timestamp") or ""),
                    }
                )
            elif rtype == "transition":
                rec_id = str(rec.get("id") or "").strip()
                for suffix, img_key, ocr_key in (
                    ("before", "before_image_path", "ocr_before"),
                    ("after", "after_image_path", "ocr_after"),
                ):
                    item_id = f"{rec_id}_{suffix}" if rec_id else ""
                    img_rel = str(rec.get(img_key) or "").strip()
                    if not item_id or item_id in seen_ids or not img_rel:
                        continue
                    if not (dataset_root / img_rel).is_file():
                        continue
                    seen_ids.add(item_id)
                    items.append(
                        {
                            "id": item_id,
                            "record_type": f"transition_{suffix}",
                            "image_path": img_rel,
                            "source": str(rec.get("tool") or "ui_act"),
                            "stage_code": str(rec.get("stage_code") or ""),
                            "scene_hint": "",
                            "ocr_lines": list(rec.get(ocr_key) or ()),
                            "marks_summary": list((rec.get("extra") or {}).get(f"marks_{suffix}") or ()),
                            "actions": list(rec.get("actions") or ()) if suffix == "before" else [],
                            "timestamp": str(rec.get("timestamp") or ""),
                        }
                    )
    return items


def _thumb_gray(path: Path) -> np.ndarray | None:
    """Load grayscale 64x36 float32 thumbnail, or None if unreadable/nearly black."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0 or float(img.mean()) < _DARK_FRAME_MEAN_THRESHOLD:
        return None
    return cv2.resize(img, _DEDUP_THUMB_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)


def build_annotation_queue(
    dataset_root: Path | str,
    *,
    limit: int = 500,
    write_queue_file: bool = True,
    relabel_discarded: bool = False,
    force_regrid: bool = False,
    selected_ids: set[str] | None = None,
    dedup_threshold: float = 0.0,
    skip_dark: bool = False,
    queue_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Scan unlabeled raw observations/transitions and generate gridded previews for subagent labeling."""
    root = Path(dataset_root).resolve()
    existing = load_latest_annotations(root)
    gridded_dir = root / "work" / "gridded"
    queue: list[dict[str, Any]] = []

    use_dedup = float(dedup_threshold) > 0.0
    kept_thumbs: list[np.ndarray] = []
    if use_dedup:
        for row in existing.values():
            if str(row.get("status") or "").strip().lower() == "discarded":
                continue
            rel = str(row.get("image_path") or "").strip()
            if not rel:
                continue
            thumb = _thumb_gray(root / rel)
            if thumb is not None:
                kept_thumbs.append(thumb)

    candidates = _iter_raw_items(root)
    if use_dedup:
        # Prefer frames that already carry OCR lines over near-identical idle/bg snapshots.
        candidates = sorted(
            candidates,
            key=lambda item: (0 if item.get("ocr_lines") else 1, item.get("timestamp") or "", item["id"]),
        )

    for item in candidates:
        if selected_ids is not None and item["id"] not in selected_ids:
            continue
        prev = existing.get(item["id"])
        if prev is not None:
            prev_status = str(prev.get("status") or "").strip().lower()
            if not (relabel_discarded and prev_status == "discarded"):
                continue
        src = root / item["image_path"]
        thumb: np.ndarray | None = None
        if use_dedup or skip_dark:
            thumb = _thumb_gray(src)
            if thumb is None:
                continue
            if use_dedup and kept_thumbs:
                min_mad = min(float(np.abs(thumb - prev_t).mean()) for prev_t in kept_thumbs)
                if min_mad < float(dedup_threshold):
                    continue
        gridded = gridded_dir / f"{item['id']}.jpg"
        try:
            if force_regrid or not gridded.is_file():
                render_gridded_image(src, gridded, marks_summary=item.get("marks_summary"), draw_marks=False)
        except Exception as exc:
            logger.warning("Skipping unreadable frame %s: %s", src, exc)
            continue
        if thumb is not None and use_dedup:
            kept_thumbs.append(thumb)
        queue.append(
            {
                **item,
                "abs_image_path": str(src),
                "gridded_path": str(gridded.relative_to(root)),
                "abs_gridded_path": str(gridded),
            }
        )
        if len(queue) >= max(1, int(limit)):
            break

    if write_queue_file:
        target_queue = Path(queue_path).resolve() if queue_path else (root / "work" / "queue.jsonl")
        target_queue.parent.mkdir(parents=True, exist_ok=True)
        blob = "\n".join(json.dumps(row, ensure_ascii=False) for row in queue) + ("\n" if queue else "")
        target_queue.write_text(blob, encoding="utf-8")
    return queue


def normalize_subagent_annotation(
    raw_item: dict[str, Any],
    queue_item: dict[str, Any],
    *,
    snap_to_mark: bool = False,
    annotator: str = "gemini_subagent",
) -> dict[str, Any]:
    """Validate & normalize a vision subagent annotation record into V1.2 buttons-only label schema."""
    raw_scene = str(raw_item.get("scene") or "").strip().upper()
    scene_valid = raw_scene in _SCENE_SET
    scene = raw_scene if scene_valid else "POPUP_MODAL"
    try:
        scene_conf = max(0.0, min(1.0, float(raw_item.get("scene_confidence", 0.9))))
    except (TypeError, ValueError):
        scene_conf = 0.0

    marks_by_id: dict[int, dict[str, Any]] = {}
    for m in queue_item.get("marks_summary") or ():
        if isinstance(m, dict):
            mid = _parse_mark_id(m.get("id"))
            if mid is not None:
                marks_by_id[mid] = m

    needs_review = (not scene_valid) or (scene_conf < 0.85)
    screen_reading = " ".join(str(raw_item.get("screen_reading") or "").split())
    has_blocking_overlay = bool(raw_item.get("has_blocking_overlay", scene == "TUTORIAL_GUIDE"))
    clickable_summary = [
        " ".join(str(x).split())
        for x in (raw_item.get("clickable_summary") or ())
        if str(x).strip()
    ]
    normalized_boxes: list[dict[str, Any]] = []
    synthesized_phrases: list[dict[str, Any]] = []

    for box_entry in raw_item.get("boxes") or ():
        if not isinstance(box_entry, dict):
            continue
        cls_name = str(box_entry.get("cls") or "").strip()
        if cls_name not in _DET_TO_ID:
            needs_review = True
            continue
        clickable_flag = box_entry.get("clickable")
        if clickable_flag is False and cls_name not in _NON_CLICKABLE_INFO_CLASSES:
            # Strip dimmed/locked background clickable classes behind tutorial masks or overlays.
            continue
        try:
            conf = max(0.0, min(1.0, float(box_entry.get("confidence", 0.9))))
        except (TypeError, ValueError):
            conf = 0.0
        if conf < 0.75:
            needs_review = True

        snapped_from_mark: int | None = None
        xyxy: list[int] | None = None
        mark_id = _parse_mark_id(box_entry.get("mark_id"))
        if snap_to_mark and mark_id is not None and mark_id in marks_by_id:
            xyxy = clamp_xyxy(marks_by_id[mark_id].get("box") or ())
            if xyxy is not None:
                snapped_from_mark = mark_id

        if xyxy is None:
            if "bbox_xyxy" in box_entry:
                xyxy = clamp_xyxy(box_entry.get("bbox_xyxy") or ())
            if xyxy is None and "box_2d" in box_entry:
                xyxy = box_1000_to_xyxy(box_entry.get("box_2d") or ())
        if xyxy is None:
            needs_review = True
            continue
        box_area = (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])
        if box_area > int(_MAX_BOX_AREA_RATIO * SCREEN_WIDTH * SCREEN_HEIGHT):
            # Reject absurd full-screen/background boxes masquerading as buttons.
            continue

        text_val = str(box_entry.get("text") or "").strip()
        if not text_val and snapped_from_mark is not None:
            text_val = str(marks_by_id[snapped_from_mark].get("text") or "").strip()

        box_1000 = xyxy_to_box_1000(xyxy)
        normalized_boxes.append(
            {
                "cls": cls_name,
                "bbox_xyxy": xyxy,
                "box_1000": box_1000,
                "text": text_val,
                "clickable": True if clickable_flag is None else bool(clickable_flag),
                "confidence": round(conf, 4),
                **({"snapped_mark_id": snapped_from_mark} if snapped_from_mark is not None else {}),
            }
        )
        readable_cls = cls_name.replace("_", " ")
        phrase = f"{readable_cls} {text_val}".strip() if text_val else readable_cls
        synthesized_phrases.append({"phrase": phrase, "bbox_xyxy": xyxy, "box_1000": box_1000})

    if scene == "TUTORIAL_GUIDE":
        present_cls = {b["cls"] for b in normalized_boxes}
        # Pure speech-overlay tutorials with no spotlight target button legitimately have 0 boxes.
        if not has_blocking_overlay and not (present_cls & {"tutorial_spotlight", "skip_btn"}):
            needs_review = True
    elif not normalized_boxes and scene not in {"SPLASH_LOADING", "NON_GAME", "DIALOGUE_STORY"}:
        needs_review = True

    seen_phrases: set[tuple[str, tuple[int, ...]]] = set()
    grounding_phrases: list[dict[str, Any]] = []
    for gp in list(raw_item.get("grounding_phrases") or ()) + synthesized_phrases:
        if not isinstance(gp, dict):
            continue
        phrase = " ".join(str(gp.get("phrase") or "").split())
        if not phrase:
            continue
        xyxy = clamp_xyxy(gp.get("bbox_xyxy") or ())
        if xyxy is None and "box_2d" in gp:
            xyxy = box_1000_to_xyxy(gp.get("box_2d") or ())
        if xyxy is None:
            continue
        key = (phrase.lower(), tuple(xyxy))
        if key in seen_phrases:
            continue
        seen_phrases.add(key)
        grounding_phrases.append(
            {
                "phrase": phrase,
                "bbox_xyxy": xyxy,
                "box_1000": xyxy_to_box_1000(xyxy),
            }
        )

    return {
        "id": str(queue_item["id"]),
        "image_path": str(queue_item["image_path"]),
        "ontology_version": ONTOLOGY_VERSION,
        "screen_reading": screen_reading,
        "has_blocking_overlay": has_blocking_overlay,
        "clickable_summary": clickable_summary,
        "scene": scene,
        "scene_confidence": round(scene_conf, 4),
        "boxes": normalized_boxes,
        "grounding_phrases": grounding_phrases,
        "status": "auto",
        "needs_review": bool(needs_review),
        "annotator": annotator,
        "stage_code": str(queue_item.get("stage_code") or ""),
        "source": str(queue_item.get("source") or ""),
        "ocr_lines": list(queue_item.get("ocr_lines") or ()),
        "updated_at": now_iso(timespec="seconds"),
    }


def _yolo_det_line(cls_name: str, bbox_xyxy: list[int]) -> str | None:
    cls_idx = _DET_TO_ID.get(cls_name)
    clamped = clamp_xyxy(bbox_xyxy)
    if cls_idx is None or clamped is None:
        return None
    x1, y1, x2, y2 = clamped
    cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / SCREEN_WIDTH))
    cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / SCREEN_HEIGHT))
    w = max(0.0, min(1.0, (x2 - x1) / SCREEN_WIDTH))
    h = max(0.0, min(1.0, (y2 - y1) / SCREEN_HEIGHT))
    if w <= 0.0 or h <= 0.0:
        return None
    return f"{cls_idx} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def export_training_bundle(
    dataset_root: Path | str,
    output_dir: Path | str,
    *,
    val_ratio: float = 0.15,
    seed: int = 42,
    only_approved: bool = False,
) -> dict[str, Any]:
    """Export cls/, det/ (YOLO + data.yaml), grounding/*.jsonl, and dafeiyu_v1_dataset.zip."""
    root = Path(dataset_root).resolve()
    out = Path(output_dir).resolve()
    if out == root or root.is_relative_to(out) or out == Path("/") or out == Path.home().resolve():
        raise ValueError(f"Unsafe export output_dir={out} overlaps or encloses dataset_root={root}")

    out.parent.mkdir(parents=True, exist_ok=True)
    lock_path = out.parent / f".{out.name}.export.lock"
    staging = out.parent / f".{out.name}.staging.{uuid.uuid4().hex[:8]}"
    with lock_path.open("a+b") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            staging.mkdir(parents=True, exist_ok=True)
            result = _export_training_bundle_into(
                root,
                staging,
                val_ratio=val_ratio,
                seed=seed,
                only_approved=only_approved,
            )
            backup = out.parent / f".{out.name}.old.{uuid.uuid4().hex[:8]}"
            moved_old = False
            if out.exists():
                out.replace(backup)
                moved_old = True
            try:
                staging.replace(out)
            except Exception:
                if moved_old and backup.exists() and not out.exists():
                    backup.replace(out)
                raise
            finally:
                if moved_old and backup.exists():
                    shutil.rmtree(backup, ignore_errors=True)
            result["output_dir"] = str(out)
            result["zip_path"] = str(out / "dafeiyu_v1_dataset.zip")
            return result
        except Exception:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            raise
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def _export_training_bundle_into(
    root: Path,
    out: Path,
    *,
    val_ratio: float,
    seed: int,
    only_approved: bool,
) -> dict[str, Any]:
    merged = load_latest_annotations(root)
    eligible: list[dict[str, Any]] = []
    for item_id in sorted(merged):
        row = merged[item_id]
        status = str(row.get("status") or "auto").strip().lower()
        if status == "discarded":
            continue
        if only_approved and status not in {"approved", "golden_val"}:
            continue
        img_rel = str(row.get("image_path") or "").strip()
        if not img_rel or not (root / img_rel).is_file():
            continue
        if str(row.get("scene") or "") not in _SCENE_SET:
            continue
        eligible.append(row)

    golden = [row for row in eligible if str(row.get("status") or "").lower() == "golden_val"]
    rest = [row for row in eligible if str(row.get("status") or "").lower() != "golden_val"]
    rng = random.Random(int(seed))
    clamped_ratio = max(0.0, min(0.5, float(val_ratio)))

    # Group by scene so single-sample scenes stay in train and multi-sample scenes split cleanly.
    golden_by_scene: dict[str, list[dict[str, Any]]] = {}
    for row in golden:
        golden_by_scene.setdefault(str(row["scene"]), []).append(row)
    rest_by_scene: dict[str, list[dict[str, Any]]] = {}
    for row in rest:
        rest_by_scene.setdefault(str(row["scene"]), []).append(row)

    val_items: list[dict[str, Any]] = list(golden)
    train_items: list[dict[str, Any]] = []
    for scene in sorted(rest_by_scene):
        bucket = list(rest_by_scene[scene])
        rng.shuffle(bucket)
        g_count = len(golden_by_scene.get(scene, ()))
        scene_total = len(bucket) + g_count
        if scene_total <= 1 or clamped_ratio <= 0.0:
            train_items.extend(bucket)
            continue
        desired_val = max(1, int(round(scene_total * clamped_ratio)))
        need_extra = max(0, min(len(bucket) - (1 if g_count == 0 else 0), desired_val - g_count))
        val_items.extend(bucket[:need_extra])
        train_items.extend(bucket[need_extra:])

    total = len(eligible)
    if total >= 2 and clamped_ratio > 0.0 and not val_items and len(train_items) >= 2:
        val_items.append(train_items.pop())

    # Prepare directories.
    for split in ("train", "val"):
        (out / "det" / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "det" / "labels" / split).mkdir(parents=True, exist_ok=True)
        (out / "cls" / split).mkdir(parents=True, exist_ok=True)
    (out / "grounding").mkdir(parents=True, exist_ok=True)

    counts = {
        "train": 0,
        "val": 0,
        "golden_val": len(golden),
        "boxes": 0,
        "grounding_phrases": 0,
        "cls_scenes": 0,
    }
    first_by_scene: dict[str, dict[str, Any]] = {}
    for row in eligible:
        first_by_scene.setdefault(str(row["scene"]), row)

    for split, bucket in (("train", train_items), ("val", val_items)):
        grounding_rows: list[str] = []
        for row in bucket:
            item_id = str(row["id"])
            src_img = root / str(row["image_path"])
            scene = str(row["scene"])

            cls_dir = out / "cls" / split / scene
            cls_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_img, cls_dir / f"{item_id}.jpg")
            shutil.copy2(src_img, out / "det" / "images" / split / f"{item_id}.jpg")

            det_lines: list[str] = []
            for b in row.get("boxes") or ():
                if not isinstance(b, dict):
                    continue
                line = _yolo_det_line(str(b.get("cls") or ""), b.get("bbox_xyxy") or ())
                if line is not None:
                    det_lines.append(line)
                    counts["boxes"] += 1
            (out / "det" / "labels" / split / f"{item_id}.txt").write_text(
                "\n".join(det_lines) + ("\n" if det_lines else ""),
                encoding="utf-8",
            )

            phrases = list(row.get("grounding_phrases") or ())
            if phrases:
                counts["grounding_phrases"] += len(phrases)
                grounding_rows.append(
                    json.dumps(
                        {
                            "id": item_id,
                            "image": f"det/images/{split}/{item_id}.jpg",
                            "scene": scene,
                            "phrases": phrases,
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
            counts[split] += 1

        (out / "grounding" / f"{split}.jsonl").write_text(
            "\n".join(grounding_rows) + ("\n" if grounding_rows else ""),
            encoding="utf-8",
        )

    # Ensure cls/train and cls/val have identical non-empty scene folders for ImageFolder parity
    # (det/images/train and det/images/val remain 100% disjoint).
    active_scenes = sorted(first_by_scene)
    counts["cls_scenes"] = len(active_scenes)
    for scene in active_scenes:
        rep_row = first_by_scene[scene]
        rep_src = root / str(rep_row["image_path"])
        rep_id = str(rep_row["id"])
        for split in ("train", "val"):
            cls_dir = out / "cls" / split / scene
            cls_dir.mkdir(parents=True, exist_ok=True)
            if not any(cls_dir.iterdir()):
                shutil.copy2(rep_src, cls_dir / f"{rep_id}_cls_mirror.jpg")

    # Write det/data.yaml cleanly (valid YAML without requiring PyYAML).
    yaml_lines = [
        "path: .",
        "train: images/train",
        "val: images/val",
        f"nc: {len(DETECTION_CLASSES)}",
        "names:",
    ]
    for idx, cls_name in enumerate(DETECTION_CLASSES):
        yaml_lines.append(f"  {idx}: {cls_name}")
    (out / "det" / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    meta_payload = {
        **ontology_metadata(),
        "exported_at": now_iso(timespec="seconds"),
        "counts": counts,
    }
    atomic_write_json(out / "ontology.json", meta_payload)

    zip_path = out / "dafeiyu_v1_dataset.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(out.rglob("*")):
            if not file_path.is_file() or file_path == zip_path:
                continue
            zf.write(file_path, arcname=file_path.relative_to(out).as_posix())

    return {
        "output_dir": str(out),
        "zip_path": str(zip_path),
        "total": total,
        **counts,
    }

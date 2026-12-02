#!/usr/bin/env python3
"""Merge V3 subagent shard outputs, enforce V1.2 QA rules, and export training bundle."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ak_v3.dataset.ontology import DETECTION_CLASSES, SCENE_CLASSES
from ak_v3.dataset.pipeline import (
    _SCENE_SET,
    append_annotation_entries,
    export_training_bundle,
    load_latest_annotations,
    normalize_subagent_annotation,
)


def _post_qa_entry(raw_item: dict[str, Any], q_item: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    raw_scene = str(raw_item.get("scene") or "").strip().upper()
    scene_valid = raw_scene in _SCENE_SET

    norm = normalize_subagent_annotation(
        raw_item,
        q_item,
        snap_to_mark=False,
        annotator="gemini_v3_pro",
    )

    scene = norm["scene"]
    boxes: list[dict[str, Any]] = list(norm.get("boxes") or ())
    stripped_boxes: set[tuple[str, tuple[int, ...]]] = set()

    # Reconcile VICTORY_3STAR vs VICTORY_SUB3 from star boxes when unambiguous.
    n_filled = sum(1 for b in boxes if b.get("cls") == "star_filled")
    n_empty = sum(1 for b in boxes if b.get("cls") == "star_empty")
    if scene == "VICTORY_3STAR" and 1 <= n_filled <= 2 and n_empty >= 1:
        scene = "VICTORY_SUB3"
        norm["scene"] = scene
    elif scene == "VICTORY_SUB3" and n_filled == 3 and n_empty == 0:
        scene = "VICTORY_3STAR"
        norm["scene"] = scene

    kept_boxes: list[dict[str, Any]] = []
    for b in boxes:
        cls_name = str(b.get("cls") or "").strip()
        xyxy = b.get("bbox_xyxy") or [0, 0, 0, 0]
        bw = int(xyxy[2]) - int(xyxy[0])
        bh = int(xyxy[3]) - int(xyxy[1])
        if cls_name == "tutorial_spotlight" and scene != "TUTORIAL_GUIDE":
            stripped_boxes.add((cls_name, tuple(int(v) for v in xyxy)))
            continue
        if bw < 4 or bh < 4:
            stripped_boxes.add((cls_name, tuple(int(v) for v in xyxy)))
            continue
        kept_boxes.append(b)
    norm["boxes"] = kept_boxes

    # Filter matching grounding phrases if any box was stripped.
    kept_phrases: list[dict[str, Any]] = []
    for gp in norm.get("grounding_phrases") or ():
        phrase = str(gp.get("phrase") or "")
        xyxy = tuple(int(v) for v in (gp.get("bbox_xyxy") or (0, 0, 0, 0)))
        if scene != "TUTORIAL_GUIDE" and "tutorial spotlight" in phrase.lower():
            continue
        if any(xyxy == sb_box for _, sb_box in stripped_boxes):
            continue
        kept_phrases.append(gp)
    norm["grounding_phrases"] = kept_phrases

    # Re-evaluate needs_review after box cleanup.
    needs_review = bool(norm.get("needs_review"))
    has_blocking = bool(norm.get("has_blocking_overlay", scene == "TUTORIAL_GUIDE"))
    if scene == "TUTORIAL_GUIDE":
        present = {b["cls"] for b in kept_boxes}
        if not has_blocking and not (present & {"tutorial_spotlight", "skip_btn"}):
            needs_review = True
    elif not kept_boxes and scene not in {"SPLASH_LOADING", "NON_GAME", "DIALOGUE_STORY"}:
        needs_review = True
    norm["needs_review"] = needs_review

    conf = float(norm.get("scene_confidence") or 0.0)
    discard_reason: str | None = None
    if (not scene_valid) or conf < 0.65:
        norm["status"] = "discarded"
        discard_reason = "invalid_scene" if not scene_valid else f"low_scene_conf:{conf:.3f}"
    elif (not needs_review) and conf >= 0.75:
        norm["status"] = "approved"
    else:
        norm["status"] = "auto"

    return norm, discard_reason


def _print_dataset_stats(root: Path, export_dir: Path | None) -> None:
    merged = load_latest_annotations(root)
    statuses: Counter[str] = Counter()
    scenes: Counter[str] = Counter()
    det_cls: Counter[str] = Counter()
    total_boxes = 0
    for row in merged.values():
        st = str(row.get("status") or "auto").strip().lower()
        statuses[st] += 1
        if st == "discarded":
            continue
        scenes[str(row.get("scene") or "?")] += 1
        for b in row.get("boxes") or ():
            det_cls[str(b.get("cls") or "?")] += 1
            total_boxes += 1

    active = sum(v for k, v in statuses.items() if k != "discarded")
    missing_scenes = [s for s in SCENE_CLASSES if s not in scenes]
    missing_det = [c for c in DETECTION_CLASSES if c not in det_cls]
    rare_det = [(c, det_cls[c]) for c in DETECTION_CLASSES if 0 < det_cls[c] < 10]

    print(f"[audit] total unique IDs={len(merged)} | statuses={dict(statuses)} | active={active} | total_boxes={total_boxes}")
    print(f"[audit] scene coverage={len(scenes)}/{len(SCENE_CLASSES)} | counts={dict(scenes.most_common())}")
    print(f"[audit] missing scenes={missing_scenes}")
    print(f"[audit] det class coverage={len(det_cls)}/{len(DETECTION_CLASSES)} | missing_det={missing_det}")
    print(f"[audit] rare_det(<10)={rare_det}")

    if export_dir is not None and export_dir.is_dir():
        mirrors = list((export_dir / "cls").rglob("*_cls_mirror.jpg"))
        print(f"[audit] export cls_mirror count={len(mirrors)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge, QA-audit, and export V3 dataset")
    parser.add_argument("--dataset-root", type=Path, default=REPO_ROOT / "datasets")
    parser.add_argument("--only-export", action="store_true", help="Skip appending shards; only audit + export")
    parser.add_argument("--skip-export", action="store_true", help="Append shards and write QA report without exporting")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    if not args.only_export:
        queue_path = root / "work" / "queue_v3_selected.jsonl"
        out_dir = root / "work" / "v3_out"
        queue_by_id: dict[str, dict[str, Any]] = {}
        for line in queue_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                queue_by_id[str(row["id"])] = row

        raw_by_id: dict[str, dict[str, Any]] = {}
        shard_files = sorted(out_dir.glob("shard_*.json"))
        for sp in shard_files:
            doc = json.loads(sp.read_text(encoding="utf-8"))
            for item in (doc.get("items") if isinstance(doc, dict) else doc) or ():
                if isinstance(item, dict) and item.get("id"):
                    raw_by_id[str(item["id"])] = item

        missing_ids = [iid for iid in queue_by_id if iid not in raw_by_id]
        if missing_ids:
            print(f"[audit] WARNING: {len(missing_ids)} queue IDs missing from {out_dir}: {missing_ids[:10]}")

        entries: list[dict[str, Any]] = []
        flagged: list[dict[str, Any]] = []
        discarded: list[dict[str, Any]] = []
        st_counts: Counter[str] = Counter()

        for iid, q_item in queue_by_id.items():
            raw_item = raw_by_id.get(iid)
            if raw_item is None:
                continue
            norm, disc_reason = _post_qa_entry(raw_item, q_item)
            entries.append(norm)
            st = norm["status"]
            st_counts[st] += 1
            if st == "discarded":
                discarded.append({"id": iid, "reason": disc_reason, "scene": norm["scene"], "conf": norm["scene_confidence"]})
            elif st == "auto":
                flagged.append(
                    {
                        "id": iid,
                        "scene": norm["scene"],
                        "scene_confidence": norm["scene_confidence"],
                        "needs_review": norm["needs_review"],
                        "box_count": len(norm["boxes"]),
                        "has_blocking_overlay": norm["has_blocking_overlay"],
                        "gridded_path": q_item.get("abs_gridded_path", ""),
                        "ocr_lines": q_item.get("ocr_lines", [])[:8],
                    }
                )

        saved = append_annotation_entries(root, entries)
        qa_report = {
            "shards_read": len(shard_files),
            "expected_items": len(queue_by_id),
            "merged_items": saved,
            "missing_ids": missing_ids,
            "status_counts": dict(st_counts),
            "discarded": discarded,
            "flagged_auto": flagged,
        }
        qa_path = root / "work" / "v3_qa_report.json"
        qa_path.write_text(json.dumps(qa_report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[audit] appended={saved} entries | status={dict(st_counts)} | qa_report={qa_path}")

    export_dir = root / "export"
    if not args.skip_export:
        summary = export_training_bundle(
            root,
            export_dir,
            val_ratio=args.val_ratio,
            seed=args.seed,
            only_approved=True,
        )
        print("[export]", json.dumps(summary, ensure_ascii=False))
        _print_dataset_stats(root, export_dir)
    else:
        _print_dataset_stats(root, None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

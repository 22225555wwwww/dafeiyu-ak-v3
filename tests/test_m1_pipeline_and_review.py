"""Unit tests for M0+ background MAA sampler and M1 labeling/review/export pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import time
import zipfile

from fastapi.testclient import TestClient
import numpy as np

from ak_v3.dataset import DETECTION_CLASSES, PassiveDatasetRecorder
from ak_v3.dataset.pipeline import (
    append_annotation_entries,
    build_annotation_queue,
    export_training_bundle,
    load_latest_annotations,
    normalize_subagent_annotation,
    render_gridded_image,
)
from scripts.m1_review_ui import create_review_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def _frame(bgr: tuple[int, int, int], *, stripe: int | None = None) -> np.ndarray:
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[:, :] = bgr
    if stripe is not None:
        img[120:280, 220:540] = (stripe, (stripe + 70) % 255, (stripe + 140) % 255)
    return img


def test_background_sampler_captures_distinct_frames_and_closes_cleanly(tmp_path: Path) -> None:
    ds_dir = tmp_path / "bg_ds"
    frames = [
        _frame((50, 80, 110), stripe=20),
        _frame((50, 80, 110), stripe=20),  # duplicate -> skipped
        _frame((180, 60, 40), stripe=200),  # changed -> kept
    ]
    idx = {"n": 0}

    def _cap() -> np.ndarray:
        pos = min(idx["n"], len(frames) - 1)
        idx["n"] += 1
        return frames[pos]

    rec = PassiveDatasetRecorder(ds_dir, enabled=True, flush_batch_size=10, flush_interval_s=30.0)
    rec.start_background_sampler(_cap, interval_s=0.05, source_fn=lambda: "maa_bg")
    deadline = time.monotonic() + 2.0
    while idx["n"] < 4 and time.monotonic() < deadline:
        time.sleep(0.03)
    rec.close()

    st = rec.stats()
    assert st["frames_saved"] == 2
    assert st["dedup_skipped"] >= 1
    manifests = list((ds_dir / "raw").glob("*/manifest.jsonl"))
    assert len(manifests) == 1
    rows = [json.loads(line) for line in manifests[0].read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    assert all(r["source"] == "maa_bg" for r in rows)


def test_m1_queue_normalize_review_and_export_bundle(tmp_path: Path) -> None:
    ds_dir = tmp_path / "m1_ds"
    rec = PassiveDatasetRecorder(ds_dir, enabled=True, flush_batch_size=10, flush_interval_s=30.0)
    f1 = _frame((70, 90, 120), stripe=50)
    f2 = _frame((150, 110, 60), stripe=180)
    f3 = _frame((40, 160, 90), stripe=230)
    id1 = rec.record_observation(
        f1,
        source="maa_bg",
        stage_code="1-3",
        ocr_lines=["1-3", "开始行动"],
        marks_summary=[{"id": 7, "text": "开始行动", "box": [1080, 610, 1245, 685]}],
    )
    id2 = rec.record_observation(f2, source="ui_observe", ocr_lines=["任务"])
    id3 = rec.record_observation(f3, source="ui_observe", ocr_lines=["干员"])
    rec.close()
    assert id1 and id2 and id3

    queue = build_annotation_queue(ds_dir, limit=20, write_queue_file=True)
    assert len(queue) == 3
    assert (ds_dir / "work" / "queue.jsonl").is_file()
    for q in queue:
        assert Path(q["abs_gridded_path"]).is_file()
        # Original image stays untouched and separate from gridded preview.
        assert Path(q["abs_image_path"]) != Path(q["abs_gridded_path"])

    # Normalize id1 with explicit snap_to_mark=True -> snaps mark_id=7 to exact pixel [1080, 610, 1245, 685]
    # Meanwhile default snap_to_mark=False preserves the full visual button box even if mark_id is passed.
    q_map = {q["id"]: q for q in queue}
    n1 = normalize_subagent_annotation(
        {
            "id": id1,
            "scene": "STAGE_DETAIL",
            "scene_confidence": 0.96,
            "boxes": [
                {"cls": "btn_start_action", "box_2d": [840, 840, 955, 975], "mark_id": 7, "confidence": 0.95},
                {"cls": "proxy_checkbox_on", "box_2d": [760, 820, 825, 960], "text": "代理指挥", "confidence": 0.91},
            ],
            "grounding_phrases": [{"phrase": "start 1-3", "box_2d": [840, 840, 955, 975]}],
        },
        q_map[id1],
        snap_to_mark=True,
    )
    assert n1["boxes"][0]["bbox_xyxy"] == [1080, 610, 1245, 685]
    assert n1["boxes"][0]["snapped_mark_id"] == 7
    assert n1["needs_review"] is False

    # Default snap_to_mark=False keeps VLM's full visual button bounds instead of shrinking to OCR text mark.
    n1_nosnap = normalize_subagent_annotation(
        {
            "id": id1,
            "scene": "STAGE_DETAIL",
            "scene_confidence": 0.96,
            "boxes": [
                {"cls": "btn_start_action", "box_2d": [800, 820, 960, 980], "mark_id": 7, "confidence": 0.95},
            ],
        },
        q_map[id1],
    )
    assert n1_nosnap["boxes"][0]["bbox_xyxy"] == [1050, 576, 1254, 691]
    assert "snapped_mark_id" not in n1_nosnap["boxes"][0]

    # Low confidence on id2 -> needs_review=True
    n2 = normalize_subagent_annotation(
        {
            "id": id2,
            "scene": "MISSION_LIST",
            "scene_confidence": 0.70,
            "boxes": [{"cls": "btn_claim_all", "box_2d": [100, 750, 180, 920], "confidence": 0.65}],
        },
        q_map[id2],
    )
    assert n2["needs_review"] is True

    n3 = normalize_subagent_annotation(
        {
            "id": id3,
            "scene": "OPERATOR_LIST",
            "scene_confidence": 0.93,
            "boxes": [{"cls": "operator_card", "box_2d": [200, 150, 500, 320], "confidence": 0.90}],
        },
        q_map[id3],
    )
    append_annotation_entries(ds_dir, [n1, n2, n3])
    # Re-building queue now skips all 3 labeled frames.
    assert build_annotation_queue(ds_dir, limit=20, write_queue_file=False) == []

    # Test local Review Web UI API endpoints.
    app = create_review_app(ds_dir)
    client = TestClient(app)
    assert client.get("/").status_code == 200
    meta = client.get("/api/meta").json()
    assert meta["counts"]["total"] == 3
    assert meta["counts"]["needs_review"] == 1

    needs_items = client.get("/api/items?filter=needs_review").json()["items"]
    assert [it["id"] for it in needs_items] == [id2]
    assert client.get(f"/api/image/{id2}").status_code == 200
    assert client.get("/api/image/../../etc/passwd").status_code == 404

    # Promote id2 -> golden_val and verify export places golden_val strictly in val/.
    save_resp = client.post(
        "/api/save",
        json={
            "id": id2,
            "scene": "MISSION_LIST",
            "status": "golden_val",
            "boxes": [{"cls": "btn_claim_all", "bbox_xyxy": [960, 72, 1180, 130], "text": "全部领取"}],
        },
    )
    assert save_resp.status_code == 200
    assert save_resp.json()["item"]["needs_review"] is False
    assert load_latest_annotations(ds_dir)[id2]["status"] == "golden_val"

    exp_resp = client.post("/api/export", json={"val_ratio": 0.2, "only_approved": False})
    assert exp_resp.status_code == 200
    exp = exp_resp.json()
    assert exp["total"] == 3
    assert exp["golden_val"] == 1
    out_dir = Path(exp["output_dir"])
    assert (out_dir / "det" / "data.yaml").is_file()
    assert (out_dir / "det" / "images" / "val" / f"{id2}.jpg").is_file()
    lbl_text = (out_dir / "det" / "labels" / "val" / f"{id2}.txt").read_text(encoding="utf-8").strip()
    assert lbl_text.startswith(f"{DETECTION_CLASSES.index('btn_claim_all')} ")
    assert (out_dir / "cls" / "val" / "MISSION_LIST" / f"{id2}.jpg").is_file()
    assert (out_dir / "grounding" / "val.jsonl").is_file()

    zip_path = Path(exp["zip_path"])
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "det/data.yaml" in names
        assert "ontology.json" in names
        assert f"det/labels/val/{id2}.txt" in names

    # Render helper directly works on valid jpg too.
    direct_grid = tmp_path / "direct_grid.jpg"
    render_gridded_image(ds_dir / q_map[id1]["image_path"], direct_grid, marks_summary=q_map[id1]["marks_summary"])
    assert direct_grid.is_file()


def test_v1_2_buttons_only_no_text_boxes_and_relabel_discarded(tmp_path: Path) -> None:
    ds_dir = tmp_path / "v12_ds"
    rec = PassiveDatasetRecorder(ds_dir, enabled=True, flush_batch_size=10, flush_interval_s=30.0)
    f_tut = _frame((30, 40, 50), stripe=120)
    f_dlg = _frame((100, 120, 140), stripe=10)
    id_tut = rec.record_observation(f_tut, source="ui_observe")
    id_dlg = rec.record_observation(f_dlg, source="ui_observe")
    rec.close()
    assert id_tut and id_dlg

    q = {item["id"]: item for item in build_annotation_queue(ds_dir, limit=10)}
    norm_tut = normalize_subagent_annotation(
        {
            "id": id_tut,
            "screen_reading": "可露希尔教学：现在你看到的是推荐页面。左上角可露希尔推荐高亮。",
            "has_blocking_overlay": True,
            "clickable_summary": ["可露希尔推荐"],
            "scene": "TUTORIAL_GUIDE",
            "scene_confidence": 0.96,
            "boxes": [
                # Removed text-only classes and full-screen boxes must never enter V1.2 output.
                {"cls": "tutorial_dialogue", "box_2d": [650, 40, 920, 740], "text": "现在你看到的是推荐页面", "clickable": False, "confidence": 0.95},
                {"cls": "btn_generic", "box_2d": [0, 0, 980, 980], "text": "full screen garbage", "clickable": True, "confidence": 0.9},
                {"cls": "tutorial_spotlight", "box_2d": [100, 0, 200, 145], "text": "可露希尔推荐", "clickable": True, "confidence": 0.96},
                # Dimmed background clickable classes marked clickable=False MUST be stripped!
                {"cls": "btn_back", "box_2d": [10, 10, 80, 110], "clickable": False, "confidence": 0.9},
                {"cls": "nav_tab", "box_2d": [120, 150, 190, 280], "text": "源石交易所", "clickable": False, "confidence": 0.9},
            ],
        },
        q[id_tut],
    )
    assert norm_tut["ontology_version"] == "v1.2"
    assert norm_tut["has_blocking_overlay"] is True
    assert "推荐页面" in norm_tut["screen_reading"]
    assert [b["cls"] for b in norm_tut["boxes"]] == ["tutorial_spotlight"]
    assert norm_tut["needs_review"] is True  # unknown removed class 'tutorial_dialogue' triggered review flag

    # Clean spotlight-only annotation passes without needs_review.
    norm_tut_clean = normalize_subagent_annotation(
        {
            "id": id_tut,
            "screen_reading": "可露希尔教学高亮",
            "has_blocking_overlay": True,
            "clickable_summary": ["凭证交易所"],
            "scene": "TUTORIAL_GUIDE",
            "scene_confidence": 0.96,
            "boxes": [
                {"cls": "tutorial_spotlight", "box_2d": [100, 560, 195, 710], "text": "凭证交易所", "clickable": True, "confidence": 0.96},
            ],
        },
        q[id_tut],
    )
    assert [b["cls"] for b in norm_tut_clean["boxes"]] == ["tutorial_spotlight"]
    assert norm_tut_clean["needs_review"] is False

    # DIALOGUE_STORY legitimately allows 0 boxes (subtitles are never boxed) without forcing needs_review.
    norm_dlg = normalize_subagent_annotation(
        {
            "id": id_dlg,
            "screen_reading": "剧情对话底部字幕",
            "has_blocking_overlay": False,
            "clickable_summary": [],
            "scene": "DIALOGUE_STORY",
            "scene_confidence": 0.95,
            "boxes": [],
        },
        q[id_dlg],
    )
    assert norm_dlg["needs_review"] is False

    # Mark both discarded -> relabel_discarded=False skips them; relabel_discarded=True re-queues them!
    norm_tut_clean["status"] = "discarded"
    norm_dlg["status"] = "discarded"
    append_annotation_entries(ds_dir, [norm_tut_clean, norm_dlg])
    assert build_annotation_queue(ds_dir, limit=10, write_queue_file=False, relabel_discarded=False) == []
    requeued = build_annotation_queue(ds_dir, limit=10, write_queue_file=False, relabel_discarded=True)
    assert {item["id"] for item in requeued} == {id_tut, id_dlg}


def test_visual_dedup_in_build_annotation_queue(tmp_path: Path) -> None:
    ds_dir = tmp_path / "dedup_ds"
    rec = PassiveDatasetRecorder(ds_dir, enabled=True, flush_batch_size=10, flush_interval_s=30.0, dedup_threshold=0.0)
    base = _frame((70, 95, 130), stripe=60)
    near_dup = base.copy()
    near_dup[:40, :40] = np.clip(near_dup[:40, :40].astype(np.int16) + 2, 0, 255).astype(np.uint8)
    distinct = _frame((180, 70, 45), stripe=210)
    dark = _frame((2, 2, 2))

    id_base = rec.record_observation(base, source="ui_observe", ocr_lines=["采购中心"])
    id_dup = rec.record_observation(near_dup, source="idle_bg")
    id_distinct = rec.record_observation(distinct, source="ui_observe", ocr_lines=["编队"])
    id_dark = rec.record_observation(dark, source="idle_bg", allow_dark=True)
    rec.close()
    assert id_base and id_dup and id_distinct and id_dark

    custom_queue = ds_dir / "work" / "wave1.jsonl"
    deduped = build_annotation_queue(
        ds_dir,
        dedup_threshold=6.0,
        queue_path=custom_queue,
    )
    assert custom_queue.is_file()
    assert {item["id"] for item in deduped} == {id_base, id_distinct}

    # Seed with id_base already labeled -> near_dup is STILL filtered out via existing annotation seeding!
    q_map = {item["id"]: item for item in deduped}
    append_annotation_entries(
        ds_dir,
        [
            normalize_subagent_annotation(
                {
                    "id": id_base,
                    "screen_reading": "主界面",
                    "has_blocking_overlay": False,
                    "clickable_summary": ["采购中心"],
                    "scene": "HOME",
                    "scene_confidence": 0.95,
                    "boxes": [{"cls": "btn_shop", "box_2d": [580, 580, 740, 725], "clickable": True}],
                },
                q_map[id_base],
            )
        ],
    )
    after_label = build_annotation_queue(ds_dir, dedup_threshold=6.0, write_queue_file=False)
    assert [item["id"] for item in after_label] == [id_distinct]


def test_export_training_bundle_stratified_and_cls_parity(tmp_path: Path) -> None:
    ds_dir = tmp_path / "strat_ds"
    rec = PassiveDatasetRecorder(ds_dir, enabled=True, flush_batch_size=20, flush_interval_s=30.0, dedup_threshold=0.0)
    frames = [_frame((30 + i * 25, 60 + i * 15, 190 - i * 20), stripe=(i * 40) % 255) for i in range(6)]
    ids = [rec.record_observation(f, source="ui_observe") for f in frames]
    rec.close()
    assert all(ids)

    q = {it["id"]: it for it in build_annotation_queue(ds_dir, limit=10, write_queue_file=False)}
    # 1 rare single-frame HOME scene + 5 multi-frame OPERATOR_LIST scenes (1 golden_val + 4 approved).
    entries = []
    for idx, item_id in enumerate(ids):
        scene = "HOME" if idx == 0 else "OPERATOR_LIST"
        cls_name = "btn_shop" if idx == 0 else "operator_card"
        norm = normalize_subagent_annotation(
            {
                "id": item_id,
                "screen_reading": scene,
                "has_blocking_overlay": False,
                "clickable_summary": [cls_name],
                "scene": scene,
                "scene_confidence": 0.96,
                "boxes": [{"cls": cls_name, "box_2d": [200, 200, 450, 450], "clickable": True}],
            },
            q[item_id],
        )
        norm["status"] = "golden_val" if idx == 1 else "approved"
        entries.append(norm)
    append_annotation_entries(ds_dir, entries)

    out_dir = ds_dir / "export"
    summary = export_training_bundle(ds_dir, out_dir, val_ratio=0.2, only_approved=True)
    assert summary["total"] == 6
    assert summary["cls_scenes"] == 2

    # Rare single-sample HOME MUST stay in det/images/train, never evicted to val.
    train_det = {p.stem for p in (out_dir / "det" / "images" / "train").glob("*.jpg")}
    val_det = {p.stem for p in (out_dir / "det" / "images" / "val").glob("*.jpg")}
    assert ids[0] in train_det
    assert ids[1] in val_det
    assert not (train_det & val_det)
    assert len(train_det) + len(val_det) == 6

    # cls/train and cls/val MUST have identical non-empty scene folder sets.
    cls_train_dirs = {p.name for p in (out_dir / "cls" / "train").iterdir() if p.is_dir() and any(p.iterdir())}
    cls_val_dirs = {p.name for p in (out_dir / "cls" / "val").iterdir() if p.is_dir() and any(p.iterdir())}
    assert cls_train_dirs == cls_val_dirs == {"HOME", "OPERATOR_LIST"}


def test_colab_training_notebook_is_valid_and_disables_ui_flip() -> None:
    nb_path = REPO_ROOT / "colab" / "dafeiyu_v1_train_yolo_openvino.ipynb"
    assert nb_path.is_file()
    doc = json.loads(nb_path.read_text(encoding="utf-8"))
    assert len(doc["cells"]) >= 5
    joined_src = "\n".join("".join(cell.get("source", [])) for cell in doc["cells"])
    assert "yolo11n-cls.pt" in joined_src
    assert "yolo11s.pt" in joined_src
    assert "fliplr=0.0" in joined_src
    assert "format='openvino'" in joined_src
    assert "int8=True" in joined_src

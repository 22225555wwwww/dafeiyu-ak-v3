"""Unit and integration tests for M2 OpenVINO System 1 perception integration."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from ak_v3.contracts import SCREEN_HEIGHT, SCREEN_WIDTH
from ak_v3.engines.ui_toolkit import _compact_mark, _obs_to_data
from ak_v3.perception import OmniParserDetector, OpenVINOUIEngine, PPOCREngine, PerceptionEngine
from ak_v3.perception.spotlight import detect_spotlights_and_modals
from ak_v3.web.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = REPO_ROOT / "models" / "ak_ui_v1"
HOME_FRAME = REPO_ROOT / "datasets" / "raw" / "2026-11-30" / "frames" / "obs_20261130_150250_548_6e9abd.jpg"
SQUAD_FRAME = REPO_ROOT / "datasets" / "raw" / "2026-11-30" / "frames" / "act_20261130_152522_755_86babb_after.jpg"


def test_openvino_ui_graceful_degradation_missing_bundle(tmp_path: Path) -> None:
    eng = OpenVINOUIEngine(tmp_path / "missing_bundle")
    assert eng.ready is False
    assert eng.cls_ready is False
    assert eng.det_ready is False
    dummy = np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)
    assert eng.classify(dummy) == ("", 0.0, [])
    assert eng.detect(dummy) == []
    st = eng.status()
    assert st["ready"] is False


def test_openvino_ui_and_perception_engine_on_real_arknights_frames() -> None:
    if not BUNDLE_DIR.is_dir() or not HOME_FRAME.is_file() or not SQUAD_FRAME.is_file():
        pytest.skip("Trained ak_ui_v1 bundle or sample frames not present in workspace")

    ov_eng = OpenVINOUIEngine(BUNDLE_DIR, intra_threads=2)
    if not ov_eng.ready:
        pytest.skip(ov_eng.unavailable_reason or "OpenVINO runtime or model unavailable")

    st = ov_eng.status()
    assert st["cls_ready"] is True
    assert st["det_ready"] is True
    assert st["ontology_version"] == "v1.2"
    assert st["cls_classes_count"] >= 15
    assert st["det_classes_count"] == 50

    home_bgr = cv2.imread(str(HOME_FRAME))
    squad_bgr = cv2.imread(str(SQUAD_FRAME))
    assert home_bgr is not None and squad_bgr is not None

    scene_home, conf_home, _ = ov_eng.classify(home_bgr)
    assert scene_home == "HOME"
    assert conf_home >= 0.60

    dets_home = ov_eng.detect(home_bgr)
    classes_home = {d["cls"] for d in dets_home}
    assert {"btn_shop", "btn_combat"}.issubset(classes_home)

    scene_squad, conf_squad, _ = ov_eng.classify(squad_bgr)
    assert scene_squad == "SQUAD_PREP"
    assert conf_squad >= 0.70

    # Integrate with PerceptionEngine (mock OCR + mock OmniParser verifying OmniParser is skipped).
    mock_ocr = create_autospec(PPOCREngine, instance=True)
    mock_ocr.ready = True
    mock_ocr.detect_and_recognize.return_value = [
        {"text": "采购中心", "box": (765, 460, 910, 505), "cx": 837, "cy": 482, "confidence": 0.99},
        {"text": "终端", "box": (900, 120, 1020, 175), "cx": 960, "cy": 147, "confidence": 0.99},
    ]
    mock_omni = create_autospec(OmniParserDetector, instance=True)
    mock_omni.ready = True

    engine = PerceptionEngine(ocr=mock_ocr, omniparser=mock_omni, openvino_ui=ov_eng)
    try:
        obs = engine.observe(home_bgr, mode="full", draw_grid=False)
        assert obs.scene == "HOME"
        assert obs.scene_confidence >= 0.60
        assert obs.timings_ms.get("omniparser", -1) == 0
        assert mock_omni.detect.call_count == 0
        assert engine.classify_fast(home_bgr)[0] == "HOME"

        mark_classes = {m.ui_class for m in obs.marks if m.ui_class}
        assert "btn_shop" in mark_classes
        assert "btn_combat" in mark_classes
        shop_mark = next(m for m in obs.marks if m.ui_class == "btn_shop")
        assert shop_mark.source == "yolo_ov"
        assert "采购中心" in shop_mark.text
        assert _compact_mark(shop_mark)["cls"] == "btn_shop"
        assert _obs_to_data(obs)["scene"] == "HOME"

        app = create_app(perception=engine, auto_start_lifespan=False)
        client = TestClient(app)
        resp = client.get("/api/v3/perception/status")
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["ready"] is True
        assert body["cls_ready"] is True
        assert body["det_ready"] is True
    finally:
        engine.close()


def test_spotlight_ignores_operator_card_rarity_glow_stripes() -> None:
    # Bright screen mimicking OPERATOR_LIST / SQUAD_PREP with cyan & amber card glow bars.
    frame = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 185, dtype=np.uint8)
    # 3-star cyan rarity stripe + small badge (solid/semi-solid, previously matched is_arrow).
    cv2.rectangle(frame, (530, 230), (635, 280), (255, 230, 15), -1)
    # 5-star amber rarity stripe.
    cv2.rectangle(frame, (820, 230), (920, 278), (20, 185, 255), -1)
    is_dark, has_spot, boxes = detect_spotlights_and_modals(frame)
    assert is_dark is False
    assert has_spot is False
    assert boxes == []


def test_perception_engine_openvino_gates_spotlight_and_weak_tutorial_detections() -> None:
    frame = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 170, dtype=np.uint8)
    # Draw a bright 4-edge cyan ring so raw CV detector WOULD find a spotlight if ungated.
    cv2.rectangle(frame, (300, 220), (430, 350), (255, 235, 20), 6)

    mock_ocr = create_autospec(PPOCREngine, instance=True)
    mock_ocr.ready = True
    mock_ocr.detect_and_recognize.return_value = []
    mock_omni = create_autospec(OmniParserDetector, instance=True)
    mock_omni.ready = True
    mock_omni.detect.return_value = []

    ov_state = {
        "scene": ("OPERATOR_LIST", 0.98, [("OPERATOR_LIST", 0.98)]),
        "dets": [
            {"cls": "operator_card", "cls_zh": "干员卡片", "kind": "button", "box": (100, 100, 240, 340), "confidence": 0.91},
            {"cls": "tutorial_spotlight", "cls_zh": "教程高亮按钮", "kind": "button", "box": (300, 220, 430, 350), "confidence": 0.37},
        ],
    }
    ov_mock = SimpleNamespace(
        ready=True,
        cls_ready=True,
        det_ready=True,
        classify=lambda _f: ov_state["scene"],
        detect=lambda _f, **_kw: list(ov_state["dets"]),
    )

    engine = PerceptionEngine(ocr=mock_ocr, omniparser=mock_omni, openvino_ui=ov_mock)
    try:
        obs_list = engine.observe(frame, mode="full", draw_grid=False)
        assert obs_list.scene == "OPERATOR_LIST"
        assert obs_list.has_spotlight is False
        assert obs_list.spotlight_boxes == []
        assert not any(m.kind == "spotlight" or m.ui_class == "tutorial_spotlight" for m in obs_list.marks)

        ov_state["scene"] = ("TUTORIAL_GUIDE", 0.93, [("TUTORIAL_GUIDE", 0.93)])
        ov_state["dets"] = [
            {"cls": "tutorial_spotlight", "cls_zh": "教程高亮按钮", "kind": "spotlight", "box": (400, 180, 560, 260), "confidence": 0.88},
        ]
        # Perturb pixels enough to miss PerceptionEngine's thumbnail frame cache.
        frame2 = frame.copy()
        frame2[0:360, 0:640] = 30
        obs_tut = engine.observe(frame2, mode="full", draw_grid=False)
        assert obs_tut.scene == "TUTORIAL_GUIDE"
        assert obs_tut.has_spotlight is True
        assert (400, 180, 560, 260) in obs_tut.spotlight_boxes
        assert len([m for m in obs_tut.marks if m.ui_class == "tutorial_spotlight"]) == 1
    finally:
        engine.close()


def test_batch2_perception_ocr_hud_and_openvino_fixes(tmp_path: Path) -> None:
    from ak_v3.contracts import BattleSubState
    from ak_v3.perception.hud import BattleHUDParser, _parse_int
    from ak_v3.perception.ocr import _clean_number_text
    from ak_v3.perception.openvino_ui import _parse_metadata_yaml
    from ak_v3.perception.spotlight import analyze_frame_lighting

    # 1. _clean_number_text handles thousands separators, trailing punctuation, and rejects multi-char words
    assert _clean_number_text("10,000") == "10000"
    assert _clean_number_text("1O.") == "10"
    assert _clean_number_text("+28") == "28"
    assert _clean_number_text("SOS") == ""
    assert _clean_number_text("GO") == ""
    assert _clean_number_text("O") == "0"
    assert _parse_int("-5", 0, 99) is None
    assert _parse_int("1234", 0, 99) is None
    assert _parse_int("DP: 28", 0, 99) == 28

    # 2. _parse_metadata_yaml parses unindented YAML list items and inline lists
    meta1 = tmp_path / "meta1.yaml"
    meta1.write_text("imgsz:\n- 384\n- 640\nnames:\n  0: btn_ok\n", encoding="utf-8")
    assert _parse_metadata_yaml(meta1) == ((384, 640), {0: "btn_ok"})
    meta2 = tmp_path / "meta2.yaml"
    meta2.write_text("imgsz: [256, 256]\nnames:\n  1: btn_back\n", encoding="utf-8")
    assert _parse_metadata_yaml(meta2) == ((256, 256), {1: "btn_back"})

    # 3. Single-channel (H, W, 1) and empty frames never crash spotlight or HUD parser
    gray3d = np.full((720, 1280, 1), 160, dtype=np.uint8)
    stats, g = analyze_frame_lighting(gray3d)
    assert stats.median_gray == 160.0 and g.shape == (720, 1280)
    assert detect_spotlights_and_modals(gray3d)[1] is False
    empty_stats, _ = analyze_frame_lighting(np.zeros((0, 0, 3), dtype=np.uint8))
    assert empty_stats.is_black_loading is True

    # 4. BattleHUDParser rejects single stray digit on non-battle screen (no false FREE_COMBAT)
    mock_ocr = create_autospec(PPOCREngine, instance=True)
    mock_ocr.ready = True
    mock_ocr.recognize_crop.side_effect = lambda crop, is_number=False: ("12", 0.95) if is_number and crop.shape[1] < 75 else ("", 0.0)
    hud = BattleHUDParser(ocr=mock_ocr).parse_hud(np.full((720, 1280, 3), 185, dtype=np.uint8))
    assert hud.sub_state == BattleSubState.NON_BATTLE

    # 5. PerceptionEngine cache detects localized 8x8 patch changes even when global mean diff < 0.9
    mock_ocr2 = create_autospec(PPOCREngine, instance=True)
    mock_ocr2.ready = True
    mock_ocr2.detect_and_recognize.return_value = []
    mock_omni2 = create_autospec(OmniParserDetector, instance=True)
    mock_omni2.ready = True
    mock_omni2.detect.return_value = []
    eng = PerceptionEngine(ocr=mock_ocr2, omniparser=mock_omni2, cache_ttl_s=10.0, cache_delta_thresh=0.9)
    try:
        base = np.full((720, 1280, 3), 40, dtype=np.uint8)
        obs1 = eng.observe(base, mode="fast", draw_grid=False)
        assert obs1.timings_ms.get("cache_hit") is None
        # Add a small crisp localized white badge (~0.8% area -> global mean diff ~1.5 -> make 0.3% area -> global diff ~0.6 < 0.9, local 8x8 diff ~200 >> 6.0!)
        patched = base.copy()
        patched[100:164, 100:164] = 240
        obs2 = eng.observe(patched, mode="fast", draw_grid=False)
        assert obs2.timings_ms.get("cache_hit") is None
        assert mock_ocr2.detect_and_recognize.call_count == 2
    finally:
        eng.close()



def test_openvino_does_not_compile_when_arm_jit_allocation_is_denied(tmp_path, monkeypatch) -> None:
    from ak_v3.perception import openvino_ui

    def deny_mapping(*args, **kwargs):
        raise PermissionError("executable mappings denied")

    def must_not_compile():
        pytest.fail("CPU plugin would abort with JIT allocation denied")

    monkeypatch.setattr(openvino_ui.sys, "platform", "darwin")
    monkeypatch.setattr(openvino_ui.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(openvino_ui.mmap, "mmap", deny_mapping)
    monkeypatch.setattr(openvino_ui, "ov", SimpleNamespace(Core=must_not_compile))
    engine = OpenVINOUIEngine(tmp_path)
    assert not engine.ready
    assert "executable memory" in engine.status()["unavailable_reason"]


def test_openvino_preprocess_cls_widescreen_vs_square(tmp_path: Path) -> None:
    engine = OpenVINOUIEngine(tmp_path / "missing_bundle")
    frame = np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)
    # Paint distinctive left-edge (x < 100) and right-edge (x > 1180) markers outside 720x720 center crop.
    frame[:, :100] = (0, 0, 255)      # BGR Red -> RGB channel 0 = 1.0
    frame[:, -100:] = (255, 0, 0)     # BGR Blue -> RGB channel 2 = 1.0

    # Square target uses center_crop: edges should be cropped out (all zeros).
    engine.cls_imgsz = (256, 256)
    sq = engine._preprocess_cls(frame)
    assert sq.shape == (1, 3, 256, 256)
    assert float(sq.max()) == 0.0

    # Widescreen 16:9 target resizes full frame: both left and right edge markers preserved.
    engine.cls_imgsz = (224, 384)
    wide = engine._preprocess_cls(frame)
    assert wide.shape == (1, 3, 224, 384)
    assert float(wide[0, 0, :, :15].mean()) > 0.90
    assert float(wide[0, 2, :, -15:].mean()) > 0.90

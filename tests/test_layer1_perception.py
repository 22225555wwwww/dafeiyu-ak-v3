"""Comprehensive Layer 1 Fast Tiered Perception unit & integration tests."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import time
from unittest.mock import create_autospec

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from ak_v3.contracts import (
    BattleSubState,
    PageSignature,
    PerceptionEngineProtocol,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    UIMark,
)
from ak_v3.perception import (
    BattleHUDParser,
    OmniParserDetector,
    PPOCREngine,
    PerceptionEngine,
    detect_spotlights_and_modals,
    mark_key,
    signature_similarity,
)
from ak_v3.perception.ocr import _clean_number_text, _merge_line_fragments

REPO_ROOT = Path(__file__).resolve().parents[1]
OCR_MODEL_DIR = REPO_ROOT / "models" / "ocr"
OMNI_MODEL_PATH = REPO_ROOT / "models" / "omniparser_v2_icon_detect.onnx"


def _load_font(size: int, cjk: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        (
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        )
        if cjk
        else (
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        )
    )
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(img.convert("RGB"))[:, :, ::-1])


@pytest.fixture(scope="module")
def real_ocr() -> PPOCREngine:
    engine = PPOCREngine(OCR_MODEL_DIR, intra_threads=2)
    assert engine.ready, f"Expected real PPOCR models in {OCR_MODEL_DIR}"
    return engine


@pytest.fixture(scope="module")
def real_omni() -> OmniParserDetector:
    detector = OmniParserDetector(OMNI_MODEL_PATH, intra_threads=2)
    assert detector.ready, f"Expected real OmniParser model at {OMNI_MODEL_PATH}"
    return detector


@pytest.fixture(scope="module")
def real_perception(real_ocr: PPOCREngine, real_omni: OmniParserDetector) -> PerceptionEngine:
    engine = PerceptionEngine(ocr=real_ocr, omniparser=real_omni)
    yield engine
    engine.close()


# ============================================================================
# 1. PPOCREngine tests
# ============================================================================


def test_ppocr_graceful_degradation_missing_models(tmp_path: Path) -> None:
    missing = PPOCREngine(tmp_path / "nonexistent")
    assert missing.ready is False
    dummy = np.zeros((100, 200, 3), dtype=np.uint8)
    assert missing.recognize_crop(dummy) == ("", 0.0)
    assert missing.detect_and_recognize(dummy) == []


def test_ppocr_recognize_crop_speed_and_accuracy(real_ocr: PPOCREngine) -> None:
    font_en = _load_font(40, cjk=False)
    font_zh = _load_font(34, cjk=True)

    # Light-on-dark English, number, and Chinese crops + dark-on-light number crop.
    cases = [
        ("CONFIRM", font_en, (22, 26, 34), (255, 255, 255), False),
        ("28", font_en, (18, 22, 28), (255, 255, 255), True),
        ("开始行动", font_zh, (16, 128, 205), (255, 255, 255), False),
        ("45", font_en, (240, 240, 242), (18, 20, 24), True),
    ]
    # Warm up once so test measures steady-state inference latency.
    warm = Image.new("RGB", (140, 60), (20, 20, 24))
    ImageDraw.Draw(warm).text((20, 8), "12", fill=(255, 255, 255), font=font_en)
    real_ocr.recognize_crop(_pil_to_bgr(warm), is_number=True)

    for expected, font, bg, fg, is_num in cases:
        canvas = Image.new("RGB", (240, 64), bg)
        ImageDraw.Draw(canvas).text((18, 10), expected, fill=fg, font=font)
        crop = _pil_to_bgr(canvas)
        t0 = time.perf_counter()
        text, conf = real_ocr.recognize_crop(crop, is_number=is_num)
        dt_ms = (time.perf_counter() - t0) * 1000
        assert text == expected, f"Expected {expected!r}, got {text!r} (conf={conf})"
        assert conf >= 0.85
        assert dt_ms < 50.0, f"recognize_crop took {dt_ms:.1f}ms (budget <50ms)"


def test_ppocr_detect_and_recognize_full_roi_and_single_char(real_ocr: PPOCREngine) -> None:
    img = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), (26, 30, 38))
    draw = ImageDraw.Draw(img)
    font_en = _load_font(40, cjk=False)
    font_zh = _load_font(34, cjk=True)

    # Distinct buttons well-separated horizontally + narrow single digit "9".
    draw.rectangle((80, 120, 320, 190), fill=(40, 110, 190))
    draw.text((115, 134), "START", fill=(255, 255, 255), font=font_en)

    draw.rectangle((560, 120, 820, 190), fill=(190, 65, 65))
    draw.text((605, 134), "CANCEL", fill=(255, 255, 255), font=font_en)

    draw.rectangle((950, 580, 1220, 660), fill=(0, 145, 215))
    draw.text((1000, 602), "开始行动", fill=(255, 255, 255), font=font_zh)

    # Narrow single-digit button ("9") to verify narrow boxes are NOT dropped.
    draw.rectangle((1120, 120, 1190, 190), fill=(55, 60, 72))
    draw.text((1142, 132), "9", fill=(255, 255, 255), font=font_en)

    frame = _pil_to_bgr(img)
    results = real_ocr.detect_and_recognize(frame)
    texts = [item["text"] for item in results]

    assert any("START" in t for t in texts), texts
    assert any("CANCEL" in t for t in texts), texts
    assert any("开始行动" in t for t in texts), texts
    assert any(t == "9" for t in texts), f"Single digit '9' was dropped! got {texts}"
    # Separate buttons must NOT merge into one box.
    assert not any("START" in t and "CANCEL" in t for t in texts), texts

    # Cropped ROI should translate coordinates back to full 1280x720 frame space.
    roi_results = real_ocr.detect_and_recognize(frame, roi=(920, 560, 1260, 690))
    assert len(roi_results) >= 1
    zh_item = next(r for r in roi_results if "开始行动" in r["text"])
    assert 950 <= zh_item["cx"] <= 1220
    assert 580 <= zh_item["cy"] <= 660


# ============================================================================
# 2. OmniParserDetector tests
# ============================================================================


def test_omniparser_graceful_degradation_missing_model(tmp_path: Path) -> None:
    detector = OmniParserDetector(tmp_path / "missing.onnx")
    assert detector.ready is False
    assert detector.detect(np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)) == []


def test_omniparser_normal_and_dark_modal_adaptive_thresholds(real_omni: OmniParserDetector) -> None:
    # 1. Normal bright screen with crisp UI buttons/icons.
    normal = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 210, dtype=np.uint8)
    cv2.rectangle(normal, (100, 100), (260, 165), (210, 130, 30), -1)
    cv2.circle(normal, (180, 132), 18, (255, 255, 255), 3)
    cv2.rectangle(normal, (980, 580), (1210, 655), (220, 150, 20), -1)
    cv2.line(normal, (1060, 618), (1130, 618), (255, 255, 255), 4)

    normal_dets = real_omni.detect(normal)
    assert real_omni.last_conf_threshold == pytest.approx(0.16)
    assert len(normal_dets) >= 1
    for d in normal_dets:
        x1, y1, x2, y2 = d["box"]
        assert 0 <= x1 < x2 <= SCREEN_WIDTH
        assert 0 <= y1 < y2 <= SCREEN_HEIGHT
        assert (x2 - x1) >= 10 and (y2 - y1) >= 10
        assert (x2 - x1) * (y2 - y1) <= 0.35 * SCREEN_WIDTH * SCREEN_HEIGHT

    # 2. Dark modal screen (median_gray < 95) with check & cross icon buttons.
    dark = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 30, dtype=np.uint8)
    cv2.rectangle(dark, (0, 250), (SCREEN_WIDTH, 470), (20, 22, 26), -1)
    # Cross button
    cv2.rectangle(dark, (360, 390), (500, 448), (68, 70, 76), -1)
    cv2.line(dark, (418, 407), (442, 431), (240, 240, 240), 4)
    cv2.line(dark, (442, 407), (418, 431), (240, 240, 240), 4)
    # Check button
    cv2.rectangle(dark, (780, 390), (920, 448), (200, 135, 35), -1)
    cv2.line(dark, (834, 419), (848, 432), (255, 255, 255), 4)
    cv2.line(dark, (848, 432), (872, 405), (255, 255, 255), 4)

    dark_dets = real_omni.detect(dark)
    assert real_omni.last_conf_threshold == pytest.approx(0.06)
    assert len(dark_dets) >= 2
    # Confirm check button center (850, 419) is detected.
    assert any(d["box"][0] <= 850 <= d["box"][2] and d["box"][1] <= 419 <= d["box"][3] for d in dark_dets), dark_dets


# ============================================================================
# 3. Spotlight & Modal Cutout Detector tests
# ============================================================================


def test_spotlight_detects_dimmed_tutorial_cutout_and_ignores_pure_black_loading() -> None:
    # Dimmed tutorial screen with bright glowing cutout at (520, 260, 680, 410) + bottom dialogue bar.
    frame = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 28, dtype=np.uint8)
    # Full-width dark bottom dialogue box with white text lines (must NOT be misread as cutout).
    cv2.rectangle(frame, (80, 560), (1200, 700), (18, 20, 24), -1)
    cv2.putText(frame, "PRTS Tutorial: Tap the highlighted target.", (140, 635), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (235, 235, 235), 2)

    # Bright highlighted cutout island + glowing cyan border.
    target = (520, 260, 680, 410)
    cv2.rectangle(frame, (target[0], target[1]), (target[2], target[3]), (205, 195, 185), -1)
    cv2.rectangle(frame, (target[0], target[1]), (target[2], target[3]), (255, 220, 40), 4)

    is_dark_modal, has_spotlight, boxes = detect_spotlights_and_modals(frame)
    assert is_dark_modal is True
    assert has_spotlight is True
    assert len(boxes) >= 1
    best = min(boxes, key=lambda b: sum(abs(a - c) for a, c in zip(b, target)))
    for got, exp in zip(best, target):
        assert abs(got - exp) <= 15, f"Cutout box {best} drifted >15px from {target}"

    # Pure-black loading frame (p95 < 18) MUST NOT be flagged as dark modal!
    black_loading = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 5, dtype=np.uint8)
    cv2.circle(black_loading, (640, 360), 12, (14, 14, 14), -1)
    is_dark, has_spot, spot_boxes = detect_spotlights_and_modals(black_loading)
    assert is_dark is False
    assert has_spot is False
    assert spot_boxes == []

    # Normal bright screen with glowing cyan tutorial ring.
    normal_glow = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 165, dtype=np.uint8)
    cv2.rectangle(normal_glow, (300, 220), (430, 350), (255, 235, 20), 6)  # bright cyan in BGR
    is_dark_n, has_spot_n, boxes_n = detect_spotlights_and_modals(normal_glow)
    assert is_dark_n is False
    assert has_spot_n is True
    assert any(abs(b[0] - 300) <= 15 and abs(b[2] - 430) <= 15 for b in boxes_n), boxes_n


# ============================================================================
# 4. PerceptionEngine end-to-end, parallelism, cache, signatures & local verify
# ============================================================================


def test_perception_engine_protocol_and_parallel_execution_speed() -> None:
    mock_ocr = create_autospec(PPOCREngine, instance=True)
    mock_ocr.ready = True
    mock_omni = create_autospec(OmniParserDetector, instance=True)
    mock_omni.ready = True

    def slow_ocr(frame_bgr, **kwargs):
        time.sleep(0.06)
        return [{"text": "开始行动", "box": (980, 590, 1180, 645), "cx": 1080, "cy": 617, "confidence": 0.99}]

    def slow_omni(frame_bgr, **kwargs):
        time.sleep(0.06)
        return [{"kind": "icon", "box": (40, 25, 100, 75), "cx": 70, "cy": 50, "confidence": 0.88}]

    mock_ocr.detect_and_recognize.side_effect = slow_ocr
    mock_omni.detect.side_effect = slow_omni

    engine = PerceptionEngine(ocr=mock_ocr, omniparser=mock_omni)
    try:
        assert isinstance(engine, PerceptionEngineProtocol)
        bright_frame = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 185, dtype=np.uint8)

        # Full mode runs OCR + OmniParser in parallel (~60ms, not ~120ms serial!).
        t0 = time.perf_counter()
        obs_full = engine.observe(bright_frame, mode="full", draw_grid=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert elapsed_ms < 110.0, f"Expected parallel <110ms, got {elapsed_ms:.1f}ms"
        assert len(obs_full.marks) == 2
        assert mock_omni.detect.call_count == 1

        # Fast mode on bright screen skips OmniParser!
        obs_fast = engine.observe(bright_frame, mode="fast", draw_grid=False)
        assert obs_fast.timings_ms["omniparser"] == 0
        assert mock_omni.detect.call_count == 1

        # Fast mode on dark modal AUTOMATICALLY triggers OmniParser!
        dark_modal = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 30, dtype=np.uint8)
        cv2.rectangle(dark_modal, (520, 260), (660, 380), (220, 220, 220), -1)
        obs_dark = engine.observe(dark_modal, mode="fast", draw_grid=False)
        assert obs_dark.signature.is_dark_modal is True
        assert mock_omni.detect.call_count == 2
    finally:
        engine.close()


def test_perception_engine_e2e_cache_signature_verify_and_render(real_perception: PerceptionEngine) -> None:
    font_zh = _load_font(34, cjk=True)
    font_en = _load_font(36, cjk=False)

    img = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), (42, 48, 58))
    draw = ImageDraw.Draw(img)
    # Outer chrome buttons + red dot badge on top-right of button.
    draw.rectangle((40, 24, 240, 84), fill=(70, 80, 95))
    draw.text((70, 36), "终端", fill=(255, 255, 255), font=font_zh)
    draw.rectangle((40, 610, 250, 680), fill=(70, 80, 95))
    draw.text((72, 626), "任务", fill=(255, 255, 255), font=font_zh)
    draw.ellipse((232, 602, 254, 624), fill=(240, 30, 30))  # bright red dot!

    draw.rectangle((960, 590, 1220, 670), fill=(0, 145, 215))
    draw.text((1005, 612), "开始行动", fill=(255, 255, 255), font=font_zh)

    draw.rectangle((960, 24, 1220, 84), fill=(65, 72, 82))
    draw.text((1000, 36), "SQUAD", fill=(255, 255, 255), font=font_en)

    # Center Live2D artwork area.
    draw.ellipse((460, 200, 820, 520), fill=(110, 150, 190))

    frame = _pil_to_bgr(img)
    obs1 = real_perception.observe(frame, mode="full", draw_grid=True)
    assert obs1.annotated_jpeg is not None and len(obs1.annotated_jpeg) > 1000
    assert real_perception.latest_annotated_jpeg() == obs1.annotated_jpeg

    # Verify JPEG is valid and renders at configured size (960x540).
    decoded = Image.open(BytesIO(obs1.annotated_jpeg))
    assert decoded.format == "JPEG"
    assert decoded.size == (960, 540)

    start_mark = next((m for m in obs1.marks if "开始行动" in m.text), None)
    assert start_mark is not None, [m.text for m in obs1.marks]
    task_mark = next((m for m in obs1.marks if "任务" in m.text), None)
    assert task_mark is not None
    assert task_mark.has_red_dot is True

    # Perceptual frame cache hit must be <10ms on identical / tiny-noise frame!
    tiny_noise_frame = np.clip(frame.astype(np.int16), 0, 255).astype(np.uint8)
    t0 = time.perf_counter()
    obs_cached = real_perception.observe(tiny_noise_frame, mode="full", draw_grid=True)
    cache_ms = (time.perf_counter() - t0) * 1000
    assert obs_cached.timings_ms.get("cache_hit") == 1
    assert cache_ms < 10.0, f"Cache hit took {cache_ms:.2f}ms (budget <10ms)"

    # Exhausted key propagates cleanly even on cached frame!
    ex_key = mark_key(start_mark, obs1.marks)
    obs_ex = real_perception.observe(frame, mode="full", draw_grid=True, exhausted_keys={ex_key})
    start_ex = next(m for m in obs_ex.marks if m.id == start_mark.id)
    assert start_ex.exhausted is True

    # Resilient signature_similarity:
    # (a) Completely change Live2D center art -> similarity MUST stay >= 0.80!
    frame_live2d = frame.copy()
    cv2.rectangle(frame_live2d, (380, 210), (900, 510), (220, 80, 140), -1)
    cv2.circle(frame_live2d, (640, 360), 120, (30, 240, 200), -1)
    obs_live2d = real_perception.observe(frame_live2d, mode="fast", draw_grid=False)
    sim_live2d = signature_similarity(obs1.signature, obs_live2d.signature)
    assert sim_live2d >= 0.80, f"Live2D center change broke similarity: {sim_live2d}"

    # (b) 1 OCR word flickers -> similarity MUST stay >= 0.80!
    flickered_tokens = list(obs1.signature.stable_tokens)
    flickered_tokens[0] = "flickered_word"
    sig_flicker = obs1.signature.model_copy(update={"stable_tokens": flickered_tokens})
    sim_flicker = signature_similarity(obs1.signature, sig_flicker)
    assert sim_flicker >= 0.80, f"Single OCR word flicker broke similarity: {sim_flicker}"

    # (c) Completely different page -> similarity drops low!
    other_sig = PageSignature(
        dhash="ffffffffffffffff" if obs1.signature.dhash != "ffffffffffffffff" else "0000000000000000",
        stable_tokens=["商店", "采购中心", "组合包"],
        median_gray=140.0,
        is_dark_modal=False,
        is_loading=False,
    )
    assert signature_similarity(obs1.signature, other_sig) < 0.50

    # Fast verify_mark_local (<80ms) on unchanged text mark and slightly shifted icon mark!
    t_v0 = time.perf_counter()
    matched, xy, conf = real_perception.verify_mark_local(frame, start_mark, reference_frame=frame)
    v_ms = (time.perf_counter() - t_v0) * 1000
    assert matched is True
    assert conf >= 0.55
    assert v_ms < 80.0, f"verify_mark_local took {v_ms:.1f}ms (budget <80ms)"

    # Verify shifted pure-icon mark via reference_frame local template match.
    icon_box = (300, 300, 370, 370)
    ref_icon = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 40, dtype=np.uint8)
    cv2.circle(ref_icon, (335, 335), 24, (50, 210, 250), -1)
    cv2.line(ref_icon, (323, 335), (347, 335), (20, 20, 20), 4)
    shifted_icon = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 40, dtype=np.uint8)
    cv2.circle(shifted_icon, (347, 341), 24, (50, 210, 250), -1)  # shifted (+12, +6)
    cv2.line(shifted_icon, (335, 341), (359, 341), (20, 20, 20), 4)
    icon_mark = UIMark(id=9, kind="icon", text="", box=icon_box, cx=335, cy=335, confidence=0.9, source="omniparser")

    t_v1 = time.perf_counter()
    ok_shift, (tx, ty), score_shift = real_perception.verify_mark_local(shifted_icon, icon_mark, reference_frame=ref_icon)
    v_shift_ms = (time.perf_counter() - t_v1) * 1000
    assert ok_shift is True
    assert score_shift >= 0.85
    assert abs(tx - 347) <= 3 and abs(ty - 341) <= 3
    assert v_shift_ms < 40.0

    # Verify changed/wiped mark returns matched=False.
    wiped = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 40, dtype=np.uint8)
    ok_wiped, _, _ = real_perception.verify_mark_local(wiped, start_mark, reference_frame=frame)
    assert ok_wiped is False


# ============================================================================
# 5. BattleHUDParser tests (<100ms latency, modal obstruction, hand slots)
# ============================================================================


def _make_battle_frame(
    *,
    dp: str = "24",
    enemies: str = "12/35",
    hp: str = "3",
    speed_label: str = "2X",
    paused_banner: bool = False,
) -> np.ndarray:
    img = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), (78, 92, 86))
    draw = ImageDraw.Draw(img)
    font_num = _load_font(38, cjk=False)
    font_small = _load_font(30, cjk=False)
    font_zh = _load_font(36, cjk=True)

    # Top HUD dark strip.
    draw.rectangle((415, 0, 865, 56), fill=(24, 28, 34))
    draw.text((470, 6), enemies, fill=(255, 255, 255), font=font_num)
    draw.text((730, 6), hp, fill=(255, 255, 255), font=font_num)

    # Speed 2x button (orange tinted when 2x).
    speed_bg = (225, 130, 20) if speed_label == "2X" else (55, 62, 70)
    draw.rectangle((1060, 20, 1135, 82), fill=speed_bg)
    draw.text((1074, 34), speed_label, fill=(255, 255, 255), font=font_small)

    # Pause button.
    draw.rectangle((1148, 20, 1218, 82), fill=(55, 62, 70))
    draw.rectangle((1170, 34, 1178, 68), fill=(245, 245, 245))
    draw.rectangle((1188, 34, 1196, 68), fill=(245, 245, 245))

    # DP badge (bottom-right above hand bar).
    draw.rectangle((1206, 486, 1274, 546), fill=(22, 26, 32))
    draw.text((1216, 494), dp, fill=(255, 255, 255), font=font_num)

    if paused_banner:
        draw.rectangle((480, 135, 800, 205), fill=(24, 28, 34))
        draw.text((575, 150), "已暂停", fill=(255, 255, 255), font=font_zh)

    return _pil_to_bgr(img)


def test_battle_hud_parser_free_combat_speed_and_outcomes(real_ocr: PPOCREngine) -> None:
    parser = BattleHUDParser(ocr=real_ocr)

    # Warm up once, then measure live HUD parsing latency (<100ms).
    battle = _make_battle_frame(dp="24", enemies="12/35", hp="3", speed_label="2X")
    parser.parse_hud(battle)

    t0 = time.perf_counter()
    hud = parser.parse_hud(battle)
    dt_ms = (time.perf_counter() - t0) * 1000
    assert dt_ms < 100.0, f"parse_hud took {dt_ms:.1f}ms (budget <100ms)"
    assert hud.sub_state == BattleSubState.FREE_COMBAT
    assert hud.dp == 24
    assert hud.hp == 3
    assert hud.enemies_total == 35
    assert hud.enemies_left == 23  # 35 - 12 killed
    assert hud.speed_2x is True
    assert hud.paused is False

    # Paused combat stays FREE_COMBAT with paused=True.
    paused_frame = _make_battle_frame(paused_banner=True)
    hud_paused = parser.parse_hud(paused_frame)
    assert hud_paused.paused is True
    assert hud_paused.sub_state == BattleSubState.FREE_COMBAT

    # Victory banner.
    vic = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), (25, 28, 34))
    draw_v = ImageDraw.Draw(vic)
    draw_v.rectangle((90, 300, 620, 410), fill=(18, 22, 28))
    draw_v.text((160, 330), "行动完成", fill=(255, 255, 255), font=_load_font(44, cjk=True))
    hud_vic = parser.parse_hud(_pil_to_bgr(vic))
    assert hud_vic.sub_state == BattleSubState.VICTORY

    # Defeat banner.
    defeat = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), (25, 22, 24))
    draw_d = ImageDraw.Draw(defeat)
    draw_d.rectangle((360, 300, 920, 410), fill=(90, 20, 24))
    draw_d.text((530, 330), "行动失败", fill=(255, 255, 255), font=_load_font(44, cjk=True))
    hud_def = parser.parse_hud(_pil_to_bgr(defeat))
    assert hud_def.sub_state == BattleSubState.DEFEAT


def test_battle_hud_parser_detects_modal_and_dialogue_obstruction(real_ocr: PPOCREngine) -> None:
    parser = BattleHUDParser(ocr=real_ocr)
    font_zh = _load_font(34, cjk=True)

    # Case 1: Dimmed tutorial spotlight modal during battle.
    modal = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 26, dtype=np.uint8)
    cv2.rectangle(modal, (480, 260), (640, 400), (210, 200, 190), -1)
    cv2.rectangle(modal, (480, 260), (640, 400), (255, 220, 40), 4)
    hud_modal = parser.parse_hud(modal)
    assert hud_modal.sub_state == BattleSubState.MODAL_OBSTRUCTED
    assert hud_modal.modal_reason != ""

    # Lower-left real Arknights victory banner (y=380..465) and tight skip beside 1X.
    vic_low = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), (25, 28, 34))
    draw_vl = ImageDraw.Draw(vic_low)
    draw_vl.rectangle((60, 380, 560, 468), fill=(18, 22, 28))
    draw_vl.text((120, 398), "行动结束", fill=(255, 255, 255), font=_load_font(42, cjk=True))
    assert parser.parse_hud(_pil_to_bgr(vic_low)).sub_state == BattleSubState.VICTORY

    # Defeat refund screen showing "行动结束" banner alongside "理智返还 6" MUST classify as DEFEAT!
    defeat_refund = vic_low.copy()
    draw_dr = ImageDraw.Draw(defeat_refund)
    draw_dr.rectangle((60, 480, 560, 560), fill=(32, 24, 28))
    draw_dr.text((120, 495), "理智返还 6", fill=(255, 255, 255), font=_load_font(34, cjk=True))
    assert parser.parse_hud(_pil_to_bgr(defeat_refund)).sub_state == BattleSubState.DEFEAT

    # Dark combat map with active DP=36 + unpaused || glyph + amber ring must stay FREE_COMBAT!
    dark_combat = _make_battle_frame(dp="36", enemies="0/1", hp="1", speed_label="1X")
    dark_combat = (dark_combat.astype(np.float32) * 0.45).astype(np.uint8)
    # Restore crisp bright top HUD & unpaused || bars & DP=36 on darkened map.
    dark_combat[0:56, 415:865] = _make_battle_frame(dp="36", enemies="0/1", hp="1", speed_label="1X")[0:56, 415:865]
    dark_combat[16:86, 1165:1235] = _make_battle_frame(dp="36", enemies="0/1", hp="1", speed_label="1X")[16:86, 1165:1235]
    dark_combat[482:548, 1205:1276] = _make_battle_frame(dp="36", enemies="0/1", hp="1", speed_label="1X")[482:548, 1205:1276]
    # Draw glowing amber tutorial circle in the middle (like TR-7 enemy preview ring during live fight).
    cv2.circle(dark_combat, (900, 260), 65, (40, 210, 255), 5)
    hud_dark_live = parser.parse_hud(dark_combat)
    assert hud_dark_live.sub_state == BattleSubState.FREE_COMBAT

    # Top-right skip button next to 1X reliably triggers MODAL_OBSTRUCTED with "跳过".
    skip_frame = _make_battle_frame(dp="36", enemies="0/1", hp="1", speed_label="1X")
    skip_pil = Image.fromarray(skip_frame[:, :, ::-1])
    draw_sk = ImageDraw.Draw(skip_pil)
    draw_sk.rectangle((1140, 22, 1262, 76), fill=(24, 28, 34))
    draw_sk.text((1154, 30), "跳过", fill=(255, 255, 255), font=font_zh)
    hud_skip = parser.parse_hud(_pil_to_bgr(skip_pil))
    assert hud_skip.sub_state == BattleSubState.MODAL_OBSTRUCTED
    assert "跳过" in hud_skip.modal_reason

    # Case 2: Bottom semi-transparent dialogue bar with narrative text on battle screen.
    dlg_img = Image.fromarray(_make_battle_frame()[:, :, ::-1])
    draw = ImageDraw.Draw(dlg_img)
    draw.rectangle((100, 540, 1180, 712), fill=(18, 22, 28))
    draw.text((260, 600), "点击高亮区域部署干员", fill=(245, 245, 245), font=font_zh)
    hud_dlg = parser.parse_hud(_pil_to_bgr(dlg_img))
    assert hud_dlg.sub_state == BattleSubState.MODAL_OBSTRUCTED
    assert hud_dlg.modal_reason != ""


def test_battle_hud_scan_hand_slots_and_unknown_affordability_invariant(real_ocr: PPOCREngine) -> None:
    parser = BattleHUDParser(ocr=real_ocr)
    img = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), (20, 24, 28))
    draw = ImageDraw.Draw(img)
    font_cost = _load_font(28, cjk=False)

    # Populate 3 cards right-to-left using calibrated 1280x720 geometry:
    # right-most center x=1222, stride=118 (1222, 1104, 986), card width=114, y=586..718.
    # Slot A (x=1165..1279): cost "11" (affordable at dp=15)
    # Slot B (x=1047..1161): cost "22" (unaffordable at dp=15)
    # Slot C (x=929..1043): scrambled/unreadable cost badge (cost MUST be None -> affordable MUST be None!)
    card_specs = [
        (1165, 1279, (55, 130, 205), "11"),
        (1047, 1161, (185, 85, 70), "22"),
        (929, 1043, (75, 165, 95), None),
    ]
    for x1, x2, body_color, cost_text in card_specs:
        draw.rectangle((x1 + 2, 586, x2 - 2, 718), fill=body_color)
        # Portrait pattern so visual energy clearly indicates a populated card.
        draw.ellipse((x1 + 22, 636, x2 - 22, 710), fill=(240, 230, 210))
        draw.rectangle((x1 + 36, 660, x2 - 36, 698), fill=(35, 45, 65))
        if cost_text is not None:
            draw.rectangle((x2 - 52, 588, x2 - 2, 636), fill=(18, 20, 24))
            draw.text((x2 - 44, 596), cost_text, fill=(255, 255, 255), font=font_cost)
        else:
            # Blank dark badge with no readable digits.
            draw.rectangle((x2 - 52, 588, x2 - 2, 636), fill=(28, 30, 34))

    frame = _pil_to_bgr(img)
    slots = parser.scan_hand_slots(frame, dp=15)
    assert [s.slot for s in slots] == ["A", "B", "C"]
    assert [s.cx for s in slots] == [1222, 1104, 986]
    assert [s.box for s in slots] == [
        (1165, 586, 1279, 718),
        (1047, 586, 1161, 718),
        (929, 586, 1043, 718),
    ]
    assert slots[0].cost == 11 and slots[0].affordable is True
    assert slots[1].cost == 22 and slots[1].affordable is False
    # CRITICAL INVARIANT: unreadable cost -> affordable MUST be None (NEVER True!).
    assert slots[2].cost is None
    assert slots[2].affordable is None
    assert all(len(s.signature) == 16 for s in slots)

    # CRITICAL INVARIANT: when dp is None, ALL slots MUST report affordable=None!
    slots_no_dp = parser.scan_hand_slots(frame, dp=None)
    assert len(slots_no_dp) == 3
    assert all(s.affordable is None for s in slots_no_dp)


def test_battle_hud_detect_ready_skills() -> None:
    parser = BattleHUDParser(ocr=PPOCREngine())
    frame = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 45, dtype=np.uint8)
    # Place compact bright orange/gold skill badge above (540, 350) -> y=240..276, x=520..556
    cv2.rectangle(frame, (520, 240), (556, 276), (20, 185, 250), -1)
    cv2.rectangle(frame, (528, 248), (548, 268), (110, 245, 255), -1)
    ready = parser.detect_ready_skills(frame, {"2,3": (540, 350), "3,2": (630, 240)})
    assert ready == ["2,3"]
    assert parser.detect_ready_skills(np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 45, dtype=np.uint8), {"2,3": (540, 350)}) == []


# ============================================================================
# 6. Additional edge-case & contract invariants
# ============================================================================


def test_ocr_number_cleanup_and_fragment_merging(real_ocr: PPOCREngine) -> None:
    assert _clean_number_text("28") == "28"
    assert _clean_number_text("1O") == "10"
    assert _clean_number_text("DP: 28") == "28"
    assert _clean_number_text("l5") == "15"
    assert _clean_number_text("abc") == ""

    # Grayscale & BGRA inputs work cleanly in recognize_crop.
    font = _load_font(40, cjk=False)
    canvas = Image.new("RGB", (140, 60), (20, 22, 26))
    ImageDraw.Draw(canvas).text((30, 8), "75", fill=(255, 255, 255), font=font)
    bgr = _pil_to_bgr(canvas)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    assert real_ocr.recognize_crop(gray, is_number=True)[0] == "75"
    assert real_ocr.recognize_crop(bgra, is_number=True)[0] == "75"

    # Adjacent tight fragments merge; distant separate buttons stay split.
    items = [
        {"text": "开始", "box": (100, 100, 160, 136), "cx": 130, "cy": 118, "confidence": 0.98},
        {"text": "行动", "box": (166, 101, 226, 137), "cx": 196, "cy": 119, "confidence": 0.96},
        {"text": "取消", "box": (420, 100, 480, 136), "cx": 450, "cy": 118, "confidence": 0.97},
    ]
    merged = _merge_line_fragments(items)
    assert [m["text"] for m in merged] == ["开始行动", "取消"]


def test_perception_engine_dimmed_loading_and_local_ocr_only_verify(real_perception: PerceptionEngine) -> None:
    # 1. Pure-black loading screen -> is_loading=True and no spurious marks.
    black = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 4, dtype=np.uint8)
    obs_black = real_perception.observe(black, mode="fast")
    assert obs_black.signature.is_loading is True
    assert obs_black.marks == []

    # 2. Dimmed grey-locked button ("未解锁") -> dimmed=True; verify_mark_local without reference_frame.
    font_zh = _load_font(34, cjk=True)
    img = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), (180, 185, 192))
    draw = ImageDraw.Draw(img)
    draw.rectangle((480, 300, 740, 380), fill=(95, 96, 98))
    draw.text((540, 322), "未解锁", fill=(150, 152, 154), font=font_zh)
    frame = _pil_to_bgr(img)
    obs = real_perception.observe(frame, mode="full")
    locked = next((m for m in obs.marks if "未解锁" in m.text), None)
    assert locked is not None
    assert locked.dimmed is True

    t0 = time.perf_counter()
    ok, xy, score = real_perception.verify_mark_local(frame, locked, reference_frame=None)
    assert ok is True
    assert score >= 0.55
    assert xy == (locked.cx, locked.cy)
    assert (time.perf_counter() - t0) * 1000 < 40.0


def test_battle_hud_zero_full_frame_ocr_skip_and_non_battle(real_ocr: PPOCREngine) -> None:
    # Strict contract guarantee: BattleHUDParser NEVER calls full-frame detect_and_recognize!
    spy_ocr = create_autospec(PPOCREngine, instance=True)
    spy_ocr.ready = True
    spy_ocr.recognize_crop.side_effect = real_ocr.recognize_crop
    parser = BattleHUDParser(ocr=spy_ocr)

    # Top-right "跳过" button obstructs battle -> MODAL_OBSTRUCTED.
    skip_frame = Image.fromarray(_make_battle_frame()[:, :, ::-1])
    draw = ImageDraw.Draw(skip_frame)
    draw.rectangle((1110, 16, 1255, 80), fill=(25, 28, 34))
    draw.text((1142, 30), "跳过", fill=(255, 255, 255), font=_load_font(34, cjk=True))
    hud_skip = parser.parse_hud(_pil_to_bgr(skip_frame))
    assert hud_skip.sub_state == BattleSubState.MODAL_OBSTRUCTED
    assert "跳过" in hud_skip.modal_reason

    # English MISSION ACCOMPLISHED victory banner.
    vic_en = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), (25, 28, 34))
    d_en = ImageDraw.Draw(vic_en)
    d_en.rectangle((90, 300, 720, 410), fill=(18, 22, 28))
    d_en.text((115, 336), "MISSION ACCOMPLISHED", fill=(255, 255, 255), font=_load_font(38, cjk=False))
    assert parser.parse_hud(_pil_to_bgr(vic_en)).sub_state == BattleSubState.VICTORY

    # Bright plain non-battle screen -> NON_BATTLE.
    lobby = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 185, dtype=np.uint8)
    assert parser.parse_hud(lobby).sub_state == BattleSubState.NON_BATTLE

    # Confirm detect_and_recognize was NEVER invoked by parse_hud or scan_hand_slots!
    parser.scan_hand_slots(lobby, dp=10)
    assert spy_ocr.detect_and_recognize.call_count == 0


def test_shadowed_battlefield_is_free_combat_and_deep_dimmed_spotlight_stays_modal(real_ocr: PPOCREngine) -> None:
    """Regression: shadowed maps (~0.55 dark_ratio, ~80 median_gray) MUST NOT false-positive as MODAL_OBSTRUCTED."""
    from ak_v3.perception.spotlight import analyze_frame_lighting

    parser = BattleHUDParser(ocr=real_ocr)
    font_num = _load_font(38, cjk=False)
    font_small = _load_font(30, cjk=False)

    # Build a shadowed battlefield (dark_ratio ~ 0.48, median_gray ~ 84) with sunlit highground tiles,
    # real calibrated Pause || icon at (1200, 48), settings gear at top-left, DP=30, enemies=0/40, HP=15.
    img = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), (84, 88, 82))
    draw = ImageDraw.Draw(img)
    # Shadowed regions covering ~48% of frame (gray ~ 48 < 70) while sunlit ground keeps median_gray ~ 85.
    draw.rectangle((0, 0, SCREEN_WIDTH, 355), fill=(46, 50, 48))
    # Sunlit highground tiles (bright neutral islands that previously caused spotlight false positives!).
    for tx, ty in ((260, 220), (420, 220), (580, 220), (740, 220)):
        draw.rectangle((tx, ty, tx + 92, ty + 78), fill=(195, 198, 188))
    # Top-left settings gear icon (bright neutral icon on dark bg).
    draw.ellipse((32, 24, 82, 74), fill=(215, 218, 222))
    draw.ellipse((46, 38, 68, 60), fill=(46, 50, 48))
    # Top HUD strip: enemies=0/40, HP=15.
    draw.rectangle((415, 0, 865, 56), fill=(24, 28, 34))
    draw.text((470, 6), "0/40", fill=(255, 255, 255), font=font_num)
    draw.text((730, 6), "15", fill=(255, 255, 255), font=font_num)
    # Speed button & calibrated Pause || icon centered at (1200, 48).
    draw.rectangle((1060, 20, 1135, 82), fill=(55, 62, 70))
    draw.text((1074, 34), "1X", fill=(255, 255, 255), font=font_small)
    draw.rectangle((1168, 18, 1232, 82), fill=(48, 52, 58))
    draw.rectangle((1186, 32, 1195, 66), fill=(245, 245, 245))
    draw.rectangle((1205, 32, 1214, 66), fill=(245, 245, 245))
    # DP badge: 30.
    draw.rectangle((1206, 486, 1274, 546), fill=(22, 26, 32))
    draw.text((1216, 494), "30", fill=(255, 255, 255), font=font_num)

    shadowed = _pil_to_bgr(img)
    stats, _ = analyze_frame_lighting(shadowed)
    assert 0.45 <= stats.dark_ratio <= 0.65, stats
    assert 70.0 <= stats.median_gray <= 105.0, stats

    _, has_spot, spot_boxes = detect_spotlights_and_modals(shadowed)
    assert has_spot is False, f"Unexpected spotlight false positive on shadowed map: {spot_boxes}"
    assert spot_boxes == []

    hud = parser.parse_hud(shadowed)
    assert hud.sub_state == BattleSubState.FREE_COMBAT, hud
    assert hud.dp == 30
    assert hud.enemies_total == 40
    assert hud.enemies_left == 40
    assert hud.hp == 15
    assert hud.paused is False

    # Even a heavily shadowed night battlefield (dark_ratio ~ 0.56, median_gray ~ 66) stays FREE_COMBAT!
    night_img = img.copy()
    night_draw = ImageDraw.Draw(night_img)
    night_draw.rectangle((0, 355, SCREEN_WIDTH, 420), fill=(64, 66, 65))
    night_bgr = _pil_to_bgr(night_img)
    night_stats, _ = analyze_frame_lighting(night_bgr)
    assert 0.52 <= night_stats.dark_ratio <= 0.65, night_stats
    assert detect_spotlights_and_modals(night_bgr)[1] is False
    assert parser.parse_hud(night_bgr).sub_state == BattleSubState.FREE_COMBAT

    # Even if a non-blocking glowing cyan tutorial ring exists on a live battle screen,
    # active HUD + non-deep-dimmed lighting keeps sub_state == FREE_COMBAT while exposing spotlight boxes!
    with_ring = shadowed.copy()
    cv2.rectangle(with_ring, (520, 310), (650, 440), (255, 235, 20), 6)
    _, has_ring, ring_boxes = detect_spotlights_and_modals(with_ring)
    assert has_ring is True and len(ring_boxes) >= 1
    hud_ring = parser.parse_hud(with_ring)
    assert hud_ring.sub_state == BattleSubState.FREE_COMBAT

    # Genuine deeply dimmed tutorial spotlight (dark_ratio > 0.72, median_gray < 50) STILL triggers
    # spotlight detection AND MODAL_OBSTRUCTED even if battle HUD numbers peek through!
    dim_img = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), (28, 30, 34))
    dim_draw = ImageDraw.Draw(dim_img)
    dim_draw.rectangle((415, 0, 865, 56), fill=(20, 22, 26))
    dim_draw.text((470, 6), "0/40", fill=(240, 240, 240), font=font_num)
    dim_draw.text((730, 6), "15", fill=(240, 240, 240), font=font_num)
    dim_draw.rectangle((1206, 486, 1274, 546), fill=(20, 22, 26))
    dim_draw.text((1216, 494), "30", fill=(240, 240, 240), font=font_num)
    # Bright tutorial spotlight cutout island.
    dim_draw.rectangle((500, 250, 660, 400), fill=(205, 200, 195), outline=(40, 220, 255), width=4)

    dimmed_modal = _pil_to_bgr(dim_img)
    dim_stats, _ = analyze_frame_lighting(dimmed_modal)
    assert dim_stats.dark_ratio > 0.72 and dim_stats.median_gray < 50.0
    _, dim_has_spot, dim_boxes = detect_spotlights_and_modals(dimmed_modal)
    assert dim_has_spot is True and len(dim_boxes) >= 1
    hud_dim = parser.parse_hud(dimmed_modal)
    assert hud_dim.sub_state == BattleSubState.MODAL_OBSTRUCTED
    assert hud_dim.modal_reason != ""


def test_battle_hud_pause_visual_play_triangle_and_dimmed_center_glyph(real_ocr: PPOCREngine) -> None:
    """Verify calibrated _PAUSE_BTN_ROI detects play triangle & center pause glyph without || false positives."""
    parser = BattleHUDParser(ocr=real_ocr)
    base = _make_battle_frame(dp="24", enemies="5/20", hp="10", speed_label="1X")

    # 1. Calibrated active || two-bar icon at (1200, 48) -> paused=False.
    active_img = Image.fromarray(base[:, :, ::-1])
    d_act = ImageDraw.Draw(active_img)
    d_act.rectangle((1140, 16, 1240, 90), fill=(55, 62, 70))
    d_act.rectangle((1186, 32, 1195, 66), fill=(245, 245, 245))
    d_act.rectangle((1205, 32, 1214, 66), fill=(245, 245, 245))
    hud_active = parser.parse_hud(_pil_to_bgr(active_img))
    assert hud_active.sub_state == BattleSubState.FREE_COMBAT
    assert hud_active.paused is False

    # 2. Bright white play triangle ▶ centered at (1200, 48) -> paused=True.
    tri_img = Image.fromarray(base[:, :, ::-1])
    d_tri = ImageDraw.Draw(tri_img)
    d_tri.rectangle((1140, 16, 1240, 90), fill=(48, 52, 58))
    d_tri.polygon([(1188, 34), (1188, 66), (1216, 50)], fill=(248, 248, 248))
    hud_tri = parser.parse_hud(_pil_to_bgr(tri_img))
    assert hud_tri.sub_state == BattleSubState.FREE_COMBAT
    assert hud_tri.paused is True

    # 3. Dimmed screen with large center || pause glyph (and no unpaused || icon) -> paused=True.
    dim_paused = (base.astype(np.float32) * 0.65).astype(np.uint8)
    cv2.rectangle(dim_paused, (1140, 16), (1240, 90), (45, 48, 52), -1)
    cv2.rectangle(dim_paused, (606, 305), (628, 415), (235, 235, 235), -1)
    cv2.rectangle(dim_paused, (652, 305), (674, 415), (235, 235, 235), -1)
    hud_center = parser.parse_hud(dim_paused)
    assert hud_center.sub_state == BattleSubState.FREE_COMBAT
    assert hud_center.paused is True


def test_battle_hud_dimmed_paused_screen_with_giant_pause_text_stays_free_combat(real_ocr: PPOCREngine) -> None:
    """Regression: dimmed PAUSE frame with giant white PAUSE letters (even if DP unread) MUST stay FREE_COMBAT."""
    parser = BattleHUDParser(ocr=real_ocr)
    font_pause = _load_font(96, cjk=False)
    font_num = _load_font(38, cjk=False)

    # Dark dimmed battle background (median_gray < 55, dark_ratio > 0.72), DP hidden/unread,
    # top HUD enemies=0/40 HP=15, play triangle ▶ at (1200, 48), giant white PAUSE in center.
    img = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), (34, 38, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle((415, 0, 865, 56), fill=(24, 28, 34))
    draw.text((470, 6), "0/40", fill=(235, 235, 235), font=font_num)
    draw.text((730, 6), "15", fill=(235, 235, 235), font=font_num)
    draw.rectangle((1165, 16, 1235, 86), fill=(44, 48, 54))
    draw.polygon([(1188, 34), (1188, 66), (1216, 50)], fill=(248, 248, 248))
    draw.text((485, 290), "PAUSE", fill=(240, 240, 240), font=font_pause)

    hud = parser.parse_hud(_pil_to_bgr(img))
    assert hud.paused is True
    assert hud.sub_state == BattleSubState.FREE_COMBAT
    assert hud.modal_reason == ""


def test_battle_hud_non_battle_episode_map_never_reports_paused(real_ocr: PPOCREngine) -> None:
    """Regression: non-battle Episode map screen (even with bright top-right pixels) MUST stay NON_BATTLE and paused=False."""
    parser = BattleHUDParser(ocr=real_ocr)
    font_zh = _load_font(28, cjk=True)
    img = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), (115, 78, 52))
    draw = ImageDraw.Draw(img)
    # Episode map elements: back button top-left, stage node in middle, episode card bottom-right,
    # plus a bright white shape in top-right (1188..1216) that previously fooled _detect_pause_visual!
    draw.rectangle((20, 20, 120, 68), fill=(62, 66, 70))
    draw.text((40, 28), "<", fill=(235, 235, 235), font=font_zh)
    draw.rectangle((560, 310, 710, 365), fill=(225, 225, 225))
    draw.text((615, 322), "0-8", fill=(30, 30, 30), font=font_zh)
    draw.polygon([(1188, 34), (1188, 66), (1216, 50)], fill=(248, 248, 248))

    hud = parser.parse_hud(_pil_to_bgr(img))
    assert hud.paused is False
    assert hud.sub_state == BattleSubState.NON_BATTLE


def test_battle_hud_hand_card_class_icon_detection(tmp_path: Path, real_ocr: PPOCREngine) -> None:
    """Detect hand card class icon from BattleOperRole templates without altering slot geometry."""
    role_dir = tmp_path / "template" / "Battle" / "OperRole"
    role_dir.mkdir(parents=True)

    # Create distinct 24x29 BGR synthetic templates for Warrior & Sniper.
    warrior_tpl = np.full((24, 29, 3), 25, dtype=np.uint8)
    cv2.line(warrior_tpl, (4, 20), (24, 4), (0, 210, 255), 3)
    cv2.rectangle(warrior_tpl, (18, 16), (25, 22), (0, 140, 255), -1)

    sniper_tpl = np.full((24, 29, 3), 25, dtype=np.uint8)
    cv2.circle(sniper_tpl, (14, 12), 8, (255, 190, 40), 2)
    cv2.line(sniper_tpl, (14, 2), (14, 22), (255, 255, 255), 1)

    cv2.imwrite(str(role_dir / "BattleOperRoleWarrior.png"), warrior_tpl)
    cv2.imwrite(str(role_dir / "BattleOperRoleSniper.png"), sniper_tpl)

    frame = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), (30, 35, 40), dtype=np.uint8)
    centers = [1222, 1104, 986]
    half_w = 57
    # Populate 3 cards at exact calibrated centers (1222, 1104, 986)
    for idx, cx in enumerate(centers):
        x1, y1, x2, y2 = cx - half_w, 586, cx + half_w, 718
        cv2.rectangle(frame, (x1 + 10, 620), (x2 - 10, 710), (70 + idx * 35, 120, 190 - idx * 30), -1)
        cv2.circle(frame, (cx, 668), 22, (235, 225, 210), 3)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (220, 220, 220), 1)

    # Stamp Warrior on slot A (1222), Sniper on slot B (1104), nothing matching on slot C (986)
    frame[590:614, (centers[0] - half_w + 4):(centers[0] - half_w + 33)] = warrior_tpl
    frame[590:614, (centers[1] - half_w + 4):(centers[1] - half_w + 33)] = sniper_tpl

    parser = BattleHUDParser(ocr=real_ocr, maa_resource_dir=tmp_path)
    slots = parser.scan_hand_slots(frame, dp=None)
    assert [s.cx for s in slots] == [1222, 1104, 986]
    assert all(s.affordable is None for s in slots)
    assert slots[0].profession == "近卫" and slots[0].placement == "melee"
    assert slots[1].profession == "狙击" and slots[1].placement == "ranged"
    assert slots[2].profession == "" and slots[2].placement == ""





"""Tests for M3 Stage A-Batch 1 fixes (A1/A2/A3/A5-1)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, create_autospec

import numpy as np

from ak_v3.contracts import (
    BattleHUDState,
    BattleSubState,
    DeviceControllerProtocol,
    Direction,
    GuardStatus,
    MaaRunnerProtocol,
    PageSignature,
    PerceptionObservation,
    SafetyCheckResult,
    SafetyGuardProtocol,
    TileProjection,
    UIMark,
)
from ak_v3.device.gestures import deploy_operator
from ak_v3.engines.maa_toolkit import MaaToolkit
from ak_v3.gamedata import GameDataIndex
from ak_v3.guard import DeviceLock

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def _sig() -> PageSignature:
    return PageSignature(dhash="0" * 16, stable_tokens=[])


def _make_toolkit(
    tmp_path: Path,
    *,
    ocr: object = None,
    hud_parser: object = None,
    perception: object = None,
) -> tuple[MaaToolkit, MagicMock, MagicMock]:
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    ctrl.tap.return_value = True
    ctrl.screencap_bgr.return_value = np.full((720, 1280, 3), 50, dtype=np.uint8)

    runner = create_autospec(MaaRunnerProtocol, instance=True)
    runner.run_cli.return_value = (0, "AllTasksCompleted", "")

    guard = create_autospec(SafetyGuardProtocol, instance=True)
    guard.is_halted.return_value = False
    guard.status.return_value = GuardStatus(halted=False)
    guard.check_screen_safety.return_value = SafetyCheckResult(safe=True, category="ok")
    guard.check_action_safety.return_value = SafetyCheckResult(safe=True, category="ok")

    from ak_v3.brain import CoalaMemory

    mem = CoalaMemory(tmp_path / "mem")
    gd = GameDataIndex(DATA_DIR)
    maa_cfg = tmp_path / "maa" / "config"
    maa_cfg.mkdir(parents=True, exist_ok=True)
    tk = MaaToolkit(
        ctrl=ctrl,
        runner=runner,
        gamedata=gd,
        memory=mem,
        guard=guard,
        device_lock=DeviceLock(tmp_path / "device.lock"),
        maa_config_dir=maa_cfg,
        sleep_fn=lambda _s: None,
        ocr=ocr,
        hud_parser=hud_parser,
        perception=perception,
    )
    return tk, ctrl, runner


def test_a1_stage_detail_accepts_btn_start_action_and_real_scene_confidence(tmp_path: Path) -> None:
    tk, _, _ = _make_toolkit(tmp_path)
    obs = PerceptionObservation(
        timestamp=1.0,
        mode="fast",
        scene="STAGE_DETAIL",
        scene_confidence=0.95,
        marks=[
            UIMark(id=1, kind="button", text="", ui_class="btn_start_action", box=(1050, 600, 1220, 670), cx=1135, cy=635),
            UIMark(id=2, kind="text", text="狂奔", box=(900, 110, 990, 150), cx=945, cy=130),
        ],
        ocr_lines=["OPERATION", "N1-3", "狂奔", "消耗理智 6"],
        signature=_sig(),
    )
    detail = tk._inspect_stage_detail_from_obs(obs, frame=None, expected_stage="1-3")
    assert detail["has_start"] is True
    assert detail["is_squad_screen"] is False
    assert detail["matches_expected"] is True
    assert detail["mismatch"] is False
    assert detail["drawer_stage"] == "1-3"


def test_a2_stage_node_cropped_ocr_finds_node_and_skips_detail_header(tmp_path: Path) -> None:
    ocr = MagicMock()
    ocr.ready = True
    # Return empty for header node, valid bleed "N1-3" for map node
    ocr.detect_and_recognize.side_effect = [
        [{"text": "1-2"}],
        [{"text": "N1-3"}],
    ]
    perc = MagicMock()
    obs = PerceptionObservation(
        timestamp=1.0,
        mode="fast",
        scene="STAGE_MAP",
        scene_confidence=0.92,
        marks=[
            # Inside detail header -> must be excluded when exclude_detail_header=True
            UIMark(id=1, kind="button", text="", ui_class="stage_node_selected", box=(800, 80, 910, 140), cx=855, cy=110),
            # Other stage node on map
            UIMark(id=2, kind="button", text="", ui_class="stage_node", box=(320, 380, 420, 440), cx=370, cy=410),
            # Target 1-3 node on map (full-frame OCR missed its italic text!)
            UIMark(id=3, kind="button", text="", ui_class="stage_node", box=(600, 420, 700, 480), cx=650, cy=450),
        ],
        ocr_lines=[],
        signature=_sig(),
    )
    perc.observe.return_value = obs
    tk, _, _ = _make_toolkit(tmp_path, ocr=ocr, perception=perc)
    frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
    xy = tk._scan_stage_xy_on_frame(frame, "1-3", exclude_detail_header=True)
    assert xy == (650, 450)
    assert ocr.detect_and_recognize.call_count == 2


def test_a3_real_scene_confidence_and_btn_back_respects_formation_flag(tmp_path: Path) -> None:
    # formation=True on SQUAD_PREP -> taps btn_back (80, 40)
    perc = MagicMock()
    squad_obs = PerceptionObservation(
        timestamp=1.0,
        mode="fast",
        scene="SQUAD_PREP",
        scene_confidence=0.90,
        marks=[
            UIMark(id=1, kind="button", text="", ui_class="btn_back", box=(30, 15, 130, 65), cx=80, cy=40, confidence=0.94),
            UIMark(id=2, kind="button", text="", ui_class="btn_start_mission_red", box=(1040, 560, 1230, 660), cx=1135, cy=610),
        ],
        ocr_lines=[],
        signature=_sig(),
    )
    detail_obs = PerceptionObservation(
        timestamp=2.0,
        mode="fast",
        scene="STAGE_DETAIL",
        scene_confidence=0.95,
        marks=[
            UIMark(id=1, kind="text", text="1-3", box=(820, 100, 890, 140), cx=855, cy=120),
            UIMark(id=2, kind="text", text="开始行动", box=(1060, 610, 1200, 660), cx=1130, cy=635),
        ],
        ocr_lines=["1-3", "狂奔", "开始行动"],
        signature=_sig(),
    )
    perc.observe.side_effect = [squad_obs, detail_obs]
    hud_parser = MagicMock()
    hud_parser.parse_hud.return_value = BattleHUDState(sub_state=BattleSubState.VICTORY)
    tk, ctrl, runner = _make_toolkit(tmp_path / "t1", perception=perc, hud_parser=hud_parser)

    job = tmp_path / "job.json"
    job.write_text(
        json.dumps({"stage_name": "main_01-03", "actions": [{"type": "Deploy", "name": "芬", "location": [3, 1]}]}),
        encoding="utf-8",
    )
    res = tk.maa_copilot(str(job), formation=True, auto_navigate=True)
    assert res.ok is True
    ctrl.tap.assert_called_with(80, 40, acquire_lock=False)
    runner.run_cli.assert_called_once()

    # formation=False -> must NOT tap back
    perc2 = MagicMock()
    perc2.observe.return_value = squad_obs
    tk2, ctrl2, runner2 = _make_toolkit(tmp_path / "t2", perception=perc2, hud_parser=hud_parser)
    res2 = tk2.maa_copilot(str(job), formation=False, auto_navigate=False)
    assert res2.ok is True
    ctrl2.tap.assert_not_called()
    runner2.run_cli.assert_called_once()


def test_a5_1_deploy_operator_cancels_dimmed_hover_and_skips_tap_when_verified() -> None:
    tile = TileProjection(
        col=4, row=3, tile_key="tile_road", buildable_type=1, height_type=0, view0=(640, 329), view1=(582, 333)
    )
    card_xy = (1198, 660)
    before = np.full((720, 1280, 3), 100, dtype=np.uint8)
    dimmed_hover = np.full((720, 1280, 3), 55, dtype=np.uint8)
    # Keep patch deltas small so dp_dropped=False & hand/tile_changed=False -> triggers darkened hover cancel!
    # Wait: frame_delta of 100->55 is 45 (>14), so instead keep tile/hand ROI unchanged while background dims!
    dimmed_hover[606:714, 1156:1240] = 100
    dimmed_hover[281:377, 592:688] = 100
    clean_after = before.copy()

    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.swipe.return_value = True
    ctrl.tap.return_value = True
    ctrl.screencap_bgr.side_effect = [before, dimmed_hover, clean_after]

    res, returned_frame = deploy_operator(ctrl, card_xy, tile, Direction.RIGHT, sleep_fn=lambda _s: None)
    assert res.verified is False
    assert res.reason == "deploy_not_confirmed_cancelled_hover"
    ctrl.tap.assert_called_once_with(260, 48)
    assert returned_frame is not None and float(returned_frame.mean()) == 100.0

    # Successful deployment (DP dropped) must NEVER tap cancel!
    ctrl_ok = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl_ok.swipe.return_value = True
    ctrl_ok.screencap_bgr.side_effect = [before, before.copy()]
    dp_vals = iter([20, 10])
    res_ok, _ = deploy_operator(
        ctrl_ok, card_xy, tile, Direction.RIGHT, dp_reader=lambda _f: next(dp_vals), sleep_fn=lambda _s: None
    )
    assert res_ok.verified is True
    ctrl_ok.tap.assert_not_called()

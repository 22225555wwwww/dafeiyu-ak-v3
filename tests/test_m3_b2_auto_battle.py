"""Tests for M3-B2: maa_auto_battle closed loop, defeat-ratio switching, and A1/A3 fixes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec

import numpy as np

from ak_v3.brain import CoalaMemory
from ak_v3.contracts import (
    BattleHUDState,
    BattleSubState,
    DeviceControllerProtocol,
    ErrorCode,
    GuardStatus,
    MaaRunnerProtocol,
    SafetyCheckResult,
    SafetyGuardProtocol,
    ToolResult,
)
from ak_v3.engines.maa_toolkit import MaaToolkit, _extract_stage_codes
from ak_v3.gamedata import GameDataIndex
from ak_v3.guard import DeviceLock

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
TILE_POS_DIR = REPO_ROOT / "tests" / "fixtures" / "tile_pos"
BOX_18_PATH = REPO_ROOT / "tests" / "fixtures" / "dafeiyu_box_18.json"


def _make_toolkit(
    tmp_path: Path,
    *,
    ocr: Any = None,
    hud_parser: Any = None,
    perception: Any = None,
) -> tuple[MaaToolkit, MagicMock, MagicMock, MagicMock, CoalaMemory]:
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

    mem = CoalaMemory(tmp_path / "mem")
    mem.save_box(json.loads(BOX_18_PATH.read_text(encoding="utf-8")))
    gd = GameDataIndex(DATA_DIR, tile_pos_dir=TILE_POS_DIR)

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
    return tk, ctrl, runner, guard, mem


def test_a1_extract_stage_codes_repairs_operation_bleed_and_matches_title(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    assert _extract_stage_codes("OPERATION 1-3", gd) == ["1-3"]
    assert _extract_stage_codes("N1-3", gd) == ["1-3"]
    assert _extract_stage_codes("I0-9", gd) == ["0-9"]
    assert _extract_stage_codes("狂奔", gd) == []

    tk, _, _, _, _ = _make_toolkit(tmp_path)
    # Bleed token "N1-3" + Chinese title "狂奔" passes 1-3 cleanly
    detail_ok = tk._inspect_stage_detail_from_items(
        frame=None,
        ocr_lines=["OPERATION", "N1-3", "狂奔", "开始行动", "消耗理智 6"],
        positioned_items=[("N1-3", 860, 120), ("狂奔", 950, 130), ("开始行动", 1120, 640)],
        expected_stage="1-3",
    )
    assert detail_ok["matches_expected"] is True
    assert detail_ok["mismatch"] is False
    assert detail_ok["drawer_stage"] == "1-3"

    # Chinese title alone (with no conflicting code) also confirms 1-3
    detail_title_only = tk._inspect_stage_detail_from_items(
        frame=None,
        ocr_lines=["狂奔", "开始行动", "消耗理智 6"],
        positioned_items=[("狂奔", 940, 130), ("开始行动", 1120, 640)],
        expected_stage="1-3",
    )
    assert detail_title_only["matches_expected"] is True
    assert detail_title_only["mismatch"] is False

    # Genuine wrong drawer 1-4 while expecting 1-3 still blocks!
    detail_wrong = tk._inspect_stage_detail_from_items(
        frame=None,
        ocr_lines=["1-4", "先兆", "开始行动", "消耗理智 6"],
        positioned_items=[("1-4", 860, 120), ("先兆", 950, 130), ("开始行动", 1120, 640)],
        expected_stage="1-3",
    )
    assert detail_wrong["matches_expected"] is False
    assert detail_wrong["mismatch"] is True
    assert detail_wrong["drawer_stage"] == "1-4"


def test_a3_squad_prep_auto_stepback_before_maa_copilot(tmp_path: Path) -> None:
    perc = MagicMock()
    squad_obs = SimpleNamespace(
        scene="SQUAD_PREP",
        scene_conf=0.92,
        marks=[SimpleNamespace(text="快捷编队", cx=980, cy=90), SimpleNamespace(text="开始行动", cx=1120, cy=610)],
        ocr_lines=["快捷编队", "助战", "开始行动"],
    )
    detail_obs = SimpleNamespace(
        scene="STAGE_DETAIL",
        scene_conf=0.95,
        marks=[
            SimpleNamespace(text="1-3", cx=850, cy=120),
            SimpleNamespace(text="狂奔", cx=940, cy=130),
            SimpleNamespace(text="开始行动", cx=1120, cy=640),
        ],
        ocr_lines=["1-3", "狂奔", "开始行动", "消耗理智 6"],
    )
    perc.observe.side_effect = [squad_obs, detail_obs]
    hud_parser = MagicMock()
    hud_parser.parse_hud.return_value = BattleHUDState(sub_state=BattleSubState.VICTORY)
    tk, ctrl, runner, _, _ = _make_toolkit(tmp_path, perception=perc, hud_parser=hud_parser)

    job_path = tmp_path / "job_13.json"
    job_path.write_text(
        json.dumps({"stage_name": "main_01-03", "actions": [{"type": "Deploy", "name": "芬", "location": [3, 1]}]}),
        encoding="utf-8",
    )

    res = tk.maa_copilot(str(job_path), formation=True, auto_navigate=True)
    assert res.ok is True
    ctrl.tap.assert_called_with(82, 37, acquire_lock=False)
    runner.run_cli.assert_called_once()


def test_watcher_tracks_battle_progress_on_copilot_defeat(tmp_path: Path) -> None:
    ocr = MagicMock()
    ocr.ready = True
    hud_parser = MagicMock()
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(sub_state=BattleSubState.FREE_COMBAT, enemies_left=32, enemies_total=36, hp=10),
        BattleHUDState(sub_state=BattleSubState.FREE_COMBAT, enemies_left=16, enemies_total=36, hp=8),
        BattleHUDState(sub_state=BattleSubState.DEFEAT),
    ]
    tk, _, runner, _, _ = _make_toolkit(tmp_path, ocr=ocr, hud_parser=hud_parser)
    tk._skip_poll_interval_s = 0.005

    def _run_slow(args, timeout_s=600):
        import time as _t
        _t.sleep(0.03)
        return (0, "AllTasksCompleted", "")

    runner.run_cli.side_effect = _run_slow

    job_path = tmp_path / "job_13.json"
    job_path.write_text(
        json.dumps({"stage_name": "main_01-03", "actions": [{"type": "Deploy", "name": "芬", "location": [3, 1]}]}),
        encoding="utf-8",
    )
    res = tk.maa_copilot(str(job_path), formation=True, auto_navigate=False)
    assert res.ok is False
    assert res.data["battle_outcome"] == "defeat"
    bp = res.data["battle_progress"]
    assert bp["max_kills"] == 20
    assert bp["enemies_total"] == 36
    assert abs(bp["kill_ratio"] - (20 / 36)) < 0.01
    assert bp["min_hp"] == 8


def test_maa_auto_battle_happy_path_and_saved_copilot(tmp_path: Path) -> None:
    tk, _, _, _, mem = _make_toolkit(tmp_path)
    calls: list[dict] = []

    def _fake_copilot(target, formation=True, force_replay=False, auto_navigate=True, **_kw):
        calls.append({"target": target, "formation": formation, "auto_navigate": auto_navigate})
        return ToolResult(ok=True, code=ErrorCode.OK, data={"battle_outcome": "victory", "stage_code": "1-3"})

    tk.maa_copilot = MagicMock(side_effect=_fake_copilot)  # type: ignore[method-assign]
    res = tk.maa_auto_battle("1-3")
    assert res.ok is True
    assert len(calls) == 1
    assert calls[0]["formation"] is True
    assert res.data["winning_variant"] == "variant_a_pocket"
    assert str(res.data["saved_copilot"]).endswith(".json")
    assert "关卡 1-3" in res.data["plan_ascii"]
    assert len(mem.list_copilots("1-3")) == 1


def test_maa_auto_battle_switches_variants_by_kill_ratio_attribution(tmp_path: Path) -> None:
    # 1) Early leak (kill_ratio < 0.25) -> switches to variant_b_early_rush and wins
    tk1, ctrl1, _, _, _ = _make_toolkit(tmp_path / "case1")
    seen_targets_1: list[str] = []

    def _early_leak_then_win(target, **_kw):
        seen_targets_1.append(Path(target).name)
        if len(seen_targets_1) == 1:
            return ToolResult(
                ok=False,
                code=ErrorCode.VERIFICATION_FAILED,
                error="defeat",
                data={"battle_outcome": "defeat", "battle_progress": {"kill_ratio": 0.12}},
            )
        return ToolResult(ok=True, code=ErrorCode.OK, data={"battle_outcome": "victory", "stage_code": "1-3"})

    tk1.maa_copilot = MagicMock(side_effect=_early_leak_then_win)  # type: ignore[method-assign]
    res1 = tk1.maa_auto_battle("1-3", max_attempts=2)
    assert res1.ok is True
    assert len(seen_targets_1) == 2
    assert "variant_a_pocket" in seen_targets_1[0]
    assert "variant_b_early_rush" in seen_targets_1[1]
    ctrl1.tap.assert_called_once_with(640, 620, acquire_lock=False)

    # 2) Mid collapse (0.25 <= kill_ratio <= 0.85) -> switches to variant_c_heavy_defense
    tk2, _, _, _, _ = _make_toolkit(tmp_path / "case2")
    seen_targets_2: list[str] = []

    def _mid_collapse_then_win(target, **_kw):
        seen_targets_2.append(Path(target).name)
        if len(seen_targets_2) == 1:
            return ToolResult(
                ok=False,
                code=ErrorCode.VERIFICATION_FAILED,
                error="defeat",
                data={"battle_outcome": "defeat", "battle_progress": {"kill_ratio": 0.55}},
            )
        return ToolResult(ok=True, code=ErrorCode.OK, data={"battle_outcome": "victory", "stage_code": "1-3"})

    tk2.maa_copilot = MagicMock(side_effect=_mid_collapse_then_win)  # type: ignore[method-assign]
    res2 = tk2.maa_auto_battle("1-3", max_attempts=2)
    assert res2.ok is True
    assert "variant_c_heavy_defense" in seen_targets_2[1]

    # 3) Double defeat -> stops after max_attempts=2 and signals suggest_leveling=True
    tk3, _, _, _, _ = _make_toolkit(tmp_path / "case3")
    tk3.maa_copilot = MagicMock(  # type: ignore[method-assign]
        return_value=ToolResult(
            ok=False,
            code=ErrorCode.VERIFICATION_FAILED,
            error="defeat",
            data={"battle_outcome": "defeat", "battle_progress": {"kill_ratio": 0.6}},
        )
    )
    res3 = tk3.maa_auto_battle("1-3", max_attempts=2)
    assert res3.ok is False
    assert res3.data["suggest_leveling"] is True
    assert res3.data["attribution"] == "mid_collapse"
    assert len(res3.data["attempts"]) == 2


def test_maa_auto_battle_prebattle_stop_and_tr7_predefined_dedup(tmp_path: Path) -> None:
    # Pre-battle / nav error should NOT burn extra attempts
    tk, _, _, _, _ = _make_toolkit(tmp_path / "pre")
    tk.maa_copilot = MagicMock(  # type: ignore[method-assign]
        return_value=ToolResult(
            ok=False,
            code=ErrorCode.MAA_FAILED,
            error="未进入关卡",
            data={"battle_outcome": ""},
        )
    )
    res = tk.maa_auto_battle("1-3", max_attempts=3)
    assert res.ok is False
    assert tk.maa_copilot.call_count == 1

    # TR-7 predefined stage deduplicates identical variants and forces formation=False
    tk_tr, _, _, _, _ = _make_toolkit(tmp_path / "tr7")
    tk_tr.maa_navigate = MagicMock(return_value=ToolResult(ok=True, code=ErrorCode.OK, data={}))  # type: ignore[method-assign]
    tk_tr.maa_copilot = MagicMock(  # type: ignore[method-assign]
        return_value=ToolResult(
            ok=False,
            code=ErrorCode.VERIFICATION_FAILED,
            error="defeat",
            data={"battle_outcome": "defeat", "battle_progress": {"kill_ratio": 0.5}},
        )
    )
    res_tr = tk_tr.maa_auto_battle("TR-7", max_attempts=3)
    assert res_tr.ok is False
    # Identical predefined variants deduplicated down to 1 attempt!
    assert tk_tr.maa_copilot.call_count == 1
    assert tk_tr.maa_copilot.call_args.kwargs["formation"] is False


def test_watcher_unpause_guard_taps_on_frozen_pause(tmp_path: Path) -> None:
    import threading

    ocr = MagicMock()
    ocr.ready = True
    tapped = threading.Event()
    hud_parser = MagicMock()
    hud_parser.parse_hud.return_value = BattleHUDState(
        sub_state=BattleSubState.FREE_COMBAT,
        paused=True,
        dp=14,
        enemies_left=36,
        enemies_total=36,
        hp=10,
    )
    tk, ctrl, runner, _, _ = _make_toolkit(tmp_path, ocr=ocr, hud_parser=hud_parser)
    tk._skip_poll_interval_s = 0.005
    tk._pause_stall_s = 0.015

    def _tap_side_effect(x, y, **_kw):
        if (int(x), int(y)) == (1210, 48):
            tapped.set()
        return True

    ctrl.tap.side_effect = _tap_side_effect

    def _wait_for_unpause(_args, timeout_s=600):
        tapped.wait(timeout=1.5)
        return (0, "AllTasksCompleted", "")

    runner.run_cli.side_effect = _wait_for_unpause

    job_path = tmp_path / "job_pause.json"
    job_path.write_text(
        json.dumps({"stage_name": "main_01-03", "actions": [{"type": "Deploy", "name": "芬", "location": [3, 1]}]}),
        encoding="utf-8",
    )
    res = tk.maa_copilot(str(job_path), formation=True, auto_navigate=False)
    assert res.ok is False
    assert tapped.is_set() is True
    assert ctrl.tap.call_args.args[:2] == (1210, 48)
    assert res.data["battle_progress"]["pause_recoveries"] >= 1


def test_maa_auto_battle_retries_once_on_transient_battle_formation_error(tmp_path: Path) -> None:
    # 1) First BattleFormationTask failure -> taps back (82, 37) and retries once -> second succeeds
    tk1, ctrl1, _, _, _ = _make_toolkit(tmp_path / "retry_ok")
    calls_1: list[dict] = []

    def _formation_fail_then_win(target, formation=True, force_replay=False, auto_navigate=True, **_kw):
        calls_1.append({"target": target, "auto_navigate": auto_navigate})
        if len(calls_1) == 1:
            return ToolResult(
                ok=False,
                code=ErrorCode.MAA_FAILED,
                error="MAA 作业执行失败：SubTaskError(subtask=BattleFormationTask, taskchain=Copilot)",
                data={"battle_outcome": ""},
            )
        return ToolResult(ok=True, code=ErrorCode.OK, data={"battle_outcome": "victory", "stage_code": "1-3"})

    tk1.maa_copilot = MagicMock(side_effect=_formation_fail_then_win)  # type: ignore[method-assign]
    res1 = tk1.maa_auto_battle("1-3", max_attempts=2)
    assert res1.ok is True
    assert tk1.maa_copilot.call_count == 2
    assert res1.data["attempts"][0]["formation_retried"] is True
    ctrl1.tap.assert_any_call(82, 37)

    # 2) Double BattleFormationTask failure -> stops after 1 retry (call_count == 2) and gives hard hint
    tk2, _, _, _, _ = _make_toolkit(tmp_path / "retry_fail")
    tk2.maa_copilot = MagicMock(  # type: ignore[method-assign]
        return_value=ToolResult(
            ok=False,
            code=ErrorCode.MAA_FAILED,
            error="MAA 作业执行失败：SubTaskError(subtask=BattleFormationTask, taskchain=Copilot)",
            data={"battle_outcome": ""},
        )
    )
    res2 = tk2.maa_auto_battle("1-3", max_attempts=2)
    assert res2.ok is False
    assert tk2.maa_copilot.call_count == 2
    assert "严禁降级到编队页用裸坐标盲点开始行动或干员卡片" in res2.hint


def test_squad_prep_synthesizes_start_mission_mark_when_yolo_misses() -> None:
    from ak_v3.perception.engine import PerceptionEngine

    ocr = MagicMock()
    ocr.ready = True
    ocr.detect_and_recognize.return_value = []
    omni = MagicMock()
    omni.detect.return_value = []
    ov = MagicMock()
    ov.ready = True
    ov.cls_ready = True
    ov.det_ready = True
    ov.classify.return_value = ("SQUAD_PREP", 0.95, [("SQUAD_PREP", 0.95)])
    ov.detect.return_value = []

    engine = PerceptionEngine(ocr=ocr, omniparser=omni, openvino_ui=ov, parallel=False, cache_ttl_s=0.0)

    # Frame with crimson vertical block at canonical BattleStartNormal box [1039, 370, 1170, 642]
    crimson_frame = np.full((720, 1280, 3), 180, dtype=np.uint8)
    crimson_frame[370:642, 1039:1170] = (30, 35, 200)  # BGR crimson
    obs_red = engine.observe(crimson_frame, mode="fast")
    hits = [m for m in obs_red.marks if m.ui_class == "btn_start_mission_red"]
    assert len(hits) == 1
    assert hits[0].text == "开始行动"
    assert hits[0].cx == 1104 and hits[0].cy == 506
    assert hits[0].source == "heuristic"

    # Neutral gray frame on SQUAD_PREP -> must NOT synthesize start button
    gray_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    obs_gray = engine.observe(gray_frame, mode="fast")
    assert all(m.ui_class != "btn_start_mission_red" for m in obs_gray.marks)


def test_inline_battle_skip_confirm_detected_at_796_361(tmp_path: Path) -> None:
    import cv2
    from ak_v3.perception.engine import PerceptionEngine

    # Construct 1280x720 dimmed battle screen + dark inline skip-confirm strip
    frame = np.full((720, 1280, 3), 45, dtype=np.uint8)
    frame[300:420, :] = (16, 16, 16)
    cv2.circle(frame, (481, 359), 18, (150, 150, 150), 3)
    cv2.circle(frame, (796, 361), 18, (150, 150, 150), 3)
    cv2.line(frame, (787, 361), (794, 369), (165, 165, 165), 3)
    cv2.line(frame, (794, 369), (806, 353), (165, 165, 165), 3)

    ocr = MagicMock()
    ocr.ready = True
    ocr.detect_and_recognize.return_value = [
        {"text": "是否跳过剧情?", "box": [560, 339, 725, 379], "confidence": 0.99},
    ]
    ocr.recognize_crop.return_value = ("是否跳过剧情?", 0.99)
    omni = MagicMock()
    omni.detect.return_value = []
    ov = MagicMock()
    ov.ready = True
    ov.cls_ready = True
    ov.det_ready = True
    ov.classify.return_value = ("DIALOGUE_STORY", 0.94, [("DIALOGUE_STORY", 0.94)])
    ov.detect.return_value = []

    engine = PerceptionEngine(ocr=ocr, omniparser=omni, openvino_ui=ov, parallel=False, cache_ttl_s=0.0)
    obs = engine.observe(frame, mode="fast")
    confirms = [m for m in obs.marks if m.ui_class == "btn_confirm"]
    assert len(confirms) == 1
    assert 785 <= confirms[0].cx <= 810
    assert 350 <= confirms[0].cy <= 372

    tk, _, _, _, _ = _make_toolkit(tmp_path / "skip_inline", ocr=ocr)
    tk._skip_confirm_tpl = None
    tk._skip_tpl_loaded = True
    inline_xy = tk._detect_skip_confirm(frame)
    assert inline_xy is not None
    assert 785 <= inline_xy[0] <= 810 and 350 <= inline_xy[1] <= 372

    # Out-of-battle / uniform gray modal without inline strip still falls back to (795, 485)
    gray_modal = np.full((720, 1280, 3), 100, dtype=np.uint8)
    assert tk._detect_skip_confirm(gray_modal) == (795, 485)


def test_system1_prioritizes_skip_confirm_over_skip_btn() -> None:
    from ak_v3.brain.system1_reflex import System1Reflex

    reflex = System1Reflex()
    dec = reflex.decide(
        {
            "scene": "DIALOGUE_STORY",
            "scene_confidence": 0.93,
            "marks": [
                {"id": 6, "cls": "skip_btn", "text": "跳过", "conf": 0.90},
                {"id": 9, "cls": "btn_confirm", "text": "确认跳过", "conf": 0.92},
            ],
            "ocr_lines": ["跳过", "是否跳过剧情?"],
        }
    )
    assert dec is not None
    assert dec.rule == "dialogue_skip_confirm"
    assert dec.action == {"type": "click_mark", "mark_id": 9}


def test_watcher_cancels_hanging_deploy_diamond_on_live_style_frame(tmp_path: Path) -> None:
    import threading
    from ak_v3.engines.maa_toolkit import _detect_deploy_cancel_badge_xy

    # Construct 1280x720 darkened battle frame with red '点击取消' badge at (365,47,w=91,h=73) -> center (410, 83)
    frame = np.full((720, 1280, 3), 25, dtype=np.uint8)
    frame[47:120, 365:456] = (15, 18, 195)  # BGR crimson
    assert _detect_deploy_cancel_badge_xy(frame) == (410, 83)

    ocr = MagicMock()
    ocr.ready = True
    tapped_cancel = threading.Event()
    hud_parser = MagicMock()
    hud_parser.parse_hud.return_value = BattleHUDState(
        sub_state=BattleSubState.MODAL_OBSTRUCTED,
        paused=False,
        dp=16,
        hp=10,
    )
    tk, ctrl, runner, _, _ = _make_toolkit(tmp_path / "diamond", ocr=ocr, hud_parser=hud_parser)
    ctrl.screencap_bgr.return_value = frame
    tk._skip_poll_interval_s = 0.005
    tk._pause_stall_s = 0.015

    def _tap_side(x, y, **_kw):
        if 395 <= int(x) <= 425 and 68 <= int(y) <= 98:
            tapped_cancel.set()
        return True

    ctrl.tap.side_effect = _tap_side

    def _wait_cancel(_args, timeout_s=600):
        tapped_cancel.wait(timeout=1.5)
        return (0, "AllTasksCompleted", "")

    runner.run_cli.side_effect = _wait_cancel

    job_path = tmp_path / "job_diamond.json"
    job_path.write_text(
        json.dumps({"stage_name": "main_01-03", "actions": [{"type": "Deploy", "name": "芬", "location": [3, 1]}]}),
        encoding="utf-8",
    )
    res = tk.maa_copilot(str(job_path), formation=True, auto_navigate=False)
    assert res.ok is False
    assert tapped_cancel.is_set() is True
    assert res.data["battle_progress"]["pause_recoveries"] >= 1


def test_abort_battle_clears_hanging_deploy_diamond_and_defeat_refund(tmp_path: Path) -> None:
    diamond_frame = np.full((720, 1280, 3), 25, dtype=np.uint8)
    diamond_frame[47:120, 365:456] = (15, 18, 195)
    normal_frame = np.full((720, 1280, 3), 60, dtype=np.uint8)

    # 1) DEFEAT screen dismissed with (640, 560)
    hud_defeat = MagicMock()
    hud_defeat.parse_hud.side_effect = [
        BattleHUDState(sub_state=BattleSubState.DEFEAT),
        BattleHUDState(sub_state=BattleSubState.NON_BATTLE),
        BattleHUDState(sub_state=BattleSubState.NON_BATTLE),
    ]
    tk1, ctrl1, _, _, _ = _make_toolkit(tmp_path / "abort_defeat", hud_parser=hud_defeat)
    ctrl1.screencap_bgr.side_effect = [normal_frame, normal_frame, normal_frame]
    assert tk1._abort_battle_if_in_combat_locked() is True
    ctrl1.tap.assert_any_call(640, 560, acquire_lock=False)

    # 2) MODAL_OBSTRUCTED hanging diamond cancels badge (410, 83) then taps gear (82, 54)
    hud_diamond = MagicMock()
    hud_diamond.parse_hud.side_effect = [
        BattleHUDState(sub_state=BattleSubState.MODAL_OBSTRUCTED, paused=False, dp=16, hp=10),
        BattleHUDState(sub_state=BattleSubState.NON_BATTLE),
    ]
    ocr2 = MagicMock()
    ocr2.ready = True
    ocr2.detect_and_recognize.return_value = []
    tk2, ctrl2, _, _, _ = _make_toolkit(tmp_path / "abort_diamond", ocr=ocr2, hud_parser=hud_diamond)
    ctrl2.screencap_bgr.side_effect = [diamond_frame, normal_frame]
    assert tk2._abort_battle_if_in_combat_locked() is True
    tap_coords = [call.args[:2] for call in ctrl2.tap.call_args_list]
    assert (410, 83) in tap_coords
    assert (82, 54) in tap_coords
    assert tap_coords.index((410, 83)) < tap_coords.index((82, 54))


def test_dafeiyu_nav_battle_start_skips_plot_before_battle_process() -> None:
    nav_path = REPO_ROOT / "ak_v3" / "maa_nav_tasks" / "resource" / "tasks" / "dafeiyu_nav.json"
    doc = json.loads(nav_path.read_text(encoding="utf-8"))
    for key in (
        "BattleStart",
        "BattleStartNormal",
        "Dafeiyu@WaitBattleLoad",
        "Dafeiyu@BattleBeginProbe",
        "Dafeiyu@SkipPlotOCR",
        "Dafeiyu@SkipPlotConfirmTpl",
        "Dafeiyu@SkipPlotConfirmOCR",
    ):
        assert key in doc
    assert "Stop" not in doc["BattleStart"]["next"]
    assert "Stop" not in doc["BattleStartNormal"]["next"]
    assert int(doc["Dafeiyu@BattleBeginProbe"]["postDelay"]) >= 1000
    assert "maskRange" not in doc["Dafeiyu@SkipPlotConfirmTpl"]


def test_sanitize_maa_avatar_cache_purges_dark_and_duplicate_avatars(tmp_path: Path) -> None:
    import os
    import cv2

    tk, _, _, _, _ = _make_toolkit(tmp_path / "avatar_sanitize")
    avatars_dir = tk._maa_resource_dir.parent / "cache" / "avatars"
    avatars_dir.mkdir(parents=True, exist_ok=True)

    # Distinct textured old avatar (Fang)
    rng = np.random.default_rng(42)
    fang = rng.integers(60, 210, size=(60, 60, 3), dtype=np.uint8)
    fang_path = avatars_dir / "char_123_fang.png"
    cv2.imwrite(str(fang_path), fang)
    os.utime(fang_path, (1000.0, 1000.0))

    # Newer corrupted duplicate (Yato copied from Fang + white diagonal stripe)
    nblade = fang.copy()
    cv2.line(nblade, (0, 59), (59, 0), (255, 255, 255), 5)
    nblade_path = avatars_dir / "char_502_nblade.png"
    cv2.imwrite(str(nblade_path), nblade)
    os.utime(nblade_path, (2000.0, 2000.0))

    # Pitch-black avatar (Ptilopsis)
    plosis = np.full((60, 60, 3), 8, dtype=np.uint8)
    plosis_path = avatars_dir / "char_128_plosis.png"
    cv2.imwrite(str(plosis_path), plosis)

    # Distinct genuine operator (Amiya)
    rng2 = np.random.default_rng(99)
    amiya = rng2.integers(45, 195, size=(60, 60, 3), dtype=np.uint8)
    amiya_path = avatars_dir / "char_002_amiya.png"
    cv2.imwrite(str(amiya_path), amiya)

    purged = tk._sanitize_maa_avatar_cache()
    assert set(purged) == {"char_128_plosis.png", "char_502_nblade.png"}
    assert fang_path.is_file()
    assert amiya_path.is_file()
    assert not nblade_path.is_file()
    assert not plosis_path.is_file()


def test_settlement_dismissal_waits_through_black_and_second_banner(tmp_path: Path) -> None:
    hud = MagicMock()
    hud.parse_hud.side_effect = lambda frame: BattleHUDState(
        sub_state=BattleSubState.DEFEAT if frame[0, 0, 0] == 80 else BattleSubState.NON_BATTLE,
    )
    tk, ctrl, _, _, _ = _make_toolkit(tmp_path, hud_parser=hud)
    black, settlement, stage_map = (
        np.full((720, 1280, 3), value, dtype=np.uint8) for value in (5, 80, 120)
    )
    ctrl.screencap_bgr.side_effect = [black, settlement, stage_map, stage_map]
    assert tk._dismiss_settlement_for_retry()
    assert ctrl.tap.call_count == 2
    assert ctrl.screencap_bgr.call_count == 4


def test_pause_cancel_failure_with_defeat_screen_is_a_defeat(tmp_path: Path) -> None:
    hud = MagicMock()
    hud.parse_hud.return_value = BattleHUDState(sub_state=BattleSubState.DEFEAT)
    tk, _, runner, _, mem = _make_toolkit(tmp_path, hud_parser=hud)
    runner.run_cli.return_value = (1, "TaskChainError BattleProcessTask BattlePauseCancel ExceededLimit", "")
    job = tmp_path / "deploy.json"
    job.write_text(json.dumps({"stage_name": "main_01-03", "actions": []}), encoding="utf-8")
    result = tk.maa_copilot(str(job), auto_navigate=False)
    assert result.data["battle_outcome"] == "defeat"
    assert "1-3" not in mem.get_cleared_stages()


def test_weak_post_battle_modal_is_resampled_before_classifying(tmp_path: Path) -> None:
    hud = MagicMock()
    hud.parse_hud.side_effect = [
        BattleHUDState(sub_state=BattleSubState.MODAL_OBSTRUCTED, modal_reason="画面被暗化模态弹窗遮挡"),
        BattleHUDState(sub_state=BattleSubState.DEFEAT),
    ]
    tk, _, _, _, _ = _make_toolkit(tmp_path, hud_parser=hud)
    job = tmp_path / "settling.json"
    job.write_text(json.dumps({"stage_name": "main_01-03", "actions": []}), encoding="utf-8")
    result = tk.maa_copilot(str(job), auto_navigate=False)
    assert result.data["battle_outcome"] == "defeat"


def test_navigation_recovers_settlement_and_gates_pause_cancel_retry() -> None:
    path = REPO_ROOT / "ak_v3" / "maa_nav_tasks" / "resource" / "tasks" / "dafeiyu_nav.json"
    tasks = json.loads(path.read_text(encoding="utf-8"))
    dismiss = "Dafeiyu@GoTerminal@DismissSettlement"
    assert dismiss in tasks["Dafeiyu@GoTerminal"]["next"]
    assert tasks[dismiss]["specificRect"][:2] == [640, 560]
    assert "理智返还" in tasks[dismiss]["text"]
    assert tasks[dismiss]["next"] == ["Dafeiyu@GoTerminal"]
    retry = "Dafeiyu@RetryBattlePauseCancel"
    assert tasks["BattlePauseCancel"]["next"] == ["BattlePauseCancelCheck", retry, "Stop"]
    assert tasks[retry]["algorithm"] == "OcrDetect"


def test_native_deploy_watchdog_stops_job_without_tapping_into_maatouch(tmp_path: Path) -> None:
    import threading

    from ak_v3.engines.maacore_backend import PersistentMaaCoreBackend

    hud = MagicMock()
    hud.parse_hud.return_value = BattleHUDState(sub_state=BattleSubState.MODAL_OBSTRUCTED, dp=16, hp=10)
    tk, ctrl, _, _, _ = _make_toolkit(tmp_path, hud_parser=hud)
    frame = np.full((720, 1280, 3), 25, dtype=np.uint8)
    frame[47:120, 365:456] = (15, 18, 195)
    ctrl.screencap_bgr.return_value = frame
    tk._skip_poll_interval_s = 0.01
    tk._pause_stall_s = 0.020
    cancelled = threading.Event()
    runner = MagicMock(spec=PersistentMaaCoreBackend)
    runner.cancel.side_effect = cancelled.set
    runner.run_cli.side_effect = lambda *args, **kwargs: (-9, "", "cancelled") if cancelled.wait(1) else (0, "", "")
    tk.runner = runner
    job = tmp_path / "stalled.json"
    job.write_text(json.dumps({"stage_name": "main_01-03", "actions": []}), encoding="utf-8")
    result = tk.maa_copilot(str(job), auto_navigate=False)
    runner.cancel.assert_called_once()
    ctrl.tap.assert_not_called()
    assert result.code == ErrorCode.MODAL_OBSTRUCTED
    assert result.data["battle_outcome"] == "deploy_stalled"


def test_plan_checks_stage_again_after_releasing_navigation_lock(tmp_path: Path) -> None:
    tk, _, runner, _, _ = _make_toolkit(tmp_path, perception=MagicMock())
    tk.maa_navigate = MagicMock(return_value=ToolResult(ok=True, code=ErrorCode.OK))
    tk._inspect_stage_detail = MagicMock(side_effect=[
        {"matches_expected": False},
        {"matches_expected": False, "mismatch": True, "drawer_stage": "1-4"},
    ])
    result = tk.maa_run_plan("TR-7", actions=[{"type": "Deploy", "name": "蛇屠箱", "location": [2, 3]}], formation=False)
    assert result.code == ErrorCode.VERIFICATION_FAILED
    assert result.data["opened_stage"] == "1-4"
    tk.maa_navigate.assert_called_once()
    runner.run_cli.assert_not_called()

"""Regression tests for stage mechanics KB, EMP/device auto-planning, star settle polling, and Rescue safety net."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, create_autospec

import numpy as np

from ak_v3.brain import (
    CoalaMemory,
    DafeiyuReActAgent,
    ToolRegistry,
    classify_failure,
)
from ak_v3.brain.strategist import ArknightsStrategist
from ak_v3.contracts import (
    BattleHUDState,
    BattleSubState,
    DepotSnapshot,
    DeviceControllerProtocol,
    ErrorCode,
    FailureCategory,
    MaaRunnerProtocol,
    PageSignature,
    PerceptionEngineProtocol,
    ToolResult,
)
from ak_v3.engines.auto_planner import TacticalAutoPlanner, project_range
from ak_v3.engines.maa_toolkit import MaaToolkit
from ak_v3.gamedata import GameDataIndex
from ak_v3.guard import DeviceLock, SafetyGuard
from ak_v3.perception.hud import BattleHUDParser

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
SKILLS_DIR = REPO_ROOT / "skills"


def _tool_resp(calls: list[tuple[str, dict[str, Any]]], content: str = "好的") -> dict[str, Any]:
    return {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": content,
                    "tool_calls": [
                        {
                            "id": f"tc_{idx}",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                        for idx, (name, args) in enumerate(calls)
                    ],
                },
            }
        ]
    }


def _dummy_frame() -> np.ndarray:
    return np.full((720, 1280, 3), 40, dtype=np.uint8)


def test_mechanics_kb_loads_stage_devices_tiles_and_milestones() -> None:
    gd = GameDataIndex(DATA_DIR)

    emp = gd.lookup_mechanic("震撼装置")
    assert emp is not None
    assert emp["key"] == "trap_002_emp"
    assert emp["activatable"] is True
    assert emp["cost"] == 10
    assert emp["range_id"] == "x-4"

    tr9 = gd.lookup_stage_mechanics("TR-9")
    assert tr9["stage_code"] == "TR-9"
    assert tr9["is_predefined"] is True
    assert tr9["max_life"] == 1
    assert tr9["wave_kill_milestones"] == [8]
    assert len(tr9["map_devices"]) == 1
    dev = tr9["map_devices"][0]
    assert dev["char_id"] == "trap_002_emp"
    assert dev["location"] == [4, 3]
    assert dev["cost"] == 10
    assert dev["activatable"] is True

    for code, expected_tile in (("3-1", "tile_grass"), ("4-4", "tile_infection"), ("4-7", "tile_volcano")):
        mech = gd.lookup_stage_mechanics(code)
        tkeys = {item["tile_key"] for item in mech["special_tiles"]}
        assert expected_tile in tkeys

    for code in ("1-7", "1-8"):
        mech = gd.lookup_stage_mechanics(code)
        assert any(d["char_id"] == "trap_002_emp" and d["activatable"] for d in mech["map_devices"])

    txt = gd.format_stage_mechanics_text("TR-9")
    assert "震撼装置" in txt and "[4, 3]" in txt


def test_auto_planner_tr9_schedules_emp_skill_and_distinct_timings(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    planner = TacticalAutoPlanner(gd)
    variants = planner.generate_variants("TR-9", [])
    assert len(variants) == 3

    emp_box = set(project_range(gd.lookup_range("x-4") or [], 4, 3, "Right", 9, 7))
    delays = []
    for vp in variants:
        assert vp.formation is False
        assert all(d.location in emp_box for d in vp.placements)
        skill_acts = [a for a in vp.copilot_json["actions"] if a.get("type") == "Skill"]
        assert len(skill_acts) == 1
        emp_act = skill_acts[0]
        assert "name" not in emp_act
        assert emp_act["location"] == [4, 3]
        assert emp_act["kills"] == 8
        assert emp_act["costs"] == 10
        delays.append(emp_act["pre_delay"])

    assert delays == [4500, 3200, 6000]

    # Verify maa_auto_battle deduplication retains all 3 TR-9 variants due to distinct EMP pre_delay!
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    mem = CoalaMemory(tmp_path / "mem_tr9")
    guard = SafetyGuard(tmp_path / "guard.json")
    tk = MaaToolkit(ctrl, runner, mem, guard, gd, DeviceLock(tmp_path / "dev.lock"), maa_config_dir=tmp_path / "cfg")
    tk.maa_navigate = MagicMock(return_value=ToolResult(ok=True, code=ErrorCode.OK, data={}))  # type: ignore[method-assign]
    tk._dismiss_settlement_for_retry = MagicMock(return_value=True)  # type: ignore[method-assign]
    tk._ensure_exited_battle_for_plan = MagicMock()  # type: ignore[method-assign]
    tk.maa_copilot = MagicMock(  # type: ignore[method-assign]
        side_effect=[
            ToolResult(ok=False, code=ErrorCode.VERIFICATION_FAILED, error="defeat", data={"battle_outcome": "defeat", "battle_progress": {"kill_ratio": 0.67}}),
            ToolResult(ok=False, code=ErrorCode.VERIFICATION_FAILED, error="defeat", data={"battle_outcome": "defeat", "battle_progress": {"kill_ratio": 0.67}}),
            ToolResult(ok=True, code=ErrorCode.OK, data={"battle_outcome": "victory", "stars": 3}),
        ]
    )
    res = tk.maa_auto_battle("TR-9", max_attempts=3)
    assert res.ok is True
    assert len(res.data["attempts"]) == 3


def test_auto_planner_special_terrain_scoring_preferences() -> None:
    gd = GameDataIndex(DATA_DIR)
    planner = TacticalAutoPlanner(gd)
    box = [
        {"name": "芬", "elite": 0, "level": 10, "rarity": 3, "own": True},
        {"name": "米格鲁", "elite": 0, "level": 10, "rarity": 3, "own": True},
        {"name": "杰西卡", "elite": 0, "level": 10, "rarity": 4, "own": True},
        {"name": "克洛丝", "elite": 0, "level": 10, "rarity": 3, "own": True},
        {"name": "芙蓉", "elite": 0, "level": 10, "rarity": 3, "own": True},
    ]

    # 3-1 has tile_grass (ranged stealth cover) -> ranged DPS prefers grass when valid
    p31 = planner.plan_variant("3-1", box, "variant_a_pocket")
    grass_coords = {tuple(pt) for pt in (gd.lookup_stage_routes("3-1") or {}).get("special_tiles", {}).get("tile_grass", [])}
    ranged_locs = {d.location for d in p31.placements if d.position == "高台"}
    assert grass_coords & ranged_locs

    # 4-7 has tile_volcano (periodic true damage) -> placements avoid volcano tiles
    p47 = planner.plan_variant("4-7", box, "variant_a_pocket")
    volcano_coords = {tuple(pt) for pt in (gd.lookup_stage_routes("4-7") or {}).get("special_tiles", {}).get("tile_volcano", [])}
    assert not (volcano_coords & {d.location for d in p47.placements})


def test_maa_copilot_star_settle_polling_and_max_life_1_clamp(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    ctrl.screencap_bgr.return_value = _dummy_frame()
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    runner.run_cli.return_value = (0, "AllTasksCompleted", "")
    hud_parser = create_autospec(BattleHUDParser, instance=True)
    hud_parser.parse_hud.return_value = BattleHUDState(sub_state=BattleSubState.VICTORY)
    mem = CoalaMemory(tmp_path / "mem_stars")

    tk = MaaToolkit(
        ctrl,
        runner,
        mem,
        SafetyGuard(tmp_path / "guard.json"),
        gd,
        DeviceLock(tmp_path / "dl.lock"),
        maa_config_dir=tmp_path / "cfg",
        hud_parser=hud_parser,
        sleep_fn=lambda _: None,
    )

    # 1) TR-8 has max_life=1 -> without support_usage, clamped to 3★ even if parser says 2★
    hud_parser.detect_settlement_stars.return_value = 2
    plan_tr8 = tmp_path / "tr8.json"
    plan_tr8.write_text(json.dumps({"stage_name": "tr_08", "actions": []}), encoding="utf-8")
    res_tr8 = tk.maa_copilot(str(plan_tr8), formation=False, auto_navigate=False)
    assert res_tr8.ok is True
    assert res_tr8.data["stars"] == 3
    assert mem.get_cleared_stages_map()["TR-8"] == 3

    # 2) 1-6 (max_life=8) with animation race [2, 3] polls fresh frame and upgrades to 3★
    hud_parser.detect_settlement_stars.side_effect = [2, 3]
    plan_16 = tmp_path / "16.json"
    plan_16.write_text(json.dumps({"stage_name": "main_01-06", "actions": []}), encoding="utf-8")
    res_16 = tk.maa_copilot(str(plan_16), formation=True, auto_navigate=False)
    assert res_16.ok is True
    assert res_16.data["stars"] == 3
    assert mem.get_cleared_stages_map()["1-6"] == 3


def test_maa_auto_battle_caps_sub3star_retries_at_once(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    mem = CoalaMemory(tmp_path / "mem_sub3")
    mem.save_box(
        [
            {"name": "芬", "elite": 0, "level": 11, "rarity": 3},
            {"name": "米格鲁", "elite": 0, "level": 10, "rarity": 3},
            {"name": "芙蓉", "elite": 0, "level": 10, "rarity": 3},
            {"name": "安德切尔", "elite": 0, "level": 10, "rarity": 3},
            {"name": "杰西卡", "elite": 0, "level": 10, "rarity": 4},
            {"name": "白面鸮", "elite": 0, "level": 10, "rarity": 5},
            {"name": "角峰", "elite": 0, "level": 10, "rarity": 4},
            {"name": "阿米娅", "elite": 0, "level": 22, "rarity": 5},
        ]
    )
    tk = MaaToolkit(
        ctrl,
        runner,
        mem,
        SafetyGuard(tmp_path / "guard.json"),
        gd,
        DeviceLock(tmp_path / "dl.lock"),
        maa_config_dir=tmp_path / "cfg",
    )
    tk.maa_navigate = MagicMock(return_value=ToolResult(ok=True, code=ErrorCode.OK, data={}))  # type: ignore[method-assign]
    tk._dismiss_settlement_for_retry = MagicMock(return_value=True)  # type: ignore[method-assign]
    tk._ensure_exited_battle_for_plan = MagicMock()  # type: ignore[method-assign]
    tk.maa_copilot = MagicMock(  # type: ignore[method-assign]
        return_value=ToolResult(ok=True, code=ErrorCode.OK, data={"battle_outcome": "victory", "stars": 2})
    )

    res = tk.maa_auto_battle("1-6", max_attempts=3)
    assert res.ok is True
    assert tk.maa_copilot.call_count == 2  # Never 3 runs!
    assert len(res.data["attempts"]) == 2
    assert res.data["stars"] == 2


def test_rescue_victory_settlement_safety_net_and_defeat_exclusion(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    guard = SafetyGuard(tmp_path / "guard.json")
    ui_toolkit = MagicMock()
    battle_engine = MagicMock()
    maa_toolkit = MagicMock()
    fast_skills = MagicMock()
    fast_skills.system1_reflex = None

    # Case A: Victory settlement -> auto-exit on STAGE_MAP -> auto-records TR-8 & advances snapshot to 1-6
    mem_win = CoalaMemory(tmp_path / "mem_win")
    mem_win.update_snapshot(current_main_stage="TR-8")
    registry_win = ToolRegistry(
        ui_toolkit=ui_toolkit,
        battle_engine=battle_engine,
        maa_toolkit=maa_toolkit,
        gamedata=gd,
        memory=mem_win,
        guard=guard,
        skills_dir=SKILLS_DIR,
        fast_skills=fast_skills,
    )
    ui_toolkit.ui_observe.return_value = ToolResult(
        ok=True,
        code=ErrorCode.OK,
        data={"scene": "BATTLE_RESULT", "scene_confidence": 0.92, "ocr_lines": ["TR-8", "行动结束", "全员生还"]},
    )
    ui_toolkit.ui_act.return_value = ToolResult(
        ok=True,
        code=ErrorCode.OK,
        data={"scene": "STAGE_MAP", "scene_confidence": 0.91, "changed": True, "ocr_lines": ["TR-8", "1-6"]},
    )
    llm_win = MagicMock()
    llm_win.secrets_for_redaction.return_value = ()
    llm_win.complete.side_effect = [
        _tool_resp([("ui_observe", {})]),
        _tool_resp([("ui_act", {"actions": [{"type": "tap", "x": 640, "y": 360}]})], "点掉胜利结算"),
    ]
    agent_win = DafeiyuReActAgent(
        llm_client=llm_win,
        tools=registry_win,
        memory=mem_win,
        guard=guard,
        gamedata=gd,
        ui_toolkit=ui_toolkit,
    )
    res_win = agent_win.run_cycle(objective="打通 TR-8", mode="rescue", rescue_reason="modal_obstructed")
    assert res_win.outcome == "rescue_resolved"
    assert mem_win.get_cleared_stages_map()["TR-8"] == 3
    assert mem_win.get_snapshot().current_main_stage == "1-6"

    # Case B: Defeat settlement -> auto-exit on STAGE_MAP -> NEVER records TR-8 clear!
    mem_lose = CoalaMemory(tmp_path / "mem_lose")
    mem_lose.update_snapshot(current_main_stage="TR-8")
    registry_lose = ToolRegistry(
        ui_toolkit=ui_toolkit,
        battle_engine=battle_engine,
        maa_toolkit=maa_toolkit,
        gamedata=gd,
        memory=mem_lose,
        guard=guard,
        skills_dir=SKILLS_DIR,
        fast_skills=fast_skills,
    )
    ui_toolkit.ui_observe.return_value = ToolResult(
        ok=True,
        code=ErrorCode.OK,
        data={"scene": "DEFEAT_REFUND", "scene_confidence": 0.95, "ocr_lines": ["TR-8", "行动失败", "理智返还"]},
    )
    llm_lose = MagicMock()
    llm_lose.secrets_for_redaction.return_value = ()
    llm_lose.complete.side_effect = [
        _tool_resp([("ui_observe", {})]),
        _tool_resp([("ui_act", {"actions": [{"type": "tap", "x": 640, "y": 360}]})], "退出战败画面"),
    ]
    agent_lose = DafeiyuReActAgent(
        llm_client=llm_lose,
        tools=registry_lose,
        memory=mem_lose,
        guard=guard,
        gamedata=gd,
        ui_toolkit=ui_toolkit,
    )
    res_lose = agent_lose.run_cycle(objective="打通 TR-8", mode="rescue", rescue_reason="defeat")
    assert res_lose.outcome == "rescue_resolved"
    assert "TR-8" not in mem_lose.get_cleared_stages_map()
    assert mem_lose.get_snapshot().current_main_stage == "TR-8"


def test_predefined_tutorial_failure_never_advises_leveling(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    tr9_mech_txt = gd.format_stage_mechanics_text("TR-9")
    res = ToolResult(
        ok=False,
        code=ErrorCode.VERIFICATION_FAILED,
        error="作战失败",
        data={"kills": 8, "enemies_total": 12, "stage_breaker_tripped": True},
    )
    _, suggested = classify_failure(
        res,
        kind="push_stage",
        is_predefined=True,
        mechanics_hint=tr9_mech_txt,
    )
    assert "预设编队教学关" in suggested
    assert "严禁为此升级干员" in suggested
    assert "震撼装置" in suggested

    mem = CoalaMemory(tmp_path / "mem_strat")
    mem.update_snapshot(current_main_stage="TR-9", doctor_level=3, sanity_cur=245, sanity_max=161, lmd=16219, orundum=3160)
    strategist = ArknightsStrategist(gd, mem)
    plan = strategist.recommend(
        snapshot=mem.get_snapshot(),
        box=[{"name": "阿米娅", "elite": 0, "level": 22, "rarity": 5}],
        depot=DepotSnapshot(exp_cards={"基础作战记录": 10}, updated_at="2026-12-02T15:00:00+08:00"),
        cleared_stages={"TR-8", "1-6"},
        stage_failures={"TR-9": {"fail_count": 2, "tripped": True}},
        last_mission_report={"target": "TR-9", "status": "failed", "failure_category": "combat_mid_defeat"},
    )
    assert plan.milestone_id == "rescue_tutorial_TR-9"
    assert all(a["tool"] != "enqueue_raise_operators" for a in plan.recommended_actions)
    assert plan.recommended_actions[0]["tool"] == "enter_rescue_mode"
    assert "震撼装置" in plan.rationale

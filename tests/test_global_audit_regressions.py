"""Comprehensive cross-module regression tests for the Global Audit (Batches 1-4)."""

from __future__ import annotations

import asyncio
from collections import deque
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from ak_v3.brain.context_manager import ContextManager, _compact_tool_payload
from ak_v3.brain.ledger import AccountLedgerService
from ak_v3.brain.memory import CoalaMemory
from ak_v3.brain.orchestrator import FixedActionExecutor, classify_failure
from ak_v3.brain.react_agent import (
    CycleResult,
    DafeiyuReActAgent,
    _is_rescue_manual_start_blocked,
    _serialize_tool_result,
)
from ak_v3.brain.runtime import (
    AutonomousRuntime,
    _is_bounded_user_directive,
    _is_pure_autonomous_command,
    _targeted_stages_satisfied,
)
from ak_v3.brain.strategist import _is_infrast_unlocked
from ak_v3.brain.system1_reflex import System1Reflex
from ak_v3.brain.tools import ToolRegistry
from ak_v3.contracts import (
    AutonomyPhase,
    BattleHUDState,
    BattleSubState,
    ErrorCode,
    FailureCategory,
    PageSignature,
    PerceptionObservation,
    RuntimeConfig,
    RuntimeEvent,
    RuntimeState,
    ToolResult,
    UIMark,
)
from ak_v3.device.controller import DeviceController
from ak_v3.device.video_stream import H264StreamHub, _Subscriber
from ak_v3.engines.auto_planner import TacticalAutoPlanner
from ak_v3.engines.battle_engine import TacticalBattleEngine
from ak_v3.engines.fast_skills import FastOperatorSkills, _is_slot_depleted
from ak_v3.engines.maa_toolkit import MaaToolkit
from ak_v3.engines.maacore_backend import MaaCliBackend
from ak_v3.engines.ui_navigator import PythonUINavigator
from ak_v3.gamedata import GameDataIndex
from ak_v3.guard import DeviceLock, SafetyGuard
from ak_v3.perception.account_hud import (
    AccountHUDReader,
    harvest_stage_detail_auto_deploy,
    parse_sanity_ratio,
)
from ak_v3.perception.engine import _detect_dimmed

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def _blank_frame(val: int = 40) -> np.ndarray:
    return np.full((720, 1280, 3), val, dtype=np.uint8)


def _obs(
    scene: str,
    *,
    conf: float = 0.92,
    marks: list[UIMark] | None = None,
    ocr_lines: list[str] | None = None,
    dhash: str = "a" * 16,
) -> PerceptionObservation:
    return PerceptionObservation(
        timestamp=0.0,
        scene=scene,
        scene_confidence=conf,
        marks=marks or [],
        ocr_lines=ocr_lines or [],
        signature=PageSignature(dhash=dhash, is_dark_modal=False),
        annotated_jpeg=b"\xff\xd8\xff\xd9",
    )


# ---------------------------------------------------------------------------
# Batch 1: Rescue/Strategic, Breakers, sleep_until_next, Regex, Compaction
# ---------------------------------------------------------------------------


def test_p0_1_rescue_prompt_and_manual_start_guardrail() -> None:
    prompt = ContextManager.build_rescue_system_prompt(
        current_main_stage="S2-1",
        rescue_reason="LS-2 导航失败",
    )
    assert "严禁" in prompt and "开始行动" in prompt and "rescue_resolved" in prompt

    stage_detail_obs = {
        "scene": "STAGE_DETAIL",
        "ocr_lines": ["LS-1", "战术演习", "开始行动"],
        "marks": [
            {"id": 12, "cls": "btn_start_action", "text": "开始行动", "cx": 1120, "cy": 610, "bbox": [1040, 570, 1220, 650]},
            {"id": 3, "cls": "btn_back", "text": "", "cx": 82, "cy": 38, "bbox": [50, 18, 114, 58]},
        ],
    }
    # Normal stage: click_mark on 开始行动 or tap on 开始行动 MUST be blocked.
    assert _is_rescue_manual_start_blocked(
        json.dumps({"actions": [{"type": "click_mark", "mark_id": 12}]}),
        stage_detail_obs,
        rescue_reason="LS-2 导航失败",
        objective="刷 LS-2",
    ) is True
    assert _is_rescue_manual_start_blocked(
        json.dumps({"actions": [{"type": "tap", "x": 1120, "y": 610}]}),
        stage_detail_obs,
        rescue_reason="LS-2 导航失败",
        objective="刷 LS-2",
    ) is True
    # Tapping Back is allowed.
    assert _is_rescue_manual_start_blocked(
        json.dumps({"actions": [{"type": "click_mark", "mark_id": 3}]}),
        stage_detail_obs,
        rescue_reason="LS-2 导航失败",
        objective="刷 LS-2",
    ) is False
    # Predefined tutorial stage (TR-7) is allowed.
    assert _is_rescue_manual_start_blocked(
        json.dumps({"actions": [{"type": "click_mark", "mark_id": 12}]}),
        stage_detail_obs,
        rescue_reason="TR-7 教学关聚光灯",
        objective="推进 TR-7",
    ) is False


def test_p0_2_circuit_breaker_ttl_cross_unlock_and_no_sanity_lockout(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    guard = SafetyGuard(tmp_path / "guard.json")
    maa = MagicMock()
    ui = MagicMock()
    lock = threading.RLock()
    state = RuntimeState()

    orch = FixedActionExecutor(
        maa_toolkit=maa,
        fast_skills=MagicMock(),
        ui_toolkit=ui,
        system1_reflex=None,
        memory=mem,
        guard=guard,
        gamedata=gd,
        state_getter=lambda: state,
        state_saver=lambda s: None,
        lock=lock,
    )

    # 1) out_of_sanity failures MUST NOT trip the circuit breaker.
    mem.ledger.commit_stage_result(stage_code="LS-1", victory=True, stars=3, used_support=False, source="test")
    maa.maa_daily.return_value = ToolResult(ok=False, code=ErrorCode.MAA_FAILED, error="理智不足无法继续刷图")
    for _ in range(3):
        res, rep = orch.execute_farm_stage(stage="LS-1", times=1)
        assert rep.status == "out_of_sanity"
        assert not (res.data or {}).get("consecutive_failure_limit")

    # 2) Non-sanity failures trip breaker at streak==2, then farm_stage success unlocks raise_operator:*!
    orch._consecutive_fails["raise_operator:阿米娅"] = 2
    orch._consecutive_fail_ts["raise_operator:阿米娅"] = time.monotonic()
    maa.maa_daily.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"stage": "LS-1"})
    ok_res, _ = orch.execute_farm_stage(stage="LS-1", times=1)
    assert ok_res.ok is True
    assert "raise_operator:阿米娅" not in orch._consecutive_fails

    # 3) TTL expiry automatically clears stale breakers.
    orch._consecutive_fails["farm_stage:LS-1"] = 2
    orch._consecutive_fail_ts["farm_stage:LS-1"] = time.monotonic() - 1000.0
    assert orch.queue_status()["consecutive_failure_breakers"] == {}


def test_p0_5_sleep_until_next_preserves_zero_minutes_and_all_outcomes(tmp_path: Path) -> None:
    mem = CoalaMemory(tmp_path / "mem")
    guard = SafetyGuard(tmp_path / "guard.json")
    reg = ToolRegistry(
        ui_toolkit=MagicMock(),
        battle_engine=MagicMock(),
        maa_toolkit=MagicMock(),
        gamedata=GameDataIndex(DATA_DIR),
        memory=mem,
        guard=guard,
        skills_dir=REPO_ROOT / "skills",
    )
    r0 = reg.dispatch("sleep_until_next", {"minutes": 0, "outcome": "completed", "summary": "扫完仓库了"})
    assert r0.ok is True
    assert r0.data["sleep_minutes"] == 0
    assert r0.data["outcome"] == "completed"
    assert r0.data["needs_user"] is False

    r_oos = reg.dispatch("sleep_until_next", {"minutes": 25, "outcome": "out_of_sanity", "summary": "理智空了"})
    assert r_oos.data["outcome"] == "out_of_sanity" and r_oos.data["sleep_minutes"] == 25

    r_user = reg.dispatch("sleep_until_next", {"minutes": 0, "outcome": "needs_user", "summary": "请确认5星自选券"})
    assert r_user.data["outcome"] == "needs_user" and r_user.data["needs_user"] is True

    # visual_rescue tolerates legacy goal= alias too.
    r_vis = reg.dispatch("visual_rescue", {"goal": "关闭公告"})
    assert r_vis.ok is True and r_vis.data["reason"] == "关闭公告"


def test_p1_4_compaction_valid_json_and_live_ledger_preservation() -> None:
    # 1) _serialize_tool_result keeps live_ledger intact even when payload > 3600 chars.
    big_items = [{"id": str(i), "name": f"材料{i}", "count": i} for i in range(250)]
    live_ledger = {"revision": 42, "stage": "S2-1", "sanity": "120/166", "lmd": 45000}
    res = ToolResult(
        ok=True,
        code=ErrorCode.OK,
        data={"items": big_items, "live_ledger": live_ledger, "mission_status": "completed"},
    )
    ser = _serialize_tool_result(res)
    parsed = json.loads(ser)
    assert parsed["data"]["live_ledger"] == live_ledger

    # 2) _compact_tool_payload ALWAYS produces valid JSON (even on long error + live_ledger).
    long_payload = json.dumps(
        {
            "ok": False,
            "code": "VERIFICATION_FAILED",
            "error": "这是一段非常非常长的中文报错文本" * 15,
            "data": {
                "mission_status": "failed",
                "failure_category": "combat_mid_defeat",
                "stage": "2-3",
                "live_ledger": live_ledger,
                "safe_3star_farm_stages": ["LS-2", "CE-2", "SK-2", "AP-2", "CA-2"],
            },
        },
        ensure_ascii=False,
    )
    compacted_str = _compact_tool_payload(long_payload, tool_name="push_stage")
    compacted_obj = json.loads(compacted_str)
    assert compacted_obj["tool"] == "push_stage"
    assert compacted_obj["failure_category"] == "combat_mid_defeat"

    # 3) compact_messages does NOT strip older tool payloads when already under budget!
    cm = ContextManager(budgets={"strategic": 28000})
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "sync_state", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"ok": True, "data": {"live_ledger": live_ledger, "extra": "x" * 260}})},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "push_stage", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": '{"ok":true}'},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "farm_stage", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c3", "content": '{"ok":true}'},
    ]
    out = cm.compact_messages(msgs, mode="strategic", keep_recent_tool_turns=2)
    assert json.loads(out[3]["content"])["data"]["live_ledger"] == live_ledger


def test_p1_5_cjk_stage_regex_and_bounded_webui_chips(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    mem.ledger.commit_stage_result(stage_code="1-10", victory=True, stars=3, used_support=False, source="test")
    mem.ledger.commit_stage_result(stage_code="PR-A-1", victory=True, stars=3, used_support=False, source="test")
    mem.ledger.commit_stage_result(stage_code="JT8-3", victory=True, stars=3, used_support=False, source="test")

    for directive in (
        "帮我打通1-10",
        "刷3把LS-2",
        "打1-9",
        "打PR-A-1",
        "打通JT8-3",
        "扫描并更新当前干员 Box 练度。",
        "查看当前游戏局面、主线进度与资源状况并汇报。",
    ):
        assert _is_bounded_user_directive(directive) is True, directive

    assert _is_pure_autonomous_command("打通1-10后全权自主") is False
    assert _targeted_stages_satisfied("帮我打通1-10", gd, mem) == ["1-10"]
    assert _targeted_stages_satisfied("打PR-A-1", gd, mem) == ["PR-A-1"]
    assert _targeted_stages_satisfied("通JT8-3吧", gd, mem) == ["JT8-3"]


def _make_runtime(tmp_path: Path, gd: GameDataIndex | None = None) -> tuple[AutonomousRuntime, CoalaMemory]:
    g = gd or GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=g)
    guard = SafetyGuard(tmp_path / "guard.json")
    ctrl = MagicMock()
    ctrl.connected = True
    ctrl.external_maa_busy = False
    maa_runner = MagicMock()
    maa_runner.mode = "native"
    llm = MagicMock()
    llm.provider_id = "mock"
    llm.model = "mock-model"
    rt = AutonomousRuntime(
        ctrl=ctrl,
        perception=MagicMock(),
        ui_toolkit=MagicMock(),
        battle_engine=MagicMock(),
        maa_toolkit=MagicMock(),
        maa_runner=maa_runner,
        gamedata=g,
        memory=mem,
        guard=guard,
        llm_client=llm,
        skills_dir=REPO_ROOT / "skills",
    )
    return rt, mem


def test_p1_6_idle_scheduled_daily_exits_after_one_cycle_without_extra_autonomy(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path)
    seen_objectives: list[str] = []

    def fake_run_cycle(objective: str = "", **kwargs: Any) -> CycleResult:
        seen_objectives.append(objective)
        return CycleResult(
            phase=AutonomyPhase.IDLE,
            outcome="completed",
            summary="定时日常已完成",
            sleep_minutes=0,
        )

    rt.agent.run_cycle = fake_run_cycle  # type: ignore[method-assign]
    rt.update_config({"strategic_mode": True, "inter_cycle_seconds": 0, "daily_routine_enabled": True})
    try:
        from datetime import datetime, timedelta, timezone

        now_slot = datetime(2026, 12, 4, 18, 5, tzinfo=timezone(timedelta(hours=8)))
        fired = rt.check_daily_schedule(now=now_slot)
        assert fired == "18:00"
        deadline = time.monotonic() + 3.0
        while rt.get_status().running and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(seen_objectives) == 1
        assert seen_objectives[0].startswith("定时日常任务（18:00）")
        assert rt.get_status().config.enabled is False
    finally:
        rt.close()


def test_p0_1_rescue_handoff_preserves_outer_objective_and_returns_to_strategic(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path)
    calls: list[dict[str, Any]] = []
    done = threading.Event()

    def fake_run_cycle(
        objective: str = "",
        *,
        mode: str = "full",
        auto_exit_on_safe_scene: bool = True,
        rescue_reason: str = "",
        **kwargs: Any,
    ) -> CycleResult:
        calls.append({"mode": mode, "auto_exit": auto_exit_on_safe_scene, "objective": objective})
        if len(calls) == 1:
            return CycleResult(
                phase=AutonomyPhase.IDLE,
                outcome="need_rescue",
                summary="弹窗阻塞",
                rescue_reason="未知界面弹窗阻塞",
            )
        if len(calls) == 2:
            # Even if Rescue finishes with outcome="progress" (not rescue_resolved), runtime MUST hand back to Strategic!
            return CycleResult(
                phase=AutonomyPhase.IDLE,
                outcome="progress",
                summary="弹窗已关闭，回到主界面",
            )
        done.set()
        return CycleResult(
            phase=AutonomyPhase.IDLE,
            outcome="completed",
            summary="定向指令已完成",
        )

    rt.agent.run_cycle = fake_run_cycle  # type: ignore[method-assign]
    rt.update_config({"strategic_mode": True, "inter_cycle_seconds": 0})
    try:
        # One-shot continuous=False: Rescue exit MUST still return to Strategic before exiting!
        rt.start(objective="帮我扫仓库", continuous=False)
        assert done.wait(timeout=3.0)
        deadline = time.monotonic() + 2.0
        while rt.get_status().running and time.monotonic() < deadline:
            time.sleep(0.02)
        assert [c["mode"] for c in calls] == ["strategic", "rescue", "strategic"]
        assert calls[1]["auto_exit"] is True  # UI/modal rescue enables auto_exit_on_safe_scene!
        assert calls[2]["objective"] == "帮我扫仓库"
    finally:
        rt.close()


def test_p1_8_system1_hook_point_a_captures_initial_victory_before_tap() -> None:
    reflex = System1Reflex()
    ui = MagicMock()
    vic_res = ToolResult(
        ok=True,
        code=ErrorCode.OK,
        data={
            "scene": "VICTORY_3STAR",
            "scene_confidence": 0.96,
            "ocr_lines": ["行动结束", "S2-1"],
            "marks": [],
        },
    )
    map_res = ToolResult(
        ok=True,
        code=ErrorCode.OK,
        data={
            "scene": "STAGE_MAP",
            "scene_confidence": 0.94,
            "ocr_lines": ["S2-1"],
            "marks": [],
            "changed": True,
            "signature_similarity": 0.3,
        },
    )
    ui.ui_observe.return_value = vic_res
    ui.ui_act.return_value = map_res

    observed: list[ToolResult] = []
    report = reflex.run_burst(ui, initial_result=None, on_observe=observed.append)
    assert report.initial_result is vic_res
    assert observed and observed[0] is vic_res


# ---------------------------------------------------------------------------
# Batch 2: Mainline DAG, Ledger Invariants, Gacha Pity, Passive HUD
# ---------------------------------------------------------------------------


def test_p0_3_and_p1_9_mainline_dag_topological_order_and_story_nodes(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    playable = gd._playable_main_stages(include_tutorials=True, include_story=False, include_sub=False)
    pos = {str(s["code"]).upper(): idx for idx, s in enumerate(playable)}

    # Mandatory S6/S7/S9 gates MUST precede their unlocked mainline stages, and Ch.15 < Ch.16 < Ch.17!
    assert pos["S6-2"] < pos["6-11"]
    assert pos["S6-4"] < pos["6-16"]
    assert pos["S7-2"] < pos["7-17"]
    assert pos["S9-1"] < pos["9-14"]
    assert pos["14-22"] < pos["15-2"] < pos["16-2"] < pos["17-2"]

    # Reconciling 6-11 MUST keep cleared S6-1 / S6-2!
    ledger = AccountLedgerService(tmp_path / "ledger", gamedata=gd)
    for c in ("6-10", "S6-1", "S6-2", "6-11", "6-12"):
        ledger.commit_stage_result(stage_code=c, victory=True, stars=3, used_support=False, source="test")
    rec = ledger.reconcile_main_stage("6-11", source="test", reason="check")
    assert rec["ok"] is True
    snap = ledger.read_snapshot()
    assert "S6-1" in snap.cleared_stage_codes() and "S6-2" in snap.cleared_stage_codes()
    assert "6-11" not in snap.cleared_stage_codes() and "6-12" not in snap.cleared_stage_codes()

    # Optional SUB S-stages, H-stages, and TR-S-* resolve episodes cleanly; bogus S0-1/H0-1 return None.
    assert gd.stage_episode("S3-1") == 3
    assert gd.stage_episode("S5-9") == 5
    assert gd.stage_episode("S9-2") == 9
    assert gd.stage_episode("H5-1") == 5
    assert gd.stage_episode("H12-4") == 12
    assert gd.stage_episode("TR-S-1") == 0
    assert gd.stage_episode("TR-S-2") == 2
    assert gd.stage_episode("S0-1") is None
    assert gd.stage_episode("H0-1") is None
    assert gd.is_maa_nav_supported("LS-2") is False
    assert gd.is_maa_nav_supported("LS-5") is True

    # Story-only MAIN nodes (9-1, 14-1, M8-1) MUST work in main_stages_from / campaign_frontier / reconcile_main_stage!
    canon_9, tail_9 = gd.main_stages_from("9-1")
    assert canon_9 == "9-1" and tail_9[0]["code"] == "9-2"
    fr = gd.campaign_frontier(["0-1"], current_main_stage="14-1", limit=2)
    assert fr[0]["code"] == "14-2"
    assert ledger.reconcile_main_stage("9-1", source="test")["ok"] is True


def test_p0_4_consume_depot_exp_preserves_stale_and_non_exp_rows(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    ledger = AccountLedgerService(tmp_path / "ledger", gamedata=gd)
    ledger.commit_depot_scan(
        [
            {"id": "2001", "name": "基础作战记录", "count": 5},
            {"id": "7003", "name": "寻访凭证", "count": 3},
        ],
        source="maa_scan_depot",
    )
    ledger.invalidate_depot(reason="farm_stage:LS-2")
    assert ledger.read_snapshot().depot_status == "stale"

    ledger.consume_depot_exp(400, reason="local_levelup")
    snap = ledger.read_snapshot()
    # MUST stay stale (NOT flip back to estimated!) so 2nd raise_operator isn't falsely precheck-blocked.
    assert snap.depot_status == "stale"
    with ledger._tx(write=False) as conn:
        permit_row = conn.execute("SELECT source FROM depot_facts WHERE item_id='7003'").fetchone()
        exp_row = conn.execute("SELECT count, source FROM depot_facts WHERE item_id='2001'").fetchone()
    assert permit_row["source"] == "maa_scan_depot"
    assert exp_row["count"] == 3 and exp_row["source"] == "estimated_consume"


def test_p2_1_gacha_rebind_and_six_star_pity_reset(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    ledger = AccountLedgerService(tmp_path / "ledger", gamedata=gd)
    ledger.commit_box_scan([{"id": "char_002_amiya", "name": "阿米娅", "rarity": 5, "elite": 0, "level": 20, "own": True}])

    ledger.record_gacha_pull(10, banner_type="newbie")
    ledger.record_gacha_pull(20, banner_type="limited")
    assert ledger.get_gacha_summary()["pity_count"] == 0

    ledger.record_gacha_pull(52, banner_type="standard")
    assert ledger.get_gacha_summary()["soft_pity_active"] is True

    # Box scan discovering a new 6★ after standard pull resets standard soft pity!
    ledger.commit_box_scan(
        [
            {"id": "char_002_amiya", "name": "阿米娅", "rarity": 5, "elite": 0, "level": 20, "own": True},
            {"id": "char_103_angel", "name": "能天使", "rarity": 6, "elite": 0, "level": 1, "own": True},
        ]
    )
    assert ledger.get_gacha_summary()["pity_count"] == 0

    # rebind_account clears gacha_history & counters completely.
    ledger.record_gacha_pull(15, banner_type="standard")
    ledger.rebind_account(account_fingerprint="999888777", reason="switch")
    summary = ledger.get_gacha_summary()
    assert summary["total_pulls"] == 0 and summary["pity_count"] == 0 and summary["newbie_pulls"] == 0


def test_p1_1_and_p2_5_passive_hud_gacha_shop_conf_gate_and_4digit_sanity(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    ledger = AccountLedgerService(tmp_path / "ledger", gamedata=gd)
    assert parse_sanity_ratio("1050/135") == (1050, 135)

    # Low scene_confidence (<0.65) MUST be rejected by passive_harvest & harvest_stage_detail_auto_deploy.
    ocr = MagicMock()
    ocr.recognize_crop.return_value = ("1050/135", 0.99)
    reader = AccountHUDReader(ocr)
    assert reader.passive_harvest(_blank_frame(), scene="GACHA_SHOP", ledger=ledger, min_interval_s=0.0, scene_confidence=0.40) is None

    # Activity stage BI-8 auto-deploy upgrades; TR-7 tutorial is excluded.
    obs_bi8 = _obs(
        "STAGE_DETAIL",
        conf=0.92,
        ocr_lines=["BI-8", "代理指挥", "开始行动"],
        marks=[
            UIMark(id=1, kind="text", text="BI-8", cx=820, cy=120, box=(780, 100, 860, 140)),
            UIMark(id=2, kind="icon", ui_class="proxy_checkbox_on", confidence=0.91, cx=1050, cy=560, box=(1030, 540, 1070, 580)),
        ],
    )
    res_bi8 = harvest_stage_detail_auto_deploy(obs_bi8, gamedata=gd, ledger=ledger)
    assert res_bi8 is not None and "BI-8" in ledger.read_snapshot().auto_deploy_codes()

    obs_tr7 = _obs(
        "STAGE_DETAIL",
        conf=0.92,
        ocr_lines=["TR-7", "代理指挥", "开始行动"],
        marks=[
            UIMark(id=1, kind="text", text="TR-7", cx=820, cy=120, box=(780, 100, 860, 140)),
            UIMark(id=2, kind="icon", ui_class="proxy_checkbox_on", confidence=0.91, cx=1050, cy=560, box=(1030, 540, 1070, 580)),
        ],
    )
    assert harvest_stage_detail_auto_deploy(obs_tr7, gamedata=gd, ledger=ledger) is None

    # DeviceController.set_external_maa_busy(False) invalidates frame freshness.
    ctrl = DeviceController(adb_target="127.0.0.1:5555", device_lock=DeviceLock(tmp_path / "dev.lock"))
    ctrl._last_ts = 12345.0
    ctrl.set_external_maa_busy(True)
    ctrl.set_external_maa_busy(False)
    assert ctrl._last_ts == 0.0

    # _is_infrast_unlocked supports current_main_stage and non-numeric chapter prefixes.
    assert _is_infrast_unlocked(set(), current_main_stage="S2-1") is True
    assert _is_infrast_unlocked(set(), current_main_stage="JT8-1") is True
    assert _is_infrast_unlocked(set(), current_main_stage="0-11") is False


# ---------------------------------------------------------------------------
# Batch 3: Navigation, FastSkills, Raise Operator, Battle & MAA Fixes
# ---------------------------------------------------------------------------


def test_p0_6_nav_quickswitch_yolo_dark_topbar_and_supply_direct_node_tap(tmp_path: Path) -> None:
    # 1) Dark top-bar btn_back / btn_home MUST NOT be marked dimmed.
    dark_frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
    assert _detect_dimmed(dark_frame, (40, 16, 120, 60), "", "icon", ui_class="btn_back") is False
    assert _detect_dimmed(dark_frame, (220, 16, 300, 60), "", "icon", ui_class="btn_home") is False

    # 2) QuickSwitch resolves terminal via YOLO btn_combat even when PPOCR reads「络端」.
    ctrl = MagicMock()
    ctrl.screencap_bgr.return_value = _blank_frame()
    obs_qs = _obs(
        "QUICK_SWITCH_OPEN",
        marks=[UIMark(id=1, kind="icon", ui_class="btn_combat", confidence=0.88, cx=530, cy=95, box=(480, 60, 580, 130))],
        ocr_lines=["络端"],
    )
    ocr = MagicMock()
    ocr.detect_and_recognize.return_value = [{"text": "络端", "cx": 529, "cy": 74, "box": (500, 60, 560, 90)}]
    nav = PythonUINavigator(
        ctrl=ctrl,
        perception=SimpleNamespace(observe=lambda f, **kw: obs_qs),
        ocr=ocr,
        guard=SafetyGuard(tmp_path / "guard.json"),
        sleep_fn=lambda _: None,
    )
    assert nav._resolve_quickswitch_xy(_blank_frame(), obs_qs, "terminal") == (530, 95)

    # 3) Supply direct stage (LS-5) STILL invokes _find_and_tap_stage_on_map under PythonUINavigator!
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    mem.ledger.commit_stage_result(stage_code="LS-4", victory=True, stars=3, used_support=False, source="test")
    ui_nav = MagicMock()
    ui_nav.fallback_to_maa = False
    ui_nav.go_supply_family.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"target": "supply:LS"})
    tk = MaaToolkit(
        ctrl=ctrl,
        runner=MagicMock(),
        memory=mem,
        guard=SafetyGuard(tmp_path / "guard2.json"),
        gamedata=gd,
        device_lock=DeviceLock(tmp_path / "dev.lock"),
        maa_config_dir=tmp_path / "maa_cfg",
        ui_navigator=ui_nav,
        sleep_fn=lambda _: None,
    )
    tk._find_and_tap_stage_on_map = MagicMock(return_value=(True, "opened_stage_detail"))  # type: ignore[method-assign]
    tasks, _, status, err = tk._navigate_to_stage_locked("LS-5", time.perf_counter(), attach_snapshot=False)
    assert err is None and status == "opened_stage_detail"
    ui_nav.go_supply_family.assert_called_once_with("LS")
    tk._find_and_tap_stage_on_map.assert_called_once_with("LS-5")

    # 4) DAILY prerequisite gate blocks LS-2 when LS-1 is not cleared!
    mem2 = CoalaMemory(tmp_path / "mem2", gamedata=gd)
    mem2.ledger.commit_stage_result(stage_code="0-1", victory=True, stars=3, used_support=False, source="test")
    tk2 = MaaToolkit(
        ctrl=ctrl,
        runner=MagicMock(),
        memory=mem2,
        guard=SafetyGuard(tmp_path / "guard3.json"),
        gamedata=gd,
        device_lock=DeviceLock(tmp_path / "dev2.lock"),
        maa_config_dir=tmp_path / "maa_cfg2",
        sleep_fn=lambda _: None,
    )
    prereq_err = tk2._check_main_prereq_locked("LS-2", time.perf_counter())
    assert prereq_err is not None and "LS-1" in prereq_err.error


def test_p0_7_train_no_box_brick_stars_none_not_coerced_and_support_deadlock(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    mem.ledger.commit_box_scan([{"id": "char_002_amiya", "name": "阿米娅", "rarity": 5, "elite": 0, "level": 50, "own": True}])
    guard = SafetyGuard(tmp_path / "guard.json")
    runner = MagicMock()
    runner.run_cli.return_value = (0, "AllTasksCompleted", "")
    ctrl = MagicMock()
    ctrl.external_maa_busy = False
    tk = MaaToolkit(
        ctrl=ctrl,
        runner=runner,
        memory=mem,
        guard=guard,
        gamedata=gd,
        device_lock=DeviceLock(tmp_path / "dev.lock"),
        maa_config_dir=tmp_path / "maa_cfg",
        sleep_fn=lambda _: None,
    )

    # 1) maa_train_operator MUST invalidate roster instead of blindly committing unverified elite=1!
    train_res = tk.maa_train_operator("阿米娅", target_elite=1)
    assert train_res.ok is True
    assert mem.read_ledger_snapshot().roster_status == "stale"
    # Subsequent box scan showing real elite=0 lv=50 (if MAA skipped due to missing chips) MUST SUCCEED!
    rescan = mem.ledger.commit_box_scan([{"id": "char_002_amiya", "name": "阿米娅", "rarity": 5, "elite": 0, "level": 50, "own": True}])
    assert rescan["ok"] is True

    # 2) maa_auto_battle MUST NOT coerce explicit stars=None to 3 or save unverified copilot!
    tk.maa_copilot = MagicMock(  # type: ignore[method-assign]
        return_value=ToolResult(ok=True, code=ErrorCode.OK, data={"battle_outcome": "victory", "stage_code": "1-3", "stars": None})
    )
    auto_res = tk.maa_auto_battle("1-3", max_attempts=1)
    assert auto_res.ok is True
    assert auto_res.data["stars"] is None
    assert auto_res.data["saved_copilot"] is False

    # 3) Support-cleared 3★ stage deadlock broken: push_stage(support_mode="off") passes force_replay=True!
    mem.ledger.commit_stage_result(stage_code="LS-2", victory=True, stars=3, used_support=True, source="maa_copilot")
    maa_mock = MagicMock()
    maa_mock.maa_auto_battle.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"stage_code": "LS-2", "stars": 3})
    state = RuntimeState()
    orch = FixedActionExecutor(
        maa_toolkit=maa_mock,
        fast_skills=MagicMock(),
        ui_toolkit=MagicMock(),
        system1_reflex=None,
        memory=mem,
        guard=guard,
        gamedata=gd,
        state_getter=lambda: state,
        state_saver=lambda s: None,
        lock=threading.RLock(),
    )
    push_res, _ = orch.execute_push_stage(stage="LS-2", support_mode="off")
    assert push_res.ok is True
    assert maa_mock.maa_auto_battle.call_args.kwargs.get("force_replay") is True

    # 4) raise_operator with BOTH target_elite=1 and target_level=20 runs promote THEN post-elite levelup!
    fast_mock = MagicMock()
    fast_mock.fast_levelup_operator.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"before_lv": 1, "after_lv": 20})
    maa_mock.maa_train_operator.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"operator": "阿米娅"})
    orch.fast_skills = fast_mock
    r_res, _ = orch.execute_raise_operator(operator_name="阿米娅", target_elite=1, target_level=20)
    assert r_res.ok is True
    maa_mock.maa_train_operator.assert_called_once()
    fast_mock.fast_levelup_operator.assert_called_once_with(operator_name="阿米娅", target_level=20)


def test_p0_9_failure_classification_and_fast_skills_slot_tolerance() -> None:
    # Attribution alignment: mid_collapse -> combat_mid_defeat, late_pressure_or_unknown -> combat_late_defeat.
    cat_mid, _ = classify_failure(
        ToolResult(ok=False, code=ErrorCode.VERIFICATION_FAILED, error="defeat", data={"attribution": "mid_collapse"}),
        kind="push_stage",
    )
    assert cat_mid == FailureCategory.COMBAT_MID_DEFEAT.value
    cat_late, _ = classify_failure(
        ToolResult(ok=False, code=ErrorCode.VERIFICATION_FAILED, error="defeat", data={"attribution": "late_pressure_or_unknown"}),
        kind="push_stage",
    )
    assert cat_late == FailureCategory.COMBAT_LATE_DEFEAT.value

    # Explicit nav_failed overrides MODAL_OBSTRUCTED.
    cat_nav, _ = classify_failure(
        ToolResult(ok=False, code=ErrorCode.MODAL_OBSTRUCTED, error="nav", data={"failure_category": "nav_failed"}),
        kind="raise_operator",
    )
    assert cat_nav == FailureCategory.NAV_FAILED.value

    # Mid-battle StallTimeout is NOT classified as NAV_FAILED.
    cat_to, _ = classify_failure(
        ToolResult(ok=False, code=ErrorCode.TIMEOUT, error="StallTimeout", data={"stall_timeout": True}),
        kind="push_stage",
    )
    assert cat_to == FailureCategory.UNKNOWN_UI_STUCK.value

    # Spatial tolerance handles 1-3px YOLO bbox jitter on depleted EXP slots.
    assert _is_slot_depleted((248, 591), {(246, 592)}) is True
    assert _is_slot_depleted((388, 591), {(246, 592)}) is False


def test_p2_7_auto_planner_14_22_and_battle_engine_no_backwards_stage(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    planner = TacticalAutoPlanner(gd)
    variants = planner.generate_variants("14-22", [])
    assert len(variants) >= 1

    # BattleEngine._record_victory_once MUST NOT regress current_main_stage backwards on replay,
    # and MUST NOT fabricate 3★ when initial_hp < stage max_life!
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    mem.update_snapshot(current_main_stage="2-3")
    be = TacticalBattleEngine(
        ctrl=MagicMock(),
        perception=MagicMock(),
        hud_parser=MagicMock(detect_settlement_stars=MagicMock(return_value=None)),
        gamedata=gd,
        guard=SafetyGuard(tmp_path / "guard.json"),
        memory=mem,
        device_lock=DeviceLock(tmp_path / "dev.lock"),
    )
    # 1-7 has max_life=3; simulate mid-battle takeover where HP was already 2/3 -> must record 2★, not 3★!
    be._initial_hp = 2
    be._min_hp = 2
    be._record_victory_once("1-7")
    assert mem.get_snapshot().current_main_stage == "2-3"
    assert "1-7" not in mem.read_ledger_snapshot().verified_3star_codes()


# ---------------------------------------------------------------------------
# Batch 4: H.264 Queue Capacity, RuntimeConfig Default & BridgeBrief revision
# ---------------------------------------------------------------------------


def test_p2_6_h264_queue_delivery_counts_keyframe_as_two_slots() -> None:
    async def _run() -> None:
        loop = asyncio.get_running_loop()
        hub = H264StreamHub("127.0.0.1:5555")
        sub = _Subscriber(queue=asyncio.Queue(maxsize=hub._QUEUE_SIZE), loop=loop)
        with hub._lock:
            hub._queue_delivery(sub, b"\x01kf", b"\x02meta")
            for i in range(4):
                hub._queue_delivery(sub, b"\x00d" + bytes([i]), None)
            # 1 keyframe (2 slots) + 4 deltas (4 slots) == 6 slots -> NO gap!
            assert sub.pending_gap is False
        hub._drain_pending(sub)
        assert sub.waiting_for_keyframe is False
        assert sub.queue.qsize() == 6

    asyncio.run(_run())


def test_batch4_strategic_default_and_bridge_brief_ledger_revision(tmp_path: Path) -> None:
    assert RuntimeConfig().strategic_mode is True
    rt, mem = _make_runtime(tmp_path)
    try:
        b1 = rt.get_bridge_brief()
        mem.ledger.commit_depot_scan([{"id": "2001", "name": "基础作战记录", "count": 10}])
        b2 = rt.get_bridge_brief()
        assert b2.ledger_revision > b1.ledger_revision
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# Live Incident Regressions (Restart Resume, Autonomous Preempt Self-Kill,
# LLM Thinking Event, QuickSwitch Escape, Home Stage Unlock, Daily Visit/Infrast)
# ---------------------------------------------------------------------------


def test_live_fix_1_close_preserves_enabled_for_auto_resume(tmp_path: Path) -> None:
    started = threading.Event()
    unblock = threading.Event()

    def _run_cycle(**kw: Any) -> CycleResult:
        started.set()
        unblock.wait(timeout=2.0)
        return CycleResult(phase=AutonomyPhase.IDLE, outcome="progress", summary="ok")

    rt, mem = _make_runtime(tmp_path)
    rt.agent.run_cycle = _run_cycle  # type: ignore[method-assign]
    try:
        res = rt.start(continuous=True)
        assert res["ok"] is True
        assert started.wait(timeout=2.0)
        assert mem.load_runtime_config().enabled is True
    finally:
        unblock.set()
        rt.close()

    # Graceful shutdown via close() MUST preserve enabled=True so auto_resume_if_enabled works on reboot.
    assert mem.load_runtime_config().enabled is True

    rt2, _ = _make_runtime(tmp_path)
    rt2.agent.run_cycle = lambda **kw: CycleResult(phase=AutonomyPhase.IDLE, outcome="progress")  # type: ignore[method-assign]
    try:
        assert rt2.auto_resume_if_enabled() is True
        assert rt2.get_status().running is True
        # Explicit user stop() MUST still persist enabled=False.
        rt2.stop()
        assert mem.load_runtime_config().enabled is False
    finally:
        rt2.close()


def test_live_fix_2_repeated_autonomous_start_does_not_kill_active_cycle(tmp_path: Path) -> None:
    entered = threading.Event()
    release = threading.Event()
    saw_stop_during_cycle: list[bool] = []
    cycles_completed = 0

    def _run_cycle(**kw: Any) -> CycleResult:
        nonlocal cycles_completed
        stop_ev: threading.Event | None = kw.get("stop_event")
        entered.set()
        release.wait(timeout=2.0)
        saw_stop_during_cycle.append(bool(stop_ev is not None and stop_ev.is_set()))
        cycles_completed += 1
        return CycleResult(phase=AutonomyPhase.IDLE, outcome="progress", summary="完成推进")

    rt, _ = _make_runtime(tmp_path)
    rt.agent.run_cycle = _run_cycle  # type: ignore[method-assign]
    try:
        rt.start(continuous=True)
        assert entered.wait(timeout=2.0)

        # Repeated clicks on「启动全权自主托管」send preempt=True, reset_objective=True while already autonomous.
        r2 = rt.start(continuous=True, objective="", preempt=True, reset_objective=True)
        r3 = rt.start(continuous=True, objective="", preempt=True, reset_objective=True)
        assert r2["ok"] is True and r2.get("already_running") is True
        assert r3["ok"] is True and r3.get("already_running") is True
        assert not rt._stop_event.is_set()

        release.set()
        deadline = time.monotonic() + 2.0
        while cycles_completed < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert saw_stop_during_cycle and saw_stop_during_cycle[0] is False
    finally:
        release.set()
        rt.close()


def test_live_fix_3_replan_stop_preserves_last_diary_and_emits_llm_thinking(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    guard = SafetyGuard(tmp_path / "guard.json")
    events: list[RuntimeEvent] = []

    def _complete(*args: Any, **kwargs: Any) -> dict[str, Any]:
        # By the time complete() runs, the pre-LLM thinking event MUST already be emitted!
        assert any(e.kind == "system" and e.detail.get("llm_thinking") is True for e in events)
        return {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "思考完毕",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "sleep_until_next",
                                    "arguments": json.dumps({"minutes": 0, "outcome": "progress", "summary": "本轮结束"}),
                                },
                            }
                        ],
                    },
                }
            ]
        }

    llm = SimpleNamespace(complete=_complete, provider_id="mock", model="mock-llm")
    tools = MagicMock()
    tools.openai_tools.return_value = []
    tools.ui_toolkit = None
    tools.mission_enqueuer = None
    tools.maa_toolkit = None
    tools.knowledge_base = None
    tools.dispatch.return_value = ToolResult(
        ok=True,
        code=ErrorCode.OK,
        data={"finished": True, "outcome": "progress", "sleep_minutes": 0, "summary": "本轮结束"},
    )
    agent = DafeiyuReActAgent(
        llm_client=llm,
        tools=tools,
        memory=mem,
        guard=guard,
        gamedata=gd,
        ui_toolkit=None,
        system1_reflex=None,
        context_manager=ContextManager(),
        strategist=None,
    )
    res = agent.run_cycle(objective="", max_steps=2, mode="strategic", emit_event=events.append)
    assert res.outcome == "progress"
    assert any(e.kind == "system" and e.detail.get("llm_thinking") is True for e in events)

    # Also verify runtime._emit_event updates last_step for llm_thinking and preserves last_diary on replan stop.
    rt, _ = _make_runtime(tmp_path / "rt_diary")
    try:
        thinking_ev = next(e for e in events if e.kind == "system" and e.detail.get("llm_thinking") is True)
        rt._emit_event(thinking_ev)
        assert "正在请求大模型思考决策" in rt.get_status().last_step
    finally:
        rt.close()


def test_live_fix_4_quickswitch_escape_rotates_and_fails_fast(tmp_path: Path) -> None:
    ctrl = MagicMock()
    ctrl.screencap_bgr.return_value = _blank_frame()
    ctrl.tap.return_value = True
    seq = {"i": 0}

    def _obs_qs(_frame: Any, **kw: Any) -> Any:
        # Distinct dhash per call so same_streak stays 0 after oscillation triggers use_back_escape.
        seq["i"] += 1
        return SimpleNamespace(
            scene="UNKNOWN",
            scene_confidence=0.2,
            ocr_lines=["首页", "终端", "干员", "基建"],
            marks=[
                UIMark(id=1, kind="text", text="首页", cx=93, cy=280, box=(60, 260, 120, 300)),
                UIMark(id=2, kind="text", text="终端", cx=530, cy=95, box=(500, 75, 560, 115)),
                UIMark(id=3, kind="text", text="干员", cx=307, cy=281, box=(280, 260, 340, 300)),
                UIMark(id=4, kind="icon", ui_class="btn_back", confidence=0.9, cx=82, cy=42, box=(50, 20, 110, 60)),
            ],
            signature=SimpleNamespace(dhash=f"qs_{seq['i']}", stable_tokens=("首页", f"t{seq['i']}")),
        )

    nav = PythonUINavigator(
        ctrl=ctrl,
        perception=SimpleNamespace(observe=_obs_qs),
        ocr=None,
        guard=SafetyGuard(tmp_path / "guard.json"),
        sleep_fn=lambda _: None,
        max_steps=12,
    )
    # Trigger same_streak>=1 by keeping first two frames identical, then changing frames while stuck in QUICK_SWITCH_OPEN.
    orig_sig = nav._frame_sig_key
    calls = {"n": 0}

    def _sig(obs: Any, page: str) -> tuple[Any, ...]:
        calls["n"] += 1
        if calls["n"] <= 2:
            return (page, "same", ("首页",))
        return orig_sig(obs, page)

    nav._frame_sig_key = _sig  # type: ignore[method-assign]
    res = nav.go_core_page("terminal")
    assert res.ok is False
    steps = list(res.data.get("steps") or [])
    # Must NOT burn 12 steps repeating dismiss_qs; must rotate dismiss -> back -> qs_home_escape and fail fast!
    assert len(steps) <= 6
    assert any("dismiss_qs" in s for s in steps)
    assert any("tap:back" in s for s in steps)
    assert any("qs_home_escape" in s for s in steps)


def test_live_fix_5_prereq_gate_trusts_verified_home_current_main_stage(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    # Local stage_facts has S2-1 cleared (missing 2-2), while HOME HUD verified current_main_stage=S2-2.
    mem.ledger.commit_stage_result(stage_code="S2-1", victory=True, stars=2, used_support=False, source="test")
    mem.ledger.reconcile_main_stage("S2-2", source="hud_roi:home", confidence=0.95)

    tk = MaaToolkit(
        ctrl=MagicMock(),
        runner=MagicMock(),
        memory=mem,
        guard=SafetyGuard(tmp_path / "guard.json"),
        gamedata=gd,
        device_lock=DeviceLock(tmp_path / "dev.lock"),
        maa_config_dir=tmp_path / "maa_cfg",
        sleep_fn=lambda _: None,
    )
    # S2-2 MUST be allowed because verified Home HUD already shows S2-2!
    assert tk._check_main_prereq_locked("S2-2", time.perf_counter()) is None
    # S2-3 (strictly beyond S2-2) MUST still be blocked!
    s23_err = tk._check_main_prereq_locked("S2-3", time.perf_counter())
    assert s23_err is not None and s23_err.code == ErrorCode.BAD_ARGS


def test_live_fix_6_daily_visit_friends_and_unbuilt_infrast_breaker(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    ctrl = MagicMock()
    ctrl.external_maa_busy = False
    runner = MagicMock()
    cfg_dir = tmp_path / "maa_cfg"
    tk = MaaToolkit(
        ctrl=ctrl,
        runner=runner,
        memory=mem,
        guard=SafetyGuard(tmp_path / "guard.json"),
        gamedata=gd,
        device_lock=DeviceLock(tmp_path / "dev.lock"),
        maa_config_dir=cfg_dir,
        sleep_fn=lambda _: None,
    )

    captured_tomls: list[str] = []
    call_idx = {"n": 0}

    def _fake_cli(args: list[str], timeout_s: int = 300) -> tuple[int, str, str]:
        call_idx["n"] += 1
        captured_tomls.append((cfg_dir / "tasks" / f"{args[1]}.toml").read_text(encoding="utf-8"))
        if call_idx["n"] == 1:
            # Simulate live M4 timeout with unbuilt Infrast rooms + Reception failure!
            return (
                124,
                "",
                "MaaCore 作业超时（SubTaskError(subtask=InfrastPowerTask, taskchain=Infrast); "
                "SubTaskError(subtask=InfrastOfficeTask, taskchain=Infrast); "
                "SubTaskError(subtask=InfrastControlTask, taskchain=Infrast); "
                "SubTaskError(subtask=InfrastReceptionTask, taskchain=Infrast)）",
            )
        return 0, "AllTasksCompleted", ""

    runner.run_cli.side_effect = _fake_cli

    # Call 1: fresh day -> includes visit_friends=true and all 7 facilities; hits timeout with SubTaskErrors.
    r1 = tk.maa_daily(["award", "infrast", "mall"])
    assert r1.ok is False
    assert "visit_friends = true" in captured_tomls[0]
    assert '"Power"' in captured_tomls[0] and '"Reception"' in captured_tomls[0]

    # Call 2 (same day): visit_friends MUST be false (never touches Friends screen again today!),
    # and unbuilt Power/Office/Control/Reception MUST be stripped from Infrast!
    r2 = tk.maa_daily(["award", "infrast", "mall"])
    assert r2.ok is True
    assert "visit_friends = false" in captured_tomls[1]
    assert '"Power"' not in captured_tomls[1]
    assert '"Office"' not in captured_tomls[1]
    assert '"Control"' not in captured_tomls[1]
    assert '"Reception"' not in captured_tomls[1]
    assert '"Mfg"' in captured_tomls[1] and '"Trade"' in captured_tomls[1] and '"Dorm"' in captured_tomls[1]
    assert "reception_clue_exchange = false" in captured_tomls[1]

    # Also verify a fresh day succeeds once with visit_friends=true and auto-skips visit_friends on the 2nd call!
    tk._daily_module_guard_path.unlink(missing_ok=True)
    captured_tomls.clear()
    call_idx["n"] = 10
    assert tk.maa_daily(["mall"]).ok is True
    assert "visit_friends = true" in captured_tomls[0]
    assert tk.maa_daily(["mall"]).ok is True
    assert "visit_friends = false" in captured_tomls[1]


# ---------------------------------------------------------------------------
# Full-Chain Friend Support Regressions (Solo Filler, Elite Cap Anchor,
# SupportUnitUsage/Name, Failure Tracking, Breakthrough Breaker, Auto-Support)
# ---------------------------------------------------------------------------


def test_support_chain_1_maacore_backend_parses_support_name_user_additional_and_strips_on_cli_fallback(
    tmp_path: Path,
) -> None:
    from ak_v3.engines.maacore_backend import (
        _copilot_task,
        _format_error_event,
        _strip_native_only_copilot_args,
    )

    cop = tmp_path / "50613.json"
    cop.write_text(
        json.dumps(
            {
                "stage_name": "sub_02-03",
                "opers": [{"name": "娜仁图亚", "skill": 1}],
                "actions": [{"type": "Deploy", "name": "娜仁图亚", "location": [6, 2], "direction": "Right"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    args = [
        "copilot",
        str(cop),
        "--batch",
        "--raid",
        "normal",
        "--loop-times",
        "1",
        "--formation",
        "--support-unit-usage",
        "2",
        "--support-unit-name",
        "娜仁图亚",
        "--user-additional",
        json.dumps([{"name": "阿米娅", "skill": 0}], ensure_ascii=False),
        "--auto-nav",
    ]
    tasks = _copilot_task(args)
    assert tasks is not None and len(tasks) == 1
    task_name, params = tasks[0]
    assert task_name == "Copilot"
    assert params["formation"] is True
    assert params["support_unit_usage"] == 2
    assert params["support_unit_name"] == "娜仁图亚"
    assert params["user_additional"] == [{"name": "阿米娅", "skill": 0}]
    assert params["use_sanity_potion"] is False

    # CLI fallback MUST strip all MaaCore-native-only copilot flags cleanly.
    stripped = _strip_native_only_copilot_args(args + ["--add-trust"])
    assert "--auto-nav" not in stripped
    assert "--add-trust" not in stripped
    assert "--support-unit-name" not in stripped and "娜仁图亚" not in stripped
    assert "--user-additional" not in stripped
    assert "--support-unit-usage" in stripped and "2" in stripped

    # _format_error_event MUST retain MaaCore's why="OperatorMissing" field.
    formatted = _format_error_event(
        "SubTaskError",
        {"subtask": "BattleFormationTask", "taskchain": "Copilot", "why": "OperatorMissing"},
    )
    assert "why=OperatorMissing" in formatted
    assert "subtask=BattleFormationTask" in formatted


def test_support_chain_2_solo_support_filler_elite_anchor_12_cap_and_used_support_accuracy(
    tmp_path: Path,
) -> None:
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    guard = SafetyGuard(tmp_path / "guard.json")
    cfg_dir = tmp_path / "maa_cfg"
    (cfg_dir / "tasks").mkdir(parents=True)
    cache_dir = tmp_path / "prts_cache"
    cache_dir.mkdir(parents=True)

    solo_json = {
        "stage_name": "sub_02-03",
        "opers": [{"name": "娜仁图亚", "skill": 1}],
        "groups": [],
        "actions": [{"type": "Deploy", "name": "娜仁图亚", "location": [6, 2], "direction": "Right"}],
    }
    (cache_dir / "50613.json").write_text(json.dumps(solo_json, ensure_ascii=False), encoding="utf-8")

    # 1) E0 account running solo-support prts://50613 -> injects highest-level owned op (阿米娅) + support_unit_name!
    mem.save_box(
        [
            {"name": "阿米娅", "rarity": 5, "elite": 0, "level": 39, "own": True},
            {"name": "银灰", "rarity": 6, "elite": 0, "level": 36, "own": True},
            {"name": "芬", "rarity": 3, "elite": 0, "level": 27, "own": True},
        ]
    )
    captured_args: list[list[str]] = []
    runner = MagicMock()
    runner.prts_cache_dir = cache_dir

    def _ok_cli(args: list[str], timeout_s: int = 300) -> tuple[int, str, str]:
        captured_args.append(list(args))
        return 0, "AllTasksCompleted", ""

    runner.run_cli.side_effect = _ok_cli
    tk = MaaToolkit(
        ctrl=MagicMock(),
        runner=runner,
        memory=mem,
        guard=guard,
        gamedata=gd,
        device_lock=DeviceLock(tmp_path / "dev.lock"),
        maa_config_dir=cfg_dir,
        prts_cache_dir=cache_dir,
        sleep_fn=lambda _: None,
    )

    res = tk.maa_copilot("prts://50613", formation=True, support_usage=2, auto_navigate=False)
    assert res.ok is True
    assert res.data["used_support"] is True
    assert res.data["support_unit_name"] == "娜仁图亚"
    assert res.data["user_additional"] == [{"name": "阿米娅", "skill": 0}]
    assert res.data["auto_filler_reason"] == "solo_support_min_own"
    cli_call = captured_args[-1]
    assert "--support-unit-name" in cli_call and cli_call[cli_call.index("--support-unit-name") + 1] == "娜仁图亚"
    assert "--user-additional" in cli_call
    assert json.loads(cli_call[cli_call.index("--user-additional") + 1]) == [{"name": "阿米娅", "skill": 0}]

    # 2) E2 account running low-elite own squad + support -> injects E2 桃金娘 as elite-cap anchor!
    low_with_sup = tmp_path / "low_with_sup.json"
    low_with_sup.write_text(
        json.dumps(
            {
                "stage_name": "main_02-03",
                "opers": [{"name": "芬", "skill": 1}, {"name": "娜仁图亚", "skill": 1}],
                "groups": [],
                "actions": [{"type": "Deploy", "name": "娜仁图亚", "location": [6, 2], "direction": "Right"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    mem.save_box(
        [
            {"name": "芬", "rarity": 3, "elite": 0, "level": 30, "own": True},
            {"name": "阿米娅", "rarity": 5, "elite": 0, "level": 40, "own": True},
            {"name": "桃金娘", "rarity": 4, "elite": 2, "level": 1, "own": True},
        ]
    )
    plan_e2 = tk._plan_copilot_support_and_fillers(str(low_with_sup), formation=True, support_usage=1)
    assert plan_e2["user_additional"] == [{"name": "桃金娘", "skill": 0}]
    assert plan_e2["auto_filler_reason"] == "support_elite_cap_anchor"

    # 3) 12-operator full-squad copilot MUST NOT inject a 13th operator!
    full12 = tmp_path / "full12.json"
    own11 = ["芬", "米格鲁", "杰西卡", "流星", "芙蓉", "安赛尔", "克洛丝", "炎熔", "史都华德", "翎羽", "黑角"]
    full12.write_text(
        json.dumps(
            {
                "stage_name": "main_02-03",
                "opers": [{"name": n, "skill": 1} for n in own11] + [{"name": "娜仁图亚", "skill": 1}],
                "groups": [],
                "actions": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    mem.save_box(
        [{"name": n, "rarity": 3, "elite": 0, "level": 30, "own": True} for n in own11]
        + [{"name": "桃金娘", "rarity": 4, "elite": 2, "level": 1, "own": True}]
    )
    plan_12 = tk._plan_copilot_support_and_fillers(str(full12), formation=True, support_usage=1)
    assert plan_12["user_additional"] == []

    # 4) Truly unscanned empty box solo-support copilot -> falls back to --add-trust!
    mem_empty = CoalaMemory(tmp_path / "mem_empty", gamedata=gd)
    tk_empty = MaaToolkit(
        ctrl=MagicMock(),
        runner=runner,
        memory=mem_empty,
        guard=guard,
        gamedata=gd,
        device_lock=DeviceLock(tmp_path / "dev_empty.lock"),
        maa_config_dir=cfg_dir,
        prts_cache_dir=cache_dir,
        sleep_fn=lambda _: None,
    )
    plan_empty = tk_empty._plan_copilot_support_and_fillers("prts://50613", formation=True, support_usage=2)
    assert plan_empty["add_trust"] is True
    assert plan_empty["auto_filler_reason"] == "solo_support_add_trust_fallback"

    # 5) support_usage=1 (WhenNeeded) with 0 missing operators -> will_use_support=False!
    all_owned = tmp_path / "all_owned.json"
    all_owned.write_text(
        json.dumps(
            {"stage_name": "main_02-03", "opers": [{"name": "芬", "skill": 1}], "groups": [], "actions": []},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    mem.save_box([{"name": "芬", "rarity": 3, "elite": 0, "level": 30, "own": True}])
    plan_no_sup = tk._plan_copilot_support_and_fillers(str(all_owned), formation=True, support_usage=1)
    assert plan_no_sup["will_use_support"] is False
    assert plan_no_sup["user_additional"] == []


def test_support_chain_3_battle_process_and_operator_missing_record_failed_copilots(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    mem.save_box([{"name": "阿米娅", "rarity": 5, "elite": 0, "level": 39, "own": True}])
    guard = SafetyGuard(tmp_path / "guard.json")
    cfg_dir = tmp_path / "maa_cfg"
    (cfg_dir / "tasks").mkdir(parents=True)
    cache_dir = tmp_path / "prts_cache"
    cache_dir.mkdir(parents=True)

    for pid, sid in (("50613", "sub_02-03"), ("50602", "main_02-03")):
        (cache_dir / f"{pid}.json").write_text(
            json.dumps({"stage_name": sid, "opers": [{"name": "娜仁图亚", "skill": 1}], "actions": []}, ensure_ascii=False),
            encoding="utf-8",
        )

    runner = MagicMock()
    runner.prts_cache_dir = cache_dir
    hud_parser = MagicMock()
    hud_parser.parse_hud.return_value = SimpleNamespace(
        sub_state=BattleSubState.NON_BATTLE,
        paused=False,
        modal_reason="",
        model_dump=lambda mode="json": {"sub_state": "non_battle"},
    )
    ctrl = MagicMock()
    ctrl.screencap.return_value = np.full((720, 1280, 3), 120, dtype=np.uint8)

    tk = MaaToolkit(
        ctrl=ctrl,
        runner=runner,
        memory=mem,
        guard=guard,
        gamedata=gd,
        device_lock=DeviceLock(tmp_path / "dev.lock"),
        maa_config_dir=cfg_dir,
        prts_cache_dir=cache_dir,
        hud_parser=hud_parser,
        sleep_fn=lambda _: None,
    )

    # Case A: BattleProcessTask error landing on NON_BATTLE MUST record failed_copilots["50613"]
    # without falsely tripping stage_failures when max_kills is None.
    runner.run_cli.return_value = (
        1,
        "SubTaskError BattleProcessTask",
        "MaaCore 作业失败或已停止: SubTaskError(subtask=BattleProcessTask, taskchain=Copilot); TaskChainError(taskchain=Copilot)",
    )
    r1 = tk.maa_copilot("prts://50613", formation=True, support_usage=2, auto_navigate=False)
    assert r1.ok is False
    failed_map = tk._load_failed_copilots()
    assert "50613" in failed_map and failed_map["50613"]["fail_count"] >= 1
    assert tk.get_stage_failure_status("S2-3")["fail_count"] == 0

    # Case B: BattleFormationTask OperatorMissing MUST record failed_copilots["50602"] and NOT emit pre-nav hint.
    runner.run_cli.return_value = (
        1,
        "SubTaskError OperatorMissing",
        "MaaCore 作业失败或已停止: SubTaskError(subtask=BattleFormationTask, taskchain=Copilot, why=OperatorMissing)",
    )
    r2 = tk.maa_copilot("prts://50602", formation=True, support_usage=2, auto_navigate=False)
    assert r2.ok is False
    failed_map2 = tk._load_failed_copilots()
    assert "50602" in failed_map2 and failed_map2["50602"]["fail_count"] >= 1
    assert "自动编队或助战" in (r2.hint or "")
    assert tk.get_stage_failure_status("2-3")["fail_count"] == 0


def test_support_chain_4_tripped_stage_allows_bounded_untried_support_breakthrough(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    mem.save_box([{"name": "阿米娅", "rarity": 5, "elite": 0, "level": 39, "own": True}])
    guard = SafetyGuard(tmp_path / "guard.json")
    cfg_dir = tmp_path / "maa_cfg"
    (cfg_dir / "tasks").mkdir(parents=True)
    cache_dir = tmp_path / "prts_cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / "50613.json").write_text(
        json.dumps({"stage_name": "sub_02-03", "opers": [{"name": "娜仁图亚", "skill": 1}], "actions": []}, ensure_ascii=False),
        encoding="utf-8",
    )

    runner = MagicMock()
    runner.prts_cache_dir = cache_dir
    runner.run_cli.return_value = (0, "AllTasksCompleted", "")
    tk = MaaToolkit(
        ctrl=MagicMock(),
        runner=runner,
        memory=mem,
        guard=guard,
        gamedata=gd,
        device_lock=DeviceLock(tmp_path / "dev.lock"),
        maa_config_dir=cfg_dir,
        prts_cache_dir=cache_dir,
        sleep_fn=lambda _: None,
    )

    # Simulate S2-3 already failed twice with local 0-support auto_battle plans (advisory tripped=True).
    tk._record_stage_failure("S2-3", "/tmp/S2-3_variant_a.json", "作战失败/理智返还")
    tk._record_stage_failure("S2-3", "/tmp/S2-3_variant_c.json", "作战失败/理智返还")
    assert tk.get_stage_failure_status("S2-3")["tripped"] is True

    # Stage failures are soft advisory hints ONLY — neither 0-support nor support-carry copilots are hard-refused!
    r_no_sup = tk.maa_copilot("prts://50613", formation=True, support_usage=0, auto_navigate=False)
    assert r_no_sup.ok is True

    tk._record_stage_failure("S2-3", "/tmp/S2-3_variant_a.json", "作战失败/理智返还")
    tk._record_stage_failure("S2-3", "/tmp/S2-3_variant_c.json", "作战失败/理智返还")
    r_sup = tk.maa_copilot("prts://50613", formation=True, support_usage=2, auto_navigate=False)
    assert r_sup.ok is True

    # Even if the same support copilot previously failed, re-running is still allowed (never hard-refused).
    tk._record_stage_failure("S2-3", "/tmp/S2-3_variant_a.json", "作战失败/理智返还")
    tk._record_stage_failure("S2-3", "/tmp/S2-3_variant_c.json", "作战失败/理智返还")
    tk._record_copilot_failure("50613", "BattleProcessTask")
    r_sup_repeat = tk.maa_copilot("prts://50613", formation=True, support_usage=2, auto_navigate=False)
    assert r_sup_repeat.ok is True


def test_support_chain_5_orchestrator_auto_support_multi_candidate_and_breaker_scope(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    mem.save_box([{"name": "阿米娅", "rarity": 5, "elite": 0, "level": 20, "own": True}])
    guard = SafetyGuard(tmp_path / "guard.json")
    state = RuntimeState()

    maa = MagicMock()
    maa.get_stage_failure_status.return_value = {"fail_count": 1, "tripped": False}
    orch = FixedActionExecutor(
        maa_toolkit=maa,
        fast_skills=None,
        ui_toolkit=MagicMock(),
        system1_reflex=None,
        memory=mem,
        guard=guard,
        gamedata=gd,
        state_getter=lambda: state,
        state_saver=lambda s: None,
        lock=threading.RLock(),
    )

    # 1) Empty friend_supports.json MUST NOT block support_mode="auto" on failed main stage S2-3,
    #    and MUST stay off for resource stage LS-2 in "auto" mode (but True in "prefer").
    assert mem.get_friend_supports() == []
    assert orch._should_try_friend_support("S2-3", "auto") is True
    assert orch._should_try_friend_support("LS-2", "auto") is False
    assert orch._should_try_friend_support("LS-2", "prefer") is True

    # 2) Multi-candidate fallback: candidate #1 fails -> tries candidate #2 and succeeds without wiping via maa_auto_battle!
    maa.find_support_carry_copilots.return_value = [
        {"uri": "prts://50613", "title": "娜仁图亚单人", "missing_opers": ["娜仁图亚"]},
        {"uri": "prts://88888", "title": "维什戴尔单人", "missing_opers": ["维什戴尔"]},
    ]
    maa.maa_copilot.side_effect = [
        ToolResult(ok=False, code=ErrorCode.MAA_FAILED, error="OperatorMissing"),
        ToolResult(ok=True, code=ErrorCode.OK, data={"stage_code": "S2-3", "used_support": True}),
    ]
    res_ok, rep_ok = orch.execute_push_stage(stage="S2-3", support_mode="prefer")
    assert res_ok.ok is True
    assert maa.maa_copilot.call_count == 2
    assert maa.maa_auto_battle.call_count == 0
    assert res_ok.data["execution_source"] == "support_copilot"
    assert len(res_ok.data["support_attempts"]) == 2
    assert rep_ok.attempts[0]["source"] == "support_copilot"

    # 3) Breaker scope: 2 failures on support_mode="auto" MUST NOT block switching to support_mode="prefer"!
    orch._consecutive_fails["push_stage:S2-3"] = 2
    maa.find_support_carry_copilots.return_value = [
        {"uri": "prts://50613", "title": "娜仁图亚单人", "missing_opers": ["娜仁图亚"]},
    ]
    maa.maa_copilot.side_effect = [
        ToolResult(ok=True, code=ErrorCode.OK, data={"stage_code": "S2-3", "used_support": True}),
    ]
    res_pref, _ = orch.execute_push_stage(stage="S2-3", support_mode="prefer")
    assert res_pref.ok is True
    assert "push_stage:S2-3" not in orch._consecutive_fails
    assert "push_stage:S2-3:PREFER" not in orch._consecutive_fails


def test_support_chain_6_dafeiyu_nav_json_has_squad_prep_stuck_fast_exit() -> None:
    nav_path = Path(__file__).resolve().parent.parent / "ak_v3" / "maa_nav_tasks" / "resource" / "tasks" / "dafeiyu_nav.json"
    doc = json.loads(nav_path.read_text(encoding="utf-8"))
    assert "Dafeiyu@SquadPrepStillVisible" in doc
    node = doc["Dafeiyu@SquadPrepStillVisible"]
    assert node["template"] == "BattleStartNormal.png"
    assert node["exceededNext"] == ["Stop"]
    for parent in ("BattleStart", "BattleStartNormal"):
        nxt = doc[parent]["next"]
        assert "Dafeiyu@SquadPrepStillVisible" in nxt
        assert nxt.index("Dafeiyu@SquadPrepStillVisible") < nxt.index("Dafeiyu@WaitBattleLoad")


def test_safety_guard_disabled_by_default_and_mall_cleanup_returns_home(tmp_path: Path) -> None:
    from ak_v3.contracts import GuardStatus, RuntimeConfig
    from ak_v3.engines.fast_skills import FastOperatorSkills

    assert GuardStatus().enabled is False
    assert RuntimeConfig().guard_enabled is False

    guard = SafetyGuard(tmp_path / "guard.json")
    assert guard.status().enabled is False

    # Credit Store free LMD popup ("购买物品") and Originite prompts never halt SafetyGuard or FastOperatorSkills.
    credit_popup = ["采购中心", "信用交易所", "龙门币", "售价 50 信用", "购买物品"]
    originite_popup = ["理智不足", "消耗至纯源石恢复理智", "确认购买"]
    for enabled in (False, True):
        guard.set_enabled(enabled)
        assert guard.check_screen_safety(credit_popup).safe is True
        assert guard.check_screen_safety(originite_popup).safe is True
        assert guard.check_action_safety("购买物品").safe is True
        assert guard.check_action_safety("消耗至纯源石").safe is True
    guard.set_enabled(False)

    fast = FastOperatorSkills(
        ctrl=MagicMock(),
        perception=MagicMock(),
        ocr=MagicMock(),
        gamedata=GameDataIndex(DATA_DIR),
        guard=guard,
        memory=CoalaMemory(tmp_path / "mem_fast"),
        device_lock=DeviceLock(tmp_path / "dev_fast.lock"),
        sleep_fn=lambda _: None,
    )
    assert fast._safety_block_reason(credit_popup) == ""
    assert fast._safety_block_reason(originite_popup) == ""
    assert guard.is_halted() is False

    # Post-mall cleanup in maa_daily navigates back to Home so Credit Store modals cannot leak to next task.
    from unittest.mock import create_autospec
    from ak_v3.contracts import DeviceControllerProtocol, MaaRunnerProtocol

    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    runner.run_cli.return_value = (0, "AllTasksCompleted", "")
    ui_nav = MagicMock()
    toolkit = MaaToolkit(
        ctrl,
        runner,
        CoalaMemory(tmp_path / "mem_daily"),
        guard,
        GameDataIndex(DATA_DIR),
        DeviceLock(tmp_path / "dev_daily.lock"),
        maa_config_dir=tmp_path / "maa_cfg",
        ui_navigator=ui_nav,
    )
    res_daily = toolkit.maa_daily(["award", "mall"])
    assert res_daily.ok is True
    ui_nav.navigate.assert_called_once_with("home")


def test_copilot_waits_for_live_battle_settle_and_never_falls_through_mid_battle(tmp_path: Path) -> None:
    from ak_v3.contracts import BattleHUDState, BattleSubState
    from ak_v3.brain.tools import ToolRegistry

    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    mem.save_box(
        [
            {"name": "阿米娅", "rarity": 5, "elite": 0, "level": 39, "own": True},
            {"name": "银灰", "rarity": 6, "elite": 0, "level": 38, "own": True},
        ]
    )
    guard = SafetyGuard(tmp_path / "guard.json")
    cache_dir = tmp_path / "prts_cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / "50613.json").write_text(
        json.dumps(
            {
                "stage_name": "sub_02-03",
                "opers": [{"name": "娜仁图亚", "skill": 1}],
                "actions": [
                    {"type": "Deploy", "name": "娜仁图亚", "location": [6, 2], "direction": "Right"},
                    {"type": "SpeedUp"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 1) Copilot without trailing SkillDaemon finishes while battle is live (FREE_COMBAT, paused=False):
    #    _wait_for_live_battle_settle MUST poll through combat -> VICTORY and record 3★ clear!
    ctrl = MagicMock()
    ctrl.external_maa_busy = False
    ctrl.screencap_bgr.return_value = np.full((720, 1280, 3), 90, dtype=np.uint8)
    runner = MagicMock()
    runner.prts_cache_dir = cache_dir
    runner.run_cli.return_value = (0, "AllTasksCompleted", "")
    hud_parser = MagicMock()
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=25, hp=5, enemies_left=65, enemies_total=72, paused=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=55, hp=5, enemies_left=30, enemies_total=72, paused=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=90, hp=5, enemies_left=5, enemies_total=72, paused=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(sub_state=BattleSubState.VICTORY),
    ]
    hud_parser.detect_settlement_stars.return_value = 3
    tk = MaaToolkit(
        ctrl=ctrl,
        runner=runner,
        memory=mem,
        guard=guard,
        gamedata=gd,
        device_lock=DeviceLock(tmp_path / "dev.lock"),
        maa_config_dir=tmp_path / "maa_cfg",
        prts_cache_dir=cache_dir,
        hud_parser=hud_parser,
        sleep_fn=lambda _: None,
    )
    res_win = tk.maa_copilot(
        "prts://50613",
        formation=True,
        support_usage=2,
        support_unit_name="娜仁图亚",
        user_additional=[{"name": "银灰", "skill": 0}],
        auto_navigate=False,
    )
    assert res_win.ok is True
    assert res_win.data["stars"] == 3
    assert res_win.data["used_support"] is True
    assert res_win.data["user_additional"] == [{"name": "银灰", "skill": 0}]
    assert res_win.data["battle_progress"]["max_kills"] == 67
    assert "--user-additional" in runner.run_cli.call_args.args[0]
    assert "银灰" in runner.run_cli.call_args.args[0][runner.run_cli.call_args.args[0].index("--user-additional") + 1]

    # 2) Orchestrator MUST NOT fall through to maa_auto_battle on in_battle_running or support_mode="prefer",
    #    and ToolRegistry MUST pass extra_operators=["银灰"] all the way into maa_copilot(user_additional=...).
    maa_mock = MagicMock()
    maa_mock.get_stage_failure_status.return_value = {"fail_count": 2, "tripped": True}
    maa_mock.find_support_carry_copilots.return_value = [
        {"uri": "prts://50613", "title": "娜仁图亚单人", "missing_opers": ["娜仁图亚"]},
    ]
    captured_copilot_kwargs: list[dict[str, Any]] = []

    def _fake_copilot(
        target: str,
        formation: bool = True,
        support_usage: int = 0,
        auto_navigate: bool = True,
        *,
        support_unit_name: str = "",
        user_additional: list[dict[str, Any]] | None = None,
    ) -> ToolResult:
        captured_copilot_kwargs.append(
            {"target": target, "support_unit_name": support_unit_name, "user_additional": user_additional}
        )
        return ToolResult(
            ok=False,
            code=ErrorCode.VERIFICATION_FAILED,
            error="战斗尚未结束",
            data={"battle_outcome": "in_battle_running"},
        )

    maa_mock.maa_copilot = _fake_copilot
    state = RuntimeState()
    orch = FixedActionExecutor(
        maa_toolkit=maa_mock,
        fast_skills=None,
        ui_toolkit=MagicMock(),
        system1_reflex=None,
        memory=mem,
        guard=guard,
        gamedata=gd,
        state_getter=lambda: state,
        state_saver=lambda s: None,
        lock=threading.RLock(),
    )
    reg = ToolRegistry(
        ui_toolkit=MagicMock(),
        battle_engine=MagicMock(),
        maa_toolkit=maa_mock,
        gamedata=gd,
        memory=mem,
        guard=guard,
        skills_dir=tmp_path / "skills",
        mission_enqueuer=orch,
    )
    r_push = reg.dispatch("push_stage", {"stage": "S2-3", "support_mode": "prefer", "extra_operators": ["银灰"]})
    assert r_push.ok is False
    assert r_push.data.get("battle_outcome") == "in_battle_running"
    assert maa_mock.maa_auto_battle.call_count == 0
    assert captured_copilot_kwargs and captured_copilot_kwargs[0]["user_additional"] == [{"name": "银灰", "skill": 0}]

    # 3) Repeating push_stage 3+ times NEVER hard-refuses with consecutive_failure_limit; surfaces soft advisory instead.
    r_push2 = reg.dispatch("push_stage", {"stage": "S2-3", "support_mode": "prefer", "extra_operators": ["银灰"]})
    r_push3 = reg.dispatch("push_stage", {"stage": "S2-3", "support_mode": "prefer", "extra_operators": ["银灰"]})
    assert len(captured_copilot_kwargs) == 3
    assert r_push3.data.get("consecutive_failure_advisory") is True
    assert r_push3.data.get("consecutive_fail_count") == 3
    assert not r_push3.data.get("consecutive_failure_limit")


def test_stage_driven_dynamic_planner_and_support_escalation_chain(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    planner = TacticalAutoPlanner(gd)
    realistic_box = [
        {"name": "银灰", "rarity": 6, "elite": 0, "level": 38, "own": True},
        {"name": "阿米娅", "rarity": 5, "elite": 0, "level": 45, "own": True},
        {"name": "白面鸮", "rarity": 5, "elite": 0, "level": 28, "own": True},
        {"name": "羽毛笔", "rarity": 5, "elite": 0, "level": 1, "own": True},
        {"name": "杰西卡", "rarity": 4, "elite": 0, "level": 37, "own": True},
        {"name": "流星", "rarity": 4, "elite": 0, "level": 35, "own": True},
        {"name": "远山", "rarity": 4, "elite": 0, "level": 30, "own": True},
        {"name": "角峰", "rarity": 4, "elite": 0, "level": 11, "own": True},
        {"name": "米格鲁", "rarity": 3, "elite": 0, "level": 32, "own": True},
        {"name": "芬", "rarity": 3, "elite": 0, "level": 27, "own": True},
        {"name": "翎羽", "rarity": 3, "elite": 0, "level": 24, "own": True},
        {"name": "炎熔", "rarity": 3, "elite": 0, "level": 21, "own": True},
        {"name": "玫兰莎", "rarity": 3, "elite": 0, "level": 21, "own": True},
        {"name": "芙蓉", "rarity": 3, "elite": 0, "level": 18, "own": True},
        {"name": "12F", "rarity": 2, "elite": 0, "level": 24, "own": True},
        {"name": "夜刀", "rarity": 2, "elite": 0, "level": 11, "own": True},
        {"name": "巡林者", "rarity": 2, "elite": 0, "level": 10, "own": True},
        {"name": "黑角", "rarity": 2, "elite": 0, "level": 10, "own": True},
    ]

    # 1) S2-4 (0 flying, 4 high-DEF, merged choke): 6★ 银灰 & 4★ 远山 are included; 2★ 黑角/夜刀 excluded.
    p_s24 = planner.plan_variant("S2-4", realistic_box, "variant_a_pocket")
    assert p_s24.solve_ms < 50.0
    s24_names = {d.name for d in p_s24.placements if not d.is_token}
    assert "银灰" in s24_names
    assert "远山" in s24_names
    assert "黑角" not in s24_names and "夜刀" not in s24_names

    # 2) CA-3 (36 flying, 0 melee tiles): 0 ground operators deployed, all ranged anti-air/casters/medics.
    p_ca3 = planner.plan_variant("CA-3", realistic_box, "variant_a_pocket")
    assert p_ca3.solve_ms < 50.0
    assert all(d.position == "高台" for d in p_ca3.placements if not d.is_token)

    # 3) SK-3 (22 high-DEF, 0 flying): Casters dominate over physical Snipers, and strong frontline includes 银灰.
    p_sk3 = planner.plan_variant("SK-3", realistic_box, "variant_a_pocket")
    assert p_sk3.solve_ms < 50.0
    sk3_profs = p_sk3.diagnostics["stage_demand"]["squad_professions"]
    assert sk3_profs.get("术师", 0) > sk3_profs.get("狙击", 0)
    assert any(d.name == "银灰" for d in p_sk3.placements)

    # 4) LS-3 (kill-DP + 4 flying): Charger Vanguard 翎羽 leads/enters alongside 银灰.
    p_ls3 = planner.plan_variant("LS-3", realistic_box, "variant_a_pocket")
    assert p_ls3.solve_ms < 50.0
    ls3_names = {d.name for d in p_ls3.placements if not d.is_token}
    assert "翎羽" in ls3_names and "银灰" in ls3_names

    # 5) extra_operators=["羽毛笔"] forces 羽毛笔 into auto_planner deployment.
    p_extra = planner.plan_variant("S2-4", realistic_box, "variant_a_pocket", extra_operators=["羽毛笔"])
    assert any(d.name == "羽毛笔" for d in p_extra.placements)

    # 6) find_support_carry_copilots skips unborrowable low-star missing ops (卡缇/蛇屠箱) and picks 6★ carry!
    mem = CoalaMemory(tmp_path / "mem_sup", gamedata=gd)
    mem.save_box(realistic_box)
    guard = SafetyGuard(tmp_path / "guard_sup.json")
    tk = MaaToolkit(
        ctrl=MagicMock(),
        runner=MagicMock(),
        memory=mem,
        guard=guard,
        gamedata=gd,
        device_lock=DeviceLock(tmp_path / "dev_sup.lock"),
        maa_config_dir=tmp_path / "maa_cfg",
        sleep_fn=lambda _: None,
    )
    tk._query_prts = MagicMock(  # type: ignore[method-assign]
        return_value=[
            {
                "id": "38488",
                "views": 50000,
                "rating_ratio": 0.99,
                "content": json.dumps(
                    {
                        "stage_name": "sub_02-04",
                        "opers": [{"name": "阿米娅"}, {"name": "卡缇"}],
                        "actions": [],
                        "doc": {"title": "低配借卡缇"},
                    },
                    ensure_ascii=False,
                ),
            },
            {
                "id": "72116",
                "views": 40000,
                "rating_ratio": 0.98,
                "content": json.dumps(
                    {
                        "stage_name": "sub_02-04",
                        "opers": [{"name": "阿米娅"}, {"name": "蛇屠箱"}],
                        "actions": [],
                        "doc": {"title": "借蛇屠箱"},
                    },
                    ensure_ascii=False,
                ),
            },
            {
                "id": "50614",
                "views": 12000,
                "rating_ratio": 0.95,
                "content": json.dumps(
                    {
                        "stage_name": "sub_02-04",
                        "opers": [{"name": "娜仁图亚", "skill": 1}],
                        "actions": [],
                        "doc": {"title": "娜仁图亚单人"},
                    },
                    ensure_ascii=False,
                ),
            },
        ]
    )
    picks = tk.find_support_carry_copilots("S2-4", max_candidates=2)
    assert len(picks) == 1
    assert picks[0]["uri"] == "prts://50614"
    assert picks[0]["borrowed_operator"] == "娜仁图亚"
    assert picks[0]["borrowed_rarity"] == 6

    # 7) FixedActionExecutor: when auto_battle loses in support_mode="auto", auto-escalate to friend support!
    maa_esc = MagicMock()
    maa_esc.get_stage_failure_status.return_value = {"fail_count": 0, "tripped": False}
    maa_esc.maa_auto_battle.return_value = ToolResult(
        ok=False,
        code=ErrorCode.VERIFICATION_FAILED,
        error="defeat",
        data={"battle_outcome": "defeat"},
    )
    maa_esc.find_support_carry_copilots.return_value = [
        {"uri": "prts://50614", "title": "娜仁图亚单人", "borrowed_operator": "娜仁图亚"},
    ]
    maa_esc.maa_copilot.return_value = ToolResult(
        ok=True,
        code=ErrorCode.OK,
        data={"stage_code": "2-4", "stars": 3, "used_support": True},
    )
    mem2 = CoalaMemory(tmp_path / "mem_esc", gamedata=gd)
    mem2.save_box(realistic_box)
    state = RuntimeState()
    orch = FixedActionExecutor(
        maa_toolkit=maa_esc,
        fast_skills=None,
        ui_toolkit=MagicMock(),
        system1_reflex=None,
        memory=mem2,
        guard=guard,
        gamedata=gd,
        state_getter=lambda: state,
        state_saver=lambda s: None,
        lock=threading.RLock(),
    )
    res_esc, _ = orch.execute_push_stage(stage="2-4", support_mode="auto", extra_operators=["银灰"])
    assert res_esc.ok is True
    assert maa_esc.maa_auto_battle.call_count == 1
    assert maa_esc.maa_auto_battle.call_args.kwargs.get("extra_operators") == ["银灰"]
    assert maa_esc.maa_copilot.call_count == 1
    assert res_esc.data["execution_source"] == "support_copilot_after_auto_defeat"
    assert res_esc.data["support_attempts"][0]["borrowed_operator"] == "娜仁图亚"


def test_stage_clear_recording_post_story_reconcile_and_rescue_loop_fixes(tmp_path: Path) -> None:
    """Cover all 5 chain breaks: STAGE_DETAIL harvest/gate, post-battle story settle, prereq backfill,
    no friend-support escalation on modal_obstructed + rescue recent_actions reset, and TR-12 flush dedupe."""
    gd = GameDataIndex(DATA_DIR)
    guard = SafetyGuard(tmp_path / "guard.json")
    skills_dir = REPO_ROOT / "skills"

    # 1a) STAGE_DETAIL showing「三星获得」(unclaimed Originite = NOT 3★ cleared!) MUST NOT record 3★ or advance,
    #     even with proxy_checkbox_off; and if the ledger falsely held a 3★ record, it MUST retract & dirty!
    mem1 = CoalaMemory(tmp_path / "mem1", gamedata=gd)
    mem1.update_snapshot(current_main_stage="S2-6")
    obs_s26_unclaimed = _obs(
        "STAGE_DETAIL",
        conf=0.93,
        ocr_lines=["S2-6", "术师-2", "报酬", "三星获得", "代理指挥", "开始行动"],
        marks=[
            UIMark(id=1, kind="text", text="S2-6", cx=820, cy=120, box=(780, 100, 860, 140)),
            UIMark(id=2, kind="icon", ui_class="proxy_checkbox_off", confidence=0.90, cx=1050, cy=560, box=(1030, 540, 1070, 580)),
            UIMark(id=3, kind="text", text="开始行动", cx=1120, cy=650, box=(1030, 620, 1210, 680)),
        ],
    )
    assert harvest_stage_detail_auto_deploy(obs_s26_unclaimed, gamedata=gd, ledger=mem1.ledger) is None
    assert "S2-6" not in mem1.ledger.read_snapshot().cleared_stage_codes()
    assert mem1.read_ledger_snapshot().to_account_snapshot().current_main_stage == "S2-6"

    # Contradiction self-check: if S2-6 was falsely marked 3★, seeing「三星获得」retracts it and lets maa_copilot run!
    mem1.ledger.commit_stage_result(stage_code="S2-6", victory=True, stars=3, used_support=True, source="test_false")
    contradiction = harvest_stage_detail_auto_deploy(obs_s26_unclaimed, gamedata=gd, ledger=mem1.ledger)
    assert contradiction is not None and contradiction["contradiction_detected"] is True
    assert contradiction["unmarked_stage"] == "S2-6"
    assert "S2-6" not in mem1.ledger.read_snapshot().verified_3star_codes()
    assert "current_main_stage" in mem1.read_ledger_snapshot().stale_fields

    # 1b) Genuine 3★ clear (proxy_checkbox_on, dimmed=False, NO「三星获得」) records auto_deploy, advances 2-4 -> S2-5,
    #     and maa_copilot(force_replay=False) stops with STAGE_ALREADY_CLEARED while force_replay=True proceeds!
    obs_24_cleared = _obs(
        "STAGE_DETAIL",
        conf=0.93,
        ocr_lines=["2-4", "企鹅物流", "常规掉落", "代理指挥", "开始行动"],
        marks=[
            UIMark(id=1, kind="text", text="2-4", cx=820, cy=120, box=(780, 100, 860, 140)),
            UIMark(id=2, kind="icon", ui_class="proxy_checkbox_on", confidence=0.90, cx=1050, cy=560, box=(1030, 540, 1070, 580)),
            UIMark(id=3, kind="text", text="开始行动", cx=1120, cy=650, box=(1030, 620, 1210, 680)),
        ],
    )
    mem_gate = CoalaMemory(tmp_path / "mem_gate", gamedata=gd)
    mem_gate.update_snapshot(current_main_stage="2-4")
    job_24 = tmp_path / "job_24.json"
    job_24.write_text(json.dumps({"stage_name": "main_02-04", "actions": []}), encoding="utf-8")
    ctrl_gate = MagicMock()
    ctrl_gate.external_maa_busy = False
    ctrl_gate.screencap_bgr.return_value = _blank_frame(50)
    perc_gate = MagicMock()
    perc_gate.observe.return_value = obs_24_cleared
    runner_gate = MagicMock()
    runner_gate.run_cli.return_value = (0, "AllTasksCompleted", "")
    hud_gate = MagicMock()
    hud_gate.parse_hud.return_value = BattleHUDState(sub_state=BattleSubState.VICTORY)
    hud_gate.detect_settlement_stars.return_value = 3
    tk_gate = MaaToolkit(
        ctrl=ctrl_gate,
        runner=runner_gate,
        memory=mem_gate,
        guard=guard,
        gamedata=gd,
        device_lock=DeviceLock(tmp_path / "gate.lock"),
        maa_config_dir=tmp_path / "cfg_gate",
        perception=perc_gate,
        hud_parser=hud_gate,
        sleep_fn=lambda _: None,
    )
    blocked = tk_gate.maa_copilot(str(job_24), auto_navigate=False, force_replay=False)
    assert blocked.ok is False and blocked.code == ErrorCode.STAGE_ALREADY_CLEARED
    assert runner_gate.run_cli.call_count == 0
    assert "2-4" in mem_gate.get_3star_cleared_stages()
    assert mem_gate.get_snapshot().current_main_stage == "S2-5"
    replayed = tk_gate.maa_copilot(str(job_24), auto_navigate=False, force_replay=True)
    assert replayed.ok is True and runner_gate.run_cli.call_count == 1

    # 2) Post-battle story cutscene after rc=0 Copilot skips story -> waits VICTORY -> records 2-4 3★ -> advances S2-5!
    mem_story = CoalaMemory(tmp_path / "mem_story", gamedata=gd)
    mem_story.update_snapshot(current_main_stage="2-4")
    ctrl_story = MagicMock()
    ctrl_story.external_maa_busy = False
    ctrl_story.screencap_bgr.return_value = _blank_frame(60)
    ctrl_story.tap.return_value = True
    perc_story = MagicMock()
    perc_story.observe.return_value = _obs(
        "STAGE_DETAIL",
        conf=0.92,
        ocr_lines=["2-4", "开始行动"],
        marks=[
            UIMark(id=1, kind="text", text="2-4", cx=820, cy=120, box=(780, 100, 860, 140)),
            UIMark(id=2, kind="text", text="开始行动", cx=1120, cy=650, box=(1030, 620, 1210, 680)),
        ],
    )
    runner_story = MagicMock()
    runner_story.run_cli.return_value = (0, "AllTasksCompleted", "")
    hud_story = MagicMock()
    hud_story.parse_hud.side_effect = [
        BattleHUDState(sub_state=BattleSubState.MODAL_OBSTRUCTED, modal_reason="右上角存在跳过按钮"),
        BattleHUDState(sub_state=BattleSubState.MODAL_OBSTRUCTED, modal_reason="画面存在跳过确认弹窗"),
        BattleHUDState(sub_state=BattleSubState.VICTORY),
    ]
    hud_story.detect_settlement_stars.return_value = 3
    tk_story = MaaToolkit(
        ctrl=ctrl_story,
        runner=runner_story,
        memory=mem_story,
        guard=guard,
        gamedata=gd,
        device_lock=DeviceLock(tmp_path / "story.lock"),
        maa_config_dir=tmp_path / "cfg_story",
        perception=perc_story,
        hud_parser=hud_story,
        sleep_fn=lambda _: None,
    )
    tk_story._detect_skip_confirm = MagicMock(side_effect=[None, (960, 560)])  # type: ignore[method-assign]
    tk_story._detect_skip_button = MagicMock(side_effect=[(1184, 53), None])  # type: ignore[method-assign]
    res_story = tk_story.maa_copilot(str(job_24), auto_navigate=False)
    assert res_story.ok is True
    assert res_story.data["cleared_recorded"] is True
    assert res_story.data["auto_skipped_cutscenes"] >= 1
    assert "2-4" in mem_story.get_3star_cleared_stages()
    assert mem_story.get_snapshot().current_main_stage == "S2-5"
    tapped_coords = [c.args[:2] for c in ctrl_story.tap.call_args_list]
    assert (1184, 53) in tapped_coords and (960, 560) in tapped_coords

    # 3) reconcile_main_stage("S2-5") backfills missing 2-4 / TR-12 / 2-3 / S2-4 without fabricating 3★/auto_deploy;
    #    reconcile_main_stage("9-1") does not invent Chapter 8 clears.
    mem_rec = CoalaMemory(tmp_path / "mem_rec", gamedata=gd)
    mem_rec.ledger.commit_stage_result(stage_code="2-1", victory=True, stars=3, used_support=False, source="test")
    rec_s25 = mem_rec.ledger.reconcile_main_stage("S2-5", source="hud_roi:home", reason="test_backfill")
    assert rec_s25["ok"] is True
    for req_code in ("2-4", "TR-12", "2-3", "S2-4"):
        assert req_code in rec_s25["backfilled_stages"]
    snap_rec = mem_rec.read_ledger_snapshot()
    assert {"2-4", "TR-12", "2-3", "S2-4"}.issubset(snap_rec.cleared_stage_codes())
    assert "2-4" not in snap_rec.verified_3star_codes()
    assert "2-4" not in snap_rec.auto_deploy_codes()
    assert "S2-5" not in snap_rec.cleared_stage_codes()

    mem_rec9 = CoalaMemory(tmp_path / "mem_rec9", gamedata=gd)
    rec_91 = mem_rec9.ledger.reconcile_main_stage("9-1", source="hud_roi:home", reason="test_ch9")
    assert rec_91["ok"] is True and rec_91["backfilled_stages"] == []

    # 4) Orchestrator does NOT escalate to friend support on modal_obstructed, and record_rescue_resolved resets loop cues!
    mem_mod = CoalaMemory(tmp_path / "mem_mod", gamedata=gd)
    mem_mod.save_box([{"name": "阿米娅", "own": True, "rarity": 5, "elite": 0, "level": 35}])
    maa_mod = MagicMock()
    maa_mod.get_stage_failure_status.return_value = {"fail_count": 0, "tripped": False}
    maa_mod.maa_auto_battle.return_value = ToolResult(
        ok=False,
        code=ErrorCode.VERIFICATION_FAILED,
        error="画面被剧情弹窗遮挡",
        data={"battle_outcome": "modal_obstructed"},
    )
    state_mod = RuntimeState()
    orch_mod = FixedActionExecutor(
        maa_toolkit=maa_mod,
        fast_skills=None,
        ui_toolkit=MagicMock(),
        system1_reflex=None,
        memory=mem_mod,
        guard=guard,
        gamedata=gd,
        state_getter=lambda: state_mod,
        state_saver=lambda s: None,
        lock=threading.RLock(),
    )
    res_mod, _ = orch_mod.execute_push_stage(stage="2-4", support_mode="auto")
    assert res_mod.ok is False
    maa_mod.find_support_carry_copilots.assert_not_called()
    orch_mod.record_rescue_resolved("已退出剧情并回到干净地图")
    assert orch_mod.recent_actions(1)[0]["kind"] == "visual_rescue"
    assert orch_mod.recent_actions(1)[0]["ok"] is True
    assert orch_mod.recent_actions(1)[0]["status"] == "completed"

    # 5) Rescue _flush_rescue_victory_if_needed skips duplicate TR-12 writes/suffix when already 3★ auto-deploy cleared!
    mem_dedupe = CoalaMemory(tmp_path / "mem_dedupe", gamedata=gd)
    mem_dedupe.update_snapshot(current_main_stage="2-4")
    mem_dedupe.ledger.commit_stage_result(stage_code="TR-12", victory=True, stars=3, used_support=False, source="test")
    rev_before = mem_dedupe.read_ledger_snapshot().revision
    ui_tk = MagicMock()
    ui_tk.ui_observe.return_value = ToolResult(
        ok=True,
        code=ErrorCode.OK,
        data={"scene": "VICTORY_3STAR", "scene_confidence": 0.95, "ocr_lines": ["TR-12", "行动结束"]},
    )
    ui_tk.ui_act.return_value = ToolResult(
        ok=True,
        code=ErrorCode.OK,
        data={"scene": "STAGE_MAP", "scene_confidence": 0.92, "changed": True, "ocr_lines": ["2-4", "S2-5"]},
    )
    reg_dedupe = ToolRegistry(
        ui_toolkit=ui_tk,
        battle_engine=MagicMock(),
        maa_toolkit=MagicMock(),
        gamedata=gd,
        memory=mem_dedupe,
        guard=guard,
        skills_dir=skills_dir,
        fast_skills=MagicMock(),
    )

    def _tc_resp(calls: list[tuple[str, dict[str, Any]]]) -> Any:
        tcs = [
            SimpleNamespace(id=f"c_{i}", function=SimpleNamespace(name=n, arguments=json.dumps(a, ensure_ascii=False)))
            for i, (n, a) in enumerate(calls)
        ]
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="tool_calls", message=SimpleNamespace(content="", tool_calls=tcs))])

    llm_dedupe = MagicMock()
    llm_dedupe.secrets_for_redaction.return_value = ()
    llm_dedupe.complete.side_effect = [
        _tc_resp([("ui_observe", {})]),
        _tc_resp([("ui_act", {"actions": [{"type": "tap", "x": 640, "y": 400}]})]),
        _tc_resp([("finish_cycle", {"outcome": "rescue_resolved", "summary": "点掉旧结算回到地图。"})]),
    ]
    agent_dedupe = DafeiyuReActAgent(
        llm_client=llm_dedupe,
        tools=reg_dedupe,
        memory=mem_dedupe,
        guard=guard,
        gamedata=gd,
        ui_toolkit=ui_tk,
    )
    res_dedupe = agent_dedupe.run_cycle(mode="rescue", rescue_reason="AwardBegin")
    assert res_dedupe.outcome == "rescue_resolved"
    assert "已自动补记" not in res_dedupe.summary
    assert mem_dedupe.read_ledger_snapshot().revision == rev_before

    # 6) Invalid/garbled stage code like "S-7" is rejected cleanly by commit_telemetry!
    bad_tel = mem1.ledger.commit_telemetry(current_main_stage="S-7", source="test_ocr_noise")
    assert "current_main_stage" in bad_tel["rejected"]
    assert mem1.read_ledger_snapshot().to_account_snapshot().current_main_stage == "S2-6"

    # 7) Mainline push_stage nav_failed auto-navigates home, reads consensus S2-6, and retracts bogus S2-6/S2-7!
    mem_auto = CoalaMemory(tmp_path / "mem_auto", gamedata=gd)
    mem_auto.ledger.commit_stage_result(stage_code="S2-5", victory=True, stars=3, used_support=True, source="test")
    mem_auto.ledger.commit_stage_result(stage_code="S2-6", victory=True, stars=3, used_support=True, source="false_detail")
    mem_auto.ledger.commit_telemetry(current_main_stage="S2-7", source="stage_detail_advance")
    mem_auto.save_box([{"name": "阿米娅", "own": True, "rarity": 5, "elite": 0, "level": 40}])

    seq_box = {"seq": 0}
    bright_home = np.random.default_rng(7).integers(110, 210, size=(720, 1280, 3), dtype=np.uint8)

    def _cap_seq(*args, **kwargs):
        seq_box["seq"] += 1
        return bright_home, seq_box["seq"], False

    auto_ctrl = MagicMock()
    auto_ctrl.screencap_bgr_with_seq.side_effect = _cap_seq

    class _HomeOcr:
        ready = True

        def __init__(self) -> None:
            self._items = [
                ("LV 8", 0.96),
                ("ID:100200300", 0.95),
                ("90", 0.95),
                ("/168", 0.95),
                ("当前 S2-6", 0.96),
                ("4041", 0.95),
                ("800", 0.95),
            ] * 2
            self._idx = 0

        def recognize_crop(self, crop, is_number=False):
            item = self._items[self._idx]
            self._idx += 1
            return item

    auto_ocr = _HomeOcr()
    auto_perc = MagicMock()
    auto_perc.ocr = auto_ocr
    auto_ui = MagicMock()
    auto_ui.ctrl = auto_ctrl
    auto_ui.perception = auto_perc

    auto_maa = MagicMock()
    auto_maa.get_stage_failure_status.return_value = {"fail_count": 0, "tripped": False}
    auto_maa.find_support_carry_copilots.return_value = []
    auto_maa.maa_auto_battle.return_value = ToolResult(
        ok=False,
        code=ErrorCode.MAA_FAILED,
        error="已在第 2 章地图搜寻关卡 S2-7 但未找到节点",
        data={"failure_category": "nav_failed"},
    )
    auto_maa.maa_navigate.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"target": "home"})

    state_auto = RuntimeState()
    orch_auto = FixedActionExecutor(
        maa_toolkit=auto_maa,
        fast_skills=None,
        ui_toolkit=auto_ui,
        system1_reflex=None,
        memory=mem_auto,
        guard=guard,
        gamedata=gd,
        state_getter=lambda: state_auto,
        state_saver=lambda s: None,
        lock=threading.RLock(),
    )
    nav_err_res, nav_err_rep = orch_auto.execute_push_stage(stage="S2-7", support_mode="auto")
    assert nav_err_res.ok is False
    auto_maa.maa_navigate.assert_called_once_with(target="home")
    assert nav_err_res.data["auto_reconcile"]["reconciled_stage"] == "S2-6"
    assert "S2-6" in nav_err_res.data["auto_reconcile"]["retracted_stages"]
    assert "S2-6" in nav_err_rep.summary
    snap_after_auto = mem_auto.read_ledger_snapshot()
    assert snap_after_auto.to_account_snapshot().current_main_stage == "S2-6"
    assert "S2-6" not in snap_after_auto.cleared_stage_codes()
    assert "S2-5" in snap_after_auto.verified_3star_codes()



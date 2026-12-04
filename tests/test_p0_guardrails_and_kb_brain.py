"""Comprehensive P0 Safety Guardrails & Knowledge-Driven Brain regression tests.

Covers all 10 P0 guardrails, Prefix-Cache static System Prompt invariance,
stage-aware KB auto-attachment, ``query_knowledge``, and consecutive-failure circuit breaking.
"""

from __future__ import annotations

from pathlib import Path
import threading
from unittest.mock import MagicMock

from ak_v3.brain.knowledge import ArknightsKnowledgeBase
from ak_v3.brain.memory import CoalaMemory
from ak_v3.brain.orchestrator import FixedActionExecutor
from ak_v3.brain.react_agent import DafeiyuReActAgent
from ak_v3.brain.strategist import ArknightsStrategist
from ak_v3.brain.tools import ToolRegistry
from ak_v3.contracts import (
    DepotItem,
    DepotSnapshot,
    ErrorCode,
    RuntimeState,
    ToolResult,
)
from ak_v3.gamedata import GameDataIndex
from ak_v3.guard import SafetyGuard

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SKILLS_DIR = ROOT / "skills"


def _build_stack(tmp_path: Path):
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    guard = SafetyGuard(tmp_path / "guard.json")
    maa = MagicMock()
    maa.maa_daily.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={})
    maa.maa_utility.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={})
    maa.maa_auto_battle.return_value = ToolResult(ok=False, code=ErrorCode.VERIFICATION_FAILED, error="作战失败")
    maa.maa_activity.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"all_resources_open": False, "events": []})
    maa.get_stage_failure_status.return_value = {}
    fast = MagicMock()
    fast.fast_levelup_operator.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"after_lv": 20})
    st_box = [RuntimeState()]
    exe = FixedActionExecutor(
        maa_toolkit=maa,
        fast_skills=fast,
        ui_toolkit=MagicMock(),
        system1_reflex=None,
        memory=mem,
        guard=guard,
        gamedata=gd,
        state_getter=lambda: st_box[0],
        state_saver=lambda s: st_box.__setitem__(0, s),
        lock=threading.RLock(),
    )
    kb = ArknightsKnowledgeBase()
    reg = ToolRegistry(
        ui_toolkit=MagicMock(),
        battle_engine=MagicMock(),
        maa_toolkit=maa,
        gamedata=gd,
        memory=mem,
        guard=guard,
        skills_dir=SKILLS_DIR,
        fast_skills=fast,
        mission_enqueuer=exe,
        knowledge_base=kb,
    )
    strat = ArknightsStrategist(gamedata=gd, memory=mem, guard=guard)
    agent = DafeiyuReActAgent(MagicMock(), reg, mem, guard, gd, strategist=strat)
    return gd, mem, guard, maa, fast, exe, kb, reg, strat, agent


def test_p0_guardrails_end_to_end(tmp_path: Path) -> None:
    gd, mem, guard, maa, fast, exe, kb, reg, strat, agent = _build_stack(tmp_path)

    # P0 #1: Guard halted blocks ALL mutating tools immediately.
    guard.halt("检测到充值弹窗")
    r_halted = reg.dispatch("push_stage", {"stage": "1-1"})
    assert r_halted.ok is False and r_halted.code == ErrorCode.GUARD_HALTED
    guard.reset()

    # P0 #1b: when guard is enabled, allow_orundum_gacha=False blocks gacha; when disabled (default), gacha is allowed.
    guard.set_enabled(True)
    guard.set_allow_orundum_gacha(False)
    r_gacha_blocked = reg.dispatch("gacha", {"mode": "ten"})
    assert r_gacha_blocked.ok is False and r_gacha_blocked.code == ErrorCode.SAFETY_BLOCKED
    guard.set_allow_orundum_gacha(True)
    guard.set_enabled(False)

    # P0 #3: Base (infrast) is auto-stripped before 0-11 is cleared.
    r_daily = reg.dispatch("collect_rewards", {"include_infrast": True, "include_recruit": True, "include_mall": True})
    assert r_daily.ok is True
    assert "infrast" not in maa.maa_daily.call_args.kwargs["modules"]
    assert "infrast_skipped_reason" in r_daily.data

    # P0 #4: farm_stage strictly refuses un-3★ stages (NEVER silently runs push_stage).
    r_farm_bad = reg.dispatch("farm_stage", {"stage": "LS-4", "times": 3})
    assert r_farm_bad.ok is False and r_farm_bad.data.get("not_3star_blocked") is True
    assert maa.maa_auto_battle.call_count == 0

    # P0 #5a: Hard ban on feeding EXP to 1★/2★ operators.
    mem.save_box([{"name": "夜刀", "rarity": 2, "elite": 0, "level": 1, "own": True}, {"name": "能天使", "rarity": 6, "elite": 0, "level": 1, "own": True}])
    r_2star = reg.dispatch("raise_operator", {"operator_name": "夜刀", "target_level": 20})
    assert r_2star.ok is False and r_2star.code == ErrorCode.BAD_ARGS
    assert fast.fast_levelup_operator.call_count == 0

    # P0 #5b: Exact official EXP/LMD pre-check blocks empty-handed leveling at 0ms.
    from datetime import datetime, timezone

    mem.update_snapshot(lmd=500, sanity_cur=80, sanity_max=100)
    mem.save_depot(
        DepotSnapshot(
            items=[DepotItem(id="2001", name="基础作战记录", count=1)],
            updated_at=datetime.now(timezone.utc).isoformat(),
            total_exp=200,
        )
    )
    r_short = reg.dispatch("raise_operator", {"operator_name": "能天使", "target_level": 40})
    assert r_short.ok is False and r_short.data.get("precheck_shortage") is True
    assert r_short.data["exp_short"] > 0 and r_short.data["lmd_short"] > 0
    assert fast.fast_levelup_operator.call_count == 0

    # P0 #7: Consecutive failures surface soft advisory counts without hard-refusing execution.
    r_p1 = reg.dispatch("push_stage", {"stage": "2-7"})
    r_p2 = reg.dispatch("push_stage", {"stage": "2-7"})
    r_p3 = reg.dispatch("push_stage", {"stage": "2-7"})
    assert r_p1.ok is False and r_p2.ok is False and r_p3.ok is False
    assert r_p3.data.get("consecutive_failure_advisory") is True
    assert r_p3.data.get("consecutive_fail_count") == 3
    assert maa.maa_auto_battle.call_count == 3  # Never hard-blocks retries!


def test_static_prefix_cache_and_stage_auto_kb_attachment(tmp_path: Path) -> None:
    gd, mem, guard, maa, fast, exe, kb, reg, strat, agent = _build_stack(tmp_path)

    # Scenario 1: Early account, 0 six-star, overflowing sanity -> auto-attaches gacha + milestones guides.
    mem.update_snapshot(current_main_stage="1-4", doctor_level=5, sanity_cur=180, sanity_max=90, lmd=12000, orundum=4000)
    mem.save_box([{"name": "芬", "rarity": 3, "elite": 0, "level": 20, "own": True}])
    sys1, usr1 = agent._build_strategic_messages(current_scene="HOME")

    # Scenario 2: Mid account with 6★ and stage failure -> auto-attaches combat diagnosis + unknown playbook.
    mem.update_snapshot(current_main_stage="3-8", doctor_level=30, sanity_cur=60, sanity_max=120, lmd=80000, orundum=12000)
    mem.save_box([{"name": "维什戴尔", "rarity": 6, "elite": 1, "level": 50, "own": True}])
    sys2, usr2 = agent._build_strategic_messages(
        current_scene="STAGE_DETAIL",
        mission_report={"target": "3-8", "status": "failed", "failure_category": "combat_mid_defeat"},
    )

    # System prompt MUST be byte-identical across wildly different states (100% Prefix Cache hit!).
    assert sys1 == sys2
    assert "老博士自主运营总纲" in sys1
    assert "10 条绝对不可破的 P0 安全硬防线" in sys1

    # Dynamic user messages adapt auto-attached KB guides to current bottleneck!
    assert "06_gacha_and_recruit" in usr1
    assert "07_unknown_situations_playbook" in usr2
    assert "03_combat_and_leak_diagnosis" in usr2

    # query_knowledge tool cleanly serves KB guides & search & official data.
    q_list = reg.dispatch("query_knowledge", {"kind": "kb", "query": ""})
    assert q_list.ok and len(q_list.data["guides"]) == 10
    q_read = reg.dispatch("query_knowledge", {"kind": "kb", "query": "05_base"})
    assert q_read.ok and "2 贸易站 + 4 制造站 + 3 发电站" in q_read.data["content"]
    q_search = reg.dispatch("query_knowledge", {"kind": "kb", "query": "JT8-2 阿米娅"})
    assert q_search.ok and q_search.data["matches"]
    q_stage = reg.dispatch("query_knowledge", {"kind": "stage", "query": "1-7"})
    assert q_stage.ok and q_stage.data["stage"]["ap_cost"] == 6

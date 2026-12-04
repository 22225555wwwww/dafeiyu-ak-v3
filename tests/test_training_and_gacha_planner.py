"""Tests for generic host wording, 4-stage operator training planner, and gacha pity/policy planner."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from ak_v3.brain.ledger import AccountLedgerService
from ak_v3.brain.strategist import ArknightsStrategist, _is_infrast_unlocked
from ak_v3.contracts import AccountSnapshot, DepotItem, DepotSnapshot
from ak_v3.gamedata import GameDataIndex

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TZ_BJT = ZoneInfo("Asia/Shanghai")


def test_repo_contains_no_private_nas_or_hardware_references() -> None:
    pat = re.compile(r"\b(?:nas|n100|fnos|beelink|eq13|m4_host)\b|nas_|nas本地", re.IGNORECASE)
    for folder in ("ak_v3/brain", "ak_v3/persistence.py", "ak_v3/contracts.py", "ak_v3/perception/engine.py", "scripts"):
        target = ROOT / folder
        files = [target] if target.is_file() else [p for p in target.rglob("*.py") if "__pycache__" not in p.parts]
        for f in files:
            txt = f.read_text(encoding="utf-8")
            assert not pat.search(txt), f"Unexpected host-specific reference in {f}"


def test_infrast_gated_until_0_11_cleared(tmp_path: Path) -> None:
    import threading
    from unittest.mock import MagicMock
    from ak_v3.brain.memory import CoalaMemory
    from ak_v3.brain.orchestrator import FixedActionExecutor
    from ak_v3.contracts import ErrorCode, RuntimeState, ToolResult
    from ak_v3.guard import SafetyGuard

    assert _is_infrast_unlocked({"0-1", "0-8", "0-10"}) is False
    assert _is_infrast_unlocked({"0-11"}) is True
    assert _is_infrast_unlocked({"1-1"}) is True

    gd = GameDataIndex(DATA_DIR)
    strat = ArknightsStrategist(gamedata=gd)
    snap = AccountSnapshot(
        current_main_stage="0-10",
        doctor_level=4,
        lmd=1000,
        orundum=0,
        originite=5,
        sanity_cur=25,
        sanity_max=84,
    )
    box = [
        {"name": "阿米娅", "rarity": 5, "elite": 0, "level": 1, "own": True},
        {"name": "芬", "rarity": 3, "elite": 0, "level": 1, "own": True},
        {"name": "克洛丝", "rarity": 3, "elite": 0, "level": 1, "own": True},
    ]
    depot = DepotSnapshot(updated_at="2026-12-03T10:00:00+08:00", total_exp=200)
    pre_011 = {"0-1", "0-2", "0-3", "0-4", "0-5", "0-6", "0-7", "0-8", "0-9"}
    plan = strat.recommend(snapshot=snap, box=box, depot=depot, cleared_stages=pre_011)
    assert plan.fact_card["unlocks"]["infrast_unlocked"] is False

    plan_unlocked = strat.recommend(snapshot=snap, box=box, depot=depot, cleared_stages=pre_011 | {"0-10", "0-11"})
    assert plan_unlocked.fact_card["unlocks"]["infrast_unlocked"] is True

    # Hard P0 #3 guardrail: FixedActionExecutor strips infrast/mall before 0-11 and enables them after 0-11.
    mem = CoalaMemory(tmp_path / "mem_011", gamedata=gd)
    maa = MagicMock()
    maa.maa_daily.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={})
    st_box = [RuntimeState()]
    exe = FixedActionExecutor(
        maa_toolkit=maa,
        fast_skills=None,
        ui_toolkit=MagicMock(),
        system1_reflex=None,
        memory=mem,
        guard=SafetyGuard(tmp_path / "g.json"),
        gamedata=gd,
        state_getter=lambda: st_box[0],
        state_saver=lambda s: st_box.__setitem__(0, s),
        lock=threading.RLock(),
    )
    res_pre, _ = exe.execute_collect_rewards(include_infrast=True, include_recruit=True, include_mall=True)
    assert res_pre.ok
    assert "infrast" not in maa.maa_daily.call_args.kwargs["modules"]
    assert "infrast_skipped_reason" in res_pre.data

    mem.ledger.commit_stage_result(stage_code="0-11", victory=True, stars=3, used_support=False, source="test")
    maa.maa_daily.reset_mock()
    res_post, _ = exe.execute_collect_rewards(include_infrast=True, include_recruit=True, include_mall=True)
    assert res_post.ok
    assert "infrast" in maa.maa_daily.call_args.kwargs["modules"]


def test_four_stage_training_roadmap_skills_and_first_e2() -> None:
    gd = GameDataIndex(DATA_DIR)
    strat = ArknightsStrategist(gamedata=gd)
    depot = DepotSnapshot(updated_at="2026-12-03T10:00:00+08:00", total_exp=200000)

    # Stage 2: E1 operators with low skill_level get target_skill_level=7 and skill/chip stages
    box_e1 = [
        {"name": "能天使", "rarity": 6, "elite": 1, "level": 50, "skill_level": 2, "own": True},
        {"name": "桃金娘", "rarity": 4, "elite": 1, "level": 60, "skill_level": 4, "own": True},
        {"name": "芬", "rarity": 3, "elite": 1, "level": 55, "skill_level": 7, "own": True},
        {"name": "蛇屠箱", "rarity": 4, "elite": 1, "level": 60, "skill_level": 7, "own": True},
    ]
    squad = strat.evaluate_core_squad(box_e1)
    roadmap = strat.build_training_roadmap(
        squad,
        depot,
        {"0-11", "1-10", "2-10", "3-8", "CA-2", "PR-B-1"},
        target_danger=85,
        all_resources_open=True,
    )
    assert roadmap["stage"] == "stage_3_first_e2"
    assert roadmap["next_e2_candidate"] == "能天使"
    assert roadmap["chip_stage_today"] == "PR-B-2"
    assert roadmap["skill_stage_today"] == "CA-5"
    # 3★ Fin at E1 Lv.55 must never be queued again; Exusiai at skill_level=2 gets skill target 7
    target_names = [t["operator_name"] for t in roadmap["targets"]]
    assert "芬" not in target_names
    exu = next(t for t in roadmap["targets"] if t["operator_name"] == "能天使")
    assert exu["target_skill_level"] == 7

    # Without T0 6★, Myrtle is prioritized as cheapest first E2 at E1 cap (60)
    box_myrtle = [
        {"name": "桃金娘", "rarity": 4, "elite": 1, "level": 60, "skill_level": 5, "own": True},
        {"name": "芬", "rarity": 3, "elite": 1, "level": 55, "own": True},
        {"name": "蛇屠箱", "rarity": 4, "elite": 1, "level": 50, "own": True},
        {"name": "克洛丝", "rarity": 3, "elite": 1, "level": 55, "own": True},
    ]
    squad_m = strat.evaluate_core_squad(box_myrtle)
    roadmap_m = strat.build_training_roadmap(squad_m, depot, {"2-10"}, target_danger=70, all_resources_open=True)
    assert roadmap_m["next_e2_candidate"] == "桃金娘"
    myr = next(t for t in roadmap_m["targets"] if t["operator_name"] == "桃金娘")
    assert myr["target_elite"] == 2
    assert myr["target_skill_level"] == 7


def test_gacha_ledger_pity_and_three_policies(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    ledger = AccountLedgerService(tmp_path / "ledger", gamedata=gd)

    s1 = ledger.record_gacha_pull(10, banner_type="newbie", cost_type="permit_ten", permits_spent=1)
    assert s1["pity_count"] == 0 and s1["newbie_pulls"] == 10 and s1["soft_pity_active"] is False

    s2 = ledger.record_gacha_pull(55, banner_type="standard", cost_type="orundum", orundum_spent=33000)
    assert s2["pity_count"] == 55 and s2["soft_pity_active"] is True

    s3 = ledger.record_gacha_pull(1, banner_type="standard", got_six_star=True, operators=["能天使"])
    assert s3["pity_count"] == 0 and s3["soft_pity_active"] is False

    strat = ArknightsStrategist(gamedata=gd)
    snap = AccountSnapshot(
        current_main_stage="2-3",
        doctor_level=15,
        lmd=50000,
        orundum=28000,
        originite=20,
        sanity_cur=100,
        sanity_max=109,
    )
    # Minimal Box WITH a 6★ (so newbie rule does not fire), but missing medics/defenders
    box = [
        {"name": "能天使", "rarity": 6, "elite": 1, "level": 40, "own": True},
        {"name": "芬", "rarity": 3, "elite": 1, "level": 40, "own": True},
    ]
    depot = DepotSnapshot(
        items=[DepotItem(id="pick5", name="5★干员自选券", count=1)],
        updated_at="2026-12-03T10:00:00+08:00",
        total_exp=100000,
        selector_tickets=["5★干员自选券"],
    )

    p_newbie = strat.recommend(snapshot=snap, box=box, depot=depot, cleared_stages={"2-2"}, gacha_policy="newbie_only")
    assert p_newbie.gacha_plan["recommendation"] == "free_only"
    assert p_newbie.gacha_plan["forbid_originite"] is False
    assert p_newbie.gacha_plan["selector_recommendations"]

    p_save = strat.recommend(
        snapshot=snap,
        box=box,
        depot=depot,
        cleared_stages={"2-2"},
        gacha_policy="conservative_save",
        gacha_summary={"pity_count": 55, "soft_pity_active": True},
    )
    assert p_save.gacha_plan["recommendation"] == "notify_soft_pity"
    assert p_save.pending_user_decisions

    p_fill = strat.recommend(
        snapshot=snap,
        box=box,
        depot=depot,
        cleared_stages={"2-2"},
        gacha_policy="role_gap_fill",
        gacha_reserve_orundum=18000,
    )
    assert p_fill.gacha_plan["recommendation"] == "gacha_ten"
    assert p_fill.recommended_actions == []
    assert len(str(p_fill.to_compact_brief())) <= 950

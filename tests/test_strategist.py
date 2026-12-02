"""Tests for 0-token ArknightsProgressionStrategist including real M4 snapshot replay."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ak_v3.brain.strategist import (
    ArknightsStrategist,
    arknights_server_weekday,
    best_resource_stage,
    estimate_levelup_cost,
    estimate_promotion_e1_cost,
    parse_danger_level,
)
from ak_v3.contracts import AccountSnapshot, DepotSnapshot, DepotItem, FriendSupportUnit
from ak_v3.gamedata import GameDataIndex

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TZ_BJT = ZoneInfo("Asia/Shanghai")


def _m4_starter_box() -> list[dict]:
    return [
        {"name": "阿米娅", "rarity": 5, "elite": 0, "level": 22, "own": True},
        {"name": "玫兰莎", "rarity": 3, "elite": 0, "level": 21, "own": True},
        {"name": "芬", "rarity": 3, "elite": 0, "level": 11, "own": True},
        {"name": "夜刀", "rarity": 2, "elite": 0, "level": 11, "own": True},
        {"name": "白面鸮", "rarity": 5, "elite": 0, "level": 10, "own": True},
        {"name": "杰西卡", "rarity": 4, "elite": 0, "level": 10, "own": True},
        {"name": "米格鲁", "rarity": 3, "elite": 0, "level": 10, "own": True},
        {"name": "芙蓉", "rarity": 3, "elite": 0, "level": 10, "own": True},
        {"name": "安德切尔", "rarity": 3, "elite": 0, "level": 10, "own": True},
        {"name": "黑角", "rarity": 2, "elite": 0, "level": 10, "own": True},
        {"name": "角峰", "rarity": 4, "elite": 0, "level": 10, "own": True},
        {"name": "巡林者", "rarity": 2, "elite": 0, "level": 10, "own": True},
        {"name": "翎羽", "rarity": 3, "elite": 0, "level": 10, "own": True},
        {"name": "12F", "rarity": 2, "elite": 0, "level": 10, "own": True},
    ]


def test_arknights_math_tables_and_bjt_0400_reset() -> None:
    exp_30, lmd_30 = estimate_levelup_cost(5, 0, 1, 30)
    exp_40, lmd_40 = estimate_levelup_cost(5, 0, 1, 40)
    assert 0 < exp_30 < exp_40
    assert 0 < lmd_30 < lmd_40
    assert estimate_promotion_e1_cost(6) == 30000
    assert estimate_promotion_e1_cost(2) == 0

    assert parse_danger_level("LV.15") == 15
    assert parse_danger_level("精英1 LV.1") == 41
    assert parse_danger_level("推荐平均等级：精英1 LV.20") == 60

    # Wednesday 03:30 BJT is still Arknights Tuesday (weekday=1 -> CE open!)
    wed_0330 = datetime(2026, 12, 2, 3, 30, tzinfo=TZ_BJT)
    assert arknights_server_weekday(wed_0330) == 1
    assert best_resource_stage("CE", {"0-1", "0-10"}, now_dt=wed_0330).code == "CE-2"

    # Wednesday 12:00 BJT is Arknights Wednesday (weekday=2 -> CE closed, LS open)
    wed_1200 = datetime(2026, 12, 2, 12, 0, tzinfo=TZ_BJT)
    assert arknights_server_weekday(wed_1200) == 2
    assert best_resource_stage("CE", {"0-1", "0-10"}, now_dt=wed_1200) is None
    assert best_resource_stage("LS", {"0-1", "0-10"}, now_dt=wed_1200).code == "LS-2"


def test_real_m4_replay_workflow() -> None:
    gd = GameDataIndex(DATA_DIR)
    strat = ArknightsStrategist(gamedata=gd)
    snap = AccountSnapshot(
        current_main_stage="TR-8",
        doctor_level=3,
        lmd=16219,
        orundum=3160,
        originite=9,
        sanity_cur=245,
        sanity_max=161,
    )
    box = _m4_starter_box()
    cleared = {"0-8", "0-9", "TR-7", "0-10", "0-11", "1-1", "1-2", "1-3", "1-4", "1-5"}

    # Step A: Unscanned depot -> must scan depot & collect award first.
    plan_a = strat.recommend(snapshot=snap, box=box, depot=DepotSnapshot(), cleared_stages=cleared)
    tools_a = [a["args"].get("action") or a["tool"] for a in plan_a.recommended_actions]
    assert "scan_depot" in tools_a

    # Step B: Depot scanned -> has 10-roll permit + 5★ selector, 0 six-star in Box -> newbie gacha_ten, ask user selector.
    depot_b = DepotSnapshot(
        items=[
            DepotItem(id="2001", name="基础作战记录", count=8),
            DepotItem(id="7004", name="十连寻访凭证", count=1),
            DepotItem(id="pick5", name="5★干员自选券", count=1),
        ],
        updated_at="2026-12-02T12:00:00+08:00",
        total_exp=1600,
        permits_ten=1,
        selector_tickets=["5★干员自选券"],
    )
    plan_b = strat.recommend(snapshot=snap, box=box, depot=depot_b, cleared_stages=cleared, allow_orundum_gacha=True)
    assert plan_b.milestone_id == "newbie_gacha_6star"
    assert plan_b.recommended_actions[0] == {"tool": "enqueue_account_action", "args": {"action": "gacha_ten"}}
    assert any("5★干员自选券" in item for item in plan_b.pending_user_decisions)
    assert len(str(plan_b.to_compact_brief())) <= 950

    # Step C: Suppose we pulled a 6★ and pushed to 2-3 (danger LV.30, 1-10 cleared -> LS-3 unlocked), EXP only 1600 -> must farm LS-3 before raising core, NEVER Nightblade/Yato.
    box_with_6 = [{"name": "能天使", "rarity": 6, "elite": 0, "level": 1, "own": True}, *box]
    cleared_2_3 = cleared | {"TR-8", "1-6", "1-7", "1-8", "1-9", "1-10", "2-1", "2-2"}
    snap_2_3 = snap.model_copy(update={"current_main_stage": "2-3"})
    plan_c = strat.recommend(
        snapshot=snap_2_3,
        box=box_with_6,
        depot=depot_b,
        cleared_stages=cleared_2_3,
        now_dt=datetime(2026, 12, 2, 12, 0, tzinfo=TZ_BJT),
    )
    assert plan_c.recommended_actions[0]["tool"] == "enqueue_daily_routine"
    assert plan_c.recommended_actions[0]["args"]["fight_stage"] == "LS-3"
    raise_act = next(a for a in plan_c.recommended_actions if a["tool"] == "enqueue_raise_operators")
    raised_names = [t["operator_name"] for t in raise_act["args"]["targets"]]
    assert "夜刀" not in raised_names
    assert "黑角" not in raised_names
    assert "12F" not in raised_names
    assert "能天使" in raised_names

    # Step D: Stage tripped + friend support available -> prefer support carry!
    plan_d = strat.recommend(
        snapshot=snap_2_3,
        box=box_with_6,
        depot=depot_b,
        cleared_stages=cleared_2_3,
        friend_supports=[FriendSupportUnit(name="银灰", elite=2, level=80, skill=3)],
        stage_failures={"2-3": {"fail_count": 2, "tripped": True}},
    )
    assert plan_d.support_mode == "prefer"
    assert plan_d.recommended_actions[0]["tool"] == "enqueue_push_stages"
    assert plan_d.recommended_actions[0]["args"]["support_mode"] == "prefer"

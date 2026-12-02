"""Unit and offline integration tests for M3-B1 TacticalAutoPlanner."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from ak_v3.engines.auto_planner import (
    AutoPlanResult,
    TacticalAutoPlanner,
    project_range,
    render_ascii_plan,
)
from ak_v3.gamedata import GameDataIndex

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
TILE_POS_FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "tile_pos"
BOX_18_PATH = REPO_ROOT / "tests" / "fixtures" / "dafeiyu_box_18.json"


@pytest.fixture(scope="module")
def gd() -> GameDataIndex:
    return GameDataIndex(DATA_DIR, tile_pos_dir=TILE_POS_FIXTURE_DIR)


@pytest.fixture(scope="module")
def box_18() -> list[dict]:
    return json.loads(BOX_18_PATH.read_text(encoding="utf-8"))


def test_project_range_four_directions_and_clipping() -> None:
    offsets = [(0, 0), (1, 0), (1, -1)]
    assert set(project_range(offsets, 3, 3, "Right", 7, 7)) == {(3, 3), (4, 3), (4, 2)}
    assert set(project_range(offsets, 3, 3, "Down", 7, 7)) == {(3, 3), (3, 4), (4, 4)}
    assert set(project_range(offsets, 3, 3, "Left", 7, 7)) == {(3, 3), (2, 3), (2, 4)}
    assert set(project_range(offsets, 3, 3, "Up", 7, 7)) == {(3, 3), (3, 2), (2, 2)}

    # Edge clipping at [0, 0]
    assert set(project_range([(0, 0), (1, 0)], 0, 0, "Left", 5, 5)) == {(0, 0)}


def test_gamedata_compact_range_and_routes_loaded(gd: GameDataIndex) -> None:
    fang = gd.lookup_operator_by_id("char_123_fang")
    assert fang is not None
    assert fang["name"] == "芬"

    r31 = gd.lookup_range("3-1")
    assert r31 is not None
    assert (3, 0) in r31 and (0, -1) in r31 and (0, 1) in r31

    for code in ("1-3", "1-4", "1-5", "TR-7"):
        sr = gd.lookup_stage_routes(code)
        assert sr is not None, f"Missing stage_routes entry for {code}"
        geom = gd.get_stage_geometry(code)
        assert geom is not None
        assert sr["width"] == geom.width
        assert sr["height"] == geom.height
        # Verify S and E top-down orientation parity against Arknights-Tile-Pos
        for r in range(geom.height):
            for c in range(geom.width):
                ch = sr["terrain"][r][c]
                tp = geom.tiles[f"{c},{r}"]
                if tp.is_start:
                    assert ch == "S", f"{code} [{c},{r}] expected S got {ch}"
                if tp.is_end:
                    assert ch == "E", f"{code} [{c},{r}] expected E got {ch}"
                if ch in ("=",):
                    assert tp.buildable_type == 2

    # Verify 1-3 [4, 4] tile_fence preserved as 'F' (melee-buildable yet non-walkable)
    sr13 = gd.lookup_stage_routes("1-3")
    assert sr13 is not None
    assert sr13["terrain"][4][4] == "F"


def test_gamedata_graceful_when_optional_tactical_files_missing(tmp_path: Path) -> None:
    for fname in ("operators_compact.json", "stages_compact.json", "enemies_compact.json"):
        shutil.copy2(DATA_DIR / fname, tmp_path / fname)
    stripped = GameDataIndex(tmp_path)
    assert stripped.lookup_range("3-1") is None
    assert stripped.lookup_stage_routes("1-3") is None
    assert stripped.lookup_operator_by_id("char_123_fang") is not None


@pytest.mark.parametrize(
    ("stage_code", "min_walk_blocked", "min_fly_covered", "expect_formation"),
    [
        ("1-3", 4, 0, True),
        ("1-4", 3, 1, True),
        ("1-5", 4, 2, True),
        ("TR-7", 1, 0, False),
    ],
)
def test_auto_planner_four_stages_speed_validity_and_coverage(
    gd: GameDataIndex,
    box_18: list[dict],
    stage_code: str,
    min_walk_blocked: int,
    min_fly_covered: int,
    expect_formation: bool,
) -> None:
    planner = TacticalAutoPlanner(gd)
    # Warm solve check for all 3 variants
    variants: list[AutoPlanResult] = planner.generate_variants(stage_code, box_18)
    assert len(variants) == 3

    for v in variants:
        assert v.solve_ms < 50.0, f"{stage_code} {v.variant_id} took {v.solve_ms}ms (>= 50ms)"
        assert v.formation is expect_formation
        assert v.diagnostics["walk_routes_blocked"] >= min_walk_blocked
        assert v.diagnostics["fly_routes_covered"] >= min_fly_covered

        cj = v.copilot_json
        assert cj["minimum_required"] == "v4.0.0"
        assert cj["actions"][0]["type"] == "SpeedUp"
        assert cj["actions"][-1]["type"] == "SkillDaemon"
        deploys = [a for a in cj["actions"] if a["type"] == "Deploy"]
        assert len(deploys) == len(v.placements) > 0
        assert len(deploys) + len(v.predefined_placed) <= v.character_limit

        opers_by_name = {op["name"]: op for op in cj["opers"]}
        for dec in v.placements:
            op_cfg = opers_by_name[dec.name]
            if dec.rarity <= 2:
                assert op_cfg == {"name": dec.name, "skill_usage": 0}
            else:
                assert op_cfg == {"name": dec.name, "skill": 1, "skill_usage": 1}

        if stage_code == "1-3" and v.variant_id == "variant_a_pocket":
            assert any(dec.name == "夜刀" and dec.rarity == 2 for dec in v.placements)
            assert opers_by_name["夜刀"] == {"name": "夜刀", "skill_usage": 0}

        # ASCII renderer sanity
        ascii_out = render_ascii_plan(v)
        assert stage_code in ascii_out
        assert "部署明细" in ascii_out
        for dec in v.placements:
            assert dec.name in ascii_out
            assert f"[{dec.location[0]},{dec.location[1]}]" in ascii_out

    # Variant A specific tactical guarantees
    var_a = variants[0]
    assert var_a.diagnostics["blockers_healed"] >= (
        var_a.diagnostics["blockers_total"] if stage_code != "TR-7" else 0
    )

    if stage_code == "1-3":
        # Never place a lane blocker on tile_fence [4, 4]
        assert all(dec.location != (4, 4) for dec in var_a.placements)

    if stage_code == "TR-7":
        deployed_names = {d.name for d in var_a.placements}
        assert deployed_names <= {"蛇屠箱", "安德切尔"}
        assert "蛇屠箱" in deployed_names and "安德切尔" in deployed_names
        # Must not collide with predefined 芬 @ [5, 3]
        assert all(d.location != (5, 3) for d in var_a.placements)
    else:
        # Three variants must yield genuinely distinct tactical builds/placements
        sigs = {
            tuple((d.name, d.location, d.direction) for d in v.placements)
            for v in variants
        }
        assert len(sigs) >= 2


def test_bfs_fallback_when_stage_absent_from_routes_compact(
    gd: GameDataIndex,
    box_18: list[dict],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gd, "lookup_stage_routes", lambda _q: None)
    planner = TacticalAutoPlanner(gd)
    plan = planner.plan_variant("1-4", box_18, "variant_a_pocket")
    assert plan.route_source == "bfs_fallback"
    assert plan.solve_ms < 50.0
    assert plan.diagnostics["walk_routes_total"] >= 3
    assert plan.diagnostics["walk_routes_blocked"] == plan.diagnostics["walk_routes_total"]


def test_ls1_single_choke_deploys_healed_choke_defender_early(gd: GameDataIndex) -> None:
    m4_like_box = [
        {"name": "芬", "elite": 0, "level": 11, "rarity": 3},
        {"name": "米格鲁", "elite": 0, "level": 10, "rarity": 3},
        {"name": "黑角", "elite": 0, "level": 10, "rarity": 2},
        {"name": "芙蓉", "elite": 0, "level": 10, "rarity": 3},
        {"name": "安赛尔", "elite": 0, "level": 1, "rarity": 3},
        {"name": "巡林者", "elite": 0, "level": 10, "rarity": 2},
        {"name": "安德切尔", "elite": 0, "level": 10, "rarity": 3},
        {"name": "流星", "elite": 0, "level": 1, "rarity": 4},
        {"name": "杜林", "elite": 0, "level": 1, "rarity": 2},
        {"name": "炎熔", "elite": 0, "level": 1, "rarity": 3},
        {"name": "泡普卡", "elite": 0, "level": 1, "rarity": 3},
    ]
    planner = TacticalAutoPlanner(gd)
    variants = planner.generate_variants("LS-1", m4_like_box)
    var_a = variants[0]
    assert var_a.solve_ms < 50.0
    assert var_a.diagnostics["walk_routes_blocked"] == var_a.diagnostics["walk_routes_total"]
    assert var_a.diagnostics["blockers_healed"] == var_a.diagnostics["blockers_total"]

    early_dps = next(d for d in var_a.placements if d.order == 2)
    assert early_dps.profession in ("狙击", "术师")
    assert early_dps.cost <= 12
    beagle = next(d for d in var_a.placements if d.name == "米格鲁")
    assert beagle.order <= 4
    sigs = {tuple((d.name, d.location, d.direction) for d in v.placements) for v in variants}
    assert len(sigs) >= 2


def test_roadblock_stages_tr8_and_1_6_reroute_and_compile(gd: GameDataIndex, box_18: list[dict]) -> None:
    planner = TacticalAutoPlanner(gd)

    tr8 = planner.plan_variant("TR-8", box_18, "variant_a_pocket")
    assert tr8.formation is False
    assert tr8.diagnostics["crates_placed"] == 1
    assert tr8.diagnostics["walk_routes_blocked"] == tr8.diagnostics["walk_routes_total"] == 2
    crate_tr8 = next(d for d in tr8.placements if d.name == "障碍物")
    assert crate_tr8.location == (6, 4)
    assert crate_tr8.direction == "None"
    assert crate_tr8.order > max(d.order for d in tr8.placements if d.name in ("芬", "克洛丝"))
    assert all(op["name"] != "障碍物" for op in tr8.copilot_json["opers"])
    crate_acts = [a for a in tr8.copilot_json["actions"] if a.get("name") == "障碍物"]
    assert len(crate_acts) == 2
    for crate_act in crate_acts:
        assert crate_act["location"] == [6, 4]
        assert crate_act["direction"] == "None"
        assert "pre_delay" not in crate_act

    p16 = planner.plan_variant("1-6", box_18, "variant_a_pocket")
    assert p16.formation is True
    assert p16.diagnostics["crates_placed"] == 2
    assert p16.diagnostics["walk_routes_blocked"] == p16.diagnostics["walk_routes_total"]
    crates_16 = [d for d in p16.placements if d.name == "障碍物"]
    assert {c.location for c in crates_16} == {(3, 2), (2, 3)}
    assert all(c.direction == "None" for c in crates_16)
    assert max(c.order for c in crates_16) < min(d.order for d in p16.placements if not d.is_token)
    assert all(op["name"] != "障碍物" for op in p16.copilot_json["opers"])
    crate_acts_16 = [a for a in p16.copilot_json["actions"] if a.get("name") == "障碍物"]
    assert len(crate_acts_16) == 2
    for a in crate_acts_16:
        assert "pre_delay" not in a


def test_tr10_includes_delayed_beagle_card(gd: GameDataIndex, box_18: list[dict]) -> None:
    planner = TacticalAutoPlanner(gd)
    tr10 = planner.plan_variant("TR-10", box_18, "variant_a_pocket")
    assert tr10.formation is False
    names = [d.name for d in tr10.placements]
    assert "杰西卡" in names and "米格鲁" in names
    jes = next(d for d in tr10.placements if d.name == "杰西卡")
    beagle = next(d for d in tr10.placements if d.name == "米格鲁")
    assert jes.order < beagle.order
    beagle_act = next(a for a in tr10.copilot_json["actions"] if a.get("name") == "米格鲁")
    assert "pre_delay" not in beagle_act

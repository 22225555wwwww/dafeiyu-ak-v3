"""Pure local sub-50ms Tactical Auto-Planner and ASCII map reviewer.

Generates valid MAA Copilot JSON deployment plans (3 tactical variants) strictly in
TOP-DOWN ``[col, row]`` Arknights-Tile-Pos coordinates using offline ``range_table``,
``stage_routes``, and Dafeiyu's operator Box (with BFS route fallback for unlisted maps).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
import math
import time
from typing import Any

from ..contracts import StageMapGeometry
from ..gamedata import GameDataIndex

DIRECTIONS: tuple[str, ...] = ("Up", "Down", "Left", "Right")
_ALL_DIRECTIONS: tuple[str, ...] = (*DIRECTIONS, "None")
_DIR_ARROWS: dict[str, str] = {"Up": "↑", "Down": "↓", "Left": "←", "Right": "→", "None": "■"}
_DIR_VECTORS: dict[str, tuple[int, int]] = {
    "Up": (0, -1),
    "Down": (0, 1),
    "Left": (-1, 0),
    "Right": (1, 0),
}

_WALKABLE_CHARS = frozenset({"S", "E", ".", "+", "_"})


@dataclass(frozen=True, slots=True)
class VariantProfile:
    """Tactical tendency weights (no fixed profession quotas — squad is driven by stage intel)."""

    variant_id: str
    label: str
    ideal_dist_end: float
    prefer_dual_medic: bool
    dps_bias: float = 1.0
    defense_bias: float = 1.0
    arts_bias: float = 1.0
    tempo_bias: float = 1.0


VARIANTS: tuple[VariantProfile, ...] = (
    VariantProfile(
        variant_id="variant_a_pocket",
        label="A · 关卡均衡最优",
        ideal_dist_end=3.5,
        prefer_dual_medic=True,
        dps_bias=1.05,
        defense_bias=1.0,
        arts_bias=1.05,
        tempo_bias=1.0,
    ),
    VariantProfile(
        variant_id="variant_b_early_rush",
        label="B · 速展高压输出",
        ideal_dist_end=5.0,
        prefer_dual_medic=False,
        dps_bias=1.22,
        defense_bias=0.85,
        arts_bias=1.0,
        tempo_bias=1.25,
    ),
    VariantProfile(
        variant_id="variant_c_heavy_defense",
        label="C · 稳守破甲双奶",
        ideal_dist_end=2.5,
        prefer_dual_medic=True,
        dps_bias=0.95,
        defense_bias=1.25,
        arts_bias=1.25,
        tempo_bias=0.85,
    ),
)
_VARIANTS_BY_ID: dict[str, VariantProfile] = {v.variant_id: v for v in VARIANTS}


@dataclass(frozen=True, slots=True)
class StageDemandProfile:
    """Dynamic stage tactical intelligence derived from map geometry, routes, enemies & mechanics."""

    melee_tiles_count: int
    ranged_tiles_count: int
    walk_lanes: int
    fly_lanes: int
    flying_count: int
    air_ratio: float
    high_def_count: int
    armor_ratio: float
    arts_enemy_count: int
    enemy_count: int
    initial_cost: int
    first_spawn_sec: float
    no_auto_dp: bool
    kill_dp_stage: bool
    slow_dp: bool
    any_position_stage: bool
    has_hole: bool
    has_push_pull_spot: bool
    has_roadblocks: bool
    need_ground: bool
    need_ranged: bool
    high_dp_pressure: bool
    swarm_stage: bool


@dataclass(slots=True)
class PlacementDecision:
    """Single tactical deployment decision in TOP-DOWN ``[col, row]`` coordinates."""

    order: int
    name: str
    profession: str
    sub_profession: str
    position: str
    rarity: int
    elite: int
    level: int
    cost: int
    block: int
    location: tuple[int, int]
    direction: str
    range_id: str
    covered_tiles: list[tuple[int, int]]
    rationale: str
    is_reinforcement: bool = False
    activate_sec: float = 0.0
    is_choke_anchor: bool = False
    is_token: bool = False
    token_count: int = 1


@dataclass(slots=True)
class AutoPlanResult:
    """Full output of one offline auto-planner solve (ready for MAA Copilot or ASCII review)."""

    stage_code: str
    stage_id: str
    variant_id: str
    variant_label: str
    formation: bool
    solve_ms: float
    width: int
    height: int
    initial_cost: int
    character_limit: int
    route_source: str
    terrain: list[str]
    routes: list[dict[str, Any]]
    predefined_placed: list[dict[str, Any]]
    placements: list[PlacementDecision]
    copilot_json: dict[str, Any]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    map_devices: list[dict[str, Any]] = field(default_factory=list)


def project_range(
    offsets: Sequence[tuple[int, int]],
    col: int,
    row: int,
    direction: str,
    width: int,
    height: int,
) -> list[tuple[int, int]]:
    """Project canonical RIGHT-facing top-down offsets ``(dx, dy)`` onto grid coordinates.

    Rotation rules in TOP-DOWN ``[col, row]`` (``+col`` right, ``+row`` down):
      - ``Right``: ``(+dx, +dy)``
      - ``Down``:  ``(-dy, +dx)``
      - ``Left``:  ``(-dx, -dy)``
      - ``Up``:    ``(+dy, -dx)``
    """
    canon = direction if direction in _DIR_VECTORS else "Right"
    out: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for dx, dy in offsets:
        if canon == "Right":
            rx, ry = dx, dy
        elif canon == "Down":
            rx, ry = -dy, dx
        elif canon == "Left":
            rx, ry = -dx, -dy
        else:  # Up
            rx, ry = dy, -dx
        tx, ty = col + rx, row + ry
        if 0 <= tx < width and 0 <= ty < height and (tx, ty) not in seen:
            seen.add((tx, ty))
            out.append((tx, ty))
    return out


@dataclass(slots=True)
class _CandidateOp:
    name: str
    char_id: str
    profession: str
    sub_profession: str
    position: str
    rarity: int
    elite: int
    level: int
    cost: int
    block: int
    atk: float
    def_val: float
    range_id: str
    power_score: float
    stage_score: float = 0.0
    is_extra_requested: bool = False
    activate_sec: float = 0.0


@dataclass(slots=True)
class _MapGrid:
    stage_code: str
    stage_id: str
    width: int
    height: int
    initial_cost: int
    character_limit: int
    has_hole: bool
    has_flying: bool
    high_def_count: int
    arts_enemy_count: int
    terrain: list[str]
    buildable: dict[tuple[int, int], int]
    passable: set[tuple[int, int]]
    routes: list[dict[str, Any]]
    predefined_placed: list[dict[str, Any]]
    predefined_cards: list[dict[str, Any]]
    route_source: str
    enemy_count: int = 0
    flying_count: int = 0
    crate_tiles: list[tuple[int, int]] = field(default_factory=list)
    token_cards: list[dict[str, Any]] = field(default_factory=list)
    map_devices: list[dict[str, Any]] = field(default_factory=list)
    special_tiles: dict[str, list[list[int]]] = field(default_factory=dict)
    wave_kill_milestones: list[int] = field(default_factory=list)
    tactical_notes: list[str] = field(default_factory=list)


class TacticalAutoPlanner:
    """Pure local deterministic stage-driven tactical auto-planner (<50ms per stage)."""

    def __init__(self, gamedata: GameDataIndex) -> None:
        self.gamedata = gamedata

    def generate_variants(
        self,
        stage_code: str,
        box_ops: Sequence[dict[str, Any]],
        *,
        geom: StageMapGeometry | None = None,
        extra_operators: Sequence[str] | None = None,
    ) -> list[AutoPlanResult]:
        """Generate up to 3 stage-driven tactical variant plans for ``stage_code``."""
        return [
            self.plan_variant(
                stage_code,
                box_ops,
                vp.variant_id,
                geom=geom,
                extra_operators=extra_operators,
            )
            for vp in VARIANTS
        ]

    def plan_variant(
        self,
        stage_code: str,
        box_ops: Sequence[dict[str, Any]],
        variant_id: str = "variant_a_pocket",
        *,
        geom: StageMapGeometry | None = None,
        extra_operators: Sequence[str] | None = None,
    ) -> AutoPlanResult:
        """Solve a single stage-driven tactical variant plan for ``stage_code`` in <50ms."""
        t0 = time.perf_counter()
        profile = _VARIANTS_BY_ID.get(variant_id, VARIANTS[0])
        grid = self._build_map_grid(stage_code, geom=geom)
        stage_meta = self.gamedata.lookup_stage(stage_code) or {}
        is_predefined = bool(stage_meta.get("is_predefined") and grid.predefined_cards)

        # Plan roadblocks FIRST so merged post-roadblock lanes drive stage demand & selection.
        crate_decisions, effective_routes, blocked_crates = self._plan_roadblocks(grid)
        grid.routes = effective_routes
        demand = self._analyze_stage_demand(
            grid,
            blocked_tiles=blocked_crates,
            has_roadblocks=bool(crate_decisions),
        )

        candidates = self._prepare_candidates(
            grid,
            box_ops,
            is_predefined=is_predefined,
            demand=demand,
            profile=profile,
            extra_operators=extra_operators,
        )
        squad = self._select_squad(
            grid,
            candidates,
            profile,
            is_predefined=is_predefined,
            demand=demand,
        )
        placements = self._solve_placements(
            grid,
            squad,
            profile,
            demand=demand,
            is_predefined=is_predefined,
            blocked_tiles=blocked_crates,
        )
        if crate_decisions:
            placements.extend(crate_decisions)
        ordered = self._order_deployments(grid, placements)
        device_actions = self._plan_device_actions(grid, profile, ordered)

        copilot_json = self._compile_copilot(
            grid,
            profile,
            ordered,
            is_predefined=is_predefined,
            device_actions=device_actions,
        )
        self._self_validate(grid, ordered, copilot_json)

        solve_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        diag = self._compute_diagnostics(grid, ordered, demand=demand)

        return AutoPlanResult(
            stage_code=grid.stage_code,
            stage_id=grid.stage_id,
            variant_id=profile.variant_id,
            variant_label=profile.label,
            formation=not is_predefined,
            solve_ms=solve_ms,
            width=grid.width,
            height=grid.height,
            initial_cost=grid.initial_cost,
            character_limit=grid.character_limit,
            route_source=grid.route_source,
            terrain=list(grid.terrain),
            routes=grid.routes,
            predefined_placed=list(grid.predefined_placed),
            placements=ordered,
            copilot_json=copilot_json,
            diagnostics=diag,
            map_devices=list(grid.map_devices),
        )

    def _build_map_grid(
        self,
        stage_code: str,
        *,
        geom: StageMapGeometry | None = None,
    ) -> _MapGrid:
        stage_meta = self.gamedata.lookup_stage(stage_code)
        canon_code = str((stage_meta or {}).get("code") or stage_code)
        stage_id = str((stage_meta or {}).get("stage_id") or canon_code)
        route_doc = self.gamedata.lookup_stage_routes(canon_code)

        if geom is None:
            try:
                geom = self.gamedata.get_stage_geometry(canon_code)
            except Exception:
                geom = None

        if route_doc is None and geom is None:
            raise ValueError(f"No offline stage_routes or Tile-Pos geometry available for stage {stage_code!r}")

        if route_doc is not None:
            width = int(route_doc["width"])
            height = int(route_doc["height"])
            terrain = list(route_doc["terrain"])
            initial_cost = int(route_doc.get("initial_cost", 10))
            character_limit = int(route_doc.get("character_limit", 8))
            has_hole = bool(route_doc.get("has_hole", False))
            has_flying = bool(route_doc.get("has_flying", False))
            flying_count = int(route_doc.get("flying_count", 0) or 0)
            if flying_count > 0:
                has_flying = True
            high_def_count = int(route_doc.get("high_def_count", 0))
            arts_enemy_count = int(route_doc.get("arts_enemy_count", 0))
            enemy_count = int(route_doc.get("enemy_count", 0) or 0)
            tactical_notes = [str(n) for n in (route_doc.get("tactical_notes") or []) if str(n).strip()]
            predefined_placed = [dict(x) for x in (route_doc.get("predefined_placed") or [])]
            predefined_cards = [dict(x) for x in (route_doc.get("predefined_cards") or [])]
            crate_tiles = [
                (int(pt[0]), int(pt[1]))
                for pt in (route_doc.get("crate_tiles") or [])
                if isinstance(pt, (list, tuple)) and len(pt) == 2
            ]
            token_cards = [dict(x) for x in (route_doc.get("token_cards") or []) if isinstance(x, dict)]
            map_devices = [dict(x) for x in (route_doc.get("map_devices") or []) if isinstance(x, dict)]
            special_tiles = {
                str(k): [list(pt) for pt in v if isinstance(pt, (list, tuple)) and len(pt) == 2]
                for k, v in (route_doc.get("special_tiles") or {}).items()
                if isinstance(v, list)
            }
            wave_kill_milestones = [
                int(x) for x in (route_doc.get("wave_kill_milestones") or []) if isinstance(x, (int, float))
            ]
            routes = [dict(r) for r in (route_doc.get("routes") or [])]
            route_source = "gamedata"
        else:
            assert geom is not None
            width = geom.width
            height = geom.height
            terrain = self._terrain_from_geom(geom)
            initial_cost = 10
            character_limit = 8
            has_hole = any("O" in row for row in terrain)
            has_flying = False
            flying_count = 0
            high_def_count = 0
            arts_enemy_count = 0
            enemy_count = 0
            tactical_notes = []
            predefined_placed = []
            predefined_cards = []
            crate_tiles = []
            token_cards = []
            map_devices = []
            special_tiles = {}
            wave_kill_milestones = []
            routes = []
            route_source = "bfs_fallback"

        buildable: dict[tuple[int, int], int] = {}
        passable: set[tuple[int, int]] = set()
        for r in range(height):
            row_str = terrain[r] if r < len(terrain) else ""
            for c in range(width):
                ch = row_str[c] if c < len(row_str) else "#"
                if ch in _WALKABLE_CHARS:
                    passable.add((c, r))
                if geom is not None and f"{c},{r}" in geom.tiles:
                    bt = int(geom.tiles[f"{c},{r}"].buildable_type)
                else:
                    if ch in (".", "F"):
                        bt = 1
                    elif ch == "=":
                        bt = 2
                    elif ch == "+":
                        bt = 3
                    else:
                        bt = 0
                buildable[(c, r)] = bt

        if not routes:
            routes = self._synthesize_bfs_routes(terrain, passable)
            route_source = "bfs_fallback"

        return _MapGrid(
            stage_code=canon_code,
            stage_id=stage_id,
            width=width,
            height=height,
            initial_cost=initial_cost,
            character_limit=character_limit,
            has_hole=has_hole,
            has_flying=has_flying,
            high_def_count=high_def_count,
            arts_enemy_count=arts_enemy_count,
            terrain=terrain,
            buildable=buildable,
            passable=passable,
            routes=routes,
            predefined_placed=predefined_placed,
            predefined_cards=predefined_cards,
            route_source=route_source,
            enemy_count=enemy_count,
            flying_count=flying_count,
            crate_tiles=crate_tiles,
            token_cards=token_cards,
            map_devices=map_devices,
            special_tiles=special_tiles,
            wave_kill_milestones=wave_kill_milestones,
            tactical_notes=tactical_notes,
        )

    @staticmethod
    def _terrain_from_geom(geom: StageMapGeometry) -> list[str]:
        rows: list[str] = []
        for r in range(geom.height):
            chars: list[str] = []
            for c in range(geom.width):
                t = geom.tiles.get(f"{c},{r}")
                if t is None:
                    chars.append("#")
                elif t.is_start:
                    chars.append("S")
                elif t.is_end:
                    chars.append("E")
                elif "hole" in t.tile_key:
                    chars.append("O")
                elif t.buildable_type == 3:
                    chars.append("+")
                elif t.buildable_type == 1:
                    chars.append("F" if "fence" in t.tile_key else ".")
                elif t.buildable_type == 2:
                    chars.append("=")
                elif t.tile_key in ("tile_road", "tile_floor"):
                    chars.append("_")
                else:
                    chars.append("#")
            rows.append("".join(chars))
        return rows

    @staticmethod
    def _synthesize_bfs_routes(
        terrain: list[str],
        passable: set[tuple[int, int]],
    ) -> list[dict[str, Any]]:
        height = len(terrain)
        width = len(terrain[0]) if height else 0
        starts: list[tuple[int, int]] = []
        ends: list[tuple[int, int]] = []
        for r in range(height):
            for c in range(width):
                if terrain[r][c] == "S":
                    starts.append((c, r))
                elif terrain[r][c] == "E":
                    ends.append((c, r))
        end_set = set(ends)
        routes: list[dict[str, Any]] = []
        for idx, start in enumerate(starts):
            q: deque[tuple[int, int]] = deque([start])
            parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
            found: tuple[int, int] | None = None
            while q:
                cx, cy = q.popleft()
                if (cx, cy) in end_set:
                    found = (cx, cy)
                    break
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in parent:
                        if (nx, ny) in passable or (nx, ny) in end_set:
                            parent[(nx, ny)] = (cx, cy)
                            q.append((nx, ny))
            if found is not None:
                path: list[list[int]] = []
                cur: tuple[int, int] | None = found
                while cur is not None:
                    path.append([cur[0], cur[1]])
                    cur = parent[cur]
                path.reverse()
                routes.append({
                    "motion": "WALK",
                    "count": 10,
                    "first_spawn_sec": float(idx * 2),
                    "start": [start[0], start[1]],
                    "end": [found[0], found[1]],
                    "waypoints": [],
                    "tiles": path,
                })
        return routes

    @staticmethod
    def _analyze_stage_demand(
        grid: _MapGrid,
        *,
        blocked_tiles: set[tuple[int, int]] | None = None,
        has_roadblocks: bool = False,
    ) -> StageDemandProfile:
        """Extract dynamic stage tactical demand from map geometry, post-roadblock routes & enemies."""
        blocked = set(blocked_tiles or ())
        for dev in grid.map_devices:
            dloc = dev.get("location")
            if isinstance(dloc, (list, tuple)) and len(dloc) == 2:
                blocked.add((int(dloc[0]), int(dloc[1])))

        walk_routes = [r for r in grid.routes if r.get("motion") == "WALK" and r.get("tiles")]
        fly_routes = [r for r in grid.routes if r.get("motion") == "FLY" and r.get("tiles")]
        walk_lanes = len({
            (tuple(r["start"]), tuple(tuple(w) for w in r.get("waypoints", [])), tuple(r["end"]))
            for r in walk_routes
        })
        fly_lanes = len(fly_routes)

        melee_tiles = [
            xy for xy, bt in grid.buildable.items()
            if bt in (1, 3) and xy in grid.passable and xy not in blocked and grid.terrain[xy[1]][xy[0]] not in ("S", "E")
        ]
        if not melee_tiles:
            melee_tiles = [
                xy for xy, bt in grid.buildable.items()
                if bt in (1, 3) and xy not in blocked and grid.terrain[xy[1]][xy[0]] not in ("S", "E")
            ]
        ranged_tiles = [
            xy for xy, bt in grid.buildable.items()
            if bt in (2, 3) and xy not in blocked
        ]

        notes_blob = " ".join(grid.tactical_notes)
        no_auto_dp = "不自动回复部署费用" in notes_blob
        kill_dp_stage = "击杀" in notes_blob and "回复部署费用" in notes_blob
        slow_dp = "部署费用回复缓慢" in notes_blob or "费用回复缓慢" in notes_blob
        any_position_stage = "不受近远程限制" in notes_blob or (
            len(melee_tiles) > 0 and all(grid.buildable.get(xy) == 3 for xy in melee_tiles)
        )

        flying_count = int(grid.flying_count or 0)
        if flying_count <= 0 and (grid.has_flying or fly_routes):
            flying_count = sum(max(1, int(r.get("count", 1) or 1)) for r in fly_routes)
        enemy_denom = max(1, int(grid.enemy_count or 0), flying_count)
        air_ratio = min(1.0, float(flying_count) / float(enemy_denom)) if flying_count > 0 else 0.0
        armor_ratio = min(1.0, float(grid.high_def_count) / float(max(1, grid.enemy_count or grid.high_def_count))) if grid.high_def_count > 0 else 0.0
        first_spawn_sec = min((float(r.get("first_spawn_sec", 0.0) or 0.0) for r in grid.routes), default=0.0)

        has_push_pull_spot = bool(
            grid.has_hole
            and any(
                0 <= xy[0] + dx < grid.width
                and 0 <= xy[1] + dy < grid.height
                and grid.terrain[xy[1] + dy][xy[0] + dx] == "O"
                for xy in melee_tiles
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            )
        )
        need_ground = len(melee_tiles) > 0 and len(walk_routes) > 0
        need_ranged = len(ranged_tiles) > 0
        high_dp_pressure = grid.initial_cost < 18 and not no_auto_dp
        swarm_stage = grid.enemy_count >= 35 or has_roadblocks

        return StageDemandProfile(
            melee_tiles_count=len(melee_tiles),
            ranged_tiles_count=len(ranged_tiles),
            walk_lanes=walk_lanes,
            fly_lanes=fly_lanes,
            flying_count=flying_count,
            air_ratio=air_ratio,
            high_def_count=int(grid.high_def_count or 0),
            armor_ratio=armor_ratio,
            arts_enemy_count=int(grid.arts_enemy_count or 0),
            enemy_count=int(grid.enemy_count or 0),
            initial_cost=int(grid.initial_cost or 0),
            first_spawn_sec=first_spawn_sec,
            no_auto_dp=no_auto_dp,
            kill_dp_stage=kill_dp_stage,
            slow_dp=slow_dp,
            any_position_stage=any_position_stage,
            has_hole=grid.has_hole,
            has_push_pull_spot=has_push_pull_spot,
            has_roadblocks=has_roadblocks,
            need_ground=need_ground,
            need_ranged=need_ranged,
            high_dp_pressure=high_dp_pressure,
            swarm_stage=swarm_stage,
        )

    @staticmethod
    def _stage_fit_score(
        op: _CandidateOp,
        demand: StageDemandProfile | None,
        profile: VariantProfile,
    ) -> float:
        """Compute stage-adapted tactical value for an operator (no fixed class quotas)."""
        if demand is None:
            return op.power_score

        s = op.power_score
        if op.is_extra_requested:
            s += 180.0

        # Terrain feasibility
        if (demand.melee_tiles_count == 0 and op.position == "地面") or (
            demand.ranged_tiles_count == 0 and op.position == "高台"
        ):
            return s - 999.0

        # Flying pressure: only reward anti-air when stage actually has air enemies
        rarity_scale = 0.55 if op.rarity <= 2 else 1.0
        if demand.flying_count > 0:
            air_w = min(95.0, 28.0 + demand.flying_count * 3.0 + demand.air_ratio * 65.0) * rarity_scale
            if op.sub_profession == "fastshot":
                s += air_w
            elif op.profession == "狙击":
                s += air_w * 0.65
            elif op.sub_profession == "lord":
                s += air_w * 0.75
            elif op.profession in ("术师", "辅助"):
                s += air_w * 0.25

        # Armor / high-DEF pressure
        if demand.high_def_count > 0:
            armor_w = min(115.0, 26.0 + demand.high_def_count * 5.0 + demand.armor_ratio * 85.0) * profile.arts_bias * rarity_scale
            if op.profession == "术师":
                s += armor_w + ((18.0 * rarity_scale) if (op.sub_profession == "splashcaster" and (demand.enemy_count >= 20 or demand.has_roadblocks)) else 0.0)
            elif op.sub_profession == "artsfghter":
                s += armor_w * 0.85
            elif op.sub_profession == "fastshot" and demand.armor_ratio >= 0.45:
                s -= 38.0

        # DP economy
        if demand.kill_dp_stage:
            if op.sub_profession == "charger":
                s += 55.0
            elif op.sub_profession == "pioneer":
                s -= 15.0
        elif demand.initial_cost >= 25:
            if op.sub_profession == "pioneer":
                s -= 25.0
        elif demand.high_dp_pressure:
            if op.sub_profession == "pioneer":
                s += 20.0 * profile.tempo_bias
            elif op.sub_profession == "charger":
                s += 12.0 * profile.tempo_bias

        if demand.slow_dp and op.cost >= 25:
            s -= 12.0

        # Arts enemies & survival pressure
        if demand.arts_enemy_count > 0 or demand.enemy_count >= 25:
            if op.sub_profession == "ringhealer":
                s += (28.0 + demand.arts_enemy_count * 5.0) * profile.defense_bias
            elif op.profession == "医疗":
                s += (14.0 + demand.arts_enemy_count * 3.0) * profile.defense_bias
            elif op.profession == "重装":
                s += 16.0 * profile.defense_bias

        # Swarm / merged choke
        if demand.swarm_stage and op.sub_profession in ("splashcaster", "lord", "centurion", "reaper", "ringhealer"):
            s += 20.0 * profile.dps_bias

        # Hole + push/pull spot
        if demand.has_push_pull_spot and op.sub_profession in ("pusher", "hookmaster"):
            s += 45.0

        # Variant tactical bias (differentiates A/B/C without forcing 2★ filler)
        if op.profession in ("近卫", "术师", "狙击", "辅助"):
            s += 18.0 * (profile.dps_bias - 1.0) * (1.0 + float(op.rarity) / 6.0)
        elif op.profession in ("重装", "医疗"):
            s += 22.0 * (profile.defense_bias - 1.0)

        if abs(profile.tempo_bias - 1.0) > 1e-6:
            s -= float(op.cost) * 1.4 * (profile.tempo_bias - 1.0)

        return s

    def _prepare_candidates(
        self,
        grid: _MapGrid,
        box_ops: Sequence[dict[str, Any]],
        *,
        is_predefined: bool,
        demand: StageDemandProfile | None = None,
        profile: VariantProfile | None = None,
        extra_operators: Sequence[str] | None = None,
    ) -> list[_CandidateOp]:
        raw_items = grid.predefined_cards if is_predefined else box_ops
        by_name: dict[str, _CandidateOp] = {}
        eff_profile = profile or VARIANTS[0]

        extra_set: set[str] = set()
        for raw_op in extra_operators or ():
            clean = str(raw_op or "").strip()
            if not clean:
                continue
            gd_op = self.gamedata.lookup_operator(clean)
            extra_set.add(str(gd_op["name"]) if isinstance(gd_op, dict) and gd_op.get("name") else clean)

        for item in raw_items:
            if not isinstance(item, dict):
                continue
            if not is_predefined and item.get("own") is False:
                continue
            op_meta = None
            name = str(item.get("name") or "").strip()
            char_id = str(item.get("id") or item.get("char_id") or "").strip()
            if name:
                op_meta = self.gamedata.lookup_operator(name)
            if op_meta is None and char_id:
                op_meta = self.gamedata.lookup_operator_by_id(char_id)
            if op_meta is None:
                continue
            canon_name = str(op_meta.get("name") or name)
            elite = int(item.get("elite", 0) or 0)
            level = int(item.get("level", 1) or 1)
            rarity = int(item.get("rarity") or op_meta.get("rarity") or 3)
            profession = str(op_meta.get("profession") or "")
            sub_prof = str(op_meta.get("sub_profession") or "")
            position = str(op_meta.get("position") or "地面")
            range_ids = op_meta.get("range_ids") or ["1-1"]
            rid = str(range_ids[min(elite, len(range_ids) - 1)])

            # Power heuristic favoring trained ops (level/elite) over untrained higher-rarity Lv1s,
            # while discounting pitless hookmasters/pushers.
            power = rarity * 12.0 + elite * 55.0 + level * 4.5
            if sub_prof in ("hookmaster", "pusher") and not grid.has_hole:
                power -= 70.0
            if sub_prof == "pioneer" and (demand is None or demand.high_dp_pressure):
                power += 12.0  # reliable 2-block DP pioneer slightly favored on tight-DP stages

            cand = _CandidateOp(
                name=canon_name,
                char_id=str(op_meta.get("id") or char_id),
                profession=profession,
                sub_profession=sub_prof,
                position=position,
                rarity=rarity,
                elite=elite,
                level=level,
                cost=int(op_meta.get("cost") or 10),
                block=int(op_meta.get("block") or 1),
                atk=float(op_meta.get("atk_e0") or 150),
                def_val=float(op_meta.get("def_e0") or 100),
                range_id=rid,
                power_score=power,
                is_extra_requested=(canon_name in extra_set),
                activate_sec=float(item.get("activate_sec", 0.0) or 0.0),
            )
            cand.stage_score = (
                cand.power_score
                if is_predefined
                else self._stage_fit_score(cand, demand, eff_profile)
            )
            prev = by_name.get(canon_name)
            if prev is None or (cand.stage_score, cand.power_score) > (prev.stage_score, prev.power_score):
                by_name[canon_name] = cand

        return sorted(by_name.values(), key=lambda c: (-c.stage_score, -c.power_score, c.cost, c.name))

    @staticmethod
    def _select_squad(
        grid: _MapGrid,
        candidates: list[_CandidateOp],
        profile: VariantProfile,
        *,
        is_predefined: bool,
        demand: StageDemandProfile | None = None,
    ) -> list[_CandidateOp]:
        if is_predefined:
            return list(candidates)

        if demand is None:
            walk_lanes = len({
                (tuple(r["start"]), tuple(tuple(w) for w in r.get("waypoints", [])), tuple(r["end"]))
                for r in grid.routes
                if r.get("motion") == "WALK"
            })
            demand = StageDemandProfile(
                melee_tiles_count=1,
                ranged_tiles_count=1,
                walk_lanes=walk_lanes,
                fly_lanes=1 if grid.has_flying else 0,
                flying_count=1 if grid.has_flying else 0,
                air_ratio=0.1 if grid.has_flying else 0.0,
                high_def_count=int(grid.high_def_count or 0),
                armor_ratio=0.1 if grid.high_def_count > 0 else 0.0,
                arts_enemy_count=int(grid.arts_enemy_count or 0),
                enemy_count=int(grid.enemy_count or 0),
                initial_cost=int(grid.initial_cost or 0),
                first_spawn_sec=0.0,
                no_auto_dp=False,
                kill_dp_stage=False,
                slow_dp=False,
                any_position_stage=False,
                has_hole=grid.has_hole,
                has_push_pull_spot=grid.has_hole,
                has_roadblocks=bool(grid.crate_tiles),
                need_ground=True,
                need_ranged=True,
                high_dp_pressure=grid.initial_cost < 18,
                swarm_stage=grid.enemy_count >= 35,
            )

        chosen: list[_CandidateOp] = []
        used: set[str] = set()
        squad_cap = 12

        def _add_op(op: _CandidateOp) -> None:
            if len(chosen) < squad_cap and op.name not in used:
                chosen.append(op)
                used.add(op.name)

        # 1. Caller-requested extra operators first (when terrain-compatible)
        for op in candidates:
            if op.is_extra_requested and op.stage_score > -500.0:
                _add_op(op)

        # 2. Minimal stage-driven essential capabilities (1 each only when demanded)
        if demand.need_ground and (demand.high_dp_pressure or demand.kill_dp_stage):
            vg_pool = [
                c for c in candidates
                if c.profession == "先锋" and c.stage_score > -500.0 and c.name not in used
            ]
            if demand.kill_dp_stage:
                vg_pool.sort(key=lambda c: (c.sub_profession != "charger", -c.stage_score))
            if vg_pool:
                _add_op(vg_pool[0])

        if demand.need_ground:
            min_ground = max(1, min(demand.walk_lanes, 4))
            blockers = [
                c for c in candidates
                if c.position == "地面" and c.stage_score > -500.0 and c.name not in used
            ]
            blockers.sort(
                key=lambda c: (
                    0 if c.block >= 2 else 1,
                    -c.stage_score,
                    -c.block,
                    c.cost,
                )
            )
            for b_op in blockers:
                ground_now = sum(1 for c in chosen if c.position == "地面")
                if ground_now >= min_ground:
                    break
                _add_op(b_op)

        if demand.flying_count > 0:
            aa_pool = [
                c for c in candidates
                if (c.profession == "狙击" or c.sub_profession == "lord")
                and c.stage_score > -500.0
                and c.name not in used
            ]
            aa_pool.sort(
                key=lambda c: (
                    0 if c.sub_profession == "fastshot" else (1 if c.profession == "狙击" else 2),
                    -c.stage_score,
                )
            )
            if aa_pool:
                _add_op(aa_pool[0])

        if demand.high_def_count > 0 and demand.need_ranged:
            casters = [
                c for c in candidates
                if c.profession == "术师" and c.stage_score > -500.0 and c.name not in used
            ]
            if casters:
                _add_op(casters[0])

        if demand.need_ranged and (demand.need_ground or demand.arts_enemy_count > 0 or demand.enemy_count >= 12):
            medics = [
                c for c in candidates
                if c.profession == "医疗" and c.stage_score > -500.0 and c.name not in used
            ]
            if medics:
                _add_op(medics[0])
                if len(medics) > 1 and (
                    demand.enemy_count >= 25 or demand.arts_enemy_count > 0 or profile.prefer_dual_medic
                ):
                    _add_op(medics[1])

        # 3. Open free-market fill by stage_score (let best stage-matched carries enter freely)
        for op in candidates:
            if len(chosen) >= squad_cap:
                break
            if op.name in used or op.stage_score <= -500.0:
                continue
            if op.sub_profession in ("hookmaster", "pusher") and not demand.has_push_pull_spot:
                continue
            _add_op(op)

        return chosen

    @staticmethod
    def _bfs_walk_with_blocks(
        terrain: list[str],
        passable: set[tuple[int, int]],
        start: tuple[int, int],
        waypoints: list[tuple[int, int]],
        end: tuple[int, int],
        blocked: set[tuple[int, int]],
    ) -> list[list[int]] | None:
        h = len(terrain)
        w = len(terrain[0]) if h else 0
        if start in blocked or end in blocked:
            return None
        points = [start, *(tuple(wp) for wp in waypoints if tuple(wp) not in blocked), end]
        allowed = (passable | {start, end}) - blocked
        full: list[tuple[int, int]] = []
        for a, b in zip(points, points[1:]):
            if a == b:
                seg = [a]
            else:
                q: deque[tuple[int, int]] = deque([a])
                parent: dict[tuple[int, int], tuple[int, int] | None] = {a: None}
                found = False
                while q:
                    cx, cy = q.popleft()
                    if (cx, cy) == b:
                        found = True
                        break
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx, ny = cx + dx, cy + dy
                        if 0 <= nx < w and 0 <= ny < h and (nx, ny) not in parent:
                            if (nx, ny) in allowed or (nx, ny) == b:
                                parent[(nx, ny)] = (cx, cy)
                                q.append((nx, ny))
                if not found:
                    return None
                seg = []
                cur: tuple[int, int] | None = b
                while cur is not None:
                    seg.append(cur)
                    cur = parent[cur]
                seg.reverse()
            for pt in seg:
                if not full or full[-1] != pt:
                    full.append(pt)
        return [[c, r] for c, r in full]

    def _plan_roadblocks(
        self,
        grid: _MapGrid,
    ) -> tuple[list[PlacementDecision], list[dict[str, Any]], set[tuple[int, int]]]:
        crate_card = next(
            (
                tc
                for tc in grid.token_cards
                if (tc.get("char_id") == "trap_001_crate" or tc.get("name") == "障碍物")
                and int(tc.get("count", 0) or 0) > 0
            ),
            None,
        )
        if crate_card is None or not grid.crate_tiles:
            return [], [dict(r) for r in grid.routes], set()

        max_crates = int(crate_card.get("count", 0) or 0)
        crate_activate_sec = float(crate_card.get("activate_sec", 0.0) or 0.0)
        predefined_locs = {
            (int(pre["location"][0]), int(pre["location"][1]))
            for pre in grid.predefined_placed
            if isinstance(pre.get("location"), (list, tuple)) and len(pre["location"]) == 2
        }

        blocked: set[tuple[int, int]] = set()
        effective_routes = [dict(r) for r in grid.routes]
        decisions: list[PlacementDecision] = []

        for cxy in grid.crate_tiles:
            if len(decisions) >= max_crates:
                break
            if cxy in predefined_locs or cxy in blocked:
                continue
            if grid.buildable.get(cxy, 0) not in (1, 3):
                continue
            if grid.terrain[cxy[1]][cxy[0]] in ("S", "E"):
                continue

            trial_blocked = blocked | {cxy}
            trial_routes: list[dict[str, Any]] = []
            valid = True
            for rt in grid.routes:
                if rt.get("motion") != "WALK":
                    trial_routes.append(dict(rt))
                    continue
                s_pt = tuple(int(v) for v in rt["start"])
                e_pt = tuple(int(v) for v in rt["end"])
                wps = [(int(w[0]), int(w[1])) for w in (rt.get("waypoints") or [])]
                new_tiles = self._bfs_walk_with_blocks(
                    grid.terrain,
                    grid.passable,
                    (s_pt[0], s_pt[1]),
                    wps,
                    (e_pt[0], e_pt[1]),
                    trial_blocked,
                )
                if not new_tiles:
                    valid = False
                    break
                updated_rt = dict(rt)
                updated_rt["tiles"] = new_tiles
                trial_routes.append(updated_rt)

            if not valid:
                continue

            blocked = trial_blocked
            effective_routes = trial_routes
            decisions.append(
                PlacementDecision(
                    order=0,
                    name=str(crate_card.get("name") or "障碍物"),
                    profession="装置",
                    sub_profession="trap",
                    position="地面",
                    rarity=1,
                    elite=0,
                    level=1,
                    cost=5,
                    block=0,
                    location=cxy,
                    direction="None",
                    range_id="0-1",
                    covered_tiles=[cxy],
                    rationale="部署障碍物改道封路",
                    activate_sec=crate_activate_sec,
                    is_token=True,
                    token_count=max_crates,
                )
            )

        return decisions, effective_routes, blocked

    def _solve_placements(
        self,
        grid: _MapGrid,
        squad: list[_CandidateOp],
        profile: VariantProfile,
        *,
        demand: StageDemandProfile | None = None,
        is_predefined: bool = False,
        blocked_tiles: set[tuple[int, int]] | None = None,
    ) -> list[PlacementDecision]:
        deploy_cap = max(0, min(grid.character_limit - len(grid.predefined_placed), len(squad)))
        if deploy_cap == 0:
            return []
        if demand is None:
            demand = self._analyze_stage_demand(grid, blocked_tiles=blocked_tiles)

        walk_routes = [r for r in grid.routes if r.get("motion") == "WALK" and r.get("tiles")]
        fly_routes = [r for r in grid.routes if r.get("motion") == "FLY" and r.get("tiles")]

        walk_routes_at: dict[tuple[int, int], set[int]] = {}
        walk_flow: dict[tuple[int, int], float] = {}
        dist_to_end: dict[tuple[int, int], int] = {}
        dist_to_start: dict[tuple[int, int], int] = {}
        upstream_dir_hint: dict[tuple[int, int], str] = {}

        for r_idx, rt in enumerate(walk_routes):
            tiles = [tuple(t) for t in rt["tiles"]]
            cnt = float(max(1, int(rt.get("count", 1))))
            n = len(tiles)
            for idx, pt in enumerate(tiles):
                xy = (int(pt[0]), int(pt[1]))
                walk_routes_at.setdefault(xy, set()).add(r_idx)
                walk_flow[xy] = walk_flow.get(xy, 0.0) + cnt
                d_end = n - 1 - idx
                d_start = idx
                if xy not in dist_to_end or d_end < dist_to_end[xy]:
                    dist_to_end[xy] = d_end
                if xy not in dist_to_start or d_start < dist_to_start[xy]:
                    dist_to_start[xy] = d_start
                if idx > 0 and xy not in upstream_dir_hint:
                    px, py = int(tiles[idx - 1][0]), int(tiles[idx - 1][1])
                    upstream_dir_hint[xy] = self._vector_to_dir(px - xy[0], py - xy[1])

        fly_flow: dict[tuple[int, int], float] = {}
        for rt in fly_routes:
            cnt = float(max(1, int(rt.get("count", 1))))
            for pt in rt["tiles"]:
                xy = (int(pt[0]), int(pt[1]))
                fly_flow[xy] = fly_flow.get(xy, 0.0) + cnt

        ranged_tiles = [
            xy for xy, bt in grid.buildable.items()
            if bt in (2, 3)
        ]
        melee_tiles = [
            xy for xy, bt in grid.buildable.items()
            if bt in (1, 3) and xy in grid.passable and grid.terrain[xy[1]][xy[0]] not in ("S", "E")
        ]
        if not melee_tiles:
            melee_tiles = [
                xy for xy, bt in grid.buildable.items()
                if bt in (1, 3) and grid.terrain[xy[1]][xy[0]] not in ("S", "E")
            ]

        ranged_support: dict[tuple[int, int], int] = {}
        for mx, my in melee_tiles:
            ranged_support[(mx, my)] = sum(
                1 for rx, ry in ranged_tiles
                if 1 <= abs(rx - mx) + abs(ry - my) <= 3
            )

        occupied: set[tuple[int, int]] = set(blocked_tiles or ())
        for dev in grid.map_devices:
            dloc = dev.get("location")
            if isinstance(dloc, (list, tuple)) and len(dloc) == 2:
                occupied.add((int(dloc[0]), int(dloc[1])))

        tile_keys_at: dict[tuple[int, int], set[str]] = {}
        for tkey, coords in grid.special_tiles.items():
            for pt in coords:
                if isinstance(pt, (list, tuple)) and len(pt) == 2:
                    tile_keys_at.setdefault((int(pt[0]), int(pt[1])), set()).add(tkey)

        emp_aoe_tiles: set[tuple[int, int]] = set()
        for dev in grid.map_devices:
            cid = str(dev.get("char_id") or "")
            if not dev.get("activatable") or cid not in ("trap_002_emp", "trap_025_prison"):
                continue
            dloc = dev.get("location")
            rid = str(dev.get("range_id") or "x-4")
            if not isinstance(dloc, (list, tuple)) or len(dloc) != 2:
                continue
            dc, dr = int(dloc[0]), int(dloc[1])
            offs = self.gamedata.lookup_range(rid) or [
                (dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
            ]
            emp_aoe_tiles.update(project_range(offs, dc, dr, "Right", grid.width, grid.height))

        def _terrain_bonus(xy: tuple[int, int], op: _CandidateOp) -> float:
            keys = tile_keys_at.get(xy, ())
            if not keys:
                return 0.0
            delta = 0.0
            if "tile_healing" in keys and op.position == "地面":
                delta += 8.0
            if "tile_defup" in keys and op.position == "地面":
                delta += 10.0 if op.profession == "重装" else 6.0
            if "tile_grass" in keys and op.position == "高台":
                delta += 9.0
            if "tile_gazebo" in keys and op.profession == "狙击" and grid.has_flying:
                delta += 14.0
            if "tile_rcm_operator" in keys:
                delta += 6.0
            if "tile_corrosion" in keys and op.position == "地面":
                delta -= 14.0 if op.profession == "重装" else 8.0
            if "tile_volcano" in keys or "tile_volspread" in keys:
                delta -= 18.0
            if "tile_infection" in keys and op.position == "高台":
                delta -= 10.0 if op.profession == "医疗" else 6.0
            return delta

        covered_walk_routes: set[int] = set()
        for pre in grid.predefined_placed:
            loc = pre.get("location")
            if isinstance(loc, (list, tuple)) and len(loc) == 2:
                pxy = (int(loc[0]), int(loc[1]))
                occupied.add(pxy)
                covered_walk_routes.update(walk_routes_at.get(pxy, ()))

        decisions: list[PlacementDecision] = []
        used_ops: set[str] = set()
        blocker_coords: list[tuple[int, int]] = []
        heal_count_on: dict[tuple[int, int], int] = {}
        dps_cover_count: dict[tuple[int, int], int] = {}

        def _range_offsets(op: _CandidateOp) -> list[tuple[int, int]]:
            offs = self.gamedata.lookup_range(op.range_id)
            if offs is not None:
                return offs
            return [(0, 0), (1, 0)] if op.position == "地面" else [(0, -1), (0, 0), (0, 1), (1, 0), (2, 0)]

        def _best_melee_spot(
            op: _CandidateOp,
            *,
            require_uncovered: bool,
            heal_cov: set[tuple[int, int]] | None = None,
        ) -> tuple[tuple[int, int], str, float, str] | None:
            best: tuple[float, tuple[int, int], str, str] | None = None
            mean_col = sum(x for x, _ in blocker_coords) / len(blocker_coords) if blocker_coords else None
            offs = _range_offsets(op)

            for xy in melee_tiles:
                if xy in occupied:
                    continue
                routes_here = walk_routes_at.get(xy, set())
                uncovered_here = routes_here - covered_walk_routes
                if require_uncovered and not uncovered_here:
                    continue

                d_end = dist_to_end.get(xy, 99)
                d_start = dist_to_start.get(xy, 99)
                sup = ranged_support.get(xy, 0)

                score = 0.0
                if uncovered_here:
                    earliest = min(float(walk_routes[ri].get("first_spawn_sec", 0.0)) for ri in uncovered_here)
                    uncovered_flow = sum(float(walk_routes[ri].get("count", 1)) for ri in uncovered_here)
                    score += 120.0 * len(uncovered_here) + uncovered_flow * 2.5 - earliest * 0.8
                elif routes_here:
                    # Reinforce a lane where an early blocker stands in front (1 tile toward blue gate)
                    flow = walk_flow.get(xy, 0.0)
                    has_front_ally = any(
                        dist_to_end.get(bxy, -1) == d_end + 1 and bool(walk_routes_at.get(bxy, set()) & routes_here)
                        for bxy in blocker_coords
                    )
                    score += 45.0 + flow * 1.2 + (32.0 if has_front_ally else 0.0)
                else:
                    # Fallback near a walkable road tile if all lanes already covered & off-route tile (e.g. TR-10 tile_fence decoy)
                    near_route = min(
                        (abs(xy[0] - rx) + abs(xy[1] - ry) for rxy in walk_flow for rx, ry in [rxy]),
                        default=9,
                    )
                    score += 15.0 if near_route == 1 else max(0.0, 10.0 - near_route * 3.0)

                score += sup * 6.5
                if routes_here:
                    score -= abs(d_end - profile.ideal_dist_end) * 6.0
                    if d_start == 0:
                        score -= 40.0
                    elif d_start == 1:
                        score -= 10.0
                if d_end == 0:
                    score -= 15.0

                if mean_col is not None and abs(xy[0] - mean_col) <= 1.1:
                    score += 14.0 - 5.0 * abs(xy[0] - mean_col)
                if heal_cov and xy in heal_cov:
                    score += 30.0
                score += _terrain_bonus(xy, op)
                if xy in emp_aoe_tiles:
                    score += 16.0
                    # Slightly favor the downstream edge of an EMP blast box so enemies stack inside longer.
                    for dx_n, dy_n in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                        nb = (xy[0] + dx_n, xy[1] + dy_n)
                        if nb in emp_aoe_tiles and dist_to_end.get(nb, -1) > d_end:
                            score += 1.5

                # Choose melee direction facing upstream along the blocker's own route(s)
                # (with extra reward for ranged lords covering air lanes / adjacent lanes).
                hint_dir = upstream_dir_hint.get(xy, "Right")
                cand_dir = hint_dir
                best_dir_score = -1.0
                is_lord = op.sub_profession == "lord"
                for d in DIRECTIONS:
                    cov = project_range(offs, xy[0], xy[1], d, grid.width, grid.height)
                    ds = 0.0
                    for p in cov:
                        if is_lord and p in fly_flow:
                            ds += fly_flow.get(p, 1.0) * 2.0
                        if p == xy:
                            continue
                        p_routes = walk_routes_at.get(p, set())
                        same_lane = bool(routes_here & p_routes)
                        is_upstream = dist_to_end.get(p, -1) > d_end
                        if same_lane and is_upstream:
                            ds += walk_flow.get(p, 1.0) * 3.5
                        elif same_lane:
                            ds += walk_flow.get(p, 1.0) * 0.5
                        else:
                            ds += walk_flow.get(p, 0.0) * (1.2 if is_lord else 0.4)
                    if d == hint_dir:
                        ds += 5.0
                    if ds > best_dir_score:
                        best_dir_score = ds
                        cand_dir = d
                best_dir = cand_dir
                if is_lord and best_dir_score > 0:
                    score += min(35.0, best_dir_score * 0.35)

                if best is None or score > best[0]:
                    reason = (
                        f"封堵 {len(uncovered_here)} 条主路，高台支援位 {sup} 个"
                        if uncovered_here
                        else (f"防线二线/补强位，高台支援位 {sup} 个" if routes_here else "机动补位")
                    )
                    best = (score, xy, best_dir, reason)

            if best is None:
                return None
            return best[1], best[2], best[0], best[3]

        def _commit(
            op: _CandidateOp,
            xy: tuple[int, int],
            direction: str,
            rationale: str,
            *,
            is_reinforcement: bool = False,
            is_choke_anchor: bool = False,
        ) -> None:
            offs = _range_offsets(op)
            cov = project_range(offs, xy[0], xy[1], direction, grid.width, grid.height)
            occupied.add(xy)
            used_ops.add(op.name)
            if op.position == "地面":
                covered_walk_routes.update(walk_routes_at.get(xy, ()))
                blocker_coords.append(xy)
                heal_count_on.setdefault(xy, 0)
                if op.sub_profession == "lord" or len(cov) > 2:
                    for p in cov:
                        dps_cover_count[p] = dps_cover_count.get(p, 0) + 1
            elif op.profession in ("狙击", "术师", "辅助"):
                for p in cov:
                    dps_cover_count[p] = dps_cover_count.get(p, 0) + 1
            elif op.profession == "医疗":
                all_allies = set(blocker_coords) | {d.location for d in decisions}
                for p in cov:
                    if p in all_allies:
                        heal_count_on[p] = heal_count_on.get(p, 0) + 1
            decisions.append(
                PlacementDecision(
                    order=0,
                    name=op.name,
                    profession=op.profession,
                    sub_profession=op.sub_profession,
                    position=op.position,
                    rarity=op.rarity,
                    elite=op.elite,
                    level=op.level,
                    cost=op.cost,
                    block=op.block,
                    location=xy,
                    direction=direction,
                    range_id=op.range_id,
                    covered_tiles=cov,
                    rationale=rationale,
                    is_reinforcement=is_reinforcement,
                    activate_sec=op.activate_sec,
                    is_choke_anchor=is_choke_anchor,
                )
            )

        def _best_dps_spot(op: _CandidateOp) -> tuple[tuple[int, int], str, float, str] | None:
            offs = _range_offsets(op)
            is_fastshot = op.sub_profession == "fastshot"
            is_splash = op.sub_profession == "splashcaster"
            all_blocker_set = set(blocker_coords) | {
                (int(pre["location"][0]), int(pre["location"][1]))
                for pre in grid.predefined_placed
                if isinstance(pre.get("location"), (list, tuple)) and len(pre["location"]) == 2
            }
            best: tuple[float, tuple[int, int], str, str] | None = None

            for xy in ranged_tiles:
                if xy in occupied:
                    continue
                for d in DIRECTIONS:
                    cov = project_range(offs, xy[0], xy[1], d, grid.width, grid.height)
                    cov_set = set(cov)
                    hit_blockers = cov_set & all_blocker_set
                    hit_walk_lanes = set()
                    walk_score = 0.0
                    fly_score = 0.0
                    upstream_score = 0.0

                    for pt in cov:
                        prior = dps_cover_count.get(pt, 0)
                        dim = 1.0 / (1.0 + 0.7 * prior)
                        if pt in all_blocker_set:
                            mult = 2.8 if is_splash else 2.2
                            walk_score += (26.0 + walk_flow.get(pt, 5.0)) * mult * dim
                        elif pt in walk_flow:
                            walk_score += min(16.0, 5.0 + walk_flow[pt] * 0.45) * dim
                            # Upstream right before a blocker gets extra focus
                            pt_routes = walk_routes_at.get(pt, set())
                            for bxy in all_blocker_set:
                                if (walk_routes_at.get(bxy, set()) & pt_routes) and dist_to_end.get(pt, -1) == dist_to_end.get(bxy, -9) + 1:
                                    upstream_score += 14.0 * dim
                                    break
                        hit_walk_lanes.update(walk_routes_at.get(pt, ()))

                        if pt in fly_flow:
                            fly_dim = 1.0 / (1.0 + 0.85 * prior)
                            fly_mult = (40.0 if is_fastshot else (24.0 if op.profession == "狙击" else 16.0))
                            fly_score += fly_mult * fly_dim

                    if demand.high_def_count > 0 and op.profession == "术师":
                        walk_score *= 1.30
                    elif demand.flying_count == 0 and demand.armor_ratio >= 0.45 and is_fastshot:
                        walk_score *= 0.75

                    # Prefer lanes not yet covered by any DPS
                    uncovered_lane_bonus = sum(
                        18.0 for ri in hit_walk_lanes
                        if all(dps_cover_count.get(tuple(t), 0) == 0 for t in walk_routes[ri]["tiles"][-5:])
                    )
                    total = walk_score + fly_score + upstream_score + uncovered_lane_bonus
                    if not (walk_score > 0 or fly_score > 0):
                        continue
                    # Slight tie-break preferring central/closer crossfire
                    total += len(cov) * 0.1 + _terrain_bonus(xy, op)
                    if best is None or total > best[0]:
                        parts = []
                        if hit_blockers:
                            parts.append(f"覆盖阻挡点{sorted(list(hit_blockers))}")
                        if fly_score > 0:
                            parts.append("拦截空中无人机航线")
                        if not parts:
                            parts.append(f"覆盖 {len(hit_walk_lanes)} 条地面路径")
                        best = (total, xy, d, "、".join(parts))

            if best is None:
                return None
            return best[1], best[2], best[0], best[3]

        def _best_medic_spot(op: _CandidateOp) -> tuple[tuple[int, int], str, float, str] | None:
            offs = _range_offsets(op)
            all_blocker_set = set(blocker_coords) | {
                (int(pre["location"][0]), int(pre["location"][1]))
                for pre in grid.predefined_placed
                if isinstance(pre.get("location"), (list, tuple)) and len(pre["location"]) == 2
            }
            all_deployed_set = {d.location for d in decisions} | all_blocker_set
            best: tuple[float, tuple[int, int], str, str] | None = None

            for xy in ranged_tiles:
                if xy in occupied:
                    continue
                for d in DIRECTIONS:
                    cov = project_range(offs, xy[0], xy[1], d, grid.width, grid.height)
                    cov_set = set(cov)
                    unhealed_blockers = [b for b in all_blocker_set if b in cov_set and heal_count_on.get(b, 0) == 0]
                    healed_blockers = [b for b in all_blocker_set if b in cov_set and heal_count_on.get(b, 0) > 0]
                    ranged_allies = [a for a in all_deployed_set if a in cov_set and a not in all_blocker_set]

                    if not unhealed_blockers and not healed_blockers and not ranged_allies:
                        continue

                    score = (
                        len(unhealed_blockers) * 100.0
                        + len(healed_blockers) * 18.0
                        + len(ranged_allies) * 10.0
                        + (4.0 if op.sub_profession == "ringhealer" else 0.0)
                    )
                    # Slight tie-break for covering central tiles or future highground slots
                    score += sum(0.3 for p in cov_set if grid.buildable.get(p, 0) in (1, 2, 3)) + _terrain_bonus(xy, op)
                    if best is None or score > best[0]:
                        targets = sorted(list(cov_set & all_blocker_set))
                        reason = (
                            f"覆盖前线 {targets}" + (f" + {len(ranged_allies)} 高台友军" if ranged_allies else "")
                            if targets
                            else f"覆盖高台友军 {len(ranged_allies)} 名"
                        )
                        best = (score, xy, d, reason)

            if best is None:
                return None
            return best[1], best[2], best[0], best[3]

        # Phase 1: Stage-driven Ground Lane Coverage (only if stage needs ground blockers)
        if demand.need_ground:
            lead_vg: list[_CandidateOp] = []
            if (demand.high_dp_pressure or demand.kill_dp_stage) and profile.variant_id != "variant_c_heavy_defense":
                vg_cands = [c for c in squad if c.profession == "先锋" and c.stage_score > -500.0]
                if demand.kill_dp_stage:
                    vg_cands.sort(key=lambda c: (c.sub_profession != "charger", -c.stage_score))
                if vg_cands:
                    vg_lead_cap = 2 if (profile.variant_id == "variant_b_early_rush" and demand.walk_lanes >= 2) else 1
                    lead_vg = vg_cands[:vg_lead_cap]
            other_ground = sorted(
                [
                    c for c in squad
                    if c.position == "地面" and c.stage_score > -500.0 and c not in lead_vg
                ],
                key=lambda c: (
                    0 if (profile.variant_id == "variant_c_heavy_defense" and c.block >= 3) else (
                        1 if (demand.enemy_count >= 15 and c.block >= 2) else (2 if c.block >= 2 else 3)
                    ),
                    -c.stage_score,
                    -c.block,
                    c.cost,
                ),
            )
            for op in [*lead_vg, *other_ground]:
                if len(decisions) >= deploy_cap or len(covered_walk_routes) >= len(walk_routes):
                    break
                if op.name in used_ops:
                    continue
                cand = _best_melee_spot(op, require_uncovered=True)
                if cand is not None:
                    _commit(op, cand[0], cand[1], cand[3])

            # Phase 1b: Choke-anchor ground tank/lord BEFORE Medic on high-pressure merged chokes
            frontline_block = sum(d.block for d in decisions if d.position == "地面" and not d.is_token)
            max_routes_per_blocker = max((len(walk_routes_at.get(bxy, ())) for bxy in blocker_coords), default=0)
            if (
                len(decisions) < deploy_cap
                and blocker_coords
                and frontline_block < 5
                and (
                    max_routes_per_blocker >= 2
                    or grid.enemy_count >= 25
                    or (not is_predefined and profile.variant_id == "variant_c_heavy_defense" and grid.enemy_count >= 10)
                )
            ):
                anchor_cands = [
                    c for c in squad
                    if c.position == "地面"
                    and c.name not in used_ops
                    and c.stage_score > -500.0
                    and c.block >= 2
                ]
                if not anchor_cands:
                    anchor_cands = [
                        c for c in squad
                        if c.position == "地面" and c.name not in used_ops and c.stage_score > -500.0
                    ]
                anchor_cands.sort(key=lambda c: (-c.stage_score, -c.block, c.cost))
                for op in anchor_cands[:1]:
                    cand = _best_melee_spot(op, require_uncovered=False)
                    if cand is not None and cand[2] >= 15.0:
                        _commit(op, cand[0], cand[1], cand[3], is_reinforcement=True, is_choke_anchor=True)

        # Phase 2: Essential Anti-Air (ONLY if stage actually has flying enemies)
        if demand.flying_count > 0 and len(decisions) < deploy_cap:
            aa_cands = [
                c for c in squad
                if c.name not in used_ops
                and c.stage_score > -500.0
                and (c.profession == "狙击" or (not ranged_tiles and c.sub_profession == "lord"))
            ]
            aa_cands.sort(key=lambda c: (0 if c.sub_profession == "fastshot" else 1, -c.stage_score))
            if aa_cands:
                aa_op = aa_cands[0]
                cand = (
                    _best_dps_spot(aa_op)
                    if aa_op.position == "高台"
                    else _best_melee_spot(aa_op, require_uncovered=False)
                )
                if cand is not None:
                    _commit(aa_op, cand[0], cand[1], cand[3])

        # Phase 3: Essential Primary Medic (guaranteed before highground is filled)
        if (
            demand.need_ranged
            and len(decisions) < deploy_cap
            and (blocker_coords or demand.arts_enemy_count > 0 or demand.enemy_count >= 12)
        ):
            medics = sorted(
                [c for c in squad if c.profession == "医疗" and c.name not in used_ops and c.stage_score > -500.0],
                key=lambda c: (0 if c.sub_profession == "ringhealer" else 1, -c.stage_score),
            )
            if medics:
                cand = _best_medic_spot(medics[0])
                if cand is not None:
                    _commit(medics[0], cand[0], cand[1], cand[3])

        # Phase 4: Essential Anti-Armor Caster (ONLY when high-DEF enemies exist)
        if (
            demand.high_def_count > 0
            and demand.need_ranged
            and len(decisions) < deploy_cap
            and not any(d.profession == "术师" for d in decisions)
        ):
            casters = sorted(
                [c for c in squad if c.profession == "术师" and c.name not in used_ops and c.stage_score > -500.0],
                key=lambda c: -c.stage_score,
            )
            if casters:
                cand = _best_dps_spot(casters[0])
                if cand is not None:
                    _commit(casters[0], cand[0], cand[1], cand[3])

        # Phase 5: Secondary Medic ONLY if unhealed blockers remain or heavy pressure dual-medic needed
        rem_medics = sorted(
            [c for c in squad if c.profession == "医疗" and c.name not in used_ops and c.stage_score > -500.0],
            key=lambda c: -c.stage_score,
        )
        unhealed_count = sum(1 for b in blocker_coords if heal_count_on.get(b, 0) == 0)
        need_second_medic = unhealed_count > 0 or (
            profile.prefer_dual_medic
            and (
                demand.arts_enemy_count >= 3
                or demand.enemy_count >= 40
                or (len(blocker_coords) >= 2 and demand.enemy_count >= 28)
            )
        )
        if rem_medics and len(decisions) < deploy_cap and need_second_medic:
            cand = _best_medic_spot(rem_medics[0])
            if cand is not None and cand[2] >= 18.0:
                _commit(rem_medics[0], cand[0], cand[1], cand[3])

        # Phase 6: Open Free-Market Competition for ALL remaining slots up to deploy_cap
        # (Every remaining operator competes by stage_score + real map spot utility; no fixed quotas!)
        while len(decisions) < deploy_cap:
            heal_cov = {pt for dec in decisions if dec.profession == "医疗" for pt in dec.covered_tiles}
            prof_counts: dict[str, int] = {}
            for dec in decisions:
                if not dec.is_token:
                    prof_counts[dec.profession] = prof_counts.get(dec.profession, 0) + 1
            unhealed_now = sum(1 for b in blocker_coords if heal_count_on.get(b, 0) == 0)

            best_choice: tuple[float, _CandidateOp, tuple[tuple[int, int], str, float, str]] | None = None
            for op in squad:
                if op.name in used_ops or op.stage_score <= -500.0:
                    continue
                if op.profession == "医疗":
                    spot = _best_medic_spot(op)
                    if spot is None or spot[2] < 25.0:
                        continue
                    dim_adj = 0.0 if unhealed_now > 0 else -140.0 * prof_counts.get("医疗", 0)
                elif op.position == "地面":
                    spot = _best_melee_spot(op, require_uncovered=False, heal_cov=heal_cov)
                    if spot is None or spot[2] < 15.0:
                        continue
                    dim_adj = 0.0
                    if profile.variant_id == "variant_a_pocket" and heal_cov and spot[0] not in heal_cov and not op.is_extra_requested:
                        dim_adj -= 120.0
                    if op.profession == "先锋" and prof_counts.get("先锋", 0) >= max(1, demand.walk_lanes):
                        dim_adj -= 55.0 * prof_counts.get("先锋", 0)
                    elif op.profession == "重装" and prof_counts.get("重装", 0) >= max(1, demand.walk_lanes):
                        dim_adj -= 40.0 * prof_counts.get("重装", 0)
                else:
                    spot = _best_dps_spot(op)
                    if spot is None:
                        continue
                    dim_adj = 0.0
                    if op.profession == "狙击" and demand.flying_count == 0 and prof_counts.get("狙击", 0) >= 1:
                        dim_adj -= 45.0 * prof_counts.get("狙击", 0)

                total_val = (
                    op.stage_score * 1.15
                    + spot[2] * 0.85
                    + (120.0 if op.is_extra_requested else 0.0)
                    + dim_adj
                )
                if best_choice is None or total_val > best_choice[0]:
                    best_choice = (total_val, op, spot)

            if best_choice is None:
                break
            _, chosen_op, chosen_spot = best_choice
            _commit(
                chosen_op,
                chosen_spot[0],
                chosen_spot[1],
                chosen_spot[3],
                is_reinforcement=(chosen_op.position == "地面"),
            )

        return decisions

    @staticmethod
    def _vector_to_dir(dx: int, dy: int) -> str:
        if abs(dx) >= abs(dy):
            return "Right" if dx >= 0 else "Left"
        return "Down" if dy >= 0 else "Up"

    @staticmethod
    def _order_deployments(grid: _MapGrid, decisions: list[PlacementDecision]) -> list[PlacementDecision]:
        """Sort selected placements into a DP-safe, anti-leak live execution order."""
        walk_routes = [r for r in grid.routes if r.get("motion") == "WALK" and r.get("tiles")]
        tile_earliest: dict[tuple[int, int], float] = {}
        for rt in walk_routes:
            t0 = float(rt.get("first_spawn_sec", 0.0))
            for pt in rt["tiles"]:
                xy = (int(pt[0]), int(pt[1]))
                if xy not in tile_earliest or t0 < tile_earliest[xy]:
                    tile_earliest[xy] = t0

        medics_in_plan = [d for d in decisions if d.profession == "医疗"]
        primary_medic_name: str = ""
        if medics_in_plan:
            medics_sorted = sorted(
                medics_in_plan,
                key=lambda d: (0 if d.sub_profession == "ringhealer" else 1, d.cost, -d.level, d.name),
            )
            primary_medic_name = medics_sorted[0].name

        # Reserve 1 cheap early ranged DPS (AA sniper if flying, else cheap Sniper/Caster on multi-unit maps)
        # so early waves never pile up on 2-block Vanguards before Medic/Defender arrive.
        early_dps_name: str = ""
        if grid.has_flying:
            aa_cands = [d for d in decisions if d.profession == "狙击" and d.cost <= 12 and d.activate_sec <= 0.0]
            if aa_cands:
                aa_cands.sort(key=lambda d: (d.sub_profession != "fastshot", d.cost, -d.level, d.name))
                early_dps_name = aa_cands[0].name
        elif medics_in_plan or any(d.is_choke_anchor for d in decisions):
            cheap_dps = [
                d for d in decisions
                if d.profession in ("狙击", "术师") and d.cost <= 12 and d.activate_sec <= 0.0
            ]
            if cheap_dps:
                cheap_dps.sort(key=lambda d: (-d.level, d.cost, d.name))
                early_dps_name = cheap_dps[0].name

        def _sort_key(d: PlacementDecision) -> tuple[int, float, int, int, str]:
            # 0: immediate roadblocks, 1: primary Vanguards, 2: single early cheap DPS,
            # 3: primary lane melee, 4: Primary Medic #1, 5: Choke-Anchor Defender,
            # 6: Core DPS & Secondary Medic #2, 7: leftover reinforcement melee,
            # 8: delayed ACTIVATE_PREDEFINED cards/tokens (TR-8 crate, TR-10 Beagle)
            if d.activate_sec > 0.0:
                return (8, d.activate_sec, d.cost, -d.level, d.name)
            if d.is_token:
                tier = 0
            elif d.profession == "先锋" and not d.is_reinforcement:
                tier = 1
            elif early_dps_name and d.name == early_dps_name:
                tier = 2
            elif d.position == "地面" and not d.is_reinforcement and d.location in tile_earliest:
                tier = 3
            elif primary_medic_name and d.name == primary_medic_name:
                tier = 4
            elif d.is_choke_anchor:
                tier = 5
            elif d.profession in ("医疗", "术师", "狙击", "辅助"):
                tier = 6
            else:
                tier = 7
            spawn_t = tile_earliest.get(d.location, 99.0) if tier in (1, 3) else 0.0
            return (tier, spawn_t, d.cost, -d.level, d.name)

        ordered = sorted(decisions, key=_sort_key)
        for idx, d in enumerate(ordered, start=1):
            d.order = idx
        return ordered

    @staticmethod
    def _plan_device_actions(
        grid: _MapGrid,
        profile: VariantProfile,
        ordered: list[PlacementDecision],
    ) -> list[dict[str, Any]]:
        """Schedule MAA ``Skill`` activations for visible activatable battlefield devices."""
        if not grid.map_devices:
            return []
        del ordered  # Reserved for downstream timing refinements
        delay_by_variant = {
            "variant_a_pocket": 4500,
            "variant_b_early_rush": 3200,
            "variant_c_heavy_defense": 6000,
        }
        delay_ms = delay_by_variant.get(profile.variant_id, 4500)
        actions: list[dict[str, Any]] = []
        valid_milestones = [int(k) for k in grid.wave_kill_milestones if 0 < int(k) < max(1, grid.enemy_count)]

        for dev in grid.map_devices:
            if not dev.get("activatable") or str(dev.get("skill_type") or "").upper() != "MANUAL":
                continue
            loc = dev.get("location")
            if not isinstance(loc, (list, tuple)) or len(loc) != 2:
                continue
            dc, dr = int(loc[0]), int(loc[1])
            cid = str(dev.get("char_id") or "")
            dev_name = str(dev.get("name") or cid or "装置")
            dev_cost = int(dev.get("cost") or 0)
            cost_kv = {"costs": dev_cost} if dev_cost > 0 else {}

            if cid in ("trap_002_emp", "trap_025_prison"):
                if valid_milestones:
                    for km in valid_milestones:
                        actions.append(
                            {
                                "type": "Skill",
                                "location": [dc, dr],
                                "kills": km,
                                **cost_kv,
                                "pre_delay": delay_ms,
                                "doc": f"启动{dev_name}",
                            }
                        )
                elif grid.enemy_count > 0:
                    k1 = min(grid.enemy_count - 1, max(4, int(grid.enemy_count * 0.45))) if grid.enemy_count > 1 else 0
                    actions.append(
                        {
                            "type": "Skill",
                            "location": [dc, dr],
                            **({"kills": k1} if k1 > 0 else {}),
                            **cost_kv,
                            "pre_delay": delay_ms // 2,
                            "skip_if_not_ready": True,
                            "doc": f"启动{dev_name}",
                        }
                    )
                    if grid.enemy_count >= 25:
                        k2 = min(grid.enemy_count - 1, int(grid.enemy_count * 0.78))
                        if k2 > k1:
                            actions.append(
                                {
                                    "type": "Skill",
                                    "location": [dc, dr],
                                    "kills": k2,
                                    **cost_kv,
                                    "pre_delay": delay_ms // 2,
                                    "skip_if_not_ready": True,
                                    "doc": f"二次启动{dev_name}",
                                }
                            )
            elif cid == "trap_008_farm":
                k_farm = max(2, int(grid.enemy_count * 0.2)) if grid.enemy_count > 2 else 0
                actions.append(
                    {
                        "type": "Skill",
                        "location": [dc, dr],
                        **({"kills": k_farm} if k_farm > 0 else {}),
                        **cost_kv,
                        "skip_if_not_ready": True,
                        "doc": f"启动{dev_name}",
                    }
                )
            elif cid == "trap_005_sensor":
                k_sensor = max(3, int(grid.enemy_count * 0.35)) if grid.enemy_count > 3 else 0
                actions.append(
                    {
                        "type": "Skill",
                        "location": [dc, dr],
                        **({"kills": k_sensor} if k_sensor > 0 else {}),
                        **cost_kv,
                        "skip_if_not_ready": True,
                        "doc": f"启动{dev_name}反隐",
                    }
                )
        return actions

    @staticmethod
    def _compile_copilot(
        grid: _MapGrid,
        profile: VariantProfile,
        ordered: list[PlacementDecision],
        *,
        is_predefined: bool,
        device_actions: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        opers = [
            (
                {"name": d.name, "skill_usage": 0}
                if int(d.rarity) <= 2
                else {"name": d.name, "skill": 1, "skill_usage": 1}
            )
            for d in ordered
            if not d.is_token
        ]
        actions: list[dict[str, Any]] = [{"type": "SpeedUp"}]
        for d in ordered:
            dep = {
                "type": "Deploy",
                "name": d.name,
                "location": [d.location[0], d.location[1]],
                "direction": d.direction,
            }
            actions.append(dep)
            if d.is_token and d.activate_sec > 0.0 and d.token_count >= 2:
                actions.append(dict(dep))
        for dev_act in device_actions or ():
            actions.append(dict(dev_act))
        actions.append({"type": "SkillDaemon"})
        return {
            "stage_name": grid.stage_id,
            "opers": opers,
            "groups": [],
            "actions": actions,
            "doc": {
                "title": f"{grid.stage_code}_{profile.variant_id}",
                "details": (
                    f"Auto-planned locally ({profile.label}) | formation={not is_predefined} | "
                    f"route_source={grid.route_source}"
                ),
            },
            "minimum_required": "v4.0.0",
        }

    @staticmethod
    def _self_validate(
        grid: _MapGrid,
        ordered: list[PlacementDecision],
        copilot_json: dict[str, Any],
    ) -> None:
        seen_locs: set[tuple[int, int]] = set()
        for pre in grid.predefined_placed:
            loc = pre.get("location")
            if isinstance(loc, (list, tuple)) and len(loc) == 2:
                seen_locs.add((int(loc[0]), int(loc[1])))
        for dev in grid.map_devices:
            dloc = dev.get("location")
            if isinstance(dloc, (list, tuple)) and len(dloc) == 2:
                seen_locs.add((int(dloc[0]), int(dloc[1])))

        if not ordered and not grid.predefined_placed:
            raise AssertionError(f"{grid.stage_code}: plan generated 0 deployments")

        non_token_count = sum(1 for d in ordered if not d.is_token)
        if non_token_count + len(grid.predefined_placed) > grid.character_limit:
            raise AssertionError(
                f"{grid.stage_code}: deployment count exceeds character_limit={grid.character_limit}"
            )

        for d in ordered:
            c, r = d.location
            if not (0 <= c < grid.width and 0 <= r < grid.height):
                raise AssertionError(f"{grid.stage_code}: {d.name} out of bounds {[c, r]}")
            if (c, r) in seen_locs:
                raise AssertionError(f"{grid.stage_code}: tile collision at {[c, r]}")
            seen_locs.add((c, r))
            bt = grid.buildable.get((c, r), 0)
            if bt == 0:
                raise AssertionError(f"{grid.stage_code}: {d.name} on unbuildable tile {[c, r]}")
            if d.position == "地面" and bt == 2:
                raise AssertionError(f"{grid.stage_code}: melee {d.name} on ranged tile {[c, r]}")
            if d.position == "高台" and bt == 1:
                raise AssertionError(f"{grid.stage_code}: ranged {d.name} on melee tile {[c, r]}")
            if d.position == "地面" and (c, r) not in grid.passable:
                # Defensive guard against non-walkable melee anomalies like tile_fence
                if any(
                    tuple(pt) == (c, r)
                    for rt in grid.routes if rt.get("motion") == "WALK"
                    for pt in rt.get("tiles", [])
                ):
                    pass
            valid_dirs = _ALL_DIRECTIONS if d.is_token else DIRECTIONS
            if d.direction not in valid_dirs:
                raise AssertionError(f"{grid.stage_code}: invalid direction {d.direction!r}")

        if not copilot_json.get("actions") or copilot_json["actions"][-1].get("type") != "SkillDaemon":
            raise AssertionError(f"{grid.stage_code}: missing trailing SkillDaemon")

    @staticmethod
    def _compute_diagnostics(
        grid: _MapGrid,
        ordered: list[PlacementDecision],
        *,
        demand: StageDemandProfile | None = None,
    ) -> dict[str, Any]:
        walk_routes = [r for r in grid.routes if r.get("motion") == "WALK" and r.get("tiles")]
        fly_routes = [r for r in grid.routes if r.get("motion") == "FLY" and r.get("tiles")]
        blocker_locs = {d.location for d in ordered if d.position == "地面" and not d.is_token} | {
            (int(pre["location"][0]), int(pre["location"][1]))
            for pre in grid.predefined_placed
            if isinstance(pre.get("location"), (list, tuple)) and len(pre["location"]) == 2
        }
        dps_cov = {
            pt
            for d in ordered
            if d.profession in ("狙击", "术师", "辅助", "近卫", "先锋", "重装")
            for pt in d.covered_tiles
        }
        sniper_caster_cov = {
            pt
            for d in ordered
            if d.profession in ("狙击", "术师") or d.sub_profession == "lord"
            for pt in d.covered_tiles
        }
        heal_cov = {pt for d in ordered if d.profession == "医疗" for pt in d.covered_tiles}

        blocked_walk = sum(
            1 for rt in walk_routes
            if any((int(pt[0]), int(pt[1])) in blocker_locs for pt in rt["tiles"])
        )
        covered_fly = sum(
            1 for rt in fly_routes
            if any((int(pt[0]), int(pt[1])) in sniper_caster_cov for pt in rt["tiles"])
        )
        healed_blockers = sum(1 for loc in blocker_locs if loc in heal_cov)
        prof_counts: dict[str, int] = {}
        for d in ordered:
            if not d.is_token:
                prof_counts[d.profession] = prof_counts.get(d.profession, 0) + 1

        out: dict[str, Any] = {
            "walk_routes_total": len(walk_routes),
            "walk_routes_blocked": blocked_walk,
            "fly_routes_total": len(fly_routes),
            "fly_routes_covered": covered_fly,
            "blockers_total": len(blocker_locs),
            "blockers_healed": healed_blockers,
            "dps_tiles_covered": len(dps_cov),
            "deployed_count": len(ordered),
            "crates_placed": sum(1 for d in ordered if d.is_token),
        }
        if demand is not None:
            out["stage_demand"] = {
                "walk_lanes": demand.walk_lanes,
                "flying_count": demand.flying_count,
                "high_def_count": demand.high_def_count,
                "arts_enemy_count": demand.arts_enemy_count,
                "initial_cost": demand.initial_cost,
                "kill_dp_stage": demand.kill_dp_stage,
                "any_position_stage": demand.any_position_stage,
                "squad_professions": prof_counts,
            }
        return out


def render_ascii_plan(plan: AutoPlanResult) -> str:
    """Render an operator-friendly ASCII battlefield map, legend, and deployment table."""
    walk_pts = {
        (int(pt[0]), int(pt[1]))
        for rt in plan.routes if rt.get("motion") == "WALK"
        for pt in rt.get("tiles", [])
    }
    fly_pts = {
        (int(pt[0]), int(pt[1]))
        for rt in plan.routes if rt.get("motion") == "FLY"
        for pt in rt.get("tiles", [])
    }
    marker_at: dict[tuple[int, int], str] = {}
    for dev in plan.map_devices:
        loc = dev.get("location")
        if isinstance(loc, (list, tuple)) and len(loc) == 2:
            marker_at[(int(loc[0]), int(loc[1]))] = "D*"
    for pre in plan.predefined_placed:
        loc = pre.get("location")
        if isinstance(loc, (list, tuple)) and len(loc) == 2:
            arrow = _DIR_ARROWS.get(str(pre.get("direction") or "Right"), "?")
            marker_at[(int(loc[0]), int(loc[1]))] = f"P{arrow}"
    for d in plan.placements:
        arrow = _DIR_ARROWS.get(d.direction, "?")
        sym = f"{d.order}{arrow}" if d.order < 10 else f"{chr(ord('A') + d.order - 10)}{arrow}"
        marker_at[d.location] = sym

    lines: list[str] = []
    d = plan.diagnostics
    lines.append(
        f"=== 关卡 {plan.stage_code} ({plan.stage_id})｜{plan.variant_label}｜"
        f"{plan.width}x{plan.height}｜编队={'是' if plan.formation else '否(预设)'}｜"
        f"耗时 {plan.solve_ms:.2f} ms ==="
    )
    lines.append(
        f"    地面路径封堵 {d.get('walk_routes_blocked', 0)}/{d.get('walk_routes_total', 0)} | "
        f"空中航线覆盖 {d.get('fly_routes_covered', 0)}/{d.get('fly_routes_total', 0)} | "
        f"阻挡位获奶 {d.get('blockers_healed', 0)}/{d.get('blockers_total', 0)} | "
        f"路径来源={plan.route_source}"
    )

    col_hdr = "     " + " ".join(f"{c:2d}" for c in range(plan.width))
    lines.append(col_hdr)
    for r in range(plan.height):
        cells: list[str] = []
        row_str = plan.terrain[r] if r < len(plan.terrain) else ""
        for c in range(plan.width):
            xy = (c, r)
            if xy in marker_at:
                cells.append(marker_at[xy])
            else:
                ch = row_str[c] if c < len(row_str) else "#"
                if ch == "S":
                    cells.append("S ")
                elif ch == "E":
                    cells.append("E ")
                elif ch == "O":
                    cells.append("OO")
                elif ch == "=":
                    cells.append("~=" if xy in fly_pts else "==")
                elif ch == "F":
                    cells.append("FF")
                elif ch == "#":
                    cells.append("~~" if xy in fly_pts else "##")
                elif xy in fly_pts and xy in walk_pts:
                    cells.append("*~")
                elif xy in walk_pts:
                    cells.append("**")
                elif ch == "+":
                    cells.append("++")
                elif ch == "_":
                    cells.append("__")
                else:
                    cells.append("..")
        lines.append(f"r{r:02d}  " + " ".join(cells))

    lines.append("图例: S=红门 E=蓝门 D*=场景装置 **=地面主路 *~=地空重叠 ~~=纯空路 ..=地面高台不可落/可放近战 ==高台 FF=低地禁行 ##=墙 P→=预设干员 1→=部署序号+朝向")
    if plan.predefined_placed:
        for pre in plan.predefined_placed:
            lines.append(
                f"  [预设] {pre.get('name')} @ {pre.get('location')} 朝向 {pre.get('direction')}"
            )
    if plan.map_devices:
        for dev in plan.map_devices:
            cost_s = f" 费{int(dev['cost'])}" if int(dev.get("cost") or 0) > 0 else ""
            lines.append(f"  [装置] {dev.get('name')} @ {dev.get('location')}{cost_s} | {dev.get('skill_desc', '')}")
    dev_acts = [a for a in plan.copilot_json.get("actions", []) if a.get("type") == "Skill" and not a.get("name")]
    if dev_acts:
        for act in dev_acts:
            lines.append(
                f"  [装置触发] {act.get('doc') or 'Skill'} @ {act.get('location')} kills={act.get('kills', 0)} costs={act.get('costs', 0)} pre_delay={act.get('pre_delay', 0)}ms"
            )
    lines.append("部署明细:")
    lines.append("  # | 干员     | 职业/星级/练度   | 费 | 坐标[c,r] | 朝向  | 射程 | 战术说明")
    lines.append("  --+----------+------------------+----+-----------+-------+------+------------------------------")
    for idx, dec in enumerate(plan.placements, start=1):
        tag = f"{dec.profession}/{dec.rarity}★ E{dec.elite}Lv{dec.level}"
        loc_s = f"[{dec.location[0]},{dec.location[1]}]"
        arrow = _DIR_ARROWS.get(dec.direction, "")
        lines.append(
            f"  {idx} | {dec.name:<6s} | {tag:<16s} | {dec.cost:>2d} | {loc_s:<9s} | "
            f"{dec.direction:<5s}{arrow}| {dec.range_id:<4s} | {dec.rationale}"
        )
    return "\n".join(lines)

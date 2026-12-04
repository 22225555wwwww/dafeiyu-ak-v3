"""Compact local Arknights GameData and dual-camera Arknights-Tile-Pos geometry."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from copy import deepcopy
import heapq
import json
import math
from pathlib import Path
import re
from typing import Any
import unicodedata

from .contracts import SCREEN_HEIGHT, SCREEN_WIDTH, StageMapGeometry, TileProjection

_RICH_TEXT_RE = re.compile(r"<[^>]*>|</|<[@$/][^>]*$")
_PROFESSION_TO_MAA_ROLE: dict[str, str] = {
    "先锋": "Pioneer",
    "近卫": "Warrior",
    "重装": "Tank",
    "狙击": "Sniper",
    "术师": "Caster",
    "医疗": "Medic",
    "辅助": "Support",
    "特种": "Special",
}
_POSITION_TILE_HINTS: dict[str, str] = {
    "地面": "地面melee",
    "高台": "高台ranged",
}
_EPISODE_STAGE_ID_RE = re.compile(r"(?:main|sub|hard|st)_(\d+)-", re.IGNORECASE)
_EPISODE_CODE_RE = re.compile(r"^(?:JT|END|R|M|H|S)?(\d+)-\d+$", re.IGNORECASE)
_UNKNOWN_MAIN_CODE_RE = re.compile(r"^([SH])?(\d+)-\d+$", re.IGNORECASE)
_LOWER_SUPPLY_STAGE_RE = re.compile(r"^(?:LS|CE|AP|CA|SK)-[1-4]$", re.IGNORECASE)


def _key(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text or "")).strip().casefold()


def _compact_stage_key(text: str) -> str:
    norm = _key(text)
    return re.sub(r"^([a-z]+)[_\s-]*0*(\d+)$", lambda m: f"{m.group(1)}-{int(m.group(2))}", norm)


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8-sig") as source:
        return json.load(source)


def strip_rich_text(text: str) -> str:
    """Strip Unity/Arknights rich-text tags (e.g. ``<@ba.vup>``, ``</>``) cleanly."""
    cleaned = str(text or "").replace(r"\n", " ").replace("\n", " ")
    cleaned = _RICH_TEXT_RE.sub("", cleaned)
    return " ".join(cleaned.split())


def _short(text: str, limit: int) -> str:
    cleaned = strip_rich_text(text)
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1] + "…"


def _validate_camera_vec(vec: Any, label: str) -> tuple[float, float, float]:
    if not isinstance(vec, Sequence) or isinstance(vec, (str, bytes)) or len(vec) < 3:
        raise ValueError(f"Invalid {label} camera vector: expected 3 numeric coordinates")
    coords = tuple(float(vec[i]) for i in range(3))
    if not all(math.isfinite(v) for v in coords):
        raise ValueError(f"Invalid {label} camera vector: non-finite value {coords!r}")
    return coords  # type: ignore[return-value]


def project_world_point(
    world_xyz: Sequence[float],
    camera_xyz: Sequence[float],
    *,
    side: bool = False,
    screen_w: int = SCREEN_WIDTH,
    screen_h: int = SCREEN_HEIGHT,
) -> tuple[int, int]:
    """Project a 3D world point to 2D screen pixels using MaaCore ``TileCalc2.hpp``."""
    cam_x, cam_y, cam_z = _validate_camera_vec(camera_xyz, "camera_xyz")
    if screen_w <= 0 or screen_h <= 0:
        raise ValueError(f"Invalid screen dimensions: {screen_w}x{screen_h}")

    wx, wy, wz = float(world_xyz[0]), float(world_xyz[1]), float(world_xyz[2])

    # Non-16:9 camera adjustment from TileCalc2::camera_pos.
    ratio = float(screen_h) / float(screen_w)
    from_ratio = 9.0 / 16.0
    to_ratio = 3.0 / 4.0
    t_adj = (from_ratio - ratio) / (from_ratio - to_ratio)
    cam_x += -1.4 * t_adj
    cam_y += -2.8 * t_adj

    # Translate world -> camera origin.
    tx = wx - cam_x
    ty = wy - cam_y
    tz = wz - cam_z

    # TileCalc2::camera_euler_angles_yxz: side=False -> (0, 30°, 0), side=True -> (10°, 30°, 0).
    yaw = math.radians(10.0 if side else 0.0)
    pitch = math.radians(30.0)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    cos_x, sin_x = math.cos(pitch), math.sin(pitch)

    # matrixY * translate
    yx = cos_y * tx + sin_y * tz
    yy = ty
    yz = -sin_y * tx + cos_y * tz

    # matrixX * matrixY * translate
    cx = yx
    cy = cos_x * yy - sin_x * yz
    cz = -sin_x * yy - cos_x * yz

    # Perspective divide (clip w = -cz must be positive, i.e. point in front of camera).
    depth = -cz
    if depth <= 0.0:
        raise ValueError(f"World point {world_xyz!r} projects behind camera (depth={depth:.4f})")

    tan_f = math.tan(math.radians(20.0))  # vFOV = 40 deg => half-FOV = 20 deg
    ndc_x = (ratio / tan_f) * cx / depth
    ndc_y = (1.0 / tan_f) * cy / depth

    px = ((ndc_x + 1.0) / 2.0) * screen_w
    py = (1.0 - (ndc_y + 1.0) / 2.0) * screen_h
    rx = int(math.copysign(math.floor(abs(px) + 0.5), px))
    ry = int(math.copysign(math.floor(abs(py) + 0.5), py))
    return rx, ry


def project_tile(
    col: int,
    row: int,
    width: int,
    height: int,
    height_type: int,
    camera_xyz: Sequence[float],
    screen_w: int = SCREEN_WIDTH,
    screen_h: int = SCREEN_HEIGHT,
    *,
    side: bool = False,
) -> tuple[int, int]:
    """Project a logical tile ``(col, row, height_type)`` to 2D screen pixels.

    Uses the exact 4x4 camera projection from Arknights-Tile-Pos / MaaCore ``TileCalc2.hpp``:
    ``side=False`` for ``view[0]`` (0° yaw, 30° pitch) and ``side=True`` for ``view[1]``
    (10° yaw, 30° pitch during operator card selection/deployment).
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid map dimensions: width={width}, height={height}")
    world_xyz = (
        col - (width - 1) / 2.0,
        (height - 1) / 2.0 - row,
        -0.4 * height_type,
    )
    return project_world_point(
        world_xyz,
        camera_xyz,
        side=side,
        screen_w=screen_w,
        screen_h=screen_h,
    )


SUB_PROFESSION_COMBAT_SPECS: dict[str, dict[str, Any]] = {
    "protector": {"block_by_elite": [3, 3, 3], "base_attack_time": 1.2, "damage_type": "physical", "combat_note": "铁卫主T，精一后稳3挡"},
    "guardian": {"block_by_elite": [2, 3, 3], "base_attack_time": 1.2, "damage_type": "physical", "combat_note": "守护者奶盾：精0仅2挡，精1起阻挡2→3"},
    "pioneer": {"block_by_elite": [2, 2, 2], "base_attack_time": 1.05, "damage_type": "physical", "combat_note": "尖兵2挡先锋，适合开局抢点卡位"},
    "charger": {"block_by_elite": [1, 1, 1], "base_attack_time": 1.0, "damage_type": "physical", "combat_note": "冲锋手1挡杀回，忌单守双线"},
    "bearer": {"block_by_elite": [1, 1, 1], "base_attack_time": 1.3, "damage_type": "physical", "combat_note": "执旗手开回费技能期间阻挡强制为0且停攻，严禁单守主路"},
    "agent": {"block_by_elite": [1, 1, 1], "base_attack_time": 1.0, "damage_type": "physical", "combat_note": "情报官1挡快活，可远程与反隐"},
    "centurion": {"block_by_elite": [2, 2, 3], "base_attack_time": 1.2, "damage_type": "physical", "combat_note": "强攻手群卫：精0/精1仅2挡，精2起阻挡2→3"},
    "lord": {"block_by_elite": [2, 2, 2], "base_attack_time": 1.3, "damage_type": "physical", "combat_note": "领主2挡远卫，可远程及对空"},
    "fearless": {"block_by_elite": [1, 1, 1], "base_attack_time": 1.5, "damage_type": "physical", "combat_note": "无畏者1挡高攻剑圣，适合单切精英"},
    "librator": {"block_by_elite": [0, 0, 0], "base_attack_time": 1.2, "damage_type": "physical", "combat_note": "解放者常态0阻挡不攻击，开技能恢复3挡并爆发"},
    "fighter": {"block_by_elite": [1, 1, 1], "base_attack_time": 0.78, "damage_type": "physical", "combat_note": "斗士高攻速1挡，低费单守"},
    "fastshot": {"block_by_elite": [0, 0, 0], "base_attack_time": 1.0, "damage_type": "physical", "combat_note": "快狙优先对空，遇重甲易跌入5%保底抛光"},
    "bombarder": {"block_by_elite": [0, 0, 0], "base_attack_time": 2.8, "damage_type": "physical", "combat_note": "投掷手高DPH物理群伤（不对空或需看具体技能）"},
    "corecaster": {"block_by_elite": [0, 0, 0], "base_attack_time": 1.6, "damage_type": "arts", "combat_note": "中坚术师法术乘法伤害，专治高护甲重装兵"},
    "splashcaster": {"block_by_elite": [0, 0, 0], "base_attack_time": 2.9, "damage_type": "arts", "combat_note": "扩散术师高费群体法伤"},
    "funnel": {"block_by_elite": [0, 0, 0], "base_attack_time": 1.3, "damage_type": "arts", "combat_note": "驭械术师浮游单元持续法伤"},
    "physician": {"block_by_elite": [0, 0, 0], "base_attack_time": 2.85, "damage_type": "heal", "combat_note": "单体治疗医疗"},
    "ringhealer": {"block_by_elite": [0, 0, 0], "base_attack_time": 2.85, "damage_type": "heal", "combat_note": "群奶同时治疗3名友方"},
    "wandermedic": {"block_by_elite": [0, 0, 0], "base_attack_time": 2.85, "damage_type": "heal", "combat_note": "行医兼顾治疗与元素损伤恢复"},
    "executor": {"block_by_elite": [1, 1, 1], "base_attack_time": 0.93, "damage_type": "physical", "combat_note": "处决者快活1挡，适合吃远程点名与切核"},
    "pusher": {"block_by_elite": [2, 2, 2], "base_attack_time": 1.2, "damage_type": "physical", "combat_note": "推击手地形杀或打断"},
    "hookmaster": {"block_by_elite": [2, 2, 2], "base_attack_time": 1.8, "damage_type": "physical", "combat_note": "钩锁师高台/地面拉拽地形杀"},
}


def _enrich_operator_record(row: dict[str, Any], canonical: str) -> dict[str, Any]:
    out = deepcopy(row)
    out.setdefault("name", canonical)
    sub = str(out.get("sub_profession") or "").strip().lower()
    spec = SUB_PROFESSION_COMBAT_SPECS.get(sub)
    if spec is not None:
        out.setdefault("block_by_elite", list(spec["block_by_elite"]))
        out.setdefault("base_attack_time", spec["base_attack_time"])
        out.setdefault("damage_type", spec["damage_type"])
        note = str(spec["combat_note"])
        if canonical == "蛇屠箱":
            note += "；二技能壳状防御期间阻挡+1变为4挡"
        out.setdefault("combat_note", note)
    else:
        blk = int(out.get("block") or 0)
        out.setdefault("block_by_elite", [blk, blk, blk])
        prof = str(out.get("profession") or "")
        out.setdefault("damage_type", "arts" if prof == "术师" else ("heal" if prof == "医疗" else "physical"))
    return out


class GameDataIndex:
    """Offline index of Arknights operators, stages, enemies, and Tile-Pos maps."""

    def __init__(self, data_dir: Path, tile_pos_dir: Path | None = None) -> None:
        self.data_dir = Path(data_dir)
        self._operators: dict[str, dict[str, Any]] = _read_json(self.data_dir / "operators_compact.json")
        self._stages: dict[str, dict[str, Any]] = _read_json(self.data_dir / "stages_compact.json")
        self._enemies: dict[str, dict[str, Any]] = _read_json(self.data_dir / "enemies_compact.json")

        self._operator_names: dict[str, str] = {_key(name): name for name in self._operators}
        self._operator_by_id: dict[str, str] = {
            _key(str(op["id"])): name
            for name, op in self._operators.items()
            if isinstance(op, dict) and op.get("id")
        }
        self._enemy_names: dict[str, str] = {_key(name): name for name in self._enemies}
        self._stage_keys: dict[str, str] = {_key(code): code for code in self._stages}
        self._main_stages: list[dict[str, Any]] = []

        ranges_path = self.data_dir / "range_table_compact.json"
        self._ranges: dict[str, list[list[int]]] = (
            _read_json(ranges_path) if ranges_path.is_file() else {}
        )
        routes_path = self.data_dir / "stage_routes_compact.json"
        self._stage_routes: dict[str, dict[str, Any]] = (
            _read_json(routes_path) if routes_path.is_file() else {}
        )
        mech_path = self.data_dir / "mechanics_compact.json"
        raw_mech = _read_json(mech_path) if mech_path.is_file() else {}
        self._mechanics: dict[str, dict[str, Any]] = (
            raw_mech if isinstance(raw_mech, dict) else {"tiles": {}, "devices": {}}
        )
        self._mechanics.setdefault("tiles", {})
        self._mechanics.setdefault("devices", {})
        self._mech_by_name: dict[str, tuple[str, str]] = {}
        for section in ("tiles", "devices"):
            sec_map = self._mechanics.get(section) or {}
            if not isinstance(sec_map, dict):
                continue
            for mkey, mval in sec_map.items():
                self._mech_by_name[_key(mkey)] = (section, str(mkey))
                if isinstance(mval, dict) and mval.get("name"):
                    self._mech_by_name.setdefault(_key(str(mval["name"])), (section, str(mkey)))

        items_path = self.data_dir / "items_compact.json"
        raw_items = _read_json(items_path) if items_path.is_file() else {}
        self._items: dict[str, dict[str, Any]] = raw_items if isinstance(raw_items, dict) else {}
        self._items_by_name: dict[str, str] = {}
        for iid, row in self._items.items():
            if isinstance(row, dict):
                self._items_by_name[_key(iid)] = str(iid)
                if row.get("name"):
                    self._items_by_name.setdefault(_key(str(row["name"])), str(iid))

        rules_path = self.data_dir / "progression_rules_compact.json"
        raw_rules = _read_json(rules_path) if rules_path.is_file() else {}
        self._progression_rules: dict[str, Any] = raw_rules if isinstance(raw_rules, dict) else {}
        manifest_path = self.data_dir / "manifest.json"
        raw_manifest = _read_json(manifest_path) if manifest_path.is_file() else {}
        self._manifest: dict[str, Any] = raw_manifest if isinstance(raw_manifest, dict) else {}

        raw_main: list[tuple[int, str, dict[str, Any]]] = []
        for idx, (code, stage) in enumerate(self._stages.items()):
            for field in ("code", "stage_id", "level_id"):
                if stage.get(field):
                    self._stage_keys.setdefault(_key(stage[field]), code)
            stage_id = _key(stage.get("stage_id", ""))
            level_id = _key(stage.get("level_id", ""))
            stage.setdefault(
                "is_tutorial",
                stage_id.startswith(("tr_", "guide_")) or "level_training" in level_id,
            )
            if stage.get("stage_type") == "MAIN":
                raw_main.append((idx, code, stage))
            else:
                stage.setdefault("main_order", None)

        # Topologically sort MAIN stages by official unlock_stages DAG + chapter index
        # so mandatory S6/S7/S9 sub-gates precede their dependent stages and Ch.15-17 stay ascending.
        if raw_main:
            id_to_main_code: dict[str, str] = {}
            raw_rank: dict[str, int] = {}
            ep_map: dict[str, int] = {}
            for raw_pos, (_, code, stage) in enumerate(raw_main):
                raw_rank[code] = raw_pos
                id_to_main_code[_key(code)] = code
                if stage.get("stage_id"):
                    id_to_main_code[_key(stage["stage_id"])] = code
                ep = self._parse_episode_from_stage_dict(stage)
                if ep is not None:
                    ep_map[code] = ep

            for _ in range(6):
                progressed = False
                for raw_pos, (_, code, stage) in enumerate(raw_main):
                    if code in ep_map:
                        continue
                    for u in stage.get("unlock_stages") or ():
                        uc = id_to_main_code.get(_key(u))
                        if uc and uc in ep_map:
                            ep_map[code] = ep_map[uc]
                            progressed = True
                            break
                    if code not in ep_map:
                        for delta in range(1, 12):
                            for nb_pos in (raw_pos + delta, raw_pos - delta):
                                if 0 <= nb_pos < len(raw_main):
                                    nc = raw_main[nb_pos][1]
                                    if nc in ep_map:
                                        ep_map[code] = ep_map[nc]
                                        progressed = True
                                        break
                            if code in ep_map:
                                break
                if not progressed:
                    break

            dag_adj: dict[str, list[str]] = defaultdict(list)
            indeg: dict[str, int] = {code: 0 for _, code, _ in raw_main}
            for _, code, stage in raw_main:
                for u in stage.get("unlock_stages") or ():
                    uc = id_to_main_code.get(_key(u))
                    if uc and uc != code and uc in indeg:
                        dag_adj[uc].append(code)
                        indeg[code] += 1

            heap: list[tuple[tuple[int, int], str]] = [
                ((ep_map.get(c, 99), raw_rank[c]), c) for c, deg in indeg.items() if deg == 0
            ]
            heapq.heapify(heap)
            ordered_codes: list[str] = []
            while heap:
                _, cur_c = heapq.heappop(heap)
                ordered_codes.append(cur_c)
                for nxt_c in dag_adj[cur_c]:
                    indeg[nxt_c] -= 1
                    if indeg[nxt_c] == 0:
                        heapq.heappush(heap, ((ep_map.get(nxt_c, 99), raw_rank[nxt_c]), nxt_c))

            if len(ordered_codes) < len(raw_main):
                seen_codes = set(ordered_codes)
                remaining = sorted(
                    (c for _, c, _ in raw_main if c not in seen_codes),
                    key=lambda c: (ep_map.get(c, 99), raw_rank[c]),
                )
                ordered_codes.extend(remaining)

            for main_idx, code in enumerate(ordered_codes, start=1):
                stage_obj = self._stages[code]
                stage_obj["main_order"] = main_idx
                self._main_stages.append(stage_obj)

        self._tile_dir: Path | None = Path(tile_pos_dir).resolve() if tile_pos_dir is not None else None
        self._tiles_by_level: dict[str, Path] = {}
        self._tiles_by_stage: dict[str, list[Path]] = defaultdict(list)
        self._tiles_by_code: dict[str, list[Path]] = defaultdict(list)

        if self._tile_dir is not None and (self._tile_dir / "overview.json").is_file():
            overview = _read_json(self._tile_dir / "overview.json")
            if isinstance(overview, dict):
                for entry in overview.values():
                    if not isinstance(entry, dict):
                        continue
                    safe_path = self._safe_tile_path(str(entry.get("filename", "")))
                    if safe_path is None:
                        continue
                    if entry.get("levelId"):
                        self._tiles_by_level[_key(entry["levelId"])] = safe_path
                    if entry.get("stageId"):
                        self._tiles_by_stage[_key(entry["stageId"])].append(safe_path)
                    if entry.get("code"):
                        self._tiles_by_code[_key(entry["code"])].append(safe_path)

    def _safe_tile_path(self, filename: str) -> Path | None:
        """Resolve ``filename`` strictly inside ``self._tile_dir`` (anti-traversal)."""
        if self._tile_dir is None or not filename:
            return None
        if "/" in filename or "\\" in filename or Path(filename).name != filename:
            return None
        candidate = (self._tile_dir / filename).resolve()
        if not candidate.is_relative_to(self._tile_dir):
            return None
        return candidate

    def lookup_operator(self, name: str) -> dict[str, Any] | None:
        canonical = self._operator_names.get(_key(name))
        if canonical is None:
            return None
        return _enrich_operator_record(self._operators[canonical], canonical)

    def lookup_operator_by_id(self, char_id: str) -> dict[str, Any] | None:
        """Look up an operator compact record by internal character ID (e.g. ``char_123_fang``)."""
        canonical = self._operator_by_id.get(_key(char_id))
        if canonical is None:
            return None
        return _enrich_operator_record(self._operators[canonical], canonical)

    def lookup_range(self, range_id: str) -> list[tuple[int, int]] | None:
        """Return right-facing top-down ``[(dcol, drow), ...]`` offsets for ``range_id``."""
        raw = self._ranges.get(str(range_id or "").strip())
        if raw is None:
            return None
        return [(int(pt[0]), int(pt[1])) for pt in raw if isinstance(pt, (list, tuple)) and len(pt) >= 2]

    def lookup_stage_routes(self, stage_query: str) -> dict[str, Any] | None:
        """Return prebuilt compact terrain, predefined units, and routes for a stage."""
        canonical = self.resolve_stage_code(stage_query) or str(stage_query or "").strip()
        row = self._stage_routes.get(canonical)
        if row is None:
            row = self._stage_routes.get(canonical.upper())
        return deepcopy(row) if row is not None else None

    def lookup_mechanic(self, key_or_name: str) -> dict[str, Any] | None:
        """Look up a special tile or battlefield device by key (e.g. ``tile_grass`` / ``trap_002_emp``) or CN name."""
        hit = self._mech_by_name.get(_key(key_or_name))
        if hit is None:
            return None
        section, mkey = hit
        entry = (self._mechanics.get(section) or {}).get(mkey)
        if not isinstance(entry, dict):
            return None
        out = deepcopy(entry)
        out["kind"] = "tile" if section == "tiles" else "device"
        out["key"] = mkey
        return out

    def lookup_item(self, item_id_or_name: str) -> dict[str, Any] | None:
        """Look up an item by official itemId or Chinese name from ``items_compact.json``."""
        iid = self._items_by_name.get(_key(item_id_or_name))
        if iid is None:
            return None
        row = self._items.get(iid)
        return deepcopy(row) if isinstance(row, dict) else None

    def known_ap_offsets(self) -> tuple[int, ...]:
        """Return official global AP-cap patch offsets (base=0, Oct 2024=+45, 2025/2026 CN=+75)."""
        raw = self._progression_rules.get("known_ap_offsets")
        if isinstance(raw, list) and raw:
            offsets = tuple(int(x) for x in raw if isinstance(x, (int, float)))
            if offsets:
                return offsets
        return (0, 45, 75)

    def valid_ap_max_values(self) -> frozenset[int]:
        """Return official valid doctor AP max values across known AP-cap patch offsets."""
        pre = self._progression_rules.get("valid_ap_max_values")
        ap_map = self._progression_rules.get("player_ap_map")
        offsets = self.known_ap_offsets()
        vals: set[int] = set()
        if isinstance(ap_map, list) and ap_map:
            for x in ap_map:
                if isinstance(x, (int, float)):
                    for off in offsets:
                        vals.add(int(x) + off)
        if not vals and isinstance(pre, list) and pre:
            vals.update(int(x) for x in pre if isinstance(x, (int, float)))
        return frozenset(vals)

    def expected_ap_max(self, doctor_level: int, *, ap_offset: int = 0) -> int | None:
        """Return exact official max sanity for ``doctor_level`` (1-based) plus ``ap_offset``."""
        ap_map = self._progression_rules.get("player_ap_map")
        if not isinstance(ap_map, list) or not ap_map:
            return None
        lv = int(doctor_level)
        if lv < 1 or lv > len(ap_map):
            return None
        return int(ap_map[lv - 1]) + int(ap_offset)

    def expected_ap_max_candidates(self, doctor_level: int) -> frozenset[int]:
        """Return all valid official AP max values for ``doctor_level`` across patch offsets."""
        base = self.expected_ap_max(doctor_level, ap_offset=0)
        if base is None:
            return frozenset()
        return frozenset(base + off for off in self.known_ap_offsets())

    def is_valid_ap_pair(self, doctor_level: int, sanity_max: int) -> bool:
        """Validate whether ``(doctor_level, sanity_max)`` matches official ``playerApMap + offset``."""
        lv = int(doctor_level)
        mx = int(sanity_max)
        if not (1 <= lv <= 120):
            return False
        candidates = self.expected_ap_max_candidates(lv)
        if candidates:
            return mx in candidates
        return 82 <= mx <= 210

    def min_doctor_level_for_ap_max(self, ap_max: int) -> int | None:
        """Return lowest doctor level corresponding to ``ap_max``, or None if invalid."""
        ap_map = self._progression_rules.get("player_ap_map")
        if not isinstance(ap_map, list) or not ap_map:
            return None
        target = int(ap_max)
        offsets = self.known_ap_offsets()
        for idx, val in enumerate(ap_map, start=1):
            base = int(val)
            if any(base + off == target for off in offsets):
                return idx
        return None

    def exact_levelup_cost(self, rarity: int, elite: int, cur_level: int, target_level: int) -> tuple[int, int]:
        """Return exact official ``(exp_needed, lmd_needed)`` from ``progression_rules_compact.json``."""
        r = max(1, min(6, int(rarity or 3)))
        e = max(0, min(2, int(elite or 0)))
        cur = max(1, int(cur_level or 1))
        max_levels = self._progression_rules.get("max_level")
        exp_map = self._progression_rules.get("character_exp_map")
        gold_map = self._progression_rules.get("character_upgrade_cost_map")
        if (
            isinstance(max_levels, list)
            and isinstance(exp_map, list)
            and isinstance(gold_map, list)
            and len(max_levels) >= r
            and len(max_levels[r - 1]) > e
            and len(exp_map) > e
            and len(gold_map) > e
        ):
            cap = int(max_levels[r - 1][e])
            tgt = min(cap, max(cur, int(target_level or cur)))
            if tgt <= cur:
                return 0, 0
            exp_row = exp_map[e]
            gold_row = gold_map[e]
            end_idx = min(tgt - 1, len(exp_row), len(gold_row))
            start_idx = max(0, cur - 1)
            if end_idx <= start_idx:
                return 0, 0
            return int(sum(int(x) for x in exp_row[start_idx:end_idx])), int(sum(int(x) for x in gold_row[start_idx:end_idx]))
        return 0, 0

    def exact_promotion_cost(self, rarity: int, target_elite: int) -> int:
        """Return exact official LMD promotion cost for ``rarity`` to ``target_elite`` (1 or 2)."""
        r = max(1, min(6, int(rarity or 3)))
        e = int(target_elite or 1)
        if e not in (1, 2):
            return 0
        evolve_map = self._progression_rules.get("evolve_gold_cost")
        if isinstance(evolve_map, list) and len(evolve_map) >= r and len(evolve_map[r - 1]) >= e:
            cost = int(evolve_map[r - 1][e - 1])
            return max(0, cost)
        return 0

    def manifest_info(self) -> dict[str, Any]:
        return deepcopy(self._manifest)

    def lookup_stage_mechanics(self, stage_query: str) -> dict[str, Any]:
        """Return unified terrain/device/caution knowledge for ``stage_query``."""
        stage = self.lookup_stage(stage_query) or {}
        code = str(stage.get("code") or self.resolve_stage_code(stage_query) or stage_query).strip()
        route = self.lookup_stage_routes(code) or {}
        tiles_mech = self._mechanics.get("tiles") or {}
        special_tiles_raw = route.get("special_tiles") or {}
        special_tiles_info: list[dict[str, Any]] = []
        if isinstance(special_tiles_raw, dict):
            for tkey, coords in special_tiles_raw.items():
                tmeta = tiles_mech.get(tkey) if isinstance(tiles_mech, dict) else None
                tmeta = tmeta if isinstance(tmeta, dict) else {}
                special_tiles_info.append(
                    {
                        "tile_key": str(tkey),
                        "name": str(tmeta.get("name") or tkey),
                        "description": str(tmeta.get("description") or ""),
                        "category": str(tmeta.get("category") or "special"),
                        "coords": list(coords) if isinstance(coords, list) else [],
                    }
                )
        return {
            "stage_code": code,
            "name": str(stage.get("name") or "").strip(),
            "description": strip_rich_text(str(stage.get("description") or "")),
            "is_predefined": bool(stage.get("is_predefined", False)),
            "max_life": int(route.get("max_life") or 3),
            "map_devices": list(route.get("map_devices") or []),
            "token_cards": list(route.get("token_cards") or []),
            "special_tiles": special_tiles_info,
            "wave_kill_milestones": list(route.get("wave_kill_milestones") or []),
            "tactical_notes": list(route.get("tactical_notes") or []),
        }

    def format_stage_mechanics_text(self, stage_query: str, *, max_chars: int = 420) -> str:
        """Render a concise one-block Chinese summary of stage devices, tiles, and cautions."""
        info = self.lookup_stage_mechanics(stage_query)
        parts: list[str] = list(info.get("tactical_notes") or [])
        if not parts:
            if info.get("description"):
                parts.append(str(info["description"]))
            for dev in info.get("map_devices") or []:
                parts.append(f"装置「{dev.get('name')}」@{dev.get('location')}: {dev.get('skill_desc')}")
            for st in info.get("special_tiles") or []:
                if st.get("description"):
                    parts.append(f"地形「{st.get('name')}」: {st.get('description')}")
        if not parts:
            return ""
        joined = "；".join(parts)
        return joined if len(joined) <= max_chars else joined[: max_chars - 1] + "…"

    def lookup_stage(self, code_or_id: str) -> dict[str, Any] | None:
        canonical = self._stage_keys.get(_key(code_or_id)) or self._stage_keys.get(_compact_stage_key(code_or_id))
        return deepcopy(self._stages[canonical]) if canonical is not None else None

    def lookup_enemy(self, name: str) -> dict[str, Any] | None:
        canonical = self._enemy_names.get(_key(name))
        return deepcopy(self._enemies[canonical]) if canonical is not None else None

    def resolve_stage_code(self, query: str) -> str | None:
        """Resolve stage code, ``stage_id``, or ``level_id`` to canonical stage code."""
        canonical = self._stage_keys.get(_key(query)) or self._stage_keys.get(_compact_stage_key(query))
        if canonical is not None:
            return str(self._stages[canonical].get("code", canonical))
        return None

    def operator_maa_role(self, name: str) -> str:
        """Return the canonical MAA ``Role`` enum string (e.g. ``Pioneer``) for an operator."""
        op = self.lookup_operator(name)
        if op is None:
            return ""
        role = str(op.get("maa_role") or "").strip()
        if role:
            return role
        return _PROFESSION_TO_MAA_ROLE.get(str(op.get("profession") or "").strip(), "")

    @staticmethod
    def _parse_episode_from_stage_dict(stage: dict[str, Any]) -> int | None:
        for field, pattern in (("stage_id", _EPISODE_STAGE_ID_RE), ("code", _EPISODE_CODE_RE)):
            raw = str(stage.get(field) or "").strip()
            m = pattern.search(raw) if field == "stage_id" else pattern.fullmatch(raw)
            if m:
                ep = int(m.group(1))
                if 0 <= ep <= 17:
                    return ep
        return None

    def stage_episode(self, stage_query: str, *, _depth: int = 0) -> int | None:
        """Return Main Story chapter index (``0..17``) for MAIN, SUB (S*/H*/TR-S-*), and TR-* stages."""
        if _depth > 6:
            return None
        stage = self.lookup_stage(stage_query)
        if stage is None:
            m = _UNKNOWN_MAIN_CODE_RE.fullmatch(str(stage_query or "").strip())
            if m:
                prefix = (m.group(1) or "").upper()
                ep = int(m.group(2))
                min_ep = 2 if prefix == "S" else (5 if prefix == "H" else 0)
                return ep if min_ep <= ep <= 17 else None
            return None
        if stage.get("is_tutorial"):
            nxt = self.adjacent_main_stages(str(stage.get("code") or stage_query)).get("next")
            if isinstance(nxt, dict):
                ep_nxt = self._parse_episode_from_stage_dict(nxt)
                if ep_nxt is not None:
                    return ep_nxt
            for prereq in stage.get("unlock_stages") or ():
                ep_pre = self.stage_episode(str(prereq), _depth=_depth + 1)
                if ep_pre is not None:
                    return ep_pre
            return None
        stage_type = str(stage.get("stage_type") or "").upper()
        stage_id = str(stage.get("stage_id") or "").lower()
        if stage_type != "MAIN" and not stage_id.startswith(("main_", "sub_", "hard_", "st_")):
            return None
        return self._parse_episode_from_stage_dict(stage)

    def is_maa_nav_supported(self, stage_query: str) -> bool:
        """Return whether MAA ``StageNavigationTask`` directly indexes this stage."""
        stage = self.lookup_stage(stage_query)
        if stage is None:
            return False
        code = str(stage.get("code") or "").strip().upper()
        if _LOWER_SUPPLY_STAGE_RE.fullmatch(code):
            return False
        if "maa_nav_supported" in stage:
            return bool(stage["maa_nav_supported"])
        return (
            not stage.get("is_tutorial", False)
            and not stage.get("is_story_only", False)
            and stage.get("stage_type") in ("MAIN", "DAILY")
        )

    def format_stage_tactical_brief(
        self,
        stage_query: str,
        geom: StageMapGeometry | None = None,
    ) -> dict[str, Any]:
        """Return concise structured tactical info (metadata, terrain counts, next unlock) for a stage."""
        stage = self.lookup_stage(stage_query) or {}
        code = str(stage.get("code") or (geom.stage_code if geom is not None else "") or stage_query).strip()
        adj = self.adjacent_main_stages(code) if code else {"prev": None, "next": None}
        nxt = adj.get("next")
        next_info = (
            {"code": str(nxt.get("code") or ""), "name": str(nxt.get("name") or "").strip()}
            if isinstance(nxt, dict) and nxt.get("code")
            else None
        )
        drops = [str(d) for d in (stage.get("drops") or [])[:4] if str(d).strip()]
        brief: dict[str, Any] = {
            "code": code,
            "name": str(stage.get("name") or "").strip(),
            "danger_level": str(stage.get("danger_level") or ""),
            "ap_cost": int(stage.get("ap_cost") or 0),
            "is_tutorial": bool(stage.get("is_tutorial", False)),
            "is_predefined": bool(stage.get("is_predefined", False)),
            "episode": self.stage_episode(code) if code else None,
            "drops": drops,
            "next_main_stage": next_info,
        }
        if geom is not None:
            melee_cnt = 0
            ranged_cnt = 0
            all_cnt = 0
            start_tiles: list[list[int]] = []
            end_tiles: list[list[int]] = []
            melee_tile_coords: list[list[int]] = []
            ranged_tile_coords: list[list[int]] = []
            for tile in geom.tiles.values():
                if tile.is_start:
                    start_tiles.append([tile.col, tile.row])
                if tile.is_end:
                    end_tiles.append([tile.col, tile.row])
                if tile.buildable_type == 1:
                    melee_cnt += 1
                    melee_tile_coords.append([tile.col, tile.row])
                elif tile.buildable_type == 2:
                    ranged_cnt += 1
                    ranged_tile_coords.append([tile.col, tile.row])
                elif tile.buildable_type == 3:
                    all_cnt += 1
                    melee_tile_coords.append([tile.col, tile.row])
                    ranged_tile_coords.append([tile.col, tile.row])
            melee_tile_coords.sort(key=lambda xy: (xy[1], xy[0]))
            ranged_tile_coords.sort(key=lambda xy: (xy[1], xy[0]))
            brief["width"] = geom.width
            brief["height"] = geom.height
            brief["melee_tiles"] = melee_cnt
            brief["ranged_tiles"] = ranged_cnt
            brief["all_tiles"] = all_cnt
            brief["melee_tile_coords"] = melee_tile_coords
            brief["ranged_tile_coords"] = ranged_tile_coords
            brief["start_tiles"] = start_tiles
            brief["end_tiles"] = end_tiles
        mech = self.lookup_stage_mechanics(code) if code else {}
        if mech.get("map_devices"):
            brief["map_devices"] = mech["map_devices"]
        if mech.get("special_tiles"):
            brief["special_tiles"] = mech["special_tiles"]
        if mech.get("tactical_notes"):
            brief["tactical_notes"] = mech["tactical_notes"]
        return brief

    def _tile_document(self, stage_query: str) -> dict[str, Any] | None:
        if self._tile_dir is None:
            return None
        raw_key = _key(stage_query)
        if not raw_key:
            return None

        stage = self.lookup_stage(stage_query)
        if stage is not None:
            stage_id = _key(stage.get("stage_id", ""))
            level_id = _key(stage.get("level_id", ""))
            stage_code = _key(stage.get("code", ""))
        else:
            stage_id = level_id = stage_code = raw_key

        paths: list[Path] = []
        if level_id in self._tiles_by_level:
            paths.append(self._tiles_by_level[level_id])
        paths.extend(self._tiles_by_stage.get(stage_id, ()))
        paths.extend(self._tiles_by_code.get(stage_code, ()))

        # Direct safe filename fallback (rejects any path traversal components).
        if not paths and re.fullmatch(r"[\w.-]+", stage_id) and ".." not in stage_id:
            exact = self._safe_tile_path(f"{stage_id}.json")
            if exact is not None:
                paths.append(exact)
            for candidate in sorted(self._tile_dir.glob(f"{stage_id}-*.json")):
                safe = self._safe_tile_path(candidate.name)
                if safe is not None:
                    paths.append(safe)

        fallback: dict[str, Any] | None = None
        for path in dict.fromkeys(paths):
            if not path.is_file():
                continue
            document = _read_json(path)
            if not isinstance(document, dict) or not isinstance(document.get("tiles"), list):
                continue
            if level_id and _key(document.get("levelId", "")) == level_id:
                return document
            if fallback is None and (
                path in self._tiles_by_stage.get(stage_id, ())
                or path in self._tiles_by_code.get(stage_code, ())
                or _key(document.get("stageId", "")) == stage_id
                or _key(document.get("code", "")) == stage_code
            ):
                fallback = document
        return fallback

    def get_stage_geometry(
        self,
        stage_query: str,
        screen_w: int = SCREEN_WIDTH,
        screen_h: int = SCREEN_HEIGHT,
    ) -> StageMapGeometry | None:
        """Compute exact dual-camera ``StageMapGeometry`` (BOTH ``view0`` & ``view1``).

        Raises ``ValueError`` if the tile resource lacks a distinct second camera
        vector ``view[1]`` — NEVER silently substitutes ``view[0]`` for ``view[1]``.
        """
        document = self._tile_document(stage_query)
        if document is None:
            return None

        view = document.get("view")
        if not isinstance(view, list) or len(view) < 2:
            got = len(view) if isinstance(view, list) else 0
            raise ValueError(
                f"Stage {stage_query!r} tile_pos resource missing dual-camera view[1] (got {got} view vectors)"
            )

        view0_cam = _validate_camera_vec(view[0], "view[0]")
        view1_cam = _validate_camera_vec(view[1], "view[1]")

        raw_tiles = document["tiles"]
        height = int(document.get("height") or len(raw_tiles))
        width = int(document.get("width") or max((len(r) for r in raw_tiles if isinstance(r, list)), default=0))
        if width <= 0 or height <= 0:
            raise ValueError(f"Stage {stage_query!r} has invalid tile grid dimensions {width}x{height}")

        tiles: dict[str, TileProjection] = {}
        for row_idx, row_cells in enumerate(raw_tiles):
            if not isinstance(row_cells, list):
                continue
            for col_idx, cell in enumerate(row_cells):
                if not isinstance(cell, dict):
                    continue
                height_type = int(cell.get("heightType") or 0)
                p0 = project_tile(col_idx, row_idx, width, height, height_type, view0_cam, screen_w, screen_h, side=False)
                p1 = project_tile(col_idx, row_idx, width, height, height_type, view1_cam, screen_w, screen_h, side=True)
                tiles[f"{col_idx},{row_idx}"] = TileProjection(
                    col=col_idx,
                    row=row_idx,
                    tile_key=str(cell.get("tileKey", "")),
                    buildable_type=int(cell.get("buildableType") or 0),
                    height_type=height_type,
                    is_start=bool(cell.get("isStart", False)),
                    is_end=bool(cell.get("isEnd", False)),
                    view0=p0,
                    view1=p1,
                )

        stage_meta = self.lookup_stage(stage_query) or {}
        stage_id = str(document.get("stageId") or stage_meta.get("stage_id") or stage_query)
        stage_code = str(document.get("code") or stage_meta.get("code") or stage_query)
        level_id = str(document.get("levelId") or stage_meta.get("level_id") or "")

        return StageMapGeometry(
            stage_id=stage_id,
            stage_code=stage_code,
            level_id=level_id,
            width=width,
            height=height,
            view0_cam=view0_cam,
            view1_cam=view1_cam,
            tiles=tiles,
        )

    @staticmethod
    def _is_optional_sub_stage(stage: dict[str, Any]) -> bool:
        """Return True ONLY for optional side sub-stages (e.g. S3-1), never mandatory MAIN gates (e.g. S2-1..S2-12)."""
        stage_id = _key(stage.get("stage_id", ""))
        if not stage_id.startswith("sub_"):
            return False
        if "is_mandatory_sub" in stage:
            return not bool(stage["is_mandatory_sub"])
        return str(stage.get("stage_type") or "").upper() != "MAIN"

    def stage_unlock_prereqs(self, stage_query: str) -> list[str]:
        """Return canonical prerequisite stage codes from official ``unlock_stages`` metadata."""
        stage = self.lookup_stage(stage_query)
        if not isinstance(stage, dict):
            return []
        raw = stage.get("unlock_stages")
        if not isinstance(raw, list):
            return []
        out: list[str] = []
        for item in raw:
            code = self.resolve_stage_code(str(item)) or str(item).strip()
            if code and code not in out:
                out.append(code)
        return out

    def next_main_stage(
        self,
        cleared_codes: Iterable[str],
        *,
        include_tutorials: bool = True,
        include_story: bool = False,
        include_sub: bool = False,
    ) -> dict[str, Any] | None:
        """Return the next uncleared Main Story stage dict in canonical campaign order."""
        cleared_norm: set[str] = set()
        for raw in cleared_codes:
            resolved = self.resolve_stage_code(raw)
            cleared_norm.add(_key(resolved or raw))

        for stage in self._main_stages:
            code_key = _key(stage.get("code", ""))
            stage_id = _key(stage.get("stage_id", ""))
            if code_key in cleared_norm or stage_id in cleared_norm:
                continue
            if not include_story and stage.get("is_story_only", False):
                continue
            if not include_tutorials and stage.get("is_tutorial", False):
                continue
            if not include_sub and self._is_optional_sub_stage(stage):
                continue
            return deepcopy(stage)
        return None

    def _playable_main_stages(
        self,
        *,
        include_tutorials: bool = True,
        include_story: bool = False,
        include_sub: bool = False,
    ) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for stage in self._main_stages:
            if not include_story and stage.get("is_story_only", False):
                continue
            if not include_tutorials and stage.get("is_tutorial", False):
                continue
            if not include_sub and self._is_optional_sub_stage(stage):
                continue
            result.append(stage)
        return result

    def adjacent_main_stages(self, stage_query: str) -> dict[str, dict[str, Any] | None]:
        """Return adjacent playable Main Story stages (supporting story-only MAIN nodes too)."""
        stage = self.lookup_stage(stage_query)
        if stage is None:
            return {"prev": None, "next": None}
        target_code = _key(stage.get("code", ""))
        playable = self._playable_main_stages(include_tutorials=True, include_story=False, include_sub=False)
        for idx, row in enumerate(playable):
            if _key(row.get("code", "")) == target_code:
                prev_s = deepcopy(playable[idx - 1]) if idx > 0 else None
                next_s = deepcopy(playable[idx + 1]) if idx + 1 < len(playable) else None
                return {"prev": prev_s, "next": next_s}
        # Handle story-only MAIN nodes (e.g. 9-1, 14-1, M8-1) via topological main_order.
        if stage.get("stage_type") == "MAIN" and stage.get("main_order"):
            target_ord = int(stage["main_order"])
            prev_s = None
            next_s = None
            for row in playable:
                r_ord = int(row.get("main_order") or 0)
                if r_ord < target_ord:
                    prev_s = row
                elif r_ord > target_ord:
                    next_s = row
                    break
            return {"prev": deepcopy(prev_s) if prev_s else None, "next": deepcopy(next_s) if next_s else None}
        return {"prev": None, "next": None}

    def main_stages_from(self, stage_query: str) -> tuple[str, list[dict[str, Any]]]:
        """Return ``(canonical_code, playable_main_tail)`` starting from ``stage_query`` inclusive."""
        stage = self.lookup_stage(stage_query)
        if stage is None:
            return "", []
        target_code = _key(stage.get("code", ""))
        playable = self._playable_main_stages(include_tutorials=True, include_story=False, include_sub=False)
        for idx, row in enumerate(playable):
            if _key(row.get("code", "")) == target_code:
                return str(row.get("code") or ""), [deepcopy(s) for s in playable[idx:]]
        if stage.get("stage_type") == "MAIN" and stage.get("main_order"):
            target_ord = int(stage["main_order"])
            tail = [deepcopy(s) for s in playable if int(s.get("main_order") or 0) >= target_ord]
            return str(stage.get("code") or ""), tail
        return "", []

    def campaign_frontier(
        self,
        cleared_codes: Iterable[str],
        current_main_stage: str = "",
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Return upcoming uncleared Main Story stages in canonical order (including ``TR-*``)."""
        if limit <= 0:
            return []
        playable = self._playable_main_stages(include_tutorials=True, include_story=False, include_sub=False)
        if not playable:
            return []

        cleared_norm: set[str] = set()
        for raw in cleared_codes:
            resolved = self.resolve_stage_code(str(raw))
            cleared_norm.add(_key(resolved or str(raw)))

        max_cleared_idx = -1
        code_to_idx: dict[str, int] = {}
        for idx, stage in enumerate(playable):
            ck = _key(stage.get("code", ""))
            sid = _key(stage.get("stage_id", ""))
            code_to_idx[ck] = idx
            if ck in cleared_norm or sid in cleared_norm:
                max_cleared_idx = max(max_cleared_idx, idx)

        cur_idx = -1
        if current_main_stage:
            cur_resolved = self.resolve_stage_code(current_main_stage) or current_main_stage
            cur_idx = code_to_idx.get(_key(cur_resolved), -1)
            if cur_idx < 0:
                cur_row = self.lookup_stage(cur_resolved)
                if isinstance(cur_row, dict) and cur_row.get("stage_type") == "MAIN" and cur_row.get("main_order"):
                    target_ord = int(cur_row["main_order"])
                    for idx, stage in enumerate(playable):
                        if int(stage.get("main_order") or 0) >= target_ord:
                            cur_idx = idx
                            break
                    else:
                        cur_idx = len(playable)

        if cur_idx >= len(playable):
            cur_start = len(playable)
        elif cur_idx >= 0:
            cur_code_key = _key(playable[cur_idx].get("code", ""))
            cur_start = cur_idx + 1 if cur_code_key in cleared_norm else cur_idx
        else:
            cur_start = 0

        start_idx = max(max_cleared_idx + 1, cur_start)
        frontier: list[dict[str, Any]] = []
        for stage in playable[start_idx:]:
            ck = _key(stage.get("code", ""))
            sid = _key(stage.get("stage_id", ""))
            if ck in cleared_norm or sid in cleared_norm:
                continue
            frontier.append(deepcopy(stage))
            if len(frontier) >= limit:
                break
        return frontier

    def format_brief(self, kind: str, query: str) -> str:
        """Return a compact, rich-text-free brief for an operator, stage, or enemy."""
        norm_kind = _key(kind)
        if norm_kind in ("operator", "干员"):
            canonical = self._operator_names.get(_key(query))
            if canonical is not None:
                op = self._operators[canonical]
                pos = str(op.get("position") or "").strip()
                pos_hint = _POSITION_TILE_HINTS.get(pos, pos)
                range_brief = str(op.get("range_brief") or "").strip()
                core = (
                    f"{canonical}｜{op['rarity']}星{op['profession']}（{op['sub_profession']}）"
                    f"｜{pos_hint}｜费用 {op['cost']}｜阻挡 {op['block']}"
                    + (f"｜射程 {range_brief}" if range_brief else "")
                    + f"\n初始生命 {op['hp_e0']}／攻击 {op['atk_e0']}／防御 {op['def_e0']}／法抗 {op['res_e0']:g}"
                )
                skills = "\n".join(
                    f"{skill['name']} {_short(skill['desc'], 55)}".strip()
                    for skill in op.get("skills", [])
                )
                return core + ("\n技能\n" + skills if skills else "")
        elif norm_kind in ("stage", "关卡"):
            stage = self.lookup_stage(query)
            if stage is not None:
                labels = [
                    label
                    for enabled, label in (
                        (stage.get("is_tutorial"), "教学"),
                        (stage.get("is_story_only"), "剧情"),
                        (stage.get("is_predefined"), "预设编队"),
                    )
                    if enabled
                ]
                code_str = str(stage.get("code") or query)
                ep = self.stage_episode(code_str)
                drops = [str(d) for d in (stage.get("drops") or [])[:4] if str(d).strip()]
                if self.is_maa_nav_supported(code_str):
                    nav_tag = "MAA直达"
                elif _LOWER_SUPPLY_STAGE_RE.fullmatch(code_str.strip().upper()):
                    nav_tag = "地图寻关导航"
                else:
                    nav_tag = "需手操/教学"
                danger = stage.get("danger_level", "")
                mech_txt = self.format_stage_mechanics_text(str(stage.get("code") or query), max_chars=240)
                return (
                    f"{stage['code']} {str(stage.get('name', '')).strip()}"
                    + (f"（第{ep}章）" if ep is not None else "")
                    + f"｜理智 {stage.get('ap_cost', 0)}"
                    + (f"｜推荐 {danger}" if danger not in ("", "-") else "")
                    + ("｜" + "／".join(labels) if labels else "")
                    + f"｜{nav_tag}"
                    + (f"｜掉落 {','.join(drops)}" if drops else "")
                    + (f"\n机制须知：{mech_txt}" if mech_txt else "")
                )
        elif norm_kind in ("enemy", "敌人"):
            canonical = self._enemy_names.get(_key(query))
            if canonical is not None:
                enemy = self._enemies[canonical]
                damage_labels = {"PHYSIC": "物理", "MAGIC": "法术", "REAL": "真实", "HEAL": "治疗"}
                damage = "／".join(damage_labels.get(tag, tag) for tag in enemy.get("damage_type", []))
                attributes = [
                    f"{label} {enemy[field]}"
                    for label, field in (
                        ("生命", "endure"),
                        ("攻击", "attack"),
                        ("防御", "defence"),
                        ("法抗", "resistance"),
                        ("种族", "race"),
                        ("特性", "ability"),
                    )
                    if enemy.get(field)
                ]
                return "｜".join(
                    filter(
                        None,
                        (
                            canonical,
                            enemy.get("code", ""),
                            damage,
                            *attributes,
                            _short(enemy.get("desc", ""), 95),
                        ),
                    )
                )
        else:
            return f"未知查询类型「{norm_kind}」"
        return f"未查到「{query}」"

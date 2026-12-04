#!/usr/bin/env python3
"""Build compact offline tactical GameData files from Kengxxiao/ArknightsGameData.

Outputs (all coordinates strictly normalized to TOP-DOWN Arknights-Tile-Pos / MAA [col, row]):
  - data/range_table_compact.json
  - data/stage_routes_compact.json
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.request

GAMEDATA_BASE = "https://raw.githubusercontent.com/Kengxxiao/ArknightsGameData/master/zh_CN/gamedata"
REPO_ROOT = Path(__file__).resolve().parent.parent

_BASIC_TILE_KEYS: frozenset[str] = frozenset(
    {
        "tile_road",
        "tile_wall",
        "tile_forbidden",
        "tile_start",
        "tile_end",
        "tile_floor",
        "tile_flystart",
    }
)
_RICH_TAG_RE = re.compile(r"<[@$/][^>]*>|<>")
_PLACEHOLDER_RE = re.compile(r"\{([^}:]+)(?::([^}]+))?\}")

_TILE_CATEGORIES: dict[str, str] = {
    "tile_healing": "buff",
    "tile_defup": "buff",
    "tile_gazebo": "buff",
    "tile_grass": "buff",
    "tile_bigforce": "buff",
    "tile_rcm_operator": "tactical",
    "tile_rcm_crate": "tactical",
    "tile_infection": "hazard_buff",
    "tile_corrosion": "hazard",
    "tile_volcano": "hazard",
    "tile_volspread": "hazard",
    "tile_hole": "lethal_terrain",
    "tile_telin": "portal",
    "tile_telout": "portal",
    "tile_fence": "obstacle",
    "tile_fence_bound": "obstacle",
    "tile_deepwater": "water",
    "tile_shallowwater": "water",
}

_DIR_MAP: dict[str, str] = {
    "UP": "Up",
    "DOWN": "Down",
    "LEFT": "Left",
    "RIGHT": "Right",
    "0": "Up",
    "1": "Right",
    "2": "Down",
    "3": "Left",
}

_WALK_STRICT = frozenset({"S", "E", ".", "+", "_"})
_WALK_RELAXED = frozenset({"S", "E", ".", "+", "_", "F", "O"})
_TOKEN_NAME_MAP: dict[str, str] = {
    "trap_001_crate": "障碍物",
    "trap_002_emp": "震撼装置",
    "trap_005_sensor": "侦测器",
    "trap_006_antidr": "干扰装置",
    "trap_008_farm": "指挥终端",
    "trap_009_battery": "便携式补给站",
    "trap_012_mine": "干扰地雷",
    "trap_014_tower": "L-44留声机",
    "trap_018_bomb": "轰隆隆先生",
    "trap_025_prison": "禁锢装置",
}


def _clean_ak_text(raw: Any) -> str:
    """Strip Arknights rich-text tags and normalize whitespace."""
    if not raw:
        return ""
    text = str(raw).replace("\\n", " ").replace("\n", " ")
    text = _RICH_TAG_RE.sub("", text)
    # Remove single angle brackets left around <障碍物> -> 「障碍物」
    text = re.sub(r"<([^<>]{1,16})>", r"「\1」", text)
    return re.sub(r"\s+", " ", text).strip()


def _format_bb_desc(raw_desc: Any, blackboard: list[dict[str, Any]] | None) -> str:
    """Clean rich text and interpolate ``{key}`` / ``{key:0%}`` placeholders from blackboard."""
    text = _clean_ak_text(raw_desc)
    if not text:
        return ""
    bb_map: dict[str, Any] = {}
    for entry in blackboard or []:
        if not isinstance(entry, dict):
            continue
        k = str(entry.get("key") or "").strip()
        if not k:
            continue
        bb_map[k.lower()] = entry.get("valueStr") if entry.get("valueStr") not in (None, "") else entry.get("value")

    def _repl(match: re.Match[str]) -> str:
        key = match.group(1)
        fmt = match.group(2) or ""
        val = bb_map.get(key.lower())
        if val is None:
            return match.group(0)
        if isinstance(val, str):
            return val
        try:
            num = float(val)
        except (TypeError, ValueError):
            return str(val)
        if "%" in fmt:
            return f"{round(num * 100):g}%"
        if num.is_integer():
            return str(int(num))
        return f"{num:.2f}".rstrip("0").rstrip(".")

    return _PLACEHOLDER_RE.sub(_repl, text)


def _build_mechanics_compact(
    raw_stage_table: dict[str, Any],
    raw_char_table: dict[str, Any],
    raw_skill_table: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Build ``mechanics_compact`` (tiles + devices) and stage_id -> description map."""
    tiles_out: dict[str, dict[str, Any]] = {}
    for tile_key, meta in (raw_stage_table.get("tileInfo") or {}).items():
        if not isinstance(meta, dict) or tile_key in _BASIC_TILE_KEYS:
            continue
        name = _clean_ak_text(meta.get("name")) or str(tile_key)
        desc = _clean_ak_text(meta.get("description"))
        cat = _TILE_CATEGORIES.get(str(tile_key), "special")
        tiles_out[str(tile_key)] = {
            "name": name,
            "description": desc,
            "category": cat,
        }

    devices_out: dict[str, dict[str, Any]] = {}
    for cid, cdata in raw_char_table.items():
        if not str(cid).startswith("trap_") or not isinstance(cdata, dict):
            continue
        name = _clean_ak_text(cdata.get("name")) or _TOKEN_NAME_MAP.get(str(cid), str(cid))
        base_desc = _clean_ak_text(cdata.get("description"))
        skill_id = ""
        for sk in cdata.get("skills") or []:
            if isinstance(sk, dict) and sk.get("skillId"):
                skill_id = str(sk["skillId"])
                break
        skill_name = ""
        skill_type = "PASSIVE"
        sp_cost = 0
        init_sp = 0
        range_id = ""
        cost = 0
        skill_desc = ""
        if skill_id and skill_id in raw_skill_table:
            levels = (raw_skill_table[skill_id] or {}).get("levels") or []
            if levels and isinstance(levels[0], dict):
                lv0 = levels[0]
                skill_name = _clean_ak_text(lv0.get("name"))
                raw_st = lv0.get("skillType")
                if isinstance(raw_st, str):
                    skill_type = raw_st.upper()
                elif raw_st == 1:
                    skill_type = "MANUAL"
                elif raw_st == 2:
                    skill_type = "AUTO"
                sp_data = lv0.get("spData") or {}
                sp_cost = int(sp_data.get("spCost", 0) or 0)
                init_sp = int(sp_data.get("initSp", 0) or 0)
                range_id = str(lv0.get("rangeId") or "")
                bb = lv0.get("blackboard") or []
                for item in bb:
                    if isinstance(item, dict) and str(item.get("key") or "").lower() == "cost":
                        try:
                            cost = int(round(float(item.get("value") or 0)))
                        except (TypeError, ValueError):
                            cost = 0
                skill_desc = _format_bb_desc(lv0.get("description"), bb)

        devices_out[str(cid)] = {
            "name": name,
            "description": base_desc,
            "skill_id": skill_id,
            "skill_name": skill_name,
            "skill_type": skill_type,
            "cost": cost,
            "sp_cost": sp_cost,
            "init_sp": init_sp,
            "range_id": range_id,
            "activatable": skill_type == "MANUAL",
            "skill_desc": skill_desc or base_desc,
        }

    stage_descs: dict[str, str] = {}
    for sid, sdata in (raw_stage_table.get("stages") or {}).items():
        if not isinstance(sdata, dict):
            continue
        desc = _clean_ak_text(sdata.get("description"))
        if desc:
            stage_descs[str(sid)] = desc

    return {"tiles": tiles_out, "devices": devices_out}, stage_descs


def _fetch_json(url: str, retries: int = 3, timeout: float = 25.0) -> Any:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "dafeiyu-ak-v3/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def _parse_phase_elite(phase: Any) -> int:
    if isinstance(phase, int):
        return phase
    text = str(phase or "PHASE_0")
    if "_" in text:
        tail = text.rsplit("_", 1)[-1]
        if tail.isdigit():
            return int(tail)
    return 0


def _encode_terrain_cell(tile: dict[str, Any]) -> str:
    tk = str(tile.get("tileKey") or "")
    bt = str(tile.get("buildableType") or "NONE").upper()
    pm = str(tile.get("passableMask") or "NONE").upper()
    if tk in ("tile_start", "tile_flystart"):
        return "S"
    if tk == "tile_end":
        return "E"
    if tk == "tile_hole":
        return "O"
    if bt == "ALL":
        return "+"
    if bt == "MELEE":
        return "." if pm == "ALL" else "F"
    if bt == "RANGED":
        return "="
    if pm == "ALL":
        return "_"
    return "#"


def _bfs_walk_segment(
    terrain: list[str],
    start: tuple[int, int],
    goal: tuple[int, int],
    allowed: frozenset[str],
) -> list[tuple[int, int]] | None:
    if start == goal:
        return [start]
    h = len(terrain)
    w = len(terrain[0]) if h else 0
    if not (0 <= start[0] < w and 0 <= start[1] < h and 0 <= goal[0] < w and 0 <= goal[1] < h):
        return None
    q: deque[tuple[int, int]] = deque([start])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    while q:
        cx, cy = q.popleft()
        if (cx, cy) == goal:
            path: list[tuple[int, int]] = []
            cur: tuple[int, int] | None = goal
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            return path
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and (nx, ny) not in parent:
                if terrain[ny][nx] in allowed or (nx, ny) == goal:
                    parent[(nx, ny)] = (cx, cy)
                    q.append((nx, ny))
    return None


def _supercover_line(p0: tuple[int, int], p1: tuple[int, int]) -> list[tuple[int, int]]:
    """Sample all grid cells crossed by a straight flight segment from p0 to p1."""
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    steps = max(abs(dx), abs(dy)) * 4
    if steps == 0:
        return [p0]
    seen: dict[tuple[int, int], None] = {}
    for i in range(steps + 1):
        t = i / steps
        gx = int(round(x0 + dx * t))
        gy = int(round(y0 + dy * t))
        seen[(gx, gy)] = None
    return list(seen.keys())


def _expand_route_tiles(
    terrain: list[str],
    motion: str,
    start: tuple[int, int],
    waypoints: list[tuple[int, int]],
    end: tuple[int, int],
) -> list[list[int]]:
    points = [start, *waypoints, end]
    full: list[tuple[int, int]] = []
    for a, b in zip(points, points[1:]):
        if motion == "FLY":
            seg = _supercover_line(a, b)
        else:
            seg = _bfs_walk_segment(terrain, a, b, _WALK_STRICT)
            if seg is None:
                seg = _bfs_walk_segment(terrain, a, b, _WALK_RELAXED)
            if seg is None:
                seg = _supercover_line(a, b)
        for pt in seg:
            if not full or full[-1] != pt:
                full.append(pt)
    return [[c, r] for c, r in full]


def _unwrap_mvalue(obj: Any, field: str, default: Any = None) -> Any:
    if not isinstance(obj, dict):
        return default
    raw = obj.get(field)
    if isinstance(raw, dict):
        if raw.get("m_defined"):
            return raw.get("m_value", default)
        return default
    return raw if raw is not None else default


def _build_enemy_index(
    raw_enemy_db: dict[str, Any],
    enemies_compact: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for item in raw_enemy_db.get("enemies", []) or []:
        eid = str(item.get("Key") or "")
        if not eid:
            continue
        levels: dict[int, dict[str, Any]] = {}
        for lv_entry in item.get("Value") or []:
            lv = int(lv_entry.get("level", 0) or 0)
            ed = lv_entry.get("enemyData") or {}
            attrs = ed.get("attributes") or {}
            name = _unwrap_mvalue(ed, "name", "")
            motion = _unwrap_mvalue(ed, "motion", None)
            defence = _unwrap_mvalue(attrs, "def", None)
            mr = _unwrap_mvalue(attrs, "magicResistance", None)
            compact_meta = enemies_compact.get(name, {}) if isinstance(name, str) else {}
            dmg_types = compact_meta.get("damage_type") or []
            levels[lv] = {
                "name": name,
                "motion": motion,
                "def": defence,
                "mr": mr,
                "is_arts": "MAGIC" in dmg_types,
            }
        # Merge level 0 defaults into higher levels if higher level only overrides deltas.
        base = dict(levels.get(0, {}))
        resolved: dict[int, dict[str, Any]] = {}
        for lv in sorted(levels):
            merged = dict(base)
            for k, v in levels[lv].items():
                if v is not None and v != "":
                    merged[k] = v
            resolved[lv] = merged
        index[eid] = resolved
    return index


def _process_level_doc(
    code: str,
    stage_meta: dict[str, Any],
    doc: dict[str, Any],
    op_id_to_name: dict[str, str],
    enemy_db: dict[str, dict[int, dict[str, Any]]],
    enemies_compact: dict[str, Any],
    mechanics: dict[str, Any] | None = None,
    stage_description: str = "",
) -> dict[str, Any]:
    map_data = doc.get("mapData") or {}
    raw_map = map_data.get("map") or []
    raw_tiles = map_data.get("tiles") or []
    height = len(raw_map)
    width = len(raw_map[0]) if height else 0

    mech_tiles = (mechanics or {}).get("tiles") or {}
    mech_devices = (mechanics or {}).get("devices") or {}

    terrain: list[str] = []
    crate_tiles: list[list[int]] = []
    special_tiles: dict[str, list[list[int]]] = {}
    for r in range(height):
        row_chars: list[str] = []
        for c in range(width):
            tid = raw_map[r][c]
            tile = raw_tiles[tid] if 0 <= tid < len(raw_tiles) else {}
            tkey = str(tile.get("tileKey") or "")
            if tkey == "tile_rcm_crate":
                crate_tiles.append([c, r])
            if tkey and tkey not in _BASIC_TILE_KEYS:
                special_tiles.setdefault(tkey, []).append([c, r])
            row_chars.append(_encode_terrain_cell(tile))
        terrain.append("".join(row_chars))

    options = doc.get("options") or {}
    has_hole = any("O" in r for r in terrain)

    def flip_pos(pos: dict[str, Any] | None) -> tuple[int, int] | None:
        if not isinstance(pos, dict) or "col" not in pos or "row" not in pos:
            return None
        col = int(pos["col"])
        row_td = (height - 1) - int(pos["row"])
        return (col, row_td)

    activated_predefined: dict[str, float] = {}
    for wave in doc.get("waves") or []:
        wave_delay = float(wave.get("preDelay") or 0.0)
        for frag in wave.get("fragments") or []:
            frag_delay = float(frag.get("preDelay") or 0.0)
            for act in frag.get("actions") or []:
                if str(act.get("actionType") or "").upper() == "ACTIVATE_PREDEFINED":
                    akey = str(act.get("key") or "")
                    if akey:
                        t_sec = round(wave_delay + frag_delay + float(act.get("preDelay") or 0.0), 1)
                        prev = activated_predefined.get(akey)
                        if prev is None or t_sec < prev:
                            activated_predefined[akey] = t_sec

    # Predefines (especially for TR-* training stages)
    predefines = doc.get("predefines") or {}
    predefined_placed: list[dict[str, Any]] = []
    for inst in predefines.get("characterInsts") or []:
        if inst.get("hidden"):
            continue
        char_id = str((inst.get("inst") or {}).get("characterKey") or "")
        pos_td = flip_pos(inst.get("position"))
        if not char_id or pos_td is None:
            continue
        raw_dir = str(inst.get("direction") or "RIGHT").upper()
        predefined_placed.append({
            "char_id": char_id,
            "name": op_id_to_name.get(char_id, char_id),
            "location": [pos_td[0], pos_td[1]],
            "direction": _DIR_MAP.get(raw_dir, "Right"),
        })

    predefined_cards: list[dict[str, Any]] = []
    for card in predefines.get("characterCards") or []:
        ci = card.get("inst") or {}
        char_id = str(ci.get("characterKey") or "")
        if not char_id:
            continue
        alias = str(card.get("alias") or "")
        act_sec = activated_predefined.get(alias) if alias in activated_predefined else activated_predefined.get(char_id)
        if card.get("hidden") and act_sec is None:
            continue
        entry_card: dict[str, Any] = {
            "char_id": char_id,
            "name": op_id_to_name.get(char_id, char_id),
            "elite": _parse_phase_elite(ci.get("phase")),
            "level": int(ci.get("level", 1) or 1),
        }
        if act_sec is not None:
            entry_card["activate_sec"] = act_sec
        predefined_cards.append(entry_card)

    token_cards: list[dict[str, Any]] = []
    for card in predefines.get("tokenCards") or []:
        ci = card.get("inst") or {}
        char_id = str(ci.get("characterKey") or "")
        if not char_id:
            continue
        alias = str(card.get("alias") or "")
        act_sec = activated_predefined.get(alias) if alias in activated_predefined else activated_predefined.get(char_id)
        if card.get("hidden") and act_sec is None:
            continue
        cnt = int(card.get("initialCnt", 1) or 1)
        dev_meta = mech_devices.get(char_id) or {}
        tok_entry: dict[str, Any] = {
            "char_id": char_id,
            "name": dev_meta.get("name") or _TOKEN_NAME_MAP.get(char_id) or op_id_to_name.get(char_id, char_id),
            "count": cnt,
        }
        if act_sec is not None:
            tok_entry["activate_sec"] = act_sec
        token_cards.append(tok_entry)

    map_devices: list[dict[str, Any]] = []
    for inst in predefines.get("tokenInsts") or []:
        if not isinstance(inst, dict):
            continue
        ci = inst.get("inst") or {}
        char_id = str(ci.get("characterKey") or "")
        pos_td = flip_pos(inst.get("position"))
        if not char_id or pos_td is None:
            continue
        alias = str(inst.get("alias") or "")
        act_sec = activated_predefined.get(alias) if alias in activated_predefined else activated_predefined.get(char_id)
        if inst.get("hidden") and act_sec is None:
            continue
        dev_meta = mech_devices.get(char_id) or {}
        raw_dir = str(inst.get("direction") or "UP").upper()
        dev_entry: dict[str, Any] = {
            "char_id": char_id,
            "name": dev_meta.get("name") or _TOKEN_NAME_MAP.get(char_id) or op_id_to_name.get(char_id, char_id),
            "location": [pos_td[0], pos_td[1]],
            "direction": _DIR_MAP.get(raw_dir, "Up"),
            "activatable": bool(dev_meta.get("activatable", False)),
            "skill_type": str(dev_meta.get("skill_type") or "PASSIVE"),
            "cost": int(dev_meta.get("cost", 0) or 0),
            "sp_cost": int(dev_meta.get("sp_cost", 0) or 0),
            "range_id": str(dev_meta.get("range_id") or ""),
            "skill_desc": str(dev_meta.get("skill_desc") or dev_meta.get("description") or ""),
        }
        if act_sec is not None:
            dev_entry["activate_sec"] = act_sec
        map_devices.append(dev_entry)

    # Per-stage enemy stat table
    stage_enemies: dict[str, dict[str, Any]] = {}
    for ref in doc.get("enemyDbRefs") or []:
        eid = str(ref.get("id") or "")
        if not eid:
            continue
        lv = int(ref.get("level", 0) or 0)
        base_info = dict((enemy_db.get(eid) or {}).get(lv) or (enemy_db.get(eid) or {}).get(0) or {})
        ow = ref.get("overwrittenData")
        if isinstance(ow, dict):
            ow_name = _unwrap_mvalue(ow, "name")
            if ow_name:
                base_info["name"] = ow_name
                cmeta = enemies_compact.get(ow_name, {})
                if cmeta.get("damage_type"):
                    base_info["is_arts"] = "MAGIC" in cmeta["damage_type"]
            ow_attrs = ow.get("attributes") or {}
            ow_def = _unwrap_mvalue(ow_attrs, "def")
            if ow_def is not None:
                base_info["def"] = ow_def
            ow_motion = _unwrap_mvalue(ow, "motion")
            if ow_motion is not None:
                base_info["motion"] = ow_motion
        stage_enemies[eid] = base_info

    raw_waves = doc.get("waves") or []
    raw_routes = doc.get("routes") or []
    route_stats: dict[int, dict[str, Any]] = {}
    enemy_count = 0
    flying_count = 0
    high_def_count = 0
    arts_enemy_count = 0
    wave_spawn_totals: list[int] = []

    for wave in raw_waves:
        wave_delay = float(wave.get("preDelay") or 0.0)
        wave_spawns = 0
        for frag in wave.get("fragments") or []:
            frag_delay = float(frag.get("preDelay") or 0.0)
            for act in frag.get("actions") or []:
                if str(act.get("actionType") or "").upper() != "SPAWN":
                    continue
                cnt = int(act.get("count", 1) or 1)
                if cnt <= 0:
                    continue
                wave_spawns += cnt
                r_idx = int(act.get("routeIndex", -1))
                t_sec = round(wave_delay + frag_delay + float(act.get("preDelay") or 0.0), 1)
                ekey = str(act.get("key") or "")
                einfo = stage_enemies.get(ekey, {})
                route_obj = raw_routes[r_idx] if 0 <= r_idx < len(raw_routes) and isinstance(raw_routes[r_idx], dict) else None
                motion = str((route_obj or {}).get("motionMode") or einfo.get("motion") or "WALK").upper()
                if motion == "E_NUM":
                    motion = "WALK"
                enemy_count += cnt
                if motion == "FLY":
                    flying_count += cnt
                if float(einfo.get("def") or 0) >= 300:
                    high_def_count += cnt
                if einfo.get("is_arts"):
                    arts_enemy_count += cnt
                if route_obj is not None:
                    rs = route_stats.setdefault(r_idx, {"count": 0, "first_spawn_sec": t_sec})
                    rs["count"] += cnt
                    rs["first_spawn_sec"] = min(rs["first_spawn_sec"], t_sec)
        wave_spawn_totals.append(wave_spawns)

    wave_kill_milestones: list[int] = []
    if len(wave_spawn_totals) >= 2 and enemy_count > 0:
        cumulative = 0
        seen_milestones: set[int] = set()
        for wi, wsp in enumerate(wave_spawn_totals):
            if wi >= 1 and wsp > 0 and 0 < cumulative < enemy_count and cumulative not in seen_milestones:
                seen_milestones.add(cumulative)
                wave_kill_milestones.append(cumulative)
            cumulative += wsp
        wave_kill_milestones.sort()

    # Deduplicate routes by geometry (motion, start, move_waypoints, end)
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    route_indices = sorted(route_stats) if route_stats else list(range(len(raw_routes)))
    for r_idx in route_indices:
        if not (0 <= r_idx < len(raw_routes)):
            continue
        rt = raw_routes[r_idx]
        if not isinstance(rt, dict):
            continue
        motion = str(rt.get("motionMode") or "WALK").upper()
        if motion not in ("WALK", "FLY"):
            continue
        start = flip_pos(rt.get("startPosition"))
        end = flip_pos(rt.get("endPosition"))
        if start is None or end is None:
            continue
        waypoints: list[tuple[int, int]] = []
        for cp in rt.get("checkpoints") or []:
            if not isinstance(cp, dict):
                continue
            if str(cp.get("type") or "").upper() == "MOVE":
                wp = flip_pos(cp.get("position"))
                if wp is not None and wp != start and wp != end:
                    if not waypoints or waypoints[-1] != wp:
                        waypoints.append(wp)
        gkey = (motion, start, tuple(waypoints), end)
        rs = route_stats.get(r_idx, {"count": 1, "first_spawn_sec": 0.0})
        if gkey not in grouped:
            grouped[gkey] = {
                "motion": motion,
                "count": rs["count"],
                "first_spawn_sec": rs["first_spawn_sec"],
                "start": [start[0], start[1]],
                "end": [end[0], end[1]],
                "waypoints": [[w[0], w[1]] for w in waypoints],
                "tiles": _expand_route_tiles(terrain, motion, start, waypoints, end),
            }
        else:
            grouped[gkey]["count"] += rs["count"]
            grouped[gkey]["first_spawn_sec"] = min(grouped[gkey]["first_spawn_sec"], rs["first_spawn_sec"])

    routes_out = sorted(grouped.values(), key=lambda x: (x["motion"] != "WALK", x["first_spawn_sec"], -x["count"]))

    max_life = int(options.get("maxLifePoint", 3) or 3)
    tactical_notes: list[str] = []
    if stage_description:
        tactical_notes.append(stage_description)
    for dev in map_devices:
        loc = dev.get("location")
        if dev.get("activatable"):
            cost_txt = f"，消耗{dev['cost']}费" if dev.get("cost", 0) > 0 else ""
            effect = f"：{dev['skill_desc']}" if dev.get("skill_desc") else ""
            tactical_notes.append(f"场景可激活装置「{dev['name']}」位于 {loc}{cost_txt}{effect}")
        else:
            effect = f"：{dev['skill_desc']}" if dev.get("skill_desc") else ""
            tactical_notes.append(f"战场装置「{dev['name']}」位于 {loc}{effect}")
    for tc in token_cards:
        tactical_notes.append(f"可使用战术装置卡牌「{tc['name']}」×{tc.get('count', 1)}")
    for tkey in special_tiles:
        if tkey in ("tile_rcm_crate", "tile_rcm_operator"):
            continue
        tinfo = mech_tiles.get(tkey) or {}
        tname = tinfo.get("name") or tkey
        tdesc = tinfo.get("description") or ""
        tactical_notes.append(f"特殊地形「{tname}」：{tdesc}" if tdesc else f"含特殊地形「{tname}」")
    if stage_meta.get("is_predefined"):
        tactical_notes.append("本关为预设编队教学关，不消耗理智且不受自身 Box 练度影响")
    if max_life == 1:
        tactical_notes.append("关卡生命上限仅 1 点，零漏怪容错")
    if has_hole:
        tactical_notes.append("地图含「地穴」，可使用推/拉特种将敌人推落秒杀")
    if flying_count > 0:
        tactical_notes.append(f"含 {flying_count} 个空中单位，高台需配防空快狙朝向航线")
    if high_def_count > 0:
        tactical_notes.append(f"含 {high_def_count} 个高甲敌人，需配置术师提供法术输出")
    if arts_enemy_count > 0:
        tactical_notes.append(f"含 {arts_enemy_count} 个法术攻击敌人，需及时下医疗保护前排")
    dedup_notes = list(dict.fromkeys(n for n in tactical_notes if n))[:6]

    result: dict[str, Any] = {
        "stage_id": stage_meta["stage_id"],
        "level_id": stage_meta["level_id"],
        "width": width,
        "height": height,
        "initial_cost": int(options.get("initialCost", 10) or 10),
        "character_limit": int(options.get("characterLimit", 8) or 8),
        "max_life": max_life,
        "has_hole": has_hole,
        "enemy_count": enemy_count,
        "has_flying": flying_count > 0,
        "flying_count": flying_count,
        "high_def_count": high_def_count,
        "arts_enemy_count": arts_enemy_count,
        "terrain": terrain,
        "predefined_placed": predefined_placed,
        "predefined_cards": predefined_cards,
        "routes": routes_out,
    }
    if crate_tiles:
        result["crate_tiles"] = crate_tiles
    if token_cards:
        result["token_cards"] = token_cards
    if map_devices:
        result["map_devices"] = map_devices
    if special_tiles:
        result["special_tiles"] = special_tiles
    if wave_kill_milestones:
        result["wave_kill_milestones"] = wave_kill_milestones
    if dedup_notes:
        result["tactical_notes"] = dedup_notes
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Build offline range_table_compact.json and stage_routes_compact.json")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    data_dir: Path = args.data_dir.resolve()
    stages_compact: dict[str, dict[str, Any]] = json.loads((data_dir / "stages_compact.json").read_text(encoding="utf-8"))
    operators_compact: dict[str, dict[str, Any]] = json.loads((data_dir / "operators_compact.json").read_text(encoding="utf-8"))
    enemies_compact: dict[str, dict[str, Any]] = json.loads((data_dir / "enemies_compact.json").read_text(encoding="utf-8"))

    op_id_to_name = {
        str(v["id"]): name
        for name, v in operators_compact.items()
        if isinstance(v, dict) and v.get("id")
    }

    print("1/4 Fetching range_table.json ...")
    raw_ranges = _fetch_json(f"{GAMEDATA_BASE}/excel/range_table.json")
    range_compact: dict[str, list[list[int]]] = {}
    for rid, entry in raw_ranges.items():
        grids = (entry or {}).get("grids") or []
        # Raw range_table uses +row = Up (bottom-up); convert to top-down [dcol, -drow] for Right-facing
        offsets = sorted(
            ([int(g["col"]), -int(g["row"])] for g in grids if isinstance(g, dict)),
            key=lambda p: (p[0], p[1]),
        )
        range_compact[str(rid)] = offsets

    rt_path = data_dir / "range_table_compact.json"
    rt_path.write_text(json.dumps(range_compact, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"    Saved {rt_path} ({len(range_compact)} ranges, {rt_path.stat().st_size / 1024:.1f} KB)")

    print("2/4 Fetching stage_table.json, character_table.json, skill_table.json ...")
    raw_stage_table = _fetch_json(f"{GAMEDATA_BASE}/excel/stage_table.json")
    raw_char_table = _fetch_json(f"{GAMEDATA_BASE}/excel/character_table.json")
    raw_skill_table = _fetch_json(f"{GAMEDATA_BASE}/excel/skill_table.json")
    mechanics_compact, stage_descs = _build_mechanics_compact(raw_stage_table, raw_char_table, raw_skill_table)
    mech_path = data_dir / "mechanics_compact.json"
    mech_path.write_text(json.dumps(mechanics_compact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"    Saved {mech_path} ({len(mechanics_compact['tiles'])} tiles, "
        f"{len(mechanics_compact['devices'])} devices, {mech_path.stat().st_size / 1024:.1f} KB)"
    )

    raw_stages = raw_stage_table.get("stages") or {}
    raw_id_to_code = {
        str(sid): str(sdata.get("code") or sid)
        for sid, sdata in raw_stages.items()
        if isinstance(sdata, dict)
    }
    rev_deps = {
        str(sid): [
            str(u.get("stageId") or "")
            for u in (sdata.get("unlockCondition") or [])
            if isinstance(u, dict) and u.get("stageId")
        ]
        for sid, sdata in raw_stages.items()
        if isinstance(sdata, dict)
    }
    req_for_main: set[str] = set()
    stack = [
        str(sid)
        for sid, sdata in raw_stages.items()
        if isinstance(sdata, dict) and str(sid).startswith("main_") and not str(sid).endswith("#f#")
    ]
    while stack:
        cur_sid = stack.pop()
        for dep in rev_deps.get(cur_sid, ()):
            if dep and dep not in req_for_main:
                req_for_main.add(dep)
                stack.append(dep)

    desc_updated = 0
    unlock_updated = 0
    for code, meta in stages_compact.items():
        sid = str(meta.get("stage_id") or "")
        desc = stage_descs.get(sid, "")
        if desc and meta.get("description") != desc:
            meta["description"] = desc
            desc_updated += 1
        sdata = raw_stages.get(sid)
        if isinstance(sdata, dict):
            ucs = [
                raw_id_to_code.get(str(u.get("stageId") or ""), str(u.get("stageId") or ""))
                for u in (sdata.get("unlockCondition") or [])
                if isinstance(u, dict) and u.get("stageId")
            ]
            ucs = [c for c in ucs if c]
            if ucs and meta.get("unlock_stages") != ucs:
                meta["unlock_stages"] = ucs
                unlock_updated += 1
            if sid.startswith("sub_"):
                is_mand = (sid in req_for_main) or (sdata.get("stageType") == "MAIN")
                if meta.get("is_mandatory_sub") != bool(is_mand):
                    meta["is_mandatory_sub"] = bool(is_mand)
                    unlock_updated += 1
    if desc_updated or unlock_updated:
        (data_dir / "stages_compact.json").write_text(
            json.dumps(stages_compact, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        print(
            f"    Enriched {data_dir / 'stages_compact.json'} "
            f"(descriptions={desc_updated}, unlock_meta={unlock_updated})"
        )

    print("3/4 Fetching enemy_database.json ...")
    raw_enemy_db = _fetch_json(f"{GAMEDATA_BASE}/levels/enemydata/enemy_database.json")
    enemy_db = _build_enemy_index(raw_enemy_db, enemies_compact)
    print(f"    Loaded {len(enemy_db)} enemies")

    targets = [
        (code, meta)
        for code, meta in stages_compact.items()
        if not meta.get("is_story_only")
        and meta.get("level_id")
        and (meta.get("stage_type") in ("MAIN", "SUB", "DAILY", "GUIDE") or code.upper().startswith("TR-"))
    ]
    print(f"4/4 Fetching {len(targets)} playable MAIN/SUB/DAILY/TR level JSONs (workers={args.workers}) ...")

    def _fetch_one(code: str, meta: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str | None]:
        level_rel = str(meta["level_id"]).lower()
        url = f"{GAMEDATA_BASE}/levels/{level_rel}.json"
        try:
            doc = _fetch_json(url)
            sdesc = stage_descs.get(str(meta.get("stage_id") or ""), str(meta.get("description") or ""))
            entry = _process_level_doc(
                code,
                meta,
                doc,
                op_id_to_name,
                enemy_db,
                enemies_compact,
                mechanics=mechanics_compact,
                stage_description=sdesc,
            )
            return code, entry, None
        except Exception as exc:
            return code, None, str(exc)

    stage_routes: dict[str, dict[str, Any]] = {}
    errors: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_fetch_one, code, meta) for code, meta in targets]
        for fut in as_completed(futs):
            code, entry, err = fut.result()
            if entry is not None:
                stage_routes[code] = entry
            elif err:
                errors.append((code, err))

    # Deterministic key ordering matching stages_compact
    ordered_routes = {
        code: stage_routes[code]
        for code in stages_compact
        if code in stage_routes
    }
    sr_path = data_dir / "stage_routes_compact.json"
    sr_path.write_text(json.dumps(ordered_routes, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(
        f"    Saved {sr_path} ({len(ordered_routes)}/{len(targets)} stages, "
        f"{sr_path.stat().st_size / 1024:.1f} KB, errors={len(errors)})"
    )
    if errors:
        print("    Sample fetch errors (first 10):", errors[:10])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

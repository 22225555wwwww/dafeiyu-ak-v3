#!/usr/bin/env python3
"""Enrich offline data/{operators,stages}_compact.json from MAA resource JSONs.

Usage:
    python scripts/enrich_gamedata_from_maa.py --maa-resource-dir /path/to/maa/resource
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ak_v3.persistence import atomic_write_bytes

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
_DROP_PRIORITY: dict[str, int] = {
    "NORMAL_DROP": 0,
    "SPECIAL_DROP": 1,
    "EXTRA_DROP": 2,
    "FURNITURE": 3,
}


def _describe_range(cells: list[list[int]] | None) -> str:
    if not isinstance(cells, list) or not cells:
        return ""
    xs = [int(c[0]) for c in cells if isinstance(c, (list, tuple)) and len(c) >= 2]
    ys = [int(c[1]) for c in cells if isinstance(c, (list, tuple)) and len(c) >= 2]
    if not xs or not ys:
        return ""
    forward = max(xs)
    backward = min(xs)
    span_w = max(ys) - min(ys) + 1
    parts: list[str] = []
    if forward > 0:
        parts.append(f"前{forward}格")
    elif forward == 0 and backward == 0:
        parts.append("自身格")
    if backward < 0:
        parts.append(f"后{abs(backward)}格")
    if span_w > 1:
        parts.append(f"宽{span_w}格")
    shape = "×".join(parts) if parts else f"长{max(xs) - min(xs) + 1}格"
    return f"{shape}({len(cells)}格)"


def _format_range_brief(range_ids: list[str], ranges_map: dict[str, Any]) -> str:
    clean_ids = [str(rid).strip() for rid in range_ids if str(rid).strip()]
    if not clean_ids:
        return ""
    e0_desc = _describe_range(ranges_map.get(clean_ids[0]))
    max_desc = _describe_range(ranges_map.get(clean_ids[-1]))
    if not e0_desc:
        return max_desc
    if max_desc and max_desc != e0_desc:
        return f"初始{e0_desc}→高阶{max_desc}"
    return e0_desc


def enrich_gamedata(data_dir: Path, maa_resource_dir: Path) -> tuple[int, int]:
    """Enrich ``operators_compact.json`` and ``stages_compact.json`` in-place."""
    op_path = data_dir / "operators_compact.json"
    st_path = data_dir / "stages_compact.json"

    operators: dict[str, dict[str, Any]] = json.loads(op_path.read_text(encoding="utf-8-sig"))
    stages: dict[str, dict[str, Any]] = json.loads(st_path.read_text(encoding="utf-8-sig"))
    battle_data: dict[str, Any] = json.loads((maa_resource_dir / "battle_data.json").read_text(encoding="utf-8-sig"))
    maa_stages: list[dict[str, Any]] = json.loads((maa_resource_dir / "stages.json").read_text(encoding="utf-8-sig"))
    item_index: dict[str, Any] = json.loads((maa_resource_dir / "item_index.json").read_text(encoding="utf-8-sig"))

    bd_chars = battle_data.get("chars") or {}
    bd_ranges = battle_data.get("ranges") or {}
    by_char_id = {cid: row for cid, row in bd_chars.items() if isinstance(row, dict)}
    by_name = {
        str(row.get("name") or "").strip(): (cid, row)
        for cid, row in bd_chars.items()
        if isinstance(row, dict) and str(row.get("name") or "").strip()
    }

    op_updated = 0
    for op_name, op in operators.items():
        prof = str(op.get("profession") or "").strip()
        cid = str(op.get("id") or "").strip()
        matched = by_char_id.get(cid)
        if matched is None and op_name in by_name:
            matched = by_name[op_name][1]
        maa_role = _PROFESSION_TO_MAA_ROLE.get(prof, "")
        if not maa_role and matched is not None:
            raw_prof = str(matched.get("profession") or "").strip().upper()
            maa_role = {
                "PIONEER": "Pioneer",
                "WARRIOR": "Warrior",
                "TANK": "Tank",
                "SNIPER": "Sniper",
                "CASTER": "Caster",
                "MEDIC": "Medic",
                "SUPPORT": "Support",
                "SPECIAL": "Special",
            }.get(raw_prof, "")
        if maa_role:
            op["maa_role"] = maa_role
        if matched is not None:
            rids = [str(r) for r in (matched.get("rangeId") or []) if str(r).strip()]
            if rids:
                op["range_ids"] = rids
                brief = _format_range_brief(rids, bd_ranges)
                if brief:
                    op["range_brief"] = brief
        op_updated += 1

    maa_by_code = {
        str(row.get("code") or "").strip(): row
        for row in maa_stages
        if isinstance(row, dict) and str(row.get("code") or "").strip()
    }
    st_matched = 0
    for code, st in stages.items():
        st_code = str(st.get("code") or code).strip()
        maa_row = maa_by_code.get(st_code)
        is_supported = maa_row is not None
        st["maa_nav_supported"] = is_supported
        if maa_row is not None:
            st_matched += 1
            raw_drops = [d for d in (maa_row.get("dropInfos") or []) if isinstance(d, dict) and d.get("itemId")]
            raw_drops.sort(key=lambda d: _DROP_PRIORITY.get(str(d.get("dropType") or ""), 9))
            drops: list[str] = []
            for d in raw_drops:
                iid = str(d["itemId"]).strip()
                meta = item_index.get(iid) if isinstance(item_index.get(iid), dict) else {}
                item_name = str(meta.get("name") or "").strip()
                if item_name and item_name not in drops:
                    drops.append(item_name)
                if len(drops) >= 6:
                    break
            if drops:
                st["drops"] = drops
            else:
                st.pop("drops", None)
        else:
            st.pop("drops", None)

    atomic_write_bytes(
        op_path,
        json.dumps(operators, ensure_ascii=False, indent=2).encode("utf-8"),
        save_backup=False,
    )
    atomic_write_bytes(
        st_path,
        json.dumps(stages, ensure_ascii=False, indent=2).encode("utf-8"),
        save_backup=False,
    )
    return op_updated, st_matched


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich compact gamedata JSONs from MAA resources.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--maa-resource-dir", type=Path, required=True)
    args = parser.parse_args()
    op_cnt, st_cnt = enrich_gamedata(args.data_dir.resolve(), args.maa_resource_dir.resolve())
    print(f"Enriched {op_cnt} operators and {st_cnt} MAA-nav-supported stages in {args.data_dir}")


if __name__ == "__main__":
    main()

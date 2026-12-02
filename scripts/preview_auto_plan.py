#!/usr/bin/env python3
"""Offline CLI preview for TacticalAutoPlanner across requested stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ak_v3.engines.auto_planner import TacticalAutoPlanner, render_ascii_plan
from ak_v3.gamedata import GameDataIndex


def main() -> int:
    parser = argparse.ArgumentParser(description="Preview offline tactical auto-planner ASCII maps")
    parser.add_argument("--stages", nargs="+", default=["1-3", "1-4", "1-5", "TR-7"])
    parser.add_argument(
        "--box",
        type=Path,
        default=REPO_ROOT / "tests" / "fixtures" / "dafeiyu_box_18.json",
    )
    parser.add_argument(
        "--tile-pos-dir",
        type=Path,
        default=REPO_ROOT / "tests" / "fixtures" / "tile_pos",
    )
    parser.add_argument("--all-variants", action="store_true")
    args = parser.parse_args()

    gd = GameDataIndex(REPO_ROOT / "data", tile_pos_dir=args.tile_pos_dir)
    box_ops = json.loads(args.box.read_text(encoding="utf-8"))
    planner = TacticalAutoPlanner(gd)

    for code in args.stages:
        variants = planner.generate_variants(code, box_ops)
        print(render_ascii_plan(variants[0]))
        if args.all_variants:
            for alt in variants[1:]:
                print()
                print(render_ascii_plan(alt))
        else:
            print("其余策略方案摘要:")
            for alt in variants[1:]:
                ops_str = " -> ".join(f"{d.name}@{list(d.location)}{d.direction[0]}" for d in alt.placements)
                print(
                    f"  * {alt.variant_label} ({alt.solve_ms:.2f} ms | "
                    f"封堵={alt.diagnostics['walk_routes_blocked']}/{alt.diagnostics['walk_routes_total']} "
                    f"空路={alt.diagnostics['fly_routes_covered']}/{alt.diagnostics['fly_routes_total']} "
                    f"奶={alt.diagnostics['blockers_healed']}/{alt.diagnostics['blockers_total']}): {ops_str}"
                )
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

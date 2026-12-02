#!/usr/bin/env python3
"""Build MIT-clean official precision tables from pinned Kengxxiao/ArknightsGameData.

Outputs (written atomically only after all schema & invariant gates pass):
  - data/items_compact.json
  - data/progression_rules_compact.json
  - data/manifest.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data"
GITHUB_REPO = "Kengxxiao/ArknightsGameData"

_CURRENCY_KEYS: dict[str, str] = {
    "4001": "lmd",
    "4002": "originite",
    "4003": "orundum",
    "4004": "green_cert",
    "4005": "yellow_cert",
    "4006": "red_cert",
    "7001": "recruit_permit",
    "7002": "expedite_plan",
    "7003": "permit_single",
    "7004": "permit_ten",
}

_EXP_CARD_VALUES: dict[str, int] = {
    "2001": 200,
    "2002": 400,
    "2003": 1000,
    "2004": 2000,
}

_TRAINING_ITEM_TYPES: frozenset[str] = frozenset(
    {
        "VOUCHER_ELITE_II_4",
        "VOUCHER_ELITE_II_5",
        "VOUCHER_ELITE_II_6",
        "VOUCHER_LEVELMAX_4",
        "VOUCHER_LEVELMAX_5",
        "VOUCHER_LEVELMAX_6",
        "VOUCHER_SKILL_SPECIALLEVELMAX_4",
        "VOUCHER_SKILL_SPECIALLEVELMAX_5",
        "VOUCHER_SKILL_SPECIALLEVELMAX_6",
    }
)

# Hypergryph leaves base playerApMap (82..135) in gamedata_const.json while live servers
# apply global AP-cap patch offsets (+45 in Oct 2024; +75 in 2025/2026 CN -> Lv.3=161, Lv.120=210).
_KNOWN_AP_OFFSETS: tuple[int, ...] = (0, 45, 75)
_SERVER_DEFAULT_AP_OFFSET: dict[str, int] = {
    "CN_Official": 75,
    "CN_Bilibili": 75,
    "TW": 45,
    "JP": 45,
    "KR": 45,
    "EN": 45,
}


def _fetch_json(url: str, *, timeout: int = 30) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "dafeiyu-ak-v3/kb-builder"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def resolve_commit_sha(branch_or_sha: str) -> str:
    clean = str(branch_or_sha or "master").strip() or "master"
    if len(clean) == 40 and all(c in "0123456789abcdefABCDEF" for c in clean):
        return clean.lower()
    url = f"https://api.github.com/repos/{GITHUB_REPO}/commits/{clean}"
    payload = _fetch_json(url, timeout=20)
    sha = str((payload or {}).get("sha") or "").strip().lower()
    if len(sha) != 40:
        raise RuntimeError(f"Failed to resolve full commit SHA for {clean!r}: got {sha!r}")
    return sha


def build_items_compact(raw_item_table: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw_items = raw_item_table.get("items")
    if not isinstance(raw_items, dict) or len(raw_items) < 500:
        raise ValueError(f"Invalid item_table.json: expected >= 500 items, got {type(raw_items).__name__}")

    compact: dict[str, dict[str, Any]] = {}
    for item_id, row in sorted(raw_items.items()):
        if not isinstance(row, dict):
            continue
        iid = str(row.get("itemId") or item_id).strip()
        name = str(row.get("name") or "").strip()
        if not iid or not name:
            continue
        item_type = str(row.get("itemType") or "").strip()
        classify_type = str(row.get("classifyType") or "").strip()
        rarity_raw = str(row.get("rarity") or "").strip()
        rarity = 1
        if rarity_raw.startswith("TIER_"):
            try:
                rarity = int(rarity_raw.split("_", 1)[1])
            except ValueError:
                rarity = 1
        try:
            sort_id = int(row.get("sortId") or 0)
        except (TypeError, ValueError):
            sort_id = 0

        is_training = item_type in _TRAINING_ITEM_TYPES or ("特训邀请函" in name or "特训装置" in name)
        is_selector = (item_type == "VOUCHER_PICK") and not is_training
        is_potion = item_type == "AP_SUPPLY"

        compact[iid] = {
            "id": iid,
            "name": name,
            "classify_type": classify_type,
            "item_type": item_type,
            "rarity": rarity,
            "sort_id": sort_id,
            "exp_value": _EXP_CARD_VALUES.get(iid, 0),
            "currency_key": _CURRENCY_KEYS.get(iid, ""),
            "is_selector_ticket": bool(is_selector),
            "is_training_voucher": bool(is_training),
            "is_sanity_potion": bool(is_potion),
        }

    # Gate checks on critical items
    required = {
        "4001": "龙门币",
        "4002": "至纯源石",
        "4003": "合成玉",
        "2001": "基础作战记录",
        "2004": "高级作战记录",
        "7003": "寻访凭证",
        "7004": "十连寻访凭证",
        "30021": "代糖",
    }
    for req_id, req_name in required.items():
        if req_id not in compact or compact[req_id]["name"] != req_name:
            raise ValueError(f"Gate failed for item {req_id!r}: {compact.get(req_id)!r}")
    if any(row["is_selector_ticket"] for row in compact.values() if row["is_training_voucher"]):
        raise ValueError("Gate failed: training voucher misclassified as operator selector ticket")
    return compact


def build_progression_rules_compact(raw_const: dict[str, Any]) -> dict[str, Any]:
    ap_map = [int(x) for x in (raw_const.get("playerApMap") or [])]
    exp_map = [int(x) for x in (raw_const.get("playerExpMap") or [])]
    max_level = [[int(lv) for lv in row] for row in (raw_const.get("maxLevel") or [])]
    char_exp_map = [[int(x) for x in row] for row in (raw_const.get("characterExpMap") or [])]
    char_gold_map = [[int(x) for x in row] for row in (raw_const.get("characterUpgradeCostMap") or [])]
    evolve_gold_cost = [[int(x) for x in row] for row in (raw_const.get("evolveGoldCost") or [])]

    if len(ap_map) < 120 or ap_map[0] != 82 or max(ap_map) < 135:
        raise ValueError(f"Gate failed for playerApMap: len={len(ap_map)}, head={ap_map[:5]}")
    if len(max_level) != 6 or len(char_exp_map) < 3 or len(char_gold_map) < 3 or len(evolve_gold_cost) != 6:
        raise ValueError("Gate failed: progression table dimensions mismatch official 6-rarity layout")
    if evolve_gold_cost[5][0] != 30000 or evolve_gold_cost[5][1] != 180000:
        raise ValueError(f"Gate failed for 6★ promotion cost: {evolve_gold_cost[5]!r}")

    return {
        "player_ap_map": ap_map,
        "player_exp_map": exp_map,
        "max_level": max_level,
        "character_exp_map": char_exp_map,
        "character_upgrade_cost_map": char_gold_map,
        "evolve_gold_cost": evolve_gold_cost,
        "ap_recovery_seconds": 360,
        "known_ap_offsets": list(_KNOWN_AP_OFFSETS),
        "server_default_ap_offset": dict(_SERVER_DEFAULT_AP_OFFSET),
        "valid_ap_max_values": sorted({x + off for x in ap_map for off in _KNOWN_AP_OFFSETS}),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(data_dir: Path, *, source_commit: str, generated_at: str) -> dict[str, Any]:
    files_meta: dict[str, dict[str, Any]] = {}
    for path in sorted(data_dir.glob("*_compact.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            if path.name == "mechanics_compact.json":
                count = len(payload.get("tiles") or {}) + len(payload.get("devices") or {})
            else:
                count = len(payload)
        elif isinstance(payload, list):
            count = len(payload)
        else:
            count = 0
        files_meta[path.name] = {
            "sha256": _sha256_file(path),
            "bytes": path.stat().st_size,
            "entry_count": count,
        }
    return {
        "schema_version": 1,
        "license_compliance": "MIT-clean (derived exclusively from ArknightsGameData; zero MaaResource redistribution)",
        "source_repo": GITHUB_REPO,
        "source_commit": source_commit,
        "generated_at": generated_at,
        "files": files_meta,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build precision Arknights GameData tables with integrity gates.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--ref", default="master", help="Git branch or 40-char commit SHA on Kengxxiao/ArknightsGameData")
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    commit_sha = resolve_commit_sha(args.ref)
    base_url = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{commit_sha}/zh_CN/gamedata/excel"

    raw_items = _fetch_json(f"{base_url}/item_table.json", timeout=45)
    raw_const = _fetch_json(f"{base_url}/gamedata_const.json", timeout=30)

    items_compact = build_items_compact(raw_items)
    rules_compact = build_progression_rules_compact(raw_const)

    with tempfile.TemporaryDirectory(prefix="ak_precision_") as tmp:
        tmp_dir = Path(tmp)
        for existing in data_dir.glob("*_compact.json"):
            shutil.copy2(existing, tmp_dir / existing.name)

        (tmp_dir / "items_compact.json").write_text(
            json.dumps(items_compact, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        (tmp_dir / "progression_rules_compact.json").write_text(
            json.dumps(rules_compact, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        manifest = build_manifest(
            tmp_dir,
            source_commit=commit_sha,
            generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        (tmp_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        # Atomic move into target data_dir
        for target_name in ("items_compact.json", "progression_rules_compact.json", "manifest.json"):
            dst = data_dir / target_name
            tmp_dst = data_dir / f".{target_name}.tmp"
            shutil.copy2(tmp_dir / target_name, tmp_dst)
            os.replace(tmp_dst, dst)

    print(
        f"Built precision tables @ {commit_sha[:12]}: "
        f"items={len(items_compact)}, ap_levels={len(rules_compact['player_ap_map'])}, "
        f"ap_range={rules_compact['player_ap_map'][0]}..{max(rules_compact['player_ap_map'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

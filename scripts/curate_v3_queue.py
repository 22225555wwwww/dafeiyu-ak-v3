#!/usr/bin/env python3
"""Curate a stratified, visually diverse V3 annotation queue from M4 passive frames."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ak_v3.dataset.pipeline import (
    _iter_raw_items,
    _thumb_gray,
    load_latest_annotations,
    render_gridded_image,
)
from ak_v3.perception.hud import BattleHUDParser
from ak_v3.perception.ocr import PPOCREngine
from ak_v3.perception.openvino_ui import OpenVINOUIEngine

PRIORITY_SOURCES = frozenset({"fast_levelup", "maa_copilot_post", "maa_stage_detail"})
INTERACTION_SOURCES = frozenset({"ui_observe", "ui_act"})

TIER_QUOTAS: list[list[tuple[str, int]]] = [
    [
        ("OPERATOR_LEVELUP", 16),
        ("VICTORY_3STAR", 16),
        ("VICTORY_SUB3", 12),
        ("RECRUIT", 14),
        ("BASE_OVERVIEW", 14),
        ("NON_GAME", 10),
    ],
    [
        ("HOME", 12),
        ("STAGE_DETAIL", 12),
        ("STAGE_MAP", 12),
        ("TERMINAL_MAIN", 10),
        ("GACHA_SHOP", 10),
        ("DEPOT", 8),
        ("OPERATOR_DETAIL", 10),
        ("DIALOGUE_STORY", 8),
        ("SPLASH_LOADING", 8),
        ("SUPPORT_SELECT", 8),
    ],
    [
        ("BATTLE_RUNNING", 12),
        ("TUTORIAL_GUIDE", 10),
        ("SQUAD_PREP", 6),
        ("MISSION_LIST", 6),
        ("DEFEAT_REFUND", 6),
        ("POPUP_MODAL", 8),
    ],
]

_HOME_TOKENS = (
    "作战",
    "终端",
    "采购中心",
    "编队",
    "干员",
    "公开招募",
    "干员寻访",
    "任务",
    "基建",
    "仓库",
)


def _priority_key(item: dict[str, Any]) -> tuple[int, int, int, int, str, str]:
    src = str(item.get("source") or "")
    has_ocr = bool(item.get("ocr_lines"))
    has_stage = bool(item.get("stage_code"))
    return (
        0 if src in PRIORITY_SOURCES else 1,
        0 if has_ocr else 1,
        0 if src in INTERACTION_SOURCES else 1,
        0 if has_stage else 1,
        str(item.get("timestamp") or ""),
        str(item.get("id") or ""),
    )


def _classify_bucket(
    item: dict[str, Any],
    img_bgr: np.ndarray,
    v2_scene: str,
    v2_conf: float,
    hud: BattleHUDParser,
) -> str:
    ocr_lines = [str(x).strip() for x in (item.get("ocr_lines") or ()) if str(x).strip()]
    joined = " ".join(ocr_lines)
    hint = str(item.get("scene_hint") or "").strip()
    src = str(item.get("source") or "").strip()
    stage_code = str(item.get("stage_code") or "").strip()

    if (
        src == "fast_levelup"
        or hint == "OPERATOR_LEVELUP"
        or re.search(r"作战记录|初级作战记录|中级作战记录|高级作战记录|基础作战记录|经验.*升级|确认升级", joined)
    ) and not re.search(r"行动结束|理智自然恢复上限", joined):
        return "OPERATOR_LEVELUP"

    if re.search(r"行动结束|常规掉落|首次掉落|全员未撤退|信任度", joined) and not re.search(
        r"任务失败|行动失败", joined
    ):
        stars = hud.detect_settlement_stars(img_bgr)
        if stars == 3:
            return "VICTORY_3STAR"
        if stars in (1, 2):
            return "VICTORY_SUB3"
        if re.search(r"等级提升|理智自然恢复上限|代理指挥阵容", joined):
            return "POPUP_MODAL"
        return "VICTORY_3STAR" if "全员未撤退" in joined else "VICTORY_SUB3"

    if hint in {"DEFEAT_REFUND", "defeat"} or re.search(r"行动失败|任务失败|MISSION\s*FAILED|理智返还", joined, re.I):
        return "DEFEAT_REFUND"

    if re.search(r"公开招募|招聘许可|立即招募|加急许可|招募预算|职业需求", joined):
        return "RECRUIT"

    if re.search(r"控制中枢|贸易站|制造站|发电站|会客室|加工站|进驻总览|罗德岛基建|基建副手|宿舍", joined):
        return "BASE_OVERVIEW"

    home_hits = sum(1 for tok in _HOME_TOKENS if tok in joined)
    if home_hits >= 2 and not re.search(r"可露希尔推荐|凭证交易所|信用交易所|源石交易所", joined):
        return "HOME"

    if "主题曲" in joined and re.search(r"资源收集|剿灭作战|插曲|别传|集成战略|常态事务", joined):
        return "TERMINAL_MAIN"

    if "开始行动" in joined and re.search(r"代理指挥|消耗理智|推荐平均等级|常规掉落|敌方情报", joined):
        return "STAGE_DETAIL"

    if (
        re.search(r"主题曲|资源收集|黑暗时代|邪恶轩然|TR-8|LS-1|LS-2|CE-2|1-5|1-6", joined)
        and "开始行动" not in joined
        and "作战记录" not in joined
    ):
        return "STAGE_MAP"

    if re.search(r"采购中心|信用交易所|凭证交易所|家具商店|源石交易所|可露希尔推荐|组合包|寻访凭证", joined):
        return "GACHA_SHOP"

    if "仓库" in joined and re.search(r"养成材料|消耗品|基础材料|芯片", joined):
        return "DEPOT"

    if re.search(r"精英|信赖|潜能|天赋", joined) and not re.search(r"排序|筛选|作战记录", joined):
        return "OPERATOR_DETAIL"

    if re.search(r"助战干员|刷新列表|好友助战", joined):
        return "SUPPORT_SELECT"

    if "快捷编队" in joined or ("开始行动" in joined and "助战" in joined):
        return "SQUAD_PREP"

    if re.search(r"日常任务|周常任务|主线任务|见习任务|全部领取", joined):
        return "MISSION_LIST"

    if hint == "TUTORIAL_GUIDE" or re.search(r"可露希尔|障碍物|拖动|部署方向|教程", joined):
        return "TUTORIAL_GUIDE"

    if hint == "SPLASH_LOADING" or re.search(r"开始唤醒|服务器目前暂未开放|鹰角网络|账号管理|LOADING", joined, re.I):
        return "SPLASH_LOADING"

    if v2_scene == "DIALOGUE_STORY" or (re.search(r"跳过|\bSKIP\b", joined, re.I) and len(joined) >= 6):
        return "DIALOGUE_STORY"

    ak_tokens = re.search(r"理智|龙门币|合成玉|源石|罗德岛|干员|作战|基建|招募|采购|明日方舟|行动|编队", joined)
    if v2_scene == "NON_GAME" or (len(joined) >= 3 and not ak_tokens and re.search(r"Android|设置|应用|桌面|Chrome|Play|系统|Redroid|Files", joined, re.I)):
        return "NON_GAME"

    if v2_scene == "BATTLE_RUNNING" or (stage_code and src == "maa_bg"):
        return "BATTLE_RUNNING"

    if hint in {"POPUP_MODAL", "modal_obstructed"} or re.search(
        r"获得物资|是否跳过|是否确认退出|代理指挥阵容|等级提升|理智自然恢复上限|签到|公告", joined
    ):
        return "POPUP_MODAL"

    if v2_conf < 0.72 or not v2_scene:
        return "UNCERTAIN_LOW_CONF"
    return v2_scene


def _farthest_point_pick(
    candidates: list[dict[str, Any]],
    k: int,
    *,
    prefer_diverse_stage: bool = False,
) -> list[dict[str, Any]]:
    if k <= 0 or not candidates:
        return []
    if len(candidates) <= k:
        return list(candidates)

    chosen: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()
    chosen_thumbs: list[np.ndarray] = []

    if prefer_diverse_stage:
        seen_stages: set[str] = set()
        for c in candidates:
            sc = str(c.get("stage_code") or "").strip()
            if sc and sc not in seen_stages:
                seen_stages.add(sc)
                chosen.append(c)
                chosen_ids.add(c["id"])
                chosen_thumbs.append(c["_thumb"])
                if len(chosen) >= k:
                    return chosen

    if not chosen:
        first = candidates[0]
        chosen.append(first)
        chosen_ids.add(first["id"])
        chosen_thumbs.append(first["_thumb"])

    remaining = [c for c in candidates if c["id"] not in chosen_ids]
    while len(chosen) < k and remaining:
        stack = np.stack(chosen_thumbs, axis=0)
        best_idx = 0
        best_dist = -1.0
        for idx, cand in enumerate(remaining):
            t = cand["_thumb"]
            dist = float(np.abs(stack - t[None, ...]).mean(axis=(1, 2)).min())
            # Slight bonus for rich metadata / unseen stage_code
            if cand.get("ocr_lines"):
                dist += 0.35
            if prefer_diverse_stage and cand.get("stage_code") and cand["stage_code"] not in {x.get("stage_code") for x in chosen}:
                dist += 2.0
            if dist > best_dist:
                best_dist = dist
                best_idx = idx
        picked = remaining.pop(best_idx)
        chosen.append(picked)
        chosen_thumbs.append(picked["_thumb"])
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description="Stratified active-learning curation for ak_ui_v3")
    parser.add_argument("--dataset-root", type=Path, default=REPO_ROOT / "datasets")
    parser.add_argument("--max-items", type=int, default=160)
    parser.add_argument("--dedup-mad", type=float, default=6.5)
    parser.add_argument("--shard-size", type=int, default=10)
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    existing = load_latest_annotations(root)
    existing_ids = set(existing.keys())

    kept_thumbs: list[np.ndarray] = []
    for row in existing.values():
        if str(row.get("status") or "").strip().lower() == "discarded":
            continue
        rel = str(row.get("image_path") or "").strip()
        if rel and (root / rel).is_file():
            th = _thumb_gray(root / rel)
            if th is not None:
                kept_thumbs.append(th)

    raw_items = [item for item in _iter_raw_items(root) if item["id"] not in existing_ids]
    raw_items.sort(key=_priority_key)
    print(f"[curate] existing={len(existing_ids)} (active_thumbs={len(kept_thumbs)}), raw_unlabeled={len(raw_items)}", flush=True)

    deduped: list[dict[str, Any]] = []
    dark_skipped = 0
    stack: np.ndarray | None = np.stack(kept_thumbs, axis=0) if kept_thumbs else None
    new_thumbs_buf: list[np.ndarray] = []

    for item in raw_items:
        src = root / item["image_path"]
        th = _thumb_gray(src)
        if th is None:
            dark_skipped += 1
            continue
        if stack is not None:
            min_mad = float(np.abs(stack - th[None, ...]).mean(axis=(1, 2)).min())
            if min_mad < args.dedup_mad:
                continue
        if new_thumbs_buf:
            # Check newly accepted buffer before periodic stack rebuild
            min_buf = min(float(np.abs(prev - th).mean()) for prev in new_thumbs_buf)
            if min_buf < args.dedup_mad:
                continue
        item["_thumb"] = th
        item["_src_path"] = src
        deduped.append(item)
        new_thumbs_buf.append(th)
        if len(new_thumbs_buf) >= 64:
            all_th = [stack] if stack is not None else []
            all_th.append(np.stack(new_thumbs_buf, axis=0))
            stack = np.concatenate(all_th, axis=0)
            new_thumbs_buf.clear()

    print(f"[curate] after visual dedup (MAD>={args.dedup_mad}): {len(deduped)} unique frames (dark_skipped={dark_skipped})", flush=True)

    ov_engine = OpenVINOUIEngine(REPO_ROOT / "models" / "ak_ui_v1", intra_threads=2)
    ocr_engine = PPOCREngine(REPO_ROOT / "models" / "ocr", intra_threads=4)
    hud = BattleHUDParser(ocr_engine)
    assert ocr_engine.ready, "PPOCR engine not ready!"

    buckets: dict[str, list[dict[str, Any]]] = {}
    ocr_extracted = 0
    for idx, item in enumerate(deduped, 1):
        img = cv2.imread(str(item["_src_path"]), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            continue
        v2_scene, v2_conf, _ = ov_engine.classify(img) if ov_engine.cls_ready else ("", 0.0, [])
        if not item.get("ocr_lines"):
            ocr_res = ocr_engine.detect_and_recognize(img)
            item["ocr_lines"] = [str(x.get("text", "")).strip() for x in ocr_res if str(x.get("text", "")).strip()]
            ocr_extracted += 1
        bucket = _classify_bucket(item, img, v2_scene, v2_conf, hud)
        item["v2_pred_scene"] = v2_scene
        item["v2_pred_conf"] = round(float(v2_conf), 4)
        item["bucket_hint"] = bucket
        buckets.setdefault(bucket, []).append(item)
        if idx % 100 == 0 or idx == len(deduped):
            print(f"[curate] analyzed {idx}/{len(deduped)} frames (ocr_extracted={ocr_extracted})", flush=True)

    bucket_counts = Counter({k: len(v) for k, v in buckets.items()})
    print("[curate] bucket pool:", json.dumps(dict(bucket_counts.most_common()), ensure_ascii=False), flush=True)

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    def _add_picks(picks: list[dict[str, Any]]) -> None:
        for p in picks:
            if len(selected) >= args.max_items:
                break
            if p["id"] not in selected_ids:
                selected_ids.add(p["id"])
                selected.append(p)

    # Allocate Tier 1, then Tier 2, then Tier 3 up to max_items
    for tier in TIER_QUOTAS:
        if len(selected) >= args.max_items:
            break
        for bname, quota in tier:
            if len(selected) >= args.max_items:
                break
            pool = [c for c in buckets.get(bname, ()) if c["id"] not in selected_ids]
            if not pool:
                continue
            take = min(quota, args.max_items - len(selected))
            picks = _farthest_point_pick(pool, take, prefer_diverse_stage=(bname == "BATTLE_RUNNING"))
            _add_picks(picks)

    # Tier 4: cap OPERATOR_LIST at 2 and fill remaining slots with UNCERTAIN_LOW_CONF / overflow
    if len(selected) < args.max_items:
        op_pool = [c for c in buckets.get("OPERATOR_LIST", ()) if c["id"] not in selected_ids]
        _add_picks(_farthest_point_pick(op_pool, min(2, args.max_items - len(selected))))

    if len(selected) < args.max_items:
        unc_pool = [c for c in buckets.get("UNCERTAIN_LOW_CONF", ()) if c["id"] not in selected_ids]
        _add_picks(_farthest_point_pick(unc_pool, args.max_items - len(selected)))

    if len(selected) < args.max_items:
        rest_pool = [
            c
            for bname, lst in sorted(buckets.items())
            if bname != "OPERATOR_LIST"
            for c in lst
            if c["id"] not in selected_ids
        ]
        _add_picks(_farthest_point_pick(rest_pool, args.max_items - len(selected)))

    # Render clean gridded previews and emit shards
    gridded_dir = root / "work" / "gridded"
    shards_dir = root / "work" / "v3_shards"
    out_dir = root / "work" / "v3_out"
    for d in (shards_dir, out_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    gridded_dir.mkdir(parents=True, exist_ok=True)

    queue_rows: list[str] = []
    final_items: list[dict[str, Any]] = []
    for item in selected:
        src = Path(item["_src_path"])
        gridded = gridded_dir / f"{item['id']}.jpg"
        render_gridded_image(src, gridded, marks_summary=item.get("marks_summary"), draw_marks=False)
        clean = {k: v for k, v in item.items() if not k.startswith("_")}
        clean["abs_image_path"] = str(src)
        clean["gridded_path"] = str(gridded.relative_to(root))
        clean["abs_gridded_path"] = str(gridded)
        final_items.append(clean)
        queue_rows.append(json.dumps(clean, ensure_ascii=False))

    queue_path = root / "work" / "queue_v3_selected.jsonl"
    queue_path.write_text("\n".join(queue_rows) + ("\n" if queue_rows else ""), encoding="utf-8")

    shard_size = max(1, int(args.shard_size))
    for i in range(0, len(final_items), shard_size):
        chunk = final_items[i : i + shard_size]
        shard_path = shards_dir / f"shard_{i // shard_size:02d}.json"
        payload = {
            "items": [
                {
                    "id": it["id"],
                    "gridded_image": it["abs_gridded_path"],
                    "ocr_lines": list(it.get("ocr_lines") or ())[:25],
                    "stage_code": it.get("stage_code", ""),
                    "source": it.get("source", ""),
                    "bucket_hint": it.get("bucket_hint", ""),
                    "v2_pred_hint": f"{it.get('v2_pred_scene', '')} ({it.get('v2_pred_conf', 0.0):.2f})",
                }
                for it in chunk
            ]
        }
        shard_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    sel_counts = Counter(it["bucket_hint"] for it in final_items)
    n_shards = (len(final_items) + shard_size - 1) // shard_size
    print(f"[curate] SELECTED {len(final_items)} items into {n_shards} shards at {shards_dir}", flush=True)
    print("[curate] selected per bucket:", json.dumps(dict(sel_counts.most_common()), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

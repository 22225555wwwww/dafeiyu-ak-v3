"""0-Token Arknights Progression Strategist (Account Director & Resource Solver).

Replaces LLM guesswork on Arknights progression with deterministic offline logic:
- Official EXP & LMD cost tables (E0/E1, level caps, E1 promotion cost).
- Resource stage catalog (``LS-1..5``, ``CE-1..5``) with unlock prereqs & BJT 04:00 reset.
- Balanced 12-operator core squad selection with a hard ban on wasting EXP on 2★ ops.
- Closed-loop progression solver (depot scan -> newbie 6★ gacha -> deficit math ->
  LS/CE farming -> core leveling -> friend-support carry -> mainline push).
- Compact (< 900 chars) briefing generation & ``CampaignState`` milestone persistence.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone, tzinfo
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from typing import Any

from ak_v3.contracts import (
    AccountSnapshot,
    CampaignMilestone,
    CampaignState,
    DepotSnapshot,
    FriendSupportUnit,
)
from ak_v3.timeutil import local_tz, now_local

_REPO_DATA_DIR = Path(__file__).resolve().parents[2] / "data"

E0_LEVEL_CAPS: dict[int, int] = {1: 30, 2: 30, 3: 40, 4: 45, 5: 50, 6: 50}
E1_LEVEL_CAPS: dict[int, int] = {3: 55, 4: 60, 5: 70, 6: 80}
E2_LEVEL_CAPS: dict[int, int] = {4: 70, 5: 80, 6: 90}
E1_PROMOTE_LMD: dict[int, int] = {3: 10000, 4: 15000, 5: 20000, 6: 30000}
E2_PROMOTE_LMD: dict[int, int] = {4: 60000, 5: 120000, 6: 180000}

_DANGER_ELITE_RE = re.compile(r"(?:精英|E)\s*([0-9])", re.IGNORECASE)
_DANGER_LV_RE = re.compile(r"LV\.?\s*(\d+)", re.IGNORECASE)

_SERVER_UTC_OFFSET_HOURS: dict[str, int] = {
    "CN_Official": 8,
    "CN_Bilibili": 8,
    "Official": 8,
    "Bilibili": 8,
    "TW": 8,
    "JP": 9,
    "KR": 9,
    "EN": -7,
}


@lru_cache(maxsize=4)
def _load_official_rules(rules_path: str) -> dict[str, Any]:
    path = Path(rules_path)
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
    return {}


def _get_rules() -> dict[str, Any]:
    return _load_official_rules(str(_REPO_DATA_DIR / "progression_rules_compact.json"))


# Arknights role quota for balanced 12-op progression squad.
CORE_ROLE_QUOTAS: tuple[tuple[str, int], ...] = (
    ("先锋", 2),
    ("狙击", 2),
    ("术师", 2),
    ("医疗", 2),
    ("重装", 2),
    ("近卫", 1),
)

# Top carry / cornerstone / core support 6★ operators for progression prioritization.
KEY_6STAR_CORE: frozenset[str] = frozenset(
    {
        "维什戴尔",
        "逻各斯",
        "玛恩纳",
        "锏",
        "纯烬艾雅法拉",
        "缄默德克萨斯",
        "麒麟R夜刀",
        "塞雷娅",
        "黍",
        "棘刺",
        "山",
        "泥岩",
        "伊内丝",
        "风笛",
        "能天使",
        "艾雅法拉",
        "银灰",
        "煌",
        "假日威龙陈",
        "百炼嘉维尔",
        "重岳",
        "提丰",
        "妮芙",
        "乌尔比安",
        "娜仁图亚",
        "荒芜拉普兰德",
    }
)

# Curated high-ROI progression tiers beyond rarity.
KEY_5STAR_CORE: frozenset[str] = frozenset(
    {
        "阿米娅",
        "白面鸮",
        "拉普兰德",
        "德克萨斯",
        "凛冬",
        "幽灵鲨",
        "蓝毒",
        "白金",
        "赫默",
        "华法琳",
        "临光",
        "雷蛇",
        "红",
        "巫恋",
        "极境",
        "柏喙",
        "星极",
    }
)
META_LOW_STAR_CORE: frozenset[str] = frozenset(
    {
        "桃金娘",
        "芬",
        "讯使",
        "红豆",
        "克洛丝",
        "流星",
        "杰西卡",
        "松果",
        "白雪",
        "史都华德",
        "卡达",
        "远山",
        "伊桑",
        "调香师",
        "苏苏洛",
        "末药",
        "嘉维尔",
        "芙蓉",
        "安赛尔",
        "斑点",
        "古米",
        "蛇屠箱",
        "米格鲁",
        "玫兰莎",
        "慕斯",
        "芳汀",
        "砾",
        "阿消",
        "暗索",
        "梓兰",
        "炎熔",
    }
)
LOW_VALUE_EARLY_OPS: frozenset[str] = frozenset({"夜刀", "黑角", "巡林者", "杜林", "12F", "安德切尔", "香草"})


@dataclass(frozen=True, slots=True)
class ResourceStageSpec:
    code: str
    kind: str  # "LS", "CE", "SK", "CA", "AP", "PR-A".."PR-D"
    tier: int
    ap_cost: int
    expected_yield: int
    prereq_stage: str
    open_weekdays: frozenset[int]  # 0=Mon..6=Sun (Arknights 04:00 server day)


_ALL_DAYS = frozenset(range(7))
_CE_DAYS = frozenset({1, 3, 5, 6})
_SK_DAYS = frozenset({0, 2, 4, 5})
_AP_DAYS = frozenset({0, 3, 5, 6})
_CA_DAYS = frozenset({1, 2, 4, 6})
_PRA_DAYS = frozenset({0, 3, 4, 6})
_PRB_DAYS = frozenset({0, 1, 4, 5})
_PRC_DAYS = frozenset({2, 3, 5, 6})
_PRD_DAYS = frozenset({1, 2, 5, 6})

RESOURCE_STAGES: tuple[ResourceStageSpec, ...] = (
    # Battle Records (LS)
    ResourceStageSpec("LS-1", "LS", 1, 10, 1600, "0-1", _ALL_DAYS),
    ResourceStageSpec("LS-2", "LS", 2, 15, 2800, "0-10", _ALL_DAYS),
    ResourceStageSpec("LS-3", "LS", 3, 20, 4400, "1-10", _ALL_DAYS),
    ResourceStageSpec("LS-4", "LS", 4, 25, 6000, "2-7", _ALL_DAYS),
    ResourceStageSpec("LS-5", "LS", 5, 30, 7400, "2-10", _ALL_DAYS),
    ResourceStageSpec("LS-6", "LS", 6, 36, 10000, "LS-5", _ALL_DAYS),
    # LMD (CE)
    ResourceStageSpec("CE-1", "CE", 1, 10, 1700, "0-1", _CE_DAYS),
    ResourceStageSpec("CE-2", "CE", 2, 15, 2800, "0-10", _CE_DAYS),
    ResourceStageSpec("CE-3", "CE", 3, 20, 4100, "1-10", _CE_DAYS),
    ResourceStageSpec("CE-4", "CE", 4, 25, 5700, "2-7", _CE_DAYS),
    ResourceStageSpec("CE-5", "CE", 5, 30, 7500, "2-10", _CE_DAYS),
    ResourceStageSpec("CE-6", "CE", 6, 36, 10000, "CE-5", _CE_DAYS),
    # Carbon / Base Materials (SK)
    ResourceStageSpec("SK-1", "SK", 1, 10, 1, "0-1", _SK_DAYS),
    ResourceStageSpec("SK-2", "SK", 2, 15, 2, "0-10", _SK_DAYS),
    ResourceStageSpec("SK-3", "SK", 3, 20, 3, "1-10", _SK_DAYS),
    ResourceStageSpec("SK-4", "SK", 4, 25, 4, "2-7", _SK_DAYS),
    ResourceStageSpec("SK-5", "SK", 5, 30, 5, "2-10", _SK_DAYS),
    # Skill Summaries (CA)
    ResourceStageSpec("CA-1", "CA", 1, 10, 1, "0-1", _CA_DAYS),
    ResourceStageSpec("CA-2", "CA", 2, 15, 2, "0-10", _CA_DAYS),
    ResourceStageSpec("CA-3", "CA", 3, 20, 3, "1-10", _CA_DAYS),
    ResourceStageSpec("CA-4", "CA", 4, 25, 4, "2-7", _CA_DAYS),
    ResourceStageSpec("CA-5", "CA", 5, 30, 5, "2-10", _CA_DAYS),
    # Red Certificates (AP)
    ResourceStageSpec("AP-1", "AP", 1, 10, 4, "0-1", _AP_DAYS),
    ResourceStageSpec("AP-2", "AP", 2, 15, 7, "0-10", _AP_DAYS),
    ResourceStageSpec("AP-3", "AP", 3, 20, 10, "1-10", _AP_DAYS),
    ResourceStageSpec("AP-4", "AP", 4, 25, 14, "2-7", _AP_DAYS),
    ResourceStageSpec("AP-5", "AP", 5, 30, 20, "2-10", _AP_DAYS),
    # Chips (PR-A / PR-B / PR-C / PR-D)
    ResourceStageSpec("PR-A-1", "PR-A", 1, 18, 1, "1-10", _PRA_DAYS),
    ResourceStageSpec("PR-A-2", "PR-A", 2, 36, 1, "PR-A-1", _PRA_DAYS),
    ResourceStageSpec("PR-B-1", "PR-B", 1, 18, 1, "1-10", _PRB_DAYS),
    ResourceStageSpec("PR-B-2", "PR-B", 2, 36, 1, "PR-B-1", _PRB_DAYS),
    ResourceStageSpec("PR-C-1", "PR-C", 1, 18, 1, "1-10", _PRC_DAYS),
    ResourceStageSpec("PR-C-2", "PR-C", 2, 36, 1, "PR-C-1", _PRC_DAYS),
    ResourceStageSpec("PR-D-1", "PR-D", 1, 18, 1, "1-10", _PRD_DAYS),
    ResourceStageSpec("PR-D-2", "PR-D", 2, 36, 1, "PR-D-1", _PRD_DAYS),
)


def estimate_levelup_cost(rarity: int, elite: int, cur_level: int, target_level: int) -> tuple[int, int]:
    """Return exact official ``(exp_needed, lmd_needed)`` from ``progression_rules_compact.json``."""
    r = max(1, min(6, int(rarity or 3)))
    e = max(0, min(2, int(elite or 0)))
    cur = max(1, int(cur_level or 1))
    rules = _get_rules()
    max_levels = rules.get("max_level")
    exp_map = rules.get("character_exp_map")
    gold_map = rules.get("character_upgrade_cost_map")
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

    # Minimal structural fallback only if compact rules file is absent.
    cap_map = {0: E0_LEVEL_CAPS, 1: E1_LEVEL_CAPS, 2: E2_LEVEL_CAPS}.get(e, E0_LEVEL_CAPS)
    cap = cap_map.get(r, 40)
    tgt = min(cap, max(cur, int(target_level or cur)))
    if tgt <= cur:
        return 0, 0
    steps = tgt - cur
    return steps * (150 + e * 600), steps * (80 + e * 400)


def estimate_promotion_e1_cost(rarity: int) -> int:
    """Return official LMD needed for Elite 1 promotion (0 for 1★/2★)."""
    return estimate_promotion_cost(rarity, 1)


def estimate_promotion_cost(rarity: int, target_elite: int) -> int:
    """Return official LMD needed for promotion to ``target_elite`` (1 or 2)."""
    r = max(1, min(6, int(rarity or 3)))
    e = int(target_elite or 1)
    if e not in (1, 2):
        return 0
    rules = _get_rules()
    evolve_map = rules.get("evolve_gold_cost")
    if isinstance(evolve_map, list) and len(evolve_map) >= r and len(evolve_map[r - 1]) >= e:
        return max(0, int(evolve_map[r - 1][e - 1]))
    return int((E1_PROMOTE_LMD if e == 1 else E2_PROMOTE_LMD).get(r, 0))


def arknights_server_tz(server: str = "CN_Official") -> tzinfo:
    offset_h = _SERVER_UTC_OFFSET_HOURS.get(str(server or "CN_Official").strip(), 8)
    if offset_h == 8:
        return local_tz()
    return timezone(timedelta(hours=offset_h))


def arknights_server_weekday(now_dt: datetime | None = None, *, server: str = "CN_Official") -> int:
    """Return Arknights server weekday (0=Mon..6=Sun) accounting for 04:00 daily reset."""
    tz = arknights_server_tz(server)
    dt = now_dt.astimezone(tz) if now_dt is not None else datetime.now(tz)
    return (dt - timedelta(hours=4)).weekday()


def _is_infrast_unlocked(cleared_stages: Iterable[str]) -> bool:
    """Return True when Rhode Island Base (unlocked after 0-11) is available."""
    for raw in cleared_stages:
        code = str(raw or "").strip().upper()
        if code == "0-11":
            return True
        if "-" in code and code.split("-", 1)[0].isdigit():
            try:
                if int(code.split("-", 1)[0]) >= 1:
                    return True
            except ValueError:
                continue
    return False


def parse_danger_level(danger_text: str) -> int:
    """Convert stage ``danger_level`` string into unified effective level (``lv + elite*40``)."""
    raw = str(danger_text or "").strip()
    if not raw or raw == "-":
        return 0
    elite = 0
    m_e = _DANGER_ELITE_RE.search(raw)
    if m_e:
        elite = int(m_e.group(1))
    m_lv = _DANGER_LV_RE.search(raw)
    lv = int(m_lv.group(1)) if m_lv else 1
    return lv + elite * 40


def best_resource_stage(
    kind: str,
    cleared_stages: Iterable[str],
    *,
    now_dt: datetime | None = None,
    all_resources_open: bool = False,
    server: str = "CN_Official",
) -> ResourceStageSpec | None:
    """Return highest unlocked & open supply/chip resource stage for today."""
    cleared = {str(s or "").strip().upper() for s in cleared_stages if str(s or "").strip()}
    weekday = arknights_server_weekday(now_dt, server=server)
    clean_kind = str(kind or "").strip().upper()

    best: ResourceStageSpec | None = None
    for spec in RESOURCE_STAGES:
        if spec.kind != clean_kind:
            continue
        if not all_resources_open and weekday not in spec.open_weekdays:
            continue
        if spec.prereq_stage.upper() in cleared or spec.code in cleared:
            best = spec
    if best is None and clean_kind == "LS":
        return RESOURCE_STAGES[0]  # LS-1 is always open after 0-1 (or fallback early game)
    return best


@dataclass(slots=True)
class CoreSquadSummary:
    squad_names: list[str]
    core_ops: list[dict[str, Any]]
    avg_effective_level: float
    has_six_star: bool
    max_elite: int
    role_gaps: list[str]


@dataclass(slots=True)
class StrategicPlan:
    milestone_id: str
    milestone_title: str
    phase_label: str
    target_stage: str
    rationale: str
    recommended_actions: list[dict[str, Any]] = field(default_factory=list)
    deficit_summary: dict[str, Any] = field(default_factory=dict)
    core_squad_summary: dict[str, Any] = field(default_factory=dict)
    pending_user_decisions: list[str] = field(default_factory=list)
    support_mode: str = "auto"

    def to_compact_brief(self) -> dict[str, Any]:
        """Serialize a high-density, <= 900 char brief for Strategic Mode prompts."""
        brief: dict[str, Any] = {
            "milestone": self.milestone_title,
            "target_stage": self.target_stage,
            "rationale": self.rationale[:160],
            "actions": self.recommended_actions[:4],
            "squad": self.core_squad_summary,
        }
        if self.deficit_summary:
            brief["deficit"] = self.deficit_summary
        if self.pending_user_decisions:
            brief["ask_user"] = self.pending_user_decisions[:2]
        raw = json.dumps(brief, ensure_ascii=False)
        if len(raw) > 880:
            brief["rationale"] = self.rationale[:90]
            brief["actions"] = self.recommended_actions[:3]
        return brief


class ArknightsStrategist:
    """Pure offline Arknights account progression advisor & resource solver."""

    def __init__(self, gamedata: Any, memory: Any = None, guard: Any = None) -> None:
        self.gamedata = gamedata
        self.memory = memory
        self.guard = guard

    def _op_meta(self, row: dict[str, Any]) -> dict[str, Any]:
        name = str(row.get("name") or "").strip()
        gd = self.gamedata.lookup_operator(name) if (name and hasattr(self.gamedata, "lookup_operator")) else None
        rarity = int((row.get("rarity") if row.get("rarity") is not None else (gd or {}).get("rarity", 3)) or 3)
        profession = str(row.get("profession") or (gd or {}).get("profession") or "")
        sub_profession = str(row.get("sub_profession") or (gd or {}).get("sub_profession") or "")
        elite = int(row.get("elite") or 0)
        level = int(row.get("level") or 1)
        eff_lv = level + elite * 40
        tier_bonus = 0.0
        if rarity >= 6:
            tier_bonus = 140.0 if name in KEY_6STAR_CORE else 115.0
        elif rarity == 5:
            tier_bonus = 75.0 if name in KEY_5STAR_CORE else 55.0
        elif rarity == 4:
            tier_bonus = 45.0 if name in META_LOW_STAR_CORE else 32.0
        elif rarity == 3:
            tier_bonus = 30.0 if name in META_LOW_STAR_CORE else 18.0
        elif rarity <= 2:
            tier_bonus = -100.0
        if name in LOW_VALUE_EARLY_OPS:
            tier_bonus -= 20.0
        score = tier_bonus + eff_lv * 0.6
        return {
            "name": name,
            "rarity": rarity,
            "profession": profession,
            "sub_profession": sub_profession,
            "elite": elite,
            "level": level,
            "effective_level": eff_lv,
            "score": score,
        }

    def evaluate_core_squad(self, box_rows: Sequence[dict[str, Any]]) -> CoreSquadSummary:
        """Select optimal 12-operator progression core & compute role gaps / average level."""
        metas = [
            self._op_meta(row)
            for row in (box_rows or ())
            if isinstance(row, dict) and row.get("own", True) and str(row.get("name") or "").strip()
        ]
        metas.sort(key=lambda m: (-m["score"], -m["rarity"], -m["effective_level"], m["name"]))

        chosen: list[dict[str, Any]] = []
        chosen_names: set[str] = set()
        role_gaps: list[str] = []

        preferred_sub_groups: dict[str, tuple[tuple[str, ...], ...]] = {
            "先锋": (("pioneer",),),  # Ensure at least one block-2 pioneer before flagbearers/chargers
            "医疗": (("physician", "wandermedic"), ("ringhealer",)),
            "重装": (("protector",), ("guardian",)),
        }

        for role_name, quota in CORE_ROLE_QUOTAS:
            role_ops = [m for m in metas if m["profession"] == role_name and m["name"] not in chosen_names]
            picked: list[dict[str, Any]] = []
            for sub_group in preferred_sub_groups.get(role_name, ()):
                if len(picked) >= quota:
                    break
                hit = next(
                    (
                        m
                        for m in role_ops
                        if m.get("sub_profession") in sub_group and m["name"] not in chosen_names
                    ),
                    None,
                )
                if hit is not None:
                    picked.append(hit)
                    chosen_names.add(hit["name"])
            for m in role_ops:
                if len(picked) >= quota:
                    break
                if m["name"] not in chosen_names:
                    picked.append(m)
                    chosen_names.add(m["name"])
            chosen.extend(picked)
            if len(picked) < quota:
                role_gaps.append(f"缺{role_name}({len(picked)}/{quota})")

        for m in metas:
            if len(chosen) >= 12:
                break
            if m["name"] not in chosen_names:
                chosen.append(m)
                chosen_names.add(m["name"])

        top_eval = chosen[:8] if chosen else []
        avg_eff = round(sum(m["effective_level"] for m in top_eval) / len(top_eval), 1) if top_eval else 0.0
        has_six = any(m["rarity"] >= 6 for m in metas)
        max_elite = max((m["elite"] for m in metas), default=0)
        return CoreSquadSummary(
            squad_names=[m["name"] for m in chosen],
            core_ops=chosen,
            avg_effective_level=avg_eff,
            has_six_star=has_six,
            max_elite=max_elite,
            role_gaps=role_gaps,
        )

    def _pick_raise_targets(
        self,
        squad: CoreSquadSummary,
        *,
        target_danger_lv: int,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Select highest-ROI non-2★ core operators to raise & estimate EXP/LMD cost."""
        desired_eff = max(20, min(55, target_danger_lv + 5))
        # Prioritize damage/medic/vanguard/tank core first (rarity>=3 strictly!).
        role_priority = {"狙击": 0, "术师": 1, "先锋": 2, "医疗": 3, "重装": 4, "近卫": 5}
        candidates = [op for op in squad.core_ops if op["rarity"] >= 3]
        candidates.sort(
            key=lambda m: (
                m["name"] not in KEY_5STAR_CORE and m["rarity"] < 6 and m["name"] not in META_LOW_STAR_CORE,
                role_priority.get(m["profession"], 6),
                -m["rarity"],
                m["effective_level"],
            )
        )

        plan_ops: list[dict[str, Any]] = []
        for op in candidates:
            if len(plan_ops) >= limit:
                break
            rarity = op["rarity"]
            elite = op["elite"]
            cur_lv = op["level"]
            e0_cap = E0_LEVEL_CAPS.get(rarity, 40)

            if elite == 0 and cur_lv < min(e0_cap, desired_eff):
                tgt_lv = min(e0_cap, desired_eff)
                exp_need, lmd_need = estimate_levelup_cost(rarity, 0, cur_lv, tgt_lv)
                plan_ops.append(
                    {
                        "operator_name": op["name"],
                        "rarity": rarity,
                        "cur_elite": 0,
                        "cur_level": cur_lv,
                        "target_level": tgt_lv,
                        "target_elite": None,
                        "exp_need": exp_need,
                        "lmd_need": lmd_need,
                    }
                )
            elif elite == 0 and cur_lv >= e0_cap and target_danger_lv >= 35 and rarity >= 3:
                promo_lmd = estimate_promotion_e1_cost(rarity)
                post_exp, post_lmd = estimate_levelup_cost(rarity, 1, 1, 20)
                plan_ops.append(
                    {
                        "operator_name": op["name"],
                        "rarity": rarity,
                        "cur_elite": 0,
                        "cur_level": cur_lv,
                        "target_level": 20,
                        "target_elite": 1,
                        "exp_need": post_exp,
                        "lmd_need": promo_lmd + post_lmd,
                    }
                )
            elif elite == 1 and op["effective_level"] < target_danger_lv + 5:
                e1_cap = E1_LEVEL_CAPS.get(rarity, 60)
                tgt_lv = min(e1_cap, max(cur_lv + 10, target_danger_lv - 35))
                if tgt_lv > cur_lv:
                    exp_need, lmd_need = estimate_levelup_cost(rarity, 1, cur_lv, tgt_lv)
                    plan_ops.append(
                        {
                            "operator_name": op["name"],
                            "rarity": rarity,
                            "cur_elite": 1,
                            "cur_level": cur_lv,
                            "target_level": tgt_lv,
                            "target_elite": None,
                            "exp_need": exp_need,
                            "lmd_need": lmd_need,
                        }
                    )
        return plan_ops

    def recommend(
        self,
        *,
        snapshot: AccountSnapshot,
        box: Sequence[dict[str, Any]],
        depot: DepotSnapshot | None = None,
        cleared_stages: Iterable[str] = (),
        campaign_state: CampaignState | None = None,
        friend_supports: Sequence[FriendSupportUnit] = (),
        queue_status: dict[str, Any] | None = None,
        last_mission_report: dict[str, Any] | None = None,
        stage_failures: dict[str, Any] | None = None,
        allow_orundum_gacha: bool = True,
        now_dt: datetime | None = None,
        persist_campaign_state: bool = True,
        quarantined_fields: Iterable[str] = (),
        stale_fields: Iterable[str] = (),
        all_resources_open: bool = False,
        server: str = "CN_Official",
    ) -> StrategicPlan:
        """Compute deterministic 0-token progression plan and update CampaignState."""
        depot = depot or DepotSnapshot()
        cleared_set = {str(s or "").strip().upper() for s in cleared_stages if str(s or "").strip()}
        prev_campaign = campaign_state or CampaignState()
        q_status = queue_status or {}
        shortage_info = q_status.get("operator_resource_shortage")
        squad = self.evaluate_core_squad(box)
        quarantined = {str(f).strip() for f in (quarantined_fields or ()) if str(f).strip()}
        stale_set = {str(f).strip() for f in (stale_fields or ()) if str(f).strip()}

        frontier: list[dict[str, Any]] = []
        frontier_fn = getattr(self.gamedata, "campaign_frontier", None)
        if callable(frontier_fn):
            try:
                frontier = list(frontier_fn(cleared_set, snapshot.current_main_stage, limit=3) or [])
            except Exception:
                frontier = []

        next_stage = str(frontier[0].get("code") or snapshot.current_main_stage or "0-1") if frontier else (snapshot.current_main_stage or "0-1")
        next_meta = frontier[0] if frontier else (self.gamedata.lookup_stage(next_stage) or {} if hasattr(self.gamedata, "lookup_stage") else {})
        is_tutorial = bool(next_meta.get("is_tutorial") or str(next_stage).upper().startswith("TR-"))
        target_danger = parse_danger_level(str(next_meta.get("danger_level") or ""))
        has_friends = bool(friend_supports)

        pending_user: list[str] = []
        if depot.selector_tickets:
            pending_user.append(f"仓库发现干员自选/邀请券（{', '.join(depot.selector_tickets)}），需由博士拍板选谁后再开启")

        last_cat = str((last_mission_report or {}).get("failure_category") or "")
        last_status = str((last_mission_report or {}).get("status") or "")
        sf_entry = (stage_failures or {}).get(next_stage, {}) if isinstance(stage_failures, dict) else {}
        stage_fail_cnt = int(sf_entry.get("fail_count", 0) or 0)
        stage_tripped = bool(sf_entry.get("tripped", False))

        squad_brief = {
            "avg_lv": squad.avg_effective_level,
            "has_6star": squad.has_six_star,
            "max_elite": squad.max_elite,
            "core_top6": squad.squad_names[:6],
            "gaps": squad.role_gaps[:3],
        }

        sanity_known = snapshot.sanity_cur >= 0 and "sanity_cur" not in quarantined
        sanity_max_known = snapshot.sanity_max > 0 and "sanity_max" not in quarantined
        lmd_known = snapshot.lmd >= 0 and "lmd" not in quarantined
        orundum_known = snapshot.orundum >= 0 and "orundum" not in quarantined

        sanity_cur = int(snapshot.sanity_cur) if sanity_known else 0
        sanity_max = int(snapshot.sanity_max) if sanity_max_known else 0
        lmd_cur = int(snapshot.lmd) if lmd_known else 0
        orundum_cur = int(snapshot.orundum) if orundum_known else 0
        telemetry_needs_calibration = not (sanity_known and sanity_max_known and lmd_known)
        stage_needs_calibration = (
            ("current_main_stage" in stale_set)
            or ("current_main_stage" in quarantined)
            or (last_cat == "nav_failed" and last_status == "failed")
        )

        actions: list[dict[str, Any]] = []
        milestone_id = "push_mainline"
        milestone_title = f"推进主线 {next_stage}"
        phase_label = "early_progression" if squad.max_elite == 0 else "mid_progression"
        rationale = ""
        deficit: dict[str, Any] = {}
        support_mode = "auto"

        # Rule 1: Must know Box & Depot inventory first if missing/unscanned.
        if not box:
            milestone_id = "scan_inventory"
            milestone_title = "扫描干员 Box 与仓库家底"
            rationale = "当前尚无干员档案，先扫描 Box 与仓库并领日常奖励，再精准制定练度与抽卡方案。"
            actions = [
                {"tool": "enqueue_account_action", "args": {"action": "scan_box"}},
                {"tool": "enqueue_account_action", "args": {"action": "scan_depot"}},
                {"tool": "enqueue_daily_routine", "args": {"modules": ["award"]}},
            ]
        elif not depot.updated_at:
            milestone_id = "scan_depot"
            milestone_title = "盘点仓库经验书与寻访凭证"
            rationale = "仓库尚未扫描，先盘点作战记录、十连/单抽凭证与自选券并领取红点奖励，消除盲升撞墙。"
            actions = [
                {"tool": "enqueue_daily_routine", "args": {"modules": ["award"]}},
                {"tool": "enqueue_account_action", "args": {"action": "scan_depot"}},
            ]
        elif stage_needs_calibration or (telemetry_needs_calibration and not is_tutorial):
            missing_names = [
                label
                for ok, label in (
                    (not stage_needs_calibration, "当前主线进度"),
                    (sanity_known, "当前理智"),
                    (sanity_max_known, "理智上限"),
                    (lmd_known, "龙门币"),
                )
                if not ok
            ]
            milestone_id = "calibrate_telemetry"
            milestone_title = "先校准核心账号状态再规划行动"
            rationale = f"核心遥测（{'/'.join(missing_names)}）处于待校准或隔离态，先回首页双帧校准真实进度与数值并按需重扫仓库。"
            actions = [{"tool": "enqueue_account_action", "args": {"action": "calibrate_telemetry"}}]
            if not lmd_known:
                actions.append({"tool": "enqueue_account_action", "args": {"action": "scan_depot"}})

        # Rule 2: Newbie 6★ power spike (strictly no originite!).
        elif (
            not squad.has_six_star
            and allow_orundum_gacha
            and (depot.permits_ten >= 1 or orundum_cur >= 3800 or depot.permits_single >= 1)
        ):
            milestone_id = "newbie_gacha_6star"
            milestone_title = "抽新手保底六星重建主力队"
            if depot.permits_ten >= 1 or orundum_cur >= 3800:
                src = f"十连凭证×{depot.permits_ten}" if depot.permits_ten >= 1 else f"合成玉{orundum_cur}"
                rationale = f"当前 Box 尚无 6★ 核心且持有{src}，优先进行十连寻访拿新手保底 6★（绝不动源石），随后重扫 Box。"
                actions = [
                    {"tool": "enqueue_account_action", "args": {"action": "gacha_ten"}},
                    {"tool": "enqueue_account_action", "args": {"action": "scan_box"}},
                    {"tool": "enqueue_account_action", "args": {"action": "scan_depot"}},
                ]
            else:
                rationale = f"当前 Box 尚无 6★ 且持有单抽凭证×{depot.permits_single}，先抽凭证垫池并重扫 Box。"
                actions = [
                    {"tool": "enqueue_account_action", "args": {"action": "gacha_once"}},
                    {"tool": "enqueue_account_action", "args": {"action": "scan_box"}},
                ]

        # Rule 3: Tutorial gate (0 sanity predefined squad) should be cleared without leveling own Box.
        elif is_tutorial and last_status != "out_of_sanity":
            mech_txt_fn = getattr(self.gamedata, "format_stage_mechanics_text", None)
            mech_note = ""
            if callable(mech_txt_fn):
                try:
                    mech_note = str(mech_txt_fn(next_stage, max_chars=220) or "").strip()
                except Exception:
                    mech_note = ""
            if stage_tripped or (last_status == "failed" and str((last_mission_report or {}).get("target") or "").upper() == next_stage.upper() and stage_fail_cnt >= 2):
                milestone_id = f"rescue_tutorial_{next_stage}"
                milestone_title = f"视觉救援过教学关 {next_stage}"
                rationale = (
                    f"{next_stage} 为预设编队教学关（与自身干员练度无关，严禁为此刷本/升级），自动规划已连续受阻，"
                    f"建议切入 Rescue Mode 按机制手操激活装置或检查站位。"
                    + (f" 机制：{mech_note}" if mech_note else "")
                )
                actions = [
                    {
                        "tool": "enter_rescue_mode",
                        "args": {"reason": f"教学关 {next_stage} 连续受阻，需结合关卡机制视觉处理：{mech_note or '检查场景装置/引导'}"},
                    }
                ]
            else:
                milestone_id = f"clear_tutorial_{next_stage}"
                milestone_title = f"打通前置教学关 {next_stage}"
                rationale = f"{next_stage} 为 0 理智必经教学门禁，优先过关以解锁后续主线" + (
                    f"（机制：{mech_note}）" if mech_note else ""
                ) + (
                    "；若同时已有溢出理智可顺带下发后续关" if len(frontier) > 1 and sanity_cur >= 10 else "。"
                )
                push_list = [str(f["code"]) for f in frontier[:3] if f.get("code")] if sanity_cur >= 15 else [next_stage]
                support_mode = "off" if len(push_list) == 1 else "auto"
                actions = [
                    {
                        "tool": "enqueue_push_stages",
                        "args": {"stages": push_list, "stop_on_failure": True, "allow_auto_planner": True, "support_mode": support_mode},
                    }
                ]

        # Rule 4: Need leveling / blocked / resource shortage -> exact math first!
        else:
            behind_level = (
                target_danger > 0 and (squad.avg_effective_level + 2.0 < target_danger)
            )
            combat_blocked = (
                stage_tripped
                or stage_fail_cnt >= 1
                or last_cat in ("combat_early_leak", "combat_mid_defeat", "elite_cap_reached", "resource_exhausted")
                or shortage_info is not None
            )

            # High danger gap + available friend support -> allow support carry break-through!
            can_support_carry = bool(
                has_friends
                and not is_tutorial
                and (stage_fail_cnt >= 1 or (target_danger - squad.avg_effective_level >= 8))
            )

            if behind_level or combat_blocked:
                raise_plan = self._pick_raise_targets(squad, target_danger_lv=max(target_danger, 20), limit=3)
                total_exp_need = sum(item["exp_need"] for item in raise_plan)
                total_lmd_need = sum(item["lmd_need"] for item in raise_plan)
                exp_deficit = max(0, total_exp_need - depot.total_exp)
                lmd_deficit = max(0, total_lmd_need - lmd_cur)
                if shortage_info is not None and exp_deficit == 0 and lmd_deficit == 0:
                    # Previous leveling hit real game cap; force at least 1 LS/CE restock cycle.
                    exp_deficit = max(1600, total_exp_need)

                deficit = {
                    "exp_have": depot.total_exp,
                    "exp_need": total_exp_need,
                    "exp_short": exp_deficit,
                    "lmd_have": lmd_cur,
                    "lmd_need": total_lmd_need,
                    "lmd_short": lmd_deficit,
                }

                if can_support_carry and (stage_tripped or lmd_deficit > 0 and best_resource_stage("CE", cleared_set, now_dt=now_dt, all_resources_open=all_resources_open, server=server) is None):
                    milestone_id = f"support_carry_{next_stage}"
                    milestone_title = f"借好友助战破局 {next_stage}"
                    support_mode = "prefer"
                    rationale = (
                        f"{next_stage} 推荐练度(约{target_danger})高于主力({squad.avg_effective_level})或已卡关，"
                        f"开启好友精二助战强行破局解锁后续章节与高阶资源本。"
                    )
                    actions = [
                        {
                            "tool": "enqueue_push_stages",
                            "args": {
                                "stages": [next_stage],
                                "stop_on_failure": True,
                                "allow_auto_planner": True,
                                "support_mode": "prefer",
                            },
                        }
                    ]
                elif exp_deficit > 0 or lmd_deficit > 0:
                    milestone_id = "farm_resources_for_core"
                    milestone_title = "补齐经验书/龙门币再拉核心练度"
                    if exp_deficit >= lmd_deficit:
                        stage_spec = best_resource_stage("LS", cleared_set, now_dt=now_dt, all_resources_open=all_resources_open, server=server)
                        shortage_val = exp_deficit
                        kind_label = "作战记录"
                    else:
                        stage_spec = best_resource_stage("CE", cleared_set, now_dt=now_dt, all_resources_open=all_resources_open, server=server)
                        if stage_spec is None:
                            stage_spec = best_resource_stage("LS", cleared_set, now_dt=now_dt, all_resources_open=all_resources_open, server=server)
                        shortage_val = lmd_deficit
                        kind_label = "龙门币"

                    infrast_unlocked = _is_infrast_unlocked(cleared_set)
                    daily_mods = ["award", "infrast", "recruit"] if infrast_unlocked else ["award", "recruit"]
                    if stage_spec is not None and sanity_known and sanity_cur >= stage_spec.ap_cost:
                        max_afford = max(1, sanity_cur // stage_spec.ap_cost)
                        runs = max(1, min(6, max_afford, math.ceil(shortage_val / stage_spec.expected_yield)))
                        sanity_disp = f"{sanity_cur}/{sanity_max}" if sanity_max_known else f"{sanity_cur}/未知"
                        rationale = (
                            f"升级核心 {len(raise_plan)} 名干员缺 {kind_label}（缺口 {shortage_val}），"
                            f"当前最高可刷 {stage_spec.code}（理智 {sanity_disp}），先刷 {runs} 把再升级，严禁空耗步数硬点升级。"
                        )
                        actions = [
                            {"tool": "enqueue_daily_routine", "args": {"modules": daily_mods, "fight_stage": stage_spec.code, "repeat": runs}},
                            {
                                "tool": "enqueue_raise_operators",
                                "args": {
                                    "targets": [
                                        {
                                            "operator_name": op["operator_name"],
                                            "target_level": op["target_level"],
                                            **({"target_elite": op["target_elite"]} if op["target_elite"] is not None else {}),
                                        }
                                        for op in raise_plan
                                    ]
                                },
                            },
                            {"tool": "enqueue_account_action", "args": {"action": "scan_box"}},
                        ]
                    else:
                        milestone_id = "wait_sanity_or_collect_daily"
                        milestone_title = "理智不足，先收日常奖励回体"
                        wait_mods = ["award", "infrast", "recruit", "mall"] if infrast_unlocked else ["award", "recruit"]
                        rationale = (
                            f"缺{kind_label}且当前理智({sanity_cur})不足刷 {stage_spec.code if stage_spec else 'LS-1'}，"
                            f"先收{'基建/任务' if infrast_unlocked else '日常任务'}奖励。"
                        )
                        actions = [
                            {"tool": "enqueue_daily_routine", "args": {"modules": wait_mods}},
                        ]
                elif raise_plan:
                    milestone_id = "raise_core_operators"
                    milestone_title = "拉升核心主力干员练度"
                    rationale = (
                        f"仓库经验({depot.total_exp})与龙门币({lmd_cur})充足，"
                        f"优先拉 {', '.join(op['operator_name'] for op in raise_plan)}（绝不拉 2★），随后推进 {next_stage}。"
                    )
                    actions = [
                        {
                            "tool": "enqueue_raise_operators",
                            "args": {
                                "targets": [
                                    {
                                        "operator_name": op["operator_name"],
                                        "target_level": op["target_level"],
                                        **({"target_elite": op["target_elite"]} if op["target_elite"] is not None else {}),
                                    }
                                    for op in raise_plan
                                ]
                            },
                        },
                        {"tool": "enqueue_account_action", "args": {"action": "scan_box"}},
                        {
                            "tool": "enqueue_push_stages",
                            "args": {
                                "stages": [next_stage],
                                "stop_on_failure": True,
                                "allow_auto_planner": True,
                                "support_mode": "prefer" if can_support_carry else "auto",
                            },
                        },
                    ]
                else:
                    milestone_id = f"push_{next_stage}"
                    milestone_title = f"推进主线 {next_stage}"
                    support_mode = "prefer" if can_support_carry else "auto"
                    rationale = f"主力接近关卡要求，{'开启助战' if support_mode == 'prefer' else '正常'}推进 {next_stage}。"
                    actions = [
                        {
                            "tool": "enqueue_push_stages",
                            "args": {
                                "stages": [next_stage],
                                "stop_on_failure": True,
                                "allow_auto_planner": True,
                                "support_mode": support_mode,
                            },
                        }
                    ]
            else:
                # Normal progression: burn overflowing sanity only when sanity_max is validly known.
                is_overflow = sanity_known and sanity_max_known and sanity_cur > sanity_max
                push_stages = [str(f["code"]) for f in frontier[: (3 if is_overflow else 2)] if f.get("code")]
                if not push_stages:
                    push_stages = [next_stage]
                support_mode = "prefer" if can_support_carry else "auto"
                milestone_id = f"push_{'_'.join(push_stages[:2])}"
                milestone_title = f"连续推进主线 {' → '.join(push_stages)}"
                overflow_note = f"当前理智溢出({sanity_cur}/{sanity_max})，" if is_overflow else ""
                rationale = f"{overflow_note}主力均等 {squad.avg_effective_level} 可稳步推进 {' → '.join(push_stages)}。"
                actions = [
                    {
                        "tool": "enqueue_push_stages",
                        "args": {
                            "stages": push_stages,
                            "stop_on_failure": True,
                            "allow_auto_planner": True,
                            "support_mode": support_mode,
                        },
                    }
                ]

        plan = StrategicPlan(
            milestone_id=milestone_id,
            milestone_title=milestone_title,
            phase_label=phase_label,
            target_stage=next_stage,
            rationale=rationale,
            recommended_actions=actions,
            deficit_summary=deficit,
            core_squad_summary=squad_brief,
            pending_user_decisions=pending_user,
            support_mode=support_mode,
        )

        if persist_campaign_state and self.memory is not None:
            save_fn = getattr(self.memory, "save_campaign_state", None)
            if callable(save_fn):
                existing = {m.id: m for m in prev_campaign.milestones}
                new_m = CampaignMilestone(
                    id=milestone_id,
                    title=milestone_title,
                    status="waiting_user" if (pending_user and not actions) else "in_progress",
                    steps=[f"{a.get('tool')}({a.get('args', {})})"[:80] for a in actions[:4]],
                    notes=rationale[:160],
                )
                existing[milestone_id] = new_m
                updated_state = CampaignState(
                    phase_label=phase_label,
                    active_milestone_id=milestone_id,
                    target_stage=next_stage,
                    milestones=list(existing.values())[-8:],
                    core_squad=squad.squad_names[:12],
                    pending_user_decisions=pending_user,
                    last_strategy_summary=rationale[:200],
                )
                try:
                    save_fn(updated_state)
                except Exception:
                    pass

        return plan

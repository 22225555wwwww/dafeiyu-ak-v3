"""Arknights Pure Fact Calculator & Arithmetic Engine (Zero Hardcoded Decision Tree).

Responsibilities (strictly factual — NEVER overrides the LLM's operational decisions):
- Official EXP & LMD arithmetic from ``data/progression_rules_compact.json``.
- Resource stage catalog (``LS/CE/SK/CA/AP/PR-A..D``) with server 04:00 daily reset.
- Strict separation between verified 3★ auto-deployable farm stages (``safe_3star_farm_stages``)
  and unlocked-but-uncleared resource stages (``unlocked_not_3star_resource_stages``).
- Objective squad evaluation, 4-stage training cost breakdown, and gacha policy/pity math.
- Pure structured Account Fact Card generation (``build_fact_card``) fed into the Brain's
  dynamic User Message while the System Prompt stays 100% static for Prefix Caching.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone, tzinfo
from functools import lru_cache
import json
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


CORE_ROLE_QUOTAS: tuple[tuple[str, int], ...] = (
    ("先锋", 2),
    ("狙击", 2),
    ("术师", 2),
    ("医疗", 2),
    ("重装", 2),
    ("近卫", 1),
)

PROFESSION_CHIP_STAGE: dict[str, str] = {
    "重装": "PR-A",
    "医疗": "PR-A",
    "狙击": "PR-B",
    "术师": "PR-B",
    "先锋": "PR-C",
    "辅助": "PR-C",
    "近卫": "PR-D",
    "特种": "PR-D",
}

SELECTOR_RECOMMENDATION_POOL: tuple[tuple[str, str, str], ...] = (
    ("桃金娘", "先锋", "全游最优先 4★ 爆费旗手，极低成本率先精二解锁满配助战"),
    ("拉普兰德", "近卫", "5★ 沉默对策远卫，处理自爆虫/隐匿词条与双线补伤极稳"),
    ("白面鸮", "医疗", "5★ 全图技力光环群奶，大幅改善高台技能回转"),
    ("德克萨斯", "先锋", "5★ 挡 2 尖兵+落地群晕+开局初始费用+2"),
    ("蛇屠箱", "重装", "4★ 高物防 3 挡铁卫，开技能 4 挡防高压漏怪"),
    ("调香师", "医疗", "4★ 低费全图缓回群奶，开荒群体抬血性价比极高"),
    ("棘刺", "近卫", "6★ 省心挂机基石，暖机后远程高伤+自回单守一路"),
    ("山", "近卫", "6★ 低费极速成型的单守斗士基石"),
    ("塞雷娅", "重装", "6★ 铁打全能奶盾+法术脆弱+充能核心"),
)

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
        "蜜莓",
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

_RESOURCE_STAGE_BY_CODE: dict[str, ResourceStageSpec] = {s.code: s for s in RESOURCE_STAGES}


def estimate_levelup_cost(rarity: int, elite: int, cur_level: int, target_level: int) -> tuple[int, int]:
    """Return official ``(exp_needed, lmd_needed)`` from ``progression_rules_compact.json``."""
    r = max(1, min(6, int(rarity or 3)))
    e = max(0, min(2, int(elite or 0)))
    cur = max(1, int(cur_level or 1))

    rules = _get_rules()
    exp_map = rules.get("character_exp_map")
    gold_map = rules.get("character_upgrade_cost_map")
    max_lv_map = rules.get("max_level")

    if (
        isinstance(exp_map, list)
        and isinstance(gold_map, list)
        and isinstance(max_lv_map, list)
        and len(max_lv_map) >= r
        and len(max_lv_map[r - 1]) > e
        and len(exp_map) > e
        and len(gold_map) > e
    ):
        cap = int(max_lv_map[r - 1][e])
        tgt = min(cap, max(cur, int(target_level or cur)))
        if tgt <= cur:
            return 0, 0
        exp_row = exp_map[e]
        gold_row = gold_map[e]
        start_idx = max(0, cur - 1)
        end_idx = min(len(exp_row), len(gold_row), tgt - 1)
        if end_idx <= start_idx:
            return 0, 0
        return int(sum(int(x) for x in exp_row[start_idx:end_idx])), int(sum(int(x) for x in gold_row[start_idx:end_idx]))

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


_INFRAST_CHAPTER_RE = re.compile(r"^(?:JT|END|R|M|H|S)?(\d+)-\d+$", re.IGNORECASE)


def _is_infrast_unlocked(cleared_stages: Iterable[str], current_main_stage: str = "") -> bool:
    """Return True when Rhode Island Base (unlocked after 0-11) is available."""
    candidates = list(cleared_stages)
    if current_main_stage:
        candidates.append(current_main_stage)
    for raw in candidates:
        code = str(raw or "").strip().upper()
        if not code:
            continue
        if code == "0-11" and raw != current_main_stage:
            return True
        m = _INFRAST_CHAPTER_RE.fullmatch(code)
        if m:
            try:
                if int(m.group(1)) >= 1:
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
    require_3star: bool = False,
) -> ResourceStageSpec | None:
    """Return highest open resource stage for today (strictly 3★-only if ``require_3star=True``)."""
    cleared = {str(s or "").strip().upper() for s in cleared_stages if str(s or "").strip()}
    weekday = arknights_server_weekday(now_dt, server=server)
    clean_kind = str(kind or "").strip().upper()

    best: ResourceStageSpec | None = None
    for spec in RESOURCE_STAGES:
        if spec.kind != clean_kind:
            continue
        if not all_resources_open and weekday not in spec.open_weekdays:
            continue
        if require_3star:
            if spec.code in cleared:
                best = spec
        else:
            if spec.prereq_stage.upper() in cleared or spec.code in cleared:
                best = spec
    if best is None and clean_kind == "LS" and not require_3star:
        return RESOURCE_STAGES[0]
    return best


def list_safe_3star_farm_stages(
    cleared_3star: Iterable[str],
    *,
    now_dt: datetime | None = None,
    all_resources_open: bool = False,
    server: str = "CN_Official",
) -> dict[str, list[str]]:
    """Return today's open resource stages verified as 3★ cleared (safe for ``farm_stage``)."""
    c3 = {str(s or "").strip().upper() for s in cleared_3star if str(s or "").strip()}
    weekday = arknights_server_weekday(now_dt, server=server)
    by_kind: dict[str, list[str]] = {}
    for spec in RESOURCE_STAGES:
        if not all_resources_open and weekday not in spec.open_weekdays:
            continue
        if spec.code in c3:
            by_kind.setdefault(spec.kind, []).append(spec.code)
    return by_kind


def list_unlocked_not_3star_resource_stages(
    cleared_stages: Iterable[str],
    cleared_3star: Iterable[str],
    *,
    now_dt: datetime | None = None,
    all_resources_open: bool = False,
    server: str = "CN_Official",
) -> list[str]:
    """Return today's open resource stages that are unlocked by prereq but NOT yet 3★ cleared."""
    cleared = {str(s or "").strip().upper() for s in cleared_stages if str(s or "").strip()}
    c3 = {str(s or "").strip().upper() for s in cleared_3star if str(s or "").strip()}
    weekday = arknights_server_weekday(now_dt, server=server)
    out: list[str] = []
    for spec in RESOURCE_STAGES:
        if not all_resources_open and weekday not in spec.open_weekdays:
            continue
        if spec.code not in c3 and spec.prereq_stage.upper() in cleared:
            out.append(spec.code)
    return out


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
    """Pure factual summary container (kept lightweight for WebUI & compatibility; never forces actions)."""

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
    training_roadmap: dict[str, Any] = field(default_factory=dict)
    gacha_plan: dict[str, Any] = field(default_factory=dict)
    fact_card: dict[str, Any] = field(default_factory=dict)

    def to_compact_brief(self) -> dict[str, Any]:
        brief: dict[str, Any] = {
            "target_stage": self.target_stage,
            "summary": self.rationale[:160],
            "squad": self.core_squad_summary,
        }
        if self.training_roadmap:
            brief["train"] = {
                "stage": self.training_roadmap.get("stage"),
                "next_e2": self.training_roadmap.get("next_e2_candidate"),
            }
        if self.gacha_plan:
            brief["gacha"] = {
                "policy": self.gacha_plan.get("policy"),
                "pity": self.gacha_plan.get("pity_count", 0),
                "status": self.gacha_plan.get("recommendation"),
            }
        if self.pending_user_decisions:
            brief["ask_user"] = self.pending_user_decisions[:2]
        return brief


class ArknightsStrategist:
    """Objective Arknights fact calculator, progression arithmetic solver, and fact-card builder."""

    def __init__(self, gamedata: Any, memory: Any | None = None, guard: Any | None = None) -> None:
        self.gamedata = gamedata
        self.memory = memory
        self.guard = guard

    def _op_meta(self, row: dict[str, Any]) -> dict[str, Any]:
        name = str(row.get("name") or "").strip()
        gd_row = self.gamedata.lookup_operator(name) if hasattr(self.gamedata, "lookup_operator") else None
        rarity = int(row.get("rarity") or (gd_row.get("rarity") if isinstance(gd_row, dict) else 3) or 3)
        profession = str(
            row.get("profession") or (gd_row.get("profession") if isinstance(gd_row, dict) else "") or ""
        ).strip()
        sub_profession = str(
            row.get("sub_profession") or (gd_row.get("sub_profession") if isinstance(gd_row, dict) else "") or ""
        ).strip()
        elite = max(0, int(row.get("elite") or 0))
        level = max(1, int(row.get("level") or 1))
        skill_level = max(0, int(row.get("skill_level") or row.get("skill_lv") or 0))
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
            "skill_level": skill_level,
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
            "先锋": (("pioneer",),),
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
                    (m for m in role_ops if m.get("sub_profession") in sub_group and m["name"] not in chosen_names),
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

    def _e2_candidate(self, squad: CoreSquadSummary) -> dict[str, Any] | None:
        eligible = [op for op in squad.core_ops if op["rarity"] >= 4 and op["elite"] < 2]
        if not eligible:
            return None

        def _rank(op: dict[str, Any]) -> tuple[int, float]:
            n = op["name"]
            if op["rarity"] >= 6 and n in KEY_6STAR_CORE:
                return (0, -op["score"])
            if n == "桃金娘":
                return (1, -op["score"])
            if op["rarity"] >= 6:
                return (2, -op["score"])
            if op["rarity"] == 5 and n in KEY_5STAR_CORE:
                return (3, -op["score"])
            return (4, -op["score"])

        eligible.sort(key=_rank)
        return eligible[0]

    def _pick_raise_targets(
        self,
        squad: CoreSquadSummary,
        *,
        target_danger_lv: int,
        limit: int = 3,
        preferred_e2_name: str = "",
    ) -> list[dict[str, Any]]:
        """Calculate objective EXP/LMD costs for top candidate upgrades (strictly rarity >= 3)."""
        desired_eff = max(20, min(55, target_danger_lv + 5))
        role_priority = {"狙击": 0, "术师": 1, "先锋": 2, "医疗": 3, "重装": 4, "近卫": 5}
        candidates = [op for op in squad.core_ops if op["rarity"] >= 3]
        candidates.sort(
            key=lambda m: (
                m["name"] != preferred_e2_name,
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
            skill_lv = int(op.get("skill_level") or 0)
            e0_cap = E0_LEVEL_CAPS.get(rarity, 40)

            if elite == 0 and cur_lv < min(e0_cap, desired_eff):
                tgt_lv = min(e0_cap, desired_eff)
                exp_need, lmd_need = estimate_levelup_cost(rarity, 0, cur_lv, tgt_lv)
                tgt_skill = 4 if (skill_lv > 0 and skill_lv < 4 and tgt_lv >= 20) else None
                plan_ops.append(
                    {
                        "operator_name": op["name"],
                        "rarity": rarity,
                        "cur_elite": 0,
                        "cur_level": cur_lv,
                        "target_level": tgt_lv,
                        "target_elite": None,
                        "target_skill_level": tgt_skill,
                        "exp_need": exp_need,
                        "lmd_need": lmd_need,
                    }
                )
            elif elite == 0 and cur_lv >= e0_cap and target_danger_lv >= 35 and rarity >= 3:
                promo_lmd = estimate_promotion_e1_cost(rarity)
                post_exp, post_lmd = estimate_levelup_cost(rarity, 1, 1, 20)
                tgt_skill = 7 if (skill_lv > 0 and skill_lv < 7) else None
                plan_ops.append(
                    {
                        "operator_name": op["name"],
                        "rarity": rarity,
                        "cur_elite": 0,
                        "cur_level": cur_lv,
                        "target_level": 20,
                        "target_elite": 1,
                        "target_skill_level": tgt_skill,
                        "exp_need": post_exp,
                        "lmd_need": promo_lmd + post_lmd,
                    }
                )
            elif elite == 1:
                e1_cap = E1_LEVEL_CAPS.get(rarity, 60)
                allow_e2 = op["name"] == preferred_e2_name and (rarity >= 5 or op["name"] == "桃金娘")
                if allow_e2 and cur_lv >= e1_cap and target_danger_lv >= 60:
                    promo_lmd = estimate_promotion_cost(rarity, 2)
                    post_exp, post_lmd = estimate_levelup_cost(rarity, 2, 1, 20)
                    tgt_skill = 7 if (skill_lv > 0 and skill_lv < 7) else None
                    plan_ops.append(
                        {
                            "operator_name": op["name"],
                            "rarity": rarity,
                            "cur_elite": 1,
                            "cur_level": cur_lv,
                            "target_level": 20,
                            "target_elite": 2,
                            "target_skill_level": tgt_skill,
                            "exp_need": post_exp,
                            "lmd_need": promo_lmd + post_lmd,
                        }
                    )
                elif allow_e2 and cur_lv < e1_cap and target_danger_lv >= 60:
                    tgt_lv = min(e1_cap, max(cur_lv + 15, target_danger_lv - 30))
                    exp_need, lmd_need = estimate_levelup_cost(rarity, 1, cur_lv, tgt_lv)
                    tgt_skill = 7 if (skill_lv > 0 and skill_lv < 7) else None
                    plan_ops.append(
                        {
                            "operator_name": op["name"],
                            "rarity": rarity,
                            "cur_elite": 1,
                            "cur_level": cur_lv,
                            "target_level": tgt_lv,
                            "target_elite": None,
                            "target_skill_level": tgt_skill,
                            "exp_need": exp_need,
                            "lmd_need": lmd_need,
                        }
                    )
                elif op["effective_level"] < target_danger_lv + 5:
                    stop_e1 = 55 if rarity == 3 else (60 if rarity == 4 else e1_cap)
                    tgt_lv = min(stop_e1, max(cur_lv + 10, target_danger_lv - 35))
                    if tgt_lv > cur_lv:
                        exp_need, lmd_need = estimate_levelup_cost(rarity, 1, cur_lv, tgt_lv)
                        tgt_skill = 7 if (skill_lv > 0 and skill_lv < 7) else None
                        plan_ops.append(
                            {
                                "operator_name": op["name"],
                                "rarity": rarity,
                                "cur_elite": 1,
                                "cur_level": cur_lv,
                                "target_level": tgt_lv,
                                "target_elite": None,
                                "target_skill_level": tgt_skill,
                                "exp_need": exp_need,
                                "lmd_need": lmd_need,
                            }
                        )
            elif elite == 2 and rarity >= 6 and cur_lv < 60 and op["effective_level"] < target_danger_lv + 5:
                tgt_lv = min(60, max(cur_lv + 10, target_danger_lv - 75))
                if tgt_lv > cur_lv:
                    exp_need, lmd_need = estimate_levelup_cost(rarity, 2, cur_lv, tgt_lv)
                    plan_ops.append(
                        {
                            "operator_name": op["name"],
                            "rarity": rarity,
                            "cur_elite": 2,
                            "cur_level": cur_lv,
                            "target_level": tgt_lv,
                            "target_elite": None,
                            "target_skill_level": None,
                            "exp_need": exp_need,
                            "lmd_need": lmd_need,
                        }
                    )
        return plan_ops

    def build_training_roadmap(
        self,
        squad: CoreSquadSummary,
        depot: DepotSnapshot,
        cleared_stages: Iterable[str],
        *,
        target_danger: int = 20,
        now_dt: datetime | None = None,
        all_resources_open: bool = False,
        server: str = "CN_Official",
    ) -> dict[str, Any]:
        """Compute objective 4-stage training metrics, chip/skill stages today, and candidate costs."""
        core = [op for op in squad.core_ops if op["rarity"] >= 3]
        e2_ops = [op for op in core if op["elite"] >= 2]
        e1_ops = [op for op in core if op["elite"] >= 1]
        next_e2_op = self._e2_candidate(squad)
        next_e2_name = next_e2_op["name"] if next_e2_op is not None else ""

        if not e1_ops and target_danger < 35:
            stage = "stage_1_e0_core"
            goal = "锁定 12 人均衡核心拉至精0 Lv.30-40，绝不喂 1-2★"
        elif not e2_ops and (len(e1_ops) < min(4, len(core)) or target_danger < 55):
            stage = "stage_2_e1_skills"
            goal = "核心队升至精一 Lv.30-50，技能拉到 Lv.4→Lv.7 质变"
        elif not e2_ops:
            stage = "stage_3_first_e2"
            goal = f"集中资源抢首个精二（{next_e2_name or '主力6★/桃金娘'}），解锁满配助战"
        else:
            stage = "stage_4_e2_core"
            goal = "核心 6★ 依次精二 Lv.60 停手并转向核心技能专三"

        targets = self._pick_raise_targets(
            squad,
            target_danger_lv=max(20, target_danger),
            limit=3,
            preferred_e2_name=next_e2_name,
        )
        chip_kind = ""
        if next_e2_op is not None and (stage in ("stage_2_e1_skills", "stage_3_first_e2") or next_e2_op["elite"] == 1):
            chip_kind = PROFESSION_CHIP_STAGE.get(next_e2_op.get("profession", ""), "")
        elif targets:
            first_prof = next((op.get("profession", "") for op in core if op["name"] == targets[0]["operator_name"]), "")
            chip_kind = PROFESSION_CHIP_STAGE.get(first_prof, "")

        chip_stage = (
            best_resource_stage(
                chip_kind,
                cleared_stages,
                now_dt=now_dt,
                all_resources_open=all_resources_open,
                server=server,
            )
            if chip_kind
            else None
        )
        skill_stage = best_resource_stage(
            "CA",
            cleared_stages,
            now_dt=now_dt,
            all_resources_open=all_resources_open,
            server=server,
        )
        return {
            "stage": stage,
            "goal": goal,
            "next_e2_candidate": next_e2_name,
            "chip_stage_today": chip_stage.code if chip_stage is not None else "",
            "skill_stage_today": skill_stage.code if skill_stage is not None else "",
            "depot_exp": int(depot.total_exp or 0),
            "targets": targets,
        }

    def recommend_selector_candidates(
        self,
        squad: CoreSquadSummary,
        box: Sequence[dict[str, Any]],
    ) -> list[dict[str, str]]:
        owned = {
            str(r.get("name") or "").strip()
            for r in (box or ())
            if isinstance(r, dict) and r.get("own", True) and str(r.get("name") or "").strip()
        }
        gap_roles = {str(g).lstrip("缺").split("(", 1)[0] for g in squad.role_gaps}
        recs: list[dict[str, str]] = []
        for name, role, reason in SELECTOR_RECOMMENDATION_POOL:
            if name in owned:
                continue
            priority_tag = f"补{role}缺口" if role in gap_roles else "通用提上限"
            recs.append({"name": name, "profession": role, "tag": priority_tag, "reason": reason})
        recs.sort(key=lambda r: (0 if r["tag"].startswith("补") else 1))
        return recs[:3]

    def evaluate_gacha_plan(
        self,
        *,
        squad: CoreSquadSummary,
        box: Sequence[dict[str, Any]],
        depot: DepotSnapshot,
        orundum_cur: int,
        allow_orundum_gacha: bool,
        gacha_policy: str,
        reserve_orundum: int,
        max_pulls_per_banner: int,
        gacha_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute objective gacha policy budget, pity status, and selector recommendations."""
        summary = gacha_summary or {}
        pity_count = int(summary.get("pity_count", 0) or 0)
        newbie_pulls = int(summary.get("newbie_pulls", 0) or 0)
        soft_pity = pity_count >= 50
        policy = gacha_policy if gacha_policy in ("newbie_only", "conservative_save", "role_gap_fill") else "conservative_save"
        reserve = max(0, int(reserve_orundum or 0))
        surplus = max(0, int(orundum_cur or 0) - reserve)
        selector_recs = self.recommend_selector_candidates(squad, box) if depot.selector_tickets else []

        action = "hold"
        reason = "先攒资源等高价值卡池，绝不消耗至纯源石。"
        if not allow_orundum_gacha:
            action = "free_only"
            reason = "未开启合成玉抽卡授权，仅限领取免费寻访，不碰合成玉与源石。"
        elif not squad.has_six_star and (depot.permits_ten >= 1 or orundum_cur >= 3800 or depot.permits_single >= 1):
            action = "gacha_ten" if (depot.permits_ten >= 1 or orundum_cur >= 3800) else "gacha_once"
            reason = "尚无 6★ 核心且持有凭证/≥3800玉，建议优先抽新人特惠寻访拿首个 6★。"
        elif not squad.has_six_star:
            action = "collect_rewards_first"
            reason = f"尚无 6★ 核心但当前合成玉({orundum_cur})不足新手十连(3800)，可先收齐任务/邮件/见习/签到奖励凑抽。"
        elif policy == "newbie_only":
            action = "free_only"
            reason = "已持有 6★ 核心（newbie_only 策略），锁定合成玉只吃免费单抽。"
        elif policy == "conservative_save":
            if soft_pity:
                action = "notify_soft_pity"
                reason = f"当前水位已达 {pity_count} 抽（进入 50 抽软保底区间），建议由博士确认目标 UP 池后再出手。"
            elif surplus >= 6000 and depot.permits_ten >= 1:
                action = "free_or_permit_ready"
                reason = f"合成玉({orundum_cur})已超保留线({reserve})且有十连券，可在确认卡池后择机投入。"
            else:
                action = "save_orundum"
                reason = f"攒玉保底线 {reserve}（当前 {orundum_cur}，水位 {pity_count} 抽），优先只抽免费寻访。"
        elif policy == "role_gap_fill":
            has_gaps = bool(squad.role_gaps) or len(squad.core_ops) < 8
            if has_gaps and (depot.permits_ten >= 1 or (surplus >= 6000 and max_pulls_per_banner >= 10)):
                action = "gacha_ten"
                reason = f"存在编队缺口({','.join(squad.role_gaps) or '核心不足'})且冗余玉({surplus})充足，可在预算内十连补强。"
            elif has_gaps and depot.permits_single >= 1:
                action = "gacha_once"
                reason = "可用单抽凭证垫池补全阵容缺口，不动保留合成玉底线。"
            else:
                action = "save_orundum"
                reason = f"暂无急缺且严守保留线({reserve})，继续攒玉待强力 UP 池。"

        return {
            "policy": policy,
            "allow_orundum_gacha": bool(allow_orundum_gacha),
            "reserve_orundum": reserve,
            "orundum_cur": int(orundum_cur or 0),
            "surplus_orundum": surplus,
            "pity_count": pity_count,
            "newbie_pulls": newbie_pulls,
            "soft_pity_active": soft_pity,
            "recommendation": action,
            "reason": reason,
            "selector_recommendations": selector_recs,
            "forbid_originite": True,
        }

    def build_fact_card(
        self,
        *,
        snapshot: AccountSnapshot,
        box: Sequence[dict[str, Any]],
        depot: DepotSnapshot | None = None,
        cleared_stages: Iterable[str] = (),
        cleared_3star: Iterable[str] | None = None,
        friend_supports: Sequence[FriendSupportUnit] = (),
        last_mission_report: dict[str, Any] | None = None,
        stage_failures: dict[str, Any] | None = None,
        allow_orundum_gacha: bool = True,
        now_dt: datetime | None = None,
        quarantined_fields: Iterable[str] = (),
        stale_fields: Iterable[str] = (),
        all_resources_open: bool = False,
        active_events: Sequence[dict[str, Any]] = (),
        server: str = "CN_Official",
        gacha_policy: str = "conservative_save",
        gacha_reserve_orundum: int = 18000,
        gacha_max_pulls_per_banner: int = 10,
        gacha_summary: dict[str, Any] | None = None,
        current_scene: str = "",
        recent_actions: Sequence[dict[str, Any]] = (),
        depot_status: str = "",
        depot_age: str = "",
        roster_status: str = "",
        roster_age: str = "",
    ) -> dict[str, Any]:
        """Build pure, decision-free Account Fact Card JSON for the Operational Brain."""
        depot = depot or DepotSnapshot()
        cleared_set = {str(s or "").strip().upper() for s in cleared_stages if str(s or "").strip()}
        c3_set = (
            {str(s or "").strip().upper() for s in cleared_3star if str(s or "").strip()}
            if cleared_3star is not None
            else set(cleared_set)
        )
        quarantined = sorted({str(f).strip() for f in (quarantined_fields or ()) if str(f).strip()})
        stale = sorted({str(f).strip() for f in (stale_fields or ()) if str(f).strip()})
        squad = self.evaluate_core_squad(box)

        frontier: list[dict[str, Any]] = []
        frontier_fn = getattr(self.gamedata, "campaign_frontier", None)
        if callable(frontier_fn):
            try:
                raw_frontier = list(frontier_fn(cleared_set, snapshot.current_main_stage, limit=3) or [])
            except Exception:
                raw_frontier = []
            for row in raw_frontier:
                if not isinstance(row, dict) or not row.get("code"):
                    continue
                code = str(row["code"])
                sf_entry = (stage_failures or {}).get(code, {}) if isinstance(stage_failures, dict) else {}
                item: dict[str, Any] = {
                    "code": code,
                    "name": str(row.get("name") or ""),
                    "ap_cost": int(row.get("ap_cost") or 0),
                    "danger_level": str(row.get("danger_level") or ""),
                    "is_tutorial": bool(row.get("is_tutorial") or code.upper().startswith("TR-")),
                    "fail_count": int(sf_entry.get("fail_count", 0) or 0),
                }
                frontier.append(item)

        next_stage = frontier[0]["code"] if frontier else (snapshot.current_main_stage or "0-1")
        target_danger = parse_danger_level(frontier[0].get("danger_level", "")) if frontier else 0

        sanity_known = snapshot.sanity_cur >= 0 and "sanity_cur" not in quarantined
        sanity_max_known = snapshot.sanity_max > 0 and "sanity_max" not in quarantined
        lmd_known = snapshot.lmd >= 0 and "lmd" not in quarantined
        orundum_known = snapshot.orundum >= 0 and "orundum" not in quarantined

        sanity_cur = int(snapshot.sanity_cur) if sanity_known else -1
        sanity_max = int(snapshot.sanity_max) if sanity_max_known else -1
        lmd_cur = int(snapshot.lmd) if lmd_known else -1
        orundum_cur = int(snapshot.orundum) if orundum_known else -1
        sanity_overflow = bool(sanity_known and sanity_max_known and sanity_cur > sanity_max)

        infrast_unlocked = _is_infrast_unlocked(cleared_set, current_main_stage=snapshot.current_main_stage or "")
        safe_3star_farm = list_safe_3star_farm_stages(
            c3_set, now_dt=now_dt, all_resources_open=all_resources_open, server=server
        )
        unlocked_not_3star = list_unlocked_not_3star_resource_stages(
            cleared_set, c3_set, now_dt=now_dt, all_resources_open=all_resources_open, server=server
        )

        training_roadmap = self.build_training_roadmap(
            squad,
            depot,
            cleared_set,
            target_danger=target_danger,
            now_dt=now_dt,
            all_resources_open=all_resources_open,
            server=server,
        )
        gacha_status = self.evaluate_gacha_plan(
            squad=squad,
            box=box,
            depot=depot,
            orundum_cur=max(0, orundum_cur),
            allow_orundum_gacha=allow_orundum_gacha,
            gacha_policy=gacha_policy,
            reserve_orundum=gacha_reserve_orundum,
            max_pulls_per_banner=gacha_max_pulls_per_banner,
            gacha_summary=gacha_summary,
        )

        pending_user: list[str] = []
        if depot.selector_tickets:
            rec_names = "/".join(r["name"] for r in gacha_status.get("selector_recommendations", [])[:3])
            rec_hint = f"（建议优先：{rec_names}）" if rec_names else ""
            pending_user.append(
                f"仓库发现干员自选/邀请券（{', '.join(depot.selector_tickets)}）{rec_hint}，严禁擅自开启，需汇报博士拍板"
            )
        if gacha_status.get("recommendation") == "notify_soft_pity":
            pending_user.append(gacha_status["reason"])

        top_ops = [
            {
                "name": op["name"],
                "r": op["rarity"],
                "prof": op["profession"],
                "e": op["elite"],
                "lv": op["level"],
                **({"sk": op["skill_level"]} if op.get("skill_level") else {}),
            }
            for op in squad.core_ops[:10]
        ]

        card: dict[str, Any] = {
            "scene": current_scene or "UNKNOWN",
            "snapshot": {
                "stage": snapshot.current_main_stage or "未知",
                "doctor_lv": snapshot.doctor_level,
                "sanity_cur": sanity_cur,
                "sanity_max": sanity_max,
                "sanity_overflow": sanity_overflow,
                "lmd": lmd_cur,
                "orundum": orundum_cur,
                "originite_readonly_do_not_spend": snapshot.originite,
                "quarantined_fields": quarantined,
                "stale_fields": stale,
            },
            "unlocks": {
                "infrast_unlocked": infrast_unlocked,
                "all_resources_open": bool(all_resources_open),
            },
            "frontier": frontier,
            "safe_3star_farm_stages": safe_3star_farm,
            "unlocked_not_3star_resource_stages": unlocked_not_3star,
            "squad": {
                "box_count": len(box),
                "roster_status": roster_status or ("verified" if box else "unknown"),
                "roster_age": roster_age,
                "avg_eff_lv": squad.avg_effective_level,
                "has_6star": squad.has_six_star,
                "max_elite": squad.max_elite,
                "role_gaps": squad.role_gaps,
                "core_ops": top_ops,
            },
            "depot": {
                "scanned": bool(depot.updated_at),
                "status": depot_status or ("verified" if depot.updated_at else "unknown"),
                "age": depot_age,
                "updated_at": depot.updated_at,
                "total_exp": int(depot.total_exp or 0),
                "permits_single": int(depot.permits_single or 0),
                "permits_ten": int(depot.permits_ten or 0),
                "selector_tickets": list(depot.selector_tickets or []),
            },
            "training_roadmap": training_roadmap,
            "gacha_status": gacha_status,
            "friend_supports": [getattr(u, "name", "") for u in friend_supports[:6] if getattr(u, "name", "")],
            "active_events": list(active_events or ())[:3],
            "stage_failures": stage_failures or {},
            "last_mission_report": last_mission_report,
            "recent_actions": list(recent_actions or ())[-5:],
            "pending_user_decisions": pending_user,
        }
        mech_txt_fn = getattr(self.gamedata, "format_stage_mechanics_text", None)
        if next_stage and callable(mech_txt_fn):
            try:
                mech_txt = str(mech_txt_fn(next_stage, max_chars=260) or "").strip()
                if mech_txt:
                    card["next_stage_mechanics"] = mech_txt
            except Exception:
                pass
        return card

    def recommend(
        self,
        *,
        snapshot: AccountSnapshot,
        box: Sequence[dict[str, Any]],
        depot: DepotSnapshot | None = None,
        cleared_stages: Iterable[str] = (),
        cleared_3star: Iterable[str] | None = None,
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
        gacha_policy: str = "conservative_save",
        gacha_reserve_orundum: int = 18000,
        gacha_max_pulls_per_banner: int = 10,
        gacha_summary: dict[str, Any] | None = None,
        depot_status: str = "",
        depot_age: str = "",
        roster_status: str = "",
        roster_age: str = "",
    ) -> StrategicPlan:
        """Compute pure-fact StrategicPlan & persist CampaignState for WebUI (no hardcoded actions)."""
        card = self.build_fact_card(
            snapshot=snapshot,
            box=box,
            depot=depot,
            cleared_stages=cleared_stages,
            cleared_3star=cleared_3star,
            friend_supports=friend_supports,
            last_mission_report=last_mission_report,
            stage_failures=stage_failures,
            allow_orundum_gacha=allow_orundum_gacha,
            now_dt=now_dt,
            quarantined_fields=quarantined_fields,
            stale_fields=stale_fields,
            all_resources_open=all_resources_open,
            server=server,
            gacha_policy=gacha_policy,
            gacha_reserve_orundum=gacha_reserve_orundum,
            gacha_max_pulls_per_banner=gacha_max_pulls_per_banner,
            gacha_summary=gacha_summary,
            depot_status=depot_status,
            depot_age=depot_age,
            roster_status=roster_status,
            roster_age=roster_age,
        )
        frontier = card.get("frontier") or []
        next_stage = str(frontier[0]["code"]) if frontier else (snapshot.current_main_stage or "0-1")
        squad_d = card["squad"]
        safe_farm = card["safe_3star_farm_stages"]
        safe_preview = "/".join(v[-1] for v in safe_farm.values() if v) or "暂无已3★资源本"
        summary = (
            f"前沿 {next_stage}｜核心均等 {squad_d['avg_eff_lv']}｜"
            f"基建{'已开' if card['unlocks']['infrast_unlocked'] else '未开'}｜可扫3★:{safe_preview}"
        )
        phase_label = "early_progression" if int(squad_d["max_elite"]) == 0 else "mid_progression"
        prev_campaign = campaign_state or CampaignState()

        plan = StrategicPlan(
            milestone_id=f"llm_guided_{next_stage}",
            milestone_title=f"由知识驱动大脑自主运营（前沿 {next_stage}）",
            phase_label=phase_label,
            target_stage=next_stage,
            rationale=summary,
            recommended_actions=[],  # Deliberately empty: Brain decides using KB + Fact Card!
            deficit_summary={},
            core_squad_summary={
                "avg_lv": squad_d["avg_eff_lv"],
                "has_6star": squad_d["has_6star"],
                "max_elite": squad_d["max_elite"],
                "core_top6": [op["name"] for op in squad_d["core_ops"][:6]],
                "gaps": squad_d["role_gaps"][:3],
            },
            pending_user_decisions=list(card["pending_user_decisions"]),
            support_mode="auto",
            training_roadmap=card["training_roadmap"],
            gacha_plan=card["gacha_status"],
            fact_card=card,
        )

        if persist_campaign_state and self.memory is not None and hasattr(self.memory, "save_campaign_state"):
            ts = now_local().isoformat(timespec="seconds")
            updated_cs = CampaignState(
                phase_label=phase_label,
                active_milestone_id=plan.milestone_id,
                target_stage=next_stage,
                milestones=[
                    CampaignMilestone(
                        id=plan.milestone_id,
                        title=plan.milestone_title,
                        status="in_progress",
                        steps=[summary[:120]],
                        notes=summary[:180],
                    )
                ],
                core_squad=[op["name"] for op in squad_d["core_ops"][:12]],
                pending_user_decisions=list(card["pending_user_decisions"]),
                training_roadmap=card["training_roadmap"],
                gacha_plan=card["gacha_status"],
                last_strategy_summary=summary[:240],
                updated_at=ts,
            )
            if prev_campaign.milestones:
                done_prev = [m for m in prev_campaign.milestones if m.status == "completed"][-5:]
                updated_cs = updated_cs.model_copy(update={"milestones": done_prev + updated_cs.milestones})
            try:
                self.memory.save_campaign_state(updated_cs)
            except Exception:
                pass

        return plan

"""Stage C Pillars C2 & C3: Local 0-Token Mission Orchestrator and Unified Failure Attribution Bus."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import re
import threading
from typing import Any, Callable
import uuid

from ..contracts import (
    ErrorCode,
    FailureCategory,
    MissionItem,
    MissionReport,
    OperatorResourceShortage,
    RuntimeEvent,
    RuntimeState,
    ToolResult,
)

_AUTH_ERROR_RE = re.compile(r"(验证码|人机验证|滑动验证|安全验证|登录失效|账号登录|扫码登录|实名认证)")
_KILLS_RATIO_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_ELITE_CAP_RE = re.compile(r"(精英上限|等级上限|elite_cap_reached|先精英化)")
_RESOURCE_SHORTAGE_RE = re.compile(
    r"(龙门币不足|作战记录不足|经验不足|理智不足|理智耗尽|resource_exhausted|out_of_sanity)"
)
_NAV_FAILED_RE = re.compile(r"(未找到节点|未解锁|章节.*未|导航.*失败|无法直达)")
_COPILOT_MISSING_RE = re.compile(r"(无适配.*作业|未找到.*作业|copilot_missing|没有可用作业)")
_OPERATOR_RESOURCE_RETRY_DELAY = timedelta(hours=2)
_VALID_CATEGORIES = {cat.value for cat in FailureCategory}


_SUPPORTED_ACCOUNT_ACTIONS = frozenset(
    {"calibrate_telemetry", "scan_depot", "scan_box", "gacha_ten", "gacha_once", "raise_potential", "collect_mail"}
)
_VALID_SUPPORT_MODES = frozenset({"auto", "prefer", "off"})


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _new_mission_id() -> str:
    return f"mis-{uuid.uuid4().hex[:10]}"


def _new_event(kind: str, summary: str, detail: dict[str, Any] | None = None) -> RuntimeEvent:
    return RuntimeEvent(
        id=f"{kind}-{uuid.uuid4().hex[:12]}",
        timestamp=_now_iso(),
        kind=kind,  # type: ignore[arg-type]
        summary=summary,
        detail=detail or {},
    )


_SANITY_EXHAUSTED_RE = re.compile(r"(理智不足|理智耗尽|out_of_sanity)")


def _extract_kill_ratio(result: ToolResult) -> tuple[float | None, tuple[int, int] | None]:
    data = result.data if isinstance(result.data, dict) else {}
    sources: list[dict[str, Any]] = [data]
    bp = data.get("battle_progress")
    if isinstance(bp, dict):
        sources.append(bp)
    raw_attempts = data.get("attempts")
    if isinstance(raw_attempts, list):
        for item in reversed(raw_attempts):
            if isinstance(item, dict) and item.get("battle_outcome") in (None, "", "defeat"):
                sources.append(item)
                item_bp = item.get("battle_progress")
                if isinstance(item_bp, dict):
                    sources.append(item_bp)

    for src in sources:
        kills = src.get("kills")
        if kills is None:
            kills = src.get("max_kills")
        total = src.get("enemies_total") or src.get("total")
        if isinstance(kills, (int, float)) and isinstance(total, (int, float)) and total > 0:
            ratio = max(0.0, min(1.0, float(kills) / float(total)))
            return ratio, (int(kills), int(total))
        for ratio_key in ("defeat_ratio", "kill_ratio"):
            ratio_val = src.get(ratio_key)
            if isinstance(ratio_val, (int, float)):
                return max(0.0, min(1.0, float(ratio_val))), None

    text = f"{result.error or ''} {result.hint or ''}"
    m = _KILLS_RATIO_RE.search(text)
    if m:
        kills_i, total_i = int(m.group(1)), int(m.group(2))
        if total_i > 0 and kills_i <= total_i:
            return float(kills_i) / float(total_i), (kills_i, total_i)
    return None, None


def classify_failure(
    result: ToolResult,
    *,
    kind: str = "",
    is_predefined: bool = False,
    mechanics_hint: str = "",
) -> tuple[str, str]:
    """Normalize any engine/tool failure into a canonical ``FailureCategory`` and recovery hint."""
    data = result.data if isinstance(result.data, dict) else {}
    error_text = str(result.error or "").strip()
    combined_text = f"{error_text} {result.hint or ''}".strip()

    if result.code == ErrorCode.GUARD_HALTED or result.code == ErrorCode.SAFETY_BLOCKED or _AUTH_ERROR_RE.search(combined_text):
        return (
            FailureCategory.AUTH_OR_GUARD_HALTED.value,
            "安全保护或登录验证触发停机，请保持停机并通知博士处理",
        )

    outcome = str(data.get("battle_outcome") or "").lower()
    if result.code == ErrorCode.TIMEOUT:
        return (
            FailureCategory.NAV_FAILED.value if kind in {"push_stage", "farm_stage"} else FailureCategory.UNKNOWN_UI_STUCK.value,
            "执行超时，请核查当前界面、结算过渡与导航状态后再继续",
        )
    if (
        result.code in (ErrorCode.MODAL_OBSTRUCTED, ErrorCode.DEVICE_BUSY, ErrorCode.DEVICE_DISCONNECTED)
        or outcome in {"modal_obstructed", "deploy_stalled", "settlement_stuck", "loading_transition", "post_capture_failed", "unverified"}
        or (not outcome and ("遮挡" in error_text or "未知界面" in error_text))
    ):
        return (
            FailureCategory.UNKNOWN_UI_STUCK.value,
            "本地执行遇到界面阻塞，建议切入 Rescue Mode 视觉接管",
        )
    explicit = str(data.get("failure_category") or "").strip()
    if explicit in _VALID_CATEGORIES:
        hint_map = {
            FailureCategory.ELITE_CAP_REACHED.value: "已达当前精英等级上限，请改调 maa_train_operator 精英化或换练其他干员",
            FailureCategory.RESOURCE_EXHAUSTED.value: (
                "作战记录或龙门币已耗尽，严禁再次调用 enqueue_raise_operators！若需继续提练度请先刷 LS/CE 资源关，否则直接换方案或 finish_cycle 汇报"
                if kind == "raise_operator"
                else "作战记录、龙门币或理智不足，建议改刷 LS/CE 资源关或等待理智恢复"
            ),
            FailureCategory.AUTH_OR_GUARD_HALTED.value: "安全保护或登录验证触发停机，请通知博士人工介入处理",
            FailureCategory.NAV_FAILED.value: "关卡未解锁或导航未找到节点，请核查前置主线/TR教学关状态",
            FailureCategory.COPILOT_MISSING.value: "无适配低练 PRTS 作业，请交由阶段 B 本地排阵器生成剧本",
            FailureCategory.COMBAT_EARLY_LEAK.value: "开局漏怪（击杀比<25%），建议切换双先锋快攻变体 B 或检查先锋/狙击练度",
            FailureCategory.COMBAT_MID_DEFEAT.value: "中段倒T/缺伤（击杀比25%~85%），停止送理智，优先提升前排与医疗等级",
            FailureCategory.COMBAT_LATE_DEFEAT.value: "尾波惜败（击杀比>85%），微调提升核心输出等级 2~3 级后复打",
            FailureCategory.UNKNOWN_UI_STUCK.value: "遇到未知界面/遮罩阻塞，建议切换 Rescue Mode 视觉接管脱困",
        }
        return explicit, hint_map.get(explicit, result.hint or "请根据战报决策下一步")

    if _ELITE_CAP_RE.search(error_text or combined_text):
        return (
            FailureCategory.ELITE_CAP_REACHED.value,
            "已达当前精英等级上限，改调 maa_train_operator(target_elite=1) 或换练其他干员",
        )

    if _NAV_FAILED_RE.search(error_text) or (
        outcome != "defeat"
        and result.code == ErrorCode.MAA_FAILED
        and re.search(r"BattleFormationTask|BattleStartPre|BattleStartAll", error_text)
    ):
        return (
            FailureCategory.NAV_FAILED.value,
            "章节未解锁或地图搜索不到节点，请核查前置主线与 TR 教学关并修正账号快照",
        )

    # Check combat defeat telemetry BEFORE generic resource hints (e.g. _LEVELING_BREAKER_HINT mentions EXP/LMD).
    ratio, pair = _extract_kill_ratio(result)
    if is_predefined and (ratio is not None or outcome == "defeat" or bool(data.get("stage_breaker_tripped"))):
        pair_txt = f" ({pair[0]}/{pair[1]})" if pair is not None else ""
        cat = FailureCategory.COMBAT_EARLY_LEAK.value if (ratio is not None and ratio < 0.25) else FailureCategory.COMBAT_MID_DEFEAT.value
        mech_part = f" 关卡机制提示：{mechanics_hint}" if mechanics_hint else ""
        return (
            cat,
            f"预设编队教学关翻车{pair_txt}，与自身 Box 练度无关（严禁为此升级干员），请检查地形站位、部署顺序或可激活场景装置后重试/切 Rescue 接管。{mech_part}".strip(),
        )
    if ratio is not None:
        pair_txt = f" ({pair[0]}/{pair[1]})" if pair is not None else ""
        if ratio < 0.25:
            return (
                FailureCategory.COMBAT_EARLY_LEAK.value,
                f"开局漏怪{pair_txt}，击杀比<25%，建议切双低费先锋快攻变体 B 或检查开局部署/练度",
            )
        if ratio <= 0.85:
            return (
                FailureCategory.COMBAT_MID_DEFEAT.value,
                f"中段倒T/缺伤{pair_txt}，击杀比25%~85%，停止送理智并优先提升指定前排/医疗等级",
            )
        return (
            FailureCategory.COMBAT_LATE_DEFEAT.value,
            f"尾波高压惜败{pair_txt}，击杀比>85%，建议将核心输出升 2~3 级后再试",
        )

    attribution = str(data.get("attribution") or "").strip().lower()
    if attribution == "early_leak":
        return (
            FailureCategory.COMBAT_EARLY_LEAK.value,
            "开局漏怪，建议切换双先锋快攻变体 B 或检查先锋/狙击练度",
        )
    if attribution == "late_defeat":
        return (
            FailureCategory.COMBAT_LATE_DEFEAT.value,
            "尾波高压惜败，建议将核心输出升 2~3 级后再试",
        )
    if (
        attribution == "mid_defeat"
        or str(data.get("battle_outcome") or "").strip().lower() == "defeat"
        or bool(data.get("stage_breaker_tripped"))
    ):
        return (
            FailureCategory.COMBAT_MID_DEFEAT.value,
            "作战战败或已触发防死磕熔断，停止送理智并优先提升主力编队练度",
        )

    if _RESOURCE_SHORTAGE_RE.search(error_text):
        if kind == "raise_operator" and not _SANITY_EXHAUSTED_RE.search(error_text):
            return (
                FailureCategory.RESOURCE_EXHAUSTED.value,
                "作战记录或龙门币已耗尽，严禁再次调用 enqueue_raise_operators！若需继续提练度请先刷 LS/CE 资源关，否则直接换方案或 finish_cycle 汇报",
            )
        return (
            FailureCategory.RESOURCE_EXHAUSTED.value,
            "作战记录、龙门币或理智不足，请停手并按需安排刷 LS/CE 资源关",
        )

    if _COPILOT_MISSING_RE.search(combined_text):
        return (
            FailureCategory.COPILOT_MISSING.value,
            "PRTS 暂无低练适配作业，自动交由阶段 B 本地排阵器生成剧本",
        )

    if _NAV_FAILED_RE.search(combined_text):
        return (
            FailureCategory.NAV_FAILED.value,
            "章节未解锁或地图搜索不到节点，请核查前置主线与 TR 教学关并修正账号快照",
        )

    if kind in {"push_stage", "farm_stage"} and result.code == ErrorCode.MAA_FAILED:
        return (
            FailureCategory.NAV_FAILED.value,
            "MAA 未能成功进入关卡或执行导航，请核查当前页面与关卡解锁进度",
        )

    return (
        FailureCategory.UNKNOWN_UI_STUCK.value,
        result.hint or "连续本地执行受阻，建议切入 Rescue Mode 检查现场画面",
    )


class LocalMissionOrchestrator:
    """Crash-safe local host mission queue & 0-token execution hub (Pillars C2 & C3)."""

    def __init__(
        self,
        *,
        maa_toolkit: Any,
        fast_skills: Any | None,
        ui_toolkit: Any,
        system1_reflex: Any | None,
        memory: Any,
        guard: Any,
        gamedata: Any,
        state_getter: Callable[[], RuntimeState],
        state_saver: Callable[[RuntimeState], None],
        lock: threading.RLock,
    ) -> None:
        self.maa_toolkit = maa_toolkit
        self.fast_skills = fast_skills
        self.ui_toolkit = ui_toolkit
        self.system1_reflex = system1_reflex
        self.memory = memory
        self.guard = guard
        self.gamedata = gamedata
        self._get_state = state_getter
        self._save_state = state_saver
        self._lock = lock

    def has_pending_missions(self) -> bool:
        with self._lock:
            queue = getattr(self._get_state(), "mission_queue", []) or []
            return any(item.status in ("pending", "running") for item in queue)

    def _active_resource_shortage_locked(self) -> OperatorResourceShortage | None:
        shortage = self._get_state().operator_resource_shortage
        if shortage is not None and shortage.expires_at > datetime.now(timezone.utc):
            return shortage
        return None

    @staticmethod
    def _leveling_blocked(shortage: OperatorResourceShortage, *, deferred: bool = False) -> ToolResult:
        return ToolResult(
            ok=False,
            code=ErrorCode.VERIFICATION_FAILED,
            error=shortage.reason,
            data={
                "failure_category": FailureCategory.RESOURCE_EXHAUSTED.value,
                "resource_shortage": shortage.model_dump(mode="json"),
                "deferred": deferred,
            },
            hint="先刷 LS/CE 或领取资源，然后再安排升级。",
        )

    def queue_status(self) -> dict[str, Any]:
        with self._lock:
            queue = list(getattr(self._get_state(), "mission_queue", []) or [])
            shortage = self._active_resource_shortage_locked()
        counts = {"pending": 0, "running": 0, "completed": 0, "failed": 0, "skipped": 0}
        upcoming: list[dict[str, Any]] = []
        for item in queue:
            counts[item.status] = counts.get(item.status, 0) + 1
            if item.status in ("running", "pending") and len(upcoming) < 5:
                upcoming.append(
                    {
                        "id": item.id,
                        "kind": item.kind,
                        "status": item.status,
                        "target": self._mission_target(item),
                        "attempts": item.attempts,
                    }
                )
        return {
            "total": len(queue),
            "pending_total": counts["pending"] + counts["running"],
            "counts": counts,
            "upcoming": upcoming,
            "operator_resource_shortage": shortage.model_dump(mode="json") if shortage else None,
        }

    def _mission_target(self, item: MissionItem) -> str:
        params = item.params or {}
        if item.kind in ("push_stage", "farm_stage"):
            return str(params.get("stage") or params.get("fight_stage") or "")
        if item.kind == "raise_operator":
            return str(params.get("operator_name") or "")
        if item.kind == "account_action":
            return str(params.get("action") or "")
        if item.kind == "daily_routine":
            mods = params.get("modules") or []
            return ",".join(str(m) for m in mods)
        return item.id

    def _append_items(self, new_items: list[MissionItem]) -> dict[str, Any]:
        with self._lock:
            state = self._get_state()
            retained = list(getattr(state, "mission_queue", []) or [])
            # Trim older finished items so persisted runtime_state.json remains compact.
            finished = [it for it in retained if it.status in ("completed", "failed", "skipped")]
            active = [it for it in retained if it.status in ("pending", "running")]
            merged = finished[-15:] + active + new_items
            updated = state.model_copy(update={"mission_queue": merged})
            self._save_state(updated)
            return {
                "enqueued_count": len(new_items),
                "enqueued_ids": [it.id for it in new_items],
                "pending_total": len(active) + len(new_items),
            }

    def enqueue_push_stages(
        self,
        stages: list[str],
        stop_on_failure: bool = True,
        allow_auto_planner: bool = True,
        support_mode: str = "auto",
    ) -> ToolResult:
        if not isinstance(stages, list) or not stages:
            return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="enqueue_push_stages 需要非空 stages 关卡列表")
        norm_support = str(support_mode or "auto").strip().lower() or "auto"
        if norm_support not in _VALID_SUPPORT_MODES:
            return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error=f"无效 support_mode：{support_mode!r}")
        items: list[MissionItem] = []
        created_at = _now_iso()
        for raw in stages:
            code = str(raw or "").strip().upper()
            if not code:
                return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="stages 中包含空关卡代号")
            items.append(
                MissionItem(
                    id=_new_mission_id(),
                    kind="push_stage",
                    params={
                        "stage": code,
                        "allow_auto_planner": bool(allow_auto_planner),
                        "support_mode": norm_support,
                    },
                    stop_on_failure=bool(stop_on_failure),
                    created_at=created_at,
                )
            )
        summary = self._append_items(items)
        summary["stages"] = [it.params["stage"] for it in items]
        summary["support_mode"] = norm_support
        return ToolResult(ok=True, code=ErrorCode.OK, data=summary)

    def enqueue_account_action(self, action: str) -> ToolResult:
        clean_action = str(action or "").strip().lower()
        if clean_action not in _SUPPORTED_ACCOUNT_ACTIONS:
            return ToolResult(
                ok=False,
                code=ErrorCode.BAD_ARGS,
                error=f"不支持的账号动作：{action!r}（支持：{', '.join(sorted(_SUPPORTED_ACCOUNT_ACTIONS))}）",
            )
        item = MissionItem(
            id=_new_mission_id(),
            kind="account_action",
            params={"action": clean_action},
            stop_on_failure=True,
            created_at=_now_iso(),
        )
        summary = self._append_items([item])
        summary["action"] = clean_action
        return ToolResult(ok=True, code=ErrorCode.OK, data=summary)

    def enqueue_raise_operators(self, targets: list[dict[str, Any]]) -> ToolResult:
        if not isinstance(targets, list) or not targets:
            return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="enqueue_raise_operators 需要非空 targets 列表")
        items: list[MissionItem] = []
        created_at = _now_iso()
        for row in targets:
            if not isinstance(row, dict):
                return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="targets 每项必须是对象")
            op_name = str(row.get("operator_name") or row.get("name") or "").strip()
            if not op_name:
                return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="raise_operator 缺少 operator_name")
            has_goal = any(
                row.get(k) is not None for k in ("target_level", "target_elite", "target_skill_level", "skill_mastery")
            )
            if not has_goal:
                return ToolResult(
                    ok=False,
                    code=ErrorCode.BAD_ARGS,
                    error=f"干员 {op_name} 至少需要提供 target_level / target_elite / target_skill_level 之一",
                )
            params = {
                "operator_name": op_name,
                "target_level": row.get("target_level"),
                "target_elite": row.get("target_elite"),
                "target_skill_level": row.get("target_skill_level"),
                "skill_mastery": row.get("skill_mastery"),
            }
            items.append(
                MissionItem(
                    id=_new_mission_id(),
                    kind="raise_operator",
                    params=params,
                    stop_on_failure=bool(row.get("stop_on_failure", True)),
                    created_at=created_at,
                )
            )
        with self._lock:
            shortage = self._active_resource_shortage_locked()
            if shortage is not None and any(it.params["target_level"] is not None for it in items):
                return self._leveling_blocked(shortage)
            summary = self._append_items(items)
        summary["operators"] = [it.params["operator_name"] for it in items]
        return ToolResult(ok=True, code=ErrorCode.OK, data=summary)

    def enqueue_daily_routine(
        self,
        modules: list[str],
        fight_stage: str = "",
        repeat: int = 1,
        drones: str = "_NotUse",
    ) -> ToolResult:
        clean_mods = [str(m).strip().lower() for m in (modules or []) if str(m).strip()]
        clean_stage = str(fight_stage or "").strip().upper()
        if not clean_mods and not clean_stage:
            return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="enqueue_daily_routine 需要非空 modules 或 fight_stage")

        rep = max(1, int(repeat or 1))
        created_at = _now_iso()
        items: list[MissionItem] = []
        daily_mods = [m for m in clean_mods if m != "fight"] if clean_stage else list(clean_mods)
        if daily_mods:
            items.append(
                MissionItem(
                    id=_new_mission_id(),
                    kind="daily_routine",
                    params={
                        "modules": daily_mods,
                        "fight_stage": "",
                        "drones": str(drones or "_NotUse").strip() or "_NotUse",
                    },
                    stop_on_failure=False,
                    created_at=created_at,
                )
            )
        if clean_stage:
            items.append(
                MissionItem(
                    id=_new_mission_id(),
                    kind="farm_stage",
                    params={"stage": clean_stage, "repeat": rep, "drones": str(drones or "_NotUse").strip() or "_NotUse"},
                    stop_on_failure=True,
                    created_at=created_at,
                )
            )
        summary = self._append_items(items)
        return ToolResult(ok=True, code=ErrorCode.OK, data=summary)

    def _select_next_item_locked(self) -> tuple[int, MissionItem] | None:
        queue = list(getattr(self._get_state(), "mission_queue", []) or [])
        for status in ("running", "pending"):
            for idx, item in enumerate(queue):
                if item.status == status:
                    return idx, item
        return None

    def _compute_box_avg_level(self) -> float:
        get_box = getattr(self.memory, "get_box", None)
        if not callable(get_box):
            return 0.0
        rows = get_box() or []
        levels = [float(r["level"]) for r in rows if isinstance(r, dict) and isinstance(r.get("level"), (int, float))]
        if not levels:
            return 0.0
        return round(sum(levels) / len(levels), 1)

    def _stage_danger_level(self, stage: str) -> str:
        lookup = getattr(self.gamedata, "lookup_stage", None)
        if not callable(lookup) or not stage:
            return ""
        row = lookup(stage)
        if isinstance(row, dict):
            return str(row.get("danger_level") or "")
        return ""

    def _resolve_copilot_target(self, stage: str) -> str | None:
        raw = str(stage or "").strip()
        if not raw:
            return None
        if raw.startswith(("prts://", "maa://")) or raw.lower().endswith(".json"):
            return raw
        list_fn = getattr(self.memory, "list_copilots", None)
        if callable(list_fn):
            try:
                local = list_fn(raw) or []
                if local:
                    first = local[0]
                    path = first.get("path") if isinstance(first, dict) else str(first)
                    if path:
                        return str(path)
            except Exception:
                pass
        search_fn = getattr(self.maa_toolkit, "prts_search", None)
        if callable(search_fn):
            try:
                sres = search_fn(stage=raw)
                if getattr(sres, "ok", False) and isinstance(sres.data, dict):
                    rec = sres.data.get("recommended")
                    if isinstance(rec, dict) and rec.get("target"):
                        return str(rec["target"])
                    items = sres.data.get("results") or sres.data.get("copilots") or []
                    if items and isinstance(items[0], dict) and items[0].get("target"):
                        return str(items[0]["target"])
            except Exception:
                pass
        return None

    def _should_try_friend_support(self, stage: str, support_mode: str) -> bool:
        mode = str(support_mode or "auto").strip().lower()
        if mode == "off" or not stage:
            return False
        if stage.upper().startswith("TR-"):
            return False
        lookup = getattr(self.gamedata, "lookup_stage", None)
        meta = lookup(stage) if callable(lookup) else None
        if isinstance(meta, dict) and (meta.get("is_tutorial") or meta.get("is_predefined")):
            return False
        if mode == "prefer":
            return True
        # Auto mode triggers when stage already failed >= 1 or danger gap >= 8 and friend supports exist.
        get_friends = getattr(self.memory, "get_friend_supports", None)
        friends = get_friends() if callable(get_friends) else []
        if not friends:
            return False
        sf_fn = getattr(self.maa_toolkit, "get_stage_failure_status", None)
        if callable(sf_fn):
            try:
                sf = sf_fn(stage) or {}
                if int(sf.get("fail_count", 0) or 0) >= 1:
                    return True
            except Exception:
                pass
        from .strategist import parse_danger_level

        danger_val = parse_danger_level(self._stage_danger_level(stage))
        box_avg = self._compute_box_avg_level()
        return danger_val > 0 and (danger_val - box_avg) >= 8.0

    def _run_push_once(
        self,
        stage: str,
        *,
        allow_auto_planner: bool,
        support_mode: str = "auto",
        max_attempts: int = 3,
    ) -> ToolResult:
        if self._should_try_friend_support(stage, support_mode):
            find_fn = getattr(self.maa_toolkit, "find_support_carry_copilot", None)
            if callable(find_fn):
                try:
                    cand = find_fn(stage)
                except Exception:
                    cand = None
                if isinstance(cand, dict) and cand.get("uri"):
                    sup_res = self.maa_toolkit.maa_copilot(
                        target=str(cand["uri"]),
                        formation=True,
                        support_usage=2,
                        auto_navigate=True,
                    )
                    if sup_res.ok or sup_res.code in (ErrorCode.STAGE_ALREADY_CLEARED, ErrorCode.GUARD_HALTED):
                        return sup_res
        if allow_auto_planner:
            return self.maa_toolkit.maa_auto_battle(stage_code=stage, max_attempts=max_attempts, auto_navigate=True)
        target = self._resolve_copilot_target(stage)
        if not target:
            return ToolResult(
                ok=False,
                code=ErrorCode.VERIFICATION_FAILED,
                error=f"未找到关卡 {stage} 的适配本地或 PRTS 作业",
                data={"stage": stage, "failure_category": FailureCategory.COPILOT_MISSING.value},
                hint="请开启 allow_auto_planner=true 交由本地排阵器生成剧本。",
            )
        return self.maa_toolkit.maa_copilot(target=target, auto_navigate=True)

    def _execute_push_stage(self, item: MissionItem, *, stop_event: threading.Event | None) -> tuple[ToolResult, list[dict[str, Any]]]:
        stage = str(item.params.get("stage") or "").strip()
        allow_auto_planner = bool(item.params.get("allow_auto_planner", True))
        support_mode = str(item.params.get("support_mode") or "auto")
        attempts: list[dict[str, Any]] = []

        if stop_event is not None and stop_event.is_set():
            return ToolResult(ok=False, code=ErrorCode.CANCELLED, error="任务执行前收到停止信号"), attempts

        res = self._run_push_once(
            stage,
            allow_auto_planner=allow_auto_planner,
            support_mode=support_mode,
            max_attempts=3,
        )
        bp = (res.data or {}).get("battle_progress") if isinstance(res.data, dict) else None
        kills_val = (res.data or {}).get("kills") if isinstance(res.data, dict) else None
        if kills_val is None and isinstance(bp, dict):
            kills_val = bp.get("max_kills")
        total_val = (res.data or {}).get("enemies_total") if isinstance(res.data, dict) else None
        if total_val is None and isinstance(bp, dict):
            total_val = bp.get("enemies_total")

        attempts.append(
            {
                "source": "maa_auto_battle" if allow_auto_planner else "maa_copilot",
                "ok": res.ok,
                "code": res.code.value,
                "error": res.error,
                "kills": kills_val,
                "enemies_total": total_val,
                "latency_ms": res.latency_ms,
            }
        )

        # Up to 2 local System1Reflex cleanup bursts if UI obstruction halted entry.
        if (
            not res.ok
            and (res.code == ErrorCode.MODAL_OBSTRUCTED or res.data.get("battle_outcome") == "modal_obstructed")
            and self.system1_reflex is not None
            and getattr(self.system1_reflex, "enabled", False)
            and self.ui_toolkit is not None
        ):
            for _ in range(2):
                if stop_event is not None and stop_event.is_set():
                    res = ToolResult(ok=False, code=ErrorCode.CANCELLED, error="任务收到停止信号")
                    break
                burst = self.system1_reflex.run_burst(
                    self.ui_toolkit,
                    stop_event=stop_event,
                    guard=self.guard,
                )
                if stop_event is not None and stop_event.is_set():
                    res = ToolResult(ok=False, code=ErrorCode.CANCELLED, error="任务收到停止信号")
                    break
                if getattr(burst, "auth_detected", False):
                    res = ToolResult(
                        ok=False,
                        code=ErrorCode.GUARD_HALTED,
                        error=f"登录或安全验证提示：{getattr(burst, 'auth_reason', '')}",
                        data={"failure_category": FailureCategory.AUTH_OR_GUARD_HALTED.value},
                    )
                    break
                if getattr(burst, "guard_halted", False):
                    res = ToolResult(
                        ok=False,
                        code=ErrorCode.GUARD_HALTED,
                        error="安全闸门停机",
                        data={"failure_category": FailureCategory.AUTH_OR_GUARD_HALTED.value},
                    )
                    break
                if not getattr(burst, "any_changed", False):
                    break
                res = self._run_push_once(
                    stage,
                    allow_auto_planner=allow_auto_planner,
                    support_mode=support_mode,
                    max_attempts=2,
                )
                attempts.append(
                    {
                        "source": "reflex_retry",
                        "ok": res.ok,
                        "code": res.code.value,
                        "error": res.error,
                        "latency_ms": res.latency_ms,
                    }
                )
                if res.ok or not (res.code == ErrorCode.MODAL_OBSTRUCTED or res.data.get("battle_outcome") == "modal_obstructed"):
                    break

        return res, attempts

    def _current_operator_elite(self, op_name: str) -> int:
        get_box = getattr(self.memory, "get_box", None)
        if not callable(get_box):
            return 0
        try:
            for row in get_box() or ():
                if isinstance(row, dict) and str(row.get("name") or "").strip() == op_name:
                    return max(0, int(row.get("elite", 0) or 0))
        except Exception:
            pass
        return 0

    def _sync_operator_progress_to_box(
        self,
        op_name: str,
        *,
        new_level: int | None = None,
        new_elite: int | None = None,
    ) -> None:
        """Keep operator ledger/box fresh incrementally after local leveling/promotion."""
        if new_level is None and new_elite is None:
            return
        ledger = getattr(self.memory, "ledger", None)
        if ledger is not None:
            try:
                res = ledger.commit_operator_delta(op_name, new_elite=new_elite, new_level=new_level, source="orchestrator_raise")
                ledger.invalidate_fields(("lmd",), reason="operator_raise")
                if res.get("ok"):
                    return
            except Exception:
                pass
        get_box = getattr(self.memory, "get_box", None)
        save_box = getattr(self.memory, "save_box", None)
        if not callable(get_box) or not callable(save_box):
            return
        try:
            rows = list(get_box() or [])
            updated = False
            for idx, row in enumerate(rows):
                if isinstance(row, dict) and str(row.get("name") or "").strip() == op_name:
                    copy_row = dict(row)
                    if new_elite is not None and int(copy_row.get("elite", 0) or 0) < int(new_elite):
                        copy_row["elite"] = int(new_elite)
                        updated = True
                    if new_level is not None and int(copy_row.get("level", 1) or 1) != int(new_level):
                        copy_row["level"] = int(new_level)
                        updated = True
                    rows[idx] = copy_row
                    break
            if updated:
                save_box(rows)
        except Exception:
            pass

    def _execute_raise_operator(
        self,
        item: MissionItem,
        *,
        stop_event: threading.Event | None = None,
    ) -> tuple[ToolResult, list[dict[str, Any]]]:
        op_name = str(item.params.get("operator_name") or "").strip()
        target_level = item.params.get("target_level")
        target_elite = item.params.get("target_elite")
        target_skill = item.params.get("target_skill_level")
        skill_mastery = item.params.get("skill_mastery")
        attempts: list[dict[str, Any]] = []
        elite_done = False

        if stop_event is not None and stop_event.is_set():
            return ToolResult(ok=False, code=ErrorCode.CANCELLED, error="任务执行前收到停止信号"), attempts

        last_res = ToolResult(ok=True, code=ErrorCode.OK, data={"operator": op_name})
        if target_level is not None:
            with self._lock:
                shortage = self._active_resource_shortage_locked()
            if shortage is not None:
                return self._leveling_blocked(shortage, deferred=True), attempts
            if self.fast_skills is None:
                return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="fast_skills 未初始化"), attempts
            cur_elite = self._current_operator_elite(op_name)
            last_res = self.fast_skills.fast_levelup_operator(operator_name=op_name, target_level=int(target_level))
            attempts.append(
                {
                    "source": "fast_levelup_operator",
                    "ok": last_res.ok,
                    "code": last_res.code.value,
                    "error": last_res.error,
                    "data": last_res.data,
                }
            )
            if last_res.ok and isinstance(last_res.data, dict) and isinstance(last_res.data.get("after_lv"), int):
                after_lv = int(last_res.data["after_lv"])
                self._sync_operator_progress_to_box(op_name, new_level=after_lv)
                consume_fn = getattr(self.memory, "consume_depot_exp", None)
                before_lv = last_res.data.get("before_lv")
                if callable(consume_fn) and isinstance(before_lv, int) and after_lv > before_lv:
                    try:
                        from .strategist import estimate_levelup_cost

                        gd_op = self.gamedata.lookup_operator(op_name) if hasattr(self.gamedata, "lookup_operator") else None
                        rarity = int((gd_op or {}).get("rarity", 3) or 3)
                        used_exp, _ = estimate_levelup_cost(rarity, cur_elite, before_lv, after_lv)
                        consume_fn(used_exp)
                    except Exception:
                        pass
            cat = (last_res.data or {}).get("failure_category") if isinstance(last_res.data, dict) else ""
            if not last_res.ok and cat == FailureCategory.ELITE_CAP_REACHED.value and target_elite is not None:
                if stop_event is not None and stop_event.is_set():
                    return ToolResult(ok=False, code=ErrorCode.CANCELLED, error="任务收到停止信号"), attempts
                last_res = self.maa_toolkit.maa_train_operator(operator_name=op_name, target_elite=int(target_elite))
                attempts.append(
                    {
                        "source": "maa_train_operator",
                        "ok": last_res.ok,
                        "code": last_res.code.value,
                        "error": last_res.error,
                    }
                )
                if last_res.ok:
                    elite_done = True
                    self._sync_operator_progress_to_box(op_name, new_level=1, new_elite=int(target_elite))
                    if stop_event is not None and stop_event.is_set():
                        return ToolResult(ok=False, code=ErrorCode.CANCELLED, error="任务收到停止信号"), attempts
                    last_res = self.fast_skills.fast_levelup_operator(
                        operator_name=op_name, target_level=int(target_level)
                    )
                    attempts.append(
                        {
                            "source": "fast_levelup_operator_post_elite",
                            "ok": last_res.ok,
                            "code": last_res.code.value,
                            "error": last_res.error,
                        }
                    )
                    if last_res.ok and isinstance(last_res.data, dict) and isinstance(last_res.data.get("after_lv"), int):
                        after_lv_post = int(last_res.data["after_lv"])
                        self._sync_operator_progress_to_box(op_name, new_level=after_lv_post)
                        consume_fn = getattr(self.memory, "consume_depot_exp", None)
                        before_lv_post = last_res.data.get("before_lv")
                        if callable(consume_fn) and isinstance(before_lv_post, int) and after_lv_post > before_lv_post:
                            try:
                                from .strategist import estimate_levelup_cost

                                gd_op = self.gamedata.lookup_operator(op_name) if hasattr(self.gamedata, "lookup_operator") else None
                                rarity = int((gd_op or {}).get("rarity", 3) or 3)
                                used_exp, _ = estimate_levelup_cost(rarity, int(target_elite), before_lv_post, after_lv_post)
                                consume_fn(used_exp)
                            except Exception:
                                pass

        rem_elite = None if elite_done else (int(target_elite) if target_elite is not None else None)
        if last_res.ok and (rem_elite is not None or target_skill is not None or skill_mastery is not None):
            if stop_event is not None and stop_event.is_set():
                return ToolResult(ok=False, code=ErrorCode.CANCELLED, error="任务收到停止信号"), attempts
            last_res = self.maa_toolkit.maa_train_operator(
                operator_name=op_name,
                target_elite=rem_elite,
                target_skill_level=int(target_skill) if target_skill is not None else None,
                skill_mastery=skill_mastery if isinstance(skill_mastery, list) else None,
            )
            attempts.append(
                {
                    "source": "maa_train_operator",
                    "ok": last_res.ok,
                    "code": last_res.code.value,
                    "error": last_res.error,
                }
            )
            if last_res.ok and rem_elite is not None:
                self._sync_operator_progress_to_box(op_name, new_elite=rem_elite)

        return last_res, attempts

    def _execute_daily_or_farm(
        self,
        item: MissionItem,
        *,
        stop_event: threading.Event | None = None,
    ) -> tuple[ToolResult, list[dict[str, Any]]]:
        attempts: list[dict[str, Any]] = []
        if stop_event is not None and stop_event.is_set():
            return ToolResult(ok=False, code=ErrorCode.CANCELLED, error="任务执行前收到停止信号"), attempts
        drones = str(item.params.get("drones") or "_NotUse")
        if item.kind == "daily_routine":
            mods = [str(m) for m in (item.params.get("modules") or [])]
            stage = str(item.params.get("fight_stage") or "")
            res = self.maa_toolkit.maa_daily(modules=mods, fight_stage=stage, drones=drones)
            attempts.append({"source": "maa_daily", "ok": res.ok, "code": res.code.value, "error": res.error})
            return res, attempts

        stage = str(item.params.get("stage") or "")
        repeat = max(1, int(item.params.get("repeat") or 1))
        row = self.gamedata.lookup_stage(stage) if (stage and hasattr(self.gamedata, "lookup_stage")) else None
        canonical_stage = str(row.get("code") or stage).strip() if isinstance(row, dict) else (stage.strip() or stage)
        read_ledger_fn = getattr(self.memory, "read_ledger_snapshot", None)
        if callable(read_ledger_fn):
            auto_unlocked = canonical_stage.upper() in {c.upper() for c in read_ledger_fn().auto_deploy_codes()}
        else:
            is_3star_fn = getattr(self.memory, "is_stage_3star_cleared", None)
            auto_unlocked = bool(is_3star_fn(canonical_stage)) if (canonical_stage and callable(is_3star_fn)) else True

        last_res = ToolResult(ok=True, code=ErrorCode.OK, data={"stage": canonical_stage})
        if canonical_stage and not auto_unlocked:
            first_item = MissionItem(
                id=item.id,
                kind="push_stage",
                params={"stage": canonical_stage, "allow_auto_planner": True},
            )
            last_res, first_attempts = self._execute_push_stage(first_item, stop_event=stop_event)
            attempts.extend(
                first_attempts
                or [
                    {
                        "source": "farm_first_clear",
                        "ok": last_res.ok,
                        "code": last_res.code.value,
                        "error": last_res.error,
                    }
                ]
            )
            if not last_res.ok:
                return last_res, attempts
            repeat = max(0, repeat - 1)
            if repeat == 0:
                return last_res, attempts

        import inspect

        daily_fn = self.maa_toolkit.maa_daily
        supports_times = False
        try:
            sig = inspect.signature(daily_fn)
            supports_times = "fight_times" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            supports_times = False

        for idx in range(repeat):
            if stop_event is not None and stop_event.is_set():
                return ToolResult(ok=False, code=ErrorCode.CANCELLED, error="刷关循环收到停止信号"), attempts
            call_kwargs: dict[str, Any] = {"modules": ["fight"], "fight_stage": canonical_stage, "drones": drones}
            if supports_times:
                call_kwargs["fight_times"] = 1
            last_res = daily_fn(**call_kwargs)
            attempts.append(
                {
                    "source": f"farm_stage#{idx + 1}",
                    "ok": last_res.ok,
                    "code": last_res.code.value,
                    "error": last_res.error,
                    "fight_times": 1,
                }
            )
            if not last_res.ok:
                break
        return last_res, attempts

    def _execute_account_action(
        self,
        item: MissionItem,
        *,
        stop_event: threading.Event | None = None,
    ) -> tuple[ToolResult, list[dict[str, Any]]]:
        action = str(item.params.get("action") or "").strip().lower()
        attempts: list[dict[str, Any]] = []
        if stop_event is not None and stop_event.is_set():
            return ToolResult(ok=False, code=ErrorCode.CANCELLED, error="任务执行前收到停止信号"), attempts
        if action == "calibrate_telemetry":
            nav_res = self.maa_toolkit.maa_navigate(target="home")
            attempts.append({"source": "navigate_home", "ok": nav_res.ok, "code": nav_res.code.value, "error": nav_res.error})
            if not nav_res.ok:
                return nav_res, attempts
            ctrl = getattr(self.ui_toolkit, "ctrl", None) or getattr(self.maa_toolkit, "ctrl", None)
            ocr = getattr(getattr(self.ui_toolkit, "perception", None), "ocr", None) or getattr(self.maa_toolkit, "ocr", None)
            ledger = getattr(self.memory, "ledger", None)
            if ctrl is None or ocr is None or ledger is None:
                res = ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="缺少控制器/OCR/账本，无法执行首页遥测校准")
            else:
                from ..perception.account_hud import AccountHUDReader

                cal = AccountHUDReader(ocr).capture_consensus_telemetry(ctrl, ledger, scene="HOME")
                if cal.get("ok"):
                    res = ToolResult(ok=True, code=ErrorCode.OK, data=cal)
                else:
                    res = ToolResult(
                        ok=False,
                        code=ErrorCode.VERIFICATION_FAILED,
                        error=str(cal.get("error") or "首页双帧遥测校准失败"),
                        data=cal,
                    )
        elif action == "scan_depot":
            res = self.maa_toolkit.maa_scan_depot()
        elif action == "scan_box":
            res = self.maa_toolkit.maa_scan_box()
        elif action in _SUPPORTED_ACCOUNT_ACTIONS:
            res = self.maa_toolkit.maa_utility(action=action)
            if action in ("gacha_ten", "gacha_once") and res.ok:
                ledger = getattr(self.memory, "ledger", None)
                rec_fn = getattr(ledger, "record_gacha_pull", None) if ledger is not None else None
                if callable(rec_fn):
                    try:
                        rec_fn(
                            pulls=10 if action == "gacha_ten" else 1,
                            banner_type=str(item.params.get("banner_type") or "standard"),
                            cost_type=str(item.params.get("cost_type") or "orundum_or_permit"),
                        )
                    except Exception:
                        pass
        else:
            res = ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error=f"未知账号动作：{action}")
        attempts.append({"source": action, "ok": res.ok, "code": res.code.value, "error": res.error})
        return res, attempts

    def run_next_mission(
        self,
        *,
        stop_event: threading.Event | None = None,
        emit_event: Callable[[RuntimeEvent], None] | None = None,
        set_job: Callable[[str], None] | None = None,
    ) -> MissionReport | None:
        """Execute one queued mission locally at 0 LLM tokens and persist crash-safe report."""
        if self.guard is not None and self.guard.is_halted():
            reason = self.guard.status().halt_reason or "安全闸门停机"
            return MissionReport(
                mission_id="guard-precheck",
                kind="guard",
                target="",
                status="paused_guard",
                failure_category=FailureCategory.AUTH_OR_GUARD_HALTED.value,
                suggested_next=reason,
                summary=f"安全闸门已停机：{reason}",
                timestamp=_now_iso(),
            )

        with self._lock:
            picked = self._select_next_item_locked()
            if picked is None:
                return None
            idx, item = picked
            target = self._mission_target(item)
            if item.status == "running" and item.attempts >= 3:
                failed_item = item.model_copy(update={"status": "failed"})
                state = self._get_state()
                queue = list(state.mission_queue)
                queue[idx] = failed_item
                cap_report = MissionReport(
                    mission_id=item.id,
                    kind=item.kind,
                    target=target,
                    status="failed",
                    failure_category=FailureCategory.UNKNOWN_UI_STUCK.value,
                    box_avg_level=self._compute_box_avg_level(),
                    stage_danger_level=self._stage_danger_level(target),
                    suggested_next="任务连续异常中断达到上限，已终止重试并交由大脑复盘",
                    summary=f"任务 {item.kind} {target} 已连续中断 {item.attempts} 次，停止自动重跑",
                    timestamp=_now_iso(),
                )
                self._save_state(
                    state.model_copy(
                        update={
                            "mission_queue": queue,
                            "last_mission_report": cap_report.model_dump(mode="json"),
                            "last_step": cap_report.summary,
                        }
                    )
                )
                return cap_report
            running_item = item.model_copy(update={"status": "running", "attempts": item.attempts + 1})
            state = self._get_state()
            queue = list(state.mission_queue)
            queue[idx] = running_item
            self._save_state(
                state.model_copy(
                    update={
                        "mission_queue": queue,
                        "last_step": f"本地执行：{running_item.kind} {target} (第{running_item.attempts}次)",
                    }
                )
            )
            pending_total = sum(1 for it in queue if it.status in ("pending", "running"))

        job_desc = f"本地执行：{running_item.kind} {target} (余{pending_total}项)"
        if callable(set_job):
            set_job(job_desc)
        if callable(emit_event):
            emit_event(
                _new_event(
                    "phase",
                    job_desc,
                    {"mission_id": running_item.id, "kind": running_item.kind, "target": target, "attempts": running_item.attempts},
                )
            )

        try:
            if running_item.kind == "push_stage":
                res, attempts = self._execute_push_stage(running_item, stop_event=stop_event)
            elif running_item.kind == "raise_operator":
                res, attempts = self._execute_raise_operator(running_item, stop_event=stop_event)
            elif running_item.kind == "account_action":
                res, attempts = self._execute_account_action(running_item, stop_event=stop_event)
            else:
                res, attempts = self._execute_daily_or_farm(running_item, stop_event=stop_event)
        except Exception as exc:
            attempts = [{"source": running_item.kind, "ok": False, "code": ErrorCode.INTERNAL_ERROR.value, "error": str(exc)}]
            res = ToolResult(
                ok=False,
                code=ErrorCode.INTERNAL_ERROR,
                error=f"本地任务执行异常：{exc}",
            )

        treated_as_ok = bool(res.ok or res.code == ErrorCode.STAGE_ALREADY_CLEARED)
        if treated_as_ok:
            summary_txt = (
                f"关卡 {target} 已三星通关，自动跳过并推进后续任务"
                if res.code == ErrorCode.STAGE_ALREADY_CLEARED
                else f"本地已完成 {running_item.kind} {target}"
            )
            report = MissionReport(
                mission_id=running_item.id,
                kind=running_item.kind,
                target=target,
                status="completed",
                attempts=attempts,
                box_avg_level=self._compute_box_avg_level(),
                stage_danger_level=self._stage_danger_level(target),
                summary=summary_txt,
                timestamp=_now_iso(),
            )
            final_item_status: str = "completed"
        elif res.code == ErrorCode.CANCELLED:
            report = MissionReport(
                mission_id=running_item.id,
                kind=running_item.kind,
                target=target,
                status="failed",
                failure_category="",
                attempts=attempts,
                box_avg_level=self._compute_box_avg_level(),
                stage_danger_level=self._stage_danger_level(target),
                suggested_next="任务已被主动取消",
                summary=res.error or f"{running_item.kind} {target} 已取消",
                timestamp=_now_iso(),
            )
            final_item_status = "skipped"
        else:
            stage_is_predefined = False
            mechanics_hint = ""
            if running_item.kind == "push_stage" and target and self.gamedata is not None:
                lookup_fn = getattr(self.gamedata, "lookup_stage", None)
                if callable(lookup_fn):
                    srow = lookup_fn(target)
                    if isinstance(srow, dict):
                        stage_is_predefined = bool(srow.get("is_predefined") or srow.get("is_tutorial"))
                if stage_is_predefined:
                    mech_txt_fn = getattr(self.gamedata, "format_stage_mechanics_text", None)
                    if callable(mech_txt_fn):
                        try:
                            mechanics_hint = str(mech_txt_fn(target, max_chars=240) or "").strip()
                        except Exception:
                            mechanics_hint = ""
            category, suggested = classify_failure(
                res,
                kind=running_item.kind,
                is_predefined=stage_is_predefined,
                mechanics_hint=mechanics_hint,
            )
            if running_item.kind == "push_stage" and category == FailureCategory.NAV_FAILED.value and target:
                ledger = getattr(self.memory, "ledger", None)
                if ledger is not None and callable(getattr(ledger, "invalidate_fields", None)):
                    try:
                        ledger.invalidate_fields(("current_main_stage",), reason=f"nav_failed:{target}")
                    except Exception:
                        pass
            err_text = res.error or ""
            if category == FailureCategory.AUTH_OR_GUARD_HALTED.value:
                report_status = "paused_auth" if _AUTH_ERROR_RE.search(err_text) else "paused_guard"
            elif category == FailureCategory.UNKNOWN_UI_STUCK.value:
                report_status = "need_rescue"
            elif category == FailureCategory.RESOURCE_EXHAUSTED.value and _SANITY_EXHAUSTED_RE.search(err_text):
                report_status = "out_of_sanity"
            else:
                report_status = "failed"

            report = MissionReport(
                mission_id=running_item.id,
                kind=running_item.kind,
                target=target,
                status=report_status,  # type: ignore[arg-type]
                failure_category=category,
                attempts=attempts,
                box_avg_level=self._compute_box_avg_level(),
                stage_danger_level=self._stage_danger_level(target),
                suggested_next=suggested,
                summary=err_text or f"{running_item.kind} {target} 失败（{category}）",
                timestamp=_now_iso(),
            )
            final_item_status = "failed"

        with self._lock:
            state = self._get_state()
            queue = list(state.mission_queue)
            for q_idx, q_item in enumerate(queue):
                if q_item.id == running_item.id:
                    queue[q_idx] = q_item.model_copy(update={"status": final_item_status})
                    break
            if not treated_as_ok and (running_item.stop_on_failure or report.status == "out_of_sanity"):
                for q_idx, q_item in enumerate(queue):
                    if q_item.status == "pending":
                        queue[q_idx] = q_item.model_copy(update={"status": "skipped"})

            shortage = state.operator_resource_shortage
            if (
                running_item.kind == "raise_operator"
                and running_item.params.get("target_level") is not None
                and report.failure_category == FailureCategory.RESOURCE_EXHAUSTED.value
                and report.status != "out_of_sanity"
                and not res.data.get("deferred")
            ):
                shortage = OperatorResourceShortage(
                    expires_at=datetime.now(timezone.utc) + _OPERATOR_RESOURCE_RETRY_DELAY,
                    reason=report.summary,
                )
            elif res.ok and (
                running_item.kind == "farm_stage"
                or (
                    running_item.kind == "daily_routine"
                    and {"award", "infrast", "fight"}.intersection(running_item.params.get("modules") or ())
                )
            ):
                shortage = None

            report_dict = report.model_dump(mode="json")
            self._save_state(
                state.model_copy(
                    update={
                        "mission_queue": queue,
                        "last_mission_report": report_dict,
                        "operator_resource_shortage": shortage,
                        "last_step": report.summary,
                    }
                )
            )

        if callable(emit_event):
            emit_event(
                _new_event(
                    "reflex" if treated_as_ok else "error",
                    report.summary,
                    report.model_dump(mode="json"),
                )
            )

        return report

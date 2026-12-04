"""Single-Step Fixed Action Executor & Unified Failure Attribution Bus.

Replaces legacy multi-step blind mission queues with deterministic single-step atomic
execution backed by hard P0 safety guardrails:
- P0 #1: Hard SafetyGuard check (0 originite / 0 recharge) + WAL gacha pity logging.
- P0 #2: Immediate ``paused_auth`` / ``paused_guard`` classification on auth/guard triggers.
- P0 #3: Hard ``0-11`` Rhode Island Base unlock gate (auto-strips ``infrast`` before unlock).
- P0 #4: Hard 3★ auto-deploy gate on ``farm_stage`` (refuses un-3★ stages; returns safe list).
- P0 #5: Exact official EXP/LMD arithmetic pre-check & 1★/2★ EXP ban on ``raise_operator``.
- P0 #7: Consecutive identical failure circuit breaker (blocks >= 2 blind retries).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import inspect
import re
import threading
import time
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
from .strategist import (
    _is_infrast_unlocked,
    estimate_levelup_cost,
    estimate_promotion_cost,
    list_safe_3star_farm_stages,
    parse_danger_level,
)

_AUTH_ERROR_RE = re.compile(r"(验证码|人机验证|滑动验证|安全验证|登录失效|账号登录|扫码登录|实名认证)")
_KILLS_RATIO_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_ELITE_CAP_RE = re.compile(r"(精英上限|等级上限|elite_cap_reached|先精英化)")
_RESOURCE_SHORTAGE_RE = re.compile(
    r"(龙门币不足|作战记录不足|经验不足|理智不足|理智耗尽|resource_exhausted|out_of_sanity)"
)
_NAV_FAILED_RE = re.compile(r"(未找到节点|未解锁|章节.*未|导航.*失败|无法直达)")
_COPILOT_MISSING_RE = re.compile(r"(无适配.*作业|未找到.*作业|copilot_missing|没有可用作业)")
_SANITY_EXHAUSTED_RE = re.compile(r"(理智不足|理智耗尽|out_of_sanity)")
_RESOURCE_STAGE_PREFIX_RE = re.compile(r"^(?:LS|CE|AP|SK|CA|PR)-", re.IGNORECASE)
_OPERATOR_RESOURCE_RETRY_DELAY = timedelta(hours=2)
_VALID_CATEGORIES = {cat.value for cat in FailureCategory}
_VALID_SUPPORT_MODES = frozenset({"auto", "prefer", "off"})
_SUPPORTED_SYNC_SCOPES = frozenset({"home", "box", "depot", "raise_potential", "collect_mail"})


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _new_mission_id() -> str:
    return f"act-{uuid.uuid4().hex[:10]}"


def _new_event(kind: str, summary: str, detail: dict[str, Any] | None = None) -> RuntimeEvent:
    return RuntimeEvent(
        id=f"{kind}-{uuid.uuid4().hex[:12]}",
        timestamp=_now_iso(),
        kind=kind,  # type: ignore[arg-type]
        summary=summary,
        detail=detail or {},
    )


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

    if result.code in (ErrorCode.GUARD_HALTED, ErrorCode.SAFETY_BLOCKED) or _AUTH_ERROR_RE.search(combined_text):
        return (
            FailureCategory.AUTH_OR_GUARD_HALTED.value,
            "安全保护或登录验证触发停机，请保持停机并通知博士处理",
        )

    outcome = str(data.get("battle_outcome") or "").lower()
    explicit = str(data.get("failure_category") or "").strip()
    if explicit in _VALID_CATEGORIES:
        hint_map = {
            FailureCategory.ELITE_CAP_REACHED.value: "已达当前精英等级上限，请对干员执行精英化（target_elite）或换练其他核心",
            FailureCategory.RESOURCE_EXHAUSTED.value: (
                "作战记录或龙门币不足，严禁重复调用 raise_operator！请先扫荡已 3★ 的 LS/CE 资源关或领取奖励"
                if kind == "raise_operator"
                else "作战记录、龙门币或理智不足，建议扫荡已 3★ 资源关或休眠等待理智恢复"
            ),
            FailureCategory.AUTH_OR_GUARD_HALTED.value: "安全保护或登录验证触发停机，请通知博士人工介入",
            FailureCategory.NAV_FAILED.value: "关卡未解锁或未找到节点，请核查前置主线/教学关或已 3★ 清单",
            FailureCategory.COPILOT_MISSING.value: "无适配低练作业，建议开启好友助战或提升练度",
            FailureCategory.COMBAT_EARLY_LEAK.value: "开局漏怪（击杀比<25%），检查先锋费用/阻挡与对空配置",
            FailureCategory.COMBAT_MID_DEFEAT.value: "中段倒T/缺伤（击杀比25%~85%），停止硬凹，优先拉练度或借满配助战",
            FailureCategory.COMBAT_LATE_DEFEAT.value: "尾波惜败（击杀比>85%），微调提升核心输出等级或借好友助战",
            FailureCategory.UNKNOWN_UI_STUCK.value: "遇到未知界面/遮罩阻塞，建议调用 visual_rescue 视觉接管",
        }
        return explicit, hint_map.get(explicit, result.hint or "请结合知识库与战报调整策略")

    if result.code == ErrorCode.TIMEOUT:
        is_combat_timeout = bool(
            outcome
            or data.get("stall_timeout")
            or data.get("in_battle")
            or re.search(r"StallTimeout|战中|战斗|copilot|自动作战", combined_text, re.IGNORECASE)
        )
        if is_combat_timeout:
            return (
                FailureCategory.UNKNOWN_UI_STUCK.value,
                "战中或结算等待超时，请调用 visual_rescue 核查当前战斗/结算画面（不要误判主线倒退）",
            )
        return (
            FailureCategory.NAV_FAILED.value if kind in {"push_stage", "farm_stage"} else FailureCategory.UNKNOWN_UI_STUCK.value,
            "执行超时，请核查当前界面、结算过渡与导航状态或切入 visual_rescue",
        )
    if (
        result.code in (ErrorCode.MODAL_OBSTRUCTED, ErrorCode.DEVICE_BUSY, ErrorCode.DEVICE_DISCONNECTED)
        or outcome in {
            "modal_obstructed",
            "deploy_stalled",
            "settlement_stuck",
            "loading_transition",
            "post_capture_failed",
            "unverified",
            "in_battle_running",
            "in_battle_paused",
        }
        or (not outcome and ("遮挡" in error_text or "未知界面" in error_text))
    ):
        return (
            FailureCategory.UNKNOWN_UI_STUCK.value,
            "本地执行遇到界面阻塞或战局未结算，建议调用 visual_rescue 视觉查看并接管",
        )

    if _ELITE_CAP_RE.search(error_text or combined_text):
        return (
            FailureCategory.ELITE_CAP_REACHED.value,
            "已达当前精英等级上限，请对干员执行精英化或换练其他核心",
        )

    if _NAV_FAILED_RE.search(error_text) or (
        outcome != "defeat"
        and result.code == ErrorCode.MAA_FAILED
        and re.search(r"BattleFormationTask|BattleStartPre|BattleStartAll", error_text)
    ):
        return (
            FailureCategory.NAV_FAILED.value,
            "章节未解锁或地图搜索不到节点，请核查前置主线/教学关并校准首页状态",
        )

    ratio, pair = _extract_kill_ratio(result)
    if is_predefined and (ratio is not None or outcome == "defeat" or bool(data.get("stage_breaker_tripped"))):
        pair_txt = f" ({pair[0]}/{pair[1]})" if pair is not None else ""
        cat = FailureCategory.COMBAT_EARLY_LEAK.value if (ratio is not None and ratio < 0.25) else FailureCategory.COMBAT_MID_DEFEAT.value
        mech_part = f" 关卡机制提示：{mechanics_hint}" if mechanics_hint else ""
        return (
            cat,
            f"预设编队教学关翻车{pair_txt}，与自身 Box 练度无关（严禁为此升级干员），请调用 visual_rescue 按机制与聚光灯引导通关。{mech_part}".strip(),
        )
    if ratio is not None:
        pair_txt = f" ({pair[0]}/{pair[1]})" if pair is not None else ""
        if ratio < 0.25:
            return FailureCategory.COMBAT_EARLY_LEAK.value, f"开局漏怪{pair_txt}，击杀比<25%，检查开局先锋/对空配置"
        if ratio <= 0.85:
            return FailureCategory.COMBAT_MID_DEFEAT.value, f"中段倒T/缺伤{pair_txt}，击杀比25%~85%，停止硬凹并转去拉练度或借满配助战"
        return FailureCategory.COMBAT_LATE_DEFEAT.value, f"尾波高压惜败{pair_txt}，击杀比>85%，建议略微提升核心输出或借好友助战"

    attribution = str(data.get("attribution") or "").strip().lower()
    if attribution == "early_leak":
        return FailureCategory.COMBAT_EARLY_LEAK.value, "开局漏怪，检查低费先锋/阻挡与对空配置"
    if attribution in ("late_defeat", "late_pressure_or_unknown"):
        return FailureCategory.COMBAT_LATE_DEFEAT.value, "尾波高压惜败，建议略微提升核心输出或借好友助战"
    if attribution in ("mid_defeat", "mid_collapse") or outcome == "defeat" or bool(data.get("stage_breaker_tripped")):
        return FailureCategory.COMBAT_MID_DEFEAT.value, "作战战败（可尝试借好友强力助战、换阵容或提升核心练度）"

    if _RESOURCE_SHORTAGE_RE.search(error_text):
        if kind == "raise_operator" and not _SANITY_EXHAUSTED_RE.search(error_text):
            return (
                FailureCategory.RESOURCE_EXHAUSTED.value,
                "作战记录或龙门币不足，严禁重复调用 raise_operator！请先扫荡已 3★ 的 LS/CE 资源关或领取奖励",
            )
        return FailureCategory.RESOURCE_EXHAUSTED.value, "作战记录、龙门币或理智不足，请改刷已 3★ 资源关或休眠等待恢复"

    if _COPILOT_MISSING_RE.search(combined_text):
        return FailureCategory.COPILOT_MISSING.value, "PRTS 暂无低练适配作业，建议开启好友助战或由排阵器尝试"

    if _NAV_FAILED_RE.search(combined_text):
        return FailureCategory.NAV_FAILED.value, "章节未解锁或地图搜索不到节点，请核查前置主线与教学关"

    if kind in {"push_stage", "farm_stage"} and result.code == ErrorCode.MAA_FAILED:
        return FailureCategory.NAV_FAILED.value, "MAA 未能成功进入关卡，请核查当前页面与关卡解锁进度"

    return FailureCategory.UNKNOWN_UI_STUCK.value, result.hint or "本地执行受阻，建议调用 visual_rescue 检查现场画面"


class FixedActionExecutor:
    """Single-step deterministic executor for atomic Brain actions with hard P0 guardrails."""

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
        self._consecutive_fails: dict[str, int] = {}
        self._consecutive_fail_ts: dict[str, float] = {}
        self._breaker_ttl_s: float = 900.0
        self._last_home_reconcile_ts: float = 0.0
        self._home_reconcile_cooldown_s: float = 45.0
        self._recent_actions: list[dict[str, Any]] = []
        self._hud_reader: Any = None
        self._hud_reader_ocr: Any = None

    # ------------------------------------------------------------------
    # Lightweight WebUI / RuntimeState compatibility surface
    # ------------------------------------------------------------------

    def has_pending_missions(self) -> bool:
        with self._lock:
            queue = getattr(self._get_state(), "mission_queue", []) or []
            return any(item.status in ("pending", "running") for item in queue)

    def recent_actions(self, limit: int = 5) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._recent_actions[-max(1, limit) :])

    def record_rescue_resolved(self, summary: str = "") -> None:
        """Record a resolved visual rescue in recent_actions so Strategic Mode does not re-trigger rescue loops."""
        clean = str(summary or "视觉救场已完成，画面已恢复安全页").strip()[:120]
        with self._lock:
            self._recent_actions.append(
                {
                    "ts": _now_iso(),
                    "kind": "visual_rescue",
                    "target": "screen_recovery",
                    "ok": True,
                    "status": "completed",
                    "category": "",
                    "summary": clean,
                }
            )
            self._recent_actions = self._recent_actions[-10:]

    def _prune_expired_breakers_locked(self) -> None:
        now_m = time.monotonic()
        expired = [
            k
            for k, ts in self._consecutive_fail_ts.items()
            if (now_m - ts) >= self._breaker_ttl_s
        ]
        for k in expired:
            self._consecutive_fail_ts.pop(k, None)
            self._consecutive_fails.pop(k, None)

    def reset_failure_breakers(self, *, prefixes: tuple[str, ...] | None = None) -> None:
        with self._lock:
            if not prefixes:
                self._consecutive_fails.clear()
                self._consecutive_fail_ts.clear()
                return
            for k in list(self._consecutive_fails):
                if k.startswith(prefixes):
                    self._consecutive_fails.pop(k, None)
                    self._consecutive_fail_ts.pop(k, None)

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
            hint="先扫荡已 3★ 的 LS/CE 资源本或领取奖励，然后再尝试升级。",
        )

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

    def queue_status(self) -> dict[str, Any]:
        with self._lock:
            self._prune_expired_breakers_locked()
            queue = list(getattr(self._get_state(), "mission_queue", []) or [])
            shortage = self._active_resource_shortage_locked()
            breakers = {k: v for k, v in self._consecutive_fails.items() if v >= 2}
        counts = {"pending": 0, "running": 0, "completed": 0, "failed": 0, "skipped": 0}
        upcoming: list[dict[str, Any]] = []
        for item in queue:
            counts[item.status] = counts.get(item.status, 0) + 1
            if item.status in ("running", "pending") and len(upcoming) < 2:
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
            "consecutive_failure_breakers": breakers,
        }

    # ------------------------------------------------------------------
    # Internal state helpers
    # ------------------------------------------------------------------

    def _cleared_stages(self) -> tuple[set[str], set[str]]:
        read_ledger_fn = getattr(self.memory, "read_ledger_snapshot", None)
        if callable(read_ledger_fn):
            snap = read_ledger_fn()
            return (
                {str(c).strip().upper() for c in snap.cleared_stage_codes() if str(c).strip()},
                {str(c).strip().upper() for c in snap.auto_deploy_codes() if str(c).strip()},
            )
        cleared_fn = getattr(self.memory, "get_cleared_stages", None)
        cleared = {str(c).strip().upper() for c in (cleared_fn() if callable(cleared_fn) else ()) if str(c).strip()}
        c3_fn = getattr(self.memory, "get_3star_cleared_stages", None)
        c3 = {str(c).strip().upper() for c in (c3_fn() if callable(c3_fn) else cleared) if str(c).strip()}
        return cleared, c3

    def _compute_box_avg_level(self) -> float:
        get_box = getattr(self.memory, "get_box", None)
        if not callable(get_box):
            return 0.0
        rows = [r for r in (get_box() or ()) if isinstance(r, dict) and r.get("own", True)]
        if not rows:
            return 0.0
        effs = sorted(
            (int(r.get("level", 1) or 1) + int(r.get("elite", 0) or 0) * 40 for r in rows),
            reverse=True,
        )[:8]
        return round(sum(effs) / len(effs), 1) if effs else 0.0

    def _stage_danger_level(self, stage: str) -> str:
        if not stage or not hasattr(self.gamedata, "lookup_stage"):
            return ""
        meta = self.gamedata.lookup_stage(stage)
        return str(meta.get("danger_level") or "") if isinstance(meta, dict) else ""

    def _current_operator_row(self, op_name: str) -> dict[str, Any] | None:
        get_box = getattr(self.memory, "get_box", None)
        if not callable(get_box):
            return None
        try:
            for row in get_box() or ():
                if isinstance(row, dict) and str(row.get("name") or "").strip() == op_name:
                    return dict(row)
        except Exception:
            pass
        return None

    def _sync_operator_progress_to_box(
        self,
        op_name: str,
        *,
        new_level: int | None = None,
        new_elite: int | None = None,
        new_skill_level: int | None = None,
    ) -> None:
        if new_level is None and new_elite is None and new_skill_level is None:
            return
        ledger = getattr(self.memory, "ledger", None)
        if ledger is not None:
            try:
                res = ledger.commit_operator_delta(
                    op_name,
                    new_elite=new_elite,
                    new_level=new_level,
                    new_skill_level=new_skill_level,
                    source="fixed_executor_raise",
                )
                ledger.invalidate_fields(("lmd",), reason="operator_raise")
                if (new_elite is not None or new_skill_level is not None) and callable(getattr(ledger, "invalidate_depot", None)):
                    ledger.invalidate_depot(reason="operator_train")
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
            for idx, row in enumerate(rows):
                if isinstance(row, dict) and str(row.get("name") or "").strip() == op_name:
                    copy_row = dict(row)
                    if new_elite is not None and int(copy_row.get("elite", 0) or 0) < int(new_elite):
                        copy_row["elite"] = int(new_elite)
                        if new_level is None:
                            copy_row["level"] = 1
                    if new_level is not None:
                        copy_row["level"] = int(new_level)
                    if new_skill_level is not None:
                        copy_row["skill_level"] = int(new_skill_level)
                    rows[idx] = copy_row
                    save_box(rows)
                    return
        except Exception:
            pass

    def _get_hud_reader(self, ocr: Any) -> Any:
        with self._lock:
            if self._hud_reader is None or self._hud_reader_ocr is not ocr:
                from ..perception.account_hud import AccountHUDReader

                self._hud_reader = AccountHUDReader(ocr)
                self._hud_reader_ocr = ocr
            return self._hud_reader

    def _try_passive_post_action_hud(self) -> dict[str, Any] | None:
        """Opportunistically harvest live HUD telemetry if the current screen is already a resource page."""
        ledger = getattr(self.memory, "ledger", None)
        ctrl = getattr(self.ui_toolkit, "ctrl", None) or getattr(self.maa_toolkit, "ctrl", None)
        perception = getattr(self.ui_toolkit, "perception", None) or getattr(self.maa_toolkit, "_perception", None)
        ocr = (
            getattr(perception, "ocr", None)
            or getattr(self.maa_toolkit, "_ocr", None)
            or getattr(self.maa_toolkit, "ocr", None)
        )
        if ledger is None or ctrl is None or perception is None:
            return None
        cap_fn = getattr(ctrl, "screencap_bgr", None)
        obs_fn = getattr(perception, "observe", None)
        if not callable(cap_fn) or not callable(obs_fn):
            return None
        try:
            frame = cap_fn(max_age=0.0, allow_stale=False)
            if frame is None:
                return None
            obs = obs_fn(frame, mode="fast", draw_grid=False)
            scene = str(getattr(obs, "scene", "") or "").strip().upper()
            scene_conf = getattr(obs, "scene_confidence", None)
            if scene_conf is not None and float(scene_conf) < 0.65:
                return None
            if getattr(getattr(obs, "signature", None), "is_dark_modal", False) or getattr(obs, "has_spotlight", False):
                return None
            if scene in ("HOME", "TERMINAL_MAIN", "DEPOT", "GACHA_SHOP", "SHOP") and ocr is not None:
                reader = self._get_hud_reader(ocr)
                return reader.passive_harvest(
                    frame,
                    scene=scene,
                    ledger=ledger,
                    min_interval_s=0.0,
                    scene_confidence=float(scene_conf) if scene_conf is not None else None,
                )
            if scene == "STAGE_DETAIL" and self.gamedata is not None:
                from ..perception.account_hud import harvest_stage_detail_auto_deploy

                return harvest_stage_detail_auto_deploy(obs, gamedata=self.gamedata, ledger=ledger)
        except Exception:
            return None
        return None

    def _auto_reconcile_home_progress(
        self,
        *,
        reason: str,
        failed_stage: str = "",
        force: bool = False,
    ) -> dict[str, Any] | None:
        """Auto-navigate to HOME and run two-frame HUD consensus reconcile on mainline mismatch."""
        ledger = getattr(self.memory, "ledger", None)
        ctrl = getattr(self.ui_toolkit, "ctrl", None) or getattr(self.maa_toolkit, "ctrl", None)
        ocr = (
            getattr(getattr(self.ui_toolkit, "perception", None), "ocr", None)
            or getattr(self.maa_toolkit, "_ocr", None)
            or getattr(self.maa_toolkit, "ocr", None)
        )
        nav_fn = getattr(self.maa_toolkit, "maa_navigate", None)
        if (
            ledger is None
            or ctrl is None
            or ocr is None
            or not callable(nav_fn)
            or not callable(getattr(ctrl, "screencap_bgr_with_seq", None))
        ):
            return None

        if not force:
            try:
                lsnap = ledger.read_snapshot()
                main_rec = lsnap.fields.get("current_main_stage")
                main_src = str(getattr(main_rec, "source", "") or "")
                cur_stg = str(getattr(main_rec, "value", "") or "").strip().upper()
                age_s = time.monotonic() - float(self._last_home_reconcile_ts or 0.0)
                if (
                    main_src in ("hud_roi:home", "passive_hud:home")
                    and self._last_home_reconcile_ts > 0.0
                    and age_s < self._home_reconcile_cooldown_s
                    and failed_stage
                    and cur_stg
                    and failed_stage.strip().upper() != cur_stg
                ):
                    return None
            except Exception:
                pass

        try:
            self._last_home_reconcile_ts = time.monotonic()
            nav_res = nav_fn(target="home")
            if not getattr(nav_res, "ok", False):
                return {"ok": False, "error": str(getattr(nav_res, "error", "") or "navigate_home_failed")}
            cal = self._get_hud_reader(ocr).capture_consensus_telemetry(ctrl, ledger, scene="HOME")
            if not isinstance(cal, dict) or not cal.get("ok"):
                return {"ok": False, "error": str((cal or {}).get("error") or "capture_consensus_telemetry_failed")}
            rec_stage = str(
                cal.get("reconciled_stage")
                or ledger.read_snapshot().to_account_snapshot().current_main_stage
                or ""
            ).strip()
            return {
                "ok": True,
                "reason": reason,
                "failed_stage": failed_stage,
                "reconciled_stage": rec_stage,
                "retracted_stages": list(cal.get("retracted_stages") or []),
                "backfilled_stages": list(cal.get("backfilled_stages") or []),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _can_use_friend_support(self, stage: str, support_mode: str) -> bool:
        mode = str(support_mode or "auto").strip().lower()
        if mode == "off" or not stage or stage.upper().startswith("TR-"):
            return False
        lookup = getattr(self.gamedata, "lookup_stage", None)
        meta = lookup(stage) if callable(lookup) else None
        if isinstance(meta, dict) and (meta.get("is_tutorial") or meta.get("is_predefined")):
            return False
        if mode == "prefer":
            return True
        # In "auto" mode, avoid support on farmable resource stages where support blocks auto-deploy unlock.
        return not bool(_RESOURCE_STAGE_PREFIX_RE.match(stage.strip().upper()))

    def _should_try_friend_support(self, stage: str, support_mode: str) -> bool:
        if not self._can_use_friend_support(stage, support_mode):
            return False
        mode = str(support_mode or "auto").strip().lower()
        if mode == "prefer":
            return True
        sf_fn = getattr(self.maa_toolkit, "get_stage_failure_status", None)
        if callable(sf_fn):
            try:
                if int((sf_fn(stage) or {}).get("fail_count", 0) or 0) >= 1:
                    return True
            except Exception:
                pass
        danger_val = parse_danger_level(self._stage_danger_level(stage))
        return danger_val > 0 and (danger_val - self._compute_box_avg_level()) >= 8.0

    def _find_support_candidates(self, stage: str, *, max_candidates: int = 2) -> list[dict[str, Any]]:
        """Collect up to ``max_candidates`` ranked support-carry PRTS copilots (stub-safe)."""
        multi_fn = getattr(self.maa_toolkit, "find_support_carry_copilots", None)
        if callable(multi_fn):
            try:
                raw_multi = multi_fn(stage, max_candidates=max_candidates)
            except TypeError:
                try:
                    raw_multi = multi_fn(stage)
                except Exception:
                    raw_multi = None
            except Exception:
                raw_multi = None
            if isinstance(raw_multi, list):
                valid = [c for c in raw_multi if isinstance(c, dict) and c.get("uri")]
                if valid:
                    return valid[:max_candidates]
        single_fn = getattr(self.maa_toolkit, "find_support_carry_copilot", None)
        if callable(single_fn):
            try:
                cand = single_fn(stage)
            except Exception:
                cand = None
            if isinstance(cand, dict) and cand.get("uri"):
                return [cand]
        return []

    def _try_support_candidates(
        self,
        stage: str,
        *,
        extra_user_add: list[dict[str, Any]],
        max_candidates: int = 2,
    ) -> tuple[ToolResult | None, list[dict[str, Any]]]:
        """Try up to ``max_candidates`` ranked support-carry copilots for ``stage``."""
        candidates = self._find_support_candidates(stage, max_candidates=max_candidates)
        support_attempts: list[dict[str, Any]] = []
        last_sup_res: ToolResult | None = None
        if not candidates:
            return None, support_attempts

        copilot_fn = self.maa_toolkit.maa_copilot
        supports_named_kw = False
        supports_user_add_kw = False
        try:
            sig = inspect.signature(copilot_fn)
            supports_named_kw = "support_unit_name" in sig.parameters
            supports_user_add_kw = "user_additional" in sig.parameters
        except (TypeError, ValueError):
            supports_named_kw = False
            supports_user_add_kw = False

        for cand in candidates:
            uri = str(cand["uri"])
            borrowed_op = str(cand.get("borrowed_operator") or "").strip()
            if not borrowed_op:
                missing_ops = cand.get("missing_opers")
                if isinstance(missing_ops, list) and len(missing_ops) == 1:
                    m0 = str(missing_ops[0] or "").strip()
                    if m0 and not m0.startswith("组·"):
                        borrowed_op = m0
            copilot_kwargs: dict[str, Any] = {
                "target": uri,
                "formation": True,
                "support_usage": 2,
                "auto_navigate": True,
            }
            if borrowed_op and supports_named_kw:
                copilot_kwargs["support_unit_name"] = borrowed_op
            if extra_user_add and supports_user_add_kw:
                copilot_kwargs["user_additional"] = [
                    row for row in extra_user_add if row["name"] != borrowed_op
                ]
            sup_res = copilot_fn(**copilot_kwargs)
            last_sup_res = sup_res
            sup_outcome = str((sup_res.data or {}).get("battle_outcome") or "") if isinstance(sup_res.data, dict) else ""
            support_attempts.append(
                {
                    "uri": uri,
                    "title": str(cand.get("title") or "")[:60],
                    "borrowed_operator": borrowed_op,
                    "ok": sup_res.ok,
                    "code": sup_res.code.value,
                    "battle_outcome": sup_outcome,
                    "error": sup_res.error,
                }
            )
            if (
                sup_res.ok
                or sup_res.code in (
                    ErrorCode.STAGE_ALREADY_CLEARED,
                    ErrorCode.GUARD_HALTED,
                    ErrorCode.CANCELLED,
                )
                or sup_outcome in ("in_battle_running", "in_battle_paused")
            ):
                return sup_res, support_attempts

        return last_sup_res, support_attempts

    def _run_push_once(
        self,
        stage: str,
        *,
        allow_auto_planner: bool,
        support_mode: str = "auto",
        max_attempts: int = 3,
        extra_operators: Sequence[str] | None = None,
    ) -> ToolResult:
        # Break support-cleared 3★ deadlock: if a stage is 3★ cleared WITH support (normal_stars==3)
        # but auto_deploy_unlocked==0, support_mode=="off" must pass force_replay=True so maa_auto_battle
        # replays without support instead of returning STAGE_ALREADY_CLEARED!
        need_auto_deploy_replay = False
        norm_mode = str(support_mode or "auto").strip().lower()
        if norm_mode == "off":
            read_ledger_fn = getattr(self.memory, "read_ledger_snapshot", None)
            if callable(read_ledger_fn):
                try:
                    lsnap = read_ledger_fn()
                    c_up = stage.strip().upper()
                    v3 = {str(c).strip().upper() for c in lsnap.verified_3star_codes()}
                    ad = {str(c).strip().upper() for c in lsnap.auto_deploy_codes()}
                    need_auto_deploy_replay = c_up in v3 and c_up not in ad
                except Exception:
                    need_auto_deploy_replay = False

        extra_names: list[str] = []
        extra_user_add: list[dict[str, Any]] = []
        seen_extra: set[str] = set()
        for raw_op in extra_operators or ():
            name = str(raw_op or "").strip()
            if name and name not in seen_extra:
                seen_extra.add(name)
                extra_names.append(name)
                extra_user_add.append({"name": name, "skill": 0})

        support_attempts: list[dict[str, Any]] = []
        last_sup_res: ToolResult | None = None
        if self._should_try_friend_support(stage, norm_mode):
            last_sup_res, support_attempts = self._try_support_candidates(
                stage,
                extra_user_add=extra_user_add,
                max_candidates=2,
            )
            if last_sup_res is not None:
                sup_outcome = str((last_sup_res.data or {}).get("battle_outcome") or "") if isinstance(last_sup_res.data, dict) else ""
                if (
                    last_sup_res.ok
                    or last_sup_res.code in (
                        ErrorCode.STAGE_ALREADY_CLEARED,
                        ErrorCode.GUARD_HALTED,
                        ErrorCode.CANCELLED,
                    )
                    or sup_outcome in ("in_battle_running", "in_battle_paused")
                    or norm_mode == "prefer"
                ):
                    if isinstance(last_sup_res.data, dict):
                        last_sup_res.data.setdefault("execution_source", "support_copilot")
                        last_sup_res.data["support_attempts"] = support_attempts
                    return last_sup_res

        if allow_auto_planner:
            auto_kwargs: dict[str, Any] = {
                "stage_code": stage,
                "max_attempts": max_attempts,
                "auto_navigate": True,
            }
            if need_auto_deploy_replay:
                auto_kwargs["force_replay"] = True
            if extra_names:
                try:
                    sig = inspect.signature(self.maa_toolkit.maa_auto_battle)
                    if "extra_operators" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        auto_kwargs["extra_operators"] = extra_names
                except (TypeError, ValueError):
                    auto_kwargs["extra_operators"] = extra_names
            auto_res = self.maa_toolkit.maa_auto_battle(**auto_kwargs)
            auto_outcome = str((auto_res.data or {}).get("battle_outcome") or "") if isinstance(auto_res.data, dict) else ""

            # Auto-escalate to friend support when local auto-battle cannot clear the stage!
            if (
                not auto_res.ok
                and auto_res.code not in (ErrorCode.STAGE_ALREADY_CLEARED, ErrorCode.GUARD_HALTED, ErrorCode.CANCELLED)
                and auto_outcome not in ("in_battle_running", "in_battle_paused", "modal_obstructed")
                and not support_attempts
                and self._can_use_friend_support(stage, norm_mode)
            ):
                esc_res, esc_attempts = self._try_support_candidates(
                    stage,
                    extra_user_add=extra_user_add,
                    max_candidates=2,
                )
                if esc_attempts:
                    support_attempts = esc_attempts
                    if esc_res is not None:
                        esc_outcome = str((esc_res.data or {}).get("battle_outcome") or "") if isinstance(esc_res.data, dict) else ""
                        if (
                            esc_res.ok
                            or esc_res.code in (
                                ErrorCode.STAGE_ALREADY_CLEARED,
                                ErrorCode.GUARD_HALTED,
                                ErrorCode.CANCELLED,
                            )
                            or esc_outcome in ("in_battle_running", "in_battle_paused")
                        ):
                            if isinstance(esc_res.data, dict):
                                esc_res.data["execution_source"] = "support_copilot_after_auto_defeat"
                                esc_res.data["support_attempts"] = esc_attempts
                                esc_res.data["auto_battle_before_support"] = {
                                    "code": auto_res.code.value,
                                    "error": auto_res.error,
                                }
                            return esc_res
                        if isinstance(auto_res.data, dict):
                            auto_res.data["support_attempts"] = esc_attempts
                            auto_res.data["support_escalation_attempted"] = True

            if isinstance(auto_res.data, dict):
                if support_attempts and "support_escalation_attempted" not in auto_res.data:
                    auto_res.data["execution_source"] = "auto_planner_after_support_fallback"
                    auto_res.data["support_attempts"] = support_attempts
                    last_sup = support_attempts[-1]
                    auto_res.data["support_fallback_reason"] = str(last_sup.get("error") or last_sup.get("code") or "")
                else:
                    auto_res.data.setdefault("execution_source", "auto_planner")
            return auto_res
        fail_data: dict[str, Any] = {"stage": stage, "failure_category": FailureCategory.COPILOT_MISSING.value}
        if support_attempts:
            fail_data["support_attempts"] = support_attempts
        return ToolResult(
            ok=False,
            code=ErrorCode.VERIFICATION_FAILED,
            error=f"关卡 {stage} 缺少可用作业且未允许自动排阵",
            data=fail_data,
        )

    # ------------------------------------------------------------------
    # Unified single-step runner (P0 guardrails + breaker + WebUI state)
    # ------------------------------------------------------------------

    def _run_single_action(
        self,
        *,
        kind: str,
        target: str,
        params: dict[str, Any],
        runner: Callable[[], tuple[ToolResult, list[dict[str, Any]]]],
        stop_event: threading.Event | None = None,
        emit_event: Callable[[RuntimeEvent], None] | None = None,
        set_job: Callable[[str], None] | None = None,
        bypass_breaker: bool = False,
        breaker_key_override: str = "",
    ) -> tuple[ToolResult, MissionReport]:
        """Run one atomic fixed action with P0 guard, circuit breaker, and crash-safe reporting."""
        # P0 #1: Hard SafetyGuard check before touching the device.
        if self.guard is not None and self.guard.is_halted():
            reason = self.guard.status().halt_reason or "安全闸门停机"
            res = ToolResult(
                ok=False,
                code=ErrorCode.GUARD_HALTED,
                error=f"安全闸门已停机：{reason}",
                data={"failure_category": FailureCategory.AUTH_OR_GUARD_HALTED.value},
            )
            rep = MissionReport(
                mission_id="guard-precheck",
                kind=kind,
                target=target,
                status="paused_guard",
                failure_category=FailureCategory.AUTH_OR_GUARD_HALTED.value,
                suggested_next=reason,
                summary=res.error or reason,
                timestamp=_now_iso(),
            )
            return res, rep

        if stop_event is not None and stop_event.is_set():
            res = ToolResult(ok=False, code=ErrorCode.CANCELLED, error="任务执行前收到停止信号")
            rep = MissionReport(
                mission_id=_new_mission_id(),
                kind=kind,
                target=target,
                status="failed",
                failure_category="",
                summary="任务执行前收到停止信号",
                timestamp=_now_iso(),
            )
            return res, rep

        # Track consecutive failures purely as a soft advisory signal (never hard-refuse execution).
        breaker_key = breaker_key_override or f"{kind}:{target.upper()}"
        with self._lock:
            self._prune_expired_breakers_locked()
            prior_streak = self._consecutive_fails.get(breaker_key, 0)

        # Single active slot in RuntimeState.mission_queue for clean WebUI display (NO multi-step backlog).
        item = MissionItem(
            id=_new_mission_id(),
            kind=kind,  # type: ignore[arg-type]
            params=dict(params),
            status="running",
            attempts=1,
            stop_on_failure=True,
            created_at=_now_iso(),
        )
        with self._lock:
            state = self._get_state()
            finished = [it for it in (state.mission_queue or []) if it.status in ("completed", "failed", "skipped")][-10:]
            self._save_state(state.model_copy(update={"mission_queue": finished + [item]}))

        if callable(set_job):
            set_job(f"{kind} {target}".strip())

        try:
            res, attempts = runner()
        except Exception as exc:
            with self._lock:
                state = self._get_state()
                queue = [
                    (q.model_copy(update={"status": "failed"}) if q.id == item.id else q)
                    for q in (state.mission_queue or [])
                ]
                self._save_state(
                    state.model_copy(
                        update={
                            "mission_queue": queue,
                            "last_step": f"{kind} {target} 执行异常：{exc}",
                        }
                    )
                )
            raise
        treated_as_ok = bool(res.ok or res.code == ErrorCode.STAGE_ALREADY_CLEARED)

        if treated_as_ok:
            summary_ok = (
                f"已完成 {kind} {target}（已3★通关）".strip()
                if res.code == ErrorCode.STAGE_ALREADY_CLEARED
                else f"已完成 {kind} {target}".strip()
            )
            report = MissionReport(
                mission_id=item.id,
                kind=kind,
                target=target,
                status="completed",
                failure_category="",
                attempts=attempts,
                box_avg_level=self._compute_box_avg_level(),
                stage_danger_level=self._stage_danger_level(target),
                suggested_next="",
                summary=summary_ok,
                timestamp=_now_iso(),
            )
            final_status = "completed"
        else:
            stage_is_predefined = False
            mechanics_hint = ""
            if kind == "push_stage" and target and hasattr(self.gamedata, "lookup_stage"):
                srow = self.gamedata.lookup_stage(target)
                if isinstance(srow, dict):
                    stage_is_predefined = bool(srow.get("is_predefined") or srow.get("is_tutorial"))
                if stage_is_predefined and callable(getattr(self.gamedata, "format_stage_mechanics_text", None)):
                    try:
                        mechanics_hint = str(self.gamedata.format_stage_mechanics_text(target, max_chars=240) or "").strip()
                    except Exception:
                        mechanics_hint = ""
            category, suggested = classify_failure(
                res, kind=kind, is_predefined=stage_is_predefined, mechanics_hint=mechanics_hint
            )
            auto_rec: dict[str, Any] | None = None
            err_text = res.error or ""
            if kind == "push_stage" and category == FailureCategory.NAV_FAILED.value and target:
                ledger = getattr(self.memory, "ledger", None)
                if ledger is not None and callable(getattr(ledger, "invalidate_fields", None)):
                    try:
                        ledger.invalidate_fields(("current_main_stage",), reason=f"nav_failed:{target}")
                    except Exception:
                        pass
                is_resource = bool(_RESOURCE_STAGE_PREFIX_RE.match(target.strip().upper()))
                stage_row = (
                    self.gamedata.lookup_stage(target)
                    if hasattr(self.gamedata, "lookup_stage")
                    else None
                )
                is_mainline = bool(
                    not is_resource
                    and isinstance(stage_row, dict)
                    and stage_row.get("stage_type") in ("MAIN", "SUB")
                )
                if is_mainline and ("未找到节点" in err_text or "尚未解锁" in err_text or category == FailureCategory.NAV_FAILED.value):
                    auto_rec = self._auto_reconcile_home_progress(
                        reason=f"nav_failed:{target}",
                        failed_stage=target,
                    )

            if category == FailureCategory.AUTH_OR_GUARD_HALTED.value:
                rep_status = "paused_auth" if _AUTH_ERROR_RE.search(err_text) else "paused_guard"
            elif category == FailureCategory.UNKNOWN_UI_STUCK.value:
                rep_status = "need_rescue"
            elif category == FailureCategory.RESOURCE_EXHAUSTED.value and _SANITY_EXHAUSTED_RE.search(err_text):
                rep_status = "out_of_sanity"
            else:
                rep_status = "failed"

            summary_err = err_text or f"{kind} {target} 失败（{category}）"
            attempts_out = list(attempts)
            if isinstance(auto_rec, dict) and auto_rec.get("ok") and auto_rec.get("reconciled_stage"):
                rec_stage = str(auto_rec["reconciled_stage"])
                retracted = [str(s) for s in (auto_rec.get("retracted_stages") or []) if s]
                if rec_stage.upper() != target.upper() or retracted:
                    retract_part = f"，撤回误记 {','.join(retracted)}" if retracted else ""
                    reconcile_note = (
                        f"（已自动回主页校准：权威主线进度为 {rec_stage}{retract_part}；"
                        f"请直接推进 {rec_stage}，无需在地图搜寻 {target}）"
                    )
                else:
                    reconcile_note = f"（已自动回主页复核：权威主线进度确认为 {rec_stage}）"
                suggested = f"{suggested}；{reconcile_note}" if suggested else reconcile_note
                summary_err = f"{summary_err} {reconcile_note}"
                attempts_out.append(
                    {
                        "source": "auto_reconcile_home",
                        "ok": True,
                        "code": "OK",
                        "error": "",
                        "reconciled_stage": rec_stage,
                        "retracted_stages": retracted,
                    }
                )
                if rep_status == "need_rescue" and rec_stage.upper() != target.upper():
                    rep_status = "failed"
                merged_data = dict(res.data) if isinstance(res.data, dict) else {}
                merged_data["auto_reconcile"] = auto_rec
                res = res.model_copy(update={"data": merged_data, "hint": suggested})
                if callable(emit_event):
                    emit_event(
                        _new_event(
                            "reflex",
                            f"检测到 {target} 异常{reconcile_note}",
                            auto_rec,
                        )
                    )

            report = MissionReport(
                mission_id=item.id,
                kind=kind,
                target=target,
                status=rep_status,  # type: ignore[arg-type]
                failure_category=category,
                attempts=attempts_out,
                box_avg_level=self._compute_box_avg_level(),
                stage_danger_level=self._stage_danger_level(target),
                suggested_next=suggested,
                summary=summary_err,
                timestamp=_now_iso(),
            )
            final_status = "failed"

        with self._lock:
            if treated_as_ok:
                self._consecutive_fails.pop(breaker_key, None)
                self._consecutive_fail_ts.pop(breaker_key, None)
                if kind == "push_stage":
                    base_push_key = f"push_stage:{target.upper()}"
                    for k in (base_push_key, f"{base_push_key}:PREFER"):
                        self._consecutive_fails.pop(k, None)
                        self._consecutive_fail_ts.pop(k, None)
                # Progression actions unlock previously stuck actions across domains.
                clear_prefixes: tuple[str, ...] = ()
                if kind in ("farm_stage", "daily_routine"):
                    clear_prefixes = ("push_stage:", "raise_operator:")
                elif kind == "raise_operator":
                    clear_prefixes = ("push_stage:",)
                elif kind == "account_action":
                    clear_prefixes = ("push_stage:", "raise_operator:", "farm_stage:", "daily_routine:")
                elif kind == "push_stage":
                    clear_prefixes = ("farm_stage:", "raise_operator:")
                if clear_prefixes:
                    for k in [k for k in self._consecutive_fails if k.startswith(clear_prefixes)]:
                        self._consecutive_fails.pop(k, None)
                        self._consecutive_fail_ts.pop(k, None)
            elif (
                res.code != ErrorCode.CANCELLED
                and report.status not in ("out_of_sanity", "paused_auth", "paused_guard")
            ):
                self._consecutive_fails[breaker_key] = self._consecutive_fails.get(breaker_key, 0) + 1
                self._consecutive_fail_ts[breaker_key] = time.monotonic()

            self._recent_actions.append(
                {
                    "ts": report.timestamp,
                    "kind": kind,
                    "target": target,
                    "ok": treated_as_ok,
                    "status": report.status,
                    "category": report.failure_category,
                    "summary": report.summary[:120],
                }
            )
            self._recent_actions = self._recent_actions[-10:]

            state = self._get_state()
            queue = [
                (q.model_copy(update={"status": final_status}) if q.id == item.id else q)
                for q in (state.mission_queue or [])
            ]
            shortage = state.operator_resource_shortage
            res_data = res.data if isinstance(res.data, dict) else {}
            completed_runs = int(res_data.get("completed_runs", 0) or 0)
            action_name = str(params.get("action") or "").strip().lower()
            depot_now_has_exp = False
            if treated_as_ok and kind == "account_action" and action_name == "depot":
                get_depot_fn = getattr(self.memory, "get_depot", None)
                if callable(get_depot_fn):
                    try:
                        d_now = get_depot_fn()
                        depot_now_has_exp = int(getattr(d_now, "total_exp", 0) or 0) > 0
                    except Exception:
                        depot_now_has_exp = False
            if (
                kind == "raise_operator"
                and params.get("target_level") is not None
                and report.failure_category == FailureCategory.RESOURCE_EXHAUSTED.value
                and report.status != "out_of_sanity"
                and not res_data.get("deferred")
                and not res_data.get("precheck_shortage")
            ):
                shortage = OperatorResourceShortage(
                    expires_at=datetime.now(timezone.utc) + _OPERATOR_RESOURCE_RETRY_DELAY,
                    reason=report.summary,
                )
            elif (
                (kind == "farm_stage" and (treated_as_ok or completed_runs > 0))
                or (
                    treated_as_ok
                    and (
                        kind == "push_stage"
                        or (kind == "daily_routine" and {"award", "infrast", "fight"}.intersection(params.get("modules") or ()))
                        or (kind == "account_action" and action_name == "collect_mail")
                        or depot_now_has_exp
                    )
                )
            ):
                shortage = None

            self._save_state(
                state.model_copy(
                    update={
                        "mission_queue": queue,
                        "last_mission_report": report.model_dump(mode="json"),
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

        # Attach structured report metadata to ToolResult so the Brain sees exact truth immediately.
        enriched_data = dict(res.data) if isinstance(res.data, dict) else {}
        enriched_data["mission_status"] = report.status
        if not treated_as_ok:
            cur_streak = self._consecutive_fails.get(breaker_key, prior_streak)
            if cur_streak > 0:
                enriched_data["consecutive_fail_count"] = cur_streak
            if cur_streak >= 2:
                enriched_data["consecutive_failure_advisory"] = True
        if report.failure_category:
            enriched_data.setdefault("failure_category", report.failure_category)
        if report.suggested_next and not res.hint:
            res = res.model_copy(update={"data": enriched_data, "hint": report.suggested_next})
        else:
            res = res.model_copy(update={"data": enriched_data})
        return res, report

    # ------------------------------------------------------------------
    # Public single-step atomic operational actions (called by Brain tools)
    # ------------------------------------------------------------------

    def execute_collect_rewards(
        self,
        *,
        include_infrast: bool = True,
        include_recruit: bool = True,
        include_mall: bool = True,
        include_startup: bool = False,
        drones: str = "_NotUse",
        stop_event: threading.Event | None = None,
        emit_event: Callable[[RuntimeEvent], None] | None = None,
        set_job: Callable[[str], None] | None = None,
    ) -> tuple[ToolResult, MissionReport]:
        """Collect daily/mail/mission rewards with hard P0 #3 Base (0-11) unlock gate."""
        cleared, _ = self._cleared_stages()
        cur_main = ""
        try:
            get_snap = getattr(self.memory, "get_snapshot", None)
            if callable(get_snap):
                cur_main = str(getattr(get_snap(), "current_main_stage", "") or "").strip()
        except Exception:
            cur_main = ""
        infrast_unlocked = _is_infrast_unlocked(cleared, current_main_stage=cur_main)
        modules: list[str] = []
        if include_startup:
            modules.append("startup")
        modules.append("award")
        skipped_infrast = False
        if include_infrast:
            if infrast_unlocked:
                modules.append("infrast")
            else:
                skipped_infrast = True
        if include_recruit:
            modules.append("recruit")
        if include_mall and infrast_unlocked:
            modules.append("mall")

        def _run() -> tuple[ToolResult, list[dict[str, Any]]]:
            res = self.maa_toolkit.maa_daily(modules=modules, fight_stage="", drones=drones or "_NotUse")
            if res.ok:
                ledger = getattr(self.memory, "ledger", None)
                if ledger is not None:
                    try:
                        ledger.invalidate_fields(("sanity_cur", "lmd", "orundum"), reason="collect_rewards")
                        if callable(getattr(ledger, "invalidate_depot", None)):
                            ledger.invalidate_depot(reason="collect_rewards")
                        if "recruit" in modules and callable(getattr(ledger, "invalidate_roster", None)):
                            ledger.invalidate_roster(reason="collect_rewards_recruit")
                    except Exception:
                        pass
                self._try_passive_post_action_hud()
            if skipped_infrast:
                d = dict(res.data) if isinstance(res.data, dict) else {}
                d["infrast_skipped_reason"] = "未通关 0-11，罗德岛基建尚未解锁，已自动跳过 infrast/mall"
                d["executed_modules"] = list(modules)
                res = res.model_copy(update={"data": d})
            return res, [{"source": "maa_daily", "ok": res.ok, "code": res.code.value, "error": res.error}]

        return self._run_single_action(
            kind="daily_routine",
            target=",".join(modules),
            params={"modules": modules, "drones": drones},
            runner=_run,
            stop_event=stop_event,
            emit_event=emit_event,
            set_job=set_job,
        )

    def execute_farm_stage(
        self,
        *,
        stage: str,
        times: int = 1,
        drones: str = "_NotUse",
        stop_event: threading.Event | None = None,
        emit_event: Callable[[RuntimeEvent], None] | None = None,
        set_job: Callable[[str], None] | None = None,
    ) -> tuple[ToolResult, MissionReport]:
        """Auto-deploy sweep strictly limited to verified 3★ cleared stages (P0 #4)."""
        raw_stage = str(stage or "").strip()
        row = self.gamedata.lookup_stage(raw_stage) if (raw_stage and hasattr(self.gamedata, "lookup_stage")) else None
        canonical = str(row.get("code") or raw_stage).strip().upper() if isinstance(row, dict) else raw_stage.upper()
        repeat = max(1, min(10, int(times or 1)))

        _, c3 = self._cleared_stages()
        # P0 #4 HARD GATE: refuse farming any stage that is NOT verified 3★ cleared!
        if not canonical or canonical not in c3:
            safe_map = list_safe_3star_farm_stages(c3)
            safe_flat = [code for codes in safe_map.values() for code in codes]
            err = (
                f"拒绝代理刷取未 3★ 关卡 {canonical or raw_stage}！"
                f"当前今日已 3★ 可安全扫荡的资源关：{safe_flat or '暂无（请先用 push_stage 首通低阶资源关或推主线）'}。"
            )
            res = ToolResult(
                ok=False,
                code=ErrorCode.VERIFICATION_FAILED,
                error=err,
                data={
                    "stage": canonical or raw_stage,
                    "not_3star_blocked": True,
                    "safe_3star_farm_stages": safe_map,
                    "failure_category": FailureCategory.NAV_FAILED.value,
                },
                hint="只能对 safe_3star_farm_stages 调用 farm_stage；首次通关请改用 push_stage。",
            )
            rep = MissionReport(
                mission_id=_new_mission_id(),
                kind="farm_stage",
                target=canonical or raw_stage,
                status="failed",
                failure_category=FailureCategory.NAV_FAILED.value,
                suggested_next=res.hint,
                summary=err,
                timestamp=_now_iso(),
            )
            return res, rep

        def _run() -> tuple[ToolResult, list[dict[str, Any]]]:
            attempts: list[dict[str, Any]] = []
            daily_fn = self.maa_toolkit.maa_daily
            supports_times = False
            try:
                sig = inspect.signature(daily_fn)
                supports_times = "fight_times" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                supports_times = False

            last_res = ToolResult(ok=True, code=ErrorCode.OK, data={"stage": canonical, "completed_runs": 0})
            done_runs = 0
            for idx in range(repeat):
                if stop_event is not None and stop_event.is_set():
                    return ToolResult(ok=False, code=ErrorCode.CANCELLED, error="刷关循环收到停止信号"), attempts
                call_kwargs: dict[str, Any] = {"modules": ["fight"], "fight_stage": canonical, "drones": drones or "_NotUse"}
                if supports_times:
                    call_kwargs["fight_times"] = 1
                last_res = daily_fn(**call_kwargs)
                attempts.append(
                    {
                        "source": f"farm_stage#{idx + 1}",
                        "ok": last_res.ok,
                        "code": last_res.code.value,
                        "error": last_res.error,
                    }
                )
                if not last_res.ok:
                    break
                done_runs += 1
            if done_runs > 0:
                ledger = getattr(self.memory, "ledger", None)
                if ledger is not None:
                    try:
                        ledger.invalidate_fields(("sanity_cur", "lmd"), reason=f"farm_stage:{canonical}")
                        if callable(getattr(ledger, "invalidate_depot", None)):
                            ledger.invalidate_depot(reason=f"farm_stage:{canonical}")
                    except Exception:
                        pass
                self._try_passive_post_action_hud()
            if done_runs > 0 or last_res.ok:
                d = dict(last_res.data) if isinstance(last_res.data, dict) else {}
                d["stage"] = canonical
                d["completed_runs"] = done_runs
                last_res = last_res.model_copy(update={"data": d})
            return last_res, attempts

        return self._run_single_action(
            kind="farm_stage",
            target=canonical,
            params={"stage": canonical, "repeat": repeat, "drones": drones},
            runner=_run,
            stop_event=stop_event,
            emit_event=emit_event,
            set_job=set_job,
        )

    def execute_push_stage(
        self,
        *,
        stage: str,
        support_mode: str = "auto",
        allow_auto_planner: bool = True,
        extra_operators: Sequence[str] | None = None,
        stop_event: threading.Event | None = None,
        emit_event: Callable[[RuntimeEvent], None] | None = None,
        set_job: Callable[[str], None] | None = None,
    ) -> tuple[ToolResult, MissionReport]:
        """Attempt first-clear / progression push on one single stage."""
        code = str(stage or "").strip().upper()
        norm_support = str(support_mode or "auto").strip().lower()
        if norm_support not in _VALID_SUPPORT_MODES:
            norm_support = "auto"
        clean_extra = [str(op).strip() for op in (extra_operators or ()) if str(op).strip()]

        def _run() -> tuple[ToolResult, list[dict[str, Any]]]:
            attempts: list[dict[str, Any]] = []
            res = self._run_push_once(
                code,
                allow_auto_planner=allow_auto_planner,
                support_mode=norm_support,
                max_attempts=3,
                extra_operators=clean_extra,
            )
            bp = (res.data or {}).get("battle_progress") if isinstance(res.data, dict) else None
            kills_val = (res.data or {}).get("kills") if isinstance(res.data, dict) else None
            if kills_val is None and isinstance(bp, dict):
                kills_val = bp.get("max_kills")
            total_val = (res.data or {}).get("enemies_total") if isinstance(res.data, dict) else None
            if total_val is None and isinstance(bp, dict):
                total_val = bp.get("enemies_total")
            actual_source = str(
                (res.data or {}).get("execution_source")
                if isinstance(res.data, dict)
                else ""
            ) or ("maa_auto_battle" if allow_auto_planner else "maa_copilot")
            sup_log = (res.data or {}).get("support_attempts") if isinstance(res.data, dict) else None
            attempt_entry: dict[str, Any] = {
                "source": actual_source,
                "ok": res.ok,
                "code": res.code.value,
                "error": res.error,
                "kills": kills_val,
                "enemies_total": total_val,
                "latency_ms": res.latency_ms,
            }
            if isinstance(sup_log, list) and sup_log:
                attempt_entry["support_attempts"] = sup_log
            attempts.append(attempt_entry)
            if (
                not res.ok
                and (res.code == ErrorCode.MODAL_OBSTRUCTED or (isinstance(res.data, dict) and res.data.get("battle_outcome") == "modal_obstructed"))
                and self.system1_reflex is not None
                and getattr(self.system1_reflex, "enabled", False)
                and self.ui_toolkit is not None
            ):
                for _ in range(2):
                    if stop_event is not None and stop_event.is_set():
                        return ToolResult(ok=False, code=ErrorCode.CANCELLED, error="任务收到停止信号"), attempts
                    burst = self.system1_reflex.run_burst(self.ui_toolkit, stop_event=stop_event, guard=self.guard)
                    if getattr(burst, "auth_detected", False):
                        return (
                            ToolResult(
                                ok=False,
                                code=ErrorCode.GUARD_HALTED,
                                error=f"登录或安全验证提示：{getattr(burst, 'auth_reason', '')}",
                                data={"failure_category": FailureCategory.AUTH_OR_GUARD_HALTED.value},
                            ),
                            attempts,
                        )
                    if getattr(burst, "guard_halted", False):
                        return (
                            ToolResult(
                                ok=False,
                                code=ErrorCode.GUARD_HALTED,
                                error="安全闸门停机",
                                data={"failure_category": FailureCategory.AUTH_OR_GUARD_HALTED.value},
                            ),
                            attempts,
                        )
                    if not getattr(burst, "any_changed", False):
                        break
                    res = self._run_push_once(
                        code,
                        allow_auto_planner=allow_auto_planner,
                        support_mode=norm_support,
                        max_attempts=2,
                        extra_operators=clean_extra,
                    )
                    attempts.append({"source": "reflex_retry", "ok": res.ok, "code": res.code.value, "error": res.error})
                    if res.ok or res.code != ErrorCode.MODAL_OBSTRUCTED:
                        break
            if res.ok:
                self._try_passive_post_action_hud()
            return res, attempts

        return self._run_single_action(
            kind="push_stage",
            target=code,
            params={
                "stage": code,
                "support_mode": norm_support,
                "allow_auto_planner": allow_auto_planner,
                **({"extra_operators": clean_extra} if clean_extra else {}),
            },
            runner=_run,
            stop_event=stop_event,
            emit_event=emit_event,
            set_job=set_job,
            breaker_key_override=f"push_stage:{code}:PREFER" if norm_support == "prefer" else "",
        )

    def execute_raise_operator(
        self,
        *,
        operator_name: str,
        target_level: int | None = None,
        target_elite: int | None = None,
        target_skill_level: int | None = None,
        skill_mastery: list[int] | None = None,
        stop_event: threading.Event | None = None,
        emit_event: Callable[[RuntimeEvent], None] | None = None,
        set_job: Callable[[str], None] | None = None,
    ) -> tuple[ToolResult, MissionReport]:
        """Raise one operator with hard P0 #5 arithmetic pre-check & 1★/2★ EXP ban."""
        op_name = str(operator_name or "").strip()
        gd_op = self.gamedata.lookup_operator(op_name) if (op_name and hasattr(self.gamedata, "lookup_operator")) else None
        if isinstance(gd_op, dict) and gd_op.get("name"):
            op_name = str(gd_op["name"]).strip()
        op_row = self._current_operator_row(op_name)
        rarity = int(
            (op_row or {}).get("rarity")
            or (gd_op.get("rarity") if isinstance(gd_op, dict) else 3)
            or 3
        )
        cur_elite = int((op_row or {}).get("elite", 0) or 0)
        cur_lv = max(1, int((op_row or {}).get("level", 1) or 1))

        # P0 #5a: Hard ban on feeding EXP to 1★/2★ operators.
        if rarity <= 2 and target_level is not None:
            err = f"拒绝给 {rarity}★ 干员 {op_name} 投喂作战记录！1★/2★ 干员严禁消耗经验书。"
            res = ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error=err, data={"operator": op_name, "rarity": rarity})
            rep = MissionReport(
                mission_id=_new_mission_id(),
                kind="raise_operator",
                target=op_name,
                status="failed",
                failure_category="",
                summary=err,
                timestamp=_now_iso(),
            )
            return res, rep

        # P0 #5b: Exact official EXP / LMD pre-check before touching UI (respects freshness so
        # stale depot/LMD right after farming or collecting rewards never causes false shortage blocks).
        read_ledger_fn = getattr(self.memory, "read_ledger_snapshot", None)
        ledger_snap = read_ledger_fn() if callable(read_ledger_fn) else None
        get_depot = getattr(self.memory, "get_depot", None)
        depot = get_depot() if callable(get_depot) else None
        get_snap = getattr(self.memory, "get_snapshot", None)
        snap = get_snap() if callable(get_snap) else None
        depot_fresh = bool(
            depot is not None
            and getattr(depot, "updated_at", "")
            and (ledger_snap is None or ledger_snap.depot_status in ("verified", "estimated"))
        )
        lmd_fresh = bool(
            snap is not None
            and snap.lmd >= 0
            and (ledger_snap is None or "lmd" not in ledger_snap.stale_fields)
        )
        if depot_fresh or lmd_fresh:
            exp_need = 0
            lmd_need = 0
            if target_elite is not None and int(target_elite) > cur_elite:
                lmd_need += estimate_promotion_cost(rarity, int(target_elite))
                if target_level is not None and int(target_level) > 1:
                    e2, l2 = estimate_levelup_cost(rarity, int(target_elite), 1, int(target_level))
                    exp_need += e2
                    lmd_need += l2
            elif target_level is not None and int(target_level) > cur_lv:
                e1, l1 = estimate_levelup_cost(rarity, cur_elite, cur_lv, int(target_level))
                exp_need += e1
                lmd_need += l1
            exp_have = int(getattr(depot, "total_exp", 0) or 0) if depot_fresh else -1
            lmd_have = int(snap.lmd) if lmd_fresh and snap is not None else -1
            exp_short = max(0, exp_need - exp_have) if depot_fresh else 0
            lmd_short = max(0, lmd_need - lmd_have) if lmd_fresh else 0
            if exp_short > 0 or lmd_short > 0:
                err = (
                    f"养成预检资源不足（{op_name}）：经验缺口 {exp_short}（现有 {exp_have}/需 {exp_need}），"
                    f"龙门币缺口 {lmd_short}（现有 {lmd_have}/需 {lmd_need}）。请先扫荡已 3★ 的 LS/CE 资源关或领奖！"
                )
                res = ToolResult(
                    ok=False,
                    code=ErrorCode.VERIFICATION_FAILED,
                    error=err,
                    data={
                        "operator": op_name,
                        "precheck_shortage": True,
                        "failure_category": FailureCategory.RESOURCE_EXHAUSTED.value,
                        "exp_have": exp_have,
                        "exp_need": exp_need,
                        "exp_short": exp_short,
                        "lmd_have": lmd_have,
                        "lmd_need": lmd_need,
                        "lmd_short": lmd_short,
                    },
                    hint="先用 farm_stage 扫荡已 3★ 的 LS/CE 或 collect_rewards，严禁空点升级。",
                )
                rep = MissionReport(
                    mission_id=_new_mission_id(),
                    kind="raise_operator",
                    target=op_name,
                    status="failed",
                    failure_category=FailureCategory.RESOURCE_EXHAUSTED.value,
                    suggested_next=res.hint,
                    summary=err,
                    timestamp=_now_iso(),
                )
                return res, rep

        def _run() -> tuple[ToolResult, list[dict[str, Any]]]:
            from .strategist import E0_LEVEL_CAPS, E1_LEVEL_CAPS, E2_LEVEL_CAPS

            attempts: list[dict[str, Any]] = []
            elite_done = False
            last_res = ToolResult(ok=True, code=ErrorCode.OK, data={"operator": op_name})

            def _sync_level_result(res_lv: ToolResult, *, elite_for_cost: int) -> int | None:
                if not (res_lv.ok and isinstance(res_lv.data, dict) and isinstance(res_lv.data.get("after_lv"), int)):
                    return None
                after_lv = int(res_lv.data["after_lv"])
                if not res_lv.data.get("ledger_synced"):
                    self._sync_operator_progress_to_box(op_name, new_level=after_lv)
                    consume_fn = getattr(self.memory, "consume_depot_exp", None)
                    before_lv = res_lv.data.get("before_lv")
                    if callable(consume_fn) and isinstance(before_lv, int) and after_lv > before_lv:
                        try:
                            used_exp, _ = estimate_levelup_cost(rarity, elite_for_cost, before_lv, after_lv)
                            consume_fn(used_exp)
                        except Exception:
                            pass
                return after_lv

            def _invalidate_after_train() -> None:
                # Never blindly advance elite in SQLite without verified box scan; invalidate roster/depot/lmd cleanly.
                ledger = getattr(self.memory, "ledger", None)
                if ledger is not None:
                    try:
                        if callable(getattr(ledger, "invalidate_roster", None)):
                            ledger.invalidate_roster(reason="raise_operator_train")
                        ledger.invalidate_fields(("lmd",), reason="raise_operator_train")
                        if callable(getattr(ledger, "invalidate_depot", None)):
                            ledger.invalidate_depot(reason="raise_operator_train")
                    except Exception:
                        pass

            want_promotion = target_elite is not None and int(target_elite) > cur_elite
            cap_table = {0: E0_LEVEL_CAPS, 1: E1_LEVEL_CAPS, 2: E2_LEVEL_CAPS}.get(cur_elite, E0_LEVEL_CAPS)
            cur_elite_cap = int(cap_table.get(rarity, 40))

            if want_promotion:
                # Step A: Reach current elite level cap BEFORE attempting promotion.
                if cur_lv < cur_elite_cap:
                    with self._lock:
                        shortage = self._active_resource_shortage_locked()
                    if shortage is not None:
                        return self._leveling_blocked(shortage, deferred=True), attempts
                    if self.fast_skills is None:
                        return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="fast_skills 未初始化"), attempts
                    pre_res = self.fast_skills.fast_levelup_operator(operator_name=op_name, target_level=cur_elite_cap)
                    attempts.append({"source": "fast_levelup_pre_elite", "ok": pre_res.ok, "code": pre_res.code.value, "error": pre_res.error})
                    pre_cat = (pre_res.data or {}).get("failure_category") if isinstance(pre_res.data, dict) else ""
                    if pre_res.ok:
                        reached_lv = _sync_level_result(pre_res, elite_for_cost=cur_elite)
                        if reached_lv is not None and reached_lv < cur_elite_cap:
                            return (
                                ToolResult(
                                    ok=False,
                                    code=ErrorCode.VERIFICATION_FAILED,
                                    error=f"{op_name} 仅升至 LV {reached_lv}/{cur_elite_cap}（资源不足），暂无法精英化",
                                    data={
                                        "operator": op_name,
                                        "after_lv": reached_lv,
                                        "cap": cur_elite_cap,
                                        "failure_category": FailureCategory.RESOURCE_EXHAUSTED.value,
                                    },
                                    hint="先刷已 3★ 的 LS/CE 资源本补齐经验或龙门币再晋升。",
                                ),
                                attempts,
                            )
                    elif pre_cat != FailureCategory.ELITE_CAP_REACHED.value:
                        return pre_res, attempts

                # Step B: Promote (and skill/mastery if also requested) via MAA OperProgress.
                last_res = self.maa_toolkit.maa_train_operator(
                    operator_name=op_name,
                    target_elite=int(target_elite),
                    target_skill_level=int(target_skill_level) if target_skill_level is not None else None,
                    skill_mastery=skill_mastery if isinstance(skill_mastery, list) else None,
                )
                attempts.append({"source": "maa_train_operator", "ok": last_res.ok, "code": last_res.code.value, "error": last_res.error})
                if last_res.ok:
                    elite_done = True
                    _invalidate_after_train()
                    # Step C: Post-promotion levelup (e.g. E1 Lv.1 -> E1 Lv.20).
                    if target_level is not None and int(target_level) > 1 and self.fast_skills is not None:
                        post_res = self.fast_skills.fast_levelup_operator(
                            operator_name=op_name, target_level=int(target_level)
                        )
                        attempts.append(
                            {
                                "source": "fast_levelup_operator_post_elite",
                                "ok": post_res.ok,
                                "code": post_res.code.value,
                                "error": post_res.error,
                            }
                        )
                        if post_res.ok:
                            _sync_level_result(post_res, elite_for_cost=int(target_elite))
                        last_res = post_res
                if last_res.ok:
                    self._try_passive_post_action_hud()
                return last_res, attempts

            if target_level is not None:
                with self._lock:
                    shortage = self._active_resource_shortage_locked()
                if shortage is not None:
                    return self._leveling_blocked(shortage, deferred=True), attempts
                if self.fast_skills is None:
                    return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="fast_skills 未初始化"), attempts
                last_res = self.fast_skills.fast_levelup_operator(operator_name=op_name, target_level=int(target_level))
                attempts.append({"source": "fast_levelup_operator", "ok": last_res.ok, "code": last_res.code.value, "error": last_res.error})
                _sync_level_result(last_res, elite_for_cost=cur_elite)
                cat = (last_res.data or {}).get("failure_category") if isinstance(last_res.data, dict) else ""
                if not last_res.ok and cat == FailureCategory.ELITE_CAP_REACHED.value and target_elite is not None:
                    last_res = self.maa_toolkit.maa_train_operator(operator_name=op_name, target_elite=int(target_elite))
                    attempts.append({"source": "maa_train_operator", "ok": last_res.ok, "code": last_res.code.value, "error": last_res.error})
                    if last_res.ok:
                        elite_done = True
                        _invalidate_after_train()
                        last_res = self.fast_skills.fast_levelup_operator(operator_name=op_name, target_level=int(target_level))
                        attempts.append({"source": "fast_levelup_operator_post_elite", "ok": last_res.ok, "code": last_res.code.value, "error": last_res.error})
                        _sync_level_result(last_res, elite_for_cost=int(target_elite))

            rem_elite = None if elite_done else (int(target_elite) if target_elite is not None else None)
            if last_res.ok and (rem_elite is not None or target_skill_level is not None or skill_mastery is not None):
                last_res = self.maa_toolkit.maa_train_operator(
                    operator_name=op_name,
                    target_elite=rem_elite,
                    target_skill_level=int(target_skill_level) if target_skill_level is not None else None,
                    skill_mastery=skill_mastery if isinstance(skill_mastery, list) else None,
                )
                attempts.append({"source": "maa_train_operator", "ok": last_res.ok, "code": last_res.code.value, "error": last_res.error})
                if last_res.ok:
                    _invalidate_after_train()
            if last_res.ok:
                self._try_passive_post_action_hud()
            return last_res, attempts

        return self._run_single_action(
            kind="raise_operator",
            target=op_name,
            params={
                "operator_name": op_name,
                "target_level": target_level,
                "target_elite": target_elite,
                "target_skill_level": target_skill_level,
            },
            runner=_run,
            stop_event=stop_event,
            emit_event=emit_event,
            set_job=set_job,
        )

    def execute_gacha(
        self,
        *,
        mode: str = "ten",
        banner_type: str = "standard",
        stop_event: threading.Event | None = None,
        emit_event: Callable[[RuntimeEvent], None] | None = None,
        set_job: Callable[[str], None] | None = None,
    ) -> tuple[ToolResult, MissionReport]:
        """Perform headhunting (ten/once) with strict P0 #1 0-originite / SafetyGuard gate."""
        clean_mode = str(mode or "ten").strip().lower()
        action = "gacha_once" if clean_mode in ("once", "single", "1", "gacha_once") else "gacha_ten"

        if (
            self.guard is not None
            and bool(getattr(self.guard.status(), "enabled", False))
            and not bool(getattr(self.guard.status(), "allow_orundum_gacha", True))
        ):
            err = "安全设置未开启合成玉抽卡授权（allow_orundum_gacha=false），已跳过自动寻访。"
            res = ToolResult(ok=False, code=ErrorCode.SAFETY_BLOCKED, error=err, data={"failure_category": FailureCategory.AUTH_OR_GUARD_HALTED.value})
            rep = MissionReport(
                mission_id=_new_mission_id(),
                kind="account_action",
                target=action,
                status="failed",
                failure_category=FailureCategory.AUTH_OR_GUARD_HALTED.value,
                summary=err,
                timestamp=_now_iso(),
            )
            return res, rep

        def _run() -> tuple[ToolResult, list[dict[str, Any]]]:
            res = self.maa_toolkit.maa_utility(action=action)
            if res.ok:
                ledger = getattr(self.memory, "ledger", None)
                d = dict(res.data) if isinstance(res.data, dict) else {}
                if ledger is not None:
                    try:
                        ledger.invalidate_fields(("orundum",), reason=f"gacha:{action}")
                        if callable(getattr(ledger, "invalidate_depot", None)):
                            ledger.invalidate_depot(reason=f"gacha:{action}")
                        if callable(getattr(ledger, "invalidate_roster", None)):
                            ledger.invalidate_roster(reason=f"gacha:{action}")
                    except Exception:
                        pass
                    rec_fn = getattr(ledger, "record_gacha_pull", None)
                    if callable(rec_fn):
                        try:
                            pity_summary = rec_fn(
                                pulls=10 if action == "gacha_ten" else 1,
                                banner_type=banner_type or "standard",
                                cost_type="orundum_or_permit",
                            )
                            d["gacha_summary"] = pity_summary
                        except Exception:
                            pass
                self._try_passive_post_action_hud()
                d["box_sync_recommended"] = True
                res = res.model_copy(
                    update={
                        "data": d,
                        "hint": res.hint or "寻访完成（合成玉、仓库寻访凭证与干员 Box 已标脏），请尽快调用 sync_state(scope='box') 同步新干员。",
                    }
                )
            return res, [{"source": action, "ok": res.ok, "code": res.code.value, "error": res.error}]

        return self._run_single_action(
            kind="account_action",
            target=action,
            params={"action": action, "banner_type": banner_type},
            runner=_run,
            stop_event=stop_event,
            emit_event=emit_event,
            set_job=set_job,
        )

    def execute_sync_state(
        self,
        *,
        scope: str = "home",
        stop_event: threading.Event | None = None,
        emit_event: Callable[[RuntimeEvent], None] | None = None,
        set_job: Callable[[str], None] | None = None,
    ) -> tuple[ToolResult, MissionReport]:
        """Refresh authoritative telemetry (home), operator box (box), depot (depot), or mail/potential."""
        clean = str(scope or "home").strip().lower()
        alias_map = {"calibrate_telemetry": "home", "scan_box": "box", "scan_depot": "depot"}
        clean = alias_map.get(clean, clean)
        if clean not in _SUPPORTED_SYNC_SCOPES:
            err = f"不支持的 sync_state scope：{scope!r}（支持：home / box / depot / raise_potential / collect_mail）"
            res = ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error=err)
            rep = MissionReport(
                mission_id=_new_mission_id(), kind="account_action", target=clean, status="failed", summary=err, timestamp=_now_iso()
            )
            return res, rep

        def _run() -> tuple[ToolResult, list[dict[str, Any]]]:
            attempts: list[dict[str, Any]] = []
            if clean == "home":
                nav_res = self.maa_toolkit.maa_navigate(target="home")
                attempts.append({"source": "navigate_home", "ok": nav_res.ok, "code": nav_res.code.value, "error": nav_res.error})
                if not nav_res.ok:
                    return nav_res, attempts
                ctrl = getattr(self.ui_toolkit, "ctrl", None) or getattr(self.maa_toolkit, "ctrl", None)
                ocr = (
                    getattr(getattr(self.ui_toolkit, "perception", None), "ocr", None)
                    or getattr(self.maa_toolkit, "_ocr", None)
                    or getattr(self.maa_toolkit, "ocr", None)
                )
                ledger = getattr(self.memory, "ledger", None)
                if ctrl is None or ocr is None or ledger is None:
                    res = ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="缺少控制器/OCR/账本，无法执行首页遥测校准")
                else:
                    cal = self._get_hud_reader(ocr).capture_consensus_telemetry(ctrl, ledger, scene="HOME")
                    if cal.get("ok"):
                        self._last_home_reconcile_ts = time.monotonic()
                    res = (
                        ToolResult(ok=True, code=ErrorCode.OK, data=cal)
                        if cal.get("ok")
                        else ToolResult(ok=False, code=ErrorCode.VERIFICATION_FAILED, error=str(cal.get("error") or "首页双帧遥测校准失败"), data=cal)
                    )
            elif clean == "box":
                res = self.maa_toolkit.maa_scan_box()
            elif clean == "depot":
                res = self.maa_toolkit.maa_scan_depot()
            else:
                res = self.maa_toolkit.maa_utility(action=clean)
            attempts.append({"source": f"sync_{clean}", "ok": res.ok, "code": res.code.value, "error": res.error})
            return res, attempts

        return self._run_single_action(
            kind="account_action",
            target=f"sync_{clean}",
            params={"action": clean},
            runner=_run,
            stop_event=stop_event,
            emit_event=emit_event,
            set_job=set_job,
            bypass_breaker=True,
        )


# Preserve legacy symbol alias so callers importing LocalMissionOrchestrator need zero churn.
LocalMissionOrchestrator = FixedActionExecutor

"""System 1 local zero-token fast reflex executor for Dafeiyu Arknights v3.

Runs deterministic, safety-vetoed fast reflexes (<0.3s, 0 LLM tokens) on
obvious repetitive Arknights UI states detected by local OpenVINO perception
(SPLASH_LOADING, TUTORIAL_GUIDE, DIALOGUE_STORY, strictly whitelisted
POPUP_MODAL, MISSION_LIST claim buttons, VICTORY_*/DEFEAT_REFUND settlement),
and immediately hands control back to System 2 (cloud LLM) for strategic states,
unrecognized modals, safety triggers, or unchanged-frame loops.
"""

from __future__ import annotations

from base64 import b64decode
from binascii import Error as Base64Error
from collections.abc import Callable
from dataclasses import dataclass
import threading
from typing import Any
import unicodedata

from ak_v3.contracts import ErrorCode, SafetyGuardProtocol, ToolResult
from ak_v3.guard import is_captcha_screen, is_login_or_auth_screen
from ak_v3.timeutil import now_iso

_INSPECTION_CUES: tuple[str, ...] = (
    "截屏",
    "截图",
    "看一下",
    "看一眼",
    "查一下",
    "看看",
    "现状",
    "当前状态",
    "什么界面",
    "汇报",
    "报告",
    "检查一下",
)

_ACTION_OVERRIDE_CUES: tuple[str, ...] = (
    "推进",
    "推图",
    "打",
    "刷",
    "领取",
    "清日常",
    "日常",
    "运营",
    "托管",
    "跳过",
    "继续",
    "点击",
    "进入",
    "升级",
    "培养",
    "基建",
    "招募",
    "寻访",
    "抽",
)

_CANDIDATE_SCENES: frozenset[str] = frozenset(
    {
        "SPLASH_LOADING",
        "TUTORIAL_GUIDE",
        "DIALOGUE_STORY",
        "POPUP_MODAL",
        "MISSION_LIST",
        "VICTORY_3STAR",
        "VICTORY_SUB3",
        "DEFEAT_REFUND",
    }
)

_UNIVERSAL_HARD_VETO_KEYWORDS: tuple[str, ...] = (
    "充值",
    "首充",
    "月卡",
    "微信支付",
    "支付宝",
    "确认支付",
    "立即支付",
    "确认购买",
    "前往充值",
    "至纯源石",
    "消耗源石",
    "使用源石",
    "购买源石",
    "源石兑换",
    "源石恢复",
    "理智药",
    "顶液",
    "合成玉寻访",
    "寻访一次",
    "寻访十次",
    "十连寻访",
    "确认花费",
    "解雇",
    "删除账号",
    "注销账号",
    "退出登录",
    "切换账号",
    "是否放弃",
    "放弃行动",
    "撤退",
)

_MODAL_STRICT_VETO_KEYWORDS: tuple[str, ...] = (
    "源石",
    "合成玉",
    "购买",
    "消费",
    "花费",
    "支付",
    "充值",
    "寻访",
    "理智",
    "放弃",
    "撤退",
    "退出",
    "删除",
    "重置",
    "消耗",
)

_TARGET_MARK_VETO_TOKENS: tuple[str, ...] = (
    "源石",
    "购买",
    "支付",
    "充值",
    "寻访",
    "撤退",
    "放弃",
    "取消",
    "退出",
    "删除",
)

_TUTORIAL_CONTINUE_CUES: tuple[str, ...] = (
    "点击继续",
    "点击画面",
    "点击任意",
    "点击屏幕",
    "prts",
    "明白了",
    "下一步",
)

_MODAL_REWARD_CUES: tuple[str, ...] = (
    "获得物资",
    "获得奖励",
    "领取成功",
    "签到成功",
    "任务奖励",
)

_MODAL_SKIP_CONFIRM_CUES: tuple[str, ...] = (
    "是否跳过剧情",
    "跳过剧情",
    "跳过当前剧情",
    "跳过本次剧情",
)

_MODAL_PRTS_TIP_CUES: tuple[str, ...] = (
    "点击画面以继续",
    "prts提示",
    "点击任意位置继续",
    "点击屏幕继续",
)

_MODAL_ANNOUNCEMENT_CUES: tuple[str, ...] = (
    "今日不再提示",
    "活动公告",
    "系统公告",
    "版本公告",
    "累计签到",
    "见习任务",
    "新人签到",
    "签到活动",
    "特别签到",
    "今日物资筹备",
)

_SETTLEMENT_SCENES: frozenset[str] = frozenset({"VICTORY_3STAR", "VICTORY_SUB3", "DEFEAT_REFUND"})

_SETTLEMENT_CUES: tuple[str, ...] = (
    "行动结束",
    "任务失败",
    "理智返还",
    "点击画面以继续",
    "missionresults",
    "missionaccomplished",
    "operationcompleted",
    "作战简报",
    "信赖提升",
    "升级",
)


def _norm_alnum(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return "".join(ch for ch in nfkc if ch.isalnum())


def is_inspection_only_objective(objective: str) -> bool:
    """Return True when the user objective asks only to inspect/report screen state."""
    clean = str(objective or "").strip()
    if not clean:
        return False
    has_inspection = any(cue in clean for cue in _INSPECTION_CUES)
    if not has_inspection:
        return False
    has_action = any(cue in clean for cue in _ACTION_OVERRIDE_CUES)
    return not has_action


@dataclass(frozen=True)
class ReflexDecision:
    rule: str
    scene: str
    scene_confidence: float
    action: dict[str, Any]
    reason: str
    target_cls: str = ""
    target_text: str = ""


@dataclass(frozen=True)
class ReflexStepRecord:
    decision: ReflexDecision
    ok: bool
    code: str
    changed: bool
    latency_ms: int
    error: str = ""


@dataclass(frozen=True)
class ReflexBurstReport:
    steps: tuple[ReflexStepRecord, ...]
    last_result: ToolResult | None
    stop_reason: str
    any_changed: bool
    auth_detected: bool = False
    auth_reason: str = ""
    guard_halted: bool = False
    initial_result: ToolResult | None = None


def _collect_texts(obs_data: dict[str, Any], extra_error: str = "") -> list[str]:
    texts: list[str] = []
    if extra_error:
        texts.append(extra_error)
    ocr_lines = obs_data.get("ocr_lines") or []
    if isinstance(ocr_lines, list):
        for line in ocr_lines:
            txt = str(line or "").strip()
            if txt:
                texts.append(txt)
    marks = obs_data.get("marks") or []
    if isinstance(marks, list):
        for mark in marks:
            if isinstance(mark, dict):
                txt = str(mark.get("text") or "").strip()
                if txt:
                    texts.append(txt)
    for key in ("auth_reason", "modal_reason", "message", "text"):
        val = obs_data.get(key)
        if isinstance(val, str) and val.strip():
            texts.append(val.strip())
    return texts


def _pick_mark(marks: list[Any], cls_name: str, *, min_conf: float = 0.45) -> dict[str, Any] | None:
    candidates: list[tuple[float, int, dict[str, Any]]] = []
    for item in marks:
        if not isinstance(item, dict):
            continue
        if str(item.get("cls") or "").strip() != cls_name:
            continue
        if item.get("dimmed") or item.get("exhausted"):
            continue
        try:
            mark_id = int(item.get("id", 0))
            conf = float(item.get("conf", 1.0))
        except (TypeError, ValueError):
            continue
        if mark_id <= 0 or conf < min_conf:
            continue
        mark_text_norm = _norm_alnum(str(item.get("text") or ""))
        if mark_text_norm and any(tok in mark_text_norm for tok in _TARGET_MARK_VETO_TOKENS):
            continue
        candidates.append((conf, -mark_id, item))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][2]


def _push_vision_frame(result: ToolResult, on_vision_frame: Callable[[bytes], None] | None) -> None:
    if not result.image_b64 or on_vision_frame is None:
        return
    try:
        jpeg_bytes = b64decode(result.image_b64, validate=True)
        if jpeg_bytes:
            on_vision_frame(jpeg_bytes)
    except (Base64Error, ValueError):
        pass


def _check_result_auth(result: ToolResult, *, guard_enabled: bool) -> tuple[bool, str]:
    data = result.data if isinstance(result.data, dict) else {}
    if data.get("auth_required") is True:
        reason = str(data.get("auth_reason") or result.error or "检测到需要人工登录或安全验证").strip()
        return True, reason
    if result.code == ErrorCode.SAFETY_BLOCKED and str(data.get("category") or "").lower() == "auth":
        reason = str(result.error or data.get("reason") or "检测到登录或验证界面").strip()
        return True, reason
    texts = _collect_texts(data, extra_error=result.error)
    if texts:
        is_cap, cap_reason = is_captcha_screen(texts)
        if is_cap:
            return True, cap_reason
        if guard_enabled:
            is_auth, reason = is_login_or_auth_screen(texts)
            if is_auth:
                return True, reason
    return False, ""


class System1Reflex:
    """Thread-safe local zero-token reflex policy & burst runner."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        max_burst: int = 5,
        max_no_change: int = 2,
        min_scene_conf: float = 0.72,
    ) -> None:
        self._lock = threading.RLock()
        self._enabled = bool(enabled)
        self.max_burst = max(1, int(max_burst))
        self.max_no_change = max(1, int(max_no_change))
        self.min_scene_conf = float(min_scene_conf)

        self._bursts_run = 0
        self._steps_executed = 0
        self._steps_succeeded = 0
        self._vetoes = 0
        self._no_change_aborts = 0
        self._by_rule: dict[str, int] = {}
        self._last_rule = ""
        self._last_scene = ""
        self._last_at = ""

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)

    def _inc_veto(self) -> None:
        with self._lock:
            self._vetoes += 1

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self._enabled,
                "max_burst": self.max_burst,
                "max_no_change": self.max_no_change,
                "bursts_run": self._bursts_run,
                "steps_executed": self._steps_executed,
                "steps_succeeded": self._steps_succeeded,
                "llm_calls_saved": self._steps_executed,
                "vetoes": self._vetoes,
                "no_change_aborts": self._no_change_aborts,
                "by_rule": dict(self._by_rule),
                "last_rule": self._last_rule,
                "last_scene": self._last_scene,
                "last_at": self._last_at,
            }

    def decide(
        self,
        obs_data: dict[str, Any],
        *,
        objective: str = "",
        blind_tap_count: int = 0,
    ) -> ReflexDecision | None:
        """Return a safe zero-token action for deterministic UI states, else None."""
        if not self.enabled:
            return None
        if is_inspection_only_objective(objective):
            return None

        scene = str(obs_data.get("scene") or "").strip()
        try:
            scene_conf = float(obs_data.get("scene_confidence") or 0.0)
        except (TypeError, ValueError):
            scene_conf = 0.0

        if not scene or scene_conf < self.min_scene_conf:
            return None
        if scene not in _CANDIDATE_SCENES:
            return None

        marks = obs_data.get("marks") or []
        if not isinstance(marks, list):
            marks = []

        all_texts = _collect_texts(obs_data)
        joined_norm = "".join(_norm_alnum(t) for t in all_texts)

        # Rule 0: Absolute Safety Veto
        if all_texts:
            cap_hit, _ = is_captcha_screen(all_texts)
            auth_hit, _ = is_login_or_auth_screen(all_texts)
            if cap_hit or auth_hit:
                self._inc_veto()
                return None

        if joined_norm and any(kw in joined_norm for kw in _UNIVERSAL_HARD_VETO_KEYWORDS):
            self._inc_veto()
            return None

        # Rule 1: SPLASH_LOADING
        if scene == "SPLASH_LOADING" and scene_conf >= 0.80:
            return ReflexDecision(
                rule="splash_wait",
                scene=scene,
                scene_confidence=scene_conf,
                action={"type": "wait", "seconds": 1.5},
                reason="加载过渡中，本地短等待 1.5s",
            )

        # Rule 2: TUTORIAL_GUIDE
        if scene == "TUTORIAL_GUIDE" and scene_conf >= 0.75:
            if any(cue in joined_norm for cue in _MODAL_SKIP_CONFIRM_CUES):
                confirm_mark = _pick_mark(marks, "btn_confirm", min_conf=0.50)
                if confirm_mark is not None:
                    return ReflexDecision(
                        rule="dialogue_skip_confirm",
                        scene=scene,
                        scene_confidence=scene_conf,
                        action={"type": "click_mark", "mark_id": int(confirm_mark["id"])},
                        reason=f"确认跳过剧情 [{confirm_mark['id']}]",
                        target_cls="btn_confirm",
                        target_text=str(confirm_mark.get("text") or ""),
                    )

            spotlight_mark = _pick_mark(marks, "tutorial_spotlight", min_conf=0.45)
            if spotlight_mark is not None:
                return ReflexDecision(
                    rule="tutorial_spotlight",
                    scene=scene,
                    scene_confidence=scene_conf,
                    action={"type": "click_mark", "mark_id": int(spotlight_mark["id"])},
                    reason=f"点击教学聚光灯标记 [{spotlight_mark['id']}]",
                    target_cls="tutorial_spotlight",
                    target_text=str(spotlight_mark.get("text") or ""),
                )

            skip_mark = _pick_mark(marks, "skip_btn", min_conf=0.50)
            if skip_mark is not None:
                return ReflexDecision(
                    rule="tutorial_skip",
                    scene=scene,
                    scene_confidence=scene_conf,
                    action={"type": "click_mark", "mark_id": int(skip_mark["id"])},
                    reason=f"点击教学跳过按钮 [{skip_mark['id']}]",
                    target_cls="skip_btn",
                    target_text=str(skip_mark.get("text") or ""),
                )

            spotlight_boxes = obs_data.get("spotlight_boxes") or []
            if (
                not spotlight_boxes
                and blind_tap_count < 2
                and any(cue in joined_norm for cue in _TUTORIAL_CONTINUE_CUES)
            ):
                return ReflexDecision(
                    rule="tutorial_continue_tap",
                    scene=scene,
                    scene_confidence=scene_conf,
                    action={"type": "tap", "x": 640, "y": 360},
                    reason="教学提示点击画面继续",
                )
            return None

        # Rule 3: DIALOGUE_STORY
        if scene == "DIALOGUE_STORY" and scene_conf >= 0.75:
            if any(cue in joined_norm for cue in _MODAL_SKIP_CONFIRM_CUES):
                confirm_mark = _pick_mark(marks, "btn_confirm", min_conf=0.50)
                if confirm_mark is not None:
                    return ReflexDecision(
                        rule="dialogue_skip_confirm",
                        scene=scene,
                        scene_confidence=scene_conf,
                        action={"type": "click_mark", "mark_id": int(confirm_mark["id"])},
                        reason=f"确认跳过剧情 [{confirm_mark['id']}]",
                        target_cls="btn_confirm",
                        target_text=str(confirm_mark.get("text") or ""),
                    )

            skip_mark = _pick_mark(marks, "skip_btn", min_conf=0.50)
            if skip_mark is not None:
                return ReflexDecision(
                    rule="dialogue_skip",
                    scene=scene,
                    scene_confidence=scene_conf,
                    action={"type": "click_mark", "mark_id": int(skip_mark["id"])},
                    reason=f"点击剧情跳过按钮 [{skip_mark['id']}]",
                    target_cls="skip_btn",
                    target_text=str(skip_mark.get("text") or ""),
                )

            if "跳过" in joined_norm:
                confirm_mark = _pick_mark(marks, "btn_confirm", min_conf=0.50)
                if confirm_mark is not None:
                    return ReflexDecision(
                        rule="dialogue_skip_confirm",
                        scene=scene,
                        scene_confidence=scene_conf,
                        action={"type": "click_mark", "mark_id": int(confirm_mark["id"])},
                        reason=f"确认跳过剧情 [{confirm_mark['id']}]",
                        target_cls="btn_confirm",
                        target_text=str(confirm_mark.get("text") or ""),
                    )

            return ReflexDecision(
                rule="dialogue_tap",
                scene=scene,
                scene_confidence=scene_conf,
                action={"type": "tap", "x": 640, "y": 360},
                reason="轻点推进剧情对话",
            )

        # Rule 4: POPUP_MODAL (STRICT WHITELIST + EXTRA VETO)
        if scene == "POPUP_MODAL" and scene_conf >= 0.78:
            if any(kw in joined_norm for kw in _MODAL_STRICT_VETO_KEYWORDS):
                self._inc_veto()
                return None

            if any(cue in joined_norm for cue in _MODAL_REWARD_CUES):
                confirm_mark = _pick_mark(marks, "btn_confirm", min_conf=0.50)
                if confirm_mark is not None:
                    return ReflexDecision(
                        rule="modal_reward",
                        scene=scene,
                        scene_confidence=scene_conf,
                        action={"type": "click_mark", "mark_id": int(confirm_mark["id"])},
                        reason=f"收下获得物资/奖励弹窗 [{confirm_mark['id']}]",
                        target_cls="btn_confirm",
                        target_text=str(confirm_mark.get("text") or ""),
                    )
                return ReflexDecision(
                    rule="modal_reward",
                    scene=scene,
                    scene_confidence=scene_conf,
                    action={"type": "tap", "x": 640, "y": 620},
                    reason="收下获得物资/奖励弹窗",
                )

            if any(cue in joined_norm for cue in _MODAL_SKIP_CONFIRM_CUES):
                confirm_mark = _pick_mark(marks, "btn_confirm", min_conf=0.50)
                if confirm_mark is not None:
                    return ReflexDecision(
                        rule="modal_skip_confirm",
                        scene=scene,
                        scene_confidence=scene_conf,
                        action={"type": "click_mark", "mark_id": int(confirm_mark["id"])},
                        reason=f"确认跳过剧情弹窗 [{confirm_mark['id']}]",
                        target_cls="btn_confirm",
                        target_text=str(confirm_mark.get("text") or ""),
                    )
                return None

            if any(cue in joined_norm for cue in _MODAL_PRTS_TIP_CUES):
                return ReflexDecision(
                    rule="modal_prts_tip",
                    scene=scene,
                    scene_confidence=scene_conf,
                    action={"type": "tap", "x": 640, "y": 360},
                    reason="点击关闭 PRTS 继续提示",
                )

            if any(cue in joined_norm for cue in _MODAL_ANNOUNCEMENT_CUES):
                close_mark = _pick_mark(marks, "btn_close_x", min_conf=0.50)
                if close_mark is not None:
                    return ReflexDecision(
                        rule="modal_announcement_close",
                        scene=scene,
                        scene_confidence=scene_conf,
                        action={"type": "click_mark", "mark_id": int(close_mark["id"])},
                        reason=f"关闭公告弹窗 [{close_mark['id']}]",
                        target_cls="btn_close_x",
                        target_text=str(close_mark.get("text") or ""),
                    )
                return None

            return None

        # Rule 5: MISSION_LIST
        if scene == "MISSION_LIST" and scene_conf >= 0.80:
            claim_all = _pick_mark(marks, "btn_claim_all", min_conf=0.50)
            if claim_all is not None:
                return ReflexDecision(
                    rule="mission_claim_all",
                    scene=scene,
                    scene_confidence=scene_conf,
                    action={"type": "click_mark", "mark_id": int(claim_all["id"])},
                    reason=f"一键收取全部任务奖励 [{claim_all['id']}]",
                    target_cls="btn_claim_all",
                    target_text=str(claim_all.get("text") or ""),
                )

            claim_one = _pick_mark(marks, "btn_claim_one", min_conf=0.55)
            if claim_one is not None:
                return ReflexDecision(
                    rule="mission_claim_one",
                    scene=scene,
                    scene_confidence=scene_conf,
                    action={"type": "click_mark", "mark_id": int(claim_one["id"])},
                    reason=f"领取单条任务奖励 [{claim_one['id']}]",
                    target_cls="btn_claim_one",
                    target_text=str(claim_one.get("text") or ""),
                )
            return None

        # Rule 6: VICTORY_3STAR / VICTORY_SUB3 / DEFEAT_REFUND
        if scene in _SETTLEMENT_SCENES and scene_conf >= 0.80:
            if scene_conf >= 0.88 or any(cue in joined_norm for cue in _SETTLEMENT_CUES):
                return ReflexDecision(
                    rule="settlement_tap",
                    scene=scene,
                    scene_confidence=scene_conf,
                    action={"type": "tap", "x": 640, "y": 560},
                    reason=f"结算画面 ({scene}) 本地点击继续",
                )
            return None

        return None

    def run_burst(
        self,
        ui_toolkit: Any,
        *,
        initial_result: ToolResult | None = None,
        objective: str = "",
        guard: SafetyGuardProtocol | None = None,
        stop_event: threading.Event | None = None,
        yield_requested: Callable[[], bool] | None = None,
        on_step: Callable[[ReflexStepRecord, ToolResult], None] | None = None,
        on_observe: Callable[[ToolResult], None] | None = None,
        on_vision_frame: Callable[[bytes], None] | None = None,
    ) -> ReflexBurstReport:
        """Execute up to `max_burst` local zero-token reflex actions."""
        if not self.enabled:
            return ReflexBurstReport((), initial_result, "disabled", False, initial_result=initial_result)
        if is_inspection_only_objective(objective):
            return ReflexBurstReport((), initial_result, "inspection_only", False, initial_result=initial_result)
        if stop_event is not None and stop_event.is_set():
            return ReflexBurstReport((), initial_result, "stopped", False, initial_result=initial_result)
        if guard is not None and guard.is_halted():
            return ReflexBurstReport((), initial_result, "guard_halted", False, guard_halted=True, initial_result=initial_result)

        guard_enabled = bool(getattr(guard.status(), "enabled", False)) if guard is not None else False

        current_result = initial_result
        observed_initial = initial_result
        if current_result is None:
            current_result = ui_toolkit.ui_observe(mode="fast")
            observed_initial = current_result
            if on_observe is not None:
                try:
                    on_observe(current_result)
                except Exception:
                    pass
            _push_vision_frame(current_result, on_vision_frame)
            is_auth, auth_reason = _check_result_auth(current_result, guard_enabled=guard_enabled)
            if is_auth:
                return ReflexBurstReport(
                    (), current_result, "auth_screen", False, auth_detected=True, auth_reason=auth_reason, initial_result=observed_initial
                )
            if current_result.code == ErrorCode.GUARD_HALTED or (guard is not None and guard.is_halted()):
                return ReflexBurstReport((), current_result, "guard_halted", False, guard_halted=True, initial_result=observed_initial)
            if not current_result.ok:
                return ReflexBurstReport((), current_result, "tool_error", False, initial_result=observed_initial)

        steps: list[ReflexStepRecord] = []
        any_changed = False
        no_change_streak = 0
        blind_tap_count = 0
        burst_counted = False
        stop_reason = "max_burst"

        for _ in range(self.max_burst):
            if stop_event is not None and stop_event.is_set():
                stop_reason = "stopped"
                break
            if callable(yield_requested) and yield_requested():
                stop_reason = "yielded"
                break
            if guard is not None and guard.is_halted():
                return ReflexBurstReport(tuple(steps), current_result, "guard_halted", any_changed, guard_halted=True)

            obs_data = current_result.data if isinstance(current_result.data, dict) else {}
            decision = self.decide(obs_data, objective=objective, blind_tap_count=blind_tap_count)
            if decision is None:
                stop_reason = "handoff"
                break

            res: ToolResult = ui_toolkit.ui_act([decision.action], mode="fast")
            _push_vision_frame(res, on_vision_frame)

            res_data = res.data if isinstance(res.data, dict) else {}
            try:
                sig_sim = float(res_data.get("signature_similarity", 0.0) or 0.0)
            except (TypeError, ValueError):
                sig_sim = 0.0
            changed_flag = bool(res_data.get("changed", False))
            effective_changed = bool(res.ok and changed_flag and sig_sim < 0.90)

            rec = ReflexStepRecord(
                decision=decision,
                ok=bool(res.ok),
                code=res.code.value,
                changed=effective_changed,
                latency_ms=int(res.latency_ms),
                error=str(res.error or ""),
            )
            steps.append(rec)

            with self._lock:
                if not burst_counted:
                    self._bursts_run += 1
                    burst_counted = True
                self._steps_executed += 1
                if res.ok:
                    self._steps_succeeded += 1
                self._by_rule[decision.rule] = self._by_rule.get(decision.rule, 0) + 1
                self._last_rule = decision.rule
                self._last_scene = decision.scene
                self._last_at = now_iso(timespec="seconds")

            if on_step is not None:
                try:
                    on_step(rec, res)
                except Exception:
                    pass

            current_result = res

            is_auth, auth_reason = _check_result_auth(res, guard_enabled=guard_enabled)
            if is_auth:
                return ReflexBurstReport(
                    tuple(steps),
                    current_result,
                    "auth_screen",
                    any_changed,
                    auth_detected=True,
                    auth_reason=auth_reason,
                )
            if res.code == ErrorCode.GUARD_HALTED or (guard is not None and guard.is_halted()):
                return ReflexBurstReport(
                    tuple(steps), current_result, "guard_halted", any_changed, guard_halted=True
                )
            if not res.ok:
                stop_reason = "tool_error"
                break

            if decision.rule == "tutorial_continue_tap":
                blind_tap_count += 1

            if effective_changed:
                any_changed = True
                no_change_streak = 0
            else:
                no_change_streak += 1
                if no_change_streak >= self.max_no_change:
                    with self._lock:
                        self._no_change_aborts += 1
                    stop_reason = "no_change_abort"
                    break

        return ReflexBurstReport(
            steps=tuple(steps),
            last_result=current_result,
            stop_reason=stop_reason,
            any_changed=any_changed,
            initial_result=observed_initial,
        )

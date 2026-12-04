"""Layer 2 Universal Vision-Action Hands (UIToolkit) for Dafeiyu Arknights v3.

Provides ``ui_observe`` and ``ui_act`` with:
- Zero redundant pre-action full OCR on ``ui_act`` (reuses published SoM marks +
  ``<15ms`` local soft verification immune to Live2D animation).
- Direct pixel ``tap``, ``double_tap``, ``drag``, ``swipe``, ``back``, ``wait``
  fallbacks so the VLM is never blocked when a widget lacks a SoM mark.
- Strict semantic SafetyGuard checks before clicks and after observations.
- Soft anti-loop tracking flagging repeated no-effect clicks without hard bans.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
import math
import threading
import time
from typing import Any, Literal

import numpy as np

from ak_v3.contracts import (
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    DeviceControllerProtocol,
    ErrorCode,
    PageSignature,
    PerceptionEngineProtocol,
    PerceptionObservation,
    SafetyGuardProtocol,
    ToolResult,
    UIMark,
)
from ak_v3.device.gestures import frame_delta, verified_drag, verified_tap
from ak_v3.guard import DeviceLock, DeviceLockedError
from ak_v3.perception.engine import mark_key, signature_similarity
from ak_v3.perception.spotlight import analyze_frame_lighting

_SUPPORTED_MODES = ("fast", "full")
_SUPPORTED_ACTIONS = ("click_mark", "tap", "double_tap", "drag", "swipe", "back", "wait", "input_text")
_NO_EFFECT_HINT = "该元素连续点击无明显画面变化，建议改试直接坐标/拖拽/返回或其他入口"


def _elapsed_ms(t0: float) -> int:
    return max(0, int(round((time.perf_counter() - t0) * 1000.0)))


def _encode_b64(payload: bytes | None) -> str | None:
    return base64.b64encode(payload).decode("ascii") if payload else None


def _err(
    code: ErrorCode,
    error: str,
    t0: float,
    *,
    data: dict[str, Any] | None = None,
    hint: str = "",
    image_b64: str | None = None,
) -> ToolResult:
    return ToolResult(
        ok=False, code=code, data=data or {}, error=error, hint=hint,
        latency_ms=_elapsed_ms(t0), image_b64=image_b64,
    )


def _compact_mark(m: UIMark) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": m.id, "kind": m.kind, "text": m.text, "cx": m.cx, "cy": m.cy,
        "box": list(m.box), "red_dot": m.has_red_dot, "dimmed": m.dimmed, "exhausted": m.exhausted,
    }
    if m.ui_class:
        out["cls"] = m.ui_class
        out["conf"] = round(float(m.confidence), 3)
    return out


def _obs_to_data(obs: PerceptionObservation) -> dict[str, Any]:
    data: dict[str, Any] = {
        "marks": [_compact_mark(m) for m in obs.marks],
        "ocr_lines": list(obs.ocr_lines),
        "is_dark_modal": obs.signature.is_dark_modal,
        "has_spotlight": obs.has_spotlight,
        "spotlight_boxes": [list(box) for box in obs.spotlight_boxes],
        "signature": obs.signature.model_dump(),
        "timings_ms": dict(obs.timings_ms),
    }
    if obs.scene:
        data["scene"] = obs.scene
        data["scene_confidence"] = obs.scene_confidence
    return data


def _parse_int_coord(value: Any, *, max_val: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} 必须是有限数值坐标")
    iv = int(round(float(value)))
    if iv < 0 or iv > max_val:
        raise ValueError(f"{name}={iv} 超出画面范围 [0, {max_val}]")
    return min(max_val - 1, iv)


def _parse_duration(value: Any, default_ms: int, min_ms: int = 60, max_ms: int = 3000) -> int:
    if value is None:
        return default_ms
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError("duration_ms 必须是有限数值")
    return max(min_ms, min(max_ms, int(round(float(value)))))


def _normalize_action(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize both canonical {'type': ...} and LLM shorthand action dicts."""
    raw_type = str(raw.get("type", "")).strip()
    if raw_type:
        if raw_type.lower() in ("text", "type_text"):
            return {**raw, "type": "input_text"}
        return raw

    matched = [k for k in _SUPPORTED_ACTIONS if k in raw]
    if len(matched) != 1:
        return raw

    key = matched[0]
    val = raw[key]
    if key == "click_mark":
        return {"type": "click_mark", **val} if isinstance(val, dict) else {"type": "click_mark", "mark_id": val}
    if key in ("tap", "double_tap"):
        if isinstance(val, (list, tuple)) and len(val) == 2:
            return {"type": key, "x": val[0], "y": val[1]}
        if isinstance(val, dict):
            return {"type": key, **val}
        return {"type": key}
    if key in ("drag", "swipe"):
        extra = {"duration_ms": raw["duration_ms"]} if "duration_ms" in raw else {}
        if isinstance(val, (list, tuple)) and len(val) == 4:
            return {"type": key, "x1": val[0], "y1": val[1], "x2": val[2], "y2": val[3], **extra}
        if isinstance(val, (list, tuple)) and len(val) == 5:
            return {"type": key, "x1": val[0], "y1": val[1], "x2": val[2], "y2": val[3], "duration_ms": val[4]}
        if isinstance(val, dict):
            merged = {"type": key, **val}
            if "duration_ms" in raw and "duration_ms" not in merged:
                merged["duration_ms"] = raw["duration_ms"]
            return merged
        return {"type": key}
    if key == "wait":
        return {"type": "wait", **val} if isinstance(val, dict) else {"type": "wait", "seconds": val}
    if key == "back":
        return {"type": "back"} if val is True else raw
    if key == "input_text":
        return {"type": "input_text", **val} if isinstance(val, dict) else {"type": "input_text", "text": val}
    return raw


class UIToolkit:
    """Universal Vision-Action Hands wrapping Layer 0 gestures + Layer 1 perception."""

    def __init__(
        self,
        ctrl: DeviceControllerProtocol,
        perception: PerceptionEngineProtocol,
        guard: SafetyGuardProtocol,
        device_lock: DeviceLock | None = None,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
        dataset_recorder: Any = None,
        memory: Any = None,
        gamedata: Any = None,
    ) -> None:
        self.ctrl = ctrl
        self.perception = perception
        self.guard = guard
        self.device_lock = device_lock
        self._sleep = sleep_fn
        self._sleep_fn = sleep_fn
        self._dataset_recorder = dataset_recorder
        self.memory = memory
        self.gamedata = gamedata
        self._hud_reader: Any = None
        self._state_lock = threading.RLock()
        self._passive_busy = False

        self._last_obs: PerceptionObservation | None = None
        self._last_frame: np.ndarray | None = None
        self._exhausted_keys: set[str] = set()
        self._no_effect_counts: dict[str, int] = {}

    def _passive_sync_observation(self, frame: np.ndarray | None, obs: PerceptionObservation | None) -> None:
        """Passively harvest HUD telemetry on HOME/TERMINAL/DEPOT/GACHA_SHOP and auto-deploy on STAGE_DETAIL."""
        if frame is None or obs is None or self.memory is None:
            return
        ledger = getattr(self.memory, "ledger", None)
        if ledger is None:
            return
        scene = str(getattr(obs, "scene", "") or "").strip().upper()
        if not scene:
            return
        scene_conf = getattr(obs, "scene_confidence", None)
        if scene_conf is not None and float(scene_conf) < 0.65:
            return
        if getattr(obs.signature, "is_dark_modal", False) or getattr(obs, "has_spotlight", False):
            return
        try:
            if scene in ("HOME", "TERMINAL_MAIN", "DEPOT", "GACHA_SHOP", "SHOP"):
                with self._state_lock:
                    reader = self._hud_reader
                    if reader is None:
                        ocr = getattr(self.perception, "ocr", None)
                        if ocr is None:
                            return
                        from ak_v3.perception.account_hud import AccountHUDReader

                        reader = AccountHUDReader(ocr)
                        self._hud_reader = reader
                reader.passive_harvest(
                    frame,
                    scene=scene,
                    ledger=ledger,
                    min_interval_s=3.0,
                    scene_confidence=float(scene_conf) if scene_conf is not None else None,
                )
            elif scene == "STAGE_DETAIL" and self.gamedata is not None:
                from ak_v3.perception.account_hud import harvest_stage_detail_auto_deploy

                harvest_stage_detail_auto_deploy(obs, gamedata=self.gamedata, ledger=ledger)
        except Exception:
            pass

    def reset_cycle_state(self) -> None:
        """Clear soft anti-loop tracking at the start of a new agent cycle."""
        with self._state_lock:
            self._exhausted_keys.clear()
            self._no_effect_counts.clear()

    def publish_external_observation(self, obs: PerceptionObservation, frame: np.ndarray) -> None:
        """Sync marks from a battle/nav observation without holding DeviceLock during synchronous PPOCR."""
        with self._state_lock:
            self._last_obs = obs
            self._last_frame = frame
            lock_held = bool(self.device_lock is not None and self.device_lock.held_by_current_thread())
            if lock_held:
                if self._passive_busy:
                    return
                self._passive_busy = True
        if lock_held:
            frame_copy = frame.copy() if frame is not None else None

            def _bg() -> None:
                try:
                    self._passive_sync_observation(frame_copy, obs)
                finally:
                    with self._state_lock:
                        self._passive_busy = False

            threading.Thread(target=_bg, name="ui-passive-hud", daemon=True).start()
        else:
            self._passive_sync_observation(frame, obs)

    def _lock_ctx(self, owner: str) -> AbstractContextManager[Any]:
        return nullcontext() if self.device_lock is None else self.device_lock.acquire(timeout_s=2.0, owner=owner)

    def _check_screen_and_halt(self, obs: PerceptionObservation, t0: float) -> ToolResult | None:
        safety = self.guard.check_screen_safety(obs.ocr_lines)
        if safety.safe:
            return None
        self.guard.halt(safety.reason)
        data = _obs_to_data(obs)
        data["reason"] = safety.reason
        data["category"] = safety.category
        if safety.category == "auth":
            data["auth_required"] = True
        return _err(
            ErrorCode.SAFETY_BLOCKED, safety.reason, t0,
            data=data, hint="检测到敏感或认证界面，已触发安全停机，请等待用户处理。",
            image_b64=_encode_b64(obs.annotated_jpeg),
        )

    def ui_observe(self, mode: Literal["fast", "full"] = "full", draw_grid: bool = True) -> ToolResult:
        """Capture zero-copy BGR frame, retry loading screens briefly, run perception & safety."""
        t0 = time.perf_counter()
        if mode not in _SUPPORTED_MODES:
            return _err(ErrorCode.BAD_ARGS, f"不支持的观测模式: {mode!r}", t0)

        frame = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
        if frame is None:
            return _err(ErrorCode.DEVICE_DISCONNECTED, "无法获取设备画面", t0)

        obs = self.perception.observe(frame, mode=mode, draw_grid=draw_grid, exhausted_keys=set(self._exhausted_keys))

        waited, max_wait, step = 0.0, 2.5, 0.4
        deadline = time.monotonic() + max_wait
        while obs.signature.is_loading and waited < max_wait and time.monotonic() < deadline:
            inc = min(step, max_wait - waited)
            if inc <= 0.0:
                break
            self._sleep(inc)
            waited += inc
            next_frame = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
            if next_frame is None:
                break
            frame = next_frame
            obs = self.perception.observe(frame, mode=mode, draw_grid=draw_grid, exhausted_keys=set(self._exhausted_keys))

        blocked = self._check_screen_and_halt(obs, t0)
        if blocked is not None:
            return blocked

        if self._dataset_recorder is not None:
            try:
                self._dataset_recorder.record_observation(
                    frame,
                    source="ui_observe",
                    scene_hint=obs.scene,
                    ocr_lines=list(obs.ocr_lines[:24]),
                    marks_summary=[_compact_mark(m) for m in obs.marks[:30]],
                )
            except Exception:
                pass

        with self._state_lock:
            self._last_obs = obs
            self._last_frame = frame
        self._passive_sync_observation(frame, obs)
        return ToolResult(
            ok=True, code=ErrorCode.OK, data=_obs_to_data(obs),
            latency_ms=_elapsed_ms(t0), image_b64=_encode_b64(obs.annotated_jpeg),
        )

    def _validate_actions(self, actions: list[dict[str, Any]], t0: float) -> tuple[list[dict[str, Any]] | None, ToolResult | None]:
        if not isinstance(actions, list) or not (1 <= len(actions) <= 4):
            return None, _err(ErrorCode.BAD_ARGS, "actions 必须是包含 1 至 4 个动作字典的列表", t0)

        with self._state_lock:
            last_obs_snap = self._last_obs
        marks_by_id = {m.id: m for m in last_obs_snap.marks} if last_obs_snap is not None else {}
        normalized: list[dict[str, Any]] = []

        for idx, raw in enumerate(actions):
            if not isinstance(raw, dict):
                return None, _err(ErrorCode.BAD_ARGS, f"动作 #{idx} 必须是字典", t0)
            raw = _normalize_action(raw)
            act_type = str(raw.get("type", "")).strip().lower()
            if act_type not in _SUPPORTED_ACTIONS:
                return None, _err(ErrorCode.BAD_ARGS, f"不支持的动作类型: {act_type!r}", t0)
            try:
                if act_type == "click_mark":
                    mark_id = raw.get("mark_id")
                    if isinstance(mark_id, bool) or not isinstance(mark_id, int):
                        raise ValueError("mark_id 必须是整数")
                    mark = marks_by_id.get(mark_id)
                    if mark is None:
                        return None, _err(
                            ErrorCode.BAD_ARGS, f"mark_id={mark_id} 不存在于最近一次观测中", t0,
                            hint="请先调用 ui_observe 获取最新标记，或改用直接坐标 tap(x, y)。",
                        )
                    safety = self.guard.check_action_safety(mark.text)
                    if not safety.safe:
                        return None, _err(
                            ErrorCode.SAFETY_BLOCKED, safety.reason, t0,
                            data={
                                "reason": safety.reason, "category": safety.category,
                                "mark_id": mark_id, "mark_text": mark.text,
                                **({"auth_required": True} if safety.category == "auth" else {}),
                            },
                            hint="该目标触发安全规则，禁止点击。",
                        )
                    normalized.append({"type": "click_mark", "mark_id": mark_id, "mark": mark})
                elif act_type in ("tap", "double_tap"):
                    tx = _parse_int_coord(raw.get("x"), max_val=SCREEN_WIDTH, name="x")
                    ty = _parse_int_coord(raw.get("y"), max_val=SCREEN_HEIGHT, name="y")
                    if self._last_obs is not None:
                        for m in self._last_obs.marks:
                            if not m.text:
                                continue
                            bx1, by1, bx2, by2 = m.box
                            if bx1 <= tx <= bx2 and by1 <= ty <= by2:
                                safety = self.guard.check_action_safety(m.text)
                                if not safety.safe:
                                    return None, _err(
                                        ErrorCode.SAFETY_BLOCKED,
                                        safety.reason,
                                        t0,
                                        data={
                                            "reason": safety.reason,
                                            "category": safety.category,
                                            "xy": [tx, ty],
                                            "mark_id": m.id,
                                            "mark_text": m.text,
                                            **({"auth_required": True} if safety.category == "auth" else {}),
                                        },
                                        hint="该坐标命中的目标触发安全规则，禁止点击。",
                                    )
                    normalized.append({"type": act_type, "x": tx, "y": ty})
                elif act_type in ("drag", "swipe"):
                    normalized.append({
                        "type": act_type,
                        "x1": _parse_int_coord(raw.get("x1"), max_val=SCREEN_WIDTH, name="x1"),
                        "y1": _parse_int_coord(raw.get("y1"), max_val=SCREEN_HEIGHT, name="y1"),
                        "x2": _parse_int_coord(raw.get("x2"), max_val=SCREEN_WIDTH, name="x2"),
                        "y2": _parse_int_coord(raw.get("y2"), max_val=SCREEN_HEIGHT, name="y2"),
                        "duration_ms": _parse_duration(raw.get("duration_ms"), 420 if act_type == "drag" else 300),
                    })
                elif act_type == "back":
                    normalized.append({"type": "back"})
                elif act_type == "wait":
                    secs_raw = raw.get("seconds", 1.0)
                    if isinstance(secs_raw, bool) or not isinstance(secs_raw, (int, float)) or not math.isfinite(float(secs_raw)):
                        raise ValueError("seconds 必须是有限数值")
                    normalized.append({"type": "wait", "seconds": max(0.1, min(12.0, float(secs_raw)))})
                elif act_type == "input_text":
                    raw_text = raw.get("text")
                    if not isinstance(raw_text, str):
                        raise ValueError("input_text 的 text 必须是字符串")
                    cleaned = raw_text.replace("\r", "").replace("\n", "")
                    if not cleaned or "\x00" in cleaned or len(cleaned) > 128:
                        raise ValueError("input_text 的 text 必须为 1~128 字符的非空文本")
                    if not cleaned.isascii():
                        return None, _err(
                            ErrorCode.BAD_ARGS,
                            f"ADB input_text 仅支持 ASCII 字符，无法直接输入「{cleaned}」中的非英文字符",
                            t0,
                            hint="请改用英文/数字子串搜索（例如含中文昵称时仅输入其英文前缀，不要带不完整前缀的 # 编号），再从搜索结果列表中核对目标。",
                        )
                    normalized.append({
                        "type": "input_text",
                        "text": cleaned,
                        "clear": bool(raw.get("clear", False)),
                        "press_enter": bool(raw.get("press_enter", False)),
                    })
            except ValueError as exc:
                return None, _err(ErrorCode.BAD_ARGS, str(exc), t0)
        return normalized, None

    def ui_act(
        self,
        actions: list[dict[str, Any]],
        mode: Literal["fast", "full"] = "full",
        draw_grid: bool = True,
    ) -> ToolResult:
        """Execute 1-4 composable universal UI actions with ONE post-action perception pass."""
        t0 = time.perf_counter()
        if mode not in _SUPPORTED_MODES:
            return _err(ErrorCode.BAD_ARGS, f"不支持的观测模式: {mode!r}", t0)
        if self.guard.is_halted():
            return _err(ErrorCode.GUARD_HALTED, self.guard.status().halt_reason or "安全保护已停机", t0)

        plan, err = self._validate_actions(actions, t0)
        if err is not None or plan is None:
            return err  # type: ignore[return-value]

        before_obs = self._last_obs
        before_sig: PageSignature | None = before_obs.signature if before_obs is not None else None
        ref_frame = self._last_frame
        clicked_keys: list[str] = []
        executed_logs: list[dict[str, Any]] = []

        try:
            with self._lock_ctx("ui_act"):
                before_frame: np.ndarray | None = None
                after_frame: np.ndarray | None = None

                for step in plan:
                    stype = step["type"]
                    if stype == "click_mark":
                        mark: UIMark = step["mark"]
                        cur_frame = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
                        if cur_frame is None:
                            return _err(ErrorCode.DEVICE_DISCONNECTED, "点击前无法获取设备画面", t0)
                        if before_frame is None:
                            before_frame = cur_frame
                        matched, (raw_tx, raw_ty), score = self.perception.verify_mark_local(
                            cur_frame, mark, reference_frame=ref_frame
                        )
                        tx = max(0, min(SCREEN_WIDTH - 1, int(raw_tx)))
                        ty = max(0, min(SCREEN_HEIGHT - 1, int(raw_ty)))
                        verif, step_after = verified_tap(
                            self.ctrl, tx, ty, settle_s=0.35, max_settle_s=0.75, sleep_fn=self._sleep
                        )
                        if verif.reason == "tap_command_failed":
                            return _err(ErrorCode.DEVICE_DISCONNECTED, "ADB 点击指令失败", t0)
                        after_frame = step_after if step_after is not None else after_frame
                        clicked_keys.append(mark_key(mark, before_obs.marks if before_obs is not None else None))
                        executed_logs.append({
                            "type": "click_mark", "mark_id": mark.id, "text": mark.text, "xy": [tx, ty],
                            "local_matched": bool(matched), "local_score": round(float(score), 4),
                            "changed": verif.changed, "global_delta": verif.global_delta,
                        })
                    else:
                        if before_frame is None:
                            before_frame = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
                        if stype == "tap":
                            verif, step_after = verified_tap(
                                self.ctrl, step["x"], step["y"], settle_s=0.35, max_settle_s=0.75, sleep_fn=self._sleep
                            )
                            if verif.reason == "tap_command_failed":
                                return _err(ErrorCode.DEVICE_DISCONNECTED, "ADB 点击指令失败", t0)
                            after_frame = step_after if step_after is not None else after_frame
                            executed_logs.append({"type": "tap", "xy": [step["x"], step["y"]], "changed": verif.changed, "global_delta": verif.global_delta})
                        elif stype == "double_tap":
                            if not self.ctrl.tap(step["x"], step["y"]):
                                return _err(ErrorCode.DEVICE_DISCONNECTED, "ADB 双击第一次点击失败", t0)
                            self._sleep(0.08)
                            verif, step_after = verified_tap(
                                self.ctrl, step["x"], step["y"], settle_s=0.35, max_settle_s=0.75, sleep_fn=self._sleep
                            )
                            if verif.reason == "tap_command_failed":
                                return _err(ErrorCode.DEVICE_DISCONNECTED, "ADB 双击第二次点击失败", t0)
                            after_frame = step_after if step_after is not None else after_frame
                            executed_logs.append({"type": "double_tap", "xy": [step["x"], step["y"]], "changed": verif.changed, "global_delta": verif.global_delta})
                        elif stype in ("drag", "swipe"):
                            verif, step_after = verified_drag(
                                self.ctrl, step["x1"], step["y1"], step["x2"], step["y2"],
                                duration_ms=step["duration_ms"], settle_s=0.35, sleep_fn=self._sleep,
                            )
                            if verif.reason == "drag_command_failed":
                                return _err(ErrorCode.DEVICE_DISCONNECTED, f"ADB {stype} 指令失败", t0)
                            after_frame = step_after if step_after is not None else after_frame
                            executed_logs.append({
                                "type": stype, "from": [step["x1"], step["y1"]], "to": [step["x2"], step["y2"]],
                                "duration_ms": step["duration_ms"], "changed": verif.changed, "global_delta": verif.global_delta,
                            })
                        elif stype == "back":
                            if not self.ctrl.keyevent(4):
                                return _err(ErrorCode.DEVICE_DISCONNECTED, "ADB 返回键指令失败", t0)
                            self._sleep(0.35)
                            after_frame = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
                            executed_logs.append({"type": "back", "keycode": 4})
                        elif stype == "wait":
                            target_s = float(step["seconds"])
                            start_frame = after_frame if after_frame is not None else before_frame
                            waited = 0.0
                            early_exit = False
                            polled_frame: np.ndarray | None = None
                            while waited < target_s - 1e-6:
                                chunk = min(1.0, target_s - waited)
                                self._sleep_fn(chunk)
                                waited += chunk
                                if waited >= 1.5 - 1e-6:
                                    cur = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
                                    if cur is not None:
                                        polled_frame = cur
                                        lighting_stats, _ = analyze_frame_lighting(cur)
                                        if (
                                            not lighting_stats.is_black_loading
                                            and start_frame is not None
                                            and frame_delta(start_frame, cur) >= 4.5
                                        ):
                                            early_exit = waited < target_s - 1e-6
                                            break
                            after_frame = (
                                polled_frame
                                if polled_frame is not None
                                else self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
                            )
                            executed_logs.append({
                                "type": "wait",
                                "seconds": target_s,
                                "waited_seconds": round(waited, 2),
                                "early_exit": early_exit,
                            })
                        elif stype == "input_text":
                            if step["clear"]:
                                if hasattr(self.ctrl, "clear_text"):
                                    self.ctrl.clear_text()
                                else:
                                    self.ctrl.keyevent(123)
                                    for _ in range(12):
                                        self.ctrl.keyevent(67)
                                self._sleep(0.15)
                            if not self.ctrl.input_text(step["text"]):
                                return _err(ErrorCode.DEVICE_DISCONNECTED, "ADB 文本输入指令失败", t0)
                            self._sleep(0.35)
                            if step["press_enter"]:
                                self.ctrl.keyevent(66)
                                self._sleep(0.45)
                            after_frame = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
                            executed_logs.append({
                                "type": "input_text",
                                "text": step["text"],
                                "clear": step["clear"],
                                "press_enter": step["press_enter"],
                            })

                if after_frame is None:
                    after_frame = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
                if after_frame is None:
                    return _err(ErrorCode.DEVICE_DISCONNECTED, "动作执行后无法获取设备画面", t0)
        except DeviceLockedError as exc:
            return _err(ErrorCode.DEVICE_BUSY, str(exc), t0)

        after_obs = self.perception.observe(
            after_frame, mode=mode, draw_grid=draw_grid, exhausted_keys=set(self._exhausted_keys)
        )
        blocked = self._check_screen_and_halt(after_obs, t0)
        if blocked is not None:
            return blocked

        g_delta = round(frame_delta(before_frame, after_frame), 3) if before_frame is not None else 0.0
        sig_sim = round(signature_similarity(before_sig, after_obs.signature), 4) if before_sig is not None else 0.0

        hint = ""
        newly_exhausted: set[str] = set()
        if clicked_keys and before_sig is not None:
            no_effect = sig_sim >= 0.82 and g_delta < 2.2
            for mkey in dict.fromkeys(clicked_keys):
                if no_effect:
                    count = self._no_effect_counts.get(mkey, 0) + 1
                    self._no_effect_counts[mkey] = count
                    if count >= 2:
                        self._exhausted_keys.add(mkey)
                        newly_exhausted.add(mkey)
                        hint = _NO_EFFECT_HINT
                else:
                    self._no_effect_counts.pop(mkey, None)

        if newly_exhausted:
            updated_marks = [
                m.model_copy(update={"exhausted": True}) if mark_key(m, after_obs.marks) in self._exhausted_keys else m
                for m in after_obs.marks
            ]
            after_obs = after_obs.model_copy(update={"marks": updated_marks})

        with self._state_lock:
            self._last_obs = after_obs
            self._last_frame = after_frame
        self._passive_sync_observation(after_frame, after_obs)

        data = _obs_to_data(after_obs)
        changed_flag = bool(g_delta >= 2.2 or (before_sig is not None and sig_sim < 0.82))
        data.update({
            "actions_executed": executed_logs,
            "global_delta": g_delta,
            "signature_similarity": sig_sim,
            "changed": changed_flag,
        })
        if self._dataset_recorder is not None and before_frame is not None and after_frame is not None:
            try:
                self._dataset_recorder.record_transition(
                    before_frame,
                    after_frame,
                    tool="ui_act",
                    actions=executed_logs,
                    ok=True,
                    changed=changed_flag,
                    global_delta=float(g_delta),
                    ocr_before=list(before_obs.ocr_lines[:20]) if before_obs is not None else [],
                    ocr_after=list(after_obs.ocr_lines[:20]),
                    extra={
                        "marks_before": [_compact_mark(m) for m in before_obs.marks[:30]] if before_obs is not None else [],
                        "marks_after": [_compact_mark(m) for m in after_obs.marks[:30]],
                    },
                )
            except Exception:
                pass
        return ToolResult(
            ok=True, code=ErrorCode.OK, data=data, hint=hint,
            latency_ms=_elapsed_ms(t0), image_b64=_encode_b64(after_obs.annotated_jpeg),
        )

"""Durable autonomous runtime scheduler and SSE event hub for Dafeiyu v3.

Guarantees:
- Zero 60-minute forced cooldowns (default 0-min sleep; 4s inter-cycle cadence;
  10s transient error backoff).
- Instant preemption via `start(objective=...)` while running (`requeued=True`).
- Immediate MAA cancellation on `stop()` and preemption when MAA is busy.
- Crash-safe `RuntimeState` & `RuntimeConfig` persistence surviving host reboots
  via `auto_resume_if_enabled()`.
- 100% AstrBot-compatible `BridgeBriefResponse` and thread-safe async SSE fan-out.
"""

from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime, timedelta
import inspect
import logging
import os
from pathlib import Path
import re
import threading
from typing import Any
import uuid

logger = logging.getLogger(__name__)

from ak_v3.contracts import (
    AutonomyPhase,
    BridgeBriefResponse,
    DeviceControllerProtocol,
    GuardStatus,
    MaaRunnerProtocol,
    MemoryStoreProtocol,
    PerceptionEngineProtocol,
    RuntimeConfig,
    RuntimeEvent,
    RuntimeState,
    RuntimeStatusResponse,
    SafetyGuardProtocol,
)
from ak_v3.timeutil import local_tz, now_iso, now_local

from .context_manager import ContextManager
from .llm_client import redact_credentials
from .orchestrator import LocalMissionOrchestrator
from .react_agent import CycleResult, DafeiyuReActAgent
from .strategist import ArknightsStrategist
from .system1_reflex import System1Reflex
from .tools import ToolRegistry

_EVENT_RING_SIZE = 200
_SSE_QUEUE_SIZE = 200
_TRANSIENT_ERROR_BACKOFF_S = 10.0
_MAX_QUEUED_OBJECTIVES = 5
_DEFAULT_AUTONOMY_OBJECTIVE = "按当前主线进度使用 MAA 全自动推进主线与日常运营。"
_GROUP_CMD_PREFIXES = ("群友自然语言指令：", "群友自然语言指挥：", "群友命令：")
_SCHEDULED_DAILY_PREFIX = "定时日常任务（"
_DAILY_CATCHUP_WINDOW_MIN = 30
_DAILY_TIME_RE = re.compile(r"^(\d{1,2})[:：](\d{2})$")
_STAGE_TARGET_RE = re.compile(r"\b(?:TR-\d+|LS-\d+|CE-\d+|AP-\d+|CA-\d+|SK-\d+|[SH]?\d+-\d+)\b", re.IGNORECASE)
_AUTONOMOUS_RESET_CUES = (
    "全权自主",
    "自由发挥",
    "全权自主托管",
    "取消指令",
    "回归自主",
    "恢复自主",
    "切回自主",
)
_REPEAT_FARM_CUES = ("刷", "连刷", "重复", "再打", "挂机", "复刷", "多打")
_BOUNDED_ACTION_CUES = (
    "扫box",
    "扫描box",
    "扫描干员",
    "扫仓库",
    "扫描仓库",
    "做日常",
    "清日常",
    "日常领奖",
    "领奖",
    "领邮件",
    "邮箱",
    "收菜",
    "基建",
    "公招",
    "信用商店",
    "买信用",
    "校准",
    "重扫",
    "查局面",
    "查看当前局面",
    "看一眼",
    "抽卡",
    "十连",
    "单抽",
    "升到",
    "升级",
    "精一",
    "精二",
)
_PERSISTENT_GROUP_MARKERS = (
    "长期养号目标",
    "update_goals",
    "连续推进主线",
    "开启全自动托管",
    "继续全自动托管",
)

_TERMINAL_PAUSE_PHASES = frozenset(
    {
        AutonomyPhase.PAUSED_LOGIN,
        AutonomyPhase.PAUSED_GUARD,
        AutonomyPhase.NEEDS_USER,
    }
)


def _is_group_command(objective: str) -> bool:
    clean = str(objective or "").strip()
    return clean.startswith(_GROUP_CMD_PREFIXES) or clean.startswith(_SCHEDULED_DAILY_PREFIX)


def _is_oneshot_group_command(objective: str) -> bool:
    clean = str(objective or "").strip()
    if clean.startswith(_SCHEDULED_DAILY_PREFIX):
        return True
    return _is_group_command(clean) and not any(tok in clean for tok in _PERSISTENT_GROUP_MARKERS)


def normalize_daily_times(raw: Any) -> list[str]:
    """Validate and canonicalize daily routine schedule times (``HH:MM``)."""
    if isinstance(raw, str):
        items = [part.strip() for part in re.split(r"[,，;\s]+", raw) if part.strip()]
    elif isinstance(raw, (list, tuple)):
        items = [str(part or "").strip() for part in raw if str(part or "").strip()]
    else:
        raise ValueError("daily_routine_times 必须是时间列表或逗号分隔字符串")
    normalized: set[str] = set()
    for tok in items:
        m = _DAILY_TIME_RE.fullmatch(tok)
        if not m:
            raise ValueError(f"无效定时时间：{tok!r}（需为 HH:MM，例如 04:15）")
        hh, mm = int(m.group(1)), int(m.group(2))
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            raise ValueError(f"定时时间越界：{tok!r}（小时 0~23，分钟 0~59）")
        normalized.add(f"{hh:02d}:{mm:02d}")
    return sorted(normalized)[:6]


def _is_generic_push_command(objective: str) -> bool:
    clean = str(objective or "").strip()
    return (
        "连续推进主线" in clean
        or "主线未通关新关" in clean
        or ("全自动托管" in clean and "重点：" not in clean)
    )


def _is_pure_autonomous_command(objective: str) -> bool:
    clean = str(objective or "").strip()
    if not clean or clean == _DEFAULT_AUTONOMY_OBJECTIVE:
        return True
    if _STAGE_TARGET_RE.search(clean):
        return False
    low = clean.lower()
    if any(cue in low for cue in _BOUNDED_ACTION_CUES):
        return False
    return any(cue in clean for cue in _AUTONOMOUS_RESET_CUES)


def _is_bounded_user_directive(objective: str) -> bool:
    """Return True if ``objective`` is a finite user request that should auto-release back to autonomous mode."""
    clean = str(objective or "").strip()
    if not clean or clean == _DEFAULT_AUTONOMY_OBJECTIVE:
        return False
    if _is_pure_autonomous_command(clean):
        return False
    if _is_oneshot_group_command(clean):
        return True
    if _STAGE_TARGET_RE.search(clean):
        return True
    low = clean.lower()
    return any(cue in low for cue in _BOUNDED_ACTION_CUES)


def _targeted_stages_satisfied(objective: str, gamedata: Any, memory: Any) -> list[str]:
    """Return canonical stage codes if every explicitly targeted stage in ``objective`` is now cleared."""
    clean = str(objective or "").strip()
    if not clean or any(cue in clean for cue in _REPEAT_FARM_CUES):
        return []
    raw_tokens = [m.group(0).upper() for m in _STAGE_TARGET_RE.finditer(clean)]
    if not raw_tokens:
        return []

    lookup_fn = getattr(gamedata, "lookup_stage", None)
    targets: list[str] = []
    for tok in raw_tokens:
        code = tok
        if callable(lookup_fn):
            row = lookup_fn(tok)
            if not isinstance(row, dict) or not row.get("code") or row.get("is_story_only"):
                continue
            code = str(row["code"])
        if code not in targets:
            targets.append(code)
    if not targets:
        return []

    require_3star = ("3星" in clean) or ("三星" in clean) or ("3★" in clean)
    cleared = (
        set(memory.get_3star_cleared_stages())
        if require_3star and hasattr(memory, "get_3star_cleared_stages")
        else set(memory.get_cleared_stages())
    )
    return targets if all(code in cleared for code in targets) else []


def _utc_now_iso() -> str:
    return now_iso(timespec="milliseconds")


def _new_event_id(prefix: str = "rt") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def _put_drop_oldest(queue: asyncio.Queue[RuntimeEvent], event: RuntimeEvent) -> None:
    try:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        queue.put_nowait(event)
    except Exception:
        pass


def _format_box_top(box: list[dict[str, Any]], limit: int = 12) -> list[str]:
    result: list[str] = []
    for row in box[:limit]:
        if isinstance(row, dict):
            name = str(row.get("name") or "").strip()
            if not name:
                continue
            rarity = row.get("rarity", "?")
            elite = row.get("elite", "?")
            level = row.get("level", "?")
            result.append(f"{name}(★{rarity} 精{elite} Lv{level})")
        elif isinstance(row, str) and row.strip():
            result.append(row.strip())
    return result


class AutonomousRuntime:
    """Durable multi-cycle autonomous scheduler, state manager, and SSE event hub."""

    def __init__(
        self,
        ctrl: DeviceControllerProtocol,
        perception: PerceptionEngineProtocol,
        ui_toolkit: Any,
        battle_engine: Any,
        maa_toolkit: Any,
        maa_runner: MaaRunnerProtocol,
        gamedata: Any,
        memory: MemoryStoreProtocol,
        guard: SafetyGuardProtocol,
        llm_client: Any,
        skills_dir: Path | str,
        system1_reflex: Any | None = None,
        fast_skills: Any | None = None,
    ) -> None:
        self.ctrl = ctrl
        self.perception = perception
        self.ui_toolkit = ui_toolkit
        self.battle_engine = battle_engine
        self.maa_toolkit = maa_toolkit
        self.maa_runner = maa_runner
        self.gamedata = gamedata
        self.memory = memory
        self.guard = guard
        self.fast_skills = fast_skills
        self.llm_client = llm_client
        self.skills_dir = Path(skills_dir).resolve()

        self._lock = threading.RLock()
        self._config: RuntimeConfig = self.memory.load_runtime_config()
        self._state: RuntimeState = self.memory.load_runtime_state()
        set_gacha = getattr(self.guard, "set_allow_orundum_gacha", None)
        if callable(set_gacha) and bool(getattr(self.guard.status(), "allow_orundum_gacha", False)) != bool(self._config.allow_orundum_gacha):
            set_gacha(self._config.allow_orundum_gacha)
        set_en = getattr(self.guard, "set_enabled", None)
        if callable(set_en) and bool(getattr(self.guard.status(), "enabled", True)) != bool(self._config.guard_enabled):
            set_en(self._config.guard_enabled)

        self._stop_event = threading.Event()
        self._closed_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._run_token: int = 0
        self._running: bool = False
        self._busy: bool = False
        self._replan_interrupt: bool = False
        self._cycle_count: int = 0
        self._step_count: int = 0
        self._current_job: str = ""
        self._latest_vision_jpeg: bytes | None = None

        self._events: deque[RuntimeEvent] = deque(maxlen=_EVENT_RING_SIZE)
        self._subscribers_lock = threading.Lock()
        self._subscribers: dict[asyncio.Queue[RuntimeEvent], asyncio.AbstractEventLoop | None] = {}

        if system1_reflex is None:
            env_flag = os.environ.get("SYSTEM1_REFLEX_ENABLED", "true").strip().lower() not in {
                "0",
                "false",
                "no",
                "off",
            }
            ov_fn = getattr(perception, "openvino_status", None)
            ov_status = ov_fn() if callable(ov_fn) else None
            ov_ready = bool(isinstance(ov_status, dict) and ov_status.get("ready"))
            self.system1_reflex: Any = System1Reflex(enabled=(env_flag and ov_ready))
        else:
            self.system1_reflex = system1_reflex
        if self.fast_skills is not None and getattr(self.fast_skills, "system1_reflex", None) is None:
            self.fast_skills.system1_reflex = self.system1_reflex

        self.orchestrator = LocalMissionOrchestrator(
            maa_toolkit=maa_toolkit,
            fast_skills=self.fast_skills,
            ui_toolkit=ui_toolkit,
            system1_reflex=self.system1_reflex,
            memory=memory,
            guard=guard,
            gamedata=gamedata,
            state_getter=self._get_runtime_state,
            state_saver=self._save_runtime_state,
            lock=self._lock,
        )

        self.tools = ToolRegistry(
            ui_toolkit=ui_toolkit,
            battle_engine=battle_engine,
            maa_toolkit=maa_toolkit,
            gamedata=gamedata,
            memory=memory,
            guard=guard,
            skills_dir=self.skills_dir,
            allow_stage_replay=lambda: self._config.allow_stage_replay,
            secrets_provider=self._llm_secrets,
            fast_skills=self.fast_skills,
            mission_enqueuer=self.orchestrator,
        )

        self.context_manager = ContextManager()
        self.strategist = ArknightsStrategist(gamedata=gamedata, memory=memory, guard=guard)

        self.agent = DafeiyuReActAgent(
            llm_client=llm_client,
            tools=self.tools,
            memory=memory,
            guard=guard,
            gamedata=gamedata,
            ui_toolkit=ui_toolkit,
            system1_reflex=self.system1_reflex,
            context_manager=self.context_manager,
            strategist=self.strategist,
        )
        set_stop = getattr(battle_engine, "set_stop_checker", None)
        if callable(set_stop):
            set_stop(lambda: self._stop_event.is_set())

        self._daily_thread = threading.Thread(
            target=self._daily_scheduler_loop,
            name="dafeiyu-daily-scheduler",
            daemon=True,
        )
        self._daily_thread.start()

    def _get_runtime_state(self) -> RuntimeState:
        with self._lock:
            return self._state

    def _save_runtime_state(self, state: RuntimeState) -> None:
        with self._lock:
            self._state = state
            self.memory.save_runtime_state(state)

    def _set_current_job(self, job: str) -> None:
        with self._lock:
            self._current_job = str(job or "")

    def _detect_fast_scene_label(self) -> str:
        try:
            frame = self.ctrl.screencap_bgr(max_age=2.0, allow_stale=True)
            if frame is None:
                return ""
            obs = self.perception.observe(frame, mode="fast", draw_grid=False)
            scene = str(getattr(obs, "scene", "") or "")
            conf = float(getattr(obs, "scene_confidence", 0.0) or 0.0)
            return f"{scene} ({conf:.2f})" if scene else ""
        except Exception:
            return ""

    def _llm_secrets(self) -> tuple[str, ...]:
        fn = getattr(self.llm_client, "secrets_for_redaction", None)
        if callable(fn):
            try:
                return tuple(fn())
            except Exception:
                return ()
        return ()

    def _redact(self, text: str) -> str:
        return redact_credentials(text, secrets=self._llm_secrets())

    # ------------------------------------------------------------------
    # Event ring buffer + thread-safe async SSE fan-out
    # ------------------------------------------------------------------

    def subscribe_events(self) -> asyncio.Queue[RuntimeEvent]:
        """Register an async SSE subscriber queue safely from any loop/thread."""
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        queue: asyncio.Queue[RuntimeEvent] = asyncio.Queue(maxsize=_SSE_QUEUE_SIZE)
        with self._subscribers_lock:
            self._subscribers[queue] = loop
        return queue

    def unsubscribe_events(self, queue: asyncio.Queue[RuntimeEvent]) -> None:
        with self._subscribers_lock:
            self._subscribers.pop(queue, None)

    def get_recent_events(self, limit: int = 100) -> list[RuntimeEvent]:
        if limit <= 0:
            return []
        with self._lock:
            return list(self._events)[-limit:]

    def _emit_event(self, event: RuntimeEvent) -> None:
        with self._lock:
            self._events.append(event)
            if event.kind == "tool_call":
                self._step_count += 1
                tool = str(event.detail.get("tool") or "")
                if tool:
                    self._current_job = tool
                self._state = self._state.model_copy(update={"last_step": event.summary})
            elif event.kind == "tool_result":
                self._current_job = "v3 ReAct"
                self._state = self._state.model_copy(update={"last_step": event.summary})
            elif event.kind in ("thought", "phase", "guard", "error"):
                self._state = self._state.model_copy(update={"last_step": event.summary})

        with self._subscribers_lock:
            subscribers = list(self._subscribers.items())

        for queue, loop in subscribers:
            if loop is not None and not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(_put_drop_oldest, queue, event)
                    continue
                except RuntimeError:
                    pass
            _put_drop_oldest(queue, event)

    def _emit_runtime_event(self, kind: str, summary: str, detail: dict[str, Any] | None = None) -> RuntimeEvent:
        event = RuntimeEvent(
            id=_new_event_id(kind),
            timestamp=_utc_now_iso(),
            kind=kind,  # type: ignore[arg-type]
            summary=self._redact(summary)[:500],
            detail=detail or {},
        )
        self._emit_event(event)
        return event

    def _on_vision_frame(self, jpeg_bytes: bytes) -> None:
        if jpeg_bytes:
            with self._lock:
                self._latest_vision_jpeg = jpeg_bytes

    def _cancel_maa_safely(self) -> None:
        try:
            self.maa_runner.cancel()
        except Exception:
            pass

    def _is_maa_busy(self) -> bool:
        if getattr(self.ctrl, "external_maa_busy", False):
            return True
        with self._lock:
            return self._current_job.startswith(("maa_", "prts_"))

    # ------------------------------------------------------------------
    # Lifecycle & Control API
    # ------------------------------------------------------------------

    def _skip_pending_missions_locked(self) -> list[Any]:
        queue = list(getattr(self._state, "mission_queue", []) or [])
        return [
            item.model_copy(update={"status": "skipped"}) if item.status in ("pending", "running") else item
            for item in queue
        ]

    def start(
        self,
        objective: str = "",
        continuous: bool | None = None,
        *,
        preempt: bool | None = None,
        persist_continuous: bool = True,
        preserve_queue: bool = False,
        reset_objective: bool = False,
    ) -> dict[str, Any]:
        """Start autonomous loop, queue group commands safely, switch to autonomous mode, or preempt immediately."""
        if self.guard.is_halted():
            reason = self.guard.status().halt_reason or "安全保护触发"
            with self._lock:
                self._state = self._state.model_copy(
                    update={"phase": AutonomyPhase.PAUSED_GUARD, "next_wake_at": ""}
                )
                self.memory.save_runtime_state(self._state)
            return {"ok": False, "error": f"安全闸门已停机：{reason}"}

        clean_objective = str(objective or "").strip()
        if clean_objective and _is_pure_autonomous_command(clean_objective) and not _is_group_command(clean_objective):
            clean_objective = ""
            reset_objective = True

        should_cancel_maa = False
        requeue_reply: dict[str, Any] | None = None

        with self._lock:
            cont = self._config.continuous if continuous is None else bool(continuous)
            thread_alive = self._thread is not None and self._thread.is_alive()

            # Case 1: Already actively running -> switch to autonomous, queue, or preempt if new objective provided.
            if self._running and thread_alive and self._config.enabled:
                if reset_objective and not clean_objective:
                    had_directive = bool(
                        self._state.active_objective
                        or self._state.pending_objective
                        or self._state.queued_objectives
                        or self._state.resume_objective
                    )
                    cfg_updates: dict[str, Any] = {"enabled": True}
                    if persist_continuous:
                        cfg_updates["continuous"] = cont
                    self._config = self._config.model_copy(update=cfg_updates)
                    self.memory.save_runtime_config(self._config)
                    state_upd: dict[str, Any] = {
                        "active_objective": "",
                        "pending_objective": "",
                        "queued_objectives": [],
                        "resume_objective": "",
                        "continuous": cont,
                        "last_mission_report": None,
                        "next_wake_at": "",
                    }
                    if preempt:
                        state_upd["mission_queue"] = self._skip_pending_missions_locked()
                        self._replan_interrupt = True
                        self._stop_event.set()
                        should_cancel_maa = self._is_maa_busy()
                    elif not self._busy and self._state.phase == AutonomyPhase.SLEEPING:
                        self._replan_interrupt = True
                        self._stop_event.set()
                    self._state = self._state.model_copy(update=state_upd)
                    self.memory.save_runtime_state(self._state)
                    msg = (
                        "已清除定向指令，切回全权自主托管"
                        if had_directive
                        else "已在全权自主托管模式运行中"
                    )
                    self._emit_runtime_event("system", msg, {"autonomous_mode": True, "preempt": bool(preempt)})
                    requeue_reply = {
                        "ok": True,
                        "requeued": False,
                        "switched_to_autonomous": True,
                        "message": msg,
                    }
                elif clean_objective:
                    use_preempt = bool(preempt) if preempt is not None else (not _is_group_command(clean_objective))
                    existing_queue = [
                        str(item).strip() for item in self._state.queued_objectives if str(item).strip()
                    ]
                    if (
                        clean_objective == self._state.active_objective
                        or clean_objective in existing_queue
                        or clean_objective == self._state.pending_objective
                    ):
                        return {
                            "ok": True,
                            "requeued": False,
                            "already_running": True,
                            "message": "相同指令已在执行或排队中，无需重复打断",
                        }
                    if (
                        _is_group_command(clean_objective)
                        and _is_generic_push_command(clean_objective)
                        and ("主线" in self._state.active_objective or "推图" in self._state.active_objective)
                        and not _is_oneshot_group_command(self._state.active_objective)
                    ):
                        return {
                            "ok": True,
                            "requeued": False,
                            "already_running": True,
                            "message": "已经在自动推进主线中，不打断当前战斗",
                        }

                    cfg_updates: dict[str, Any] = {"enabled": True}
                    if persist_continuous:
                        cfg_updates["continuous"] = cont
                    self._config = self._config.model_copy(update=cfg_updates)
                    self.memory.save_runtime_config(self._config)

                    if not use_preempt:
                        if len(existing_queue) >= _MAX_QUEUED_OBJECTIVES:
                            existing_queue = existing_queue[-(_MAX_QUEUED_OBJECTIVES - 1) :]
                        existing_queue.append(clean_objective)
                        cur_pending = str(self._state.pending_objective or "").strip()
                        self._state = self._state.model_copy(
                            update={
                                "queued_objectives": existing_queue,
                                "pending_objective": cur_pending or existing_queue[0],
                                "continuous": cont,
                                "next_wake_at": "",
                            }
                        )
                        self.memory.save_runtime_state(self._state)
                        if not self._busy and self._state.phase == AutonomyPhase.SLEEPING:
                            self._stop_event.set()
                        q_pos = len(existing_queue)
                        q_msg = f"已温和排入队列（第 {q_pos} 位，等当前战斗/步骤安全结束后执行）：{clean_objective}"
                        self._emit_runtime_event(
                            "system",
                            q_msg,
                            {"queued_objectives": existing_queue, "queued_position": q_pos, "graceful": True},
                        )
                        requeue_reply = {
                            "ok": True,
                            "requeued": True,
                            "queued_position": q_pos,
                            "graceful": True,
                            "message": f"已排入队列（第 {q_pos} 位），等当前战斗/步骤结束后立刻执行：{clean_objective}",
                        }
                    else:
                        filtered_queue = [q for q in existing_queue if q != clean_objective]
                        self._state = self._state.model_copy(
                            update={
                                "queued_objectives": filtered_queue[:_MAX_QUEUED_OBJECTIVES],
                                "pending_objective": clean_objective,
                                "continuous": cont,
                                "mission_queue": self._skip_pending_missions_locked(),
                                "last_mission_report": None,
                                "next_wake_at": "",
                            }
                        )
                        self.memory.save_runtime_state(self._state)
                        self._replan_interrupt = True
                        self._stop_event.set()
                        should_cancel_maa = self._is_maa_busy()
                        requeue_msg = f"已插队新指令：{clean_objective}"
                        self._emit_runtime_event("system", requeue_msg, {"pending_objective": clean_objective})
                        requeue_reply = {"ok": True, "requeued": True, "message": requeue_msg}
                else:
                    if continuous is not None and bool(continuous) != bool(self._state.continuous):
                        if persist_continuous:
                            self._config = self._config.model_copy(update={"continuous": cont})
                            self.memory.save_runtime_config(self._config)
                        self._state = self._state.model_copy(update={"continuous": cont})
                        self.memory.save_runtime_state(self._state)
                    return {
                        "ok": True,
                        "requeued": False,
                        "already_running": True,
                        "message": "自主运营已在运行中",
                    }
            else:
                # Case 2: Launch fresh scheduler loop.
                self._run_token += 1
                token = self._run_token
                self._stop_event = threading.Event()
                self._replan_interrupt = False
                cfg_updates = {"enabled": True}
                if persist_continuous:
                    cfg_updates["continuous"] = cont
                self._config = self._config.model_copy(update=cfg_updates)
                self.memory.save_runtime_config(self._config)
                state_update: dict[str, Any] = {
                    "active_objective": clean_objective,
                    "continuous": cont,
                    "phase": AutonomyPhase.RUNNING,
                    "next_wake_at": "",
                }
                if not preserve_queue:
                    state_update.update(
                        {
                            "pending_objective": "",
                            "queued_objectives": [],
                            "resume_objective": "",
                            "last_mission_report": None,
                        }
                    )
                    if reset_objective or (
                        clean_objective and clean_objective != str(self._state.active_objective or "").strip()
                    ):
                        state_update["mission_queue"] = self._skip_pending_missions_locked()
                self._state = self._state.model_copy(update=state_update)
                self.memory.save_runtime_state(self._state)
                self._running = True
                self._thread = threading.Thread(
                    target=self._loop,
                    args=(token, self._stop_event),
                    name=f"dafeiyu-v3-runtime-{token}",
                    daemon=True,
                )
                self._thread.start()
                start_msg = f"已启动自主运营：{clean_objective}" if clean_objective else "已启动自主运营"
                self._emit_runtime_event(
                    "phase",
                    start_msg,
                    {"phase": AutonomyPhase.RUNNING.value, "objective": clean_objective, "continuous": cont},
                )
                return {"ok": True, "requeued": False, "message": start_msg}

        if should_cancel_maa:
            self._cancel_maa_safely()
        assert requeue_reply is not None
        return requeue_reply

    def _has_queued_objective(self) -> bool:
        with self._lock:
            return bool(self._state.queued_objectives or self._state.pending_objective)

    def _pop_next_queued_locked(self) -> str:
        queue = [str(item).strip() for item in self._state.queued_objectives if str(item).strip()]
        pend = str(self._state.pending_objective or "").strip()
        if pend and (not queue or pend != queue[0]):
            promoted = pend
        elif queue:
            promoted = queue.pop(0)
        else:
            promoted = pend
        next_pending = queue[0] if queue else ""
        resume_target = self._state.resume_objective
        if _is_oneshot_group_command(promoted) and not resume_target:
            prev = str(self._state.active_objective or "").strip()
            resume_target = (
                prev if (prev and not _is_oneshot_group_command(prev)) else _DEFAULT_AUTONOMY_OBJECTIVE
            )
        elif promoted and not _is_group_command(promoted):
            resume_target = ""
        self._state = self._state.model_copy(
            update={
                "active_objective": promoted,
                "queued_objectives": queue,
                "pending_objective": next_pending,
                "resume_objective": resume_target,
                "mission_queue": self._skip_pending_missions_locked(),
                "last_mission_report": None,
                "phase": AutonomyPhase.RUNNING,
                "next_wake_at": "",
            }
        )
        self.memory.save_runtime_state(self._state)
        return promoted

    def clear_objective(self, *, cancel_current: bool = False) -> dict[str, Any]:
        """Clear sticky/queued manual directives without halting autonomous operation."""
        should_cancel_maa = False
        with self._lock:
            old_obj = str(self._state.active_objective or "").strip()
            was_running = bool(self._running and self._thread is not None and self._thread.is_alive())
            updates: dict[str, Any] = {
                "active_objective": "",
                "pending_objective": "",
                "queued_objectives": [],
                "resume_objective": "",
                "last_mission_report": None,
                "next_wake_at": "",
            }
            if cancel_current or not was_running:
                updates["mission_queue"] = self._skip_pending_missions_locked()
            self._state = self._state.model_copy(update=updates)
            self.memory.save_runtime_state(self._state)
            if was_running and (cancel_current or self._state.phase == AutonomyPhase.SLEEPING):
                self._replan_interrupt = True
                self._stop_event.set()
                if cancel_current:
                    should_cancel_maa = self._is_maa_busy()

        if should_cancel_maa:
            self._cancel_maa_safely()

        msg = (
            f"已取消指令「{old_obj}」并回归全权自主模式"
            if old_obj
            else "已清空排队指令并处于全权自主模式"
        )
        self._emit_runtime_event("system", msg, {"cleared_objective": old_obj, "cancel_current": bool(cancel_current)})
        return {"ok": True, "cleared": True, "cancelled_current": bool(cancel_current), "message": msg}

    def remove_queued_objective(self, *, index: int | None = None, objective: str = "") -> dict[str, Any]:
        """Remove a specific pending user directive from ``queued_objectives``."""
        with self._lock:
            queue = [str(item).strip() for item in self._state.queued_objectives if str(item).strip()]
            removed = ""
            if index is not None and 0 <= index < len(queue):
                removed = queue.pop(index)
            elif objective:
                target = str(objective).strip()
                if target in queue:
                    queue.remove(target)
                    removed = target
            cur_pending = str(self._state.pending_objective or "").strip()
            if not cur_pending or cur_pending == removed:
                next_pending = queue[0] if queue else ""
            else:
                next_pending = cur_pending
            self._state = self._state.model_copy(
                update={
                    "queued_objectives": queue,
                    "pending_objective": next_pending,
                }
            )
            self.memory.save_runtime_state(self._state)
        if removed:
            self._emit_runtime_event("system", f"已移出排队指令：{removed}", {"queued_objectives": queue})
        return {"ok": True, "removed": removed, "queued_objectives": queue, "pending_objective": next_pending}

    def clear_mission_queue(self) -> dict[str, Any]:
        """Skip all pending/running items in LocalMissionOrchestrator's mission_queue."""
        with self._lock:
            pending_count = sum(1 for it in self._state.mission_queue if it.status in ("pending", "running"))
            self._state = self._state.model_copy(
                update={
                    "mission_queue": self._skip_pending_missions_locked(),
                    "last_mission_report": None,
                }
            )
            self.memory.save_runtime_state(self._state)
        msg = f"已清空本地任务队列（跳过 {pending_count} 项待执行任务）"
        self._emit_runtime_event("system", msg, {"cleared_count": pending_count})
        return {"ok": True, "cleared_count": pending_count, "message": msg}

    def stop(self, *, clear_objective: bool = True) -> dict[str, Any]:
        """Stop autonomous loop immediately and cancel active MAA execution."""
        with self._lock:
            self._config = self._config.model_copy(update={"enabled": False})
            self.memory.save_runtime_config(self._config)
            self._replan_interrupt = False
            self._stop_event.set()
            updates: dict[str, Any] = {
                "pending_objective": "",
                "queued_objectives": [],
                "resume_objective": "",
                "mission_queue": self._skip_pending_missions_locked(),
                "last_mission_report": None,
                "phase": AutonomyPhase.IDLE,
                "next_wake_at": "",
            }
            if clear_objective:
                updates["active_objective"] = ""
            self._state = self._state.model_copy(update=updates)
            self.memory.save_runtime_state(self._state)
            self._current_job = ""

        # Cancel MAA unconditionally so long-running subprocess/MaaCore jobs terminate right away.
        self._cancel_maa_safely()
        self._emit_runtime_event("phase", "已停止自主运营", {"phase": AutonomyPhase.IDLE.value})
        return {"ok": True, "phase": AutonomyPhase.IDLE.value, "message": "已停止自主运营"}

    def auto_resume_if_enabled(self) -> bool:
        """Resume persisted autonomous objective automatically after host/container reboot."""
        with self._lock:
            self._config = self.memory.load_runtime_config()
            self._state = self.memory.load_runtime_state()
            if not self._config.enabled:
                return False
            if self.guard.is_halted():
                return False
            if self._state.phase in _TERMINAL_PAUSE_PHASES:
                return False
            objective = self._state.active_objective or self._state.pending_objective
            continuous = self._state.continuous

        res = self.start(objective=objective, continuous=continuous, persist_continuous=False, preserve_queue=True)
        return bool(res.get("ok"))

    def update_config(self, patch: dict[str, Any]) -> RuntimeConfig:
        """Validate, sync SafetyGuard settings, and persist RuntimeConfig atomically."""
        if not isinstance(patch, dict):
            raise ValueError("配置更新必须是字典")
        unknown = set(patch) - set(RuntimeConfig.model_fields)
        if unknown:
            raise ValueError(f"包含未知配置项：{sorted(unknown)}")

        should_cancel_maa = False
        with self._lock:
            merged = self._config.model_dump()
            patch_norm = dict(patch)
            if "daily_routine_times" in patch_norm:
                patch_norm["daily_routine_times"] = normalize_daily_times(patch_norm["daily_routine_times"])
            merged.update(patch_norm)
            validated = RuntimeConfig.model_validate(merged)

            if validated.default_sleep_minutes < 0 or validated.default_sleep_minutes > 30:
                raise ValueError("default_sleep_minutes 必须在 0 到 30 之间（禁止 60 分钟强制休眠）")
            if validated.inter_cycle_seconds < 0:
                raise ValueError("inter_cycle_seconds 必须为非负整数")
            if validated.max_steps_per_cycle < 1:
                raise ValueError("max_steps_per_cycle 必须为正整数")
            if validated.gacha_reserve_orundum < 0:
                raise ValueError("gacha_reserve_orundum 必须为非负整数")
            if not (1 <= validated.gacha_max_pulls_per_banner <= 300):
                raise ValueError("gacha_max_pulls_per_banner 必须在 1 到 300 之间")

            self._config = validated
            self.memory.save_runtime_config(validated)

            if "continuous" in patch:
                self._state = self._state.model_copy(update={"continuous": validated.continuous})
                self.memory.save_runtime_state(self._state)

            if "preferred_provider_id" in patch:
                reconf = getattr(self.llm_client, "reconfigure", None)
                if callable(reconf):
                    try:
                        reconf(preferred_provider_id=validated.preferred_provider_id)
                    except Exception:
                        pass

            if "allow_orundum_gacha" in patch:
                self.guard.set_allow_orundum_gacha(validated.allow_orundum_gacha)
            if "guard_enabled" in patch:
                set_en = getattr(self.guard, "set_enabled", None)
                if callable(set_en):
                    set_en(validated.guard_enabled)
                if not validated.guard_enabled:
                    if self._state.phase == AutonomyPhase.PAUSED_GUARD:
                        self._state = self._state.model_copy(update={"phase": AutonomyPhase.IDLE})
                        self.memory.save_runtime_state(self._state)
                    self._emit_runtime_event(
                        "guard",
                        "安全闸门已关闭（仅保留反人机验证码拦截）",
                        {"enabled": False},
                    )

            if patch.get("enabled") is False and self._running:
                self._stop_event.set()
                should_cancel_maa = True

        if should_cancel_maa:
            self._cancel_maa_safely()
        return validated

    def reset_guard(self) -> GuardStatus:
        """Reset SafetyGuard halt state and return phase to IDLE."""
        status = self.guard.reset()
        with self._lock:
            if self._state.phase in _TERMINAL_PAUSE_PHASES:
                self._state = self._state.model_copy(update={"phase": AutonomyPhase.IDLE})
                self.memory.save_runtime_state(self._state)
        self._emit_runtime_event("guard", "安全闸门停机状态已解除", {"halted": status.halted})
        return status

    def check_daily_schedule(self, now: datetime | None = None) -> str | None:
        """Trigger at most one scheduled daily-routine cycle when an enabled slot enters its window."""
        current = now.astimezone(local_tz()) if now is not None else now_local()
        today = current.strftime("%Y-%m-%d")
        yesterday = (current - timedelta(days=1)).strftime("%Y-%m-%d")
        now_min = current.hour * 60 + current.minute

        with self._lock:
            if not self._config.daily_routine_enabled:
                return None
            if self.guard.is_halted() or self._state.phase in _TERMINAL_PAUSE_PHASES:
                return None
            try:
                slots = normalize_daily_times(self._config.daily_routine_times)
            except ValueError:
                return None
            if not slots:
                return None

            chosen_slot: str | None = None
            chosen_date: str = today
            for slot in slots:
                hh, mm = (int(part) for part in slot.split(":"))
                slot_min = hh * 60 + mm
                elapsed_min = (now_min - slot_min) % 1440
                if 0 <= elapsed_min < _DAILY_CATCHUP_WINDOW_MIN:
                    anchor_date = today if now_min >= slot_min else yesterday
                    if self._state.daily_routine_last_slots.get(slot) != anchor_date:
                        chosen_slot = slot
                        chosen_date = anchor_date
                        break
            if chosen_slot is None:
                return None

            was_running = bool(
                self._running
                and self._thread is not None
                and self._thread.is_alive()
                and self._config.enabled
            )
            cont_mode = self._state.continuous if was_running else False

        objective = (
            f'定时日常任务（{chosen_slot}）：请优先使用 enqueue_daily_routine(modules=["startup","award","mall","recruit","infrast"]) '
            "完成每日签到、基建收菜换班、公开招募、信用商店采购与任务领奖，并检查邮箱红点；"
            "若基建(infrast)未解锁、卡教学或超时失败，请跳过 infrast 仅完成 award/mall/recruit 后立刻调用 "
            'finish_cycle(outcome="completed") 恢复原主线运营。'
        )
        res = self.start(objective=objective, continuous=cont_mode, preempt=False, persist_continuous=False)
        if not res.get("ok"):
            return None

        with self._lock:
            cutoff = (current - timedelta(days=7)).strftime("%Y-%m-%d")
            updated_slots = {
                k: v
                for k, v in self._state.daily_routine_last_slots.items()
                if k in slots and str(v) >= cutoff
            }
            updated_slots[chosen_slot] = chosen_date
            self._state = self._state.model_copy(update={"daily_routine_last_slots": updated_slots})
            self.memory.save_runtime_state(self._state)

        self._emit_runtime_event(
            "system",
            f"触发每日定时日常任务（{chosen_slot} Asia/Shanghai）",
            {"slot": chosen_slot, "date": chosen_date, "was_running": was_running},
        )
        return chosen_slot

    def _daily_scheduler_loop(self) -> None:
        while not self._closed_event.wait(timeout=30.0):
            try:
                self.check_daily_schedule()
            except Exception as exc:
                logger.warning("daily scheduler tick error: %s", self._redact(str(exc)))

    def _compute_next_daily_at(self, now: datetime | None = None) -> str:
        if not self._config.daily_routine_enabled:
            return ""
        try:
            slots = normalize_daily_times(self._config.daily_routine_times)
        except ValueError:
            return ""
        if not slots:
            return ""
        current = now.astimezone(local_tz()) if now is not None else now_local()
        today = current.strftime("%Y-%m-%d")
        now_min = current.hour * 60 + current.minute
        for slot in slots:
            hh, mm = (int(part) for part in slot.split(":"))
            slot_min = hh * 60 + mm
            if slot_min > now_min or (
                slot_min <= now_min < slot_min + _DAILY_CATCHUP_WINDOW_MIN
                and self._state.daily_routine_last_slots.get(slot) != today
            ):
                return f"今天 {slot}"
        return f"明日 {slots[0]}"

    # ------------------------------------------------------------------
    # Scheduler Loop
    # ------------------------------------------------------------------

    def _compute_sleep_seconds(self, outcome: CycleResult) -> float:
        if outcome.outcome == "battle_continue":
            return 0.0
        if outcome.outcome == "error":
            return _TRANSIENT_ERROR_BACKOFF_S
        if outcome.sleep_minutes > 0:
            max_min = 30 if outcome.outcome == "out_of_sanity" else 15
            return float(min(outcome.sleep_minutes, max_min) * 60)
        if self._config.default_sleep_minutes > 0:
            return float(min(self._config.default_sleep_minutes, 15) * 60)
        return float(max(0, self._config.inter_cycle_seconds))

    def _release_scheduled_daily_locked(self, reason: str) -> str:
        """Release a scheduled daily slot back to ``resume_objective`` (or autonomous mode) safely."""
        old_obj = str(self._state.active_objective or "").strip()
        restored = str(self._state.resume_objective or "").strip()
        self._state = self._state.model_copy(
            update={
                "active_objective": restored,
                "resume_objective": "",
                "last_mission_report": None,
                "mission_queue": self._skip_pending_missions_locked(),
                "phase": AutonomyPhase.RUNNING,
                "next_wake_at": "",
            }
        )
        self.memory.save_runtime_state(self._state)
        self._emit_runtime_event(
            "system",
            reason,
            {"released_scheduled_objective": old_obj, "resumed_objective": restored},
        )
        return restored

    def _loop(self, token: int, stop_event: threading.Event) -> None:
        pending_rescue_reason = ""
        pending_rescue_auto_exit = True
        force_strategic_replan = False
        one_shot_strategic_cycles = 0
        scheduled_daily_cycles = 0
        last_tracked_objective = ""
        last_failure_sig = ""
        same_failure_streak = 0
        battle_continue_streak = 0
        set_stop = getattr(self.battle_engine, "set_stop_checker", None)
        if callable(set_stop):
            set_stop(stop_event.is_set)
        try:
            while True:
                with self._lock:
                    if token != self._run_token:
                        return
                    if self._state.queued_objectives or self._state.pending_objective:
                        self._pop_next_queued_locked()
                        self._replan_interrupt = False
                        stop_event.clear()
                        pending_rescue_reason = ""
                        battle_continue_streak = 0
                        force_strategic_replan = False
                        one_shot_strategic_cycles = 0
                        last_failure_sig = ""
                        same_failure_streak = 0
                    elif self._config.enabled and self._replan_interrupt:
                        self._replan_interrupt = False
                        stop_event.clear()
                        pending_rescue_reason = ""
                        battle_continue_streak = 0
                        force_strategic_replan = False
                        one_shot_strategic_cycles = 0
                        last_failure_sig = ""
                        same_failure_streak = 0
                    elif stop_event.is_set() or not self._config.enabled:
                        break
                    if (
                        self._state.active_objective
                        and self._state.continuous
                        and not self.orchestrator.has_pending_missions()
                    ):
                        satisfied = _targeted_stages_satisfied(
                            self._state.active_objective,
                            self.gamedata,
                            self.memory,
                        )
                        if satisfied:
                            old_dir = self._state.active_objective
                            restored = self._state.resume_objective or ""
                            self._state = self._state.model_copy(
                                update={
                                    "active_objective": restored,
                                    "resume_objective": "",
                                    "last_mission_report": None,
                                }
                            )
                            self.memory.save_runtime_state(self._state)
                            self._emit_runtime_event(
                                "system",
                                f"定向指令「{old_dir}」目标关卡（{','.join(satisfied)}）已通关，自动回归全权自主推进",
                                {"released_objective": old_dir, "satisfied_stages": satisfied},
                            )
                    cur_obj = self._state.active_objective
                    if cur_obj != last_tracked_objective:
                        last_tracked_objective = cur_obj
                        one_shot_strategic_cycles = 0
                        scheduled_daily_cycles = 0
                        last_failure_sig = ""
                        same_failure_streak = 0
                        battle_continue_streak = 0

                    if self.guard.is_halted():
                        self._state = self._state.model_copy(
                            update={"phase": AutonomyPhase.PAUSED_GUARD, "next_wake_at": ""}
                        )
                        self._config = self._config.model_copy(update={"enabled": False})
                        self.memory.save_runtime_state(self._state)
                        self.memory.save_runtime_config(self._config)
                        break

                    objective = self._state.active_objective
                    max_steps = self._config.max_steps_per_cycle
                    strategic_mode = bool(self._config.strategic_mode)
                    self._busy = True
                    self._current_job = "v3 ReAct"
                    self._state = self._state.model_copy(
                        update={"phase": AutonomyPhase.RUNNING, "next_wake_at": ""}
                    )
                    self.memory.save_runtime_state(self._state)

                # Branch 1: L3 Local 0-Token Mission Queue
                if (
                    strategic_mode
                    and not pending_rescue_reason
                    and not force_strategic_replan
                    and self.orchestrator.has_pending_missions()
                ):
                    try:
                        report = self.orchestrator.run_next_mission(
                            stop_event=stop_event,
                            emit_event=self._emit_event,
                            set_job=self._set_current_job,
                        )
                    except Exception as exc:
                        safe_err = self._redact(str(exc))
                        self._emit_runtime_event("error", f"本地编排器异常：{safe_err}", {"objective": objective})
                        report = None
                        force_strategic_replan = True
                    with self._lock:
                        if token != self._run_token:
                            return
                        self._busy = False
                        self._current_job = ""
                        if report is not None:
                            self._state = self._state.model_copy(
                                update={
                                    "last_diary": report.summary,
                                    "last_report": report.summary,
                                    "last_mission_report": report.model_dump(mode="json"),
                                }
                            )
                            self.memory.save_runtime_state(self._state)

                        # Queued / preempted objective or manual cancel-to-autonomous arrived during orchestrator execution
                        if self._config.enabled and (
                            self._state.queued_objectives or self._state.pending_objective or self._replan_interrupt
                        ):
                            self._replan_interrupt = False
                            stop_event.clear()
                            pending_rescue_reason = ""
                            battle_continue_streak = 0
                            force_strategic_replan = False
                            continue

                        if report is not None:
                            if report.status == "paused_auth":
                                ev_id = f"PAUSED_LOGIN|{report.summary[:80]}"
                                self._state = self._state.model_copy(
                                    update={"phase": AutonomyPhase.PAUSED_LOGIN, "latest_event_id": ev_id, "next_wake_at": ""}
                                )
                                self._config = self._config.model_copy(update={"enabled": False})
                                self.memory.save_runtime_state(self._state)
                                self.memory.save_runtime_config(self._config)
                                break

                            if report.status == "paused_guard" or self.guard.is_halted():
                                self._state = self._state.model_copy(
                                    update={"phase": AutonomyPhase.PAUSED_GUARD, "next_wake_at": ""}
                                )
                                self._config = self._config.model_copy(update={"enabled": False})
                                self.memory.save_runtime_state(self._state)
                                self.memory.save_runtime_config(self._config)
                                break

                            if report.status == "need_rescue" and not stop_event.is_set():
                                pending_rescue_reason = report.summary or "本地编排器遇到未知界面阻断"
                                pending_rescue_auto_exit = True
                                continue

                            if report.status == "completed":
                                last_failure_sig = ""
                                same_failure_streak = 0
                            elif report.status in ("failed", "out_of_sanity"):
                                fail_sig = f"{report.kind}:{report.target}:{report.failure_category}"
                                if fail_sig == last_failure_sig:
                                    same_failure_streak += 1
                                else:
                                    last_failure_sig = fail_sig
                                    same_failure_streak = 1

                            # Continue draining remaining queue items at 0 LLM tokens!
                            if (
                                report.status == "completed"
                                and self.orchestrator.has_pending_missions()
                                and not stop_event.is_set()
                            ):
                                continue

                            # Bounded scheduled-daily failure guard: never stay trapped on failed/stalled infrast forever.
                            is_scheduled_daily = str(self._state.active_objective or "").strip().startswith(
                                _SCHEDULED_DAILY_PREFIX
                            )
                            summary_low = (report.summary or "").lower()
                            is_infrast_or_stall = any(
                                tok in summary_low for tok in ("timeout", "超时", "stall", "无进度", "基建", "infrast")
                            )
                            if (
                                is_scheduled_daily
                                and report.status in ("failed", "out_of_sanity")
                                and (
                                    same_failure_streak >= 2
                                    or (report.kind == "daily_routine" and is_infrast_or_stall)
                                )
                                and self._state.continuous
                                and self._config.enabled
                                and not stop_event.is_set()
                            ):
                                self._release_scheduled_daily_locked(
                                    f"定时日常遇到阻塞（{report.summary or report.failure_category}），自动跳过并恢复原自主运营目标"
                                )
                                pending_rescue_reason = ""
                                force_strategic_replan = False
                                same_failure_streak = 0
                                last_failure_sig = ""
                                continue

                            # Bounded user directive finished its local mission queue -> release back to autonomous!
                            if (
                                report.status == "completed"
                                and not self.orchestrator.has_pending_missions()
                                and self._state.continuous
                                and self._config.enabled
                                and not stop_event.is_set()
                                and _is_bounded_user_directive(self._state.active_objective)
                            ):
                                old_dir = self._state.active_objective
                                restored = self._state.resume_objective or ""
                                self._state = self._state.model_copy(
                                    update={
                                        "active_objective": restored,
                                        "resume_objective": "",
                                        "last_mission_report": None,
                                    }
                                )
                                self.memory.save_runtime_state(self._state)
                                self._emit_runtime_event(
                                    "system",
                                    f"定向指令「{old_dir}」任务队列已全部完成，自动回归全权自主托管",
                                    {"released_objective": old_dir},
                                )
                                continue

                            # Guard non-continuous (one-shot) runs against endless strategic ping-pong loops.
                            one_shot_exhausted = (
                                not self._state.continuous
                                and report.status in ("failed", "out_of_sanity")
                                and (one_shot_strategic_cycles >= 4 or same_failure_streak >= 2)
                            )
                            if one_shot_exhausted:
                                self._emit_runtime_event(
                                    "system",
                                    f"单次任务连续遇阻（{report.kind} {report.target}: {report.failure_category or report.status}），停止重复重排",
                                    {
                                        "one_shot_strategic_cycles": one_shot_strategic_cycles,
                                        "same_failure_streak": same_failure_streak,
                                        "summary": report.summary,
                                    },
                                )
                            # Queue finished or hit failure/out_of_sanity: wake Strategic L4 to report/replan.
                            elif strategic_mode and not stop_event.is_set():
                                if report.status in ("failed", "out_of_sanity"):
                                    force_strategic_replan = True
                                continue
                        elif force_strategic_replan and strategic_mode and not stop_event.is_set():
                            continue

                        if not self._state.continuous or not self._config.enabled or stop_event.is_set():
                            self._state = self._state.model_copy(
                                update={"phase": AutonomyPhase.IDLE, "next_wake_at": ""}
                            )
                            if not self._state.continuous:
                                self._config = self._config.model_copy(update={"enabled": False})
                                self.memory.save_runtime_config(self._config)
                            self.memory.save_runtime_state(self._state)
                            break
                        continue

                # Branches 2/3/4: L4 ReAct (Rescue / Strategic / Legacy Full)
                ran_strategic = False
                try:
                    run_kwargs: dict[str, Any] = {
                        "objective": objective,
                        "max_steps": max_steps,
                        "stop_event": stop_event,
                        "emit_event": self._emit_event,
                        "on_vision_frame": self._on_vision_frame,
                    }
                    try:
                        sig_params = inspect.signature(self.agent.run_cycle).parameters
                    except (TypeError, ValueError):
                        sig_params = {}
                    if "yield_requested" in sig_params:
                        run_kwargs["yield_requested"] = self._has_queued_objective

                    active_rescue_reason = ""
                    if pending_rescue_reason and "mode" in sig_params:
                        active_rescue_reason = pending_rescue_reason
                        run_kwargs["mode"] = "rescue"
                        run_kwargs["max_steps"] = min(12 if pending_rescue_auto_exit else 24, max_steps)
                        run_kwargs["rescue_reason"] = pending_rescue_reason
                        if "auto_exit_on_safe_scene" in sig_params:
                            run_kwargs["auto_exit_on_safe_scene"] = pending_rescue_auto_exit
                        pending_rescue_reason = ""
                        pending_rescue_auto_exit = True
                    elif strategic_mode and "mode" in sig_params:
                        ran_strategic = True
                        if str(objective or "").strip().startswith(_SCHEDULED_DAILY_PREFIX):
                            scheduled_daily_cycles += 1
                        if not self._state.continuous:
                            one_shot_strategic_cycles += 1
                        force_strategic_replan = False
                        run_kwargs["mode"] = "strategic"
                        run_kwargs["max_steps"] = min(6, max_steps)
                        if "current_scene" in sig_params:
                            run_kwargs["current_scene"] = self._detect_fast_scene_label()
                        if "mission_report" in sig_params:
                            run_kwargs["mission_report"] = self._state.last_mission_report
                        if "queue_status" in sig_params:
                            run_kwargs["queue_status"] = self.orchestrator.queue_status()

                    outcome = self.agent.run_cycle(**run_kwargs)
                except Exception as exc:
                    safe_err = self._redact(str(exc))
                    self._emit_runtime_event("error", f"轮次运行异常：{safe_err}", {"objective": objective})
                    outcome = CycleResult(
                        phase=AutonomyPhase.IDLE,
                        outcome="error",
                        summary="这一轮执行时遇到一点意外，我稍等几秒再试。",
                        error=safe_err,
                    )

                with self._lock:
                    if token != self._run_token:
                        return
                    self._busy = False
                    self._current_job = ""

                    if outcome.outcome != "stopped":
                        self._cycle_count += 1

                    state_updates: dict[str, Any] = {}
                    if outcome.summary:
                        state_updates["last_diary"] = outcome.summary
                        state_updates["last_report"] = outcome.summary
                    if outcome.event_id:
                        state_updates["latest_event_id"] = outcome.event_id
                    if ran_strategic or outcome.outcome == "rescue_resolved":
                        state_updates["last_mission_report"] = None
                    if state_updates:
                        self._state = self._state.model_copy(update=state_updates)

                    # Queued / preempted objective or manual cancel-to-autonomous arrived while cycle was running
                    if self._config.enabled and (
                        self._state.queued_objectives or self._state.pending_objective or self._replan_interrupt
                    ):
                        self._replan_interrupt = False
                        stop_event.clear()
                        pending_rescue_reason = ""
                        battle_continue_streak = 0
                        force_strategic_replan = False
                        continue

                    if (
                        outcome.outcome == "need_rescue"
                        and self._config.enabled
                        and not stop_event.is_set()
                    ):
                        battle_continue_streak = 0
                        pending_rescue_reason = getattr(outcome, "rescue_reason", "") or outcome.summary
                        pending_rescue_auto_exit = False
                        continue

                    if (
                        outcome.outcome == "battle_continue"
                        and self._config.enabled
                        and not stop_event.is_set()
                        and battle_continue_streak < 4
                    ):
                        battle_continue_streak += 1
                        if strategic_mode:
                            pending_rescue_reason = (
                                active_rescue_reason
                                or "战斗仍在进行中（已自动暂停），继续在 Rescue Mode 无缝打完当前残局"
                            )
                            pending_rescue_auto_exit = False
                        continue
                    if outcome.outcome != "battle_continue":
                        battle_continue_streak = 0

                    # Strategic brain enqueued local missions -> execute them right away with 0 sleep!
                    if (
                        strategic_mode
                        and self._config.enabled
                        and not stop_event.is_set()
                        and self.orchestrator.has_pending_missions()
                    ):
                        continue

                    if (
                        self._config.enabled
                        and not stop_event.is_set()
                        and str(self._state.active_objective or "").strip().startswith(_SCHEDULED_DAILY_PREFIX)
                        and outcome.phase == AutonomyPhase.IDLE
                        and not self.orchestrator.has_pending_missions()
                        and (
                            outcome.outcome in ("completed", "progress", "blocked", "error", "out_of_sanity")
                            or scheduled_daily_cycles >= 2
                        )
                    ):
                        self._release_scheduled_daily_locked(
                            f"定时日常任务结束（{outcome.outcome}），自动恢复原自主运营目标：{self._state.resume_objective or '全权自主'}"
                        )
                        continue

                    if (
                        self._config.enabled
                        and not stop_event.is_set()
                        and self._state.resume_objective
                        and outcome.outcome in ("completed", "progress")
                        and outcome.phase == AutonomyPhase.IDLE
                    ):
                        restored = self._state.resume_objective
                        self._state = self._state.model_copy(
                            update={
                                "active_objective": restored,
                                "resume_objective": "",
                                "phase": AutonomyPhase.RUNNING,
                                "next_wake_at": "",
                            }
                        )
                        self.memory.save_runtime_state(self._state)
                        self._emit_runtime_event(
                            "system",
                            f"群友单次指令已完成，自动恢复原自主运营目标：{restored}",
                            {"resumed_objective": restored},
                        )
                        continue

                    if (
                        self._config.enabled
                        and not stop_event.is_set()
                        and self._state.continuous
                        and outcome.outcome == "completed"
                        and outcome.phase == AutonomyPhase.IDLE
                        and not self.orchestrator.has_pending_missions()
                        and _is_bounded_user_directive(self._state.active_objective)
                    ):
                        old_dir = self._state.active_objective
                        self._state = self._state.model_copy(
                            update={
                                "active_objective": "",
                                "resume_objective": "",
                                "last_mission_report": None,
                                "phase": AutonomyPhase.RUNNING,
                                "next_wake_at": "",
                            }
                        )
                        self.memory.save_runtime_state(self._state)
                        self._emit_runtime_event(
                            "system",
                            f"定向指令「{old_dir}」已达成，自动回归全权自主推进",
                            {"released_objective": old_dir},
                        )
                        continue

                    # Terminal pause states (login/auth, guard halt, needs_user).
                    if outcome.phase == AutonomyPhase.PAUSED_LOGIN or outcome.auth_required:
                        ev_id = outcome.event_id or f"PAUSED_LOGIN|{outcome.summary[:80]}"
                        self._state = self._state.model_copy(
                            update={
                                "phase": AutonomyPhase.PAUSED_LOGIN,
                                "latest_event_id": ev_id,
                                "next_wake_at": "",
                            }
                        )
                        self._config = self._config.model_copy(update={"enabled": False})
                        self.memory.save_runtime_state(self._state)
                        self.memory.save_runtime_config(self._config)
                        break

                    if outcome.phase == AutonomyPhase.PAUSED_GUARD or self.guard.is_halted():
                        self._state = self._state.model_copy(
                            update={"phase": AutonomyPhase.PAUSED_GUARD, "next_wake_at": ""}
                        )
                        self._config = self._config.model_copy(update={"enabled": False})
                        self.memory.save_runtime_state(self._state)
                        self.memory.save_runtime_config(self._config)
                        break

                    if outcome.phase == AutonomyPhase.NEEDS_USER or outcome.needs_user:
                        self._state = self._state.model_copy(
                            update={"phase": AutonomyPhase.NEEDS_USER, "next_wake_at": ""}
                        )
                        self._config = self._config.model_copy(update={"enabled": False})
                        self.memory.save_runtime_state(self._state)
                        self.memory.save_runtime_config(self._config)
                        break

                    if not self._state.continuous or not self._config.enabled or stop_event.is_set():
                        idle_updates: dict[str, Any] = {"phase": AutonomyPhase.IDLE, "next_wake_at": ""}
                        if not self._state.continuous and outcome.outcome == "completed":
                            idle_updates["active_objective"] = ""
                        self._state = self._state.model_copy(update=idle_updates)
                        if not self._state.continuous:
                            self._config = self._config.model_copy(update={"enabled": False})
                            self.memory.save_runtime_config(self._config)
                        self.memory.save_runtime_state(self._state)
                        break

                    sleep_s = self._compute_sleep_seconds(outcome)
                    if sleep_s <= 0:
                        self._state = self._state.model_copy(
                            update={"phase": AutonomyPhase.RUNNING, "next_wake_at": ""}
                        )
                        self.memory.save_runtime_state(self._state)
                        continue
                    wake_str = (now_local() + timedelta(seconds=sleep_s)).strftime("%Y-%m-%d %H:%M:%S")
                    self._state = self._state.model_copy(
                        update={"phase": AutonomyPhase.SLEEPING, "next_wake_at": wake_str}
                    )
                    self.memory.save_runtime_state(self._state)

                if sleep_s > 0:
                    stop_event.wait(timeout=sleep_s)
        except Exception as exc:
            self._emit_runtime_event("error", f"调度循环异常：{self._redact(str(exc))}")
        finally:
            with self._lock:
                if token == self._run_token:
                    self._running = False
                    self._busy = False
                    self._current_job = ""
                    self._thread = None
                    if self._state.phase not in _TERMINAL_PAUSE_PHASES:
                        self._state = self._state.model_copy(
                            update={"phase": AutonomyPhase.IDLE, "next_wake_at": ""}
                        )
                    else:
                        self._state = self._state.model_copy(update={"next_wake_at": ""})
                    self.memory.save_runtime_state(self._state)

    # ------------------------------------------------------------------
    # Status, AstrBot Bridge Brief & Live Vision JPEG
    # ------------------------------------------------------------------

    def get_status(self) -> RuntimeStatusResponse:
        guard_status = self.guard.status()
        campaign_info: dict[str, Any] = {}
        load_cs = getattr(self.memory, "load_campaign_state", None)
        if callable(load_cs):
            try:
                cs = load_cs()
                if cs is not None and (getattr(cs, "active_milestone_id", "") or getattr(cs, "target_stage", "")):
                    active_m = next(
                        (m for m in getattr(cs, "milestones", []) if m.id == cs.active_milestone_id),
                        None,
                    )
                    campaign_info = {
                        "phase_label": getattr(cs, "phase_label", ""),
                        "milestone_id": getattr(cs, "active_milestone_id", ""),
                        "title": getattr(active_m, "title", "") if active_m is not None else "",
                        "target_stage": getattr(cs, "target_stage", ""),
                        "summary": getattr(cs, "last_strategy_summary", ""),
                        "pending_user_decisions": list(getattr(cs, "pending_user_decisions", []) or []),
                    }
            except Exception:
                campaign_info = {}
        with self._lock:
            mq_items = list(self._state.mission_queue or [])
            active_mq = [it for it in mq_items if it.status in ("running", "pending")]
            recent_mq = [it for it in mq_items if it.status not in ("running", "pending")][-4:]
            merged_mq = [*recent_mq, *active_mq][-8:]
            serialized_mq = [
                {
                    "id": it.id,
                    "kind": it.kind,
                    "status": it.status,
                    "target": self.orchestrator._mission_target(it),
                    "attempts": it.attempts,
                }
                for it in merged_mq
            ]
            return RuntimeStatusResponse(
                ok=True,
                running=self._running,
                busy=self._busy,
                phase=self._state.phase,
                current_objective=self._state.active_objective,
                pending_objective=self._state.pending_objective,
                queued_objectives=list(self._state.queued_objectives or []),
                resume_objective=self._state.resume_objective,
                autonomous_mode=(not bool(str(self._state.active_objective or "").strip())),
                last_step=self._state.last_step,
                last_diary=self._state.last_diary,
                next_wake_at=self._state.next_wake_at,
                next_daily_at=self._compute_next_daily_at(),
                cycle_count=self._cycle_count,
                step_count=self._step_count,
                provider=str(getattr(self.llm_client, "provider_id", "") or ""),
                model=str(getattr(self.llm_client, "model", "") or ""),
                device_connected=bool(getattr(self.ctrl, "connected", False)),
                maa_mode=str(getattr(self.maa_runner, "mode", "unknown") or "unknown"),
                mission_queue_active=serialized_mq,
                campaign_milestone=campaign_info,
                config=self._config.model_copy(),
                guard=guard_status,
            )

    def get_bridge_brief(self) -> BridgeBriefResponse:
        """Exact 100% compatible payload for AstrBot GET /api/bridge/brief."""
        guard_status = self.guard.status()
        snapshot = self.memory.get_snapshot()
        box = self.memory.get_box()
        lessons = [entry.model_dump(mode="json") for entry in self.memory.get_lessons(limit=5)]
        copilots_count = self.memory.count_copilots()

        with self._lock:
            phase = self._state.phase
            if phase == AutonomyPhase.NEEDS_USER and self._state.latest_event_id.startswith("PAUSED_LOGIN|"):
                phase = AutonomyPhase.PAUSED_LOGIN
            return BridgeBriefResponse(
                ok=True,
                autonomy_running=self._running,
                autonomy_phase=phase.value,
                busy=self._busy,
                current_job=self._current_job or self._state.active_objective,
                next_wake_at=self._state.next_wake_at,
                last_diary=self._state.last_diary,
                last_report=self._state.last_report,
                latest_event_id=self._state.latest_event_id,
                guard_halted=guard_status.halted,
                guard_reason=guard_status.halt_reason,
                box_count=len(box),
                box_top=_format_box_top(box, limit=12),
                recent_lessons=lessons,
                local_copilots_count=copilots_count,
                snapshot=snapshot,
            )

    def latest_vision_jpeg(self) -> bytes | None:
        """Return latest annotated JPEG from runtime vision cache, battle engine, or perception."""
        with self._lock:
            cached = self._latest_vision_jpeg
        if cached:
            return cached

        battle_getter = getattr(self.battle_engine, "latest_annotated_jpeg", None)
        if callable(battle_getter):
            try:
                battle_jpeg = battle_getter()
                if isinstance(battle_jpeg, (bytes, bytearray)) and battle_jpeg:
                    return bytes(battle_jpeg)
            except Exception:
                pass

        try:
            perc_jpeg = self.perception.latest_annotated_jpeg()
            if isinstance(perc_jpeg, (bytes, bytearray)) and perc_jpeg:
                return bytes(perc_jpeg)
        except Exception:
            pass
        return None

    def close(self) -> None:
        """Cleanly stop scheduler thread, cancel & close MAA runner, and clear subscribers."""
        self._closed_event.set()
        self.stop()
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.5)
        if self._daily_thread.is_alive() and self._daily_thread is not threading.current_thread():
            self._daily_thread.join(timeout=1.5)
        try:
            self.maa_runner.close()
        except Exception:
            pass
        with self._subscribers_lock:
            self._subscribers.clear()

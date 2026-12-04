"""Layer 4 FastAPI Control Plane & Zero-Touch AstrBot Compatibility API."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
import inspect
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..contracts import (
    AccountSnapshot,
    AutonomyPhase,
    BridgeBriefResponse,
    DiaryEntry,
    ErrorCode,
    GuardStatus,
    LessonEntry,
    LessonsResponse,
    RuntimeConfig,
    RuntimeEvent,
    RuntimeStatusResponse,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
)
from ..guard import DeviceLock, DeviceLockedError, SafetyGuard
from ..persistence import atomic_write_bytes, sweep_orphan_temps
from ..timeutil import now_local

logger = logging.getLogger("ak_v3.web")

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SECRET_RE = re.compile(
    r"(?i)(api[_-]?key|authorization|token|secret|password)\s*[:=]\s*['\"]?(?:bearer\s+)?([^\s,'\";}]+)|\bbearer\s+([^\s,'\";}]+)|\bsk-[A-Za-z0-9._*-]+"
)
_MANUAL_LOCK_TIMEOUT_S = 1.2
_DEVICE_BUSY_MESSAGE = "设备正被大肥鱼/MAA 占用，请先停止托管或勾选抢占接管"


class StartRequest(BaseModel):
    continuous: bool | None = None
    objective: str = ""
    preempt: bool | None = None
    reset_objective: bool = False


class ObjectiveClearRequest(BaseModel):
    cancel_current: bool = False


class ObjectiveRemoveRequest(BaseModel):
    index: int | None = None
    objective: str = ""


class ReconcileStageRequest(BaseModel):
    stage_code: str


class TapRequest(BaseModel):
    x: int
    y: int
    preempt: bool = False


class SwipeRequest(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int
    duration_ms: int = 280
    preempt: bool = False


class KeyRequest(BaseModel):
    key: str | int
    preempt: bool = False


class TextRequest(BaseModel):
    text: str
    preempt: bool = False


class LaunchRequest(BaseModel):
    preempt: bool = False


class GuardResetRequest(BaseModel):
    note: str = ""


class SmokeNavigateRequest(BaseModel):
    target: str
    episode: int | None = None
    stage: str = ""


def _redact(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        if m.group(1):
            return f"{m.group(1)}=[REDACTED]"
        if m.group(3):
            return "Bearer [REDACTED]"
        return "[REDACTED]"

    return _SECRET_RE.sub(_repl, str(text or ""))


def _dump(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return value


def _clamp_xy(x: int, y: int) -> tuple[int, int]:
    return (
        max(0, min(SCREEN_WIDTH - 1, int(x))),
        max(0, min(SCREEN_HEIGHT - 1, int(y))),
    )


def _format_box_top(operators: list[dict[str, Any]], limit: int = 12) -> list[str]:
    result: list[str] = []
    for item in operators[:limit]:
        if isinstance(item, str) and item.strip():
            result.append(item.strip())
            continue
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        rarity, elite, level = item.get("rarity"), item.get("elite"), item.get("level")
        if rarity is not None and elite is not None and level is not None:
            result.append(f"{name}(★{rarity} 精{elite} Lv{level})")
        else:
            result.append(name)
    return result


def _get_guard_status(app: FastAPI) -> GuardStatus:
    guard = getattr(app.state, "guard", None)
    if guard is None:
        runtime = getattr(app.state, "runtime", None)
        guard = getattr(runtime, "guard", None) if runtime is not None else None
    if guard is not None:
        raw = guard.status()
        return raw if isinstance(raw, GuardStatus) else GuardStatus.model_validate(raw)
    return GuardStatus()


def _get_memory(app: FastAPI) -> Any:
    memory = getattr(app.state, "memory", None)
    if memory is not None:
        return memory
    runtime = getattr(app.state, "runtime", None)
    return getattr(runtime, "memory", None) if runtime is not None else None


def _get_status(app: FastAPI) -> RuntimeStatusResponse:
    runtime = getattr(app.state, "runtime", None)
    if runtime is not None:
        getter = getattr(runtime, "get_status", None) or getattr(runtime, "status", None)
        if callable(getter):
            raw = getter()
            if isinstance(raw, RuntimeStatusResponse):
                return raw
            if isinstance(raw, dict):
                return RuntimeStatusResponse.model_validate(raw)
    ctrl = getattr(app.state, "ctrl", None)
    memory = _get_memory(app)
    cfg = RuntimeConfig()
    if memory is not None and callable(getattr(memory, "load_runtime_config", None)):
        loaded_cfg = memory.load_runtime_config()
        cfg = loaded_cfg if isinstance(loaded_cfg, RuntimeConfig) else RuntimeConfig.model_validate(loaded_cfg)
    return RuntimeStatusResponse(
        ok=True,
        device_connected=bool(getattr(ctrl, "connected", False)) if ctrl is not None else False,
        config=cfg,
        guard=_get_guard_status(app),
    )


def _get_bridge_brief(app: FastAPI) -> BridgeBriefResponse:
    runtime = getattr(app.state, "runtime", None)
    if runtime is not None:
        getter = getattr(runtime, "get_bridge_brief", None) or getattr(runtime, "bridge_brief", None)
        if callable(getter):
            raw = getter()
            if isinstance(raw, BridgeBriefResponse):
                return raw
            if isinstance(raw, dict):
                return BridgeBriefResponse.model_validate(raw)

    status = _get_status(app)
    memory = _get_memory(app)
    guard_status = status.guard
    snapshot = AccountSnapshot()
    box: list[dict[str, Any]] = []
    lessons: list[dict[str, Any]] = []
    copilots_count = 0
    last_report = status.last_diary
    latest_event_id = ""

    if memory is not None:
        if callable(getattr(memory, "get_snapshot", None)):
            raw_snap = memory.get_snapshot()
            snapshot = raw_snap if isinstance(raw_snap, AccountSnapshot) else AccountSnapshot.model_validate(raw_snap)
        if callable(getattr(memory, "get_box", None)):
            box = list(memory.get_box() or [])
        if callable(getattr(memory, "get_lessons", None)):
            lessons = [_dump(item) for item in (memory.get_lessons(limit=5) or [])]
        if callable(getattr(memory, "count_copilots", None)):
            copilots_count = int(memory.count_copilots() or 0)
        if callable(getattr(memory, "load_runtime_state", None)):
            state = memory.load_runtime_state()
            last_report = str(getattr(state, "last_report", "") or status.last_diary)
            latest_event_id = str(getattr(state, "latest_event_id", "") or "")

    return BridgeBriefResponse(
        ok=True,
        autonomy_running=status.running,
        autonomy_phase=status.phase.value,
        busy=status.busy,
        current_job=status.current_objective or status.last_step,
        next_wake_at=status.next_wake_at,
        last_diary=status.last_diary,
        last_report=last_report,
        latest_event_id=latest_event_id,
        guard_halted=guard_status.halted,
        guard_reason=guard_status.halt_reason,
        box_count=len(box),
        box_top=_format_box_top(box),
        recent_lessons=lessons,
        local_copilots_count=copilots_count,
        snapshot=snapshot,
    )


def _mask_fingerprint(fp: str) -> str:
    clean = str(fp or "").strip()
    if len(clean) >= 6:
        return f"{clean[:3]}***{clean[-3:]}"
    return clean


def _get_ledger_payload(app: FastAPI) -> dict[str, Any]:
    memory = _get_memory(app)
    read_fn = getattr(memory, "read_ledger_snapshot", None) if memory is not None else None
    ledger = getattr(memory, "ledger", None) if memory is not None else None
    if not callable(read_fn) or ledger is None:
        return {"ok": True, "available": False, "brief": {}, "fields": {}, "depot": {}, "audit": []}
    try:
        lsnap = read_fn()
        get_depot = getattr(memory, "get_depot", None)
        depot = get_depot() if callable(get_depot) else None
        audits = ledger.get_audit_entries(limit=30) if callable(getattr(ledger, "get_audit_entries", None)) else []
        return {
            "ok": True,
            "available": True,
            "revision": lsnap.revision,
            "account_epoch": lsnap.account_epoch,
            "server": lsnap.server,
            "account_fingerprint": _mask_fingerprint(lsnap.account_fingerprint),
            "brief": lsnap.to_brief_dict(),
            "snapshot": lsnap.to_account_snapshot().model_dump(mode="json"),
            "fields": {
                k: {
                    "value": rec.value,
                    "status": rec.status,
                    "source": rec.source,
                    "verified_at": rec.verified_at,
                }
                for k, rec in lsnap.fields.items()
            },
            "depot": {
                "status": lsnap.depot_status,
                "updated_at": lsnap.depot_updated_at,
                "total_exp": int(getattr(depot, "total_exp", 0) or 0) if depot else 0,
                "permits_single": int(getattr(depot, "permits_single", 0) or 0) if depot else 0,
                "permits_ten": int(getattr(depot, "permits_ten", 0) or 0) if depot else 0,
                "selector_tickets": list(getattr(depot, "selector_tickets", []) or []) if depot else [],
            },
            "roster": {
                "status": lsnap.roster_status,
                "updated_at": lsnap.roster_updated_at,
                "count": len(lsnap.roster),
            },
            "audit": list(reversed(audits)),
        }
    except Exception:
        return {"ok": True, "available": False, "brief": {}, "fields": {}, "depot": {}, "audit": []}


def _get_lessons(app: FastAPI, limit: int) -> LessonsResponse:
    if limit <= 0:
        return LessonsResponse(ok=True, lessons=[])
    memory = _get_memory(app)
    raw_items: list[Any] = []
    if memory is not None and callable(getattr(memory, "get_lessons", None)):
        raw_items = list(memory.get_lessons(limit=limit) or [])
    else:
        runtime = getattr(app.state, "runtime", None)
        if runtime is not None and callable(getattr(runtime, "get_lessons", None)):
            raw_items = list(runtime.get_lessons(limit=limit) or [])
    entries = [
        item if isinstance(item, LessonEntry) else LessonEntry.model_validate(item)
        for item in raw_items[:limit]
    ]
    return LessonsResponse(ok=True, lessons=entries)


def _get_diary(app: FastAPI, limit: int) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    memory = _get_memory(app)
    raw_items: list[Any] = []
    if memory is not None and callable(getattr(memory, "get_recent_diary", None)):
        raw_items = list(memory.get_recent_diary(limit=limit) or [])
    else:
        runtime = getattr(app.state, "runtime", None)
        if runtime is not None and callable(getattr(runtime, "get_diary", None)):
            raw_items = list(runtime.get_diary(limit=limit) or [])
    return [
        (item if isinstance(item, DiaryEntry) else DiaryEntry.model_validate(item)).model_dump(mode="json")
        for item in raw_items[:limit]
    ]


def _serialize_event(item: Any) -> dict[str, Any]:
    if isinstance(item, RuntimeEvent):
        return item.model_dump(mode="json")
    return RuntimeEvent.model_validate(item).model_dump(mode="json")


def _get_events(app: FastAPI, limit: int) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    runtime = getattr(app.state, "runtime", None)
    if runtime is None:
        return []
    getter = getattr(runtime, "get_recent_events", None) or getattr(runtime, "events", None)
    if not callable(getter):
        return []
    raw_items = list(getter(limit=limit) or [])
    return [_serialize_event(item) for item in raw_items[-limit:]]


def _get_device_lock(app: FastAPI) -> DeviceLock | None:
    lock = getattr(app.state, "device_lock", None)
    if lock is not None:
        return lock
    ctrl = getattr(app.state, "ctrl", None)
    return getattr(ctrl, "device_lock", None) if ctrl is not None else None


async def _run_manual_locked(
    app: FastAPI,
    *,
    owner: str,
    preempt: bool,
    action: Callable[[], Any],
) -> tuple[bool, Any]:
    ctrl = getattr(app.state, "ctrl", None)
    if ctrl is None:
        return False, JSONResponse(
            status_code=503,
            content={
                "ok": False,
                "code": ErrorCode.DEVICE_DISCONNECTED.value,
                "error": "设备控制器未就绪",
            },
        )
    if preempt:
        runtime = getattr(app.state, "runtime", None)
        if runtime is not None and callable(getattr(runtime, "stop", None)):
            status = await asyncio.to_thread(_get_status, app)
            if status.running or status.busy:
                await asyncio.to_thread(runtime.stop)

    lock = _get_device_lock(app)

    def _exec() -> Any:
        if lock is not None:
            with lock.acquire(timeout_s=_MANUAL_LOCK_TIMEOUT_S, owner=f"web:{owner}"):
                return action()
        return action()

    try:
        return True, await asyncio.to_thread(_exec)
    except DeviceLockedError:
        return False, JSONResponse(
            status_code=423,
            content={
                "ok": False,
                "code": ErrorCode.DEVICE_BUSY.value,
                "error": _DEVICE_BUSY_MESSAGE,
            },
        )


def _resolve_gamedata_dir(data_dir: Path) -> Path:
    explicit = os.environ.get("GAMEDATA_DIR", "").strip()
    if explicit:
        cand = Path(explicit)
        if (cand / "operators_compact.json").is_file() and (cand / "stages_compact.json").is_file():
            return cand
    bundled = _REPO_ROOT / "data"
    if (bundled / "operators_compact.json").is_file():
        return bundled
    docker_bundled = Path("/app/gamedata")
    if (docker_bundled / "operators_compact.json").is_file():
        return docker_bundled
    return data_dir


def _build_default_stack(app: FastAPI) -> None:
    """Lazily wire Layer 0-3 production components inside FastAPI lifespan."""
    from ..brain.llm_client import OpenCodeLLMClient
    from ..brain.memory import CoalaMemory
    from ..brain.runtime import AutonomousRuntime
    from ..device.controller import DeviceController
    from ..device.video_stream import H264StreamHub
    from ..dataset import PassiveDatasetRecorder
    from ..engines.battle_engine import TacticalBattleEngine
    from ..engines.maa_toolkit import MaaToolkit
    from ..engines.maacore_backend import PersistentMaaCoreBackend
    from ..engines.ui_toolkit import UIToolkit
    from ..gamedata import GameDataIndex
    from ..perception.engine import PerceptionEngine
    from ..perception.hud import BattleHUDParser

    adb_target = os.environ.get("ADB_TARGET", "redroid:5555")
    data_dir = Path(os.environ.get("DATA_DIR", "/app/data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    sweep_orphan_temps(data_dir)
    app.state.capture_dir = Path(os.environ.get("CAPTURE_DIR", str(data_dir / "captures")))

    model_dir = Path(os.environ.get("MODEL_DIR", "/app/resource/model"))
    if not model_dir.exists() and (_REPO_ROOT / "models").exists():
        model_dir = _REPO_ROOT / "models"

    maa_data_dir = Path(os.environ.get("MAA_DATA_DIR", "/maa_state/data"))
    maa_config_dir = Path(os.environ.get("MAA_CONFIG_DIR", "/maa_state/config"))
    maa_cache_dir = Path(os.environ.get("MAA_CACHE_DIR", "/maa_state/cache"))
    tile_pos_env = os.environ.get("TILE_POS_DIR", "").strip()
    tile_pos_dir = Path(tile_pos_env) if tile_pos_env else maa_data_dir / "resource" / "Arknights-Tile-Pos"
    astrbot_config_path = os.environ.get("ASTRBOT_CONFIG_PATH", "").strip() or None
    astrbot_provider_id = os.environ.get("ASTRBOT_PROVIDER_ID", "opencode-go/deepseek-v4.1-flash")
    skills_dir = Path(os.environ.get("SKILLS_DIR", str(_REPO_ROOT / "skills")))

    if app.state.device_lock is None:
        app.state.device_lock = DeviceLock(data_dir / "device.lock")
    if app.state.guard is None:
        app.state.guard = SafetyGuard(data_dir / "v3_guard.json")
    if app.state.ctrl is None:
        app.state.ctrl = DeviceController(adb_target, device_lock=app.state.device_lock)
        app.state.ctrl.ensure_connected()
    if app.state.video_hub is None:
        app.state.video_hub = H264StreamHub(adb_target)
    if app.state.perception is None:
        app.state.perception = PerceptionEngine(model_dir=model_dir)
    gamedata = GameDataIndex(
        _resolve_gamedata_dir(data_dir),
        tile_pos_dir=tile_pos_dir if tile_pos_dir.is_dir() else None,
    )
    if app.state.memory is None:
        legacy_v2 = data_dir / "v2_memory"
        app.state.memory = CoalaMemory(
            base_dir=data_dir / "v3_memory",
            migrate_from=legacy_v2 if legacy_v2.is_dir() else None,
            gamedata=gamedata,
            maa_item_index_path=maa_data_dir / "resource" / "item_index.json",
        )

    prts_cache_dir = maa_cache_dir / "copilot"
    if app.state.maa_runner is None:
        app.state.maa_runner = PersistentMaaCoreBackend(
            maa_data_dir=maa_data_dir,
            maa_config_dir=maa_config_dir,
            prts_cache_dir=prts_cache_dir,
            adb_address=adb_target,
        )

    if app.state.runtime is None:
        hud_parser = BattleHUDParser(
            ocr=getattr(app.state.perception, "ocr", None),
            maa_resource_dir=maa_data_dir / "resource",
        )
        dataset_enabled = os.environ.get("DATASET_RECORD_ENABLED", "false").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        if app.state.dataset_recorder is None and dataset_enabled:
            dataset_dir = Path(os.environ.get("DATASET_DIR", "").strip() or (data_dir / "dataset"))
            try:
                max_mb = max(64, int(os.environ.get("DATASET_MAX_MB", "4096") or 4096))
            except ValueError:
                max_mb = 4096
            app.state.dataset_recorder = PassiveDatasetRecorder(
                dataset_dir,
                enabled=True,
                max_total_mb=max_mb,
            )
            try:
                sampler_interval = max(1.5, float(os.environ.get("DATASET_SAMPLE_INTERVAL_S", "3.0") or 3.0))
            except ValueError:
                sampler_interval = 3.0
            app.state.dataset_recorder.start_background_sampler(
                lambda: app.state.ctrl.screencap_bgr(max_age=2.0, allow_stale=True),
                interval_s=sampler_interval,
                source_fn=lambda: "maa_bg" if getattr(app.state.ctrl, "external_maa_busy", False) else "idle_bg",
            )
        ui_toolkit = UIToolkit(
            ctrl=app.state.ctrl,
            perception=app.state.perception,
            guard=app.state.guard,
            device_lock=app.state.device_lock,
            dataset_recorder=app.state.dataset_recorder,
            memory=app.state.memory,
            gamedata=gamedata,
        )
        battle_engine = TacticalBattleEngine(
            ctrl=app.state.ctrl,
            perception=app.state.perception,
            hud_parser=hud_parser,
            gamedata=gamedata,
            memory=app.state.memory,
            guard=app.state.guard,
            device_lock=app.state.device_lock,
            on_overlay_observation=ui_toolkit.publish_external_observation,
        )
        ui_navigator = None
        if os.environ.get("AK_PYTHON_NAV", "1").strip().lower() not in ("0", "false", "no", "off"):
            from ..engines.ui_navigator import PythonUINavigator

            ui_navigator = PythonUINavigator(
                ctrl=app.state.ctrl,
                perception=app.state.perception,
                ocr=getattr(app.state.perception, "ocr", None),
                guard=app.state.guard,
                gamedata=gamedata,
                hud_parser=hud_parser,
            )
        maa_toolkit = MaaToolkit(
            ctrl=app.state.ctrl,
            runner=app.state.maa_runner,
            memory=app.state.memory,
            guard=app.state.guard,
            gamedata=gamedata,
            device_lock=app.state.device_lock,
            maa_config_dir=maa_config_dir,
            prts_cache_dir=prts_cache_dir,
            ocr=getattr(app.state.perception, "ocr", None),
            maa_resource_dir=maa_data_dir / "resource",
            perception=app.state.perception,
            hud_parser=hud_parser,
            ui_navigator=ui_navigator,
            on_observation=ui_toolkit.publish_external_observation,
            dataset_recorder=app.state.dataset_recorder,
        )
        from ..engines.fast_skills import FastOperatorSkills

        fast_skills = FastOperatorSkills(
            ctrl=app.state.ctrl,
            perception=app.state.perception,
            ocr=getattr(app.state.perception, "ocr", None),
            gamedata=gamedata,
            guard=app.state.guard,
            memory=app.state.memory,
            device_lock=app.state.device_lock,
            maa_toolkit=maa_toolkit,
            dataset_recorder=app.state.dataset_recorder,
        )
        llm_client = OpenCodeLLMClient(
            preferred_provider_id=astrbot_provider_id,
            config_path=astrbot_config_path,
        )
        app.state.runtime = AutonomousRuntime(
            ctrl=app.state.ctrl,
            perception=app.state.perception,
            ui_toolkit=ui_toolkit,
            battle_engine=battle_engine,
            maa_toolkit=maa_toolkit,
            maa_runner=app.state.maa_runner,
            gamedata=gamedata,
            memory=app.state.memory,
            guard=app.state.guard,
            llm_client=llm_client,
            skills_dir=skills_dir,
            fast_skills=fast_skills,
        )


def _safe_close(component: Any, name: str) -> None:
    if component is None:
        return
    for method_name in ("close", "stop"):
        fn = getattr(component, method_name, None)
        if callable(fn):
            try:
                fn()
            except Exception as exc:
                logger.warning("Error closing %s.%s: %s", name, method_name, _redact(str(exc)))
            if method_name == "close":
                return


def create_app(
    *,
    runtime: Any = None,
    ctrl: Any = None,
    perception: Any = None,
    guard: Any = None,
    memory: Any = None,
    video_hub: Any = None,
    device_lock: DeviceLock | None = None,
    auto_start_lifespan: bool = True,
) -> FastAPI:
    """Create the Dafeiyu v3 FastAPI Control Plane application."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        try:
            if auto_start_lifespan:
                if any(
                    getattr(application.state, key) is None
                    for key in ("runtime", "ctrl", "perception", "guard", "memory", "video_hub")
                ):
                    _build_default_stack(application)
                rt = getattr(application.state, "runtime", None)
                if rt is not None and callable(getattr(rt, "auto_resume_if_enabled", None)):
                    try:
                        rt.auto_resume_if_enabled()
                    except Exception as exc:
                        logger.warning("auto_resume_if_enabled failed: %s", _redact(str(exc)))
            yield
        finally:
            if auto_start_lifespan:
                _safe_close(getattr(application.state, "runtime", None), "runtime")
                _safe_close(getattr(application.state, "video_hub", None), "video_hub")
                _safe_close(getattr(application.state, "perception", None), "perception")
                _safe_close(getattr(application.state, "maa_runner", None), "maa_runner")
                _safe_close(getattr(application.state, "dataset_recorder", None), "dataset_recorder")

    application = FastAPI(
        title="Dafeiyu Arknights v3 Mission Control",
        version="3.0.0",
        lifespan=lifespan,
    )
    application.state.runtime = runtime
    application.state.ctrl = ctrl
    application.state.perception = perception
    application.state.guard = guard
    application.state.memory = memory
    application.state.video_hub = video_hub
    application.state.device_lock = device_lock
    application.state.maa_runner = None
    application.state.dataset_recorder = None
    application.state.capture_dir = Path(os.environ.get("CAPTURE_DIR", "/tmp/dafeiyu_ak_v3_captures"))

    if _STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    def index_page() -> FileResponse:
        index_path = _STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Mission Control UI assets missing")
        return FileResponse(index_path)

    # ========================================================================
    # 10 Zero-Touch AstrBot Compatibility Endpoints (+ v3 aliases)
    # ========================================================================

    @application.get("/api/bridge/brief", response_model=BridgeBriefResponse)
    @application.get("/api/v2/bridge/brief", response_model=BridgeBriefResponse)
    @application.get("/api/v3/bridge/brief", response_model=BridgeBriefResponse)
    def api_bridge_brief() -> BridgeBriefResponse:
        return _get_bridge_brief(application)

    @application.get("/api/v2/status", response_model=RuntimeStatusResponse)
    @application.get("/api/v3/status", response_model=RuntimeStatusResponse)
    def api_runtime_status() -> RuntimeStatusResponse:
        return _get_status(application)

    @application.post("/api/v2/config")
    @application.post("/api/v3/config")
    def api_runtime_config(updates: dict[str, Any] = Body(...)) -> dict[str, Any]:
        rt = application.state.runtime
        try:
            clean_updates = dict(updates)
            if "daily_routine_times" in clean_updates:
                from ..brain.runtime import normalize_daily_times

                clean_updates["daily_routine_times"] = normalize_daily_times(clean_updates["daily_routine_times"])
            if rt is not None and callable(getattr(rt, "update_config", None)):
                return {"ok": True, "config": _dump(rt.update_config(clean_updates))}
            mem = _get_memory(application)
            cfg_obj = (
                mem.load_runtime_config()
                if mem is not None and callable(getattr(mem, "load_runtime_config", None))
                else RuntimeConfig()
            )
            unknown = set(clean_updates) - set(RuntimeConfig.model_fields)
            if unknown:
                raise ValueError(f"Unknown config keys: {sorted(unknown)}")
            updated = RuntimeConfig.model_validate({**cfg_obj.model_dump(), **clean_updates})
            if mem is not None and callable(getattr(mem, "save_runtime_config", None)):
                mem.save_runtime_config(updated)
            if "allow_orundum_gacha" in clean_updates and application.state.guard is not None:
                application.state.guard.set_allow_orundum_gacha(bool(clean_updates["allow_orundum_gacha"]))
            if "guard_enabled" in clean_updates and application.state.guard is not None:
                set_en = getattr(application.state.guard, "set_enabled", None)
                if callable(set_en):
                    set_en(bool(clean_updates["guard_enabled"]))
            return {"ok": True, "config": updated.model_dump(mode="json")}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.post("/api/v2/start")
    @application.post("/api/v3/start")
    def api_runtime_start(req: StartRequest | None = Body(default=None)) -> dict[str, Any]:
        payload = req or StartRequest()
        rt = application.state.runtime
        if rt is None or not callable(getattr(rt, "start", None)):
            return {"ok": False, "requeued": False, "message": "Runtime unavailable", "error": "Runtime unavailable"}
        kwargs: dict[str, Any] = {"continuous": payload.continuous, "objective": payload.objective}
        try:
            sig = inspect.signature(rt.start)
            if payload.preempt is not None and "preempt" in sig.parameters:
                kwargs["preempt"] = payload.preempt
            if payload.reset_objective and "reset_objective" in sig.parameters:
                kwargs["reset_objective"] = True
        except (TypeError, ValueError):
            pass
        raw = rt.start(**kwargs)
        res = dict(raw) if isinstance(raw, dict) else {"ok": bool(raw)}
        ok = bool(res.get("ok", True))
        requeued = bool(res.get("requeued", False))
        message = str(res.get("message") or res.get("error") or ("已排入下一顺位" if requeued else ("已启动" if ok else "启动失败")))
        res.update({"ok": ok, "requeued": requeued, "message": message})
        if not ok and not res.get("error"):
            res["error"] = message
        return res

    @application.post("/api/v3/objective/clear")
    def api_objective_clear(req: ObjectiveClearRequest | None = Body(default=None)) -> dict[str, Any]:
        payload = req or ObjectiveClearRequest()
        rt = application.state.runtime
        fn = getattr(rt, "clear_objective", None) if rt is not None else None
        if callable(fn):
            raw = fn(cancel_current=bool(payload.cancel_current))
            if isinstance(raw, dict):
                return {"ok": True, **raw}
        return {"ok": False, "error": "当前运行时不支持单独清除指令"}

    @application.post("/api/v3/objective/remove")
    def api_objective_remove(req: ObjectiveRemoveRequest | None = Body(default=None)) -> dict[str, Any]:
        payload = req or ObjectiveRemoveRequest()
        rt = application.state.runtime
        fn = getattr(rt, "remove_queued_objective", None) if rt is not None else None
        if callable(fn):
            raw = fn(index=payload.index, objective=payload.objective)
            if isinstance(raw, dict):
                return {"ok": True, **raw}
        return {"ok": False, "error": "当前运行时不支持移出排队指令"}

    @application.post("/api/v3/queue/clear")
    def api_mission_queue_clear() -> dict[str, Any]:
        rt = application.state.runtime
        fn = getattr(rt, "clear_mission_queue", None) if rt is not None else None
        if callable(fn):
            raw = fn()
            if isinstance(raw, dict):
                return {"ok": True, **raw}
        return {"ok": False, "error": "当前运行时不支持清空本地任务队列"}

    @application.get("/api/v3/ledger")
    async def api_ledger() -> dict[str, Any]:
        return await asyncio.to_thread(_get_ledger_payload, application)

    @application.post("/api/v3/ledger/reconcile_stage")
    async def api_ledger_reconcile_stage(req: ReconcileStageRequest) -> dict[str, Any]:
        memory = _get_memory(application)
        ledger = getattr(memory, "ledger", None) if memory is not None else None
        if ledger is None or not callable(getattr(ledger, "reconcile_main_stage", None)):
            return {"ok": False, "error": "当前账本不支持手动校准主线进度"}
        res = await asyncio.to_thread(
            ledger.reconcile_main_stage,
            req.stage_code,
            source="web_console_manual",
            confidence=1.0,
            reason="manual_doctor_reconcile",
        )
        if res.get("ok"):
            rt = application.state.runtime
            emit_fn = getattr(rt, "_emit_runtime_event", None) if rt is not None else None
            if callable(emit_fn):
                retracted = res.get("retracted_stages") or []
                ret_txt = "、".join(retracted) if retracted else "无"
                emit_fn(
                    "system",
                    f"博士手动修正当前主线为 {res['current_main_stage']}（撤回矛盾通关：{ret_txt}）",
                    {"current_main_stage": res["current_main_stage"], "retracted_stages": retracted},
                )
            return res
        return {"ok": False, "error": str(res.get("error") or "修正失败")}

    @application.post("/api/v2/stop")
    @application.post("/api/v3/stop")
    def api_runtime_stop() -> dict[str, Any]:
        rt = application.state.runtime
        if rt is not None and callable(getattr(rt, "stop", None)):
            raw = rt.stop()
            if isinstance(raw, dict):
                return {"ok": True, **raw}
        return {"ok": True, "phase": AutonomyPhase.IDLE.value}

    @application.post("/api/autonomy/stop")
    def api_compat_autonomy_stop() -> dict[str, Any]:
        return {"ok": True, "compat": "v1_stub"}

    @application.post("/api/account/stop")
    def api_compat_account_stop() -> dict[str, Any]:
        return {"ok": True, "compat": "v1_stub"}

    @application.get("/api/v2/lessons", response_model=LessonsResponse)
    @application.get("/api/v3/lessons", response_model=LessonsResponse)
    def api_lessons(limit: int = Query(default=8, ge=0, le=200)) -> LessonsResponse:
        return _get_lessons(application, limit)

    @application.get("/api/frame.jpg")
    async def api_frame_jpg() -> Response:
        dev = application.state.ctrl
        if dev is None:
            raise HTTPException(status_code=503, detail="Device controller unavailable")
        jpg = await asyncio.to_thread(dev.screencap_jpeg, quality=78, max_age=0.25)
        if not jpg:
            raise HTTPException(status_code=503, detail="No frame available from device")
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @application.get("/api/v2/som.jpg")
    @application.get("/api/v3/som.jpg")
    async def api_som_jpg() -> Response:
        jpg: bytes | None = None
        rt = application.state.runtime
        if rt is not None and callable(getattr(rt, "latest_vision_jpeg", None)):
            jpg = await asyncio.to_thread(rt.latest_vision_jpeg)
        if not jpg:
            perc = application.state.perception
            if perc is not None and callable(getattr(perc, "latest_annotated_jpeg", None)):
                jpg = await asyncio.to_thread(perc.latest_annotated_jpeg)
        if not jpg:
            dev = application.state.ctrl
            if dev is not None:
                jpg = await asyncio.to_thread(dev.screencap_jpeg, quality=78, max_age=0.25)
        if not jpg:
            raise HTTPException(status_code=503, detail="No annotated or live frame available")
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    # ========================================================================
    # Additional v3 Control Plane Endpoints
    # ========================================================================

    @application.get("/api/status")
    def api_health_status() -> dict[str, Any]:
        dev = application.state.ctrl
        hub = application.state.video_hub
        status = _get_status(application)
        video_status = (
            hub.status()
            if hub is not None and callable(getattr(hub, "status", None))
            else {
                "active": False,
                "closed": False,
                "subscribers": 0,
                "codec": "",
                "width": SCREEN_WIDTH,
                "height": SCREEN_HEIGHT,
                "fps": 24,
                "frames_sent": 0,
                "restarts": 0,
                "last_error": "H264StreamHub unavailable",
            }
        )
        return {
            "ok": True,
            "connected": bool(getattr(dev, "connected", False)) if dev is not None else status.device_connected,
            "adb_target": str(getattr(dev, "adb_target", "") or os.environ.get("ADB_TARGET", "")),
            "video_stream": video_status,
            "phase": status.phase.value,
            "running": status.running,
            "busy": status.busy,
            "model": status.model,
            "maa_mode": status.maa_mode,
        }

    mjpeg_capture: asyncio.Task[bytes | None] | None = None

    @application.get("/api/stream.mjpg")
    async def api_stream_mjpg(request: Request) -> StreamingResponse:
        dev = application.state.ctrl
        if dev is None:
            raise HTTPException(status_code=503, detail="Device controller unavailable")

        async def _generate() -> AsyncIterator[bytes]:
            nonlocal mjpeg_capture
            fail_streak = 0
            try:
                while not await request.is_disconnected():
                    if mjpeg_capture is None:
                        mjpeg_capture = asyncio.create_task(
                            asyncio.to_thread(dev.screencap_jpeg, quality=72, max_age=0.06)
                        )
                    capture = mjpeg_capture
                    try:
                        jpg = await asyncio.wait_for(asyncio.shield(capture), timeout=2.0)
                    except (TimeoutError, OSError):
                        jpg = None
                    finally:
                        if capture.done() and mjpeg_capture is capture:
                            mjpeg_capture = None
                    if jpg:
                        fail_streak = 0
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            b"Content-Length: "
                            + str(len(jpg)).encode("ascii")
                            + b"\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
                        await asyncio.sleep(0.04)
                    else:
                        fail_streak += 1
                        backoff = min(2.0, 0.25 * (2 ** min(fail_streak - 1, 3)))
                        await asyncio.sleep(backoff)
            except asyncio.CancelledError:
                return

        return StreamingResponse(
            _generate(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @application.websocket("/ws/screen")
    async def ws_screen(websocket: WebSocket) -> None:
        await websocket.accept()
        hub = application.state.video_hub
        if hub is None:
            await websocket.close(code=1013)
            return
        try:
            queue = hub.subscribe()
        except RuntimeError:
            await websocket.close(code=1013)
            return

        async def _send_frames() -> None:
            while True:
                await websocket.send_bytes(await queue.get())

        async def _watch_disconnect() -> None:
            while (await websocket.receive())["type"] != "websocket.disconnect":
                pass

        tasks = (asyncio.create_task(_send_frames()), asyncio.create_task(_watch_disconnect()))
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        finally:
            hub.unsubscribe(queue)
            for task in tasks:
                task.cancel()
            try:
                await asyncio.gather(*tasks, return_exceptions=True)
            except asyncio.CancelledError:
                pass

    @application.get("/api/v2/events")
    @application.get("/api/v3/events")
    def api_events(limit: int = Query(default=80, ge=0, le=500)) -> dict[str, Any]:
        return {"ok": True, "events": _get_events(application, limit)}

    @application.get("/api/v3/events/stream")
    async def api_events_stream(
        request: Request,
        limit: int = Query(default=60, ge=0, le=200),
        once: bool = Query(default=False),
    ) -> StreamingResponse:
        def _sse(event_name: str, payload: Any, event_id: str = "") -> str:
            lines: list[str] = []
            if event_id:
                lines.append(f"id: {event_id}")
            lines.append(f"event: {event_name}")
            lines.append(f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}")
            return "\n".join(lines) + "\n\n"

        async def _event_generator() -> AsyncIterator[str]:
            seen_order: deque[str] = deque(maxlen=500)
            seen_set: set[str] = set()
            rt = application.state.runtime
            sub_fn = getattr(rt, "subscribe_events", None) if rt is not None else None
            unsub_fn = getattr(rt, "unsubscribe_events", None) if rt is not None else None
            live_queue = sub_fn() if callable(sub_fn) else None

            try:
                init_events = await asyncio.to_thread(_get_events, application, limit)
                for ev in init_events:
                    ev_id = str(ev.get("id") or "")
                    if ev_id and ev_id not in seen_set:
                        seen_order.append(ev_id)
                        seen_set.add(ev_id)
                init_status = (await asyncio.to_thread(_get_status, application)).model_dump(mode="json")
                init_brief = (await asyncio.to_thread(_get_bridge_brief, application)).model_dump(mode="json")
                yield _sse("snapshot", {"status": init_status, "brief": init_brief, "events": init_events})
                if once:
                    return

                last_status_blob = json.dumps(init_status, sort_keys=True, ensure_ascii=False)
                last_brief_blob = json.dumps(init_brief, sort_keys=True, ensure_ascii=False)
                last_heartbeat = time.monotonic()
                last_status_push = last_heartbeat

                while not await request.is_disconnected():
                    new_events: list[dict[str, Any]] = []
                    if live_queue is not None:
                        try:
                            first = await asyncio.wait_for(live_queue.get(), timeout=1.5)
                            new_events.append(_serialize_event(first))
                            while not live_queue.empty():
                                new_events.append(_serialize_event(live_queue.get_nowait()))
                        except TimeoutError:
                            pass
                    else:
                        await asyncio.sleep(0.5)
                        new_events = await asyncio.to_thread(_get_events, application, limit)

                    if await request.is_disconnected():
                        break

                    for ev in new_events:
                        ev_id = str(ev.get("id") or "")
                        if ev_id and ev_id in seen_set:
                            continue
                        if ev_id:
                            if len(seen_order) == seen_order.maxlen:
                                seen_set.discard(seen_order.popleft())
                            seen_order.append(ev_id)
                            seen_set.add(ev_id)
                        yield _sse("runtime_event", ev, event_id=ev_id)
                        last_heartbeat = time.monotonic()

                    now = time.monotonic()
                    cur_status = (await asyncio.to_thread(_get_status, application)).model_dump(mode="json")
                    cur_status_blob = json.dumps(cur_status, sort_keys=True, ensure_ascii=False)
                    if cur_status_blob != last_status_blob or (now - last_status_push) >= 3.0:
                        last_status_blob = cur_status_blob
                        last_status_push = now
                        yield _sse("status", cur_status)
                        cur_brief = (await asyncio.to_thread(_get_bridge_brief, application)).model_dump(mode="json")
                        cur_brief_blob = json.dumps(cur_brief, sort_keys=True, ensure_ascii=False)
                        if cur_brief_blob != last_brief_blob:
                            last_brief_blob = cur_brief_blob
                            yield _sse("brief", cur_brief)
                        last_heartbeat = now
                    elif (now - last_heartbeat) >= 15.0:
                        last_heartbeat = now
                        yield ": heartbeat\n\n"
            except asyncio.CancelledError:
                return
            finally:
                if live_queue is not None and callable(unsub_fn):
                    unsub_fn(live_queue)

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.get("/api/v3/diary")
    def api_diary(limit: int = Query(default=20, ge=0, le=200)) -> dict[str, Any]:
        return {"ok": True, "diary": _get_diary(application, limit)}

    @application.post("/api/v2/guard/reset")
    @application.post("/api/v3/guard/reset")
    def api_guard_reset(_req: GuardResetRequest | None = Body(default=None)) -> dict[str, Any]:
        rt = application.state.runtime
        if rt is not None and callable(getattr(rt, "reset_guard", None)):
            return {"ok": True, "guard": _dump(rt.reset_guard())}
        g_obj = application.state.guard
        if g_obj is not None and callable(getattr(g_obj, "reset", None)):
            return {"ok": True, "guard": _dump(g_obj.reset())}
        return {"ok": True, "guard": GuardStatus().model_dump(mode="json")}

    # ========================================================================
    # Lock-Aware Manual Takeover Controls
    # ========================================================================

    @application.post("/api/tap")
    async def api_tap(req: TapRequest) -> Any:
        x, y = _clamp_xy(req.x, req.y)
        acquired, res = await _run_manual_locked(
            application, owner="tap", preempt=req.preempt, action=lambda: application.state.ctrl.tap(x, y)
        )
        if not acquired:
            return res
        return {"ok": bool(res), "x": x, "y": y}

    @application.post("/api/swipe")
    async def api_swipe(req: SwipeRequest) -> Any:
        x1, y1 = _clamp_xy(req.x1, req.y1)
        x2, y2 = _clamp_xy(req.x2, req.y2)
        dur = max(40, min(5000, int(req.duration_ms)))
        acquired, res = await _run_manual_locked(
            application,
            owner="swipe",
            preempt=req.preempt,
            action=lambda: application.state.ctrl.swipe(x1, y1, x2, y2, dur),
        )
        if not acquired:
            return res
        return {"ok": bool(res), "x1": x1, "y1": y1, "x2": x2, "y2": y2, "duration_ms": dur}

    @application.post("/api/key")
    async def api_key(req: KeyRequest) -> Any:
        acquired, res = await _run_manual_locked(
            application, owner="key", preempt=req.preempt, action=lambda: application.state.ctrl.keyevent(req.key)
        )
        if not acquired:
            return res
        return {"ok": bool(res), "key": str(req.key)}

    @application.post("/api/text")
    async def api_text(req: TextRequest) -> Any:
        acquired, res = await _run_manual_locked(
            application, owner="text", preempt=req.preempt, action=lambda: application.state.ctrl.input_text(req.text)
        )
        if not acquired:
            return res
        return {"ok": bool(res)}

    @application.post("/api/launch")
    async def api_launch(req: LaunchRequest | None = Body(default=None)) -> Any:
        preempt = bool(req.preempt) if req is not None else False
        acquired, res = await _run_manual_locked(
            application, owner="launch", preempt=preempt, action=lambda: application.state.ctrl.launch_arknights()
        )
        if not acquired:
            return res
        return {"ok": bool(res), "output": bool(res)}

    @application.post("/api/capture")
    async def api_capture(
        tag: str = Query(default="frame"),
        preempt: bool = Query(default=False),
    ) -> Any:
        acquired, png = await _run_manual_locked(
            application, owner="capture", preempt=preempt, action=lambda: application.state.ctrl.screencap_png(max_age=0.0)
        )
        if not acquired:
            return png
        if not png:
            raise HTTPException(status_code=503, detail="Screencap failed")
        safe_tag = "".join(c for c in tag if c.isalnum() or c in "_-")[:24] or "frame"
        fname = f"{now_local().strftime('%Y%m%d_%H%M%S')}_{safe_tag}.png"
        out = Path(application.state.capture_dir) / fname
        await asyncio.to_thread(atomic_write_bytes, out, png, save_backup=False)
        return {"ok": True, "file": fname, "bytes": len(png)}

    @application.get("/api/v3/dataset/stats")
    def api_dataset_stats() -> dict[str, Any]:
        rec = getattr(application.state, "dataset_recorder", None)
        if rec is None:
            return {"ok": True, "enabled": False}
        return {"ok": True, **rec.stats()}

    @application.get("/api/v3/perception/status")
    def api_perception_status() -> dict[str, Any]:
        perc = getattr(application.state, "perception", None)
        fn = getattr(perc, "openvino_status", None) if perc is not None else None
        ov_status = fn() if callable(fn) else {"ready": False, "cls_ready": False, "det_ready": False}
        rt = getattr(application.state, "runtime", None)
        reflex = getattr(rt, "system1_reflex", None) if rt is not None else None
        reflex_stats = (
            reflex.stats()
            if reflex is not None and callable(getattr(reflex, "stats", None))
            else {"enabled": False}
        )
        return {"ok": True, **ov_status, "reflex": reflex_stats}

    @application.post("/api/v3/dataset/flush")
    async def api_dataset_flush() -> dict[str, Any]:
        rec = getattr(application.state, "dataset_recorder", None)
        if rec is None:
            return {"ok": True, "enabled": False, "flushed": 0}
        flushed = await asyncio.to_thread(rec.flush)
        return {"ok": True, "flushed": int(flushed), **rec.stats()}

    @application.post("/api/v3/smoke/navigate")
    async def api_smoke_navigate(req: SmokeNavigateRequest) -> dict[str, Any]:
        rt = getattr(application.state, "runtime", None)
        toolkit = getattr(rt, "maa_toolkit", None) if rt is not None else None
        if toolkit is None:
            raise HTTPException(status_code=503, detail="maa_toolkit not initialized")
        res = await asyncio.to_thread(
            toolkit.maa_navigate,
            target=req.target,
            episode=req.episode,
            stage=req.stage,
        )
        data = res.data if isinstance(res.data, dict) else {}
        return {
            "ok": bool(res.ok),
            "code": res.code.value,
            "error": str(res.error or ""),
            "hint": str(res.hint or ""),
            "latency_ms": int(res.latency_ms or 0),
            "nav_engine": str(data.get("nav_engine") or ""),
            "nav_steps": list(data.get("nav_steps") or []),
            "task_names": list(data.get("task_names") or []),
            "target": str(data.get("target") or req.target),
            "stage": str(data.get("stage") or req.stage),
            "nav_status": str(data.get("nav_status") or ""),
            "ocr_sample": list(data.get("ocr_lines") or [])[:12],
        }

    return application


app = create_app()

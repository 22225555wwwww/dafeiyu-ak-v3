"""Layer 4 Control Plane, 10-endpoint Zero-Touch AstrBot Compat & Mission Control UI tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import threading
import time
from typing import Any
from unittest.mock import MagicMock, create_autospec

from fastapi.testclient import TestClient
import pytest

from ak_v3.contracts import (
    AccountSnapshot,
    AutonomyPhase,
    BridgeBriefResponse,
    DeviceControllerProtocol,
    DiaryEntry,
    ErrorCode,
    GuardStatus,
    LessonEntry,
    LessonsResponse,
    MemoryStoreProtocol,
    PerceptionEngineProtocol,
    RuntimeConfig,
    RuntimeEvent,
    RuntimeState,
    RuntimeStatusResponse,
    SafetyGuardProtocol,
)
from ak_v3.guard import DeviceLock, SafetyGuard
from ak_v3.web import create_app


_FAKE_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
_FAKE_SOM_JPEG = b"\xff\xd8\xff\xe0\x00\x10SOM!\x00\x01\xff\xd9"
_FAKE_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"


class FakeRuntime:
    """Deterministic runtime double matching AutonomousRuntime's public interface."""

    def __init__(self, guard: SafetyGuardProtocol, memory: MemoryStoreProtocol) -> None:
        self.guard = guard
        self.memory = memory
        self.running = False
        self.busy = False
        self.phase = AutonomyPhase.IDLE
        self.current_objective = ""
        self.pending_objective = ""
        self.last_step = "ui_observe(full)"
        self.last_diary = "刚打通了 0-7，准备继续推主线 0-8。"
        self.last_report = self.last_diary
        self.latest_event_id = "diary-001"
        self.next_wake_at = ""
        self.cycle_count = 3
        self.step_count = 14
        self.provider = "opencode-go/deepseek-v4.1-flash"
        self.model = "deepseek-v4.1-flash"
        self.maa_mode = "native"
        self.config = RuntimeConfig(enabled=False, continuous=True, allow_orundum_gacha=False)
        self.vision_jpeg: bytes | None = _FAKE_SOM_JPEG
        self.start_calls: list[tuple[bool | None, str]] = []
        self.stop_calls = 0
        self.auto_resume_called = 0
        self.closed = False
        self._events: list[RuntimeEvent] = [
            RuntimeEvent(
                id="ev-1",
                timestamp="2026-11-29T05:00:01+00:00",
                kind="thought",
                summary="准备检查主线关卡 0-8 作业",
                detail={},
            ),
            RuntimeEvent(
                id="ev-2",
                timestamp="2026-11-29T05:00:03+00:00",
                kind="tool_result",
                summary="ui_act(click_mark=4) 成功",
                detail={"tool": "ui_act", "ok": True, "latency_ms": 1420, "changed": True},
            ),
        ]
        self._subscribers: list[asyncio.Queue[RuntimeEvent]] = []

    def get_status(self) -> RuntimeStatusResponse:
        return RuntimeStatusResponse(
            ok=True,
            running=self.running,
            busy=self.busy,
            phase=self.phase,
            current_objective=self.current_objective,
            pending_objective=self.pending_objective,
            last_step=self.last_step,
            last_diary=self.last_diary,
            next_wake_at=self.next_wake_at,
            cycle_count=self.cycle_count,
            step_count=self.step_count,
            provider=self.provider,
            model=self.model,
            device_connected=True,
            maa_mode=self.maa_mode,
            config=self.config,
            guard=self.guard.status(),
        )

    def get_bridge_brief(self) -> BridgeBriefResponse:
        g = self.guard.status()
        snap = self.memory.get_snapshot()
        box = self.memory.get_box()
        lessons = [e.model_dump(mode="json") for e in self.memory.get_lessons(limit=5)]
        return BridgeBriefResponse(
            ok=True,
            autonomy_running=self.running,
            autonomy_phase=self.phase.value,
            busy=self.busy,
            current_job=self.current_objective or self.last_step,
            next_wake_at=self.next_wake_at,
            last_diary=self.last_diary,
            last_report=self.last_report,
            latest_event_id=self.latest_event_id,
            guard_halted=g.halted,
            guard_reason=g.halt_reason,
            box_count=len(box),
            box_top=[f"{o['name']}(★{o['rarity']} 精{o['elite']} Lv{o['level']})" for o in box[:12]],
            recent_lessons=lessons,
            local_copilots_count=self.memory.count_copilots(),
            snapshot=snap,
        )

    def update_config(self, updates: dict[str, Any]) -> RuntimeConfig:
        unknown = set(updates) - set(RuntimeConfig.model_fields)
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        self.config = self.config.model_copy(update=updates)
        if "allow_orundum_gacha" in updates:
            self.guard.set_allow_orundum_gacha(bool(updates["allow_orundum_gacha"]))
        return self.config

    def start(self, continuous: bool | None = None, objective: str = "") -> dict[str, Any]:
        self.start_calls.append((continuous, objective))
        if self.guard.is_halted():
            return {"ok": False, "error": f"安全闸门已停机：{self.guard.status().halt_reason}"}
        if self.running and objective:
            self.pending_objective = objective
            return {"ok": True, "requeued": True, "message": f"已插队新指令：{objective}"}
        self.running = True
        self.busy = True
        self.phase = AutonomyPhase.RUNNING
        self.current_objective = objective
        if continuous is not None:
            self.config = self.config.model_copy(update={"continuous": continuous, "enabled": True})
        return {"ok": True, "requeued": False, "message": "已启动自主运营"}

    def stop(self) -> dict[str, Any]:
        self.stop_calls += 1
        self.running = False
        self.busy = False
        self.phase = AutonomyPhase.IDLE
        self.pending_objective = ""
        return {"ok": True, "phase": self.phase.value}

    def reset_guard(self) -> GuardStatus:
        status = self.guard.reset()
        if self.phase == AutonomyPhase.PAUSED_GUARD:
            self.phase = AutonomyPhase.IDLE
        return status

    def latest_vision_jpeg(self) -> bytes | None:
        return self.vision_jpeg

    def get_recent_events(self, limit: int = 80) -> list[RuntimeEvent]:
        return self._events[-limit:] if limit > 0 else []

    def subscribe_events(self) -> asyncio.Queue[RuntimeEvent]:
        q: asyncio.Queue[RuntimeEvent] = asyncio.Queue(maxsize=32)
        self._subscribers.append(q)
        return q

    def unsubscribe_events(self, q: asyncio.Queue[RuntimeEvent]) -> None:
        if q in self._subscribers:
            self._subscribers.remove(q)

    def auto_resume_if_enabled(self) -> bool:
        self.auto_resume_called += 1
        return False

    def close(self) -> None:
        self.closed = True


class FakeVideoHub:
    """Minimal H264StreamHub test double speaking the exact 0x02/0x01/0x00 binary protocol."""

    def __init__(self) -> None:
        self.packets = [
            b"\x02" + json.dumps({"type": "meta", "codec": "avc1.42c029", "width": 1280, "height": 720, "fps": 24}).encode(),
            b"\x01\x00\x00\x00\x01\x67\x42\xc0\x29\x00\x00\x00\x01\x68\xce\x00\x00\x00\x01\x65\x88",
            b"\x00\x00\x00\x00\x01\x41\x9a",
        ]
        self.subscribed = 0
        self.unsubscribed = 0
        self.closed = False

    def status(self) -> dict[str, Any]:
        return {
            "active": True,
            "closed": self.closed,
            "subscribers": self.subscribed - self.unsubscribed,
            "codec": "avc1.42c029",
            "width": 1280,
            "height": 720,
            "fps": 24,
            "frames_sent": 42,
            "restarts": 0,
            "last_error": "",
        }

    def subscribe(self) -> asyncio.Queue[bytes]:
        self.subscribed += 1
        q: asyncio.Queue[bytes] = asyncio.Queue()
        for pkt in self.packets:
            q.put_nowait(pkt)
        return q

    def unsubscribe(self, _queue: asyncio.Queue[bytes]) -> None:
        self.unsubscribed += 1

    def close(self) -> None:
        self.closed = True


def _build_strict_mocks(tmp_path: Path):
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.adb_path = "adb"
    ctrl.adb_target = "redroid:5555"
    ctrl.connected = True
    ctrl.external_maa_busy = False
    ctrl.ensure_connected.return_value = True
    ctrl.screencap_jpeg.return_value = _FAKE_JPEG
    ctrl.screencap_png.return_value = _FAKE_PNG
    ctrl.tap.return_value = True
    ctrl.swipe.return_value = True
    ctrl.keyevent.return_value = True
    ctrl.input_text.return_value = True
    ctrl.launch_arknights.return_value = True

    perception = create_autospec(PerceptionEngineProtocol, instance=True)
    perception.latest_annotated_jpeg.return_value = _FAKE_SOM_JPEG

    memory = create_autospec(MemoryStoreProtocol, instance=True)
    memory.get_snapshot.return_value = AccountSnapshot(
        current_main_stage="0-7",
        doctor_level=28,
        lmd=185400,
        orundum=7200,
        originite=15,
        sanity_cur=94,
        sanity_max=112,
        updated_at="2026-11-29T05:00:00+00:00",
    )
    memory.get_box.return_value = [
        {"name": "阿米娅", "rarity": 5, "elite": 1, "level": 40},
        {"name": "能天使", "rarity": 6, "elite": 1, "level": 50},
    ]
    memory.get_lessons.side_effect = lambda limit=12: [
        LessonEntry(timestamp="2026-11-29T04:10:00Z", stage="TR-6", topic="方向拖拽", lesson="高台部署朝向拖拽距离需超过180px"),
        LessonEntry(timestamp="2026-11-29T04:20:00Z", stage="0-7", topic="教学弹窗", lesson="先处理教学遮罩再暂停布阵"),
        LessonEntry(timestamp="2026-11-29T04:30:00Z", stage="0-8", topic="费用规划", lesson="开局先放先锋再补狙击"),
    ][:limit]
    memory.get_recent_diary.side_effect = lambda limit=10: [
        DiaryEntry(
            timestamp="2026-11-29T04:55:00Z",
            event_id="diary-001",
            objective="推进主线 0-7",
            summary="刚三星通关了 0-7，顺手把本地通关作业也保存下来了。",
            phase="running",
        )
    ][:limit]
    memory.count_copilots.return_value = 4
    memory.load_runtime_state.return_value = RuntimeState(
        active_objective="推进主线",
        last_diary="刚打通了 0-7",
        last_report="刚打通了 0-7",
        latest_event_id="diary-001",
    )
    memory.load_runtime_config.return_value = RuntimeConfig()

    guard = SafetyGuard(tmp_path / "guard.json")
    device_lock = DeviceLock(tmp_path / "device.lock")
    runtime = FakeRuntime(guard=guard, memory=memory)
    video_hub = FakeVideoHub()
    return ctrl, perception, memory, guard, device_lock, runtime, video_hub


@pytest.fixture
def test_stack(tmp_path: Path):
    ctrl, perception, memory, guard, device_lock, runtime, video_hub = _build_strict_mocks(tmp_path)
    app = create_app(
        runtime=runtime,
        ctrl=ctrl,
        perception=perception,
        guard=guard,
        memory=memory,
        video_hub=video_hub,
        device_lock=device_lock,
        auto_start_lifespan=False,
    )
    app.state.capture_dir = tmp_path / "captures"
    with TestClient(app) as client:
        yield {
            "app": app,
            "client": client,
            "ctrl": ctrl,
            "perception": perception,
            "memory": memory,
            "guard": guard,
            "device_lock": device_lock,
            "runtime": runtime,
            "video_hub": video_hub,
            "tmp_path": tmp_path,
        }


# ============================================================================
# 10 Zero-Touch AstrBot Compatibility Endpoints
# ============================================================================


def test_astrbot_1_bridge_brief_exact_schema(test_stack) -> None:
    resp = test_stack["client"].get("/api/bridge/brief")
    assert resp.status_code == 200
    body = resp.json()

    # Validate strict Pydantic contract AND every field consumed by astrbot_plugin_main.py
    parsed = BridgeBriefResponse.model_validate(body)
    assert parsed.ok is True
    assert body["ok"] is True
    assert body["autonomy_phase"] == "idle"
    assert body["autonomy_running"] is False
    assert body["busy"] is False
    assert body["latest_event_id"] == "diary-001"
    assert "0-7" in body["last_diary"]
    assert body["last_report"] == body["last_diary"]
    assert body["guard_halted"] is False
    assert body["guard_reason"] == ""
    assert body["box_count"] == 2
    assert len(body["box_top"]) == 2 and "阿米娅" in body["box_top"][0]
    assert body["local_copilots_count"] == 4
    assert isinstance(body["recent_lessons"], list) and body["recent_lessons"][0]["lesson"]

    snap = body["snapshot"]
    assert snap["current_main_stage"] == "0-7"
    assert snap["doctor_level"] == 28
    assert snap["sanity_cur"] == 94
    assert snap["sanity_max"] == 112
    assert snap["lmd"] == 185400
    assert snap["orundum"] == 7200
    assert snap["originite"] == 15


def test_astrbot_2_v2_and_v3_status_schema(test_stack) -> None:
    for path in ("/api/v2/status", "/api/v3/status"):
        resp = test_stack["client"].get(path)
        assert resp.status_code == 200
        body = resp.json()
        parsed = RuntimeStatusResponse.model_validate(body)
        assert parsed.ok is True
        assert parsed.model == "deepseek-v4.1-flash"
        assert parsed.provider == "opencode-go/deepseek-v4.1-flash"
        assert parsed.maa_mode == "native"
        assert parsed.device_connected is True
        assert body["guard"]["halted"] is False
        assert body["config"]["default_sleep_minutes"] == 0


def test_astrbot_3_v2_and_v3_config_partial_updates(test_stack) -> None:
    client = test_stack["client"]
    resp = client.post("/api/v2/config", json={"allow_orundum_gacha": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["config"]["allow_orundum_gacha"] is True
    assert test_stack["guard"].status().allow_orundum_gacha is True

    resp2 = client.post("/api/v3/config", json={"continuous": False})
    assert resp2.status_code == 200
    assert resp2.json()["config"]["continuous"] is False

    bad = client.post("/api/v2/config", json={"unknown_flag": 123})
    assert bad.status_code == 422


def test_astrbot_4_start_preemption_and_guard_block(test_stack) -> None:
    client = test_stack["client"]
    runtime = test_stack["runtime"]

    # First start launches loop (requeued=False)
    r1 = client.post("/api/v2/start", json={"continuous": True, "objective": "推进 0-8"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["ok"] is True
    assert d1["requeued"] is False
    assert d1["message"]

    # Second start while running with new objective preempts (requeued=True)
    r2 = client.post("/api/v3/start", json={"continuous": True, "objective": "去清日常"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["ok"] is True
    assert d2["requeued"] is True
    assert runtime.pending_objective == "去清日常"

    # Empty body works cleanly
    r3 = client.post("/api/v2/start")
    assert r3.status_code == 200 and r3.json()["ok"] is True

    # Guard halted returns ok=False with both message & error for AstrBot
    test_stack["guard"].halt("检测到充值弹窗")
    r4 = client.post("/api/v2/start", json={"continuous": True, "objective": "推图"})
    assert r4.status_code == 200
    d4 = r4.json()
    assert d4["ok"] is False
    assert "充值" in d4["error"]
    assert "充值" in d4["message"]


def test_astrbot_5_6_7_stop_and_v1_compat_stubs(test_stack) -> None:
    client = test_stack["client"]
    runtime = test_stack["runtime"]

    r_v2 = client.post("/api/v2/stop", json={})
    assert r_v2.status_code == 200 and r_v2.json()["ok"] is True
    r_v3 = client.post("/api/v3/stop")
    assert r_v3.status_code == 200 and r_v3.json()["ok"] is True
    assert runtime.stop_calls == 2

    # V1 compat stubs prevent AstrBot 404 errors on /ak stop
    r_auto = client.post("/api/autonomy/stop", json={})
    assert r_auto.status_code == 200
    assert r_auto.json() == {"ok": True, "compat": "v1_stub"}

    r_acc = client.post("/api/account/stop", json={})
    assert r_acc.status_code == 200
    assert r_acc.json() == {"ok": True, "compat": "v1_stub"}


def test_astrbot_8_lessons_fixes_v2_bug_returns_dict_not_raw_list(test_stack) -> None:
    client = test_stack["client"]
    for path in ("/api/v2/lessons?limit=8", "/api/v3/lessons?limit=2"):
        resp = client.get(path)
        assert resp.status_code == 200
        body = resp.json()
        assert isinstance(body, dict), "MUST return dict {'ok': True, 'lessons': [...]}, NEVER raw list"
        parsed = LessonsResponse.model_validate(body)
        assert parsed.ok is True
        assert isinstance(body["lessons"], list)
        assert all({"timestamp", "stage", "topic", "lesson"} <= set(row.keys()) for row in body["lessons"])

    assert len(client.get("/api/v2/lessons?limit=8").json()["lessons"]) == 3
    assert len(client.get("/api/v3/lessons?limit=2").json()["lessons"]) == 2


def test_astrbot_9_frame_jpg_and_503_when_disconnected(test_stack) -> None:
    client = test_stack["client"]
    ctrl = test_stack["ctrl"]

    resp = client.get("/api/frame.jpg")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/jpeg")
    assert resp.headers.get("cache-control") == "no-store"
    assert resp.content == _FAKE_JPEG

    ctrl.screencap_jpeg.return_value = None
    resp_503 = client.get("/api/frame.jpg")
    assert resp_503.status_code == 503


def test_astrbot_10_som_jpg_priority_and_live_fallback(test_stack) -> None:
    client = test_stack["client"]
    runtime = test_stack["runtime"]
    perception = test_stack["perception"]
    ctrl = test_stack["ctrl"]

    # 1. Uses runtime.latest_vision_jpeg() first
    r1 = client.get("/api/v2/som.jpg")
    assert r1.status_code == 200
    assert r1.headers["content-type"].startswith("image/jpeg")
    assert r1.headers.get("cache-control") == "no-store"
    assert r1.content == _FAKE_SOM_JPEG

    # 2. Falls back to perception.latest_annotated_jpeg()
    runtime.vision_jpeg = None
    perception.latest_annotated_jpeg.return_value = b"\xff\xd8PERC\xff\xd9"
    r2 = client.get("/api/v3/som.jpg")
    assert r2.status_code == 200
    assert r2.content == b"\xff\xd8PERC\xff\xd9"

    # 3. Falls back to live frame JPEG if no annotated frame exists yet
    perception.latest_annotated_jpeg.return_value = None
    r3 = client.get("/api/v2/som.jpg")
    assert r3.status_code == 200
    assert r3.content == _FAKE_JPEG

    # 4. Returns 503 only if device disconnected / no frame at all
    ctrl.screencap_jpeg.return_value = None
    r4 = client.get("/api/v2/som.jpg")
    assert r4.status_code == 503


# ============================================================================
# Lock-Aware Manual Takeover Controls (HTTP 423 DEVICE_BUSY + Preempt)
# ============================================================================


def test_manual_tap_and_swipe_return_423_when_device_lock_held(test_stack, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    web_app_mod = importlib.import_module("ak_v3.web.app")
    monkeypatch.setattr(web_app_mod, "_MANUAL_LOCK_TIMEOUT_S", 0.08)

    client = test_stack["client"]
    ctrl = test_stack["ctrl"]
    lock: DeviceLock = test_stack["device_lock"]

    acquired_evt = threading.Event()
    release_evt = threading.Event()

    def _hold_lock() -> None:
        with lock.acquire(timeout_s=2.0, owner="maa:copilot"):
            acquired_evt.set()
            release_evt.wait(timeout=5.0)

    holder = threading.Thread(target=_hold_lock, daemon=True)
    holder.start()
    assert acquired_evt.wait(timeout=2.0)

    try:
        r_tap = client.post("/api/tap", json={"x": 640, "y": 360})
        assert r_tap.status_code == 423
        assert r_tap.json() == {
            "ok": False,
            "code": ErrorCode.DEVICE_BUSY.value,
            "error": "设备正被大肥鱼/MAA 占用，请先停止托管或勾选抢占接管",
        }

        r_swipe = client.post("/api/swipe", json={"x1": 100, "y1": 200, "x2": 500, "y2": 200, "duration_ms": 300})
        assert r_swipe.status_code == 423
        assert r_swipe.json()["code"] == "DEVICE_BUSY"
        ctrl.tap.assert_not_called()
        ctrl.swipe.assert_not_called()
    finally:
        release_evt.set()
        holder.join(timeout=2.0)

    # Succeeds once lock is released
    r_ok_tap = client.post("/api/tap", json={"x": 1400, "y": -5})
    assert r_ok_tap.status_code == 200
    assert r_ok_tap.json() == {"ok": True, "x": 1279, "y": 0}
    ctrl.tap.assert_called_once_with(1279, 0)

    r_ok_swipe = client.post("/api/swipe", json={"x1": 100, "y1": 200, "x2": 500, "y2": 220, "duration_ms": 300})
    assert r_ok_swipe.status_code == 200
    assert r_ok_swipe.json()["ok"] is True
    ctrl.swipe.assert_called_once_with(100, 200, 500, 220, 300)


def test_manual_controls_preempt_and_atomic_capture(test_stack) -> None:
    client = test_stack["client"]
    ctrl = test_stack["ctrl"]
    runtime = test_stack["runtime"]

    # Start runtime then send preempt=True tap -> stops runtime first!
    runtime.start(continuous=True, objective="推图")
    assert runtime.running is True

    r_tap = client.post("/api/tap", json={"x": 300, "y": 400, "preempt": True})
    assert r_tap.status_code == 200 and r_tap.json()["ok"] is True
    assert runtime.running is False
    assert runtime.stop_calls == 1

    assert client.post("/api/key", json={"key": "4"}).json() == {"ok": True, "key": "4"}
    assert client.post("/api/text", json={"text": "hello"}).json() == {"ok": True}
    assert client.post("/api/launch").json() == {"ok": True, "output": True}
    ctrl.keyevent.assert_called_once_with("4")
    ctrl.input_text.assert_called_once_with("hello")
    ctrl.launch_arknights.assert_called_once()

    cap = client.post("/api/capture?tag=../../evil_tag")
    assert cap.status_code == 200
    cap_body = cap.json()
    assert cap_body["ok"] is True
    assert "/" not in cap_body["file"] and ".." not in cap_body["file"]
    saved = test_stack["tmp_path"] / "captures" / cap_body["file"]
    assert saved.is_file() and saved.read_bytes() == _FAKE_PNG


# ============================================================================
# Additional v3 Control Plane, SSE, WebSocket H.264 & Static UI
# ============================================================================


def test_static_ui_assets_offline_and_served(test_stack) -> None:
    client = test_stack["client"]

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "text/html" in r_html.headers["content-type"]
    html = r_html.text
    assert "/static/style.css" in html
    assert "/static/app.js" in html
    assert "https://" not in html and "http://" not in html, "UI MUST be 100% offline with zero CDN dependencies"

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    js = r_js.text
    assert "VideoDecoder" in js
    assert "/ws/screen" in js
    assert "/api/stream.mjpg" in js
    assert "/api/v3/events/stream" in js

    r_css = client.get("/static/style.css")
    assert r_css.status_code == 200
    assert "--bg-obsidian" in r_css.text


def test_v3_events_diary_guard_reset_and_health_status(test_stack) -> None:
    client = test_stack["client"]

    st = client.get("/api/status")
    assert st.status_code == 200
    st_body = st.json()
    assert st_body["ok"] is True
    assert st_body["connected"] is True
    assert st_body["adb_target"] == "redroid:5555"
    assert st_body["video_stream"]["codec"] == "avc1.42c029"

    ev = client.get("/api/v3/events?limit=80")
    assert ev.status_code == 200
    ev_body = ev.json()
    assert ev_body["ok"] is True and len(ev_body["events"]) == 2
    assert client.get("/api/v2/events?limit=1").json()["events"][0]["id"] == "ev-2"

    diary = client.get("/api/v3/diary?limit=20")
    assert diary.status_code == 200
    assert diary.json()["ok"] is True
    assert len(diary.json()["diary"]) == 1
    assert "0-7" in diary.json()["diary"][0]["summary"]

    test_stack["guard"].halt("检测到源石兑换弹窗")
    assert test_stack["guard"].is_halted() is True
    reset = client.post("/api/v3/guard/reset", json={})
    assert reset.status_code == 200
    assert reset.json()["ok"] is True
    assert reset.json()["guard"]["halted"] is False
    assert test_stack["guard"].is_halted() is False


def test_sse_events_stream_snapshot(test_stack) -> None:
    client = test_stack["client"]
    with client.stream("GET", "/api/v3/events/stream?once=true&limit=10") as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        raw = "".join(resp.iter_text())

    assert "event: snapshot\n" in raw
    data_line = next(line for line in raw.splitlines() if line.startswith("data: "))
    payload = json.loads(data_line.removeprefix("data: "))
    assert payload["status"]["ok"] is True
    assert payload["brief"]["snapshot"]["current_main_stage"] == "0-7"
    assert len(payload["events"]) == 2
    assert payload["events"][1]["detail"]["latency_ms"] == 1420


def test_ws_screen_h264_binary_protocol_and_clean_unsubscribe(test_stack) -> None:
    client = test_stack["client"]
    hub: FakeVideoHub = test_stack["video_hub"]

    with client.websocket_connect("/ws/screen") as ws:
        p0 = ws.receive_bytes()
        p1 = ws.receive_bytes()
        p2 = ws.receive_bytes()

    assert p0[0] == 0x02
    meta = json.loads(p0[1:].decode("utf-8"))
    assert meta["type"] == "meta" and meta["codec"] == "avc1.42c029"
    assert p1[0] == 0x01
    assert p2[0] == 0x00
    assert hub.subscribed == 1
    assert hub.unsubscribed == 1


def test_lifespan_auto_resume_and_clean_shutdown(tmp_path: Path) -> None:
    ctrl, perception, memory, guard, device_lock, runtime, video_hub = _build_strict_mocks(tmp_path)
    perception.close = MagicMock()
    app = create_app(
        runtime=runtime,
        ctrl=ctrl,
        perception=perception,
        guard=guard,
        memory=memory,
        video_hub=video_hub,
        device_lock=device_lock,
        auto_start_lifespan=True,
    )
    with TestClient(app) as client:
        assert client.get("/api/status").status_code == 200
        assert runtime.auto_resume_called == 1

    assert runtime.closed is True
    assert video_hub.closed is True
    perception.close.assert_called_once()


def test_web_app_has_no_top_level_layer2_or_layer3_imports() -> None:
    source = Path(__file__).resolve().parents[1] / "ak_v3" / "web" / "app.py"
    lines = source.read_text(encoding="utf-8").splitlines()
    top_level_imports = [
        line.strip()
        for line in lines
        if line.startswith(("import ", "from "))
    ]
    for imp in top_level_imports:
        assert "engines" not in imp, f"Forbidden top-level Layer 2 import: {imp}"
        assert "brain" not in imp, f"Forbidden top-level Layer 3 import: {imp}"


def test_uvicorn_entrypoint_and_mjpeg_stream(test_stack) -> None:
    from fastapi import FastAPI
    from uvicorn.importer import import_from_string

    imported = import_from_string("ak_v3.web.app:app")
    assert isinstance(imported, FastAPI)

    client = test_stack["client"]
    with client.stream("GET", "/api/stream.mjpg") as resp:
        assert resp.status_code == 200
        assert "multipart/x-mixed-replace" in resp.headers["content-type"]
        first_chunk = next(resp.iter_bytes())
        assert b"--frame\r\n" in first_chunk
        assert b"Content-Type: image/jpeg" in first_chunk
        assert _FAKE_JPEG in first_chunk


def test_live_sse_push_via_subscribe_events(test_stack) -> None:
    client = test_stack["client"]
    runtime: FakeRuntime = test_stack["runtime"]

    def _emit_later() -> None:
        deadline = time.monotonic() + 2.0
        while not runtime._subscribers and time.monotonic() < deadline:
            time.sleep(0.02)
        if runtime._subscribers:
            ev = RuntimeEvent(
                id="ev-live-99",
                timestamp="2026-11-29T05:01:00+00:00",
                kind="tool_call",
                summary="battle_deploy(slot='A', tile=[5,3], direction='right')",
                detail={"tool": "battle_deploy", "latency_ms": 620, "changed": True},
            )
            runtime._subscribers[0].put_nowait(ev)

    emitter = threading.Thread(target=_emit_later, daemon=True)
    emitter.start()
    collected: list[str] = []
    with client.stream("GET", "/api/v3/events/stream?limit=5") as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            collected.append(line)
            if "ev-live-99" in line and line.startswith("data: "):
                break
    emitter.join(timeout=2.0)

    joined = "\n".join(collected)
    assert "event: snapshot" in joined
    assert "event: runtime_event" in joined
    assert "ev-live-99" in joined
    assert runtime._subscribers == []


def test_real_autonomous_runtime_integration_with_web_app(tmp_path: Path) -> None:
    """Verify web/app.py works seamlessly with the real Layer 3 AutonomousRuntime & CoalaMemory."""
    from ak_v3.brain.memory import CoalaMemory
    from ak_v3.brain.runtime import AutonomousRuntime
    from ak_v3.contracts import MaaRunnerProtocol

    ctrl, perception, _, guard, device_lock, _, video_hub = _build_strict_mocks(tmp_path)
    memory = CoalaMemory(tmp_path / "real_mem")
    memory.update_snapshot(current_main_stage="1-7", doctor_level=35, sanity_cur=100, sanity_max=120, lmd=50000, orundum=6000)
    memory.save_lesson("高台干员需先开盾再输出", stage="1-7", topic="战术")
    memory.append_diary("刚通关 1-7", objective="推主线", event_id="ev-107", phase="running")

    maa_runner = create_autospec(MaaRunnerProtocol, instance=True)
    maa_runner.mode = "native"
    llm_client = MagicMock()
    llm_client.provider_id = "opencode-go/deepseek-v4.1-flash"
    llm_client.model = "deepseek-v4.1-flash"
    llm_client.secrets_for_redaction.return_value = ()

    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    real_runtime = AutonomousRuntime(
        ctrl=ctrl,
        perception=perception,
        ui_toolkit=MagicMock(),
        battle_engine=MagicMock(latest_annotated_jpeg=MagicMock(return_value=_FAKE_SOM_JPEG)),
        maa_toolkit=MagicMock(),
        maa_runner=maa_runner,
        gamedata=MagicMock(),
        memory=memory,
        guard=guard,
        llm_client=llm_client,
        skills_dir=skills_dir,
    )

    app = create_app(
        runtime=real_runtime,
        ctrl=ctrl,
        perception=perception,
        guard=guard,
        memory=memory,
        video_hub=video_hub,
        device_lock=device_lock,
        auto_start_lifespan=False,
    )
    with TestClient(app) as client:
        brief = client.get("/api/bridge/brief").json()
        assert brief["ok"] is True
        assert brief["snapshot"]["current_main_stage"] == "1-7"
        assert brief["snapshot"]["doctor_level"] == 35

        st = client.get("/api/v2/status").json()
        assert st["ok"] is True and st["model"] == "deepseek-v4.1-flash" and st["maa_mode"] == "native"

        lessons = client.get("/api/v2/lessons?limit=8").json()
        assert lessons["ok"] is True and len(lessons["lessons"]) == 1
        assert lessons["lessons"][0]["stage"] == "1-7"

        cfg = client.post("/api/v2/config", json={"allow_orundum_gacha": True}).json()
        assert cfg["ok"] is True and cfg["config"]["allow_orundum_gacha"] is True
        assert guard.status().allow_orundum_gacha is True

        diary = client.get("/api/v3/diary?limit=5").json()
        assert diary["ok"] is True and len(diary["diary"]) == 1

        som = client.get("/api/v2/som.jpg")
        assert som.status_code == 200 and som.content == _FAKE_SOM_JPEG

        daily_cfg = client.post(
            "/api/v3/config",
            json={"daily_routine_enabled": True, "daily_routine_times": "4:15, 19:30"},
        )
        assert daily_cfg.status_code == 200
        assert daily_cfg.json()["config"]["daily_routine_times"] == ["04:15", "19:30"]
        bad_daily = client.post("/api/v3/config", json={"daily_routine_times": ["25:99"]})
        assert bad_daily.status_code == 422
        assert "next_daily_at" in client.get("/api/v3/status").json()
    real_runtime.close()


def test_mjpeg_viewers_share_inflight_capture() -> None:
    started = threading.Event()
    release = threading.Event()
    ctrl = MagicMock(spec=DeviceControllerProtocol)

    def capture(**kwargs):
        started.set()
        assert release.wait(1.5)
        return _FAKE_JPEG

    ctrl.screencap_jpeg.side_effect = capture
    app = create_app(ctrl=ctrl, auto_start_lifespan=False)
    endpoint = next(route.endpoint for route in app.routes if route.path == "/api/stream.mjpg")

    class ConnectedRequest:
        async def is_disconnected(self) -> bool:
            return False

    async def exercise() -> None:
        first, second = (await endpoint(ConnectedRequest())).body_iterator, (await endpoint(ConnectedRequest())).body_iterator
        readers = [asyncio.create_task(anext(iterator)) for iterator in (first, second)]
        try:
            assert await asyncio.to_thread(started.wait, 1.0)
            release.set()
            frames = await asyncio.wait_for(asyncio.gather(*readers), timeout=1.0)
            assert frames[0] == frames[1]
            assert _FAKE_JPEG in frames[0]
            ctrl.screencap_jpeg.assert_called_once()
        finally:
            release.set()
            await first.aclose()
            await second.aclose()

    asyncio.run(exercise())

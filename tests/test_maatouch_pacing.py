"""Unit tests for adaptive MaaTouch touch-pacing proxy and Rescue Mode auto-exit."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from ak_v3.brain.react_agent import DafeiyuReActAgent, _is_rescue_safe_data
from ak_v3.contracts import (
    AccountSnapshot,
    AutonomyPhase,
    ErrorCode,
    PageSignature,
    RuntimeConfig,
    ToolResult,
)
from ak_v3.engines.maacore_backend import PersistentMaaCoreBackend
from ak_v3.engines.maatouch_pacing_adb import (
    MaaTouchPacer,
    TouchPacingConfig,
    detect_touch_pacing_needed,
)


class _TimedPipeWriter:
    """Capture output chunks with monotonic write timestamps."""

    def __init__(self) -> None:
        self.events: list[tuple[float, str]] = []
        self.closed = False

    def write(self, data: bytes) -> int:
        ts = time.monotonic()
        text = data.decode("ascii", errors="replace")
        for line in text.splitlines():
            if line:
                self.events.append((ts, line))
        return len(data)

    def flush(self) -> None:
        return None


def _run_pacer_with_script(
    script: list[tuple[float, bytes]],
    cfg: TouchPacingConfig,
) -> tuple[MaaTouchPacer, list[tuple[float, str]]]:
    r_fd, w_fd = os.pipe()
    in_stream = os.fdopen(r_fd, "rb", buffering=0)
    out = _TimedPipeWriter()
    pacer = MaaTouchPacer(in_stream, out, config=cfg)

    def feeder() -> None:
        with os.fdopen(w_fd, "wb", buffering=0) as wf:
            for delay_s, chunk in script:
                if delay_s > 0:
                    time.sleep(delay_s)
                wf.write(chunk)
                wf.flush()

    t = threading.Thread(target=feeder, daemon=True)
    t.start()
    pacer.run()
    t.join(timeout=2.0)
    in_stream.close()
    return pacer, out.events


def _fast_cfg() -> TouchPacingConfig:
    return TouchPacingConfig(
        drag_down_hold_ms=20,
        drag_move_ms=100,
        drag_step_ms=25,
        drag_up_hold_ms=30,
        drag_max_orig_ms=500,
        drag_dock_min_y=570,
        dir_swipe_target_ms=90,
        down_hold_ms=15,
        move_ms=60,
        up_hold_ms=15,
        dir_swipe_step_ms=15,
        dir_swipe_pre_settle_ms=75,
        dir_swipe_post_settle_ms=25,
        dir_swipe_max_orig_ms=45,
        dir_swipe_pair_window_ms=300,
        swipe_min_dist_px=60,
        tile_drag_hold_ms=10,
        min_click_hold_ms=18,
        buffer_deadline_ms=250,
        log_path="",
    )


def test_single_click_passes_through_with_min_hold() -> None:
    cfg = _fast_cfg()
    script = [
        (0.0, b"d 0 640 360 255\nc\n"),
        (0.001, b"u 0\nc\n"),
    ]
    pacer, events = _run_pacer_with_script(script, cfg)
    assert pacer.stretched_count == 0
    assert pacer.stretched_drag_count == 0
    lines = [line for _, line in events]
    assert lines == ["d 0 640 360 255", "c", "u 0", "c"]
    t_d = next(ts for ts, ln in events if ln.startswith("d "))
    t_u = next(ts for ts, ln in events if ln.startswith("u "))
    assert (t_u - t_d) * 1000.0 >= cfg.min_click_hold_ms - 3.0


def test_dock_click_and_horizontal_scroll_not_stretched() -> None:
    cfg = _fast_cfg()
    script = [
        # Dock tap without moves -> never stretched
        (0.0, b"d 0 393 658 50\nc\nw 5\nu 0\nc\n"),
        # Horizontal dock scroll (last_y >= drag_dock_min_y) -> never stretched as tile drag
        (0.02, b"d 0 900 658 50\nc\nw 20\nm 0 300 658 50\nc\nu 0\nc\n"),
    ]
    pacer, events = _run_pacer_with_script(script, cfg)
    assert pacer.stretched_drag_count == 0
    assert pacer.stretched_count == 0
    lines = [line for _, line in events]
    assert "d 0 393 658 50" in lines and "d 0 900 658 50" in lines


def test_tile_drag_then_short_dir_swipe_stretches_and_protects_pause_cancel() -> None:
    cfg = _fast_cfg()
    script = [
        # 1. Dock-to-map tile drag (takes ~35ms, >=60px, ends above dock)
        (0.0, b"d 0 986 658 50\nc\n"),
        (0.015, b"m 0 800 600 50\nc\n"),
        (0.020, b"m 0 624 542 50\nc\n"),
        (0.002, b"u 0\nc\n"),
        # 2. Short dir swipe 25ms after tile drag (15ms duration, 400px)
        (0.025, b"d 0 624 542 50\nc\n"),
        (0.012, b"m 0 624 142 50\nc\n"),
        (0.003, b"u 0\nc\n"),
        # 3. Queued BattlePauseCancel click immediately after dir swipe
        (0.010, b"d 0 1215 47 50\nc\n"),
        (0.001, b"u 0\nc\n"),
    ]
    pacer, events = _run_pacer_with_script(script, cfg)
    assert pacer.stretched_drag_count == 1
    assert pacer.stretched_count == 1

    lines = [ln for _, ln in events]
    d_indices = [i for i, ln in enumerate(lines) if ln.startswith("d ")]
    u_indices = [i for i, ln in enumerate(lines) if ln.startswith("u ")]
    assert len(d_indices) == 3
    assert len(u_indices) == 3

    # Stretched DRAG contains interpolated steps + w hold inside MaaTouch FIFO
    drag_moves = [lines[i] for i in range(d_indices[0], u_indices[0]) if lines[i].startswith("m ")]
    assert len(drag_moves) == 8
    assert drag_moves[-1] == "m 0 624 542 50"
    assert f"w {cfg.drag_up_hold_ms}" in lines[d_indices[0]:u_indices[0]]

    # Pre-settle w command sits strictly between DRAG's u and dir_swipe's d
    between_drag_and_dir = lines[u_indices[0]:d_indices[1]]
    assert f"w {cfg.dir_swipe_pre_settle_ms}" in between_drag_and_dir

    dir_moves = [lines[i] for i in range(d_indices[1], u_indices[1]) if lines[i].startswith("m ")]
    assert len(dir_moves) == 4
    assert dir_moves[-1] == "m 0 624 142 50"

    # Post-settle w + c sit strictly between dir_swipe's u and PauseCancel's d
    between_dir_and_cancel = lines[u_indices[1]:d_indices[2]]
    assert between_dir_and_cancel == ["u 0", "c", f"w {cfg.dir_swipe_post_settle_ms}", "c"]

    t_cancel_d = events[d_indices[2]][0]
    t_cancel_u = events[u_indices[2]][0]
    assert (t_cancel_u - t_cancel_d) * 1000.0 >= cfg.min_click_hold_ms - 3.0


def test_slow_or_spaced_swipes_are_not_stretched() -> None:
    cfg = _fast_cfg()
    script = [
        # First drag (above dock)
        (0.0, b"d 0 900 500 255\nc\n"),
        (0.020, b"m 0 600 500 255\nc\n"),
        (0.002, b"u 0\nc\n"),
        # Wait longer than dir_swipe_pair_window_ms (300ms) -> independent scroll
        (0.350, b"d 0 600 500 255\nc\n"),
        (0.012, b"m 0 300 500 255\nc\n"),
        (0.002, b"u 0\nc\n"),
    ]
    pacer, _ = _run_pacer_with_script(script, cfg)
    assert pacer.stretched_drag_count == 0
    assert pacer.stretched_count == 0


def test_burst_maatouch_with_w_wait_commands_stretches_drag_and_dir_swipe() -> None:
    cfg = _fast_cfg()
    # Simulates MaaCore's actual wire protocol: whole gesture sent in one burst with w <ms> lines.
    tile_drag_burst = (
        b"d 0 511 658 50\nc\nw 25\n"
        b"m 0 620 600 50\nc\nw 25\n"
        b"m 0 734 536 50\nc\nw 25\nu 0\nc\n"
    )
    dir_swipe_burst = (
        b"d 0 734 536 50\nc\nw 5\n"
        b"m 0 734 336 50\nc\nw 5\n"
        b"m 0 734 136 50\nc\nw 5\n"
        b"u 0\nc\n"
    )
    cancel_click_burst = b"d 0 1215 47 50\nc\nw 5\nu 0\nc\n"

    script = [
        (0.0, tile_drag_burst),
        # MaaCore sleeps briefly on host before sending dir_swipe
        (0.055, dir_swipe_burst),
        (0.020, cancel_click_burst),
    ]
    pacer, events = _run_pacer_with_script(script, cfg)
    assert pacer.stretched_drag_count == 1
    assert pacer.stretched_count == 1

    lines = [ln for _, ln in events]
    d_indices = [i for i, ln in enumerate(lines) if ln.startswith("d ")]
    u_indices = [i for i, ln in enumerate(lines) if ln.startswith("u ")]
    assert len(d_indices) == 3 and len(u_indices) == 3

    drag_moves = [lines[i] for i in range(d_indices[0], u_indices[0]) if lines[i].startswith("m ")]
    assert len(drag_moves) == 8
    assert drag_moves[-1] == "m 0 734 536 50"

    assert lines[u_indices[0]:d_indices[1]] == ["u 0", "c", f"w {cfg.dir_swipe_pre_settle_ms}"]

    dir_moves = [lines[i] for i in range(d_indices[1], u_indices[1]) if lines[i].startswith("m ")]
    assert len(dir_moves) == 4
    assert dir_moves[-1] == "m 0 734 136 50"

    assert lines[u_indices[1]:d_indices[2]] == ["u 0", "c", f"w {cfg.dir_swipe_post_settle_ms}", "c"]

    t_cancel_d = events[d_indices[2]][0]
    t_cancel_u = events[u_indices[2]][0]
    assert (t_cancel_u - t_cancel_d) * 1000.0 >= cfg.min_click_hold_ms - 8.0


def test_detect_touch_pacing_needed_auto_and_explicit(monkeypatch) -> None:
    monkeypatch.delenv("MAA_TOUCH_PACING", raising=False)

    assert detect_touch_pacing_needed("adb", "dev:5555", mode="off") == (False, "disabled_by_env")
    assert detect_touch_pacing_needed("adb", "dev:5555", mode="on") == (True, "forced_by_env")

    guest_runner = MagicMock(return_value=SimpleNamespace(returncode=0, stdout="guest\n33333333\n"))
    assert detect_touch_pacing_needed("adb", "redroid:5555", mode="auto", runner=guest_runner) == (
        True,
        "auto:redroid_gpu_mode=guest",
    )

    host30_runner = MagicMock(return_value=SimpleNamespace(returncode=0, stdout="host\n33333333\n"))
    assert detect_touch_pacing_needed("adb", "redroid:5555", mode="auto", runner=host30_runner) == (
        False,
        "auto:hardware_or_high_fps",
    )

    phone60_runner = MagicMock(return_value=SimpleNamespace(returncode=0, stdout="\n16666667\n"))
    assert detect_touch_pacing_needed("adb", "127.0.0.1:5555", mode="auto", runner=phone60_runner) == (
        False,
        "auto:hardware_or_high_fps",
    )

    lowfps_runner = MagicMock(return_value=SimpleNamespace(returncode=0, stdout="host\n66666667\n"))
    active, reason = detect_touch_pacing_needed("adb", "redroid:5555", mode="auto", runner=lowfps_runner)
    assert active is True and reason == "auto:low_fps_15"


def test_maacore_backend_selects_wrapper_only_when_needed(tmp_path: Path, monkeypatch) -> None:
    class FakeAsst:
        def __init__(self, callback=None, arg=None) -> None:
            self.connected_args: list[tuple[str, str]] = []

        def set_instance_option(self, key: int, value: str) -> bool:
            return True

        def connect(self, adb_path: str, address: str) -> bool:
            self.connected_args.append((adb_path, address))
            return True

    created: list[FakeAsst] = []

    class FakeFactory:
        @staticmethod
        def load(*_args, **_kwargs) -> bool:
            return True

        def __call__(self, callback=None, arg=None) -> FakeAsst:
            inst = FakeAsst(callback=callback, arg=arg)
            created.append(inst)
            return inst

    backend_on = PersistentMaaCoreBackend(
        maa_data_dir=tmp_path / "data",
        maa_config_dir=tmp_path / "cfg",
        adb_address="redroid:5555",
        adb_path="/usr/bin/adb",
        asst_factory=FakeFactory(),
        touch_pacing="on",
    )
    backend_on._ensure_native()
    assert created[-1].connected_args[-1][0].endswith("maatouch_pacing_adb.py")
    assert os.environ.get("MAA_REAL_ADB") == "/usr/bin/adb"
    assert backend_on.status()["touch_pacing_active"] is True

    backend_off = PersistentMaaCoreBackend(
        maa_data_dir=tmp_path / "data",
        maa_config_dir=tmp_path / "cfg",
        adb_address="redroid:5555",
        adb_path="/usr/bin/adb",
        asst_factory=FakeFactory(),
        touch_pacing="off",
    )
    backend_off._ensure_native()
    assert created[-1].connected_args[-1][0] == "/usr/bin/adb"
    assert backend_off.status()["touch_pacing_active"] is False


def test_rescue_safe_scene_helper_and_agent_auto_exit() -> None:
    assert _is_rescue_safe_data({"scene": "HOME", "scene_confidence": 0.65}) == "HOME"
    assert (
        _is_rescue_safe_data(
            {
                "scene": "UNKNOWN",
                "scene_confidence": 0.4,
                "is_dark_modal": False,
                "has_spotlight": False,
                "ocr_lines": ["理智", "终端", "干员", "编队", "基建"],
            }
        )
        == "HOME"
    )
    assert (
        _is_rescue_safe_data(
            {
                "scene": "HOME",
                "scene_confidence": 0.45,
                "is_dark_modal": True,
                "ocr_lines": ["公告"],
            }
        )
        == ""
    )

    # Full run_cycle test in rescue mode returning rescue_resolved after reaching OCR-verified HOME
    memory = MagicMock()
    memory.get_snapshot.return_value = AccountSnapshot(current_main_stage="1-5")
    memory.get_box.return_value = []
    memory.get_lessons.return_value = []
    memory.get_recent_diary.return_value = []
    memory.get_cleared_stages.return_value = {"1-4": 3}

    guard = MagicMock()
    guard.is_halted.return_value = False
    guard.status.return_value = SimpleNamespace(enabled=False)

    tools = MagicMock()
    tools.list_skills.return_value = []
    tools.openai_tools.return_value = []
    sig = PageSignature(width=1280, height=720, dhash="a", grid_luma=[], scene_hint="HOME")
    tools.dispatch.return_value = ToolResult(
        ok=True,
        code=ErrorCode.OK,
        data={
            "scene": "UNKNOWN",
            "scene_confidence": 0.5,
            "is_dark_modal": False,
            "has_spotlight": False,
            "ocr_lines": ["终端", "干员", "任务"],
            "signature": sig.model_dump(),
            "changed": True,
        },
    )

    llm_resp = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "点一下进入主界面",
                    "tool_calls": [
                        {
                            "id": "tc1",
                            "type": "function",
                            "function": {
                                "name": "ui_act",
                                "arguments": json.dumps({"actions": [{"type": "tap", "x": 640, "y": 400}]}),
                            },
                        }
                    ],
                },
            }
        ]
    }
    llm = MagicMock()
    llm.secrets_for_redaction.return_value = ()
    llm.complete.return_value = llm_resp

    agent = DafeiyuReActAgent(tools=tools, memory=memory, guard=guard, llm_client=llm)
    res = agent.run_cycle(objective="推进 1-5", max_steps=6, mode="rescue", rescue_reason="游戏停在登录页")
    assert res.outcome == "rescue_resolved"
    assert res.phase == AutonomyPhase.IDLE


def test_pacer_eof_mid_gesture_does_not_deadlock() -> None:
    cfg = _fast_cfg()
    # EOF arrives after `d` without `u` — previously deadlocked run() forever!
    script = [
        (0.0, b"d 0 986 658 50\nc\n"),
        (0.005, b"m 0 800 600 50\nc\n"),
    ]
    pacer, events = _run_pacer_with_script(script, cfg)
    assert any(ln.startswith("d 0 986 658") for _, ln in events)



def test_redroid_pause_drag_facing_and_check_are_serialized(tmp_path: Path) -> None:
    import io

    from ak_v3.engines.maatouch_pacing_adb import _publish_capture_barrier, _wait_for_capture_barrier

    clock = 10.0
    barriers: list[float] = []
    written: list[tuple[float, str]] = []

    def sleep(duration: float) -> None:
        nonlocal clock
        clock += duration

    class TimedOutput(io.BytesIO):
        def write(self, data: bytes) -> int:
            written.extend((clock, line) for line in data.decode("ascii").splitlines())
            return super().write(data)

    source = io.BytesIO(
        b"d 0 1220 35 255\nc\nu 0\nc\n"
        b"d 0 274 658 255\nc\nw 100\nm 0 460 311 255\nc\nw 200\nu 0\nc\n"
        b"d 0 460 311 255\nc\nw 150\nm 0 860 311 255\nc\nu 0\nc\n"
        b"d 0 1201 72 255\nc\nu 0\nc\n"
    )
    pacer = MaaTouchPacer(
        source, TimedOutput(), TouchPacingConfig(log_path=""),
        now_fn=lambda: clock, sleep_fn=sleep, capture_barrier=barriers.append,
    )
    pacer.run()
    assert pacer.stretched_drag_count == pacer.stretched_count == 1
    lines = [line for _, line in written]
    index = lines.index("d 0 274 658 255")
    assert lines[index - 1].startswith("w ")
    assert int(lines[index - 1].split()[1]) >= 440
    assert "w 110" in lines[:index]
    cancel_down = next(ts for ts, line in written if line == "d 0 1201 72 255")
    assert cancel_down >= barriers[3]  # direction swipe and post-settle have drained
    assert barriers[-1] - cancel_down >= 0.55  # protected hold and render interval

    path = tmp_path / "capture.deadline"
    _publish_capture_barrier(path, barriers[-1])
    _wait_for_capture_barrier(path, now_fn=lambda: clock, sleep_fn=sleep)
    assert clock >= barriers[-1]

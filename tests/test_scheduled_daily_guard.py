"""Regression tests preventing scheduled daily routine and MaaCore Base (infrast) stalls."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from ak_v3.brain.runtime import AutonomousRuntime
from ak_v3.contracts import AutonomyPhase
from ak_v3.engines.maa_toolkit import MaaToolkit
from ak_v3.engines.maacore_backend import PersistentMaaCoreBackend


class _HungAsst:
    """Fake MaaCore Asst whose native.running() stays True with zero callbacks."""

    def __init__(self, callback=None) -> None:
        self._cb = callback
        self.stopped = False

    def set_instance_option(self, *_a) -> bool:
        return True

    def connect(self, *_a) -> bool:
        return True

    def append_task(self, *_a) -> bool:
        return True

    def start(self) -> bool:
        return True

    def running(self) -> bool:
        return not self.stopped

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.stopped = True


def test_maacore_stall_watchdog_aborts_hung_infrast(tmp_path: Path) -> None:
    fallback = MagicMock()
    backend = PersistentMaaCoreBackend(
        maa_data_dir=tmp_path,
        maa_config_dir=tmp_path / "cfg",
        adb_address="127.0.0.1:5555",
        adb_path="adb",
        touch_mode="maatouch",
        touch_pacing="off",
        asst_factory=_HungAsst,
        fallback=fallback,
    )
    backend.stall_timeout_s = 0.12
    tasks_dir = tmp_path / "cfg" / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    (tasks_dir / "daily.toml").write_text('[[tasks]]\ntype = "Infrast"\n\n[tasks.params]\nenable = true\n', encoding="utf-8")

    rc, _out, err = backend.run_cli(["run", "daily", "--batch"], timeout_s=30)
    assert rc == 124
    assert "StallTimeout" in err or "无进度回调" in err


def test_maa_daily_uses_300s_timeout_for_non_fight_modules(tmp_path: Path) -> None:
    recorded_timeouts: list[int] = []
    gd = MagicMock()
    gd.lookup_stage.return_value = {"code": "1-7", "is_story_only": False, "is_tutorial": False}
    gd.is_maa_nav_supported.return_value = True
    toolkit = MaaToolkit(
        ctrl=MagicMock(),
        runner=MagicMock(),
        memory=MagicMock(),
        guard=MagicMock(),
        gamedata=gd,
        device_lock=MagicMock(),
        maa_config_dir=tmp_path / "maa_cfg",
    )
    toolkit._check_main_prereq_locked = lambda _stage, _t0: None  # type: ignore[method-assign]
    toolkit._check_supply_open_today = lambda _stage, _t0: None  # type: ignore[method-assign]
    toolkit._run_task_toml = lambda toml, timeout_s, t0, **kw: (recorded_timeouts.append(timeout_s) or ("", None))  # type: ignore[method-assign]
    toolkit._device_operation = lambda _name, _t0, fn: fn()  # type: ignore[method-assign]

    res1 = toolkit.maa_daily(modules=["startup", "award", "mall", "recruit", "infrast"])
    assert res1.ok is True
    assert recorded_timeouts[-1] == 300

    res2 = toolkit.maa_daily(modules=["award", "fight"], fight_stage="1-7")
    assert res2.ok is True
    assert recorded_timeouts[-1] == 2700


def test_runtime_releases_scheduled_daily_on_infrast_timeout_or_loop() -> None:
    rt = AutonomousRuntime.__new__(AutonomousRuntime)
    released: list[str] = []

    class _Mem:
        def __init__(self) -> None:
            from ak_v3.contracts import RuntimeState

            self.saved = RuntimeState(
                active_objective="定时日常任务（18:00）：请优先使用 enqueue_daily_routine",
                resume_objective="按当前主线进度推进",
                phase=AutonomyPhase.RUNNING,
                continuous=True,
            )

        def save_runtime_state(self, st) -> None:
            self.saved = st

    rt.memory = _Mem()  # type: ignore[assignment]
    rt.orchestrator = MagicMock()
    rt._state = rt.memory.saved
    rt._skip_pending_missions_locked = lambda: []  # type: ignore[method-assign]
    rt._emit_runtime_event = lambda _kind, msg, _data=None: released.append(msg)  # type: ignore[method-assign]

    restored = rt._release_scheduled_daily_locked("定时日常基建超时，恢复原主线")
    assert restored == "按当前主线进度推进"
    assert rt._state.active_objective == "按当前主线进度推进"
    assert rt._state.resume_objective == ""
    assert released and "恢复原主线" in released[0]

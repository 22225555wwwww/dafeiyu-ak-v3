"""Focused regression tests for MAA Copilot diagnostics, defaults, and Brain synergy.

Covers:
- PersistentMaaCoreBackend recording SubTaskError / TaskChainError details
  (BattleStartPre, BattleStartAll) into stderr when rc != 0.
- MaaToolkit.maa_copilot defaulting formation=True and emitting the exact
  actionable stage-navigation hint on BattleStartPre / BattleStartAll / pre-battle SubTaskError.
- End-to-end PersistentMaaCoreBackend -> MaaToolkit failure propagation.
- RuntimeConfig.max_steps_per_cycle == 48 default.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, create_autospec

from ak_v3.contracts import (
    DeviceControllerProtocol,
    ErrorCode,
    GuardStatus,
    MaaRunnerProtocol,
    MemoryStoreProtocol,
    RuntimeConfig,
    SafetyCheckResult,
    SafetyGuardProtocol,
)
from ak_v3.engines.maa_toolkit import MaaToolkit
from ak_v3.engines.maacore_backend import PersistentMaaCoreBackend
from ak_v3.gamedata import GameDataIndex
from ak_v3.guard import DeviceLock

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"

EXPECTED_NAV_HINT = (
    "MAA Copilot 找不到「开始行动」按钮或关卡入口（当前画面大概率不在目标关卡页）。"
    "请优先调用 maa_navigate(target='stage', stage=...) 直达目标关卡详情页（或开启 auto_navigate=true 让 MAA 自动寻路，"
    "若为教学/特殊界面则用 ui_act 点选关卡让右下角出现「开始行动」），再调用 maa_copilot(target=..., formation=true)。"
)


def _safe_guard_mock() -> MagicMock:
    guard = create_autospec(SafetyGuardProtocol, instance=True)
    guard.is_halted.return_value = False
    guard.status.return_value = GuardStatus(halted=False)
    guard.check_screen_safety.return_value = SafetyCheckResult(safe=True, category="ok")
    guard.check_action_safety.return_value = SafetyCheckResult(safe=True, category="ok")
    return guard


class _CallbackScriptAsst:
    """Configurable MaaCore Asst test double emitting scripted callback sequences."""

    script: list[tuple[int, dict[str, Any]]] = []
    instances: list[_CallbackScriptAsst] = []

    def __init__(self, callback: Any = None) -> None:
        self.callback = callback
        self.tasks: list[tuple[str, dict[str, Any]]] = []
        self._running = False
        _CallbackScriptAsst.instances.append(self)

    @classmethod
    def load(cls, path: Path) -> bool:
        return True

    def set_instance_option(self, opt: int, val: str) -> bool:
        return True

    def connect(self, adb_path: str, addr: str) -> bool:
        return True

    def append_task(self, task: str, params: dict[str, Any]) -> bool:
        self.tasks.append((task, params))
        return True

    def running(self) -> bool:
        return self._running

    def start(self) -> bool:
        self._running = False
        if self.callback:
            for msg, payload in list(self.script):
                self.callback(msg, json.dumps(payload, ensure_ascii=False))
        return True

    def stop(self) -> bool:
        self._running = False
        return True

    def close(self) -> None:
        self._running = False


def test_runtime_config_default_max_steps_per_cycle_is_48() -> None:
    cfg = RuntimeConfig()
    assert cfg.max_steps_per_cycle == 48


def test_persistent_maacore_surfaces_subtask_errors_in_stderr(tmp_path: Path) -> None:
    _CallbackScriptAsst.instances.clear()
    _CallbackScriptAsst.script = [
        (20000, {"what": "SubTaskError", "first": ["BattleStartPre"], "subtask": "ProcessTask", "taskchain": "Copilot"}),
        (20000, {"what": "SubTaskError", "details": {"cur_task": "BattleStartAll", "first": ["BattleStartAll"]}}),
        (10000, {"what": "TaskChainError", "taskchain": "Copilot"}),
    ]

    local_job = tmp_path / "job.json"
    local_job.write_text(
        json.dumps({"stage_name": "main_00-08", "actions": [{"type": "Deploy", "name": "芬", "location": [4, 2]}]}),
        encoding="utf-8",
    )
    fallback = create_autospec(MaaRunnerProtocol, instance=True)
    backend = PersistentMaaCoreBackend(
        maa_data_dir=tmp_path / "data",
        maa_config_dir=tmp_path / "config",
        prts_cache_dir=tmp_path / "prts",
        adb_address="redroid:5555",
        fallback=fallback,
        asst_factory=_CallbackScriptAsst,
    )

    rc, stdout, stderr = backend.run_cli(["copilot", str(local_job), "--batch", "--formation"], timeout_s=30)
    assert rc == 1
    assert "SubTaskError" in stderr
    assert "BattleStartPre" in stderr
    assert "BattleStartAll" in stderr
    assert "TaskChainError" in stderr
    assert "BattleStartPre" in backend.status()["last_error"]
    assert "BattleStartAll" in stdout
    fallback.run_cli.assert_not_called()

    # Transient SubTaskError followed by AllTasksCompleted recovers cleanly with rc=0 and empty stderr.
    _CallbackScriptAsst.script = [
        (20000, {"what": "SubTaskError", "subtask": "TransientRetry"}),
        (3, {"what": "AllTasksCompleted"}),
    ]
    rc_ok, _, stderr_ok = backend.run_cli(["copilot", str(local_job), "--batch", "--formation"], timeout_s=30)
    assert rc_ok == 0
    assert stderr_ok == ""


def test_maa_toolkit_copilot_defaults_formation_true_and_emits_navigation_hint(tmp_path: Path) -> None:
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    memory = create_autospec(MemoryStoreProtocol, instance=True)
    memory.is_stage_3star_cleared.return_value = False
    guard = _safe_guard_mock()
    gamedata = GameDataIndex(DATA_DIR)
    lock = DeviceLock(tmp_path / "dev.lock")

    toolkit = MaaToolkit(ctrl, runner, memory, guard, gamedata, lock, maa_config_dir=tmp_path / "maa_cfg")

    # 1. Default formation=True passes --formation and --support-unit-usage 0.
    runner.run_cli.return_value = (0, "AllTasksCompleted", "")
    ok_res = toolkit.maa_copilot("prts://201")
    assert ok_res.ok is True
    assert ok_res.data["formation"] is True
    sent_args = runner.run_cli.call_args[0][0]
    assert "--formation" in sent_args
    assert "--support-unit-usage" in sent_args

    # 2. Explicit formation=False omits --formation.
    ok_no_form = toolkit.maa_copilot("prts://201", formation=False)
    assert ok_no_form.ok is True
    assert ok_no_form.data["formation"] is False
    assert "--formation" not in runner.run_cli.call_args[0][0]

    # 3. Failure mentioning BattleStartPre / BattleStartAll in stderr emits exact stage-navigation hint.
    runner.run_cli.return_value = (
        1,
        'TaskChainError {"taskchain": "Copilot"}',
        "MaaCore 作业失败或已停止: SubTaskError(first=BattleStartPre); SubTaskError(cur_task=BattleStartAll)",
    )
    fail_pre = toolkit.maa_copilot("prts://201")
    assert fail_pre.ok is False
    assert fail_pre.code == ErrorCode.MAA_FAILED
    assert fail_pre.hint == EXPECTED_NAV_HINT
    assert "BattleStartPre" in fail_pre.error

    # 4. Failure mentioning BattleStartAll in stdout only also emits exact hint.
    runner.run_cli.return_value = (1, "SubTaskError BattleStartAll\nTaskChainError", "")
    fail_stdout = toolkit.maa_copilot("prts://201")
    assert fail_stdout.ok is False
    assert fail_stdout.hint == EXPECTED_NAV_HINT

    # 5. SubTaskError before battle start (no in-battle markers) also emits exact hint.
    runner.run_cli.return_value = (1, 'SubTaskError {"first": ["StartButton1"]}\nTaskChainError', "")
    fail_subtask = toolkit.maa_copilot("prts://201")
    assert fail_subtask.ok is False
    assert fail_subtask.hint == EXPECTED_NAV_HINT

    # 6. Mid-battle defeat (MissionFailed) without BattleStartPre/BattleStartAll does NOT emit pre-nav hint.
    runner.run_cli.return_value = (1, "SubTaskError deploy_miss\nMissionFailed 作战失败", "TaskChainError")
    fail_in_battle = toolkit.maa_copilot("prts://201")
    assert fail_in_battle.ok is False
    assert fail_in_battle.hint == ""

    # 7. Non-copilot maa_daily failure with SubTaskError does NOT emit copilot pre-nav hint.
    runner.run_cli.return_value = (1, "SubTaskError StartUp\nTaskChainError", "")
    daily_fail = toolkit.maa_daily(["award"])
    assert daily_fail.ok is False
    assert daily_fail.hint == ""


def test_end_to_end_maacore_backend_to_maa_toolkit_battle_start_hint(tmp_path: Path) -> None:
    _CallbackScriptAsst.instances.clear()
    _CallbackScriptAsst.script = [
        (20000, {"what": "SubTaskError", "first": ["BattleStartPre"], "taskchain": "Copilot"}),
        (20000, {"what": "SubTaskError", "subtask": "BattleStartAll", "taskchain": "Copilot"}),
        (10000, {"what": "TaskChainError", "taskchain": "Copilot"}),
    ]

    def fake_prts_fetch(identifier: str) -> dict[str, Any]:
        doc = {
            "stage_name": "main_00-08",
            "opers": [{"name": "芬", "skill": 1}],
            "actions": [{"type": "Deploy", "name": "芬", "location": [4, 2], "direction": "Right"}],
        }
        return {"status_code": 200, "data": {"id": int(identifier), "content": json.dumps(doc)}}

    backend = PersistentMaaCoreBackend(
        maa_data_dir=tmp_path / "data",
        maa_config_dir=tmp_path / "config",
        prts_cache_dir=tmp_path / "prts_cache",
        adb_address="redroid:5555",
        asst_factory=_CallbackScriptAsst,
        prts_fetcher=fake_prts_fetch,
    )
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    memory = create_autospec(MemoryStoreProtocol, instance=True)
    memory.is_stage_3star_cleared.return_value = False
    guard = _safe_guard_mock()
    gamedata = GameDataIndex(DATA_DIR)
    lock = DeviceLock(tmp_path / "dev.lock")

    toolkit = MaaToolkit(
        ctrl,
        backend,
        memory,
        guard,
        gamedata,
        lock,
        maa_config_dir=tmp_path / "config",
        prts_cache_dir=tmp_path / "prts_cache",
    )

    res = toolkit.maa_copilot("prts://42424")
    assert res.ok is False
    assert res.code == ErrorCode.MAA_FAILED
    assert res.hint == EXPECTED_NAV_HINT
    assert "BattleStartPre" in res.error
    assert "BattleStartAll" in res.error
    # Verify native Copilot received formation=True by default!
    task_name, params = _CallbackScriptAsst.instances[-1].tasks[-1]
    assert task_name == "Copilot"
    assert params["formation"] is True
    assert params["use_sanity_potion"] is False


def test_persistent_maacore_early_stop_on_battle_start_pre_without_taskchain_error(tmp_path: Path) -> None:
    stopped = {"called": False}

    class _EarlyStopAsst:
        def __init__(self, callback: Any = None) -> None:
            self.callback = callback
            self._running = False

        @classmethod
        def load(cls, path: Path) -> bool:
            return True

        def set_instance_option(self, opt: int, val: str) -> bool:
            return True

        def connect(self, adb_path: str, addr: str) -> bool:
            return True

        def append_task(self, task: str, params: dict[str, Any]) -> bool:
            return True

        def running(self) -> bool:
            return self._running

        def start(self) -> bool:
            self._running = True
            # Still running BattleFormationTask, but BattleStartPre SubTaskError on Copilot fires!
            self.callback(20000, json.dumps({"what": "SubTaskError", "first": ["BattleStartPre"], "taskchain": "Copilot"}))
            return True

        def stop(self) -> bool:
            stopped["called"] = True
            self._running = False
            return True

        def close(self) -> None:
            self._running = False

    local_job = tmp_path / "job_early.json"
    local_job.write_text(json.dumps({"stage_name": "main_00-11", "actions": []}), encoding="utf-8")
    backend = PersistentMaaCoreBackend(
        maa_data_dir=tmp_path / "data",
        maa_config_dir=tmp_path / "config",
        prts_cache_dir=tmp_path / "prts",
        adb_address="redroid:5555",
        asst_factory=_EarlyStopAsst,
    )
    rc, _, stderr = backend.run_cli(["copilot", str(local_job), "--batch", "--formation"], timeout_s=5)
    assert rc == 1
    assert stopped["called"] is True
    assert "BattleStartPre" in stderr

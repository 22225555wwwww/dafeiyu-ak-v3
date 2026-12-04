"""Strict create_autospec unit tests for Layer 2 Execution Engines.

Covers:
- UIToolkit (zero pre-action full OCR, soft local verify, raw tap/drag, safety, soft anti-loop)
- PersistentMaaCoreBackend & MaaCliBackend (PRTS fetch-to-cache, dispose-before-fallback,
  retryable native load, instant cancel, stone=0 & use_sanity_potion=False locks)
- MaaToolkit (scan_box, scan_depot, daily, prts_search bipartite matching, anti-3★-replay gate)
- TacticalBattleEngine (Modal-First invariant, dual-camera view1 deploy, honest verification,
  ROI-only battle_wait, strict copilot distillation gate)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time
from typing import Any
from unittest.mock import MagicMock, create_autospec

import numpy as np
import pytest

from ak_v3.contracts import (
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    BattleHUDState,
    BattleSubState,
    DeviceControllerProtocol,
    ErrorCode,
    GuardStatus,
    HandCardSlot,
    MaaRunnerProtocol,
    MemoryStoreProtocol,
    PageSignature,
    PerceptionEngineProtocol,
    PerceptionObservation,
    SafetyCheckResult,
    SafetyGuardProtocol,
    UIMark,
)
from ak_v3.engines import (
    MaaCliBackend,
    MaaToolkit,
    PersistentMaaCoreBackend,
    TacticalBattleEngine,
    UIToolkit,
)
from ak_v3.gamedata import GameDataIndex
from ak_v3.guard import DeviceLock, SafetyGuard
from ak_v3.perception.hud import BattleHUDParser

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
TILE_POS_FIXTURES = REPO_ROOT / "tests" / "fixtures" / "tile_pos"


def _frame(bgr: tuple[int, int, int] = (40, 50, 60)) -> np.ndarray:
    return np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), bgr, dtype=np.uint8)


def _make_obs(
    marks: list[UIMark] | None = None,
    ocr_lines: list[str] | None = None,
    *,
    dhash: str = "0123456789abcdef",
    tokens: list[str] | None = None,
    is_loading: bool = False,
    is_dark_modal: bool = False,
    has_spotlight: bool = False,
    spotlight_boxes: list[tuple[int, int, int, int]] | None = None,
) -> PerceptionObservation:
    return PerceptionObservation(
        timestamp=time.time(),
        mode="full",
        marks=marks or [],
        ocr_lines=ocr_lines or [],
        signature=PageSignature(
            dhash=dhash,
            stable_tokens=tokens if tokens is not None else ["开始行动", "主线"],
            median_gray=120.0,
            is_dark_modal=is_dark_modal,
            is_loading=is_loading,
        ),
        has_spotlight=has_spotlight,
        spotlight_boxes=spotlight_boxes or [],
        annotated_jpeg=b"\xff\xd8\xff\xe0MOCKJPEG",
        latency_ms=42,
        timings_ms={"ocr": 20, "omniparser": 15, "total": 42},
    )


def _safe_guard_mock() -> MagicMock:
    guard = create_autospec(SafetyGuardProtocol, instance=True)
    guard.is_halted.return_value = False
    guard.status.return_value = GuardStatus(halted=False)
    guard.check_screen_safety.return_value = SafetyCheckResult(safe=True, category="ok")
    guard.check_action_safety.return_value = SafetyCheckResult(safe=True, category="ok")
    return guard


def _sample_gamedata() -> GameDataIndex:
    return GameDataIndex(DATA_DIR, tile_pos_dir=TILE_POS_FIXTURES)


# ============================================================================
# 1. UIToolkit Tests
# ============================================================================


def test_ui_toolkit_observe_retries_loading_and_blocks_auth_screen(tmp_path: Path) -> None:
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    guard = _safe_guard_mock()

    ctrl.screencap_bgr.side_effect = [_frame((5, 5, 5)), _frame((100, 110, 120))]
    perc.observe.side_effect = [
        _make_obs(is_loading=True),
        _make_obs(ocr_lines=["账号登录", "短信验证码"]),
    ]
    guard.check_screen_safety.return_value = SafetyCheckResult(
        safe=False, reason="检测到登录/认证/合规拦截词「账号登录」", category="auth"
    )

    ui = UIToolkit(ctrl, perc, guard, DeviceLock(tmp_path / "dev.lock"), sleep_fn=lambda _: None)
    res = ui.ui_observe()

    assert res.ok is False
    assert res.code == ErrorCode.SAFETY_BLOCKED
    assert res.data.get("auth_required") is True
    assert perc.observe.call_count == 2
    guard.halt.assert_called_once()


def test_ui_toolkit_act_zero_pre_action_full_ocr_and_soft_local_verify(tmp_path: Path) -> None:
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    guard = _safe_guard_mock()

    mark = UIMark(id=1, kind="text", text="开始行动", box=(900, 580, 1100, 650), cx=1000, cy=615)
    f_before = _frame((40, 40, 40))
    f_after = _frame((180, 180, 180))

    ctrl.screencap_bgr.side_effect = [f_before, f_before, f_before, f_after]
    ctrl.tap.return_value = True
    perc.observe.side_effect = [_make_obs([mark], ["开始行动"]), _make_obs([], ["作战中"], dhash="fedcba9876543210", tokens=["作战中"])]
    # Simulate Live2D shimmer: local verify returns shifted coordinate even with False/soft match.
    perc.verify_mark_local.return_value = (False, (1004, 612), 0.48)

    ui = UIToolkit(ctrl, perc, guard, DeviceLock(tmp_path / "dev.lock"), sleep_fn=lambda _: None)
    obs_res = ui.ui_observe()
    assert obs_res.ok is True
    assert perc.observe.call_count == 1

    act_res = ui.ui_act([{"type": "click_mark", "mark_id": 1}])
    assert act_res.ok is True
    # Strictly ONE post-action observe call (total 2 including initial ui_observe; ZERO pre-action observe!)
    assert perc.observe.call_count == 2
    perc.verify_mark_local.assert_called_once()
    # Clicked the refined coordinate from verify_mark_local despite Live2D soft mismatch.
    ctrl.tap.assert_called_once_with(1004, 612)
    assert act_res.data["global_delta"] > 100.0
    assert act_res.data["changed"] is True


def test_ui_toolkit_bad_mark_id_and_semantic_action_safety_block(tmp_path: Path) -> None:
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    guard = _safe_guard_mock()

    danger_mark = UIMark(id=3, kind="text", text="购买源石", box=(100, 100, 260, 160), cx=180, cy=130)
    ctrl.screencap_bgr.return_value = _frame((80, 80, 80))
    perc.observe.return_value = _make_obs([danger_mark], ["商店"])
    guard.check_action_safety.return_value = SafetyCheckResult(
        safe=False, reason="检测到源石消耗拦截词「购买源石」", category="originite"
    )

    ui = UIToolkit(ctrl, perc, guard, DeviceLock(tmp_path / "dev.lock"), sleep_fn=lambda _: None)
    assert ui.ui_observe().ok is True

    bad = ui.ui_act([{"type": "click_mark", "mark_id": 99}])
    assert bad.ok is False and bad.code == ErrorCode.BAD_ARGS

    blocked = ui.ui_act([{"type": "click_mark", "mark_id": 3}])
    assert blocked.ok is False and blocked.code == ErrorCode.SAFETY_BLOCKED
    ctrl.tap.assert_not_called()


def test_ui_toolkit_direct_tap_drag_and_soft_anti_loop_hint(tmp_path: Path) -> None:
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    guard = _safe_guard_mock()

    static_frame = _frame((70, 70, 70))
    ctrl.screencap_bgr.return_value = static_frame
    ctrl.tap.return_value = True
    ctrl.swipe.return_value = True

    mark = UIMark(id=1, kind="button", text="主线", box=(50, 50, 150, 110), cx=100, cy=80)
    perc.observe.return_value = _make_obs([mark], ["主线"])
    perc.verify_mark_local.return_value = (True, (100, 80), 0.96)

    ui = UIToolkit(ctrl, perc, guard, DeviceLock(tmp_path / "dev.lock"), sleep_fn=lambda _: None)

    # Direct raw pixel tap & drag work even without prior ui_observe.
    raw_res = ui.ui_act([{"type": "tap", "x": 320, "y": 240}, {"type": "drag", "x1": 900, "y1": 360, "x2": 300, "y2": 360}])
    assert raw_res.ok is True
    ctrl.tap.assert_called_with(320, 240)
    ctrl.swipe.assert_called_with(900, 360, 300, 360, duration_ms=420)

    # Click the same mark twice with zero visual change -> soft anti-loop marks exhausted & emits hint.
    r1 = ui.ui_act([{"type": "click_mark", "mark_id": 1}])
    assert r1.ok is True and r1.hint == ""
    r2 = ui.ui_act([{"type": "click_mark", "mark_id": 1}])
    assert r2.ok is True
    assert "连续点击无明显画面变化" in r2.hint
    assert len(ui._exhausted_keys) == 1
    assert r2.data["marks"][0]["exhausted"] is True

    # Soft anti-loop NEVER hard-bans a 3rd click; reset_cycle_state clears tracking.
    r3 = ui.ui_act([{"type": "click_mark", "mark_id": 1}])
    assert r3.ok is True
    ui.reset_cycle_state()
    assert not ui._exhausted_keys and not ui._no_effect_counts


def test_ui_toolkit_input_text_clear_enter_shorthand_and_ascii_guard(tmp_path: Path) -> None:
    class _CtrlWithClear:
        def __init__(self) -> None:
            self.calls: list[tuple[Any, ...]] = []

        def screencap_bgr(self, max_age: float = 0.0, allow_stale: bool = False):
            return _frame((70, 70, 70))

        def clear_text(self, count: int = 24) -> bool:
            self.calls.append(("clear_text", count))
            return True

        def input_text(self, text: str) -> bool:
            self.calls.append(("input_text", text))
            return True

        def keyevent(self, keycode: str | int) -> bool:
            self.calls.append(("keyevent", keycode))
            return True

    ctrl = _CtrlWithClear()
    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    perc.observe.return_value = _make_obs([], ["搜索"])
    guard = _safe_guard_mock()
    ui = UIToolkit(ctrl, perc, guard, DeviceLock(tmp_path / "dev.lock"), sleep_fn=lambda _: None)  # type: ignore[arg-type]

    res = ui.ui_act([{"type": "input_text", "text": "12900ks#5185", "clear": True, "press_enter": True}])
    assert res.ok is True
    assert ctrl.calls == [("clear_text", 24), ("input_text", "12900ks#5185"), ("keyevent", 66)]

    ctrl.calls.clear()
    res_short = ui.ui_act([{"input_text": "TheLeiXie#8005"}])
    assert res_short.ok is True
    assert ctrl.calls == [("input_text", "TheLeiXie#8005")]

    ctrl.calls.clear()
    bad_non_ascii = ui.ui_act([{"type": "input_text", "text": "silhouette谢尔#4233"}])
    assert bad_non_ascii.ok is False
    assert bad_non_ascii.code == ErrorCode.BAD_ARGS
    assert "ASCII" in bad_non_ascii.error
    assert ctrl.calls == []


# ============================================================================
# 2. PersistentMaaCoreBackend & MaaCliBackend Tests
# ============================================================================


class _FakeAsst:
    """In-memory MaaCore Asst test double supporting callbacks, blocking wait, and stop()."""

    load_should_fail = False
    connect_should_fail = False
    block_until_stop = False
    instances: list[_FakeAsst] = []

    def __init__(self, callback=None) -> None:
        self.callback = callback
        self.connected = False
        self.tasks: list[tuple[str, dict[str, Any]]] = []
        self.stopped = False
        self.closed = False
        self._running = False
        self._stop_evt = threading.Event()
        self.events: list[str] = []
        _FakeAsst.instances.append(self)

    @classmethod
    def load(cls, path: Path) -> bool:
        return not cls.load_should_fail

    def set_instance_option(self, opt: int, val: str) -> bool:
        return True

    def connect(self, adb_path: str, addr: str) -> bool:
        if self.connect_should_fail:
            return False
        self.connected = True
        return True

    def append_task(self, task: str, params: dict[str, Any]) -> bool:
        self.tasks.append((task, params))
        return True

    def running(self) -> bool:
        return self._running

    def start(self) -> bool:
        self._running = True
        if self.block_until_stop:
            def _worker() -> None:
                self._stop_evt.wait(5.0)
                self._running = False
                if self.callback:
                    self.callback(10004, json.dumps({"what": "TaskChainStopped"}))
            threading.Thread(target=_worker, daemon=True).start()
        else:
            self._running = False
            if self.callback:
                self.callback(3, json.dumps({"what": "AllTasksCompleted"}))
        return True

    def stop(self) -> bool:
        self.stopped = True
        self.events.append("stop")
        self._stop_evt.set()
        self._running = False
        return True

    def close(self) -> None:
        self.closed = True
        self.events.append("close")


def test_persistent_maacore_native_prts_fetch_to_cache_and_stone_lock(tmp_path: Path) -> None:
    _FakeAsst.instances.clear()
    _FakeAsst.load_should_fail = False
    _FakeAsst.connect_should_fail = False
    _FakeAsst.block_until_stop = False

    fallback = create_autospec(MaaRunnerProtocol, instance=True)
    fetch_calls: list[str] = []

    def fake_fetch(identifier: str) -> dict[str, Any]:
        fetch_calls.append(identifier)
        inner = {
            "stage_name": "main_00-07",
            "opers": [{"name": "芬", "skill": 1}],
            "actions": [{"type": "Deploy", "name": "芬", "location": [4, 3], "direction": "Right"}],
        }
        return {"status_code": 200, "data": {"id": int(identifier), "content": json.dumps(inner)}}

    config_dir = tmp_path / "config"
    cache_dir = tmp_path / "prts_cache"
    backend = PersistentMaaCoreBackend(
        maa_data_dir=tmp_path / "data",
        maa_config_dir=config_dir,
        prts_cache_dir=cache_dir,
        adb_address="redroid:5555",
        fallback=fallback,
        asst_factory=_FakeAsst,
        prts_fetcher=fake_fetch,
    )
    assert isinstance(backend, MaaRunnerProtocol)

    rc, stdout, stderr = backend.run_cli(["copilot", "prts://42424", "--batch"], timeout_s=30)
    assert rc == 0 and stderr == ""
    assert backend.mode == "persistent_maacore"
    assert fetch_calls == ["42424"]
    cached_file = cache_dir / "42424.json"
    assert cached_file.is_file()
    fallback.run_cli.assert_not_called()

    # Check native Copilot params locked use_sanity_potion=False and pointed to cached file.
    task_name, params = _FakeAsst.instances[-1].tasks[-1]
    assert task_name == "Copilot"
    assert params["filename"] == str(cached_file.resolve())
    assert params["use_sanity_potion"] is False

    # Second run hits local cache without re-fetching HTTP!
    rc2, _, _ = backend.run_cli(["copilot", "prts://42424", "--batch"], timeout_s=30)
    assert rc2 == 0 and fetch_calls == ["42424"]

    # Hard-lock stone=0 even if TOML asks for stone=99!
    tasks_dir = config_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    (tasks_dir / "daily_test.toml").write_text(
        '[[tasks]]\ntype = "Fight"\n[tasks.params]\nenable = true\nstage = "1-7"\nstone = 99\n',
        encoding="utf-8",
    )
    rc3, _, _ = backend.run_cli(["run", "daily_test", "--batch"], timeout_s=30)
    assert rc3 == 0
    fight_task, fight_params = _FakeAsst.instances[-1].tasks[-1]
    assert fight_task == "Fight" and fight_params["stone"] == 0


def test_persistent_maacore_disposes_before_fallback_and_retries_after_load_error(tmp_path: Path) -> None:
    _FakeAsst.instances.clear()
    _FakeAsst.load_should_fail = False
    _FakeAsst.connect_should_fail = False
    _FakeAsst.block_until_stop = False

    order: list[str] = []
    fallback = create_autospec(MaaRunnerProtocol, instance=True)

    def fake_cli(args: list[str], timeout_s: int = 600) -> tuple[int, str, str]:
        # Verify active Asst was disposed BEFORE maa-cli spawned!
        for inst in _FakeAsst.instances:
            assert inst.stopped is True and inst.closed is True
        order.append("cli_run")
        return 0, "cli_ok", ""

    fallback.run_cli.side_effect = fake_cli

    backend = PersistentMaaCoreBackend(
        maa_data_dir=tmp_path / "data",
        maa_config_dir=tmp_path / "config",
        prts_cache_dir=tmp_path / "prts",
        adb_address="redroid:5555",
        fallback=fallback,
        asst_factory=_FakeAsst,
        prts_fetcher=lambda _: (_ for _ in ()).throw(OSError("network down")),
    )

    # First run connects native Asst via a local copilot JSON.
    local_json = tmp_path / "job.json"
    local_json.write_text(json.dumps({"stage_name": "main_00-07", "actions": []}), encoding="utf-8")
    assert backend.run_cli(["copilot", str(local_json), "--batch"])[0] == 0
    assert len(_FakeAsst.instances) == 1
    assert _FakeAsst.instances[0].stopped is False

    # Next run fails PRTS fetch -> falls back to CLI AFTER disposing native Asst!
    rc, out, _ = backend.run_cli(["copilot", "prts://99999", "--batch"])
    assert rc == 0 and out == "cli_ok"
    assert order == ["cli_run"]
    assert backend.mode == "cli_fallback"

    # Transient connect/load failure must NOT be sticky: retry succeeds natively!
    _FakeAsst.connect_should_fail = True
    assert backend.run_cli(["copilot", str(local_json), "--batch"])[0] == 0
    assert backend.mode == "cli_fallback"

    _FakeAsst.connect_should_fail = False
    assert backend.run_cli(["copilot", str(local_json), "--batch"])[0] == 0
    assert backend.mode == "persistent_maacore"


def test_persistent_maacore_and_cli_instant_cancel(tmp_path: Path) -> None:
    _FakeAsst.instances.clear()
    _FakeAsst.load_should_fail = False
    _FakeAsst.connect_should_fail = False
    _FakeAsst.block_until_stop = True

    local_json = tmp_path / "job.json"
    local_json.write_text(json.dumps({"stage_name": "main_00-07", "actions": []}), encoding="utf-8")
    backend = PersistentMaaCoreBackend(
        maa_data_dir=tmp_path / "data",
        maa_config_dir=tmp_path / "config",
        prts_cache_dir=tmp_path / "prts",
        adb_address="redroid:5555",
        asst_factory=_FakeAsst,
    )

    result_box: list[tuple[int, str, str]] = []
    t = threading.Thread(target=lambda: result_box.append(backend.run_cli(["copilot", str(local_json)], timeout_s=30)))
    t.start()
    time.sleep(0.08)
    t0 = time.monotonic()
    backend.cancel()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert time.monotonic() - t0 < 1.5
    assert result_box and result_box[0][0] == -9
    assert _FakeAsst.instances[-1].stopped is True

    # Also verify MaaCliBackend kills real subprocess group promptly via SIGKILL.
    cli = MaaCliBackend(executable=sys.executable, config_dir=tmp_path / "config")
    assert isinstance(cli, MaaRunnerProtocol)
    cli_res: list[tuple[int, str, str]] = []
    t_cli = threading.Thread(
        target=lambda: cli_res.append(cli.run_cli(["-c", "import time; time.sleep(30)"], timeout_s=30))
    )
    t_cli.start()
    time.sleep(0.15)
    t1 = time.monotonic()
    cli.cancel()
    t_cli.join(timeout=2.0)
    assert not t_cli.is_alive()
    assert time.monotonic() - t1 < 1.5
    assert cli_res and cli_res[0][0] == -9


# ============================================================================
# 3. MaaToolkit Tests
# ============================================================================


def test_maa_toolkit_scan_box_and_scan_depot(tmp_path: Path) -> None:
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    memory = create_autospec(MemoryStoreProtocol, instance=True)
    guard = _safe_guard_mock()
    gamedata = _sample_gamedata()
    lock = DeviceLock(tmp_path / "dev.lock")

    toolkit = MaaToolkit(ctrl, runner, memory, guard, gamedata, lock, maa_config_dir=tmp_path / "maa_cfg")

    # Test maa_scan_box
    box_payload = {
        "what": "OperBoxInfo",
        "details": {
            "done": True,
            "own_opers": [
                {"name": "阿米娅", "own": True, "elite": 1, "level": 40},
                {"name": "未拥有干员", "own": False},
                {"name": "芬", "own": True, "elite": 0, "level": 30},
            ],
        },
    }
    runner.run_cli.return_value = (0, f"OperBoxInfo {json.dumps(box_payload, ensure_ascii=False)}", "")
    res_box = toolkit.maa_scan_box()
    assert res_box.ok is True
    assert res_box.data["count"] == 2
    memory.save_box.assert_called_once()
    assert [op["name"] for op in memory.save_box.call_args[0][0]] == ["阿米娅", "芬"]
    assert ctrl.set_external_maa_busy.call_args_list[0].args == (True,)
    assert ctrl.set_external_maa_busy.call_args_list[-1].args == (False,)

    # Test maa_scan_depot
    depot_payload = {
        "what": "DepotInfo",
        "details": {
            "done": True,
            "arkplanner": {
                "data": json.dumps(
                    {"items": [{"id": "30012", "name": "固源岩", "have": 42}, {"id": "30022", "name": "糖", "have": 15}]}
                )
            },
        },
    }
    runner.run_cli.return_value = (0, f"DepotInfo {json.dumps(depot_payload, ensure_ascii=False)}", "")
    res_depot = toolkit.maa_scan_depot()
    assert res_depot.ok is True
    assert res_depot.data["item_count"] == 2
    assert res_depot.data["total_quantity"] == 57
    assert res_depot.data["items"][0]["name"] == "固源岩"


def test_maa_toolkit_prts_search_bipartite_matching_and_anti_3star_replay_gate(tmp_path: Path) -> None:
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    memory = create_autospec(MemoryStoreProtocol, instance=True)
    guard = SafetyGuard(tmp_path / "guard.json")
    gamedata = _sample_gamedata()
    lock = DeviceLock(tmp_path / "dev.lock")

    # Box has 芬, 克洛丝, 玫兰莎, 米格鲁 (can cover both groups via augmenting path!)
    memory.get_box.return_value = [
        {"name": "芬", "own": True},
        {"name": "克洛丝", "own": True},
        {"name": "玫兰莎", "own": True},
        {"name": "米格鲁", "own": True},
    ]

    toolkit = MaaToolkit(ctrl, runner, memory, guard, gamedata, lock, maa_config_dir=tmp_path / "maa_cfg")

    # Hold lock from another thread to prove prts_search is strictly lock-free!
    prts_items = [
        # SSS must be filtered out
        {"id": 100, "views": 9999, "rating_ratio": 1.0, "content": json.dumps({"type": "SSS", "stage_name": "main_00-07"})},
        # Wrong stage must be filtered out
        {"id": 101, "views": 9999, "rating_ratio": 1.0, "content": json.dumps({"stage_name": "main_01-07", "opers": []})},
        # Exact match with augmenting-path bipartite group assignment:
        # Group1 wants [克洛丝, 玫兰莎], Group2 wants [克洛丝] -> must assign 克洛丝->Group2 & 玫兰莎->Group1!
        {
            "id": 201,
            "views": 500,
            "rating_ratio": 0.95,
            "content": json.dumps(
                {
                    "stage_name": "main_00-07",
                    "opers": [{"name": "芬"}],
                    "groups": [
                        {"name": "高台输出", "opers": [{"name": "克洛丝"}, {"name": "玫兰莎"}]},
                        {"name": "快狙", "opers": [{"name": "克洛丝"}]},
                    ],
                    "doc": {"title": "零氪无月卡 0-7 作业"},
                }
            ),
        },
        # Missing exactly 1 fixed operator -> support_eligible = True
        {
            "id": 202,
            "views": 1200,
            "rating_ratio": 0.99,
            "content": json.dumps(
                {
                    "stage_name": "main_00-07",
                    "opers": [{"name": "芬"}, {"name": "银灰"}],
                    "groups": [],
                    "doc": {"title": "单借银灰 0-7"},
                }
            ),
        },
    ]
    toolkit._query_prts = staticmethod(lambda stage_id, limit: prts_items)  # type: ignore[method-assign]

    res = toolkit.prts_search("0-7", limit=10)
    assert res.ok is True
    cands = res.data["candidates"]
    assert [c["id"] for c in cands] == [201, 202]
    assert cands[0]["missing_count"] == 0 and cands[0]["support_eligible"] is False
    assert cands[1]["missing_opers"] == ["银灰"] and cands[1]["support_eligible"] is True

    # ANTI-3★-REPLAY GATE: stage 0-7 is already 3★ cleared -> refuses unless force_replay=True!
    memory.is_stage_3star_cleared.return_value = True
    blocked = toolkit.maa_copilot("prts://201")
    assert blocked.ok is False
    assert blocked.code == ErrorCode.STAGE_ALREADY_CLEARED
    assert "禁止重复刷取" in blocked.hint
    runner.run_cli.assert_not_called()

    # With force_replay=True, executes and benign copilot title ("零氪无月卡") does NOT trip SafetyGuard!
    runner.run_cli.return_value = (
        0,
        'CopilotInfo {"doc": {"title": "零氪无月卡 0-7 作业", "details": "不首充不花源石"}}\nAllTasksCompleted',
        "",
    )
    forced = toolkit.maa_copilot("prts://201", force_replay=True)
    assert forced.ok is True
    assert not guard.is_halted()
    # Without HUD settlement star evidence (hud_parser=None), maa_copilot never fabricates 3★.
    memory.record_cleared_stage.assert_called_once_with("0-7", stars=0)


# ============================================================================
# 4. TacticalBattleEngine Tests
# ============================================================================


def _make_battle_engine(tmp_path: Path) -> tuple[TacticalBattleEngine, MagicMock, MagicMock, MagicMock, MagicMock, MagicMock]:
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    hud_parser = create_autospec(BattleHUDParser, instance=True)
    memory = create_autospec(MemoryStoreProtocol, instance=True)
    guard = _safe_guard_mock()
    gamedata = _sample_gamedata()
    lock = DeviceLock(tmp_path / "battle.lock")
    engine = TacticalBattleEngine(ctrl, perc, hud_parser, gamedata, memory, guard, lock, sleep_fn=lambda _: None)
    return engine, ctrl, perc, hud_parser, memory, guard


def test_battle_observe_modal_first_never_taps_pause_and_surfaces_som(tmp_path: Path) -> None:
    engine, ctrl, perc, hud_parser, _, _ = _make_battle_engine(tmp_path)
    ctrl.screencap_bgr.return_value = _frame((30, 30, 30))
    hud_parser.parse_hud.return_value = BattleHUDState(
        sub_state=BattleSubState.MODAL_OBSTRUCTED, modal_reason="画面存在教学高亮聚光灯遮挡"
    )
    spot_mark = UIMark(id=1, kind="spotlight", text="", box=(500, 300, 620, 420), cx=560, cy=360, source="spotlight")
    perc.observe.return_value = _make_obs([spot_mark], ["跳过"], is_dark_modal=True, has_spotlight=True)

    res = engine.battle_observe("TR-6", auto_pause=True)
    assert res.ok is True
    assert res.data["sub_state"] == BattleSubState.MODAL_OBSTRUCTED.value
    assert len(res.data["overlay_marks"]) == 1
    assert "切勿盲点暂停" in res.hint
    ctrl.tap.assert_not_called()
    perc.observe.assert_called_once()


def test_battle_deploy_uses_view1_refuses_bounce_and_records_verified(tmp_path: Path) -> None:
    engine, ctrl, perc, hud_parser, _, _ = _make_battle_engine(tmp_path)
    geom = _sample_gamedata().get_stage_geometry("TR-6")
    assert geom is not None
    tile = geom.tiles["4,3"]
    assert tile.view0 != tile.view1  # Real TR-6 dual-camera shift!

    slot_a = HandCardSlot(slot="A", index=0, cx=1224, cy=642, box=(1168, 568, 1280, 716), cost=10, affordable=True)
    hud_parser.scan_hand_slots.return_value = [slot_a]
    ctrl.swipe.return_value = True

    # Case 1: Bounced card (identical frame & DP stays 15 -> verified=False) => ZERO state mutation!
    same_frame = _frame((60, 60, 60))
    ctrl.screencap_bgr.return_value = same_frame
    hud_parser.parse_hud.return_value = BattleHUDState(dp=15, hp=3, enemies_left=5, enemies_total=5, sub_state=BattleSubState.FREE_COMBAT)

    bounced = engine.battle_deploy("TR-6", card_slot="A", tile=[4, 3], direction="right", operator_name="芬")
    assert bounced.ok is False
    assert bounced.code == ErrorCode.VERIFICATION_FAILED
    assert "部署未落地" in bounced.hint
    assert engine._deployed == {}
    assert engine._verified_deploy_count == 0
    assert engine._verified_actions == []
    # Verify drag landed on view1 (NOT view0) and directional swipe started at view1!
    first_swipe = ctrl.swipe.call_args_list[0].args
    second_swipe = ctrl.swipe.call_args_list[1].args
    assert (first_swipe[2], first_swipe[3]) == tile.view1
    assert (second_swipe[0], second_swipe[1]) == tile.view1

    # Case 2: Verified landing (DP drops 15 -> 5 + hand patch changes -> verified=True) => mutates state!
    ctrl.swipe.reset_mock()
    after_frame = _frame((60, 60, 60))
    after_frame[568:716, 1168:1280] = (200, 210, 220)  # Hand slot visibly changed
    ctrl.screencap_bgr.side_effect = [same_frame, same_frame, after_frame]
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=15, hp=3, sub_state=BattleSubState.FREE_COMBAT),  # pre-check
        BattleHUDState(dp=15, hp=3, sub_state=BattleSubState.FREE_COMBAT),  # dp_before
        BattleHUDState(dp=5, hp=3, sub_state=BattleSubState.FREE_COMBAT),   # dp_after
        BattleHUDState(dp=5, hp=3, sub_state=BattleSubState.FREE_COMBAT),   # post-render
    ]

    landed = engine.battle_deploy("TR-6", card_slot="A", tile=[4, 3], direction="right", operator_name="芬")
    assert landed.ok is True
    assert landed.code == ErrorCode.OK
    assert engine._deployed == {"4,3": "芬"}
    assert engine._verified_deploy_count == 1
    assert engine._verified_actions[0]["type"] == "Deploy"
    assert engine._verified_actions[0]["location"] == [4, 3]
    assert engine._verified_actions[0]["direction"] == "Right"


def test_battle_wait_roi_only_breaks_on_modal_and_until_dp(tmp_path: Path) -> None:
    engine, ctrl, perc, hud_parser, _, _ = _make_battle_engine(tmp_path)
    ctrl.screencap_bgr.return_value = _frame((50, 60, 70))
    ctrl.tap.return_value = True
    hud_parser.scan_hand_slots.return_value = []

    # Case 1: Breaks immediately on MODAL_OBSTRUCTED without calling perception.observe or tapping Pause!
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=10, hp=3, paused=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=11, hp=3, paused=False, sub_state=BattleSubState.MODAL_OBSTRUCTED, modal_reason="教学弹窗"),
    ]
    res_modal = engine.battle_wait("TR-6", until_dp=20, max_seconds=8.0, auto_pause=True)
    assert res_modal.ok is True
    assert res_modal.data["stop_reason"] == "modal_obstructed"
    perc.observe.assert_not_called()
    ctrl.tap.assert_not_called()

    # Case 2: Breaks immediately when until_dp is reached, then auto-pauses cleanly!
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=10, hp=3, paused=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=14, hp=3, paused=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=16, hp=3, paused=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=16, hp=3, paused=True, sub_state=BattleSubState.FREE_COMBAT),  # verified auto-pause
    ]
    res_dp = engine.battle_wait("TR-6", until_dp=16, max_seconds=8.0, auto_pause=True)
    assert res_dp.ok is True
    assert res_dp.data["stop_reason"] == "until_dp_reached"
    assert res_dp.data["hud"]["paused"] is True
    perc.observe.assert_not_called()
    ctrl.tap.assert_called_once_with(1200, 48)


def test_battle_export_copilot_strict_distillation_gate(tmp_path: Path) -> None:
    engine, ctrl, perc, hud_parser, memory, _ = _make_battle_engine(tmp_path)
    ctrl.screencap_bgr.return_value = _frame((70, 70, 70))
    perc.observe.return_value = _make_obs([], ["行动完成"])
    hud_parser.parse_hud.return_value = BattleHUDState(sub_state=BattleSubState.VICTORY)
    memory.save_copilot.return_value = str(tmp_path / "TR-6.json")

    # Victory with 0 verified deploys (e.g. SpeedUp-only) MUST be rejected!
    assert engine.battle_observe("TR-6").ok is True
    assert engine._outcome == BattleSubState.VICTORY
    rejected = engine.battle_export_copilot("TR-6")
    assert rejected.ok is False
    assert rejected.code == ErrorCode.VERIFICATION_FAILED
    memory.save_copilot.assert_not_called()

    # Once verified_deploy_count >= 1 AND outcome == VICTORY -> exports valid MAA Copilot JSON!
    engine._verified_deploy_count = 1
    engine._verified_actions.append(
        {"type": "Deploy", "name": "芬", "location": [4, 3], "direction": "Right", "costs": 10}
    )
    exported = engine.battle_export_copilot("TR-6", name="TR6自动作业")
    assert exported.ok is True
    memory.save_copilot.assert_called_once()
    saved_code, saved_name, payload = memory.save_copilot.call_args[0]
    assert saved_code == "TR-6"
    assert saved_name == "TR6自动作业"
    assert payload["stage_name"] == "tr_06"
    assert payload["opers"] == [{"name": "芬", "skill": 1, "skill_usage": 0}]
    assert payload["actions"][0]["type"] == "Deploy"
    assert payload["doc"]["title"] == "TR6自动作业"


def test_maa_toolkit_daily_stone_lock_cleanup_and_runtime_safety_halt(tmp_path: Path) -> None:
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    memory = create_autospec(MemoryStoreProtocol, instance=True)
    guard = SafetyGuard(tmp_path / "guard.json")
    gamedata = _sample_gamedata()
    lock = DeviceLock(tmp_path / "dev.lock")
    cfg_dir = tmp_path / "maa_cfg"

    toolkit = MaaToolkit(ctrl, runner, memory, guard, gamedata, lock, maa_config_dir=cfg_dir)

    # Rejects invalid module and story-only stage
    assert toolkit.maa_daily(["invalid_mod"]).code == ErrorCode.BAD_ARGS
    assert toolkit.maa_daily(["fight"], fight_stage="NONEXISTENT-99").code == ErrorCode.BAD_ARGS

    captured_toml: list[str] = []

    def inspect_toml(args: list[str], timeout_s: int = 600) -> tuple[int, str, str]:
        toml_file = cfg_dir / "tasks" / f"{args[1]}.toml"
        assert toml_file.is_file()
        captured_toml.append(toml_file.read_text(encoding="utf-8"))
        return 0, "AllTasksCompleted", ""

    runner.run_cli.side_effect = inspect_toml
    res = toolkit.maa_daily(["fight", "award"], fight_stage="0-7", drones="_NotUse", expiring_medicine=1, medicine=0)
    assert res.ok is True
    assert res.data["stone"] == 0
    assert captured_toml and "stone = 0" in captured_toml[0]
    # Temp TOML must be cleaned up after run!
    assert list((cfg_dir / "tasks").glob("dafeiyu_*.toml")) == []

    # Local JSON copilot also triggers Anti-3★-Replay Gate!
    local_job = tmp_path / "local_07.json"
    local_job.write_text(json.dumps({"stage_name": "main_00-07", "actions": []}), encoding="utf-8")
    memory.is_stage_3star_cleared.return_value = True
    assert toolkit.maa_copilot(str(local_job)).code == ErrorCode.STAGE_ALREADY_CLEARED

    # Real runtime auth/payment event inside MAA logs MUST halt SafetyGuard when enabled!
    guard.set_enabled(True)
    memory.is_stage_3star_cleared.return_value = False
    runner.run_cli.side_effect = None
    runner.run_cli.return_value = (0, 'SubTaskExtraInfo {"what": "OCR", "details": {"text": "请完成实名认证"}}', "")
    blocked = toolkit.maa_copilot(str(local_job))
    assert blocked.ok is False
    assert blocked.code == ErrorCode.SAFETY_BLOCKED
    assert blocked.data.get("auth_required") is True
    assert guard.is_halted() is True


def test_battle_affordability_skill_retreat_defeat_and_wait_hp_drop(tmp_path: Path) -> None:
    engine, ctrl, perc, hud_parser, _, _ = _make_battle_engine(tmp_path)
    ctrl.tap.return_value = True
    ctrl.swipe.return_value = True

    # 1. Honest affordability gate: blocks when cost > dp, allows when cost is None!
    frame_base = _frame((45, 55, 65))
    frame_changed = _frame((45, 55, 65))
    frame_changed[568:716, 1168:1280] = (220, 220, 220)
    ctrl.screencap_bgr.return_value = frame_base
    hud_parser.parse_hud.return_value = BattleHUDState(dp=8, hp=3, sub_state=BattleSubState.FREE_COMBAT)
    hud_parser.scan_hand_slots.return_value = [
        HandCardSlot(slot="A", index=0, cx=1224, cy=642, box=(1168, 568, 1280, 716), cost=14, affordable=False),
        HandCardSlot(slot="B", index=1, cx=1112, cy=642, box=(1056, 568, 1168, 716), cost=None, affordable=None),
    ]
    too_expensive = engine.battle_deploy("TR-6", card_slot="A", tile=[4, 3], direction="right")
    assert too_expensive.ok is False and too_expensive.code == ErrorCode.VERIFICATION_FAILED
    ctrl.swipe.assert_not_called()

    # Unknown cost (cost=None) is NOT blocked; proceeds to deploy and verifies physically.
    ctrl.screencap_bgr.side_effect = [frame_base, frame_base, frame_changed]
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=8, hp=3, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=8, hp=3, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=2, hp=3, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=2, hp=3, sub_state=BattleSubState.FREE_COMBAT),
    ]
    unknown_cost_ok = engine.battle_deploy("TR-6", card_slot="B", tile=[4, 3], direction="right", operator_name="芬")
    assert unknown_cost_ok.ok is True
    assert engine._deployed == {"4,3": "芬"}

    # 2. battle_skill & battle_retreat: unverified leaves state intact; verified records & removes!
    ctrl.screencap_bgr.side_effect = None
    ctrl.screencap_bgr.return_value = frame_base
    hud_parser.parse_hud.side_effect = None
    hud_parser.parse_hud.return_value = BattleHUDState(dp=10, hp=3, sub_state=BattleSubState.FREE_COMBAT)
    unverif_retreat = engine.battle_retreat("TR-6", tile=[4, 3])
    assert unverif_retreat.ok is False and unverif_retreat.code == ErrorCode.VERIFICATION_FAILED
    assert "4,3" in engine._deployed  # Not mutated on verification failure!

    # Panel opens (frame_panel differs from frame_base) and closes (frame_after differs from frame_panel)
    frame_panel = _frame((180, 180, 180))
    frame_after = _frame((45, 55, 65))
    ctrl.screencap_bgr.side_effect = [frame_base, frame_base, frame_panel, frame_after]
    verif_skill = engine.battle_skill("TR-6", tile=[4, 3])
    assert verif_skill.ok is True
    assert engine._verified_actions[-1]["type"] == "Skill"

    ctrl.screencap_bgr.side_effect = [frame_base, frame_base, frame_panel, frame_after]
    verif_retreat = engine.battle_retreat("TR-6", tile=[4, 3])
    assert verif_retreat.ok is True
    assert "4,3" not in engine._deployed
    assert engine._verified_actions[-1]["type"] == "Retreat"

    # 3. battle_wait unpauses when initially paused and breaks immediately on hp_dropped!
    ctrl.screencap_bgr.side_effect = None
    ctrl.screencap_bgr.return_value = frame_base
    ctrl.tap.reset_mock()
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=10, hp=3, paused=True, sub_state=BattleSubState.FREE_COMBAT),   # initial (paused)
        BattleHUDState(dp=10, hp=3, paused=False, sub_state=BattleSubState.FREE_COMBAT),  # verified unpause
        BattleHUDState(dp=11, hp=2, paused=False, sub_state=BattleSubState.FREE_COMBAT),  # hp dropped!
        BattleHUDState(dp=11, hp=2, paused=True, sub_state=BattleSubState.FREE_COMBAT),   # verified re-pause
    ]
    wait_res = engine.battle_wait("TR-6", until_dp=30, max_seconds=8.0, auto_pause=True)
    assert wait_res.ok is True
    assert wait_res.data["stop_reason"] == "hp_dropped"
    assert ctrl.tap.call_count == 2  # unpause + auto-pause

    # 4. battle_observe on DEFEAT attaches defeat forensics summary without tapping Pause!
    ctrl.tap.reset_mock()
    hud_parser.parse_hud.side_effect = None
    hud_parser.parse_hud.return_value = BattleHUDState(dp=5, hp=0, sub_state=BattleSubState.DEFEAT)
    perc.observe.return_value = _make_obs([], ["行动失败"])
    defeat_res = engine.battle_observe("TR-6", auto_pause=True)
    assert defeat_res.ok is True
    assert defeat_res.data["sub_state"] == BattleSubState.DEFEAT.value
    assert defeat_res.data["defeat_forensics"]["verified_deploy_count"] == 1
    assert defeat_res.data["defeat_forensics"]["buffered_frames"] == 2
    ctrl.tap.assert_not_called()


def test_battle_pause_point_and_free_combat_hybrid_spotlight_observe(tmp_path: Path) -> None:
    """Verify calibrated _PAUSE_POINT=(1200, 48) and hybrid grid + spotlight rendering with clear hint."""
    import cv2
    from ak_v3.engines.battle_engine import PAUSE_BUTTON_XY, _PAUSE_POINT

    assert _PAUSE_POINT == (1200, 48)
    assert PAUSE_BUTTON_XY == (1200, 48)

    engine, ctrl, _, hud_parser, _, _ = _make_battle_engine(tmp_path)
    ctrl.tap.return_value = True

    # Normal battle frame carrying a non-blocking cyan tutorial ring.
    frame = _frame((85, 90, 82))
    cv2.rectangle(frame, (480, 260), (610, 390), (255, 235, 20), 6)
    ctrl.screencap_bgr.return_value = frame
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=24, hp=15, enemies_left=40, enemies_total=40, paused=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=24, hp=15, enemies_left=40, enemies_total=40, paused=True, sub_state=BattleSubState.FREE_COMBAT),
    ]
    hud_parser.scan_hand_slots.return_value = [
        HandCardSlot(slot="A", index=0, cx=1222, cy=652, box=(1165, 586, 1279, 718), cost=11, affordable=True),
    ]

    res = engine.battle_observe("TR-6", auto_pause=True)
    assert res.ok is True
    ctrl.tap.assert_called_once_with(1200, 48)
    assert res.data["sub_state"] == BattleSubState.FREE_COMBAT.value
    assert res.data["hud"]["paused"] is True
    assert res.data["has_spotlight"] is True
    assert len(res.data["spotlight_boxes"]) >= 1
    assert len(res.data["hand"]) == 1
    assert res.image_b64 is not None and len(res.image_b64) > 500
    assert (
        res.hint
        == "自由战斗态（已暂停），请直接调用 battle_deploy(stage_code, card_slot='A'/'B'/..., tile=[col,row], direction='left'|'right'|'up'|'down') 下干员，或用 battle_wait(until_dp=...) 等费用"
    )


def test_ui_toolkit_shorthand_actions_and_smart_early_exit_wait(tmp_path: Path) -> None:
    """Verify _normalize_action shorthand forms, 12s wait clamp, and smart early-exit wait."""
    from ak_v3.engines.ui_toolkit import _normalize_action

    # Unit check all shorthand normalizations directly.
    assert _normalize_action({"click_mark": 9}) == {"type": "click_mark", "mark_id": 9}
    assert _normalize_action({"tap": [100, 200]}) == {"type": "tap", "x": 100, "y": 200}
    assert _normalize_action({"tap": {"x": 100, "y": 200}}) == {"type": "tap", "x": 100, "y": 200}
    assert _normalize_action({"double_tap": [300, 400]}) == {"type": "double_tap", "x": 300, "y": 400}
    assert _normalize_action({"drag": [10, 20, 300, 400]}) == {
        "type": "drag", "x1": 10, "y1": 20, "x2": 300, "y2": 400
    }
    assert _normalize_action({"swipe": [50, 60, 500, 600]}) == {
        "type": "swipe", "x1": 50, "y1": 60, "x2": 500, "y2": 600
    }
    assert _normalize_action({"wait": 6}) == {"type": "wait", "seconds": 6}
    assert _normalize_action({"back": True}) == {"type": "back"}

    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    guard = _safe_guard_mock()

    mark = UIMark(id=1, kind="button", text="开始唤醒", box=(540, 560, 740, 630), cx=640, cy=595)
    f_start = _frame((40, 40, 40))
    f_black = _frame((4, 4, 4))
    f_loaded = _frame((185, 190, 195))

    ctrl.tap.return_value = True
    ctrl.swipe.return_value = True
    ctrl.keyevent.return_value = True
    perc.observe.return_value = _make_obs([mark], ["开始唤醒"])
    perc.verify_mark_local.return_value = (True, (640, 595), 0.98)

    sleeps: list[float] = []
    ui = UIToolkit(ctrl, perc, guard, DeviceLock(tmp_path / "dev.lock"), sleep_fn=sleeps.append)

    # Seed observation so click_mark shorthand resolves mark_id=1.
    ctrl.screencap_bgr.return_value = f_start
    assert ui.ui_observe().ok is True

    # Execute shorthand click_mark, tap ([x, y] and {x, y}), and back in ui_act.
    res_short = ui.ui_act([
        {"click_mark": 1},
        {"tap": [100, 200]},
        {"tap": {"x": 300, "y": 400}},
        {"back": True},
    ])
    assert res_short.ok is True
    assert ctrl.tap.call_args_list[0].args == (640, 595)
    assert ctrl.tap.call_args_list[1].args == (100, 200)
    assert ctrl.tap.call_args_list[2].args == (300, 400)
    ctrl.keyevent.assert_called_once_with(4)

    # Execute shorthand double_tap, drag, swipe.
    ctrl.tap.reset_mock()
    ctrl.swipe.reset_mock()
    res_gestures = ui.ui_act([
        {"double_tap": [220, 330]},
        {"drag": [900, 360, 300, 360]},
        {"swipe": [120, 500, 420, 500]},
    ])
    assert res_gestures.ok is True
    assert ctrl.tap.call_count == 2
    assert ctrl.swipe.call_args_list[0].args == (900, 360, 300, 360)
    assert ctrl.swipe.call_args_list[1].args == (120, 500, 420, 500)

    # Invalid shorthand fails cleanly with BAD_ARGS.
    assert ui.ui_act([{"back": False}]).code == ErrorCode.BAD_ARGS
    assert ui.ui_act([{"tap": [100]}]).code == ErrorCode.BAD_ARGS

    # Smart early-exit wait: {"wait": 8} sleeps in 1.0s chunks, ignores black loading at t=2s,
    # then exits early at t=3s when frame changes >= 4.5 and is NOT black loading!
    sleeps.clear()
    ctrl.screencap_bgr.side_effect = [
        f_start,   # before_frame
        f_black,   # poll at 2.0s (black loading -> MUST NOT exit early!)
        f_loaded,  # poll at 3.0s (bright loaded screen, delta >> 4.5 -> EXIT EARLY!)
    ]
    res_wait = ui.ui_act([{"wait": 8}])
    assert res_wait.ok is True
    assert sleeps == [1.0, 1.0, 1.0]
    wait_log = res_wait.data["actions_executed"][0]
    assert wait_log["type"] == "wait"
    assert wait_log["seconds"] == 8.0
    assert wait_log["waited_seconds"] == 3.0
    assert wait_log["early_exit"] is True

    # Wait clamps up to 12.0s (not 5.0s) when screen stays static.
    sleeps.clear()
    ctrl.screencap_bgr.side_effect = None
    ctrl.screencap_bgr.return_value = f_start
    res_clamp = ui.ui_act([{"wait": 20}])
    assert res_clamp.ok is True
    assert len(sleeps) == 12
    assert sum(sleeps) == pytest.approx(12.0)
    assert res_clamp.data["actions_executed"][0]["seconds"] == 12.0
    assert res_clamp.data["actions_executed"][0]["early_exit"] is False


def test_battle_observe_modal_publishes_marks_to_ui_toolkit(tmp_path: Path) -> None:
    """When battle_observe detects MODAL_OBSTRUCTED, immediate ui_act(click_mark) MUST succeed."""
    from ak_v3.engines.battle_engine import TacticalBattleEngine
    from ak_v3.engines.ui_toolkit import UIToolkit

    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    hud_parser = create_autospec(BattleHUDParser, instance=True)
    guard = _safe_guard_mock()
    mem = create_autospec(MemoryStoreProtocol, instance=True)
    gamedata = _sample_gamedata()
    lock = DeviceLock(tmp_path / "b.lock")

    modal_frame = _frame((22, 24, 28))
    after_frame = _frame((120, 125, 130))
    skip_mark = UIMark(id=9, kind="icon", text="✓", box=(770, 330, 830, 390), cx=800, cy=360)
    modal_obs = _make_obs([skip_mark], ["是否跳过剧情"])
    after_obs = _make_obs([], [])

    ctrl.screencap_bgr.side_effect = [modal_frame, modal_frame, modal_frame, after_frame]
    ctrl.tap.return_value = True
    hud_parser.parse_hud.return_value = BattleHUDState(
        sub_state=BattleSubState.MODAL_OBSTRUCTED, modal_reason="右上角跳过按钮"
    )
    perc.observe.side_effect = [modal_obs, after_obs]
    perc.verify_mark_local.return_value = (True, (800, 360), 0.98)

    ui = UIToolkit(ctrl=ctrl, perception=perc, guard=guard, device_lock=lock, sleep_fn=lambda _: None)
    battle = TacticalBattleEngine(
        ctrl=ctrl,
        perception=perc,
        hud_parser=hud_parser,
        gamedata=gamedata,
        memory=mem,
        guard=guard,
        device_lock=lock,
        sleep_fn=lambda _: None,
        on_overlay_observation=ui.publish_external_observation,
    )

    b_res = battle.battle_observe("TR-6", auto_pause=True)
    assert b_res.ok is True
    assert b_res.data["sub_state"] == BattleSubState.MODAL_OBSTRUCTED.value

    # Immediate click_mark=9 without calling ui_observe first MUST succeed!
    u_res = ui.ui_act([{"type": "click_mark", "mark_id": 9}])
    assert u_res.ok is True
    ctrl.tap.assert_called_once_with(800, 360)


def test_battle_wait_until_end_auto_2x_operator_down_and_instant_stop(tmp_path: Path) -> None:
    from ak_v3.engines.battle_engine import SPEED_BUTTON_XY

    engine, ctrl, perc, hud_parser, _, _ = _make_battle_engine(tmp_path)
    ctrl.screencap_bgr.return_value = _frame((50, 60, 70))
    ctrl.tap.return_value = True
    hud_parser.scan_hand_slots.return_value = []

    # 1. ensure_2x=True taps (1098, 52) once when speed_2x is False, then watches until_end=True cleanly to VICTORY without pausing!
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=10, hp=15, paused=False, speed_2x=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=10, hp=15, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=25, hp=15, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=40, hp=15, paused=False, speed_2x=True, sub_state=BattleSubState.VICTORY),
    ]
    win_res = engine.battle_wait("TR-6", until_end=True, max_seconds=120.0, auto_pause=True, ensure_2x=True)
    assert win_res.ok is True
    assert win_res.data["stop_reason"] == "victory"
    assert win_res.data["until_end"] is True
    assert win_res.data["speed_2x"] is True
    ctrl.tap.assert_called_once_with(*SPEED_BUTTON_XY)
    perc.observe.assert_not_called()

    # 2. until_end=True with deployed operators wakes & pauses ONLY after 2 consecutive hand-count increases!
    ctrl.tap.reset_mock()
    engine._outcome = BattleSubState.NON_BATTLE
    engine._deployed = {"4,3": "芬"}
    slot_a = HandCardSlot(slot="A", index=0, cx=1222, cy=650, box=(1168, 568, 1276, 716), cost=14, affordable=True)
    slot_b = HandCardSlot(slot="B", index=1, cx=1104, cy=650, box=(1050, 568, 1158, 716), cost=9, affordable=True)

    # Simulated time steps: each tick sleeps 0.4s -> hand checked every ~2.0s.
    # Single-tick jitter (len=2 then back to len=1) must NOT trigger; two consecutive checks with len=2 MUST trigger!
    hud_parser.scan_hand_slots.side_effect = [
        [slot_a],          # baseline at start (1 card in hand)
        [slot_a, slot_b],  # ~2.0s check: jitter -> streak=1
        [slot_a],          # ~4.0s check: back to 1 -> streak=0
        [slot_a, slot_b],  # ~6.0s check: increased -> streak=1
        [slot_a, slot_b],  # ~8.0s check: increased again -> streak=2 -> WAKE!
        [slot_a, slot_b],  # post-render scan
    ]
    hud_parser.parse_hud.side_effect = [
        *[BattleHUDState(dp=12, hp=15, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT) for _ in range(21)],
        BattleHUDState(dp=12, hp=15, paused=True, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),
    ]
    down_res = engine.battle_wait("TR-6", until_end=True, max_seconds=30.0, auto_pause=True)
    assert down_res.ok is True
    assert down_res.data["stop_reason"] == "operator_down_or_retreated"
    assert down_res.data["hud"]["paused"] is True
    ctrl.tap.assert_called_once_with(1200, 48)

    # 3. stop_checker interrupts immediately with stop_reason="stopped" and ZERO Pause tap!
    ctrl.tap.reset_mock()
    hud_parser.scan_hand_slots.side_effect = None
    hud_parser.scan_hand_slots.return_value = []
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=12, hp=15, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=13, hp=15, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),
    ]
    checks = iter([False, True])
    engine.set_stop_checker(lambda: next(checks, True))
    stopped_res = engine.battle_wait("TR-6", until_end=True, max_seconds=120.0, auto_pause=True)
    assert stopped_res.ok is True
    assert stopped_res.data["stop_reason"] == "stopped"
    ctrl.tap.assert_not_called()


def test_prts_search_newbie_box_prioritizes_multi_op_blocks_e2_support_and_tracks_failures(tmp_path: Path) -> None:
    from ak_v3.brain.memory import CoalaMemory

    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    mem = CoalaMemory(tmp_path / "mem")
    guard = SafetyGuard(tmp_path / "guard.json")
    gamedata = _sample_gamedata()
    lock = DeviceLock(tmp_path / "dev.lock")

    # Realistic E0 newbie account Box (all elite=0, low levels).
    newbie_box = [
        {"name": "阿米娅", "own": True, "elite": 0, "level": 22},
        {"name": "白面鸮", "own": True, "elite": 0, "level": 10},
        {"name": "角峰", "own": True, "elite": 0, "level": 10},
        {"name": "安德切尔", "own": True, "elite": 0, "level": 10},
        {"name": "芬", "own": True, "elite": 0, "level": 1},
        {"name": "黑角", "own": True, "elite": 0, "level": 1},
        {"name": "12F", "own": True, "elite": 0, "level": 1},
        {"name": "巡林者", "own": True, "elite": 0, "level": 1},
        {"name": "芙蓉", "own": True, "elite": 0, "level": 1},
        {"name": "炎熔", "own": True, "elite": 0, "level": 1},
        {"name": "杜林", "own": True, "elite": 0, "level": 1},
        {"name": "杰西卡", "own": True, "elite": 0, "level": 1},
        {"name": "翎羽", "own": True, "elite": 0, "level": 1},
    ]
    mem.save_box(newbie_box)

    toolkit = MaaToolkit(ctrl, runner, mem, guard, gamedata, lock, maa_config_dir=tmp_path / "maa_cfg")

    seen_fetch_limits: list[int] = []
    prts_items = [
        # High-view 1-op E2-level support job (must get support_eligible=False!)
        {
            "id": 95556, "views": 1014, "rating_ratio": 0.98,
            "content": json.dumps({
                "stage_name": "main_00-09",
                "opers": [{"name": "娜仁图亚", "skill": 1, "requirements": {"skill_level": 10}}],
                "doc": {"title": "0-9 单核轻松", "details": "娜仁图亚单核"},
            }),
        },
        # Skill 3 single-op support (requires E2 -> blocked for E0 box!)
        {
            "id": 24811, "views": 800, "rating_ratio": 0.95,
            "content": json.dumps({
                "stage_name": "main_00-09",
                "opers": [{"name": "令", "skill": 3}],
                "doc": {"title": "0-9 令单核"},
            }),
        },
        # 3-op stealth high-stat job (owned, 0 missing, no requirements field -> must flag risky_low_op!)
        {
            "id": 48646, "views": 840, "rating_ratio": 0.99,
            "content": json.dumps({
                "stage_name": "main_00-09",
                "opers": [{"name": "12F", "skill": 1}, {"name": "芬", "skill": 1}, {"name": "黑角", "skill": 1}],
                "doc": {"title": "0-9 三人作业"},
            }),
        },
        # E2 Amiya requirement on an 8-op job -> must flag unmet_requirement!
        {
            "id": 102254, "views": 500, "rating_ratio": 0.90,
            "content": json.dumps({
                "stage_name": "main_00-09",
                "opers": [
                    {"name": "阿米娅", "requirements": {"elite": 2, "level": 40}},
                    {"name": "芬", "skill": 1}, {"name": "芙蓉", "skill": 1}, {"name": "翎羽", "skill": 1},
                    {"name": "巡林者", "skill": 1}, {"name": "黑角", "skill": 1}, {"name": "杜林", "skill": 1}, {"name": "12F", "skill": 1},
                ],
                "doc": {"title": "0-9"},
            }),
        },
        # 6-op newbie team (all E0 Lv1 friendly -> recommended)
        {
            "id": 93845, "views": 728, "rating_ratio": 0.96,
            "content": json.dumps({
                "stage_name": "main_00-09",
                "opers": [
                    {"name": "芬", "skill": 1}, {"name": "阿米娅", "skill": 1}, {"name": "炎熔", "skill": 1},
                    {"name": "杜林", "skill": 1}, {"name": "黑角", "skill": 1}, {"name": "12F", "skill": 1},
                ],
                "doc": {"title": "0-9 低配作业"},
            }),
        },
        # 10-op full beginner team (9 opers + 1 group -> highest tolerance, recommended #1!)
        {
            "id": 22274, "views": 1679, "rating_ratio": 0.94,
            "content": json.dumps({
                "stage_name": "main_00-09",
                "opers": [
                    {"name": "阿米娅", "skill": 1}, {"name": "黑角", "skill": 1}, {"name": "巡林者", "skill": 1},
                    {"name": "芙蓉", "skill": 1}, {"name": "安德切尔", "skill": 1}, {"name": "杰西卡", "skill": 1},
                    {"name": "翎羽", "skill": 1}, {"name": "杜林", "skill": 1}, {"name": "12F", "skill": 1},
                ],
                "groups": [{"name": "任一干员", "opers": [{"name": "白面鸮"}, {"name": "芬"}]}],
                "doc": {"title": "0-9 新手低星"},
            }),
        },
    ]

    def fake_query(stage_id: str, fetch_limit: int) -> list[dict[str, Any]]:
        seen_fetch_limits.append(fetch_limit)
        return prts_items

    toolkit._query_prts = fake_query  # type: ignore[method-assign]

    res = toolkit.prts_search("0-9", limit=6)
    assert res.ok is True
    assert seen_fetch_limits[0] >= 30
    assert res.data["box_profile"]["max_elite"] == 0
    assert res.data["box_profile"]["is_low_level_account"] is True

    by_id = {c["id"]: c for c in res.data["candidates"]}
    ordered_ids = [c["id"] for c in res.data["candidates"]]
    # Top candidates MUST be multi-op E0-friendly jobs (22274, 93845) BEFORE 48646!
    assert ordered_ids[:2] == [22274, 93845]
    assert by_id[22274]["fit_label"] == "recommended"
    assert by_id[93845]["fit_label"] == "recommended"
    assert by_id[48646]["fit_label"] == "risky_low_op"
    assert by_id[102254]["fit_label"] == "unmet_requirement"
    assert by_id[95556]["support_eligible"] is False
    assert by_id[24811]["support_eligible"] is False

    # Simulate combat failure of prts://22274 -> recorded under current Box fingerprint & sunk in prts_search!
    runner.run_cli.return_value = (1, "SubTaskError BattleProcessTask CopilotFailed", "作战失败 CopilotFailed")
    fail_res = toolkit.maa_copilot("prts://22274")
    assert fail_res.ok is False

    res_after_fail = toolkit.prts_search("0-9", limit=6)
    after_ids = [c["id"] for c in res_after_fail.data["candidates"]]
    assert after_ids[0] == 93845
    assert [c for c in res_after_fail.data["candidates"] if c["id"] == 22274][0]["failed_recently"] is True

    # Once player levels up operators (Box fingerprint changes), prts://22274 is automatically unblocked!
    upgraded_box = [dict(row, level=25) if row["name"] in ("芬", "黑角") else row for row in newbie_box]
    mem.save_box(upgraded_box)
    res_after_upgrade = toolkit.prts_search("0-9", limit=6)
    upgraded_22274 = [c for c in res_after_upgrade.data["candidates"] if c["id"] == 22274][0]
    assert upgraded_22274["failed_recently"] is False
    assert res_after_upgrade.data["candidates"][0]["id"] == 22274


def test_battle_deploy_rejects_unbuildable_and_explains_pause_and_role_on_bounce(tmp_path: Path) -> None:
    engine, ctrl, _, hud_parser, _, _ = _make_battle_engine(tmp_path)
    geom = _sample_gamedata().get_stage_geometry("TR-6")
    assert geom is not None

    unbuildable = next(t for t in geom.tiles.values() if t.buildable_type == 0)
    unbuildable_res = engine.battle_deploy("TR-6", card_slot="A", tile=[unbuildable.col, unbuildable.row], direction="left")
    assert unbuildable_res.ok is False
    assert unbuildable_res.code == ErrorCode.BAD_ARGS
    assert unbuildable_res.data["buildable_type"] == 0
    assert unbuildable_res.data["tile_role"] == unbuildable.role
    ctrl.swipe.assert_not_called()

    ranged_tile = next(t for t in geom.tiles.values() if t.buildable_type != 0 and t.role == "ranged")
    slot_a = HandCardSlot(slot="A", index=0, cx=1222, cy=650, box=(1168, 568, 1276, 716), cost=9, affordable=True)
    hud_parser.scan_hand_slots.return_value = [slot_a]
    ctrl.swipe.return_value = True
    ctrl.screencap_bgr.return_value = _frame((55, 55, 55))
    hud_parser.parse_hud.return_value = BattleHUDState(
        dp=15, hp=15, paused=True, sub_state=BattleSubState.FREE_COMBAT
    )

    bounced = engine.battle_deploy("TR-6", card_slot="A", tile=[ranged_tile.col, ranged_tile.row], direction="left")
    assert bounced.ok is False
    assert bounced.code == ErrorCode.VERIFICATION_FAILED
    assert bounced.data["tile_role"] == "ranged"
    assert bounced.data["paused"] is True
    assert "ranged" in bounced.hint
    assert "支持在暂停态(PAUSE)直接部署干员" in bounced.hint


def test_maa_copilot_auto_skips_in_battle_story_cutscene_for_maa(tmp_path: Path) -> None:
    import cv2

    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    memory = create_autospec(MemoryStoreProtocol, instance=True)
    memory.is_stage_3star_cleared.return_value = False
    guard = _safe_guard_mock()
    gamedata = _sample_gamedata()
    lock = DeviceLock(tmp_path / "dev.lock")

    local_job = tmp_path / "job_09.json"
    local_job.write_text(json.dumps({"stage_name": "main_00-09", "actions": []}), encoding="utf-8")

    # 1. OCR path: detects "跳过" in top-right ROI (2 consecutive ticks), taps (1184, 53),
    # then detects "是否跳过剧情" in confirm banner ROI and taps (795, 485) -> unlocks runner!
    taps: list[tuple[int, int]] = []
    confirmed_evt = threading.Event()
    phase = {"confirm_open": False}

    def fake_tap(x: int, y: int) -> bool:
        taps.append((x, y))
        if (x, y) == (1184, 53):
            phase["confirm_open"] = True
        elif (x, y) == (795, 485):
            confirmed_evt.set()
        return True

    ctrl.tap.side_effect = fake_tap
    ctrl.screencap_bgr.return_value = _frame((40, 40, 40))

    mock_ocr = MagicMock()
    mock_ocr.ready = True

    def fake_ocr(crop: np.ndarray) -> tuple[str, float]:
        # _SKIP_BTN_ROI has height 84, width 180; _SKIP_CONFIRM_BANNER_ROI has width 720.
        if crop.shape[1] < 300 and not phase["confirm_open"]:
            return ("跳过", 0.92)
        if crop.shape[1] >= 300 and phase["confirm_open"]:
            return ("是否跳过剧情", 0.90)
        return ("", 0.0)

    mock_ocr.recognize_crop.side_effect = fake_ocr

    def fake_run_cli(args: list[str], timeout_s: int = 600) -> tuple[int, str, str]:
        assert confirmed_evt.wait(timeout=2.5), f"expected confirm tap, got taps={taps}"
        return (0, "AllTasksCompleted", "")

    runner.run_cli.side_effect = fake_run_cli

    toolkit = MaaToolkit(
        ctrl, runner, memory, guard, gamedata, lock,
        maa_config_dir=tmp_path / "maa_cfg",
        ocr=mock_ocr,
        skip_poll_interval_s=0.02,
        skip_confirm_wait_s=0.02,
        skip_cooldown_s=0.02,
    )
    res = toolkit.maa_copilot(str(local_job))
    assert res.ok is True
    assert res.data["auto_skipped_cutscenes"] >= 1
    assert (1184, 53) in taps
    assert (795, 485) in taps

    # 2. OpenCV template-match path (without OCR): detects SkipThePreBattlePlot.png cleanly!
    res_dir = tmp_path / "res"
    plot_dir = res_dir / "template" / "Battle" / "Plot"
    plot_dir.mkdir(parents=True, exist_ok=True)
    # Build textured non-constant BGR template so TM_CCOEFF_NORMED scores ~1.0 cleanly.
    tpl_btn = np.zeros((24, 72, 3), dtype=np.uint8)
    tpl_btn[:, :36] = (230, 230, 230)
    tpl_btn[6:18, 42:64] = (30, 200, 250)
    cv2.imwrite(str(plot_dir / "SkipThePreBattlePlot.png"), tpl_btn)

    frame_with_tpl = _frame((30, 30, 30))
    # Place template inside _SKIP_BTN_ROI=(1085, 8, 1265, 92) at (1140, 38) -> center (1176, 50)
    frame_with_tpl[38 : 38 + 24, 1140 : 1140 + 72] = tpl_btn
    toolkit_tpl = MaaToolkit(
        ctrl, runner, memory, guard, gamedata, lock,
        maa_config_dir=tmp_path / "maa_cfg2",
        maa_resource_dir=res_dir,
    )
    detected_xy = toolkit_tpl._detect_skip_button(frame_with_tpl)
    assert detected_xy == (1176, 50)


def test_maa_copilot_story_watcher_taps_without_deadlock_on_real_device_controller(tmp_path: Path) -> None:
    import struct
    import subprocess
    from ak_v3.device.controller import DeviceController

    lock = DeviceLock(tmp_path / "real_dev.lock")
    adb_commands: list[list[str]] = []
    confirmed_evt = threading.Event()
    phase = {"confirm_open": False}
    raw_screencap = struct.pack("<III", SCREEN_WIDTH, SCREEN_HEIGHT, 1) + (
        b"\x28\x28\x28\xff" * (SCREEN_WIDTH * SCREEN_HEIGHT)
    )

    def fake_adb(cmd: list[str], capture_output: bool = True, timeout: float = 10.0) -> subprocess.CompletedProcess[bytes]:
        adb_commands.append(list(cmd))
        if "screencap" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=raw_screencap, stderr=b"")
        if "tap" in cmd:
            tx, ty = int(cmd[-2]), int(cmd[-1])
            if (tx, ty) == (1184, 53):
                phase["confirm_open"] = True
            elif (tx, ty) == (795, 485):
                confirmed_evt.set()
            return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    ctrl = DeviceController(adb_target="redroid:5555", device_lock=lock, lock_timeout_s=0.1, runner=fake_adb)
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    memory = create_autospec(MemoryStoreProtocol, instance=True)
    memory.is_stage_3star_cleared.return_value = False
    guard = _safe_guard_mock()
    gamedata = _sample_gamedata()

    mock_ocr = MagicMock()
    mock_ocr.ready = True
    mock_ocr.recognize_crop.side_effect = lambda crop: (
        ("跳过", 0.94)
        if crop.shape[1] < 300 and not phase["confirm_open"]
        else (("是否跳过剧情", 0.91) if crop.shape[1] >= 300 and phase["confirm_open"] else ("", 0.0))
    )

    def wait_for_taps(args: list[str], timeout_s: int = 600) -> tuple[int, str, str]:
        assert lock.held_by_current_thread() is True
        assert confirmed_evt.wait(timeout=3.0), f"child watcher failed under DeviceLock; adb_commands={adb_commands}"
        return (0, "AllTasksCompleted", "")

    runner.run_cli.side_effect = wait_for_taps

    local_job = tmp_path / "job_real_lock.json"
    local_job.write_text(json.dumps({"stage_name": "main_00-09", "actions": []}), encoding="utf-8")

    toolkit = MaaToolkit(
        ctrl, runner, memory, guard, gamedata, lock,
        maa_config_dir=tmp_path / "maa_cfg_real",
        ocr=mock_ocr,
        skip_poll_interval_s=0.02,
        skip_confirm_wait_s=0.02,
        skip_cooldown_s=0.02,
    )
    res = toolkit.maa_copilot(str(local_job))
    assert res.ok is True
    assert res.data["auto_skipped_cutscenes"] >= 1
    tap_cmds = [cmd[-2:] for cmd in adb_commands if "tap" in cmd]
    assert ["1184", "53"] in tap_cmds
    assert ["795", "485"] in tap_cmds


def test_gamedata_alias_campaign_frontier_daily_prereq_and_victory_recording(tmp_path: Path) -> None:
    from ak_v3.brain.memory import CoalaMemory

    gd = _sample_gamedata()
    assert gd.lookup_stage("tr7")["code"] == "TR-7"
    assert gd.lookup_stage("TR07")["code"] == "TR-7"
    assert gd.resolve_stage_code("tr7") == "TR-7"

    adj = gd.adjacent_main_stages("0-10")
    assert adj["prev"]["code"] == "TR-7"
    assert adj["next"]["code"] == "0-11"

    frontier = gd.campaign_frontier(["0-8", "0-9"], limit=3)
    assert [s["code"] for s in frontier] == ["TR-7", "0-10", "0-11"]

    # MaaToolkit.maa_daily rejects tutorial stage and locked stage ahead of uncleared prerequisite!
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    mem = CoalaMemory(tmp_path / "mem")
    mem.record_cleared_stage("0-8", stars=3)
    mem.record_cleared_stage("0-9", stars=3)
    guard = SafetyGuard(tmp_path / "guard.json")
    lock = DeviceLock(tmp_path / "dev.lock")
    toolkit = MaaToolkit(ctrl, runner, mem, guard, gd, lock, maa_config_dir=tmp_path / "maa_cfg")

    tut_err = toolkit.maa_daily(["fight"], fight_stage="tr7")
    assert tut_err.ok is False and tut_err.code == ErrorCode.BAD_ARGS
    assert "教学关" in tut_err.error

    locked_err = toolkit.maa_daily(["fight"], fight_stage="0-10")
    assert locked_err.ok is False and locked_err.code == ErrorCode.BAD_ARGS
    assert "TR-7" in locked_err.error and "TR-7" in locked_err.hint
    runner.run_cli.assert_not_called()

    # TacticalBattleEngine auto-records victory + advances current_main_stage cleanly.
    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    perc.observe.return_value = _make_obs([], ["行动完成"])
    hud_parser = create_autospec(BattleHUDParser, instance=True)
    ctrl.screencap_bgr.return_value = _frame((70, 70, 70))
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=10, hp=3, paused=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=15, hp=3, paused=False, sub_state=BattleSubState.VICTORY),
    ]
    engine = TacticalBattleEngine(ctrl, perc, hud_parser, gd, mem, guard, DeviceLock(tmp_path / "b.lock"), sleep_fn=lambda _: None)
    win = engine.battle_wait("TR-6", until_end=True, max_seconds=5.0)
    assert win.ok is True and win.data["stop_reason"] == "victory"
    assert mem.is_stage_3star_cleared("TR-6") is True
    assert mem.get_snapshot().current_main_stage == "0-8"


def test_dafeiyu_nav_tasks_json_and_backend_custom_operprogress_autonav(tmp_path: Path) -> None:
    nav_json_path = REPO_ROOT / "ak_v3" / "maa_nav_tasks" / "resource" / "tasks" / "dafeiyu_nav.json"
    assert nav_json_path.is_file()
    raw_text = nav_json_path.read_text(encoding="utf-8")
    nav_doc = json.loads(raw_text)
    for required_task in (
        "Dafeiyu@GoHome",
        "Dafeiyu@GoTerminal",
        "Dafeiyu@GoOperBox",
        "Dafeiyu@GoInfrast",
        "Dafeiyu@GoRecruit",
        "Dafeiyu@GoDepot",
        "Dafeiyu@GoMission",
    ):
        assert required_task in nav_doc
    for stop_task in (
        "Dafeiyu@TerminalStop",
        "Dafeiyu@OperBoxStop",
        "Dafeiyu@OperBoxStopCollapsed",
        "Dafeiyu@InfrastStop",
        "Dafeiyu@DepotStop",
        "Dafeiyu@DepotStop2",
        "Dafeiyu@MissionStop",
        "Dafeiyu@MissionStop2",
    ):
        assert nav_doc[stop_task].get("template"), f"{stop_task} must specify explicit template"
    for forbidden in ("Gacha", "Mall", "Store", "Shop", "Recharge"):
        assert forbidden.lower() not in raw_text.lower()

    class _IncrementalAsst(_FakeAsst):
        loaded_incremental: list[Path | None] = []

        @classmethod
        def load(cls, path: Path, incremental_path: Path | None = None) -> bool:  # type: ignore[override]
            cls.loaded_incremental.append(incremental_path)
            return True

    _FakeAsst.instances.clear()
    _IncrementalAsst.loaded_incremental.clear()
    _FakeAsst.load_should_fail = False
    _FakeAsst.connect_should_fail = False
    _FakeAsst.block_until_stop = False

    fallback = create_autospec(MaaRunnerProtocol, instance=True)
    fallback.run_cli.return_value = (0, "fallback_ok", "")
    config_dir = tmp_path / "config"
    cache_dir = tmp_path / "prts_cache"
    backend = PersistentMaaCoreBackend(
        maa_data_dir=tmp_path / "data",
        maa_config_dir=config_dir,
        prts_cache_dir=cache_dir,
        adb_address="redroid:5555",
        fallback=fallback,
        asst_factory=_IncrementalAsst,
    )
    assert _IncrementalAsst.loaded_incremental == []

    # Custom & OperProgress TOML tasks execute natively and pass incremental_path!
    tasks_dir = config_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    (tasks_dir / "nav_test.toml").write_text(
        '[[tasks]]\ntype = "Custom"\n[tasks.params]\ntask_names = ["Dafeiyu@GoHome"]\n',
        encoding="utf-8",
    )
    rc_nav, _, _ = backend.run_cli(["run", "nav_test", "--batch"], timeout_s=30)
    assert rc_nav == 0
    assert _IncrementalAsst.loaded_incremental and _IncrementalAsst.loaded_incremental[0] == backend.incremental_resource_dir
    assert _FakeAsst.instances[-1].tasks[-1] == ("Custom", {"task_names": ["Dafeiyu@GoHome"]})

    (tasks_dir / "train_test.toml").write_text(
        '[[tasks]]\ntype = "OperProgress"\n[tasks.params]\nenable = true\nplans = [{"name" = "芬", "role" = "Pioneer", "elite" = 1}]\n',
        encoding="utf-8",
    )
    rc_train, _, _ = backend.run_cli(["run", "train_test", "--batch"], timeout_s=30)
    assert rc_train == 0
    assert _FakeAsst.instances[-1].tasks[-1][0] == "OperProgress"
    assert _FakeAsst.instances[-1].tasks[-1][1]["plans"] == [{"name": "芬", "role": "Pioneer", "elite": 1}]

    # --auto-nav uses copilot_list natively, and is stripped on CLI fallback!
    local_job = tmp_path / "job_nav.json"
    local_job.write_text(json.dumps({"stage_name": "main_00-10", "actions": []}), encoding="utf-8")
    rc_auto, _, _ = backend.run_cli(["copilot", str(local_job), "--batch", "--formation", "--auto-nav"], timeout_s=30)
    assert rc_auto == 0
    task_name, params = _FakeAsst.instances[-1].tasks[-1]
    assert task_name == "Copilot"
    assert params["copilot_list"] == [{"filename": str(local_job.resolve()), "is_raid": False}]
    assert "filename" not in params

    rc_fb, _, _ = backend.run_cli(["copilot", "prts://999999", "--batch", "--auto-nav"], timeout_s=30)
    assert rc_fb == 0
    assert "--auto-nav" not in fallback.run_cli.call_args[0][0]


def test_maa_toolkit_navigate_train_operator_and_copilot_auto_nav(tmp_path: Path) -> None:
    from ak_v3.brain.memory import CoalaMemory

    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    ctrl.tap.return_value = True
    ctrl.swipe.return_value = True
    ctrl.screencap_bgr.return_value = _frame((50, 60, 70))

    runner = create_autospec(MaaRunnerProtocol, instance=True)
    runner.run_cli.return_value = (0, "AllTasksCompleted", "")
    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    observed_hooks: list[int] = []
    mem = CoalaMemory(tmp_path / "mem")
    mem.record_cleared_stage("0-8", stars=3)
    mem.record_cleared_stage("0-9", stars=3)
    mem.save_box([{"name": "芬", "own": True, "elite": 0, "level": 10}])

    guard = _safe_guard_mock()
    gd = _sample_gamedata()
    lock = DeviceLock(tmp_path / "dev.lock")
    toolkit = MaaToolkit(
        ctrl,
        runner,
        mem,
        guard,
        gd,
        lock,
        maa_config_dir=tmp_path / "maa_cfg",
        perception=perc,
        on_observation=lambda obs, frame: observed_hooks.append(len(obs.marks)),
        sleep_fn=lambda _: None,
    )

    # 1. Forbidden gacha/store target blocked cleanly.
    perc.observe.return_value = _make_obs([], ["首页"])
    for bad_target in ("gacha", "store", "mall"):
        blocked = toolkit.maa_navigate(bad_target)
        assert blocked.ok is False and blocked.code == ErrorCode.SAFETY_BLOCKED

    # 2. Direct page navigation fires Custom task + captures snapshot + fires on_observation.
    def _verify_custom_run(args: list[str], timeout_s: int = 600) -> tuple[int, str, str]:
        toml_file = tmp_path / "maa_cfg" / "tasks" / f"{args[1]}.toml"
        content = toml_file.read_text(encoding="utf-8")
        assert 'type = "Custom"' in content
        assert "Dafeiyu@GoHome" in content
        return 0, "AllTasksCompleted", ""

    runner.run_cli.side_effect = _verify_custom_run
    nav_home = toolkit.maa_navigate("home")
    assert nav_home.ok is True
    assert nav_home.data["task_names"] == ["Dafeiyu@GoHome"]
    assert nav_home.image_b64 is not None
    assert observed_hooks

    # 3. Episode 0 navigation emits TWO sequential [[tasks]] blocks (GoTerminal then Episode0).
    def _verify_ep_run(args: list[str], timeout_s: int = 600) -> tuple[int, str, str]:
        import tomllib

        toml_file = tmp_path / "maa_cfg" / "tasks" / f"{args[1]}.toml"
        doc = tomllib.loads(toml_file.read_text(encoding="utf-8"))
        assert [t["params"]["task_names"] for t in doc["tasks"]] == [["Dafeiyu@GoTerminal"], ["Episode0"]]
        return 0, "AllTasksCompleted", ""

    runner.run_cli.side_effect = _verify_ep_run
    nav_ep = toolkit.maa_navigate("episode", episode=0)
    assert nav_ep.ok is True and nav_ep.data["episode"] == 0

    # 4. Stage navigation rejects locked 0-10 when TR-7 isn't cleared yet!
    runner.run_cli.side_effect = None
    locked_stage = toolkit.maa_navigate("stage", stage="0-10")
    assert locked_stage.ok is False and locked_stage.code == ErrorCode.BAD_ARGS
    assert "TR-7" in locked_stage.error

    # 5. Stage navigation for TR-7 navigates to Episode0, swipes map, matches exact TR-7 mark, taps, and checks 开始行动!
    mark_other = UIMark(id=1, kind="text", text="0-9", box=(200, 300, 260, 340), cx=230, cy=320)
    mark_tr7 = UIMark(id=2, kind="text", text="TR-7", box=(600, 300, 680, 340), cx=640, cy=320)
    perc.observe.side_effect = [
        _make_obs([], ["首页"]),             # already-on-map fast-path pre-check -> not visible
        _make_obs([mark_other], ["0-9"]),    # before swipe
        _make_obs([mark_tr7], ["TR-7"]),     # after swipe 1
        _make_obs([], ["开始行动"]),           # post-tap detail check
        _make_obs([], ["开始行动", "TR-7"]),  # _post_nav_snapshot
    ]
    nav_tr7 = toolkit.maa_navigate("stage", stage="tr7")
    assert nav_tr7.ok is True
    assert nav_tr7.data["stage"] == "TR-7"
    assert nav_tr7.data["nav_status"] == "opened_stage_detail"
    ctrl.swipe.assert_called()
    ctrl.tap.assert_any_call(640, 320, acquire_lock=False)

    # 6. maa_copilot NEVER appends --auto-nav (prevents 200s Home-screen stall); instead runs
    # deterministic pre-navigation when not on stage detail, skips when 开始行动 is visible, and
    # fails fast when prerequisite is locked (e.g. 0-10 before TR-7).
    perc.observe.side_effect = None
    perc.observe.return_value = _make_obs([], ["首页"])
    job_10 = tmp_path / "job_10.json"
    job_10.write_text(json.dumps({"stage_name": "main_00-10", "actions": []}), encoding="utf-8")
    runner.run_cli.reset_mock()
    runner.run_cli.side_effect = None
    locked_copilot = toolkit.maa_copilot(str(job_10), auto_navigate=True)
    assert locked_copilot.ok is False and locked_copilot.code == ErrorCode.BAD_ARGS
    assert "TR-7" in locked_copilot.error
    runner.run_cli.assert_not_called()

    # From Home screen (no 开始行动), maa_copilot pre-navigates to 0-9 then invokes copilot without --auto-nav!
    mark_09 = UIMark(id=1, kind="text", text="0-9", box=(500, 300, 560, 340), cx=530, cy=320)
    perc.observe.side_effect = [
        _make_obs([], ["首页"]),         # initial check -> not on stage detail
        _make_obs([], ["首页"]),         # already-on-map fast-path pre-check -> not visible
        _make_obs([mark_09], ["0-9"]),    # _find_and_tap_stage_on_map scan
        _make_obs([], ["开始行动"]),       # _frame_has_start_action post-tap
    ]
    recorded_cmds: list[list[str]] = []

    def _copilot_with_prenav(args: list[str], timeout_s: int = 600) -> tuple[int, str, str]:
        recorded_cmds.append(list(args))
        return 0, "AllTasksCompleted", ""

    runner.run_cli.side_effect = _copilot_with_prenav
    job_09 = tmp_path / "job_09.json"
    job_09.write_text(json.dumps({"stage_name": "main_00-09", "actions": []}), encoding="utf-8")
    res_auto = toolkit.maa_copilot(str(job_09), force_replay=True, auto_navigate=True)
    assert res_auto.ok is True and res_auto.data["auto_navigate"] is True
    assert len(recorded_cmds) == 2
    assert recorded_cmds[0][0] == "run" and recorded_cmds[1][0] == "copilot"
    assert "--auto-nav" not in recorded_cmds[1]

    # When already on stage detail (开始行动 visible), skips pre-nav and runs copilot directly!
    recorded_cmds.clear()
    perc.observe.side_effect = None
    perc.observe.return_value = _make_obs([], ["开始行动"])
    res_direct = toolkit.maa_copilot(str(job_09), force_replay=True, auto_navigate=True)
    assert res_direct.ok is True and res_direct.data["auto_navigate"] is True
    assert len(recorded_cmds) == 1 and recorded_cmds[0][0] == "copilot"
    assert "--auto-nav" not in recorded_cmds[0]

    res_no_auto = toolkit.maa_copilot(str(job_09), force_replay=True, auto_navigate=False)
    assert res_no_auto.ok is True and res_no_auto.data["auto_navigate"] is False
    assert "--auto-nav" not in runner.run_cli.call_args[0][0]

    job_tr7 = tmp_path / "job_tr7.json"
    job_tr7.write_text(json.dumps({"stage_name": "tr_07", "actions": []}), encoding="utf-8")
    res_tr7 = toolkit.maa_copilot(str(job_tr7), auto_navigate=True)
    assert res_tr7.ok is True and res_tr7.data["auto_navigate"] is False
    assert "--auto-nav" not in runner.run_cli.call_args[0][0]

    # 7. maa_train_operator validates operator, Box, role, targets, and emits valid OperProgress TOML.
    def _verify_train_run(args: list[str], timeout_s: int = 600) -> tuple[int, str, str]:
        import tomllib

        toml_file = tmp_path / "maa_cfg" / "tasks" / f"{args[1]}.toml"
        doc = tomllib.loads(toml_file.read_text(encoding="utf-8"))
        assert doc["tasks"][0]["type"] == "OperProgress"
        assert doc["tasks"][0]["params"]["plans"] == [
            {"name": "芬", "role": "Pioneer", "elite": 1, "skill_level": 4}
        ]
        return 0, "AllTasksCompleted", ""

    runner.run_cli.side_effect = _verify_train_run
    train_ok = toolkit.maa_train_operator("芬", target_elite=1, target_skill_level=4)
    assert train_ok.ok is True
    assert train_ok.data["role"] == "Pioneer"
    assert train_ok.data["plan"] == {"name": "芬", "role": "Pioneer", "elite": 1, "skill_level": 4}

    missing_box = toolkit.maa_train_operator("银灰", target_elite=1)
    assert missing_box.ok is False and missing_box.code == ErrorCode.BAD_ARGS
    bad_target = toolkit.maa_train_operator("芬")
    assert bad_target.ok is False and bad_target.code == ErrorCode.BAD_ARGS


def test_battle_engine_stage_brief_and_placement_guard(tmp_path: Path) -> None:
    engine, ctrl, perc, hud_parser, _, _ = _make_battle_engine(tmp_path)
    geom = _sample_gamedata().get_stage_geometry("TR-6")
    assert geom is not None
    # Locate one melee-only tile (buildable_type==1) and one ranged-only tile (buildable_type==2).
    melee_tile = next(t for t in geom.tiles.values() if t.buildable_type == 1)
    ranged_tile = next(t for t in geom.tiles.values() if t.buildable_type == 2)

    ctrl.screencap_bgr.return_value = _frame((50, 60, 70))
    hud_parser.parse_hud.return_value = BattleHUDState(
        dp=30, hp=3, enemies_left=5, enemies_total=5, paused=True, sub_state=BattleSubState.FREE_COMBAT
    )
    slot_a = HandCardSlot(
        slot="A", index=0, cx=1222, cy=650, box=(1165, 586, 1279, 718),
        cost=18, affordable=True, profession="近卫", placement="melee",
    )
    slot_b = HandCardSlot(
        slot="B", index=1, cx=1104, cy=650, box=(1047, 586, 1161, 718),
        cost=11, affordable=True, profession="狙击", placement="ranged",
    )
    hud_parser.scan_hand_slots.return_value = [slot_a, slot_b]

    obs = engine.battle_observe("TR-6", auto_pause=True)
    assert obs.ok is True
    assert "stage_brief" in obs.data
    assert obs.data["stage_brief"]["code"] == "TR-6"
    assert obs.data["stage_brief"]["melee_tiles"] >= 1

    # HandCardSlot placement mismatch must reject BEFORE dragging!
    bad_melee_on_ranged = engine.battle_deploy("TR-6", card_slot="A", tile=[ranged_tile.col, ranged_tile.row], direction="right")
    assert bad_melee_on_ranged.ok is False and bad_melee_on_ranged.code == ErrorCode.BAD_ARGS
    assert "高台(ranged)" in bad_melee_on_ranged.error
    ctrl.swipe.assert_not_called()

    bad_ranged_on_melee = engine.battle_deploy("TR-6", card_slot="B", tile=[melee_tile.col, melee_tile.row], direction="right")
    assert bad_ranged_on_melee.ok is False and bad_ranged_on_melee.code == ErrorCode.BAD_ARGS
    assert "地面(melee)" in bad_ranged_on_melee.error
    ctrl.swipe.assert_not_called()

    # Named operator lookup mismatch also rejects before dragging!
    bad_named = engine.battle_deploy("TR-6", card_slot="B", operator_name="玫兰莎", tile=[ranged_tile.col, ranged_tile.row], direction="right")
    assert bad_named.ok is False and bad_named.code == ErrorCode.BAD_ARGS
    assert "玫兰莎" in bad_named.error
    ctrl.swipe.assert_not_called()


def test_battle_toggle_pause_retries_once_and_emits_skip_hint(tmp_path: Path) -> None:
    engine, ctrl, perc, hud_parser, _, _ = _make_battle_engine(tmp_path)
    ctrl.tap.return_value = True
    ctrl.screencap_bgr.return_value = _frame((50, 60, 70))

    # First tap misses pause -> retries once -> 2nd attempt hits paused=True!
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=10, hp=1, paused=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=10, hp=1, paused=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=10, hp=1, paused=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=10, hp=1, paused=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=10, hp=1, paused=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=10, hp=1, paused=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=10, hp=1, paused=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=11, hp=1, paused=True, sub_state=BattleSubState.FREE_COMBAT),
    ]
    ok, _, paused_hud = engine._toggle_pause_verified(want_paused=True)
    assert ok is True and paused_hud is not None and paused_hud.paused is True
    assert ctrl.tap.call_count == 2

    # When modal_reason includes 跳过, battle_observe returns explicit skip hint.
    hud_parser.parse_hud.side_effect = None
    hud_parser.parse_hud.return_value = BattleHUDState(
        dp=36, hp=1, paused=False, sub_state=BattleSubState.MODAL_OBSTRUCTED, modal_reason="右上角存在跳过剧情/教学按钮 (跳过)"
    )
    perc.observe.return_value = _make_obs([], ["跳过"])
    skip_obs = engine.battle_observe("TR-6", auto_pause=True)
    assert skip_obs.ok is True and "1184, 53" in skip_obs.hint


def test_expanded_maacore_backend_and_maa_toolkit_suite(tmp_path: Path) -> None:
    from ak_v3.brain.memory import CoalaMemory

    _FakeAsst.instances.clear()
    _FakeAsst.load_should_fail = False
    _FakeAsst.connect_should_fail = False
    _FakeAsst.block_until_stop = False

    class _OptionAsst(_FakeAsst):
        options_set: list[tuple[int, str]] = []

        def set_instance_option(self, opt: int, val: str) -> bool:
            self.options_set.append((opt, val))
            return True

    _OptionAsst.options_set.clear()
    fallback = create_autospec(MaaRunnerProtocol, instance=True)
    fallback.run_cli.return_value = (0, "fallback", "")
    config_dir = tmp_path / "cfg"
    cache_dir = tmp_path / "prts"
    backend = PersistentMaaCoreBackend(
        maa_data_dir=tmp_path / "data",
        maa_config_dir=config_dir,
        prts_cache_dir=cache_dir,
        adb_address="redroid:5555",
        fallback=fallback,
        asst_factory=_OptionAsst,
        prts_fetcher=lambda pid: {
            "data": {
                "content": json.dumps({
                    "type": "SSS",
                    "stage_name": "玉门市集",
                    "stages": [{"stageName": "LT-1"}],
                    "opers": [{"name": "芬", "skill": 1}],
                    "actions": [{"type": "Deploy", "name": "芬"}],
                })
            }
        },
    )
    tasks_dir = config_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    for idx, (task_type, params) in enumerate(
        [
            ("SwitchTheme", {"enable": True, "themes": ["默认"]}),
            ("StrongholdProtocol", {"enable": True}),
            ("Roguelike", {"theme": "Phantom", "mode": 0, "starts_count": 1}),
            ("Reclamation", {"theme": "Tales", "mode": 0}),
            ("SSSCopilot", {"enable": True, "filename": "prts://44192", "loop_times": 1}),
        ]
    ):
        (tasks_dir / f"t_{idx}.toml").write_text(
            f'[[tasks]]\ntype = "{task_type}"\n[tasks.params]\n'
            + "\n".join(f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in params.items())
            + "\n",
            encoding="utf-8",
        )
        rc, _, _ = backend.run_cli(["run", f"t_{idx}", "--batch"], timeout_s=30)
        assert rc == 0
    assert (3, "1") in _OptionAsst.options_set
    assert (cache_dir / "44192.json").is_file()
    sss_task, sss_params = _FakeAsst.instances[-1].tasks[-1]
    assert sss_task == "SSSCopilot" and sss_params["filename"].endswith("44192.json")

    # Toolkit tests: maa_utility, maa_special_copilot, maa_endgame, maa_activity, event/last_battle nav, prts_search modes.
    res_dir = tmp_path / "maa_res"
    stages_dir = res_dir / "tasks" / "Stages"
    stages_dir.mkdir(parents=True, exist_ok=True)
    (stages_dir / "OS.json").write_text(json.dumps({"OS-7": {}, "OS-7@SideStoryStage": {}, "OS-Open": {}}), encoding="utf-8")
    act_cache = config_dir.parent / "cache" / "StageActivityV2.json"
    act_cache.parent.mkdir(parents=True, exist_ok=True)
    act_cache.write_text(
        json.dumps({
            "Official": {
                "sideStoryStage": {
                    "SSReopen": {
                        "Activity": {"Tip": "雪山降临1101", "UtcStartTime": "2020/01/01 00:00:00", "UtcExpireTime": "2099/01/01 00:00:00", "TimeZone": 8},
                        "Stages": [{"Display": "OS-7", "Value": "OS-7", "Drop": "30023"}],
                    }
                },
                "miniGame": [
                    {"Activity": "雪山降临1101", "Display": "OS-喀兰贸易技术研发部", "Value": "MiniGame@OS@Begin", "UtcStartTime": "2020/01/01 00:00:00", "UtcExpireTime": "2099/01/01 00:00:00", "TimeZone": 8}
                ],
                "resourceCollection": {},
            }
        }),
        encoding="utf-8",
    )

    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    ctrl.screencap_bgr.return_value = _frame((50, 60, 70))
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    perc.observe.return_value = _make_obs([], ["首页"])
    mem = CoalaMemory(tmp_path / "mem")
    guard = SafetyGuard(tmp_path / "guard.json")
    gd = _sample_gamedata()
    toolkit = MaaToolkit(
        ctrl, runner, mem, guard, gd, DeviceLock(tmp_path / "dev.lock"),
        maa_config_dir=config_dir, maa_resource_dir=res_dir, perception=perc, sleep_fn=lambda _: None,
    )

    captured_tomls: list[dict[str, Any]] = []

    def _cap_toml(args: list[str], timeout_s: int = 600) -> tuple[int, str, str]:
        import tomllib
        p = config_dir / "tasks" / f"{args[1]}.toml"
        captured_tomls.append(tomllib.loads(p.read_text(encoding="utf-8")))
        return 0, "AllTasksCompleted", ""

    runner.run_cli.side_effect = _cap_toml

    # 1. raise_potential emits 2 sequential Custom blocks (GoOperBox -> AutoRaisePotential)
    rp = toolkit.maa_utility("raise_potential")
    assert rp.ok is True
    assert [t["params"]["task_names"] for t in captured_tomls[-1]["tasks"]] == [
        ["Dafeiyu@GoOperBox"], ["MiniGame@AutoRaisePotential@Begin"]
    ]
    # 2. ticket store & switch_theme work; when guard is enabled, gacha blocked until allow_orundum_gacha=True; unsafe minigame rejected!
    assert toolkit.maa_utility("green_ticket_store").ok is True
    assert toolkit.maa_utility("switch_theme", theme="日间").ok is True
    assert captured_tomls[-1]["tasks"][0]["type"] == "SwitchTheme"
    guard.set_enabled(True)
    assert toolkit.maa_utility("gacha_once").code == ErrorCode.SAFETY_BLOCKED
    guard.set_allow_orundum_gacha(True)
    assert toolkit.maa_utility("gacha_once").ok is True
    guard.set_enabled(False)
    assert toolkit.maa_utility("minigame", custom_task="SwitchAccount@StartUpBegin").code == ErrorCode.BAD_ARGS
    assert toolkit.maa_utility("minigame", custom_task="MiniGame@OS@Begin").ok is True

    # 3. maa_special_copilot & maa_endgame
    local_paradox = tmp_path / "paradox.json"
    local_paradox.write_text(json.dumps({"stage_name": "mem_myrtle_1", "actions": []}), encoding="utf-8")
    assert toolkit.maa_special_copilot("paradox", str(local_paradox)).ok is True
    assert captured_tomls[-1]["tasks"][0]["type"] == "ParadoxCopilot"
    assert toolkit.maa_special_copilot("sss", str(local_paradox), loop_times=2).ok is True
    assert captured_tomls[-1]["tasks"][0]["type"] == "SSSCopilot"
    assert toolkit.maa_endgame("roguelike", theme="Phantom", difficulty=5).ok is True
    assert "difficulty" not in captured_tomls[-1]["tasks"][0]["params"]
    assert toolkit.maa_endgame("stronghold").ok is True
    assert toolkit.maa_endgame("reclamation").ok is True

    # 4. maa_activity, last_battle, SideStory stage OS-7, and already-visible-on-screen fast-path
    act = toolkit.maa_activity()
    assert act.ok is True and act.data["active_minigames"][0]["task_name"] == "MiniGame@OS@Begin"
    assert toolkit.maa_navigate("last_battle").ok is True
    assert toolkit.maa_navigate("stage", stage="OS-7").ok is True
    assert [t["params"]["task_names"] for t in captured_tomls[-1]["tasks"]] == [["Dafeiyu@GoTerminal"], ["OS-7"]]

    runner.run_cli.reset_mock()
    mark_08 = UIMark(id=1, kind="text", text="0-8", box=(400, 300, 460, 340), cx=430, cy=320)
    perc.observe.side_effect = [_make_obs([mark_08], ["0-8"]), _make_obs([], ["开始行动"]), _make_obs([], ["开始行动"])]
    fast_nav = toolkit.maa_navigate("stage", stage="0-8")
    assert fast_nav.ok is True and fast_nav.data["task_names"] == ["direct_map_tap"]
    runner.run_cli.assert_not_called()

    # 5. prts_search paradox & sss modes
    toolkit._query_prts = lambda kw, lim, document="": [  # type: ignore[method-assign]
        {"id": 24999, "views": 100, "rating_ratio": 0.9, "content": json.dumps({"stage_name": "mem_myrtle_1", "doc": {"title": "桃金娘悖论"}})},
        {"id": 44192, "views": 200, "rating_ratio": 0.95, "content": json.dumps({"type": "SSS", "stage_name": "玉门市集", "doc": {"title": "SSS_玉门"}})},
    ]
    assert toolkit.prts_search("桃金娘", mode="paradox").data["candidates"][0]["id"] == 24999
    assert toolkit.prts_search("all", mode="sss").data["candidates"][0]["id"] == 44192


def test_battle_engine_ensure_paused_if_in_live_combat(tmp_path: Path) -> None:
    engine, ctrl, _, hud_parser, _, _ = _make_battle_engine(tmp_path)
    ctrl.external_maa_busy = False
    ctrl.tap.return_value = True
    ctrl.screencap_bgr.return_value = _frame((50, 60, 70))

    # 1. Live unpaused FREE_COMBAT -> pauses!
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=15, hp=1, paused=False, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=15, hp=1, paused=True, sub_state=BattleSubState.FREE_COMBAT),
    ]
    res_live = engine.ensure_paused_if_in_live_combat()
    assert res_live["in_battle"] is True and res_live["was_live"] is True and res_live["paused"] is True
    ctrl.tap.assert_called_once_with(1200, 48)

    # 2. Already paused -> in_battle=True, ZERO extra pause tap!
    ctrl.tap.reset_mock()
    hud_parser.parse_hud.side_effect = None
    hud_parser.parse_hud.return_value = BattleHUDState(dp=15, hp=1, paused=True, sub_state=BattleSubState.FREE_COMBAT)
    res_paused = engine.ensure_paused_if_in_live_combat()
    assert res_paused == {"in_battle": True, "was_live": False, "paused": True, "sub_state": "free_combat"}
    ctrl.tap.assert_not_called()

    # 3. MODAL_OBSTRUCTED / VICTORY / NON_BATTLE / external_maa_busy -> NEVER tap Pause!
    for sub in (BattleSubState.MODAL_OBSTRUCTED, BattleSubState.VICTORY, BattleSubState.NON_BATTLE):
        hud_parser.parse_hud.return_value = BattleHUDState(paused=False, sub_state=sub)
        out = engine.ensure_paused_if_in_live_combat()
        assert out["in_battle"] is False and out["paused"] is False
    ctrl.external_maa_busy = True
    assert engine.ensure_paused_if_in_live_combat()["sub_state"] == "busy_or_halted"
    ctrl.tap.assert_not_called()


def test_battle_wait_auto_skill_and_maa_run_plan(tmp_path: Path) -> None:
    from ak_v3.brain.memory import CoalaMemory

    # 1. battle_wait(auto_skill=True) triggers skill when detect_ready_skills finds a ready tile;
    #    auto_skill=False exits with stop_reason='skill_ready'.
    engine, ctrl, _, hud_parser, _, _ = _make_battle_engine(tmp_path)
    geom = _sample_gamedata().get_stage_geometry("TR-6")
    assert geom is not None
    melee_tile = next(t for t in geom.tiles.values() if t.buildable_type == 1)
    tkey = f"{melee_tile.col},{melee_tile.row}"
    engine._deployed = {tkey: "芬"}

    ctrl.tap.return_value = True
    f_idle = _frame((50, 60, 70))
    f_panel = _frame((120, 120, 120))
    ctrl.screencap_bgr.side_effect = [
        f_idle,   # battle_wait initial screencap
        f_idle,   # loop poll 1 screencap
        f_idle,   # trigger_skill pre-tap
        f_panel,  # trigger_skill panel open check (delta > 0 -> opens skill button!)
        f_idle,   # trigger_skill close check
        f_idle,   # loop poll 2 -> VICTORY
    ]
    # First screencap -> normal -> ready skill triggers skill panel -> verify panel close -> victory!
    hud_parser.scan_hand_slots.return_value = []
    hud_parser.detect_ready_skills.side_effect = [[tkey], []]
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=15, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=16, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=18, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.VICTORY),
    ]
    res_auto = engine.battle_wait("TR-6", until_end=True, max_seconds=10.0, auto_skill=True)
    assert res_auto.ok is True
    assert res_auto.data["auto_skills_triggered"] == [[melee_tile.col, melee_tile.row]]
    assert ctrl.tap.call_count >= 2  # tapped tile + skill trigger button!

    ctrl.tap.reset_mock()
    ctrl.screencap_bgr.side_effect = None
    ctrl.screencap_bgr.return_value = f_idle
    engine._outcome = BattleSubState.NON_BATTLE
    engine._deployed = {tkey: "芬"}
    hud_parser.detect_ready_skills.side_effect = None
    hud_parser.detect_ready_skills.return_value = [tkey]
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=15, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=16, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),
    ]
    res_manual_sk = engine.battle_wait("TR-6", until_end=True, max_seconds=10.0, auto_pause=False, auto_skill=False)
    assert res_manual_sk.ok is True and res_manual_sk.data["stop_reason"] == "skill_ready"
    assert res_manual_sk.data["ready_skill_tiles"] == [[melee_tile.col, melee_tile.row]]
    assert "battle_skill" in res_manual_sk.hint

    # 2. maa_run_plan compiles valid JSON, rejects bad tiles, sets formation=False on TR-7, and falls back to LastOrCurBattleBegin!
    ctrl2 = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl2.external_maa_busy = False
    ctrl2.tap.return_value = True
    ctrl2.swipe.return_value = True
    ctrl2.screencap_bgr.return_value = _frame((40, 50, 60))
    runner2 = create_autospec(MaaRunnerProtocol, instance=True)
    perc2 = create_autospec(PerceptionEngineProtocol, instance=True)
    mem2 = CoalaMemory(tmp_path / "mem2")
    gd2 = _sample_gamedata()
    toolkit = MaaToolkit(
        ctrl2, runner2, mem2, _safe_guard_mock(), gd2, DeviceLock(tmp_path / "dl2.lock"),
        maa_config_dir=tmp_path / "cfg2", perception=perc2, sleep_fn=lambda _: None,
    )

    # Validates terrain mismatch on TR-6!
    ranged_tile = next(t for t in geom.tiles.values() if t.buildable_type == 2)
    bad_plan = toolkit.maa_run_plan(
        "TR-6", actions=[{"type": "Deploy", "name": "玫兰莎", "location": [ranged_tile.col, ranged_tile.row], "direction": "right"}]
    )
    assert bad_plan.ok is False and bad_plan.code == ErrorCode.BAD_ARGS

    # Test LastOrCurBattleBegin fallback when Episode0 fails + full maa_run_plan on TR-7!
    mark_tr7 = UIMark(id=1, kind="text", text="TR-7", box=(500, 300, 580, 340), cx=540, cy=320)
    perc2.observe.side_effect = [
        _make_obs([], ["首页"]),         # maa_run_plan initial _frame_has_start_action check
        _make_obs([], ["首页"]),         # _navigate_to_stage_locked fast-path check
        _make_obs([mark_tr7], ["TR-7"]),  # _find_and_tap_stage_on_map after LastOrCurBattleBegin fallback
        _make_obs([], ["开始行动"]),       # post-tap detail check
        _make_obs([], ["开始行动"]),       # _post_nav_snapshot
        _make_obs([], ["开始行动", "TR-7"]),  # Copilot verifies under DeviceLock
    ]
    ran_cmds: list[list[str]] = []

    def _plan_runner(args: list[str], timeout_s: int = 600) -> tuple[int, str, str]:
        ran_cmds.append(list(args))
        if args[0] == "run":
            toml_text = (tmp_path / "cfg2" / "tasks" / f"{args[1]}.toml").read_text(encoding="utf-8")
            if "Episode0" in toml_text:
                return (1, "SubTaskError Episode0", "SubTaskError Episode0")
        return (0, "AllTasksCompleted", "")

    runner2.run_cli.side_effect = _plan_runner
    ok_tr7 = toolkit.maa_run_plan(
        "TR-7",
        actions=[
            {"type": "Deploy", "name": "蛇屠箱", "location": [2, 3], "direction": "right"},
            {"type": "Deploy", "name": "安德切尔", "location": [3, 2], "direction": "down"},
        ],
        name="tr7_auto",
    )
    assert ok_tr7.ok is True
    assert ok_tr7.data["formation"] is False
    plan_doc = json.loads(Path(ok_tr7.data["plan_path"]).read_text(encoding="utf-8"))
    assert plan_doc["stage_name"] == "tr_07"
    assert [a["type"] for a in plan_doc["actions"]] == ["Deploy", "Deploy", "SkillDaemon"]
    assert plan_doc["opers"] == [
        {"name": "蛇屠箱", "skill": 1, "skill_usage": 1},
        {"name": "安德切尔", "skill": 1, "skill_usage": 1},
    ]
    assert mem2.is_stage_3star_cleared("TR-7") is True
    assert any(c[0] == "copilot" and "--formation" not in c for c in ran_cmds)


def test_maa_navigate_timeout_fallback_and_abort_battle_before_plan(tmp_path: Path) -> None:
    from ak_v3.brain.memory import CoalaMemory

    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    ctrl.tap.return_value = True
    ctrl.swipe.return_value = True
    ctrl.screencap_bgr.return_value = _frame((40, 50, 60))

    runner = create_autospec(MaaRunnerProtocol, instance=True)
    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    hud_parser = create_autospec(BattleHUDParser, instance=True)
    mem = CoalaMemory(tmp_path / "mem")
    gd = _sample_gamedata()
    toolkit = MaaToolkit(
        ctrl,
        runner,
        mem,
        _safe_guard_mock(),
        gd,
        DeviceLock(tmp_path / "dl_abort.lock"),
        maa_config_dir=tmp_path / "cfg_abort",
        perception=perc,
        hud_parser=hud_parser,
        sleep_fn=lambda _: None,
    )

    # 1a. Before 1-10 is cleared, Chapter 0 navigation uses fast Dafeiyu@GoLastBattle first (skips ClickChapterNew hang).
    hud_parser.parse_hud.return_value = BattleHUDState(sub_state=BattleSubState.NON_BATTLE)
    mark_tr7 = UIMark(id=1, kind="text", text="TR-7", box=(500, 300, 580, 340), cx=540, cy=320)
    perc.observe.side_effect = [
        _make_obs([], ["首页"]),
        _make_obs([mark_tr7], ["TR-7"]),
        _make_obs([], ["开始行动"]),
        _make_obs([], ["开始行动", "TR-7"]),
    ]
    nav_cmds: list[str] = []

    def _fast_then_timeout_fallback(args: list[str], timeout_s: int = 600) -> tuple[int, str, str]:
        toml_text = (tmp_path / "cfg_abort" / "tasks" / f"{args[1]}.toml").read_text(encoding="utf-8")
        nav_cmds.append(toml_text)
        if "Episode0" in toml_text:
            return (124, "", "timed out")
        return (0, "AllTasksCompleted", "")

    runner.run_cli.side_effect = _fast_then_timeout_fallback
    nav_res = toolkit.maa_navigate("stage", stage="TR-7")
    assert nav_res.ok is True
    assert nav_res.data["task_names"] == ["Dafeiyu@GoTerminal", "Dafeiyu@GoLastBattle"]
    assert not any("Episode0" in t for t in nav_cmds)

    # 1b. Once 1-10 IS cleared, Episode0 runs first and TIMEOUT (rc=124) falls back to Dafeiyu@GoLastBattle.
    mem.record_cleared_stage("1-10", stars=3)
    nav_cmds.clear()
    perc.observe.side_effect = [
        _make_obs([], ["首页"]),
        _make_obs([mark_tr7], ["TR-7"]),
        _make_obs([], ["开始行动"]),
        _make_obs([], ["开始行动", "TR-7"]),
    ]
    nav_ep_fallback = toolkit.maa_navigate("stage", stage="TR-7")
    assert nav_ep_fallback.ok is True
    assert nav_ep_fallback.data["task_names"] == ["Dafeiyu@GoTerminal", "Dafeiyu@GoLastBattle"]
    assert any("Episode0" in t for t in nav_cmds) and any("Dafeiyu@GoLastBattle" in t for t in nav_cmds)

    # 2. Stalled inside FREE_COMBAT: maa_run_plan taps gear (82, 54) -> 放弃行动 -> I QUIT red button (NOT banner!) -> dismisses DEFEAT -> runs copilot!
    ctrl.tap.reset_mock()
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=21, hp=1, paused=True, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=21, hp=1, paused=True, sub_state=BattleSubState.DEFEAT),
        BattleHUDState(sub_state=BattleSubState.NON_BATTLE),
        BattleHUDState(sub_state=BattleSubState.NON_BATTLE),
        BattleHUDState(sub_state=BattleSubState.VICTORY),
    ]
    mark_abort = UIMark(id=2, kind="text", text="放弃行动", box=(100, 40, 260, 100), cx=180, cy=70)
    mark_banner_decoy = UIMark(
        id=3, kind="text", text="放弃行动将会恢复6理智（全部返还）：", box=(400, 280, 880, 320), cx=640, cy=300
    )
    mark_quit_confirm = UIMark(id=4, kind="text", text="放弃行动", box=(800, 545, 1120, 605), cx=960, cy=575)
    perc.observe.side_effect = [
        _make_obs([mark_abort], ["放弃行动"]),
        _make_obs([mark_banner_decoy, mark_quit_confirm], ["放弃行动将会恢复6理智（全部返还）：", "放弃行动"]),
        _make_obs([], ["TR-7"]),  # iter 2: _find_text_xy -> None
        _make_obs([], ["TR-7"]),  # iter 2: _frame_has_start_action -> False -> parse_hud DEFEAT -> tap (640, 560)
        _make_obs([], ["开始行动"]),  # maa_run_plan post-exit check
        _make_obs([], ["开始行动", "TR-7"]),  # Copilot verifies under DeviceLock
    ]
    runner.run_cli.side_effect = lambda args, timeout_s=600: (0, "AllTasksCompleted", "")
    plan_res = toolkit.maa_run_plan(
        "TR-7",
        actions=[
            {"type": "Deploy", "name": "蛇屠箱", "location": [2, 3], "direction": "right"},
            {"type": "Deploy", "name": "安德切尔", "location": [3, 2], "direction": "down"},
        ],
        name="tr7_abort_recover",
    )
    assert plan_res.ok is True
    ctrl.tap.assert_any_call(82, 54, acquire_lock=False)
    ctrl.tap.assert_any_call(180, 70, acquire_lock=False)
    ctrl.tap.assert_any_call(960, 575, acquire_lock=False)
    assert (640, 300) not in [c.args for c in ctrl.tap.call_args_list]
    ctrl.tap.assert_any_call(640, 560, acquire_lock=False)

    # 3. No-op when hud_parser=None or NON_BATTLE.
    no_hud_toolkit = MaaToolkit(
        ctrl,
        runner,
        mem,
        _safe_guard_mock(),
        gd,
        DeviceLock(tmp_path / "dl_nohud.lock"),
        maa_config_dir=tmp_path / "cfg_nohud",
        perception=perc,
        hud_parser=None,
        sleep_fn=lambda _: None,
    )
    assert no_hud_toolkit._ensure_exited_battle_for_plan() is False

    # 4. Refcounted external_maa_busy NEVER leaks after maa_copilot(auto_navigate=True) or maa_run_plan!
    class _RefcountCtrl:
        def __init__(self) -> None:
            self.count = 0

        @property
        def external_maa_busy(self) -> bool:
            return self.count > 0

        def set_external_maa_busy(self, busy: bool) -> None:
            self.count = self.count + 1 if busy else max(0, self.count - 1)

        def screencap_bgr(self, max_age: float = 0.0, allow_stale: bool = False) -> np.ndarray:
            return _frame((40, 50, 60))

        def tap(self, x: int, y: int, *, acquire_lock: bool = True) -> bool:
            return True

        def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 380, *, acquire_lock: bool = True) -> bool:
            return True

    rc_ctrl = _RefcountCtrl()
    rc_mem = CoalaMemory(tmp_path / "mem_rc")
    rc_hud = create_autospec(BattleHUDParser, instance=True)
    rc_hud.parse_hud.return_value = BattleHUDState(sub_state=BattleSubState.NON_BATTLE)
    rc_perc = create_autospec(PerceptionEngineProtocol, instance=True)
    mark_08 = UIMark(id=1, kind="text", text="0-8", box=(400, 300, 460, 340), cx=430, cy=320)
    rc_perc.observe.side_effect = [
        _make_obs([], ["首页"]),
        _make_obs([], ["首页"]),
        _make_obs([mark_08], ["0-8"]),
        _make_obs([], ["开始行动"]),
    ]
    rc_toolkit = MaaToolkit(
        rc_ctrl,  # type: ignore[arg-type]
        runner,
        rc_mem,
        _safe_guard_mock(),
        gd,
        DeviceLock(tmp_path / "dl_rc.lock"),
        maa_config_dir=tmp_path / "cfg_rc",
        perception=rc_perc,
        hud_parser=rc_hud,
        sleep_fn=lambda _: None,
    )
    job_08 = tmp_path / "job_08_rc.json"
    job_08.write_text(json.dumps({"stage_name": "main_00-08", "actions": []}), encoding="utf-8")
    runner.run_cli.side_effect = lambda args, timeout_s=600: (0, "AllTasksCompleted", "")
    assert rc_toolkit.maa_copilot(str(job_08), auto_navigate=True).ok is True
    assert rc_ctrl.count == 0 and rc_ctrl.external_maa_busy is False

    rc_perc.observe.side_effect = None
    rc_perc.observe.return_value = _make_obs([], ["开始行动"])
    assert rc_toolkit.maa_run_plan(
        "TR-6",
        actions=[{"type": "Deploy", "name": "芬", "location": [4, 2], "direction": "right"}],
        name="rc_plan",
    ).ok is True
    assert rc_ctrl.count == 0 and rc_ctrl.external_maa_busy is False


def test_copilot_post_run_verification_and_nav_error_snapshot(tmp_path: Path) -> None:
    """Verify _err(image_b64=...), Chapter 1 pre-1-10 fast nav, and maa_copilot post-run HUD gating."""
    from ak_v3.brain.memory import CoalaMemory

    gd = _sample_gamedata()
    mem = CoalaMemory(tmp_path / "mem_verify")
    mem.record_cleared_stage("1-1", stars=3)
    mem.update_snapshot(current_main_stage="1-2")

    ctrl = MagicMock(spec=DeviceControllerProtocol)
    ctrl.external_maa_busy = False
    ctrl.screencap_bgr.return_value = _frame((45, 55, 65))
    ctrl.tap.return_value = True
    ctrl.swipe.return_value = True

    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    hud_parser = create_autospec(BattleHUDParser, instance=True)
    runner = MagicMock(spec=MaaRunnerProtocol)

    toolkit = MaaToolkit(
        ctrl,
        runner,
        mem,
        _safe_guard_mock(),
        gd,
        DeviceLock(tmp_path / "dl_verify.lock"),
        maa_config_dir=tmp_path / "cfg_verify",
        perception=perc,
        hud_parser=hud_parser,
        sleep_fn=lambda _: None,
    )

    # 1. Stage-not-found during navigation must return MAA_FAILED WITH non-empty image_b64 (no _err TypeError!).
    nav_cmds: list[str] = []

    def _nav_runner(args: list[str], timeout_s: int = 600) -> tuple[int, str, str]:
        toml_text = (tmp_path / "cfg_verify" / "tasks" / f"{args[1]}.toml").read_text(encoding="utf-8")
        nav_cmds.append(toml_text)
        return (0, "AllTasksCompleted", "")

    runner.run_cli.side_effect = _nav_runner
    perc.observe.return_value = _make_obs([], ["首页"])
    missing_1_2 = toolkit.maa_navigate("stage", stage="1-2")
    assert missing_1_2.ok is False
    assert missing_1_2.code == ErrorCode.MAA_FAILED
    assert isinstance(missing_1_2.image_b64, str) and len(missing_1_2.image_b64) > 0
    assert missing_1_2.data["stage"] == "1-2"
    # Before 1-10 is cleared, Chapter 1 tries Dafeiyu@GoLastBattle first, and falls back to Episode1 if stage not visible.
    assert len(nav_cmds) == 2
    assert "Dafeiyu@GoLastBattle" in nav_cmds[0]
    assert "Episode1" in nav_cmds[1]

    # 2. maa_copilot rc==0 MUST NOT record stars=3 on DEFEAT, FREE_COMBAT (paused/running), or MODAL_OBSTRUCTED!
    job_12 = tmp_path / "job_12.json"
    job_12.write_text(json.dumps({"stage_name": "main_01-02", "actions": []}), encoding="utf-8")
    perc.observe.return_value = _make_obs([], ["开始行动"])
    runner.run_cli.side_effect = lambda args, timeout_s=600: (0, "AllTasksCompleted", "")

    for idx, (hud_state, expected_outcome) in enumerate(
        [
            (BattleHUDState(sub_state=BattleSubState.DEFEAT), "defeat"),
            (BattleHUDState(dp=18, hp=3, paused=True, sub_state=BattleSubState.FREE_COMBAT), "in_battle_paused"),
            (BattleHUDState(dp=22, hp=3, paused=False, sub_state=BattleSubState.FREE_COMBAT), "in_battle_running"),
            (
                BattleHUDState(sub_state=BattleSubState.MODAL_OBSTRUCTED, modal_reason="剧情对话"),
                "modal_obstructed",
            ),
        ]
    ):
        hud_parser.parse_hud.return_value = hud_state
        target_arg = "prts://48653" if idx == 0 else str(job_12)
        if idx == 0:
            # Mock PRTS resolution for prts://48653 failure tracking assertion.
            toolkit.resolve_copilot_stage = lambda _t, _j=str(job_12): {"stage_code": "1-2", "stage_id": "main_01-02"}  # type: ignore[method-assign]
        res = toolkit.maa_copilot(target_arg, auto_navigate=False)
        assert res.ok is False
        assert res.code == ErrorCode.VERIFICATION_FAILED
        assert res.data["battle_outcome"] == expected_outcome
        assert res.data["cleared_recorded"] is False
        assert isinstance(res.image_b64, str) and len(res.image_b64) > 20
        assert "1-2" not in mem.get_cleared_stages()
        assert mem.get_snapshot().current_main_stage == "1-2"

    # DEFEAT recorded copilot failure for prts://48653.
    assert "48653" in toolkit._load_failed_copilots()

    # 3. Genuine VICTORY with verified settlement stars records 3★, advances current_main_stage to 1-3, clears copilot failure, and attaches image_b64.
    hud_parser.parse_hud.return_value = BattleHUDState(sub_state=BattleSubState.VICTORY)
    hud_parser.detect_settlement_stars.return_value = 3
    win_res = toolkit.maa_copilot("prts://48653", auto_navigate=False)
    assert win_res.ok is True
    assert win_res.data["battle_outcome"] == "victory"
    assert win_res.data["cleared_recorded"] is True
    assert isinstance(win_res.image_b64, str) and len(win_res.image_b64) > 20
    assert "1-2" in mem.get_3star_cleared_stages()
    assert mem.get_snapshot().current_main_stage == "1-3"
    assert "48653" not in toolkit._load_failed_copilots()


def test_stage_detail_drawer_mismatch_two_tap_switch_and_black_settle(tmp_path: Path) -> None:
    """Block wrong-stage copilot execution, switch 1-1 -> 1-2 via two taps, and settle black frames."""
    from ak_v3.brain.memory import CoalaMemory

    gd = _sample_gamedata()
    mem = CoalaMemory(tmp_path / "mem_drawer")
    mem.record_cleared_stage("1-1", stars=3)
    mem.update_snapshot(current_main_stage="1-2")

    ctrl = MagicMock(spec=DeviceControllerProtocol)
    ctrl.external_maa_busy = False
    ctrl.tap.return_value = True
    ctrl.swipe.return_value = True
    ctrl.screencap_bgr.return_value = _frame((45, 55, 65))

    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    hud_parser = create_autospec(BattleHUDParser, instance=True)
    runner = MagicMock(spec=MaaRunnerProtocol)

    toolkit = MaaToolkit(
        ctrl,
        runner,
        mem,
        _safe_guard_mock(),
        gd,
        DeviceLock(tmp_path / "dl_drawer.lock"),
        maa_config_dir=tmp_path / "cfg_drawer",
        perception=perc,
        hud_parser=hud_parser,
        sleep_fn=lambda _: None,
    )

    job_12 = tmp_path / "job_12_mismatch.json"
    job_12.write_text(json.dumps({"stage_name": "main_01-02", "actions": []}), encoding="utf-8")
    job_13 = tmp_path / "job_13_mismatch.json"
    job_13.write_text(json.dumps({"stage_name": "main_01-03", "actions": []}), encoding="utf-8")

    def _drawer_obs(drawer_stage: str, *, with_12_node: bool = False) -> PerceptionObservation:
        marks = [
            UIMark(id=1, kind="text", text="1-1", box=(200, 320, 300, 370), cx=250, cy=345),
            UIMark(id=2, kind="text", text=f"OPERATION {drawer_stage}", box=(820, 75, 1020, 125), cx=920, cy=100),
            UIMark(id=3, kind="text", text="开始行动", box=(1040, 620, 1220, 690), cx=1130, cy=655),
        ]
        lines = ["1-1", f"OPERATION {drawer_stage}", "演习", "开始行动"]
        if with_12_node:
            marks.append(UIMark(id=4, kind="text", text="1-2", box=(480, 315, 600, 365), cx=540, cy=340))
            lines.append("1-2")
        return _make_obs(marks, lines)

    def _map_only_obs() -> PerceptionObservation:
        marks = [
            UIMark(id=1, kind="text", text="1-1", box=(200, 320, 300, 370), cx=250, cy=345),
            UIMark(id=2, kind="text", text="1-2", box=(480, 315, 600, 365), cx=540, cy=340),
        ]
        return _make_obs(marks, ["1-1", "1-2"])

    # 1. With 1-2 drawer open, maa_copilot(1-3, auto_navigate=False) MUST hard-block without calling MAA!
    perc.observe.return_value = _drawer_obs("1-2")
    blocked_13 = toolkit.maa_copilot(str(job_13), auto_navigate=False)
    assert blocked_13.ok is False
    assert blocked_13.code == ErrorCode.VERIFICATION_FAILED
    assert "1-2" in blocked_13.error and "1-3" in blocked_13.error
    runner.run_cli.assert_not_called()

    # 2. On map with 1-1 drawer open AND 1-2 node visible:
    #    - _inspect_stage_detail refuses 1-1 drawer as 1-2
    #    - 1st tap closes 1-1 drawer (_map_only_obs), 2nd tap opens 1-2 drawer (_drawer_obs("1-2"))!
    ctrl.tap.reset_mock()
    perc.observe.side_effect = [
        _drawer_obs("1-1", with_12_node=True),  # maa_copilot pre-check -> drawer is 1-1 (mismatch)
        _drawer_obs("1-1", with_12_node=True),  # _navigate_to_stage_locked direct_map_tap -> finds (540, 340)
        _map_only_obs(),                        # after 1st tap: 1-1 drawer closed!
        _map_only_obs(),                        # _scan_stage_xy_on_frame for 2nd tap -> (540, 340)
        _drawer_obs("1-2", with_12_node=True),  # after 2nd tap: 1-2 drawer is open!
    ]
    runner.run_cli.side_effect = lambda args, timeout_s=600: (0, "AllTasksCompleted", "")
    # Also verify black-frame settling: 2 nearly black frames followed by DEFEAT stops false 3★!
    ctrl.screencap_bgr.side_effect = [
        _frame((45, 55, 65)),  # pre-check
        _frame((45, 55, 65)),  # direct_map_tap
        _frame((45, 55, 65)),  # post tap 1
        _frame((45, 55, 65)),  # post tap 2
        _frame((3, 3, 3)),     # post-copilot 1 (black transition)
        _frame((4, 4, 4)),     # post-copilot 2 (black transition)
        _frame((45, 55, 65)),  # post-copilot 3 (settled -> DEFEAT)
    ]
    hud_parser.parse_hud.return_value = BattleHUDState(sub_state=BattleSubState.DEFEAT)
    switch_res = toolkit.maa_copilot(str(job_12), auto_navigate=True)
    assert ctrl.tap.call_count == 2
    assert switch_res.ok is False
    assert switch_res.code == ErrorCode.VERIFICATION_FAILED
    assert switch_res.data["battle_outcome"] == "defeat"
    assert "1-2" not in mem.get_cleared_stages()


def test_plan_stage_nav_supports_lower_supply_stages_and_closed_weekday_guard(tmp_path: Path) -> None:
    from datetime import datetime, timedelta, timezone
    from unittest.mock import patch
    from ak_v3.brain import CoalaMemory

    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    mem = CoalaMemory(tmp_path / "mem")
    guard = _safe_guard_mock()
    toolkit = MaaToolkit(
        ctrl,
        runner,
        mem,
        guard,
        GameDataIndex(DATA_DIR),
        DeviceLock(tmp_path / "dev.lock"),
        maa_config_dir=tmp_path / "maa_cfg",
        sleep_fn=lambda _: None,
    )

    tasks_ls, ep_ls, map_search_ls, err_ls = toolkit._plan_stage_nav("LS-1", time.perf_counter())
    assert err_ls is None
    assert tasks_ls == ["Dafeiyu@GoTerminal", "Dafeiyu@GoSupplyLS"]
    assert ep_ls is None
    assert map_search_ls is True

    with patch.object(toolkit, "_check_supply_open_today", return_value=None):
        tasks_ce, ep_ce, map_search_ce, err_ce = toolkit._plan_stage_nav("CE-2", time.perf_counter())
        assert err_ce is None
        assert tasks_ce == ["Dafeiyu@GoTerminal", "Dafeiyu@GoSupplyCE"]
        assert ep_ce is None
        assert map_search_ce is True

    nav_doc = json.loads((REPO_ROOT / "ak_v3" / "maa_nav_tasks" / "resource" / "tasks" / "dafeiyu_nav.json").read_text(encoding="utf-8"))
    for prefix in ("LS", "CE", "SK", "AP", "CA"):
        assert f"Dafeiyu@GoSupply{prefix}" in nav_doc
        assert f"Dafeiyu@EnterStage{prefix}" in nav_doc
        assert f"Dafeiyu@SwipeToSupply{prefix}" in nav_doc
        assert nav_doc[f"Dafeiyu@EnterStage{prefix}"]["next"] == ["Stop"]

    bj_tz = timezone(timedelta(hours=8))
    monday_noon = datetime(2026, 11, 30, 12, 0, 0, tzinfo=bj_tz)   # Mon: CE closed
    tuesday_noon = datetime(2026, 12, 1, 12, 0, 0, tzinfo=bj_tz)   # Tue: CE open
    closed_res = toolkit._check_supply_open_today("CE-1", time.perf_counter(), now_dt=monday_noon)
    assert closed_res is not None
    assert closed_res.ok is False
    assert closed_res.data["reason"] == "supply_closed_today"
    assert toolkit._check_supply_open_today("CE-1", time.perf_counter(), now_dt=tuesday_noon) is None

    # maa_daily also blocks closed-day fight stages before spawning MAA.
    with patch.object(toolkit, "_check_supply_open_today", return_value=closed_res):
        daily_blocked = toolkit.maa_daily(modules=["fight"], fight_stage="CE-2")
        assert daily_blocked.ok is False
        assert daily_blocked.data["reason"] == "supply_closed_today"
        runner.run_cli.assert_not_called()

    # maa_copilot treats LS-1 as stage_navigable when auto_navigate=True.
    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    perc.observe.return_value = _make_obs([], ["主界面"])
    ctrl.screencap_bgr.return_value = _frame((45, 55, 65))
    toolkit_with_perc = MaaToolkit(
        ctrl,
        runner,
        mem,
        guard,
        GameDataIndex(DATA_DIR),
        DeviceLock(tmp_path / "dev2.lock"),
        maa_config_dir=tmp_path / "maa_cfg2",
        perception=perc,
        sleep_fn=lambda _: None,
    )
    job_ls1 = tmp_path / "ls1.json"
    job_ls1.write_text(json.dumps({"stage_name": "wk_kc_1", "actions": []}), encoding="utf-8")
    runner.run_cli.return_value = (1, "", "stop_for_check")
    with patch.object(toolkit_with_perc, "_navigate_to_stage_locked", return_value=(["Dafeiyu@GoTerminal", "Dafeiyu@GoSupplyLS"], None, "opened_stage_detail", None)) as nav_mock:
        toolkit_with_perc.maa_copilot(str(job_ls1), auto_navigate=True)
        nav_mock.assert_called_once()


def test_batch2_maa_verification_nav_and_backend_fallback_guards(tmp_path: Path) -> None:
    from unittest.mock import patch

    from ak_v3.brain.memory import CoalaMemory
    from ak_v3.engines.maacore_backend import MaaCliBackend, PersistentMaaCoreBackend

    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem")
    guard = _safe_guard_mock()
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    ctrl.tap.return_value = True
    ctrl.swipe.return_value = True
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    runner.run_cli.return_value = (0, "AllTasksCompleted", "")
    hud_parser = create_autospec(BattleHUDParser, instance=True)
    perc = create_autospec(PerceptionEngineProtocol, instance=True)

    toolkit = MaaToolkit(
        ctrl,
        runner,
        mem,
        guard,
        gd,
        DeviceLock(tmp_path / "dev.lock"),
        maa_config_dir=tmp_path / "maa_cfg",
        perception=perc,
        hud_parser=hud_parser,
        sleep_fn=lambda _: None,
    )

    # 1. post_frame is None when _hud_parser is present MUST NOT record 3★ cleared!
    job_13 = tmp_path / "job_13.json"
    job_13.write_text(json.dumps({"stage_name": "main_01-03", "actions": []}), encoding="utf-8")
    ctrl.screencap_bgr.return_value = None
    res_none = toolkit.maa_copilot(str(job_13), auto_navigate=False)
    assert res_none.ok is False
    assert res_none.code == ErrorCode.VERIFICATION_FAILED
    assert res_none.data["battle_outcome"] == "post_capture_failed"
    assert mem.is_stage_3star_cleared("1-3") is False

    # 2. _MAA_FAILURE_RE ignores benign copilot title containing "作战失败"
    ctrl.screencap_bgr.return_value = _frame((60, 60, 60))
    perc.observe.return_value = _make_obs([], ["开始行动"])
    hud_parser.parse_hud.return_value = BattleHUDState(sub_state=BattleSubState.VICTORY)
    hud_parser.detect_settlement_stars.return_value = 3
    runner.run_cli.return_value = (0, 'copilot title: 防止作战失败低配\nAllTasksCompleted', "")
    res_title = toolkit.maa_copilot(str(job_13), auto_navigate=False)
    assert res_title.ok is True
    assert mem.is_stage_3star_cleared("1-3") is True

    # 3. maa_run_plan checks 3★ cleared BEFORE aborting combat or navigating!
    with patch.object(toolkit, "_ensure_exited_battle_for_plan") as abort_spy:
        res_already = toolkit.maa_run_plan("1-3", actions=[{"type": "deploy", "name": "芬", "location": [4, 3]}])
        assert res_already.ok is False
        assert res_already.code == ErrorCode.STAGE_ALREADY_CLEARED
        abort_spy.assert_not_called()

    # 4. _tap_node_until_detail_open_locked returns (False, "stage_detail_not_opened") when drawer stays closed
    perc.observe.return_value = _make_obs([], ["主线地图"])
    ok_tap, status_tap = toolkit._tap_node_until_detail_open_locked("1-4", (600, 320), prev_has_start=False)
    assert ok_tap is False
    assert status_tap == "stage_detail_not_opened"

    # 5. maa_special_copilot rejects DEFEAT via HUD post-check
    local_paradox = tmp_path / "paradox.json"
    local_paradox.write_text(json.dumps({"stage_name": "mem_test", "actions": []}), encoding="utf-8")
    runner.run_cli.return_value = (0, "AllTasksCompleted", "")
    hud_parser.parse_hud.return_value = BattleHUDState(sub_state=BattleSubState.DEFEAT)
    sp_res = toolkit.maa_special_copilot("paradox", str(local_paradox))
    assert sp_res.ok is False
    assert sp_res.code == ErrorCode.VERIFICATION_FAILED
    assert sp_res.data["battle_outcome"] == "defeat"

    # 6. PersistentMaaCoreBackend CLI fallback syncs dafeiyu_nav.json, forwards MAA_DATA_DIR, and forces stone = 0
    cfg_dir = tmp_path / "fb_cfg"
    data_dir = tmp_path / "fb_data"
    tasks_dir = cfg_dir / "tasks"
    tasks_dir.mkdir(parents=True)
    toml_file = tasks_dir / "unsafe_fight.toml"
    toml_file.write_text('[[tasks]]\ntype = "Fight"\n[tasks.params]\nstage = "1-7"\nstone = 5\n', encoding="utf-8")
    fb_mock = create_autospec(MaaRunnerProtocol, instance=True)
    fb_mock.run_cli.return_value = (0, "ok", "")
    backend = PersistentMaaCoreBackend(
        maa_data_dir=data_dir,
        maa_config_dir=cfg_dir,
        adb_address="",
        fallback=fb_mock,
    )
    rc, _, _ = backend.run_cli(["run", "unsafe_fight", "--batch"], timeout_s=30)
    assert rc == 0
    assert (cfg_dir / "resource" / "tasks" / "dafeiyu_nav.json").is_file()
    assert "stone = 0" in toml_file.read_text(encoding="utf-8")
    assert "stone = 5" not in toml_file.read_text(encoding="utf-8")
    default_fb_backend = PersistentMaaCoreBackend(maa_data_dir=data_dir, maa_config_dir=cfg_dir)
    assert isinstance(default_fb_backend.fallback, MaaCliBackend)
    assert default_fb_backend.fallback.env_extra.get("MAA_DATA_DIR") == str(data_dir.resolve())








def test_native_fatal_chain_error_exits_while_running_and_retains_pause_diagnostics(tmp_path: Path) -> None:
    class FailedPauseAsst(_FakeAsst):
        def start(self) -> bool:
            self._running = True
            self.callback(20003, json.dumps({"what": "ExceededLimit", "details": {"task": "BattlePauseCancel"}}))
            self.callback(10000, json.dumps({"taskchain": "Copilot", "what": "TaskChainError"}))
            return True

    backend = PersistentMaaCoreBackend(
        maa_data_dir=tmp_path / "data",
        maa_config_dir=tmp_path / "cfg",
        adb_address="test",
        asst_factory=FailedPauseAsst,
    )
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"stage_name": "main_01-03", "actions": []}), encoding="utf-8")
    rc, out, err = backend.run_cli(["copilot", str(job)], timeout_s=1)
    assert rc == 1
    assert "BattlePauseCancel" in out and "BattlePauseCancel" in err


def test_hud_speed_2x_arrows_and_hand_cooldown_detection(tmp_path: Path) -> None:
    """Verify _detect_speed_2x with >> arrows, indeterminate None safety, and red cooldown card detection."""
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    from ak_v3.perception.ocr import PPOCREngine

    ocr = PPOCREngine(REPO_ROOT / "models" / "ocr", intra_threads=2)
    assert ocr.ready
    parser = BattleHUDParser(ocr=ocr)
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28) if Path("/System/Library/Fonts/Helvetica.ttc").is_file() else ImageFont.load_default()

    # 1. White 2X on dark button with >> arrows below -> True (must NOT misread as '28' -> False!).
    img_2x = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), (45, 50, 56))
    d2 = ImageDraw.Draw(img_2x)
    d2.rectangle((1058, 22, 1138, 84), fill=(36, 40, 46))
    d2.text((1074, 28), "2X", fill=(245, 245, 245), font=font)
    # Draw white >> chevrons at y=60..76
    d2.line((1076, 60, 1086, 68), fill=(245, 245, 245), width=3)
    d2.line((1086, 68, 1076, 76), fill=(245, 245, 245), width=3)
    d2.line((1092, 60, 1102, 68), fill=(245, 245, 245), width=3)
    d2.line((1102, 68, 1092, 76), fill=(245, 245, 245), width=3)
    bgr_2x = np.ascontiguousarray(np.asarray(img_2x)[:, :, ::-1])
    assert parser._detect_speed_2x(bgr_2x) is True

    # 2. White 1X with > arrow -> False.
    img_1x = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), (45, 50, 56))
    d1 = ImageDraw.Draw(img_1x)
    d1.rectangle((1058, 22, 1138, 84), fill=(36, 40, 46))
    d1.text((1074, 28), "1X", fill=(245, 245, 245), font=font)
    bgr_1x = np.ascontiguousarray(np.asarray(img_1x)[:, :, ::-1])
    assert parser._detect_speed_2x(bgr_1x) is False

    # 3. Indeterminate white geometric shapes inside speed ROI -> None (NEVER False!).
    ambig = _frame((45, 50, 56))
    cv2.rectangle(ambig, (1058, 22), (1138, 84), (36, 40, 46), -1)
    cv2.circle(ambig, (1096, 54), 14, (240, 240, 240), 3)
    assert parser._detect_speed_2x(ambig) is None

    # 4. Dark crimson redeploy cooldown wash -> on_cooldown=True, deployable=False (even if dp >= cost);
    #    normal reddish-brown card portrait stays on_cooldown=False, deployable=True!
    cards_img = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), (22, 26, 30))
    dc = ImageDraw.Draw(cards_img)
    font_cost = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26) if Path("/System/Library/Fonts/Helvetica.ttc").is_file() else ImageFont.load_default()
    # Slot A (1165..1279): crimson cooldown overlay (RGB ~ 86, 35, 33) + cost 15 + center timer "65.1"
    dc.rectangle((1167, 586, 1277, 718), fill=(86, 35, 33))
    dc.rectangle((1227, 588, 1277, 636), fill=(30, 18, 20))
    dc.text((1234, 595), "15", fill=(245, 245, 245), font=font_cost)
    dc.text((1192, 650), "65.1", fill=(250, 235, 235), font=font_cost)
    # Slot B (1047..1161): bright warm-tinted operator card (not red cooldown wash!)
    dc.rectangle((1049, 586, 1159, 718), fill=(185, 85, 70))
    dc.ellipse((1069, 636, 1139, 710), fill=(240, 230, 210))
    dc.rectangle((1109, 588, 1159, 636), fill=(18, 20, 24))
    dc.text((1116, 595), "11", fill=(255, 255, 255), font=font_cost)

    hand = parser.scan_hand_slots(np.ascontiguousarray(np.asarray(cards_img)[:, :, ::-1]), dp=21)
    assert len(hand) == 2
    assert hand[0].slot == "A" and hand[0].cost == 15 and hand[0].affordable is True
    assert hand[0].on_cooldown is True and hand[0].deployable is False
    assert hand[1].slot == "B" and hand[1].cost == 11 and hand[1].affordable is True
    assert hand[1].on_cooldown is False and hand[1].deployable is True


def test_battle_deploy_cooldown_gate_live_hand_and_event_driven_wait(tmp_path: Path) -> None:
    """Verify battle_deploy cooldown gate + live hand return, already-met until_dp no-tap, and wake_on_deployable_change."""
    engine, ctrl, _, hud_parser, _, _ = _make_battle_engine(tmp_path)
    ctrl.tap.return_value = True
    ctrl.swipe.return_value = True

    f_idle = _frame((45, 55, 65))
    f_after = _frame((45, 55, 65))
    f_after[586:718, 1165:1279] = (200, 200, 200)

    slot_cd = HandCardSlot(slot="A", index=0, cx=1222, cy=652, box=(1165, 586, 1279, 718), cost=15, affordable=True, on_cooldown=True)
    slot_ready_sniper = HandCardSlot(slot="A", index=0, cx=1222, cy=652, box=(1165, 586, 1279, 718), cost=15, affordable=True, on_cooldown=False, profession="狙击", placement="ranged")
    slot_ready_vang = HandCardSlot(slot="B", index=1, cx=1104, cy=652, box=(1047, 586, 1161, 718), cost=9, affordable=True, profession="先锋", placement="melee_preferred")

    # 1. battle_deploy blocks on_cooldown=True card BEFORE dragging and includes hand!
    ctrl.screencap_bgr.return_value = f_idle
    hud_parser.parse_hud.return_value = BattleHUDState(dp=21, hp=3, paused=True, sub_state=BattleSubState.FREE_COMBAT)
    hud_parser.scan_hand_slots.return_value = [slot_cd, slot_ready_vang]
    cd_err = engine.battle_deploy("TR-6", card_slot="A", tile=[2, 2], direction="left")
    assert cd_err.ok is False and cd_err.code == ErrorCode.VERIFICATION_FAILED
    assert cd_err.data["on_cooldown"] is True
    assert len(cd_err.data["hand"]) == 2
    ctrl.swipe.assert_not_called()

    # 2. Successful battle_deploy includes refreshed hand, dp, and deployable_slots!
    ctrl.screencap_bgr.side_effect = [f_idle, f_idle, f_after]
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=15, hp=3, paused=True, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=15, hp=3, paused=True, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=6, hp=3, paused=True, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=6, hp=3, paused=True, sub_state=BattleSubState.FREE_COMBAT),
    ]
    hud_parser.scan_hand_slots.side_effect = [
        [slot_cd, slot_ready_vang],  # pre-deploy scan
        [slot_cd],                   # post-deploy shifted hand!
    ]
    ok_dep = engine.battle_deploy("TR-6", card_slot="B", tile=[4, 3], direction="right", operator_name="芬")
    assert ok_dep.ok is True
    assert ok_dep.data["dp"] == 6
    assert [h["slot"] for h in ok_dep.data["hand"]] == ["A"]
    assert ok_dep.data["deployable_slots"] == []

    # 3. battle_wait when initially paused & until_dp already satisfied makes ZERO taps!
    ctrl.tap.reset_mock()
    ctrl.screencap_bgr.side_effect = None
    ctrl.screencap_bgr.return_value = f_idle
    hud_parser.parse_hud.side_effect = None
    hud_parser.parse_hud.return_value = BattleHUDState(dp=16, hp=3, paused=True, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT)
    hud_parser.scan_hand_slots.side_effect = None
    hud_parser.scan_hand_slots.return_value = [slot_ready_sniper]
    pre_met = engine.battle_wait("TR-6", until_dp=15, max_seconds=10.0, auto_pause=True)
    assert pre_met.ok is True
    assert pre_met.data["stop_reason"] == "until_dp_reached"
    assert pre_met.data["hud"]["paused"] is True
    assert pre_met.data["deployable_slots"] == ["A"]
    ctrl.tap.assert_not_called()

    # 4. wake_on_deployable_change=True ignores baseline deployable cards & 1-tick flicker,
    #    waking cleanly on 2 consecutive confirmations when cooldown finishes!
    ctrl.tap.reset_mock()
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=18, hp=3, paused=True, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),   # initial
        BattleHUDState(dp=18, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),  # unpaused
        BattleHUDState(dp=18, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),  # 0.25s
        BattleHUDState(dp=19, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),  # 0.50s (flicker check #1)
        BattleHUDState(dp=19, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),  # 0.75s
        BattleHUDState(dp=20, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),  # 1.00s (reverts)
        BattleHUDState(dp=20, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),  # 1.25s
        BattleHUDState(dp=21, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),  # 1.50s (confirm #1)
        BattleHUDState(dp=21, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),  # 1.75s
        BattleHUDState(dp=22, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),  # 2.00s (confirm #2 -> WAKE!)
        BattleHUDState(dp=22, hp=3, paused=True, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),   # re-pause
    ]
    hud_parser.scan_hand_slots.side_effect = [
        [slot_cd, slot_ready_vang],          # baseline (vang ready, sniper CD)
        [slot_ready_sniper, slot_ready_vang],  # 0.50s: flicker
        [slot_cd, slot_ready_vang],          # 1.00s: back to CD
        [slot_ready_sniper, slot_ready_vang],  # 1.50s: streak=1
        [slot_ready_sniper, slot_ready_vang],  # 2.00s: streak=2 -> deployable_hand_changed!
        [slot_ready_sniper, slot_ready_vang],  # post-render scan
    ]
    wake_res = engine.battle_wait("TR-6", max_seconds=10.0, wake_on_deployable_change=True, auto_pause=True)
    assert wake_res.ok is True
    assert wake_res.data["stop_reason"] == "deployable_hand_changed"
    assert wake_res.data["wake_on_deployable_change"] is True
    assert wake_res.data["hud"]["paused"] is True
    assert wake_res.data["deployable_slots"] == ["A", "B"]
    assert ctrl.tap.call_count == 2  # unpause + auto-pause

    # 5. wake_on_deployable_change=False ignores newly deployable low-cost cards and waits for until_dp!
    ctrl.tap.reset_mock()
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=8, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=9, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=10, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=15, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=15, hp=3, paused=True, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),
    ]
    hud_parser.scan_hand_slots.side_effect = None
    hud_parser.scan_hand_slots.return_value = [slot_ready_vang]
    skip_res = engine.battle_wait("TR-6", until_dp=15, max_seconds=10.0, wake_on_deployable_change=False, auto_pause=True)
    assert skip_res.ok is True
    assert skip_res.data["stop_reason"] == "until_dp_reached"
    assert skip_res.data["wake_on_deployable_change"] is False

    # 6. until_end=True defaults wake_on_deployable_change=False, and explicit wake_on_deployable_change=True overrides!
    ctrl.tap.reset_mock()
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=10, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=12, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.VICTORY),
    ]
    hud_parser.scan_hand_slots.side_effect = None
    hud_parser.scan_hand_slots.return_value = []
    end_default = engine.battle_wait("TR-6", until_end=True, max_seconds=5.0)
    assert end_default.data["wake_on_deployable_change"] is False

    engine._outcome = BattleSubState.NON_BATTLE
    ctrl.tap.reset_mock()
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(dp=18, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),
        BattleHUDState(dp=19, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),  # 0.40s
        BattleHUDState(dp=20, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),  # 0.80s (confirm #1)
        BattleHUDState(dp=21, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),  # 1.20s
        BattleHUDState(dp=22, hp=3, paused=False, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),  # 1.60s (confirm #2 -> WAKE!)
        BattleHUDState(dp=22, hp=3, paused=True, speed_2x=True, sub_state=BattleSubState.FREE_COMBAT),
    ]
    hud_parser.scan_hand_slots.side_effect = [
        [slot_cd, slot_ready_vang],            # baseline
        [slot_ready_sniper, slot_ready_vang],  # 0.80s: confirm #1
        [slot_ready_sniper, slot_ready_vang],  # 1.60s: confirm #2 -> WAKE!
        [slot_ready_sniper, slot_ready_vang],  # post-render
    ]
    end_override = engine.battle_wait("TR-6", until_end=True, max_seconds=10.0, wake_on_deployable_change=True, auto_pause=True)
    assert end_override.ok is True
    assert end_override.data["stop_reason"] == "deployable_hand_changed"
    assert end_override.data["wake_on_deployable_change"] is True


def test_tool_registry_battle_wait_forwards_wake_on_deployable_change(tmp_path: Path) -> None:
    """Verify battle_wait schema includes wake_on_deployable_change and ToolRegistry forwards it cleanly."""
    from ak_v3.brain.memory import CoalaMemory
    from ak_v3.brain.tools import BattleEngineProtocol, ToolRegistry
    from ak_v3.contracts import ToolResult

    engine = create_autospec(BattleEngineProtocol, instance=True)
    engine.battle_wait = MagicMock(return_value=ToolResult(ok=True, code=ErrorCode.OK, data={"stop_reason": "until_dp_reached"}))
    reg = ToolRegistry(
        ui_toolkit=create_autospec(UIToolkit, instance=True),
        battle_engine=engine,
        maa_toolkit=create_autospec(MaaToolkit, instance=True),
        gamedata=_sample_gamedata(),
        memory=CoalaMemory(tmp_path / "mem"),
        guard=_safe_guard_mock(),
        skills_dir=REPO_ROOT / "ak_v3" / "skills",
    )
    # Match BattleEngine.battle_wait signature for inspect.signature forwarding check
    def _dummy_wait(
        stage_code: str,
        until_dp: int | None = None,
        max_seconds: float = 8.0,
        auto_pause: bool = True,
        until_end: bool = False,
        ensure_2x: bool = True,
        auto_skill: bool = True,
        wake_on_deployable_change: bool | None = None,
    ) -> ToolResult:
        return ToolResult(ok=True, code=ErrorCode.OK, data={"wake_on_deployable_change": wake_on_deployable_change})

    engine.battle_wait = MagicMock(wraps=_dummy_wait)  # type: ignore[assignment]
    bw_tool = next(t for t in reg.openai_tools("rescue") if t["function"]["name"] == "battle_wait")
    assert "wake_on_deployable_change" in bw_tool["function"]["parameters"]["properties"]

    res_false = reg.dispatch("battle_wait", {"stage_code": "TR-10", "until_dp": 20, "wake_on_deployable_change": False})
    assert res_false.ok is True
    engine.battle_wait.assert_called_once()
    assert engine.battle_wait.call_args.kwargs["wake_on_deployable_change"] is False

    res_true = reg.dispatch("battle_wait", {"stage_code": "TR-10", "wake_on_deployable_change": True})
    assert res_true.ok is True
    assert engine.battle_wait.call_args.kwargs["wake_on_deployable_change"] is True

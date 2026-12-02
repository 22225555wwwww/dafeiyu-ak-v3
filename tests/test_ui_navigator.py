"""Unit tests for PythonUINavigator, Step 1 regressions, MaaToolkit wiring, and smoke endpoint."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec

from fastapi.testclient import TestClient
import numpy as np

from ak_v3.brain import CoalaMemory
from ak_v3.brain.system1_reflex import System1Reflex
from ak_v3.contracts import (
    AutonomyPhase,
    DeviceControllerProtocol,
    ErrorCode,
    MaaRunnerProtocol,
    PageSignature,
    PerceptionEngineProtocol,
    PerceptionObservation,
    RuntimeConfig,
    SafetyCheckResult,
    SafetyGuardProtocol,
    ToolResult,
    UIMark,
)
from ak_v3.engines.fast_skills import FastOperatorSkills
from ak_v3.engines.maa_toolkit import MaaToolkit
from ak_v3.engines.ui_navigator import PythonUINavigator
from ak_v3.gamedata import GameDataIndex
from ak_v3.guard import DeviceLock
from ak_v3.web import create_app


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _frame(bgr: tuple[int, int, int] = (70, 80, 90)) -> np.ndarray:
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[:, :] = bgr
    return img


def _mark(
    idx: int,
    *,
    kind: str = "button",
    ui_class: str = "",
    text: str = "",
    box: tuple[int, int, int, int] = (100, 100, 180, 140),
    conf: float = 0.92,
    dimmed: bool = False,
) -> UIMark:
    x1, y1, x2, y2 = box
    return UIMark(
        id=idx,
        kind=kind,  # type: ignore[arg-type]
        ui_class=ui_class,
        text=text,
        box=box,
        cx=(x1 + x2) // 2,
        cy=(y1 + y2) // 2,
        confidence=conf,
        source="yolo_ov" if ui_class else "ocr",
        dimmed=dimmed,
    )


def _obs(
    scene: str,
    *,
    conf: float = 0.94,
    marks: list[UIMark] | None = None,
    ocr_lines: list[str] | None = None,
    dhash: str = "0" * 16,
    tokens: list[str] | None = None,
    is_loading: bool = False,
) -> PerceptionObservation:
    return PerceptionObservation(
        timestamp=1.0,
        mode="fast",
        scene=scene,
        scene_confidence=conf,
        marks=marks or [],
        ocr_lines=ocr_lines or [],
        signature=PageSignature(
            dhash=dhash,
            stable_tokens=tokens if tokens is not None else list(ocr_lines or []),
            is_loading=is_loading,
        ),
        annotated_jpeg=b"\xff\xd8\xff\xe0fake\xff\xd9",
    )


def _safe_guard() -> MagicMock:
    guard = create_autospec(SafetyGuardProtocol, instance=True)
    guard.is_halted.return_value = False
    guard.check_screen_safety.return_value = SafetyCheckResult(safe=True, reason="ok", category="ok")
    return guard


def _sample_gamedata() -> GameDataIndex:
    return GameDataIndex(DATA_DIR)


def _make_ctrl() -> MagicMock:
    ctrl = MagicMock()
    ctrl.external_maa_busy = False
    ctrl.tap.return_value = True
    ctrl.swipe.return_value = True
    ctrl.screencap_bgr.return_value = _frame()
    return ctrl


def test_python_navigator_home_via_quickswitch_and_safety_blocks() -> None:
    ctrl = _make_ctrl()
    guard = _safe_guard()
    qs_marks = [
        _mark(1, kind="text", text="首页", box=(60, 260, 126, 300)),
        _mark(2, kind="text", text="终端", box=(490, 50, 568, 98)),
        _mark(3, kind="text", text="干员", box=(270, 260, 344, 302)),
    ]
    obs_seq = [
        _obs("STAGE_MAP", marks=[_mark(1, ui_class="btn_home", box=(240, 20, 290, 64))]),
        _obs("STAGE_MAP", marks=qs_marks, ocr_lines=["首页", "终端", "干员"]),
        _obs("HOME", marks=[_mark(1, ui_class="btn_combat", box=(900, 100, 1020, 200)), _mark(2, ui_class="btn_operator", box=(940, 310, 1040, 370))]),
    ]
    obs_iter = iter(obs_seq)
    perc = SimpleNamespace(observe=lambda *a, **kw: next(obs_iter))

    nav = PythonUINavigator(ctrl=ctrl, perception=perc, guard=guard, sleep_fn=lambda _: None)

    for bad in ("gacha", "store", "mall"):
        blocked = nav.navigate(bad)
        assert blocked.ok is False and blocked.code == ErrorCode.SAFETY_BLOCKED

    res = nav.navigate("home")
    assert res.ok is True
    assert res.data["nav_engine"] == "python_ov"
    assert res.data["final_page"] == "HOME"
    assert ctrl.tap.call_count == 2

    # Auth screen immediately halts and returns SAFETY_BLOCKED without tapping.
    ctrl.tap.reset_mock()
    guard_auth = _safe_guard()
    guard_auth.check_screen_safety.return_value = SafetyCheckResult(safe=False, reason="需要账号登录", category="auth")
    perc_auth = SimpleNamespace(observe=lambda *a, **kw: _obs("POPUP_MODAL", ocr_lines=["账号登录"]))
    nav_auth = PythonUINavigator(ctrl=ctrl, perception=perc_auth, guard=guard_auth, sleep_fn=lambda _: None)
    auth_res = nav_auth.navigate("home")
    assert auth_res.ok is False and auth_res.code == ErrorCode.SAFETY_BLOCKED
    assert auth_res.data.get("auth_required") is True
    guard_auth.halt.assert_called_once()
    ctrl.tap.assert_not_called()


def test_python_navigator_operators_from_home_and_detail_fast_back() -> None:
    ctrl = _make_ctrl()
    obs_seq = [
        _obs("HOME", marks=[_mark(1, ui_class="btn_combat", box=(910, 110, 1000, 180)), _mark(2, ui_class="btn_operator", box=(945, 310, 1025, 370), text="干员")]),
        _obs("OPERATOR_LIST", marks=[_mark(1, ui_class="operator_card", box=(100, 140, 220, 340)), _mark(2, ui_class="operator_card", box=(240, 140, 360, 340))]),
    ]
    it = iter(obs_seq)
    perc = SimpleNamespace(observe=lambda *a, **kw: next(it))
    nav = PythonUINavigator(ctrl=ctrl, perception=perc, guard=_safe_guard(), sleep_fn=lambda _: None)

    res = nav.go_core_page("operators")
    assert res.ok is True
    assert res.data["final_page"] == "OPERATOR_LIST"
    ctrl.tap.assert_called_once_with(985, 340, acquire_lock=False)

    # Fast-path back from OPERATOR_DETAIL -> OPERATOR_LIST.
    ctrl2 = _make_ctrl()
    seq2 = iter(
        [
            _obs("OPERATOR_DETAIL", marks=[_mark(1, ui_class="btn_back", box=(50, 20, 110, 62)), _mark(2, ui_class="btn_levelup_entry", box=(1000, 110, 1120, 170))]),
            _obs("OPERATOR_LIST", marks=[_mark(1, ui_class="operator_card", box=(100, 140, 220, 340)), _mark(2, ui_class="operator_card", box=(240, 140, 360, 340))]),
        ]
    )
    nav2 = PythonUINavigator(ctrl=ctrl2, perception=SimpleNamespace(observe=lambda *a, **kw: next(seq2)), guard=_safe_guard(), sleep_fn=lambda _: None)
    res2 = nav2.go_core_page("operators")
    assert res2.ok is True
    ctrl2.tap.assert_called_once_with(80, 41, acquire_lock=False)


def test_python_navigator_go_episode_adjacent_switcher_and_theme_path() -> None:
    # 1. Fast adjacent switcher on STAGE_MAP: EPISODE 01 -> EPISODE 00 without leaving map.
    ctrl = _make_ctrl()
    ep00_btn = _mark(1, kind="text", text="EPISODE 00", box=(945, 645, 1020, 705))
    ep01_cur = _mark(2, kind="text", text="当前进度 EPISODE 01", box=(1025, 645, 1140, 705))
    ep02_dim = _mark(3, kind="text", text="EPISODE 02", box=(1145, 645, 1230, 705), dimmed=True)
    ep00_cur = _mark(4, kind="text", text="EPISODE 00", box=(1025, 645, 1140, 705))

    seq = iter(
        [
            _obs("STAGE_MAP", marks=[ep00_btn, ep01_cur, ep02_dim]),
            _obs("STAGE_MAP", marks=[ep00_cur]),
        ]
    )
    nav = PythonUINavigator(ctrl=ctrl, perception=SimpleNamespace(observe=lambda *a, **kw: next(seq)), guard=_safe_guard(), sleep_fn=lambda _: None)
    res_fast = nav.go_episode(0)
    assert res_fast.ok is True
    ctrl.tap.assert_called_once_with(982, 675, acquire_lock=False)

    # 2. Standard path: HOME -> TERMINAL_MAIN -> 主题曲 -> PART.2 card -> STAGE_MAP (Ep 1).
    ctrl2 = _make_ctrl()
    seq2 = iter(
        [
            _obs("HOME", marks=[_mark(1, ui_class="btn_combat", box=(910, 110, 1000, 180)), _mark(2, ui_class="btn_operator", box=(945, 310, 1025, 370))]),
            _obs("HOME", marks=[_mark(1, ui_class="btn_combat", box=(910, 110, 1000, 180)), _mark(2, ui_class="btn_operator", box=(945, 310, 1025, 370))]),
            _obs("TERMINAL_MAIN", marks=[_mark(1, kind="text", text="主题曲", box=(260, 630, 360, 690)), _mark(2, kind="text", text="资源收集", box=(450, 630, 550, 690))]),
            _obs("TERMINAL_MAIN", marks=[_mark(1, kind="text", text="主题曲", box=(260, 630, 360, 690)), _mark(2, kind="text", text="资源收集", box=(450, 630, 550, 690))]),
            _obs("TERMINAL_MAIN", marks=[_mark(1, kind="text", text="PART.1", box=(820, 380, 960, 470)), _mark(2, kind="text", text="PART.2", box=(1100, 380, 1240, 470))]),
            _obs("STAGE_MAP", marks=[_mark(1, kind="text", text="当前进度 EPISODE 01", box=(1025, 645, 1140, 705))]),
        ]
    )
    nav2 = PythonUINavigator(ctrl=ctrl2, perception=SimpleNamespace(observe=lambda *a, **kw: next(seq2)), guard=_safe_guard(), sleep_fn=lambda _: None)
    res_std = nav2.go_episode(1)
    assert res_std.ok is True
    assert res_std.data["episode"] == 1
    ctrl2.tap.assert_any_call(1170, 425, acquire_lock=False)


def test_python_navigator_go_supply_family_open_and_closed_today() -> None:
    ctrl = _make_ctrl()
    seq = iter(
        [
            _obs("HOME", marks=[_mark(1, ui_class="btn_combat", box=(910, 110, 1000, 180)), _mark(2, ui_class="btn_base", box=(940, 570, 1020, 640))]),
            _obs("HOME", marks=[_mark(1, ui_class="btn_combat", box=(910, 110, 1000, 180)), _mark(2, ui_class="btn_base", box=(940, 570, 1020, 640))]),
            _obs("TERMINAL_MAIN", marks=[_mark(1, kind="text", text="主题曲", box=(260, 630, 360, 690)), _mark(2, kind="text", text="资源收集", box=(450, 630, 550, 690))]),
            _obs("TERMINAL_MAIN", marks=[_mark(1, kind="text", text="主题曲", box=(260, 630, 360, 690)), _mark(2, kind="text", text="资源收集", box=(450, 630, 550, 690))]),
            _obs("TERMINAL_MAIN", marks=[_mark(1, kind="text", text="战术演习", box=(260, 290, 400, 360))]),
            _obs("STAGE_MAP", marks=[_mark(1, kind="text", text="LS-1", box=(320, 360, 390, 410))]),
        ]
    )
    nav = PythonUINavigator(ctrl=ctrl, perception=SimpleNamespace(observe=lambda *a, **kw: next(seq)), guard=_safe_guard(), sleep_fn=lambda _: None)
    res = nav.go_supply_family("LS")
    assert res.ok is True
    ctrl.tap.assert_any_call(330, 325, acquire_lock=False)

    # Closed today detection returns supply_closed_today without swiping/tapping entry card.
    ctrl_closed = _make_ctrl()
    seq_closed = iter(
        [
            _obs("TERMINAL_MAIN", marks=[_mark(1, kind="text", text="主题曲", box=(260, 630, 360, 690)), _mark(2, kind="text", text="资源收集", box=(450, 630, 550, 690))]),
            _obs(
                "TERMINAL_MAIN",
                marks=[
                    _mark(1, kind="text", text="货物运送", box=(520, 290, 660, 360)),
                    _mark(2, kind="text", text="未开放", box=(530, 480, 650, 520)),
                ],
            ),
        ]
    )
    nav_closed = PythonUINavigator(ctrl=ctrl_closed, perception=SimpleNamespace(observe=lambda *a, **kw: next(seq_closed)), guard=_safe_guard(), sleep_fn=lambda _: None)
    closed_res = nav_closed.go_supply_family("CE")
    assert closed_res.ok is False
    assert closed_res.data["reason"] == "supply_closed_today"


def test_python_navigator_modal_obstacles_and_anti_loop_breaker() -> None:
    # 1. Safe newbie check-in popup closes via btn_close_x then lands on HOME.
    ctrl = _make_ctrl()
    seq = iter(
        [
            _obs(
                "POPUP_MODAL",
                marks=[_mark(1, ui_class="btn_close_x", box=(1060, 80, 1110, 130))],
                ocr_lines=["累计签到", "见习任务", "第5日领取"],
            ),
            _obs("HOME", marks=[_mark(1, ui_class="btn_combat", box=(910, 110, 1000, 180)), _mark(2, ui_class="btn_operator", box=(945, 310, 1025, 370))]),
        ]
    )
    nav = PythonUINavigator(ctrl=ctrl, perception=SimpleNamespace(observe=lambda *a, **kw: next(seq)), guard=_safe_guard(), sleep_fn=lambda _: None)
    res = nav.go_home()
    assert res.ok is True
    ctrl.tap.assert_called_once_with(1085, 105, acquire_lock=False)

    # 2. Vetoed modal (至纯源石 / 购买) returns MODAL_OBSTRUCTED with 0 taps.
    ctrl_veto = _make_ctrl()
    perc_veto = SimpleNamespace(
        observe=lambda *a, **kw: _obs(
            "POPUP_MODAL",
            marks=[_mark(1, ui_class="btn_confirm", box=(700, 500, 820, 550))],
            ocr_lines=["消耗至纯源石购买理智"],
        )
    )
    nav_veto = PythonUINavigator(ctrl=ctrl_veto, perception=perc_veto, guard=_safe_guard(), sleep_fn=lambda _: None)
    veto_res = nav_veto.go_home()
    assert veto_res.ok is False and veto_res.code == ErrorCode.MODAL_OBSTRUCTED
    ctrl_veto.tap.assert_not_called()

    # 3. Unchanged-frame anti-loop breaker aborts within <= 4 loops.
    ctrl_loop = _make_ctrl()
    static_obs = _obs("UNKNOWN", dhash="deadbeef" * 2, tokens=["unknown_static"])
    calls = {"n": 0}

    def observe_static(*a, **kw):
        calls["n"] += 1
        return static_obs

    nav_loop = PythonUINavigator(ctrl=ctrl_loop, perception=SimpleNamespace(observe=observe_static), guard=_safe_guard(), sleep_fn=lambda _: None, max_steps=12)
    loop_res = nav_loop.go_home()
    assert loop_res.ok is False
    assert calls["n"] <= 4


def test_maa_toolkit_with_python_navigator_and_fallback(tmp_path: Path) -> None:
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    ctrl.tap.return_value = True
    ctrl.swipe.return_value = True
    ctrl.screencap_bgr.return_value = _frame()

    runner = create_autospec(MaaRunnerProtocol, instance=True)
    runner.run_cli.return_value = (0, "AllTasksCompleted", "")
    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    mem = CoalaMemory(tmp_path / "mem")
    mem.record_cleared_stage("1-4", stars=3)
    mem.record_cleared_stage("LS-1", stars=3)
    guard = _safe_guard()
    gd = _sample_gamedata()

    ui_nav = MagicMock()
    ui_nav.fallback_to_maa = True
    ui_nav.navigate.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"steps": ["arrived:HOME"], "nav_engine": "python_ov"})
    ui_nav.go_episode.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"steps": ["arrived:episode_1"], "nav_engine": "python_ov"})
    ui_nav.go_supply_family.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"steps": ["arrived:supply_LS"], "nav_engine": "python_ov"})

    toolkit = MaaToolkit(
        ctrl,
        runner,
        mem,
        guard,
        gd,
        DeviceLock(tmp_path / "dl.lock"),
        maa_config_dir=tmp_path / "cfg",
        perception=perc,
        ui_navigator=ui_nav,
        sleep_fn=lambda _: None,
    )

    # 1. maa_navigate("home") uses PythonUINavigator, zero MaaCore Custom call.
    perc.observe.return_value = _obs("HOME", ocr_lines=["首页"])
    res_home = toolkit.maa_navigate("home")
    assert res_home.ok is True
    assert res_home.data["nav_engine"] == "python_ov"
    runner.run_cli.assert_not_called()

    # 2. maa_navigate("stage", stage="1-5") uses go_episode(1) + map tap, zero MaaCore Custom call.
    mark_15 = _mark(1, kind="text", text="1-5", box=(500, 320, 560, 360))
    perc.observe.side_effect = [
        _obs("HOME", ocr_lines=["首页"]),
        _obs("STAGE_MAP", marks=[mark_15], ocr_lines=["1-5"]),
        _obs("STAGE_DETAIL", ocr_lines=["1-5", "开始行动"]),
        _obs("STAGE_DETAIL", ocr_lines=["1-5", "开始行动"]),
    ]
    res_15 = toolkit.maa_navigate("stage", stage="1-5")
    assert res_15.ok is True
    assert res_15.data["nav_engine"] == "python_ov"
    ui_nav.go_episode.assert_called_once_with(1)
    runner.run_cli.assert_not_called()

    # 3. maa_navigate("stage", stage="LS-1") and maa_daily(["fight"], fight_stage="LS-1") use go_supply_family("LS").
    mark_ls1 = _mark(1, kind="text", text="LS-1", box=(400, 320, 470, 360))
    perc.observe.side_effect = [
        _obs("HOME", ocr_lines=["首页"]),
        _obs("STAGE_MAP", marks=[mark_ls1], ocr_lines=["LS-1"]),
        _obs("STAGE_DETAIL", ocr_lines=["LS-1", "开始行动"]),
        _obs("STAGE_DETAIL", ocr_lines=["LS-1", "开始行动"]),
    ]
    res_ls1 = toolkit.maa_navigate("stage", stage="LS-1")
    assert res_ls1.ok is True
    assert res_ls1.data["nav_engine"] == "python_ov"

    perc.observe.side_effect = [
        _obs("HOME", ocr_lines=["首页"]),
        _obs("HOME", ocr_lines=["首页"]),
        _obs("STAGE_MAP", marks=[mark_ls1], ocr_lines=["LS-1"]),
        _obs("STAGE_DETAIL", ocr_lines=["LS-1", "开始行动"]),
    ]
    daily_res = toolkit.maa_daily(modules=["fight"], fight_stage="LS-1")
    assert daily_res.ok is True
    # Only Fight task runs via MAA CLI; navigation never touches MaaCore GoSupplyLS!
    assert runner.run_cli.call_count == 1
    assert ui_nav.go_supply_family.call_count == 2

    # 4. Graceful fallback to MaaCore when python_ov fails (fallback_to_maa=True), and NO fallback on SAFETY_BLOCKED.
    runner.run_cli.reset_mock()
    ui_nav.navigate.return_value = ToolResult(ok=False, code=ErrorCode.MAA_FAILED, error="nav fail")
    perc.observe.side_effect = None
    perc.observe.return_value = _obs("HOME", ocr_lines=["首页"])
    fb_res = toolkit.maa_navigate("home")
    assert fb_res.ok is True
    assert fb_res.data["nav_engine"] == "python_ov_fallback_maa"
    assert runner.run_cli.call_count == 1

    runner.run_cli.reset_mock()
    ui_nav.navigate.return_value = ToolResult(ok=False, code=ErrorCode.SAFETY_BLOCKED, error="安全拦截")
    sec_res = toolkit.maa_navigate("home")
    assert sec_res.ok is False and sec_res.code == ErrorCode.SAFETY_BLOCKED
    runner.run_cli.assert_not_called()


def test_step1_regressions_operator_list_not_levelup_and_checkin_popup_close(tmp_path: Path) -> None:
    # 1. FastOperatorSkills._is_levelup_screen rejects OPERATOR_LIST even with spurious exp_card_slot box.
    skills = FastOperatorSkills(
        ctrl=_make_ctrl(),
        perception=SimpleNamespace(),
        ocr=None,
        gamedata=_sample_gamedata(),
        guard=_safe_guard(),
        memory=CoalaMemory(tmp_path / "mem_skills"),
        device_lock=DeviceLock(tmp_path / "sk.lock"),
        sleep_fn=lambda _: None,
    )
    list_with_spurious_exp = _obs(
        "POPUP_MODAL",
        marks=[_mark(1, ui_class="exp_card_slot", box=(100, 500, 190, 600))],
        ocr_lines=["稀有度", "职业", "自定义排序", "阿米娅", "玫兰莎"],
    )
    assert skills._is_levelup_screen(list_with_spurious_exp) is False

    real_levelup = _obs(
        "OPERATOR_LEVELUP",
        marks=[
            _mark(1, ui_class="exp_card_slot", box=(56, 538, 158, 646)),
            _mark(2, ui_class="exp_card_slot", box=(196, 538, 298, 646)),
        ],
        ocr_lines=["LV 1 / 50", "提升等级"],
    )
    assert skills._is_levelup_screen(real_levelup) is True

    # 2. System1Reflex closes newbie check-in POPUP_MODAL via btn_close_x, still vetoes if 源石/购买 appears.
    reflex = System1Reflex()
    safe_checkin = {
        "scene": "POPUP_MODAL",
        "scene_confidence": 0.90,
        "ocr_lines": ["累计签到", "见习任务", "第5日领取"],
        "marks": [{"id": 7, "cls": "btn_close_x", "conf": 0.92, "text": ""}],
    }
    dec = reflex.decide(safe_checkin)
    assert dec is not None
    assert dec.rule == "modal_announcement_close"
    assert dec.action == {"type": "click_mark", "mark_id": 7}

    vetoed_checkin = {
        "scene": "POPUP_MODAL",
        "scene_confidence": 0.90,
        "ocr_lines": ["累计签到", "见习任务", "购买至纯源石"],
        "marks": [{"id": 7, "cls": "btn_close_x", "conf": 0.92, "text": ""}],
    }
    assert reflex.decide(vetoed_checkin) is None


def test_smoke_navigate_endpoint(tmp_path: Path) -> None:
    guard = _safe_guard()
    guard.status.return_value = SimpleNamespace(
        enabled=False,
        halted=False,
        halt_reason="",
        halted_at="",
        allow_orundum_gacha=False,
    )
    mem = CoalaMemory(tmp_path / "mem_web")
    toolkit = MagicMock()
    toolkit.maa_navigate.return_value = ToolResult(
        ok=True,
        code=ErrorCode.OK,
        data={
            "target": "stage",
            "stage": "1-5",
            "nav_engine": "python_ov",
            "nav_steps": ["tap:theme_tab@316,659", "arrived:episode_1"],
            "task_names": ["python_nav", "episode:1"],
            "nav_status": "opened_stage_detail",
            "ocr_lines": ["1-5", "开始行动"],
        },
        latency_ms=420,
    )
    runtime = SimpleNamespace(
        guard=guard,
        memory=mem,
        maa_toolkit=toolkit,
        running=False,
        busy=False,
        phase=AutonomyPhase.IDLE,
        config=RuntimeConfig(enabled=False, continuous=True, allow_orundum_gacha=False),
        system1_reflex=None,
        get_status=lambda: None,
        get_events=lambda **kw: [],
    )
    ctrl = _make_ctrl()
    ctrl.status.return_value = {"connected": True, "adb_target": "emulator-5554"}
    app = create_app(
        runtime=runtime,
        ctrl=ctrl,
        guard=guard,
        memory=mem,
        device_lock=DeviceLock(tmp_path / "web.lock"),
        auto_start_lifespan=False,
    )
    client = TestClient(app)
    resp = client.post("/api/v3/smoke/navigate", json={"target": "stage", "stage": "1-5"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["nav_engine"] == "python_ov"
    assert body["stage"] == "1-5"
    assert body["nav_status"] == "opened_stage_detail"
    assert body["ocr_sample"] == ["1-5", "开始行动"]


def test_python_navigator_theme_chapter_select_v2791() -> None:
    # 1. go_episode(1) switches EP 00 -> EP 01 on THEME_CHAPTER_SELECT then taps 前往章节.
    ctrl1 = _make_ctrl()
    theme_marks_ep00_sel = [
        _mark(1, kind="text", text="本章回想", box=(50, 100, 160, 140)),
        _mark(2, kind="text", text="EP", box=(970, 95, 1015, 140)),
        _mark(3, kind="text", text="00", box=(970, 142, 1015, 185)),
        _mark(4, kind="text", text="黑暗时代上", box=(860, 195, 1140, 245)),
        _mark(5, kind="text", text="EP", box=(335, 602, 375, 632)),
        _mark(6, kind="text", text="00", box=(335, 633, 375, 658)),
        _mark(7, kind="text", text="EP", box=(545, 602, 585, 632)),
        _mark(8, kind="text", text="01", box=(545, 633, 585, 658)),
        _mark(9, kind="text", text="黑暗时代下", box=(500, 660, 630, 695)),
        _mark(10, kind="text", text="前往章节", box=(1040, 585, 1210, 645)),
    ]
    theme_marks_ep01_sel = [
        _mark(1, kind="text", text="本章回想", box=(50, 100, 160, 140)),
        _mark(2, kind="text", text="EP", box=(970, 95, 1015, 140)),
        _mark(3, kind="text", text="01", box=(970, 142, 1015, 185)),
        _mark(10, kind="text", text="前往章节", box=(1040, 585, 1210, 645)),
    ]
    seq1 = iter(
        [
            _obs("TERMINAL_MAIN", marks=[_mark(1, kind="text", text="主题曲", box=(220, 630, 325, 695)), _mark(2, kind="text", text="资源收集", box=(410, 630, 505, 695))]),
            _obs("UNKNOWN", marks=theme_marks_ep00_sel, ocr_lines=["本章回想", "EP", "00", "黑暗时代上", "前往章节"]),
            _obs("UNKNOWN", marks=theme_marks_ep01_sel, ocr_lines=["本章回想", "EP", "01", "前往章节"]),
            _obs("STAGE_MAP", marks=[_mark(1, kind="text", text="当前进度 EPISODE 01", box=(1025, 645, 1140, 705))]),
        ]
    )
    nav1 = PythonUINavigator(ctrl=ctrl1, perception=SimpleNamespace(observe=lambda *a, **kw: next(seq1)), guard=_safe_guard(), sleep_fn=lambda _: None)
    res1 = nav1.go_episode(1)
    assert res1.ok is True
    assert res1.data["episode"] == 1
    tapped_coords = [c.args for c in ctrl1.tap.call_args_list]
    assert (272, 662) in tapped_coords
    assert (565, 645) in tapped_coords
    assert (1125, 615) in tapped_coords

    # 2. go_episode(0) when EP 00 is ALREADY selected taps 前往章节 directly without tapping bottom bar.
    ctrl2 = _make_ctrl()
    seq2 = iter(
        [
            _obs("UNKNOWN", marks=theme_marks_ep00_sel, ocr_lines=["本章回想", "EP", "00", "黑暗时代上", "前往章节"]),
            _obs("STAGE_MAP", marks=[_mark(1, kind="text", text="EPISODE 00", box=(1025, 645, 1140, 705))]),
        ]
    )
    nav2 = PythonUINavigator(ctrl=ctrl2, perception=SimpleNamespace(observe=lambda *a, **kw: next(seq2)), guard=_safe_guard(), sleep_fn=lambda _: None)
    res2 = nav2.go_episode(0)
    assert res2.ok is True
    ctrl2.tap.assert_called_once_with(1125, 615, acquire_lock=False)


def test_python_navigator_exact_m4_ppocr_stacked_switcher_and_dual_dark_tabs() -> None:
    # 1. Exact PPOCR layout from M4 obs_20261201_234453 (STAGE_MAP Ep 00 stacked EPISODE/00 and EPISODE/01).
    ctrl_sw = _make_ctrl()
    sw_marks_ep00 = [
        _mark(1, kind="text", text="当前进度", box=(1039, 625, 1129, 657)),
        _mark(2, kind="text", text="EPISODE", box=(1056, 652, 1115, 670)),
        _mark(3, kind="text", text="EPISODE", box=(1160, 651, 1220, 670)),
        _mark(4, kind="text", text="00", box=(1059, 669, 1111, 700)),
        _mark(5, kind="text", text="01", box=(1164, 666, 1213, 702)),
    ]
    sw_marks_ep01 = [
        _mark(1, kind="text", text="当前进度", box=(1039, 625, 1129, 657)),
        _mark(2, kind="text", text="EPISODE", box=(1056, 652, 1115, 670)),
        _mark(3, kind="text", text="01", box=(1059, 669, 1111, 700)),
    ]
    seq_sw = iter([_obs("STAGE_MAP", marks=sw_marks_ep00), _obs("STAGE_MAP", marks=sw_marks_ep01)])
    nav_sw = PythonUINavigator(ctrl=ctrl_sw, perception=SimpleNamespace(observe=lambda *a, **kw: next(seq_sw)), guard=_safe_guard(), sleep_fn=lambda _: None)
    res_sw = nav_sw.go_episode(1)
    assert res_sw.ok is True
    ctrl_sw.tap.assert_called_once_with(1188, 684, acquire_lock=False)

    # 2. Exact PPOCR layout from M4 obs_20261201_234446 (THEME_CHAPTER_SELECT dual '黑暗时代' bottom tabs + '黑暗时代正' header).
    ctrl_th = _make_ctrl()
    th_marks = [
        _mark(1, kind="text", text="本章回想", box=(50, 100, 160, 140)),
        _mark(2, kind="text", text="黑暗时代正", box=(855, 175, 1158, 257)),
        _mark(3, kind="text", text="黑暗时代", box=(286, 641, 436, 688)),
        _mark(4, kind="text", text="黑暗时代", box=(505, 642, 626, 677)),
        _mark(5, kind="text", text="前往章节", box=(1084, 591, 1184, 638)),
    ]
    seq_th = iter(
        [
            _obs("UNKNOWN", marks=th_marks, ocr_lines=["本章回想", "黑暗时代正", "黑暗时代", "前往章节"]),
            _obs("UNKNOWN", marks=th_marks, ocr_lines=["本章回想", "黑暗时代", "前往章节"]),
            _obs("STAGE_MAP", marks=sw_marks_ep01),
        ]
    )
    nav_th = PythonUINavigator(ctrl=ctrl_th, perception=SimpleNamespace(observe=lambda *a, **kw: next(seq_th)), guard=_safe_guard(), sleep_fn=lambda _: None)
    res_th = nav_th.go_episode(1)
    assert res_th.ok is True
    assert [c.args for c in ctrl_th.tap.call_args_list] == [(565, 659), (1134, 614)]

"""Regression tests for Batch 3 safety, planner, battle, streaming, dataset & persistence fixes."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, create_autospec

import numpy as np
import pytest

from ak_v3.brain.llm_client import OpenCodeLLMClient, discover_astrbot_provider
from ak_v3.brain.memory import CoalaMemory
from ak_v3.brain.tools import ToolRegistry
from ak_v3.contracts import (
    BattleHUDState,
    BattleSubState,
    DeviceControllerProtocol,
    ErrorCode,
    PageSignature,
    PerceptionEngineProtocol,
    PerceptionObservation,
    UIMark,
)
from ak_v3.dataset.pipeline import box_1000_to_xyxy, clamp_xyxy, export_training_bundle
from ak_v3.dataset.recorder import PassiveDatasetRecorder
from ak_v3.device.video_stream import AnnexBAccessUnitSplitter
from ak_v3.engines.auto_planner import TacticalAutoPlanner
from ak_v3.engines.battle_engine import TacticalBattleEngine
from ak_v3.engines.ui_toolkit import UIToolkit
from ak_v3.gamedata import GameDataIndex
from ak_v3.guard import DeviceLock, SafetyGuard
from ak_v3.perception.hud import BattleHUDParser

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def test_guard_benign_originite_lore_and_crossline_refill_block(tmp_path: Path) -> None:
    guard = SafetyGuard(tmp_path / "guard.json")

    # Originite Prime is a renewable in-game resource (not cash) and must never trigger a false halt
    # under either default disabled mode or opt-in enabled mode.
    for enabled in (False, True):
        guard.set_enabled(enabled)
        lore = guard.check_screen_safety(["使用干员拦截源石虫", "活性源石地板会造成伤害", "源石病感染者"])
        assert lore.safe is True
        refill = guard.check_screen_safety(["理智不足", "是否消耗 1", "至纯源石", "恢复理智 135"])
        assert refill.safe is True
        depot = guard.check_screen_safety(["仓库", "至纯源石", "12", "合成玉", "6000"])
        assert depot.safe is True
        credit_buy = guard.check_screen_safety(["信用交易所", "龙门币", "售价 50 信用", "购买物品"])
        assert credit_buy.safe is True


def test_ui_toolkit_raw_tap_blocked_on_unsafe_mark(tmp_path: Path) -> None:
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    guard = SafetyGuard(tmp_path / "guard.json")
    ui = UIToolkit(ctrl, perc, guard, DeviceLock(tmp_path / "ui.lock"), sleep_fn=lambda _: None)

    # 1) Even with default guard disabled, genuine anti-bot CAPTCHA marks block raw taps.
    captcha_mark = UIMark(
        id=1,
        kind="button",
        text="请完成人机验证",
        box=(500, 400, 760, 480),
        cx=630,
        cy=440,
        confidence=0.99,
        source="ocr",
    )
    obs = PerceptionObservation(
        timestamp=0.0,
        marks=[captcha_mark],
        ocr_lines=["请完成人机验证"],
        signature=PageSignature(dhash="0" * 16),
    )
    ui.publish_external_observation(obs, np.full((720, 1280, 3), 80, dtype=np.uint8))

    res = ui.ui_act([{"type": "tap", "x": 620, "y": 440}])
    assert res.ok is False
    assert res.code == ErrorCode.SAFETY_BLOCKED
    ctrl.tap.assert_not_called()

    # 2) When opt-in guard is enabled, real-money payment checkout marks also block raw taps.
    guard.set_enabled(True)
    pay_mark = UIMark(
        id=2,
        kind="button",
        text="微信支付",
        box=(500, 400, 760, 480),
        cx=630,
        cy=440,
        confidence=0.99,
        source="ocr",
    )
    obs_pay = PerceptionObservation(
        timestamp=1.0,
        marks=[pay_mark],
        ocr_lines=["微信支付"],
        signature=PageSignature(dhash="1" * 16),
    )
    ui.publish_external_observation(obs_pay, np.full((720, 1280, 3), 80, dtype=np.uint8))
    res_pay = ui.ui_act([{"type": "tap", "x": 620, "y": 440}])
    assert res_pay.ok is False
    assert res_pay.code == ErrorCode.SAFETY_BLOCKED
    ctrl.tap.assert_not_called()


def test_auto_planner_level_weight_and_zero_deploy_guard() -> None:
    gd = GameDataIndex(DATA_DIR)
    planner = TacticalAutoPlanner(gd)
    box = [
        {"name": "芬", "elite": 0, "level": 20, "rarity": 3, "own": True},
        {"name": "清道夫", "elite": 0, "level": 1, "rarity": 4, "own": True},
    ]
    grid = planner._build_map_grid("1-5")
    cands = planner._prepare_candidates(grid, box, is_predefined=False)
    # Trained E0Lv20 3★ (36 + 90 = 126 + 12 pioneer = 138) MUST outrank untrained E0Lv1 4★ (48 + 4.5 + 12 = 64.5)
    assert cands[0].name == "芬"

    with pytest.raises(AssertionError, match="0 deployments"):
        planner._self_validate(grid, [], {"actions": [{"type": "SkillDaemon"}]})


def test_gamedata_unknown_event_code_not_misclassified_as_main() -> None:
    gd = GameDataIndex(DATA_DIR)
    assert gd.stage_episode("EX2-3") is None
    assert gd.stage_episode("IW-EX-8") is None
    assert gd.stage_episode("9-19") == 9
    assert gd.stage_episode("S16-1") == 16
    assert gd.stage_episode("H17-99") == 17


def test_battle_engine_restart_reset_non_battle_guard_and_disconnect(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR, tile_pos_dir=REPO_ROOT / "data" / "tile_pos" if (REPO_ROOT / "data" / "tile_pos").is_dir() else None)
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    perc.observe.return_value = PerceptionObservation(
        timestamp=0.0,
        marks=[],
        ocr_lines=["首页"],
        signature=PageSignature(dhash="0" * 16),
    )
    hud_parser = create_autospec(BattleHUDParser, instance=True)
    mem = CoalaMemory(tmp_path / "mem")
    guard = SafetyGuard(tmp_path / "guard.json")
    engine = TacticalBattleEngine(
        ctrl, perc, hud_parser, gd, mem, guard, DeviceLock(tmp_path / "b.lock"), sleep_fn=lambda _: None
    )

    # Mock minimal geometry so test doesn't depend on optional Tile-Pos directory
    from ak_v3.contracts import StageMapGeometry, TileProjection

    geom = StageMapGeometry(
        stage_id="main_01-05",
        stage_code="1-5",
        width=6,
        height=4,
        view0_cam=(0.0, 0.0, -10.0),
        view1_cam=(1.0, 0.0, -10.0),
        tiles={
            "2,2": TileProjection(
                col=2, row=2, tile_key="tile_road", buildable_type=1, height_type=0, view0=(640, 360), view1=(600, 360)
            )
        },
    )
    engine._load_geometry = lambda _code, _t0: (geom, None)  # type: ignore[method-assign]

    frame = np.full((720, 1280, 3), 60, dtype=np.uint8)
    ctrl.screencap_bgr.return_value = frame

    # 1. battle_deploy rejects NON_BATTLE cleanly
    hud_parser.parse_hud.return_value = BattleHUDState(sub_state=BattleSubState.NON_BATTLE)
    res_nb = engine.battle_deploy("1-5", card_xy=[1200, 660], tile=[2, 2], direction="right")
    assert res_nb.ok is False
    assert res_nb.code == ErrorCode.MODAL_OBSTRUCTED

    # 2. Same-stage restart after DEFEAT resets _deployed & _victory_recorded once FREE_COMBAT starts
    engine._stage_code = "1-5"
    engine._outcome = BattleSubState.DEFEAT
    engine._deployed["2,2"] = "芬"
    engine._victory_recorded = True
    hud_parser.parse_hud.return_value = BattleHUDState(dp=20, hp=3, paused=True, sub_state=BattleSubState.FREE_COMBAT)
    hud_parser.scan_hand_slots.return_value = []
    obs_res = engine.battle_observe("1-5", auto_pause=False)
    assert obs_res.ok is True
    assert engine._deployed == {}
    assert engine._victory_recorded is False

    # 3. battle_wait returns DEVICE_DISCONNECTED when screencap returns None mid-wait
    ctrl.screencap_bgr.side_effect = [frame, None]
    hud_parser.parse_hud.return_value = BattleHUDState(dp=10, hp=3, paused=False, sub_state=BattleSubState.FREE_COMBAT)
    wait_res = engine.battle_wait("1-5", until_dp=25, max_seconds=2.0, auto_pause=False)
    assert wait_res.ok is False
    assert wait_res.code == ErrorCode.DEVICE_DISCONNECTED


def test_video_splitter_caps_corrupted_tail() -> None:
    splitter = AnnexBAccessUnitSplitter()
    huge = b"\x00\x00\x00\x01\x41" + (b"\xff" * (5 * 1024 * 1024))
    assert splitter.feed(huge) == []
    assert len(splitter._tail) <= 3


def test_dataset_recorder_and_pipeline_safety(tmp_path: Path) -> None:
    # 1. Recorder: rich metadata supersedes identical empty bg snapshot & non-JSON-serializable extra doesn't orphan JPEG
    rec = PassiveDatasetRecorder(tmp_path / "ds", enabled=True, flush_batch_size=100, flush_interval_s=60.0)
    try:
        frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
        id1 = rec.record_observation(frame, source="idle_bg")
        id2 = rec.record_observation(frame, source="ui_observe", ocr_lines=["开始行动"], extra={"path": Path("/x")})
        assert id1 is not None and id2 is not None
        assert rec.flush() == 2
    finally:
        rec.close()

    # 2. Pipeline: NaN/inf rejected in clamp_xyxy & box_1000_to_xyxy; self-wipe guarded
    assert clamp_xyxy([float("nan"), 0, 100, 100]) is None
    assert box_1000_to_xyxy([0, float("inf"), 500, 500]) is None
    with pytest.raises(ValueError, match="Unsafe export"):
        export_training_bundle(tmp_path / "ds", tmp_path / "ds")
    with pytest.raises(ValueError, match="Unsafe export"):
        export_training_bundle(tmp_path / "ds", tmp_path)


def test_llm_client_null_config_and_memory_case_insensitive_copilots(tmp_path: Path) -> None:
    cfg = tmp_path / "cmd_config.json"
    cfg.write_text(
        '{"provider_sources": null, "provider": [{"id": "p1", "enable": true, "key": ["", ""], "api_key": "sk-good", "model": "deepseek-v4.1-flash", "api_base": "https://opencode.ai/v1"}]}',
        encoding="utf-8",
    )
    prov = discover_astrbot_provider(config_path=cfg, preferred_provider_id="p1")
    assert prov is not None and prov.api_key == "sk-good"

    created: list[dict] = []
    client = OpenCodeLLMClient(
        api_key="sk-1",
        base_url="https://opencode.ai/v1",
        model="m1",
        client_factory=lambda **kw: created.append(kw) or MagicMock(),
    )
    client._ensure_client()
    client.reconfigure(model="m2")
    client._ensure_client()
    assert len(created) == 2
    assert client.model == "m2"

    mem = CoalaMemory(tmp_path / "mem")
    saved = mem.save_copilot("ls-1", "test_plan", {"stage_name": "wk_kc_1", "actions": [{"type": "Deploy"}]})
    assert "/LS-1/" in saved
    assert len(mem.list_copilots("ls-1")) == 1
    assert len(mem.list_copilots("LS-1")) == 1

    # ToolRegistry inspect.signature: does NOT swallow internal TypeError inside battle_wait!
    be = MagicMock()
    be.battle_wait = lambda stage_code, until_dp=None, max_seconds=8.0, auto_pause=True, until_end=False, ensure_2x=True, auto_skill=True: (_ for _ in ()).throw(TypeError("boom"))
    reg = ToolRegistry(
        ui_toolkit=MagicMock(),
        battle_engine=be,
        maa_toolkit=MagicMock(),
        gamedata=MagicMock(),
        memory=mem,
        guard=SafetyGuard(tmp_path / "g2.json"),
        skills_dir=tmp_path,
    )
    res = reg.dispatch("battle_wait", {"stage_code": "1-5", "max_seconds": None})
    assert res.ok is False and res.code == ErrorCode.INTERNAL_ERROR and "boom" in res.error


def test_live_fixes_auto_planner_medic_order_and_variant_skip(tmp_path: Path) -> None:
    from ak_v3.contracts import BattleHUDState, BattleSubState, ToolResult
    from ak_v3.device.controller import DeviceLock
    from ak_v3.engines.auto_planner import TacticalAutoPlanner
    from ak_v3.engines.maa_toolkit import MaaToolkit

    gd_dir = next(Path(".").rglob("operators_compact.json")).parent
    gd = GameDataIndex(gd_dir)
    box = [
        {"id": "char_002_amiya", "level": 22, "name": "阿米娅", "own": True, "rarity": 5, "elite": 0},
        {"id": "char_208_melan", "level": 17, "name": "玫兰莎", "own": True, "rarity": 3, "elite": 0},
        {"id": "char_128_plosis", "level": 10, "name": "白面鸮", "own": True, "rarity": 5, "elite": 0},
        {"id": "char_120_hibisc", "level": 10, "name": "芙蓉", "own": True, "rarity": 3, "elite": 0},
        {"id": "char_199_yak", "level": 10, "name": "角峰", "own": True, "rarity": 4, "elite": 0},
        {"id": "char_122_beagle", "level": 10, "name": "米格鲁", "own": True, "rarity": 3, "elite": 0},
        {"id": "char_500_noirc", "level": 10, "name": "黑角", "own": True, "rarity": 2, "elite": 0},
        {"id": "char_123_fang", "level": 10, "name": "芬", "own": True, "rarity": 3, "elite": 0},
        {"id": "char_192_falco", "level": 10, "name": "翎羽", "own": True, "rarity": 3, "elite": 0},
        {"id": "char_502_nblade", "level": 10, "name": "夜刀", "own": True, "rarity": 2, "elite": 0},
        {"id": "char_235_jesica", "level": 10, "name": "杰西卡", "own": True, "rarity": 4, "elite": 0},
        {"id": "char_211_adnach", "level": 10, "name": "安德切尔", "own": True, "rarity": 3, "elite": 0},
    ]
    planner = TacticalAutoPlanner(gd)
    variants = {v.variant_id: v for v in planner.generate_variants("1-5", box)}
    # Primary Medic #1 deploys by #6 (never pushed to #8/#9 behind 2nd sniper or backup defenders)
    for vid in ("variant_a_pocket", "variant_c_heavy_defense"):
        orders = {p.name: p.order for p in variants[vid].placements}
        assert orders["白面鸮"] <= 6, f"{vid} delayed primary medic: {orders}"
        assert "阿米娅" in orders, f"{vid} omitted carry caster Amiya"
        snipers_before_medic = [
            p.name for p in variants[vid].placements
            if p.profession == "狙击" and p.order < orders["白面鸮"]
        ]
        assert len(snipers_before_medic) <= 1, f"{vid} placed multiple snipers before primary medic: {snipers_before_medic}"

    # maa_auto_battle skips already-failed variant_a_pocket using deterministic filename / failed_targets
    # and fully dismisses multi-tap DEFEAT screens before retrying.
    mem = CoalaMemory(tmp_path / "mem_auto")
    mem.save_box(box)
    ctrl = MagicMock()
    ctrl.external_maa_busy = False
    ctrl.screencap_bgr.return_value = np.full((720, 1280, 3), 80, dtype=np.uint8)
    hud_parser = MagicMock()
    hud_parser.parse_hud.side_effect = [
        BattleHUDState(sub_state=BattleSubState.NON_BATTLE),  # idx=1 _ensure_exited_battle_for_plan
        BattleHUDState(sub_state=BattleSubState.DEFEAT),      # idx=2 tap 1 still defeat
        BattleHUDState(sub_state=BattleSubState.NON_BATTLE),  # idx=2 tap 2 cleared
        BattleHUDState(sub_state=BattleSubState.NON_BATTLE),  # stable after the transition
    ]
    tk = MaaToolkit(
        runner=MagicMock(),
        ctrl=ctrl,
        device_lock=DeviceLock(tmp_path / "dev.lock"),
        guard=SafetyGuard(tmp_path / "g_auto.json"),
        memory=mem,
        gamedata=gd,
        maa_config_dir=tmp_path / "maa" / "config",
        hud_parser=hud_parser,
        sleep_fn=lambda _s: None,
    )
    tk._record_stage_failure("1-5", "/maa_state/cache/plans/1-5_variant_a_pocket_old123.json", "作战失败/理智返还")
    called_paths: list[str] = []

    def _fake_copilot(path, **_kw):
        called_paths.append(Path(path).name)
        if len(called_paths) == 1:
            return ToolResult(ok=False, code=ErrorCode.VERIFICATION_FAILED, error="defeat", data={"battle_outcome": "defeat", "battle_progress": {"kill_ratio": 0.4}})
        return ToolResult(ok=True, code=ErrorCode.OK, data={"stage_code": "1-5"})

    tk.maa_copilot = _fake_copilot  # type: ignore[method-assign]
    res = tk.maa_auto_battle("1-5", max_attempts=2, auto_navigate=True)
    assert res.ok is True
    assert called_paths[0].startswith("1-5_variant_c_heavy_defense_")
    assert called_paths[1].startswith("1-5_variant_b_early_rush_")
    # Dismissed multi-tap DEFEAT screen twice on idx=2
    assert sum(1 for c in ctrl.tap.call_args_list if c.args[:2] == (640, 560)) == 2


def test_live_fixes_orchestrator_resource_hint_and_oneshot_runtime_cap(tmp_path: Path) -> None:
    import time
    from ak_v3.brain.orchestrator import classify_failure
    from ak_v3.brain.react_agent import CycleResult
    from ak_v3.brain.runtime import AutonomousRuntime
    from ak_v3.contracts import AutonomyPhase, FailureCategory, MissionReport, RuntimeConfig, ToolResult

    cat, hint = classify_failure(
        ToolResult(ok=False, code=ErrorCode.VERIFICATION_FAILED, error="作战记录不足，无法升级"),
        kind="raise_operator",
    )
    assert cat == FailureCategory.RESOURCE_EXHAUSTED.value
    assert "严禁" in hint and "raise_operator" in hint

    # One-shot continuous=False run stops cleanly after repeated identical failure instead of ping-ponging forever.
    mem = CoalaMemory(tmp_path / "rt_mem")
    mem.save_runtime_config(RuntimeConfig(enabled=True, continuous=False, strategic_mode=True, inter_cycle_seconds=0))
    guard = SafetyGuard(tmp_path / "rt_guard.json")
    orch = MagicMock()
    pending_calls = {"n": 0}

    def _has_pending():
        return pending_calls["n"] > 0

    def _exec_next(**_kw):
        pending_calls["n"] = max(0, pending_calls["n"] - 1)
        return MissionReport(
            mission_id="m-1",
            kind="push_stage",
            target="1-5",
            status="failed",
            failure_category=FailureCategory.COMBAT_MID_DEFEAT.value,
            summary="1-5 作战失败",
            timestamp="2026-12-01T19:00:00+08:00",
        )

    orch.has_pending_missions.side_effect = _has_pending
    orch.run_next_mission.side_effect = _exec_next
    orch.queue_status.return_value = {"pending": 0}

    agent = MagicMock()
    agent_calls = {"n": 0}

    def _run_cycle(objective="", max_steps=6, stop_event=None, emit_event=None, on_vision_frame=None, yield_requested=None, mode="strategic", current_scene="", mission_report=None, queue_status=None):
        agent_calls["n"] += 1
        pending_calls["n"] = 1
        return CycleResult(phase=AutonomyPhase.RUNNING, outcome="progress", summary="enqueued")

    agent.run_cycle = _run_cycle
    rt = AutonomousRuntime(
        ctrl=MagicMock(),
        perception=MagicMock(),
        ui_toolkit=MagicMock(),
        battle_engine=MagicMock(),
        maa_toolkit=MagicMock(),
        maa_runner=MagicMock(),
        gamedata=MagicMock(),
        memory=mem,
        guard=guard,
        llm_client=MagicMock(),
        skills_dir=tmp_path,
    )
    rt.agent = agent  # type: ignore[assignment]
    rt.orchestrator = orch  # type: ignore[assignment]
    try:
        rt.start(objective="测试单次防死循环", continuous=False)
        for _ in range(80):
            st = rt.get_status()
            if not st.running:
                break
            time.sleep(0.05)
        st = rt.get_status()
        assert st.running is False
        assert st.phase == AutonomyPhase.IDLE
        assert agent_calls["n"] <= 3
    finally:
        rt.close()


def test_dafeiyu_nav_json_static_redlines() -> None:
    import json
    nav_path = Path(__file__).resolve().parents[1] / "ak_v3" / "maa_nav_tasks" / "resource" / "tasks" / "dafeiyu_nav.json"
    tasks = json.loads(nav_path.read_text(encoding="utf-8"))
    screen_area = 1280 * 720

    # 1. Every OcrDetect task MUST have a tight valid [x, y, w, h] roi (< 50% of screen area).
    for name, task in tasks.items():
        if task.get("algorithm") == "OcrDetect":
            roi = task.get("roi")
            assert isinstance(roi, list) and len(roi) == 4, f"{name} missing 4-int roi: {roi!r}"
            x, y, w, h = roi
            assert all(isinstance(v, int) for v in (x, y, w, h)), f"{name} non-int roi: {roi!r}"
            assert w > 0 and h > 0, f"{name} non-positive roi: {roi!r}"
            assert w * h < 0.50 * screen_area, f"{name} roi too large ({w * h} px^2 >= 50% screen)"

    # 2. In Dafeiyu@GoTerminal["next"], DismissSettlement MUST appear after cheap template/QuickSwitch nodes.
    go_terminal_next = tasks["Dafeiyu@GoTerminal"]["next"]
    dismiss_idx = go_terminal_next.index("Dafeiyu@GoTerminal@DismissSettlement")
    for cheap_node in (
        "Dafeiyu@TerminalStop",
        "Dafeiyu@EnterTerminalFromHome",
        "Dafeiyu@TerminalStop@QuickSwitch@ToTerminal#next",
    ):
        assert go_terminal_next.index(cheap_node) < dismiss_idx, (
            f"DismissSettlement ({dismiss_idx}) must appear after {cheap_node}"
        )

    # 3. Dafeiyu@Episode0 and Dafeiyu@Episode1 exist, have valid next targets, and never call ClickChapterNew.
    def _collect_reachable(root: str) -> list[str]:
        visited: list[str] = []
        stack = [root]
        while stack:
            cur = stack.pop()
            if cur in visited or cur not in tasks:
                continue
            visited.append(cur)
            for nxt in tasks[cur].get("next", []):
                stack.append(nxt)
        return visited

    for ep_task in ("Dafeiyu@Episode0", "Dafeiyu@Episode1"):
        assert ep_task in tasks
        nxt_list = tasks[ep_task].get("next") or []
        assert len(nxt_list) > 0
        for nxt in nxt_list:
            assert nxt == "Stop" or nxt in tasks, f"{ep_task} invalid next target {nxt!r}"
        reachable = _collect_reachable(ep_task)
        for node in reachable:
            assert "ClickChapterNew" not in node
            assert "ClickChapterNew" not in (tasks[node].get("next") or [])


def test_maa_daily_normalizes_common_aliases_and_rejects_unknown(tmp_path: Path) -> None:
    from ak_v3.contracts import MaaRunnerProtocol, MemoryStoreProtocol
    from ak_v3.engines.maa_toolkit import MaaToolkit

    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    memory = create_autospec(MemoryStoreProtocol, instance=True)
    guard = SafetyGuard(tmp_path / "guard.json")
    gamedata = GameDataIndex(DATA_DIR)
    lock = DeviceLock(tmp_path / "dev.lock")
    cfg_dir = tmp_path / "maa_cfg"

    toolkit = MaaToolkit(ctrl, runner, memory, guard, gamedata, lock, maa_config_dir=cfg_dir)

    assert toolkit.maa_daily(["invalid_mod"]).code == ErrorCode.BAD_ARGS

    captured_toml: list[str] = []

    def inspect_toml(args: list[str], timeout_s: int = 600) -> tuple[int, str, str]:
        captured_toml.append((cfg_dir / "tasks" / f"{args[1]}.toml").read_text(encoding="utf-8"))
        return 0, "AllTasksCompleted", ""

    runner.run_cli.side_effect = inspect_toml
    res = toolkit.maa_daily(["collect_mail", "credit_shop", "award", "mail"])
    assert res.ok is True
    assert res.data["modules"] == ["award", "mall"]
    assert captured_toml and 'type = "Award"' in captured_toml[0] and 'type = "Mall"' in captured_toml[0]
    assert "visit_friends = true" in captured_toml[0]

    captured_toml.clear()
    res2 = toolkit.maa_daily(["collect_mail", "visit_friends", "free_recruit_event", "clue_exchange"])
    assert res2.ok is True
    assert res2.data["modules"] == ["award", "mall", "infrast"]
    assert 'type = "Infrast"' in captured_toml[0]
    assert "mode = 0" in captured_toml[0]
    assert "facility = [" in captured_toml[0]
    assert 'drones = "_NotUse"' in captured_toml[0]


def test_maa_daily_lower_supply_stage_uses_explicit_nav_and_empty_fight_stage(tmp_path: Path) -> None:
    from ak_v3.contracts import MaaRunnerProtocol, MemoryStoreProtocol
    from ak_v3.engines.maa_toolkit import MaaToolkit

    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    memory = create_autospec(MemoryStoreProtocol, instance=True)
    guard = SafetyGuard(tmp_path / "guard.json")
    gamedata = GameDataIndex(DATA_DIR)
    lock = DeviceLock(tmp_path / "dev.lock")
    cfg_dir = tmp_path / "maa_cfg"

    toolkit = MaaToolkit(ctrl, runner, memory, guard, gamedata, lock, maa_config_dir=cfg_dir)
    nav_mock = MagicMock(return_value=(["Dafeiyu@GoTerminal", "Dafeiyu@GoSupplyLS"], None, "", None))
    toolkit._navigate_to_stage_locked = nav_mock  # type: ignore[method-assign]

    captured_toml: list[str] = []

    def inspect_toml(args: list[str], timeout_s: int = 600) -> tuple[int, str, str]:
        captured_toml.append((cfg_dir / "tasks" / f"{args[1]}.toml").read_text(encoding="utf-8"))
        return 0, "AllTasksCompleted", ""

    runner.run_cli.side_effect = inspect_toml
    res = toolkit.maa_daily(["fight"], fight_stage="LS-1")
    assert res.ok is True
    nav_mock.assert_called_once()
    assert nav_mock.call_args.args[0] == "LS-1"
    assert captured_toml and 'type = "Fight"' in captured_toml[0] and 'stage = ""' in captured_toml[0]


def test_orchestrator_farm_stage_first_clears_uncleared_stage(tmp_path: Path) -> None:
    import threading
    from ak_v3.brain.orchestrator import LocalMissionOrchestrator
    from ak_v3.contracts import MissionItem, RuntimeState, ToolResult

    mem = CoalaMemory(tmp_path / "mem")
    guard = SafetyGuard(tmp_path / "guard.json")
    gamedata = GameDataIndex(DATA_DIR)
    maa = MagicMock()
    ui = MagicMock()
    lock = threading.RLock()
    state = RuntimeState()

    def _get_state() -> RuntimeState:
        return state

    def _save_state(new_state: RuntimeState) -> None:
        nonlocal state
        state = new_state

    orch = LocalMissionOrchestrator(
        maa_toolkit=maa,
        fast_skills=None,
        ui_toolkit=ui,
        system1_reflex=None,
        memory=mem,
        guard=guard,
        gamedata=gamedata,
        state_getter=_get_state,
        state_saver=_save_state,
        lock=lock,
    )

    # P0 #4 HARD GATE: execute_farm_stage MUST refuse un-3★ LS-1 (NEVER silently run push_stage!).
    assert mem.is_stage_3star_cleared("LS-1") is False
    maa.maa_daily.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"stage": "LS-1"})

    res_blocked, rep_blocked = orch.execute_farm_stage(stage="LS-1", times=3)
    assert res_blocked.ok is False
    assert res_blocked.data["not_3star_blocked"] is True
    assert rep_blocked.status == "failed"
    assert maa.maa_daily.call_count == 0

    # Once LS-1 is verified 3★ cleared in the ledger, execute_farm_stage sweeps 3 times cleanly.
    mem.ledger.commit_stage_result(stage_code="LS-1", victory=True, stars=3, used_support=False, source="test")
    res_ok, rep_ok = orch.execute_farm_stage(stage="LS-1", times=3)
    assert res_ok.ok is True
    assert rep_ok.status == "completed"
    assert maa.maa_daily.call_count == 3
    assert res_ok.data["completed_runs"] == 3


def test_hud_parser_cyan_settlement_stars_and_doctor_levelup_victory() -> None:
    import cv2

    class _StubOCR:
        ready = True

        def __init__(self, text_fn):
            self._fn = text_fn

        def recognize_crop(self, img, *, is_number: bool = False):
            return self._fn(img, is_number)

    # 1. Synthetic "行动结束" frame with 2 bright cyan stars (BGR cyan ~(255, 220, 40), gray < 200)
    frame_2star = np.full((720, 1280, 3), 24, dtype=np.uint8)
    # Paint white text placeholder in _BANNER_UPPER_LEFT_ROI (40,155,480,275) so _has_visual_content passes
    frame_2star[170:230, 80:350] = (230, 230, 230)
    # Paint 2 cyan stars in first two thirds of _SETTLEMENT_STARS_ROI=(55,288,295,358)
    # ROI width = 240 -> slices [0:80], [80:160], [160:240]
    frame_2star[295:350, 62:125] = (255, 215, 20)
    frame_2star[295:350, 142:205] = (255, 215, 20)
    assert float(cv2.cvtColor(frame_2star[288:358, 55:295], cv2.COLOR_BGR2GRAY).max()) < 200.0

    def _ocr_end(crop, _is_num):
        if crop.shape[1] >= 250:
            return ("行动结束", 0.97)
        return ("", 0.0)

    parser_end = BattleHUDParser(ocr=_StubOCR(_ocr_end))
    assert parser_end.parse_hud(frame_2star).sub_state == BattleSubState.VICTORY
    assert parser_end.detect_settlement_stars(frame_2star) == 2

    # 3 cyan stars -> stars == 3
    frame_3star = frame_2star.copy()
    frame_3star[295:350, 222:285] = (255, 215, 20)
    assert parser_end.parse_hud(frame_3star).sub_state == BattleSubState.VICTORY
    assert parser_end.detect_settlement_stars(frame_3star) == 3

    # 0 lit stars with "行动结束" -> DEFEAT and detect_settlement_stars is None
    frame_0star = frame_2star.copy()
    frame_0star[288:358, 55:295] = 24
    assert parser_end.parse_hud(frame_0star).sub_state == BattleSubState.DEFEAT
    assert parser_end.detect_settlement_stars(frame_0star) is None

    # 2. Doctor level-up + auto-deploy save overlay ("等级提升") -> VICTORY and detect_settlement_stars is None
    frame_lvl = np.full((720, 1280, 3), 24, dtype=np.uint8)
    frame_lvl[290:360, 120:420] = (230, 230, 230)

    def _ocr_lvl(crop, _is_num):
        if crop.shape[1] >= 250:
            return ("等级提升 是否将此阵容保存为代理指挥阵容", 0.95)
        return ("", 0.0)

    parser_lvl = BattleHUDParser(ocr=_StubOCR(_ocr_lvl))
    assert parser_lvl.parse_hud(frame_lvl).sub_state == BattleSubState.VICTORY
    assert parser_lvl.detect_settlement_stars(frame_lvl) is None


def test_maa_auto_battle_retries_sub3star_clear_and_escalates(tmp_path: Path) -> None:
    from ak_v3.contracts import MaaRunnerProtocol, ToolResult
    from ak_v3.engines.maa_toolkit import MaaToolkit

    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    mem = CoalaMemory(tmp_path / "mem")
    mem.save_box(
        [
            {"name": "芬", "elite": 0, "level": 11, "rarity": 3},
            {"name": "米格鲁", "elite": 0, "level": 10, "rarity": 3},
            {"name": "黑角", "elite": 0, "level": 10, "rarity": 2},
            {"name": "芙蓉", "elite": 0, "level": 10, "rarity": 3},
            {"name": "安德切尔", "elite": 0, "level": 10, "rarity": 3},
            {"name": "杰西卡", "elite": 0, "level": 10, "rarity": 4},
            {"name": "白面鸮", "elite": 0, "level": 10, "rarity": 5},
            {"name": "角峰", "elite": 0, "level": 10, "rarity": 4},
            {"name": "阿米娅", "elite": 0, "level": 22, "rarity": 5},
        ]
    )
    guard = SafetyGuard(tmp_path / "guard.json")
    gamedata = GameDataIndex(DATA_DIR)
    lock = DeviceLock(tmp_path / "dev.lock")
    toolkit = MaaToolkit(ctrl, runner, mem, guard, gamedata, lock, maa_config_dir=tmp_path / "cfg")

    toolkit.maa_navigate = MagicMock(return_value=ToolResult(ok=True, code=ErrorCode.OK, data={}))  # type: ignore[method-assign]
    toolkit._dismiss_settlement_for_retry = MagicMock(return_value=True)  # type: ignore[method-assign]
    toolkit._ensure_exited_battle_for_plan = MagicMock()  # type: ignore[method-assign]
    toolkit.maa_copilot = MagicMock(  # type: ignore[method-assign]
        side_effect=[
            ToolResult(ok=True, code=ErrorCode.OK, data={"battle_outcome": "victory", "stars": 2}),
            ToolResult(ok=True, code=ErrorCode.OK, data={"battle_outcome": "victory", "stars": 3}),
        ]
    )

    res = toolkit.maa_auto_battle("LS-1", max_attempts=2)
    assert res.ok is True
    assert toolkit.maa_copilot.call_count == 2
    assert res.data["stars"] == 3
    assert res.data["winning_variant"] == "variant_c_heavy_defense"
    assert bool(res.data["saved_copilot"]) is True
    assert mem.list_copilots("LS-1") != []

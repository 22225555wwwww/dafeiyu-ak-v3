"""Regression tests for sticky-objective release, directive cancellation APIs, and upgraded Web Console."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any
from unittest.mock import MagicMock, create_autospec

from fastapi.testclient import TestClient

from ak_v3.brain import (
    AutonomousRuntime,
    CoalaMemory,
)
from ak_v3.contracts import (
    AutonomyPhase,
    CampaignMilestone,
    CampaignState,
    DeviceControllerProtocol,
    GuardStatus,
    MaaRunnerProtocol,
    PerceptionEngineProtocol,
    RuntimeStatusResponse,
)
from ak_v3.gamedata import GameDataIndex
from ak_v3.web import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
SKILLS_DIR = REPO_ROOT / "skills"


def _make_runtime(tmp_path: Path) -> tuple[AutonomousRuntime, dict[str, Any]]:
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.connected = True
    ctrl.external_maa_busy = False

    perception = create_autospec(PerceptionEngineProtocol, instance=True)
    perception.latest_annotated_jpeg.return_value = b"\xff\xd8perc\xff\xd9"

    maa_runner = create_autospec(MaaRunnerProtocol, instance=True)
    maa_runner.mode = "maacore_persistent"

    ui = MagicMock()
    battle = MagicMock()
    maa = MagicMock()
    memory = CoalaMemory(tmp_path / "mem")
    guard = MagicMock()
    guard.is_halted.return_value = False
    guard.status.return_value = GuardStatus(halted=False, halt_reason="", enabled=True, allow_orundum_gacha=False)
    llm = MagicMock()
    llm.provider_id = "opencode-go/deepseek-v4.1-flash"
    llm.model = "deepseek-v4.1-flash"
    llm.secrets_for_redaction.return_value = ()

    rt = AutonomousRuntime(
        ctrl=ctrl,
        perception=perception,
        ui_toolkit=ui,
        battle_engine=battle,
        maa_toolkit=maa,
        maa_runner=maa_runner,
        gamedata=GameDataIndex(DATA_DIR),
        memory=memory,
        guard=guard,
        llm_client=llm,
        skills_dir=SKILLS_DIR,
    )
    rt.update_config({"inter_cycle_seconds": 0})
    return rt, {"memory": memory, "maa_runner": maa_runner, "ctrl": ctrl, "perception": perception, "guard": guard}


def test_targeted_stage_directive_auto_releases_to_autonomous_after_clear(tmp_path: Path) -> None:
    rt, deps = _make_runtime(tmp_path)
    mem: CoalaMemory = deps["memory"]
    auto_entered = threading.Event()
    seen_objectives: list[str] = []

    def fake_run_cycle(objective: str = "", **kwargs: Any) -> Any:
        from ak_v3.brain.react_agent import CycleResult

        seen_objectives.append(objective)
        if objective == "打 TR-9":
            mem.record_cleared_stage("TR-9", stars=3)
            return CycleResult(phase=AutonomyPhase.IDLE, outcome="progress", summary="TR-9 已通关")
        if objective == "":
            auto_entered.set()
            return CycleResult(phase=AutonomyPhase.IDLE, outcome="stopped", summary="已切入全权自主")
        return CycleResult(phase=AutonomyPhase.IDLE, outcome="progress", summary="ok")

    rt.agent.run_cycle = fake_run_cycle  # type: ignore[method-assign]
    try:
        res = rt.start(objective="打 TR-9", continuous=True)
        assert res["ok"] is True
        assert auto_entered.wait(timeout=3.0)
        assert seen_objectives[0] == "打 TR-9"
        assert seen_objectives[1] == ""
        st = rt.get_status()
        assert st.current_objective == ""
        assert st.autonomous_mode is True
    finally:
        rt.close()


def test_reset_objective_and_clear_objective_switch_running_loop_to_autonomous(tmp_path: Path) -> None:
    rt, deps = _make_runtime(tmp_path)
    entered_tr9 = threading.Event()
    entered_auto_reset = threading.Event()
    entered_auto_cancel = threading.Event()
    seen_objectives: list[str] = []

    def fake_run_cycle(objective: str = "", stop_event: threading.Event | None = None, **kwargs: Any) -> Any:
        from ak_v3.brain.react_agent import CycleResult

        seen_objectives.append(objective)
        if objective == "打 TR-9":
            entered_tr9.set()
            assert stop_event is not None
            stop_event.wait(timeout=3.0)
            return CycleResult(phase=AutonomyPhase.IDLE, outcome="stopped", summary="被打断切回自主")
        if objective == "" and not entered_auto_reset.is_set():
            entered_auto_reset.set()
            assert stop_event is not None
            stop_event.wait(timeout=3.0)
            return CycleResult(phase=AutonomyPhase.IDLE, outcome="stopped", summary="wait next")
        if objective == "去刷 LS-2":
            assert stop_event is not None
            stop_event.wait(timeout=3.0)
            return CycleResult(phase=AutonomyPhase.IDLE, outcome="stopped", summary="已取消")
        if objective == "":
            entered_auto_cancel.set()
            rt.stop()
            return CycleResult(phase=AutonomyPhase.IDLE, outcome="stopped", summary="回归自主并结束测试")
        return CycleResult(phase=AutonomyPhase.IDLE, outcome="progress", summary="ok")

    rt.agent.run_cycle = fake_run_cycle  # type: ignore[method-assign]
    try:
        rt.start(objective="打 TR-9", continuous=True)
        assert entered_tr9.wait(timeout=2.0)

        # Calling start(objective="", reset_objective=True, preempt=True) clears sticky directive without stopping loop!
        sw = rt.start(objective="", continuous=True, preempt=True, reset_objective=True)
        assert sw["ok"] is True and sw["switched_to_autonomous"] is True
        assert entered_auto_reset.wait(timeout=3.0)
        assert rt.get_status().autonomous_mode is True

        # Preempt with a new directive, queue another, remove queued item, then cancel_objective(cancel_current=True)
        rt.start(objective="去刷 LS-2", continuous=True, preempt=True)
        rt.start(objective="扫仓库", continuous=True, preempt=False)
        rm = rt.remove_queued_objective(index=0)
        assert rm["removed"] == "扫仓库"
        assert rt.get_status().queued_objectives == []

        clr = rt.clear_objective(cancel_current=True)
        assert clr["ok"] is True and clr["cleared"] is True and clr["cancelled_current"] is True
        assert entered_auto_cancel.wait(timeout=3.0)
        assert seen_objectives[0] == "打 TR-9"
        assert "" in seen_objectives
        assert deps["memory"].load_runtime_state().active_objective == ""
    finally:
        rt.close()


def test_bounded_oneshot_directive_auto_releases_while_open_ended_stays_and_stop_clears(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path)
    box_released = threading.Event()
    open_seen = threading.Event()
    seen: list[str] = []

    def fake_run_cycle(objective: str = "", stop_event: threading.Event | None = None, **kwargs: Any) -> Any:
        from ak_v3.brain.react_agent import CycleResult

        seen.append(objective)
        if objective == "扫Box":
            return CycleResult(phase=AutonomyPhase.IDLE, outcome="completed", summary="扫Box完成")
        if objective == "" and "扫Box" in seen:
            box_released.set()
            assert stop_event is not None
            stop_event.wait(timeout=2.0)
            return CycleResult(phase=AutonomyPhase.IDLE, outcome="stopped", summary="switched")
        if objective == "按主线自动推图":
            open_seen.set()
            if seen.count("按主线自动推图") >= 2:
                rt.stop()
            return CycleResult(phase=AutonomyPhase.IDLE, outcome="completed", summary="继续推图")
        return CycleResult(phase=AutonomyPhase.IDLE, outcome="stopped", summary="done")

    rt.agent.run_cycle = fake_run_cycle  # type: ignore[method-assign]
    try:
        # 1. Bounded directive ("扫Box") finishes and automatically hands back to ""
        rt.start(objective="扫Box", continuous=True)
        assert box_released.wait(timeout=3.0)

        # 2. Open-ended directive ("按主线自动推图") stays persistent across cycles
        rt.start(objective="按主线自动推图", continuous=True, preempt=True)
        assert open_seen.wait(timeout=3.0)

        # 3. stop() clears active_objective so UI shows clean idle state
        rt.stop()
        assert rt.get_status().current_objective == ""
        assert rt.get_status().autonomous_mode is True
    finally:
        rt.close()


def test_web_console_objective_clear_queue_api_and_static_offline_check(tmp_path: Path) -> None:
    rt, deps = _make_runtime(tmp_path)
    deps["memory"].save_campaign_state(
        CampaignState(
            phase_label="early_progression",
            active_milestone_id="push_1-9",
            target_stage="1-9",
            milestones=[CampaignMilestone(id="push_1-9", title="推进主线 1-9", status="in_progress")],
            last_strategy_summary="拉满前排后再推 1-9",
        )
    )
    app = create_app(
        runtime=rt,
        ctrl=deps["ctrl"],
        perception=deps["perception"],
        memory=deps["memory"],
        guard=deps["guard"],
    )
    client = TestClient(app)
    try:
        st0 = client.get("/api/v3/status")
        assert st0.status_code == 200
        body0 = st0.json()
        assert body0["autonomous_mode"] is True
        assert body0["campaign_milestone"]["target_stage"] == "1-9"

        # Clear & queue management endpoints
        r_clr = client.post("/api/v3/objective/clear", json={"cancel_current": False})
        assert r_clr.status_code == 200 and r_clr.json()["cleared"] is True

        r_rm = client.post("/api/v3/objective/remove", json={"index": 0})
        assert r_rm.status_code == 200 and r_rm.json()["ok"] is True

        r_q = client.post("/api/v3/queue/clear")
        assert r_q.status_code == 200 and r_q.json()["ok"] is True

        # Ledger read + manual main-stage reconcile endpoints
        deps["memory"].record_cleared_stage("1-8", stars=3)
        deps["memory"].record_cleared_stage("TR-10", stars=3)
        deps["memory"].record_cleared_stage("1-9", stars=3)
        l_res = client.get("/api/v3/ledger")
        assert l_res.status_code == 200 and l_res.json()["available"] is True
        rec_res = client.post("/api/v3/ledger/reconcile_stage", json={"stage_code": "TR-10"})
        assert rec_res.status_code == 200
        rec_body = rec_res.json()
        assert rec_body["ok"] is True and rec_body["current_main_stage"] == "TR-10"
        assert set(rec_body["retracted_stages"]) == {"TR-10", "1-9"}
        assert "1-8" in deps["memory"].get_cleared_stages()
        assert "TR-10" not in deps["memory"].get_cleared_stages()

        # Verify updated HTML/JS/CSS retain offline & streaming invariants and expose new controls
        html = client.get("/").text
        assert "https://" not in html and "http://" not in html
        assert "clearObjectiveBtn" in html
        assert "cancelObjectiveBtn" in html
        assert "stageQuickInput" in html
        assert "clearQueueBtn" in html
        assert "tabLedger" in html
        assert "kpiOriginite" in html
        assert "ledgerRevBadge" in html
        assert "calibrateHomeBtn" in html
        assert "reconcileStageBtn" in html

        js = client.get("/static/app.js").text
        assert "/api/v3/objective/clear" in js
        assert "/api/v3/ledger" in js
        assert "reset_objective" in js
        assert "VideoDecoder" in js
        assert "/ws/screen" in js

        css = client.get("/static/style.css").text
        assert "--bg-obsidian" in css
        assert ".mode-badge" in css
    finally:
        rt.close()


def test_runtime_status_response_defaults_stay_backward_compatible() -> None:
    st = RuntimeStatusResponse()
    assert st.queued_objectives == []
    assert st.autonomous_mode is True
    assert st.mission_queue_active == []
    assert st.campaign_milestone == {}

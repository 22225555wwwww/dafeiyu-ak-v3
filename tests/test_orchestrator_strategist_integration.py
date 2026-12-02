"""Integration tests for Orchestrator + Strategist + Friend Support + Strategic Mode prompt."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

from ak_v3.brain.memory import CoalaMemory
from ak_v3.brain.orchestrator import LocalMissionOrchestrator
from ak_v3.brain.react_agent import DafeiyuReActAgent
from ak_v3.brain.strategist import ArknightsStrategist
from ak_v3.brain.tools import ToolRegistry
from ak_v3.contracts import ErrorCode, FriendSupportUnit, RuntimeState, ToolResult
from ak_v3.gamedata import GameDataIndex

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"


def test_orchestrator_account_action_and_friend_support_push(tmp_path: Path) -> None:
    mem = CoalaMemory(tmp_path / "mem")
    mem.save_friend_supports([FriendSupportUnit(name="银灰", elite=2, level=80, skill=3)])
    gd = GameDataIndex(DATA_DIR)
    guard = MagicMock()
    guard.is_halted.return_value = False
    guard.status.return_value = SimpleNamespace(enabled=True, allow_orundum_gacha=True, halt_reason="")

    maa = MagicMock()
    maa.maa_scan_depot.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"item_count": 3})
    maa.maa_utility.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"action": "gacha_ten"})
    maa.find_support_carry_copilot.return_value = {"uri": "prts://99999", "matches_friend_support": True}
    maa.maa_copilot.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"stage": "1-6"})

    state_box = [RuntimeState()]

    def _save_state(s: RuntimeState) -> None:
        state_box[0] = s
        mem.save_runtime_state(s)

    orch = LocalMissionOrchestrator(
        maa_toolkit=maa,
        fast_skills=None,
        ui_toolkit=MagicMock(),
        system1_reflex=None,
        memory=mem,
        guard=guard,
        gamedata=gd,
        state_getter=lambda: state_box[0],
        state_saver=_save_state,
        lock=threading.RLock(),
    )

    assert orch.enqueue_account_action("scan_depot").ok
    assert orch.enqueue_account_action("gacha_ten").ok
    assert orch.enqueue_push_stages(["1-6"], support_mode="prefer").ok

    r1 = orch.run_next_mission()
    r2 = orch.run_next_mission()
    r3 = orch.run_next_mission()
    assert r1 and r1.status == "completed"
    assert r2 and r2.status == "completed"
    assert r3 and r3.status == "completed"

    maa.maa_scan_depot.assert_called_once()
    maa.maa_utility.assert_called_once_with(action="gacha_ten")
    maa.maa_copilot.assert_called_once_with(
        target="prts://99999",
        formation=True,
        support_usage=2,
        auto_navigate=True,
    )


def test_strategic_prompt_stays_under_budget_with_strategist_plan(tmp_path: Path) -> None:
    mem = CoalaMemory(tmp_path / "mem")
    mem.update_snapshot(current_main_stage="TR-8", doctor_level=3, sanity_cur=245, sanity_max=161, lmd=16219, orundum=3160)
    mem.save_box([{"name": "阿米娅", "rarity": 5, "elite": 0, "level": 22, "own": True}])
    gd = GameDataIndex(DATA_DIR)
    guard = MagicMock()
    guard.is_halted.return_value = False
    guard.status.return_value = SimpleNamespace(enabled=True, allow_orundum_gacha=True, halt_reason="")

    maa = MagicMock()
    maa.get_stage_failure_status.return_value = {}
    registry = ToolRegistry(
        ui_toolkit=MagicMock(),
        battle_engine=MagicMock(),
        maa_toolkit=maa,
        gamedata=gd,
        memory=mem,
        guard=guard,
        skills_dir=SKILLS_DIR,
    )
    strat = ArknightsStrategist(gamedata=gd, memory=mem, guard=guard)
    agent = DafeiyuReActAgent(MagicMock(), registry, mem, guard, gd, strategist=strat)

    strategic_tools = {t["function"]["name"] for t in registry.openai_tools(mode="strategic")}
    assert "enqueue_account_action" in strategic_tools

    prompt = agent._build_strategic_prompt(current_scene="HOME")
    assert "strategist_plan" in prompt
    assert len(prompt) <= 4200
    assert '"milestone": "盘点仓库经验书与寻访凭证"' in prompt
    loaded = mem.load_campaign_state()
    assert loaded.active_milestone_id == "scan_depot"


def test_maa_daily_startup_includes_official_client_type(tmp_path: Path) -> None:
    from ak_v3.engines.maa_toolkit import MaaToolkit
    from ak_v3.engines.maacore_backend import _run_tasks
    from ak_v3.guard import SafetyGuard

    captured_toml: list[str] = []
    mem = CoalaMemory(tmp_path / "mem")
    guard = SafetyGuard(tmp_path / "guard.json")
    runner = MagicMock()
    runner.mode = "maacore"

    def fake_run_cli(args: list[str], timeout_s: int = 600) -> tuple[int, str, str]:
        task_name = args[1]
        toml_path = tmp_path / "maa_cfg" / "tasks" / f"{task_name}.toml"
        captured_toml.append(toml_path.read_text(encoding="utf-8"))
        parsed = _run_tasks(["run", task_name, "--batch"], tmp_path / "maa_cfg")
        assert parsed is not None
        assert parsed[0][0] == "StartUp"
        assert parsed[0][1].get("client_type") == "Official"
        return 0, '{"what":"SubTaskCompleted","details":{"task":"StartUp"}}', ""

    runner.run_cli.side_effect = fake_run_cli
    ctrl = MagicMock()
    ctrl.external_maa_busy = False
    toolkit = MaaToolkit(
        ctrl=ctrl,
        runner=runner,
        memory=mem,
        guard=guard,
        gamedata=GameDataIndex(DATA_DIR),
        device_lock=MagicMock(__enter__=MagicMock(return_value=None), __exit__=MagicMock(return_value=False)),
        maa_config_dir=tmp_path / "maa_cfg",
    )
    res = toolkit.maa_daily(modules=["startup"])
    assert res.ok
    assert captured_toml and 'client_type = "Official"' in captured_toml[0]

"""Stage C unit & integration tests (Dual-Mode Brain, LocalMissionOrchestrator, Failure Attribution)."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any
from unittest.mock import MagicMock, create_autospec

from ak_v3.brain import (
    AutonomousRuntime,
    CoalaMemory,
    DafeiyuReActAgent,
    ToolRegistry,
    classify_failure,
)
from ak_v3.contracts import (
    AutonomyPhase,
    ErrorCode,
    FailureCategory,
    MaaRunnerProtocol,
    ToolResult,
)
from ak_v3.gamedata import GameDataIndex
from ak_v3.guard import SafetyGuard

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SKILLS_DIR = Path(__file__).resolve().parents[1] / "skills"


def _tool_resp(calls: list[tuple[str, dict[str, Any]]], content: str = "好的") -> dict[str, Any]:
    return {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": content,
                    "tool_calls": [
                        {
                            "id": f"tc_{idx}",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                        for idx, (name, args) in enumerate(calls)
                    ],
                },
            }
        ]
    }


def _make_runtime_deps(tmp_path: Path):
    mem = CoalaMemory(tmp_path / "mem")
    mem.update_snapshot(current_main_stage="1-4", doctor_level=10, sanity_cur=150, sanity_max=150, lmd=20000, orundum=3000)
    guard = SafetyGuard(tmp_path / "guard.json")
    gamedata = GameDataIndex(DATA_DIR)
    ctrl = MagicMock()
    ctrl.screencap_bgr.return_value = None
    perception = MagicMock()
    perception.openvino_status.return_value = {"ready": False}
    ui_toolkit = MagicMock()
    ui_toolkit.ui_observe.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"scene": "HOME", "scene_confidence": 0.92})
    ui_toolkit.ui_act.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"scene": "HOME", "scene_confidence": 0.94, "changed": True})
    battle_engine = MagicMock()
    maa_toolkit = MagicMock()
    maa_toolkit.maa_daily.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"modules": ["award"]})
    maa_toolkit.maa_auto_battle.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"stage": "1-4", "stars": 3})
    maa_toolkit.maa_train_operator.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"operator": "阿米娅"})
    fast_skills = MagicMock()
    fast_skills.system1_reflex = None
    fast_skills.fast_levelup_operator.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"operator": "阿米娅", "after_lv": 20})
    maa_runner = create_autospec(MaaRunnerProtocol, instance=True)
    maa_runner.mode = "native"
    return mem, guard, gamedata, ctrl, perception, ui_toolkit, battle_engine, maa_toolkit, fast_skills, maa_runner


class TestDualModeToolIsolationAndRescue:
    def test_strategic_tools_hide_low_level_pixel_ops_and_omit_images(self, tmp_path: Path) -> None:
        mem, guard, gamedata, _, _, ui_toolkit, battle_engine, maa_toolkit, fast_skills, _ = _make_runtime_deps(tmp_path)
        enqueuer = MagicMock()
        enqueuer.execute_push_stage.return_value = (
            ToolResult(ok=True, code=ErrorCode.OK, data={"stage": "1-4", "mission_status": "completed"}),
            MagicMock(status="completed"),
        )

        registry = ToolRegistry(
            ui_toolkit=ui_toolkit,
            battle_engine=battle_engine,
            maa_toolkit=maa_toolkit,
            gamedata=gamedata,
            memory=mem,
            guard=guard,
            skills_dir=SKILLS_DIR,
            fast_skills=fast_skills,
            mission_enqueuer=enqueuer,
        )

        strategic_names = {item["function"]["name"] for item in registry.openai_tools(mode="strategic")}
        assert strategic_names == {
            "collect_rewards",
            "farm_stage",
            "push_stage",
            "raise_operator",
            "gacha",
            "sync_state",
            "query_knowledge",
            "visual_rescue",
            "save_lesson",
            "sleep_until_next",
        }
        for hidden in (
            "ui_observe",
            "ui_act",
            "battle_observe",
            "battle_deploy",
            "maa_copilot",
            "maa_auto_battle",
            "maa_navigate",
            "fast_squad_fill",
            "fast_levelup_operator",
            "enqueue_push_stages",
            "enqueue_raise_operators",
            "enqueue_daily_routine",
            "enqueue_account_action",
        ):
            assert hidden not in strategic_names

        full_names = {item["function"]["name"] for item in registry.openai_tools(mode="full")}
        assert "ui_act" in full_names and "fast_levelup_operator" in full_names

        # Verify strategic run_cycle NEVER sends image_url blocks and executes atomic tools directly.
        captured_messages: list[list[dict[str, Any]]] = []
        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ()

        def fake_complete(messages, **kwargs):
            captured_messages.append(messages)
            if len(captured_messages) == 1:
                return _tool_resp([("push_stage", {"stage": "1-4"})], "单步推图 1-4")
            return _tool_resp([("sleep_until_next", {"summary": "已完成 1-4 推进。", "minutes": 5, "outcome": "progress"})])

        llm.complete.side_effect = fake_complete
        agent = DafeiyuReActAgent(
            llm_client=llm,
            tools=registry,
            memory=mem,
            guard=guard,
            gamedata=gamedata,
            ui_toolkit=ui_toolkit,
        )
        res = agent.run_cycle(objective="推图 1-4", mode="strategic", current_scene="HOME (0.94)")
        assert res.outcome == "progress"
        for msg_batch in captured_messages:
            for msg in msg_batch:
                assert "image_url" not in json.dumps(msg, ensure_ascii=False)

    def test_enter_rescue_mode_and_auto_exit_on_safe_scene(self, tmp_path: Path) -> None:
        mem, guard, gamedata, _, _, ui_toolkit, battle_engine, maa_toolkit, fast_skills, _ = _make_runtime_deps(tmp_path)
        registry = ToolRegistry(
            ui_toolkit=ui_toolkit,
            battle_engine=battle_engine,
            maa_toolkit=maa_toolkit,
            gamedata=gamedata,
            memory=mem,
            guard=guard,
            skills_dir=SKILLS_DIR,
            fast_skills=fast_skills,
        )

        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ()
        llm.complete.side_effect = [
            _tool_resp([("enter_rescue_mode", {"reason": "需要看未知活动弹窗"})]),
            _tool_resp([("ui_act", {"actions": [{"type": "tap", "x": 640, "y": 360}]})], "点掉弹窗"),
        ]
        agent = DafeiyuReActAgent(
            llm_client=llm,
            tools=registry,
            memory=mem,
            guard=guard,
            gamedata=gamedata,
            ui_toolkit=ui_toolkit,
        )

        strategic_res = agent.run_cycle(objective="看弹窗", mode="strategic")
        assert strategic_res.outcome == "need_rescue"
        assert "未知活动弹窗" in strategic_res.rescue_reason

        rescue_res = agent.run_cycle(objective="脱困", mode="rescue", rescue_reason=strategic_res.rescue_reason)
        assert rescue_res.outcome == "rescue_resolved"
        assert "HOME" in rescue_res.summary


class TestFailureAttributionBus:
    def test_classifies_all_9_failure_categories(self) -> None:
        cases = [
            (ToolResult(ok=False, code=ErrorCode.VERIFICATION_FAILED, error="败北", data={"kills": 0, "enemies_total": 36}), "push_stage", FailureCategory.COMBAT_EARLY_LEAK.value),
            (ToolResult(ok=False, code=ErrorCode.VERIFICATION_FAILED, error="败北", data={"kills": 22, "enemies_total": 36}), "push_stage", FailureCategory.COMBAT_MID_DEFEAT.value),
            (ToolResult(ok=False, code=ErrorCode.VERIFICATION_FAILED, error="惜败 34/36"), "push_stage", FailureCategory.COMBAT_LATE_DEFEAT.value),
            (ToolResult(ok=False, code=ErrorCode.VERIFICATION_FAILED, error="已达精英上限", data={"failure_category": "elite_cap_reached"}), "raise_operator", FailureCategory.ELITE_CAP_REACHED.value),
            (ToolResult(ok=False, code=ErrorCode.VERIFICATION_FAILED, error="龙门币不足，无法升级"), "raise_operator", FailureCategory.RESOURCE_EXHAUSTED.value),
            (ToolResult(ok=False, code=ErrorCode.MAA_FAILED, error="已在第 1 章地图搜寻关卡 1-4 但未找到节点"), "push_stage", FailureCategory.NAV_FAILED.value),
            (ToolResult(ok=False, code=ErrorCode.VERIFICATION_FAILED, error="无适配低练作业"), "push_stage", FailureCategory.COPILOT_MISSING.value),
            (ToolResult(ok=False, code=ErrorCode.MODAL_OBSTRUCTED, error="未知弹窗遮挡"), "push_stage", FailureCategory.UNKNOWN_UI_STUCK.value),
            (ToolResult(ok=False, code=ErrorCode.GUARD_HALTED, error="安全闸门停机"), "raise_operator", FailureCategory.AUTH_OR_GUARD_HALTED.value),
        ]
        for res, kind, expected in cases:
            cat, hint = classify_failure(res, kind=kind)
            assert cat == expected
            assert isinstance(hint, str) and len(hint) > 0


class TestLocalOrchestratorAndLLMCallReduction:
    def test_single_step_executor_persists_last_report_with_zero_stale_backlog(self, tmp_path: Path) -> None:
        mem, guard, gamedata, ctrl, perception, ui_toolkit, battle_engine, maa_toolkit, fast_skills, maa_runner = _make_runtime_deps(tmp_path)
        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ()

        rt1 = AutonomousRuntime(
            ctrl=ctrl,
            perception=perception,
            ui_toolkit=ui_toolkit,
            battle_engine=battle_engine,
            maa_toolkit=maa_toolkit,
            maa_runner=maa_runner,
            gamedata=gamedata,
            memory=mem,
            guard=guard,
            llm_client=llm,
            skills_dir=SKILLS_DIR,
            fast_skills=fast_skills,
        )
        res1, r1 = rt1.orchestrator.execute_push_stage(stage="1-4")
        assert res1.ok and r1.status == "completed" and r1.target == "1-4"
        assert rt1.orchestrator.has_pending_missions() is False

        # Process restart sees persisted last_mission_report with zero stale pending backlog.
        mem2 = CoalaMemory(tmp_path / "mem")
        rt2 = AutonomousRuntime(
            ctrl=ctrl,
            perception=perception,
            ui_toolkit=ui_toolkit,
            battle_engine=battle_engine,
            maa_toolkit=maa_toolkit,
            maa_runner=maa_runner,
            gamedata=gamedata,
            memory=mem2,
            guard=guard,
            llm_client=llm,
            skills_dir=SKILLS_DIR,
            fast_skills=fast_skills,
        )
        assert rt2.orchestrator.has_pending_missions() is False
        assert mem2.load_runtime_state().last_mission_report["target"] == "1-4"
        assert llm.complete.call_count == 0

    def test_atomic_actions_execute_step_by_step_with_immediate_feedback(self, tmp_path: Path) -> None:
        mem, guard, gamedata, ctrl, perception, ui_toolkit, battle_engine, maa_toolkit, fast_skills, maa_runner = _make_runtime_deps(tmp_path)
        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ()

        llm.complete.side_effect = [
            _tool_resp([("collect_rewards", {"include_infrast": False, "include_recruit": False, "include_mall": False})], "先领日常"),
            _tool_resp([("raise_operator", {"operator_name": "阿米娅", "target_level": 20})], "拉阿米娅到20级"),
            _tool_resp([("push_stage", {"stage": "1-4"})], "推主线1-4"),
            _tool_resp([("sleep_until_next", {"summary": "日常收尾、阿米娅升到20级，并已打完1-4。", "minutes": 0, "outcome": "progress"})]),
        ]

        rt = AutonomousRuntime(
            ctrl=ctrl,
            perception=perception,
            ui_toolkit=ui_toolkit,
            battle_engine=battle_engine,
            maa_toolkit=maa_toolkit,
            maa_runner=maa_runner,
            gamedata=gamedata,
            memory=mem,
            guard=guard,
            llm_client=llm,
            skills_dir=SKILLS_DIR,
            fast_skills=fast_skills,
        )
        rt.update_config({"strategic_mode": True, "inter_cycle_seconds": 0})
        rt.start(objective="清日常、阿米娅升20级并推1-4", continuous=False)

        deadline = time.monotonic() + 5.0
        while rt.get_status().running and time.monotonic() < deadline:
            time.sleep(0.02)

        st = rt.get_status()
        assert st.running is False
        assert llm.complete.call_count == 4
        maa_toolkit.maa_daily.assert_called_once()
        fast_skills.fast_levelup_operator.assert_called_once_with(operator_name="阿米娅", target_level=20)
        maa_toolkit.maa_auto_battle.assert_called_once()
        assert "1-4" in st.last_diary

    def test_strategic_enter_rescue_disables_safe_scene_auto_exit_until_finish_cycle(self, tmp_path: Path) -> None:
        mem, guard, gamedata, ctrl, perception, ui_toolkit, battle_engine, maa_toolkit, fast_skills, maa_runner = _make_runtime_deps(tmp_path)
        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ()
        llm.complete.side_effect = [
            _tool_resp([("enter_rescue_mode", {"reason": "需要查看好友界面"})]),
            _tool_resp([("ui_act", {"actions": [{"type": "tap", "x": 365, "y": 615}]})], "先点进好友"),
            _tool_resp([("ui_act", {"actions": [{"type": "tap", "x": 95, "y": 225}]})], "点好友列表"),
            _tool_resp([("finish_cycle", {"summary": "已查看好友列表并核对完毕", "outcome": "completed"})]),
        ]
        rt = AutonomousRuntime(
            ctrl=ctrl,
            perception=perception,
            ui_toolkit=ui_toolkit,
            battle_engine=battle_engine,
            maa_toolkit=maa_toolkit,
            maa_runner=maa_runner,
            gamedata=gamedata,
            memory=mem,
            guard=guard,
            llm_client=llm,
            skills_dir=SKILLS_DIR,
            fast_skills=fast_skills,
        )
        rt.update_config({"strategic_mode": True, "inter_cycle_seconds": 0})
        rt.start(objective="去好友列表看一眼", continuous=False)

        deadline = time.monotonic() + 5.0
        while rt.get_status().running and time.monotonic() < deadline:
            time.sleep(0.02)

        st = rt.get_status()
        assert st.running is False
        assert llm.complete.call_count == 4
        assert ui_toolkit.ui_act.call_count == 2
        assert st.last_diary == "已查看好友列表并核对完毕"


class TestBatch1CoreBugRegressions:
    def test_classify_failure_nested_battle_progress_and_no_false_sanity_on_refund(self) -> None:
        # Real MAA defeat result with nested battle_progress + _LEVELING_BREAKER_HINT mentioning EXP/LMD + 理智返还
        defeat_res = ToolResult(
            ok=False,
            code=ErrorCode.VERIFICATION_FAILED,
            error="MAA 作业结束但结算画面为作战失败/理智返还",
            hint="请先提升主力干员等级；若经验书/龙门币不足，请改刷 LS/CE 资源关",
            data={
                "battle_outcome": "defeat",
                "battle_progress": {"max_kills": 12, "enemies_total": 36, "kill_ratio": 0.333},
            },
        )
        cat, _ = classify_failure(defeat_res, kind="push_stage")
        assert cat == FailureCategory.COMBAT_MID_DEFEAT.value

    def test_farm_stage_rejects_un3star_and_sweeps_verified_3star(self, tmp_path: Path) -> None:
        mem, guard, gamedata, ctrl, perception, ui_toolkit, battle_engine, maa_toolkit, fast_skills, maa_runner = _make_runtime_deps(tmp_path)
        rt = AutonomousRuntime(
            ctrl=ctrl, perception=perception, ui_toolkit=ui_toolkit, battle_engine=battle_engine,
            maa_toolkit=maa_toolkit, maa_runner=maa_runner, gamedata=gamedata, memory=mem,
            guard=guard, llm_client=MagicMock(), skills_dir=SKILLS_DIR, fast_skills=fast_skills,
        )
        res_blocked, _ = rt.orchestrator.execute_farm_stage(stage="LS-1", times=3)
        assert res_blocked.ok is False and res_blocked.data["not_3star_blocked"] is True
        mem.ledger.commit_stage_result(stage_code="LS-1", victory=True, stars=3, used_support=False, source="test")
        res_ok, rep_ok = rt.orchestrator.execute_farm_stage(stage="LS-1", times=3)
        assert res_ok.ok is True and rep_ok.status == "completed" and maa_toolkit.maa_daily.call_count == 3

    def test_orchestrator_preempt_runs_new_objective_and_reset_guard_clears_paused_login(self, tmp_path: Path) -> None:
        mem, guard, gamedata, ctrl, perception, ui_toolkit, battle_engine, maa_toolkit, fast_skills, maa_runner = _make_runtime_deps(tmp_path)
        entered = threading.Event()
        release = threading.Event()

        def slow_battle(**kwargs):
            entered.set()
            release.wait(timeout=2.0)
            return ToolResult(ok=False, code=ErrorCode.CANCELLED, error="MAA 任务已取消")

        maa_toolkit.maa_auto_battle.side_effect = slow_battle
        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ()
        llm.complete.side_effect = [
            _tool_resp([("push_stage", {"stage": "1-5"})]),
            _tool_resp([("sleep_until_next", {"outcome": "progress", "minutes": 0, "summary": "抢占指令执行完毕"})]),
        ]
        rt = AutonomousRuntime(
            ctrl=ctrl, perception=perception, ui_toolkit=ui_toolkit, battle_engine=battle_engine,
            maa_toolkit=maa_toolkit, maa_runner=maa_runner, gamedata=gamedata, memory=mem,
            guard=guard, llm_client=llm, skills_dir=SKILLS_DIR, fast_skills=fast_skills,
        )
        rt.update_config({"strategic_mode": True, "inter_cycle_seconds": 0})
        rt.start(objective="推进 1-5", continuous=False)
        assert entered.wait(timeout=3.0)
        pre_res = rt.start(objective="紧急查看邮箱", continuous=False, preempt=True)
        assert pre_res["ok"] is True and pre_res["requeued"] is True
        release.set()

        deadline = time.monotonic() + 5.0
        while rt.get_status().running and time.monotonic() < deadline:
            time.sleep(0.02)
        st = rt.get_status()
        assert st.running is False
        assert st.last_diary == "抢占指令执行完毕"

        # reset_guard must also clear PAUSED_LOGIN
        mem.save_runtime_state(mem.load_runtime_state().model_copy(update={"phase": AutonomyPhase.PAUSED_LOGIN}))
        rt._state = rt._state.model_copy(update={"phase": AutonomyPhase.PAUSED_LOGIN})
        rt.reset_guard()
        assert rt.get_status().phase == AutonomyPhase.IDLE

    def test_multi_tool_calls_buffer_vision_user_messages_after_all_tool_replies(self, tmp_path: Path) -> None:
        mem, guard, gamedata, ctrl, perception, ui_toolkit, battle_engine, maa_toolkit, fast_skills, maa_runner = _make_runtime_deps(tmp_path)
        ui_toolkit.ui_observe.return_value = ToolResult(
            ok=True, code=ErrorCode.OK, data={"scene": "HOME", "ocr_lines": ["终端"]}, image_b64="AAAA"
        )
        tools = ToolRegistry(
            ui_toolkit=ui_toolkit, battle_engine=battle_engine, maa_toolkit=maa_toolkit,
            gamedata=gamedata, memory=mem, guard=guard, skills_dir=SKILLS_DIR,
        )
        captured_roles: list[list[str]] = []

        def fake_complete(messages, **kwargs):
            captured_roles.append([m["role"] for m in messages])
            if len(captured_roles) == 1:
                return _tool_resp([("ui_observe", {"mode": "fast"}), ("game_lookup", {"kind": "stage", "query": "1-5"})])
            return _tool_resp([("finish_cycle", {"outcome": "completed", "summary": "done"})])

        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ()
        llm.complete.side_effect = fake_complete
        agent = DafeiyuReActAgent(llm_client=llm, tools=tools, memory=mem, guard=guard, gamedata=gamedata)
        res = agent.run_cycle(objective="test multi tool", max_steps=4, mode="legacy")
        assert res.outcome == "completed"
        assert captured_roles[1] == ["system", "user", "assistant", "tool", "tool", "user"]

    def test_web_redact_bearer_and_fast_skills_none_frame_and_squad_prep_mismatch(self, tmp_path: Path) -> None:
        from ak_v3.web.app import _redact
        from ak_v3.engines.fast_skills import FastOperatorSkills
        from ak_v3.engines.maa_toolkit import MaaToolkit
        from ak_v3.guard import DeviceLock

        assert "secret_tok" not in _redact("Authorization: Bearer secret_tok")
        assert "bare_tok" not in _redact("Bearer bare_tok")

        ctrl = MagicMock()
        ctrl.screencap_bgr.return_value = None
        fs = FastOperatorSkills(
            ctrl=ctrl, perception=MagicMock(), ocr=MagicMock(),
            gamedata=GameDataIndex(DATA_DIR), guard=SafetyGuard(tmp_path / "g.json"),
            memory=CoalaMemory(tmp_path / "m"), device_lock=DeviceLock(tmp_path / "d.lock"),
        )
        r = fs.fast_levelup_operator("芬", target_level=10)
        assert r.ok is False and r.code == ErrorCode.DEVICE_DISCONNECTED

        tk = MaaToolkit(
            ctrl, MagicMock(), CoalaMemory(tmp_path / "m2"), SafetyGuard(tmp_path / "g2.json"),
            GameDataIndex(DATA_DIR), DeviceLock(tmp_path / "d2.lock"), maa_config_dir=tmp_path / "cfg",
        )
        detail = tk._inspect_stage_detail_from_items(
            None,
            ["快捷编队", "助战", "开始行动"],
            [("快捷编队", 1000, 40), ("助战", 1100, 300), ("开始行动", 1120, 620)],
            "1-5",
            scene="SQUAD_PREP",
            scene_confidence=0.9,
        )
        assert detail["is_squad_screen"] is True
        assert detail["matches_expected"] is False



def test_operational_errors_take_precedence_over_previous_variant_kills() -> None:
    for code, outcome, expected in (
        (ErrorCode.TIMEOUT, "", FailureCategory.NAV_FAILED),
        (ErrorCode.MODAL_OBSTRUCTED, "", FailureCategory.UNKNOWN_UI_STUCK),
        (ErrorCode.VERIFICATION_FAILED, "modal_obstructed", FailureCategory.UNKNOWN_UI_STUCK),
    ):
        result = ToolResult(
            ok=False, code=code,
            data={"attempts": [{"battle_outcome": "defeat", "kills": 24, "total": 57}], "battle_outcome": outcome},
        )
        assert classify_failure(result, kind="push_stage")[0] == expected.value


def test_resource_shortage_survives_intervening_stage_report_and_reloads(tmp_path: Path) -> None:
    mem, guard, gd, ctrl, perception, ui, battle, maa, fast, runner = _make_runtime_deps(tmp_path)
    fast.fast_levelup_operator.return_value = ToolResult(
        ok=False, code=ErrorCode.VERIFICATION_FAILED, error="作战记录不足",
        data={"failure_category": FailureCategory.RESOURCE_EXHAUSTED.value},
    )
    maa.maa_auto_battle.return_value = ToolResult(
        ok=False, code=ErrorCode.VERIFICATION_FAILED, error="作战失败",
        data={"battle_outcome": "defeat", "battle_progress": {"max_kills": 18, "enemies_total": 57}},
    )
    llm = MagicMock()
    llm.secrets_for_redaction.return_value = ()
    deps = dict(
        ctrl=ctrl, perception=perception, ui_toolkit=ui, battle_engine=battle,
        maa_toolkit=maa, maa_runner=runner, gamedata=gd, memory=mem,
        guard=guard, llm_client=llm, skills_dir=SKILLS_DIR, fast_skills=fast,
    )
    runtime = AutonomousRuntime(**deps)
    try:
        _, rep_raise = runtime.orchestrator.execute_raise_operator(operator_name="玫兰莎", target_level=20)
        assert rep_raise.failure_category == "resource_exhausted"
        _, rep_push = runtime.orchestrator.execute_push_stage(stage="1-5")
        assert rep_push.failure_category == "combat_mid_defeat"
        assert mem.load_runtime_state().last_mission_report["kind"] == "push_stage"
    finally:
        runtime.close()

    restored = AutonomousRuntime(**deps)
    try:
        queue_status = restored.orchestrator.queue_status()
        assert queue_status["operator_resource_shortage"]["reason"] == "作战记录不足"
        prompt = restored.agent._build_strategic_prompt(queue_status=queue_status)
        assert '"reason":"作战记录不足"' in prompt
        res_blocked, _ = restored.orchestrator.execute_raise_operator(operator_name="玫兰莎", target_level=20)
        assert res_blocked.ok is False
        fast.fast_levelup_operator.assert_called_once()
        res_award, rep_award = restored.orchestrator.execute_collect_rewards(include_infrast=False, include_recruit=False, include_mall=False)
        assert res_award.ok and rep_award.status == "completed"
        fast.fast_levelup_operator.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"after_lv": 20})
        res_after, _ = restored.orchestrator.execute_raise_operator(operator_name="玫兰莎", target_level=20)
        assert res_after.ok is True
    finally:
        restored.close()

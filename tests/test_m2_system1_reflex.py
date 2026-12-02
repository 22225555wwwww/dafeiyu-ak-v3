"""Unit & integration tests for M2-Part 2 System1Reflex fast reflex executor."""

from __future__ import annotations

from base64 import b64encode
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, create_autospec

from fastapi.testclient import TestClient

from ak_v3.brain import CoalaMemory, DafeiyuReActAgent, ToolRegistry
from ak_v3.brain.system1_reflex import (
    System1Reflex,
    is_inspection_only_objective,
)
from ak_v3.brain.tools import BattleEngineProtocol, MaaToolkitProtocol, UIToolkitProtocol
from ak_v3.contracts import (
    AutonomyPhase,
    ErrorCode,
    GuardStatus,
    PerceptionEngineProtocol,
    RuntimeEvent,
    SafetyGuardProtocol,
    ToolResult,
)
from ak_v3.web import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = REPO_ROOT / "skills"
_TINY_JPEG_B64 = b64encode(b"\xff\xd8\xff\xd9").decode("ascii")


def _obs_result(
    *,
    scene: str,
    scene_conf: float = 0.92,
    marks: list[dict[str, Any]] | None = None,
    ocr_lines: list[str] | None = None,
    spotlight_boxes: list[list[int]] | None = None,
    changed: bool = True,
    sig_sim: float = 0.20,
    code: ErrorCode = ErrorCode.OK,
    ok: bool = True,
    error: str = "",
) -> ToolResult:
    return ToolResult(
        ok=ok,
        code=code,
        data={
            "scene": scene,
            "scene_confidence": scene_conf,
            "marks": marks or [],
            "ocr_lines": ocr_lines or [],
            "spotlight_boxes": spotlight_boxes or [],
            "changed": changed,
            "signature_similarity": sig_sim,
            "is_dark_modal": scene == "POPUP_MODAL",
            "has_spotlight": bool(spotlight_boxes),
        },
        error=error,
        latency_ms=18,
        image_b64=_TINY_JPEG_B64,
    )


def _make_llm_response(
    content: str = "",
    tool_calls: list[tuple[str, dict[str, Any]]] | None = None,
) -> Any:
    calls = []
    for idx, (name, args) in enumerate(tool_calls or ()):
        calls.append(
            SimpleNamespace(
                id=f"call_{idx}_{name}",
                type="function",
                function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
            )
        )
    message = SimpleNamespace(content=content, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


def _make_guard(*, enabled: bool = True, halted: bool = False) -> MagicMock:
    guard = create_autospec(SafetyGuardProtocol, instance=True)
    guard.is_halted.return_value = halted
    guard.status.return_value = GuardStatus(enabled=enabled, halted=halted)
    return guard


def _make_tools() -> tuple[MagicMock, MagicMock, MagicMock]:
    ui = create_autospec(UIToolkitProtocol, instance=True)
    battle = MagicMock()
    maa = create_autospec(MaaToolkitProtocol, instance=True)
    battle.ensure_paused_if_in_live_combat.return_value = {"in_battle": False, "was_live": False, "paused": False}
    return ui, battle, maa


class TestSystem1ReflexRules:
    def test_rule1_splash_loading(self) -> None:
        reflex = System1Reflex()
        dec = reflex.decide({"scene": "SPLASH_LOADING", "scene_confidence": 0.85, "marks": [], "ocr_lines": ["LOADING"]})
        assert dec is not None
        assert dec.rule == "splash_wait"
        assert dec.action == {"type": "wait", "seconds": 1.5}

    def test_rule2_tutorial_priority_and_limits(self) -> None:
        reflex = System1Reflex()
        dec1 = reflex.decide(
            {
                "scene": "TUTORIAL_GUIDE",
                "scene_confidence": 0.90,
                "marks": [
                    {"id": 2, "cls": "skip_btn", "conf": 0.95},
                    {"id": 5, "cls": "tutorial_spotlight", "conf": 0.80},
                ],
                "ocr_lines": ["跳过"],
            }
        )
        assert dec1 is not None
        assert dec1.rule == "tutorial_spotlight"
        assert dec1.action == {"type": "click_mark", "mark_id": 5}

        dec2 = reflex.decide(
            {
                "scene": "TUTORIAL_GUIDE",
                "scene_confidence": 0.90,
                "marks": [
                    {"id": 2, "cls": "skip_btn", "conf": 0.90},
                    {"id": 5, "cls": "tutorial_spotlight", "conf": 0.80, "dimmed": True},
                ],
                "ocr_lines": [],
            }
        )
        assert dec2 is not None
        assert dec2.rule == "tutorial_skip"
        assert dec2.action == {"type": "click_mark", "mark_id": 2}

        dec3 = reflex.decide(
            {
                "scene": "TUTORIAL_GUIDE",
                "scene_confidence": 0.90,
                "marks": [],
                "spotlight_boxes": [],
                "ocr_lines": ["PRTS: 点击画面继续"],
            },
            blind_tap_count=0,
        )
        assert dec3 is not None
        assert dec3.rule == "tutorial_continue_tap"
        assert dec3.action == {"type": "tap", "x": 640, "y": 360}

        # Blocked if spotlight_boxes exist or blind_tap_count >= 2 or no continue cue
        assert (
            reflex.decide(
                {
                    "scene": "TUTORIAL_GUIDE",
                    "scene_confidence": 0.90,
                    "marks": [],
                    "spotlight_boxes": [[10, 10, 50, 50]],
                    "ocr_lines": ["点击画面"],
                }
            )
            is None
        )
        assert (
            reflex.decide(
                {
                    "scene": "TUTORIAL_GUIDE",
                    "scene_confidence": 0.90,
                    "marks": [],
                    "spotlight_boxes": [],
                    "ocr_lines": ["点击画面"],
                },
                blind_tap_count=2,
            )
            is None
        )
        assert (
            reflex.decide(
                {"scene": "TUTORIAL_GUIDE", "scene_confidence": 0.90, "marks": [], "ocr_lines": ["部署干员"]}
            )
            is None
        )

    def test_rule3_dialogue_story_priority(self) -> None:
        reflex = System1Reflex()
        d1 = reflex.decide(
            {
                "scene": "DIALOGUE_STORY",
                "scene_confidence": 0.91,
                "marks": [{"id": 3, "cls": "skip_btn", "conf": 0.88}],
                "ocr_lines": ["阿米娅", "跳过"],
            }
        )
        assert d1 is not None and d1.rule == "dialogue_skip" and d1.action == {"type": "click_mark", "mark_id": 3}

        d2 = reflex.decide(
            {
                "scene": "DIALOGUE_STORY",
                "scene_confidence": 0.91,
                "marks": [{"id": 7, "cls": "btn_confirm", "conf": 0.85}],
                "ocr_lines": ["跳过对话"],
            }
        )
        assert d2 is not None and d2.rule == "dialogue_skip_confirm" and d2.action == {"type": "click_mark", "mark_id": 7}

        d3 = reflex.decide({"scene": "DIALOGUE_STORY", "scene_confidence": 0.91, "marks": [], "ocr_lines": ["凯尔希"]})
        assert d3 is not None and d3.rule == "dialogue_tap" and d3.action == {"type": "tap", "x": 640, "y": 360}

    def test_rule4_popup_modal_strict_whitelist(self) -> None:
        reflex = System1Reflex()
        m_reward = reflex.decide(
            {
                "scene": "POPUP_MODAL",
                "scene_confidence": 0.89,
                "marks": [{"id": 4, "cls": "btn_confirm", "conf": 0.85}],
                "ocr_lines": ["获得物资", "龙门币 x1000"],
            }
        )
        assert m_reward is not None and m_reward.rule == "modal_reward"
        assert m_reward.action == {"type": "click_mark", "mark_id": 4}

        m_skip = reflex.decide(
            {
                "scene": "POPUP_MODAL",
                "scene_confidence": 0.89,
                "marks": [{"id": 9, "cls": "btn_confirm", "conf": 0.90}],
                "ocr_lines": ["是否跳过剧情？"],
            }
        )
        assert m_skip is not None and m_skip.rule == "modal_skip_confirm"
        assert m_skip.action == {"type": "click_mark", "mark_id": 9}

        m_tip = reflex.decide(
            {"scene": "POPUP_MODAL", "scene_confidence": 0.89, "marks": [], "ocr_lines": ["点击画面以继续"]}
        )
        assert m_tip is not None and m_tip.rule == "modal_prts_tip"
        assert m_tip.action == {"type": "tap", "x": 640, "y": 360}

        m_ann = reflex.decide(
            {
                "scene": "POPUP_MODAL",
                "scene_confidence": 0.89,
                "marks": [{"id": 11, "cls": "btn_close_x", "conf": 0.86}],
                "ocr_lines": ["活动公告", "今日不再提示"],
            }
        )
        assert m_ann is not None and m_ann.rule == "modal_announcement_close"
        assert m_ann.action == {"type": "click_mark", "mark_id": 11}

        # Unrecognized modal MUST return None
        assert (
            reflex.decide(
                {
                    "scene": "POPUP_MODAL",
                    "scene_confidence": 0.95,
                    "marks": [{"id": 1, "cls": "btn_confirm", "conf": 0.99}],
                    "ocr_lines": ["未知确认框", "请确认当前操作"],
                }
            )
            is None
        )

    def test_rule5_mission_list_and_no_false_veto(self) -> None:
        reflex = System1Reflex()
        d_all = reflex.decide(
            {
                "scene": "MISSION_LIST",
                "scene_confidence": 0.93,
                "marks": [
                    {"id": 1, "cls": "btn_claim_one", "conf": 0.90, "text": "领取"},
                    {"id": 2, "cls": "btn_claim_all", "conf": 0.92, "text": "全部领取"},
                ],
                "ocr_lines": ["消耗200理智", "信用交易所购买1件商品"],
            }
        )
        assert d_all is not None
        assert d_all.rule == "mission_claim_all"
        assert d_all.action == {"type": "click_mark", "mark_id": 2}

        d_one = reflex.decide(
            {
                "scene": "MISSION_LIST",
                "scene_confidence": 0.93,
                "marks": [
                    {"id": 1, "cls": "btn_claim_one", "conf": 0.85, "text": "领取"},
                    {"id": 2, "cls": "btn_claim_all", "conf": 0.92, "dimmed": True},
                ],
                "ocr_lines": ["日常任务"],
            }
        )
        assert d_one is not None and d_one.rule == "mission_claim_one" and d_one.action["mark_id"] == 1

        # Exhausted or low-conf should return None
        assert (
            reflex.decide(
                {
                    "scene": "MISSION_LIST",
                    "scene_confidence": 0.93,
                    "marks": [{"id": 1, "cls": "btn_claim_one", "conf": 0.40}],
                    "ocr_lines": [],
                }
            )
            is None
        )

    def test_rule6_settlement_scenes(self) -> None:
        reflex = System1Reflex()
        for scene in ("VICTORY_3STAR", "VICTORY_SUB3", "DEFEAT_REFUND"):
            d = reflex.decide({"scene": scene, "scene_confidence": 0.84, "marks": [], "ocr_lines": ["行动结束"]})
            assert d is not None and d.rule == "settlement_tap"
            assert d.action == {"type": "tap", "x": 640, "y": 560}
        # High conf >= 0.88 fires even without OCR cue
        d_hi = reflex.decide({"scene": "VICTORY_3STAR", "scene_confidence": 0.91, "marks": [], "ocr_lines": []})
        assert d_hi is not None and d_hi.rule == "settlement_tap"
        # Medium conf without cue hands off
        assert reflex.decide({"scene": "VICTORY_3STAR", "scene_confidence": 0.82, "marks": [], "ocr_lines": []}) is None


class TestSystem1SafetyAndGuard:
    def test_rule0_safety_vetoes_and_strategic_scenes(self) -> None:
        reflex = System1Reflex()
        # Auth / captcha veto
        assert (
            reflex.decide(
                {"scene": "DIALOGUE_STORY", "scene_confidence": 0.95, "marks": [], "ocr_lines": ["请完成滑动验证"]}
            )
            is None
        )
        assert (
            reflex.decide(
                {"scene": "POPUP_MODAL", "scene_confidence": 0.95, "marks": [], "ocr_lines": ["获得物资", "账号登录"]}
            )
            is None
        )
        # Modal strict bare spend veto overrides reward whitelist
        assert (
            reflex.decide(
                {
                    "scene": "POPUP_MODAL",
                    "scene_confidence": 0.95,
                    "marks": [{"id": 1, "cls": "btn_confirm", "conf": 0.95}],
                    "ocr_lines": ["获得物资", "是否消耗至纯源石购买理智"],
                }
            )
            is None
        )
        assert (
            reflex.decide(
                {
                    "scene": "POPUP_MODAL",
                    "scene_confidence": 0.95,
                    "marks": [{"id": 1, "cls": "btn_confirm", "conf": 0.95}],
                    "ocr_lines": ["获得奖励", "花费源石继续"],
                }
            )
            is None
        )
        assert reflex.stats()["vetoes"] >= 4

        # Low scene confidence
        assert reflex.decide({"scene": "DIALOGUE_STORY", "scene_confidence": 0.68, "marks": [], "ocr_lines": []}) is None
        # Strategic scenes always hand off
        for s in ("HOME", "STAGE_MAP", "BATTLE_FREE", "GACHA_SHOP", "OPERATOR_LIST"):
            assert reflex.decide({"scene": s, "scene_confidence": 0.99, "marks": [], "ocr_lines": []}) is None

    def test_inspection_only_objective_guard(self) -> None:
        assert is_inspection_only_objective("截屏看一下当前状态") is True
        assert is_inspection_only_objective("看一下现在什么界面，汇报给我") is True
        assert is_inspection_only_objective("看一下状态并继续推进主线") is False
        assert is_inspection_only_objective("") is False

        reflex = System1Reflex()
        assert (
            reflex.decide(
                {"scene": "DIALOGUE_STORY", "scene_confidence": 0.95, "marks": [], "ocr_lines": []},
                objective="截屏看一下当前状态",
            )
            is None
        )
        assert (
            reflex.decide(
                {"scene": "DIALOGUE_STORY", "scene_confidence": 0.95, "marks": [], "ocr_lines": []},
                objective="看一下状态并继续推进主线",
            )
            is not None
        )


class TestSystem1BurstAndAgentIntegration:
    def test_run_burst_multistep_chain_and_handoff(self) -> None:
        reflex = System1Reflex(max_burst=5, max_no_change=2)
        ui = MagicMock()
        ui.ui_observe.return_value = _obs_result(
            scene="DIALOGUE_STORY",
            scene_conf=0.92,
            marks=[{"id": 1, "cls": "skip_btn", "conf": 0.95}],
            ocr_lines=["跳过"],
        )
        ui.ui_act.side_effect = [
            _obs_result(
                scene="POPUP_MODAL",
                scene_conf=0.90,
                marks=[{"id": 4, "cls": "btn_confirm", "conf": 0.91}],
                ocr_lines=["是否跳过剧情"],
                changed=True,
                sig_sim=0.35,
            ),
            _obs_result(
                scene="HOME",
                scene_conf=0.96,
                marks=[],
                ocr_lines=["终端", "干员"],
                changed=True,
                sig_sim=0.15,
            ),
        ]

        report = reflex.run_burst(ui)
        assert len(report.steps) == 2
        assert report.stop_reason == "handoff"
        assert report.any_changed is True
        assert report.last_result is not None and report.last_result.data["scene"] == "HOME"
        stats = reflex.stats()
        assert stats["bursts_run"] == 1
        assert stats["steps_executed"] == 2
        assert stats["llm_calls_saved"] == 2
        assert stats["by_rule"] == {"dialogue_skip": 1, "modal_skip_confirm": 1}

    def test_run_burst_no_change_abort_and_max_burst(self) -> None:
        reflex = System1Reflex(max_burst=5, max_no_change=2)
        ui = MagicMock()
        unchanged = _obs_result(
            scene="DIALOGUE_STORY",
            scene_conf=0.92,
            marks=[],
            ocr_lines=["对白"],
            changed=False,
            sig_sim=0.95,
        )
        ui.ui_observe.return_value = unchanged
        ui.ui_act.return_value = unchanged

        report = reflex.run_burst(ui)
        assert len(report.steps) == 2
        assert report.stop_reason == "no_change_abort"
        assert reflex.stats()["no_change_aborts"] == 1

        reflex_cap = System1Reflex(max_burst=3, max_no_change=2)
        ui2 = MagicMock()
        changed_obs = _obs_result(scene="DIALOGUE_STORY", scene_conf=0.92, changed=True, sig_sim=0.30)
        ui2.ui_observe.return_value = changed_obs
        ui2.ui_act.return_value = changed_obs
        report_cap = reflex_cap.run_burst(ui2)
        assert len(report_cap.steps) == 3
        assert report_cap.stop_reason == "max_burst"

    def test_react_agent_pre_and_post_reflex_integration(self, tmp_path: Path) -> None:
        ui, battle, maa = _make_tools()
        mem = CoalaMemory(tmp_path / "mem1")
        guard = _make_guard()
        registry = ToolRegistry(
            ui_toolkit=ui,
            battle_engine=battle,
            maa_toolkit=maa,
            gamedata=None,
            memory=mem,
            guard=guard,
            skills_dir=SKILLS_DIR,
        )
        reflex = System1Reflex(max_burst=5, max_no_change=2)

        # Sequence: Pre-Step-1 clears DIALOGUE -> MODAL -> HOME (2 reflex steps, 0 LLM calls).
        # Then LLM calls ui_act -> lands on VICTORY_3STAR -> Post-tool clears VICTORY_3STAR -> HOME.
        # Then LLM calls finish_cycle.
        ui.ui_observe.return_value = _obs_result(
            scene="DIALOGUE_STORY",
            marks=[{"id": 1, "cls": "skip_btn", "conf": 0.94}],
            ocr_lines=["跳过"],
        )
        ui.ui_act.side_effect = [
            # Reflex pre step 1 -> modal
            _obs_result(
                scene="POPUP_MODAL",
                marks=[{"id": 2, "cls": "btn_confirm", "conf": 0.93}],
                ocr_lines=["是否跳过剧情"],
                changed=True,
                sig_sim=0.30,
            ),
            # Reflex pre step 2 -> HOME (handoff)
            _obs_result(scene="HOME", marks=[], ocr_lines=["终端"], changed=True, sig_sim=0.20),
            # System 2 Step 1 ui_act -> VICTORY_3STAR
            _obs_result(scene="VICTORY_3STAR", scene_conf=0.93, marks=[], ocr_lines=["行动结束"], changed=True, sig_sim=0.25),
            # Reflex post step 1 -> HOME (handoff)
            _obs_result(scene="HOME", marks=[], ocr_lines=["终端"], changed=True, sig_sim=0.20),
        ]

        llm = MagicMock()
        llm.complete.side_effect = [
            _make_llm_response("点击进入结算", [("ui_act", {"actions": [{"type": "tap", "x": 900, "y": 500}]})]),
            _make_llm_response("完成啦", [("finish_cycle", {"summary": "已经顺畅收尾回到主页啦。", "outcome": "completed"})]),
        ]

        events: list[RuntimeEvent] = []
        agent = DafeiyuReActAgent(llm, registry, mem, guard, ui_toolkit=ui, system1_reflex=reflex)
        result = agent.run_cycle("继续推进主线", max_steps=10, emit_event=events.append)

        assert result.outcome == "completed"
        assert llm.complete.call_count == 2  # NOT called on dialogue, modal, or victory!
        reflex_events = [ev for ev in events if ev.kind == "reflex"]
        assert len(reflex_events) == 3
        assert result.steps == 5  # 2 pre-reflex + 1 ui_act + 1 post-reflex + 1 finish_cycle
        assert reflex.stats()["llm_calls_saved"] == 3

        # Confirm [System 1 本地零Token反射...] summary reached LLM messages
        first_llm_msgs = llm.complete.call_args_list[0].args[0]
        assert any(
            isinstance(m.get("content"), list)
            and any("System 1 本地零Token反射" in str(p.get("text", "")) for p in m["content"] if isinstance(p, dict))
            for m in first_llm_msgs
        )

    def test_react_agent_reflex_auth_pause(self, tmp_path: Path) -> None:
        ui, battle, maa = _make_tools()
        mem = CoalaMemory(tmp_path / "mem2")
        guard = _make_guard(enabled=True)
        registry = ToolRegistry(
            ui_toolkit=ui,
            battle_engine=battle,
            maa_toolkit=maa,
            gamedata=None,
            memory=mem,
            guard=guard,
            skills_dir=SKILLS_DIR,
        )
        reflex = System1Reflex()
        ui.ui_observe.return_value = _obs_result(
            scene="POPUP_MODAL",
            ocr_lines=["请完成滑动验证"],
        )
        llm = MagicMock()
        agent = DafeiyuReActAgent(llm, registry, mem, guard, ui_toolkit=ui, system1_reflex=reflex)
        res = agent.run_cycle("推进主线")
        assert res.phase == AutonomyPhase.PAUSED_LOGIN
        assert res.auth_required is True
        assert llm.complete.call_count == 0


class TestPerceptionStatusReflexEndpoint:
    def test_perception_status_includes_reflex_stats(self) -> None:
        perc = SimpleNamespace(
            openvino_status=lambda: {
                "ready": True,
                "cls_ready": True,
                "det_ready": True,
                "cls_precision": "int8",
                "det_precision": "int8",
            }
        )
        reflex = System1Reflex(enabled=True)
        runtime = SimpleNamespace(system1_reflex=reflex)
        app = create_app(perception=perc, runtime=runtime)
        client = TestClient(app)

        resp = client.get("/api/v3/perception/status")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["ready"] is True
        assert payload["reflex"]["enabled"] is True
        assert payload["reflex"]["steps_executed"] == 0
        assert payload["reflex"]["llm_calls_saved"] == 0
        assert payload["reflex"]["by_rule"] == {}

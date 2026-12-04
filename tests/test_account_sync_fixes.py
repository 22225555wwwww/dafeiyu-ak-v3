"""Regression tests for Account State Synchronization, S-stage mainline chain, HUD OCR & intra-cycle updates."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from ak_v3.brain.memory import CoalaMemory
from ak_v3.brain.orchestrator import FixedActionExecutor
from ak_v3.brain.react_agent import DafeiyuReActAgent, _extract_rescue_victory_info
from ak_v3.brain.tools import ToolRegistry
from ak_v3.contracts import (
    ErrorCode,
    PageSignature,
    PerceptionObservation,
    RuntimeState,
    ToolResult,
    UIMark,
)
from ak_v3.engines.ui_toolkit import UIToolkit
from ak_v3.gamedata import GameDataIndex
from ak_v3.guard import SafetyGuard
from ak_v3.perception.account_hud import (
    AccountHUDReader,
    harvest_stage_detail_auto_deploy,
    parse_doctor_level,
)
from ak_v3.timeutil import local_tz

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
SKILLS_DIR = REPO_ROOT / "skills"


def _bright_frame() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(110, 210, size=(720, 1280, 3), dtype=np.uint8)


def test_mandatory_sub_stages_in_mainline_chain_and_reconcile_retraction(tmp_path: Path) -> None:
    """S2-1..S2-12 are mandatory MAIN gates; reconciling S2-1 must retract bogus 2-2/2-3 clears."""
    gd = GameDataIndex(DATA_DIR)
    assert gd.adjacent_main_stages("2-1")["next"]["code"] == "S2-1"
    assert gd.adjacent_main_stages("S2-1")["next"]["code"] == "2-2"
    assert gd.adjacent_main_stages("S2-4")["next"]["code"] == "2-3"
    assert gd.stage_unlock_prereqs("2-2") == ["S2-1"]
    assert gd.stage_unlock_prereqs("2-3") == ["S2-4"]
    # Optional Chapter 3 sub-stage S3-1 stays optional and never blocks 3-1 -> 3-2.
    assert gd.adjacent_main_stages("3-1")["next"]["code"] == "3-2"
    canon, tail = gd.main_stages_from("S2-1")
    assert canon == "S2-1"
    assert any(s["code"] == "2-2" for s in tail)
    assert any(s["code"] == "2-3" for s in tail)

    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    mem.ledger.commit_stage_result(stage_code="2-1", victory=True, stars=3, source="maa_copilot")
    mem.ledger.commit_stage_result(stage_code="2-2", victory=True, stars=2, source="rescue_settlement")
    mem.ledger.commit_telemetry(current_main_stage="2-3", source="system_update_snapshot")

    rec = mem.ledger.reconcile_main_stage("S2-1", source="hud_roi:home")
    assert rec["ok"] is True
    assert rec["current_main_stage"] == "S2-1"
    assert "2-2" in rec["retracted_stages"]
    snap = mem.read_ledger_snapshot()
    assert snap.to_account_snapshot().current_main_stage == "S2-1"
    assert "current_main_stage" not in snap.stale_fields
    assert "2-1" in snap.cleared_stage_codes()
    assert "2-2" not in snap.cleared_stage_codes()


def test_doctor_level_single_digit_fallback_and_noise_isolation() -> None:
    """Weak noise box inside doctor_level ROI must not drop valid digit; direct crop fallback rescues single '6'."""
    assert parse_doctor_level("LV.6") == 6
    assert parse_doctor_level("L V 6") == 6
    assert parse_doctor_level("6") == 6
    assert parse_doctor_level("6/166") is None
    assert parse_doctor_level("6 12") is None
    assert parse_doctor_level("LV.999") is None

    # Case 1: detect_and_recognize returns strong "6" plus weak noise "O" (<0.55) -> must still parse 6!
    class _NoisyDetOCR:
        ready = True

        def detect_and_recognize(self, frame, max_boxes=8, min_score=0.45, roi=None):
            if roi == (50, 265, 175, 370):
                return [
                    {"text": "O", "confidence": 0.46},
                    {"text": "6", "confidence": 0.96},
                ]
            if roi == (745, 130, 895, 228):
                return [{"text": "214", "confidence": 0.95}]
            if roi == (735, 222, 900, 275):
                return [{"text": "/166", "confidence": 0.94}]
            return []

    r1 = AccountHUDReader(_NoisyDetOCR()).read_frame(_bright_frame(), scene="HOME", frame_seq=1)
    assert r1.fields["doctor_level"] == 6
    assert r1.fields["sanity_cur"] == 214
    assert r1.fields["sanity_max"] == 166

    # Case 2: DBNet misses single digit "6" completely -> recognize_crop(is_number=True) rescues it!
    class _MissedDetWithRecOCR:
        ready = True

        def detect_and_recognize(self, frame, max_boxes=8, min_score=0.45, roi=None):
            if roi == (50, 265, 175, 370):
                return []
            if roi == (745, 130, 895, 228):
                return [{"text": "120", "confidence": 0.95}]
            if roi == (735, 222, 900, 275):
                return [{"text": "/166", "confidence": 0.94}]
            return []

        def recognize_crop(self, crop, is_number=False):
            if is_number and crop.shape[0] <= 110 and crop.shape[1] <= 130:
                return ("6", 0.93)
            return ("", 0.0)

    r2 = AccountHUDReader(_MissedDetWithRecOCR()).read_frame(_bright_frame(), scene="HOME", frame_seq=2)
    assert r2.fields["doctor_level"] == 6

    # Case 3: DBNet sees ONLY "LV" (misses "6") -> fallback MUST crop tight inner (72,282,152,338), NEVER full ROI!
    seen_crop_shapes: list[tuple[int, int]] = []

    class _OnlyLvDetOCR:
        ready = True

        def detect_and_recognize(self, frame, max_boxes=8, min_score=0.45, roi=None):
            if roi == (50, 265, 175, 370):
                return [{"text": "LV", "confidence": 0.99}]
            if roi == (735, 222, 900, 275):
                return [{"text": "/166", "confidence": 0.95}]
            return []

        def recognize_crop(self, crop, is_number=False):
            seen_crop_shapes.append((crop.shape[0], crop.shape[1]))
            # Full ROI (105x125) would read noisy "16"; inner ROI (56x80) reads crisp "6".
            if crop.shape[:2] == (56, 80):
                return ("6", 0.998)
            return ("16", 0.77)

    r3 = AccountHUDReader(_OnlyLvDetOCR()).read_frame(_bright_frame(), scene="HOME", frame_seq=3)
    assert r3.fields["doctor_level"] == 6
    assert (56, 80) in seen_crop_shapes
    assert (105, 125) not in seen_crop_shapes


def test_commit_telemetry_rejects_bogus_doctor_level_against_verified_sanity_max(tmp_path: Path) -> None:
    """When ledger already has verified sanity_max=166, bogus OCR doctor_level=16 must be rejected, not accepted."""
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    mem.ledger.commit_telemetry(doctor_level=6, sanity_cur=214, sanity_max=166, source="hud_roi:home")

    bad = mem.ledger.commit_telemetry(doctor_level=16, sanity_cur=214, sanity_max=166, source="hud_roi:home")
    assert bad["ok"] is True
    assert "doctor_level" in bad["rejected"]
    assert "doctor_level" not in bad["accepted"]
    assert bad["accepted"]["sanity_max"] == 166
    assert mem.get_snapshot().doctor_level == 6


def test_ledger_depot_roster_invalidation_ttl_and_precise_lmd_protection(tmp_path: Path) -> None:
    """Ledger tracks depot/roster staleness, TTL soft-decay, E1 level reset, and protects exact LMD from 万 rounding."""
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)

    # 1. Commit exact LMD 11457 from HOME HUD, then depot scan returns rounded 11000 ("1.1万").
    mem.ledger.commit_telemetry(lmd=11457, orundum=200, sanity_cur=100, sanity_max=166, source="hud_roi:home")
    mem.ledger.commit_depot_scan(
        [
            {"id": "4001", "name": "龙门币", "count": 11000},
            {"id": "2003", "name": "中级作战记录", "count": 5},
        ],
        source="maa_scan_depot",
    )
    snap = mem.read_ledger_snapshot()
    assert snap.to_account_snapshot().lmd == 11457  # Exact LMD protected!
    assert snap.depot_status == "verified"

    # 2. Invalidate depot & roster explicitly.
    mem.ledger.commit_box_scan(
        [{"id": "char_172_svrash", "name": "银灰", "rarity": 6, "elite": 0, "level": 50, "potential": 1, "own": True}],
        source="maa_scan_box",
    )
    assert mem.read_ledger_snapshot().roster_status == "verified"

    # E1 promotion resets level to 1 automatically & records skill_level.
    delta_res = mem.ledger.commit_operator_delta("银灰", new_elite=1, new_skill_level=4, source="maa_train_operator")
    assert delta_res["ok"] is True
    silverash = mem.get_box()[0]
    assert silverash["elite"] == 1
    assert silverash["level"] == 1
    assert silverash["skill_level"] == 4

    mem.ledger.invalidate_depot(reason="farm_stage")
    mem.ledger.invalidate_roster(reason="gacha_ten")
    snap_dirty = mem.read_ledger_snapshot()
    assert snap_dirty.depot_status == "stale"
    assert snap_dirty.roster_status == "stale"

    # 3. After LMD becomes stale, depot scan CAN update LMD even if rounded.
    mem.ledger.invalidate_fields(("lmd",), reason="spend")
    mem.ledger.commit_depot_scan(
        [{"id": "4001", "name": "龙门币", "count": 11000}, {"id": "2003", "name": "中级作战记录", "count": 10}],
        source="maa_scan_depot",
    )
    assert mem.read_ledger_snapshot().to_account_snapshot().lmd == 11000
    assert mem.read_ledger_snapshot().depot_status == "verified"

    # 4. TTL soft staleness when reading 8 hours later.
    future = datetime.now(local_tz()) + timedelta(hours=8)
    snap_old = mem.read_ledger_snapshot(now_dt=future)
    assert "lmd" in snap_old.stale_fields
    assert snap_old.depot_status == "stale"
    assert snap_old.roster_status == "stale"


def test_gacha_collect_rewards_and_stale_depot_raise_operator(tmp_path: Path) -> None:
    """Gacha/collect_rewards invalidate depot/roster/orundum; stale depot doesn't falsely block raise_operator."""
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    guard = SafetyGuard(tmp_path / "guard.json")
    guard.set_allow_orundum_gacha(True)

    mem.ledger.commit_telemetry(lmd=50000, orundum=6000, sanity_cur=150, sanity_max=166, source="hud_roi:home")
    mem.ledger.commit_box_scan(
        [{"id": "char_172_svrash", "name": "银灰", "rarity": 6, "elite": 0, "level": 10, "potential": 1, "own": True}],
        source="maa_scan_box",
    )
    # Depot initially has 0 EXP records!
    mem.ledger.commit_depot_scan(
        [{"id": "4001", "name": "龙门币", "count": 50000}, {"id": "2001", "name": "基础作战记录", "count": 0}],
        source="maa_scan_depot",
    )

    maa = MagicMock()
    maa.maa_utility.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"action": "gacha_ten"})
    maa.maa_daily.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"modules": ["award"]})
    fast_skills = MagicMock()
    fast_skills.fast_levelup_operator.return_value = ToolResult(
        ok=True, code=ErrorCode.OK, data={"operator": "银灰", "before_lv": 10, "after_lv": 20}
    )

    state = RuntimeState()
    ex = FixedActionExecutor(
        maa_toolkit=maa,
        fast_skills=fast_skills,
        ui_toolkit=None,
        system1_reflex=None,
        memory=mem,
        guard=guard,
        gamedata=gd,
        state_getter=lambda: state,
        state_saver=lambda s: None,
        lock=threading.RLock(),
    )

    # Fresh depot with 0 EXP MUST still block raise_operator (P0 #5 intact!).
    res_blocked, _ = ex.execute_raise_operator(operator_name="银灰", target_level=20)
    assert not res_blocked.ok
    assert res_blocked.data.get("precheck_shortage") is True

    # Gacha marks orundum + depot + roster stale!
    res_gacha, _ = ex.execute_gacha(mode="ten", banner_type="newbie")
    assert res_gacha.ok
    snap_after_gacha = mem.read_ledger_snapshot()
    assert "orundum" in snap_after_gacha.stale_fields
    assert snap_after_gacha.depot_status == "stale"
    assert snap_after_gacha.roster_status == "stale"

    # collect_rewards marks depot stale, so raise_operator is NOT falsely blocked by old 0-EXP snapshot!
    res_rew, _ = ex.execute_collect_rewards(include_infrast=False, include_recruit=False, include_mall=False)
    assert res_rew.ok
    assert mem.read_ledger_snapshot().depot_status == "stale"
    res_raise, _ = ex.execute_raise_operator(operator_name="银灰", target_level=20)
    assert res_raise.ok
    assert mem.get_box()[0]["level"] == 20


def test_passive_ui_toolkit_harvest_and_stage_detail_auto_deploy(tmp_path: Path) -> None:
    """UIToolkit passively updates HUD telemetry on HOME and upgrades auto_deploy_unlocked on STAGE_DETAIL."""
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    guard = SafetyGuard(tmp_path / "guard.json")
    mem.ledger.commit_stage_result(stage_code="LS-2", victory=True, stars=2, source="maa_copilot")
    assert "LS-2" not in mem.read_ledger_snapshot().auto_deploy_codes()

    # 1. STAGE_DETAIL with high-conf proxy_checkbox_on upgrades LS-2 to 3★ auto_deploy_unlocked!
    obs_detail = PerceptionObservation(
        timestamp=1.0,
        scene="STAGE_DETAIL",
        scene_confidence=0.92,
        ocr_lines=["LS-2", "游击战演习", "代理指挥", "开始行动"],
        marks=[
            UIMark(id=1, kind="text", text="LS-2", cx=820, cy=120, box=(780, 100, 860, 140)),
            UIMark(
                id=2,
                kind="icon",
                ui_class="proxy_checkbox_on",
                confidence=0.88,
                cx=1050,
                cy=610,
                box=(1020, 595, 1080, 625),
            ),
        ],
        signature=PageSignature(dhash="abcd", is_dark_modal=False),
    )
    upgraded = harvest_stage_detail_auto_deploy(obs_detail, gamedata=gd, ledger=mem.ledger)
    assert upgraded is not None and upgraded["ok"] is True
    assert "LS-2" in mem.read_ledger_snapshot().auto_deploy_codes()

    # 2. UIToolkit.ui_observe on HOME passively harvests telemetry into ledger!
    class _StubOCR:
        ready = True

        def detect_and_recognize(self, frame, max_boxes=8, min_score=0.45, roi=None):
            mapping = {
                (50, 265, 175, 370): [{"text": "LV 6", "confidence": 0.94}],
                (745, 130, 895, 228): [{"text": "188", "confidence": 0.95}],
                (735, 222, 900, 275): [{"text": "/166", "confidence": 0.95}],
                (700, 42, 875, 115): [{"text": "12345", "confidence": 0.93}],
                (905, 28, 1055, 92): [{"text": "3800", "confidence": 0.92}],
            }
            return mapping.get(roi, [])

    ctrl = MagicMock()
    ctrl.screencap_bgr.return_value = _bright_frame()
    perception = MagicMock()
    perception.ocr = _StubOCR()
    perception.observe.return_value = PerceptionObservation(
        timestamp=2.0,
        scene="HOME",
        scene_confidence=0.95,
        ocr_lines=["终端", "干员", "基建"],
        marks=[],
        signature=PageSignature(dhash="1111", is_dark_modal=False, is_loading=False),
    )
    tk = UIToolkit(ctrl=ctrl, perception=perception, guard=guard, memory=mem, gamedata=gd)
    obs_res = tk.ui_observe(mode="fast")
    assert obs_res.ok
    acc = mem.get_snapshot()
    assert acc.doctor_level == 6
    assert acc.sanity_cur == 188
    assert acc.sanity_max == 166
    assert acc.lmd == 12345
    assert acc.orundum == 3800


def test_rescue_victory_anti_fabrication_and_intra_cycle_live_ledger(tmp_path: Path) -> None:
    """Rescue mode never fabricates a stage clear without OCR stage code; strategic cycle injects live_ledger."""
    gd = GameDataIndex(DATA_DIR)

    # 1. Anti-fabrication: VICTORY_SUB3 without on-screen stage code must NOT credit fallback_stage "2-2"!
    is_vic, code, stars = _extract_rescue_victory_info(
        {"scene": "VICTORY_SUB3", "ocr_lines": []},
        gamedata=gd,
        fallback_stage="2-2",
    )
    assert is_vic is True
    assert code == ""  # Never fabricated from fallback_stage!
    assert stars == 2

    # Non-battle mission reward text "任务完成" must NOT trigger victory!
    is_vic_mission, code_m, _ = _extract_rescue_victory_info(
        {"scene": "MISSION_LIST", "ocr_lines": ["任务完成", "2-2"]},
        gamedata=gd,
        fallback_stage="2-2",
    )
    assert is_vic_mission is False
    assert code_m == ""

    # Legit victory with on-screen stage code "S2-1" + "行动结束" STILL works cleanly!
    is_vic_ok, code_ok, _ = _extract_rescue_victory_info(
        {"scene": "VICTORY_3STAR", "ocr_lines": ["S2-1", "行动结束"]},
        gamedata=gd,
        fallback_stage="2-2",
    )
    assert is_vic_ok is True
    assert code_ok == "S2-1"

    # 2. Strategic multi-step cycle injects fresh `live_ledger` into tool result after mutating tool!
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    guard = SafetyGuard(tmp_path / "guard.json")
    mem.ledger.commit_telemetry(lmd=4000, orundum=200, sanity_cur=150, sanity_max=166, source="hud_roi:home")
    mem.ledger.commit_depot_scan(
        [{"id": "4001", "name": "龙门币", "count": 4000}, {"id": "2001", "name": "基础作战记录", "count": 6}],
        source="maa_scan_depot",
    )

    maa = MagicMock()
    maa.maa_activity.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={})
    maa.get_stage_failure_status.return_value = {}
    maa.maa_daily.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"modules": ["award"]})

    state = RuntimeState()
    ex = FixedActionExecutor(
        maa_toolkit=maa,
        fast_skills=None,
        ui_toolkit=None,
        system1_reflex=None,
        memory=mem,
        guard=guard,
        gamedata=gd,
        state_getter=lambda: state,
        state_saver=lambda s: None,
        lock=threading.RLock(),
    )
    tools = ToolRegistry(
        ui_toolkit=MagicMock(),
        battle_engine=MagicMock(),
        maa_toolkit=maa,
        gamedata=gd,
        memory=mem,
        guard=guard,
        skills_dir=SKILLS_DIR,
        mission_enqueuer=ex,
    )

    def _mk_resp(name: str, args: dict):
        tc = SimpleNamespace(
            id=f"call_{name}",
            function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
        )
        msg = SimpleNamespace(content="执行一步", tool_calls=[tc])
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="tool_calls", message=msg)])

    seen_messages: list[list[dict]] = []

    class _FakeLLM:
        def __init__(self) -> None:
            self.calls = 0

        def secrets_for_redaction(self) -> tuple[str, ...]:
            return ()

        def complete(self, messages, **kwargs):
            seen_messages.append(messages)
            self.calls += 1
            if self.calls == 1:
                return _mk_resp("collect_rewards", {"include_infrast": False, "include_recruit": False, "include_mall": False})
            return _mk_resp("sleep_until_next", {"minutes": 0, "summary": "已领完奖励并看到最新账本状态。", "outcome": "progress"})

    agent = DafeiyuReActAgent(llm_client=_FakeLLM(), tools=tools, memory=mem, guard=guard, gamedata=gd)
    res = agent.run_cycle(mode="strategic", max_steps=4)
    assert res.outcome == "progress"
    assert len(seen_messages) == 2
    tool_msgs = [m for m in seen_messages[1] if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    payload = json.loads(tool_msgs[0]["content"])
    live_ledger = payload["data"]["live_ledger"]
    assert live_ledger["depot_status"] == "stale"
    assert "lmd" in live_ledger["stale_fields"]
    assert live_ledger["revision"] == mem.read_ledger_snapshot().revision

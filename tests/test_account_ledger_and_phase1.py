"""Phase 1 fault-acceptance tests for v3 single-transaction ledger & precision gates."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
from unittest.mock import MagicMock, create_autospec
from zoneinfo import ZoneInfo

import numpy as np

from ak_v3.brain import (
    CoalaMemory,
    ToolRegistry,
)
from ak_v3.brain.ledger import AccountLedgerService
from ak_v3.brain.orchestrator import LocalMissionOrchestrator
from ak_v3.brain.strategist import (
    ArknightsStrategist,
    estimate_levelup_cost,
    estimate_promotion_cost,
)
from ak_v3.contracts import (
    AccountSnapshot,
    BattleHUDState,
    BattleSubState,
    DepotSnapshot,
    DeviceControllerProtocol,
    ErrorCode,
    GuardStatus,
    MaaRunnerProtocol,
    ToolResult,
)
from ak_v3.device.controller import DeviceController, DeviceLock
from ak_v3.engines.battle_engine import TacticalBattleEngine
from ak_v3.engines.maa_toolkit import MaaToolkit, parse_stage_activity_v2
from ak_v3.gamedata import GameDataIndex
from ak_v3.guard import SafetyGuard
from ak_v3.perception.account_hud import (
    AccountHUDReader,
    parse_currency_amount,
    parse_doctor_level,
    parse_doctor_uid,
    parse_home_main_stage,
    parse_sanity_cur,
    parse_sanity_max_pill,
    parse_sanity_ratio,
)
from ak_v3.perception.hud import BattleHUDParser
from ak_v3.timeutil import now_local

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
SKILLS_DIR = REPO_ROOT / "skills"
TZ_BJT = ZoneInfo("Asia/Shanghai")


def test_precision_tables_and_exact_growth_math() -> None:
    gd = GameDataIndex(DATA_DIR)
    assert gd.expected_ap_max(1) == 82
    assert gd.expected_ap_max(3) == 86
    assert gd.expected_ap_max(3, ap_offset=75) == 161
    assert gd.is_valid_ap_pair(3, 86) is True
    assert gd.is_valid_ap_pair(3, 161) is True
    assert gd.is_valid_ap_pair(3, 190) is False
    assert gd.is_valid_ap_pair(3, 999) is False
    assert max(gd.valid_ap_max_values()) == 210
    assert 161 in gd.valid_ap_max_values()
    assert 999 not in gd.valid_ap_max_values()

    it_lmd = gd.lookup_item("4001")
    it_train = gd.lookup_item("voucher_elite_II_6")
    it_pick = gd.lookup_item("voucher_item_4pick1")
    assert it_lmd is not None and it_lmd["name"] == "龙门币" and it_lmd["currency_key"] == "lmd"
    assert it_train is not None and it_train["is_training_voucher"] is True and it_train["is_selector_ticket"] is False
    assert it_pick is not None and it_pick["is_selector_ticket"] is True

    exp_e2, lmd_e2 = estimate_levelup_cost(6, 2, 1, 20)
    assert exp_e2 > 0 and lmd_e2 > 0
    assert estimate_promotion_cost(6, 2) == 180000
    assert estimate_promotion_cost(5, 1) == 20000


def test_llm_blocked_from_writing_facts_and_deleting_history(tmp_path: Path) -> None:
    mem = CoalaMemory(tmp_path / "mem")
    mem.record_cleared_stage("0-11", stars=3)
    mem.record_cleared_stage("1-1", stars=3)
    guard = SafetyGuard(tmp_path / "guard.json")
    registry = ToolRegistry(
        ui_toolkit=MagicMock(),
        battle_engine=MagicMock(),
        maa_toolkit=MagicMock(),
        gamedata=GameDataIndex(DATA_DIR),
        memory=mem,
        guard=guard,
        skills_dir=SKILLS_DIR,
    )

    for bad_args in (
        {"doctor_level": 99, "sanity_cur": 500},
        {"cleared_stage": "1-2", "stars": 3},
        {"current_main_stage": "0-11"},
    ):
        res = registry.dispatch("update_account_state", bad_args)
        assert res.ok is False
        assert res.code == ErrorCode.BAD_ARGS

    # Legacy update_goals also blocked on facts, but goal text note still works.
    assert registry.dispatch("update_goals", {"lmd": 999999}).ok is False
    assert registry.dispatch("update_goals", {"text": "先把 1-6 补到三星"}).ok is True
    assert "0-11" in mem.get_cleared_stages()
    assert "1-1" in mem.get_cleared_stages()
    assert mem.get_snapshot().doctor_level == -1
    audits = mem.ledger.get_audit_entries(limit=10)
    assert any(a["decision"] == "rejected" and "llm_" in a["action"] for a in audits)


def test_legacy_quarantine_downward_correction_and_sanity_overflow(tmp_path: Path) -> None:
    mem_dir = tmp_path / "mem"
    mem_dir.mkdir(parents=True)
    # Genuinely invalid legacy account_state.json: Lv.3 with sanity_max=999!
    (mem_dir / "account_state.json").write_text(
        json.dumps(
            {
                "current_main_stage": "TR-10",
                "doctor_level": 3,
                "lmd": 16219,
                "orundum": 3160,
                "originite": 9,
                "sanity_cur": 245,
                "sanity_max": 999,
                "updated_at": now_local().isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    mem = CoalaMemory(mem_dir)
    lsnap = mem.read_ledger_snapshot()
    assert "sanity_max" in lsnap.quarantined_fields
    projected = lsnap.to_account_snapshot()
    assert projected.sanity_max == -1  # Quarantined dirty 999 MUST NOT reach consumers!
    assert projected.doctor_level == 3
    assert projected.sanity_cur == 245

    # Mismatched pair (Lv.3 -> 190) MUST reject sanity_max and leave it quarantined!
    ep_bad, seq_bad = mem.ledger.begin_device_op()
    bad_pair = mem.ledger.commit_telemetry(
        doctor_level=3,
        sanity_cur=245,
        sanity_max=190,
        source="hud_roi:home",
        frame_seq=11,
        account_epoch=ep_bad,
        device_op_seq=seq_bad,
    )
    assert "sanity_max" in bad_pair["rejected"]
    assert "sanity_max" not in bad_pair["accepted"]
    assert mem.read_ledger_snapshot().to_account_snapshot().sanity_max == -1

    # Pure invalid sanity_max=999 alone returns ok=False!
    ep_bad2, seq_bad2 = mem.ledger.begin_device_op()
    bad_only = mem.ledger.commit_telemetry(
        sanity_max=999,
        source="hud_roi:home",
        frame_seq=11,
        account_epoch=ep_bad2,
        device_op_seq=seq_bad2,
    )
    assert bad_only["ok"] is False
    assert "sanity_max" in bad_only["rejected"]

    # Downward correction back to valid CN 2026 Lv.3 AP max (161 = base 86 + 75) succeeds!
    ep, seq = mem.ledger.begin_device_op()
    corr = mem.ledger.commit_telemetry(
        doctor_level=3,
        sanity_cur=245,
        sanity_max=161,
        source="hud_roi:home",
        frame_seq=12,
        account_epoch=ep,
        device_op_seq=seq,
    )
    assert corr["ok"] is True
    lsnap2 = mem.read_ledger_snapshot()
    assert "sanity_max" not in lsnap2.quarantined_fields
    assert lsnap2.to_account_snapshot().sanity_max == 161
    assert lsnap2.to_account_snapshot().sanity_cur == 245

    # Natural recovery rule: overflow (245 >= 161) stays 245 even +1 hour later; sub-max (100 < 161) recovers +1/360s capped at 161.
    future = now_local() + timedelta(minutes=60)
    assert mem.read_ledger_snapshot(now_dt=future).to_account_snapshot().sanity_cur == 245

    ep2, seq2 = mem.ledger.begin_device_op()
    mem.ledger.commit_telemetry(
        doctor_level=3,
        sanity_cur=100,
        sanity_max=161,
        source="hud_roi:home",
        captured_at=now_local().isoformat(timespec="seconds"),
        account_epoch=ep2,
        device_op_seq=seq2,
    )
    half_hour = now_local() + timedelta(minutes=30)
    assert mem.read_ledger_snapshot(now_dt=half_hour).to_account_snapshot().sanity_cur == 105
    ten_hours = now_local() + timedelta(hours=10)
    assert mem.read_ledger_snapshot(now_dt=ten_hours).to_account_snapshot().sanity_cur == 161


def test_cross_account_epoch_stale_seq_idempotency_and_reopen(tmp_path: Path) -> None:
    mem_dir = tmp_path / "mem"
    gd = GameDataIndex(DATA_DIR)
    ledger = AccountLedgerService(mem_dir, gamedata=gd)

    ep1, seq1 = ledger.begin_device_op()
    assert ledger.commit_telemetry(
        doctor_level=5,
        sanity_max=90,
        sanity_cur=80,
        lmd=5000,
        source="hud_roi:home",
        account_epoch=ep1,
        device_op_seq=seq1,
        idempotency_key="tel-1",
    )["ok"] is True

    # Duplicate idempotency_key rejected
    dup = ledger.commit_telemetry(
        lmd=1,
        source="hud_roi:home",
        account_epoch=ep1,
        device_op_seq=seq1,
        idempotency_key="tel-1",
    )
    assert dup["ok"] is False

    # Stale device_op_seq rejected (never overwrites newer state)
    ep1_b, seq2 = ledger.begin_device_op()
    assert seq2 > seq1
    stale_seq_res = ledger.commit_telemetry(
        lmd=1,
        source="hud_roi:home",
        account_epoch=ep1_b,
        device_op_seq=seq1,
    )
    assert stale_seq_res["ok"] is False

    # Rebind to new account archives old state & rejects late callbacks from old epoch!
    rb = ledger.rebind_account(server="CN_Official", account_fingerprint="uid_new_999")
    assert rb["ok"] is True
    assert Path(rb["archive_dir"]).is_dir()

    late_cross = ledger.commit_telemetry(
        doctor_level=5,
        lmd=5000,
        source="late_callback",
        account_epoch=ep1,
    )
    assert late_cross["ok"] is False
    assert ledger.read_snapshot().to_account_snapshot().lmd == -1

    # WAL persistence across reopen
    ledger.commit_stage_result(stage_code="0-1", victory=True, stars=3, used_support=False, source="test")
    ledger.close()
    reopened = AccountLedgerService(mem_dir, gamedata=gd)
    assert "0-1" in reopened.read_snapshot().verified_3star_codes()
    assert len(reopened.get_audit_entries(limit=20)) >= 4
    reopened.close()


def test_account_hud_parsers_frame_seq_cache_reject_and_dark_modal(tmp_path: Path) -> None:
    assert parse_sanity_ratio("245/161") == (245, 161)
    assert parse_sanity_ratio(" 12／90 ") == (12, 90)
    assert parse_sanity_cur("245") == 245
    assert parse_sanity_cur("245/161") is None
    assert parse_sanity_max_pill("理智/161") == 161
    assert parse_currency_amount("2.0万") == 20000
    assert parse_currency_amount("16,219") == 16219
    assert parse_currency_amount("3160+") == 3160
    assert parse_doctor_level("LV.35") == 35
    assert parse_doctor_level("3 LV") == 3
    assert parse_doctor_level("LV.999") is None
    assert parse_doctor_uid("DESID:100200300") == "100200300"
    assert parse_home_main_stage("当前 1-5麻痹") == "1-5"
    assert parse_home_main_stage("当前 TR-8障碍设置") == "TR-8"
    assert parse_home_main_stage("当前 TR-10小队防御") == "TR-10"

    # Mock DeviceController with ADB screencap returning identical image -> verifies seq increments vs cache!
    bright_frame = np.full((720, 1280, 3), 180, dtype=np.uint8)
    raw_bytes = np.concatenate([bright_frame[:, :, ::-1], np.full((720, 1280, 1), 255, dtype=np.uint8)], axis=2)
    header = (1280).to_bytes(4, "little") + (720).to_bytes(4, "little") + (1).to_bytes(4, "little")
    adb_stdout = header + raw_bytes.tobytes()

    proc = MagicMock(returncode=0, stdout=adb_stdout, stderr=b"")
    ctrl = DeviceController(
        "fake:5555",
        lock_path=tmp_path / "dev.lock",
        runner=lambda cmd, **kw: proc,
    )
    f1, seq1, _ = ctrl.screencap_bgr_with_seq(max_age=0.0, bypass_throttle=True)
    f2, seq2, _ = ctrl.screencap_bgr_with_seq(max_age=0.0, bypass_throttle=True)
    assert f1 is not None and f2 is not None and seq2 == seq1 + 1

    # If a controller stub returns stale same frame_seq (e.g. cached frame), AccountHUDReader MUST reject!
    stale_ctrl = MagicMock()
    stale_ctrl.screencap_bgr_with_seq.side_effect = [
        (bright_frame, 5, 1.0),
        (bright_frame, 5, 1.0),
    ]
    ocr_mock = MagicMock(spec=["read_rois"])
    ocr_mock.read_rois.return_value = {"target": ("2.0万", 0.96)}
    reader = AccountHUDReader(ocr_mock, sleep_fn=lambda _: None)
    ledger = AccountLedgerService(tmp_path / "mem", gamedata=GameDataIndex(DATA_DIR))
    res_cached = reader.capture_consensus_telemetry(stale_ctrl, ledger, scene="DEPOT")
    assert res_cached["ok"] is False and "duplicate frame" in res_cached["error"]

    # Dark modal frame MUST be rejected!
    dark_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    reading_dark = reader.read_frame(dark_frame, scene="HOME", frame_seq=7)
    assert reading_dark.rejected_reason == "dark_modal_or_spotlight"

    # Seed poisoned TR-10 & 1-9 clears plus valid 1-8 and resource LS-2; HOME saying TR-10 MUST retract TR-10 & 1-9 ONLY!
    ledger.commit_stage_result(stage_code="1-8", victory=True, stars=3, used_support=False, source="test")
    ledger.commit_stage_result(stage_code="TR-10", victory=True, stars=3, used_support=False, source="legacy_bug")
    ledger.commit_stage_result(stage_code="1-9", victory=True, stars=3, used_support=False, source="legacy_bug")
    ledger.commit_stage_result(stage_code="LS-2", victory=True, stars=2, used_support=False, source="test")

    # Genuine two fresh frames with consistent OCR -> commits cleanly & reconciles main stage!
    ocr_seq = MagicMock()
    frame_ocr_outputs = [
        ("3 LV", 0.95),
        ("DESID:100200300", 0.95),
        ("245", 0.95),
        ("理智/161", 0.95),
        ("当前 TR-10小队防御", 0.96),
        ("2.0万", 0.95),
        ("3160+", 0.95),
    ]
    ocr_seq.recognize_crop.side_effect = frame_ocr_outputs * 2
    reader_real = AccountHUDReader(ocr_seq, sleep_fn=lambda _: None)
    ok_res = reader_real.capture_consensus_telemetry(ctrl, ledger, scene="HOME")
    assert ok_res["ok"] is True
    assert ok_res["account_fingerprint"] == "100200300"
    assert ok_res["reconciled_stage"] == "TR-10"
    assert set(ok_res["retracted_stages"]) == {"TR-10", "1-9"}
    lsnap = ledger.read_snapshot()
    snap = lsnap.to_account_snapshot()
    assert snap.doctor_level == 3 and snap.sanity_max == 161 and snap.sanity_cur == 245
    assert snap.lmd == 20000 and snap.orundum == 3160 and snap.current_main_stage == "TR-10"
    assert lsnap.account_fingerprint == "100200300"
    cleared_after = lsnap.cleared_stage_codes()
    assert "1-8" in cleared_after and "LS-2" in cleared_after
    assert "TR-10" not in cleared_after and "1-9" not in cleared_after
    assert any(a["action"] == "reconcile_main_stage" and a["decision"] == "committed" for a in ledger.get_audit_entries(limit=10))


def test_depot_and_box_integrity_gates_and_promotion_monotonic(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.external_maa_busy = False
    runner = create_autospec(MaaRunnerProtocol, instance=True)
    tk = MaaToolkit(ctrl, runner, mem, SafetyGuard(tmp_path / "g.json"), gd, DeviceLock(tmp_path / "d.lock"), maa_config_dir=tmp_path / "cfg")

    # 1. Partial DepotInfo (done=False) & missing-count row MUST fail cleanly (never ok=True!)
    partial_depot = {
        "what": "DepotInfo",
        "details": {"done": False, "items": [{"id": "4001", "have": 20000}]},
    }
    runner.run_cli.return_value = (0, f"DepotInfo {json.dumps(partial_depot)}", "")
    r_partial = tk.maa_scan_depot()
    assert r_partial.ok is False

    # Missing count row is skipped, never fabricated as 0; valid scan maps IDs -> CN & syncs currencies + excludes training voucher!
    full_depot = {
        "what": "DepotInfo",
        "details": {
            "done": True,
            "items": [
                {"id": "4001", "have": 20000},
                {"id": "4002", "have": 21},
                {"id": "4003", "have": 3260},
                {"id": "2001", "have": 17},
                {"id": "30021", "have": 6},
                {"id": "voucher_elite_II_6", "have": 1},  # 精二特训邀请函 -> NOT selector!
                {"id": "missing_count_row"},
            ],
        },
    }
    runner.run_cli.return_value = (0, f"DepotInfo {json.dumps(full_depot)}", "")
    r_full = tk.maa_scan_depot()
    assert r_full.ok is True
    assert r_full.data["summary"]["selector_tickets"] == []
    assert r_full.data["summary"]["total_exp"] == 3400
    snap_after = mem.get_snapshot()
    assert snap_after.lmd == 20000 and snap_after.originite == 21 and snap_after.orundum == 3260

    # 2. OperBox gate: legitimate E0 Lv50 -> E1 Lv1 passes; same-elite level drop fails; >15% shrinkage fails!
    initial_box = [
        {"id": "char_002_amiya", "name": "阿米娅", "rarity": 5, "elite": 0, "level": 50, "own": True},
        {"id": "char_123_fang", "name": "芬", "rarity": 3, "elite": 0, "level": 30, "own": True},
        {"id": "char_208_melan", "name": "玫兰莎", "rarity": 3, "elite": 0, "level": 20, "own": True},
        {"id": "char_192_falco", "name": "翎羽", "rarity": 3, "elite": 0, "level": 20, "own": True},
        {"id": "char_199_yak", "name": "角峰", "rarity": 4, "elite": 0, "level": 10, "own": True},
        {"id": "char_500_noirc", "name": "黑角", "rarity": 2, "elite": 0, "level": 10, "own": True},
    ]
    assert mem.ledger.commit_box_scan(initial_box)["ok"] is True

    # Legitimate E0 50 -> E1 1 promotion MUST PASS!
    promoted_box = [dict(row, elite=1, level=1) if row["name"] == "阿米娅" else row for row in initial_box]
    runner.run_cli.return_value = (0, f"OperBoxInfo {json.dumps({'details': {'done': True, 'own_opers': promoted_box}})}", "")
    assert tk.maa_scan_box().ok is True

    # Regression E1 1 -> E0 40 MUST FAIL!
    regressed_box = [dict(row, elite=0, level=40) if row["name"] == "阿米娅" else row for row in initial_box]
    runner.run_cli.return_value = (0, f"OperBoxInfo {json.dumps({'details': {'done': True, 'own_opers': regressed_box}})}", "")
    assert tk.maa_scan_box().ok is False

    # Vanished 5★ or >15% drop MUST FAIL!
    shrunk_box = [row for row in promoted_box if row["name"] != "阿米娅"]
    runner.run_cli.return_value = (0, f"OperBoxInfo {json.dumps({'details': {'done': True, 'own_opers': shrunk_box}})}", "")
    assert tk.maa_scan_box().ok is False


def test_no_default_3star_drill_isolation_and_support_auto_deploy(tmp_path: Path) -> None:
    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)

    # Support clear 3★ records 3★ but auto_deploy_unlocked remains False!
    mem.ledger.commit_stage_result(
        stage_code="2-1",
        victory=True,
        stars=3,
        used_support=True,
        is_drill=False,
        source="maa_copilot",
    )
    assert "2-1" in mem.get_3star_cleared_stages()
    assert "2-1" not in mem.read_ledger_snapshot().auto_deploy_codes()

    # Drill clear records NOTHING!
    mem.ledger.commit_stage_result(
        stage_code="2-2",
        victory=True,
        stars=3,
        used_support=False,
        is_drill=True,
        source="battle_engine",
    )
    assert "2-2" not in mem.get_cleared_stages()

    # BattleEngine missing HP history & no settlement stars records unknown stars (NOT 3★)!
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    perc = MagicMock()
    hud_parser = create_autospec(BattleHUDParser, instance=True)
    hud_parser.detect_settlement_stars.return_value = None
    be = TacticalBattleEngine(ctrl, perc, hud_parser, gd, mem, SafetyGuard(tmp_path / "g.json"), DeviceLock(tmp_path / "b.lock"))
    be._record_victory_once("1-5")
    assert "1-5" in mem.get_cleared_stages()
    assert "1-5" not in mem.get_3star_cleared_stages()


def test_orchestrator_repeat1_and_explicit_times_limit_plus_activity_parser(tmp_path: Path) -> None:
    import threading
    from ak_v3.contracts import RuntimeState

    gd = GameDataIndex(DATA_DIR)
    mem = CoalaMemory(tmp_path / "mem", gamedata=gd)
    mem.ledger.commit_stage_result(stage_code="LS-2", victory=True, stars=3, used_support=False, source="test")

    maa = MagicMock()
    maa.maa_daily.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={})
    state_box = [RuntimeState()]

    def _save_state(st: RuntimeState) -> None:
        state_box[0] = st

    orch = LocalMissionOrchestrator(
        maa_toolkit=maa,
        fast_skills=None,
        ui_toolkit=MagicMock(),
        system1_reflex=None,
        memory=mem,
        guard=SafetyGuard(tmp_path / "g.json"),
        gamedata=gd,
        state_getter=lambda: state_box[0],
        state_saver=_save_state,
        lock=threading.RLock(),
    )

    # repeat=1 MUST queue both daily_routine (without 'fight') AND dedicated farm_stage!
    orch.enqueue_daily_routine(modules=["award", "infrast"], fight_stage="LS-2", repeat=1)
    q = state_box[0].mission_queue
    assert [it.kind for it in q] == ["daily_routine", "farm_stage"]
    assert q[0].params["modules"] == ["award", "infrast"] and q[0].params["fight_stage"] == ""
    assert q[1].params["stage"] == "LS-2" and q[1].params["repeat"] == 1
    orch.run_next_mission()
    orch.run_next_mission()
    fight_call = next(c for c in maa.maa_daily.call_args_list if c.kwargs.get("modules") == ["fight"])
    assert fight_call.kwargs["fight_times"] == 1

    # Single-layer StageActivityV2.json resourceCollection: active Wednesday passes CE-5; expired/malformed fails closed!
    wed_1200_utc = datetime(2026, 12, 2, 12, 0, tzinfo=TZ_BJT).astimezone(datetime.now().astimezone().tzinfo)
    active_rc = {
        "Official": {
            "resourceCollection": {
                "Tip": "资源收集关卡全开",
                "UtcStartTime": "2026/12/01 04:00:00",
                "UtcExpireTime": "2026/12/10 03:59:59",
                "TimeZone": 8,
                "IsResourceCollection": True,
            }
        }
    }
    parsed_ok = parse_stage_activity_v2(active_rc, now_utc=wed_1200_utc)
    assert parsed_ok["all_resources_open"] is True and len(parsed_ok["active_resources"]) == 1

    malformed_rc = {
        "Official": {
            "resourceCollection": {
                "Tip": "畸形日期",
                "UtcStartTime": "2026/12/01 04:00:00",
                "UtcExpireTime": "bad-date",
                "TimeZone": 8,
                "IsResourceCollection": True,
            }
        }
    }
    parsed_bad = parse_stage_activity_v2(malformed_rc, now_utc=wed_1200_utc)
    assert parsed_bad["all_resources_open"] is False and parsed_bad["active_resources"] == []

    # Wire real StageActivityV2.json into MaaToolkit and test Wednesday CE-5 check
    cfg_dir = tmp_path / "maa_cfg"
    (cfg_dir.parent / "cache").mkdir(parents=True)
    (cfg_dir.parent / "cache" / "StageActivityV2.json").write_text(json.dumps(active_rc), encoding="utf-8")
    tk = MaaToolkit(
        create_autospec(DeviceControllerProtocol, instance=True),
        create_autospec(MaaRunnerProtocol, instance=True),
        mem,
        SafetyGuard(tmp_path / "g2.json"),
        gd,
        DeviceLock(tmp_path / "d2.lock"),
        maa_config_dir=cfg_dir,
    )
    assert tk._check_supply_open_today("CE-5", 0.0, now_dt=datetime(2026, 12, 2, 12, 0, tzinfo=TZ_BJT)) is None
    assert tk.maa_activity().data["all_resources_open"] is True

    # Quarantined telemetry causes Strategist to demand deterministic calibrate_telemetry instead of guessing!
    strat = ArknightsStrategist(gd, mem)
    plan = strat.recommend(
        snapshot=AccountSnapshot(current_main_stage="1-6", doctor_level=3, sanity_cur=245, sanity_max=-1, lmd=16219),
        box=[{"name": "阿米娅", "rarity": 5, "elite": 0, "level": 20, "own": True}],
        depot=DepotSnapshot(updated_at="2026-12-02T15:00:00+08:00"),
        cleared_stages={"TR-8"},
        quarantined_fields={"sanity_max"},
    )
    assert plan.milestone_id == "calibrate_telemetry"
    assert plan.recommended_actions[0] == {"tool": "enqueue_account_action", "args": {"action": "calibrate_telemetry"}}

    # Orchestrator calibrate_telemetry navigates home & commits two-frame consensus telemetry into ledger!
    bright_frame = np.full((720, 1280, 3), 180, dtype=np.uint8)
    raw_bytes = np.concatenate([bright_frame[:, :, ::-1], np.full((720, 1280, 1), 255, dtype=np.uint8)], axis=2)
    header = (1280).to_bytes(4, "little") + (720).to_bytes(4, "little") + (1).to_bytes(4, "little")
    proc = MagicMock(returncode=0, stdout=header + raw_bytes.tobytes(), stderr=b"")
    real_ctrl = DeviceController("fake:5555", lock_path=tmp_path / "dev_cal.lock", runner=lambda cmd, **kw: proc)
    cal_ocr = MagicMock()
    cal_ocr.recognize_crop.side_effect = [
        ("3 LV", 0.96),
        ("DESID:100200300", 0.96),
        ("245", 0.96),
        ("理智/161", 0.96),
        ("当前 TR-10小队防御", 0.96),
        ("17719", 0.96),
        ("3160+", 0.96),
    ] * 2
    cal_ui = MagicMock()
    cal_ui.ctrl = real_ctrl
    cal_ui.perception = MagicMock(ocr=cal_ocr)
    cal_maa = MagicMock()
    cal_maa.maa_navigate.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"target": "home"})
    cal_mem = CoalaMemory(tmp_path / "mem_cal", gamedata=gd)
    cal_state = [RuntimeState()]
    cal_orch = LocalMissionOrchestrator(
        maa_toolkit=cal_maa,
        fast_skills=None,
        ui_toolkit=cal_ui,
        system1_reflex=None,
        memory=cal_mem,
        guard=SafetyGuard(tmp_path / "g3.json"),
        gamedata=gd,
        state_getter=lambda: cal_state[0],
        state_saver=lambda st: cal_state.__setitem__(0, st),
        lock=threading.RLock(),
    )
    enq_cal = cal_orch.enqueue_account_action("calibrate_telemetry")
    assert enq_cal.ok is True
    rep = cal_orch.run_next_mission()
    assert rep is not None and rep.status == "completed"
    cal_maa.maa_navigate.assert_called_once_with(target="home")
    cal_snap = cal_mem.get_snapshot()
    assert cal_snap.doctor_level == 3 and cal_snap.sanity_cur == 245 and cal_snap.sanity_max == 161
    assert cal_snap.lmd == 17719 and cal_snap.orundum == 3160 and cal_snap.current_main_stage == "TR-10"

    # Orchestrator push_stage NAV_FAILED marks current_main_stage stale -> Strategist triggers calibrate_telemetry!
    cal_maa.prts_search.return_value = ToolResult(ok=False, code=ErrorCode.MAA_FAILED, error="no_copilot")
    cal_maa.get_stage_failure_status.return_value = {}
    cal_maa.maa_auto_battle.return_value = ToolResult(
        ok=False,
        code=ErrorCode.MAA_FAILED,
        error="已在第 1 章地图搜寻关卡 1-9 但未找到节点",
        data={"failure_category": "nav_failed"},
    )
    cal_orch.enqueue_push_stages(["1-9"])
    nav_rep = cal_orch.run_next_mission()
    assert nav_rep is not None and nav_rep.failure_category == "nav_failed"
    stale_snap = cal_mem.read_ledger_snapshot()
    assert "current_main_stage" in stale_snap.stale_fields
    recal_plan = strat.recommend(
        snapshot=stale_snap.to_account_snapshot(),
        box=[{"name": "阿米娅", "rarity": 5, "elite": 0, "level": 20, "own": True}],
        depot=DepotSnapshot(updated_at="2026-12-02T15:00:00+08:00"),
        cleared_stages=stale_snap.cleared_stage_codes(),
        stale_fields=stale_snap.stale_fields,
    )
    assert recal_plan.milestone_id == "calibrate_telemetry"
    assert recal_plan.recommended_actions[0] == {"tool": "enqueue_account_action", "args": {"action": "calibrate_telemetry"}}

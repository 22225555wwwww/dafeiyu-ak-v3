"""Unit tests for M0 passive dataset recorder and stage-failure leveling circuit-breaker."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, create_autospec

from fastapi.testclient import TestClient
import numpy as np

from ak_v3.brain.memory import CoalaMemory
from ak_v3.brain.react_agent import DafeiyuReActAgent
from ak_v3.contracts import (
    BattleHUDState,
    BattleSubState,
    DeviceControllerProtocol,
    ErrorCode,
    GuardStatus,
    MaaRunnerProtocol,
    PageSignature,
    PerceptionEngineProtocol,
    PerceptionObservation,
    SafetyCheckResult,
    SafetyGuardProtocol,
    UIMark,
)
from ak_v3.dataset import (
    DETECTION_CLASSES,
    ONTOLOGY_VERSION,
    SCENE_CLASSES,
    PassiveDatasetRecorder,
    ontology_metadata,
)
from ak_v3.engines.maa_toolkit import MaaToolkit
from ak_v3.engines.ui_toolkit import UIToolkit
from ak_v3.gamedata import GameDataIndex
from ak_v3.guard import DeviceLock
from ak_v3.perception.hud import BattleHUDParser
from ak_v3.web.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def _frame(bgr: tuple[int, int, int], *, stripe: int | None = None) -> np.ndarray:
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[:, :] = bgr
    if stripe is not None:
        img[100:260, 200:520] = (stripe, (stripe + 80) % 255, (stripe + 160) % 255)
    return img


def _safe_guard_mock() -> MagicMock:
    guard = create_autospec(SafetyGuardProtocol, instance=True)
    guard.is_halted.return_value = False
    guard.status.return_value = GuardStatus(halted=False)
    guard.check_screen_safety.return_value = SafetyCheckResult(safe=True, category="ok")
    guard.check_action_safety.return_value = SafetyCheckResult(safe=True, category="ok")
    return guard


def test_ontology_and_passive_dataset_recorder_batching_dedup_and_quota(tmp_path: Path) -> None:
    meta = ontology_metadata()
    assert meta["ontology_version"] == ONTOLOGY_VERSION == "v1.2"
    assert meta["screen_size"] == [1280, 720]
    assert len(SCENE_CLASSES) == 24
    assert len(DETECTION_CLASSES) == 50
    assert "btn_shop" in DETECTION_CLASSES
    assert "tutorial_dialogue" not in DETECTION_CLASSES
    assert "dialogue_box" not in DETECTION_CLASSES
    assert set(meta["detection_class_zh"].keys()) == set(DETECTION_CLASSES)
    assert set(meta["scene_class_zh"].keys()) == set(SCENE_CLASSES)

    ds_dir = tmp_path / "dataset"
    rec = PassiveDatasetRecorder(
        ds_dir,
        enabled=True,
        flush_batch_size=50,
        flush_interval_s=60.0,
        dedup_threshold=3.5,
        max_total_mb=1,
    )
    try:
        # 1. Nearly black frame is skipped unless allow_dark=True.
        assert rec.record_observation(_frame((2, 2, 2))) is None
        # 2. First normal frame accepted; identical duplicate frame skipped.
        f1 = _frame((60, 90, 120), stripe=40)
        obs_id1 = rec.record_observation(f1, source="ui_observe", ocr_lines=["1-3", "开始行动"])
        assert obs_id1 is not None
        assert rec.record_observation(f1.copy(), source="ui_observe") is None
        # 3. Distinct frame accepted.
        f2 = _frame((180, 70, 50), stripe=210)
        obs_id2 = rec.record_observation(f2, source="ui_observe")
        assert obs_id2 is not None
        # 4. Transition always records both before and after frames.
        tr_id = rec.record_transition(
            f1,
            f2,
            tool="ui_act",
            actions=[{"type": "tap", "xy": [640, 360]}],
            ok=True,
            changed=True,
            global_delta=18.5,
            ocr_before=["主页"],
            ocr_after=["终端"],
        )
        assert tr_id is not None

        flushed = rec.flush()
        assert flushed == 3

        assert (ds_dir / "dataset_meta.json").is_file()
        manifests = list((ds_dir / "raw").glob("*/manifest.jsonl"))
        assert len(manifests) == 1
        lines = [json.loads(line) for line in manifests[0].read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == 3
        assert lines[0]["record_type"] == "observation"
        assert (ds_dir / lines[0]["image_path"]).is_file()
        assert lines[2]["record_type"] == "transition"
        assert (ds_dir / lines[2]["before_image_path"]).is_file()
        assert (ds_dir / lines[2]["after_image_path"]).is_file()

        st = rec.stats()
        assert st["frames_saved"] == 4  # 2 obs + 2 transition frames
        assert st["transitions_saved"] == 1
        assert st["dedup_skipped"] == 2
        assert st["queued"] == 0
        assert st["quota_reached"] is False
    finally:
        rec.close()


def test_passive_recorder_quota_cap_prevents_overflow(tmp_path: Path) -> None:
    ds_dir = tmp_path / "quota_ds"
    # High-entropy noisy frames (>400KB each) so 3 frames exceed 1 MB limit cleanly.
    rng = np.random.default_rng(42)
    noisy1 = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
    noisy2 = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
    noisy3 = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)

    rec = PassiveDatasetRecorder(
        ds_dir,
        enabled=True,
        flush_batch_size=20,
        flush_interval_s=60.0,
        dedup_threshold=0.0,
        max_total_mb=1,
    )
    try:
        assert rec.record_observation(noisy1) is not None
        assert rec.record_observation(noisy2) is not None
        assert rec.record_observation(noisy3) is not None
        rec.flush()
        assert rec.stats()["quota_reached"] is True
        # Further captures silently drop without throwing.
        assert rec.record_observation(_frame((200, 100, 50))) is None
    finally:
        rec.close()


def test_ui_toolkit_and_web_dataset_endpoints(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ui_ds"
    rec = PassiveDatasetRecorder(ds_dir, enabled=True, flush_batch_size=20, flush_interval_s=60.0)

    ctrl = MagicMock(spec=DeviceControllerProtocol)
    ctrl.tap.return_value = True
    f_before = _frame((40, 60, 80), stripe=10)
    f_after = _frame((190, 200, 210), stripe=190)
    # Call sequence: ui_observe -> ui_act initial before_frame -> verified_tap before -> verified_tap after
    ctrl.screencap_bgr.side_effect = [f_before, f_before, f_before, f_after, f_after]

    obs1 = PerceptionObservation(
        timestamp=1.0,
        mode="full",
        marks=[UIMark(id=1, kind="text", text="终端", box=(100, 100, 200, 140), cx=150, cy=120)],
        ocr_lines=["终端"],
        signature=PageSignature(dhash="0" * 16, stable_tokens=["终端"]),
    )
    obs2 = PerceptionObservation(
        timestamp=2.0,
        mode="full",
        marks=[],
        ocr_lines=["主线 1-3"],
        signature=PageSignature(dhash="f" * 16, stable_tokens=["主线 1-3"]),
    )
    perc = create_autospec(PerceptionEngineProtocol, instance=True)
    perc.observe.side_effect = [obs1, obs2]

    toolkit = UIToolkit(ctrl, perc, _safe_guard_mock(), DeviceLock(tmp_path / "ui.lock"), dataset_recorder=rec)
    res_obs = toolkit.ui_observe()
    res_act = toolkit.ui_act([{"type": "tap", "x": 150, "y": 120}])
    assert res_obs.ok is True
    assert res_act.ok is True

    app = create_app(auto_start_lifespan=False)
    app.state.dataset_recorder = rec
    client = TestClient(app)
    stats_resp = client.get("/api/v3/dataset/stats")
    assert stats_resp.status_code == 200
    assert stats_resp.json()["enabled"] is True

    flush_resp = client.post("/api/v3/dataset/flush")
    assert flush_resp.status_code == 200
    body = flush_resp.json()
    assert body["flushed"] == 2
    assert body["transitions_saved"] == 1
    assert body["frames_saved"] == 3  # 1 ui_observe + 2 ui_act transition
    rec.close()


def test_stage_failure_circuit_breaker_trips_blocks_retries_and_resets_on_levelup(tmp_path: Path, monkeypatch) -> None:
    mem = CoalaMemory(tmp_path / "mem")
    mem.record_cleared_stage("1-2", stars=3)
    mem.update_snapshot(current_main_stage="1-3")
    mem.save_box([
        {"name": "阿米娅", "own": True, "rarity": 5, "elite": 0, "level": 10},
        {"name": "芬", "own": True, "rarity": 3, "elite": 0, "level": 8},
    ])

    prts_cache = tmp_path / "prts"
    prts_cache.mkdir(parents=True, exist_ok=True)
    for pid in ("1001", "1002", "1003"):
        (prts_cache / f"{pid}.json").write_text(
            json.dumps(
                {
                    "stage_name": "main_01-03",
                    "doc": {"title": f"低配1-3 #{pid}"},
                    "opers": [{"name": "芬", "skill": 1}, {"name": "阿米娅", "skill": 1}],
                    "actions": [{"type": "Deploy", "name": "芬", "location": [4, 2]}],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    ctrl = MagicMock(spec=DeviceControllerProtocol)
    ctrl.external_maa_busy = False
    ctrl.screencap_bgr.return_value = _frame((70, 80, 90), stripe=110)

    hud_parser = create_autospec(BattleHUDParser, instance=True)
    hud_parser.parse_hud.return_value = BattleHUDState(sub_state=BattleSubState.DEFEAT)

    runner = create_autospec(MaaRunnerProtocol, instance=True)
    runner.run_cli.return_value = (0, "AllTasksCompleted", "")

    toolkit = MaaToolkit(
        ctrl,
        runner,
        mem,
        _safe_guard_mock(),
        GameDataIndex(DATA_DIR),
        DeviceLock(tmp_path / "maa.lock"),
        maa_config_dir=tmp_path / "maa_cfg",
        prts_cache_dir=prts_cache,
        hud_parser=hud_parser,
    )

    # 1st defeat on 1-3 -> fail_count=1, breaker not yet tripped.
    r1 = toolkit.maa_copilot("prts://1001", auto_navigate=False)
    assert r1.ok is False
    assert r1.data["stage_fail_count"] == 1
    assert r1.data["stage_breaker_tripped"] is False

    # 2nd defeat even with a DIFFERENT PRTS copilot -> fail_count=2, soft advisory tripped=True!
    r2 = toolkit.maa_copilot("prts://1002", auto_navigate=False)
    assert r2.ok is False
    assert r2.data["stage_fail_count"] == 2
    assert r2.data["stage_breaker_tripped"] is True
    assert "提升主力练度" in r2.hint or "助战" in r2.hint

    # 3rd attempt on 1-3 -> soft advisory ONLY, NEVER hard-refuses execution (runner.run_cli IS called)!
    calls_before = runner.run_cli.call_count
    r3 = toolkit.maa_copilot("prts://1003", auto_navigate=False)
    assert r3.ok is False
    assert r3.code == ErrorCode.VERIFICATION_FAILED
    assert r3.data["stage_breaker_tripped"] is True
    assert r3.data["stage_fail_count"] == 3
    assert runner.run_cli.call_count == calls_before + 1

    # prts_search surfaces advisory state; system prompt surfaces soft leveling/support guidance.
    monkeypatch.setattr(toolkit, "_query_prts", lambda *args, **kwargs: [])
    search_res = toolkit.prts_search("1-3")
    assert search_res.ok is True
    assert search_res.data["stage_breaker_tripped"] is True
    assert search_res.data["stage_fail_count"] == 3
    assert "仅建议、不拦截指令" in search_res.data["training_required_hint"]

    fake_tools = MagicMock()
    fake_tools.maa_toolkit = toolkit
    fake_tools.list_skills.return_value = []
    agent = DafeiyuReActAgent(MagicMock(), fake_tools, mem, _safe_guard_mock(), GameDataIndex(DATA_DIR))
    sys_prompt = agent._build_system_prompt()
    assert "近期卡关提示" in sys_prompt
    assert "1-3" in sys_prompt

    # Leveling up Box resets circuit-breaker automatically!
    mem.save_box([
        {"name": "阿米娅", "own": True, "rarity": 5, "elite": 0, "level": 30},
        {"name": "芬", "own": True, "rarity": 3, "elite": 0, "level": 25},
    ])
    assert toolkit.get_stage_failure_status("1-3")["tripped"] is False
    hud_parser.parse_hud.return_value = BattleHUDState(sub_state=BattleSubState.VICTORY)
    hud_parser.detect_settlement_stars.return_value = 3
    win = toolkit.maa_copilot("prts://1003", auto_navigate=False)
    assert win.ok is True
    assert "1-3" in mem.get_3star_cleared_stages()
    assert toolkit.get_stage_failure_status() == {}

    # Resource stages (LS-1) never trip the campaign breaker.
    ls1 = tmp_path / "ls1.json"
    ls1.write_text(json.dumps({"stage_name": "wk_kc_1", "actions": [{"type": "Deploy", "name": "芬", "location": [1, 1]}]}), encoding="utf-8")
    hud_parser.parse_hud.return_value = BattleHUDState(sub_state=BattleSubState.DEFEAT)
    for _ in range(3):
        ls_res = toolkit.maa_copilot(str(ls1), auto_navigate=False, force_replay=True)
        assert ls_res.ok is False
        assert ls_res.data["stage_breaker_tripped"] is False

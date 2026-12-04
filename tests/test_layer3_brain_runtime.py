"""Comprehensive Layer 3 tests (CoalaMemory, OpenCodeLLMClient, ToolRegistry, ReActAgent, Runtime).

Uses ``unittest.mock.create_autospec`` against authoritative Protocols from
``ak_v3.contracts`` and ``ak_v3.brain.tools`` so any cross-layer contract drift
fails immediately.
"""

from __future__ import annotations

import asyncio
from base64 import b64encode
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, create_autospec
import uuid

import pytest

from ak_v3.brain import (
    AutonomousRuntime,
    CoalaMemory,
    DafeiyuReActAgent,
    OpenCodeLLMClient,
    ToolRegistry,
    redact_credentials,
)
from ak_v3.brain.tools import BattleEngineProtocol, MaaToolkitProtocol, UIToolkitProtocol
from ak_v3.contracts import (
    AccountSnapshot,
    AutonomyPhase,
    BridgeBriefResponse,
    DeviceControllerProtocol,
    ErrorCode,
    GuardStatus,
    MaaRunnerProtocol,
    MemoryStoreProtocol,
    PageSignature,
    PerceptionEngineProtocol,
    RuntimeConfig,
    RuntimeEvent,
    RuntimeState,
    RuntimeStatusResponse,
    SafetyGuardProtocol,
    ToolResult,
)
from ak_v3.gamedata import GameDataIndex

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = REPO_ROOT / "skills"
DATA_DIR = REPO_ROOT / "data"


def _make_llm_response(
    content: str = "",
    tool_calls: list[tuple[str, dict[str, Any]]] | None = None,
    *,
    finish_reason: str = "stop",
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
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)])


def _make_guard_mock(*, halted: bool = False, halt_reason: str = "", enabled: bool = False) -> MagicMock:
    guard = create_autospec(SafetyGuardProtocol, instance=True)
    status = GuardStatus(enabled=enabled, halted=halted, halt_reason=halt_reason)
    guard.is_halted.return_value = halted
    guard.status.return_value = status
    guard.reset.return_value = GuardStatus(enabled=enabled, halted=False)
    guard.set_enabled.side_effect = lambda val: GuardStatus(
        enabled=bool(val), halted=(halted and bool(val)), halt_reason=(halt_reason if val else "")
    )
    guard.set_allow_orundum_gacha.side_effect = lambda allowed: GuardStatus(
        enabled=enabled, halted=halted, halt_reason=halt_reason, allow_orundum_gacha=bool(allowed)
    )
    return guard


def _make_tool_mocks() -> tuple[MagicMock, MagicMock, MagicMock]:
    ui = create_autospec(UIToolkitProtocol, instance=True)
    battle = create_autospec(BattleEngineProtocol, instance=True)
    maa = create_autospec(MaaToolkitProtocol, instance=True)
    return ui, battle, maa


# ============================================================================
# 1. CoalaMemory Tests
# ============================================================================


class TestCoalaMemory:
    def test_protocol_conformance_and_atomic_persistence(self, tmp_path: Path) -> None:
        mem = CoalaMemory(tmp_path / "mem")
        assert isinstance(mem, MemoryStoreProtocol)

        # Default config invariants: 0-minute default sleep & 48-step cycle budget.
        cfg = mem.load_runtime_config()
        assert cfg.default_sleep_minutes == 0
        assert cfg.max_steps_per_cycle == 48
        assert RuntimeConfig().max_steps_per_cycle == 48
        assert cfg.preferred_provider_id == "opencode-go/deepseek-v4.1-flash"

        # Account snapshot updates & reload.
        snap = mem.update_snapshot(current_main_stage="0-7", doctor_level=12, sanity_cur=85, sanity_max=100, lmd=54321)
        assert snap.current_main_stage == "0-7"
        assert snap.doctor_level == 12
        assert mem.get_snapshot().lmd == 54321

        # Cleared stages normalization & 2★ vs 3★ semantics.
        mem.record_cleared_stage("tr-6", stars=2)
        assert "TR-6" in mem.get_cleared_stages()
        assert mem.is_stage_3star_cleared("TR-6") is False

        mem.record_cleared_stage("TR-6", stars=3)
        assert mem.is_stage_3star_cleared("tr-6") is True

        # Lower star record never downgrades a 3★ clear.
        mem.record_cleared_stage("TR-6", stars=1)
        assert mem.is_stage_3star_cleared("TR-6") is True

        # Operator box, lessons, diary, copilots.
        mem.save_box([{"name": "阿米娅", "rarity": 5, "elite": 1, "level": 40}])
        assert len(mem.get_box()) == 1
        assert mem.get_box()[0]["name"] == "阿米娅"

        lesson = mem.save_lesson("先下先锋回费再下重装", stage="0-7", topic="开局节奏")
        assert lesson.stage == "0-7"
        assert mem.get_lessons(limit=5)[-1].lesson == "先下先锋回费再下重装"

        diary = mem.append_diary("刚推完 0-7 啦", objective="推主线", event_id="ev-1", phase="idle")
        assert diary.summary == "刚推完 0-7 啦"
        assert mem.get_recent_diary(limit=5)[-1].event_id == "ev-1"

        saved_path = mem.save_copilot("0-7", "autosave", {"stage_name": "0-7", "actions": [{"type": "Deploy"}]})
        assert Path(saved_path).is_file()
        assert mem.count_copilots() == 1
        assert mem.list_copilots("0-7") == [saved_path]

        with pytest.raises(ValueError):
            mem.save_copilot("../escape", "evil", {"actions": []})

    def test_runtime_state_crash_recovery_from_bak_and_orphan_sweep(self, tmp_path: Path) -> None:
        mem_dir = tmp_path / "mem"
        mem = CoalaMemory(mem_dir)
        state_v1 = RuntimeState(active_objective="推进主线 0-7", phase=AutonomyPhase.RUNNING, last_step="step1")
        state_v2 = RuntimeState(active_objective="推进主线 0-8", phase=AutonomyPhase.SLEEPING, last_step="step2")
        mem.save_runtime_state(state_v1)
        mem.save_runtime_state(state_v2)  # Creates .bak containing state_v1

        # Simulate sudden power loss truncating primary runtime_state.json + leaving orphan .tmp.
        (mem_dir / "runtime_state.json").write_text("{corrupt truncated json", encoding="utf-8")
        orphan = mem_dir / ".runtime_state.json.orphan.tmp"
        orphan.write_text("partial", encoding="utf-8")

        restarted = CoalaMemory(mem_dir)
        assert not orphan.exists()
        recovered = restarted.load_runtime_state()
        assert recovered.active_objective == "推进主线 0-7"
        assert recovered.phase == AutonomyPhase.RUNNING

    def test_v2_migration_skips_empty_copilots_and_old_runtime_config(self, tmp_path: Path) -> None:
        v2_dir = tmp_path / "v2_memory"
        (v2_dir / "copilots" / "0-7").mkdir(parents=True)
        (v2_dir / "copilots" / "0-6").mkdir(parents=True)

        # v2 account_state.json with nested last_snapshot and recent_cleared_stages.
        (v2_dir / "account_state.json").write_text(
            json.dumps(
                {
                    "last_snapshot": {"current_main_stage": "0-7", "doctor_level": 9, "sanity_cur": 60, "sanity_max": 90},
                    "recent_cleared_stages": ["0-5", "0-6"],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (v2_dir / "operator_box.json").write_text(
            json.dumps([{"name": "芬", "rarity": 3, "elite": 0, "level": 30}], ensure_ascii=False),
            encoding="utf-8",
        )
        (v2_dir / "lessons.jsonl").write_text(
            json.dumps({"stage": "0-6", "topic": "高台", "lesson": "狙击朝左覆盖红门"}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        # Old v2_runtime_config.json with toxic 60-min default sleep — MUST NOT be copied!
        (v2_dir / "v2_runtime_config.json").write_text(
            json.dumps({"enabled": True, "default_sleep_minutes": 60}), encoding="utf-8"
        )
        # Broken 0-deploy 0-7/autosave.json — MUST BE SKIPPED!
        (v2_dir / "copilots" / "0-7" / "autosave.json").write_text(
            json.dumps({"stage_name": "0-7", "actions": []}), encoding="utf-8"
        )
        # Non-deploy-only copilot — MUST ALSO BE SKIPPED!
        (v2_dir / "copilots" / "0-7" / "speed_only.json").write_text(
            json.dumps({"stage_name": "0-7", "actions": [{"type": "SpeedUp"}]}), encoding="utf-8"
        )
        # Valid non-empty deploy copilot for 0-6 — safely migrated!
        (v2_dir / "copilots" / "0-6" / "good.json").write_text(
            json.dumps({"stage_name": "0-6", "actions": [{"type": "Deploy", "name": "芬", "location": [4, 2]}]}),
            encoding="utf-8",
        )

        v3_dir = tmp_path / "v3_memory"
        mem = CoalaMemory(v3_dir, migrate_from=v2_dir)

        assert mem.get_snapshot().current_main_stage == "0-7"
        assert mem.get_snapshot().doctor_level == 9
        assert mem.is_stage_3star_cleared("0-6") is True
        assert len(mem.get_box()) == 1
        assert len(mem.get_lessons()) == 1
        # Broken 0-7 copilots skipped, valid 0-6 migrated.
        assert mem.list_copilots("0-7") == []
        assert len(mem.list_copilots("0-6")) == 1
        # Old v2_runtime_config.json NOT copied; default sleep remains 0.
        assert not (v3_dir / "v2_runtime_config.json").exists()
        assert mem.load_runtime_config().default_sleep_minutes == 0


# ============================================================================
# 2. OpenCodeLLMClient & Credential Redaction Tests
# ============================================================================


class TestOpenCodeLLMClient:
    def _write_mock_astrbot_config(self, path: Path, providers: list[dict[str, Any]], sources: list[dict[str, Any]]) -> None:
        payload = {"provider_sources": sources, "provider": providers}
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def test_discovers_opencode_flash_skips_asr_and_injects_session_header(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg_path = tmp_path / "cmd_config.json"
        self._write_mock_astrbot_config(
            cfg_path,
            sources=[
                {"id": "src-opencode", "api_base": "https://opencode.ai/zen/go/v1", "key": ["sk-opencode-secret-9999"]},
                {"id": "src-deepseek", "api_base": "https://api.deepseek.com/v1", "key": "sk-paid-deepseek-1111"},
                {"id": "src-asr", "api_base": "https://asr.example.com/v1", "key": "sk-asr-2222"},
            ],
            providers=[
                {"id": "mimo-v2.5-asr", "model": "mimo-v2.5-asr", "provider_type": "chat_completion", "provider_source_id": "src-asr", "enable": True},
                {"id": "disabled-opencode", "model": "deepseek-v4.1-flash", "provider_source_id": "src-opencode", "enable": False},
                {"id": "embed-model", "model": "text-embedding-3", "provider_type": "embedding", "provider_source_id": "src-opencode", "enable": True},
                {"id": "tts-model", "model": "tts-1", "provider_type": "", "provider_source_id": "src-opencode", "enable": True},
                {"id": "paid-deepseek", "model": "deepseek-chat", "provider_type": "chat_completion", "provider_source_id": "src-deepseek", "enable": True},
                {
                    "id": "opencode-go/deepseek-v4.1-flash",
                    "model": "deepseek-v4.1-flash",
                    "provider_type": "chat_completion",
                    "provider_source_id": "src-opencode",
                    "enable": True,
                    "custom_extra_body": {"thinking_budget": 1024},
                },
            ],
        )

        # Even if OPENAI_API_KEY is present, ASTRBOT_CONFIG_PATH MUST win!
        monkeypatch.setenv("ASTRBOT_CONFIG_PATH", str(cfg_path))
        monkeypatch.setenv("OPENAI_API_KEY", "sk-env-fallback-should-not-win")
        monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

        captured_init: dict[str, Any] = {}
        mock_sdk = MagicMock()
        mock_sdk.chat.completions.create.return_value = _make_llm_response("hello")

        def factory(**kwargs: Any) -> Any:
            captured_init.update(kwargs)
            return mock_sdk

        client = OpenCodeLLMClient(client_factory=factory)
        client.complete([{"role": "user", "content": "hi"}], deep_think=False)

        assert client.provider_id == "opencode-go/deepseek-v4.1-flash"
        assert client.model == "deepseek-v4.1-flash"
        assert captured_init["base_url"] == "https://opencode.ai/zen/go/v1"
        assert captured_init["api_key"] == "sk-opencode-secret-9999"
        session_header = captured_init["default_headers"]["x-opencode-session"]
        assert uuid.UUID(session_header).version == 4

        # First call (deep_think=False): preserves custom_extra_body without reasoning_effort.
        first_call = mock_sdk.chat.completions.create.call_args_list[0].kwargs
        assert first_call["model"] == "deepseek-v4.1-flash"
        assert first_call["extra_body"] == {"thinking_budget": 1024}

        # Second call (deep_think=True): SAME model & client, merges reasoning_effort="high"!
        client.complete([{"role": "user", "content": "stuck"}], deep_think=True)
        second_call = mock_sdk.chat.completions.create.call_args_list[1].kwargs
        assert second_call["model"] == "deepseek-v4.1-flash"
        assert "pro" not in second_call["model"].lower()
        assert second_call["extra_body"] == {"thinking_budget": 1024, "reasoning_effort": "high"}
        assert mock_sdk.chat.completions.create.call_count == 2

    def test_prefers_opencode_over_paid_deepseek_when_preferred_id_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg_path = tmp_path / "cmd_config.json"
        self._write_mock_astrbot_config(
            cfg_path,
            sources=[
                {"id": "src-deepseek", "api_base": "https://api.deepseek.com/v1", "key": "sk-paid-ds"},
                {"id": "src-opencode", "api_base": "https://zen.opencode.ai/v1", "key": "sk-oc-free"},
            ],
            providers=[
                {"id": "ds-official", "model": "deepseek-v4.1-flash", "provider_source_id": "src-deepseek", "enable": True},
                {"id": "opencode-alt", "model": "deepseek-v4.1-flash", "provider_source_id": "src-opencode", "enable": True},
                {"id": "whisper-stt", "model": "whisper-1", "provider_source_id": "src-opencode", "enable": True},
            ],
        )
        monkeypatch.setenv("ASTRBOT_CONFIG_PATH", str(cfg_path))
        monkeypatch.delenv("ASTRBOT_PROVIDER_ID", raising=False)

        mock_sdk = MagicMock()
        mock_sdk.chat.completions.create.return_value = _make_llm_response("ok")
        client = OpenCodeLLMClient(client_factory=lambda **kw: mock_sdk)
        client.complete([{"role": "user", "content": "ping"}])

        assert client.provider_id == "opencode-alt"
        assert client.base_url == "https://zen.opencode.ai/v1"
        assert "x-opencode-session" in client.default_headers

    def test_credential_redaction_and_error_sanitization(self) -> None:
        raw = (
            "HTTP 401 Authorization: Bearer eyJhbGciOi12345; "
            "api_key=my_custom_key_abc; sk-live-9876543210; raw_secret=super-secret-xyz"
        )
        redacted = redact_credentials(raw, secrets=("super-secret-xyz",))
        assert "eyJhbGciOi12345" not in redacted
        assert "my_custom_key_abc" not in redacted
        assert "sk-live-9876543210" not in redacted
        assert "super-secret-xyz" not in redacted
        assert "[REDACTED]" in redacted

        # Client error wraps & redacts credentials.
        failing_sdk = MagicMock()
        failing_sdk.chat.completions.create.side_effect = RuntimeError("401 Invalid token Bearer tok-secret-777 sk-abc12345")
        client = OpenCodeLLMClient(
            api_key="my-explicit-api-key-999",
            base_url="https://opencode.ai/zen/go/v1",
            model="deepseek-v4.1-flash",
            client_factory=lambda **kw: failing_sdk,
        )
        with pytest.raises(RuntimeError) as exc_info:
            client.complete([{"role": "user", "content": "hi"}])
        msg = str(exc_info.value)
        assert "tok-secret-777" not in msg
        assert "sk-abc12345" not in msg
        assert "my-explicit-api-key-999" not in msg


# ============================================================================
# 3. ToolRegistry & v3 Skills Hygiene Tests
# ============================================================================


class TestToolRegistryAndSkills:
    def test_dispatches_all_tools_aliases_clamps_sleep_and_blocks_traversal(self, tmp_path: Path) -> None:
        ui, battle, maa = _make_tool_mocks()
        guard = _make_guard_mock(halted=False)
        mem = CoalaMemory(tmp_path / "mem")
        gamedata = GameDataIndex(DATA_DIR)

        ui.ui_observe.return_value = ToolResult(ok=True, data={"marks": []})
        ui.ui_act.return_value = ToolResult(ok=True, data={"changed": True})
        battle.battle_observe.return_value = ToolResult(ok=True, data={"hud": {"dp": 15}})
        battle.battle_deploy.return_value = ToolResult(ok=True, data={"verified": True})
        battle.battle_skill.return_value = ToolResult(ok=True, data={"verified": True})
        battle.battle_retreat.return_value = ToolResult(ok=True, data={"verified": True})
        battle.battle_wait.return_value = ToolResult(ok=True, data={"hud": {"dp": 20}})
        battle.battle_export_copilot.return_value = ToolResult(ok=True, data={"path": "copilots/0-7/autosave.json"})
        maa.maa_daily.return_value = ToolResult(ok=True, data={"done": True})
        maa.maa_scan_box.return_value = ToolResult(ok=True, data={"count": 12})
        maa.maa_scan_depot.return_value = ToolResult(ok=True, data={"items": 5})
        maa.maa_copilot.return_value = ToolResult(ok=True, data={"cleared": True})
        maa.maa_run_plan.return_value = ToolResult(ok=True, data={"cleared": True})
        maa.maa_auto_battle.return_value = ToolResult(ok=True, data={"cleared": True})
        maa.maa_navigate.return_value = ToolResult(ok=True, data={"target": "home"})
        maa.maa_train_operator.return_value = ToolResult(ok=True, data={"operator": "阿米娅"})
        maa.maa_utility.return_value = ToolResult(ok=True, data={"action": "raise_potential"})
        maa.maa_special_copilot.return_value = ToolResult(ok=True, data={"mode": "paradox"})
        maa.maa_endgame.return_value = ToolResult(ok=True, data={"mode": "roguelike"})
        maa.maa_activity.return_value = ToolResult(ok=True, data={"active_side_stories": []})
        maa.prts_search.return_value = ToolResult(ok=True, data={"entries": []})

        registry = ToolRegistry(
            ui_toolkit=ui,
            battle_engine=battle,
            maa_toolkit=maa,
            gamedata=gamedata,
            memory=mem,
            guard=guard,
            skills_dir=SKILLS_DIR,
        )

        schema_names = {item["function"]["name"] for item in registry.openai_tools()}
        expected_tools = {
            "ui_observe",
            "ui_act",
            "battle_observe",
            "battle_deploy",
            "battle_skill",
            "battle_retreat",
            "battle_wait",
            "battle_export_copilot",
            "maa_daily",
            "maa_scan_box",
            "maa_scan_depot",
            "maa_copilot",
            "maa_run_plan",
            "maa_auto_battle",
            "maa_navigate",
            "maa_train_operator",
            "maa_utility",
            "maa_special_copilot",
            "maa_endgame",
            "maa_activity",
            "prts_search",
            "game_lookup",
            "load_skill",
            "save_lesson",
            "update_account_state",
            "finish_cycle",
        }
        assert schema_names == expected_tools

        # Dispatch canonical tools.
        assert registry.dispatch("ui_observe", {"mode": "fast", "draw_grid": True}).ok
        ui.ui_observe.assert_called_with(mode="fast", draw_grid=True)

        assert registry.dispatch("ui_act", {"actions": [{"type": "tap", "x": 640, "y": 360}]}).ok
        ui.ui_act.assert_called_with(actions=[{"type": "tap", "x": 640, "y": 360}], mode="full", draw_grid=True)

        assert registry.dispatch("battle_observe", {"stage_code": "0-7", "auto_pause": True}).ok
        assert registry.dispatch("battle_deploy", {"stage_code": "0-7", "card_slot": "A", "card_xy": [900, 640], "tile": "4,2", "direction": "left", "operator_name": "芬"}).ok
        battle.battle_deploy.assert_called_with(
            stage_code="0-7", card_slot="A", card_xy=[900, 640], tile=[4, 2], direction="left", operator_name="芬"
        )
        assert registry.dispatch("battle_skill", {"stage_code": "0-7", "tile": [4, 2]}).ok
        battle.battle_skill.assert_called_with(stage_code="0-7", tile=[4, 2])
        assert registry.dispatch("battle_retreat", {"stage_code": "0-7", "tile": "4,2"}).ok
        battle.battle_retreat.assert_called_with(stage_code="0-7", tile=[4, 2])
        assert registry.dispatch("battle_wait", {"stage_code": "0-7", "until_dp": 18, "max_seconds": 10}).ok
        assert registry.dispatch("battle_export_copilot", {"stage_code": "0-7", "name": "autosave"}).ok

        assert registry.dispatch("maa_daily", {"modules": ["Award"], "fight_stage": "1-7"}).ok
        maa.maa_daily.assert_called_with(
            modules=["award"], fight_stage="1-7", drones="_NotUse", expiring_medicine=0, medicine=0
        )
        assert registry.dispatch("maa_scan_box", {}).ok
        assert registry.dispatch("maa_scan_depot", {}).ok
        assert registry.dispatch("maa_copilot", {"target": "prts://12345", "raid": 1, "force_replay": False}).ok
        maa.maa_copilot.assert_called_with(
            target="prts://12345", formation=True, support_usage=0, raid="raid", loop_times=1, force_replay=False, auto_navigate=True
        )
        assert registry.dispatch("maa_copilot", {"target": "prts://12345", "formation": False, "auto_navigate": False}).ok
        maa.maa_copilot.assert_called_with(
            target="prts://12345", formation=False, support_usage=0, raid="normal", loop_times=1, force_replay=False, auto_navigate=False
        )
        assert registry.dispatch("maa_navigate", {"target": "stage", "stage": "TR-7"}).ok
        maa.maa_navigate.assert_called_with(target="stage", episode=None, stage="TR-7")
        assert registry.dispatch(
            "maa_train_operator",
            {"operator_name": "阿米娅", "target_elite": 1, "target_skill_level": 4, "skill_mastery": [0, 0, 0]},
        ).ok
        maa.maa_train_operator.assert_called_with(
            operator_name="阿米娅", target_elite=1, target_skill_level=4, skill_mastery=[0, 0, 0], role=""
        )
        assert registry.dispatch("prts_search", {"stage": "0-7", "limit": 3}).ok
        maa.prts_search.assert_called_with(stage="0-7", limit=3, mode="normal")
        assert registry.dispatch("maa_utility", {"action": "raise_potential"}).ok
        assert registry.dispatch(
            "maa_run_plan",
            {"stage_code": "TR-7", "actions": [{"type": "Deploy", "name": "蛇屠箱", "location": [2, 3], "direction": "right"}]},
        ).ok
        assert registry.dispatch("maa_auto_battle", {"stage_code": "1-3"}).ok
        maa.maa_auto_battle.assert_called_with(
            stage_code="1-3",
            max_attempts=2,
            preferred_variant="",
            auto_navigate=True,
            force_replay=False,
        )
        assert registry.dispatch("maa_special_copilot", {"mode": "paradox", "target": "prts://24999"}).ok
        assert registry.dispatch("maa_endgame", {"mode": "roguelike", "theme": "Phantom"}).ok
        assert registry.dispatch("maa_activity", {}).ok
        stage_lookup = registry.dispatch("game_lookup", {"kind": "stage", "query": "0-7"})
        assert stage_lookup.ok and stage_lookup.data["episode"] == 0 and stage_lookup.data["maa_nav_supported"] is True

        tile_registry = ToolRegistry(
            ui_toolkit=ui,
            battle_engine=battle,
            maa_toolkit=maa,
            gamedata=GameDataIndex(DATA_DIR, tile_pos_dir=REPO_ROOT / "tests" / "fixtures" / "tile_pos"),
            memory=mem,
            guard=guard,
            skills_dir=SKILLS_DIR,
        )
        tile_lookup = tile_registry.dispatch("game_lookup", {"kind": "stage", "query": "TR-6"})
        assert tile_lookup.ok is True
        stage_brief = tile_lookup.data["stage_brief"]
        assert stage_brief["melee_tile_coords"] and stage_brief["ranged_tile_coords"]
        assert stage_brief["start_tiles"] and stage_brief["end_tiles"]
        op_lookup = registry.dispatch("game_lookup", {"kind": "operator", "query": "芬"})
        assert op_lookup.ok and op_lookup.data["operator"]["maa_role"] == "Pioneer"
        assert registry.dispatch("save_lesson", {"lesson": "先放先锋", "stage": "0-7", "topic": "开局"}).ok
        # LLM is strictly blocked from writing scalar telemetry, stars, or rolling back/deleting stage clears!
        blk_clear = registry.dispatch("update_account_state", {"current_main_stage": "0-8", "cleared_stage": "0-7", "stars": 3})
        assert blk_clear.ok is False and blk_clear.code == ErrorCode.BAD_ARGS
        assert mem.is_stage_3star_cleared("0-7") is False

        mem.record_cleared_stage("0-11", stars=3)
        mem.record_cleared_stage("1-1", stars=3)
        mem.record_cleared_stage("1-2", stars=3)
        mem.record_cleared_stage("1-3", stars=3)
        rb_res = tile_registry.dispatch("update_account_state", {"current_main_stage": "1-2"})
        assert rb_res.ok is False and rb_res.code == ErrorCode.BAD_ARGS
        assert mem.is_stage_3star_cleared("0-11") is True
        assert mem.is_stage_3star_cleared("1-1") is True
        assert "1-2" in mem.get_cleared_stages()
        assert "1-3" in mem.get_cleared_stages()

        # Legacy aliases.
        assert registry.dispatch("look_som", {}).ok
        assert registry.dispatch("act_ui", {"steps": [{"type": "back"}]}).ok
        ui.ui_act.assert_called_with(actions=[{"type": "back"}], mode="full", draw_grid=True)
        assert registry.dispatch("update_goals", {"text": "推完第零章"}).ok
        assert registry.dispatch("update_goals", {"lmd": 999999}).ok is False

        # Path traversal blocking on load_skill.
        for evil in ("../etc/passwd", "/etc/passwd", "..\\secret", "battle_strategy/../../x", ""):
            res = registry.dispatch("load_skill", {"name": evil})
            assert res.ok is False
            assert res.code == ErrorCode.BAD_ARGS

        good_skill = registry.dispatch("load_skill", {"name": "battle_strategy"})
        assert good_skill.ok is True
        assert "battle_deploy" in good_skill.data["content"]

        # finish_cycle sleep clamping (ZERO 60-min forced cooldown!).
        fin_default = registry.dispatch("finish_cycle", {"summary": "刚把0-7三星过了。"})
        assert fin_default.ok and fin_default.data["sleep_minutes"] == 0

        fin_clamped = registry.dispatch("finish_cycle", {"summary": "先歇一下。", "outcome": "progress", "sleep_minutes": 60})
        assert fin_clamped.ok and fin_clamped.data["sleep_minutes"] == 15

        fin_sanity = registry.dispatch("finish_cycle", {"summary": "理智空啦。", "outcome": "out_of_sanity", "sleep_minutes": 60})
        assert fin_sanity.ok and fin_sanity.data["sleep_minutes"] == 30

        # Guard halt blocks mutating tools.
        guard.is_halted.return_value = True
        guard.status.return_value = GuardStatus(halted=True, halt_reason="检测到充值")
        blocked = registry.dispatch("ui_act", {"actions": [{"type": "tap", "x": 100, "y": 100}]})
        assert blocked.ok is False
        assert blocked.code == ErrorCode.GUARD_HALTED
        assert registry.dispatch("maa_navigate", {"target": "home"}).code == ErrorCode.GUARD_HALTED
        assert registry.dispatch("maa_train_operator", {"operator_name": "芬", "target_elite": 1}).code == ErrorCode.GUARD_HALTED
        assert registry.dispatch("maa_utility", {"action": "collect_mail"}).code == ErrorCode.GUARD_HALTED
        assert registry.dispatch("maa_special_copilot", {"mode": "paradox", "target": "prts://24999"}).code == ErrorCode.GUARD_HALTED
        assert registry.dispatch("maa_endgame", {"mode": "stronghold"}).code == ErrorCode.GUARD_HALTED
        assert registry.dispatch("maa_activity", {}).ok is True  # read-only allowed while halted

    def test_v3_skills_preserve_5_filenames_and_purge_v2_legacy_terms(self) -> None:
        expected_files = {
            "account_lifecycle.md",
            "battle_strategy.md",
            "stage_mechanics.md",
            "stronghold_protocol.md",
            "training_and_gacha.md",
            "ui_recovery.md",
        }
        actual_files = {p.name for p in SKILLS_DIR.glob("*.md")}
        assert actual_files == expected_files

        forbidden_markers = (
            "deepseek-v4-pro",
            "look_som",
            "act_ui",
            "update_goals",
            "[本轮已排查无进展-勿再点]",
            "依赖 M3",
            "当前 M2",
            "每次确认后对账",
        )
        for path in SKILLS_DIR.glob("*.md"):
            content = path.read_text(encoding="utf-8")
            for marker in forbidden_markers:
                assert marker not in content, f"Found outdated marker {marker!r} in {path.name}"

    def test_layer2_concrete_autospec_contract_alignment(self, tmp_path: Path) -> None:
        from ak_v3.engines import MaaToolkit, TacticalBattleEngine, UIToolkit

        ui = create_autospec(UIToolkit, instance=True)
        battle = create_autospec(TacticalBattleEngine, instance=True)
        maa = create_autospec(MaaToolkit, instance=True)
        for fn in (
            ui.ui_observe,
            ui.ui_act,
            battle.battle_observe,
            battle.battle_deploy,
            battle.battle_skill,
            battle.battle_retreat,
            battle.battle_wait,
            battle.battle_export_copilot,
            maa.maa_daily,
            maa.maa_scan_box,
            maa.maa_scan_depot,
            maa.maa_copilot,
            maa.prts_search,
        ):
            fn.return_value = ToolResult(ok=True, data={})

        registry = ToolRegistry(
            ui_toolkit=ui,
            battle_engine=battle,
            maa_toolkit=maa,
            gamedata=GameDataIndex(DATA_DIR),
            memory=CoalaMemory(tmp_path / "mem"),
            guard=_make_guard_mock(halted=False),
            skills_dir=SKILLS_DIR,
        )

        assert registry.dispatch("ui_observe", {}).ok
        assert registry.dispatch("ui_act", {"actions": [{"type": "tap", "x": 100, "y": 100}]}).ok
        assert registry.dispatch("battle_observe", {"stage_code": "0-7"}).ok
        assert registry.dispatch("battle_deploy", {"stage_code": "0-7", "card_slot": "A", "tile": [3, 2], "direction": "right"}).ok
        assert registry.dispatch("battle_skill", {"stage_code": "0-7", "tile": [3, 2]}).ok
        assert registry.dispatch("battle_retreat", {"stage_code": "0-7", "tile": [3, 2]}).ok
        assert registry.dispatch("battle_wait", {"stage_code": "0-7", "until_dp": 15}).ok
        battle.battle_wait.reset_mock()
        assert registry.dispatch("battle_wait", {"stage_code": "0-9", "until_end": True}).ok
        battle.battle_wait.assert_called_once_with(
            stage_code="0-9", until_dp=None, max_seconds=120.0, auto_pause=True, until_end=True, ensure_2x=True, auto_skill=True
        )
        maa.maa_run_plan.return_value = ToolResult(ok=True, data={})
        assert registry.dispatch(
            "maa_run_plan",
            {"stage_code": "TR-7", "actions": [{"type": "Deploy", "name": "蛇屠箱", "location": [2, 3], "direction": "right"}]},
        ).ok
        assert registry.dispatch("maa_auto_battle", {"stage_code": "1-3"}).ok
        maa.maa_auto_battle.assert_called_with(
            stage_code="1-3",
            max_attempts=2,
            preferred_variant="",
            auto_navigate=True,
            force_replay=False,
        )
        maa.maa_navigate.return_value = ToolResult(ok=True, data={})
        maa.maa_train_operator.return_value = ToolResult(ok=True, data={})
        maa.maa_utility.return_value = ToolResult(ok=True, data={})
        maa.maa_special_copilot.return_value = ToolResult(ok=True, data={})
        maa.maa_endgame.return_value = ToolResult(ok=True, data={})
        maa.maa_activity.return_value = ToolResult(ok=True, data={})
        assert registry.dispatch("maa_navigate", {"target": "home"}).ok
        assert registry.dispatch("maa_train_operator", {"operator_name": "芬", "target_elite": 1}).ok
        assert registry.dispatch("maa_utility", {"action": "raise_potential"}).ok
        assert registry.dispatch(
            "maa_run_plan",
            {"stage_code": "TR-7", "actions": [{"type": "Deploy", "name": "蛇屠箱", "location": [2, 3], "direction": "right"}]},
        ).ok
        assert registry.dispatch("maa_auto_battle", {"stage_code": "1-3"}).ok
        maa.maa_auto_battle.assert_called_with(
            stage_code="1-3",
            max_attempts=2,
            preferred_variant="",
            auto_navigate=True,
            force_replay=False,
        )
        assert registry.dispatch("maa_special_copilot", {"mode": "paradox", "target": "prts://24999"}).ok
        assert registry.dispatch("maa_endgame", {"mode": "roguelike"}).ok
        assert registry.dispatch("maa_activity", {}).ok
        assert registry.dispatch("battle_export_copilot", {"stage_code": "0-7"}).ok
        assert registry.dispatch("maa_daily", {"modules": ["award"]}).ok
        assert registry.dispatch("maa_scan_box", {}).ok
        assert registry.dispatch("maa_scan_depot", {}).ok
        assert registry.dispatch("maa_copilot", {"target": "prts://12345"}).ok
        assert registry.dispatch("prts_search", {"stage": "0-7"}).ok

    def test_tool_schemas_and_skill_docs_encode_live_synergy_rules(self, tmp_path: Path) -> None:
        ui, battle, maa = _make_tool_mocks()
        registry = ToolRegistry(
            ui_toolkit=ui,
            battle_engine=battle,
            maa_toolkit=maa,
            gamedata=GameDataIndex(DATA_DIR),
            memory=CoalaMemory(tmp_path / "mem"),
            guard=_make_guard_mock(halted=False),
            skills_dir=SKILLS_DIR,
        )
        tools_by_name = {item["function"]["name"]: item["function"] for item in registry.openai_tools()}

        copilot_fn = tools_by_name["maa_copilot"]
        assert copilot_fn["parameters"]["properties"]["formation"]["default"] is True
        assert "开始行动" in copilot_fn["description"]
        assert "formation=true" in copilot_fn["description"]

        ui_act_fn = tools_by_name["ui_act"]
        assert "click_mark" in ui_act_fn["description"]
        assert "1280×720" in ui_act_fn["description"]

        wait_fn = tools_by_name["battle_wait"]
        assert "until_end" in wait_fn["parameters"]["properties"]
        assert "ensure_2x" in wait_fn["parameters"]["properties"]
        assert "until_end=true" in wait_fn["description"]

        prts_fn = tools_by_name["prts_search"]
        assert prts_fn["parameters"]["properties"]["limit"]["default"] == 6
        assert "精0低练期" in prts_fn["description"]

        battle_skill = (SKILLS_DIR / "battle_strategy.md").read_text(encoding="utf-8")
        assert "开始行动" in battle_skill
        assert "formation=true" in battle_skill
        assert "free_combat" in battle_skill
        assert "modal_obstructed" in battle_skill
        assert "battle_deploy" in battle_skill


# ============================================================================
# 4. DafeiyuReActAgent Tests
# ============================================================================


class TestDafeiyuReActAgent:
    def test_multi_step_loop_and_rolling_visual_window(self, tmp_path: Path) -> None:
        ui, battle, maa = _make_tool_mocks()
        guard = _make_guard_mock(halted=False)
        mem = CoalaMemory(tmp_path / "mem")
        gamedata = GameDataIndex(DATA_DIR)

        fake_jpg = b"\xff\xd8\xff\xe0dummyjpeg\xff\xd9"
        fake_b64 = b64encode(fake_jpg).decode("ascii")

        ui.ui_observe.side_effect = [
            ToolResult(ok=True, data={"signature": PageSignature(dhash="0000000000000001", stable_tokens=["主页"]).model_dump()}, image_b64=fake_b64),
            ToolResult(ok=True, data={"signature": PageSignature(dhash="000000000000ff02", stable_tokens=["终端"]).model_dump()}, image_b64=fake_b64),
            ToolResult(ok=True, data={"signature": PageSignature(dhash="ffff000000000003", stable_tokens=["作战"]).model_dump()}, image_b64=fake_b64),
        ]
        ui.ui_act.return_value = ToolResult(
            ok=True,
            data={"changed": True, "signature": PageSignature(dhash="00ff00ff00ff00ff", stable_tokens=["结算"]).model_dump()},
            image_b64=fake_b64,
        )

        observed_image_counts: list[int] = []
        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ("sk-secret-dont-leak",)
        responses = iter(
            [
                _make_llm_response("先看看主页", [("ui_observe", {})]),
                _make_llm_response("看看终端", [("ui_observe", {})]),
                _make_llm_response("看看作战", [("ui_observe", {})]),
                _make_llm_response("点进去", [("ui_act", {"actions": [{"type": "tap", "x": 640, "y": 360}]})]),
                _make_llm_response("完成啦", [("finish_cycle", {"summary": "刚帮你进到作战界面啦，下一步准备开打。", "outcome": "progress"})]),
            ]
        )

        def fake_complete(messages: list[dict[str, Any]], tools: Any = None, **kwargs: Any) -> Any:
            img_count = sum(
                1
                for m in messages
                if isinstance(m.get("content"), list)
                and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
            )
            observed_image_counts.append(img_count)
            return next(responses)

        llm.complete.side_effect = fake_complete

        registry = ToolRegistry(
            ui_toolkit=ui, battle_engine=battle, maa_toolkit=maa, gamedata=gamedata, memory=mem, guard=guard, skills_dir=SKILLS_DIR
        )
        agent = DafeiyuReActAgent(llm, registry, mem, guard, gamedata, max_visual_turns=2)

        events: list[RuntimeEvent] = []
        frames: list[bytes] = []
        result = agent.run_cycle(
            objective="推进主线",
            max_steps=10,
            emit_event=events.append,
            on_vision_frame=frames.append,
        )

        assert result.outcome == "progress"
        assert result.phase == AutonomyPhase.IDLE
        assert result.steps == 5
        assert max(observed_image_counts) <= 2  # Rolling window strictly bounded to 2 images!
        assert len(frames) == 4
        assert any(ev.kind == "diary" for ev in events)
        assert mem.get_recent_diary(limit=1)[0].summary == "刚帮你进到作战界面啦，下一步准备开打。"

    def test_loop_detector_escalates_to_deep_think_on_repeated_no_progress(self, tmp_path: Path) -> None:
        ui, battle, maa = _make_tool_mocks()
        guard = _make_guard_mock(halted=False)
        mem = CoalaMemory(tmp_path / "mem")
        gamedata = GameDataIndex(DATA_DIR)

        same_sig = PageSignature(dhash="1122334455667788", stable_tokens=["终端", "主线"]).model_dump()
        ui.ui_act.return_value = ToolResult(ok=True, data={"changed": False, "signature": same_sig})

        deep_think_flags: list[bool] = []
        seen_reflection: list[bool] = []
        responses = iter(
            [
                _make_llm_response("点按钮1", [("ui_act", {"actions": [{"type": "click_mark", "mark_id": 5}]})]),
                _make_llm_response("再点按钮1", [("ui_act", {"actions": [{"type": "click_mark", "mark_id": 5}]})]),
                _make_llm_response("三点按钮1", [("ui_act", {"actions": [{"type": "click_mark", "mark_id": 5}]})]),
                _make_llm_response("我换路线汇报", [("finish_cycle", {"summary": "这个入口卡住了，我改用新方案再试。"})]),
            ]
        )

        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ()

        def fake_complete(messages: list[dict[str, Any]], tools: Any = None, *, deep_think: bool = False, **kwargs: Any) -> Any:
            deep_think_flags.append(deep_think)
            has_nudge = any(
                isinstance(m.get("content"), str) and "连续无进展" in m["content"] for m in messages
            )
            seen_reflection.append(has_nudge)
            return next(responses)

        llm.complete.side_effect = fake_complete

        registry = ToolRegistry(
            ui_toolkit=ui, battle_engine=battle, maa_toolkit=maa, gamedata=gamedata, memory=mem, guard=guard, skills_dir=SKILLS_DIR
        )
        agent = DafeiyuReActAgent(llm, registry, mem, guard, gamedata)
        result = agent.run_cycle(objective="点击入口", max_steps=10)

        assert result.deep_think_used is True
        assert deep_think_flags == [False, False, False, True]
        assert seen_reflection == [False, False, False, True]

    def test_observe_spam_in_combat_injects_nudge_and_deep_think(self, tmp_path: Path) -> None:
        ui, battle, maa = _make_tool_mocks()
        guard = _make_guard_mock(halted=False)
        mem = CoalaMemory(tmp_path / "mem")
        gamedata = GameDataIndex(DATA_DIR)

        battle.battle_observe.return_value = ToolResult(
            ok=True, data={"sub_state": "free_combat", "signature": PageSignature(dhash="aaaa000011112222").model_dump()}
        )
        ui.ui_observe.return_value = ToolResult(
            ok=True, data={"signature": PageSignature(dhash="bbbb000011112222").model_dump()}
        )

        deep_think_flags: list[bool] = []
        seen_observe_nudge: list[bool] = []
        responses = iter(
            [
                _make_llm_response("先看战斗", [("battle_observe", {"stage_code": "TR-7", "auto_pause": True})]),
                _make_llm_response("再看截图", [("ui_observe", {"mode": "full"})]),
                _make_llm_response("再看战斗", [("battle_observe", {"stage_code": "TR-7", "auto_pause": True})]),
                _make_llm_response("收尾", [("finish_cycle", {"summary": "我马上下干员推进。"})]),
            ]
        )
        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ()

        def fake_complete(messages: list[dict[str, Any]], tools: Any = None, *, deep_think: bool = False, **kwargs: Any) -> Any:
            deep_think_flags.append(deep_think)
            seen_observe_nudge.append(
                any(isinstance(m.get("content"), str) and "防空转提示" in m["content"] for m in messages)
            )
            return next(responses)

        llm.complete.side_effect = fake_complete
        registry = ToolRegistry(
            ui_toolkit=ui, battle_engine=battle, maa_toolkit=maa, gamedata=gamedata, memory=mem, guard=guard, skills_dir=SKILLS_DIR
        )
        result = DafeiyuReActAgent(llm, registry, mem, guard, gamedata).run_cycle(objective="TR-7")
        assert result.deep_think_used is True
        assert deep_think_flags == [False, False, False, True]
        assert seen_observe_nudge == [False, False, False, True]

    def test_mid_battle_finish_wait_and_error_always_pause_and_resume(self, tmp_path: Path) -> None:
        ui, battle, maa = _make_tool_mocks()
        guard = _make_guard_mock(halted=False)
        mem = CoalaMemory(tmp_path / "mem")
        gamedata = GameDataIndex(DATA_DIR)

        battle.battle_observe.return_value = ToolResult(ok=True, data={"sub_state": "free_combat"})
        battle.battle_wait.return_value = ToolResult(ok=True, data={"stop_reason": "victory", "sub_state": "victory"})
        battle.ensure_paused_if_in_live_combat = MagicMock(
            side_effect=[
                {"in_battle": True, "was_live": True, "paused": True},   # Path B: blocks ui_act(wait)
                {"in_battle": True, "was_live": True, "paused": True},   # Path A: blocks finish_cycle mid-battle
                {"in_battle": False, "was_live": False, "paused": False}, # After victory: allows finish_cycle
            ]
        )

        responses = iter(
            [
                _make_llm_response("先看战场", [("battle_observe", {"stage_code": "TR-7", "auto_pause": True})]),
                _make_llm_response("等一下", [("ui_act", {"actions": [{"type": "wait", "seconds": 5}]})]),
                _make_llm_response("先歇会儿", [("finish_cycle", {"summary": "先休息几秒", "sleep_minutes": 5})]),
                _make_llm_response("打完收工", [("battle_wait", {"stage_code": "TR-7", "until_end": True})]),
                _make_llm_response("胜利汇报", [("finish_cycle", {"summary": "已经把这关打完啦。"})]),
            ]
        )
        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ()
        llm.complete.side_effect = lambda *args, **kwargs: next(responses)

        registry = ToolRegistry(
            ui_toolkit=ui, battle_engine=battle, maa_toolkit=maa, gamedata=gamedata, memory=mem, guard=guard, skills_dir=SKILLS_DIR
        )
        res = DafeiyuReActAgent(llm, registry, mem, guard, gamedata).run_cycle(objective="打TR-7", max_steps=10)
        assert res.summary == "已经把这关打完啦。"
        ui.ui_act.assert_not_called()  # Pure ui_act(wait) in battle MUST NOT execute!
        battle.battle_wait.assert_called_once()
        assert battle.ensure_paused_if_in_live_combat.call_count == 3

        # max_steps mid-battle -> returns outcome="battle_continue", sleep_minutes=0, paused=True!
        battle.ensure_paused_if_in_live_combat = MagicMock(
            return_value={"in_battle": True, "was_live": True, "paused": True}
        )
        llm2 = MagicMock()
        llm2.secrets_for_redaction.return_value = ()
        llm2.complete.return_value = _make_llm_response("看战场", [("battle_observe", {"stage_code": "TR-7", "auto_pause": True})])
        res_max = DafeiyuReActAgent(llm2, registry, mem, guard, gamedata).run_cycle(objective="TR-7", max_steps=1)
        assert res_max.outcome == "battle_continue" and res_max.sleep_minutes == 0

        # LLM exception mid-battle also calls ensure_paused_if_in_live_combat!
        battle.ensure_paused_if_in_live_combat.reset_mock()
        llm_err = MagicMock()
        llm_err.secrets_for_redaction.return_value = ()
        llm_err.complete.side_effect = RuntimeError("timeout")
        res_err = DafeiyuReActAgent(llm_err, registry, mem, guard, gamedata).run_cycle(objective="TR-7", max_steps=3)
        assert res_err.outcome == "error"
        battle.ensure_paused_if_in_live_combat.assert_called_once()

    def test_paused_login_emission_on_auth_screen(self, tmp_path: Path) -> None:
        ui, battle, maa = _make_tool_mocks()
        mem = CoalaMemory(tmp_path / "mem")
        gamedata = GameDataIndex(DATA_DIR)

        # 1) With default guard disabled, genuine anti-bot CAPTCHA still pauses as PAUSED_LOGIN.
        guard_off = _make_guard_mock(halted=False, enabled=False)
        ui.ui_observe.return_value = ToolResult(
            ok=True,
            data={"ocr_lines": ["安全检查", "请完成人机验证"]},
        )
        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ()
        llm.complete.return_value = _make_llm_response("先看屏", [("ui_observe", {})])
        registry_off = ToolRegistry(
            ui_toolkit=ui, battle_engine=battle, maa_toolkit=maa, gamedata=gamedata, memory=mem, guard=guard_off, skills_dir=SKILLS_DIR
        )
        res_cap = DafeiyuReActAgent(llm, registry_off, mem, guard_off, gamedata).run_cycle(objective="巡航")
        assert res_cap.phase == AutonomyPhase.PAUSED_LOGIN
        assert res_cap.outcome == "paused_login"
        assert res_cap.auth_required is True
        assert res_cap.event_id.startswith("PAUSED_LOGIN|")

        # 2) With opt-in guard enabled, login / SMS auth screens also emit PAUSED_LOGIN.
        guard_on = _make_guard_mock(halted=False, enabled=True)
        ui.ui_observe.return_value = ToolResult(
            ok=True,
            data={"ocr_lines": ["账号登录", "请输入短信验证码"]},
        )
        registry_on = ToolRegistry(
            ui_toolkit=ui, battle_engine=battle, maa_toolkit=maa, gamedata=gamedata, memory=mem, guard=guard_on, skills_dir=SKILLS_DIR
        )
        result = DafeiyuReActAgent(llm, registry_on, mem, guard_on, gamedata).run_cycle(objective="巡航")

        assert result.phase == AutonomyPhase.PAUSED_LOGIN
        assert result.outcome == "paused_login"
        assert result.auth_required is True
        assert result.event_id.startswith("PAUSED_LOGIN|")

    def test_immediate_stop_on_stop_event(self, tmp_path: Path) -> None:
        ui, battle, maa = _make_tool_mocks()
        guard = _make_guard_mock(halted=False)
        mem = CoalaMemory(tmp_path / "mem")
        gamedata = GameDataIndex(DATA_DIR)
        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ()

        registry = ToolRegistry(
            ui_toolkit=ui, battle_engine=battle, maa_toolkit=maa, gamedata=gamedata, memory=mem, guard=guard, skills_dir=SKILLS_DIR
        )
        agent = DafeiyuReActAgent(llm, registry, mem, guard, gamedata)

        stop_event = threading.Event()
        stop_event.set()
        result = agent.run_cycle(objective="不会执行", stop_event=stop_event)

        assert result.outcome == "stopped"
        assert result.steps == 0
        llm.complete.assert_not_called()

    def test_system_prompt_contains_copilot_prenav_and_free_combat_rules(self, tmp_path: Path) -> None:
        ui, battle, maa = _make_tool_mocks()
        guard = _make_guard_mock(halted=False)
        mem = CoalaMemory(tmp_path / "mem")
        gamedata = GameDataIndex(DATA_DIR)
        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ()

        registry = ToolRegistry(
            ui_toolkit=ui, battle_engine=battle, maa_toolkit=maa, gamedata=gamedata, memory=mem, guard=guard, skills_dir=SKILLS_DIR
        )
        agent = DafeiyuReActAgent(llm, registry, mem, guard, gamedata)
        prompt = agent._build_system_prompt()

        assert 'click_mark' in prompt
        assert "【明日方舟核心常识】" in prompt
        assert "maa_navigate" in prompt
        assert "maa_copilot" in prompt and "auto_navigate=true" in prompt
        assert "开始行动" in prompt and "formation=true" in prompt
        assert 'sub_state="free_combat"' in prompt and "battle_deploy" in prompt
        assert "严禁在自由战斗态只用 `ui_act(tap)` 点手牌而不部署" in prompt
        assert 'sub_state="modal_obstructed"' in prompt

        # After clearing 0-8 and 0-9, campaign frontier in system prompt shows TR-7 -> 0-10!
        mem.record_cleared_stage("0-8", stars=3)
        mem.record_cleared_stage("0-9", stars=3)
        prompt_frontier = agent._build_system_prompt()
        assert "下一主线解锁序列" in prompt_frontier
        assert "TR-7(战斗技巧｜教学/预设编队) → 0-10(困境)" in prompt_frontier

    def test_mid_cycle_plain_text_response_nudges_tool_call_instead_of_exiting(self, tmp_path: Path) -> None:
        ui, battle, maa = _make_tool_mocks()
        guard = _make_guard_mock(halted=False)
        mem = CoalaMemory(tmp_path / "mem")
        gamedata = GameDataIndex(DATA_DIR)

        ui.ui_observe.return_value = ToolResult(ok=True, data={"signature": PageSignature(dhash="1111", stable_tokens=["战斗"]).model_dump()})
        battle.battle_deploy.return_value = ToolResult(ok=True, data={"deployed": {"4,3": "黑角"}})

        seen_nudges: list[bool] = []
        responses = iter(
            [
                _make_llm_response("先看下界面", [("ui_observe", {})]),
                _make_llm_response("思考中先说一句纯文字", None),  # empty tool_calls mid-cycle!
                _make_llm_response("现在部署干员", [("battle_deploy", {"stage_code": "0-8", "card_slot": "B", "tile": [4, 3], "direction": "left"})]),
                _make_llm_response("完成啦", [("finish_cycle", {"summary": "已经把黑角放下去挡住怪啦！", "outcome": "progress"})]),
            ]
        )

        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ()

        def fake_complete(messages: list[dict[str, Any]], tools: Any = None, **kwargs: Any) -> Any:
            has_nudge = any(isinstance(m.get("content"), str) and "不要只回复纯文字" in m["content"] for m in messages)
            seen_nudges.append(has_nudge)
            return next(responses)

        llm.complete.side_effect = fake_complete

        registry = ToolRegistry(
            ui_toolkit=ui, battle_engine=battle, maa_toolkit=maa, gamedata=gamedata, memory=mem, guard=guard, skills_dir=SKILLS_DIR
        )
        agent = DafeiyuReActAgent(llm, registry, mem, guard, gamedata)
        result = agent.run_cycle(objective="部署干员", max_steps=10)

        assert result.outcome == "progress"
        assert seen_nudges == [False, False, True, True]
        battle.battle_deploy.assert_called_once()

    def test_max_tokens_budget_normal_and_deep_think(self, tmp_path: Path) -> None:
        ui, battle, maa = _make_tool_mocks()
        guard = _make_guard_mock(halted=False)
        mem = CoalaMemory(tmp_path / "mem")
        gamedata = GameDataIndex(DATA_DIR)

        same_sig = PageSignature(dhash="1122334455667788", stable_tokens=["终端"]).model_dump()
        ui.ui_act.return_value = ToolResult(ok=True, data={"changed": False, "signature": same_sig})

        observed_budgets: list[tuple[bool, int | None]] = []
        responses = iter(
            [
                _make_llm_response("1", [("ui_act", {"actions": [{"type": "tap", "x": 100, "y": 100}]})]),
                _make_llm_response("2", [("ui_act", {"actions": [{"type": "tap", "x": 100, "y": 100}]})]),
                _make_llm_response("3", [("ui_act", {"actions": [{"type": "tap", "x": 100, "y": 100}]})]),
                _make_llm_response("deep", [("finish_cycle", {"summary": "换路线搞定啦", "outcome": "progress"})]),
            ]
        )

        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ()

        def fake_complete(
            messages: list[dict[str, Any]],
            tools: Any = None,
            *,
            deep_think: bool = False,
            max_tokens: int | None = None,
        ) -> Any:
            observed_budgets.append((deep_think, max_tokens))
            return next(responses)

        llm.complete.side_effect = fake_complete

        registry = ToolRegistry(
            ui_toolkit=ui, battle_engine=battle, maa_toolkit=maa, gamedata=gamedata, memory=mem, guard=guard, skills_dir=SKILLS_DIR
        )
        agent = DafeiyuReActAgent(llm, registry, mem, guard, gamedata)
        result = agent.run_cycle(objective="点击入口", max_steps=10)

        assert result.deep_think_used is True
        assert observed_budgets == [
            (False, 4096),
            (False, 4096),
            (False, 4096),
            (True, 6144),
        ]

    def test_consecutive_non_tool_counter_resets_after_tool_calls(self, tmp_path: Path) -> None:
        ui, battle, maa = _make_tool_mocks()
        guard = _make_guard_mock(halted=False)
        mem = CoalaMemory(tmp_path / "mem")
        gamedata = GameDataIndex(DATA_DIR)

        ui.ui_observe.side_effect = [
            ToolResult(ok=True, data={"signature": PageSignature(dhash="0001", stable_tokens=["A"]).model_dump()}),
            ToolResult(ok=True, data={"signature": PageSignature(dhash="0002", stable_tokens=["B"]).model_dump()}),
            ToolResult(ok=True, data={"signature": PageSignature(dhash="0003", stable_tokens=["C"]).model_dump()}),
        ]

        responses = iter(
            [
                _make_llm_response("非连续空工具1", None),
                _make_llm_response("看屏1", [("ui_observe", {})]),
                _make_llm_response("非连续空工具2", None),
                _make_llm_response("看屏2", [("ui_observe", {})]),
                _make_llm_response("非连续空工具3", None),
                _make_llm_response("看屏3", [("ui_observe", {})]),
                _make_llm_response("顺利收尾", [("finish_cycle", {"summary": "三次零星纯文本都没有打断流程！", "outcome": "progress"})]),
            ]
        )

        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ()
        llm.complete.side_effect = lambda *args, **kwargs: next(responses)

        registry = ToolRegistry(
            ui_toolkit=ui, battle_engine=battle, maa_toolkit=maa, gamedata=gamedata, memory=mem, guard=guard, skills_dir=SKILLS_DIR
        )
        agent = DafeiyuReActAgent(llm, registry, mem, guard, gamedata)
        result = agent.run_cycle(objective="长流程稳健性", max_steps=12)

        assert result.outcome == "progress"
        assert result.steps == 4
        assert result.summary == "三次零星纯文本都没有打断流程！"

    def test_length_truncation_recovers_with_boost_and_never_writes_truncated_diary(self, tmp_path: Path) -> None:
        ui, battle, maa = _make_tool_mocks()
        guard = _make_guard_mock(halted=False)
        mem = CoalaMemory(tmp_path / "mem")
        gamedata = GameDataIndex(DATA_DIR)

        ui.ui_observe.return_value = ToolResult(ok=True, data={"signature": PageSignature(dhash="1234", stable_tokens=["战斗"]).model_dump()})

        seen_max_tokens: list[int] = []
        recovery_responses = iter(
            [
                _make_llm_response("长思考半句因为 MAA", None, finish_reason="length"),
                _make_llm_response("简短看屏", [("ui_observe", {})]),
                _make_llm_response("完成", [("finish_cycle", {"summary": "已经跳过剧情并看清战局。", "outcome": "progress"})]),
            ]
        )

        llm = MagicMock()
        llm.secrets_for_redaction.return_value = ()

        def fake_recovery_complete(messages: list[dict[str, Any]], tools: Any = None, *, max_tokens: int = 0, **kwargs: Any) -> Any:
            seen_max_tokens.append(max_tokens)
            return next(recovery_responses)

        llm.complete.side_effect = fake_recovery_complete

        registry = ToolRegistry(
            ui_toolkit=ui, battle_engine=battle, maa_toolkit=maa, gamedata=gamedata, memory=mem, guard=guard, skills_dir=SKILLS_DIR
        )
        agent = DafeiyuReActAgent(llm, registry, mem, guard, gamedata)
        recovered = agent.run_cycle(objective="截断恢复", max_steps=10)

        assert recovered.outcome == "progress"
        assert seen_max_tokens == [4096, 6144, 4096]

        # Now verify 4 consecutive length-truncated turns exit cleanly WITHOUT writing truncated half-sentence to diary.
        mem2 = CoalaMemory(tmp_path / "mem2")
        registry2 = ToolRegistry(
            ui_toolkit=ui, battle_engine=battle, maa_toolkit=maa, gamedata=gamedata, memory=mem2, guard=guard, skills_dir=SKILLS_DIR
        )
        truncated_half = "战斗又被开场剧情挡住了，我先跳过剧情，再手动部署，因为 MAA"
        abort_responses = iter(
            [
                _make_llm_response(truncated_half, None, finish_reason="length"),
                _make_llm_response(truncated_half, None, finish_reason="length"),
                _make_llm_response(truncated_half, None, finish_reason="length"),
                _make_llm_response(truncated_half, None, finish_reason="length"),
            ]
        )
        llm2 = MagicMock()
        llm2.secrets_for_redaction.return_value = ()
        llm2.complete.side_effect = lambda *args, **kwargs: next(abort_responses)

        agent2 = DafeiyuReActAgent(llm2, registry2, mem2, guard, gamedata)
        aborted = agent2.run_cycle(objective="连续截断", max_steps=10)

        assert aborted.outcome == "progress"
        assert aborted.summary != truncated_half
        assert "截断" in aborted.summary
        diary = mem2.get_recent_diary(limit=1)
        assert len(diary) == 1
        assert diary[0].summary == aborted.summary
        assert "因为 MAA" not in diary[0].summary



# ============================================================================
# 5. AutonomousRuntime Tests
# ============================================================================


class TestAutonomousRuntime:
    def _build_runtime(
        self,
        tmp_path: Path,
        *,
        llm_client: Any | None = None,
        guard: MagicMock | None = None,
        mem: CoalaMemory | None = None,
    ) -> tuple[AutonomousRuntime, dict[str, Any]]:
        ctrl = create_autospec(DeviceControllerProtocol, instance=True)
        ctrl.connected = True
        ctrl.external_maa_busy = False

        perception = create_autospec(PerceptionEngineProtocol, instance=True)
        perception.latest_annotated_jpeg.return_value = b"\xff\xd8perc\xff\xd9"

        maa_runner = create_autospec(MaaRunnerProtocol, instance=True)
        maa_runner.mode = "maacore_persistent"

        ui, battle, maa = _make_tool_mocks()
        memory = mem if mem is not None else CoalaMemory(tmp_path / "mem")
        safety_guard = guard if guard is not None else _make_guard_mock(halted=False)
        gamedata = GameDataIndex(DATA_DIR)

        if llm_client is None:
            llm_client = MagicMock()
            llm_client.provider_id = "opencode-go/deepseek-v4.1-flash"
            llm_client.model = "deepseek-v4.1-flash"
            llm_client.secrets_for_redaction.return_value = ()

        runtime = AutonomousRuntime(
            ctrl=ctrl,
            perception=perception,
            ui_toolkit=ui,
            battle_engine=battle,
            maa_toolkit=maa,
            maa_runner=maa_runner,
            gamedata=gamedata,
            memory=memory,
            guard=safety_guard,
            llm_client=llm_client,
            skills_dir=SKILLS_DIR,
        )
        return runtime, {
            "ctrl": ctrl,
            "perception": perception,
            "maa_runner": maa_runner,
            "ui": ui,
            "battle": battle,
            "maa": maa,
            "memory": memory,
            "guard": safety_guard,
            "llm": llm_client,
        }

    def test_start_blocked_when_guard_halted(self, tmp_path: Path) -> None:
        guard = _make_guard_mock(halted=True, halt_reason="检测到充值按钮")
        runtime, _ = self._build_runtime(tmp_path, guard=guard)
        try:
            res = runtime.start(objective="推图")
            assert res["ok"] is False
            assert "检测到充值按钮" in res["error"]
            assert runtime.get_status().phase == AutonomyPhase.PAUSED_GUARD
        finally:
            runtime.close()

    def test_start_preemption_requeues_and_cancels_busy_maa_and_stop_cancels_maa(self, tmp_path: Path) -> None:
        entered_first = threading.Event()
        entered_second = threading.Event()
        seen_objectives: list[str] = []

        runtime, mocks = self._build_runtime(tmp_path)
        mocks["ctrl"].external_maa_busy = True

        def fake_run_cycle(objective: str = "", *, max_steps: int = 32, stop_event: threading.Event | None = None, emit_event: Any = None, on_vision_frame: Any = None) -> Any:
            from ak_v3.brain.react_agent import CycleResult

            seen_objectives.append(objective)
            if objective == "旧任务-刷1-7":
                entered_first.set()
                assert stop_event is not None
                stop_event.wait(timeout=3.0)
                return CycleResult(phase=AutonomyPhase.IDLE, outcome="stopped", summary="已切新指令")
            entered_second.set()
            return CycleResult(phase=AutonomyPhase.IDLE, outcome="completed", summary="已执行插队任务", event_id="ev-2")

        runtime.agent.run_cycle = fake_run_cycle  # type: ignore[method-assign]
        try:
            res1 = runtime.start(objective="旧任务-刷1-7", continuous=False)
            assert res1["ok"] is True and res1["requeued"] is False
            assert entered_first.wait(timeout=2.0)

            res2 = runtime.start(objective="新任务-推0-8", continuous=False)
            assert res2["ok"] is True
            assert res2["requeued"] is True
            assert "已插队新指令：新任务-推0-8" in res2["message"]
            mocks["maa_runner"].cancel.assert_called()

            assert entered_second.wait(timeout=3.0)
            assert seen_objectives == ["旧任务-刷1-7", "新任务-推0-8"]

            # Explicit stop calls maa_runner.cancel(), disables enabled, persists IDLE.
            mocks["maa_runner"].cancel.reset_mock()
            stop_res = runtime.stop()
            assert stop_res["ok"] is True
            mocks["maa_runner"].cancel.assert_called_once()
            assert mocks["memory"].load_runtime_config().enabled is False
            assert mocks["memory"].load_runtime_state().phase == AutonomyPhase.IDLE
        finally:
            runtime.close()
            mocks["maa_runner"].close.assert_called()

    def test_reboot_auto_resume_restores_interrupted_objective(self, tmp_path: Path) -> None:
        mem = CoalaMemory(tmp_path / "mem")
        # Simulate persisted state left on disk right before a host/container reboot!
        mem.save_runtime_config(RuntimeConfig(enabled=True, continuous=False, default_sleep_minutes=0))
        mem.save_runtime_state(
            RuntimeState(
                active_objective="重启前正在推 0-8",
                continuous=False,
                phase=AutonomyPhase.RUNNING,
            )
        )

        resumed_event = threading.Event()
        resumed_objectives: list[str] = []
        runtime, _ = self._build_runtime(tmp_path, mem=mem)

        def fake_run_cycle(objective: str = "", **kwargs: Any) -> Any:
            from ak_v3.brain.react_agent import CycleResult

            resumed_objectives.append(objective)
            resumed_event.set()
            return CycleResult(phase=AutonomyPhase.IDLE, outcome="completed", summary="重启后推完0-8啦", event_id="ev-ok")

        runtime.agent.run_cycle = fake_run_cycle  # type: ignore[method-assign]
        try:
            assert runtime.auto_resume_if_enabled() is True
            assert resumed_event.wait(timeout=2.5)
            assert resumed_objectives == ["重启前正在推 0-8"]
        finally:
            runtime.close()

    def test_update_config_status_bridge_brief_and_vision_jpeg(self, tmp_path: Path) -> None:
        runtime, mocks = self._build_runtime(tmp_path)
        mem: CoalaMemory = mocks["memory"]
        mem.update_snapshot(current_main_stage="0-7", doctor_level=15, sanity_cur=92, sanity_max=105, lmd=120000, orundum=3600)
        mem.save_box([{"name": "能天使", "rarity": 6, "elite": 1, "level": 50}])
        mem.save_lesson("开局先放先锋", stage="0-7", topic="部署")
        mem.save_copilot("0-7", "clear", {"actions": [{"type": "Deploy"}]})

        try:
            updated = runtime.update_config({"allow_orundum_gacha": True, "inter_cycle_seconds": 3, "guard_enabled": False})
            assert updated.allow_orundum_gacha is True
            assert updated.inter_cycle_seconds == 3
            assert updated.guard_enabled is False
            mocks["guard"].set_allow_orundum_gacha.assert_called_once_with(True)
            mocks["guard"].set_enabled.assert_called_once_with(False)

            # Reject toxic 60-min sleep config!
            with pytest.raises(ValueError):
                runtime.update_config({"default_sleep_minutes": 60})

            status = runtime.get_status()
            assert isinstance(status, RuntimeStatusResponse)
            assert status.provider == "opencode-go/deepseek-v4.1-flash"
            assert status.model == "deepseek-v4.1-flash"
            assert status.device_connected is True
            assert status.maa_mode == "maacore_persistent"

            brief = runtime.get_bridge_brief()
            assert isinstance(brief, BridgeBriefResponse)
            dumped = brief.model_dump()
            assert dumped["ok"] is True
            assert dumped["autonomy_phase"] == "idle"
            assert dumped["box_count"] == 1
            assert dumped["box_top"] == ["能天使(★6 精1 Lv50)"]
            assert dumped["local_copilots_count"] == 1
            assert dumped["snapshot"]["current_main_stage"] == "0-7"
            assert len(dumped["recent_lessons"]) == 1

            # latest_vision_jpeg falls back cleanly to perception JPEG.
            assert runtime.latest_vision_jpeg() == b"\xff\xd8perc\xff\xd9"
            runtime._on_vision_frame(b"\xff\xd8live\xff\xd9")
            assert runtime.latest_vision_jpeg() == b"\xff\xd8live\xff\xd9"
        finally:
            runtime.close()

    def test_sse_subscriber_receives_events_across_threads(self, tmp_path: Path) -> None:
        runtime, _ = self._build_runtime(tmp_path)

        async def _run_sse_check() -> list[RuntimeEvent]:
            queue = runtime.subscribe_events()
            try:
                def bg_emit() -> None:
                    runtime._emit_runtime_event("thought", "正在分析 0-7 战场", {"step": 1})
                    runtime._emit_runtime_event("diary", "推图完成啦", {"step": 2})

                worker = threading.Thread(target=bg_emit)
                worker.start()
                ev1 = await asyncio.wait_for(queue.get(), timeout=2.0)
                ev2 = await asyncio.wait_for(queue.get(), timeout=2.0)
                worker.join(timeout=2.0)
                return [ev1, ev2]
            finally:
                runtime.unsubscribe_events(queue)

        try:
            received = asyncio.run(_run_sse_check())
            assert [ev.kind for ev in received] == ["thought", "diary"]
            assert received[0].summary == "正在分析 0-7 战场"
            assert len(runtime.get_recent_events(limit=10)) >= 2
        finally:
            runtime.close()

    def test_battle_continue_sleeps_zero_even_with_inter_cycle_cooldown(self, tmp_path: Path) -> None:
        from ak_v3.brain.react_agent import CycleResult

        runtime, _ = self._build_runtime(tmp_path)
        try:
            runtime.update_config({"inter_cycle_seconds": 4, "default_sleep_minutes": 5})
            assert runtime._compute_sleep_seconds(CycleResult(outcome="battle_continue", sleep_minutes=10)) == 0.0
        finally:
            runtime.close()

    def test_group_command_graceful_fifo_queue_dedup_and_auto_resume(self, tmp_path: Path) -> None:
        from ak_v3.brain.react_agent import CycleResult

        entered_main = threading.Event()
        release_main = threading.Event()
        second_main_entered = threading.Event()
        seen_objectives: list[str] = []

        runtime, mocks = self._build_runtime(tmp_path)
        mocks["ctrl"].external_maa_busy = True

        def fake_run_cycle(
            objective: str = "",
            *,
            max_steps: int = 32,
            stop_event: threading.Event | None = None,
            emit_event: Any = None,
            on_vision_frame: Any = None,
            yield_requested: Any = None,
        ) -> Any:
            seen_objectives.append(objective)
            if objective == "按主线自动推图" and len(seen_objectives) == 1:
                entered_main.set()
                release_main.wait(timeout=3.0)
                assert stop_event is not None and not stop_event.is_set()
                return CycleResult(phase=AutonomyPhase.IDLE, outcome="yielded", summary="让出")
            if objective == "按主线自动推图":
                second_main_entered.set()
                return CycleResult(phase=AutonomyPhase.IDLE, outcome="completed", summary="恢复推图")
            return CycleResult(phase=AutonomyPhase.IDLE, outcome="completed", summary="已执行群指令")

        runtime.agent.run_cycle = fake_run_cycle  # type: ignore[method-assign]
        try:
            runtime.update_config({"inter_cycle_seconds": 0})
            res0 = runtime.start(objective="按主线自动推图", continuous=True)
            assert res0["ok"] is True
            assert entered_main.wait(timeout=2.0)

            # Redundant generic push command from QQ is rejected cleanly without interrupting.
            dup_push = runtime.start(
                objective="群友自然语言指令：优先用 prts_search 和 maa_copilot 连续推进主线未通关新关。",
                continuous=True,
            )
            assert dup_push["ok"] is True and dup_push["requeued"] is False
            assert dup_push.get("already_running") is True
            mocks["maa_runner"].cancel.assert_not_called()

            # Two distinct one-shot QQ commands queue gracefully in FIFO order without cancelling MAA!
            q1 = runtime.start(objective="群友自然语言指令：去领邮箱奖励", continuous=True)
            q2 = runtime.start(objective="群友自然语言指令：扫描干员Box", continuous=True)
            assert q1["ok"] is True and q1["requeued"] is True and q1.get("graceful") is True
            assert q1.get("queued_position") == 1
            assert q2["ok"] is True and q2["requeued"] is True and q2.get("queued_position") == 2
            mocks["maa_runner"].cancel.assert_not_called()

            # Duplicate queued command is ignored cleanly.
            q1_dup = runtime.start(objective="群友自然语言指令：去领邮箱奖励", continuous=True)
            assert q1_dup["ok"] is True and q1_dup["requeued"] is False

            release_main.set()
            assert second_main_entered.wait(timeout=3.0)
            assert seen_objectives == [
                "按主线自动推图",
                "群友自然语言指令：去领邮箱奖励",
                "群友自然语言指令：扫描干员Box",
                "按主线自动推图",
            ]
        finally:
            runtime.close()

    def test_react_agent_yields_on_non_battle_boundary_but_finishes_active_battle(self, tmp_path: Path) -> None:
        from ak_v3.guard import SafetyGuard

        mem = CoalaMemory(tmp_path / "mem_yield")
        guard = SafetyGuard(tmp_path / "guard_yield.json")
        tools = MagicMock()
        tools.ui_toolkit = MagicMock()
        tools.openai_tools.return_value = []
        tools.list_skills.return_value = []
        tools.dispatch.side_effect = [
            ToolResult(ok=True, code=ErrorCode.OK, data={"marks": []}),
            ToolResult(ok=True, code=ErrorCode.OK, data={"finished": True, "summary": "ok"}),
        ]

        call_num = 0
        def fake_complete(*_a: Any, **_kw: Any) -> dict[str, Any]:
            nonlocal call_num
            call_num += 1
            name = "ui_observe" if call_num == 1 else "finish_cycle"
            args = "{}" if call_num == 1 else '{"summary":"ok"}'
            return {"choices": [{"finish_reason": "tool_calls", "message": {"content": "x", "tool_calls": [{"id": f"c{call_num}", "function": {"name": name, "arguments": args}}]}}]}

        llm = MagicMock()
        llm.complete.side_effect = fake_complete
        llm.secrets_for_redaction.return_value = ()

        agent = DafeiyuReActAgent(llm, tools, mem, guard)
        # Non-battle step 1 finishes -> yields at top of step 2 without calling LLM a 2nd time!
        res_yield = agent.run_cycle("推图", max_steps=6, yield_requested=lambda: True)
        assert res_yield.outcome == "yielded"
        assert res_yield.steps == 1
        assert llm.complete.call_count == 1

        # Active battle step -> refuses to yield mid-battle and finishes cycle cleanly after battle ends!
        llm.complete.reset_mock()
        call_num = 0
        tools.battle_engine = MagicMock()
        tools.battle_engine.ensure_paused_if_in_live_combat.side_effect = [
            {"in_battle": True, "paused": True},
            {"in_battle": False, "paused": False},
        ]
        def fake_battle_complete(*_a: Any, **_kw: Any) -> dict[str, Any]:
            nonlocal call_num
            call_num += 1
            if call_num == 1:
                name, args = "battle_deploy", '{"stage_code":"0-8","tile":[4,2],"direction":"right"}'
            elif call_num == 2:
                name, args = "battle_wait", '{"stage_code":"0-8","until_end":true}'
            else:
                name, args = "finish_cycle", '{"summary":"打完"}'
            return {"choices": [{"finish_reason": "tool_calls", "message": {"content": "x", "tool_calls": [{"id": f"b{call_num}", "function": {"name": name, "arguments": args}}]}}]}

        llm.complete.side_effect = fake_battle_complete
        tools.dispatch.side_effect = [
            ToolResult(ok=True, code=ErrorCode.OK, data={"verified": True}),
            ToolResult(ok=True, code=ErrorCode.OK, data={"stop_reason": "victory"}),
            ToolResult(ok=True, code=ErrorCode.OK, data={"finished": True, "summary": "打完"}),
        ]
        res_battle = agent.run_cycle("推图", max_steps=6, yield_requested=lambda: True)
        assert res_battle.outcome == "yielded"
        assert res_battle.steps == 2
        assert llm.complete.call_count == 2
        assert tools.battle_engine.ensure_paused_if_in_live_combat.call_count == 2

    def test_beijing_timezone_timestamps_and_daily_routine_scheduler(self, tmp_path: Path) -> None:
        from datetime import datetime
        from ak_v3.brain.react_agent import CycleResult
        from ak_v3.timeutil import local_tz, now_iso

        iso_str = now_iso()
        assert iso_str.endswith("+08:00")

        tz = local_tz()
        entered_main = threading.Event()
        release_main = threading.Event()
        resumed_main = threading.Event()
        idle_daily_done = threading.Event()
        seen_objectives: list[str] = []

        runtime, mocks = self._build_runtime(tmp_path)
        mocks["ctrl"].external_maa_busy = True

        def fake_run_cycle(
            objective: str = "",
            *,
            max_steps: int = 32,
            stop_event: threading.Event | None = None,
            emit_event: Any = None,
            on_vision_frame: Any = None,
            yield_requested: Any = None,
        ) -> Any:
            seen_objectives.append(objective)
            if objective == "自主推进主线" and len(seen_objectives) == 1:
                entered_main.set()
                release_main.wait(timeout=3.0)
                return CycleResult(phase=AutonomyPhase.IDLE, outcome="yielded", summary="让出")
            if objective == "自主推进主线":
                resumed_main.set()
                return CycleResult(phase=AutonomyPhase.IDLE, outcome="completed", summary="恢复主线")
            if objective.startswith("定时日常任务（18:00）"):
                idle_daily_done.set()
            return CycleResult(phase=AutonomyPhase.IDLE, outcome="completed", summary="日常完成")

        runtime.agent.run_cycle = fake_run_cycle  # type: ignore[method-assign]
        try:
            runtime.update_config({"inter_cycle_seconds": 0})
            ev = runtime._emit_runtime_event("system", "测试时间戳")
            assert ev.timestamp.endswith("+08:00")

            # Time validation & normalization
            norm_cfg = runtime.update_config({"daily_routine_times": "4:15, 18:00"})
            assert norm_cfg.daily_routine_times == ["04:15", "18:00"]
            with pytest.raises(ValueError):
                runtime.update_config({"daily_routine_times": ["25:99"]})

            # Does not fire outside 30-min catchup window
            assert runtime.check_daily_schedule(datetime(2026, 11, 29, 4, 14, tzinfo=tz)) is None
            assert runtime.check_daily_schedule(datetime(2026, 11, 29, 4, 46, tzinfo=tz)) is None

            # While running continuous main story, 04:15 queues gracefully WITHOUT cancelling MAA, then auto-resumes!
            runtime.start(objective="自主推进主线", continuous=True)
            assert entered_main.wait(timeout=2.0)

            assert runtime.check_daily_schedule(datetime(2026, 11, 29, 4, 20, tzinfo=tz)) == "04:15"
            mocks["maa_runner"].cancel.assert_not_called()
            # Same day re-check does not double-fire
            assert runtime.check_daily_schedule(datetime(2026, 11, 29, 4, 25, tzinfo=tz)) is None
            assert mocks["memory"].load_runtime_state().daily_routine_last_slots["04:15"] == "2026-11-29"

            release_main.set()
            assert resumed_main.wait(timeout=3.0)
            assert seen_objectives[0] == "自主推进主线"
            assert seen_objectives[1].startswith("定时日常任务（04:15）")
            assert seen_objectives[2] == "自主推进主线"

            # Next daily slot computation
            assert runtime._compute_next_daily_at(datetime(2026, 11, 29, 10, 0, tzinfo=tz)) == "今天 18:00"
            assert runtime._compute_next_daily_at(datetime(2026, 11, 29, 19, 0, tzinfo=tz)) == "明日 04:15"

            # Disabled toggle / halted guard blocks firing
            runtime.stop()
            time.sleep(0.05)
            runtime.update_config({"daily_routine_enabled": False})
            assert runtime.check_daily_schedule(datetime(2026, 11, 29, 18, 0, tzinfo=tz)) is None

            # When IDLE and enabled, 18:00 wakes once as single-shot
            runtime.update_config({"daily_routine_enabled": True})
            assert runtime.check_daily_schedule(datetime(2026, 11, 29, 18, 5, tzinfo=tz)) == "18:00"
            assert idle_daily_done.wait(timeout=2.0)
        finally:
            runtime.close()

    def test_strategic_mode_keeps_rescue_battle_continue_inside_rescue(self, tmp_path: Path) -> None:
        from ak_v3.brain.react_agent import CycleResult

        runtime, mocks = self._build_runtime(tmp_path)
        runtime.update_config({"strategic_mode": True, "inter_cycle_seconds": 0})
        seen_calls: list[dict[str, Any]] = []
        done = threading.Event()

        def fake_run_cycle(
            objective: str = "",
            *,
            max_steps: int = 32,
            mode: str = "full",
            auto_exit_on_safe_scene: bool = True,
            rescue_reason: str = "",
            **kwargs: Any,
        ) -> CycleResult:
            seen_calls.append(
                {
                    "mode": mode,
                    "auto_exit": auto_exit_on_safe_scene,
                    "rescue_reason": rescue_reason,
                }
            )
            step = len(seen_calls)
            if step == 1:
                return CycleResult(
                    phase=AutonomyPhase.IDLE,
                    outcome="need_rescue",
                    summary="需要救援处理 TR-10",
                    rescue_reason="TR-10 教学关残局",
                )
            if step == 2:
                return CycleResult(
                    phase=AutonomyPhase.IDLE,
                    outcome="battle_continue",
                    summary="战斗还在继续，已暂停准备无缝续打",
                )
            if step == 3:
                return CycleResult(
                    phase=AutonomyPhase.IDLE,
                    outcome="rescue_resolved",
                    summary="TR-10 已顺利打完",
                )
            done.set()
            runtime.stop()
            return CycleResult(
                phase=AutonomyPhase.IDLE,
                outcome="completed",
                summary="全部完成",
            )

        runtime.agent.run_cycle = fake_run_cycle  # type: ignore[method-assign]
        try:
            runtime.start(objective="推进 TR-10", continuous=True)
            assert done.wait(timeout=3.0)
            deadline = time.monotonic() + 2.0
            while runtime.get_status().busy and time.monotonic() < deadline:
                time.sleep(0.02)
            assert [c["mode"] for c in seen_calls[:4]] == ["strategic", "rescue", "rescue", "strategic"]
            assert seen_calls[1]["auto_exit"] is False
            assert seen_calls[2]["auto_exit"] is False
            assert seen_calls[2]["rescue_reason"] == "TR-10 教学关残局"

            # Verify battle_continue_streak cap (< 4): 1 initial Rescue + 4 continued Rescue cycles (5 Rescue total), then exits!
            seen_calls.clear()
            done_cap = threading.Event()

            def fake_cap_cycle(
                objective: str = "",
                *,
                mode: str = "full",
                auto_exit_on_safe_scene: bool = True,
                rescue_reason: str = "",
                **kwargs: Any,
            ) -> CycleResult:
                seen_calls.append({"mode": mode})
                if len(seen_calls) == 1:
                    return CycleResult(
                        phase=AutonomyPhase.IDLE,
                        outcome="need_rescue",
                        summary="进图救援",
                        rescue_reason="TR-10",
                    )
                if len(seen_calls) >= 6:
                    done_cap.set()
                return CycleResult(
                    phase=AutonomyPhase.IDLE,
                    outcome="battle_continue",
                    summary="战斗还在继续",
                )

            runtime.agent.run_cycle = fake_cap_cycle  # type: ignore[method-assign]
            runtime.start(objective="推进 TR-10 上限", continuous=False)
            assert done_cap.wait(timeout=3.0)
            deadline = time.monotonic() + 2.0
            while runtime.get_status().busy and time.monotonic() < deadline:
                time.sleep(0.02)
            assert [c["mode"] for c in seen_calls] == ["strategic", "rescue", "rescue", "rescue", "rescue", "rescue"]
        finally:
            runtime.close()

"""Unit tests for Stage A Batch 2 deterministic skills (fast_squad_fill & fast_levelup_operator)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from ak_v3.brain import CoalaMemory
from ak_v3.brain.tools import ToolRegistry, _MUTATING_TOOLS
from ak_v3.contracts import ErrorCode, PageSignature, PerceptionObservation, ToolResult, UIMark
from ak_v3.engines.fast_skills import FastOperatorSkills
from ak_v3.gamedata import GameDataIndex
from ak_v3.guard import DeviceLock, SafetyGuard

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SKILLS_DIR = Path(__file__).resolve().parents[1] / "skills"


def _make_obs(
    scene: str,
    *,
    marks: list[UIMark] | None = None,
    ocr_lines: list[str] | None = None,
) -> PerceptionObservation:
    return PerceptionObservation(
        timestamp=1.0,
        mode="fast",
        scene=scene,
        scene_confidence=0.95,
        marks=marks or [],
        ocr_lines=ocr_lines or [],
        signature=PageSignature(dhash="0" * 16, stable_tokens=[]),
    )


def _mark(
    idx: int,
    ui_class: str,
    box: tuple[int, int, int, int],
    text: str = "",
    *,
    dimmed: bool = False,
) -> UIMark:
    x1, y1, x2, y2 = box
    return UIMark(
        id=idx,
        kind="button",
        ui_class=ui_class,
        text=text,
        box=box,
        cx=(x1 + x2) // 2,
        cy=(y1 + y2) // 2,
        confidence=0.92,
        source="yolo_ov",
        dimmed=dimmed,
    )


def _blank_frame(gray: int = 90) -> np.ndarray:
    return np.full((720, 1280, 3), gray, dtype=np.uint8)


class TestFastSquadFill:
    def test_fast_squad_fill_happy_path_skips_cyan_badge_and_swipes_pages(self, tmp_path: Path) -> None:
        p1_frame = _blank_frame(110)
        # Put bright cyan selection badge in top-right corner of card 1 ("芬" at [100, 140, 220, 340])
        p1_frame[140:185, 186:220] = (235, 220, 40)

        p2_frame = _blank_frame(110)

        frames = [
            _blank_frame(100),  # initial SQUAD_PREP
            _blank_frame(100),  # quick-squad grid page 1 header check
            p1_frame,           # page 1 scan
            p2_frame,           # page 2 scan
            _blank_frame(100),  # returned SQUAD_PREP
        ]
        idx = {"i": 0}

        def next_frame(*args, **kwargs):
            cur = frames[min(idx["i"], len(frames) - 1)]
            idx["i"] += 1
            return cur

        card_fang = _mark(1, "operator_card", (100, 140, 220, 340))
        card_amiya = _mark(2, "operator_card", (260, 140, 380, 340))
        card_ansel = _mark(3, "operator_card", (100, 140, 220, 340))
        btn_confirm = _mark(9, "btn_confirm", (1120, 640, 1240, 700), text="确认")

        obs_seq = [
            _make_obs("SQUAD_PREP", marks=[_mark(0, "btn_quick_squad", (900, 16, 1140, 62), text="快捷编队")]),
            _make_obs("SQUAD_PREP", marks=[card_fang, card_amiya, btn_confirm], ocr_lines=["已选择 1/12"]),
            _make_obs("SQUAD_PREP", marks=[card_fang, card_amiya, btn_confirm], ocr_lines=["已选择 1/12"]),
            _make_obs("SQUAD_PREP", marks=[card_ansel, btn_confirm], ocr_lines=["已选择 2/12"]),
            _make_obs("SQUAD_PREP", marks=[_mark(10, "btn_quick_squad", (900, 16, 1140, 62), text="快捷编队")]),
        ]
        obs_idx = {"i": 0}

        def observe(frame, **kwargs):
            cur = obs_seq[min(obs_idx["i"], len(obs_seq) - 1)]
            obs_idx["i"] += 1
            return cur

        # Map crop OCR calls cleanly: page 1 -> 芬, 阿娅 (1-char miss -> 阿米娅); page 2 -> 安赛尔
        crop_results = [[{"text": "芬"}], [{"text": "阿娅"}], [{"text": "安赛尔"}]]
        ocr = MagicMock()
        ocr.detect_and_recognize.side_effect = lambda crop: crop_results.pop(0)

        ctrl = MagicMock()
        ctrl.screencap_bgr.side_effect = next_frame
        ctrl.tap.return_value = True
        ctrl.swipe.return_value = True

        skills = FastOperatorSkills(
            ctrl=ctrl,
            perception=SimpleNamespace(observe=observe),
            ocr=ocr,
            gamedata=GameDataIndex(DATA_DIR),
            guard=SafetyGuard(tmp_path / "guard.json"),
            memory=CoalaMemory(tmp_path / "mem"),
            device_lock=DeviceLock(tmp_path / "dev.lock"),
            sleep_fn=lambda _: None,
        )

        res = skills.fast_squad_fill(["芬", "阿米娅", "安赛尔"])
        assert res.ok is True
        assert res.data["already_in_squad"] == ["芬"]
        assert res.data["selected"] == ["阿米娅", "安赛尔"]
        assert res.data["missing"] == []
        assert res.data["pages_scanned"] == 2
        assert res.data["returned_to_squad_prep"] is True
        # Taps: quick_squad (1020, 39), card_amiya (320, 240), card_ansel (160, 240), btn_confirm (1180, 670)
        tapped = [(c.args[0], c.args[1]) for c in ctrl.tap.call_args_list]
        assert (160, 240) in tapped  # 安赛尔 (page 2)
        assert (320, 240) in tapped  # 阿米娅 (page 1)
        assert (1180, 670) in tapped  # 确认
        # Verify "芬" at (160, 240) was NOT tapped on page 1 (so total taps == 4, not 5)
        assert len(tapped) == 4
        assert ctrl.swipe.call_count == 1

    def test_fast_squad_fill_rejects_wrong_scene(self, tmp_path: Path) -> None:
        ctrl = MagicMock()
        ctrl.screencap_bgr.return_value = _blank_frame(100)
        skills = FastOperatorSkills(
            ctrl=ctrl,
            perception=SimpleNamespace(observe=lambda frame, **kw: _make_obs("HOME")),
            ocr=MagicMock(),
            gamedata=GameDataIndex(DATA_DIR),
            guard=SafetyGuard(tmp_path / "guard.json"),
            memory=CoalaMemory(tmp_path / "mem"),
            device_lock=DeviceLock(tmp_path / "dev.lock"),
            sleep_fn=lambda _: None,
        )
        res = skills.fast_squad_fill(["芬"])
        assert res.ok is False
        assert res.code == ErrorCode.MODAL_OBSTRUCTED
        ctrl.tap.assert_not_called()


class TestFastLevelupOperator:
    def test_early_exit_when_already_reached_target(self, tmp_path: Path) -> None:
        ctrl = MagicMock()
        ctrl.screencap_bgr.return_value = _blank_frame(100)
        maa = MagicMock()
        skills = FastOperatorSkills(
            ctrl=ctrl,
            perception=SimpleNamespace(
                observe=lambda f, **kw: _make_obs(
                    "OPERATOR_DETAIL",
                    marks=[_mark(1, "btn_levelup_entry", (900, 100, 1200, 180), text="干员培养")],
                    ocr_lines=["阿米娅", "LV 30 / 50"],
                )
            ),
            ocr=MagicMock(),
            gamedata=GameDataIndex(DATA_DIR),
            guard=SafetyGuard(tmp_path / "guard.json"),
            memory=CoalaMemory(tmp_path / "mem"),
            device_lock=DeviceLock(tmp_path / "dev.lock"),
            maa_toolkit=maa,
            sleep_fn=lambda _: None,
        )
        res = skills.fast_levelup_operator("阿米娅", target_level=25)
        assert res.ok is True
        assert res.data["skipped"] is True
        assert res.data["reason"] == "already_reached_target"
        maa.maa_navigate.assert_not_called()
        ctrl.tap.assert_not_called()

    def test_elite_cap_reached_returns_structured_failure(self, tmp_path: Path) -> None:
        ctrl = MagicMock()
        ctrl.screencap_bgr.return_value = _blank_frame(100)
        skills = FastOperatorSkills(
            ctrl=ctrl,
            perception=SimpleNamespace(
                observe=lambda f, **kw: _make_obs(
                    "OPERATOR_DETAIL",
                    marks=[_mark(1, "btn_levelup_entry", (900, 100, 1200, 180), text="干员培养")],
                    ocr_lines=["芬", "LV 45 / 45"],
                )
            ),
            ocr=MagicMock(),
            gamedata=GameDataIndex(DATA_DIR),
            guard=SafetyGuard(tmp_path / "guard.json"),
            memory=CoalaMemory(tmp_path / "mem"),
            device_lock=DeviceLock(tmp_path / "dev.lock"),
            sleep_fn=lambda _: None,
        )
        res = skills.fast_levelup_operator("芬", target_level=50)
        assert res.ok is False
        assert res.code == ErrorCode.VERIFICATION_FAILED
        assert res.data["failure_category"] == "elite_cap_reached"
        ctrl.tap.assert_not_called()

    def test_dry_run_records_dataset_without_confirm_tap(self, tmp_path: Path) -> None:
        ctrl = MagicMock()
        ctrl.screencap_bgr.return_value = _blank_frame(100)
        recorder = MagicMock()
        recorder.record_observation.return_value = "obs_001"
        slots = [
            _mark(2, "exp_card_slot", (700, 450, 780, 530)),
            _mark(3, "exp_card_slot", (830, 450, 910, 530)),
        ]
        skills = FastOperatorSkills(
            ctrl=ctrl,
            perception=SimpleNamespace(
                observe=lambda f, **kw: _make_obs(
                    "OPERATOR_LEVELUP",
                    marks=slots + [_mark(4, "btn_levelup_confirm", (1100, 620, 1220, 690), text="确认")],
                    ocr_lines=["阿米娅", "LV 10 / 50", "龙门币 18571"],
                )
            ),
            ocr=MagicMock(),
            gamedata=GameDataIndex(DATA_DIR),
            guard=SafetyGuard(tmp_path / "guard.json"),
            memory=CoalaMemory(tmp_path / "mem"),
            device_lock=DeviceLock(tmp_path / "dev.lock"),
            dataset_recorder=recorder,
            sleep_fn=lambda _: None,
        )
        res = skills.fast_levelup_operator("阿米娅", target_level=20, dry_run=True)
        assert res.ok is True
        assert res.data["dry_run"] is True
        assert res.data["recorded_dataset"] is True
        assert res.data["exp_slots_detected"] == 2
        recorder.record_observation.assert_called_once()
        ctrl.tap.assert_not_called()

    def test_blocks_originite_prompt_via_guard_halt(self, tmp_path: Path) -> None:
        ctrl = MagicMock()
        ctrl.screencap_bgr.return_value = _blank_frame(100)
        guard = SafetyGuard(tmp_path / "guard.json")

        # Originite & Credit Store "购买物品" prompts MUST NOT trigger a rogue SafetyGuard halt!
        skills_safe = FastOperatorSkills(
            ctrl=ctrl,
            perception=SimpleNamespace(
                observe=lambda f, **kw: _make_obs(
                    "OPERATOR_LEVELUP",
                    marks=[_mark(2, "exp_card_slot", (700, 450, 780, 530))],
                    ocr_lines=["消耗至纯源石补充", "购买物品", "LV 10 / 50"],
                )
            ),
            ocr=MagicMock(),
            gamedata=GameDataIndex(DATA_DIR),
            guard=guard,
            memory=CoalaMemory(tmp_path / "mem_safe"),
            device_lock=DeviceLock(tmp_path / "dev_safe.lock"),
            sleep_fn=lambda _: None,
        )
        assert skills_safe._safety_block_reason(["消耗至纯源石补充", "购买物品", "LV 10 / 50"]) == ""
        assert guard.is_halted() is False

        # Genuine anti-bot CAPTCHA screens still delegate to SafetyGuard and halt cleanly.
        skills_cap = FastOperatorSkills(
            ctrl=ctrl,
            perception=SimpleNamespace(
                observe=lambda f, **kw: _make_obs(
                    "OPERATOR_LEVELUP",
                    marks=[_mark(2, "exp_card_slot", (700, 450, 780, 530))],
                    ocr_lines=["请完成人机验证", "LV 10 / 50"],
                )
            ),
            ocr=MagicMock(),
            gamedata=GameDataIndex(DATA_DIR),
            guard=guard,
            memory=CoalaMemory(tmp_path / "mem_cap"),
            device_lock=DeviceLock(tmp_path / "dev_cap.lock"),
            sleep_fn=lambda _: None,
        )
        res = skills_cap.fast_levelup_operator("阿米娅", target_level=20)
        assert res.ok is False
        assert res.code == ErrorCode.GUARD_HALTED
        ctrl.tap.assert_not_called()

    def test_full_nav_find_feed_and_confirm_flow(self, tmp_path: Path) -> None:
        ctrl = MagicMock()
        ctrl.screencap_bgr.return_value = _blank_frame(100)
        maa = MagicMock()
        maa.maa_navigate.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"target": "operators"})

        slots = [
            _mark(10, "exp_card_slot", (700, 450, 780, 530)),
            _mark(11, "exp_card_slot", (830, 450, 910, 530)),
        ]
        confirm_btn = _mark(12, "btn_levelup_confirm", (1100, 620, 1220, 690), text="确认")

        obs_seq = [
            _make_obs("HOME"),  # pre-check triggers maa_navigate("operators")
            _make_obs("OPERATOR_LIST", marks=[_mark(1, "operator_card", (120, 140, 240, 340))]),
            _make_obs("OPERATOR_LIST", marks=[_mark(1, "operator_card", (120, 140, 240, 340))]),
            _make_obs("OPERATOR_DETAIL", marks=[_mark(2, "btn_levelup_entry", (900, 100, 1200, 180), text="干员培养")], ocr_lines=["LV 10 / 50"]),
            _make_obs("OPERATOR_LEVELUP", marks=slots + [confirm_btn], ocr_lines=["LV 10 / 50"]),
            _make_obs("OPERATOR_LEVELUP", marks=slots + [confirm_btn], ocr_lines=["LV 17 / 50"]),
            _make_obs("OPERATOR_LEVELUP", marks=slots + [confirm_btn], ocr_lines=["LV 20 / 50"]),
            _make_obs("OPERATOR_DETAIL", marks=[], ocr_lines=["LV 20 / 50"]),
        ]
        obs_idx = {"i": 0}

        def observe(frame, **kwargs):
            cur = obs_seq[min(obs_idx["i"], len(obs_seq) - 1)]
            obs_idx["i"] += 1
            return cur

        ocr = MagicMock()
        ocr.detect_and_recognize.return_value = [{"text": "阿米娅"}]

        skills = FastOperatorSkills(
            ctrl=ctrl,
            perception=SimpleNamespace(observe=observe),
            ocr=ocr,
            gamedata=GameDataIndex(DATA_DIR),
            guard=SafetyGuard(tmp_path / "guard.json"),
            memory=CoalaMemory(tmp_path / "mem"),
            device_lock=DeviceLock(tmp_path / "dev.lock"),
            maa_toolkit=maa,
            sleep_fn=lambda _: None,
        )

        res = skills.fast_levelup_operator("阿米娅", target_level=20)
        assert res.ok is True
        assert res.data["before_lv"] == 10
        assert res.data["after_lv"] == 20
        assert res.data["spent_confirm"] is True
        assert res.data["need_scan_box"] is True
        assert res.data["reason"] == "levelup_completed"
        maa.maa_navigate.assert_called_once_with(target="operators")
        tapped = [(c.args[0], c.args[1]) for c in ctrl.tap.call_args_list]
        assert (180, 240) in tapped   # operator card
        assert (1050, 140) in tapped  # btn_levelup_entry
        assert (870, 490) in tapped   # higher-tier slot (gap >= 5)
        assert (740, 490) in tapped   # lower-tier slot (gap < 5)
        assert (1160, 655) in tapped  # btn_levelup_confirm

    def test_resource_exhausted_does_not_click_confirm(self, tmp_path: Path) -> None:
        ctrl = MagicMock()
        ctrl.screencap_bgr.return_value = _blank_frame(100)
        skills = FastOperatorSkills(
            ctrl=ctrl,
            perception=SimpleNamespace(
                observe=lambda f, **kw: _make_obs(
                    "OPERATOR_LEVELUP",
                    marks=[
                        _mark(10, "exp_card_slot", (700, 450, 780, 530)),
                        _mark(11, "btn_levelup_confirm", (1100, 620, 1220, 690), text="确认"),
                    ],
                    ocr_lines=["LV 10 / 50", "龙门币不足"],
                )
            ),
            ocr=MagicMock(),
            gamedata=GameDataIndex(DATA_DIR),
            guard=SafetyGuard(tmp_path / "guard.json"),
            memory=CoalaMemory(tmp_path / "mem"),
            device_lock=DeviceLock(tmp_path / "dev.lock"),
            sleep_fn=lambda _: None,
        )
        res = skills.fast_levelup_operator("阿米娅", target_level=20)
        assert res.ok is False
        assert res.code == ErrorCode.VERIFICATION_FAILED
        assert res.data["failure_category"] == "resource_exhausted"
        assert res.data["spent_confirm"] is False
        ctrl.tap.assert_not_called()

    def test_noisy_card_name_matching_handles_icons_and_variants(self, tmp_path: Path) -> None:
        skills = FastOperatorSkills(
            ctrl=MagicMock(),
            perception=MagicMock(),
            ocr=MagicMock(),
            gamedata=GameDataIndex(DATA_DIR),
            guard=SafetyGuard(tmp_path / "guard.json"),
            memory=CoalaMemory(tmp_path / "mem"),
            device_lock=DeviceLock(tmp_path / "dev.lock"),
            sleep_fn=lambda _: None,
        )
        assert skills._match_operator_name("F+ 芬", ["芬"]) == "芬"
        assert skills._match_operator_name("* 芙蓉", ["芙蓉"]) == "芙蓉"
        assert skills._match_operator_name("0 角峰", ["角峰"]) == "角峰"
        assert skills._match_operator_name("0 安德切尔 ISLAND", ["安德切尔"]) == "安德切尔"
        assert skills._match_operator_name("傑西卡", ["杰西卡"]) == "杰西卡"

    def test_revamped_levelup_ui_switches_depleted_slot_and_returns_to_list(self, tmp_path: Path) -> None:
        import numpy as np

        frame = np.full((720, 1280, 3), 60, dtype=np.uint8)
        # Gold & Yellow slots look dimmed (low max_v across gradient); Blue & Green are bright
        frame[538:646, 56:158] = 90
        frame[538:646, 56:106] = 75
        frame[538:646, 196:298] = 85
        frame[538:646, 196:246] = 70
        frame[538:646, 336:438] = 200  # Blue active center (387, 592)
        frame[538:646, 476:578] = 205  # Green active center (527, 592)

        ctrl = MagicMock()
        ctrl.screencap_bgr.return_value = frame
        maa = MagicMock()
        confirm_mark = _mark(20, "text_ocr", (1098, 585, 1246, 624), text="提升等级")
        obs_seq = [
            _make_obs("OPERATOR_LIST", marks=[_mark(1, "operator_card", (306, 88, 444, 392), text="F+ 芬")]),
            _make_obs("OPERATOR_LIST", marks=[_mark(1, "operator_card", (306, 88, 444, 392), text="F+ 芬")]),
            _make_obs("OPERATOR_LIST", marks=[_mark(1, "operator_card", (306, 88, 444, 392), text="F+ 芬")]),
            # Verify RANK1 升级+ does NOT confuse levelup entry when btn_levelup_entry is absent
            _make_obs(
                "OPERATOR_DETAIL",
                marks=[
                    _mark(2, "btn_generic", (1150, 347, 1242, 438), text="RANK1 升级+"),
                    _mark(3, "btn_generic", (869, 89, 1257, 192), text="EXP 0/100"),
                ],
                ocr_lines=["芬", "EXP 0/100"],
            ),
            # Revamped UI classified with low-conf DEFEAT_REFUND, empty exp_marks -> fallback EXP slots
            _make_obs("DEFEAT_REFUND", marks=[confirm_mark], ocr_lines=["MAX 39", "LV 1", "EXP- 0/100"]),
            # Tap Blue once -> EXP progresses intra-level before Blue depletes
            _make_obs("DEFEAT_REFUND", marks=[confirm_mark], ocr_lines=["MAX 39", "LV 2", "EXP- 50/150"]),
            # Blue depletes -> 3 taps without change -> switch to Green
            _make_obs("DEFEAT_REFUND", marks=[confirm_mark], ocr_lines=["MAX 39", "LV 2", "EXP- 50/150"]),
            _make_obs("DEFEAT_REFUND", marks=[confirm_mark], ocr_lines=["MAX 39", "LV 2", "EXP- 50/150"]),
            _make_obs("DEFEAT_REFUND", marks=[confirm_mark], ocr_lines=["MAX 39", "LV 2", "EXP- 50/150"]),
            # Green raises level to target 10
            _make_obs("DEFEAT_REFUND", marks=[confirm_mark], ocr_lines=["MAX 39", "LV 10", "EXP- 0/500"]),
            # Post confirm + Back once to OPERATOR_DETAIL (committed LV 10 verified!) + Back to OPERATOR_LIST
            _make_obs("DEFEAT_REFUND", marks=[_mark(21, "btn_back", (6, 15, 161, 63), text="K")], ocr_lines=["MAX 39", "LV 10", "干员等级提升!"]),
            _make_obs("OPERATOR_DETAIL", marks=[_mark(22, "btn_back", (6, 15, 161, 63), text="K")], ocr_lines=["LV 10 / 40"]),
            _make_obs("OPERATOR_LIST", marks=[_mark(1, "operator_card", (306, 88, 444, 392), text="F+ 芬")]),
        ]
        idx = {"i": 0}

        def observe(_frame, **kwargs):
            cur = obs_seq[min(idx["i"], len(obs_seq) - 1)]
            idx["i"] += 1
            return cur

        ocr = MagicMock()
        ocr.detect_and_recognize.return_value = [{"text": "F+"}, {"text": "芬"}]

        skills = FastOperatorSkills(
            ctrl=ctrl,
            perception=SimpleNamespace(observe=observe),
            ocr=ocr,
            gamedata=GameDataIndex(DATA_DIR),
            guard=SafetyGuard(tmp_path / "guard.json"),
            memory=CoalaMemory(tmp_path / "mem"),
            device_lock=DeviceLock(tmp_path / "dev.lock"),
            maa_toolkit=maa,
            sleep_fn=lambda _: None,
        )
        res = skills.fast_levelup_operator("芬", target_level=10)
        assert res.ok is True
        assert res.data["before_lv"] == 1
        assert res.data["after_lv"] == 10
        assert res.data["cap"] == 39
        assert res.data["spent_confirm"] is True
        tapped = [(c.args[0], c.args[1]) for c in ctrl.tap.call_args_list]
        assert (387, 592) in tapped   # Blue slot tapped first
        assert (527, 592) in tapped   # Switched to Green slot after Blue depleted
        assert (1172, 604) in tapped  # 提升等级 confirm button
        assert (83, 39) in tapped     # Returned via btn_back to OPERATOR_LIST
        assert (1063, 140) in tapped  # Tapped EXP entry box, NOT RANK1 skill button

    def test_uncommitted_confirm_returns_verification_failed(self, tmp_path: Path) -> None:
        ctrl = MagicMock()
        ctrl.screencap_bgr.return_value = _blank_frame(100)
        obs_seq = [
            _make_obs("OPERATOR_LEVELUP", marks=[_mark(1, "exp_card_slot", (700, 450, 780, 530))], ocr_lines=["MAX 39", "LV 1", "EXP- 0/100"]),
            _make_obs("OPERATOR_LEVELUP", marks=[_mark(1, "exp_card_slot", (700, 450, 780, 530))], ocr_lines=["MAX 39", "LV 1", "EXP- 0/100"]),
            # Preview says LV 8 + 清空选择, then even after retry confirm & Back, DETAIL still shows LV 1 / 40
            _make_obs("OPERATOR_LEVELUP", marks=[_mark(2, "text_ocr", (1098, 585, 1246, 624), text="提升等级")], ocr_lines=["清空选择", "LV 8", "+400"]),
            _make_obs("DEFEAT_REFUND", marks=[_mark(3, "btn_back", (6, 15, 161, 63), text="K")], ocr_lines=["清空选择", "目标等级", "LV 8", "+400"]),
            _make_obs("DEFEAT_REFUND", marks=[_mark(3, "btn_back", (6, 15, 161, 63), text="K")], ocr_lines=["清空选择", "目标等级", "LV 8", "+400"]),
            _make_obs("OPERATOR_DETAIL", marks=[], ocr_lines=["LV 1 / 40"]),
        ]
        idx = {"i": 0}

        def observe(_f, **kw):
            cur = obs_seq[min(idx["i"], len(obs_seq) - 1)]
            idx["i"] += 1
            return cur

        skills = FastOperatorSkills(
            ctrl=ctrl,
            perception=SimpleNamespace(observe=observe),
            ocr=MagicMock(),
            gamedata=GameDataIndex(DATA_DIR),
            guard=SafetyGuard(tmp_path / "guard.json"),
            memory=CoalaMemory(tmp_path / "mem"),
            device_lock=DeviceLock(tmp_path / "dev.lock"),
            sleep_fn=lambda _: None,
        )
        res = skills.fast_levelup_operator("芬", target_level=8)
        assert res.ok is False
        assert res.code == ErrorCode.VERIFICATION_FAILED
        assert res.data["reason"] == "confirm_did_not_commit"

    def test_delayed_15fps_transitions_wait_for_detail_and_levelup_and_parse_entry_lv(self, tmp_path: Path) -> None:
        frame = np.full((720, 1280, 3), 60, dtype=np.uint8)
        frame[538:646, 56:158] = 90
        frame[538:646, 196:298] = 85
        frame[538:646, 336:438] = 200
        frame[538:646, 476:578] = 205

        ctrl = MagicMock()
        ctrl.screencap_bgr.return_value = frame
        card_mark = _mark(1, "operator_card", (306, 88, 444, 392), text="F+ 芬")
        entry_mark = _mark(2, "btn_levelup_entry", (871, 89, 1257, 192), text="EXP-49/100")
        confirm_mark = _mark(20, "btn_claim_all", (1068, 577, 1272, 631), text="提升等级")
        detail_after_mark = _mark(22, "btn_levelup_entry", (869, 88, 1253, 192), text="LV 10 49/151 + 140")

        obs_seq = [
            _make_obs("OPERATOR_LIST", marks=[card_mark]),  # pre-check
            _make_obs("OPERATOR_LIST", marks=[card_mark]),  # inside lock
            _make_obs("OPERATOR_LIST", marks=[card_mark]),  # scan_operator_cards
            _make_obs("OPERATOR_LIST", marks=[card_mark]),  # first obs after card tap still slow at 15fps
            _make_obs("DEFEAT_REFUND", marks=[entry_mark], ocr_lines=["EXP-49/100", "信赖值"]),  # misclassified detail
            _make_obs("DEFEAT_REFUND", marks=[entry_mark], ocr_lines=["EXP-49/100", "信赖值"]),  # slow detail -> levelup
            _make_obs("DEFEAT_REFUND", marks=[confirm_mark], ocr_lines=["MAX 39", "LV 1", "EXP-", "0/100"]),
            _make_obs("POPUP_MODAL", marks=[confirm_mark], ocr_lines=["清空选择", "MAX 39", "LV 10", "EXP-", "49/151"]),
            _make_obs("POPUP_MODAL", marks=[confirm_mark, _mark(21, "btn_back", (6, 15, 161, 63), text="K")], ocr_lines=["干员等级提升!", "MAX 39", "LV 10", "EXP-", "49/151"]),
            _make_obs("OPERATOR_DETAIL", marks=[detail_after_mark], ocr_lines=["LV", "10", "49/151"]),
            _make_obs("OPERATOR_LIST", marks=[card_mark]),
        ]
        idx = {"i": 0}

        def observe(_f, **kw):
            cur = obs_seq[min(idx["i"], len(obs_seq) - 1)]
            idx["i"] += 1
            return cur

        ocr = MagicMock()
        ocr.detect_and_recognize.return_value = [{"text": "芬"}]

        skills = FastOperatorSkills(
            ctrl=ctrl,
            perception=SimpleNamespace(observe=observe),
            ocr=ocr,
            gamedata=GameDataIndex(DATA_DIR),
            guard=SafetyGuard(tmp_path / "guard.json"),
            memory=CoalaMemory(tmp_path / "mem"),
            device_lock=DeviceLock(tmp_path / "dev.lock"),
            sleep_fn=lambda _: None,
        )
        res = skills.fast_levelup_operator("芬", target_level=10)
        assert res.ok is True
        assert res.data["before_lv"] == 1
        assert res.data["after_lv"] == 10
        assert res.data["cap"] == 39

    def test_failed_levelup_entry_returns_nav_failed_not_resource_exhausted(self, tmp_path: Path) -> None:
        ctrl = MagicMock()
        ctrl.screencap_bgr.return_value = _blank_frame(100)
        card_mark = _mark(1, "operator_card", (306, 88, 444, 392), text="F+ 芬")
        entry_mark = _mark(2, "btn_levelup_entry", (871, 89, 1257, 192), text="0100 + 140")
        obs_seq = [
            _make_obs("OPERATOR_LIST", marks=[card_mark]),
            _make_obs("OPERATOR_LIST", marks=[card_mark]),
            _make_obs("OPERATOR_LIST", marks=[card_mark]),
            _make_obs("OPERATOR_DETAIL", marks=[entry_mark], ocr_lines=["芬", "信赖值"]),
        ] + [
            _make_obs("OPERATOR_DETAIL", marks=[entry_mark], ocr_lines=["芬", "信赖值"])
            for _ in range(7)
        ] + [
            _make_obs("OPERATOR_LIST", marks=[card_mark]),
        ]
        idx = {"i": 0}

        def observe(_f, **kw):
            cur = obs_seq[min(idx["i"], len(obs_seq) - 1)]
            idx["i"] += 1
            return cur

        ocr = MagicMock()
        ocr.detect_and_recognize.return_value = [{"text": "芬"}]

        skills = FastOperatorSkills(
            ctrl=ctrl,
            perception=SimpleNamespace(observe=observe),
            ocr=ocr,
            gamedata=GameDataIndex(DATA_DIR),
            guard=SafetyGuard(tmp_path / "guard.json"),
            memory=CoalaMemory(tmp_path / "mem"),
            device_lock=DeviceLock(tmp_path / "dev.lock"),
            sleep_fn=lambda _: None,
        )
        res = skills.fast_levelup_operator("芬", target_level=10)
        assert res.ok is False
        assert res.code == ErrorCode.MODAL_OBSTRUCTED
        assert res.data["failure_category"] == "nav_failed"
        assert res.data["reason"] == "failed_to_enter_levelup_ui"

    def test_levelup_confirm_ignores_hallucinated_btn_confirm_and_taps_upgrade(self, tmp_path: Path) -> None:
        frame = np.full((720, 1280, 3), 60, dtype=np.uint8)
        frame[538:646, 56:158] = 90
        frame[538:646, 196:298] = 85
        frame[538:646, 336:438] = 90
        frame[538:646, 476:578] = 205  # Green active center (527, 592)

        ctrl = MagicMock()
        ctrl.screencap_bgr.return_value = frame
        hallucinated = _mark(10, "btn_confirm", (895, 468, 951, 550), text="确认/确定")
        real_confirm = _mark(11, "btn_claim_all", (1068, 577, 1272, 631), text="提升等级")
        obs_seq = [
            _make_obs("DEFEAT_REFUND", marks=[hallucinated, real_confirm], ocr_lines=["MAX 32", "LV 1", "EXP- 0/100"]),
            _make_obs("DEFEAT_REFUND", marks=[hallucinated, real_confirm], ocr_lines=["MAX 32", "LV 1", "EXP- 0/100"]),
            _make_obs("DEFEAT_REFUND", marks=[hallucinated, real_confirm], ocr_lines=["清空选择", "MAX 32", "LV 10", "+1400"]),
            _make_obs("POPUP_MODAL", marks=[_mark(12, "btn_back", (6, 15, 161, 63), text="K")], ocr_lines=["干员等级提升!", "MAX 32", "LV 10"]),
            _make_obs("OPERATOR_DETAIL", marks=[_mark(13, "btn_levelup_entry", (869, 88, 1253, 192), text="LV 10 124/236 + 140")], ocr_lines=["LV", "10"]),
        ]
        idx = {"i": 0}

        def observe(_f, **kw):
            cur = obs_seq[min(idx["i"], len(obs_seq) - 1)]
            idx["i"] += 1
            return cur

        skills = FastOperatorSkills(
            ctrl=ctrl,
            perception=SimpleNamespace(observe=observe),
            ocr=MagicMock(),
            gamedata=GameDataIndex(DATA_DIR),
            guard=SafetyGuard(tmp_path / "guard.json"),
            memory=CoalaMemory(tmp_path / "mem"),
            device_lock=DeviceLock(tmp_path / "dev.lock"),
            sleep_fn=lambda _: None,
        )
        res = skills.fast_levelup_operator("翎羽", target_level=10)
        assert res.ok is True
        assert res.data["after_lv"] == 10
        tapped = [(c.args[0], c.args[1]) for c in ctrl.tap.call_args_list]
        assert (1170, 604) in tapped
        assert (923, 509) not in tapped

    def test_scan_operator_cards_scans_left_when_operator_offscreen_left(self, tmp_path: Path) -> None:
        ctrl = MagicMock()
        ctrl.screencap_bgr.return_value = _blank_frame(100)
        ctrl.tap.return_value = True
        ctrl.swipe.return_value = True

        card1 = _mark(1, "operator_card", (100, 140, 220, 340))
        card2 = _mark(2, "operator_card", (260, 140, 380, 340))
        obs_seq = [
            _make_obs("OPERATOR_LIST", marks=[card1, card2]),  # right page 0
            _make_obs("OPERATOR_LIST", marks=[card1, card2]),  # right wall (same sig)
            _make_obs("OPERATOR_LIST", marks=[card1, card2]),  # after swipe left -> reveals 杰西卡
        ]
        idx = {"i": 0}

        def observe(_f, **kw):
            cur = obs_seq[min(idx["i"], len(obs_seq) - 1)]
            idx["i"] += 1
            return cur

        crop_results = [
            [{"text": "芬"}], [{"text": "翎羽"}],
            [{"text": "芬"}], [{"text": "翎羽"}],
            [{"text": "暗索"}], [{"text": "杰西卡"}],
        ]
        ocr = MagicMock()
        ocr.detect_and_recognize.side_effect = lambda crop: crop_results.pop(0)

        skills = FastOperatorSkills(
            ctrl=ctrl,
            perception=SimpleNamespace(observe=observe),
            ocr=ocr,
            gamedata=GameDataIndex(DATA_DIR),
            guard=SafetyGuard(tmp_path / "guard.json"),
            memory=CoalaMemory(tmp_path / "mem"),
            device_lock=DeviceLock(tmp_path / "dev.lock"),
            sleep_fn=lambda _: None,
        )
        res = skills._scan_operator_cards(
            ["杰西卡"],
            skip_selected_badge=False,
            stop_on_first_hit=True,
            max_pages=5,
        )
        assert res["selected"] == ["杰西卡"]
        assert res["missing"] == []
        swipes = [(c.args[0], c.args[2]) for c in ctrl.swipe.call_args_list]
        assert (980, 320) in swipes  # swiped right first
        assert (320, 980) in swipes  # then swiped left to find 杰西卡


class TestToolRegistryWiring:
    def test_registry_exposes_and_guards_fast_skills(self, tmp_path: Path) -> None:
        assert "fast_squad_fill" in _MUTATING_TOOLS
        assert "fast_levelup_operator" in _MUTATING_TOOLS

        fast_skills = MagicMock()
        fast_skills.fast_squad_fill.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"selected": ["芬"]})
        fast_skills.fast_levelup_operator.return_value = ToolResult(ok=True, code=ErrorCode.OK, data={"after_lv": 20})

        guard = MagicMock()
        guard.is_halted.return_value = False
        guard.status.return_value = SimpleNamespace(halt_reason="")

        registry = ToolRegistry(
            ui_toolkit=MagicMock(),
            battle_engine=MagicMock(),
            maa_toolkit=MagicMock(),
            gamedata=GameDataIndex(DATA_DIR),
            memory=CoalaMemory(tmp_path / "mem"),
            guard=guard,
            skills_dir=SKILLS_DIR,
            fast_skills=fast_skills,
        )
        schema_names = {item["function"]["name"] for item in registry.openai_tools()}
        assert "fast_squad_fill" in schema_names
        assert "fast_levelup_operator" in schema_names

        assert registry.dispatch("fast_squad_fill", {"operator_names": ["芬"], "clear_first": True}).ok is True
        fast_skills.fast_squad_fill.assert_called_once_with(operator_names=["芬"], clear_first=True)

        assert registry.dispatch("fast_levelup_operator", {"operator_name": "阿米娅", "target_level": 20, "dry_run": True}).ok is True
        fast_skills.fast_levelup_operator.assert_called_once_with(operator_name="阿米娅", target_level=20, dry_run=True)

        guard.is_halted.return_value = True
        guard.status.return_value = SimpleNamespace(halt_reason="已触发停机")
        blocked = registry.dispatch("fast_levelup_operator", {"operator_name": "阿米娅", "target_level": 20})
        assert blocked.ok is False
        assert blocked.code == ErrorCode.GUARD_HALTED


def test_leveling_rechecks_operator_after_device_lock(tmp_path: Path) -> None:
    ctrl = MagicMock()
    ctrl.screencap_bgr.return_value = _blank_frame()
    perception = MagicMock()
    perception.observe.side_effect = [
        _make_obs("OPERATOR_DETAIL", ocr_lines=["玫兰莎", "LV 1/40"]),
        _make_obs("OPERATOR_DETAIL", ocr_lines=["芬", "LV 1/40"]),
    ]
    skills = FastOperatorSkills(
        ctrl=ctrl,
        perception=perception,
        ocr=MagicMock(),
        memory=CoalaMemory(tmp_path / "mem"),
        gamedata=GameDataIndex(DATA_DIR),
        guard=SafetyGuard(tmp_path / "guard.json"),
        device_lock=DeviceLock(tmp_path / "device.lock"),
    )
    result = skills.fast_levelup_operator("玫兰莎", 20)
    assert result.code == ErrorCode.VERIFICATION_FAILED
    assert "不匹配" in result.error
    ctrl.tap.assert_not_called()

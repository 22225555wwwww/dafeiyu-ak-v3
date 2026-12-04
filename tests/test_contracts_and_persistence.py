"""Unit tests for contracts, crash-safe persistence, DeviceLock, SafetyGuard, and GameDataIndex."""

from __future__ import annotations

import fcntl
import json
import math
from pathlib import Path
import stat
import threading
import time

import numpy as np
import pytest

from ak_v3.contracts import (
    ErrorCode,
    GuardStatus,
    SafetyGuardProtocol,
    StageMapGeometry,
)
from ak_v3.gamedata import GameDataIndex, project_tile, strip_rich_text
from ak_v3.guard import DeviceLock, DeviceLockedError, SafetyGuard, is_login_or_auth_screen
from ak_v3.persistence import (
    append_jsonl_safe,
    atomic_write_bytes,
    atomic_write_json,
    read_json_safe,
    read_jsonl_safe,
    sweep_orphan_temps,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
TILE_POS_FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "tile_pos"


# ============================================================================
# Persistence tests
# ============================================================================


def test_atomic_write_bytes_permissions_and_backup(tmp_path: Path) -> None:
    target = tmp_path / "state.bin"
    atomic_write_bytes(target, b"version-1")
    assert target.read_bytes() == b"version-1"
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
    assert not target.with_name("state.bin.bak").exists()

    atomic_write_bytes(target, b"version-2")
    assert target.read_bytes() == b"version-2"
    bak = target.with_name("state.bin.bak")
    assert bak.read_bytes() == b"version-1"
    assert stat.S_IMODE(bak.stat().st_mode) == 0o644
    assert list(tmp_path.glob("*.tmp")) == []


def test_read_json_safe_recovers_from_bak_and_quarantines_corrupt(tmp_path: Path) -> None:
    path = tmp_path / "runtime_state.json"
    atomic_write_json(path, {"phase": "running", "objective": "推进主线 0-7"})
    atomic_write_json(path, {"phase": "running", "objective": "推进主线 0-8"})

    # Simulate host power-loss truncation on the primary file.
    path.write_text('{"phase": "runn', encoding="utf-8")

    recovered = read_json_safe(path, default={"phase": "idle"})
    assert recovered == {"phase": "running", "objective": "推进主线 0-7"}

    quarantined = list(tmp_path.glob("runtime_state.json.corrupt.*"))
    assert len(quarantined) == 1
    assert not path.exists()

    # Subsequent write after corruption must not clobber valid backup.
    path.write_text("", encoding="utf-8")
    recovered_again = read_json_safe(path, default={})
    assert recovered_again == {"phase": "running", "objective": "推进主线 0-7"}

    # Corrupt primary without existing .bak must NOT be saved into .bak on overwrite.
    corrupt_only = tmp_path / "fresh.json"
    corrupt_only.write_text("{corrupt", encoding="utf-8")
    atomic_write_json(corrupt_only, {"ok": True})
    assert read_json_safe(corrupt_only) == {"ok": True}
    assert not corrupt_only.with_name("fresh.json.bak").exists()


def test_read_json_safe_returns_isolated_default_copy(tmp_path: Path) -> None:
    default = {"items": []}
    res1 = read_json_safe(tmp_path / "missing.json", default=default)
    res1["items"].append("x")
    res2 = read_json_safe(tmp_path / "missing.json", default=default)
    assert res2 == {"items": []}


def test_sweep_orphan_temps_cleans_only_temp_files(tmp_path: Path) -> None:
    nested = tmp_path / "copilots"
    nested.mkdir()
    keep_json = tmp_path / "state.json"
    keep_bak = tmp_path / "state.json.bak"
    keep_jsonl = nested / "diary.jsonl"
    orphan1 = tmp_path / ".state.json.abc.tmp"
    orphan2 = tmp_path / "tmp98765"
    orphan3 = nested / "stage.tmp"

    for p in (keep_json, keep_bak, keep_jsonl, orphan1, orphan2, orphan3):
        p.write_text("x", encoding="utf-8")

    removed = sweep_orphan_temps(tmp_path)
    assert removed == 3
    assert keep_json.exists()
    assert keep_bak.exists()
    assert keep_jsonl.exists()
    assert not orphan1.exists()
    assert not orphan2.exists()
    assert not orphan3.exists()


def test_jsonl_safe_append_and_corrupt_line_skipping(tmp_path: Path) -> None:
    path = tmp_path / "lessons.jsonl"
    append_jsonl_safe(path, {"stage": "0-7", "lesson": "高台先放医疗"})
    append_jsonl_safe(path, {"stage": "TR-6", "lesson": "群攻术师覆盖中路"})
    assert stat.S_IMODE(path.stat().st_mode) == 0o644

    # Inject corrupt JSON, non-dict JSON, and truncated invalid UTF-8 bytes.
    with path.open("ab") as handle:
        handle.write(b"{broken json\n")
        handle.write(b"[1, 2, 3]\n")
        handle.write(b"\xff\xfe\xfd\n")

    append_jsonl_safe(path, {"stage": "0-8", "lesson": "最后一条有效记录"})

    all_rows = read_jsonl_safe(path)
    assert len(all_rows) == 3
    assert [r["stage"] for r in all_rows] == ["0-7", "TR-6", "0-8"]
    assert read_jsonl_safe(path, limit=2) == all_rows[-2:]
    assert read_jsonl_safe(path, limit=0) == []


# ============================================================================
# DeviceLock & SafetyGuard tests
# ============================================================================


def test_device_lock_thread_concurrency_and_timeout(tmp_path: Path) -> None:
    lock = DeviceLock(tmp_path / "device.lock")
    entered = threading.Event()
    release = threading.Event()
    contender_error: list[Exception] = []

    def _holder() -> None:
        with lock.acquire(timeout_s=1.0, owner="holder"):
            assert lock.held_by_current_thread()
            entered.set()
            release.wait(timeout=2.0)

    t = threading.Thread(target=_holder)
    t.start()
    assert entered.wait(timeout=1.0)
    assert not lock.held_by_current_thread()

    t0 = time.monotonic()
    with pytest.raises(DeviceLockedError) as exc_info:
        with lock.acquire(timeout_s=0.12, owner="contender"):
            pass
    elapsed = time.monotonic() - t0
    assert exc_info.value.code == ErrorCode.DEVICE_BUSY
    assert elapsed >= 0.08

    release.set()
    t.join(timeout=2.0)

    # Once released, lock acquisition succeeds cleanly.
    with lock.acquire(timeout_s=0.5, owner="after-release"):
        assert lock.held_by_current_thread()
        # Same-thread nested acquire() remains strictly non-reentrant.
        with pytest.raises(DeviceLockedError):
            with lock.acquire(timeout_s=0.0, owner="nested"):
                pass
    assert not lock.held_by_current_thread()
    assert not contender_error


def test_device_lock_flock_process_contention_and_validation(tmp_path: Path) -> None:
    lock_path = tmp_path / "proc.lock"
    lock = DeviceLock(lock_path)

    with pytest.raises(ValueError):
        with lock.acquire(timeout_s=-1.0):
            pass
    with pytest.raises(ValueError):
        with lock.acquire(timeout_s=float("inf")):
            pass

    # Simulate another process holding flock on an independent file descriptor.
    with lock_path.open("a+b") as external_fd:
        fcntl.flock(external_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with pytest.raises(DeviceLockedError):
                with lock.acquire(timeout_s=0.08, owner="blocked-by-flock"):
                    pass
        finally:
            fcntl.flock(external_fd.fileno(), fcntl.LOCK_UN)


def test_safety_guard_protocol_and_zero_ocr_balance_halt(tmp_path: Path) -> None:
    guard = SafetyGuard(tmp_path / "guard.json")
    assert isinstance(guard, SafetyGuardProtocol)
    # HARD INVARIANT: ZERO numeric OCR balance-delta auto-halting methods!
    assert not hasattr(guard, "reconcile")
    assert not hasattr(guard, "snapshot_currency")
    assert guard.status() == GuardStatus()
    assert not guard.is_halted()


@pytest.mark.parametrize(
    ("text", "expected_category"),
    [
        ("充值", "payment"),
        ("首充双倍", "payment"),
        ("购买月卡", "payment"),
        ("采购中心 - 组合礼包", "payment"),
        ("确认支付", "payment"),
        ("登录", "auth"),
        ("请输入验证码", "auth"),
        ("短信验证", "auth"),
        ("实名认证", "auth"),
        ("防沉迷系统", "auth"),
        ("人脸识别", "auth"),
        ("扫码登录", "auth"),
        ("账号异常", "auth"),
    ],
)
def test_safety_guard_semantic_blocklist(tmp_path: Path, text: str, expected_category: str) -> None:
    guard = SafetyGuard(tmp_path / "guard.json")
    guard.set_enabled(True)
    screen_res = guard.check_screen_safety(["主界面", text])
    assert not screen_res.safe
    assert screen_res.category == expected_category

    action_res = guard.check_action_safety(text)
    assert not action_res.safe
    assert action_res.category == expected_category


def test_safety_guard_multiline_store_bundle_blocked(tmp_path: Path) -> None:
    guard = SafetyGuard(tmp_path / "guard.json")
    guard.set_enabled(True)
    res = guard.check_screen_safety(["采购中心", "组合包", "新手寻访礼包"])
    assert not res.safe
    assert res.category == "payment"


def test_safety_guard_gacha_authorization_and_free_pull(tmp_path: Path) -> None:
    guard = SafetyGuard(tmp_path / "guard.json")
    # Default disabled mode does not block in-game gacha.
    assert guard.status().enabled is False
    assert guard.check_action_safety("寻访十次").safe

    # When explicitly enabled, gacha requires authorization (except free pulls).
    guard.set_enabled(True)
    for gacha_text in ("寻访一次", "寻访十次", "十连寻访", "单抽"):
        blocked = guard.check_action_safety(gacha_text)
        assert not blocked.safe
        assert blocked.category == "gacha"

        allowed_override = guard.check_action_safety(gacha_text, allow_orundum_gacha=True)
        assert allowed_override.safe

    # Free pulls are always allowed even when allow_orundum_gacha=False.
    assert guard.check_action_safety("免费寻访一次").safe
    assert guard.check_action_safety("每日免费单抽").safe
    assert guard.check_action_safety("Free Headhunt x1").safe

    # Persisting allow_orundum_gacha=True survives reload.
    guard.set_allow_orundum_gacha(True)
    reloaded = SafetyGuard(tmp_path / "guard.json")
    assert reloaded.status().allow_orundum_gacha is True
    assert reloaded.check_action_safety("寻访十次").safe


def test_safety_guard_benign_arknights_texts_and_halt_persistence(tmp_path: Path) -> None:
    guard = SafetyGuard(tmp_path / "guard.json")
    assert guard.status().enabled is False
    guard.set_enabled(True)

    benign = ["源石技艺", "源石虫", "累计登录奖励", "开始行动", "TR-6", "合成玉 18000", "至纯源石 12"]
    # Viewing normal combat/lobby text (even currency numbers!) is completely safe.
    assert guard.check_screen_safety(benign).safe
    assert guard.check_action_safety("源石技艺").safe
    assert guard.check_action_safety("累计登录奖励").safe
    # Originite Prime & generic in-game "购买"/"确认购买" are renewable/in-game resources, NOT cash blocks.
    for ingame_text in ("购买物品", "确认购买", "购买源石", "确认使用至纯源石", "消耗源石恢复理智", "源石兑换合成玉"):
        assert guard.check_screen_safety(["主界面", ingame_text]).safe
        assert guard.check_action_safety(ingame_text).safe
    assert is_login_or_auth_screen(["累计登录7天领奖"]) == (False, "")
    assert is_login_or_auth_screen(["账号登录", "获取短信验证"])[0] is True

    # Halt & reset persistence.
    halted = guard.halt("检测到实名认证弹窗")
    assert halted.halted is True
    assert halted.halted_at != ""
    reloaded = SafetyGuard(tmp_path / "guard.json")
    assert reloaded.is_halted() is True
    assert not reloaded.check_action_safety("开始行动").safe

    reloaded.reset()
    assert not reloaded.is_halted()
    assert reloaded.check_action_safety("开始行动").safe

    # Home lobby passive ads (月卡/首充/米米子的照片集) must NOT halt check_screen_safety,
    # while real checkout terms STILL halt on Home lobby when guard is enabled.
    home_texts = [
        "大肥鱼", "终端", "当前 0-11 突围", "编队", "干员", "采购中心",
        "公开招募", "干员寻访", "任务", "基建", "仓库", "好友", "档案",
        "BREAKING NEWS", "米米子的照片集", "月卡", "首充双倍",
    ]
    assert guard.check_screen_safety(home_texts).safe
    assert not guard.check_screen_safety([*home_texts, "微信支付"]).safe
    assert not guard.check_screen_safety([*home_texts, "购买月卡"]).safe
    assert not guard.check_action_safety("月卡").safe
    assert not guard.check_action_safety("首充").safe

    # Roguelike 源石锭, Closure's 源石碎片, and benign event login text must NOT false-halt.
    assert guard.check_screen_safety(["集成战略", "消耗源石锭购买藏品", "七日登录领取好礼"]).safe
    assert guard.check_screen_safety(["基建", "在后期可以制造源石碎片换取合成玉。"]).safe
    assert guard.check_action_safety("消耗源石锭").safe

    # Friends / Support Select / Credit Store benign screens must NOT false-halt even when guard_enabled=True.
    assert guard.check_screen_safety(["好友列表", "上次登录 3小时前", "2小时前登录", "今日登录"]).safe
    assert guard.check_screen_safety(["采购中心", "信用交易所", "月卡", "礼包", "信用 300", "购买物品"]).safe
    assert not guard.check_screen_safety(["采购中心", "信用交易所", "确认支付"]).safe

    # Disabling SafetyGuard (the default) clears any prior halt and only keeps genuine anti-bot CAPTCHA pauses.
    guard.halt("检测到充值")
    assert guard.is_halted() is True
    off_status = guard.set_enabled(False)
    assert off_status.enabled is False and off_status.halted is False
    assert SafetyGuard(tmp_path / "guard.json").status().enabled is False
    for text in ("充值", "首充", "月卡", "购买物品", "购买源石", "至纯源石", "寻访十次", "账号登录", "确认支付", "微信支付"):
        assert guard.check_screen_safety(["任意页面", text]).safe
        assert guard.check_action_safety(text).safe
    for cap in ("请输入图形验证码", "人机验证", "Cloudflare captcha"):
        res_cap = guard.check_screen_safety([cap])
        assert not res_cap.safe and res_cap.category == "auth"
        assert not guard.check_action_safety(cap).safe


# ============================================================================
# GameDataIndex & Dual-Camera Arknights-Tile-Pos tests
# ============================================================================


def test_gamedata_lookup_brief_and_next_main_stage() -> None:
    index = GameDataIndex(DATA_DIR, TILE_POS_FIXTURE_DIR)

    op = index.lookup_operator("芬")
    assert op is not None
    assert op["profession"] == "先锋"

    stage = index.lookup_stage("tr_06")
    assert stage is not None
    assert stage["code"] == "TR-6"
    assert stage["is_tutorial"] is True

    enemy = index.lookup_enemy("源石虫")
    assert enemy is not None

    assert index.resolve_stage_code("obt/main/level_main_00-07") == "0-7"
    assert index.resolve_stage_code("TR-6") == "TR-6"

    # Rich-text tags must be cleanly stripped.
    brief = index.format_brief("operator", "芬")
    assert "<@ba" not in brief
    assert "</>" not in brief
    assert "芬" in brief
    assert strip_rich_text("造成<@ba.vup>200%</>伤害<@ba.vu") == "造成200%伤害"

    nxt = index.next_main_stage(["0-1", "TR-1", "0-2", "TR-2", "0-3", "TR-3", "0-4", "TR-4", "0-5", "0-6", "TR-5", "0-7"])
    assert nxt is not None
    assert nxt["code"] == "TR-6"

    nxt_no_tut = index.next_main_stage(
        ["0-1", "0-2", "0-3", "0-4", "0-5", "0-6", "0-7"],
        include_tutorials=False,
    )
    assert nxt_no_tut is not None
    assert nxt_no_tut["code"] == "0-8"


def test_gamedata_dual_camera_real_fixtures_tr6_and_0_7() -> None:
    index = GameDataIndex(DATA_DIR, TILE_POS_FIXTURE_DIR)

    # Verify independent TileCalc2.hpp 4x4 matrix math matches project_tile for BOTH views:
    # side=False (yaw=0°, pitch=30°) for view[0] and side=True (yaw=10°, pitch=30°) for view[1]!
    pitch = math.radians(30.0)
    fov_tan = math.tan(math.radians(20.0))
    ratio = 720.0 / 1280.0
    mx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(pitch), -math.sin(pitch)],
            [0.0, -math.sin(pitch), -math.cos(pitch)],
        ]
    )

    tr6 = index.get_stage_geometry("TR-6")
    assert isinstance(tr6, StageMapGeometry)
    assert tr6.stage_code == "TR-6"
    assert (tr6.width, tr6.height) == (9, 7)

    for key in ("4,1", "4,3", "7,5"):
        tile = tr6.tiles[key]
        for expected_xy, cam, side in ((tile.view0, tr6.view0_cam, False), (tile.view1, tr6.view1_cam, True)):
            yaw = math.radians(10.0 if side else 0.0)
            my = np.array(
                [
                    [math.cos(yaw), 0.0, math.sin(yaw)],
                    [0.0, 1.0, 0.0],
                    [-math.sin(yaw), 0.0, math.cos(yaw)],
                ]
            )
            world = np.array([tile.col - (tr6.width - 1) / 2.0, (tr6.height - 1) / 2.0 - tile.row, -0.4 * tile.height_type])
            cx, cy, cz = mx @ (my @ (world - np.array(cam)))
            depth = -cz
            px = ((ratio / fov_tan) * cx / depth + 1.0) / 2.0 * 1280.0
            py = (1.0 - ((1.0 / fov_tan) * cy / depth + 1.0) / 2.0) * 720.0
            ref = (
                int(math.copysign(math.floor(abs(px) + 0.5), px)),
                int(math.copysign(math.floor(abs(py) + 0.5), py)),
            )
            assert expected_xy == ref
            assert project_tile(tile.col, tile.row, tr6.width, tr6.height, tile.height_type, cam, side=side) == ref

    # Verify positive rightward camera shift on view[1] (side=True 10° yaw) for TR-6 & 0-7!
    tr6_center_right_dx = [
        t.view1[0] - t.view0[0]
        for t in tr6.tiles.values()
        if t.buildable_type > 0 and t.col >= tr6.width // 2
    ]
    assert min(tr6_center_right_dx) == 61
    assert max(tr6_center_right_dx) == 95
    assert tr6.tiles["4,1"].view0 == (640, 136) and tr6.tiles["4,1"].view1 == (717, 156)
    assert tr6.tiles["4,3"].view0 == (640, 329) and tr6.tiles["4,3"].view1 == (729, 332)
    assert tr6.tiles["7,5"].view0 == (1021, 518) and tr6.tiles["7,5"].view1 == (1091, 477)
    assert tr6.tiles["0,0"].role == "forbidden"
    assert tr6.tiles["0,3"].role == "end"
    assert tr6.tiles["8,3"].role == "start"
    assert tr6.tiles["4,3"].role == "melee"
    assert tr6.tiles["4,1"].role == "ranged"

    # Verify 0-7 fixture dual-camera rightward shift as well.
    s07 = index.get_stage_geometry("0-7")
    assert isinstance(s07, StageMapGeometry)
    assert s07.stage_code == "0-7"
    assert (s07.width, s07.height) == (10, 7)
    s07_center_right_dx = [
        t.view1[0] - t.view0[0]
        for t in s07.tiles.values()
        if t.buildable_type > 0 and t.col >= s07.width // 2
    ]
    assert min(s07_center_right_dx) == 67
    assert max(s07_center_right_dx) == 93

    # Verify synthetic 0-8 TileCalc2 exact side=True (yaw=10°) live-calibrated coordinates!
    v0_08 = (0.0, -4.81, -7.76)
    v1_08 = (0.5975098586953793, -5.31, -8.642108163374733)
    assert project_tile(6, 3, 8, 7, 0, v1_08, side=True) == (983, 308)
    assert project_tile(6, 4, 8, 7, 1, v1_08, side=True) == (1007, 378)
    assert project_tile(1, 3, 8, 7, 0, v1_08, side=True) == (494, 353)
    assert project_tile(2, 3, 8, 7, 0, v1_08, side=True) == (586, 345)
    assert project_tile(6, 3, 8, 7, 0, v0_08, side=False) == (911, 329)


def test_gamedata_rejects_missing_view1_and_path_traversal(tmp_path: Path) -> None:
    tile_dir = tmp_path / "tile_pos"
    tile_dir.mkdir()

    # Single-view fixture MUST raise ValueError (never silently copy view[0] -> view[1]).
    bad_stage = {
        "code": "TR-6",
        "stageId": "tr_06",
        "levelId": "obt/training/level_training_6",
        "width": 1,
        "height": 1,
        "view": [[0.0, -4.81, -7.76]],
        "tiles": [[{"buildableType": 1, "heightType": 0, "isStart": False, "isEnd": False}]],
    }
    (tile_dir / "tr_06.json").write_text(json.dumps(bad_stage), encoding="utf-8")

    # Secret file outside tile_dir that traversal attempts try to escape to.
    secret = tmp_path / "secret.json"
    secret.write_text(json.dumps({"tiles": [[]], "view": [[0, -4, -8], [1, -5, -9]]}), encoding="utf-8")
    overview = {
        "evil": {
            "stageId": "evil_stage",
            "levelId": "evil/level",
            "filename": "../secret.json",
        }
    }
    (tile_dir / "overview.json").write_text(json.dumps(overview), encoding="utf-8")

    index = GameDataIndex(DATA_DIR, tile_dir)
    with pytest.raises(ValueError, match="view\\[1\\]"):
        index.get_stage_geometry("TR-6")

    assert index.get_stage_geometry("../secret") is None
    assert index.get_stage_geometry("evil_stage") is None


def test_gamedata_enrichment_episode_nav_support_and_tactical_brief() -> None:
    index = GameDataIndex(DATA_DIR, TILE_POS_FIXTURE_DIR)

    # Enriched operator attributes & format_brief
    assert index.operator_maa_role("芬") == "Pioneer"
    assert index.operator_maa_role("克洛丝") == "Sniper"
    op_brief = index.format_brief("operator", "阿米娅")
    assert "高台ranged" in op_brief
    assert "射程" in op_brief

    # Main story chapter resolution (including TR-* via adjacent next!)
    assert index.stage_episode("0-9") == 0
    assert index.stage_episode("TR-7") == 0
    assert index.stage_episode("TR-11") == 2  # sits between 1-12 and 2-1 in Chapter 2
    assert index.stage_episode("1-7") == 1

    # MAA navigation support & stage brief
    assert index.is_maa_nav_supported("0-10") is True
    assert index.is_maa_nav_supported("TR-7") is False
    st_brief = index.format_brief("stage", "1-7")
    assert "第1章" in st_brief and "MAA直达" in st_brief and "固源岩" in st_brief

    geom = index.get_stage_geometry("TR-6")
    assert geom is not None
    tac = index.format_stage_tactical_brief("TR-6", geom)
    assert tac["code"] == "TR-6"
    assert tac["episode"] == 0
    assert tac["melee_tiles"] >= 1 and tac["ranged_tiles"] >= 1
    assert tac["next_main_stage"]["code"] == "0-8"

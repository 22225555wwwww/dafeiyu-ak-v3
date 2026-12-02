"""Unit tests for Layer 0 DeviceController, H264StreamHub, and Verified Gesture Physics."""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import threading
from unittest.mock import create_autospec

import cv2
import numpy as np
import pytest

from ak_v3.contracts import (
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    DeviceControllerProtocol,
    Direction,
    TileProjection,
)
from ak_v3.device import (
    AnnexBAccessUnitSplitter,
    DeviceController,
    H264StreamHub,
    clamp_direction_endpoint,
    compute_patch_hash,
    decode_raw_screencap,
    deploy_operator,
    frame_delta,
    retreat_operator,
    trigger_skill,
    verified_drag,
    verified_tap,
)
from ak_v3.guard import DeviceLock, DeviceLockedError


def _make_raw_rgba(width: int, height: int, rgba: tuple[int, int, int, int], header_bytes: int) -> bytes:
    header = struct.pack("<III", width, height, 1)
    if header_bytes == 16:
        header += struct.pack("<I", 0)
    elif header_bytes != 12:
        raise ValueError("header_bytes must be 12 or 16")
    pixels = np.full((height, width, 4), rgba, dtype=np.uint8).tobytes()
    return header + pixels


def _make_png(width: int, height: int, bgr: tuple[int, int, int]) -> bytes:
    frame = np.full((height, width, 3), bgr, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", frame)
    assert ok
    return encoded.tobytes()


def _solid_frame(bgr: tuple[int, int, int] = (40, 50, 60)) -> np.ndarray:
    return np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), bgr, dtype=np.uint8)


def _sample_tile() -> TileProjection:
    # Real TR-6 (4, 3) dual-camera projection: view0=(640, 329), view1=(582, 333)
    return TileProjection(
        col=4,
        row=3,
        tile_key="tile_road",
        buildable_type=1,
        height_type=0,
        view0=(640, 329),
        view1=(582, 333),
    )


# ============================================================================
# DeviceController tests
# ============================================================================


@pytest.mark.parametrize("header_bytes", [12, 16])
def test_decode_raw_screencap_12_and_16_byte_headers(header_bytes: int) -> None:
    # RGBA = (R=200, G=100, B=50, A=255) -> BGR must be (50, 100, 200)
    raw = _make_raw_rgba(16, 8, (200, 100, 50, 255), header_bytes=header_bytes)
    bgr = decode_raw_screencap(raw)
    assert bgr is not None
    assert bgr.shape == (8, 16, 3)
    assert tuple(int(v) for v in bgr[0, 0]) == (50, 100, 200)


def test_decode_raw_screencap_rejects_invalid_headers() -> None:
    assert decode_raw_screencap(b"short") is None
    bad_fmt = struct.pack("<III", 4, 4, 2) + b"\x00" * (4 * 4 * 4)
    assert decode_raw_screencap(bad_fmt) is None
    bad_size = struct.pack("<III", 4, 4, 1) + b"\x00" * 10
    assert decode_raw_screencap(bad_size) is None


def test_device_controller_protocol_raw_fallback_and_no_silent_stale_jpeg(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    mode = {"state": "raw16"}
    png_sample = _make_png(16, 8, (10, 20, 30))
    raw_sample = _make_raw_rgba(16, 8, (220, 110, 40, 255), header_bytes=16)

    def fake_runner(cmd: list[str], capture_output: bool = True, timeout: float = 10.0) -> subprocess.CompletedProcess[bytes]:
        calls.append(cmd)
        if cmd[-2:] == ["exec-out", "screencap"]:
            if mode["state"] == "raw16":
                return subprocess.CompletedProcess(cmd, 0, raw_sample, b"")
            return subprocess.CompletedProcess(cmd, 1, b"", b"raw failed")
        if cmd[-3:] == ["exec-out", "screencap", "-p"]:
            if mode["state"] == "png_after_reconnect":
                # Fail first PNG attempt, succeed after adb connect reconnect.
                if any("connect" in c for c in calls):
                    return subprocess.CompletedProcess(cmd, 0, png_sample, b"")
                return subprocess.CompletedProcess(cmd, 1, b"", b"offline")
            return subprocess.CompletedProcess(cmd, 1, b"", b"disconnected")
        if len(cmd) >= 3 and cmd[1] == "connect":
            return subprocess.CompletedProcess(cmd, 0, b"connected to redroid:5555", b"")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    ctrl = DeviceController(
        "redroid:5555",
        adb_path="/usr/bin/adb",
        lock_path=tmp_path / "dev.lock",
        runner=fake_runner,
    )
    assert isinstance(ctrl, DeviceControllerProtocol)
    assert ctrl.adb_path == "/usr/bin/adb"
    assert ctrl.adb_target == "redroid:5555"

    # 1. Zero-copy raw 16-byte capture succeeds.
    frame = ctrl.screencap_bgr(max_age=0.0)
    assert frame is not None
    assert tuple(int(v) for v in frame[0, 0]) == (40, 110, 220)
    assert ctrl.connected is True

    jpg_ok = ctrl.screencap_jpeg(quality=80, max_age=0.0)
    assert jpg_ok is not None and jpg_ok.startswith(b"\xff\xd8")

    # 2. Capture fails -> screencap_jpeg MUST NOT silently return stale bytes!
    mode["state"] = "offline"
    assert ctrl.screencap_jpeg(quality=80, max_age=0.0) is None
    assert ctrl.screencap_png(max_age=0.0) is None
    assert ctrl.screencap_bgr(max_age=0.0) is None
    assert ctrl.connected is False

    # Explicit allow_stale=True returns previous frame cleanly.
    assert ctrl.screencap_jpeg(quality=80, max_age=0.0, allow_stale=True) is not None
    assert ctrl.screencap_bgr(max_age=0.0, allow_stale=True) is not None

    # 3. PNG fallback with automatic adb connect reconnect succeeds.
    calls.clear()
    mode["state"] = "png_after_reconnect"
    recovered = ctrl.screencap_bgr(max_age=0.0)
    assert recovered is not None
    assert tuple(int(v) for v in recovered[0, 0]) == (10, 20, 30)
    assert any(c[1] == "connect" for c in calls)


def test_device_controller_external_maa_refcount_and_separate_locks(tmp_path: Path) -> None:
    capture_count = 0
    raw_sample = _make_raw_rgba(16, 8, (100, 100, 100, 255), header_bytes=12)

    def fake_runner(cmd: list[str], capture_output: bool = True, timeout: float = 10.0) -> subprocess.CompletedProcess[bytes]:
        nonlocal capture_count
        if cmd[-2:] == ["exec-out", "screencap"]:
            capture_count += 1
            return subprocess.CompletedProcess(cmd, 0, raw_sample, b"")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    lock = DeviceLock(tmp_path / "shared.lock")
    ctrl = DeviceController(
        "redroid:5555",
        device_lock=lock,
        lock_timeout_s=0.08,
        maa_throttle_age_s=2.0,
        runner=fake_runner,
    )

    # Refcounted external_maa_busy throttles BOTH jpeg and png.
    ctrl.set_external_maa_busy(True)
    ctrl.set_external_maa_busy(True)
    assert ctrl.external_maa_busy is True
    ctrl.set_external_maa_busy(False)
    assert ctrl.external_maa_busy is True

    assert ctrl.screencap_jpeg(max_age=0.0) is not None
    assert ctrl.screencap_png(max_age=0.0) is not None
    assert ctrl.screencap_jpeg(max_age=0.0) is not None
    assert ctrl.screencap_bgr(max_age=0.0) is not None
    # Because external_maa_busy enforces 2.0s throttle, only 1 ADB screencap was issued!
    assert capture_count == 1

    ctrl.set_external_maa_busy(False)
    ctrl.set_external_maa_busy(False)  # Safe floor at 0
    assert ctrl.external_maa_busy is False

    # Separate capture lock vs DeviceLock: holding DeviceLock from another thread
    # blocks tap/swipe but NEVER blocks read-only screencap_jpeg!
    entered = threading.Event()
    release = threading.Event()

    def _hold_input_lock() -> None:
        with lock.acquire(timeout_s=1.0, owner="maa"):
            entered.set()
            release.wait(timeout=2.0)

    t = threading.Thread(target=_hold_input_lock)
    t.start()
    assert entered.wait(timeout=1.0)
    try:
        assert ctrl.screencap_jpeg(max_age=0.0) is not None
        assert capture_count == 2
        with pytest.raises(DeviceLockedError):
            ctrl.tap(100, 100)
    finally:
        release.set()
        t.join(timeout=2.0)

    # Same-thread lock holder can invoke ctrl.tap() without deadlock!
    with lock.acquire(timeout_s=1.0, owner="battle_engine"):
        assert ctrl.tap(200, 300) is True


def test_device_controller_input_text_quotes_shell_metacharacters(tmp_path: Path) -> None:
    recorded: list[list[str]] = []

    def fake_runner(cmd: list[str], capture_output: bool = True, timeout: float = 10.0) -> subprocess.CompletedProcess[bytes]:
        recorded.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    ctrl = DeviceController("redroid:5555", lock_path=tmp_path / "dev.lock", runner=fake_runner)
    assert ctrl.input_text("hello world; rm -rf /") is True
    assert len(recorded) == 1
    shell_arg = recorded[0][-1]
    assert shell_arg == "input text 'hello%sworld;%srm%s-rf%s/'"
    assert ctrl.input_text("") is False
    assert ctrl.input_text("bad\x00null") is False


def test_device_controller_clear_text_sends_move_end_and_deletes(tmp_path: Path) -> None:
    recorded: list[list[str]] = []

    def fake_runner(cmd: list[str], capture_output: bool = True, timeout: float = 10.0) -> subprocess.CompletedProcess[bytes]:
        recorded.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    ctrl = DeviceController("redroid:5555", lock_path=tmp_path / "dev.lock", runner=fake_runner)
    assert ctrl.clear_text(count=5) is True
    assert len(recorded) == 1
    assert recorded[0][-9:] == ["shell", "input", "keyevent", "123", "67", "67", "67", "67", "67"]


def test_device_controller_connect_keyevent_and_launch(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def fake_runner(cmd: list[str], capture_output: bool = True, timeout: float = 10.0) -> subprocess.CompletedProcess[bytes]:
        calls.append(cmd)
        if cmd[-1] == "get-state":
            return subprocess.CompletedProcess(cmd, 0, b"device\n", b"")
        if cmd[-3:] == ["pm", "list", "packages"]:
            return subprocess.CompletedProcess(cmd, 0, b"package:com.hypergryph.arknights\n", b"")
        return subprocess.CompletedProcess(cmd, 0, b"Starting: Intent { ... }\n", b"")

    ctrl = DeviceController("redroid:5555", lock_path=tmp_path / "dev.lock", runner=fake_runner)
    assert ctrl.ensure_connected() is True
    assert ctrl.connected is True
    assert ctrl.keyevent("KEYCODE_BACK") is True
    assert ctrl.keyevent("bad key") is False
    assert ctrl.launch_arknights() is True
    assert any("com.hypergryph.arknights/com.u8.sdk.U8UnityContext" in c for c in calls)
    # Explicit acquire_lock=False also succeeds cleanly.
    assert ctrl.tap(10, 20, acquire_lock=False) is True


# ============================================================================
# H264StreamHub & AnnexBAccessUnitSplitter tests
# ============================================================================


def test_video_stream_splitter_and_hub_close() -> None:
    sps = b"\x67\x42\xc0\x1f\xd9\x00"
    pps = b"\x68\xce\x3c\x80"
    idr = b"\x65\x88\x84\x21\xff"
    delta = b"\x41\x9a\x01\x02"
    raw_stream = b"\x00\x00\x00\x01" + sps + b"\x00\x00\x00\x01" + pps + b"\x00\x00\x00\x01" + idr + b"\x00\x00\x00\x01" + delta

    splitter = AnnexBAccessUnitSplitter()
    units = splitter.feed(raw_stream) + splitter.flush()
    assert len(units) == 2
    assert units[0][0] is True and units[0][2] == "avc1.42c01f"
    assert units[1][0] is False

    # Test parameterized H264StreamHub + clean close() using an OS pipe.
    r_fd, w_fd = os.pipe()
    terminated = {"flag": False}

    class FakePopen:
        def __init__(self, cmd: list[str], **kwargs: object) -> None:
            self.cmd = cmd
            self.stdout = os.fdopen(r_fd, "rb", buffering=0)
            os.write(w_fd, raw_stream)

        def terminate(self) -> None:
            terminated["flag"] = True
            try:
                os.close(w_fd)
            except OSError:
                pass

        def kill(self) -> None:
            self.terminate()

        def wait(self, timeout: float | None = None) -> int:
            return 0

    spawned_cmds: list[list[str]] = []

    def factory(cmd: list[str], **kwargs: object) -> FakePopen:
        spawned_cmds.append(cmd)
        return FakePopen(cmd, **kwargs)

    async def _exercise() -> None:
        hub = H264StreamHub(
            "redroid:5555",
            adb_path="/custom/adb",
            width=960,
            height=540,
            fps=22,
            process_factory=factory,  # type: ignore[arg-type]
        )
        q = hub.subscribe()
        meta_pkt = await asyncio.wait_for(q.get(), timeout=2.0)
        idr_pkt = await asyncio.wait_for(q.get(), timeout=2.0)
        assert meta_pkt[0] == 2
        meta = json.loads(meta_pkt[1:].decode("utf-8"))
        assert meta == {"type": "meta", "codec": "avc1.42c01f", "width": 960, "height": 540, "fps": 22}
        assert idr_pkt[0] == 1
        assert spawned_cmds[0][0] == "/custom/adb"
        assert "--size" in spawned_cmds[0] and "960x540" in spawned_cmds[0]

        hub.close(timeout_s=2.0)
        assert terminated["flag"] is True
        assert hub.status()["closed"] is True
        with pytest.raises(RuntimeError, match="closed"):
            hub.subscribe()

    asyncio.run(_exercise())


# ============================================================================
# Layer 0 Verified Gesture Physics tests (using create_autospec!)
# ============================================================================


def test_frame_delta_and_patch_hash() -> None:
    f1 = _solid_frame((30, 30, 30))
    f2 = f1.copy()
    assert frame_delta(f1, f2) == 0.0

    f2[100:200, 100:200] = (200, 200, 200)
    assert frame_delta(f1, f2, roi=(100, 100, 200, 200)) == pytest.approx(170.0, abs=1.0)
    assert frame_delta(f1, f2, roi=(0, 0, 50, 50)) == 0.0

    # Gradient patch produces stable 16-hex-char 64-bit dHash.
    grad = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
    f1[200:264, 200:264, :] = grad[:, :, None]
    h = compute_patch_hash(f1, (200, 200, 264, 264))
    assert len(h) == 16
    assert h == "ffffffffffffffff"


def test_clamp_direction_endpoint_interior_and_edges() -> None:
    # Interior origin -> exact 260px travel.
    assert clamp_direction_endpoint((582, 333), Direction.RIGHT) == (842, 333)
    assert clamp_direction_endpoint((582, 333), Direction.LEFT) == (322, 333)
    assert clamp_direction_endpoint((582, 333), Direction.UP) == (582, 73)
    assert clamp_direction_endpoint((582, 333), Direction.DOWN) == (582, 593)

    # Near-edge origins MUST stay on-screen, stay strictly in the direction quadrant,
    # and guarantee >= 180px travel whenever physically achievable.
    edge_cases = [
        ((585, 158), Direction.UP),
        ((573, 560), Direction.DOWN),
        ((155, 360), Direction.LEFT),
        ((1125, 360), Direction.RIGHT),
    ]
    for origin, direction in edge_cases:
        end = clamp_direction_endpoint(origin, direction, distance_px=260, margin=24)
        assert 0 <= end[0] < SCREEN_WIDTH
        assert 0 <= end[1] < SCREEN_HEIGHT
        dx = end[0] - origin[0]
        dy = end[1] - origin[1]
        travel = math.hypot(dx, dy)
        assert travel >= 180.0, f"origin={origin} dir={direction} end={end} travel={travel:.1f}"
        # Strict direction quadrant dominance:
        if direction == Direction.UP:
            assert dy < 0 and abs(dy) > abs(dx)
        elif direction == Direction.DOWN:
            assert dy > 0 and abs(dy) > abs(dx)
        elif direction == Direction.LEFT:
            assert dx < 0 and abs(dx) > abs(dy)
        elif direction == Direction.RIGHT:
            assert dx > 0 and abs(dx) > abs(dy)

    # Extreme border origin inside margin must NEVER reverse direction!
    extreme_left = clamp_direction_endpoint((10, 360), Direction.LEFT, distance_px=260, margin=24)
    assert extreme_left[0] <= 10
    extreme_top = clamp_direction_endpoint((640, 10), Direction.UP, distance_px=260, margin=24)
    assert extreme_top[1] <= 10


def test_verified_tap_early_exit_loading_and_unchanged() -> None:
    before = _solid_frame((40, 40, 40))
    after_changed = before.copy()
    after_changed[250:350, 450:550] = (200, 200, 200)
    loading = _solid_frame((5, 5, 5))

    # 1. Early exit on immediate visual change: sleeps only settle_s=0.35 (<= 0.75s).
    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.screencap_bgr.side_effect = [before, after_changed]
    ctrl.tap.return_value = True
    sleeps: list[float] = []
    res, frame = verified_tap(ctrl, 500, 300, sleep_fn=sleeps.append)
    assert res.verified is True
    assert res.changed is True
    assert sleeps == [0.35]
    assert frame is after_changed

    # 2. Loading frame triggers bounded polling <= 0.75s then exits once loaded.
    ctrl2 = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl2.screencap_bgr.side_effect = [before, loading, after_changed]
    ctrl2.tap.return_value = True
    sleeps2: list[float] = []
    res2, _ = verified_tap(ctrl2, 500, 300, sleep_fn=sleeps2.append)
    assert res2.verified is True
    assert sum(sleeps2) <= 0.75 + 1e-6

    # 3. Identical frames -> honest verified=False, bounded total wait <= 0.75s.
    ctrl3 = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl3.screencap_bgr.return_value = before
    ctrl3.tap.return_value = True
    sleeps3: list[float] = []
    res3, _ = verified_tap(ctrl3, 500, 300, sleep_fn=sleeps3.append)
    assert res3.verified is False
    assert res3.changed is False
    assert sum(sleeps3) <= 0.75 + 1e-6


def test_verified_drag() -> None:
    before = _solid_frame((40, 40, 40))
    after = before.copy()
    after[300:400, 500:600] = (180, 180, 180)

    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.screencap_bgr.side_effect = [before, after]
    ctrl.swipe.return_value = True
    res, _ = verified_drag(ctrl, 100, 100, 550, 350, sleep_fn=lambda _: None)
    assert res.verified is True
    ctrl.swipe.assert_called_once_with(100, 100, 550, 350, duration_ms=420)


def test_deploy_operator_uses_view1_260px_swipe_and_rejects_bounced_card() -> None:
    tile = _sample_tile()  # view0=(640, 329), view1=(582, 333)
    card_xy = (1198, 660)
    before = _solid_frame((50, 50, 50))
    # Identical post-frame simulates bounced operator card or modal obstruction!
    after_bounced = before.copy()

    ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl.screencap_bgr.side_effect = [before, after_bounced]
    ctrl.swipe.return_value = True
    sleeps: list[float] = []

    res, _ = deploy_operator(
        ctrl,
        card_xy=card_xy,
        tile_proj=tile,
        direction=Direction.RIGHT,
        dp_reader=lambda _: 20,
        sleep_fn=sleeps.append,
    )

    # MUST drag to view1=(582, 333), NOT view0=(640, 329)!
    # MUST swipe from view1=(582, 333) -> (842, 333) (260px)!
    assert ctrl.swipe.call_count == 2
    assert ctrl.swipe.call_args_list[0].args == (1198, 660, 582, 333)
    assert ctrl.swipe.call_args_list[0].kwargs == {"duration_ms": 850}
    assert ctrl.swipe.call_args_list[1].args == (582, 333, 842, 333)
    assert ctrl.swipe.call_args_list[1].kwargs == {"duration_ms": 280}
    assert sleeps == [0.35, 0.40]

    # Honest physical verification rejects bounced deploy!
    assert res.verified is False
    assert res.reason == "deploy_not_confirmed_possible_bounce_or_obstruction"
    assert res.dp_before == 20 and res.dp_after == 20

    # Tiny ambient animation jitter (+4 luma) without DP drop must ALSO be rejected!
    jittered = np.clip(before.astype(np.int16) + 4, 0, 255).astype(np.uint8)
    ctrl_jit = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl_jit.screencap_bgr.side_effect = [before, jittered]
    ctrl_jit.swipe.return_value = True
    res_jit, _ = deploy_operator(
        ctrl_jit, card_xy=card_xy, tile_proj=tile, direction=Direction.RIGHT, sleep_fn=lambda _: None
    )
    assert res_jit.verified is False
    assert res_jit.reason == "deploy_not_confirmed_possible_bounce_or_obstruction"


def test_deploy_operator_verifies_on_dp_drop_or_hand_or_tile_change() -> None:
    tile = _sample_tile()
    card_xy = (1198, 660)
    before = _solid_frame((50, 50, 50))

    # Case A: DP dropped (20 -> 10)
    ctrl_dp = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl_dp.screencap_bgr.side_effect = [before, before.copy()]
    ctrl_dp.swipe.return_value = True
    dp_seq = iter([20, 10])
    res_dp, _ = deploy_operator(
        ctrl_dp, card_xy, tile, Direction.UP, dp_reader=lambda _: next(dp_seq), sleep_fn=lambda _: None
    )
    assert res_dp.verified is True
    assert res_dp.dp_before == 20 and res_dp.dp_after == 10

    # Case B: Hand slot changed (hand_delta >= 12.0)
    after_hand = before.copy()
    after_hand[606:714, 1156:1240] = (140, 140, 140)
    ctrl_hand = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl_hand.screencap_bgr.side_effect = [before, after_hand]
    ctrl_hand.swipe.return_value = True
    res_hand, _ = deploy_operator(ctrl_hand, card_xy, tile, Direction.LEFT, sleep_fn=lambda _: None)
    assert res_hand.verified is True
    assert res_hand.hand_delta >= 12.0

    # Case C: Tile at view0 changed (tile_delta >= 14.0)
    after_tile = before.copy()
    v0x, v0y = tile.view0
    after_tile[v0y - 40 : v0y + 40, v0x - 40 : v0x + 40] = (180, 180, 180)
    ctrl_tile = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl_tile.screencap_bgr.side_effect = [before, after_tile]
    ctrl_tile.swipe.return_value = True
    res_tile, _ = deploy_operator(ctrl_tile, card_xy, tile, Direction.DOWN, sleep_fn=lambda _: None)
    assert res_tile.verified is True
    assert res_tile.tile_delta >= 14.0


def test_trigger_skill_and_retreat_reject_when_panel_fails_to_open() -> None:
    tile = _sample_tile()  # view0=(640, 329), view1=(582, 333)
    same = _solid_frame((60, 60, 60))

    for fn in (trigger_skill, retreat_operator):
        ctrl = create_autospec(DeviceControllerProtocol, instance=True)
        ctrl.screencap_bgr.side_effect = [same, same.copy()]
        ctrl.tap.return_value = True
        res, _ = fn(ctrl, tile, sleep_fn=lambda _: None)
        assert res.verified is False
        assert res.reason == "operator_panel_did_not_open"
        # Must ONLY have tapped view0; must NOT blindly tap skill/retreat!
        ctrl.tap.assert_called_once_with(640, 329)


def test_trigger_skill_and_retreat_use_view1_anchored_buttons_and_verify_close() -> None:
    tile = _sample_tile()  # view0=(640, 329), view1=(582, 333)
    before = _solid_frame((40, 40, 40))
    panel_open = _solid_frame((110, 110, 110))
    after_closed = _solid_frame((45, 45, 45))

    # 1. trigger_skill: taps view0=(640, 329), then view1+(+148, 0)=(730, 333).
    ctrl_skill = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl_skill.screencap_bgr.side_effect = [before, panel_open, after_closed]
    ctrl_skill.tap.return_value = True
    res_skill, _ = trigger_skill(ctrl_skill, tile, sleep_fn=lambda _: None)
    assert res_skill.verified is True
    assert ctrl_skill.tap.call_args_list[0].args == (640, 329)
    assert ctrl_skill.tap.call_args_list[1].args == (582 + 148, 333)

    # 2. retreat_operator: taps view0=(640, 329), then view1+(-96, -78)=(486, 255).
    ctrl_retreat = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl_retreat.screencap_bgr.side_effect = [before, panel_open, after_closed]
    ctrl_retreat.tap.return_value = True
    res_retreat, _ = retreat_operator(ctrl_retreat, tile, sleep_fn=lambda _: None)
    assert res_retreat.verified is True
    assert ctrl_retreat.tap.call_args_list[0].args == (640, 329)
    assert ctrl_retreat.tap.call_args_list[1].args == (582 - 96, 333 - 78)

    # 3. If panel stays open after clicking skill (skill not charged), verified=False!
    ctrl_unready = create_autospec(DeviceControllerProtocol, instance=True)
    ctrl_unready.screencap_bgr.side_effect = [before, panel_open, panel_open.copy()]
    ctrl_unready.tap.return_value = True
    res_unready, _ = trigger_skill(ctrl_unready, tile, sleep_fn=lambda _: None)
    assert res_unready.verified is False
    assert res_unready.reason == "operator_panel_action_not_confirmed"


def test_batch2_device_controller_scaling_bypass_and_dimmed_hover_override(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    cap_count = 0
    raw_1080 = _make_raw_rgba(1920, 1080, (120, 120, 120, 255), header_bytes=12)

    def fake_runner(cmd: list[str], capture_output: bool = True, timeout: float = 10.0) -> subprocess.CompletedProcess[bytes]:
        nonlocal cap_count
        calls.append(cmd)
        if cmd[-2:] == ["exec-out", "screencap"]:
            cap_count += 1
            return subprocess.CompletedProcess(cmd, 0, raw_1080, b"")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    ctrl = DeviceController(
        "redroid:5555",
        lock_path=tmp_path / "dev_scale.lock",
        maa_throttle_age_s=5.0,
        runner=fake_runner,
    )
    # 1. Capture 1920x1080 frame -> tap(640, 360) in logical 720p scales to physical (960, 540)!
    assert ctrl.screencap_bgr(max_age=0.0) is not None
    assert ctrl.tap(640, 360) is True
    assert calls[-1][-5:] == ["shell", "input", "tap", "960", "540"]

    # 2. bypass_throttle=True bypasses external_maa_busy throttling while default stays throttled.
    ctrl.set_external_maa_busy(True)
    assert ctrl.screencap_bgr(max_age=0.0) is not None
    c_after_first = cap_count
    assert ctrl.screencap_bgr(max_age=0.0) is not None
    assert cap_count == c_after_first  # throttled
    assert ctrl.screencap_bgr(max_age=0.0, bypass_throttle=True) is not None
    assert cap_count == c_after_first + 1  # bypassed
    ctrl.set_external_maa_busy(False)

    # 3. deploy_operator overrides hand/tile delta when whole frame dimmed in hover without DP drop!
    tile = _sample_tile()
    before = _solid_frame((110, 110, 110))
    dimmed_hover = _solid_frame((55, 55, 55))  # delta=55 everywhere (>14), NO DP drop!
    clean_after = before.copy()
    mock_ctrl = create_autospec(DeviceControllerProtocol, instance=True)
    mock_ctrl.swipe.return_value = True
    mock_ctrl.tap.return_value = True
    mock_ctrl.screencap_bgr.side_effect = [before, dimmed_hover, clean_after]
    res, _ = deploy_operator(
        mock_ctrl, (1198, 660), tile, Direction.RIGHT, dp_reader=lambda _f: 20, sleep_fn=lambda _: None
    )
    assert res.verified is False
    assert res.reason == "deploy_not_confirmed_cancelled_hover"
    mock_ctrl.tap.assert_called_once_with(260, 48)



def test_h264_restarts_when_encoder_stalls_after_first_picture(monkeypatch) -> None:
    import sys

    raw = b"\x00\x00\x00\x01\x67\x42\xc0\x1f\x00\x00\x00\x01\x68\xce\x00\x00\x00\x01\x65\x88\x84"

    def factory(_command, **kwargs):
        script = f"import os, time; os.write(1, {raw!r}); time.sleep(10)"
        return subprocess.Popen([sys.executable, "-c", script], **kwargs)

    monkeypatch.setattr(H264StreamHub, "_FRAME_STALL_SECONDS", 0.10)
    monkeypatch.setattr(H264StreamHub, "_IDLE_SECONDS", 0.02)
    monkeypatch.setattr(H264StreamHub, "_BACKOFF_INITIAL_S", 0.02)

    async def exercise() -> None:
        hub = H264StreamHub("test", process_factory=factory)
        try:
            queue = hub.subscribe()
            assert (await asyncio.wait_for(queue.get(), timeout=2.0))[0] == 2
            assert (await asyncio.wait_for(queue.get(), timeout=2.0))[0] == 1
            assert (await asyncio.wait_for(queue.get(), timeout=2.0))[0] == 2
            assert hub.status()["restarts"] >= 1
        finally:
            hub.close()

    asyncio.run(exercise())

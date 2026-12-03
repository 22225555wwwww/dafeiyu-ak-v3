#!/usr/bin/env python3
"""Real-device 4-gate smoke verification against live redroid:5555.

Usage:
    python scripts/smoke_redroid.py --target redroid:5555
    python scripts/smoke_redroid.py --target redroid:5555 --gate 3 --live-deploy --stage TR-6 --tile 4,3 --direction right
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ak_v3.contracts import Direction
from ak_v3.device import (
    DeviceController,
    H264StreamHub,
    deploy_operator,
    retreat_operator,
)
from ak_v3.gamedata import GameDataIndex
from ak_v3.guard import DeviceLock, DeviceLockedError
from ak_v3.persistence import atomic_write_bytes


def _default_tile_pos_dir() -> Path:
    env_dir = os.environ.get("TILE_POS_DIR", "").strip()
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    maa_default = Path(os.environ.get("MAA_DATA_DIR", "/maa_state/data")) / "resource" / "Arknights-Tile-Pos"
    if maa_default.is_dir():
        return maa_default
    return ROOT_DIR / "tests" / "fixtures" / "tile_pos"


def _parse_xy(raw: str) -> tuple[int, int]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected 'x,y' pair, got {raw!r}")
    return int(parts[0]), int(parts[1])


def run_gate1(ctrl: DeviceController, frames: int = 10) -> tuple[bool, dict[str, Any]]:
    """Gate 1: Zero-copy screencap_bgr benchmark (10 frames) + lock concurrency check."""
    connected = ctrl.ensure_connected()
    latencies_ms: list[float] = []
    shapes: list[tuple[int, ...]] = []
    for _ in range(frames):
        t0 = time.monotonic()
        bgr = ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
        dt_ms = (time.monotonic() - t0) * 1000.0
        if bgr is not None:
            latencies_ms.append(dt_ms)
            shapes.append(tuple(bgr.shape))

    lock_rejected = False
    jpeg_while_locked_ok = False
    jpeg_ms = -1.0

    with ctrl.device_lock.acquire(timeout_s=2.0, owner="smoke_gate1_holder"):
        # Verify another thread cannot acquire DeviceLock while held.
        def _try_acquire() -> None:
            nonlocal lock_rejected
            try:
                with ctrl.device_lock.acquire(timeout_s=0.15, owner="smoke_gate1_contender"):
                    lock_rejected = False
            except DeviceLockedError:
                lock_rejected = True

        worker = threading.Thread(target=_try_acquire)
        worker.start()
        worker.join(timeout=2.0)

        # Verify read-only screencap_jpeg does NOT block behind DeviceLock.
        t_jpg = time.monotonic()
        jpg = ctrl.screencap_jpeg(quality=80, max_age=0.0)
        jpeg_ms = (time.monotonic() - t_jpg) * 1000.0
        jpeg_while_locked_ok = bool(jpg and jpg.startswith(b"\xff\xd8"))

    ok = (
        connected
        and len(latencies_ms) == frames
        and lock_rejected
        and jpeg_while_locked_ok
    )
    stats = {
        "connected": connected,
        "frames_ok": f"{len(latencies_ms)}/{frames}",
        "shape": shapes[-1] if shapes else None,
        "min_ms": round(min(latencies_ms), 1) if latencies_ms else None,
        "median_ms": round(statistics.median(latencies_ms), 1) if latencies_ms else None,
        "max_ms": round(max(latencies_ms), 1) if latencies_ms else None,
        "lock_contention_rejected": lock_rejected,
        "jpeg_concurrent_ok": jpeg_while_locked_ok,
        "jpeg_concurrent_ms": round(jpeg_ms, 1),
    }
    return ok, stats


def _default_model_dir() -> Path:
    env_dir = os.environ.get("MODEL_DIR", "").strip()
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    container_default = Path("/app/resource/model")
    if container_default.is_dir():
        return container_default
    return ROOT_DIR / "models"


def run_gate2(
    ctrl: DeviceController, out_dir: Path, model_dir: Path | None = None
) -> tuple[bool | None, dict[str, Any]]:
    """Gate 2: Layer 1 parallel PerceptionEngine.observe() (<2.5s hot) + verify_mark_local."""
    try:
        from ak_v3.perception import PerceptionEngine  # type: ignore[import-not-found]
    except ImportError as exc:
        return None, {"skipped": True, "reason": f"ak_v3.perception not available yet: {exc}"}

    frame = ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
    if frame is None:
        return False, {"error": "screencap_bgr failed before Gate 2"}

    resolved_model_dir = model_dir if model_dir is not None else _default_model_dir()
    t_init = time.monotonic()
    engine = PerceptionEngine(model_dir=resolved_model_dir, cache_ttl_s=0.0)
    init_ms = int(round((time.monotonic() - t_init) * 1000.0))

    t0 = time.monotonic()
    obs_cold = engine.observe(frame, mode="full", draw_grid=True)
    cold_ms = int(round((time.monotonic() - t0) * 1000.0))

    frame2 = ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
    if frame2 is None:
        frame2 = frame
    t1 = time.monotonic()
    obs = engine.observe(frame2, mode="full", draw_grid=True)
    elapsed_ms = int(round((time.monotonic() - t1) * 1000.0))

    verify_info: dict[str, Any] = {"tested": False}
    if obs.marks:
        top_mark = obs.marks[0]
        tv0 = time.monotonic()
        ok_verify, verified_xy, score = engine.verify_mark_local(frame2, top_mark, reference_frame=frame2)
        verify_ms = int(round((time.monotonic() - tv0) * 1000.0))
        verify_info = {
            "tested": True,
            "mark_id": top_mark.id,
            "ok": ok_verify,
            "xy": verified_xy,
            "score": round(float(score), 4),
            "verify_ms": verify_ms,
        }

    icon_marks = [m for m in obs.marks if m.source == "omniparser"]
    saved_path = ""
    if obs.annotated_jpeg:
        out_dir.mkdir(parents=True, exist_ok=True)
        jpg_path = out_dir / "gate2_annotated.jpg"
        atomic_write_bytes(jpg_path, obs.annotated_jpeg, save_backup=False)
        saved_path = str(jpg_path)

    dark_modal_ok = (not obs.signature.is_dark_modal) or len(icon_marks) > 0 or len(obs.marks) > 0
    ok = (
        engine.ocr.ready
        and engine.omniparser.ready
        and elapsed_ms < 2500
        and (not verify_info["tested"] or bool(verify_info["ok"]))
        and dark_modal_ok
    )
    return ok, {
        "model_dir": str(resolved_model_dir),
        "ocr_ready": engine.ocr.ready,
        "omniparser_ready": engine.omniparser.ready,
        "init_ms": init_ms,
        "cold_ms": cold_ms,
        "hot_ms": elapsed_ms,
        "timings_ms": obs.timings_ms,
        "marks_count": len(obs.marks),
        "omniparser_marks": len(icon_marks),
        "is_dark_modal": obs.signature.is_dark_modal,
        "has_spotlight": obs.has_spotlight,
        "verify_mark_local": verify_info,
        "annotated_jpeg": saved_path,
    }


def run_gate3(
    ctrl: DeviceController,
    data_dir: Path,
    tile_pos_dir: Path,
    *,
    live_deploy: bool = False,
    stage: str = "TR-6",
    card_xy: tuple[int, int] = (1198, 660),
    tile_xy: tuple[int, int] = (4, 3),
    direction: str = "right",
) -> tuple[bool, dict[str, Any]]:
    """Gate 3: Dual-camera TileProjection sanity (TR-6 & 0-7) + optional live deploy/retreat."""
    index = GameDataIndex(data_dir=data_dir, tile_pos_dir=tile_pos_dir)
    stage_checks: dict[str, Any] = {}
    all_ok = True

    for code in ("TR-6", "0-7"):
        geom = index.get_stage_geometry(code)
        if geom is None:
            all_ok = False
            stage_checks[code] = {"ok": False, "error": "tile_pos resource not found"}
            continue

        buildable = [t for t in geom.tiles.values() if t.buildable_type > 0]
        all_shifts = [t.view1[0] - t.view0[0] for t in buildable]
        center_right_shifts = [
            t.view1[0] - t.view0[0] for t in buildable if t.col >= geom.width // 2
        ]
        min_cr = min(center_right_shifts) if center_right_shifts else 0
        max_cr = max(center_right_shifts) if center_right_shifts else 0
        distinct = all(t.view1 != t.view0 and t.view1[0] > t.view0[0] for t in buildable)
        shift_ok = distinct and (55 <= min_cr <= 75) and (85 <= max_cr <= 110)
        if code == "TR-6":
            # Exact TileCalc2.hpp side=True (10° yaw) center-to-right shift: 61px .. 95px.
            shift_ok = distinct and min_cr == 61 and max_cr == 95

        sample_tile = next((t for t in buildable if t.col == geom.width // 2), buildable[0])
        stage_checks[code] = {
            "ok": shift_ok,
            "grid": f"{geom.width}x{geom.height}",
            "buildable_tiles": len(buildable),
            "center_right_dx_range": [min_cr, max_cr],
            "all_buildable_dx_range": [min(all_shifts), max(all_shifts)] if all_shifts else [],
            "sample_tile": {
                "coord": [sample_tile.col, sample_tile.row],
                "view0": list(sample_tile.view0),
                "view1": list(sample_tile.view1),
                "dx": sample_tile.view1[0] - sample_tile.view0[0],
                "dy": sample_tile.view1[1] - sample_tile.view0[1],
            },
        }
        all_ok = all_ok and shift_ok

    live_report: dict[str, Any] | None = None
    if live_deploy:
        geom = index.get_stage_geometry(stage)
        tile_key = f"{tile_xy[0]},{tile_xy[1]}"
        if geom is None or tile_key not in geom.tiles:
            all_ok = False
            live_report = {"ok": False, "error": f"Stage {stage!r} tile {tile_key!r} unavailable"}
        else:
            tile_proj = geom.tiles[tile_key]
            with ctrl.device_lock.acquire(timeout_s=5.0, owner="smoke_gate3_live_deploy"):
                deploy_res, _ = deploy_operator(
                    ctrl,
                    card_xy=card_xy,
                    tile_proj=tile_proj,
                    direction=Direction(direction.lower()),
                )
                retreat_res = None
                if deploy_res.verified:
                    retreat_res, _ = retreat_operator(ctrl, tile_proj=tile_proj)
            live_ok = bool(deploy_res.verified and retreat_res is not None and retreat_res.verified)
            all_ok = all_ok and live_ok
            live_report = {
                "ok": live_ok,
                "stage": stage,
                "tile": tile_key,
                "deploy": deploy_res.model_dump(),
                "retreat": retreat_res.model_dump() if retreat_res is not None else None,
            }

    return all_ok, {"stages": stage_checks, "live_deploy": live_report}


async def _measure_h264_idr(adb_target: str, adb_path: str, timeout_s: float = 8.0) -> tuple[bool, dict[str, Any]]:
    hub = H264StreamHub(adb_target, adb_path=adb_path)
    queue = hub.subscribe()
    t0 = time.monotonic()
    meta: dict[str, Any] = {}
    idr_ms: float | None = None
    idr_bytes = 0
    try:
        deadline = t0 + timeout_s
        while time.monotonic() < deadline:
            remaining = max(0.05, deadline - time.monotonic())
            try:
                packet = await asyncio.wait_for(queue.get(), timeout=remaining)
            except asyncio.TimeoutError:
                break
            if not packet:
                continue
            kind = packet[0]
            if kind == 2:
                meta = json.loads(packet[1:].decode("utf-8"))
            elif kind == 1:
                idr_ms = (time.monotonic() - t0) * 1000.0
                idr_bytes = len(packet) - 1
                break
    finally:
        hub.unsubscribe(queue)
        hub.close(timeout_s=2.0)

    ok = idr_ms is not None and idr_bytes > 0
    return ok, {
        "first_idr_ms": round(idr_ms, 1) if idr_ms is not None else None,
        "idr_bytes": idr_bytes,
        "meta": meta,
        "hub_status": hub.status(),
    }


def run_gate4(adb_target: str, adb_path: str, timeout_s: float = 8.0) -> tuple[bool, dict[str, Any]]:
    """Gate 4: H264StreamHub first-IDR latency check."""
    return asyncio.run(_measure_h264_idr(adb_target, adb_path, timeout_s=timeout_s))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dafeiyu v3 4-gate real-device smoke harness")
    parser.add_argument("--target", default=os.environ.get("ADB_TARGET", "redroid:5555"))
    parser.add_argument("--adb-path", default=os.environ.get("ADB_PATH", "adb"))
    parser.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data")
    parser.add_argument("--model-dir", type=Path, default=_default_model_dir())
    parser.add_argument("--tile-pos-dir", type=Path, default=_default_tile_pos_dir())
    parser.add_argument("--lock-path", type=Path, default=Path("/tmp/dafeiyu_smoke_device.lock"))
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/dafeiyu_smoke_out"))
    parser.add_argument("--gate", default="all", help="Comma-separated gates (1,2,3,4) or 'all'")
    parser.add_argument("--frames", type=int, default=10, help="Frame count for Gate 1 benchmark")
    parser.add_argument("--live-deploy", action="store_true", help="Run real deploy+retreat in Gate 3")
    parser.add_argument("--stage", default="TR-6", help="Stage code for --live-deploy")
    parser.add_argument("--card-xy", type=_parse_xy, default=(1198, 660), help="Hand card x,y")
    parser.add_argument("--tile", type=_parse_xy, default=(4, 3), help="Deploy tile col,row")
    parser.add_argument("--direction", default="right", choices=["up", "down", "left", "right"])
    args = parser.parse_args(argv)

    selected = (
        {"1", "2", "3", "4"}
        if args.gate.strip().lower() == "all"
        else {g.strip() for g in args.gate.split(",") if g.strip()}
    )

    lock = DeviceLock(args.lock_path)
    ctrl = DeviceController(adb_target=args.target, adb_path=args.adb_path, device_lock=lock)

    overall_ok = True
    results: dict[str, Any] = {}

    if "1" in selected:
        ok, info = run_gate1(ctrl, frames=args.frames)
        results["gate1_screencap_and_lock"] = {"status": "PASS" if ok else "FAIL", **info}
        overall_ok = overall_ok and ok

    if "2" in selected:
        ok_opt, info = run_gate2(ctrl, out_dir=args.out_dir, model_dir=args.model_dir)
        status = "SKIP" if ok_opt is None else ("PASS" if ok_opt else "FAIL")
        results["gate2_perception"] = {"status": status, **info}
        if ok_opt is False:
            overall_ok = False

    if "3" in selected:
        ok, info = run_gate3(
            ctrl,
            data_dir=args.data_dir,
            tile_pos_dir=args.tile_pos_dir,
            live_deploy=args.live_deploy,
            stage=args.stage,
            card_xy=args.card_xy,
            tile_xy=args.tile,
            direction=args.direction,
        )
        results["gate3_dual_camera_tile_pos"] = {"status": "PASS" if ok else "FAIL", **info}
        overall_ok = overall_ok and ok

    if "4" in selected:
        ok, info = run_gate4(adb_target=args.target, adb_path=args.adb_path)
        results["gate4_h264_stream"] = {"status": "PASS" if ok else "FAIL", **info}
        overall_ok = overall_ok and ok

    print(json.dumps({"ok": overall_ok, "target": args.target, "gates": results}, ensure_ascii=False, indent=2))
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

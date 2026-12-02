#!/usr/bin/env python3
"""Adaptive MaaTouch ADB wrapper for software-rendered (low-FPS) emulators.

When ``MAA_TOUCH_PACING`` is ``auto`` (default), this wrapper is ONLY attached by
``PersistentMaaCoreBackend`` when the target device uses ``redroid_gpu_mode=guest``
or reports a low refresh rate (<= ~22fps). Hardware GPUs and 60fps phones bypass
this wrapper completely and invoke the system ``adb`` directly (0ms overhead).

During ``MaaCore`` battle deployment with ``deployment_with_pause=1``:
1. Non-MaaTouch ``adb`` calls pass through via ``os.execvp`` with zero overhead.
2. Ordinary taps and horizontal scrolls stream through without buffering delay,
   while pause toggles wait for the deploy queue and publish a screencap deadline.
3. Short dock-to-map tile drags (~300ms in MaaCore C++) and subsequent direction
   swipes (~150ms in MaaCore C++) are stretched with interpolated ``m`` frames and
   ``w <ms>`` sequencing inside ``MaaTouch.ControlThread``'s FIFO so low-FPS
   SwiftShader/Unity reliably opens the deploy ring, settles, and registers facing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
import hashlib
import math
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import tempfile
import time
from typing import Any, BinaryIO

_EOF = object()
_TIMEOUT = object()


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = str(os.environ.get(name, "") or "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


@dataclass(frozen=True)
class TouchPacingConfig:
    """Timing configuration for MaaTouch tile-drag and direction-swipe pacing."""

    drag_down_hold_ms: int = 100
    drag_move_ms: int = 600
    drag_step_ms: int = 30
    drag_up_hold_ms: int = 150
    drag_max_orig_ms: int = 500
    drag_dock_min_y: int = 570
    dir_swipe_target_ms: int = 680
    down_hold_ms: int = 100
    move_ms: int = 480
    up_hold_ms: int = 100
    dir_swipe_step_ms: int = 40
    dir_swipe_pre_settle_ms: int = 300
    dir_swipe_post_settle_ms: int = 200
    dir_swipe_max_orig_ms: int = 360
    dir_swipe_pair_window_ms: int = 1200
    swipe_min_dist_px: int = 60
    tile_drag_hold_ms: int = 50
    min_click_hold_ms: int = 60
    pause_click_hold_ms: int = 110
    pause_settle_ms: int = 450
    buffer_deadline_ms: int = 800
    log_path: str = "/tmp/maatouch_pacing.log"

    @classmethod
    def from_env(cls) -> TouchPacingConfig:
        target_ms = _env_int("MAA_DIR_SWIPE_TARGET_MS", 680, minimum=180)
        down_hold = 100
        up_hold = 100
        move_ms = max(120, target_ms - down_hold - up_hold)
        log_path = os.environ.get("MAA_TOUCH_PACING_LOG", "/tmp/maatouch_pacing.log")
        return cls(
            drag_down_hold_ms=_env_int("MAA_DRAG_DOWN_HOLD_MS", 100, minimum=0),
            drag_move_ms=_env_int("MAA_DRAG_MOVE_MS", 600, minimum=120),
            drag_step_ms=_env_int("MAA_DRAG_STEP_MS", 30, minimum=10),
            drag_up_hold_ms=_env_int("MAA_DRAG_UP_HOLD_MS", 150, minimum=0),
            drag_max_orig_ms=_env_int("MAA_DRAG_MAX_ORIG_MS", 500, minimum=50),
            drag_dock_min_y=_env_int("MAA_DRAG_DOCK_MIN_Y", 570, minimum=0),
            dir_swipe_target_ms=target_ms,
            down_hold_ms=down_hold,
            move_ms=move_ms,
            up_hold_ms=up_hold,
            dir_swipe_step_ms=_env_int("MAA_DIR_SWIPE_STEP_MS", 40, minimum=10),
            dir_swipe_pre_settle_ms=_env_int("MAA_DIR_SWIPE_PRE_SETTLE_MS", 300, minimum=0),
            dir_swipe_post_settle_ms=_env_int("MAA_DIR_SWIPE_POST_SETTLE_MS", 200, minimum=0),
            dir_swipe_max_orig_ms=_env_int("MAA_DIR_SWIPE_MAX_ORIG_MS", 360, minimum=50),
            dir_swipe_pair_window_ms=_env_int("MAA_DIR_SWIPE_PAIR_WINDOW_MS", 1200, minimum=200),
            swipe_min_dist_px=_env_int("MAA_SWIPE_MIN_DIST_PX", 60, minimum=10),
            tile_drag_hold_ms=_env_int("MAA_TILE_DRAG_HOLD_MS", 50, minimum=0),
            min_click_hold_ms=_env_int("MAA_MIN_CLICK_HOLD_MS", 60, minimum=0),
            pause_click_hold_ms=_env_int("MAA_PAUSE_CLICK_HOLD_MS", 110, minimum=0),
            pause_settle_ms=_env_int("MAA_PAUSE_SETTLE_MS", 450, minimum=0),
            log_path=str(log_path or "").strip(),
        )


def parse_touch_line(raw_line: bytes) -> tuple[Any, ...] | None:
    """Parse one MaaTouch stdin protocol line into a typed tuple, or ``None``."""
    stripped = raw_line.strip()
    if not stripped:
        return None
    parts = stripped.split()
    op = parts[0]
    try:
        if op in (b"d", b"m") and len(parts) >= 5:
            return (
                op.decode("ascii"),
                int(parts[1]),
                int(parts[2]),
                int(parts[3]),
                int(parts[4]),
            )
        if op == b"u" and len(parts) >= 2:
            return ("u", int(parts[1]))
        if op == b"w" and len(parts) >= 2:
            return ("w", int(parts[1]))
        if op == b"c" and len(parts) == 1:
            return ("c",)
    except (UnicodeDecodeError, ValueError):
        return None
    return None


def detect_touch_pacing_needed(
    adb_path: str,
    adb_address: str,
    *,
    mode: str | None = None,
    runner: Callable[..., Any] | None = None,
) -> tuple[bool, str]:
    """Decide whether MaaTouch pacing proxy should wrap ADB for this target."""
    resolved_mode = (mode if mode is not None else os.environ.get("MAA_TOUCH_PACING", "auto")).strip().lower()
    if resolved_mode in ("off", "0", "false", "no", "disabled"):
        return False, "disabled_by_env"
    if resolved_mode in ("on", "1", "true", "yes", "enabled"):
        return True, "forced_by_env"
    if not adb_address:
        return False, "auto:no_adb_address"

    run_fn = runner if runner is not None else subprocess.run
    cmd = [
        adb_path,
        "-s",
        adb_address,
        "shell",
        "getprop ro.boot.redroid_gpu_mode; dumpsys SurfaceFlinger --latency | head -n 1",
    ]
    try:
        proc = run_fn(cmd, capture_output=True, text=True, timeout=2.5, check=False)
    except Exception as exc:
        return False, f"auto:probe_failed({type(exc).__name__})"

    if getattr(proc, "returncode", 1) != 0:
        return False, f"auto:probe_rc={getattr(proc, 'returncode', 1)}"

    lines = [line.strip() for line in str(getattr(proc, "stdout", "") or "").splitlines() if line.strip()]
    if lines and lines[0].lower() == "guest":
        return True, "auto:redroid_gpu_mode=guest"

    for line in lines[1:] or lines:
        if re.fullmatch(r"[0-9]+", line):
            ns = int(line)
            if ns >= 45_000_000:
                fps = max(1, round(1_000_000_000 / ns))
                return True, f"auto:low_fps_{fps}"

    return False, "auto:hardware_or_high_fps"


def _capture_barrier_path(args: list[str], real_adb: str) -> Path | None:
    try:
        serial = args[args.index("-s") + 1]
    except (ValueError, IndexError):
        return None
    key = hashlib.sha256(f"{real_adb}:{serial}".encode()).hexdigest()[:20]
    return Path(tempfile.gettempdir()) / f"maatouch-{os.getuid()}-{key}.deadline"


def _publish_capture_barrier(path: Path, deadline: float) -> None:
    pending = path.with_suffix(f".{os.getpid()}.tmp")
    pending.write_text(str(deadline), encoding="ascii")
    pending.replace(path)


def _wait_for_capture_barrier(
    path: Path,
    *,
    now_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], Any] = time.sleep,
) -> None:
    # MaaCore launches screencap separately from the long-lived touch pipe.
    # Re-read in case a queued pause toggle extends the deadline during this wait.
    cutoff = now_fn() + 4.0
    while True:
        try:
            deadline = float(path.read_text(encoding="ascii"))
        except (OSError, ValueError):
            return
        remaining = min(cutoff, deadline) - now_fn()
        if not math.isfinite(deadline) or remaining <= 0:
            return
        sleep_fn(min(remaining, 0.05))


def _is_pause_button(x: int, y: int) -> bool:
    # BattlePause and BattlePauseCancel share the 1280x720 MaaCore rectangle.
    return 1170 <= x < 1230 and 20 <= y < 80


class MaaTouchPacer:
    """Stream-aware MaaTouch protocol pacer that stretches battle deploy gestures."""

    def __init__(
        self,
        in_stream: BinaryIO,
        out_stream: BinaryIO,
        config: TouchPacingConfig | None = None,
        *,
        sleep_fn: Callable[[float], Any] = time.sleep,
        now_fn: Callable[[], float] = time.monotonic,
        capture_barrier: Callable[[float], None] | None = None,
        child_alive: Callable[[], bool] | None = None,
    ) -> None:
        self.in_stream = in_stream
        self.out_stream = out_stream
        self.config = config or TouchPacingConfig.from_env()
        self.sleep_fn = sleep_fn
        self.now_fn = now_fn
        self.capture_barrier = capture_barrier
        self.child_alive = child_alive

        self._q: queue.Queue[Any] = queue.Queue()
        self._peek: tuple[float, bytes] | None = None
        self._eof: bool = False
        self._fifo_drain_until: float = -1e9
        self._last_swipe_in_mono: float = -1e9
        self._pause_render_until: float = -1e9
        self._last_drag_end: tuple[int, int] | None = None
        self._last_swipe_was_drag: bool = False
        self.stretched_count: int = 0
        self.stretched_drag_count: int = 0

    def _log_event(self, message: str) -> None:
        path = self.config.log_path
        if not path:
            return
        try:
            if os.path.exists(path) and os.path.getsize(path) > 131072:
                with open(path, "w", encoding="utf-8"):
                    pass
            stamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(f"[{stamp}] {message}\n")
        except OSError:
            pass

    def _write(self, data: bytes, *, flush: bool = False) -> None:
        remaining = memoryview(data)
        while remaining:
            written = self.out_stream.write(remaining.tobytes())
            if not written:
                raise BrokenPipeError("MaaTouch stdin stopped accepting input")
            remaining = remaining[written:]
        if flush:
            self.out_stream.flush()

    def _sleep_ms(self, ms: float) -> None:
        if ms > 0:
            self.sleep_fn(ms / 1000.0)

    def _expect_capture_ready_at(self, deadline: float) -> None:
        if self.capture_barrier is not None:
            self.capture_barrier(deadline)

    def _reader_loop(self) -> None:
        try:
            while True:
                line = self.in_stream.readline()
                if not line:
                    break
                self._q.put((self.now_fn(), line))
        finally:
            self._q.put(_EOF)

    def _next_item(self, timeout_s: float | None = None) -> Any:
        if self._peek is not None:
            item = self._peek
            self._peek = None
            return item
        if self._eof:
            return _EOF
        try:
            if timeout_s is None and self.child_alive is not None:
                while self.child_alive():
                    try:
                        got = self._q.get(timeout=0.2)
                        break
                    except queue.Empty:
                        continue
                else:
                    got = _EOF
            else:
                got = self._q.get() if timeout_s is None else self._q.get(timeout=max(0.0, timeout_s))
        except queue.Empty:
            return _TIMEOUT
        if got is _EOF:
            self._eof = True
        return got

    def _consume_trailing_commit(self, max_wait_s: float = 0.02) -> bool:
        """Consume an immediate trailing ``c`` line belonging to the just-read event."""
        if self._peek is not None:
            item: Any = self._peek
            self._peek = None
        elif self._eof:
            return False
        else:
            try:
                item = self._q.get(timeout=max_wait_s)
            except queue.Empty:
                return False
        if item is _EOF:
            self._eof = True
            return False
        parsed = parse_touch_line(item[1])
        if parsed == ("c",):
            return True
        self._peek = item
        return False

    def _emit_w_interpolated_swipe(
        self,
        *,
        pre_wait_ms: int,
        cid: int,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        pressure: int,
        down_hold_ms: int,
        move_ms: int,
        step_ms: int,
        min_steps: int,
        up_hold_ms: int,
        post_wait_ms: int,
    ) -> tuple[int, int]:
        """Emit an interpolated swipe serialized with MaaTouch ``w <ms>`` FIFO waits."""
        steps = max(min_steps, round(move_ms / max(10, step_ms)))
        step_w = max(10, round(move_ms / steps))
        lines: list[str] = []
        if pre_wait_ms > 0:
            lines.append(f"w {pre_wait_ms}")
        lines.extend([f"d {cid} {x0} {y0} {pressure}", "c"])
        if down_hold_ms > 0:
            lines.append(f"w {down_hold_ms}")
        for step_idx in range(1, steps + 1):
            t = step_idx / steps
            xk = round(x0 + (x1 - x0) * t)
            yk = round(y0 + (y1 - y0) * t)
            lines.extend([f"m {cid} {xk} {yk} {pressure}", "c", f"w {step_w}"])
        if up_hold_ms > 0:
            lines.append(f"w {up_hold_ms}")
        lines.extend([f"u {cid}", "c"])
        if post_wait_ms > 0:
            lines.extend([f"w {post_wait_ms}", "c"])
        total_ms = max(0, down_hold_ms) + (steps * step_w) + max(0, up_hold_ms)
        queued_ms = max(0, pre_wait_ms) + total_ms + max(0, post_wait_ms)
        now = self.now_fn()
        self._fifo_drain_until = max(now, self._fifo_drain_until) + (queued_ms / 1000.0)
        self._expect_capture_ready_at(self._fifo_drain_until)
        self._write(("\n".join(lines) + "\n").encode("ascii"), flush=True)
        return steps, total_ms

    def _emit_stretched_drag(
        self,
        *,
        cid: int,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        pressure: int,
        orig_ms: float,
    ) -> None:
        cfg = self.config
        steps, total_ms = self._emit_w_interpolated_swipe(
            pre_wait_ms=max(0, math.ceil((self._pause_render_until - max(self.now_fn(), self._fifo_drain_until)) * 1000)),
            cid=cid,
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
            pressure=pressure,
            down_hold_ms=cfg.drag_down_hold_ms,
            move_ms=cfg.drag_move_ms,
            step_ms=cfg.drag_step_ms,
            min_steps=8,
            up_hold_ms=cfg.drag_up_hold_ms,
            post_wait_ms=0,
        )
        self.stretched_drag_count += 1
        dist = math.hypot(x1 - x0, y1 - y0)
        self._log_event(
            f"STRETCHED drag ({x0},{y0})->({x1},{y1}) cid={cid} p={pressure} dist={dist:.0f}px "
            f"orig={orig_ms:.0f}ms stretched={total_ms}ms steps={steps}"
        )

    def _emit_stretched_swipe(
        self,
        *,
        cid: int,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        pressure: int,
        orig_ms: float,
    ) -> None:
        cfg = self.config
        steps, total_ms = self._emit_w_interpolated_swipe(
            pre_wait_ms=cfg.dir_swipe_pre_settle_ms,
            cid=cid,
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
            pressure=pressure,
            down_hold_ms=cfg.down_hold_ms,
            move_ms=cfg.move_ms,
            step_ms=cfg.dir_swipe_step_ms,
            min_steps=4,
            up_hold_ms=cfg.up_hold_ms,
            post_wait_ms=cfg.dir_swipe_post_settle_ms,
        )
        self.stretched_count += 1
        dist = math.hypot(x1 - x0, y1 - y0)
        self._log_event(
            f"STRETCHED dir_swipe ({x0},{y0})->({x1},{y1}) cid={cid} p={pressure} dist={dist:.0f}px "
            f"orig={orig_ms:.0f}ms pre_wait={cfg.dir_swipe_pre_settle_ms}ms "
            f"stretched={total_ms}ms post={cfg.dir_swipe_post_settle_ms}ms steps={steps}"
        )

    def _stream_gesture_remainder(
        self,
        *,
        cid: int,
        x0: int,
        y0: int,
        last_x: int,
        last_y: int,
        had_m: bool,
        d_out_mono: float,
        w_ms: int = 0,
        pause_click: bool = False,
    ) -> None:
        """Stream an active touch gesture through without buffering until its ``u``."""
        cfg = self.config
        while True:
            item = self._next_item()
            if item is _EOF or item is _TIMEOUT:
                return
            ts, raw = item
            parsed = parse_touch_line(raw)
            if parsed is None:
                self._write(raw, flush=True)
                if raw.strip() == b"r":
                    self._last_swipe_was_drag = False
                    return
                continue
            op = parsed[0]
            if op == "m" and parsed[1] == cid:
                last_x, last_y = parsed[2], parsed[3]
                had_m = True
                self._write(raw)
            elif op == "w":
                w_ms += max(0, int(parsed[1]))
                self._write(raw)
            elif op == "c":
                self._write(raw, flush=True)
            elif op == "u" and parsed[1] == cid:
                has_c = self._consume_trailing_commit()
                dist = math.hypot(last_x - x0, last_y - y0)
                is_drag = had_m and dist >= cfg.swipe_min_dist_px
                if is_drag:
                    if cfg.tile_drag_hold_ms > 0:
                        self._write(f"w {cfg.tile_drag_hold_ms}\n".encode("ascii"))
                    self._write(raw + (b"c\n" if has_c else b""), flush=True)
                    self._last_swipe_in_mono = ts
                    self._last_swipe_was_drag = False
                    self._log_event(
                        f"DRAG ({x0},{y0})->({last_x},{last_y}) dist={dist:.0f}px w_ms={w_ms} hold={cfg.tile_drag_hold_ms}ms"
                    )
                else:
                    now_u = self.now_fn()
                    hold_ms = cfg.pause_click_hold_ms if pause_click else cfg.min_click_hold_ms
                    if pause_click:
                        # A committed device-side wait also protects the tap if ADB
                        # delivers both halves together during a scheduling stall.
                        pad_ms = max(0, hold_ms - w_ms)
                        if pad_ms:
                            self._write(f"w {pad_ms}\nc\n".encode("ascii"), flush=True)
                    elif now_u < self._fifo_drain_until and w_ms < hold_ms:
                        pad_ms = hold_ms - w_ms
                        self._write(f"w {pad_ms}\n".encode("ascii"))
                        self._fifo_drain_until += pad_ms / 1000.0
                    effective_hold_ms = max(float(w_ms), (now_u - d_out_mono) * 1000.0)
                    self._sleep_ms(hold_ms - effective_hold_ms)
                    if pause_click:
                        release_at = max(self.now_fn(), now_u + pad_ms / 1000.0)
                        self._pause_render_until = release_at + cfg.pause_settle_ms / 1000.0
                        self._expect_capture_ready_at(self._pause_render_until)
                    self._write(raw + (b"c\n" if has_c else b""), flush=True)
                    self._last_swipe_was_drag = False
                return
            elif op == "d":
                self._peek = item
                return
            else:
                self._write(raw, flush=(op == "c"))

    def _buffer_gesture_until_up(
        self,
        t_d: float,
        raw_d: bytes,
        parsed_d: tuple[Any, ...],
    ) -> tuple[list[tuple[float, bytes, tuple[Any, ...] | None]], int, int, bool, int, float | None, bool]:
        """Buffer one complete gesture until its ``u`` (plus trailing ``c``) or deadline."""
        cfg = self.config
        _, cid, x0, y0, _ = parsed_d
        buffered: list[tuple[float, bytes, tuple[Any, ...] | None]] = [(t_d, raw_d, parsed_d)]
        last_x, last_y = x0, y0
        had_m = False
        w_ms = 0
        t_u: float | None = None
        saw_eof = False
        deadline = t_d + (cfg.buffer_deadline_ms / 1000.0)

        while True:
            remaining = deadline - self.now_fn()
            if remaining <= 0:
                break
            item = self._next_item(timeout_s=remaining)
            if item is _EOF:
                saw_eof = True
                break
            if item is _TIMEOUT:
                saw_eof = False
                break
            ts, raw = item
            parsed = parse_touch_line(raw)
            if parsed is None:
                buffered.append((ts, raw, None))
                break
            op = parsed[0]
            if op == "m" and parsed[1] == cid:
                last_x, last_y = parsed[2], parsed[3]
                had_m = True
                buffered.append((ts, raw, parsed))
            elif op == "w":
                w_ms += max(0, int(parsed[1]))
                buffered.append((ts, raw, parsed))
            elif op == "c":
                buffered.append((ts, raw, parsed))
            elif op == "u" and parsed[1] == cid:
                t_u = ts
                buffered.append((ts, raw, parsed))
                if self._consume_trailing_commit():
                    buffered.append((self.now_fn(), b"c\n", ("c",)))
                break
            elif op == "d":
                self._peek = item
                break
            else:
                buffered.append((ts, raw, parsed))

        return buffered, last_x, last_y, had_m, w_ms, t_u, saw_eof

    def _replay_buffered_gesture(
        self,
        *,
        buffered: list[tuple[float, bytes, tuple[Any, ...] | None]],
        cid: int,
        x0: int,
        y0: int,
        last_x: int,
        last_y: int,
        had_m: bool,
        t_u: float | None,
        saw_eof: bool,
        swipe_counts_as_drag: bool,
    ) -> None:
        """Replay a non-stretched buffered gesture cleanly (or stream its remainder)."""
        cfg = self.config
        dist = math.hypot(last_x - x0, last_y - y0)
        d_out_mono = self.now_fn()
        replay_w_ms = 0
        for idx, (_, raw, parsed) in enumerate(buffered):
            if idx == 0:
                d_out_mono = self.now_fn()
            if parsed is not None and parsed[0] == "w":
                replay_w_ms += max(0, int(parsed[1]))
            if parsed is not None and parsed[0] == "u" and not had_m:
                now_u = self.now_fn()
                if now_u < self._fifo_drain_until and replay_w_ms < cfg.min_click_hold_ms:
                    fifo_pad = int(math.ceil(cfg.min_click_hold_ms - replay_w_ms))
                    if fifo_pad > 0:
                        self._write(f"w {fifo_pad}\n".encode("ascii"))
                        self._fifo_drain_until += fifo_pad / 1000.0
                effective_hold_ms = max(float(replay_w_ms), (now_u - d_out_mono) * 1000.0)
                self._sleep_ms(cfg.min_click_hold_ms - effective_hold_ms)
            self._write(raw, flush=(parsed == ("c",) or parsed is None))
            if parsed is None and raw.strip() == b"r":
                self._last_swipe_was_drag = False
                return

        if t_u is None and not saw_eof:
            self._stream_gesture_remainder(
                cid=cid,
                x0=x0,
                y0=y0,
                last_x=last_x,
                last_y=last_y,
                had_m=had_m,
                d_out_mono=d_out_mono,
                w_ms=replay_w_ms,
            )
            return

        if swipe_counts_as_drag and t_u is not None and had_m and dist >= cfg.swipe_min_dist_px:
            self._last_swipe_in_mono = t_u
            self._last_drag_end = (last_x, last_y)
            self._last_swipe_was_drag = True
        else:
            self._last_swipe_was_drag = False

    def _handle_candidate_drag(self, t_d: float, raw_d: bytes, parsed_d: tuple[Any, ...]) -> None:
        cfg = self.config
        _, cid, x0, y0, pressure = parsed_d
        buffered, last_x, last_y, had_m, w_ms, t_u, saw_eof = self._buffer_gesture_until_up(t_d, raw_d, parsed_d)
        dist = math.hypot(last_x - x0, last_y - y0)
        wall_ms = ((t_u - t_d) * 1000.0) if t_u is not None else 9999.0
        orig_ms = max(wall_ms, float(w_ms))
        if (
            t_u is not None
            and had_m
            and dist >= cfg.swipe_min_dist_px
            and orig_ms <= cfg.drag_max_orig_ms
            and last_y < cfg.drag_dock_min_y
        ):
            self._emit_stretched_drag(
                cid=cid,
                x0=x0,
                y0=y0,
                x1=last_x,
                y1=last_y,
                pressure=pressure,
                orig_ms=orig_ms,
            )
            self._last_swipe_in_mono = t_u
            self._last_drag_end = (last_x, last_y)
            self._last_swipe_was_drag = True
            return

        if had_m and dist >= cfg.swipe_min_dist_px:
            self._log_event(
                f"SKIP_DRAG ({x0},{y0})->({last_x},{last_y}) dist={dist:.0f}px "
                f"orig={orig_ms:.0f}ms w_ms={w_ms} t_u={t_u is not None}"
            )
        self._replay_buffered_gesture(
            buffered=buffered,
            cid=cid,
            x0=x0,
            y0=y0,
            last_x=last_x,
            last_y=last_y,
            had_m=had_m,
            t_u=t_u,
            saw_eof=saw_eof,
            swipe_counts_as_drag=True,
        )

    def _handle_candidate_dir_swipe(self, t_d: float, raw_d: bytes, parsed_d: tuple[Any, ...]) -> None:
        cfg = self.config
        _, cid, x0, y0, pressure = parsed_d
        buffered, last_x, last_y, had_m, w_ms, t_u, saw_eof = self._buffer_gesture_until_up(t_d, raw_d, parsed_d)
        dist = math.hypot(last_x - x0, last_y - y0)
        wall_ms = ((t_u - t_d) * 1000.0) if t_u is not None else 9999.0
        orig_ms = max(wall_ms, float(w_ms))
        if t_u is not None and had_m and dist >= cfg.swipe_min_dist_px and orig_ms <= cfg.dir_swipe_max_orig_ms:
            self._emit_stretched_swipe(
                cid=cid,
                x0=x0,
                y0=y0,
                x1=last_x,
                y1=last_y,
                pressure=pressure,
                orig_ms=orig_ms,
            )
            self._last_swipe_was_drag = False
            return

        self._log_event(
            f"SKIP_CANDIDATE ({x0},{y0})->({last_x},{last_y}) dist={dist:.0f}px "
            f"orig={orig_ms:.0f}ms w_ms={w_ms} had_m={had_m} t_u={t_u is not None}"
        )
        self._replay_buffered_gesture(
            buffered=buffered,
            cid=cid,
            x0=x0,
            y0=y0,
            last_x=last_x,
            last_y=last_y,
            had_m=had_m,
            t_u=t_u,
            saw_eof=saw_eof,
            swipe_counts_as_drag=False,
        )

    def run(self) -> None:
        self._log_event("PACER_STARTED")
        reader = threading.Thread(target=self._reader_loop, name="maatouch-pacer-reader", daemon=True)
        reader.start()

        while True:
            item = self._next_item()
            if item is _EOF or item is _TIMEOUT:
                break
            ts, raw = item
            parsed = parse_touch_line(raw)
            if parsed is None or parsed[0] != "d":
                if raw.strip() == b"r":
                    self._last_swipe_was_drag = False
                self._write(raw, flush=(parsed in (("c",), None) or (parsed is not None and parsed[0] == "w")))
                continue

            _, cid, x0, y0, _ = parsed
            since_drag_ms = (ts - self._last_swipe_in_mono) * 1000.0
            pause_click = _is_pause_button(x0, y0)
            if (
                not pause_click
                and self._last_swipe_was_drag
                and self._last_drag_end is not None
                and math.dist(self._last_drag_end, (x0, y0)) <= 100
                and 0.0 <= since_drag_ms <= self.config.dir_swipe_pair_window_ms
            ):
                self._handle_candidate_dir_swipe(ts, raw, parsed)
            elif y0 >= self.config.drag_dock_min_y:
                self._handle_candidate_drag(ts, raw, parsed)
            else:
                if pause_click:
                    # Keep the entire tap out of the device FIFO until the
                    # preceding deploy settles. Also cover the check triggered
                    # by MaaCore while this tap is still waiting to be sent.
                    start = max(self.now_fn(), self._fifo_drain_until, self._pause_render_until)
                    self._expect_capture_ready_at(
                        start + (self.config.pause_click_hold_ms + self.config.pause_settle_ms) / 1000.0
                    )
                    self._sleep_ms((start - self.now_fn()) * 1000.0)
                d_out_mono = self.now_fn()
                self._write(raw, flush=False)
                self._stream_gesture_remainder(
                    cid=cid,
                    x0=x0,
                    y0=y0,
                    last_x=x0,
                    last_y=y0,
                    had_m=False,
                    d_out_mono=d_out_mono,
                    pause_click=pause_click,
                )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    real_adb = os.environ.get("MAA_REAL_ADB", "adb").strip() or "adb"
    joined = " ".join(args)
    barrier_path = _capture_barrier_path(args, real_adb)
    if "MaaTouch.App" not in joined:
        if barrier_path is not None and re.search(r"\bscreencap\b", joined):
            _wait_for_capture_barrier(barrier_path)
        os.execvp(real_adb, [real_adb, *args])
        return 127

    proc = subprocess.Popen(
        [real_adb, *args],
        stdin=subprocess.PIPE,
        close_fds=True,
        bufsize=0,
    )
    assert proc.stdin is not None

    def _cleanup_child() -> int:
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            return int(proc.wait(timeout=2.0))
        except subprocess.TimeoutExpired:
            pass
        try:
            proc.terminate()
            return int(proc.wait(timeout=1.5))
        except Exception:
            pass
        try:
            proc.kill()
            return int(proc.wait(timeout=1.5))
        except Exception:
            return 1

    def _on_signal(_signum: int, _frame: Any) -> None:
        raise SystemExit(143)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _on_signal)
        except Exception:
            pass

    try:
        def publish(deadline: float) -> None:
            if barrier_path is not None:
                _publish_capture_barrier(barrier_path, deadline)

        pacer = MaaTouchPacer(
            sys.stdin.buffer.raw, proc.stdin, capture_barrier=publish, child_alive=lambda: proc.poll() is None
        )
        pacer.run()
    except (BrokenPipeError, OSError) as exc:
        print(f"MaaTouch pacer: {exc}", file=sys.stderr)
        return 1
    finally:
        rc = _cleanup_child()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

"""Low-latency Annex-B H.264 broadcasting for a single ADB target."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
import json
import os
import re
import selectors
import subprocess
import threading
import time
from typing import Any

from ..contracts import SCREEN_HEIGHT, SCREEN_WIDTH

AccessUnit = tuple[bool, bytes, str]
_START_CODE = b"\x00\x00\x00\x01"
_START_CODES = re.compile(rb"\x00\x00\x00?\x01")
_DEFAULT_CODEC = "avc1.42c029"
_MAX_TAIL_BYTES = 4 * 1024 * 1024
_MAX_SLICES = 64


class AnnexBAccessUnitSplitter:
    """Split screenrecord's Annex-B stream into pictures, including multi-slice pictures."""

    def __init__(self) -> None:
        self.codec = _DEFAULT_CODEC
        self.sps = b""
        self.pps = b""
        self._tail = bytearray()
        self._in_nal = False
        self._slices: list[bytes] = []
        self._keyframe = False

    def _finish(self, output: list[AccessUnit]) -> None:
        if not self._slices:
            return
        if not self._keyframe or (self.sps and self.pps):
            prefix = _START_CODE + self.sps + _START_CODE + self.pps if self._keyframe else b""
            output.append((self._keyframe, prefix + b"".join(self._slices), self.codec))
        self._slices.clear()
        self._keyframe = False

    @staticmethod
    def _boundary(nal: bytes | bytearray) -> bool:
        if not nal:
            return False
        kind = nal[0] & 31
        # first_mb_in_slice is an unsigned Exp-Golomb value. Its first bit
        # is set exactly when it is zero, at the start of a new picture.
        return kind in (7, 8, 9) or (kind in (1, 5) and len(nal) > 1 and bool(nal[1] & 0x80))

    def _consume(self, nal: bytes, output: list[AccessUnit]) -> None:
        if not nal:
            return
        if self._boundary(nal):
            self._finish(output)
        kind = nal[0] & 31
        if kind == 7 and len(nal) >= 4:
            self.sps = nal
            self.codec = "avc1." + nal[1:4].hex()
        elif kind == 8:
            self.pps = nal
        elif kind in (1, 5) and len(nal) > 1:
            if len(self._slices) >= _MAX_SLICES:
                self._slices.clear()
                self._keyframe = False
            self._slices.append(_START_CODE + nal)
            self._keyframe |= kind == 5

    def feed(self, chunk: bytes) -> list[AccessUnit]:
        output: list[AccessUnit] = []
        search_from = max(0, len(self._tail) - 3)
        self._tail.extend(chunk)
        if len(self._tail) > _MAX_TAIL_BYTES:
            del self._tail[:-3]
            self._in_nal = False
            self._slices.clear()
            self._keyframe = False
            return output
        start = 0 if self._in_nal else None
        for match in _START_CODES.finditer(self._tail, search_from):
            if start is not None:
                self._consume(bytes(self._tail[start : match.start()]), output)
            start = match.end()
        if start is None:
            # Keep enough bytes to recognize a split start code next time.
            del self._tail[:-3]
        else:
            del self._tail[:start]
            self._in_nal = True
            if self._boundary(self._tail):
                self._finish(output)
        return output

    def flush(self) -> list[AccessUnit]:
        """Finish the last picture at screenrecord EOF or a gap between writes."""
        output: list[AccessUnit] = []
        if self._in_nal:
            nal = bytes(self._tail).rstrip(b"\x00")
            if len(nal) > 1:
                self._consume(nal, output)
                # Trailing Annex-B zeros may also start the next split prefix.
                self._tail[:] = b"\x00" * min(3, len(self._tail) - len(nal))
                self._in_nal = False
        self._finish(output)
        return output


@dataclass
class _Subscriber:
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[bytes]
    waiting_for_keyframe: bool = True
    active: bool = True
    pending: deque[tuple[bytes, bytes | None]] = field(default_factory=deque)
    pending_gap: bool = False
    scheduled: bool = False


class H264StreamHub:
    """Share one ``adb exec-out screenrecord`` reader among attached WebSocket clients."""

    _QUEUE_SIZE = 6
    _IDLE_SECONDS = 0.120
    _KEYFRAME_MAX_AGE = 1.0
    _FIRST_FRAME_STALL_SECONDS = 10.0
    _FRAME_STALL_SECONDS = 5.0
    _BACKOFF_INITIAL_S = 0.25
    _BACKOFF_MAX_S = 5.0

    def __init__(
        self,
        adb_target: str,
        bitrate: int = 2_500_000,
        time_limit: int = 175,
        *,
        adb_path: str = "adb",
        width: int = SCREEN_WIDTH,
        height: int = SCREEN_HEIGHT,
        fps: int = 24,
        process_factory: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
    ) -> None:
        self.adb_path = adb_path
        self.adb_target = adb_target
        self._width = int(width)
        self._height = int(height)
        self._fps = int(fps)

        cmd = [
            adb_path,
            "-s",
            adb_target,
            "exec-out",
            "screenrecord",
            "--output-format=h264",
            "--bit-rate",
            str(int(bitrate)),
            "--time-limit",
            str(int(time_limit)),
        ]
        if (self._width, self._height) != (SCREEN_WIDTH, SCREEN_HEIGHT):
            cmd.extend(["--size", f"{self._width}x{self._height}"])
        cmd.append("-")
        self._command = cmd

        self._process_factory = process_factory
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._subscribers: dict[asyncio.Queue[bytes], _Subscriber] = {}
        self._thread: threading.Thread | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._restart_requested = False
        self._closed = False
        self._keyframe_time = 0.0
        self._replay: list[bytes] = []
        self._codec = ""
        self._frames_sent = 0
        self._restarts = 0
        self._last_error = ""

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": self._thread is not None and bool(self._subscribers) and not self._closed,
                "closed": self._closed,
                "subscribers": len(self._subscribers),
                "codec": self._codec,
                "width": self._width,
                "height": self._height,
                "fps": self._fps,
                "frames_sent": self._frames_sent,
                "restarts": self._restarts,
                "last_error": self._last_error,
            }

    def _start_worker(self) -> None:
        self._thread = threading.Thread(target=self._run, name="adb-screenrecord", daemon=True)
        self._thread.start()

    def subscribe(self) -> asyncio.Queue[bytes]:
        queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=self._QUEUE_SIZE)
        subscriber = _Subscriber(asyncio.get_running_loop(), queue)
        with self._lock:
            if self._closed:
                raise RuntimeError("H264StreamHub is closed")
            self._subscribers[queue] = subscriber
            if self._thread is None:
                self._start_worker()
            elif self._replay and time.monotonic() - self._keyframe_time <= self._KEYFRAME_MAX_AGE:
                for packet in self._replay:
                    queue.put_nowait(packet)
                subscriber.waiting_for_keyframe = False
            elif self._process is not None and not self._restart_requested:
                # A keyframe alone cannot seed a new viewer if intervening
                # reference pictures no longer fit in its queue.
                self._request_restart()
        return queue

    def unsubscribe(self, queue: asyncio.Queue[bytes]) -> None:
        with self._lock:
            subscriber = self._subscribers.pop(queue, None)
            if subscriber is None:
                return
            subscriber.active = False
            subscriber.pending.clear()
            if not self._subscribers:
                self._request_restart()

    def close(self, timeout_s: float = 2.0) -> None:
        """Stop streaming and cleanly terminate the reader thread/subprocess (FastAPI shutdown)."""
        with self._lock:
            self._closed = True
            for subscriber in tuple(self._subscribers.values()):
                subscriber.active = False
                subscriber.pending.clear()
            self._subscribers.clear()
            self._request_restart()
            worker = self._thread
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=max(0.0, float(timeout_s)))

    def _request_restart(self) -> None:
        self._restart_requested = True
        self._replay.clear()
        self._wake.set()
        if self._process is not None:
            try:
                self._process.terminate()
            except (ProcessLookupError, OSError):
                pass

    @staticmethod
    def _drop_deltas(subscriber: _Subscriber) -> None:
        queue = subscriber.queue
        bootstrap: list[bytes] = []
        while not queue.empty():
            packet = queue.get_nowait()
            if packet[0] != 0:
                bootstrap.append(packet)
        for packet in bootstrap:
            queue.put_nowait(packet)
        # Later deltas may reference an evicted picture.
        subscriber.waiting_for_keyframe = True

    @classmethod
    def _offer(cls, subscriber: _Subscriber, packet: bytes, metadata: bytes | None) -> None:
        queue = subscriber.queue
        if metadata is not None:
            while not queue.empty():
                queue.get_nowait()
            queue.put_nowait(metadata)
            queue.put_nowait(packet)
            subscriber.waiting_for_keyframe = False
        elif not subscriber.waiting_for_keyframe:
            if queue.full():
                cls._drop_deltas(subscriber)
            else:
                queue.put_nowait(packet)

    def _drain_pending(self, subscriber: _Subscriber) -> None:
        with self._lock:
            batch, gap = subscriber.pending, subscriber.pending_gap
            subscriber.pending = deque()
            subscriber.pending_gap = False
            subscriber.scheduled = False
        if subscriber.active:
            for packet, metadata in batch:
                self._offer(subscriber, packet, metadata)
            if gap:
                self._drop_deltas(subscriber)

    @staticmethod
    def _pending_slots(pending: deque[tuple[bytes, bytes | None]]) -> int:
        """Count actual asyncio.Queue slots consumed by ``pending`` (keyframes enqueue metadata + packet = 2)."""
        return sum(2 if meta is not None else 1 for _, meta in pending)

    def _queue_delivery(self, subscriber: _Subscriber, packet: bytes, metadata: bytes | None) -> None:
        # Called under the hub lock. A stalled event loop gets one wake-up
        # and a bounded batch, even if the reader receives many more frames.
        if metadata is not None:
            subscriber.pending.clear()
            subscriber.pending_gap = False
        if subscriber.pending_gap:
            return
        needed_slots = 2 if metadata is not None else 1
        if self._pending_slots(subscriber.pending) + needed_slots > self._QUEUE_SIZE:
            subscriber.pending = deque(item for item in subscriber.pending if item[1] is not None)
            subscriber.pending_gap = True
        else:
            subscriber.pending.append((packet, metadata))
        if not subscriber.scheduled:
            subscriber.loop.call_soon_threadsafe(self._drain_pending, subscriber)
            subscriber.scheduled = True

    def _publish(self, access_units: list[AccessUnit]) -> bool:
        published = False
        for is_keyframe, data, codec in access_units:
            packet = (b"\x01" if is_keyframe else b"\x00") + data
            metadata: bytes | None = None
            with self._lock:
                if self._closed or self._restart_requested or not self._subscribers:
                    break
                if is_keyframe:
                    metadata = b"\x02" + json.dumps(
                        {
                            "type": "meta",
                            "codec": codec,
                            "width": self._width,
                            "height": self._height,
                            "fps": self._fps,
                        },
                        separators=(",", ":"),
                    ).encode("utf-8")
                    self._codec = codec
                    self._keyframe_time = time.monotonic()
                    self._replay = [metadata, packet]
                    self._last_error = ""
                elif not self._keyframe_time:
                    continue
                elif self._replay:
                    if len(self._replay) < self._QUEUE_SIZE:
                        self._replay.append(packet)
                    else:
                        self._replay.clear()
                self._frames_sent += 1
                for subscriber in tuple(self._subscribers.values()):
                    try:
                        self._queue_delivery(subscriber, packet, metadata)
                    except RuntimeError:
                        subscriber.active = False
                        self._subscribers.pop(subscriber.queue, None)
                if not self._subscribers:
                    self._request_restart()
                published = True
        return published

    def _cleanup_remote_screenrecord(self) -> None:
        """Best-effort kill orphaned remote Android screenrecord encoders on restart/close."""
        if self._process_factory is not subprocess.Popen or not self.adb_target:
            return
        try:
            subprocess.run(
                [self.adb_path, "-s", self.adb_target, "shell", "pkill", "-f", "screenrecord"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass

    def _read(self, process: subprocess.Popen[bytes]) -> bool:
        if process.stdout is None:
            raise OSError("screenrecord stdout is unavailable")
        fd = process.stdout.fileno()
        splitter = AnnexBAccessUnitSplitter()
        produced_frame = False
        idle_flushed = False
        last_frame_at = time.monotonic()
        with selectors.DefaultSelector() as sel:
            sel.register(fd, selectors.EVENT_READ)
            while True:
                with self._lock:
                    if self._closed or self._restart_requested or not self._subscribers:
                        return produced_frame
                events = sel.select(timeout=self._IDLE_SECONDS)
                if events:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        return self._publish(splitter.flush()) or produced_frame
                    idle_flushed = False
                    published = self._publish(splitter.feed(chunk))
                else:
                    published = not idle_flushed and self._publish(splitter.flush())
                    idle_flushed = True
                now = time.monotonic()
                if published:
                    produced_frame = True
                    last_frame_at = now
                stall_limit = self._FRAME_STALL_SECONDS if produced_frame else self._FIRST_FRAME_STALL_SECONDS
                if now - last_frame_at >= stall_limit:
                    reason = "after publishing frames" if produced_frame else "before first frame"
                    raise OSError(f"screenrecord stalled {reason}")

    @staticmethod
    def _reap(process: subprocess.Popen[bytes], terminate: bool) -> int:
        try:
            if terminate:
                try:
                    process.terminate()
                except (ProcessLookupError, OSError):
                    pass
            try:
                return process.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except (ProcessLookupError, OSError):
                    pass
                return process.wait(timeout=0.5)
        finally:
            if process.stdout is not None:
                try:
                    process.stdout.close()
                except OSError:
                    pass

    def _run(self) -> None:
        started = False
        backoff_s = self._BACKOFF_INITIAL_S
        try:
            while True:
                with self._lock:
                    if self._closed or not self._subscribers:
                        return
                    self._restart_requested = False
                    self._keyframe_time = 0.0
                    self._replay.clear()
                    self._wake.clear()
                process: subprocess.Popen[bytes] | None = None
                produced_frame = False
                error = ""
                try:
                    process = self._process_factory(
                        self._command,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        bufsize=0,
                    )
                    with self._lock:
                        self._process = process
                        self._restarts += int(started)
                        started = True
                    produced_frame = self._read(process)
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    error = str(exc)
                finally:
                    with self._lock:
                        requested = self._closed or self._restart_requested or not self._subscribers
                        self._process = None
                        self._replay.clear()
                    if process is not None:
                        try:
                            code = self._reap(process, terminate=requested or bool(error))
                            if not requested and not error and code:
                                error = f"screenrecord exited with status {code}"
                        except (OSError, subprocess.SubprocessError) as exc:
                            error = str(exc)
                        if requested or bool(error):
                            self._cleanup_remote_screenrecord()
                if produced_frame and not error:
                    backoff_s = self._BACKOFF_INITIAL_S
                if not requested and (error or not produced_frame):
                    with self._lock:
                        self._last_error = error or "screenrecord ended before sending a keyframe"
                    self._wake.wait(backoff_s)
                    backoff_s = min(self._BACKOFF_MAX_S, backoff_s * 2.0)
        finally:
            with self._lock:
                self._thread = None
                if not self._closed and self._subscribers:
                    self._start_worker()

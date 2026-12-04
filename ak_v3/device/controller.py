"""Zero-copy ADB DeviceController conforming to DeviceControllerProtocol.

Key design guarantees:
- Zero-copy RGBA_8888 -> BGR capture via ``adb exec-out screencap`` (12-byte &
  16-byte headers) with automatic PNG fallback and ``adb connect`` reconnect.
- NO duplicate MaaFramework AdbController (prevents dual MaaTouch contention).
- Separate read-only ``_capture_lock`` vs exclusive ``DeviceLock`` for inputs,
  so MJPEG / ``/api/frame.jpg`` never stall behind long swipes.
- Thread-safe refcounted ``external_maa_busy`` throttling both PNG and JPEG.
- Honest error reporting: never silently returns stale bytes on capture failure
  unless ``allow_stale=True`` is explicitly requested.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import io
from pathlib import Path
import shlex
import struct
import subprocess
import tempfile
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ..contracts import SCREEN_HEIGHT, SCREEN_WIDTH, DeviceControllerProtocol
from ..guard import DeviceLock

SubprocessRunner = Callable[..., subprocess.CompletedProcess[bytes]]


def decode_raw_screencap(raw: bytes) -> np.ndarray | None:
    """Decode Android ``screencap`` raw RGBA_8888 output (12- or 16-byte header) to BGR."""
    if not raw or len(raw) < 12:
        return None
    width, height, pixel_format = struct.unpack_from("<III", raw, 0)
    # Pixel format 1 == PIXEL_FORMAT_RGBA_8888 on Android/Redroid.
    if width <= 0 or height <= 0 or pixel_format != 1:
        return None
    expected_pixels_bytes = width * height * 4
    header_size = len(raw) - expected_pixels_bytes
    if header_size not in (12, 16):
        return None
    rgba = np.frombuffer(raw, dtype=np.uint8, offset=header_size).reshape((height, width, 4))
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


def _decode_png_to_bgr(png_bytes: bytes) -> np.ndarray | None:
    if not png_bytes or not png_bytes.startswith(b"\x89PNG"):
        return None
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is not None and bgr.size > 0:
        return bgr
    try:
        with Image.open(io.BytesIO(png_bytes)) as img:
            rgb = np.asarray(img.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _default_lock_path(adb_target: str) -> Path:
    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in adb_target)
    return Path(tempfile.gettempdir()) / f"dafeiyu_ak_v3_device_{safe_name}.lock"


class DeviceController(DeviceControllerProtocol):
    """ADB-backed controller implementing ``DeviceControllerProtocol``."""

    def __init__(
        self,
        adb_target: str = "redroid:5555",
        *,
        adb_path: str = "adb",
        device_lock: DeviceLock | None = None,
        lock_path: Path | None = None,
        lock_timeout_s: float = 5.0,
        maa_throttle_age_s: float = 0.8,
        runner: SubprocessRunner | None = None,
    ) -> None:
        self.adb_path: str = adb_path
        self.adb_target: str = adb_target
        self.connected: bool = False

        self._lock_timeout_s = float(lock_timeout_s)
        self._maa_throttle_age_s = float(maa_throttle_age_s)
        self._runner: SubprocessRunner = runner or subprocess.run

        if device_lock is not None:
            self._device_lock = device_lock
        else:
            self._device_lock = DeviceLock(lock_path or _default_lock_path(adb_target))

        self._capture_lock = threading.Lock()
        self._freshness_lock = threading.Lock()
        self._busy_lock = threading.Lock()
        self._external_maa_busy_count: int = 0

        self._last_bgr: np.ndarray | None = None
        self._last_png: bytes | None = None
        self._last_jpeg: bytes | None = None
        self._last_jpeg_quality: int | None = None
        self._last_ts: float = 0.0
        self._freshness_gen: int = 0
        self._frame_seq: int = 0
        self._phys_width: int = 0
        self._phys_height: int = 0

    @property
    def device_lock(self) -> DeviceLock:
        return self._device_lock

    @property
    def external_maa_busy(self) -> bool:
        with self._busy_lock:
            return self._external_maa_busy_count > 0

    def set_external_maa_busy(self, busy: bool) -> None:
        """Refcounted busy flag so nested external MAA jobs throttle safely and invalidate pre-MAA frames on exit."""
        became_idle = False
        with self._busy_lock:
            if busy:
                self._external_maa_busy_count += 1
            else:
                prev = self._external_maa_busy_count
                self._external_maa_busy_count = max(0, prev - 1)
                became_idle = prev > 0 and self._external_maa_busy_count == 0
        if became_idle:
            self._invalidate_freshness()

    @contextmanager
    def _input_guard(self, *, acquire_lock: bool, owner: str) -> Iterator[None]:
        if not acquire_lock or self._device_lock.held_by_current_thread():
            yield
            return
        with self._device_lock.acquire(timeout_s=self._lock_timeout_s, owner=owner):
            yield

    def _run_raw_cmd(self, cmd: list[str], timeout: float) -> subprocess.CompletedProcess[bytes]:
        return self._runner(cmd, capture_output=True, timeout=timeout)

    def _run_adb(self, *args: str, timeout: float = 10.0) -> subprocess.CompletedProcess[bytes]:
        cmd = [self.adb_path, "-s", self.adb_target, *args]
        return self._run_raw_cmd(cmd, timeout=timeout)

    def _reconnect_adb(self) -> bool:
        try:
            proc = self._run_raw_cmd([self.adb_path, "connect", self.adb_target], timeout=8.0)
        except (OSError, subprocess.SubprocessError):
            self.connected = False
            return False
        combined = (proc.stdout + proc.stderr).decode("utf-8", errors="ignore").lower()
        ok = proc.returncode == 0 and ("connected" in combined or "already connected" in combined)
        self.connected = ok
        return ok

    def ensure_connected(self) -> bool:
        try:
            state = self._run_adb("get-state", timeout=5.0)
            if state.returncode == 0 and b"device" in state.stdout.lower():
                self.connected = True
                return True
        except (OSError, subprocess.SubprocessError):
            pass
        return self._reconnect_adb()

    def _invalidate_freshness(self) -> None:
        with self._freshness_lock:
            self._freshness_gen += 1
            self._last_ts = 0.0

    def _scale_xy(self, x: int, y: int) -> tuple[int, int]:
        ix, iy = int(x), int(y)
        pw, ph = self._phys_width, self._phys_height
        if pw >= 320 and ph >= 320 and (pw != SCREEN_WIDTH or ph != SCREEN_HEIGHT):
            sx = max(0, min(pw - 1, int(round(ix * pw / float(SCREEN_WIDTH)))))
            sy = max(0, min(ph - 1, int(round(iy * ph / float(SCREEN_HEIGHT)))))
            return sx, sy
        return ix, iy

    def _cache_frame_locked(
        self,
        *,
        bgr: np.ndarray,
        png: bytes | None = None,
        start_gen: int | None = None,
    ) -> None:
        self._last_bgr = bgr
        self._last_png = png
        self._last_jpeg = None
        self._last_jpeg_quality = None
        if bgr.ndim >= 2 and bgr.shape[0] > 0 and bgr.shape[1] > 0:
            self._phys_height, self._phys_width = int(bgr.shape[0]), int(bgr.shape[1])
        with self._freshness_lock:
            self._frame_seq += 1
            if start_gen is None or self._freshness_gen == start_gen:
                self._last_ts = time.monotonic()
            else:
                self._last_ts = 0.0
        self.connected = True

    def _capture_once_locked(self) -> bool:
        with self._freshness_lock:
            start_gen = self._freshness_gen

        # Primary hot path: zero-copy raw RGBA_8888 screencap.
        try:
            raw = self._run_adb("exec-out", "screencap", timeout=8.0)
            if raw.returncode == 0:
                bgr = decode_raw_screencap(raw.stdout)
                if bgr is not None:
                    self._cache_frame_locked(bgr=bgr, start_gen=start_gen)
                    return True
        except (OSError, subprocess.SubprocessError, cv2.error):
            pass

        # Fallback: PNG screencap with auto reconnect retry.
        for attempt in range(2):
            if attempt > 0:
                self._reconnect_adb()
            try:
                png = self._run_adb("exec-out", "screencap", "-p", timeout=8.0)
            except (OSError, subprocess.SubprocessError):
                continue
            if png.returncode == 0 and png.stdout.startswith(b"\x89PNG"):
                bgr = _decode_png_to_bgr(png.stdout)
                if bgr is not None:
                    self._cache_frame_locked(bgr=bgr, png=png.stdout, start_gen=start_gen)
                    return True

        with self._freshness_lock:
            self._last_ts = 0.0
        self.connected = False
        return False

    def _ensure_frame_locked(self, max_age: float) -> bool:
        with self._freshness_lock:
            last_ts = self._last_ts
        if (
            self._last_bgr is not None
            and last_ts > 0.0
            and max_age > 0.0
            and (time.monotonic() - last_ts) < max_age
        ):
            return True
        return self._capture_once_locked()

    def _encode_bgr(self, bgr: np.ndarray, extension: str, quality: int = 80) -> bytes | None:
        options = (
            [cv2.IMWRITE_JPEG_QUALITY, int(max(1, min(100, quality)))]
            if extension == ".jpg"
            else [cv2.IMWRITE_PNG_COMPRESSION, 1]
        )
        try:
            ok, encoded = cv2.imencode(extension, bgr, options)
            if ok:
                return encoded.tobytes()
        except cv2.error:
            pass
        try:
            rgb = bgr[:, :, ::-1]
            buf = io.BytesIO()
            fmt = "JPEG" if extension == ".jpg" else "PNG"
            kwargs: dict[str, Any] = {"quality": quality} if fmt == "JPEG" else {"compress_level": 1}
            Image.fromarray(rgb).save(buf, format=fmt, **kwargs)
            return buf.getvalue()
        except Exception:
            return None

    def screencap_bgr(
        self,
        max_age: float = 0.0,
        allow_stale: bool = False,
        *,
        bypass_throttle: bool = False,
    ) -> np.ndarray | None:
        frame, _, _ = self.screencap_bgr_with_seq(
            max_age=max_age,
            allow_stale=allow_stale,
            bypass_throttle=bypass_throttle,
        )
        return frame

    def screencap_bgr_with_seq(
        self,
        max_age: float = 0.0,
        allow_stale: bool = False,
        *,
        bypass_throttle: bool = False,
    ) -> tuple[np.ndarray | None, int, float]:
        """Return ``(frame_bgr, monotonic_frame_seq, captured_monotonic_ts)``."""
        eff_age = max(0.0, float(max_age))
        if self.external_maa_busy and not bypass_throttle:
            eff_age = max(eff_age, self._maa_throttle_age_s)

        with self._capture_lock:
            refreshed = self._ensure_frame_locked(eff_age)
            with self._freshness_lock:
                seq = int(self._frame_seq)
                ts = float(self._last_ts)
            if refreshed and self._last_bgr is not None:
                return self._last_bgr.copy(), seq, ts
            if allow_stale and self._last_bgr is not None:
                return self._last_bgr.copy(), seq, ts
            return None, seq, ts

    def screencap_jpeg(
        self,
        quality: int = 80,
        max_age: float = 0.25,
        allow_stale: bool = False,
    ) -> bytes | None:
        eff_age = max(0.0, float(max_age))
        if self.external_maa_busy:
            eff_age = max(eff_age, self._maa_throttle_age_s)

        with self._capture_lock:
            refreshed = self._ensure_frame_locked(eff_age)
            if not refreshed and not allow_stale:
                return None
            if self._last_bgr is None:
                return None
            if self._last_jpeg is None or self._last_jpeg_quality != quality:
                encoded = self._encode_bgr(self._last_bgr, ".jpg", quality=quality)
                if encoded is None:
                    return None
                self._last_jpeg = encoded
                self._last_jpeg_quality = quality
            return self._last_jpeg

    def screencap_png(self, max_age: float = 0.0, allow_stale: bool = False) -> bytes | None:
        eff_age = max(0.0, float(max_age))
        if self.external_maa_busy:
            eff_age = max(eff_age, self._maa_throttle_age_s)

        with self._capture_lock:
            refreshed = self._ensure_frame_locked(eff_age)
            if not refreshed and not allow_stale:
                return None
            if self._last_png is None:
                if self._last_bgr is None:
                    return None
                self._last_png = self._encode_bgr(self._last_bgr, ".png")
            return self._last_png

    def tap(self, x: int, y: int, *, acquire_lock: bool = True) -> bool:
        sx, sy = self._scale_xy(x, y)
        with self._input_guard(acquire_lock=acquire_lock, owner="DeviceController.tap"):
            try:
                proc = self._run_adb("shell", "input", "tap", str(sx), str(sy), timeout=6.0)
            except (OSError, subprocess.SubprocessError):
                self.connected = False
                return False
            ok = proc.returncode == 0
            if ok:
                self.connected = True
                self._invalidate_freshness()
            return ok

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 300,
        *,
        acquire_lock: bool = True,
    ) -> bool:
        dur = max(1, int(duration_ms))
        timeout_s = max(8.0, dur / 1000.0 + 5.0)
        sx1, sy1 = self._scale_xy(x1, y1)
        sx2, sy2 = self._scale_xy(x2, y2)
        with self._input_guard(acquire_lock=acquire_lock, owner="DeviceController.swipe"):
            try:
                proc = self._run_adb(
                    "shell",
                    "input",
                    "swipe",
                    str(sx1),
                    str(sy1),
                    str(sx2),
                    str(sy2),
                    str(dur),
                    timeout=timeout_s,
                )
            except (OSError, subprocess.SubprocessError):
                self.connected = False
                return False
            ok = proc.returncode == 0
            if ok:
                self.connected = True
                self._invalidate_freshness()
            return ok

    def keyevent(self, keycode: str | int, *, acquire_lock: bool = True) -> bool:
        safe_key = str(keycode).strip()
        if not safe_key or any(ch.isspace() for ch in safe_key):
            return False
        with self._input_guard(acquire_lock=acquire_lock, owner="DeviceController.keyevent"):
            try:
                proc = self._run_adb(
                    "shell",
                    "input",
                    "keyevent",
                    shlex.quote(safe_key),
                    timeout=6.0,
                )
            except (OSError, subprocess.SubprocessError):
                self.connected = False
                return False
            ok = proc.returncode == 0
            if ok:
                self.connected = True
                self._invalidate_freshness()
            return ok

    def input_text(self, text: str, *, acquire_lock: bool = True) -> bool:
        if not text or "\x00" in text:
            return False
        cleaned = text.replace("\r", "").replace("\n", "")
        if not cleaned:
            return False
        adb_escaped = cleaned.replace(" ", "%s")
        quoted = shlex.quote(adb_escaped)
        with self._input_guard(acquire_lock=acquire_lock, owner="DeviceController.input_text"):
            try:
                proc = self._run_adb("shell", f"input text {quoted}", timeout=6.0)
            except (OSError, subprocess.SubprocessError):
                self.connected = False
                return False
            ok = proc.returncode == 0
            if ok:
                self.connected = True
                self._invalidate_freshness()
            return ok

    def clear_text(self, count: int = 24, *, acquire_lock: bool = True) -> bool:
        n = max(1, min(60, int(count)))
        timeout_s = max(6.0, n * 0.25 + 4.0)
        with self._input_guard(acquire_lock=acquire_lock, owner="DeviceController.clear_text"):
            try:
                proc = self._run_adb(
                    "shell",
                    "input",
                    "keyevent",
                    "123",
                    *(["67"] * n),
                    timeout=timeout_s,
                )
            except (OSError, subprocess.SubprocessError):
                self.connected = False
                return False
            ok = proc.returncode == 0
            if ok:
                self.connected = True
                self._invalidate_freshness()
            return ok

    def installed_arknights_packages(self) -> list[str]:
        try:
            proc = self._run_adb("shell", "pm", "list", "packages", timeout=10.0)
        except (OSError, subprocess.SubprocessError):
            return []
        if proc.returncode != 0:
            return []
        raw_out = proc.stdout.decode("utf-8", errors="ignore")
        pkgs: list[str] = []
        for line in raw_out.splitlines():
            line = line.strip()
            if not line:
                continue
            pkg = line.removeprefix("package:").strip()
            low = pkg.lower()
            if "hypergryph" in low or "arknights" in low:
                pkgs.append(pkg)
        return pkgs

    def launch_arknights(self, *, acquire_lock: bool = True) -> bool:
        if not self.connected:
            self.ensure_connected()
        with self._input_guard(acquire_lock=acquire_lock, owner="DeviceController.launch_arknights"):
            pkgs = self.installed_arknights_packages()
            if not pkgs:
                if self.ensure_connected():
                    pkgs = self.installed_arknights_packages()
            if not pkgs:
                return False

            pkg = "com.hypergryph.arknights" if "com.hypergryph.arknights" in pkgs else pkgs[0]
            try:
                if pkg == "com.hypergryph.arknights":
                    proc = self._run_adb(
                        "shell",
                        "am",
                        "start",
                        "-n",
                        "com.hypergryph.arknights/com.u8.sdk.U8UnityContext",
                        timeout=12.0,
                    )
                else:
                    res = self._run_adb(
                        "shell",
                        "cmd",
                        "package",
                        "resolve-activity",
                        "--brief",
                        shlex.quote(pkg),
                        timeout=10.0,
                    )
                    lines = res.stdout.decode("utf-8", errors="ignore").splitlines() if res.returncode == 0 else []
                    comp = next(
                        (ln.strip() for ln in reversed(lines) if "/" in ln and " " not in ln.strip()),
                        "",
                    )
                    if comp:
                        proc = self._run_adb("shell", "am", "start", "-n", shlex.quote(comp), timeout=12.0)
                    else:
                        proc = self._run_adb(
                            "shell",
                            "monkey",
                            "-p",
                            shlex.quote(pkg),
                            "-c",
                            "android.intent.category.LAUNCHER",
                            "1",
                            timeout=12.0,
                        )
            except (OSError, subprocess.SubprocessError):
                self.connected = False
                return False

            out = (proc.stdout + proc.stderr).decode("utf-8", errors="ignore")
            ok = proc.returncode == 0 and "error:" not in out.lower()
            if ok:
                self.connected = True
                self._invalidate_freshness()
            return ok

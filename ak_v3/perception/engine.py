"""Layer 1 Fast Tiered Parallel PerceptionEngine implementing PerceptionEngineProtocol.

Runs PPOCR, OmniParser v2 ONNX, and Spotlight/Modal cutout detection in parallel
(ONNXRuntime releases the GIL), caches perceptually identical frames, computes
resilient PageSignatures immune to Live2D/single-char flicker, verifies marks
locally in <40ms, and renders clean color-coded SoM JPEGs with coordinate rulers.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from difflib import SequenceMatcher
from io import BytesIO
from pathlib import Path
import re
import threading
import time
import unicodedata
from typing import Any, Callable, Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ak_v3.contracts import (
    PageSignature,
    PerceptionEngineProtocol,
    PerceptionObservation,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    UIMark,
)
from ak_v3.perception.ocr import PPOCREngine
from ak_v3.perception.omniparser import OmniParserDetector
from ak_v3.perception.openvino_ui import OpenVINOUIEngine
from ak_v3.perception.spotlight import analyze_frame_lighting, detect_spotlights_and_modals

Box = tuple[int, int, int, int]

_NON_ACTIONABLE_OV_CLASSES = frozenset(
    {
        "star_filled",
        "star_empty",
        "lock_icon",
        "refund_badge",
        "red_dot",
    }
)
_PASSIVE_OV_SCENES = frozenset({"SPLASH_LOADING", "NON_GAME", "DIALOGUE_STORY"})

_ACTIVE_DHASH_BITS = 40  # 64 bits minus 4x6=24 masked center Live2D/battle bits.
_LOADING_RE = re.compile(r"(?<![A-Z])(?:LOADING|TIPS?)(?![A-Z])|正在(?:释放|加载)", re.IGNORECASE)
_CONTROL_RE = re.compile(
    r"^(?:确认|确定|取消|返回|关闭|开始行动|开始作战|继续|终端|编队|干员|任务|主页|跳过"
    r"|OK|CANCEL|CONFIRM|BACK|SKIP|START|CONTINUE)$",
    re.IGNORECASE,
)
_UID_RE = re.compile(r"^(?:id|uid)\s*[.:：]?\s*\d+", re.IGNORECASE)
_PURE_NUMERIC_RE = re.compile(r"^[\d\W_]+$|^(?:lv\.?)?\s*\d+(?:\s*[/／]\s*\d+)?$", re.IGNORECASE)
_DATETIME_RE = re.compile(r"\d{1,2}:\d{2}(?::\d{2})?|\d{4}[/.-]\d{1,2}[/.-]\d{1,2}")
_SKIP_CONFIRM_INLINE_RE = re.compile(r"是否跳过|跳过剧情|跳过此段|确认跳过", re.IGNORECASE)

_KIND_COLORS: dict[str, str] = {
    "text": "#22d3ee",       # cyan
    "icon": "#fbbf24",       # amber
    "button": "#fbbf24",     # amber
    "spotlight": "#84cc16",  # lime
}
_EXHAUSTED_COLOR = "#9ca3af"


def _normalize_frame_720(frame: np.ndarray) -> np.ndarray:
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Frame must be a non-empty 2D grayscale or 3-channel uint8 BGR image")
    if frame.ndim == 2:
        bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.ndim == 3 and frame.shape[2] == 1:
        bgr = cv2.cvtColor(frame[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif frame.ndim == 3 and frame.shape[2] >= 3:
        bgr = np.ascontiguousarray(frame[:, :, :3])
    else:
        raise ValueError("Frame must be a 2D grayscale or 3-channel uint8 BGR image")
    if bgr.shape[:2] != (SCREEN_HEIGHT, SCREEN_WIDTH):
        bgr = cv2.resize(bgr, (SCREEN_WIDTH, SCREEN_HEIGHT), interpolation=cv2.INTER_AREA)
    return bgr


def _norm_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().strip()


def _box_intersection(a: Box, b: Box) -> int:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _box_area(box: Box) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _overlap_ratio(a: Box, b: Box) -> float:
    denom = min(_box_area(a), _box_area(b))
    return _box_intersection(a, b) / float(denom) if denom > 0 else 0.0


def _make_mark(
    kind: Literal["text", "icon", "spotlight", "button"],
    text: str,
    box: Box,
    confidence: float,
    source: Literal["ocr", "omniparser", "spotlight", "heuristic", "yolo_ov"],
    *,
    ui_class: str = "",
) -> UIMark:
    x1, y1, x2, y2 = box
    return UIMark(
        id=0, kind=kind, text=text, ui_class=ui_class, box=box, cx=(x1 + x2) // 2, cy=(y1 + y2) // 2,
        confidence=confidence, source=source,
    )


def _detect_squad_start_button(frame_720: np.ndarray) -> Box | None:
    """Detect the vertical crimson SQUAD_PREP start-mission button when YOLO misses it."""
    if frame_720.ndim < 3 or frame_720.shape[0] < 642 or frame_720.shape[1] < 1170:
        return None
    roi = frame_720[370:642, 1039:1170]
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    red_mask = (r >= 135) & ((r - g) >= 45) & ((r - b) >= 45)
    if float(red_mask.mean()) >= 0.25:
        return (1039, 370, 1170, 642)
    return None


def _detect_skip_confirm_button(frame_720: np.ndarray, prompt_mark: UIMark) -> Box | None:
    """Detect the checkmark confirm button alongside a '是否跳过剧情?' prompt."""
    if frame_720.ndim < 3 or frame_720.shape[0] < 520 or frame_720.shape[1] < 840:
        return None
    gray = cv2.cvtColor(frame_720, cv2.COLOR_BGR2GRAY)
    if 310 <= prompt_mark.cy <= 415 and 450 <= prompt_mark.cx <= 830:
        rx1 = max(745, prompt_mark.box[2] + 35)
        rx2 = min(SCREEN_WIDTH, max(830, prompt_mark.box[2] + 105))
        ry1 = max(0, prompt_mark.cy - 30)
        ry2 = min(SCREEN_HEIGHT, prompt_mark.cy + 30)
        lx1 = max(0, min(450, prompt_mark.box[0] - 105))
        lx2 = max(lx1 + 1, min(525, prompt_mark.box[0] - 35))
        r_roi = gray[ry1:ry2, rx1:rx2]
        l_roi = gray[ry1:ry2, lx1:lx2]
        if r_roi.size > 0 and l_roi.size > 0:
            r_dark = float((r_roi < 45).mean())
            r_bright_mask = r_roi >= 100
            r_bright = float(r_bright_mask.mean())
            l_bright = float((l_roi >= 100).mean())
            if r_dark >= 0.45 and 0.03 <= r_bright <= 0.55 and 0.03 <= l_bright <= 0.55:
                ys, xs = np.where(r_bright_mask)
                if len(xs) > 0:
                    return (
                        max(rx1, rx1 + int(xs.min()) - 6),
                        max(ry1, ry1 + int(ys.min()) - 6),
                        min(rx2, rx1 + int(xs.max()) + 6),
                        min(ry2, ry1 + int(ys.max()) + 6),
                    )
            if r_dark >= 0.55:
                return (
                    774,
                    max(0, prompt_mark.cy - 24),
                    820,
                    min(SCREEN_HEIGHT, prompt_mark.cy + 24),
                )
        return None

    if prompt_mark.cy < 310:
        m_roi = gray[455:515, 760:830]
        if m_roi.size > 0 and 0.03 <= float((m_roi >= 100).mean()) <= 0.55:
            return (770, 460, 825, 510)
    return None


def mark_key(mark: UIMark, marks: list[UIMark] | None = None) -> str:
    """Canonical anti-loop key for a UIMark (stable across minor frame shifts)."""
    label = _norm_text(mark.text).replace(" ", "")
    prefix = f"{mark.kind}:{label}"
    if label and marks is not None:
        same = sum(1 for m in marks if m.kind == mark.kind and _norm_text(m.text).replace(" ", "") == label)
        if same == 1:
            return prefix
    return f"{prefix}:{mark.cx // 48}:{mark.cy // 32}"


def compute_masked_dhash(frame_bgr: np.ndarray) -> str:
    """Compute a 64-bit dHash masking the central animated Live2D/battle region."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    grads = np.diff(small, axis=1)  # shape (8, 8)
    grads[2:6, 1:7] = 0  # Mask central animated region (x ~285..995, y ~180..540).
    return np.packbits((grads > 8).astype(np.uint8)).tobytes().hex()


def extract_stable_tokens(ocr_items: list[dict[str, Any]]) -> list[str]:
    """Filter OCR texts down to stable non-numeric UI tokens for resilient page signatures."""
    tokens: set[str] = set()
    for item in ocr_items:
        if float(item.get("confidence", 1.0)) < 0.48:
            continue
        raw = _norm_text(str(item.get("text", "")))
        if not raw or _UID_RE.match(raw) or _PURE_NUMERIC_RE.fullmatch(raw):
            continue
        cleaned = re.sub(r"\s+", " ", _DATETIME_RE.sub("", raw).strip())
        if not cleaned or _PURE_NUMERIC_RE.fullmatch(cleaned) or (len(cleaned) == 1 and ord(cleaned) < 128):
            continue
        tokens.add(cleaned)
    return sorted(tokens)


def signature_similarity(sig_a: PageSignature, sig_b: PageSignature) -> float:
    """Resilient similarity in [0.0, 1.0] combining stable-token Jaccard + masked dHash."""
    if sig_a.is_loading != sig_b.is_loading:
        return 0.25
    try:
        xor_bits = (int(sig_a.dhash, 16) ^ int(sig_b.dhash, 16)).bit_count()
        dhash_sim = max(0.0, 1.0 - xor_bits / float(_ACTIVE_DHASH_BITS))
    except ValueError:
        dhash_sim = 1.0 if sig_a.dhash == sig_b.dhash else 0.0

    set_a, set_b = set(sig_a.stable_tokens), set(sig_b.stable_tokens)
    if set_a and set_b:
        sim = 0.45 * (len(set_a & set_b) / float(len(set_a | set_b))) + 0.55 * dhash_sim
    elif not set_a and not set_b:
        sim = dhash_sim - (0.25 if sig_a.is_dark_modal != sig_b.is_dark_modal else 0.0)
    else:
        sim = 0.40 * dhash_sim
    return max(0.0, min(1.0, float(sim)))


def _detect_red_dot(frame_bgr: np.ndarray, box: Box) -> bool:
    x1, y1, x2, y2 = box
    margin = min(22, max(10, (y2 - y1) // 2))
    corner = frame_bgr[max(0, y1 - margin) : min(SCREEN_HEIGHT, y1 + margin), max(0, x2 - margin) : min(SCREEN_WIDTH, x2 + margin)]
    if corner.size == 0:
        return False
    hsv = cv2.cvtColor(corner, cv2.COLOR_BGR2HSV)
    red = ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170)) & (hsv[:, :, 1] >= 145) & (hsv[:, :, 2] >= 165)
    red_count = int(np.count_nonzero(red))
    if not (6 <= red_count <= 0.55 * red.size):
        return False
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8), connectivity=8)
    return any(int(stats[i][4]) >= 6 and int(stats[i][2]) * int(stats[i][3]) <= 4 * int(stats[i][4]) for i in range(1, num_labels))


_TOP_NAV_NON_DIMMED_CLASSES = frozenset({"btn_back", "btn_home"})


def _detect_dimmed(frame_bgr: np.ndarray, box: Box, text: str, kind: str, ui_class: str = "") -> bool:
    if kind == "spotlight":
        return False
    # Arknights dark top-bar Back / Home buttons are always charcoal-colored and never disabled.
    if ui_class in _TOP_NAV_NON_DIMMED_CLASSES and box[3] <= 110 and box[0] <= 360:
        return False
    body = frame_bgr[box[1] : box[3], box[0] : box[2]]
    if body.size == 0:
        return False
    high, low = body.max(axis=2), body.min(axis=2)
    neutral = float((high - low).mean()) < 22.0
    disabled_label = any(term in text for term in ("未解锁", "后解锁", "已锁定"))
    return bool(neutral and (disabled_label or (float(high.mean()) < 162.0 and float(np.mean(high >= 192)) < 0.09)))


def _timed_call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, int]:
    t0 = time.perf_counter()
    res = fn(*args, **kwargs)
    return res, int(round((time.perf_counter() - t0) * 1000))


def _fuzzy_text_ratio(expected: str, observed: str) -> float:
    a = re.sub(r"[\s\W_]+", "", _norm_text(expected))
    b = re.sub(r"[\s\W_]+", "", _norm_text(observed))
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    ratio = SequenceMatcher(None, a, b).ratio()
    if len(a) >= 2 and (a in b or b in a):
        ratio = max(ratio, min(len(a), len(b)) / float(max(len(a), len(b))) * 0.6 + 0.4)
    return float(ratio)


def _detect_effective_cpus() -> float:
    """Detect container cgroup CPU quota (v2/v1) or host CPU count to avoid ORT thread oversubscription."""
    try:
        cg_v2 = Path("/sys/fs/cgroup/cpu.max")
        if cg_v2.is_file():
            parts = cg_v2.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    return quota / period
        q_v1 = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        p_v1 = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if q_v1.is_file() and p_v1.is_file():
            quota = int(q_v1.read_text(encoding="utf-8").strip())
            period = int(p_v1.read_text(encoding="utf-8").strip())
            if quota > 0 and period > 0:
                return quota / period
    except Exception:
        pass
    import os

    return float(os.cpu_count() or 2)


@dataclass
class _CacheEntry:
    thumb_gray: np.ndarray
    monotonic_ts: float
    observation: PerceptionObservation
    exhausted_keys: frozenset[str]


class PerceptionEngine(PerceptionEngineProtocol):
    """Tiered perception engine combining PPOCR, OmniParser v2, and Spotlight detection.

    Automatically uses parallel ORT execution on >=3-CPU hosts and sequential 2-thread ORT
    inside constrained <=2.5-CPU containers (e.g. Docker --cpus=1.5) to eliminate CFS
    thread contention (~1.2s faster on constrained CPUs).
    """

    def __init__(
        self,
        ocr: PPOCREngine | None = None,
        omniparser: OmniParserDetector | None = None,
        *,
        openvino_ui: OpenVINOUIEngine | None = None,
        model_dir: Path | str | None = None,
        intra_threads: int = 2,
        parallel: bool | None = None,
        render_size: tuple[int, int] = (960, 540),
        jpeg_quality: int = 76,
        cache_ttl_s: float = 2.5,
        cache_delta_thresh: float = 0.9,
    ) -> None:
        base_models = Path(model_dir) if model_dir is not None else Path(__file__).resolve().parents[2] / "models"
        ocr_path = base_models / "ocr"
        omni_path = base_models / "omniparser_v2_icon_detect.onnx"
        ov_path = base_models / "ak_ui_v1"
        self.ocr = ocr if ocr is not None else PPOCREngine(ocr_path, intra_threads=intra_threads)
        self.omniparser = (
            omniparser
            if omniparser is not None
            else OmniParserDetector(
                omni_path if (model_dir is not None or omni_path.is_file()) else None,
                intra_threads=intra_threads,
            )
        )
        # Keep mock-injected PerceptionEngine instances deterministic & lightweight in unit tests.
        if openvino_ui is not None:
            self.openvino_ui: OpenVINOUIEngine | None = openvino_ui
        elif ocr is None and omniparser is None:
            ov_eng = OpenVINOUIEngine(
                ov_path if (model_dir is not None or ov_path.is_dir()) else None,
                intra_threads=intra_threads,
            )
            self.openvino_ui = ov_eng if ov_eng.ready else None
        else:
            self.openvino_ui = None
        self._parallel_onnx = bool(parallel) if parallel is not None else (_detect_effective_cpus() >= 3.0)
        self.render_size = render_size
        self.jpeg_quality = jpeg_quality
        self.cache_ttl_s = cache_ttl_s
        self.cache_delta_thresh = cache_delta_thresh

        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ak_v3_perc")
        self._cache_lock = threading.Lock()
        self._cache: dict[tuple[str, bool], _CacheEntry] = {}
        self._jpeg_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None

    def openvino_status(self) -> dict[str, Any]:
        """Return OpenVINO UI System 1 availability & telemetry."""
        if self.openvino_ui is None:
            return {"ready": False, "cls_ready": False, "det_ready": False}
        return self.openvino_ui.status()

    def classify_fast(self, frame: np.ndarray) -> tuple[str, float]:
        """Fast System 1 scene classification (~3-15ms on CPU)."""
        if self.openvino_ui is None or not self.openvino_ui.cls_ready:
            return "", 0.0
        scene, conf, _ = self.openvino_ui.classify(_normalize_frame_720(frame))
        return scene, conf

    def close(self) -> None:
        self._pool.shutdown(wait=False)

    def latest_annotated_jpeg(self) -> bytes | None:
        with self._jpeg_lock:
            return self._latest_jpeg

    def _set_latest_jpeg(self, payload: bytes | None) -> None:
        with self._jpeg_lock:
            self._latest_jpeg = payload

    @staticmethod
    def _make_thumb(frame_720: np.ndarray) -> np.ndarray:
        return cv2.resize(cv2.cvtColor(frame_720, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _apply_exhausted(marks: list[UIMark], exhausted_keys: set[str] | frozenset[str] | None) -> list[UIMark]:
        if not exhausted_keys:
            return [m.model_copy(update={"exhausted": False}) if m.exhausted else m for m in marks]
        norm_keys = {_norm_text(k) for k in exhausted_keys}
        updated: list[UIMark] = []
        for mark in marks:
            mkey = mark_key(mark, marks)
            label = _norm_text(mark.text)
            is_ex = (
                mkey in exhausted_keys
                or _norm_text(mkey) in norm_keys
                or (bool(label) and (label in norm_keys or f"{mark.kind}:{label}" in norm_keys))
                or f"id:{mark.id}" in norm_keys
            )
            updated.append(mark.model_copy(update={"exhausted": is_ex}))
        return updated

    def _merge_marks(
        self,
        frame_720: np.ndarray,
        ocr_items: list[dict[str, Any]],
        omni_items: list[dict[str, Any]],
        spotlight_boxes: list[Box],
        exhausted_keys: set[str] | None,
        ov_items: list[dict[str, Any]] | None = None,
        *,
        scene: str = "",
        scene_confidence: float = 0.0,
    ) -> list[UIMark]:
        raw_marks: list[UIMark] = []
        for item in ocr_items:
            box = tuple(int(v) for v in item["box"])
            if box[2] > box[0] and box[3] > box[1]:
                raw_marks.append(_make_mark("text", str(item.get("text", "")).strip(), box, float(item.get("confidence", 1.0)), "ocr"))

        for sbox in spotlight_boxes:
            sx1, sy1, sx2, sy2 = sbox
            if sx2 <= sx1 or sy2 <= sy1:
                continue
            hits = [i for i, m in enumerate(raw_marks) if _overlap_ratio(m.box, sbox) >= 0.40 or (sx1 <= m.cx <= sx2 and sy1 <= m.cy <= sy2)]
            if len(hits) == 1:
                ex = raw_marks[hits[0]]
                raw_marks[hits[0]] = ex.model_copy(
                    update={"kind": "spotlight", "box": sbox, "cx": (sx1 + sx2) // 2, "cy": (sy1 + sy2) // 2, "source": "spotlight", "confidence": max(ex.confidence, 0.95)}
                )
            elif len(hits) == 0 or not any(_box_intersection(raw_marks[i].box, sbox) >= 0.50 * _box_area(sbox) for i in hits):
                raw_marks.append(_make_mark("spotlight", "", sbox, 0.95, "spotlight"))

        # Upgrade OCR text fragments inside OpenVINO button boxes into full semantic clickable marks,
        # and emit semantic icon marks for icon-only buttons without text.
        consumed_ocr: set[int] = set()
        ov_marks: list[UIMark] = []
        for item in ov_items or ():
            cls_name = str(item.get("cls") or "").strip()
            if not cls_name or cls_name in _NON_ACTIONABLE_OV_CLASSES:
                continue
            ov_box = tuple(int(v) for v in item["box"])
            ox1, oy1, ox2, oy2 = ov_box
            if ox2 <= ox1 or oy2 <= oy1:
                continue
            hits = [
                i
                for i, m in enumerate(raw_marks)
                if m.source == "ocr"
                and (
                    (ox1 <= m.cx <= ox2 and oy1 <= m.cy <= oy2)
                    or _overlap_ratio(ov_box, m.box) >= 0.50
                )
            ]
            # Avoid letting oversized container boxes swallow multiple distinct OCR buttons.
            if len(hits) > 1 and _box_area(ov_box) > int(0.20 * SCREEN_WIDTH * SCREEN_HEIGHT):
                hits = []
            merged_texts: list[str] = []
            for hi in hits:
                consumed_ocr.add(hi)
                txt = raw_marks[hi].text.strip()
                if txt and txt not in merged_texts:
                    merged_texts.append(txt)
            label = " ".join(merged_texts).strip() or str(item.get("cls_zh") or cls_name)
            ov_kind: Literal["text", "icon", "spotlight", "button"] = (
                item.get("kind") if item.get("kind") in {"icon", "spotlight", "button"} else "button"
            )
            ov_marks.append(
                _make_mark(
                    ov_kind,
                    label,
                    ov_box,
                    float(item.get("confidence", 0.8)),
                    "yolo_ov",
                    ui_class=cls_name,
                )
            )

        if consumed_ocr:
            raw_marks = [m for i, m in enumerate(raw_marks) if i not in consumed_ocr]
        raw_marks.extend(ov_marks)

        if scene == "SQUAD_PREP" and scene_confidence >= 0.70:
            has_squad_start = any(
                (m.ui_class in {"btn_start_action", "btn_start_mission_red"})
                or (m.cx >= 980 and "开始" in m.text)
                for m in raw_marks
            )
            if not has_squad_start:
                sbox = _detect_squad_start_button(frame_720)
                if sbox is not None:
                    raw_marks.append(
                        _make_mark(
                            "button",
                            "开始行动",
                            sbox,
                            0.85,
                            "heuristic",
                            ui_class="btn_start_mission_red",
                        )
                    )

        if not any(m.ui_class == "btn_confirm" for m in raw_marks):
            pm = next((m for m in raw_marks if m.text and _SKIP_CONFIRM_INLINE_RE.search(m.text)), None)
            if pm is not None:
                cbox = _detect_skip_confirm_button(frame_720, pm)
                if cbox is not None:
                    raw_marks.append(
                        _make_mark(
                            "button",
                            "确认跳过",
                            cbox,
                            0.92,
                            "heuristic",
                            ui_class="btn_confirm",
                        )
                    )

        for item in omni_items:
            obox = tuple(int(v) for v in item["box"])
            ow, oh = obox[2] - obox[0], obox[3] - obox[1]
            if ow <= 0 or oh <= 0:
                continue
            hits = [i for i, m in enumerate(raw_marks) if _overlap_ratio(obox, m.box) >= 0.35]
            if len(hits) == 1:
                ex = raw_marks[hits[0]]
                if (
                    ex.source == "ocr"
                    and ow <= 440 and oh <= 180
                    and _box_area(obox) <= 14 * max(1, _box_area(ex.box))
                    and obox[0] <= ex.cx <= obox[2] and obox[1] <= ex.cy <= obox[3]
                ):
                    raw_marks[hits[0]] = ex.model_copy(update={"box": obox, "cx": (obox[0] + obox[2]) // 2, "cy": (obox[1] + obox[3]) // 2})
                continue
            if hits:
                continue
            kind: Literal["icon", "button"] = "button" if item.get("kind") == "button" else "icon"
            raw_marks.append(_make_mark(kind, "", obox, float(item.get("confidence", 0.5)), "omniparser"))

        if len(raw_marks) > 50:
            raw_marks.sort(key=lambda m: (m.kind == "spotlight", bool(m.text), m.confidence, min(_box_area(m.box), 12000)), reverse=True)
            raw_marks = raw_marks[:50]
        raw_marks.sort(key=lambda m: (m.cy // 20, m.box[0], m.cy))

        enriched = [
            mark.model_copy(
                update={
                    "id": idx,
                    "has_red_dot": _detect_red_dot(frame_720, mark.box),
                    "dimmed": _detect_dimmed(frame_720, mark.box, mark.text, mark.kind, mark.ui_class),
                }
            )
            for idx, mark in enumerate(raw_marks, start=1)
        ]
        return self._apply_exhausted(enriched, exhausted_keys)

    def render_annotated_jpeg(self, frame_bgr: np.ndarray, marks: list[UIMark], *, draw_grid: bool = False) -> bytes:
        """Render clean color-coded SoM badges and optional coordinate tick rulers."""
        rgb = Image.fromarray(np.ascontiguousarray(frame_bgr[:, :, ::-1]))
        draw = ImageDraw.Draw(rgb, "RGBA")
        try:
            badge_font = ImageFont.load_default(size=22)
            ruler_font = ImageFont.load_default(size=14)
        except TypeError:  # pragma: no cover
            badge_font = ruler_font = ImageFont.load_default()

        if draw_grid:
            for x in range(0, SCREEN_WIDTH + 1, 200):
                px = min(x, SCREEN_WIDTH - 1)
                if x > 0:
                    draw.line((px, 0, px, SCREEN_HEIGHT), fill=(56, 189, 248, 38), width=1)
                draw.line((px, 0, px, 12), fill=(56, 189, 248, 220), width=2)
                draw.text((min(px + 3, SCREEN_WIDTH - 42), 2), str(x), fill=(125, 211, 252, 235), font=ruler_font)
            for y in range(0, SCREEN_HEIGHT + 1, 200):
                py = min(y, SCREEN_HEIGHT - 1)
                if y > 0:
                    draw.line((0, py, SCREEN_WIDTH, py), fill=(56, 189, 248, 38), width=1)
                draw.line((0, py, 12, py), fill=(56, 189, 248, 220), width=2)
                ty = max(14, min(py - 7, SCREEN_HEIGHT - 18)) if y > 0 else 14
                draw.text((14, ty), str(y), fill=(125, 211, 252, 235), font=ruler_font)

        for mark in marks:
            color = _EXHAUSTED_COLOR if mark.exhausted else _KIND_COLORS.get(mark.kind, "#fbbf24")
            draw.rectangle(mark.box, outline="#0a0a0a", width=5)
            draw.rectangle(mark.box, outline=color, width=2)

        occupied = [m.box for m in marks]
        placed: list[Box] = []
        for mark in marks:
            color = _EXHAUSTED_COLOR if mark.exhausted else _KIND_COLORS.get(mark.kind, "#fbbf24")
            x1, y1, x2, y2 = mark.box
            label = f"[{mark.id}]"
            l, t, r, b = draw.textbbox((0, 0), label, font=badge_font)
            bw, bh = r - l + 10, b - t + 6
            boxes = [
                (max(0, min(SCREEN_WIDTH - bw, cx)), max(0, min(SCREEN_HEIGHT - bh, cy)),
                 max(0, min(SCREEN_WIDTH - bw, cx)) + bw, max(0, min(SCREEN_HEIGHT - bh, cy)) + bh)
                for cx, cy in ((x1, y1 - bh - 2), (x2 - bw, y1 - bh - 2), (x1, y2 + 2), (x1 - bw - 2, y1), (x2 + 2, y1))
            ]
            badge = min(boxes, key=lambda box: sum(_box_intersection(box, other) for other in occupied + placed))
            draw.rectangle(badge, fill=(14, 16, 20, 235), outline=color, width=2)
            draw.text((badge[0] + 5 - l, badge[1] + 3 - t), label, fill=color, font=badge_font)
            placed.append(badge)

        out = BytesIO()
        out_img = rgb.resize(self.render_size, Image.Resampling.LANCZOS) if rgb.size != self.render_size else rgb
        out_img.save(out, format="JPEG", quality=self.jpeg_quality)
        return out.getvalue()

    def observe(
        self,
        frame: np.ndarray,
        mode: Literal["fast", "full"] = "full",
        draw_grid: bool = False,
        exhausted_keys: set[str] | None = None,
    ) -> PerceptionObservation:
        """Run tiered parallel perception (or hit perceptual frame cache) and return PerceptionObservation."""
        t_start = time.perf_counter()
        frame_720 = _normalize_frame_720(frame)
        now = time.time()
        now_mono = time.monotonic()
        thumb = self._make_thumb(frame_720)
        ex_frozen = frozenset(exhausted_keys) if exhausted_keys else frozenset()
        cache_key = (mode, draw_grid)

        with self._cache_lock:
            cached = self._cache.get(cache_key)
        if cached is not None and (now_mono - cached.monotonic_ts) < self.cache_ttl_s:
            abs_diff = np.abs(thumb.astype(np.int16) - cached.thumb_gray.astype(np.int16))
            delta = float(abs_diff.mean())
            patch_max_delta = float(abs_diff[:88, :160].reshape(11, 8, 20, 8).mean(axis=(1, 3)).max())
            if delta < self.cache_delta_thresh and patch_max_delta < 6.0:
                if ex_frozen == cached.exhausted_keys:
                    latency = int(round((time.perf_counter() - t_start) * 1000))
                    obs = cached.observation.model_copy(
                        update={"timestamp": now, "latency_ms": latency, "timings_ms": {"cache_hit": 1, "total": latency}}
                    )
                    self._set_latest_jpeg(obs.annotated_jpeg)
                    return obs
                updated_marks = self._apply_exhausted(cached.observation.marks, ex_frozen)
                jpeg = self.render_annotated_jpeg(frame_720, updated_marks, draw_grid=draw_grid)
                latency = int(round((time.perf_counter() - t_start) * 1000))
                obs = cached.observation.model_copy(
                    update={"timestamp": now, "marks": updated_marks, "annotated_jpeg": jpeg, "latency_ms": latency,
                            "timings_ms": {"cache_hit": 1, "render": latency, "total": latency}}
                )
                with self._cache_lock:
                    self._cache[cache_key] = _CacheEntry(thumb, now_mono, obs, ex_frozen)
                self._set_latest_jpeg(jpeg)
                return obs

        timings: dict[str, int] = {}
        lighting, gray_full = analyze_frame_lighting(frame_720)
        ov_eng = self.openvino_ui if (self.openvino_ui is not None and self.openvino_ui.ready) else None
        scene, scene_conf, scene_top3 = "", 0.0, []
        ov_items: list[dict[str, Any]] = []
        actionable_ov_items: list[dict[str, Any]] = []

        if ov_eng is not None:
            is_dark_hint = lighting.is_dark_modal
            if self._parallel_onnx:
                fut_ocr = self._pool.submit(_timed_call, self.ocr.detect_and_recognize, frame_720)
                fut_spot = self._pool.submit(
                    _timed_call, detect_spotlights_and_modals, frame_720, lighting=(lighting, gray_full)
                )
                fut_ov_cls = self._pool.submit(_timed_call, ov_eng.classify, frame_720) if ov_eng.cls_ready else None
                fut_ov_det = (
                    self._pool.submit(_timed_call, ov_eng.detect, frame_720, is_dark_modal=is_dark_hint)
                    if ov_eng.det_ready
                    else None
                )
                (is_dark_modal, has_spotlight, spotlight_boxes), timings["spotlight"] = fut_spot.result()
                if fut_ov_cls is not None:
                    (scene, scene_conf, scene_top3), timings["ov_cls"] = fut_ov_cls.result()
                if fut_ov_det is not None:
                    ov_items, timings["ov_det"] = fut_ov_det.result()
                ocr_items, timings["ocr"] = fut_ocr.result()
            else:
                (is_dark_modal, has_spotlight, spotlight_boxes), timings["spotlight"] = _timed_call(
                    detect_spotlights_and_modals, frame_720, lighting=(lighting, gray_full)
                )
                if ov_eng.cls_ready:
                    (scene, scene_conf, scene_top3), timings["ov_cls"] = _timed_call(ov_eng.classify, frame_720)
                if ov_eng.det_ready:
                    ov_items, timings["ov_det"] = _timed_call(ov_eng.detect, frame_720, is_dark_modal=is_dark_modal)
                ocr_items, timings["ocr"] = _timed_call(self.ocr.detect_and_recognize, frame_720)

            ov_items = [
                item
                for item in ov_items
                if str(item.get("cls") or "").strip() != "tutorial_spotlight"
                or (
                    float(item.get("confidence", 0.0)) >= 0.55
                    and (scene == "TUTORIAL_GUIDE" or is_dark_modal)
                )
            ]
            actionable_ov_items = [
                item
                for item in ov_items
                if str(item.get("cls") or "").strip() not in _NON_ACTIONABLE_OV_CLASSES
            ]

            need_omni_fallback = (
                not actionable_ov_items
                and scene not in _PASSIVE_OV_SCENES
                and (mode == "full" or is_dark_modal)
            )
            if need_omni_fallback:
                omni_items, timings["omniparser"] = _timed_call(
                    self.omniparser.detect, frame_720, is_dark_modal=is_dark_modal
                )
            else:
                omni_items, timings["omniparser"] = [], 0
        elif self._parallel_onnx:
            fut_ocr = self._pool.submit(_timed_call, self.ocr.detect_and_recognize, frame_720)
            fut_spot = self._pool.submit(
                _timed_call, detect_spotlights_and_modals, frame_720, lighting=(lighting, gray_full)
            )
            if mode == "full":
                fut_omni = self._pool.submit(_timed_call, self.omniparser.detect, frame_720)
                (is_dark_modal, has_spotlight, spotlight_boxes), timings["spotlight"] = fut_spot.result()
                ocr_items, timings["ocr"] = fut_ocr.result()
                omni_items, timings["omniparser"] = fut_omni.result()
            else:
                (is_dark_modal, has_spotlight, spotlight_boxes), timings["spotlight"] = fut_spot.result()
                fut_omni = (
                    self._pool.submit(_timed_call, self.omniparser.detect, frame_720, is_dark_modal=True)
                    if is_dark_modal
                    else None
                )
                ocr_items, timings["ocr"] = fut_ocr.result()
                omni_items, timings["omniparser"] = fut_omni.result() if fut_omni is not None else ([], 0)
        else:
            (is_dark_modal, has_spotlight, spotlight_boxes), timings["spotlight"] = _timed_call(
                detect_spotlights_and_modals, frame_720, lighting=(lighting, gray_full)
            )
            ocr_items, timings["ocr"] = _timed_call(self.ocr.detect_and_recognize, frame_720)
            if mode == "full" or is_dark_modal:
                omni_items, timings["omniparser"] = _timed_call(
                    self.omniparser.detect, frame_720, is_dark_modal=is_dark_modal
                )
            else:
                omni_items, timings["omniparser"] = [], 0

        cv_spotlight_boxes = spotlight_boxes
        if ov_eng is not None and ov_eng.cls_ready:
            keep_cv_spotlight = (scene == "TUTORIAL_GUIDE") or (
                scene_conf < 0.65
                and is_dark_modal
                and lighting.dark_ratio >= 0.72
                and lighting.median_gray < 50.0
            )
            if not keep_cv_spotlight:
                cv_spotlight_boxes = []
                spotlight_boxes = []
                has_spotlight = False
            ov_spot_boxes = [
                tuple(int(v) for v in item["box"])
                for item in ov_items
                if str(item.get("cls") or "").strip() == "tutorial_spotlight"
            ]
            if ov_spot_boxes:
                has_spotlight = True
                spotlight_boxes = list(cv_spotlight_boxes) + [
                    box for box in ov_spot_boxes if box not in cv_spotlight_boxes
                ]

        t_merge = time.perf_counter()
        ocr_lines = [str(item.get("text", "")).strip() for item in ocr_items if str(item.get("text", "")).strip()]
        has_control = any(_CONTROL_RE.fullmatch(line) for line in ocr_lines)
        is_loading = (
            lighting.is_black_loading
            or (scene == "SPLASH_LOADING" and scene_conf >= 0.80 and not actionable_ov_items and not has_control)
            or (any(_LOADING_RE.search(line) for line in ocr_lines) and not has_control and not omni_items and not actionable_ov_items)
        )
        marks = (
            []
            if is_loading
            else self._merge_marks(
                frame_720,
                ocr_items,
                omni_items,
                cv_spotlight_boxes,
                exhausted_keys,
                ov_items=ov_items,
                scene=scene,
                scene_confidence=scene_conf,
            )
        )
        signature = PageSignature(
            dhash=compute_masked_dhash(frame_720), stable_tokens=extract_stable_tokens(ocr_items),
            median_gray=round(lighting.median_gray, 2), is_dark_modal=is_dark_modal, is_loading=is_loading,
        )
        timings["merge"] = int(round((time.perf_counter() - t_merge) * 1000))

        t_render = time.perf_counter()
        annotated_jpeg = self.render_annotated_jpeg(frame_720, marks, draw_grid=draw_grid)
        timings["render"] = int(round((time.perf_counter() - t_render) * 1000))
        total_ms = int(round((time.perf_counter() - t_start) * 1000))
        timings["total"] = total_ms

        obs = PerceptionObservation(
            timestamp=now, mode=mode, scene=scene, scene_confidence=scene_conf, scene_top3=scene_top3,
            marks=marks, ocr_lines=ocr_lines, signature=signature,
            has_spotlight=has_spotlight, spotlight_boxes=spotlight_boxes, annotated_jpeg=annotated_jpeg,
            latency_ms=total_ms, timings_ms=timings,
        )
        with self._cache_lock:
            self._cache[cache_key] = _CacheEntry(thumb, now_mono, obs, ex_frozen)
        self._set_latest_jpeg(annotated_jpeg)
        return obs

    def verify_mark_local(
        self, frame: np.ndarray, mark: UIMark, reference_frame: np.ndarray | None = None
    ) -> tuple[bool, tuple[int, int], float]:
        """Fast local ROI verification (<40ms) using single-crop OCR fuzzy match or patch similarity."""
        frame_720 = _normalize_frame_720(frame)
        x1, y1, x2, y2 = mark.box
        x1, y1 = max(0, min(SCREEN_WIDTH - 1, x1)), max(0, min(SCREEN_HEIGHT - 1, y1))
        x2, y2 = max(x1 + 1, min(SCREEN_WIDTH, x2)), max(y1 + 1, min(SCREEN_HEIGHT, y2))

        pad = 28
        sx1, sy1, sx2, sy2 = max(0, x1 - pad), max(0, y1 - pad), min(SCREEN_WIDTH, x2 + pad), min(SCREEN_HEIGHT, y2 + pad)
        best_score = 0.0
        strong_ocr_mismatch = False

        if mark.text.strip() and self.ocr.ready:
            tx1, ty1, tx2, ty2 = max(0, x1 - 6), max(0, y1 - 6), min(SCREEN_WIDTH, x2 + 6), min(SCREEN_HEIGHT, y2 + 6)
            tight_text, tight_conf = self.ocr.recognize_crop(frame_720[ty1:ty2, tx1:tx2])
            ratio = _fuzzy_text_ratio(mark.text, tight_text)
            best_score = max(best_score, ratio)
            if ratio >= 0.55:
                return True, (mark.cx, mark.cy), round(ratio, 4)
            if tight_text and tight_conf >= 0.85 and ratio < 0.25:
                strong_ocr_mismatch = True

            wide_text, _ = self.ocr.recognize_crop(frame_720[sy1:sy2, sx1:sx2])
            wide_ratio = _fuzzy_text_ratio(mark.text, wide_text)
            best_score = max(best_score, wide_ratio)
            if wide_ratio >= 0.55:
                return True, (mark.cx, mark.cy), round(wide_ratio, 4)

        if reference_frame is not None:
            ref_720 = _normalize_frame_720(reference_frame)
            ref_gray = cv2.cvtColor(ref_720[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            search_gray = cv2.cvtColor(frame_720[sy1:sy2, sx1:sx2], cv2.COLOR_BGR2GRAY)
            if ref_gray.size > 0 and search_gray.shape[0] >= ref_gray.shape[0] and search_gray.shape[1] >= ref_gray.shape[1]:
                if float(ref_gray.std()) < 3.0:
                    cur_gray = cv2.cvtColor(frame_720[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                    score = float(1.0 - np.abs(ref_gray.astype(np.float32) - cur_gray.astype(np.float32)).mean() / 255.0)
                    target_xy = (mark.cx, mark.cy)
                else:
                    _, max_val, _, max_loc = cv2.minMaxLoc(cv2.matchTemplate(search_gray, ref_gray, cv2.TM_CCOEFF_NORMED))
                    score = float(max(0.0, min(1.0, max_val)))
                    target_xy = (sx1 + int(max_loc[0]) + (x2 - x1) // 2, sy1 + int(max_loc[1]) + (y2 - y1) // 2)
                best_score = max(best_score, score)
                if score >= (0.85 if strong_ocr_mismatch else 0.65):
                    return True, target_xy, round(score, 4)
            return False, (mark.cx, mark.cy), round(best_score, 4)

        if not mark.text.strip():
            local_gray = cv2.cvtColor(frame_720[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            if float(local_gray.mean()) > 10.0 and float(local_gray.std()) > 4.0:
                return True, (mark.cx, mark.cy), 0.70

        return False, (mark.cx, mark.cy), round(best_score, 4)

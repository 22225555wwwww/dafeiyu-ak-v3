"""Standalone fast PPOCR ONNX engine (zero MaaFw dependency).

Implements direct cropped recognition (`recognize_crop`, <15ms on HUD ROIs) and
full/ROI text detection + recognition (`detect_and_recognize`) backed solely by
ONNXRuntime CPUExecutionProvider with thread spinning disabled for low-power CPUs.
"""

from __future__ import annotations

from pathlib import Path
import re
import unicodedata
from typing import Any

import cv2
import numpy as np

from ak_v3.contracts import SCREEN_HEIGHT, SCREEN_WIDTH

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional degraded mode
    ort = None  # type: ignore[assignment]


_DET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_DET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_DEFAULT_OCR_DIR = Path(__file__).resolve().parents[2] / "models" / "ocr"

_DIGIT_LOOKALIKES = str.maketrans(
    {
        "O": "0",
        "o": "0",
        "D": "0",
        "Q": "0",
        "I": "1",
        "l": "1",
        "|": "1",
        "i": "1",
        "Z": "2",
        "z": "2",
        "S": "5",
        "s": "5",
        "B": "8",
        "g": "9",
        "q": "9",
    }
)
_LOOKALIKE_CHARS = frozenset("OoDQIli|ZzSsBgq")
_SHORT_KEEP_SYMBOLS = frozenset("✓✔√×✕✖+−-←→↑↓▶▷⏸●○★☆")


def _ensure_bgr(image: np.ndarray | None) -> np.ndarray | None:
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return None
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        return None
    if image.shape[2] == 4:
        return np.ascontiguousarray(image[:, :, :3])
    return np.ascontiguousarray(image)


def _clean_number_text(raw: str) -> str:
    """Extract clean numeric digits while fixing common single-char OCR lookalikes."""
    normalized = unicodedata.normalize("NFKC", raw).strip()
    if not normalized:
        return ""
    # Collapse thousands separators (e.g. "10,000" -> "10000") before token splitting.
    normalized = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", normalized)
    tokens = [tok for tok in re.split(r"[\s:：,，]+", normalized) if tok]
    if not tokens:
        return ""

    # Prefer a token that already contains digits; otherwise consider single-char lookalikes.
    best_digits = ""
    best_score = -1.0
    for raw_token in tokens:
        token = raw_token.strip("+-./()[]【】\"'!?~*")
        if not token:
            continue
        pure_digits = "".join(ch for ch in token if ch.isdigit())
        if pure_digits and len(pure_digits) == len(token):
            if len(pure_digits) > len(best_digits) or best_score < 2.0:
                best_digits = pure_digits
                best_score = 2.0
            continue
        # Apply lookalike translation when the token is digits+lookalikes (requiring >=1 real digit for multi-char).
        valid_chars = sum(1 for ch in token if ch.isdigit() or ch in _LOOKALIKE_CHARS)
        if valid_chars == len(token) and (pure_digits or len(token) == 1):
            translated = token.translate(_DIGIT_LOOKALIKES)
            digits = "".join(ch for ch in translated if ch.isdigit())
            ratio = (len(pure_digits) + 0.5) / max(1, len(token))
            if digits and ratio > best_score:
                best_digits = digits
                best_score = ratio
        elif pure_digits and best_score < 1.0:
            best_digits = pure_digits
            best_score = 0.5
    return best_digits


def _join_text(left: str, right: str) -> str:
    if left and right and left[-1].isascii() and right[0].isascii() and left[-1].isalnum() and right[0].isalnum():
        return f"{left} {right}"
    return left + right


def _can_merge_fragments(a: dict[str, Any], b: dict[str, Any]) -> bool:
    ax1, ay1, ax2, ay2 = a["box"]
    bx1, by1, bx2, by2 = b["box"]
    ah, bh = ay2 - ay1, by2 - by1
    min_h = min(ah, bh)
    if min_h <= 0:
        return False
    gap = bx1 - ax2
    return (
        -min(6, max(2, min_h // 3)) <= gap <= min(14, max(4, int(min_h * 0.35)))
        and abs(a["cy"] - b["cy"]) <= max(4, int(min_h * 0.28))
        and max(ah, bh) <= 1.55 * min_h
    )


def _merge_line_fragments(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(items) <= 1:
        return items
    rows: list[list[dict[str, Any]]] = []
    for item in sorted(items, key=lambda d: (d["cy"], d["box"][0])):
        if not rows or abs(item["cy"] - rows[-1][0]["cy"]) > 14:
            rows.append([item])
        else:
            rows[-1].append(item)

    merged: list[dict[str, Any]] = []
    for row in rows:
        row.sort(key=lambda d: (d["box"][0], d["cy"]))
        line: list[dict[str, Any]] = []
        for item in row:
            if line and _can_merge_fragments(line[-1], item):
                prev = line.pop()
                x1 = min(prev["box"][0], item["box"][0])
                y1 = min(prev["box"][1], item["box"][1])
                x2 = max(prev["box"][2], item["box"][2])
                y2 = max(prev["box"][3], item["box"][3])
                item = {
                    "text": _join_text(prev["text"], item["text"]),
                    "box": (x1, y1, x2, y2),
                    "cx": (x1 + x2) // 2,
                    "cy": (y1 + y2) // 2,
                    "confidence": round(min(prev["confidence"], item["confidence"]), 4),
                }
            line.append(item)
        merged.extend(line)
    return merged


class PPOCREngine:
    """Standalone PPOCR ONNX engine supporting direct ROI recognition and full-frame OCR."""

    def __init__(self, model_dir: Path | str | None = None, intra_threads: int = 2) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else _DEFAULT_OCR_DIR
        self.intra_threads = max(1, int(intra_threads))
        self._det_session: Any = None
        self._rec_session: Any = None
        self._det_input_name = "x"
        self._rec_input_name = "x"
        self._keys: list[str] = []
        self.ready = False
        self._load_models()

    def _load_models(self) -> None:
        if ort is None:
            return
        det_path = self.model_dir / "det.onnx"
        rec_path = self.model_dir / "rec.onnx"
        keys_path = self.model_dir / "keys.txt"
        if not (det_path.is_file() and rec_path.is_file() and keys_path.is_file()):
            return
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.intra_threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

            self._det_session = ort.InferenceSession(
                str(det_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._rec_session = ort.InferenceSession(
                str(rec_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._det_input_name = self._det_session.get_inputs()[0].name
            self._rec_input_name = self._rec_session.get_inputs()[0].name
            self._keys = [""] + keys_path.read_text(encoding="utf-8").splitlines() + [" "]
            self.ready = True
        except Exception:
            self._det_session = None
            self._rec_session = None
            self._keys = []
            self.ready = False

    def _run_rec(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        h, w = crop_bgr.shape[:2]
        if h < 2 or w < 2:
            return "", 0.0
        target_w = min(480, max(8, round(48 * w / max(1, h))))
        padded_w = max(32, ((target_w + 15) // 16) * 16)
        interp = cv2.INTER_AREA if h > 72 else cv2.INTER_LINEAR
        resized = cv2.resize(crop_bgr, (target_w, 48), interpolation=interp)

        tensor = np.zeros((1, 3, 48, padded_w), dtype=np.float32)
        tensor[0, :, :, :target_w] = np.transpose(resized.astype(np.float32) / 127.5 - 1.0, (2, 0, 1))
        logits = self._rec_session.run(None, {self._rec_input_name: tensor})[0][0]

        if logits.ndim != 2 or logits.shape[0] == 0:
            return "", 0.0
        # Handle either already-softmaxed probabilities or raw logits defensively.
        if float(logits.max()) > 1.05 or float(logits.min()) < -0.05:
            shifted = logits - logits.max(axis=-1, keepdims=True)
            exps = np.exp(shifted)
            probs = exps / np.clip(exps.sum(axis=-1, keepdims=True), 1e-8, None)
        else:
            probs = logits

        indices = probs.argmax(axis=-1)
        scores = probs.max(axis=-1)
        prev = np.empty_like(indices)
        prev[0] = -1
        prev[1:] = indices[:-1]
        mask = (indices != 0) & (indices != prev)
        if not np.any(mask):
            return "", 0.0

        key_count = len(self._keys)
        chars = [self._keys[int(i)] for i in indices[mask] if int(i) < key_count]
        text = "".join(chars).strip()
        if not text:
            return "", 0.0
        return text, float(scores[mask].mean())

    @staticmethod
    def _pad_tight_crop(crop_bgr: np.ndarray) -> np.ndarray:
        h, w = crop_bgr.shape[:2]
        if h >= 24 and w >= 24:
            return crop_bgr
        pad_y = 3 if h < 24 else 0
        pad_x = 3 if w < 24 else 0
        return cv2.copyMakeBorder(crop_bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)

    @staticmethod
    def _enhance_contrast(crop_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        lo, hi = np.percentile(gray, (3, 97))
        if hi - lo > 6:
            stretched = np.clip((gray.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        else:
            stretched = gray
        if float(stretched.mean()) > 145.0:
            stretched = 255 - stretched
        return cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)

    def recognize_crop(self, crop_bgr: np.ndarray, is_number: bool = False) -> tuple[str, float]:
        """Ultra-fast direct recognition without running det.onnx (<15ms on HUD ROIs)."""
        if not self.ready:
            return "", 0.0
        bgr = _ensure_bgr(crop_bgr)
        if bgr is None or bgr.shape[0] < 4 or bgr.shape[1] < 4:
            return "", 0.0

        prepared = self._pad_tight_crop(bgr)
        text, conf = self._run_rec(prepared)
        if is_number:
            cleaned = _clean_number_text(text)
            if cleaned:
                text = cleaned
            else:
                text, conf = "", 0.0

        # Fast single fallback only when raw pass produced empty or weak output.
        if not text or conf < 0.55:
            alt_crop = self._enhance_contrast(prepared)
            alt_text, alt_conf = self._run_rec(alt_crop)
            if is_number:
                alt_text = _clean_number_text(alt_text)
                if not alt_text:
                    alt_conf = 0.0
            if alt_text and (not text or alt_conf > conf + 0.05):
                text, conf = alt_text, alt_conf

        return (text, round(conf, 4)) if text else ("", 0.0)

    def detect_and_recognize(
        self,
        frame_bgr: np.ndarray,
        max_boxes: int = 48,
        min_score: float = 0.50,
        roi: tuple[int, int, int, int] | None = None,
    ) -> list[dict[str, Any]]:
        """Detect and recognize text boxes across full frame or cropped ROI in 1280x720 coords."""
        if not self.ready:
            return []
        bgr = _ensure_bgr(frame_bgr)
        if bgr is None:
            return []
        orig_h, orig_w = bgr.shape[:2]
        if orig_h < 8 or orig_w < 8:
            return []

        ox, oy = 0, 0
        work_bgr = bgr
        if roi is not None:
            rx1, ry1, rx2, ry2 = roi
            sx1 = max(0, min(orig_w, round(rx1 * orig_w / SCREEN_WIDTH)))
            sy1 = max(0, min(orig_h, round(ry1 * orig_h / SCREEN_HEIGHT)))
            sx2 = max(0, min(orig_w, round(rx2 * orig_w / SCREEN_WIDTH)))
            sy2 = max(0, min(orig_h, round(ry2 * orig_h / SCREEN_HEIGHT)))
            if sx2 - sx1 < 8 or sy2 - sy1 < 8:
                return []
            ox, oy = sx1, sy1
            work_bgr = np.ascontiguousarray(bgr[sy1:sy2, sx1:sx2])

        work_h, work_w = work_bgr.shape[:2]
        if roi is None and work_w >= 640:
            det_w = 640
        else:
            det_w = max(64, min(640, ((work_w + 31) // 32) * 32))
        det_h = max(32, int(round((work_h * det_w / max(1, work_w)) / 32.0)) * 32)

        resized = cv2.resize(work_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA if work_w > det_w else cv2.INTER_LINEAR)
        norm = (resized.astype(np.float32) / 255.0 - _DET_MEAN) / _DET_STD
        det_inp = np.transpose(norm, (2, 0, 1))[None, ...]
        prob_map = self._det_session.run(None, {self._det_input_name: det_inp})[0][0, 0]

        binary = (prob_map > 0.35).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num_labels <= 1:
            return []

        scale_x = work_w / float(det_w)
        scale_y = work_h / float(det_h)
        candidates: list[tuple[float, int, int, int, int]] = []
        for comp_id in range(1, num_labels):
            x, y, bw, bh, area = (int(v) for v in stats[comp_id])
            if area < 4 or bw < 2 or bh < 2:
                continue
            comp_slice = prob_map[y : y + bh, x : x + bw]
            comp_mask = labels[y : y + bh, x : x + bw] == comp_id
            box_score = float(comp_slice[comp_mask].mean()) if np.any(comp_mask) else 0.0
            if box_score < 0.38:
                continue

            # DBNet rectangle unclip (preserves narrow / single-char boxes cleanly).
            unclip = 0.80 * (bw * bh) / max(1, bw + bh)
            pad_x = max(2, min(int(round(unclip)), int(bh * 1.1) + 4))
            pad_y = max(3, min(int(round(unclip * 1.15)), int(bh * 1.15) + 4))

            cx1 = max(0, int(round((x - pad_x) * scale_x)))
            cy1 = max(0, int(round((y - pad_y) * scale_y)))
            cx2 = min(work_w, int(round((x + bw + pad_x) * scale_x)))
            cy2 = min(work_h, int(round((y + bh + pad_y) * scale_y)))
            if cx2 - cx1 < 4 or cy2 - cy1 < 4:
                continue
            candidates.append((box_score, cx1, cy1, cx2, cy2))

        if not candidates:
            return []

        if len(candidates) > max_boxes:
            candidates.sort(key=lambda item: (item[0], min((item[3] - item[1]) * (item[4] - item[2]), 12000)), reverse=True)
            candidates = candidates[:max_boxes]
        candidates.sort(key=lambda item: (item[2] // 16, item[1]))

        results: list[dict[str, Any]] = []
        for _, cx1, cy1, cx2, cy2 in candidates:
            crop = work_bgr[cy1:cy2, cx1:cx2]
            text, conf = self._run_rec(self._pad_tight_crop(crop))
            if not text or conf < min_score:
                continue
            # Keep single-char alphanumeric, CJK, and control symbols; filter lone stray punctuation at weak conf.
            if len(text) == 1 and not (text.isalnum() or text in _SHORT_KEEP_SYMBOLS or ord(text) > 127):
                if conf < 0.72:
                    continue

            fx1 = max(0, min(SCREEN_WIDTH, round((ox + cx1) * SCREEN_WIDTH / orig_w)))
            fy1 = max(0, min(SCREEN_HEIGHT, round((oy + cy1) * SCREEN_HEIGHT / orig_h)))
            fx2 = max(0, min(SCREEN_WIDTH, round((ox + cx2) * SCREEN_WIDTH / orig_w)))
            fy2 = max(0, min(SCREEN_HEIGHT, round((oy + cy2) * SCREEN_HEIGHT / orig_h)))
            if fx2 <= fx1 or fy2 <= fy1:
                continue
            results.append(
                {
                    "text": text,
                    "box": (fx1, fy1, fx2, fy2),
                    "cx": (fx1 + fx2) // 2,
                    "cy": (fy1 + fy2) // 2,
                    "confidence": round(conf, 4),
                }
            )

        return _merge_line_fragments(results)

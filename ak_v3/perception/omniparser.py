"""Clean OmniParser v2 ONNX icon/button detector for 1280x720 UI perception."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ak_v3.contracts import SCREEN_HEIGHT, SCREEN_WIDTH

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional degraded mode
    ort = None  # type: ignore[assignment]


_DEFAULT_OMNI_PATHS = (
    Path(__file__).resolve().parents[2] / "models" / "omniparser_v2_icon_detect.onnx",
    Path("/app/resource/model/omniparser_v2_icon_detect.onnx"),
)


def _nms_xywh(boxes: list[list[int]], scores: list[float], score_th: float, iou_th: float) -> list[int]:
    if not boxes:
        return []
    idxs = cv2.dnn.NMSBoxes(boxes, scores, score_th, iou_th)
    if len(idxs) == 0:
        return []
    return [int(i) for i in np.asarray(idxs).reshape(-1).tolist()]


class OmniParserDetector:
    """General-purpose OmniParser v2 ONNX icon detector with dark-modal adaptive threshold."""

    DARK_CONF_THRESHOLD = 0.06
    NORMAL_CONF_THRESHOLD = 0.16
    DARK_MEDIAN_CUTOFF = 95.0

    def __init__(self, model_path: Path | str | None = None, intra_threads: int = 2) -> None:
        self.model_path = self._resolve_path(model_path)
        self.intra_threads = max(1, int(intra_threads))
        self._session: Any = None
        self._input_name = "images"
        self.ready = False
        self.last_conf_threshold: float = self.NORMAL_CONF_THRESHOLD
        self._load_model()

    @staticmethod
    def _resolve_path(explicit: Path | str | None) -> Path | None:
        if explicit is not None:
            p = Path(explicit)
            return p if p.is_file() else None
        env = os.environ.get("OMNIPARSER_ONNX_PATH", "").strip()
        if env:
            p = Path(env)
            return p if p.is_file() else None
        for candidate in _DEFAULT_OMNI_PATHS:
            if candidate.is_file():
                return candidate
        return None

    def _load_model(self) -> None:
        if ort is None or self.model_path is None or not self.model_path.is_file():
            return
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.intra_threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self._session = ort.InferenceSession(
                str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
            self.ready = True
        except Exception:
            self._session = None
            self.ready = False

    def detect(
        self,
        frame_bgr: np.ndarray,
        *,
        is_dark_modal: bool | None = None,
        nms_iou: float = 0.45,
        max_detections: int = 40,
    ) -> list[dict[str, Any]]:
        """Run letterboxed 640x640 OmniParser ONNX and return 1280x720 icon/button boxes."""
        if not self.ready or frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3:
            return []
        height, width = frame_bgr.shape[:2]
        if height < 16 or width < 16:
            return []

        if is_dark_modal is None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            median_gray = float(np.median(gray[int(0.15 * height) : int(0.90 * height), :]))
            use_dark = median_gray < self.DARK_MEDIAN_CUTOFF
        else:
            use_dark = bool(is_dark_modal)
        conf_th = self.DARK_CONF_THRESHOLD if use_dark else self.NORMAL_CONF_THRESHOLD
        self.last_conf_threshold = conf_th

        scale = min(640.0 / width, 640.0 / height)
        nw, nh = int(round(width * scale)), int(round(height * scale))
        px, py = (640 - nw) // 2, (640 - nh) // 2
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[py : py + nh, px : px + nw] = cv2.resize(frame_bgr[:, :, :3], (nw, nh), interpolation=cv2.INTER_AREA)

        inp = np.transpose(canvas[:, :, ::-1].astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        out = self._session.run(None, {self._input_name: inp})[0]
        arr = out[0].T if out.shape[1] < out.shape[2] else out[0]

        keep = arr[:, 4] >= conf_th
        if not np.any(keep):
            return []

        raw_boxes = arr[keep, :4]
        scores = arr[keep, 4]
        xywh: list[list[int]] = []
        valid_scores: list[float] = []
        max_area = 0.35 * SCREEN_WIDTH * SCREEN_HEIGHT

        for (cx, cy, bw, bh), sc in zip(raw_boxes, scores):
            x1 = max(0, min(SCREEN_WIDTH, round(((float(cx) - float(bw) / 2.0) - px) / scale * SCREEN_WIDTH / width)))
            y1 = max(0, min(SCREEN_HEIGHT, round(((float(cy) - float(bh) / 2.0) - py) / scale * SCREEN_HEIGHT / height)))
            x2 = max(0, min(SCREEN_WIDTH, round(((float(cx) + float(bw) / 2.0) - px) / scale * SCREEN_WIDTH / width)))
            y2 = max(0, min(SCREEN_HEIGHT, round(((float(cy) + float(bh) / 2.0) - py) / scale * SCREEN_HEIGHT / height)))
            rw, rh = x2 - x1, y2 - y1
            if rw < 10 or rh < 10:
                continue
            if rw * rh > max_area or (rw >= int(0.85 * SCREEN_WIDTH) and rh >= int(0.70 * SCREEN_HEIGHT)):
                continue
            xywh.append([x1, y1, rw, rh])
            valid_scores.append(float(sc))

        if not xywh:
            return []

        picked = _nms_xywh(xywh, valid_scores, conf_th, nms_iou)
        picked.sort(key=lambda idx: valid_scores[idx], reverse=True)
        picked = picked[:max_detections]

        results: list[dict[str, Any]] = []
        for idx in picked:
            x1, y1, rw, rh = xywh[idx]
            x2, y2 = x1 + rw, y1 + rh
            kind = "button" if (rw >= 90 and rw >= 1.8 * rh) else "icon"
            results.append(
                {
                    "kind": kind,
                    "box": (x1, y1, x2, y2),
                    "cx": (x1 + x2) // 2,
                    "cy": (y1 + y2) // 2,
                    "confidence": round(min(1.0, valid_scores[idx]), 4),
                }
            )
        return results

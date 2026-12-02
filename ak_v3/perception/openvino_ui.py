"""Fast local OpenVINO System 1 UI classifier (YOLO11n-cls) + button detector (YOLO11s)."""

from __future__ import annotations

import json
import logging
import mmap
import os
from pathlib import Path
import platform
import re
import sys
import threading
import time
from typing import Any, Literal

import cv2
import numpy as np

from ak_v3.contracts import SCREEN_HEIGHT, SCREEN_WIDTH
from ak_v3.dataset.ontology import DETECTION_CLASS_ZH

try:
    import openvino as ov
except ImportError:  # pragma: no cover - optional degraded mode
    ov = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_DEFAULT_BUNDLE_DIRS = (
    Path(__file__).resolve().parents[2] / "models" / "ak_ui_v1",
    Path("/app/resource/model/ak_ui_v1"),
    Path("/app/models/ak_ui_v1"),
)

_ICON_CLASSES = frozenset(
    {
        "red_dot",
        "star_filled",
        "star_empty",
        "lock_icon",
        "refund_badge",
        "btn_settings",
        "btn_mail",
        "btn_info",
        "btn_close_x",
    }
)


def _cpu_jit_available() -> bool:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return True
    try:
        # OpenVINO's ARM CPU JIT uses MAP_JIT (0x0800) on Apple Silicon and can
        # abort in native code when executable mappings are denied by a sandbox.
        flags = mmap.MAP_PRIVATE | mmap.MAP_ANON | getattr(mmap, "MAP_JIT", 0x0800)
        with mmap.mmap(-1, mmap.PAGESIZE, flags=flags, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC):
            return True
    except OSError as exc:
        logger.warning("OpenVINO CPU JIT is unavailable: %s", exc)
        return False


def _parse_metadata_yaml(path: Path) -> tuple[tuple[int, int] | None, dict[int, str]]:
    """Parse minimal imgsz and names mapping from Ultralytics metadata.yaml without PyYAML."""
    if not path.is_file():
        return None, {}
    imgsz_vals: list[int] = []
    names: dict[int, str] = {}
    section: str | None = None
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if section == "imgsz" and stripped.startswith("-"):
            val = stripped.lstrip("-").strip()
            if val.isdigit():
                imgsz_vals.append(int(val))
            continue
        if not raw_line.startswith((" ", "\t")):
            key, _, rest = stripped.partition(":")
            key = key.strip()
            section = key if key in {"imgsz", "names"} else None
            if section == "imgsz" and rest.strip():
                nums = re.findall(r"\d+", rest)
                imgsz_vals.extend(int(n) for n in nums[:2])
            continue
        if section == "names":
            m = re.match(r"^(\d+)\s*:\s*(.+?)\s*$", stripped)
            if m:
                idx = int(m.group(1))
                label = m.group(2).strip().strip("\"'")
                names[idx] = label
    hw = (imgsz_vals[0], imgsz_vals[1]) if len(imgsz_vals) >= 2 else None
    return hw, names


def _to_bgr3_checked(frame_bgr: np.ndarray | None) -> np.ndarray | None:
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
        return None
    if frame_bgr.ndim == 2:
        return cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
    if frame_bgr.ndim == 3 and frame_bgr.shape[2] == 1:
        return cv2.cvtColor(frame_bgr[:, :, 0], cv2.COLOR_GRAY2BGR)
    if frame_bgr.ndim == 3 and frame_bgr.shape[2] >= 3:
        return np.ascontiguousarray(frame_bgr[:, :, :3])
    return None


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / float(denom) if denom > 0 else 0.0


def _infer_model_hw(model: Any) -> tuple[int, int] | None:
    try:
        shape = list(model.inputs[0].shape)
        if len(shape) == 4 and int(shape[2]) >= 32 and int(shape[3]) >= 32:
            return int(shape[2]), int(shape[3])
    except Exception:
        pass
    return None


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float32, copy=False)
    if x.size == 0:
        return x
    if float(x.min()) >= 0.0 and abs(float(x.sum()) - 1.0) <= 0.02:
        return x
    shifted = x - float(x.max())
    exps = np.exp(shifted)
    denom = float(exps.sum())
    return exps / denom if denom > 0.0 else exps


class OpenVINOUIEngine:
    """Dual OpenVINO System 1 UI classifier & semantic button/widget detector on CPU."""

    DEFAULT_CONF_THRESHOLD = 0.30
    DARK_CONF_THRESHOLD = 0.22

    def __init__(
        self,
        bundle_dir: Path | str | None = None,
        *,
        intra_threads: int = 2,
        precision: str | None = None,
        cls_crop_mode: Literal["center_crop", "resize"] = "center_crop",
    ) -> None:
        self.bundle_dir = self._resolve_bundle_dir(bundle_dir)
        self.intra_threads = max(1, int(intra_threads))
        self.precision = (precision or os.environ.get("AK_UI_PRECISION", "auto") or "auto").strip().lower()
        self.cls_crop_mode = cls_crop_mode

        self.cls_ready = False
        self.det_ready = False
        self.ready = False
        self.cls_precision = ""
        self.det_precision = ""
        self.cls_imgsz: tuple[int, int] = (256, 256)
        self.det_imgsz: tuple[int, int] = (384, 640)
        self.cls_names: dict[int, str] = {}
        self.det_names: dict[int, str] = {}
        self.ontology_version = ""
        self.eval_metrics: dict[str, Any] = {}
        self.unavailable_reason = ""
        self.last_cls_ms: int = 0
        self.last_det_ms: int = 0

        self._core: Any = None
        self._cls_req: Any = None
        self._det_req: Any = None
        self._cls_lock = threading.Lock()
        self._det_lock = threading.Lock()

        self._load_models()

    @staticmethod
    def _resolve_bundle_dir(explicit: Path | str | None) -> Path | None:
        if explicit is not None:
            p = Path(explicit)
            return p if p.is_dir() else None
        env = os.environ.get("AK_UI_MODEL_DIR", "").strip()
        if env:
            p = Path(env)
            return p if p.is_dir() else None
        for candidate in _DEFAULT_BUNDLE_DIRS:
            if candidate.is_dir():
                return candidate
        return None

    def _precision_order(self) -> tuple[str, ...]:
        if self.precision == "fp16":
            return ("fp16", "int8")
        return ("int8", "fp16")

    def _iter_submodels(self, prefix: str) -> list[tuple[Path, str]]:
        assert self.bundle_dir is not None
        candidates: list[tuple[Path, str]] = []
        for prec in self._precision_order():
            xml_path = self.bundle_dir / f"{prefix}_{prec}_openvino" / "best.xml"
            if xml_path.is_file():
                candidates.append((xml_path, prec))
        direct_xml = self.bundle_dir / f"{prefix}_openvino" / "best.xml"
        if direct_xml.is_file():
            candidates.append((direct_xml, "default"))
        return candidates

    def _pick_submodel(self, prefix: str) -> tuple[Path | None, str]:
        candidates = self._iter_submodels(prefix)
        return candidates[0] if candidates else (None, "")

    def _load_models(self) -> None:
        if ov is None or self.bundle_dir is None or not self.bundle_dir.is_dir():
            return
        if not _cpu_jit_available():
            self.unavailable_reason = "OpenVINO CPU JIT requires executable memory"
            return

        ont_path = self.bundle_dir / "ontology.json"
        if ont_path.is_file():
            try:
                ont = json.loads(ont_path.read_text(encoding="utf-8"))
                self.ontology_version = str(ont.get("ontology_version") or "")
            except Exception:
                pass
        metrics_path = self.bundle_dir / "eval_metrics.json"
        if metrics_path.is_file():
            try:
                self.eval_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        try:
            core = ov.Core()
            self._core = core
        except Exception:
            self._cls_req = None
            self._det_req = None
            self.cls_ready = False
            self.det_ready = False
            self.ready = False
            return

        ov_cfg = {
            "INFERENCE_NUM_THREADS": str(self.intra_threads),
            "PERFORMANCE_HINT": "LATENCY",
        }

        for cls_xml, cls_prec in self._iter_submodels("cls"):
            try:
                hw, names = _parse_metadata_yaml(cls_xml.with_name("metadata.yaml"))
                cls_model = core.read_model(str(cls_xml))
                compiled_cls = core.compile_model(cls_model, "CPU", ov_cfg)
                self._cls_req = compiled_cls.create_infer_request()
                inferred_hw = hw or _infer_model_hw(cls_model)
                if inferred_hw:
                    self.cls_imgsz = inferred_hw
                self.cls_names = names
                self.cls_precision = cls_prec
                self.cls_ready = True
                break
            except Exception:
                self._cls_req = None
                self.cls_ready = False

        for det_xml, det_prec in self._iter_submodels("det"):
            try:
                hw, names = _parse_metadata_yaml(det_xml.with_name("metadata.yaml"))
                det_model = core.read_model(str(det_xml))
                compiled_det = core.compile_model(det_model, "CPU", ov_cfg)
                self._det_req = compiled_det.create_infer_request()
                inferred_hw = hw or _infer_model_hw(det_model)
                if inferred_hw:
                    self.det_imgsz = inferred_hw
                self.det_names = names
                self.det_precision = det_prec
                self.det_ready = True
                break
            except Exception:
                self._det_req = None
                self.det_ready = False

        self.ready = self.cls_ready or self.det_ready

    def _preprocess_cls(self, frame_bgr: np.ndarray) -> np.ndarray:
        th, tw = self.cls_imgsz
        h, w = frame_bgr.shape[:2]
        if self.cls_crop_mode == "center_crop" and th == tw and h > 0 and w > 0:
            # Square targets use CenterCrop (matching Ultralytics square mode); non-square 16:9 targets resize full frame.
            scale = max(float(th) / float(h), float(tw) / float(w))
            nw = max(tw, int(round(w * scale)))
            nh = max(th, int(round(h * scale)))
            resized = cv2.resize(frame_bgr[:, :, :3], (nw, nh), interpolation=cv2.INTER_LINEAR)
            x0 = max(0, (nw - tw) // 2)
            y0 = max(0, (nh - th) // 2)
            cropped = resized[y0 : y0 + th, x0 : x0 + tw]
        else:
            cropped = cv2.resize(frame_bgr[:, :, :3], (tw, th), interpolation=cv2.INTER_LINEAR)
        rgb = cropped[:, :, ::-1].astype(np.float32) / 255.0
        return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...])

    def classify(self, frame_bgr: np.ndarray) -> tuple[str, float, list[tuple[str, float]]]:
        """Classify a BGR frame into an Arknights UI scene; returns (top1, conf, top3)."""
        if not self.cls_ready or self._cls_req is None:
            return "", 0.0, []
        bgr = _to_bgr3_checked(frame_bgr)
        if bgr is None or bgr.shape[0] < 16 or bgr.shape[1] < 16:
            return "", 0.0, []
        t0 = time.perf_counter()
        inp = self._preprocess_cls(bgr)
        with self._cls_lock:
            self._cls_req.infer({0: inp})
            raw = np.array(self._cls_req.get_output_tensor(0).data).reshape(-1)
        probs = _softmax(raw)
        self.last_cls_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
        if probs.size == 0:
            return "", 0.0, []
        top_idxs = np.argsort(probs)[::-1][:3]
        top3 = [(self.cls_names.get(int(idx), str(idx)), round(float(probs[idx]), 4)) for idx in top_idxs]
        return top3[0][0], top3[0][1], top3

    def detect(
        self,
        frame_bgr: np.ndarray,
        *,
        is_dark_modal: bool = False,
        conf_th: float | None = None,
        nms_iou: float = 0.45,
        max_detections: int = 45,
    ) -> list[dict[str, Any]]:
        """Run YOLO11s OpenVINO UI button/widget detection mapped to 1280x720."""
        if not self.det_ready or self._det_req is None:
            return []
        bgr = _to_bgr3_checked(frame_bgr)
        if bgr is None:
            return []
        h, w = bgr.shape[:2]
        if h < 16 or w < 16:
            return []
        if int(bgr.max()) < 18:
            self.last_det_ms = 0
            return []

        t0 = time.perf_counter()
        th, tw = self.det_imgsz
        scale = min(float(tw) / float(w), float(th) / float(h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        px, py = (tw - nw) // 2, (th - nh) // 2
        canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
        canvas[py : py + nh, px : px + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        inp = np.ascontiguousarray(np.transpose(canvas[:, :, ::-1].astype(np.float32) / 255.0, (2, 0, 1))[None, ...])

        with self._det_lock:
            self._det_req.infer({0: inp})
            out = np.array(self._det_req.get_output_tensor(0).data)

        arr = out[0].T if out.shape[1] < out.shape[2] else out[0]
        if arr.shape[1] <= 4:
            self.last_det_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
            return []

        cls_scores_all = arr[:, 4:]
        cls_ids = np.argmax(cls_scores_all, axis=1)
        scores = cls_scores_all[np.arange(arr.shape[0]), cls_ids]

        threshold = float(conf_th) if conf_th is not None else (self.DARK_CONF_THRESHOLD if is_dark_modal else self.DEFAULT_CONF_THRESHOLD)
        keep = scores >= threshold
        if not np.any(keep):
            self.last_det_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
            return []

        kept_boxes = arr[keep, :4]
        kept_cls = cls_ids[keep]
        kept_scores = scores[keep]
        max_area = int(0.75 * SCREEN_WIDTH * SCREEN_HEIGHT)

        by_class: dict[int, tuple[list[list[int]], list[float]]] = {}
        for (cx, cy, bw, bh), cid_raw, sc_raw in zip(kept_boxes, kept_cls, kept_scores):
            x1 = max(0, min(SCREEN_WIDTH, int(round(((float(cx) - float(bw) / 2.0) - px) / scale * SCREEN_WIDTH / w))))
            y1 = max(0, min(SCREEN_HEIGHT, int(round(((float(cy) - float(bh) / 2.0) - py) / scale * SCREEN_HEIGHT / h))))
            x2 = max(0, min(SCREEN_WIDTH, int(round(((float(cx) + float(bw) / 2.0) - px) / scale * SCREEN_WIDTH / w))))
            y2 = max(0, min(SCREEN_HEIGHT, int(round(((float(cy) + float(bh) / 2.0) - py) / scale * SCREEN_HEIGHT / h))))
            rw, rh = x2 - x1, y2 - y1
            if rw < 6 or rh < 6 or (rw * rh) > max_area:
                continue
            cid = int(cid_raw)
            bucket = by_class.setdefault(cid, ([], []))
            bucket[0].append([x1, y1, rw, rh])
            bucket[1].append(float(sc_raw))

        detections: list[dict[str, Any]] = []
        for cid, (xywh_list, sc_list) in by_class.items():
            idxs = cv2.dnn.NMSBoxes(xywh_list, sc_list, threshold, nms_iou)
            if len(idxs) == 0:
                continue
            cls_name = self.det_names.get(cid, f"cls_{cid}")
            if cls_name == "tutorial_spotlight":
                kind: Literal["spotlight", "icon", "button"] = "spotlight"
            elif cls_name in _ICON_CLASSES:
                kind = "icon"
            else:
                kind = "button"
            cls_zh = DETECTION_CLASS_ZH.get(cls_name, cls_name)
            for raw_idx in np.asarray(idxs).reshape(-1).tolist():
                x1, y1, rw, rh = xywh_list[int(raw_idx)]
                x2, y2 = x1 + rw, y1 + rh
                detections.append(
                    {
                        "cls": cls_name,
                        "cls_zh": cls_zh,
                        "kind": kind,
                        "box": (x1, y1, x2, y2),
                        "cx": (x1 + x2) // 2,
                        "cy": (y1 + y2) // 2,
                        "confidence": round(min(1.0, sc_list[int(raw_idx)]), 4),
                    }
                )

        # Class-agnostic NMS across overlapping detections (specific classes get +0.15 priority over btn_generic).
        detections.sort(
            key=lambda d: float(d["confidence"]) + (0.0 if d["cls"] == "btn_generic" else 0.15),
            reverse=True,
        )
        deduped: list[dict[str, Any]] = []
        for det in detections:
            if any(_box_iou(det["box"], kept["box"]) >= 0.65 for kept in deduped):
                continue
            deduped.append(det)

        deduped.sort(key=lambda d: d["confidence"], reverse=True)
        self.last_det_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
        return deduped[:max_detections]

    def status(self) -> dict[str, Any]:
        """Return OpenVINO UI model availability, active precisions, and latest timings."""
        return {
            "ready": self.ready,
            "unavailable_reason": self.unavailable_reason,
            "cls_ready": self.cls_ready,
            "det_ready": self.det_ready,
            "bundle_dir": str(self.bundle_dir) if self.bundle_dir else "",
            "ontology_version": self.ontology_version,
            "cls_precision": self.cls_precision,
            "det_precision": self.det_precision,
            "cls_classes_count": len(self.cls_names),
            "det_classes_count": len(self.det_names),
            "last_cls_ms": self.last_cls_ms,
            "last_det_ms": self.last_det_ms,
            "eval_metrics": dict(self.eval_metrics),
        }

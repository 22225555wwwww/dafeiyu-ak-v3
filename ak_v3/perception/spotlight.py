"""General tutorial spotlight, highlight ring, and dimmed-modal cutout detector.

Zero hardcoded stages or coordinates: uses luminance statistics, local contrast
against darkened overlays, and high-saturation cyan/amber/white highlight borders
to surface ANY tutorial cutout, glowing card/tile, or modal overlay universally.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ak_v3.contracts import SCREEN_HEIGHT, SCREEN_WIDTH

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class FrameLightingStats:
    median_gray: float
    dark_ratio: float
    p95_gray: float
    mean_gray: float
    is_black_loading: bool
    is_dark_modal: bool


def _to_bgr3(frame_bgr: np.ndarray) -> np.ndarray | None:
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim < 2 or frame_bgr.size == 0:
        return None
    if frame_bgr.ndim == 2:
        return cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
    if frame_bgr.ndim == 3 and frame_bgr.shape[2] == 1:
        return cv2.cvtColor(frame_bgr[:, :, 0], cv2.COLOR_GRAY2BGR)
    if frame_bgr.ndim == 3 and frame_bgr.shape[2] >= 3:
        return np.ascontiguousarray(frame_bgr[:, :, :3])
    return None


def analyze_frame_lighting(frame_bgr: np.ndarray) -> tuple[FrameLightingStats, np.ndarray]:
    """Compute global luminance stats and grayscale image in one pass."""
    bgr = _to_bgr3(frame_bgr)
    if bgr is None:
        return (
            FrameLightingStats(
                median_gray=0.0,
                dark_ratio=1.0,
                p95_gray=0.0,
                mean_gray=0.0,
                is_black_loading=True,
                is_dark_modal=False,
            ),
            np.zeros((0, 0), dtype=np.uint8),
        )
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    median_gray = float(np.median(gray))
    mean_gray = float(gray.mean())
    dark_ratio = float(np.mean(gray < 70))
    p95_gray = float(np.percentile(gray, 95))
    is_black_loading = p95_gray < 18.0 or (mean_gray <= 8.0 and float(np.mean(gray > 18)) <= 0.03)
    is_dark_modal = (not is_black_loading) and (median_gray < 95.0 or dark_ratio > 0.55)
    stats = FrameLightingStats(
        median_gray=median_gray,
        dark_ratio=dark_ratio,
        p95_gray=p95_gray,
        mean_gray=mean_gray,
        is_black_loading=is_black_loading,
        is_dark_modal=is_dark_modal,
    )
    return stats, gray


def _box_intersection(a: Box, b: Box) -> int:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _box_area(box: Box) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _dedup_boxes(candidates: list[tuple[float, Box]], max_boxes: int = 8) -> list[Box]:
    candidates.sort(key=lambda item: item[0], reverse=True)
    kept: list[Box] = []
    for _, box in candidates:
        area = _box_area(box)
        if area <= 0:
            continue
        duplicate = False
        for existing in kept:
            inter = _box_intersection(box, existing)
            ex_area = _box_area(existing)
            if inter >= 0.70 * min(area, ex_area):
                duplicate = True
                break
        if not duplicate:
            kept.append(box)
            if len(kept) >= max_boxes:
                break
    return kept


def _edge_coverage(mask: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> int:
    """Count how many of the 4 bounding box edges carry significant highlight pixels."""
    band = max(3, min(8, min(x2 - x1, y2 - y1) // 6))
    top = float(np.mean(mask[y1 : min(y2, y1 + band), x1:x2] > 0))
    bottom = float(np.mean(mask[max(y1, y2 - band) : y2, x1:x2] > 0))
    left = float(np.mean(mask[y1:y2, x1 : min(x2, x1 + band)] > 0))
    right = float(np.mean(mask[y1:y2, max(x1, x2 - band) : x2] > 0))
    return sum(ratio >= 0.30 for ratio in (top, bottom, left, right))


def _outer_ring_median(gray: np.ndarray, x1: int, y1: int, x2: int, y2: int, fallback: float) -> float:
    h, w = gray.shape[:2]
    pad = 18
    ox1, oy1 = max(0, x1 - pad), max(0, y1 - pad)
    ox2, oy2 = min(w, x2 + pad), min(h, y2 + pad)
    patch = gray[oy1:oy2, ox1:ox2]
    if patch.size == 0:
        return fallback
    ring_mask = np.ones(patch.shape, dtype=bool)
    ring_mask[y1 - oy1 : y2 - oy1, x1 - ox1 : x2 - ox1] = False
    ring_pixels = patch[ring_mask]
    if ring_pixels.size < 16:
        return fallback
    return float(np.median(ring_pixels))


def _scale_box_to_720(box: Box, width: int, height: int) -> Box:
    x1, y1, x2, y2 = box
    if width == SCREEN_WIDTH and height == SCREEN_HEIGHT:
        return box
    return (
        max(0, min(SCREEN_WIDTH, round(x1 * SCREEN_WIDTH / width))),
        max(0, min(SCREEN_HEIGHT, round(y1 * SCREEN_HEIGHT / height))),
        max(0, min(SCREEN_WIDTH, round(x2 * SCREEN_WIDTH / width))),
        max(0, min(SCREEN_HEIGHT, round(y2 * SCREEN_HEIGHT / height))),
    )


def detect_spotlights_and_modals(
    frame_bgr: np.ndarray,
    *,
    lighting: tuple[FrameLightingStats, np.ndarray] | None = None,
) -> tuple[bool, bool, list[Box]]:
    """Detect dimmed modals and bright/glowing tutorial spotlight cutouts.

    Returns:
        `(is_dark_modal, has_spotlight, spotlight_boxes)` where `spotlight_boxes`
        are `(x1, y1, x2, y2)` bounding boxes in 1280x720 coordinates.
    """
    bgr = _to_bgr3(frame_bgr)
    if bgr is None:
        return False, False, []
    height, width = bgr.shape[:2]
    if height < 16 or width < 16:
        return False, False, []

    stats, gray = lighting if lighting is not None else analyze_frame_lighting(bgr)
    if stats.is_black_loading:
        return False, False, []

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    candidates: list[tuple[float, Box]] = []
    scale_x = width / float(SCREEN_WIDTH)
    scale_y = height / float(SCREEN_HEIGHT)
    min_w = max(12, int(round(20 * scale_x)))
    min_h = max(12, int(round(20 * scale_y)))
    max_w = int(round(700 * scale_x))
    max_h = int(round(700 * scale_y))
    max_area = 0.35 * width * height

    if stats.dark_ratio >= 0.68 and stats.median_gray < 65.0:
        bright_thresh = max(95.0, min(180.0, stats.median_gray + 65.0))
        bright_mask = gray > bright_thresh
        glow_cyan = (hue >= 80) & (hue <= 108) & (sat >= 125) & (val >= 145)
        glow_amber = (hue >= 14) & (hue <= 36) & (sat >= 135) & (val >= 160)
        combined = (bright_mask | glow_cyan | glow_amber).astype(np.uint8) * 255
        closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
                continue
            area = bw * bh
            if area > max_area:
                continue
            x2, y2 = x + bw, y + bh
            raw_pixels = int(np.count_nonzero(combined[y:y2, x:x2]))
            if raw_pixels < 60:
                continue

            inner_gray = gray[y:y2, x:x2]
            inner_mean = float(inner_gray.mean())
            inner_median = float(np.median(inner_gray))
            inner_p75 = float(np.percentile(inner_gray, 75))
            ring_med = _outer_ring_median(gray, x, y, x2, y2, stats.median_gray)
            glow_edges = _edge_coverage(combined, x, y, x2, y2)

            min_cutout_w = max(20, int(round(20 * scale_x)))
            min_cutout_h = max(20, int(round(20 * scale_y)))
            is_solid_cutout = (
                bw >= min_cutout_w
                and bh >= min_cutout_h
                and (ring_med < 55.0)
                and (inner_median >= max(115.0, ring_med + 50.0))
                and (inner_mean >= ring_med + 42.0)
                and (inner_p75 >= bright_thresh - 10.0)
            )
            is_hollow_frame = (
                bw >= max(24, min_cutout_w)
                and bh >= max(24, min_cutout_h)
                and (glow_edges >= 3)
                and (ring_med < 60.0)
            )
            if not (is_solid_cutout or is_hollow_frame):
                continue

            contrast_gain = max(0.0, inner_mean - ring_med) + (35.0 if is_hollow_frame else 0.0)
            score = contrast_gain * np.sqrt(float(area))
            candidates.append((score, _scale_box_to_720((x, y, x2, y2), width, height)))
    else:
        # On normal (non-dimmed) screens, require a strict 4-edge hollow glowing ring
        # (never match operator rarity cyan/amber diagonal bars or normal UI badges).
        glow_cyan = (hue >= 84) & (hue <= 102) & (sat >= 175) & (val >= 200)
        glow_amber = (hue >= 16) & (hue <= 30) & (sat >= 185) & (val >= 210)
        glow_mask = (glow_cyan | glow_amber).astype(np.uint8) * 255
        if int(np.count_nonzero(glow_mask)) >= 80:
            closed = cv2.morphologyEx(glow_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, bw, bh = cv2.boundingRect(contour)
                if not (max(24, min_w) <= bw <= int(round(440 * scale_x)) and max(24, min_h) <= bh <= int(round(440 * scale_y))):
                    continue
                x2, y2 = x + bw, y + bh
                glow_px = int(np.count_nonzero(glow_mask[y:y2, x:x2]))
                fill = glow_px / float(bw * bh)
                edges = _edge_coverage(glow_mask, x, y, x2, y2)
                is_ring = edges == 4 and 0.06 <= fill <= 0.45
                if not is_ring:
                    continue
                score = float(glow_px) * 1.4
                candidates.append((score, _scale_box_to_720((x, y, x2, y2), width, height)))

    spotlight_boxes = _dedup_boxes(candidates, max_boxes=8)
    has_spotlight = len(spotlight_boxes) > 0
    return stats.is_dark_modal, has_spotlight, spotlight_boxes

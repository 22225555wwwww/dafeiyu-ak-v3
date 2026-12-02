"""Ultra-fast ROI-only BattleHUDParser (<80ms target, ZERO full-frame PPOCR).

Reads DP, enemy count, HP, pause/2x state, victory/defeat banners, universal
modal/tutorial/dialogue obstructions, and bottom-bar operator hand slots using
exclusively tight cropped ROIs in 1280x720 coordinates.
"""

from __future__ import annotations

from pathlib import Path
import re
import threading
import time
import unicodedata

import cv2
import numpy as np

from ak_v3.contracts import (
    BattleHUDState,
    BattleSubState,
    HandCardSlot,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
)
from ak_v3.perception.ocr import PPOCREngine
from ak_v3.perception.spotlight import analyze_frame_lighting, detect_spotlights_and_modals

_SLOT_NAMES = "ABCDEFGHIJKL"
_ROLE_META: dict[str, tuple[str, str]] = {
    "Pioneer": ("先锋", "melee_preferred"),
    "Warrior": ("近卫", "melee"),
    "Tank": ("重装", "melee"),
    "Sniper": ("狙击", "ranged"),
    "Caster": ("术师", "ranged"),
    "Medic": ("医疗", "ranged"),
    "Support": ("辅助", "ranged_preferred"),
    "Special": ("特种", "flexible"),
    "Drone": ("召唤物", "flexible"),
}

# Standard 1280x720 Arknights battle HUD ROIs (x1, y1, x2, y2).
_DP_ROI = (1205, 482, 1276, 548)
_TOP_ENEMY_ROI = (420, 4, 624, 56)
_TOP_ENEMY_TIGHT_ROI = (535, 6, 624, 52)
_TOP_HP_ROI = (715, 4, 795, 54)
_TOP_FULL_ROI = (420, 4, 860, 56)
_SPEED_ROI = (1055, 18, 1140, 88)
_SPEED_TEXT_ROI = (1062, 22, 1134, 59)
_PAUSE_BTN_ROI = (1165, 16, 1235, 86)
_CENTER_PAUSE_ROI = (540, 250, 740, 470)
_TOP_RIGHT_SKIP_ROI = (1135, 14, 1268, 86)
_BANNER_UPPER_LEFT_ROI = (40, 155, 480, 275)
_BANNER_LEFT_ROI = (40, 270, 740, 490)
_BANNER_LEFT_DEFEAT_ROI = (105, 292, 448, 398)
_BANNER_CENTER_ROI = (340, 280, 940, 430)
_SETTLEMENT_STARS_ROI = (55, 288, 295, 358)
_DEFEAT_REFUND_ROI = (40, 465, 1240, 600)
_DEFEAT_REFUND_LOWER_ROI = (40, 600, 560, 695)
_PAUSE_UPPER_ROI = (470, 125, 810, 215)
_DIALOGUE_BAR_ROI = (120, 540, 1160, 710)
_DIALOGUE_TEXT_ROI = (200, 565, 1080, 675)

_VICTORY_RE = re.compile(
    r"行动完成|行动结束|行动成功|作战成功|任务完成|等级提升|理智自然恢复上限|代理指挥阵容|MISSION\s*(?:ACCOMPLISHED|COMPLETE|SUCCESS)|\bVICTORY\b",
    re.IGNORECASE,
)
_DEFEAT_RE = re.compile(
    r"行动失败|任务失败|作战失败|理智返还|未能完成|MISSION\s*FAILED|\bDEFEAT\b",
    re.IGNORECASE,
)
_PAUSE_RE = re.compile(r"已暂停|暂停中|^暂停$|PAUSE[D]?", re.IGNORECASE)
_SKIP_RE = re.compile(r"跳过|SKIP", re.IGNORECASE)
_MODAL_TEXT_RE = re.compile(
    r"是否跳过|跳过剧情|确认|取消|PRTS|AVATAR|DIALOG|让我们|如你所见|点击这里|使用这个系统|教程|引导|说明",
    re.IGNORECASE,
)
_ENEMY_RATIO_RE = re.compile(r"(\d{1,3})\s*[/／]\s*(\d{1,3})")


def _settlement_stars_lit_mask(frame_720: np.ndarray) -> np.ndarray:
    stars_bgr = _crop(frame_720, _SETTLEMENT_STARS_ROI)
    stars_gray = cv2.cvtColor(stars_bgr, cv2.COLOR_BGR2GRAY)
    stars_hsv = cv2.cvtColor(stars_bgr, cv2.COLOR_BGR2HSV)
    cyan_mask = (
        (stars_hsv[:, :, 0] >= 80)
        & (stars_hsv[:, :, 0] <= 125)
        & (stars_hsv[:, :, 1] >= 80)
        & (stars_hsv[:, :, 2] >= 150)
    )
    return (stars_gray >= 200) | cyan_mask


def _normalize_720(frame_bgr: np.ndarray) -> np.ndarray:
    if frame_bgr.ndim == 2:
        bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
    elif frame_bgr.ndim == 3 and frame_bgr.shape[2] == 1:
        bgr = cv2.cvtColor(frame_bgr[:, :, 0], cv2.COLOR_GRAY2BGR)
    else:
        bgr = np.ascontiguousarray(frame_bgr[:, :, :3])
    if bgr.shape[:2] != (SCREEN_HEIGHT, SCREEN_WIDTH):
        bgr = cv2.resize(bgr, (SCREEN_WIDTH, SCREEN_HEIGHT), interpolation=cv2.INTER_AREA)
    return bgr


def _crop(frame: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = roi
    return frame[y1:y2, x1:x2]


def _patch_dhash(patch_bgr: np.ndarray) -> str:
    if patch_bgr.size == 0:
        return ""
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = np.packbits((np.diff(small, axis=1) > 4).astype(np.uint8))
    return bits.tobytes().hex()


def _parse_int(text: str, lo: int = 0, hi: int = 999) -> int | None:
    if not text:
        return None
    norm = unicodedata.normalize("NFKC", text)
    m = re.search(r"(?<![-\d])\d+(?!\d)", norm)
    if not m:
        return None
    val = int(m.group(0))
    return val if lo <= val <= hi else None


def _has_visual_content(roi_bgr: np.ndarray, min_std: float = 12.0, min_bright_ratio: float = 0.015) -> bool:
    if roi_bgr.size == 0:
        return False
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.std()) >= min_std and float(np.mean(gray >= 150)) >= min_bright_ratio


def _trim_text_band(roi_bgr: np.ndarray) -> np.ndarray:
    """Tightly trim blank margins on large banner ROIs so rec.onnx preserves glyph resolution."""
    h, w = roi_bgr.shape[:2]
    if h <= 76 or w < 16:
        return roi_bgr
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    row_contrast = gray.max(axis=1).astype(np.int16) - gray.min(axis=1).astype(np.int16)
    active_y = np.flatnonzero(row_contrast >= 45)
    if active_y.size < 6:
        return roi_bgr
    y1 = max(0, int(active_y[0]) - 8)
    y2 = min(h, int(active_y[-1]) + 9)
    if y2 - y1 < 16:
        return roi_bgr

    band = gray[y1:y2, :]
    col_contrast = band.max(axis=0).astype(np.int16) - band.min(axis=0).astype(np.int16)
    active_x = np.flatnonzero(col_contrast >= 45)
    if active_x.size >= 6:
        x1 = max(0, int(active_x[0]) - 12)
        x2 = min(w, int(active_x[-1]) + 13)
        if x2 - x1 >= 16:
            return roi_bgr[y1:y2, x1:x2]
    return roi_bgr[y1:y2, :]


def _looks_like_dialogue_bar(frame_720: np.ndarray) -> bool:
    """Detect semi-transparent dark narrative/tutorial dialogue panel at screen bottom."""
    bar = _crop(frame_720, _DIALOGUE_BAR_ROI)
    if bar.size == 0:
        return False
    gray = cv2.cvtColor(bar, cv2.COLOR_BGR2GRAY)
    dark_frac = float(np.mean(gray < 75))
    bright_text_frac = float(np.mean(gray > 175))
    color_span = float((bar.max(axis=2) - bar.min(axis=2)).mean())
    # Dialogue bars are broadly dark and neutral-colored with crisp light text, unlike colorful hand cards.
    return dark_frac >= 0.62 and 0.004 <= bright_text_frac <= 0.35 and color_span < 28.0


def _inspect_pause_button(btn_bgr: np.ndarray) -> str:
    """Classify the top-right pause icon as 'paused', 'unpaused', or 'unknown'."""
    if btn_bgr.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(btn_bgr, cv2.COLOR_BGR2HSV)
    orange_active = float(
        np.mean((hsv[:, :, 0] >= 8) & (hsv[:, :, 0] <= 30) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 165))
    )
    if orange_active >= 0.12:
        return "paused"

    gray = cv2.cvtColor(btn_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    bg_med = float(np.median(gray))
    if bg_med >= 150.0:
        return "unknown"
    # Support both bright normal || icons and dimmed bullet-time || icons (gray ~95..115 on bg ~15..25).
    peak = float(gray.max())
    if peak < max(65.0, bg_med + 35.0):
        return "unknown"
    thresh = max(bg_med + 42.0, peak * 0.68)
    fg = (gray >= thresh).astype(np.uint8) * 255
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    glyphs: list[tuple[np.ndarray, int, int, int, int, float]] = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        area = float(cv2.contourArea(c))
        if area < 35.0 or bw < 4 or bh < 10:
            continue
        if bw >= w - 4 or bh >= h - 4:
            continue
        glyphs.append((c, x, y, bw, bh, area))

    if len(glyphs) >= 2:
        top2 = sorted(glyphs, key=lambda g: g[5], reverse=True)[:2]
        top2.sort(key=lambda g: g[1])
        (_, x1, y1, w1, h1, a1), (_, x2, y2, w2, h2, a2) = top2
        gap = x2 - (x1 + w1)
        h_sim = abs(h1 - h2) <= max(6, int(0.25 * max(h1, h2)))
        y_aligned = abs((y1 + h1 / 2.0) - (y2 + h2 / 2.0)) <= 8.0
        both_tall = (h1 >= 14 and h2 >= 14) and (h1 / max(1, w1) >= 1.6) and (h2 / max(1, w2) >= 1.6)
        both_solid = (a1 / float(w1 * h1) >= 0.48) and (a2 / float(w2 * h2) >= 0.48)
        if h_sim and y_aligned and both_tall and both_solid and 2 <= gap <= 26:
            return "unpaused"

    if glyphs:
        glyphs.sort(key=lambda g: g[5], reverse=True)
        dominant = len(glyphs) == 1 or glyphs[0][5] >= 4.0 * glyphs[1][5]
        if dominant:
            c, x, y, bw, bh, area = glyphs[0]
            if 10 <= bw <= 46 and 12 <= bh <= 50 and area >= 90.0:
                aspect = bh / float(bw)
                fill = area / float(bw * bh)
                hull_area = float(cv2.contourArea(cv2.convexHull(c)))
                solidity = area / hull_area if hull_area > 0 else 0.0
                patch = fg[y : y + bh, x : x + bw] > 0
                mid_x, mid_y = bw // 2, bh // 2
                left_mass = int(np.count_nonzero(patch[:, :mid_x]))
                right_mass = int(np.count_nonzero(patch[:, mid_x:]))
                top_mass = int(np.count_nonzero(patch[:mid_y, :]))
                bottom_mass = int(np.count_nonzero(patch[mid_y:, :]))
                total_mass = max(1, left_mass + right_mass)
                third = max(1, bw // 3)
                left_span = int(np.count_nonzero(np.any(patch[:, :third], axis=1)))
                right_span = int(np.count_nonzero(np.any(patch[:, -third:], axis=1)))
                if (
                    0.55 <= aspect <= 1.85
                    and 0.34 <= fill <= 0.68
                    and solidity >= 0.78
                    and right_mass > 0
                    and left_mass >= 1.35 * right_mass
                    and left_span >= max(right_span + 4, int(round(1.45 * max(1, right_span))))
                    and abs(top_mass - bottom_mass) / float(total_mass) <= 0.25
                ):
                    return "paused"
    return "unknown"


def _detect_pause_visual(frame_720: np.ndarray, *, median_gray: float | None = None) -> bool:
    """Detect paused state via orange tint, play triangle, or dimmed screen + center pause glyph."""
    btn = _crop(frame_720, _PAUSE_BTN_ROI)
    btn_state = _inspect_pause_button(btn)
    if btn_state == "paused":
        return True
    if btn_state == "unpaused":
        return False

    if median_gray is None:
        median_gray = float(np.median(cv2.cvtColor(frame_720, cv2.COLOR_BGR2GRAY)))
    if median_gray >= 82.0 or median_gray < 12.0:
        return False

    center = _crop(frame_720, _CENTER_PAUSE_ROI)
    if center.size == 0:
        return False
    c_gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
    c_med = float(np.median(c_gray))
    if c_med >= 120.0:
        return False
    c_thresh = max(145.0, c_med + 55.0)
    c_fg = (c_gray >= c_thresh).astype(np.uint8) * 255
    contours, _ = cv2.findContours(c_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bars: list[tuple[int, int, int, int, float]] = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        area = float(cv2.contourArea(c))
        if 8 <= bw <= 52 and 36 <= bh <= 170 and (bh / float(bw)) >= 1.8 and (area / float(bw * bh)) >= 0.70:
            bars.append((x, y, bw, bh, area))
    if len(bars) >= 2:
        bars.sort(key=lambda b: b[4], reverse=True)
        b1, b2 = sorted(bars[:2], key=lambda b: b[0])
        x1, y1, w1, h1, _ = b1
        x2, y2, w2, h2, _ = b2
        gap = x2 - (x1 + w1)
        h_sim = abs(h1 - h2) <= max(8, int(0.20 * max(h1, h2)))
        y_aligned = abs((y1 + h1 / 2.0) - (y2 + h2 / 2.0)) <= 14.0
        mid_x = (x1 + x2 + w2) / 2.0
        cw = c_gray.shape[1]
        centered = (cw * 0.25) <= mid_x <= (cw * 0.75)
        if h_sim and y_aligned and centered and max(6, int(0.3 * max(w1, w2))) <= gap <= int(3.2 * max(w1, w2)):
            return True
    return False


def _detect_card_cooldown(body_bgr: np.ndarray) -> bool:
    """Detect dark translucent crimson redeploy cooldown overlay across an operator card."""
    if body_bgr is None or body_bgr.size == 0 or body_bgr.shape[0] < 40:
        return False
    b = body_bgr[:, :, 0].astype(np.float32)
    g = body_bgr[:, :, 1].astype(np.float32)
    r = body_bgr[:, :, 2].astype(np.float32)
    max_gb = np.maximum(g, b)
    mean_r = float(r.mean())
    mean_gb = float(max_gb.mean())
    if mean_r < 50.0 or mean_gb > 75.0 or (mean_r - mean_gb) < 25.0:
        return False
    hsv = cv2.cvtColor(body_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red_hsv_frac = float(np.mean(((h <= 12) | (h >= 168)) & (s >= 75) & (v >= 40)))
    r_dom_mask = r > (max_gb + 18.0)
    all_red_dom = float(np.mean(r_dom_mask))
    band_h = max(12, body_bgr.shape[0] // 3)
    top_red_dom = float(np.mean(r_dom_mask[:band_h]))
    bot_red_dom = float(np.mean(r_dom_mask[-band_h:]))
    return (
        red_hsv_frac >= 0.65
        and all_red_dom >= 0.75
        and top_red_dom >= 0.60
        and bot_red_dom >= 0.70
    )


class BattleHUDParser:
    """Ultra-fast ROI-only Arknights battle HUD & hand-slot parser (<80ms target)."""

    def __init__(
        self,
        ocr: PPOCREngine | None = None,
        *,
        maa_resource_dir: Path | str | None = None,
    ) -> None:
        self.ocr = ocr if ocr is not None else PPOCREngine()
        self._maa_resource_dir = Path(maa_resource_dir).resolve() if maa_resource_dir is not None else None
        self._tpl_lock = threading.Lock()
        self._role_templates: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._role_templates_loaded = False
        self._skill_ready_tpl: np.ndarray | None = None
        self._skill_ready_tpl_loaded = False

    def _ensure_skill_template(self) -> None:
        if self._skill_ready_tpl_loaded:
            return
        with self._tpl_lock:
            if self._skill_ready_tpl_loaded:
                return
            tpl: np.ndarray | None = None
            if self._maa_resource_dir is not None:
                tpl_path = self._maa_resource_dir / "template" / "Battle" / "BattleFlag" / "BattleSkillReady.png"
                if tpl_path.is_file():
                    bgr = cv2.imread(str(tpl_path), cv2.IMREAD_COLOR)
                    if bgr is not None and bgr.size > 0:
                        tpl = bgr
            self._skill_ready_tpl = tpl
            self._skill_ready_tpl_loaded = True

    def _is_skill_patch_ready(self, patch_bgr: np.ndarray) -> bool:
        if patch_bgr.size == 0:
            return False
        self._ensure_skill_template()
        if (
            self._skill_ready_tpl is not None
            and patch_bgr.shape[0] >= self._skill_ready_tpl.shape[0]
            and patch_bgr.shape[1] >= self._skill_ready_tpl.shape[1]
        ):
            res = cv2.matchTemplate(patch_bgr, self._skill_ready_tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)
            if max_val >= 0.65:
                return True
        hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        orange = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 32) & (hsv[:, :, 1] >= 165) & (hsv[:, :, 2] >= 195)
        ratio = float(np.mean(orange))
        if not (0.025 <= ratio <= 0.35):
            return False
        bright = hsv[:, :, 2] >= 230
        return float(np.mean(orange & bright)) >= 0.015

    def detect_ready_skills(
        self, frame_bgr: np.ndarray, deployed_view0: dict[str, tuple[int, int]]
    ) -> list[str]:
        """Detect deployed tiles with ready active skills above their view0 position."""
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0 or not deployed_view0:
            return []
        frame_720 = _normalize_720(frame_bgr)
        ready: list[str] = []
        for tile_key, (vx, vy) in sorted(deployed_view0.items()):
            x1 = max(0, int(vx) - 48)
            y1 = max(0, int(vy) - 155)
            x2 = min(SCREEN_WIDTH, int(vx) + 48)
            y2 = min(SCREEN_HEIGHT, int(vy) - 50)
            if x2 - x1 < 32 or y2 - y1 < 32:
                continue
            if self._is_skill_patch_ready(frame_720[y1:y2, x1:x2]):
                ready.append(tile_key)
        return ready

    def find_ready_skill_points(self, frame_bgr: np.ndarray) -> list[tuple[int, int]]:
        """Scan central battlefield for BattleSkillReady icons and return operator click points."""
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            return []
        self._ensure_skill_template()
        if self._skill_ready_tpl is None:
            return []
        frame_720 = _normalize_720(frame_bgr)
        rx1, ry1, rx2, ry2 = 120, 60, 1180, 560
        crop = frame_720[ry1:ry2, rx1:rx2]
        th, tw = self._skill_ready_tpl.shape[:2]
        if crop.shape[0] < th or crop.shape[1] < tw:
            return []
        res = cv2.matchTemplate(crop, self._skill_ready_tpl, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(res >= 0.72)
        candidates = sorted(
            ((float(res[y, x]), rx1 + int(x) + tw // 2, ry1 + int(y) + th // 2 + 105) for y, x in zip(ys, xs)),
            reverse=True,
        )
        points: list[tuple[int, int]] = []
        for _, px, py in candidates:
            cy = min(SCREEN_HEIGHT - 1, py)
            if all((px - qx) ** 2 + (cy - qy) ** 2 >= 55 * 55 for qx, qy in points):
                points.append((px, cy))
        return points

    def _ensure_role_templates(self) -> None:
        if self._role_templates_loaded:
            return
        with self._tpl_lock:
            if self._role_templates_loaded:
                return
            loaded: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            if self._maa_resource_dir is not None:
                role_dir = self._maa_resource_dir / "template" / "Battle" / "OperRole"
                if role_dir.is_dir():
                    for role_key in _ROLE_META:
                        tpl_path = role_dir / f"BattleOperRole{role_key}.png"
                        if not tpl_path.is_file():
                            continue
                        bgr = cv2.imread(str(tpl_path), cv2.IMREAD_COLOR)
                        if bgr is not None and bgr.size > 0:
                            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                            loaded[role_key] = (bgr, gray)
            self._role_templates = loaded
            self._role_templates_loaded = True

    def _detect_card_role(self, frame_720: np.ndarray, x1: int, y1: int) -> tuple[str, str]:
        self._ensure_role_templates()
        if not self._role_templates:
            return "", ""
        ry1, ry2 = max(0, y1 - 2), min(SCREEN_HEIGHT, y1 + 48)
        rx1, rx2 = max(0, x1 - 4), min(SCREEN_WIDTH, x1 + 56)
        crop_bgr = frame_720[ry1:ry2, rx1:rx2]
        if crop_bgr.size == 0:
            return "", ""
        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        ch, cw = crop_bgr.shape[:2]

        scores: list[tuple[float, str]] = []
        for role_key, (tpl_bgr, tpl_gray) in self._role_templates.items():
            th, tw = tpl_bgr.shape[:2]
            if ch < th or cw < tw:
                continue
            res_c = cv2.matchTemplate(crop_bgr, tpl_bgr, cv2.TM_CCOEFF_NORMED)
            res_g = cv2.matchTemplate(crop_gray, tpl_gray, cv2.TM_CCOEFF_NORMED)
            _, val_c, _, _ = cv2.minMaxLoc(res_c)
            _, val_g, _, _ = cv2.minMaxLoc(res_g)
            scores.append((float(max(val_c, val_g)), role_key))

        if not scores:
            return "", ""
        scores.sort(key=lambda item: item[0], reverse=True)
        best_score, best_role = scores[0]
        second_score = scores[1][0] if len(scores) > 1 else 0.0
        if best_score >= 0.65 and (best_score - second_score) >= 0.04:
            return _ROLE_META[best_role]
        return "", ""

    def _rec(
        self,
        frame_720: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        is_number: bool = False,
        trim_band: bool = False,
    ) -> tuple[str, float]:
        if not self.ocr.ready:
            return "", 0.0
        patch = _crop(frame_720, roi)
        if trim_band:
            patch = _trim_text_band(patch)
        return self.ocr.recognize_crop(patch, is_number=is_number)

    def _detect_speed_2x(self, frame_720: np.ndarray) -> bool | None:
        speed_roi = _crop(frame_720, _SPEED_ROI)
        if speed_roi.size == 0:
            return None
        hsv = cv2.cvtColor(speed_roi, cv2.COLOR_BGR2HSV)
        orange_ratio = float(
            np.mean((hsv[:, :, 0] >= 8) & (hsv[:, :, 0] <= 32) & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 150))
        )
        if orange_ratio >= 0.08:
            return True
        for roi in (_SPEED_TEXT_ROI, _SPEED_ROI):
            patch = _crop(frame_720, roi)
            if _has_visual_content(patch, min_std=14.0, min_bright_ratio=0.02):
                txt, conf = self._rec(frame_720, roi)
                norm = unicodedata.normalize("NFKC", txt).upper().replace("×", "X").replace(" ", "")
                if conf >= 0.45:
                    if "2X" in norm or norm == "2":
                        return True
                    if "1X" in norm or norm == "1":
                        return False
        return None

    def _has_defeat_refund_text(self, frame_720: np.ndarray) -> bool:
        for roi in (_DEFEAT_REFUND_ROI, _DEFEAT_REFUND_LOWER_ROI):
            if _has_visual_content(_crop(frame_720, roi), min_std=10.0, min_bright_ratio=0.008):
                refund_txt, refund_conf = self._rec(frame_720, roi, trim_band=True)
                if refund_conf >= 0.45 and _DEFEAT_RE.search(refund_txt):
                    return True
        return False

    @staticmethod
    def _is_ambiguous_end_banner(text: str) -> bool:
        return (
            "行动结束" in text
            and "行动完成" not in text
            and not re.search(
                r"行动成功|作战成功|任务完成|MISSION\s*(?:ACCOMPLISHED|COMPLETE|SUCCESS)|\bVICTORY\b",
                text,
                re.IGNORECASE,
            )
        )

    def parse_hud(self, frame_bgr: np.ndarray) -> BattleHUDState:
        """Parse battle HUD and universal modal/outcome state using ONLY small cropped ROIs."""
        t0 = time.perf_counter()
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            return BattleHUDState(sub_state=BattleSubState.NON_BATTLE, latency_ms=0)
        frame_720 = _normalize_720(frame_bgr)

        # 1. Fast spotlight & dimmed-modal check (single lighting pass, ~3ms).
        lighting, gray_full = analyze_frame_lighting(frame_720)
        is_dark_modal, has_spotlight, spotlight_boxes = detect_spotlights_and_modals(
            frame_720, lighting=(lighting, gray_full)
        )

        # 2. Check top-right skip button (story/tutorial overlay cue) if content present.
        skip_txt = ""
        if _has_visual_content(_crop(frame_720, _TOP_RIGHT_SKIP_ROI), min_std=10.0, min_bright_ratio=0.01):
            skip_txt, skip_conf = self._rec(frame_720, _TOP_RIGHT_SKIP_ROI)
            if skip_conf < 0.45:
                skip_txt = ""
        has_skip_overlay = bool(skip_txt and _SKIP_RE.search(skip_txt))

        # 3. Check center-left / center banner for Victory / Defeat / Pause / Modal dialog text.
        banner_texts: list[str] = []
        if _has_visual_content(_crop(frame_720, _BANNER_LEFT_ROI), min_std=12.0, min_bright_ratio=0.01):
            txt, conf = self._rec(frame_720, _BANNER_LEFT_ROI, trim_band=True)
            if txt and conf >= 0.45:
                banner_texts.append(txt)
        if _has_visual_content(_crop(frame_720, _BANNER_CENTER_ROI), min_std=12.0, min_bright_ratio=0.01):
            txt, conf = self._rec(frame_720, _BANNER_CENTER_ROI, trim_band=True)
            if txt and conf >= 0.45 and txt not in banner_texts:
                banner_texts.append(txt)
        banner_joined = " ".join(banner_texts)

        # Explicit settlement text can outlast parts of the battle HUD during the fade.
        if _DEFEAT_RE.search(banner_joined):
            latency = int(round((time.perf_counter() - t0) * 1000))
            return BattleHUDState(sub_state=BattleSubState.DEFEAT, latency_ms=latency)
        if not has_skip_overlay:
            if _VICTORY_RE.search(banner_joined):
                if self._is_ambiguous_end_banner(banner_joined) and self._has_defeat_refund_text(frame_720):
                    latency = int(round((time.perf_counter() - t0) * 1000))
                    return BattleHUDState(sub_state=BattleSubState.DEFEAT, latency_ms=latency)
                latency = int(round((time.perf_counter() - t0) * 1000))
                return BattleHUDState(sub_state=BattleSubState.VICTORY, latency_ms=latency)

        # 5. Parse battle numeric HUD ROIs (DP, enemy count, HP, pause, 2x).
        dp_str, dp_conf = self._rec(frame_720, _DP_ROI, is_number=True)
        dp = _parse_int(dp_str, 0, 99) if dp_conf >= 0.45 else None

        enemy_txt, _ = self._rec(frame_720, _TOP_ENEMY_ROI)
        enemies_left: int | None = None
        enemies_total: int | None = None
        enemy_match = _ENEMY_RATIO_RE.search(unicodedata.normalize("NFKC", enemy_txt))
        if enemy_match is None and _has_visual_content(_crop(frame_720, _TOP_ENEMY_TIGHT_ROI), min_std=10.0, min_bright_ratio=0.01):
            tight_enemy_txt, _ = self._rec(frame_720, _TOP_ENEMY_TIGHT_ROI)
            enemy_match = _ENEMY_RATIO_RE.search(unicodedata.normalize("NFKC", tight_enemy_txt))
        if enemy_match:
            killed, total = int(enemy_match.group(1)), int(enemy_match.group(2))
            if 0 <= killed <= total and total > 0:
                enemies_total = total
                enemies_left = total - killed

        hp_str, hp_conf = self._rec(frame_720, _TOP_HP_ROI, is_number=True)
        hp = _parse_int(hp_str, 0, 99) if hp_conf >= 0.45 else None

        # Combined top strip fallback only if split missed enemy count or HP.
        if (enemies_total is None or hp is None) and _has_visual_content(_crop(frame_720, _TOP_FULL_ROI)):
            top_txt, _ = self._rec(frame_720, _TOP_FULL_ROI)
            norm_top = unicodedata.normalize("NFKC", top_txt)
            m = _ENEMY_RATIO_RE.search(norm_top)
            if m:
                if enemies_total is None:
                    killed, total = int(m.group(1)), int(m.group(2))
                    if 0 <= killed <= total and total > 0:
                        enemies_total = total
                        enemies_left = total - killed
                if hp is None:
                    tail = norm_top[m.end() :]
                    hp = _parse_int(tail, 0, 99)

        speed_2x = self._detect_speed_2x(frame_720)
        pause_btn_state = _inspect_pause_button(_crop(frame_720, _PAUSE_BTN_ROI))

        paused = bool(_PAUSE_RE.search(banner_joined))
        if not paused and _has_visual_content(_crop(frame_720, _PAUSE_UPPER_ROI)):
            upper_txt, upper_conf = self._rec(frame_720, _PAUSE_UPPER_ROI)
            if upper_conf >= 0.45 and _PAUSE_RE.search(upper_txt):
                paused = True
        if not paused and (dp is not None or enemies_total is not None or hp is not None):
            paused = _detect_pause_visual(frame_720, median_gray=lighting.median_gray)

        # 6. Universal modal / tutorial / dialogue obstruction check.
        has_active_battle_hud = (
            (dp is not None and (enemies_total is not None or hp is not None or pause_btn_state != "unknown"))
            or (enemies_total is not None and (hp is not None or speed_2x is not None or pause_btn_state != "unknown"))
            or paused
        )

        # Real 1280x720 Arknights defeat/settlement screens place "任务失败" at (124,301,418,393)
        # or "行动结束" upper-left (y=164..270) with 0 lit stars / "理智返还" lower-left (y=636..663).
        # A stray DP/HP digit or a remnant of a paused frame is weaker
        # than an explicit result banner when the battle button is gone.
        if not has_active_battle_hud or pause_btn_state == "unknown":
            if _has_visual_content(_crop(frame_720, _BANNER_LEFT_DEFEAT_ROI), min_std=12.0, min_bright_ratio=0.01):
                def_txt, def_conf = self._rec(frame_720, _BANNER_LEFT_DEFEAT_ROI, trim_band=True)
                if def_conf >= 0.45 and _DEFEAT_RE.search(def_txt):
                    latency = int(round((time.perf_counter() - t0) * 1000))
                    return BattleHUDState(sub_state=BattleSubState.DEFEAT, latency_ms=latency)
            upper_banner = ""
            if _has_visual_content(_crop(frame_720, _BANNER_UPPER_LEFT_ROI), min_std=12.0, min_bright_ratio=0.01):
                u_txt, u_conf = self._rec(frame_720, _BANNER_UPPER_LEFT_ROI, trim_band=True)
                if u_txt and u_conf >= 0.45:
                    upper_banner = u_txt
            if _DEFEAT_RE.search(upper_banner) or self._has_defeat_refund_text(frame_720):
                latency = int(round((time.perf_counter() - t0) * 1000))
                return BattleHUDState(sub_state=BattleSubState.DEFEAT, latency_ms=latency)
            if not has_skip_overlay and _VICTORY_RE.search(upper_banner):
                if self._is_ambiguous_end_banner(upper_banner):
                    has_lit_stars = float(np.mean(_settlement_stars_lit_mask(frame_720))) >= 0.06
                    if not has_lit_stars:
                        latency = int(round((time.perf_counter() - t0) * 1000))
                        return BattleHUDState(sub_state=BattleSubState.DEFEAT, latency_ms=latency)
                latency = int(round((time.perf_counter() - t0) * 1000))
                return BattleHUDState(sub_state=BattleSubState.VICTORY, latency_ms=latency)

        effective_has_spotlight = has_spotlight
        if has_spotlight and has_active_battle_hud and spotlight_boxes:
            non_hud_spotlights = [
                b for b in spotlight_boxes
                if not (
                    b[3] < 90
                    or b[1] > 580
                    or (b[0] >= 1175 and b[1] >= 470)
                )
            ]
            effective_has_spotlight = len(non_hud_spotlights) > 0

        mid_strip = gray_full[int(0.40 * SCREEN_HEIGHT) : int(0.60 * SCREEN_HEIGHT), int(0.10 * SCREEN_WIDTH) : int(0.90 * SCREEN_WIDTH)]
        has_dark_modal_band = lighting.median_gray < 60.0 and float(np.mean(mid_strip < 45)) > 0.75
        deeply_dimmed = is_dark_modal and lighting.median_gray < 58.0 and lighting.dark_ratio > 0.72
        heavily_dimmed = deeply_dimmed or (is_dark_modal and has_dark_modal_band)

        modal_reason = ""
        if has_skip_overlay:
            modal_reason = f"右上角存在跳过剧情/教学按钮 ({skip_txt[:16]})"
        elif (
            effective_has_spotlight
            and (not paused)
            and (pause_btn_state != "unpaused")
            and (
                (not has_active_battle_hud)
                or (lighting.median_gray < 52.0 and lighting.dark_ratio > 0.78)
            )
        ):
            modal_reason = "画面存在教学高亮聚光灯遮挡"
        elif _MODAL_TEXT_RE.search(banner_joined):
            modal_reason = f"画面存在对话或确认弹窗 ({banner_joined[:24]})"
        elif _looks_like_dialogue_bar(frame_720):
            dlg_txt, dlg_conf = self._rec(frame_720, _DIALOGUE_TEXT_ROI, trim_band=True)
            if dlg_txt and dlg_conf >= 0.45 and not re.fullmatch(r"[\d\s/]+", dlg_txt):
                modal_reason = f"底部存在剧情/教学对话栏 ({dlg_txt[:24]})"
            elif heavily_dimmed and (not paused) and (pause_btn_state != "unpaused"):
                modal_reason = "底部存在暗化剧情对话栏"
        elif heavily_dimmed and (not paused) and (pause_btn_state != "unpaused"):
            modal_reason = "画面被暗化模态弹窗遮挡"

        if modal_reason:
            sub_state = BattleSubState.MODAL_OBSTRUCTED
        elif has_active_battle_hud:
            sub_state = BattleSubState.FREE_COMBAT
        else:
            sub_state = BattleSubState.NON_BATTLE

        latency = int(round((time.perf_counter() - t0) * 1000))
        return BattleHUDState(
            dp=dp,
            hp=hp,
            enemies_left=enemies_left,
            enemies_total=enemies_total,
            paused=paused,
            speed_2x=speed_2x,
            sub_state=sub_state,
            modal_reason=modal_reason,
            latency_ms=latency,
        )

    def scan_hand_slots(self, frame_bgr: np.ndarray, dp: int | None) -> list[HandCardSlot]:
        """Scan right-to-left operator cards along the bottom hand bar (1280x720 geometry).

        Calibrated from live 1280x720 Arknights captures: right-most card center x=1222,
        stride=118 px (1222, 1104, 986, 868, ...), card width=114 px, y=586..718,
        top-right cost badge ROI=(x2 - 52, 588, x2 - 2, 636).

        INVARIANT: When a card's cost cannot be read (`cost is None`) or `dp is None`,
        `affordable` is strictly `None` (NEVER blindly `True`).
        """
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            return []
        frame_720 = _normalize_720(frame_bgr)

        right_center_x = 1222
        slot_stride = 118
        half_w = 114 // 2
        y1, y2 = 586, 718
        slots: list[HandCardSlot] = []
        empty_streak = 0

        for idx in range(min(11, len(_SLOT_NAMES))):
            center_x = right_center_x - idx * slot_stride
            x1 = max(0, center_x - half_w)
            x2 = min(SCREEN_WIDTH, center_x + half_w)
            if x2 - x1 < 60:
                break
            body = frame_720[612:714, x1 + 8 : x2 - 8]
            if body.size == 0:
                break

            gray_body = cv2.cvtColor(body, cv2.COLOR_BGR2GRAY)
            std = float(body.std())
            bright_frac = float(np.mean(gray_body > 110))
            color_span = float((body.max(axis=2) - body.min(axis=2)).mean())
            populated = std >= 26.0 and (bright_frac >= 0.05 or color_span >= 14.0)

            if not populated:
                empty_streak += 1
                if empty_streak >= 2:
                    break
                continue
            empty_streak = 0

            cost_roi = frame_720[588:636, max(x1, x2 - 52) : x2 - 2]
            cost: int | None = None
            if self.ocr.ready and cost_roi.size > 0:
                cost_txt, cost_conf = self.ocr.recognize_crop(cost_roi, is_number=True)
                if cost_conf >= 0.45:
                    cost = _parse_int(cost_txt, 0, 99)

            affordable: bool | None = (dp >= cost) if (dp is not None and cost is not None) else None
            on_cooldown = _detect_card_cooldown(body)
            dimmed = bool(color_span < 18.0 and float(gray_body.mean()) < 120.0)
            deployable = bool(affordable is True and not on_cooldown and not dimmed)
            profession, placement = self._detect_card_role(frame_720, x1, y1)
            slot_idx = len(slots)
            slots.append(
                HandCardSlot(
                    slot=_SLOT_NAMES[slot_idx],
                    index=slot_idx,
                    cx=(x1 + x2) // 2,
                    cy=(y1 + y2) // 2,
                    box=(x1, y1, x2, y2),
                    cost=cost,
                    affordable=affordable,
                    dimmed=dimmed,
                    on_cooldown=on_cooldown,
                    deployable=deployable,
                    profession=profession,
                    placement=placement,
                    signature=_patch_dhash(body),
                )
            )

        return slots

    def detect_settlement_stars(self, frame_bgr: np.ndarray) -> int | None:
        """Count lit stars (1..3) on an ``行动结束`` settlement banner, or None if not applicable."""
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            return None
        frame_720 = _normalize_720(frame_bgr)
        if not _has_visual_content(_crop(frame_720, _BANNER_UPPER_LEFT_ROI), min_std=12.0, min_bright_ratio=0.01):
            return None
        u_txt, u_conf = self._rec(frame_720, _BANNER_UPPER_LEFT_ROI, trim_band=True)
        if u_conf < 0.45 or "行动结束" not in u_txt:
            return None
        if "等级提升" in u_txt or "代理指挥" in u_txt:
            return None

        lit_mask = _settlement_stars_lit_mask(frame_720)
        w = lit_mask.shape[1]
        if w < 3:
            return None
        count = 0
        for idx in range(3):
            x_start = idx * w // 3
            x_end = (idx + 1) * w // 3
            if float(np.mean(lit_mask[:, x_start:x_end])) >= 0.06:
                count += 1
        return count if 1 <= count <= 3 else None

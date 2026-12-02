"""Layer 0 Verified Physics Primitives for Arknights touch execution.

NON-NEGOTIABLE INVARIANTS:
- Dual-camera coordinates: ``view0`` for observing/selecting deployed operators;
  ``view1`` for drag-deploy landing, directional swipe origin, and skill/retreat
  ring anchors.
- Edge-safe directional deploy swipe (260px default, >= 180px guaranteed where
  physically possible inside the direction quadrant) + 0.32s ring settle wait.
- Mandatory honest visual/state verification: NEVER reports ``verified=True``
  unless real post-action visual or DP evidence confirms the action succeeded.
"""

from __future__ import annotations

from collections.abc import Callable
import math
import time

import cv2
import numpy as np

from ..contracts import (
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    DeviceControllerProtocol,
    Direction,
    GestureVerification,
    TileProjection,
)

SKILL_BUTTON_OFFSET = (148, 0)
RETREAT_BUTTON_OFFSET = (-96, -78)

_DIRECTION_VECTORS: dict[Direction, tuple[int, int]] = {
    Direction.UP: (0, -1),
    Direction.DOWN: (0, 1),
    Direction.LEFT: (-1, 0),
    Direction.RIGHT: (1, 0),
}


def _elapsed_ms(t0: float) -> int:
    return max(0, int(round((time.monotonic() - t0) * 1000.0)))


def _fail(
    reason: str,
    t0: float,
    *,
    global_delta: float = 0.0,
    roi_delta: float = 0.0,
    dp_before: int | None = None,
    dp_after: int | None = None,
) -> GestureVerification:
    return GestureVerification(
        verified=False,
        changed=False,
        global_delta=round(global_delta, 3),
        roi_delta=round(roi_delta, 3),
        dp_before=dp_before,
        dp_after=dp_after,
        reason=reason,
        latency_ms=_elapsed_ms(t0),
    )


def _clamp_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = box
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    cx1, cy1 = max(0, min(width, int(x1))), max(0, min(height, int(y1)))
    cx2, cy2 = max(0, min(width, int(x2))), max(0, min(height, int(y2)))
    return (cx1, cy1, cx2, cy2) if cx2 > cx1 and cy2 > cy1 else None


def _to_gray(bgr: np.ndarray) -> np.ndarray:
    if bgr.ndim == 2:
        return bgr
    if bgr.ndim == 3 and bgr.shape[2] == 3:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if bgr.ndim == 3 and bgr.shape[2] == 4:
        return cv2.cvtColor(bgr, cv2.COLOR_BGRA2GRAY)
    return bgr[..., 0]


def _normalize_720(bgr: np.ndarray | None) -> np.ndarray | None:
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.size == 0:
        return None
    if bgr.shape[:2] == (SCREEN_HEIGHT, SCREEN_WIDTH):
        return bgr
    return cv2.resize(bgr, (SCREEN_WIDTH, SCREEN_HEIGHT), interpolation=cv2.INTER_AREA)


def _is_loading_frame(bgr: np.ndarray | None) -> bool:
    """Detect uniform dark transition/loading screens quickly."""
    if bgr is None or bgr.size == 0:
        return False
    small = _to_gray(bgr)[::8, ::8]
    return float(np.mean(small)) < 18.0 and float(np.std(small)) < 12.0


def frame_delta(
    before_bgr: np.ndarray | None,
    after_bgr: np.ndarray | None,
    roi: tuple[int, int, int, int] | None = None,
) -> float:
    """Compute fast mean absolute grayscale diff (full frame or cropped ROI)."""
    if before_bgr is None or after_bgr is None or before_bgr.size == 0 or after_bgr.size == 0:
        return 0.0
    if before_bgr.shape[:2] != after_bgr.shape[:2]:
        return 0.0

    h, w = before_bgr.shape[:2]
    if roi is not None:
        clamped = _clamp_box(roi, w, h)
        if clamped is None:
            return 0.0
        x1, y1, x2, y2 = clamped
        b_crop, a_crop = before_bgr[y1:y2, x1:x2], after_bgr[y1:y2, x1:x2]
    else:
        b_crop, a_crop = before_bgr, after_bgr

    return float(np.mean(cv2.absdiff(_to_gray(b_crop), _to_gray(a_crop))))


def compute_patch_hash(
    bgr: np.ndarray | None,
    box: tuple[int, int, int, int] | None = None,
) -> str:
    """Compute a lightweight 64-bit dHash hex string on a cropped patch."""
    if bgr is None or bgr.size == 0:
        return ""
    h, w = bgr.shape[:2]
    if box is not None:
        clamped = _clamp_box(box, w, h)
        if clamped is None:
            return ""
        x1, y1, x2, y2 = clamped
        patch = bgr[y1:y2, x1:x2]
    else:
        patch = bgr

    gray = _to_gray(patch)
    if gray.size == 0:
        return ""
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.ravel():
        bits = (bits << 1) | int(bool(val))
    return f"{bits:016x}"


def _coerce_direction(direction: Direction | str) -> Direction:
    if isinstance(direction, Direction):
        return direction
    try:
        return Direction(str(direction).strip().lower())
    except ValueError as exc:
        raise ValueError(f"Unsupported direction {direction!r}; expected up/down/left/right") from exc


def clamp_direction_endpoint(
    origin_xy: tuple[int, int],
    direction: Direction | str,
    distance_px: int = 260,
    margin: int = 24,
    w: int = SCREEN_WIDTH,
    h: int = SCREEN_HEIGHT,
) -> tuple[int, int]:
    """Compute an edge-safe swipe endpoint in the requested direction quadrant.

    Targets ``distance_px`` (default 260px, MAA range 240-300px). Near screen
    edges, relaxes the safety margin toward ``2px`` and adds a bounded
    perpendicular component (strictly <= 40° off-axis, inside Arknights' ±45°
    direction quadrant) to guarantee >= 180px travel whenever physically possible.
    """
    vx, vy = _DIRECTION_VECTORS[_coerce_direction(direction)]
    ox = max(0, min(w - 1, int(origin_xy[0])))
    oy = max(0, min(h - 1, int(origin_xy[1])))
    dist = max(1, int(distance_px))
    safe_margin = max(0, int(margin))
    min_edge = min(2, safe_margin)
    min_travel = min(180, dist)

    # Step 1: Straight-axis endpoint within safety margin without ever reversing direction.
    ex = max(min(ox, safe_margin), ox - dist) if vx < 0 else (min(max(ox, w - 1 - safe_margin), ox + dist) if vx > 0 else ox)
    ey = max(min(oy, safe_margin), oy - dist) if vy < 0 else (min(max(oy, h - 1 - safe_margin), oy + dist) if vy > 0 else oy)

    # Step 2: If near edge and travel < 180px, relax primary-axis margin toward min_edge.
    if math.hypot(ex - ox, ey - oy) < min_travel:
        if vx < 0:
            ex = max(min(ox, min_edge), ox - min_travel)
        elif vx > 0:
            ex = min(max(ox, w - 1 - min_edge), ox + min_travel)
        elif vy < 0:
            ey = max(min(oy, min_edge), oy - min_travel)
        elif vy > 0:
            ey = min(max(oy, h - 1 - min_edge), oy + min_travel)

    # Step 3: If straight-axis room is still < 180px, bend slightly toward screen
    # center while keeping strict quadrant dominance (|perp| <= 0.85 * |axis|).
    axis_dist = abs(ex - ox) if vx != 0 else abs(ey - oy)
    if 0 < axis_dist < min_travel:
        needed_perp = int(math.ceil(math.sqrt(max(0, min_travel * min_travel - axis_dist * axis_dist))))
        perp = min(needed_perp, int(math.floor(0.85 * axis_dist)))
        if vx != 0:
            sign = 1 if (h - 1 - min_edge) - oy >= oy - min_edge else -1
            ey = max(min_edge, min(h - 1 - min_edge, oy + sign * perp))
        else:
            sign = 1 if (w - 1 - min_edge) - ox >= ox - min_edge else -1
            ex = max(min_edge, min(w - 1 - min_edge, ox + sign * perp))

    return max(0, min(w - 1, int(ex))), max(0, min(h - 1, int(ey)))


def verified_tap(
    ctrl: DeviceControllerProtocol,
    x: int,
    y: int,
    settle_s: float = 0.35,
    roi_radius: int = 72,
    *,
    max_settle_s: float = 0.75,
    poll_interval_s: float = 0.12,
    global_threshold: float = 2.0,
    roi_threshold: float = 4.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[GestureVerification, np.ndarray | None]:
    """Tap ``(x, y)`` with smart early-exit settle (<= 0.75s) and visual diff verification."""
    t0 = time.monotonic()
    ix, iy = int(x), int(y)
    before = ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
    if not ctrl.tap(ix, iy):
        return _fail("tap_command_failed", t0), before

    before_720 = _normalize_720(before)
    roi = (ix - roi_radius, iy - roi_radius, ix + roi_radius, iy + roi_radius)
    budget = max(0.0, float(max_settle_s))
    waited = min(max(0.0, float(settle_s)), budget)
    if waited > 0.0:
        sleep_fn(waited)

    def _measure(frame: np.ndarray | None) -> tuple[float, float, bool]:
        frame_720 = _normalize_720(frame)
        gd = frame_delta(before_720, frame_720)
        rd = frame_delta(before_720, frame_720, roi=roi)
        ch = before_720 is not None and frame_720 is not None and (gd >= global_threshold or rd >= roi_threshold)
        return gd, rd, ch

    after = ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
    g_delta, r_delta, changed = _measure(after)

    step_s = max(0.02, float(poll_interval_s))
    while waited < budget and (after is None or _is_loading_frame(after) or not changed):
        inc = min(step_s, budget - waited)
        if inc <= 0.0:
            break
        sleep_fn(inc)
        waited += inc
        after = ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
        g_delta, r_delta, changed = _measure(after)
        if after is not None and not _is_loading_frame(after) and changed:
            break

    if after is None:
        return _fail("post_capture_failed", t0), None

    reason = "pre_capture_unavailable" if before is None else ("ok" if changed else "no_visual_change_after_tap")
    return (
        GestureVerification(
            verified=bool(changed),
            changed=bool(changed),
            global_delta=round(g_delta, 3),
            roi_delta=round(r_delta, 3),
            reason=reason,
            latency_ms=_elapsed_ms(t0),
        ),
        after,
    )


def verified_drag(
    ctrl: DeviceControllerProtocol,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    duration_ms: int = 420,
    settle_s: float = 0.35,
    *,
    roi_radius: int = 72,
    global_threshold: float = 2.0,
    roi_threshold: float = 4.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[GestureVerification, np.ndarray | None]:
    """Drag from ``(x1, y1)`` to ``(x2, y2)`` and verify post-gesture visual change."""
    t0 = time.monotonic()
    ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
    before = ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
    if not ctrl.swipe(ix1, iy1, ix2, iy2, duration_ms=int(duration_ms)):
        return _fail("drag_command_failed", t0), before

    if settle_s > 0.0:
        sleep_fn(float(settle_s))

    after = ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
    if after is None:
        return _fail("post_capture_failed", t0), None

    before_720 = _normalize_720(before)
    after_720 = _normalize_720(after)
    g_delta = frame_delta(before_720, after_720)
    start_roi = (ix1 - roi_radius, iy1 - roi_radius, ix1 + roi_radius, iy1 + roi_radius)
    end_roi = (ix2 - roi_radius, iy2 - roi_radius, ix2 + roi_radius, iy2 + roi_radius)
    r_delta = max(frame_delta(before_720, after_720, roi=start_roi), frame_delta(before_720, after_720, roi=end_roi))
    changed = before_720 is not None and (g_delta >= global_threshold or r_delta >= roi_threshold)
    reason = "pre_capture_unavailable" if before is None else ("ok" if changed else "no_visual_change_after_drag")
    return (
        GestureVerification(
            verified=bool(changed),
            changed=bool(changed),
            global_delta=round(g_delta, 3),
            roi_delta=round(r_delta, 3),
            reason=reason,
            latency_ms=_elapsed_ms(t0),
        ),
        after,
    )


def deploy_operator(
    ctrl: DeviceControllerProtocol,
    card_xy: tuple[int, int],
    tile_proj: TileProjection,
    direction: Direction | str,
    card_box: tuple[int, int, int, int] | None = None,
    dp_reader: Callable[[np.ndarray], int | None] | None = None,
    drag_ms: int = 850,
    settle_ring_s: float = 0.35,
    swipe_px: int = 260,
    swipe_ms: int = 280,
    post_settle_s: float = 0.40,
    *,
    tile_roi_radius: int = 48,
    hand_threshold: float = 12.0,
    tile_threshold: float = 14.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[GestureVerification, np.ndarray | None]:
    """Deploy an operator card onto ``tile_proj.view1`` with mandatory landing verification.

    1. Captures pre-deploy frame + optional DP + hand & ``view0`` tile patches.
    2. Drags ``card_xy`` -> ``tile_proj.view1`` (``drag_ms=850``) + settles ``0.35s``.
    3. Swipes ``tile_proj.view1`` -> ``clamp_direction_endpoint(view1, direction, 260px)`` (``swipe_ms=280``).
    4. Settles ``0.40s`` and confirms ``(dp_after < dp_before)`` OR
       ``hand_delta >= 12.0`` OR ``tile_delta >= 14.0``.
    """
    t0 = time.monotonic()
    dir_enum = _coerce_direction(direction)
    cx, cy = int(card_xy[0]), int(card_xy[1])
    v1x, v1y = int(tile_proj.view1[0]), int(tile_proj.view1[1])
    v0x, v0y = int(tile_proj.view0[0]), int(tile_proj.view0[1])

    before = ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
    if before is None:
        return _fail("pre_capture_failed", t0), None

    before_720 = _normalize_720(before)
    assert before_720 is not None
    dp_before = dp_reader(before) if dp_reader is not None else None
    hand_roi = card_box if card_box is not None else (cx - 42, cy - 54, cx + 42, cy + 54)
    tile_roi = (v0x - tile_roi_radius, v0y - tile_roi_radius, v0x + tile_roi_radius, v0y + tile_roi_radius)
    hand_hash_before = compute_patch_hash(before_720, hand_roi)
    tile_hash_before = compute_patch_hash(before_720, tile_roi)

    if not ctrl.swipe(cx, cy, v1x, v1y, duration_ms=int(drag_ms)):
        return _fail("deploy_drag_failed", t0, dp_before=dp_before), before

    if settle_ring_s > 0.0:
        sleep_fn(float(settle_ring_s))

    dir_end_x, dir_end_y = clamp_direction_endpoint(
        (v1x, v1y), dir_enum, distance_px=int(swipe_px), w=SCREEN_WIDTH, h=SCREEN_HEIGHT
    )
    if not ctrl.swipe(v1x, v1y, dir_end_x, dir_end_y, duration_ms=int(swipe_ms)):
        try:
            ctrl.tap(260, 48)
        except Exception:
            pass
        return _fail("deploy_direction_swipe_failed", t0, dp_before=dp_before), before

    if post_settle_s > 0.0:
        sleep_fn(float(post_settle_s))

    after = ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
    if after is None:
        return _fail("post_capture_failed", t0, dp_before=dp_before), None

    after_720 = _normalize_720(after)
    assert after_720 is not None
    dp_after = dp_reader(after) if dp_reader is not None else None
    g_delta = frame_delta(before_720, after_720)
    h_delta = frame_delta(before_720, after_720, roi=hand_roi)
    t_delta = frame_delta(before_720, after_720, roi=tile_roi)
    hand_hash_after = compute_patch_hash(after_720, hand_roi)
    tile_hash_after = compute_patch_hash(after_720, tile_roi)

    dp_dropped = dp_before is not None and dp_after is not None and dp_after < dp_before
    before_gray = float(_to_gray(before_720).mean())
    after_gray = float(_to_gray(after_720).mean())
    still_dimmed_hover = (after_gray < before_gray - 8.0) and not dp_dropped
    hand_changed = h_delta >= float(hand_threshold)
    tile_changed = t_delta >= float(tile_threshold)
    verified = bool(dp_dropped or (not still_dimmed_hover and (hand_changed or tile_changed)))
    changed = bool(verified or g_delta >= 2.0)

    if verified:
        signals: list[str] = []
        if dp_dropped:
            signals.append(f"dp_dropped({dp_before}->{dp_after})")
        if hand_changed:
            signals.append(f"hand_delta={h_delta:.1f}({'hash' if hand_hash_before != hand_hash_after else 'luma'})")
        if tile_changed:
            signals.append(f"tile_delta={t_delta:.1f}({'hash' if tile_hash_before != tile_hash_after else 'luma'})")
        reason = "+".join(signals)
    else:
        reason = "deploy_not_confirmed_possible_bounce_or_obstruction"
        # A5-1: Cancel lingering dimmed hover / view1 yaw state before returning so later tools aren't blocked.
        if still_dimmed_hover or (g_delta >= 5.0 and not dp_dropped):
            if ctrl.tap(260, 48):
                if sleep_fn is not None:
                    sleep_fn(0.28)
                clean_after = ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
                if clean_after is not None:
                    after = clean_after
                    reason = "deploy_not_confirmed_cancelled_hover"

    return (
        GestureVerification(
            verified=verified,
            changed=changed,
            global_delta=round(g_delta, 3),
            roi_delta=round(max(h_delta, t_delta), 3),
            dp_before=dp_before,
            dp_after=dp_after,
            hand_delta=round(h_delta, 3),
            tile_delta=round(t_delta, 3),
            reason=reason,
            latency_ms=_elapsed_ms(t0),
        ),
        after,
    )


def _operator_panel_action(
    ctrl: DeviceControllerProtocol,
    tile_proj: TileProjection,
    button_offset: tuple[int, int],
    success_reason: str,
    *,
    settle_panel_s: float = 0.28,
    post_settle_s: float = 0.25,
    open_threshold: float = 6.0,
    close_threshold: float = 6.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[GestureVerification, np.ndarray | None]:
    t0 = time.monotonic()
    v0x, v0y = int(tile_proj.view0[0]), int(tile_proj.view0[1])
    v1x, v1y = int(tile_proj.view1[0]), int(tile_proj.view1[1])

    before = ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
    if before is None:
        return _fail("pre_capture_failed", t0), None
    if not ctrl.tap(v0x, v0y):
        return _fail("select_operator_tap_failed", t0), before

    if settle_panel_s > 0.0:
        sleep_fn(float(settle_panel_s))

    panel_frame = ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
    if panel_frame is None:
        return _fail("panel_capture_failed", t0), None

    before_720 = _normalize_720(before)
    panel_720 = _normalize_720(panel_frame)
    panel_roi = (v1x - 160, v1y - 130, v1x + 210, v1y + 110)
    open_global = frame_delta(before_720, panel_720)
    open_roi = frame_delta(before_720, panel_720, roi=panel_roi)
    if max(open_global, open_roi) < float(open_threshold):
        return _fail("operator_panel_did_not_open", t0, global_delta=open_global, roi_delta=open_roi), panel_frame

    btn_x = max(0, min(SCREEN_WIDTH - 1, v1x + int(button_offset[0])))
    btn_y = max(0, min(SCREEN_HEIGHT - 1, v1y + int(button_offset[1])))
    if not ctrl.tap(btn_x, btn_y):
        try:
            ctrl.tap(260, 48)
        except Exception:
            pass
        return _fail("panel_button_tap_failed", t0, global_delta=open_global, roi_delta=open_roi), panel_frame

    if post_settle_s > 0.0:
        sleep_fn(float(post_settle_s))

    after = ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
    if after is None:
        return _fail("post_capture_failed", t0), None

    after_720 = _normalize_720(after)
    btn_roi = (btn_x - 64, btn_y - 64, btn_x + 64, btn_y + 64)
    tile_roi = (v0x - 48, v0y - 48, v0x + 48, v0y + 48)
    close_global = frame_delta(panel_720, after_720)
    close_delta = max(close_global, frame_delta(panel_720, after_720, roi=btn_roi))
    t_delta = frame_delta(before_720, after_720, roi=tile_roi)
    verified = bool(close_delta >= float(close_threshold))
    if not verified:
        # Dismiss lingering operator inspect panel so subsequent battle commands aren't blocked.
        try:
            ctrl.tap(260, 48)
        except Exception:
            pass

    return (
        GestureVerification(
            verified=verified,
            changed=verified,
            global_delta=round(close_global, 3),
            roi_delta=round(close_delta, 3),
            tile_delta=round(t_delta, 3),
            reason=success_reason if verified else "operator_panel_action_not_confirmed",
            latency_ms=_elapsed_ms(t0),
        ),
        after,
    )


def trigger_skill(
    ctrl: DeviceControllerProtocol,
    tile_proj: TileProjection,
    settle_panel_s: float = 0.28,
    *,
    post_settle_s: float = 0.25,
    open_threshold: float = 6.0,
    close_threshold: float = 6.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[GestureVerification, np.ndarray | None]:
    """Select operator at ``view0``, verify panel opens, tap ``view1+(+148, 0)``, verify close."""
    return _operator_panel_action(
        ctrl,
        tile_proj,
        SKILL_BUTTON_OFFSET,
        "skill_triggered",
        settle_panel_s=settle_panel_s,
        post_settle_s=post_settle_s,
        open_threshold=open_threshold,
        close_threshold=close_threshold,
        sleep_fn=sleep_fn,
    )


def retreat_operator(
    ctrl: DeviceControllerProtocol,
    tile_proj: TileProjection,
    settle_panel_s: float = 0.28,
    *,
    post_settle_s: float = 0.25,
    open_threshold: float = 6.0,
    close_threshold: float = 6.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[GestureVerification, np.ndarray | None]:
    """Select operator at ``view0``, verify panel opens, tap ``view1+(-96, -78)``, verify close."""
    return _operator_panel_action(
        ctrl,
        tile_proj,
        RETREAT_BUTTON_OFFSET,
        "operator_retreated",
        settle_panel_s=settle_panel_s,
        post_settle_s=post_settle_s,
        open_threshold=open_threshold,
        close_threshold=close_threshold,
        sleep_fn=sleep_fn,
    )

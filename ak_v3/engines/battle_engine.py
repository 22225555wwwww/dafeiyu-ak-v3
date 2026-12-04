"""Layer 2 Unified Tactical Battle Engine for Dafeiyu Arknights v3.

NO rigid wall between UI and Battle:
- Modal-first invariant: ``MODAL_OBSTRUCTED``, ``VICTORY``, and ``DEFEAT`` NEVER
  blindly tap Pause; instead they surface SoM/spotlight marks for ``ui_act``.
- Dual-camera ``Arknights-Tile-Pos`` geometry: ``view[0]`` for observation &
  selecting deployed operators; ``view[1]`` for drag-deploy & direction swipe.
- Honest physical verification: ``_deployed`` and ``_verified_actions`` mutate
  ONLY when Layer 0 returns ``GestureVerification.verified is True``.
- Ultra-fast ROI-only ``battle_wait`` (ZERO full-frame PPOCR in poll loop).
- Strict distillation gate: ``battle_export_copilot`` refuses unless
  ``verified_deploy_count >= 1`` AND ``outcome == BattleSubState.VICTORY``.
"""

from __future__ import annotations

import base64
from collections import Counter, deque
from collections.abc import Callable
from io import BytesIO
import math
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ak_v3.contracts import (
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    BattleHUDState,
    BattleObservation,
    BattleSubState,
    DeviceControllerProtocol,
    Direction,
    ErrorCode,
    HandCardSlot,
    MemoryStoreProtocol,
    PerceptionEngineProtocol,
    SafetyGuardProtocol,
    StageMapGeometry,
    TileProjection,
    ToolResult,
    UIMark,
)
from ak_v3.device.gestures import deploy_operator, retreat_operator, trigger_skill
from ak_v3.gamedata import GameDataIndex
from ak_v3.guard import DeviceLock, DeviceLockedError
from ak_v3.perception.hud import BattleHUDParser
from ak_v3.perception.spotlight import detect_spotlights_and_modals

_PAUSE_POINT: tuple[int, int] = (1200, 48)
PAUSE_BUTTON_XY: tuple[int, int] = _PAUSE_POINT
_SPEED_POINT: tuple[int, int] = (1098, 52)
SPEED_BUTTON_XY: tuple[int, int] = _SPEED_POINT
_MODAL_HINT = "检测到弹窗/教学引导或结算界面，请直接用 ui_act 点击高亮/跳过/确认按钮，切勿盲点暂停"
_FREE_COMBAT_PAUSED_HINT = (
    "自由战斗态（已暂停），请直接调用 battle_deploy(stage_code, card_slot='A'/'B'/..., "
    "tile=[col,row], direction='left'|'right'|'up'|'down') 下干员，或用 battle_wait(until_dp=...) 等费用"
)
_FREE_COMBAT_LIVE_HINT = (
    "自由战斗态（进行中），请直接调用 battle_deploy(stage_code, card_slot='A'/'B'/..., "
    "tile=[col,row], direction='left'|'right'|'up'|'down') 下干员，或用 battle_wait(until_dp=...) 等费用"
)
_DEPLOY_FAIL_HINT = (
    "部署未落地（弹回手牌）。常见原因：近战/地面干员放到了蓝色高台(ranged)格，"
    "或远程/高台干员放到了绿色地面(melee)格，或格位已占用/费用不足/存在教学锁定。"
    "注意：明日方舟完全支持在暂停态(PAUSE)直接部署干员，严禁因弹回而解除暂停放任敌人漏过！"
    "请核对干员部署类型与格子颜色（绿=地面melee、蓝=高台ranged）后直接在暂停态改选合适格位重试。"
)
_MAA_DIRECTION: dict[Direction, str] = {
    Direction.UP: "Up", Direction.DOWN: "Down", Direction.LEFT: "Left", Direction.RIGHT: "Right",
}
_TILE_COLORS: dict[str, str] = {
    "melee": "#22c55e", "ranged": "#3b82f6", "all": "#14b8a6",
    "start": "#ef4444", "end": "#06b6d4", "deployed": "#facc15",
}


def _elapsed_ms(t0: float) -> int:
    return max(0, int(round((time.perf_counter() - t0) * 1000.0)))


def _encode_b64(payload: bytes | None) -> str | None:
    return base64.b64encode(payload).decode("ascii") if payload else None


def _err(
    code: ErrorCode,
    error: str,
    t0: float,
    *,
    data: dict[str, Any] | None = None,
    hint: str = "",
    image_b64: str | None = None,
) -> ToolResult:
    return ToolResult(
        ok=False, code=code, data=data or {}, error=error, hint=hint,
        latency_ms=_elapsed_ms(t0), image_b64=image_b64,
    )


def _compact_marks(marks: list[UIMark]) -> list[dict[str, Any]]:
    return [
        {
            "id": m.id, "kind": m.kind, "text": m.text, "cx": m.cx, "cy": m.cy,
            "box": list(m.box), "red_dot": m.has_red_dot, "dimmed": m.dimmed, "exhausted": m.exhausted,
        }
        for m in marks
    ]


def _parse_pair(value: Any, name: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} 必须是包含 2 个整数的列表")
    a, b = value[0], value[1]
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, int) or not isinstance(b, int):
        raise ValueError(f"{name} 的两个坐标必须为整数")
    return a, b


def _normalize_frame_720(frame_bgr: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR) if frame_bgr.ndim == 2 else np.ascontiguousarray(frame_bgr[:, :, :3])
    return cv2.resize(bgr, (SCREEN_WIDTH, SCREEN_HEIGHT), interpolation=cv2.INTER_AREA) if bgr.shape[:2] != (SCREEN_HEIGHT, SCREEN_WIDTH) else bgr


def _deployable_signature_counter(
    slots: list[HandCardSlot],
) -> Counter[tuple[int | None, str, str]]:
    """Build a multiset signature of currently deployable cards for delta checks."""
    return Counter((s.cost, s.profession, s.placement) for s in slots if s.deployable)


def _render_tactical_jpeg(
    frame_bgr: np.ndarray,
    geom: StageMapGeometry,
    hud: BattleHUDState,
    hand: list[HandCardSlot],
    deployed: dict[str, str],
    spotlight_boxes: list[tuple[int, int, int, int]] | None = None,
    *,
    map_devices: list[dict[str, Any]] | None = None,
    render_size: tuple[int, int] = (960, 540),
    jpeg_quality: int = 78,
) -> bytes:
    """Render tactical overlay with view[0] grid, hand costs, coordinate ruler, and spotlights."""
    rgb = Image.fromarray(np.ascontiguousarray(_normalize_frame_720(frame_bgr)[:, :, ::-1]))
    draw = ImageDraw.Draw(rgb, "RGBA")
    try:
        tile_font = ImageFont.load_default(size=14)
        card_font = ImageFont.load_default(size=16)
        ruler_font = ImageFont.load_default(size=12)
    except TypeError:  # pragma: no cover
        tile_font = card_font = ruler_font = ImageFont.load_default()

    for x in range(0, SCREEN_WIDTH + 1, 200):
        px = min(x, SCREEN_WIDTH - 1)
        if x > 0:
            draw.line((px, 0, px, SCREEN_HEIGHT), fill=(56, 189, 248, 32), width=1)
        draw.line((px, 0, px, 10), fill=(56, 189, 248, 200), width=2)
        draw.text((min(px + 3, SCREEN_WIDTH - 36), 2), str(x), fill=(125, 211, 252, 220), font=ruler_font)
    for y in range(0, SCREEN_HEIGHT + 1, 200):
        py = min(y, SCREEN_HEIGHT - 1)
        if y > 0:
            draw.line((0, py, SCREEN_WIDTH, py), fill=(56, 189, 248, 32), width=1)
        draw.line((0, py, 10, py), fill=(56, 189, 248, 200), width=2)
        draw.text((12, max(12, min(py - 6, SCREEN_HEIGHT - 16))), str(y), fill=(125, 211, 252, 220), font=ruler_font)

    for key, tile in geom.tiles.items():
        vx, vy = tile.view0
        if not (0 <= vx < SCREEN_WIDTH and 0 <= vy < SCREEN_HEIGHT):
            continue
        is_dep = key in deployed
        if not is_dep and tile.role == "forbidden":
            continue
        color = _TILE_COLORS["deployed"] if is_dep else _TILE_COLORS.get(tile.role, "#94a3b8")
        r = 14 if is_dep else 10
        draw.ellipse((vx - r, vy - r, vx + r, vy + r), fill=(10, 12, 16, 175), outline=color, width=2)
        label = f"[{tile.col},{tile.row}]*{deployed[key][:4]}" if is_dep else f"[{tile.col},{tile.row}]"
        draw.text((vx - 20, vy + r + 1), label, fill=color, font=tile_font)

    for dev in map_devices or ():
        loc = dev.get("location") if isinstance(dev, dict) else None
        if not isinstance(loc, (list, tuple)) or len(loc) != 2:
            continue
        tile = geom.tiles.get(f"{int(loc[0])},{int(loc[1])}")
        if tile is None:
            continue
        vx, vy = tile.view0
        if not (0 <= vx < SCREEN_WIDTH and 0 <= vy < SCREEN_HEIGHT):
            continue
        dev_color = "#f97316" if dev.get("activatable") else "#eab308"
        r = 16
        draw.rectangle((vx - r, vy - r, vx + r, vy + r), fill=(24, 16, 8, 175), outline=dev_color, width=3)
        cost_tag = f"({int(dev['cost'])})" if int(dev.get("cost") or 0) > 0 else ""
        dlabel = f"[{tile.col},{tile.row}]*{str(dev.get('name') or '装置')[:4]}{cost_tag}"
        draw.text((max(2, vx - 34), max(2, vy - r - 16)), dlabel, fill=dev_color, font=tile_font)

    for slot in hand:
        x1, y1, x2, y2 = slot.box
        cost_label = str(slot.cost) if slot.cost is not None else "?"
        if slot.on_cooldown:
            color = "#f97316"
            if slot.profession:
                badge = f"[{slot.slot}]{slot.profession}CD"
                pill_right = min(SCREEN_WIDTH, x1 + 114)
            else:
                badge = f"[{slot.slot}]CD({cost_label})"
                pill_right = min(SCREEN_WIDTH, x1 + 104)
        else:
            color = "#22c55e" if slot.deployable else ("#ef4444" if slot.affordable is False else "#fbbf24")
            if slot.profession:
                badge = f"[{slot.slot}]{slot.profession}({cost_label})"
                pill_right = min(SCREEN_WIDTH, x1 + 114)
            else:
                badge = f"[{slot.slot}](cost={cost_label})"
                pill_right = min(SCREEN_WIDTH, x1 + 104)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        draw.rectangle((x1, max(0, y1 - 20), pill_right, y1), fill=(12, 14, 18, 225), outline=color, width=1)
        draw.text((x1 + 3, max(0, y1 - 18)), badge, fill=color, font=card_font)

    for sbox in spotlight_boxes or ():
        draw.rectangle(sbox, outline="#84cc16", width=3)

    dp_txt = str(hud.dp) if hud.dp is not None else "?"
    hp_txt = str(hud.hp) if hud.hp is not None else "?"
    en_txt = f"{hud.enemies_left}/{hud.enemies_total}" if hud.enemies_total is not None else "?"
    banner = f"{geom.stage_code} | DP:{dp_txt} HP:{hp_txt} EN:{en_txt} | {'PAUSED' if hud.paused else 'LIVE'}"
    draw.rectangle((14, 16, 440, 40), fill=(10, 12, 18, 215), outline="#38bdf8", width=1)
    draw.text((22, 20), banner, fill="#f8fafc", font=card_font)

    out = BytesIO()
    out_img = rgb.resize(render_size, Image.Resampling.LANCZOS) if rgb.size != render_size else rgb
    out_img.save(out, format="JPEG", quality=jpeg_quality)
    return out.getvalue()


class TacticalBattleEngine:
    """Unified tactical battle execution engine with honest physical verification."""

    def __init__(
        self,
        ctrl: DeviceControllerProtocol,
        perception: PerceptionEngineProtocol,
        hud_parser: BattleHUDParser,
        gamedata: GameDataIndex,
        memory: MemoryStoreProtocol,
        guard: SafetyGuardProtocol,
        device_lock: DeviceLock,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
        on_overlay_observation: Callable[[Any, np.ndarray], None] | None = None,
        stop_checker: Callable[[], bool] | None = None,
    ) -> None:
        self.ctrl = ctrl
        self.perception = perception
        self.hud_parser = hud_parser
        self.gamedata = gamedata
        self.memory = memory
        self.guard = guard
        self.device_lock = device_lock
        self._sleep = sleep_fn
        self._on_overlay_observation = on_overlay_observation
        self._stop_checker = stop_checker

        self._stage_code = ""
        self._stage_id = ""
        self._deployed: dict[str, str] = {}
        self._verified_actions: list[dict[str, Any]] = []
        self._verified_deploy_count = 0
        self._outcome = BattleSubState.NON_BATTLE
        self._initial_hp: int | None = None
        self._min_hp: int | None = None
        self._victory_recorded: bool = False
        self._last_frames_ring: deque[np.ndarray] = deque(maxlen=2)
        self._jpeg_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None

    def latest_annotated_jpeg(self) -> bytes | None:
        with self._jpeg_lock:
            return self._latest_jpeg

    def ensure_paused_if_in_live_combat(self) -> dict[str, Any]:
        """Pause live unpaused FREE_COMBAT via fast ROI HUD (<80ms) before cycle exits/errors/rests.

        NEVER taps Pause on MODAL_OBSTRUCTED, VICTORY, DEFEAT, NON_BATTLE, or while MAA is busy.
        """
        if self.guard.is_halted() or getattr(self.ctrl, "external_maa_busy", False) is True:
            return {"in_battle": False, "was_live": False, "paused": False, "sub_state": "busy_or_halted"}
        frame = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
        if frame is None:
            return {"in_battle": False, "was_live": False, "paused": False, "sub_state": "disconnected"}
        hud = self.hud_parser.parse_hud(frame)
        if hud.sub_state != BattleSubState.FREE_COMBAT:
            return {"in_battle": False, "was_live": False, "paused": bool(hud.paused), "sub_state": hud.sub_state.value}
        if hud.paused:
            return {"in_battle": True, "was_live": False, "paused": True, "sub_state": "free_combat"}
        try:
            with self.device_lock.acquire(timeout_s=1.5, owner="battle_safety_pause"):
                ok, _, post_hud = self._toggle_pause_verified(want_paused=True)
        except DeviceLockedError:
            return {"in_battle": True, "was_live": True, "paused": False, "sub_state": "free_combat"}
        return {
            "in_battle": True,
            "was_live": True,
            "paused": bool(ok or (post_hud is not None and post_hud.paused)),
            "sub_state": post_hud.sub_state.value if post_hud is not None else "free_combat",
        }

    def _set_latest_jpeg(self, payload: bytes | None) -> None:
        with self._jpeg_lock:
            self._latest_jpeg = payload

    def set_stop_checker(self, checker: Callable[[], bool] | None) -> None:
        """Register runtime stop-signal predicate for interrupting long battle_wait loops."""
        self._stop_checker = checker

    def _is_stopped(self) -> bool:
        if self._stop_checker is None:
            return False
        try:
            return bool(self._stop_checker())
        except Exception:
            return False

    def _reset_session_state(self) -> None:
        self._deployed.clear()
        self._verified_actions.clear()
        self._verified_deploy_count = 0
        self._outcome = BattleSubState.NON_BATTLE
        self._initial_hp = None
        self._min_hp = None
        self._victory_recorded = False
        self._last_frames_ring.clear()

    def _ensure_stage_session(self, geom: StageMapGeometry) -> None:
        canonical = geom.stage_code or geom.stage_id
        if self._stage_code and self._stage_code != canonical:
            self._reset_session_state()
        self._stage_code, self._stage_id = canonical, geom.stage_id

    def _maybe_reset_restarted_battle(self, hud: BattleHUDState) -> None:
        """Reset per-battle tracking when a fresh FREE_COMBAT starts on the same stage after VICTORY/DEFEAT."""
        if hud.sub_state == BattleSubState.FREE_COMBAT and self._outcome in (
            BattleSubState.VICTORY,
            BattleSubState.DEFEAT,
        ):
            self._reset_session_state()

    def _track_hp(self, hud: BattleHUDState) -> None:
        if hud.sub_state == BattleSubState.FREE_COMBAT and hud.hp is not None:
            if self._initial_hp is None:
                self._initial_hp = hud.hp
            self._min_hp = hud.hp if self._min_hp is None else min(self._min_hp, hud.hp)

    def _record_victory_once(self, stage_code: str) -> None:
        self._outcome = BattleSubState.VICTORY
        if self._victory_recorded or not stage_code:
            return
        self._victory_recorded = True

        stars: int | None = None
        stage_max_life = 0
        if hasattr(self.gamedata, "lookup_stage_routes"):
            try:
                rdoc = self.gamedata.lookup_stage_routes(stage_code)
                if isinstance(rdoc, dict):
                    stage_max_life = int(rdoc.get("max_life") or 0)
            except Exception:
                stage_max_life = 0
        last_frame = self._last_frames_ring[-1] if self._last_frames_ring else None
        detect_fn = getattr(self.hud_parser, "detect_settlement_stars", None)
        if last_frame is not None and callable(detect_fn):
            try:
                det = detect_fn(last_frame)
                if type(det) is int and 1 <= det <= 3:
                    stars = det
            except Exception:
                pass
        if stars is None and self._initial_hp is not None and self._min_hp is not None:
            if stage_max_life > 0:
                if self._min_hp < stage_max_life:
                    stars = 2
                elif self._initial_hp >= stage_max_life:
                    stars = 3
            else:
                stars = 2 if self._min_hp < self._initial_hp else 3
        if stars is None and stage_max_life == 1:
            stars = 3

        try:
            ledger = getattr(self.memory, "ledger", None)
            if ledger is not None:
                ledger.commit_stage_result(
                    stage_code=stage_code,
                    victory=True,
                    stars=stars,
                    used_support=False,
                    is_drill=False,
                    source="battle_engine",
                )
                ledger.invalidate_fields(("sanity_cur", "lmd"), reason="battle_victory")
                if callable(getattr(ledger, "invalidate_depot", None)):
                    ledger.invalidate_depot(reason="battle_victory")
            else:
                self.memory.record_cleared_stage(stage_code, stars=stars if stars is not None else 0)
        except Exception:
            pass
        adj_fn = getattr(self.gamedata, "adjacent_main_stages", None)
        if callable(adj_fn):
            try:
                nxt = (adj_fn(stage_code) or {}).get("next")
                if isinstance(nxt, dict) and nxt.get("code"):
                    nxt_code = str(nxt["code"])
                    nxt_order = int(nxt.get("main_order") or 0)
                    cur_stage = str(self.memory.get_snapshot().current_main_stage or "").strip()
                    cur_row = (
                        self.gamedata.lookup_stage(cur_stage)
                        if cur_stage and hasattr(self.gamedata, "lookup_stage")
                        else None
                    )
                    cur_order = int(cur_row.get("main_order") or 0) if isinstance(cur_row, dict) else 0
                    if not cur_stage or cur_order <= 0 or nxt_order >= cur_order:
                        self.memory.update_snapshot(current_main_stage=nxt_code)
            except Exception:
                pass

    def _load_geometry(self, stage_code: str, t0: float) -> tuple[StageMapGeometry | None, ToolResult | None]:
        if not isinstance(stage_code, str) or not stage_code.strip():
            return None, _err(ErrorCode.BAD_ARGS, "请提供有效的关卡代号 stage_code", t0)
        try:
            geom = self.gamedata.get_stage_geometry(stage_code.strip())
        except ValueError as exc:
            return None, _err(ErrorCode.INTERNAL_ERROR, str(exc), t0)
        if geom is None:
            return None, _err(ErrorCode.BAD_ARGS, f"未找到关卡 {stage_code!r} 的 Tile-Pos 地图几何数据", t0)
        return geom, None

    def _toggle_pause_verified(self, want_paused: bool) -> tuple[bool, np.ndarray | None, BattleHUDState | None]:
        last_frame: np.ndarray | None = None
        last_hud: BattleHUDState | None = None
        for _ in range(2):
            if not self.ctrl.tap(*_PAUSE_POINT):
                return False, last_frame, last_hud
            waited, budget, step = 0.0, 0.75, 0.12
            while waited < budget:
                inc = min(step, budget - waited)
                self._sleep(inc)
                waited += inc
                frame = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
                if frame is None:
                    continue
                last_frame, last_hud = frame, self.hud_parser.parse_hud(frame)
                if last_hud.sub_state != BattleSubState.FREE_COMBAT:
                    return False, last_frame, last_hud
                if last_hud.paused == want_paused:
                    return True, last_frame, last_hud
        return False, last_frame, last_hud

    def _ensure_speed_2x(
        self, frame: np.ndarray, hud: BattleHUDState
    ) -> tuple[bool, np.ndarray, BattleHUDState]:
        """Switch 1X -> 2X only when explicitly detected as unpaused FREE_COMBAT at 1X."""
        if hud.sub_state != BattleSubState.FREE_COMBAT or hud.paused or hud.speed_2x is not False:
            return hud.speed_2x is True, frame, hud
        if not self.ctrl.tap(*_SPEED_POINT):
            return False, frame, hud

        waited, budget, step = 0.0, 0.35, 0.12
        last_frame, last_hud = frame, hud
        while waited < budget:
            inc = min(step, budget - waited)
            self._sleep(inc)
            waited += inc
            cur = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
            if cur is None:
                continue
            last_frame, last_hud = cur, self.hud_parser.parse_hud(cur)
            if last_hud.sub_state != BattleSubState.FREE_COMBAT:
                return False, last_frame, last_hud
            if last_hud.speed_2x is True:
                return True, last_frame, last_hud
        return False, last_frame, last_hud

    def _build_overlay_response(
        self,
        frame: np.ndarray,
        geom: StageMapGeometry,
        hud: BattleHUDState,
        t0: float,
        *,
        ok: bool = True,
        code: ErrorCode = ErrorCode.OK,
        error: str = "",
        hint: str = _MODAL_HINT,
    ) -> ToolResult:
        obs = self.perception.observe(frame, mode="full", draw_grid=True)
        safety = self.guard.check_screen_safety(obs.ocr_lines)
        if not safety.safe:
            self.guard.halt(safety.reason)
            return _err(
                ErrorCode.SAFETY_BLOCKED, safety.reason, t0,
                data={"sub_state": hud.sub_state.value, "reason": safety.reason, "category": safety.category,
                      **({"auth_required": True} if safety.category == "auth" else {})},
                image_b64=_encode_b64(obs.annotated_jpeg),
            )

        self._set_latest_jpeg(obs.annotated_jpeg)
        if self._on_overlay_observation is not None:
            self._on_overlay_observation(obs, frame)
        data: dict[str, Any] = {
            "stage_code": geom.stage_code, "stage_id": geom.stage_id, "sub_state": hud.sub_state.value,
            "hud": hud.model_dump(), "deployed": dict(self._deployed),
            "verified_deploy_count": self._verified_deploy_count,
            "overlay_marks": _compact_marks(obs.marks), "ocr_lines": list(obs.ocr_lines),
            "has_spotlight": obs.has_spotlight, "spotlight_boxes": [list(b) for b in obs.spotlight_boxes],
            "hint": hint,
        }
        if hud.sub_state == BattleSubState.VICTORY:
            self._record_victory_once(geom.stage_code)
        elif hud.sub_state == BattleSubState.DEFEAT:
            self._outcome = BattleSubState.DEFEAT
            data["defeat_forensics"] = {
                "buffered_frames": len(self._last_frames_ring),
                "deployed": dict(self._deployed),
                "verified_deploy_count": self._verified_deploy_count,
                "verified_actions_count": len(self._verified_actions),
                "last_actions": list(self._verified_actions[-5:]),
                "hud_at_defeat": hud.model_dump(),
            }
        return ToolResult(
            ok=ok, code=code, data=data, error=error, hint=hint,
            latency_ms=_elapsed_ms(t0), image_b64=_encode_b64(obs.annotated_jpeg),
        )

    def _check_deploy_placement_mismatch(
        self,
        *,
        operator_name: str,
        matched_slot: HandCardSlot | None,
        tile_proj: TileProjection,
        col: int,
        row: int,
        t0: float,
    ) -> ToolResult | None:
        if tile_proj.buildable_type not in (1, 2):
            return None
        if operator_name:
            op = self.gamedata.lookup_operator(operator_name)
            if isinstance(op, dict):
                op_pos = str(op.get("position") or "").strip()
                if op_pos == "地面" and tile_proj.buildable_type == 2:
                    return _err(
                        ErrorCode.BAD_ARGS,
                        f"部署地形不匹配：{operator_name} 为地面(melee)干员，不能部署在蓝色高台(ranged)格 [{col},{row}]",
                        t0,
                        data={"tile": [col, row], "tile_role": tile_proj.role, "operator_position": op_pos},
                        hint=f"请为 {operator_name} 改选绿色地面(melee)格位，并在暂停态直接重新部署。",
                    )
                if op_pos == "高台" and tile_proj.buildable_type == 1:
                    return _err(
                        ErrorCode.BAD_ARGS,
                        f"部署地形不匹配：{operator_name} 为高台(ranged)干员，不能部署在绿色地面(melee)格 [{col},{row}]",
                        t0,
                        data={"tile": [col, row], "tile_role": tile_proj.role, "operator_position": op_pos},
                        hint=f"请为 {operator_name} 改选蓝色高台(ranged)格位，并在暂停态直接重新部署。",
                    )
                return None

        if matched_slot is not None:
            if matched_slot.placement == "melee" and tile_proj.buildable_type == 2:
                return _err(
                    ErrorCode.BAD_ARGS,
                    f"手牌槽位 {matched_slot.slot} 识别为 {matched_slot.profession}（地面近战），不能部署到蓝色高台(ranged)格 [{col},{row}]",
                    t0,
                    data={
                        "tile": [col, row],
                        "tile_role": tile_proj.role,
                        "card_slot": matched_slot.slot,
                        "profession": matched_slot.profession,
                        "placement": matched_slot.placement,
                    },
                    hint="请改选绿色地面(melee)格位后直接在暂停态部署。",
                )
            if matched_slot.placement == "ranged" and tile_proj.buildable_type == 1:
                return _err(
                    ErrorCode.BAD_ARGS,
                    f"手牌槽位 {matched_slot.slot} 识别为 {matched_slot.profession}（高台远程），不能部署到绿色地面(melee)格 [{col},{row}]",
                    t0,
                    data={
                        "tile": [col, row],
                        "tile_role": tile_proj.role,
                        "card_slot": matched_slot.slot,
                        "profession": matched_slot.profession,
                        "placement": matched_slot.placement,
                    },
                    hint="请改选蓝色高台(ranged)格位后直接在暂停态部署。",
                )
        return None

    def _available_tiles(self, geom: StageMapGeometry) -> list[dict[str, Any]]:
        return [
            {"tile": [t.col, t.row], "role": t.role, "buildable_type": t.buildable_type,
             "view0": list(t.view0), "view1": list(t.view1)}
            for key, t in geom.tiles.items() if t.buildable_type != 0 and key not in self._deployed
        ]

    def _detect_ready_skill_tiles(self, frame: np.ndarray, geom: StageMapGeometry) -> list[list[int]]:
        deployed_view0 = {k: geom.tiles[k].view0 for k in self._deployed if k in geom.tiles}
        if not deployed_view0:
            return []
        det_fn = getattr(self.hud_parser, "detect_ready_skills", None)
        if not callable(det_fn):
            return []
        try:
            raw = det_fn(frame, deployed_view0)
        except Exception:
            return []
        if not isinstance(raw, list) or not all(isinstance(k, str) and "," in k for k in raw):
            return []
        tiles: list[list[int]] = []
        for key in raw:
            parts = key.split(",", 1)
            try:
                tiles.append([int(parts[0]), int(parts[1])])
            except ValueError:
                continue
        return tiles

    def battle_observe(self, stage_code: str, auto_pause: bool = False) -> ToolResult:
        """Observe battle state with Modal-First Invariant + tactical grid overlay."""
        t0 = time.perf_counter()
        if self.guard.is_halted():
            return _err(ErrorCode.GUARD_HALTED, self.guard.status().halt_reason or "安全保护已停机", t0)
        geom, err = self._load_geometry(stage_code, t0)
        if err is not None or geom is None:
            return err  # type: ignore[return-value]
        self._ensure_stage_session(geom)

        frame = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
        if frame is None:
            return _err(ErrorCode.DEVICE_DISCONNECTED, "无法获取设备画面", t0)
        self._last_frames_ring.append(frame)
        hud = self.hud_parser.parse_hud(frame)
        self._maybe_reset_restarted_battle(hud)
        self._track_hp(hud)

        # MODAL-FIRST INVARIANT: NEVER tap Pause when obstructed or on result screen.
        if hud.sub_state in (BattleSubState.MODAL_OBSTRUCTED, BattleSubState.VICTORY, BattleSubState.DEFEAT):
            modal_hint = (
                "右上角检测到「跳过」按钮，请直接用 ui_act 点击右上角「跳过」按钮（对应 [id] 或 tap [1184, 53]）"
                "一次性跳过教学对话，随后立刻调用 battle_observe(stage_code, auto_pause=true) 暂停布阵，"
                "切勿在对话间盲目等待！"
                if (hud.sub_state == BattleSubState.MODAL_OBSTRUCTED and "跳过" in hud.modal_reason)
                else _MODAL_HINT
            )
            return self._build_overlay_response(frame, geom, hud, t0, ok=True, code=ErrorCode.OK, hint=modal_hint)
        if hud.sub_state == BattleSubState.NON_BATTLE:
            return self._build_overlay_response(
                frame, geom, hud, t0, ok=True, code=ErrorCode.OK,
                hint="当前画面未检测到战斗 HUD，请根据标注使用 ui_act 处理当前界面。",
            )

        if auto_pause and not hud.paused:
            try:
                with self.device_lock.acquire(timeout_s=2.0, owner="battle_observe_pause"):
                    _, post_frame, post_hud = self._toggle_pause_verified(want_paused=True)
            except DeviceLockedError as exc:
                return _err(ErrorCode.DEVICE_BUSY, str(exc), t0)
            if post_frame is not None and post_hud is not None:
                frame, hud = post_frame, post_hud
                self._last_frames_ring.append(frame)
                self._track_hp(hud)
                if hud.sub_state in (BattleSubState.MODAL_OBSTRUCTED, BattleSubState.VICTORY, BattleSubState.DEFEAT):
                    modal_hint = (
                        "右上角检测到「跳过」按钮，请直接用 ui_act 点击右上角「跳过」按钮（对应 [id] 或 tap [1184, 53]）"
                        "一次性跳过教学对话，随后立刻调用 battle_observe(stage_code, auto_pause=true) 暂停布阵，"
                        "切勿在对话间盲目等待！"
                        if (hud.sub_state == BattleSubState.MODAL_OBSTRUCTED and "跳过" in hud.modal_reason)
                        else _MODAL_HINT
                    )
                    return self._build_overlay_response(frame, geom, hud, t0, ok=True, code=ErrorCode.OK, hint=modal_hint)
                if hud.sub_state == BattleSubState.NON_BATTLE:
                    return self._build_overlay_response(
                        frame, geom, hud, t0, ok=True, code=ErrorCode.OK,
                        hint="当前画面未检测到战斗 HUD，请根据标注使用 ui_act 处理当前界面。",
                    )

        hand = self.hud_parser.scan_hand_slots(frame, hud.dp)
        ready_skills = self._detect_ready_skill_tiles(frame, geom)
        mech_fn = getattr(self.gamedata, "lookup_stage_mechanics", None)
        stage_mech = mech_fn(geom.stage_code) if callable(mech_fn) else {}
        if not isinstance(stage_mech, dict):
            stage_mech = {}
        map_devices = list(stage_mech.get("map_devices") or [])
        _, _, spotlights = detect_spotlights_and_modals(frame)
        render_spotlights = [] if hud.paused else spotlights
        jpeg = _render_tactical_jpeg(
            frame,
            geom,
            hud,
            hand,
            self._deployed,
            render_spotlights,
            map_devices=map_devices,
        )
        self._set_latest_jpeg(jpeg)

        obs_model = BattleObservation(
            stage_code=geom.stage_code, stage_id=geom.stage_id, hud=hud, hand=hand,
            deployed=dict(self._deployed), available_tiles=self._available_tiles(geom),
            overlay_marks=[], annotated_jpeg=jpeg, latency_ms=_elapsed_ms(t0),
        )
        if hud.paused:
            hint = _FREE_COMBAT_PAUSED_HINT
        elif auto_pause:
            hint = (
                "警告：当前战斗仍在进行中（未成功暂停），敌人正在前进！"
                "请立刻 battle_deploy 部署干员或再次 battle_observe(auto_pause=true)，严禁改调 ui_observe 拖延时间！"
            )
        else:
            hint = _FREE_COMBAT_LIVE_HINT
        if ready_skills:
            hint = f"{hint} 【技能就绪】格位 {ready_skills} 干员技能已充能完毕，请立即调用 battle_skill 释放技能！"
        brief_fn = getattr(self.gamedata, "format_stage_tactical_brief", None)
        stage_brief = brief_fn(geom.stage_code, geom) if callable(brief_fn) else None
        special_tiles = list(stage_mech.get("special_tiles") or [])
        tactical_notes = list(stage_mech.get("tactical_notes") or [])
        data = {
            **obs_model.model_dump(),
            "sub_state": hud.sub_state.value,
            "verified_deploy_count": self._verified_deploy_count,
            "ready_skill_tiles": ready_skills,
            "has_spotlight": bool(spotlights),
            "spotlight_boxes": [list(b) for b in spotlights],
            **({"map_devices": map_devices} if map_devices else {}),
            **({"special_tiles": special_tiles} if special_tiles else {}),
            **({"tactical_notes": tactical_notes} if tactical_notes else {}),
            **({"stage_brief": stage_brief} if stage_brief is not None else {}),
        }
        return ToolResult(
            ok=True, code=ErrorCode.OK, data=data, hint=hint,
            latency_ms=_elapsed_ms(t0), image_b64=_encode_b64(jpeg),
        )

    def battle_deploy(
        self,
        stage_code: str,
        card_slot: str = "",
        card_xy: list[int] | None = None,
        tile: list[int] | None = None,
        direction: str = "right",
        operator_name: str = "",
    ) -> ToolResult:
        """Deploy an operator using dual-camera ``view1`` with mandatory physical landing verification."""
        t0 = time.perf_counter()
        if self.guard.is_halted():
            return _err(ErrorCode.GUARD_HALTED, self.guard.status().halt_reason or "安全保护已停机", t0)
        geom, err = self._load_geometry(stage_code, t0)
        if err is not None or geom is None:
            return err  # type: ignore[return-value]
        self._ensure_stage_session(geom)

        try:
            col, row = _parse_pair(tile, "tile")
            dir_enum = Direction(str(direction).strip().lower())
            explicit_xy = _parse_pair(card_xy, "card_xy") if card_xy is not None else None
        except ValueError as exc:
            return _err(ErrorCode.BAD_ARGS, str(exc), t0)
        if explicit_xy is None and not str(card_slot or "").strip():
            return _err(ErrorCode.BAD_ARGS, "必须提供 card_slot 或 card_xy", t0)

        tile_key = f"{col},{row}"
        tile_proj: TileProjection | None = geom.tiles.get(tile_key)
        if tile_proj is None:
            return _err(ErrorCode.BAD_ARGS, f"格位 [{col},{row}] 不在关卡 {geom.stage_code} 地图内", t0)
        if tile_proj.buildable_type == 0:
            return _err(
                ErrorCode.BAD_ARGS,
                f"格位 [{col},{row}] 为不可部署地形（role={tile_proj.role}），请改选绿色地面(melee)或蓝色高台(ranged)格位",
                t0,
                data={"tile": [col, row], "tile_role": tile_proj.role, "buildable_type": 0},
            )

        try:
            with self.device_lock.acquire(timeout_s=2.0, owner="battle_deploy"):
                frame = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
                if frame is None:
                    return _err(ErrorCode.DEVICE_DISCONNECTED, "部署前无法获取设备画面", t0)
                self._last_frames_ring.append(frame)

                hud = self.hud_parser.parse_hud(frame)
                self._maybe_reset_restarted_battle(hud)
                if hud.sub_state in (
                    BattleSubState.MODAL_OBSTRUCTED,
                    BattleSubState.VICTORY,
                    BattleSubState.DEFEAT,
                    BattleSubState.NON_BATTLE,
                ):
                    return self._build_overlay_response(
                        frame, geom, hud, t0, ok=False, code=ErrorCode.MODAL_OBSTRUCTED,
                        error=hud.modal_reason or f"当前处于 {hud.sub_state.value} 状态，无法执行部署", hint=_MODAL_HINT,
                    )

                hand = self.hud_parser.scan_hand_slots(frame, hud.dp)
                slot_norm = str(card_slot or "").strip().upper()
                matched_slot = next((s for s in hand if s.slot == slot_norm), None) if slot_norm else None

                if explicit_xy is not None:
                    resolved_xy = explicit_xy
                    if matched_slot is None:
                        matched_slot = next(
                            (s for s in hand if s.box[0] <= explicit_xy[0] <= s.box[2] and s.box[1] <= explicit_xy[1] <= s.box[3]),
                            None,
                        )
                else:
                    if matched_slot is None:
                        jpeg = _render_tactical_jpeg(frame, geom, hud, hand, self._deployed)
                        self._set_latest_jpeg(jpeg)
                        return _err(
                            ErrorCode.BAD_ARGS, f"未在手牌栏找到槽位 {slot_norm}", t0,
                            data={"hand": [s.model_dump() for s in hand]}, image_b64=_encode_b64(jpeg),
                        )
                    resolved_xy = (matched_slot.cx, matched_slot.cy)

                card_box = matched_slot.box if matched_slot is not None else None
                card_cost = matched_slot.cost if matched_slot is not None else None
                if matched_slot is not None and matched_slot.on_cooldown:
                    jpeg = _render_tactical_jpeg(frame, geom, hud, hand, self._deployed)
                    self._set_latest_jpeg(jpeg)
                    return _err(
                        ErrorCode.VERIFICATION_FAILED,
                        f"槽位 {matched_slot.slot} 干员处于再部署冷却中，暂时无法部署",
                        t0,
                        data={
                            "dp": hud.dp,
                            "cost": card_cost,
                            "on_cooldown": True,
                            "tile": [col, row],
                            "hand": [s.model_dump() for s in hand],
                        },
                        hint="该干员处于红色再部署倒计时，请部署其他可部署干员，或调用 battle_wait(wake_on_deployable_change=true) 等待冷却结束/新干员可部署。",
                        image_b64=_encode_b64(jpeg),
                    )
                if card_cost is not None and hud.dp is not None and card_cost > hud.dp:
                    jpeg = _render_tactical_jpeg(frame, geom, hud, hand, self._deployed)
                    self._set_latest_jpeg(jpeg)
                    return _err(
                        ErrorCode.VERIFICATION_FAILED, f"费用不足：当前 DP={hud.dp}，干员费用={card_cost}", t0,
                        data={"dp": hud.dp, "cost": card_cost, "tile": [col, row], "hand": [s.model_dump() for s in hand]},
                        hint="请先调用 battle_wait 等待费用恢复后再部署。", image_b64=_encode_b64(jpeg),
                    )

                placement_err = self._check_deploy_placement_mismatch(
                    operator_name=str(operator_name or "").strip(),
                    matched_slot=matched_slot,
                    tile_proj=tile_proj,
                    col=col,
                    row=row,
                    t0=t0,
                )
                if placement_err is not None:
                    jpeg = _render_tactical_jpeg(frame, geom, hud, hand, self._deployed)
                    self._set_latest_jpeg(jpeg)
                    placement_err.image_b64 = _encode_b64(jpeg)
                    return placement_err

                verif, after_frame = deploy_operator(
                    self.ctrl, resolved_xy, tile_proj, dir_enum, card_box=card_box,
                    dp_reader=lambda f: self.hud_parser.parse_hud(f).dp, sleep_fn=self._sleep,
                )
        except DeviceLockedError as exc:
            return _err(ErrorCode.DEVICE_BUSY, str(exc), t0)

        # HONEST VERIFICATION INVARIANT: Mutate state ONLY when verif.verified is True!
        if verif.verified:
            label = str(operator_name or "").strip() or (f"slot_{slot_norm}" if slot_norm else f"op_{self._verified_deploy_count + 1}")
            self._deployed[tile_key] = label
            self._verified_deploy_count += 1
            self._verified_actions.append({
                "type": "Deploy", "name": label, "location": [col, row],
                "direction": _MAA_DIRECTION[dir_enum],
                "costs": verif.dp_before if verif.dp_before is not None else (hud.dp or 0),
            })

        render_frame = after_frame if after_frame is not None else frame
        if after_frame is not None:
            self._last_frames_ring.append(after_frame)
        after_hud = self.hud_parser.parse_hud(render_frame)
        after_hand = self.hud_parser.scan_hand_slots(render_frame, after_hud.dp)
        _, _, spotlights = detect_spotlights_and_modals(render_frame)
        if after_hud.paused:
            spotlights = []
        after_jpeg = _render_tactical_jpeg(render_frame, geom, after_hud, after_hand, self._deployed, spotlights)
        self._set_latest_jpeg(after_jpeg)

        data = {
            "stage_code": geom.stage_code, "tile": [col, row], "tile_role": tile_proj.role,
            "direction": dir_enum.value, "paused": after_hud.paused, "dp": after_hud.dp,
            "view0": list(tile_proj.view0), "view1": list(tile_proj.view1),
            "verification": verif.model_dump(), "deployed": dict(self._deployed),
            "verified_deploy_count": self._verified_deploy_count,
            "hand": [s.model_dump() for s in after_hand],
            "deployable_slots": [s.slot for s in after_hand if s.deployable],
        }
        if verif.verified:
            data["operator"] = self._deployed[tile_key]
            return ToolResult(ok=True, code=ErrorCode.OK, data=data, latency_ms=_elapsed_ms(t0), image_b64=_encode_b64(after_jpeg))
        return _err(
            ErrorCode.VERIFICATION_FAILED, verif.reason or "deploy_verification_failed", t0,
            data=data, hint=f"目标格 [{col},{row}] 类型为 {tile_proj.role}。{_DEPLOY_FAIL_HINT}", image_b64=_encode_b64(after_jpeg),
        )

    def _operator_panel_tool(self, stage_code: str, tile: list[int], kind: str) -> ToolResult:
        t0 = time.perf_counter()
        if self.guard.is_halted():
            return _err(ErrorCode.GUARD_HALTED, self.guard.status().halt_reason or "安全保护已停机", t0)
        geom, err = self._load_geometry(stage_code, t0)
        if err is not None or geom is None:
            return err  # type: ignore[return-value]
        self._ensure_stage_session(geom)

        try:
            col, row = _parse_pair(tile, "tile")
        except ValueError as exc:
            return _err(ErrorCode.BAD_ARGS, str(exc), t0)
        tile_key = f"{col},{row}"
        tile_proj = geom.tiles.get(tile_key)
        if tile_proj is None:
            return _err(ErrorCode.BAD_ARGS, f"格位 [{col},{row}] 不在关卡 {geom.stage_code} 地图内", t0)

        try:
            with self.device_lock.acquire(timeout_s=2.0, owner=f"battle_{kind}"):
                frame = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
                if frame is None:
                    return _err(ErrorCode.DEVICE_DISCONNECTED, "操作前无法获取设备画面", t0)
                self._last_frames_ring.append(frame)
                hud = self.hud_parser.parse_hud(frame)
                self._maybe_reset_restarted_battle(hud)
                if hud.sub_state in (
                    BattleSubState.MODAL_OBSTRUCTED,
                    BattleSubState.VICTORY,
                    BattleSubState.DEFEAT,
                    BattleSubState.NON_BATTLE,
                ):
                    return self._build_overlay_response(
                        frame, geom, hud, t0, ok=False, code=ErrorCode.MODAL_OBSTRUCTED,
                        error=hud.modal_reason or f"当前处于 {hud.sub_state.value} 状态", hint=_MODAL_HINT,
                    )
                fn = trigger_skill if kind == "skill" else retreat_operator
                verif, after_frame = fn(self.ctrl, tile_proj, sleep_fn=self._sleep)
        except DeviceLockedError as exc:
            return _err(ErrorCode.DEVICE_BUSY, str(exc), t0)

        if verif.verified:
            if kind == "skill":
                self._verified_actions.append({"type": "Skill", "location": [col, row], "name": self._deployed.get(tile_key, "")})
            else:
                removed = self._deployed.pop(tile_key, "")
                self._verified_actions.append({"type": "Retreat", "location": [col, row], "name": removed})

        render_frame = after_frame if after_frame is not None else frame
        if after_frame is not None:
            self._last_frames_ring.append(after_frame)
        after_hud = self.hud_parser.parse_hud(render_frame)
        jpeg = _render_tactical_jpeg(render_frame, geom, after_hud, self.hud_parser.scan_hand_slots(render_frame, after_hud.dp), self._deployed)
        self._set_latest_jpeg(jpeg)

        data = {"stage_code": geom.stage_code, "tile": [col, row], "verification": verif.model_dump(), "deployed": dict(self._deployed)}
        if verif.verified:
            return ToolResult(ok=True, code=ErrorCode.OK, data=data, latency_ms=_elapsed_ms(t0), image_b64=_encode_b64(jpeg))
        return _err(
            ErrorCode.VERIFICATION_FAILED, verif.reason or f"{kind}_verification_failed", t0,
            data=data, hint="目标格位面板未按预期响应，请确认该格位存在干员或可激活场景装置、费用/技力已就绪且未被弹窗遮挡。", image_b64=_encode_b64(jpeg),
        )

    def battle_skill(self, stage_code: str, tile: list[int]) -> ToolResult:
        """Activate deployed operator skill at ``tile=[col, row]`` with physical verification."""
        return self._operator_panel_tool(stage_code, tile, "skill")

    def battle_retreat(self, stage_code: str, tile: list[int]) -> ToolResult:
        """Retreat deployed operator at ``tile=[col, row]`` with physical verification."""
        return self._operator_panel_tool(stage_code, tile, "retreat")

    def battle_wait(
        self,
        stage_code: str,
        until_dp: int | None = None,
        max_seconds: float = 8.0,
        auto_pause: bool = True,
        until_end: bool = False,
        ensure_2x: bool = True,
        auto_skill: bool = True,
        wake_on_deployable_change: bool | None = None,
    ) -> ToolResult:
        """Poll ONLY ultra-fast ROI HUD (<100ms, ZERO full-frame PPOCR) until condition or event."""
        t0 = time.perf_counter()
        if self.guard.is_halted():
            return _err(ErrorCode.GUARD_HALTED, self.guard.status().halt_reason or "安全保护已停机", t0)
        geom, err = self._load_geometry(stage_code, t0)
        if err is not None or geom is None:
            return err  # type: ignore[return-value]
        self._ensure_stage_session(geom)

        if isinstance(max_seconds, bool) or not isinstance(max_seconds, (int, float)) or not math.isfinite(float(max_seconds)):
            return _err(ErrorCode.BAD_ARGS, "max_seconds 必须是有限数值", t0)
        budget = max(0.5, min(180.0, float(max_seconds)))
        watch_deployable = (not until_end) if wake_on_deployable_change is None else bool(wake_on_deployable_change)

        try:
            frame = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
            if frame is None:
                return _err(ErrorCode.DEVICE_DISCONNECTED, "等待前无法获取设备画面", t0)
            self._last_frames_ring.append(frame)
            hud = self.hud_parser.parse_hud(frame)
            self._maybe_reset_restarted_battle(hud)
            self._track_hp(hud)
            waited, stop_reason = 0.0, ""
            start_hp: int | None = hud.hp
            auto_skills_triggered: list[list[int]] = []

            if hud.sub_state in (BattleSubState.MODAL_OBSTRUCTED, BattleSubState.VICTORY, BattleSubState.DEFEAT, BattleSubState.NON_BATTLE):
                if hud.sub_state == BattleSubState.VICTORY:
                    self._record_victory_once(geom.stage_code)
                elif hud.sub_state == BattleSubState.DEFEAT:
                    self._outcome = BattleSubState.DEFEAT
                stop_reason = hud.sub_state.value
            elif until_dp is not None and hud.dp is not None and hud.dp >= until_dp:
                stop_reason = "until_dp_reached"
            else:
                if hud.paused or (ensure_2x and hud.speed_2x is False):
                    with self.device_lock.acquire(timeout_s=2.0, owner="battle_wait_setup"):
                        if hud.paused:
                            _, post_frame, post_hud = self._toggle_pause_verified(want_paused=False)
                            if post_frame is not None and post_hud is not None:
                                frame, hud = post_frame, post_hud
                                self._last_frames_ring.append(frame)
                        if hud.sub_state == BattleSubState.FREE_COMBAT and not hud.paused and ensure_2x and hud.speed_2x is False:
                            _, s_frame, s_hud = self._ensure_speed_2x(frame, hud)
                            frame, hud = s_frame, s_hud
                            self._last_frames_ring.append(frame)

                start_hp = hud.hp
                self._track_hp(hud)
                if hud.sub_state != BattleSubState.FREE_COMBAT:
                    if hud.sub_state == BattleSubState.VICTORY:
                        self._record_victory_once(geom.stage_code)
                    elif hud.sub_state == BattleSubState.DEFEAT:
                        self._outcome = BattleSubState.DEFEAT
                    stop_reason = hud.sub_state.value
                elif until_dp is not None and hud.dp is not None and hud.dp >= until_dp:
                    stop_reason = "until_dp_reached"
                else:
                    poll_step = 0.40 if until_end else 0.25
                    track_down = bool(until_end and len(self._deployed) > 0)
                    initial_hand = (
                        self.hud_parser.scan_hand_slots(frame, hud.dp)
                        if (track_down or watch_deployable)
                        else []
                    )
                    baseline_hand_count = len(initial_hand) if track_down else 0
                    baseline_deployable = (
                        _deployable_signature_counter(initial_hand)
                        if watch_deployable
                        else Counter()
                    )
                    hand_increase_streak = 0
                    deployable_change_streak = 0
                    last_hand_check = 0.0
                    last_deployable_check = 0.0
                    last_skill_check = -1.0
                    skill_cooldown: dict[str, float] = {}
                    deadline = time.monotonic() + budget

                    while waited < budget and time.monotonic() < deadline:
                        if self._is_stopped():
                            stop_reason = "stopped"
                            break
                        if self.guard.is_halted():
                            return _err(ErrorCode.GUARD_HALTED, self.guard.status().halt_reason or "安全保护已停机", t0)
                        inc = min(poll_step, budget - waited)
                        if inc <= 0.0:
                            break
                        self._sleep(inc)
                        waited += inc
                        if self._is_stopped():
                            stop_reason = "stopped"
                            break
                        cur = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
                        if cur is None:
                            stop_reason = "device_disconnected"
                            break
                        frame = cur
                        self._last_frames_ring.append(frame)
                        hud = self.hud_parser.parse_hud(frame)
                        self._track_hp(hud)
                        if hud.sub_state != BattleSubState.FREE_COMBAT:
                            if hud.sub_state == BattleSubState.VICTORY:
                                self._record_victory_once(geom.stage_code)
                            elif hud.sub_state == BattleSubState.DEFEAT:
                                self._outcome = BattleSubState.DEFEAT
                            stop_reason = hud.sub_state.value
                            break
                        if start_hp is not None and hud.hp is not None and hud.hp < start_hp:
                            stop_reason = "hp_dropped"
                            break
                        if until_dp is not None and hud.dp is not None and hud.dp >= until_dp:
                            stop_reason = "until_dp_reached"
                            break
                        if self._deployed and (last_skill_check < 0.0 or (waited - last_skill_check) >= 0.8):
                            last_skill_check = waited
                            ready_now = [
                                tile_xy
                                for tile_xy in self._detect_ready_skill_tiles(frame, geom)
                                if waited - skill_cooldown.get(f"{tile_xy[0]},{tile_xy[1]}", -99.0) >= 4.0
                            ]
                            if ready_now:
                                if auto_skill:
                                    with self.device_lock.acquire(timeout_s=1.5, owner="battle_wait_auto_skill"):
                                        for rc, rr in ready_now:
                                            tkey = f"{rc},{rr}"
                                            tproj = geom.tiles.get(tkey)
                                            if tproj is None:
                                                continue
                                            verif, after_sk = trigger_skill(self.ctrl, tproj, sleep_fn=self._sleep)
                                            skill_cooldown[tkey] = waited
                                            auto_skills_triggered.append([rc, rr])
                                            if after_sk is not None:
                                                frame = after_sk
                                                self._last_frames_ring.append(frame)
                                            if verif.verified:
                                                self._verified_actions.append(
                                                    {"type": "Skill", "location": [rc, rr], "name": self._deployed.get(tkey, "")}
                                                )
                                else:
                                    stop_reason = "skill_ready"
                                    break
                        need_down_check = track_down and (waited - last_hand_check) >= 1.95
                        need_deployable_check = watch_deployable and (waited - last_deployable_check) >= 0.45
                        if need_down_check or need_deployable_check:
                            cur_hand = self.hud_parser.scan_hand_slots(frame, hud.dp)
                            if need_down_check:
                                last_hand_check = waited
                                cur_hand_count = len(cur_hand)
                                if cur_hand_count > baseline_hand_count:
                                    hand_increase_streak += 1
                                else:
                                    hand_increase_streak = 0
                                    baseline_hand_count = min(baseline_hand_count, cur_hand_count)
                                if hand_increase_streak >= 2:
                                    stop_reason = "operator_down_or_retreated"
                                    break
                            if need_deployable_check:
                                last_deployable_check = waited
                                cur_deployable = _deployable_signature_counter(cur_hand)
                                if bool(cur_deployable - baseline_deployable):
                                    deployable_change_streak += 1
                                else:
                                    deployable_change_streak = 0
                                if deployable_change_streak >= 2:
                                    stop_reason = "deployable_hand_changed"
                                    break
                    if not stop_reason:
                        stop_reason = "max_seconds_elapsed"

            if (
                hud.sub_state == BattleSubState.FREE_COMBAT
                and auto_pause
                and not hud.paused
                and stop_reason != "stopped"
            ):
                with self.device_lock.acquire(timeout_s=2.0, owner="battle_wait_pause"):
                    _, p_frame, p_hud = self._toggle_pause_verified(want_paused=True)
                    if p_frame is not None and p_hud is not None:
                        frame, hud = p_frame, p_hud
                        self._last_frames_ring.append(frame)
                        self._track_hp(hud)
                        if hud.sub_state == BattleSubState.VICTORY:
                            self._record_victory_once(geom.stage_code)
                            stop_reason = "victory"
                        elif hud.sub_state == BattleSubState.DEFEAT:
                            self._outcome = BattleSubState.DEFEAT
                            stop_reason = "defeat"
                        elif hud.sub_state == BattleSubState.MODAL_OBSTRUCTED:
                            stop_reason = "modal_obstructed"
                        elif hud.sub_state == BattleSubState.NON_BATTLE:
                            stop_reason = "non_battle"
        except DeviceLockedError as exc:
            return _err(ErrorCode.DEVICE_BUSY, str(exc), t0)

        if hud.sub_state == BattleSubState.VICTORY:
            self._record_victory_once(geom.stage_code)
        elif hud.sub_state == BattleSubState.DEFEAT:
            self._outcome = BattleSubState.DEFEAT

        hand = self.hud_parser.scan_hand_slots(frame, hud.dp) if hud.sub_state == BattleSubState.FREE_COMBAT else []
        ready_after = self._detect_ready_skill_tiles(frame, geom) if hud.sub_state == BattleSubState.FREE_COMBAT else []
        _, _, spotlights = detect_spotlights_and_modals(frame)
        if hud.paused:
            spotlights = []
        jpeg = _render_tactical_jpeg(frame, geom, hud, hand, self._deployed, spotlights)
        self._set_latest_jpeg(jpeg)

        if hud.sub_state in (BattleSubState.MODAL_OBSTRUCTED, BattleSubState.VICTORY, BattleSubState.DEFEAT):
            hint = (
                "战斗盯盘检测到弹窗、剧情对话或战斗结算画面（ROI 轻量检测未刷新 SoM 标注）："
                "若看到右上角「跳过」可直接 ui_act(tap [1184, 53])，或先调用 ui_observe 获取最新按钮编号再操作，切勿复用战前旧 mark_id。"
            )
        elif stop_reason == "skill_ready":
            hint = f"检测到格位 {ready_after} 技能已就绪，请立即调用 battle_skill 释放技能！"
        elif stop_reason in ("hp_dropped", "operator_down_or_retreated"):
            hint = (
                "紧急告警：检测到漏怪掉血或干员减员，战斗已自动暂停！请立刻根据最新战局补充/替换干员"
                "或开启技能稳住防线。"
            )
        elif stop_reason == "deployable_hand_changed":
            hint = (
                "检测到新的可部署干员机会（费用达标/再部署冷却结束/新卡加入手牌），战斗已自动暂停！"
                "请结合最新 hand 决定是否立即调用 battle_deploy；若要跳过低费卡专心攒大费或一路挂机收尾，"
                "请传入 wake_on_deployable_change=false。"
            )
            if ready_after:
                hint = f"{hint} 【技能就绪】格位 {ready_after} 干员技能已就绪，请调用 battle_skill 释放！"
        elif stop_reason == "stopped":
            hint = "战斗盯盘收到停止信号并已安全中断。"
        elif hud.sub_state == BattleSubState.FREE_COMBAT:
            hint = (
                "等待结束（自由战斗态，手牌与网格已刷新）：若还要继续下干员请直接调用 battle_deploy；"
                "若阵型已齐备进入收尾，请调用 battle_wait(stage_code, until_end=true, max_seconds=150) "
                "挂 2X 一路盯到结算或异常再停。"
            )
            if ready_after:
                hint = f"{hint} 【技能就绪】格位 {ready_after} 干员技能已就绪，请调用 battle_skill 释放！"
        else:
            hint = ""
        result_data = {
            "stage_code": geom.stage_code,
            "stop_reason": stop_reason,
            "sub_state": hud.sub_state.value,
            "hud": hud.model_dump(),
            "speed_2x": hud.speed_2x,
            "until_end": until_end,
            "wake_on_deployable_change": watch_deployable,
            "hp_before": start_hp,
            "hp_after": hud.hp,
            "elapsed_s": round(waited, 2),
            "deployed": dict(self._deployed),
            "verified_deploy_count": self._verified_deploy_count,
            "hand": [s.model_dump() for s in hand],
            "deployable_slots": [s.slot for s in hand if s.deployable],
            "auto_skills_triggered": auto_skills_triggered,
            "ready_skill_tiles": ready_after,
        }
        if stop_reason == "device_disconnected":
            return _err(
                ErrorCode.DEVICE_DISCONNECTED,
                "战斗盯盘期间无法获取设备画面（设备已断开）",
                t0,
                data=result_data,
                hint="请检查 ADB 连接后重试。",
                image_b64=_encode_b64(jpeg),
            )
        return ToolResult(
            ok=True, code=ErrorCode.OK,
            data=result_data,
            hint=hint, latency_ms=_elapsed_ms(t0), image_b64=_encode_b64(jpeg),
        )

    def battle_export_copilot(self, stage_code: str, name: str = "") -> ToolResult:
        """Distill verified battle trace into valid MAA Copilot JSON (strict gate)."""
        t0 = time.perf_counter()
        if not isinstance(stage_code, str) or not stage_code.strip():
            return _err(ErrorCode.BAD_ARGS, "请提供有效的关卡代号 stage_code", t0)

        meta = self.gamedata.lookup_stage(stage_code.strip()) or {}
        canonical_code = str(meta.get("code") or self.gamedata.resolve_stage_code(stage_code.strip()) or stage_code.strip())
        stage_name = str(meta.get("stage_id") or self._stage_id or canonical_code)

        if self._stage_code and self._stage_code != canonical_code:
            return _err(ErrorCode.VERIFICATION_FAILED, f"当前战斗会话为 {self._stage_code}，与请求导出的关卡 {canonical_code} 不一致", t0)
        if self._outcome != BattleSubState.VICTORY:
            return _err(
                ErrorCode.VERIFICATION_FAILED, f"仅允许在验证胜利后导出作业（当前结果：{self._outcome.value}）", t0,
                hint="必须通关胜利且包含至少 1 次物理验证部署才能导出本地 MAA 作业。",
            )
        if self._verified_deploy_count < 1:
            return _err(
                ErrorCode.VERIFICATION_FAILED, "拒绝导出：本次作战物理验证部署次数为 0（禁止导出空/仅 SpeedUp 作业）", t0,
                hint="至少需要 1 次经过物理验证的干员部署才能导出有效 MAA 作业。",
            )

        oper_names = list(dict.fromkeys(
            str(a.get("name", "")).strip() for a in self._verified_actions if a.get("type") == "Deploy" and str(a.get("name", "")).strip()
        ))
        title = name.strip() or f"Dafeiyu v3 {canonical_code} 自主通关作业"
        payload: dict[str, Any] = {
            "stage_name": stage_name,
            "opers": [{"name": op, "skill": 1, "skill_usage": 0} for op in oper_names],
            "groups": [],
            "actions": [dict(a) for a in self._verified_actions],
            "doc": {"title": title, "details": f"Auto-distilled verified run ({self._verified_deploy_count} verified deploys)"},
            "minimum_required": "v4.0.0",
        }
        saved_path = self.memory.save_copilot(canonical_code, title, payload)
        return ToolResult(
            ok=True, code=ErrorCode.OK,
            data={"stage_code": canonical_code, "stage_name": stage_name, "path": saved_path,
                  "verified_deploy_count": self._verified_deploy_count, "copilot": payload},
            latency_ms=_elapsed_ms(t0),
        )

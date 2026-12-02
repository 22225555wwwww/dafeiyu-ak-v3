"""Deterministic ROI account telemetry reader with frame-seq two-frame consensus.

Reads Doctor Level, Sanity ``cur/max``, LMD, Orundum, and Originite exclusively from tight
1280x720 page-specific ROIs with strict grammar parsers:
- NEVER reuses BattleHUD number stripping (prevents ``245/161 -> 245161`` or ``2.0万 -> 20``).
- Assigns page confidence by visual stability (``DEPOT``/``SHOP`` dark bar > ``TERMINAL_MAIN`` > ``HOME``).
- Rejects dark modals and spotlight tutorials.
- Requires two independent physical frames (``seq2 > seq1`` via ``bypass_throttle=True, max_age=0.0``)
  with identical parsed readings before committing to ``AccountLedgerService`` OUTSIDE transactions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import re
import time
from typing import Any
import unicodedata

import cv2
import numpy as np

from ak_v3.contracts import SCREEN_HEIGHT, SCREEN_WIDTH
from ak_v3.perception.spotlight import analyze_frame_lighting

# Standard 1280x720 Arknights UI resource bar ROIs (x1, y1, x2, y2).
_TOP_RESOURCE_ROIS: dict[str, dict[str, tuple[int, int, int, int]]] = {
    "DEPOT": {
        "lmd": (720, 12, 875, 58),
        "orundum": (880, 12, 1045, 58),
        "originite": (1060, 12, 1215, 58),
    },
    "SHOP": {
        "lmd": (720, 12, 875, 58),
        "orundum": (880, 12, 1045, 58),
        "originite": (1060, 12, 1215, 58),
    },
    "TERMINAL_MAIN": {
        "sanity": (845, 14, 1045, 62),
        "lmd": (660, 14, 835, 62),
    },
    "HOME": {
        "doctor_level": (50, 265, 175, 370),
        "uid": (25, 405, 225, 448),
        "sanity_cur": (745, 130, 895, 228),
        "sanity_max": (735, 222, 900, 275),
        "current_main_stage": (895, 222, 1110, 275),
        "lmd": (700, 42, 875, 115),
        "orundum": (905, 28, 1055, 92),
    },
}

_SCENE_CONFIDENCE: dict[str, float] = {
    "DEPOT": 0.95,
    "SHOP": 0.95,
    "TERMINAL_MAIN": 0.90,
    "HOME": 0.82,
}

_SANITY_RATIO_RE = re.compile(r"(?:^|\D)(\d{1,3})\s*[/／]\s*(\d{2,3})(?:\D|$)")
_SANITY_CUR_RE = re.compile(r"^\s*(\d{1,4})\s*$")
_SANITY_MAX_PILL_RE = re.compile(r"[/／]\s*(\d{2,3})(?:\D|$)")
_DOCTOR_UID_RE = re.compile(r"ID[:：.\s]*(\d{6,12})", re.IGNORECASE)
_HOME_STAGE_RE = re.compile(r"(?<![A-Za-z0-9])(TR-\d+|(?:JT|R|M|H|S)?\d+-\d+)(?![A-Za-z0-9-])", re.IGNORECASE)
_CURRENCY_WAN_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*万\s*\+?\s*$")
_CURRENCY_INT_RE = re.compile(r"^\s*([0-9][0-9,\s]{0,12})\s*\+?\s*$")
_DOCTOR_LV_RE = re.compile(r"(?:(?:LV\.?\s*|等级\s*)(\d{1,3})\b|\b(\d{1,3})\s*LV\.?\b)", re.IGNORECASE)


def parse_sanity_ratio(text: str) -> tuple[int, int] | None:
    """Strictly parse ``cur/max`` sanity ratio; NEVER concatenates ``245/161`` into ``245161``."""
    clean = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not clean:
        return None
    m = _SANITY_RATIO_RE.search(clean)
    if not m:
        return None
    cur = int(m.group(1))
    mx = int(m.group(2))
    if not (0 <= cur <= 9999 and 10 <= mx <= 999):
        return None
    return cur, mx


def parse_sanity_cur(text: str) -> int | None:
    """Strictly parse standalone current sanity integer on HOME (returns None on slash strings)."""
    clean = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not clean or "/" in clean or "／" in clean:
        return None
    m = _SANITY_CUR_RE.match(clean)
    if not m:
        return None
    val = int(m.group(1))
    return val if 0 <= val <= 9999 else None


def parse_sanity_max_pill(text: str) -> int | None:
    """Strictly parse HOME sanity max pill such as ``理智/161`` or ``/86``."""
    clean = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not clean:
        return None
    m = _SANITY_MAX_PILL_RE.search(clean)
    if not m:
        return None
    mx = int(m.group(1))
    return mx if 10 <= mx <= 999 else None


def parse_doctor_uid(text: str) -> str | None:
    """Extract numeric Doctor UID from OCR banner text such as ``DESID:100200300``."""
    clean = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not clean:
        return None
    m = _DOCTOR_UID_RE.search(clean)
    return str(m.group(1)) if m else None


def parse_home_main_stage(text: str) -> str | None:
    """Extract playable main/tutorial stage code from HOME banner (e.g. ``当前 TR-10小队防御 -> TR-10``)."""
    clean = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not clean:
        return None
    m = _HOME_STAGE_RE.search(clean)
    return str(m.group(1)).upper() if m else None


def parse_currency_amount(text: str) -> int | None:
    """Strictly parse LMD/orundum/originite strings including ``2.0万 -> 20000`` and ``3160+``."""
    clean = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not clean:
        return None
    m_wan = _CURRENCY_WAN_RE.match(clean)
    if m_wan:
        try:
            val = float(m_wan.group(1)) * 10000.0
            return int(round(val))
        except ValueError:
            return None
    m_int = _CURRENCY_INT_RE.match(clean)
    if m_int:
        digits = re.sub(r"[,\s]+", "", m_int.group(1))
        if digits.isdigit():
            return int(digits)
    return None


def parse_doctor_level(text: str) -> int | None:
    """Strictly parse doctor level within Arknights valid ``1..120`` range."""
    clean = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not clean:
        return None
    m = _DOCTOR_LV_RE.search(clean)
    if m:
        raw_num = m.group(1) or m.group(2)
        if raw_num is not None:
            lv = int(raw_num)
            return lv if 1 <= lv <= 120 else None
    if clean.isdigit():
        lv = int(clean)
        return lv if 1 <= lv <= 120 else None
    return None


@dataclass(frozen=True, slots=True)
class AccountTelemetryReading:
    scene: str
    confidence: float
    frame_seq: int
    fields: dict[str, int] = field(default_factory=dict)
    rejected_reason: str = ""
    account_fingerprint: str = ""
    current_main_stage: str = ""


class AccountHUDReader:
    """Reads and validates top-bar account telemetry across HOME/TERMINAL/DEPOT/SHOP."""

    def __init__(self, ocr_engine: Any = None, *, sleep_fn: Callable[[float], None] = time.sleep) -> None:
        self.ocr = ocr_engine
        self._sleep = sleep_fn

    def _ocr_roi_text(self, frame_720: np.ndarray, roi: tuple[int, int, int, int]) -> tuple[str, float]:
        if self.ocr is None:
            return "", 0.0
        det_fn = getattr(self.ocr, "detect_and_recognize", None)
        if callable(det_fn) and getattr(self.ocr, "ready", True) is not False:
            items = det_fn(frame_720, max_boxes=8, min_score=0.45, roi=roi)
            if isinstance(items, list):
                valid = [
                    it
                    for it in items
                    if isinstance(it, dict) and str(it.get("text") or "").strip()
                ]
                if not valid:
                    return "", 0.0
                joined = " ".join(str(it["text"]).strip() for it in valid)
                min_conf = min(float(it.get("confidence", 0.0) or 0.0) for it in valid)
                return joined, min_conf
        x1, y1, x2, y2 = roi
        patch = frame_720[y1:y2, x1:x2]
        if patch.size == 0:
            return "", 0.0
        rec_fn = getattr(self.ocr, "recognize_crop", None) or getattr(self.ocr, "ocr_patch", None)
        if callable(rec_fn):
            res = rec_fn(patch)
            if isinstance(res, tuple) and len(res) >= 2:
                return str(res[0] or ""), float(res[1] or 0.0)
            if isinstance(res, dict):
                return str(res.get("text") or ""), float(res.get("confidence") or 0.0)
            return str(res or ""), 0.85
        read_fn = getattr(self.ocr, "read_rois", None)
        if callable(read_fn):
            res_map = read_fn(frame_720, {"target": roi})
            if isinstance(res_map, dict) and "target" in res_map:
                entry = res_map["target"]
                if isinstance(entry, tuple):
                    return str(entry[0] or ""), float(entry[1] or 0.0)
                return str(entry or ""), 0.85
        return "", 0.0

    def read_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        scene: str,
        frame_seq: int,
    ) -> AccountTelemetryReading:
        norm_scene = str(scene or "").strip().upper()
        rois = _TOP_RESOURCE_ROIS.get(norm_scene)
        if not rois:
            return AccountTelemetryReading(
                scene=norm_scene,
                confidence=0.0,
                frame_seq=frame_seq,
                rejected_reason=f"unsupported_scene:{norm_scene}",
            )

        if frame_bgr.ndim < 2 or frame_bgr.shape[0] <= 0 or frame_bgr.shape[1] <= 0:
            return AccountTelemetryReading(norm_scene, 0.0, frame_seq, rejected_reason="empty_frame")

        frame_720 = (
            cv2.resize(frame_bgr, (SCREEN_WIDTH, SCREEN_HEIGHT), interpolation=cv2.INTER_AREA)
            if frame_bgr.shape[:2] != (SCREEN_HEIGHT, SCREEN_WIDTH)
            else frame_bgr
        )
        lighting_stats, _ = analyze_frame_lighting(frame_720)
        if lighting_stats.is_dark_modal or lighting_stats.is_black_loading:
            return AccountTelemetryReading(
                scene=norm_scene,
                confidence=0.0,
                frame_seq=frame_seq,
                rejected_reason="dark_modal_or_spotlight",
            )

        parsed: dict[str, int] = {}
        min_conf = _SCENE_CONFIDENCE.get(norm_scene, 0.8)
        fingerprint = ""
        home_stage = ""

        for key, roi in rois.items():
            text, ocr_conf = self._ocr_roi_text(frame_720, roi)
            if not text or ocr_conf < 0.55:
                continue
            if key == "uid":
                uid = parse_doctor_uid(text)
                if uid:
                    fingerprint = uid
                continue
            if key == "current_main_stage":
                stg = parse_home_main_stage(text)
                if stg:
                    home_stage = stg
                    min_conf = min(min_conf, ocr_conf)
                continue
            min_conf = min(min_conf, ocr_conf)
            if key == "sanity":
                pair = parse_sanity_ratio(text)
                if pair is not None:
                    parsed["sanity_cur"], parsed["sanity_max"] = pair
            elif key == "sanity_cur":
                cur_val = parse_sanity_cur(text)
                if cur_val is not None:
                    parsed["sanity_cur"] = cur_val
                else:
                    pair = parse_sanity_ratio(text)
                    if pair is not None:
                        parsed["sanity_cur"], parsed["sanity_max"] = pair
            elif key == "sanity_max":
                max_val = parse_sanity_max_pill(text)
                if max_val is not None:
                    parsed["sanity_max"] = max_val
                else:
                    pair = parse_sanity_ratio(text)
                    if pair is not None:
                        parsed["sanity_cur"], parsed["sanity_max"] = pair
            elif key == "doctor_level":
                lv = parse_doctor_level(text)
                if lv is not None:
                    parsed["doctor_level"] = lv
            elif key in ("lmd", "orundum", "originite"):
                amt = parse_currency_amount(text)
                if amt is not None:
                    parsed[key] = amt

        if not parsed and not home_stage:
            return AccountTelemetryReading(
                scene=norm_scene,
                confidence=0.0,
                frame_seq=frame_seq,
                rejected_reason="no_valid_fields_parsed",
                account_fingerprint=fingerprint,
            )
        return AccountTelemetryReading(
            scene=norm_scene,
            confidence=min_conf,
            frame_seq=frame_seq,
            fields=parsed,
            account_fingerprint=fingerprint,
            current_main_stage=home_stage,
        )

    def capture_consensus_telemetry(
        self,
        controller: Any,
        ledger: Any,
        *,
        scene: str,
        interval_s: float = 0.3,
    ) -> dict[str, Any]:
        """Capture two independent frames (``seq2 > seq1``), verify match, and commit outside IO lock."""
        seq_cap = getattr(controller, "screencap_bgr_with_seq", None)
        if not callable(seq_cap):
            return {"ok": False, "error": "controller lacks screencap_bgr_with_seq"}

        epoch, op_seq = ledger.begin_device_op()

        f1, seq1, _ = seq_cap(max_age=0.0, allow_stale=False, bypass_throttle=True)
        if f1 is None:
            return {"ok": False, "error": "first frame unavailable"}
        r1 = self.read_frame(f1, scene=scene, frame_seq=seq1)
        if r1.rejected_reason or (not r1.fields and not r1.current_main_stage):
            return {"ok": False, "error": f"frame1 rejected: {r1.rejected_reason or 'empty'}"}

        if interval_s > 0:
            self._sleep(interval_s)

        f2, seq2, _ = seq_cap(max_age=0.0, allow_stale=False, bypass_throttle=True)
        if f2 is None:
            return {"ok": False, "error": "second frame unavailable"}
        if seq2 <= seq1:
            return {"ok": False, "error": f"stale/cached duplicate frame rejected (seq1={seq1}, seq2={seq2})"}

        r2 = self.read_frame(f2, scene=scene, frame_seq=seq2)
        if r2.rejected_reason or (not r2.fields and not r2.current_main_stage):
            return {"ok": False, "error": f"frame2 rejected: {r2.rejected_reason or 'empty'}"}

        agreed = {
            k: v
            for k, v in r2.fields.items()
            if k in r1.fields and r1.fields[k] == v
        }
        agreed_stage = (
            r2.current_main_stage
            if (r1.current_main_stage and r1.current_main_stage == r2.current_main_stage)
            else ""
        )
        if not agreed and not agreed_stage:
            return {"ok": False, "error": f"two-frame consensus mismatch: {r1.fields} vs {r2.fields}"}

        src = f"hud_roi:{r2.scene.lower()}"
        conf = min(r1.confidence, r2.confidence)
        res: dict[str, Any] = {"ok": True}
        if agreed or not agreed_stage:
            res = ledger.commit_telemetry(
                doctor_level=agreed.get("doctor_level"),
                sanity_cur=agreed.get("sanity_cur"),
                sanity_max=agreed.get("sanity_max"),
                lmd=agreed.get("lmd"),
                orundum=agreed.get("orundum"),
                originite=agreed.get("originite"),
                source=src,
                confidence=conf,
                frame_seq=seq2,
                account_epoch=epoch,
                device_op_seq=op_seq,
            )

        if agreed_stage:
            reconcile_fn = getattr(ledger, "reconcile_main_stage", None)
            if callable(reconcile_fn):
                rec_res = reconcile_fn(
                    agreed_stage,
                    source=src,
                    confidence=conf,
                    frame_seq=seq2,
                    account_epoch=epoch,
                    device_op_seq=op_seq,
                    reason="home_hud_consensus",
                )
                res = dict(res)
                if rec_res.get("ok"):
                    res["ok"] = True
                    res["reconciled_stage"] = rec_res.get("current_main_stage", agreed_stage)
                    res["retracted_stages"] = list(rec_res.get("retracted_stages") or [])
                    if "revision" in rec_res:
                        res["revision"] = rec_res["revision"]
            else:
                res = ledger.commit_telemetry(
                    current_main_stage=agreed_stage,
                    source=src,
                    confidence=conf,
                    frame_seq=seq2,
                    account_epoch=epoch,
                    device_op_seq=op_seq,
                )

        if (
            res.get("ok")
            and r1.account_fingerprint
            and r1.account_fingerprint == r2.account_fingerprint
            and callable(getattr(ledger, "ensure_account_fingerprint", None))
        ):
            fp_res = ledger.ensure_account_fingerprint(
                r2.account_fingerprint,
                source=src,
            )
            res = dict(res)
            res["account_fingerprint"] = r2.account_fingerprint
            res["fingerprint_status"] = fp_res.get("status", "")
        return res

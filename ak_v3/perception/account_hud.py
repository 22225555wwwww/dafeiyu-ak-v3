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
import logging
import re
import threading
import time
from typing import Any
import unicodedata

import cv2
import numpy as np

from ak_v3.contracts import SCREEN_HEIGHT, SCREEN_WIDTH
from ak_v3.perception.spotlight import analyze_frame_lighting

logger = logging.getLogger(__name__)

# Tighter inner digit sub-ROI inside HOME circular Doctor Level badge (excludes left background arch & "LV").
_HOME_DOCTOR_LV_INNER_ROI: tuple[int, int, int, int] = (72, 282, 152, 338)
_STAGE_DETAIL_HEADER_X_MIN = 720
_STAGE_DETAIL_HEADER_Y_MAX = 260
_STAGE_CODE_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9\-])(PR-[A-D]-[12]|TR-(?:S-)?\d{1,2}|[A-Z]{1,4}\d{0,2}-[A-Z]{0,3}\d{1,2}|\d{1,2}-\d{1,2})(?![A-Za-z0-9\-])",
    re.IGNORECASE,
)
_STAGE_DETAIL_UNCLAIMED_3STAR_RE = re.compile(r"(?:三星获得|3星获得)")
_STAGE_DETAIL_LOCKED_TOKENS: tuple[str, ...] = ("未解锁", "锁定", "无法使用代理")

# Standard 1280x720 Arknights UI resource bar ROIs (x1, y1, x2, y2).
_TOP_RESOURCE_ROIS: dict[str, dict[str, tuple[int, int, int, int]]] = {
    "DEPOT": {
        "lmd": (720, 12, 875, 58),
        "orundum": (880, 12, 1045, 58),
        "originite": (1060, 12, 1215, 58),
    },
    "GACHA_SHOP": {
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
    "GACHA_SHOP": 0.95,
    "SHOP": 0.95,
    "TERMINAL_MAIN": 0.90,
    "HOME": 0.82,
}

_SANITY_RATIO_RE = re.compile(r"(?:^|\D)(\d{1,4})\s*[/／]\s*(\d{2,3})(?:\D|$)")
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
    # Tolerate OCR ring noise around a single unambiguous level integer (e.g. "L V 6" or "6 ."),
    # while rejecting ratios ("6/166"), timestamps ("14:06"), or multi-number strings ("6 12").
    if not any(sep in clean for sep in ("/", "／", ":", "：", "-", ".")):
        nums = re.findall(r"\d+", clean)
        if len(nums) == 1:
            lv = int(nums[0])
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
    missing_fields: tuple[str, ...] = ()


class AccountHUDReader:
    """Reads and validates top-bar account telemetry across HOME/TERMINAL/DEPOT/SHOP."""

    def __init__(self, ocr_engine: Any = None, *, sleep_fn: Callable[[float], None] = time.sleep) -> None:
        self.ocr = ocr_engine
        self._sleep = sleep_fn
        self._passive_lock = threading.Lock()
        self._last_passive_at: dict[str, float] = {}
        self._last_passive_stage: str = ""

    def _recognize_patch_direct(
        self,
        frame_720: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        is_number: bool = False,
    ) -> tuple[str, float]:
        if self.ocr is None:
            return "", 0.0
        x1, y1, x2, y2 = roi
        patch = frame_720[y1:y2, x1:x2]
        if patch.size == 0:
            return "", 0.0
        rec_fn = getattr(self.ocr, "recognize_crop", None) or getattr(self.ocr, "ocr_patch", None)
        if not callable(rec_fn):
            return "", 0.0
        try:
            res = rec_fn(patch, is_number=is_number) if is_number else rec_fn(patch)
        except TypeError:
            res = rec_fn(patch)
        if isinstance(res, tuple) and len(res) >= 2:
            return str(res[0] or ""), float(res[1] or 0.0)
        if isinstance(res, dict):
            return str(res.get("text") or ""), float(res.get("confidence") or 0.0)
        return str(res or ""), 0.85

    def _iter_roi_candidates(
        self,
        frame_720: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        key: str = "",
    ):
        """Lazily yield ordered ``(text, confidence)`` candidates; stops calling fallback OCR once parsed."""
        if self.ocr is None:
            return
        yielded_any = False
        det_fn = getattr(self.ocr, "detect_and_recognize", None)
        if callable(det_fn) and getattr(self.ocr, "ready", True) is not False:
            items = det_fn(frame_720, max_boxes=8, min_score=0.45, roi=roi)
            if isinstance(items, list):
                valid = [
                    (str(it["text"]).strip(), float(it.get("confidence", 0.0) or 0.0))
                    for it in items
                    if isinstance(it, dict) and str(it.get("text") or "").strip()
                ]
                strong = [(t, c) for t, c in valid if c >= 0.55]
                if strong:
                    joined = " ".join(t for t, _ in strong)
                    min_c = min(c for _, c in strong)
                    yielded_any = True
                    yield (joined, min_c)
                    if len(strong) > 1:
                        for t, c in sorted(strong, key=lambda pair: pair[1], reverse=True):
                            yield (t, c)
                elif valid:
                    yielded_any = True
                    yield (" ".join(t for t, _ in valid), min(c for _, c in valid))

        # Lazy direct-crop fallback: only runs if DBNet returned nothing parseable.
        # For doctor_level, use ONLY the tight inner digit ROI (72,282,152,338) so the Rhodes Island
        # arch stripe on the left of (50,265,175,370) is NEVER misread as a leading "1" (e.g. "6" -> "16").
        if key == "doctor_level":
            t, c = self._recognize_patch_direct(frame_720, _HOME_DOCTOR_LV_INNER_ROI, is_number=True)
            if t:
                yielded_any = True
                yield (t, c)
        else:
            is_num_key = key == "sanity_cur"
            t, c = self._recognize_patch_direct(frame_720, roi, is_number=is_num_key)
            if t:
                yielded_any = True
                yield (t, c)

        if not yielded_any:
            read_fn = getattr(self.ocr, "read_rois", None)
            if callable(read_fn):
                res_map = read_fn(frame_720, {"target": roi})
                if isinstance(res_map, dict) and "target" in res_map:
                    entry = res_map["target"]
                    if isinstance(entry, tuple):
                        t, c = str(entry[0] or ""), float(entry[1] or 0.0)
                    else:
                        t, c = str(entry or ""), 0.85
                    if t:
                        yield (t, c)

    def _ocr_roi_text(self, frame_720: np.ndarray, roi: tuple[int, int, int, int]) -> tuple[str, float]:
        for cand in self._iter_roi_candidates(frame_720, roi):
            return cand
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
        missing_fields: list[str] = []

        for key, roi in rois.items():
            matched = False
            for text, ocr_conf in self._iter_roi_candidates(frame_720, roi, key=key):
                if not text or ocr_conf < 0.55:
                    continue
                if key == "uid":
                    uid = parse_doctor_uid(text)
                    if uid:
                        fingerprint = uid
                        matched = True
                        break
                    continue
                if key == "current_main_stage":
                    stg = parse_home_main_stage(text)
                    if stg:
                        home_stage = stg
                        min_conf = min(min_conf, ocr_conf)
                        matched = True
                        break
                    continue
                if key == "sanity":
                    pair = parse_sanity_ratio(text)
                    if pair is not None:
                        parsed["sanity_cur"], parsed["sanity_max"] = pair
                        min_conf = min(min_conf, ocr_conf)
                        matched = True
                        break
                elif key == "sanity_cur":
                    cur_val = parse_sanity_cur(text)
                    if cur_val is not None:
                        parsed["sanity_cur"] = cur_val
                        min_conf = min(min_conf, ocr_conf)
                        matched = True
                        break
                    pair = parse_sanity_ratio(text)
                    if pair is not None:
                        parsed["sanity_cur"], parsed["sanity_max"] = pair
                        min_conf = min(min_conf, ocr_conf)
                        matched = True
                        break
                elif key == "sanity_max":
                    max_val = parse_sanity_max_pill(text)
                    if max_val is not None:
                        parsed["sanity_max"] = max_val
                        min_conf = min(min_conf, ocr_conf)
                        matched = True
                        break
                    pair = parse_sanity_ratio(text)
                    if pair is not None:
                        parsed["sanity_cur"], parsed["sanity_max"] = pair
                        min_conf = min(min_conf, ocr_conf)
                        matched = True
                        break
                elif key == "doctor_level":
                    lv = parse_doctor_level(text)
                    if lv is not None:
                        parsed["doctor_level"] = lv
                        min_conf = min(min_conf, ocr_conf)
                        matched = True
                        break
                elif key in ("lmd", "orundum", "originite"):
                    amt = parse_currency_amount(text)
                    if amt is not None:
                        parsed[key] = amt
                        min_conf = min(min_conf, ocr_conf)
                        matched = True
                        break
            if not matched and key != "uid":
                missing_fields.append(key)

        if not parsed and not home_stage:
            return AccountTelemetryReading(
                scene=norm_scene,
                confidence=0.0,
                frame_seq=frame_seq,
                rejected_reason="no_valid_fields_parsed",
                account_fingerprint=fingerprint,
                missing_fields=tuple(missing_fields),
            )
        return AccountTelemetryReading(
            scene=norm_scene,
            confidence=min_conf,
            frame_seq=frame_seq,
            fields=parsed,
            account_fingerprint=fingerprint,
            current_main_stage=home_stage,
            missing_fields=tuple(missing_fields),
        )

    def passive_harvest(
        self,
        frame_bgr: np.ndarray,
        *,
        scene: str,
        ledger: Any,
        frame_seq: int = 0,
        min_interval_s: float = 3.0,
        scene_confidence: float | None = None,
    ) -> dict[str, Any] | None:
        """Zero-cost throttled telemetry harvest whenever perception sees HOME/TERMINAL/DEPOT/GACHA_SHOP."""
        norm_scene = str(scene or "").strip().upper()
        if ledger is None or norm_scene not in _TOP_RESOURCE_ROIS:
            return None
        if scene_confidence is not None and float(scene_confidence) < 0.65:
            return None
        now_m = time.monotonic()
        with self._passive_lock:
            last_t = self._last_passive_at.get(norm_scene, 0.0)
            if min_interval_s > 0 and (now_m - last_t) < min_interval_s:
                return None
            self._last_passive_at[norm_scene] = now_m

        reading = self.read_frame(frame_bgr, scene=norm_scene, frame_seq=frame_seq)
        if reading.rejected_reason or (not reading.fields and not reading.current_main_stage):
            return None

        src = f"passive_hud:{norm_scene.lower()}"
        conf = min(0.85, float(reading.confidence or 0.75))
        out: dict[str, Any] = {"ok": True, "scene": norm_scene, "source": src}
        if reading.fields:
            res = ledger.commit_telemetry(
                doctor_level=reading.fields.get("doctor_level"),
                sanity_cur=reading.fields.get("sanity_cur"),
                sanity_max=reading.fields.get("sanity_max"),
                lmd=reading.fields.get("lmd"),
                orundum=reading.fields.get("orundum"),
                originite=reading.fields.get("originite"),
                source=src,
                confidence=conf,
                frame_seq=frame_seq,
            )
            out.update(res)

        if reading.current_main_stage and norm_scene == "HOME":
            reconcile_stage = ""
            with self._passive_lock:
                if self._last_passive_stage == reading.current_main_stage:
                    reconcile_stage = reading.current_main_stage
                else:
                    self._last_passive_stage = reading.current_main_stage
            if reconcile_stage:
                reconcile_fn = getattr(ledger, "reconcile_main_stage", None)
                if callable(reconcile_fn):
                    rec_res = reconcile_fn(
                        reconcile_stage,
                        source=src,
                        confidence=conf,
                        frame_seq=frame_seq,
                        reason="passive_home_two_frame_consensus",
                    )
                    if rec_res.get("ok"):
                        out["reconciled_stage"] = rec_res.get("current_main_stage", reconcile_stage)
                    else:
                        out["reconcile_error"] = str(rec_res.get("error") or "")

        if reading.account_fingerprint and callable(getattr(ledger, "ensure_account_fingerprint", None)):
            try:
                ledger.ensure_account_fingerprint(reading.account_fingerprint, source=src)
            except Exception:
                pass
        return out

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
        disagreed = sorted(
            k for k in (set(r1.fields) | set(r2.fields))
            if k not in agreed
        )
        missing = sorted(set(r1.missing_fields) & set(r2.missing_fields))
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

        res = dict(res)
        if disagreed:
            res["disagreed_fields"] = disagreed
            logger.warning("AccountHUDReader(%s) two-frame disagreement on fields: %s", r2.scene, disagreed)
        if missing:
            res["missing_fields"] = missing
            if "doctor_level" in missing and r2.scene == "HOME":
                logger.warning("AccountHUDReader(HOME) failed to parse doctor_level on both frames")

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
                if rec_res.get("ok"):
                    res["ok"] = True
                    res["reconciled_stage"] = rec_res.get("current_main_stage", agreed_stage)
                    res["retracted_stages"] = list(rec_res.get("retracted_stages") or [])
                    if "revision" in rec_res:
                        res["revision"] = rec_res["revision"]
                else:
                    rec_err = str(rec_res.get("error") or "reconcile_main_stage rejected")
                    res["reconcile_error"] = rec_err
                    logger.warning("AccountHUDReader(%s) reconcile_main_stage(%r) failed: %s", r2.scene, agreed_stage, rec_err)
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


def harvest_stage_detail_auto_deploy(
    obs: Any,
    *,
    gamedata: Any,
    ledger: Any,
    expected_stage: str = "",
) -> dict[str, Any] | None:
    """Passively record 3★ clear (and auto-deploy when proxy is unlocked) from ``STAGE_DETAIL``."""
    if obs is None or gamedata is None or ledger is None:
        return None
    if str(getattr(obs, "scene", "") or "").strip().upper() != "STAGE_DETAIL":
        return None
    scene_conf = getattr(obs, "scene_confidence", None)
    if scene_conf is not None and float(scene_conf) < 0.65:
        return None
    sig = getattr(obs, "signature", None)
    if getattr(sig, "is_dark_modal", False) or getattr(obs, "has_spotlight", False):
        return None

    ocr_lines = [str(ln or "").strip() for ln in (getattr(obs, "ocr_lines", ()) or ()) if str(ln or "").strip()]
    ocr_blob = " ".join(ocr_lines)
    marks = list(getattr(obs, "marks", ()) or ())

    proxy_locked = any(tok in ocr_blob for tok in _STAGE_DETAIL_LOCKED_TOKENS)
    # In Arknights STAGE_DETAIL, 「三星获得」 under the reward Originite icon means 3★ clear reward
    # is NOT YET CLAIMED (the stage is NOT 3★ cleared). Once truly 3★ cleared, this text disappears.
    has_unclaimed_3star = bool(_STAGE_DETAIL_UNCLAIMED_3STAR_RE.search(ocr_blob)) and ("已获得" not in ocr_blob)
    has_proxy_on = (
        not proxy_locked
        and not has_unclaimed_3star
        and any(
            str(getattr(m, "ui_class", "") or "") == "proxy_checkbox_on"
            and float(getattr(m, "confidence", 0.0) or 0.0) >= 0.72
            and not bool(getattr(m, "dimmed", False))
            for m in marks
        )
    )
    if not has_proxy_on and not has_unclaimed_3star:
        return None

    lookup_fn = getattr(gamedata, "lookup_stage", None)
    if not callable(lookup_fn):
        return None

    def _valid_stage_code(token: str) -> str:
        row = lookup_fn(str(token or "").strip().upper())
        if isinstance(row, dict) and row.get("code") and not row.get("is_story_only") and not row.get("is_tutorial"):
            return str(row["code"])
        return ""

    stage_code = ""
    for m in marks:
        cx = int(getattr(m, "cx", 0) or 0)
        cy = int(getattr(m, "cy", 999) or 999)
        txt = str(getattr(m, "text", "") or "").strip()
        if not txt or cx < _STAGE_DETAIL_HEADER_X_MIN or cy > _STAGE_DETAIL_HEADER_Y_MAX:
            continue
        match = _STAGE_CODE_TOKEN_RE.search(txt)
        if match:
            stage_code = _valid_stage_code(match.group(1))
            if stage_code:
                break

    if not stage_code and expected_stage:
        stage_code = _valid_stage_code(expected_stage)

    if not stage_code:
        found_codes: list[str] = []
        for ln in ocr_lines:
            for match in _STAGE_CODE_TOKEN_RE.finditer(ln):
                cand = _valid_stage_code(match.group(1))
                if cand and cand not in found_codes:
                    found_codes.append(cand)
        if len(found_codes) == 1:
            stage_code = found_codes[0]

    if not stage_code:
        return None

    try:
        snap = ledger.read_snapshot()
        already_auto = stage_code.upper() in {c.upper() for c in snap.auto_deploy_codes()}
        already_3star = stage_code.upper() in {c.upper() for c in snap.verified_3star_codes()}

        if has_unclaimed_3star:
            if already_3star or already_auto:
                unmarked = False
                if callable(getattr(ledger, "unmark_stage", None)):
                    unmarked = bool(
                        ledger.unmark_stage(stage_code, source="stage_detail_unstar_contradiction")
                    )
                if callable(getattr(ledger, "invalidate_fields", None)):
                    ledger.invalidate_fields(
                        ("current_main_stage",),
                        reason=f"stage_detail_contradiction:{stage_code}",
                    )
                logger.warning(
                    "STAGE_DETAIL(%s) shows unclaimed '三星获得'; retracted contradictory 3★ record (unmarked=%s)",
                    stage_code,
                    unmarked,
                )
                return {
                    "ok": True,
                    "contradiction_detected": True,
                    "unmarked_stage": stage_code,
                    "unmarked": unmarked,
                    "needs_home_reconcile": True,
                }
            return None

        commit_res: dict[str, Any] | None = None
        if not already_auto:
            commit_res = ledger.commit_stage_result(
                stage_code=stage_code,
                victory=True,
                stars=3,
                used_support=False,
                is_drill=False,
                source="stage_detail_auto_deploy",
            )

        advanced_to = ""
        adj_fn = getattr(gamedata, "adjacent_main_stages", None)
        if callable(adj_fn):
            nxt = (adj_fn(stage_code) or {}).get("next")
            if isinstance(nxt, dict) and nxt.get("code"):
                nxt_code = str(nxt["code"])
                nxt_order = int(nxt.get("main_order") or 0)
                stage_row = lookup_fn(stage_code)
                stage_order = int((stage_row or {}).get("main_order") or 0) if isinstance(stage_row, dict) else 0
                cur_stage = str(snap.to_account_snapshot().current_main_stage or "").strip()
                cur_row = lookup_fn(cur_stage) if cur_stage else None
                cur_order = int((cur_row or {}).get("main_order") or 0) if isinstance(cur_row, dict) else 0
                should_advance = bool(
                    nxt_order > 0
                    and (
                        not cur_stage
                        or cur_stage.upper() == stage_code.upper()
                        or (cur_order > 0 and stage_order >= cur_order and nxt_order > cur_order)
                    )
                )
                if should_advance:
                    adv_res = ledger.commit_telemetry(
                        current_main_stage=nxt_code,
                        source="stage_detail_advance",
                        confidence=0.88,
                    )
                    if isinstance(adv_res, dict) and adv_res.get("ok"):
                        advanced_to = nxt_code

        if commit_res is not None:
            if advanced_to and isinstance(commit_res, dict):
                commit_res = {**commit_res, "advanced_main_stage": advanced_to}
            return commit_res
        if advanced_to:
            return {"ok": True, "stage_code": stage_code, "advanced_main_stage": advanced_to}
        return None
    except Exception:
        return None

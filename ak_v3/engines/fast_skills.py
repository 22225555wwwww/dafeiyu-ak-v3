"""Deterministic OpenVINO-driven 0-token operator skills (Stage A Batch 2: A5-2 & A4)."""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Callable

import numpy as np

from ..contracts import ErrorCode, ToolResult
from ..guard import DeviceLockedError

logger = logging.getLogger(__name__)

_QUICK_SQUAD_RE = re.compile(r"快捷编队")
_CLEAR_SQUAD_RE = re.compile(r"清空")
_CONFIRM_RE = re.compile(r"^(?:确认|确定|提升等级)$|确认|确定|提升等级")
_LEVELUP_CONFIRM_RE = re.compile(r"提升等级")
_LEVELUP_ENTRY_RE = re.compile(r"干员培养|EXP")
_FORBIDDEN_SPEND_RE = re.compile(r"(至纯源石|源石|购买|充值)")
_LMD_SHORTAGE_RE = re.compile(r"龙门币不足")
_EXP_SHORTAGE_RE = re.compile(r"(作战记录不足|经验不足|无可用作战记录)")
_LV_CAP_RE = re.compile(r"(?:LV\.?\s*)?(\d{1,2})\s*/\s*(\d{2,3})", re.IGNORECASE)
_LV_SOLO_RE = re.compile(r"LV\.?\s*(\d{1,2})\b", re.IGNORECASE)
_MAX_CAP_RE = re.compile(r"MAX\s*(\d{2,3})", re.IGNORECASE)
_EXP_PROG_RE = re.compile(r"EXP[-:\s]*(\d+)\s*/\s*(\d+)", re.IGNORECASE)
_ZERO_QTY_RE = re.compile(r"^(?:[x×]\s*)?0(?:\s*/\s*0)?$", re.IGNORECASE)
_TRAD_TO_SIMP = str.maketrans("傑蘭亞婭梟龍銀風陳潔凱爾麗藍紅華鈴麥瑪", "杰兰亚娅鸮龙银风陈洁凯尔丽蓝红华铃麦玛")

_FALLBACK_QUICK_SQUAD_XY = (1015, 38)
_FALLBACK_CONFIRM_SQUAD_XY = (1170, 675)
_FALLBACK_LEVELUP_ENTRY_XY = (1055, 140)
_FALLBACK_LEVELUP_CONFIRM_XY = (1172, 604)
_FALLBACK_EXP_SLOTS: tuple[tuple[int, int, int, int], ...] = (
    (56, 538, 158, 646),
    (196, 538, 298, 646),
    (336, 538, 438, 646),
    (476, 538, 578, 646),
)


def _is_slot_depleted(xy: tuple[int, int], depleted: set[tuple[int, int]], *, tol_px: int = 18) -> bool:
    return any(abs(xy[0] - dx) <= tol_px and abs(xy[1] - dy) <= tol_px for dx, dy in depleted)


def _elapsed_ms(t0: float) -> int:
    return max(0, int(round((time.perf_counter() - t0) * 1000.0)))


def _err(
    code: ErrorCode,
    error: str,
    t0: float,
    *,
    data: dict[str, Any] | None = None,
    hint: str = "",
) -> ToolResult:
    return ToolResult(ok=False, code=code, data=data or {}, error=error, hint=hint, latency_ms=_elapsed_ms(t0))


def _ok(data: dict[str, Any], t0: float, *, hint: str = "") -> ToolResult:
    return ToolResult(ok=True, code=ErrorCode.OK, data=data, hint=hint, latency_ms=_elapsed_ms(t0))


def _norm_name(text: str) -> str:
    return re.sub(r"[\s·・\-_'\"`]+", "", str(text or "")).strip()


def _lcs_len(a: str, b: str) -> int:
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for ch_a in a:
        prev = 0
        for j, ch_b in enumerate(b, start=1):
            cur = dp[j]
            if ch_a == ch_b:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def _levenshtein_le1(a: str, b: str) -> bool:
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(1 for ca, cb in zip(a, b) if ca != cb) <= 1
    if la > lb:
        a, b = b, a
    i = j = diffs = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


_VALID_ELITE_CAPS = frozenset({20, 30, 40, 45, 50, 55, 60, 70, 80, 90})


def _parse_level_cap(ocr_lines: list[str]) -> tuple[int | None, int | None]:
    for line in ocr_lines:
        text = str(line or "")
        if "exp" in text.lower():
            continue
        m = _LV_CAP_RE.search(text)
        if m:
            cur, cap = int(m.group(1)), int(m.group(2))
            has_lv = bool(re.search(r"lv", text, re.IGNORECASE))
            if 1 <= cur <= 99 and (cap in _VALID_ELITE_CAPS or (has_lv and 20 <= cap <= 90)):
                return cur, cap
    cur_lv: int | None = None
    for line in ocr_lines:
        m = _LV_SOLO_RE.search(str(line or ""))
        if m:
            cur = int(m.group(1))
            if 1 <= cur <= 99:
                cur_lv = cur
                break
    cap_lv: int | None = None
    if cur_lv is not None:
        for line in ocr_lines:
            mc = _MAX_CAP_RE.search(str(line or ""))
            if mc:
                cap = int(mc.group(1))
                if 20 <= cap <= 90:
                    cap_lv = cap
                    break
    return cur_lv, cap_lv


def _parse_exp_progress(ocr_lines: list[str]) -> tuple[int, int] | None:
    for line in ocr_lines:
        m = _EXP_PROG_RE.search(str(line or ""))
        if m:
            return int(m.group(1)), int(m.group(2))
    joined = " ".join(str(x or "") for x in ocr_lines)
    m = _EXP_PROG_RE.search(joined)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


class FastOperatorSkills:
    """Zero-token deterministic operator management skills driven by OpenVINO + OCR."""

    def __init__(
        self,
        ctrl: Any,
        perception: Any,
        ocr: Any,
        gamedata: Any,
        guard: Any,
        memory: Any,
        device_lock: Any,
        maa_toolkit: Any = None,
        dataset_recorder: Any = None,
        system1_reflex: Any = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.ctrl = ctrl
        self.perception = perception
        self.ocr = ocr
        self.gamedata = gamedata
        self.guard = guard
        self.memory = memory
        self.device_lock = device_lock
        self.maa_toolkit = maa_toolkit
        self.dataset_recorder = dataset_recorder
        self.system1_reflex = system1_reflex
        self._sleep = sleep_fn

    def _tap_locked(self, x: int, y: int) -> bool:
        ix, iy = int(x), int(y)
        try:
            return bool(self.ctrl.tap(ix, iy, acquire_lock=False))
        except TypeError:
            return bool(self.ctrl.tap(ix, iy))

    def _swipe_locked(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 420) -> bool:
        try:
            return bool(
                self.ctrl.swipe(
                    int(x1),
                    int(y1),
                    int(x2),
                    int(y2),
                    duration_ms=int(duration_ms),
                    acquire_lock=False,
                )
            )
        except TypeError:
            return bool(self.ctrl.swipe(int(x1), int(y1), int(x2), int(y2), int(duration_ms)))

    def _observe_frame(self, mode: str = "fast") -> tuple[np.ndarray | None, Any | None]:
        frame = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
        if frame is None:
            return None, None
        obs = self.perception.observe(frame, mode=mode, draw_grid=False)
        return frame, obs

    def _canonical_operator_name(self, name: str) -> str:
        raw = str(name or "").strip()
        if not raw:
            return ""
        lookup = getattr(self.gamedata, "lookup_operator", None)
        if callable(lookup):
            row = lookup(raw)
            if isinstance(row, dict) and row.get("name"):
                return str(row["name"]).strip()
        return raw

    def _find_mark(self, obs: Any, ui_classes: set[str]) -> Any | None:
        if obs is None:
            return None
        matches = [
            m
            for m in getattr(obs, "marks", []) or []
            if str(getattr(m, "ui_class", "") or "") in ui_classes
        ]
        if not matches:
            return None
        return max(matches, key=lambda m: float(getattr(m, "confidence", 0.0) or 0.0))

    def _find_text_mark(self, obs: Any, pattern: re.Pattern[str]) -> Any | None:
        if obs is None:
            return None
        for m in getattr(obs, "marks", []) or []:
            txt = str(getattr(m, "text", "") or "").strip()
            if txt and pattern.search(txt):
                return m
        return None

    def _resolve_xy(
        self,
        obs: Any,
        ui_classes: set[str],
        pattern: re.Pattern[str] | None,
        fallback: tuple[int, int],
    ) -> tuple[int, int]:
        mark = self._find_mark(obs, ui_classes)
        if mark is not None:
            return int(mark.cx), int(mark.cy)
        if pattern is not None:
            tmark = self._find_text_mark(obs, pattern)
            if tmark is not None:
                return int(tmark.cx), int(tmark.cy)
        return fallback

    def _crop_card_name(self, frame: np.ndarray, mark: Any) -> str:
        x1, y1, x2, y2 = [int(v) for v in mark.box]
        fh, fw = frame.shape[:2]
        x1 = max(0, min(fw - 1, x1))
        x2 = max(x1 + 1, min(fw, x2))
        y1 = max(0, min(fh - 1, y1))
        y2 = max(y1 + 1, min(fh, y2))
        h = y2 - y1
        band_y1 = max(y1, y2 - max(22, int(round(0.26 * h))))
        crop = np.ascontiguousarray(frame[band_y1:y2, x1:x2])
        if self.ocr is not None and crop.size > 0:
            try:
                items = self.ocr.detect_and_recognize(crop) or []
            except Exception:
                items = []
            texts = [str(it.get("text") or "").strip() for it in items if str(it.get("text") or "").strip()]
            if texts:
                return " ".join(texts)
        return str(getattr(mark, "text", "") or "").strip()

    def _match_operator_name(self, raw_text: str, targets: list[str]) -> str | None:
        translated = str(raw_text or "").translate(_TRAD_TO_SIMP)
        norm_raw = _norm_name(translated)
        cjk_raw = "".join(re.findall(r"[\u4e00-\u9fff]+", translated))
        tokens = [t for t in (_norm_name(tok) for tok in translated.split()) if t]
        if not norm_raw and not cjk_raw:
            return None
        lookup = getattr(self.gamedata, "lookup_operator", None)
        resolved_raw = ""
        if callable(lookup):
            for probe in (translated, cjk_raw, *tokens):
                if not probe:
                    continue
                row = lookup(probe)
                if isinstance(row, dict) and row.get("name"):
                    resolved_raw = _norm_name(str(row["name"]).translate(_TRAD_TO_SIMP))
                    break

        for tgt in targets:
            norm_tgt = _norm_name(tgt.translate(_TRAD_TO_SIMP))
            if not norm_tgt:
                continue
            if norm_tgt in (norm_raw, cjk_raw, resolved_raw) or norm_tgt in tokens:
                return tgt

        if len(norm_raw) < 2 and len(cjk_raw) < 2:
            return None

        best_tgt: str | None = None
        best_score = -1
        for tgt in targets:
            norm_tgt = _norm_name(tgt.translate(_TRAD_TO_SIMP))
            if len(norm_tgt) < 2:
                continue
            if norm_tgt in cjk_raw or norm_tgt in norm_raw:
                return tgt
            if _levenshtein_le1(norm_raw, norm_tgt) or (cjk_raw and _levenshtein_le1(cjk_raw, norm_tgt)):
                return tgt
            if len(norm_tgt) >= 3:
                score = max(_lcs_len(norm_raw, norm_tgt), _lcs_len(cjk_raw, norm_tgt) if cjk_raw else 0)
                if score >= len(norm_tgt) - 1 and score > best_score:
                    best_score = score
                    best_tgt = tgt
        return best_tgt

    def _is_card_selected_cyan(self, frame: np.ndarray, box: tuple[int, int, int, int]) -> bool:
        x1, y1, x2, y2 = [int(v) for v in box]
        fh, fw = frame.shape[:2]
        x1 = max(0, min(fw - 1, x1))
        x2 = max(x1 + 1, min(fw, x2))
        y1 = max(0, min(fh - 1, y1))
        y2 = max(y1 + 1, min(fh, y2))
        w = x2 - x1
        h = y2 - y1
        rx1 = max(x1, x2 - max(12, int(round(0.28 * w))))
        ry2 = min(y2, y1 + max(12, int(round(0.22 * h))))
        roi = frame[y1:ry2, rx1:x2]
        if roi.size == 0:
            return False
        cyan_mask = (roi[:, :, 0] > 180) & (roi[:, :, 1] > 160) & (roi[:, :, 2] < 140)
        return float(np.mean(cyan_mask)) >= 0.18

    def _scan_operator_cards(
        self,
        targets: list[str],
        *,
        skip_selected_badge: bool,
        stop_on_first_hit: bool,
        max_pages: int = 5,
    ) -> dict[str, Any]:
        remaining = list(targets)
        selected: list[str] = []
        already_in_squad: list[str] = []
        seen_names: set[str] = set()
        prev_page_sig: tuple[str, ...] | None = None
        same_page_streak = 0
        pages_scanned = 0
        last_frame: np.ndarray | None = None
        last_obs: Any | None = None
        last_tapped_xy: tuple[int, int] | None = None

        def _scan_page(frame: np.ndarray, obs: Any) -> list[str]:
            nonlocal remaining, last_tapped_xy
            cards = [
                m
                for m in getattr(obs, "marks", []) or []
                if str(getattr(m, "ui_class", "") or "") == "operator_card"
            ]
            cards.sort(key=lambda m: (int(m.cy) // 160, int(m.cx)))

            page_names: list[str] = []
            for card in cards:
                raw_name = self._crop_card_name(frame, card)
                if raw_name:
                    page_names.append(_norm_name(raw_name))
                matched = self._match_operator_name(raw_name, remaining)
                if matched is None or matched in seen_names:
                    continue
                if skip_selected_badge and self._is_card_selected_cyan(frame, card.box):
                    already_in_squad.append(matched)
                    seen_names.add(matched)
                    remaining = [t for t in remaining if t != matched]
                    continue

                tap_xy = (int(card.cx), int(card.cy))
                self._tap_locked(*tap_xy)
                self._sleep(0.18)
                last_tapped_xy = tap_xy
                selected.append(matched)
                seen_names.add(matched)
                remaining = [t for t in remaining if t != matched]
                if stop_on_first_hit or not remaining:
                    break
            return page_names

        last_sig: tuple[str, ...] | None = None
        for page_idx in range(max_pages):
            frame, obs = self._observe_frame(mode="fast")
            if frame is None or obs is None:
                break
            pages_scanned += 1
            last_frame, last_obs = frame, obs

            page_names = _scan_page(frame, obs)
            if not remaining or (stop_on_first_hit and selected):
                break

            cur_sig = tuple(sorted(set(page_names)))
            last_sig = cur_sig
            if cur_sig and cur_sig == prev_page_sig:
                same_page_streak += 1
                if same_page_streak >= 1:
                    break
            else:
                same_page_streak = 0
            prev_page_sig = cur_sig

            if page_idx + 1 < max_pages:
                self._swipe_locked(980, 400, 320, 400, duration_ms=420)
                self._sleep(0.55)

        if remaining and not (stop_on_first_hit and selected):
            left_prev_sig = last_sig
            for _ in range(max_pages):
                self._swipe_locked(320, 400, 980, 400, duration_ms=420)
                self._sleep(0.55)
                frame, obs = self._observe_frame(mode="fast")
                if frame is None or obs is None:
                    break
                pages_scanned += 1
                last_frame, last_obs = frame, obs

                page_names = _scan_page(frame, obs)
                if not remaining or (stop_on_first_hit and selected):
                    break

                cur_sig = tuple(sorted(set(page_names)))
                if cur_sig and cur_sig == left_prev_sig:
                    break
                left_prev_sig = cur_sig

        return {
            "selected": selected,
            "already_in_squad": already_in_squad,
            "missing": remaining,
            "pages_scanned": pages_scanned,
            "last_frame": last_frame,
            "last_obs": last_obs,
            "last_tapped_xy": last_tapped_xy,
        }

    def _safety_block_reason(self, obs: Any) -> str:
        ocr_lines = [str(line) for line in getattr(obs, "ocr_lines", []) or []]
        for line in ocr_lines:
            m = _FORBIDDEN_SPEND_RE.search(line)
            if m:
                return f"安全拦截：界面出现高风险付费/源石词「{m.group(0)}」"
        if self.guard is not None:
            res = self.guard.check_screen_safety(ocr_lines)
            if not getattr(res, "safe", True):
                return str(getattr(res, "reason", "") or "安全闸门拦截当前界面")
        return ""

    def _resolve_exp_slots(self, frame: np.ndarray, obs: Any) -> list[tuple[int, int]]:
        marks = getattr(obs, "marks", []) or []
        exp_marks = [
            m for m in marks if str(getattr(m, "ui_class", "") or "") == "exp_card_slot"
        ]
        if exp_marks:
            exp_marks.sort(key=lambda m: int(m.cx))
            candidates = [
                (int(m.cx), int(m.cy), tuple(int(v) for v in m.box), bool(getattr(m, "dimmed", False)))
                for m in exp_marks
            ]
        else:
            candidates = [
                ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2, box, False)
                for box in _FALLBACK_EXP_SLOTS
            ]

        using_fallback = not exp_marks
        usable: list[tuple[int, int]] = []
        fh, fw = frame.shape[:2]
        for cx, cy, (x1, y1, x2, y2), dimmed in candidates:
            if dimmed:
                continue
            sx1 = max(0, min(fw - 1, x1))
            sx2 = max(sx1 + 1, min(fw, x2))
            sy1 = max(0, min(fh - 1, y1))
            sy2 = max(sy1 + 1, min(fh, y2))
            patch = frame[sy1:sy2, sx1:sx2]
            if patch.size > 0 and float(patch.mean()) < 22.0:
                continue
            if using_fallback and patch.ndim >= 3 and patch.size > 0 and float(patch.std()) > 5.0:
                if float(np.percentile(patch.max(axis=2), 90)) < 145.0:
                    continue
            empty_by_text = False
            for m in marks:
                if abs(int(m.cx) - cx) <= 55 and y1 - 15 <= int(m.cy) <= y2 + 45:
                    if _ZERO_QTY_RE.fullmatch(str(getattr(m, "text", "") or "").strip()):
                        empty_by_text = True
                        break
            if not empty_by_text:
                usable.append((cx, cy))
        return usable

    def _obs_texts(self, obs: Any) -> list[str]:
        if obs is None:
            return []
        mark_texts = [
            str(getattr(m, "text", "") or "").strip()
            for m in getattr(obs, "marks", []) or []
            if str(getattr(m, "text", "") or "").strip()
        ]
        ocr_lines = [str(x or "") for x in getattr(obs, "ocr_lines", []) or []]
        return mark_texts + ocr_lines

    def _looks_like_operator_list_grid(self, obs: Any) -> bool:
        if obs is None:
            return False
        blob = " ".join(self._obs_texts(obs))
        if any(tok in blob for tok in ("目标等级", "提升等级", "滑动等级", "清空选择", "干员等级提升")):
            return False
        if str(getattr(obs, "scene", "") or "") == "OPERATOR_LIST":
            return True
        marks = getattr(obs, "marks", []) or []
        op_cards = sum(1 for m in marks if str(getattr(m, "ui_class", "") or "") == "operator_card")
        if op_cards >= 2:
            return True
        if "自定义排序" in blob or ("稀有度" in blob and "职业" in blob):
            return True
        return False

    def _is_levelup_screen(self, obs: Any) -> bool:
        if obs is None or self._looks_like_operator_list_grid(obs):
            return False
        if str(getattr(obs, "scene", "") or "") == "OPERATOR_LEVELUP":
            return True
        blob = " ".join(self._obs_texts(obs))
        if any(tok in blob for tok in ("目标等级", "提升等级", "滑动等级", "清空选择", "EXP-", "干员等级提升")):
            return True
        if self._find_mark(obs, {"operator_card"}) is not None:
            return False
        if self._find_mark(obs, {"btn_levelup_confirm"}) is not None:
            return True
        marks = getattr(obs, "marks", []) or []
        exp_slots = sum(1 for m in marks if str(getattr(m, "ui_class", "") or "") == "exp_card_slot")
        return exp_slots >= 2

    def _is_detail_screen(self, obs: Any) -> bool:
        if obs is None or self._is_levelup_screen(obs):
            return False
        if str(getattr(obs, "scene", "") or "") == "OPERATOR_DETAIL":
            return True
        if self._find_mark(obs, {"btn_levelup_entry", "btn_elite_promote"}) is not None:
            return True
        if self._find_mark(obs, {"operator_card"}) is None:
            blob = " ".join(self._obs_texts(obs))
            if any(tok in blob for tok in ("精英化", "信赖值", "攻击范围")):
                return True
        return False

    def _is_operator_list(self, obs: Any) -> bool:
        if obs is None or self._is_levelup_screen(obs) or self._is_detail_screen(obs):
            return False
        # Squad multi-select grid also has operator cards (and is often classified as OPERATOR_LIST),
        # but shows a bottom-right「确认」button or「已选择」/「清空」controls that regular OPERATOR_LIST lacks.
        if self._find_mark(obs, {"btn_confirm"}) is not None:
            return False
        ocr_blob = " ".join(self._obs_texts(obs))
        if "已选择" in ocr_blob or ("清空" in ocr_blob and "确认" in ocr_blob):
            return False
        if str(getattr(obs, "scene", "") or "") == "OPERATOR_LIST":
            return True
        return self._find_mark(obs, {"operator_card"}) is not None

    def _is_squad_prep(self, obs: Any) -> bool:
        if obs is None:
            return False
        if str(getattr(obs, "scene", "") or "") == "SQUAD_PREP":
            return True
        if self._find_mark(obs, {"btn_quick_squad", "btn_start_mission_red"}) is not None:
            return True
        return any("快捷编队" in str(line) for line in getattr(obs, "ocr_lines", []) or [])

    def _has_multiselect_grid(self, obs: Any) -> bool:
        if obs is None:
            return False
        if self._find_mark(obs, {"operator_card", "btn_confirm"}) is not None:
            return True
        text_blob = " ".join(str(line) for line in getattr(obs, "ocr_lines", []) or [])
        return any(tok in text_blob for tok in ("已选择", "清空", "确认"))

    def fast_squad_fill(self, operator_names: list[str], clear_first: bool = False) -> ToolResult:
        """Deterministically fill a squad in SQUAD_PREP via quick-squad multi-select."""
        t0 = time.perf_counter()
        if self.guard is not None and self.guard.is_halted():
            return _err(
                ErrorCode.GUARD_HALTED,
                self.guard.status().halt_reason or "安全闸门已停机",
                t0,
                data={"failure_category": "auth_or_guard_halted"},
            )
        if not isinstance(operator_names, list) or not operator_names or len(operator_names) > 12:
            return _err(ErrorCode.BAD_ARGS, "fast_squad_fill 需要 1~12 名非空干员列表", t0)

        targets: list[str] = []
        seen: set[str] = set()
        for raw in operator_names:
            if not isinstance(raw, str) or not raw.strip():
                return _err(ErrorCode.BAD_ARGS, "operator_names 必须为非空字符串列表", t0)
            canon = self._canonical_operator_name(raw)
            if canon not in seen:
                seen.add(canon)
                targets.append(canon)

        try:
            lock_ctx = self.device_lock.acquire(timeout_s=2.0, owner="FastOperatorSkills.fast_squad_fill")
        except TypeError:
            lock_ctx = self.device_lock.acquire()

        try:
            with lock_ctx:
                frame, obs = self._observe_frame(mode="fast")
                if frame is None or obs is None:
                    return _err(ErrorCode.DEVICE_DISCONNECTED, "采帧失败，无法执行快捷编队", t0)
                block_reason = self._safety_block_reason(obs)
                if block_reason:
                    if self.guard is not None:
                        self.guard.halt(block_reason)
                    return _err(
                        ErrorCode.GUARD_HALTED,
                        block_reason,
                        t0,
                        data={"failure_category": "auth_or_guard_halted"},
                    )
                if not self._is_squad_prep(obs):
                    return _err(
                        ErrorCode.MODAL_OBSTRUCTED,
                        f"当前处于 {getattr(obs, 'scene', '') or 'UNKNOWN'}，请先导航到编队准备页 SQUAD_PREP",
                        t0,
                        data={"scene": getattr(obs, "scene", "")},
                    )

                quick_xy = self._resolve_xy(obs, {"btn_quick_squad"}, _QUICK_SQUAD_RE, _FALLBACK_QUICK_SQUAD_XY)
                self._tap_locked(*quick_xy)
                self._sleep(0.5)

                _, grid_obs = self._observe_frame(mode="fast")
                if grid_obs is None or not self._has_multiselect_grid(grid_obs):
                    return _err(ErrorCode.MODAL_OBSTRUCTED, "未能进入快捷编队多选界面", t0)
                block_reason = self._safety_block_reason(grid_obs)
                if block_reason:
                    if self.guard is not None:
                        self.guard.halt(block_reason)
                    return _err(
                        ErrorCode.GUARD_HALTED,
                        block_reason,
                        t0,
                        data={"failure_category": "auth_or_guard_halted"},
                    )

                if clear_first:
                    clear_mark = self._find_text_mark(grid_obs, _CLEAR_SQUAD_RE)
                    if clear_mark is not None:
                        self._tap_locked(int(clear_mark.cx), int(clear_mark.cy))
                        self._sleep(0.3)

                scan_res = self._scan_operator_cards(
                    targets,
                    skip_selected_badge=True,
                    stop_on_first_hit=False,
                    max_pages=5,
                )

                confirm_obs = scan_res["last_obs"] or grid_obs
                confirm_xy = self._resolve_xy(confirm_obs, {"btn_confirm"}, _CONFIRM_RE, _FALLBACK_CONFIRM_SQUAD_XY)
                self._tap_locked(*confirm_xy)
                self._sleep(0.5)

                _, post_obs = self._observe_frame(mode="fast")
                returned = self._is_squad_prep(post_obs) if post_obs is not None else False
                return _ok(
                    {
                        "selected": scan_res["selected"],
                        "already_in_squad": scan_res["already_in_squad"],
                        "missing": scan_res["missing"],
                        "pages_scanned": scan_res["pages_scanned"],
                        "returned_to_squad_prep": returned,
                    },
                    t0,
                )
        except DeviceLockedError as exc:
            return _err(ErrorCode.DEVICE_BUSY, f"设备忙：{exc}", t0)

    def _navigate_to_operators_unlocked(self) -> ToolResult | None:
        if self.maa_toolkit is None or not hasattr(self.maa_toolkit, "maa_navigate"):
            return None
        res = self.maa_toolkit.maa_navigate(target="operators")
        return res

    def _matches_open_operator(self, obs: Any, name: str, *, strict: bool = False) -> bool:
        text = " ".join(self._obs_texts(obs))
        if self._match_operator_name(text, [name]) == name:
            return True
        if strict:
            return False
        lookup = getattr(self.gamedata, "lookup_operator", None)
        return not callable(lookup) or not any(
            lookup(token) is not None
            for token in re.findall(r"[\u4e00-\u9fff]{1,6}|[A-Za-z][A-Za-z0-9\-]{2,12}", text)
        )

    def _sync_levelup_to_memory(self, operator_name: str, before_lv: int, after_lv: int) -> bool:
        """Persist verified level gain directly into ledger/memory so standalone tool calls stay synced."""
        if self.memory is None or after_lv <= before_lv:
            return False
        synced = False
        ledger = getattr(self.memory, "ledger", None)
        if ledger is not None:
            try:
                res = ledger.commit_operator_delta(
                    operator_name,
                    new_level=after_lv,
                    source="fast_levelup_operator",
                )
                ledger.invalidate_fields(("lmd",), reason="fast_levelup_operator")
                synced = bool(res.get("ok"))
            except Exception:
                synced = False
        try:
            from ..brain.strategist import estimate_levelup_cost

            rarity = 3
            cur_elite = 0
            get_box = getattr(self.memory, "get_box", None)
            if callable(get_box):
                for row in get_box() or ():
                    if isinstance(row, dict) and str(row.get("name") or "").strip() == operator_name:
                        rarity = int(row.get("rarity") or rarity)
                        cur_elite = int(row.get("elite") or 0)
                        break
            elif self.gamedata is not None and hasattr(self.gamedata, "lookup_operator"):
                gd_op = self.gamedata.lookup_operator(operator_name)
                if isinstance(gd_op, dict) and gd_op.get("rarity"):
                    rarity = int(gd_op["rarity"])
            consume_fn = getattr(self.memory, "consume_depot_exp", None)
            if callable(consume_fn):
                used_exp, _ = estimate_levelup_cost(rarity, cur_elite, before_lv, after_lv)
                if used_exp > 0:
                    consume_fn(used_exp, reason="fast_levelup_operator")
                    synced = True
        except Exception:
            pass
        return synced

    def fast_levelup_operator(
        self,
        operator_name: str,
        target_level: int,
        dry_run: bool = False,
    ) -> ToolResult:
        """Deterministically feed combat records to level an operator without spending originite."""
        t0 = time.perf_counter()
        if self.guard is not None and self.guard.is_halted():
            return _err(
                ErrorCode.GUARD_HALTED,
                self.guard.status().halt_reason or "安全闸门已停机",
                t0,
                data={"failure_category": "auth_or_guard_halted"},
            )
        if not isinstance(operator_name, str) or not operator_name.strip():
            return _err(ErrorCode.BAD_ARGS, "operator_name 必须是非空字符串", t0)
        try:
            tgt_lv = int(target_level)
        except (TypeError, ValueError):
            return _err(ErrorCode.BAD_ARGS, "target_level 必须是 2~90 整数", t0)
        if not (2 <= tgt_lv <= 90):
            return _err(ErrorCode.BAD_ARGS, "target_level 必须在 2~90 之间", t0)

        canon = self._canonical_operator_name(operator_name)

        # Pre-check scene & navigate outside DeviceLock to prevent self-deadlock with maa_navigate.
        frame0 = self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)
        if frame0 is None:
            return _err(ErrorCode.DEVICE_DISCONNECTED, "采帧失败，无法进入干员升级流程", t0)
        obs0 = self.perception.observe(frame0, mode="fast", draw_grid=False)
        pre_block = self._safety_block_reason(obs0)
        if pre_block:
            if self.guard is not None:
                self.guard.halt(pre_block)
            return _err(
                ErrorCode.GUARD_HALTED,
                pre_block,
                t0,
                data={"operator": canon, "failure_category": "auth_or_guard_halted"},
            )
        on_detail_or_levelup = self._is_detail_screen(obs0) or self._is_levelup_screen(obs0)
        # Fail-closed when we can navigate back to OPERATOR_LIST so an unidentified open operator never gets fed by mistake.
        strict_pre_match = self.maa_toolkit is not None
        same_operator_open = on_detail_or_levelup and self._matches_open_operator(obs0, canon, strict=strict_pre_match)
        if not (self._is_operator_list(obs0) or same_operator_open):
            nav_res = self._navigate_to_operators_unlocked()
            if nav_res is None:
                return _err(ErrorCode.MAA_FAILED, "未配置 maa_toolkit.maa_navigate，无法导航到干员页", t0)
            if not getattr(nav_res, "ok", False):
                return _err(
                    getattr(nav_res, "code", ErrorCode.MAA_FAILED),
                    getattr(nav_res, "error", "导航干员页失败") or "导航干员页失败",
                    t0,
                )

        def _return_to_list(start_obs: Any) -> None:
            cur_ret_obs = start_obs
            for _ in range(3):
                if cur_ret_obs is not None and (
                    self._is_operator_list(cur_ret_obs)
                    or str(getattr(cur_ret_obs, "scene", "") or "") == "HOME"
                ):
                    break
                back_xy = self._resolve_xy(cur_ret_obs, {"btn_back"}, None, (85, 40))
                self._tap_locked(*back_xy)
                self._sleep(0.9)
                _, cur_ret_obs = self._observe_frame(mode="fast")

        try:
            lock_ctx = self.device_lock.acquire(timeout_s=2.0, owner="FastOperatorSkills.fast_levelup_operator")
        except TypeError:
            lock_ctx = self.device_lock.acquire()

        try:
            with lock_ctx:
                frame, obs = self._observe_frame(mode="fast")
                if frame is None or obs is None:
                    return _err(ErrorCode.DEVICE_DISCONNECTED, "采帧失败，无法识别干员界面", t0)

                entered_from_list = False
                if self._is_operator_list(obs):
                    scan_res = self._scan_operator_cards(
                        [canon],
                        skip_selected_badge=False,
                        stop_on_first_hit=True,
                        max_pages=5,
                    )
                    if not scan_res["selected"]:
                        return _err(
                            ErrorCode.VERIFICATION_FAILED,
                            f"在干员列表中未找到「{canon}」",
                            t0,
                            data={"operator": canon, "pages_scanned": scan_res["pages_scanned"]},
                        )
                    entered_from_list = True
                    last_tapped_xy = scan_res.get("last_tapped_xy")
                    self._sleep(0.9)
                    frame, obs = self._observe_frame(mode="fast")
                    if frame is None or obs is None:
                        return _err(ErrorCode.DEVICE_DISCONNECTED, "打开干员详情后采帧失败", t0)
                    for wait_i in range(4):
                        if self._is_detail_screen(obs) or self._is_levelup_screen(obs):
                            break
                        if wait_i == 1 and self._is_operator_list(obs) and last_tapped_xy is not None:
                            self._tap_locked(*last_tapped_xy)
                        self._sleep(0.6)
                        frame, obs = self._observe_frame(mode="fast")
                        if frame is None or obs is None:
                            return _err(ErrorCode.DEVICE_DISCONNECTED, "打开干员详情后采帧失败", t0)
                    if not (self._is_detail_screen(obs) or self._is_levelup_screen(obs)):
                        return _err(
                            ErrorCode.MODAL_OBSTRUCTED,
                            f"点击「{canon}」后未能进入干员详情页",
                            t0,
                            data={
                                "operator": canon,
                                "failure_category": "nav_failed",
                                "reason": "failed_to_enter_detail_ui",
                            },
                        )

                if (
                    (self._is_detail_screen(obs) or self._is_levelup_screen(obs))
                    and not self._matches_open_operator(
                        obs,
                        canon,
                        strict=(not entered_from_list and self.maa_toolkit is not None),
                    )
                ):
                    return _err(
                        ErrorCode.VERIFICATION_FAILED,
                        f"当前干员详情与目标「{canon}」不匹配，已停止升级",
                        t0,
                    )

                before_lv: int | None = None
                cap: int | None = None

                if self._is_detail_screen(obs):
                    cur_lv, cur_cap = _parse_level_cap(self._obs_texts(obs))
                    before_lv, cap = cur_lv, cur_cap
                    if cur_lv is not None and cur_lv >= tgt_lv:
                        if entered_from_list:
                            _return_to_list(obs)
                        return _ok(
                            {
                                "operator": canon,
                                "before_lv": cur_lv,
                                "after_lv": cur_lv,
                                "cap": cur_cap,
                                "skipped": True,
                                "reason": "already_reached_target",
                            },
                            t0,
                        )
                    if cur_lv is not None and cur_cap is not None and cur_cap > 0 and cur_lv >= cur_cap:
                        if entered_from_list:
                            _return_to_list(obs)
                        return _err(
                            ErrorCode.VERIFICATION_FAILED,
                            f"{canon} 已达当前精英等级上限 LV {cur_lv}/{cur_cap}，请先精英化",
                            t0,
                            data={
                                "operator": canon,
                                "before_lv": cur_lv,
                                "cap": cur_cap,
                                "failure_category": "elite_cap_reached",
                                "reason": "elite_cap_reached",
                            },
                            hint="改调 maa_train_operator(operator_name=..., target_elite=1) 精英化或换练其他干员。",
                        )

                    entry_xy = self._resolve_xy(
                        obs, {"btn_levelup_entry"}, _LEVELUP_ENTRY_RE, _FALLBACK_LEVELUP_ENTRY_XY
                    )
                    self._tap_locked(*entry_xy)
                    self._sleep(1.1)
                    frame, obs = self._observe_frame(mode="fast")
                    if frame is None or obs is None:
                        return _err(ErrorCode.DEVICE_DISCONNECTED, "进入升级界面后采帧失败", t0)
                    for wait_i in range(4):
                        if self._is_levelup_screen(obs):
                            break
                        if wait_i == 1 and self._is_detail_screen(obs):
                            self._tap_locked(*entry_xy)
                        self._sleep(0.6)
                        frame, obs = self._observe_frame(mode="fast")
                        if frame is None or obs is None:
                            return _err(ErrorCode.DEVICE_DISCONNECTED, "进入升级界面后采帧失败", t0)

                if not self._is_levelup_screen(obs):
                    if entered_from_list:
                        _return_to_list(obs)
                    return _err(
                        ErrorCode.MODAL_OBSTRUCTED,
                        f"未能进入「{canon}」升级界面",
                        t0,
                        data={
                            "operator": canon,
                            "failure_category": "nav_failed",
                            "reason": "failed_to_enter_levelup_ui",
                        },
                    )

                recorded_id: str | None = None
                if self.dataset_recorder is not None:
                    try:
                        recorded_id = self.dataset_recorder.record_observation(
                            frame,
                            source="fast_levelup",
                            scene_hint="OPERATOR_LEVELUP",
                            ocr_lines=[str(x) for x in getattr(obs, "ocr_lines", []) or []],
                        )
                    except Exception:
                        recorded_id = None

                block_reason = self._safety_block_reason(obs)
                if block_reason:
                    if self.guard is not None:
                        self.guard.halt(block_reason)
                    return _err(
                        ErrorCode.GUARD_HALTED,
                        block_reason,
                        t0,
                        data={"operator": canon, "failure_category": "auth_or_guard_halted"},
                    )

                obs_texts = self._obs_texts(obs)
                lv_now, cap_now = _parse_level_cap(obs_texts)
                if before_lv is None:
                    before_lv = lv_now if lv_now is not None else 1
                if cap is None:
                    cap = cap_now
                effective_target = min(tgt_lv, cap) if cap is not None and cap > 0 else tgt_lv

                if before_lv >= tgt_lv:
                    if entered_from_list:
                        _return_to_list(obs)
                    return _ok(
                        {
                            "operator": canon,
                            "before_lv": before_lv,
                            "after_lv": before_lv,
                            "cap": cap,
                            "skipped": True,
                            "reason": "already_reached_target",
                        },
                        t0,
                    )
                if cap is not None and cap > 0 and before_lv >= cap:
                    if entered_from_list:
                        _return_to_list(obs)
                    return _err(
                        ErrorCode.VERIFICATION_FAILED,
                        f"{canon} 已达当前精英等级上限 LV {before_lv}/{cap}，请先精英化",
                        t0,
                        data={
                            "operator": canon,
                            "before_lv": before_lv,
                            "cap": cap,
                            "failure_category": "elite_cap_reached",
                            "reason": "elite_cap_reached",
                        },
                        hint="改调 maa_train_operator(operator_name=..., target_elite=1) 精英化或换练其他干员。",
                    )

                preview_lv = lv_now if lv_now is not None else before_lv
                prev_exp = _parse_exp_progress(obs_texts)
                slots = self._resolve_exp_slots(frame, obs)
                logger.info(
                    "fast_levelup enter: operator=%s before_lv=%s cap=%s slots=%s target=%s",
                    canon,
                    before_lv,
                    cap,
                    slots,
                    effective_target,
                )
                if dry_run:
                    if entered_from_list:
                        _return_to_list(obs)
                    return _ok(
                        {
                            "operator": canon,
                            "dry_run": True,
                            "before_lv": before_lv,
                            "preview_lv": preview_lv,
                            "cap": cap,
                            "exp_slots_detected": len(slots),
                            "recorded_dataset": recorded_id is not None,
                        },
                        t0,
                    )

                no_progress_streak = 0
                depleted_slots: set[tuple[int, int]] = set()
                cur_frame, cur_obs = frame, obs
                for _ in range(25):
                    if preview_lv >= effective_target:
                        break
                    cur_lines = self._obs_texts(cur_obs)
                    text_blob = " ".join(cur_lines)
                    if _LMD_SHORTAGE_RE.search(text_blob) or _EXP_SHORTAGE_RE.search(text_blob):
                        break
                    slots = [
                        xy
                        for xy in self._resolve_exp_slots(cur_frame, cur_obs)
                        if not _is_slot_depleted(xy, depleted_slots)
                    ]
                    if not slots:
                        break

                    gap = effective_target - preview_lv
                    slot_xy = slots[-1] if gap >= 5 else slots[0]
                    self._tap_locked(*slot_xy)
                    self._sleep(0.55)

                    next_frame, next_obs = self._observe_frame(mode="fast")
                    if next_frame is None or next_obs is None:
                        break
                    cur_frame, cur_obs = next_frame, next_obs
                    block_reason = self._safety_block_reason(cur_obs)
                    if block_reason:
                        if self.guard is not None:
                            self.guard.halt(block_reason)
                        return _err(
                            ErrorCode.GUARD_HALTED,
                            block_reason,
                            t0,
                            data={"operator": canon, "failure_category": "auth_or_guard_halted"},
                        )
                    cur_lines = self._obs_texts(cur_obs)
                    next_lv, next_cap = _parse_level_cap(cur_lines)
                    next_exp = _parse_exp_progress(cur_lines)
                    if next_cap is not None and cap is None:
                        cap = next_cap
                        effective_target = min(tgt_lv, cap) if cap > 0 else tgt_lv
                    gained_lv = next_lv is not None and next_lv > preview_lv
                    gained_exp = next_exp is not None and prev_exp is not None and next_exp != prev_exp
                    if gained_lv or gained_exp:
                        if next_lv is not None and next_lv > preview_lv:
                            preview_lv = next_lv
                        if next_exp is not None:
                            prev_exp = next_exp
                        no_progress_streak = 0
                    else:
                        no_progress_streak += 1
                        if no_progress_streak >= 3:
                            depleted_slots.add(slot_xy)
                            no_progress_streak = 0
                            remaining_slots = [
                                xy
                                for xy in self._resolve_exp_slots(cur_frame, cur_obs)
                                if not _is_slot_depleted(xy, depleted_slots)
                            ]
                            if not remaining_slots:
                                break
                            continue

                logger.info(
                    "fast_levelup fed: operator=%s before_lv=%s preview_lv=%s depleted=%s",
                    canon,
                    before_lv,
                    preview_lv,
                    sorted(depleted_slots),
                )
                if preview_lv > before_lv:
                    confirm_xy = self._resolve_xy(
                        cur_obs, {"btn_levelup_confirm"}, _LEVELUP_CONFIRM_RE, _FALLBACK_LEVELUP_CONFIRM_XY
                    )
                    self._tap_locked(*confirm_xy)
                    self._sleep(1.5)

                    post_frame, post_obs = self._observe_frame(mode="fast")
                    still_unconfirmed = False
                    post_lv_on_levelup: int | None = None
                    if post_frame is not None and post_obs is not None:
                        post_texts = self._obs_texts(post_obs)
                        post_blob = " ".join(post_texts)
                        if (
                            "干员等级提升" not in post_blob
                            and (
                                "清空选择" in post_blob
                                or re.search(r"(?:^|\s)\+\d+(?:\s|$)", post_blob)
                            )
                        ):
                            self._tap_locked(*confirm_xy)
                            self._sleep(1.5)
                            post_frame, post_obs = self._observe_frame(mode="fast")
                        if post_obs is not None:
                            post_texts = self._obs_texts(post_obs)
                            post_blob = " ".join(post_texts)
                            still_unconfirmed = (
                                "干员等级提升" not in post_blob
                                and (
                                    "清空选择" in post_blob
                                    or bool(re.search(r"(?:^|\s)\+\d+(?:\s|$)", post_blob))
                                )
                            )
                            post_lv_on_levelup, _ = _parse_level_cap(post_texts)
                            block_reason = self._safety_block_reason(post_obs)
                            if block_reason:
                                if self.guard is not None:
                                    self.guard.halt(block_reason)
                                return _err(
                                    ErrorCode.GUARD_HALTED,
                                    block_reason,
                                    t0,
                                    data={"operator": canon, "failure_category": "auth_or_guard_halted"},
                                )
                            if str(getattr(post_obs, "scene", "") or "") in {"POPUP_MODAL", "MODAL_CONFIRM", "REWARD_POPUP"}:
                                tapped_popup = False
                                if self.system1_reflex is not None and hasattr(self.system1_reflex, "decide"):
                                    obs_payload = {
                                        "scene": str(getattr(post_obs, "scene", "") or ""),
                                        "scene_confidence": float(getattr(post_obs, "scene_confidence", 0.0) or 0.0),
                                        "ocr_lines": list(getattr(post_obs, "ocr_lines", ()) or ()),
                                        "marks": [
                                            {
                                                "id": int(getattr(m, "id", 0) or 0),
                                                "ui_class": str(getattr(m, "ui_class", "") or ""),
                                                "text": str(getattr(m, "text", "") or ""),
                                                "cx": int(getattr(m, "cx", 0) or 0),
                                                "cy": int(getattr(m, "cy", 0) or 0),
                                                "dimmed": bool(getattr(m, "dimmed", False)),
                                                "confidence": float(getattr(m, "confidence", 0.0) or 0.0),
                                            }
                                            for m in (getattr(post_obs, "marks", ()) or ())
                                        ],
                                    }
                                    decision = self.system1_reflex.decide(obs_payload)
                                    act = getattr(decision, "action", None) if decision is not None else None
                                    if isinstance(act, dict) and act.get("x") is not None and act.get("y") is not None:
                                        self._tap_locked(int(act["x"]), int(act["y"]))
                                        tapped_popup = True
                                if not tapped_popup:
                                    self._tap_locked(640, 360)
                                self._sleep(0.4)
                                post_frame, post_obs = self._observe_frame(mode="fast")

                    # Return to OPERATOR_DETAIL if still in revamped levelup UI so committed LV is read cleanly.
                    if post_obs is not None and self._is_levelup_screen(post_obs):
                        back_xy = self._resolve_xy(post_obs, {"btn_back"}, None, (85, 40))
                        self._tap_locked(*back_xy)
                        self._sleep(0.9)
                        post_frame, post_obs = self._observe_frame(mode="fast")

                    after_lv = preview_lv
                    verified_after: int | None = None
                    if post_obs is not None:
                        parsed_after, _ = _parse_level_cap(self._obs_texts(post_obs))
                        if parsed_after is not None:
                            verified_after = parsed_after
                            if parsed_after >= before_lv:
                                after_lv = parsed_after
                        elif (
                            not still_unconfirmed
                            and post_lv_on_levelup is not None
                            and post_lv_on_levelup > before_lv
                        ):
                            after_lv = post_lv_on_levelup

                    logger.info(
                        "fast_levelup verified: operator=%s still_unconfirmed=%s verified_after=%s after_lv=%s",
                        canon,
                        still_unconfirmed,
                        verified_after,
                        after_lv,
                    )
                    if entered_from_list:
                        _return_to_list(post_obs)

                    if still_unconfirmed or (verified_after is not None and verified_after <= before_lv):
                        fail_lv = verified_after if verified_after is not None else before_lv
                        return _err(
                            ErrorCode.VERIFICATION_FAILED,
                            f"{canon} 点击提升等级后未生效（仍为 LV {fail_lv}）",
                            t0,
                            data={
                                "operator": canon,
                                "before_lv": before_lv,
                                "after_lv": fail_lv,
                                "cap": cap,
                                "spent_confirm": True,
                                "failure_category": "unknown_ui_stuck",
                                "reason": "confirm_did_not_commit",
                            },
                        )

                    ledger_synced = self._sync_levelup_to_memory(canon, before_lv, after_lv)
                    return _ok(
                        {
                            "operator": canon,
                            "before_lv": before_lv,
                            "after_lv": after_lv,
                            "cap": cap,
                            "spent_confirm": True,
                            "need_scan_box": after_lv > before_lv,
                            "ledger_synced": ledger_synced,
                            "reason": "levelup_completed",
                        },
                        t0,
                    )

                if entered_from_list:
                    _return_to_list(cur_obs)

                return _err(
                    ErrorCode.VERIFICATION_FAILED,
                    f"{canon} 升级未产生经验进度（作战记录或龙门币不足，未点击确认）",
                    t0,
                    data={
                        "operator": canon,
                        "before_lv": before_lv,
                        "after_lv": preview_lv,
                        "cap": cap,
                        "spent_confirm": False,
                        "failure_category": "resource_exhausted",
                        "reason": "resource_exhausted",
                    },
                    hint="作战记录或龙门币不足，请改刷 LS / CE 资源关后重试。",
                )
        except DeviceLockedError as exc:
            return _err(ErrorCode.DEVICE_BUSY, f"设备忙：{exc}", t0)

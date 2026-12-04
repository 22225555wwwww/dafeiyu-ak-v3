"""Deterministic Python OpenVINO + small-ROI OCR UI navigation state machine."""

from __future__ import annotations

from contextlib import contextmanager
import logging
import re
import time
from typing import Any, Callable, Iterator
import unicodedata

import numpy as np

from ..contracts import ErrorCode, SCREEN_HEIGHT, SCREEN_WIDTH, ToolResult

logger = logging.getLogger(__name__)

_FORBIDDEN_NAV_TARGETS = frozenset({"gacha", "headhunt", "store", "mall", "shop", "recharge", "pay"})
_CORE_TARGETS = frozenset({"terminal", "operators", "infrast", "recruit", "depot", "mission"})

_BACK_XY = (82, 42)
_HOME_QUICKSWITCH_XY = (265, 42)
_SETTLEMENT_TAP_XY = (640, 560)
_REWARD_TAP_XY = (640, 620)
_MAP_DISMISS_DETAIL_XY = (160, 180)
_THEME_TAB_XY = (273, 666)
_SUPPLY_TAB_XY = (455, 666)
_GOTO_CHAPTER_XY = (1125, 615)

_HOME_ENTRY_FALLBACKS: dict[str, tuple[str, re.Pattern[str], tuple[int, int]]] = {
    "terminal": ("btn_combat", re.compile(r"终端|作战"), (951, 149)),
    "operators": ("btn_operator", re.compile(r"干员"), (987, 340)),
    "infrast": ("btn_base", re.compile(r"基建"), (977, 607)),
    "recruit": ("btn_recruit", re.compile(r"公开招募"), (1007, 510)),
    "depot": ("btn_depot", re.compile(r"仓库"), (1191, 645)),
    "mission": ("btn_mission", re.compile(r"任务"), (757, 588)),
}

_QUICKSWITCH_FALLBACKS: dict[str, tuple[re.Pattern[str], tuple[int, int]]] = {
    "home": (re.compile(r"^首页$"), (93, 280)),
    "terminal": (re.compile(r"^(?:终|络|经|结)端$"), (530, 95)),
    "operators": (re.compile(r"^干员$"), (307, 281)),
    "infrast": (re.compile(r"^基建$"), (685, 73)),
    "recruit": (re.compile(r"公开招募"), (957, 264)),
}
_QUICKSWITCH_YOLO_CLASSES: dict[str, tuple[set[str], int, int]] = {
    # (ui_classes, min_cy, max_cy)
    "home": ({"btn_home"}, 160, 360),
    "terminal": ({"btn_combat"}, 40, 220),
    "operators": ({"btn_operator"}, 160, 360),
    "infrast": ({"btn_base"}, 40, 220),
    "recruit": ({"btn_recruit"}, 160, 360),
}
_QUICKSWITCH_DISMISS_XY = (640, 520)
_TERMINAL_MAIN_TAB_XY = (92, 677)

_TARGET_PAGE_MAP: dict[str, str] = {
    "home": "HOME",
    "terminal": "TERMINAL_MAIN",
    "operators": "OPERATOR_LIST",
    "infrast": "INFRAST",
    "recruit": "RECRUIT",
    "depot": "DEPOT",
    "mission": "MISSION_LIST",
}

_SUPPLY_FAMILY_TITLES: dict[str, tuple[str, ...]] = {
    "LS": ("战术演习",),
    "CE": ("货物运送",),
    "SK": ("资源保障",),
    "AP": ("粉碎防御",),
    "CA": ("空中威胁",),
    "PR-A": ("固若金汤",),
    "PR-B": ("势不可挡",),
    "PR-C": ("身先士卒",),
    "PR-D": ("摧枯拉朽",),
}

_EPISODE_TITLE_MAP: dict[str, int] = {
    "异卵同生": 2,
    "二次呼吸": 3,
    "急性衰竭": 4,
    "靶向药物": 5,
    "局部坏死": 6,
    "苦难摇篮": 7,
    "怒号光明": 8,
    "风暴瞭望": 9,
    "破碎日冕": 10,
    "淬火尘霾": 11,
    "惊霆无声": 12,
    "恶兆湍流": 13,
    "慈悲灯塔": 14,
}

_MODAL_STRICT_VETO_KEYWORDS: tuple[str, ...] = (
    "源石",
    "合成玉",
    "购买",
    "消费",
    "花费",
    "支付",
    "充值",
    "寻访",
    "理智",
    "放弃",
    "撤退",
    "退出",
    "删除",
    "重置",
    "消耗",
)
_TARGET_MARK_VETO_TOKENS: tuple[str, ...] = (
    "源石",
    "购买",
    "支付",
    "充值",
    "寻访",
    "撤退",
    "放弃",
    "取消",
    "退出",
    "删除",
)
_MODAL_REWARD_CUES: tuple[str, ...] = (
    "获得物资",
    "获得奖励",
    "领取成功",
    "签到成功",
    "任务奖励",
    "点击画面以继续",
    "点击任意位置继续",
    "点击屏幕继续",
    "prts提示",
)
_MODAL_SKIP_CONFIRM_CUES: tuple[str, ...] = ("是否跳过剧情", "跳过剧情", "跳过当前剧情", "跳过本次剧情")
_MODAL_CLOSE_X_CUES: tuple[str, ...] = (
    "累计签到",
    "见习任务",
    "新人签到",
    "签到活动",
    "特别签到",
    "今日物资筹备",
    "今日不再提示",
    "活动公告",
    "系统公告",
    "版本公告",
)
_SETTLEMENT_CUES: tuple[str, ...] = (
    "行动结束",
    "行动完成",
    "任务失败",
    "理智返还",
    "missionresults",
    "missionaccomplished",
    "operationcompleted",
)
_QUICKSWITCH_ITEM_CUES: tuple[str, ...] = ("终端", "干员", "编队", "基建", "仓库", "任务", "公开招募")
_TERMINAL_TAB_CUES: tuple[str, ...] = ("主题曲", "资源收集", "常态事务", "插曲", "别传", "每周")
_SUPPLY_CLOSED_RE = re.compile(r"(未开放|明日开放|尚未开放)")
_EPISODE_NUM_RE = re.compile(r"(?:EPISODE|EP\.?(?![A-Za-z]))\s*([0-9OIlDo]{1,2})(?![A-Za-z0-9])", re.IGNORECASE)
_EPISODE_DIGIT_MAP = str.maketrans({"O": "0", "o": "0", "D": "0", "I": "1", "l": "1", "i": "1"})


def _elapsed_ms(t0: float) -> int:
    return max(0, int(round((time.perf_counter() - t0) * 1000.0)))


def _norm_alnum(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return "".join(ch for ch in nfkc if ch.isalnum())


def _is_nearly_black_frame(frame: np.ndarray | None) -> bool:
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return True
    return float(frame.mean()) < 8.0 and float(frame.max()) < 25.0


def _err(
    code: ErrorCode,
    error: str,
    t0: float,
    *,
    data: dict[str, Any] | None = None,
    hint: str = "",
) -> ToolResult:
    payload = {"nav_engine": "python_ov", **(data or {})}
    return ToolResult(ok=False, code=code, data=payload, error=error, hint=hint, latency_ms=_elapsed_ms(t0))


def _ok(data: dict[str, Any], t0: float, *, hint: str = "") -> ToolResult:
    payload = {"nav_engine": "python_ov", **data}
    return ToolResult(ok=True, code=ErrorCode.OK, data=payload, hint=hint, latency_ms=_elapsed_ms(t0))


class PythonUINavigator:
    """Fast deterministic OpenVINO + small-ROI OCR navigator for out-of-battle Arknights UI."""

    def __init__(
        self,
        ctrl: Any,
        perception: Any,
        ocr: Any | None = None,
        guard: Any | None = None,
        gamedata: Any | None = None,
        hud_parser: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        max_steps: int = 12,
        fallback_to_maa: bool = True,
    ) -> None:
        self.ctrl = ctrl
        self.perception = perception
        self.ocr = ocr
        self.guard = guard
        self.gamedata = gamedata
        self.hud_parser = hud_parser
        self._sleep = sleep_fn
        self.max_steps = max(3, int(max_steps))
        self.fallback_to_maa = bool(fallback_to_maa)

    @contextmanager
    def _allow_adb(self) -> Iterator[None]:
        was_busy = getattr(self.ctrl, "external_maa_busy", False) is True
        if was_busy and hasattr(self.ctrl, "set_external_maa_busy"):
            self.ctrl.set_external_maa_busy(False)
        try:
            yield
        finally:
            if was_busy and hasattr(self.ctrl, "set_external_maa_busy"):
                self.ctrl.set_external_maa_busy(True)

    def _screencap(self) -> np.ndarray | None:
        with self._allow_adb():
            try:
                return self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False, bypass_throttle=True)
            except TypeError:
                return self.ctrl.screencap_bgr(max_age=0.0, allow_stale=False)

    def _tap(self, x: int, y: int) -> bool:
        ix, iy = int(x), int(y)
        with self._allow_adb():
            try:
                return bool(self.ctrl.tap(ix, iy, acquire_lock=False))
            except TypeError:
                return bool(self.ctrl.tap(ix, iy))

    def _swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 420) -> bool:
        with self._allow_adb():
            try:
                return bool(
                    self.ctrl.swipe(
                        int(x1), int(y1), int(x2), int(y2), duration_ms=int(duration_ms), acquire_lock=False
                    )
                )
            except TypeError:
                return bool(self.ctrl.swipe(int(x1), int(y1), int(x2), int(y2), int(duration_ms)))

    def _observe_step(self, t0: float) -> tuple[np.ndarray | None, Any | None, str, ToolResult | None]:
        frame = self._screencap()
        if frame is None:
            return None, None, "DISCONNECTED", _err(
                ErrorCode.DEVICE_DISCONNECTED,
                "设备采帧失败，无法继续 UI 导航",
                t0,
                data={"failure_category": "nav_failed", "reason": "screencap_failed"},
            )
        if _is_nearly_black_frame(frame):
            return frame, None, "LOADING", None

        obs = self.perception.observe(frame, mode="fast", draw_grid=False)
        ocr_lines = [str(line or "") for line in (getattr(obs, "ocr_lines", []) or [])]
        if self.guard is not None:
            safety = self.guard.check_screen_safety(ocr_lines)
            if not getattr(safety, "safe", True):
                reason = str(getattr(safety, "reason", "") or "安全闸门拦截当前界面")
                category = str(getattr(safety, "category", "") or "safety")
                if hasattr(self.guard, "halt"):
                    self.guard.halt(reason)
                return frame, obs, "SAFETY", _err(
                    ErrorCode.SAFETY_BLOCKED,
                    reason,
                    t0,
                    data={
                        "reason": reason,
                        "category": category,
                        **({"auth_required": True} if category == "auth" else {}),
                    },
                )
        page = self._classify_page(frame, obs)
        return frame, obs, page, None

    @staticmethod
    def _obs_texts(obs: Any) -> list[str]:
        if obs is None:
            return []
        out = [str(line or "").strip() for line in (getattr(obs, "ocr_lines", []) or []) if str(line or "").strip()]
        for mark in getattr(obs, "marks", []) or []:
            txt = str(getattr(mark, "text", "") or "").strip()
            if txt and txt not in out:
                out.append(txt)
        return out

    @staticmethod
    def _marks_in_roi(obs: Any, roi: tuple[int, int, int, int]) -> list[dict[str, Any]]:
        if obs is None:
            return []
        rx1, ry1, rx2, ry2 = roi
        items: list[dict[str, Any]] = []
        for mark in getattr(obs, "marks", []) or []:
            cx = int(getattr(mark, "cx", 0))
            cy = int(getattr(mark, "cy", 0))
            txt = str(getattr(mark, "text", "") or "").strip()
            if not txt or not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
                continue
            box = tuple(int(v) for v in (getattr(mark, "box", (cx - 10, cy - 10, cx + 10, cy + 10))))
            items.append(
                {
                    "text": txt,
                    "cx": cx,
                    "cy": cy,
                    "box": box,
                    "confidence": float(getattr(mark, "confidence", 1.0) or 1.0),
                    "dimmed": bool(getattr(mark, "dimmed", False)),
                }
            )
        return items

    def _ocr_roi(self, frame: np.ndarray, obs: Any, roi: tuple[int, int, int, int]) -> list[dict[str, Any]]:
        det_fn = getattr(self.ocr, "detect_and_recognize", None)
        if self.ocr is not None and getattr(self.ocr, "ready", True) and callable(det_fn):
            try:
                items = det_fn(frame, roi=roi) or []
            except TypeError:
                items = []
            except Exception:
                items = []
            if items:
                normed: list[dict[str, Any]] = []
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    txt = str(it.get("text") or "").strip()
                    box = it.get("box")
                    if not txt or not isinstance(box, (list, tuple)) or len(box) != 4:
                        continue
                    cx = int(it.get("cx", (int(box[0]) + int(box[2])) // 2))
                    cy = int(it.get("cy", (int(box[1]) + int(box[3])) // 2))
                    normed.append(
                        {
                            "text": txt,
                            "cx": cx,
                            "cy": cy,
                            "box": tuple(int(v) for v in box),
                            "confidence": float(it.get("confidence", 1.0) or 1.0),
                            "dimmed": False,
                        }
                    )
                if normed:
                    return normed
        return self._marks_in_roi(obs, roi)

    @staticmethod
    def _find_mark(
        obs: Any,
        ui_classes: set[str],
        *,
        min_conf: float = 0.35,
        allow_dimmed: bool = False,
    ) -> Any | None:
        if obs is None:
            return None
        matches = [
            m
            for m in (getattr(obs, "marks", []) or [])
            if str(getattr(m, "ui_class", "") or "") in ui_classes
            and (allow_dimmed or not bool(getattr(m, "dimmed", False)))
            and float(getattr(m, "confidence", 0.0) or 0.0) >= min_conf
        ]
        if not matches:
            return None
        return max(matches, key=lambda m: float(getattr(m, "confidence", 0.0) or 0.0))

    @staticmethod
    def _mark_safe(mark: Any) -> bool:
        norm = _norm_alnum(str(getattr(mark, "text", "") or ""))
        return not (norm and any(tok in norm for tok in _TARGET_MARK_VETO_TOKENS))

    def _frame_sig_key(self, obs: Any, page: str) -> tuple[Any, ...]:
        if obs is None:
            return (page, "none")
        sig = getattr(obs, "signature", None)
        dhash = str(getattr(sig, "dhash", "") or "")
        tokens = tuple(getattr(sig, "stable_tokens", ()) or ())
        if not dhash and not tokens:
            tokens = tuple(self._obs_texts(obs)[:10])
        return (page, dhash, tokens)

    def _classify_page(self, frame: np.ndarray, obs: Any) -> str:
        if obs is None:
            return "LOADING"
        scene = str(getattr(obs, "scene", "") or "").strip()
        try:
            conf = float(getattr(obs, "scene_confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        sig = getattr(obs, "signature", None)
        if (scene == "SPLASH_LOADING" and conf >= 0.75) or bool(getattr(sig, "is_loading", False)):
            return "LOADING"

        texts = self._obs_texts(obs)
        joined_norm = "".join(_norm_alnum(t) for t in texts)
        marks = list(getattr(obs, "marks", []) or [])
        ov_classes = {str(getattr(m, "ui_class", "") or "") for m in marks if str(getattr(m, "ui_class", "") or "")}

        if (scene in {"VICTORY_3STAR", "VICTORY_SUB3", "DEFEAT_REFUND"} and conf >= 0.70) or any(
            cue in joined_norm for cue in _SETTLEMENT_CUES
        ):
            return "SETTLEMENT"

        top_marks = self._marks_in_roi(obs, (0, 0, SCREEN_WIDTH, 360))
        top_blob = " ".join(m["text"] for m in top_marks)
        qs_count = sum(1 for cue in _QUICKSWITCH_ITEM_CUES if cue in top_blob)
        has_home_lobby_ov = "btn_combat" in ov_classes and bool(
            {"btn_operator", "btn_squad", "btn_mission", "btn_base", "btn_depot"} & ov_classes
        )
        if "首页" in top_blob and qs_count >= 2 and not (scene == "HOME" and has_home_lobby_ov):
            return "QUICK_SWITCH_OPEN"

        if (scene == "DIALOGUE_STORY" and conf >= 0.75) or (
            "skip_btn" in ov_classes and ("剧情" in joined_norm or "dialogue" in joined_norm or "跳过" in joined_norm)
        ):
            return "DIALOGUE"

        all_modal_cues = _MODAL_CLOSE_X_CUES + _MODAL_REWARD_CUES + _MODAL_SKIP_CONFIRM_CUES
        if (scene == "POPUP_MODAL" and conf >= 0.72) or (
            not has_home_lobby_ov and any(cue in joined_norm for cue in all_modal_cues)
        ):
            return "POPUP_MODAL"

        raw_blob = " ".join(texts)
        home_lobby_text_count = sum(1 for kw in ("干员", "编队", "任务", "基建", "仓库", "公开招募") if kw in raw_blob)
        if (scene == "HOME" and conf >= 0.72) or has_home_lobby_ov or ("终端" in raw_blob and home_lobby_text_count >= 2):
            return "HOME"

        bottom_marks = self._marks_in_roi(obs, (0, 585, SCREEN_WIDTH, SCREEN_HEIGHT))
        bottom_blob = " ".join(m["text"] for m in bottom_marks)
        term_tabs = sum(1 for cue in _TERMINAL_TAB_CUES if cue in bottom_blob)
        if (scene == "TERMINAL_MAIN" and conf >= 0.72) or term_tabs >= 2:
            return "TERMINAL_MAIN"

        if "前往章节" in raw_blob or (
            "本章回想" in raw_blob and any(tok in raw_blob for tok in ("黑暗时代", "EP", "觉醒", "幻灭", "章节"))
        ):
            return "THEME_CHAPTER_SELECT"

        if (
            scene == "SQUAD_PREP"
            or bool({"btn_start_mission_red", "btn_quick_squad"} & ov_classes)
            or "快捷编队" in raw_blob
        ):
            return "SQUAD_PREP"

        if (
            scene == "STAGE_DETAIL"
            or "btn_start_action" in ov_classes
            or any("开始行动" in t for t in texts)
        ):
            return "STAGE_DETAIL"

        br_blob = " ".join(m["text"] for m in self._marks_in_roi(obs, (860, 585, SCREEN_WIDTH, SCREEN_HEIGHT))).upper()
        if (
            scene == "STAGE_MAP"
            or bool({"stage_node", "stage_node_selected"} & ov_classes)
            or "EPISODE" in br_blob
            or "当前进度" in br_blob
        ):
            return "STAGE_MAP"

        op_cards = sum(1 for m in marks if str(getattr(m, "ui_class", "") or "") == "operator_card")
        if scene == "OPERATOR_LIST" or op_cards >= 2 or "自定义排序" in raw_blob or ("稀有度" in raw_blob and "职业" in raw_blob):
            return "OPERATOR_LIST"

        if scene == "OPERATOR_DETAIL" or bool({"btn_levelup_entry", "btn_elite_promote"} & ov_classes):
            return "OPERATOR_DETAIL"

        if scene == "OPERATOR_LEVELUP" or bool({"btn_levelup_confirm"} & ov_classes) or any(
            tok in raw_blob for tok in ("目标等级", "提升等级", "清空选择", "干员等级提升")
        ):
            return "OPERATOR_LEVELUP"

        if any(tok in raw_blob for tok in ("控制中枢", "进驻总览", "贸易站", "制造站", "发电站", "基建总览")):
            return "INFRAST"

        if any(tok in raw_blob for tok in ("招募说明", "开始招募干员", "干员寻访与公开招募")) or (
            "公开招募" in raw_blob and ("招募标签" in raw_blob or "招聘许可" in raw_blob)
        ):
            return "RECRUIT"

        if scene == "DEPOT" or sum(1 for tok in ("养成材料", "基础物品", "消耗品", "家具", "全部") if tok in raw_blob) >= 2:
            return "DEPOT"

        if scene == "MISSION_LIST" or any(tok in raw_blob for tok in ("日常任务", "周常任务", "主线任务")):
            return "MISSION_LIST"

        return scene or "UNKNOWN"

    def _clear_obstacle(
        self, frame: np.ndarray, obs: Any, page: str, steps: list[str], t0: float
    ) -> tuple[bool, ToolResult | None]:
        if page == "LOADING":
            steps.append("wait:loading")
            self._sleep(0.6)
            return True, None

        if page == "SETTLEMENT":
            steps.append("dismiss:settlement")
            self._tap(*_SETTLEMENT_TAP_XY)
            self._sleep(0.9)
            return True, None

        if page == "DIALOGUE":
            texts = self._obs_texts(obs)
            joined_norm = "".join(_norm_alnum(t) for t in texts)
            if any(cue in joined_norm for cue in _MODAL_SKIP_CONFIRM_CUES):
                cm = self._find_mark(obs, {"btn_confirm"}, min_conf=0.45)
                if cm is not None and self._mark_safe(cm):
                    steps.append("dismiss:dialogue_confirm")
                    self._tap(cm.cx, cm.cy)
                    self._sleep(0.6)
                    return True, None
            sm = self._find_mark(obs, {"skip_btn"}, min_conf=0.45)
            if sm is not None and self._mark_safe(sm):
                steps.append("dismiss:dialogue_skip")
                self._tap(sm.cx, sm.cy)
                self._sleep(0.6)
                return True, None
            steps.append("dismiss:dialogue_tap")
            self._tap(640, 360)
            self._sleep(0.6)
            return True, None

        if page == "POPUP_MODAL":
            texts = self._obs_texts(obs)
            joined_norm = "".join(_norm_alnum(t) for t in texts)
            for kw in _MODAL_STRICT_VETO_KEYWORDS:
                if kw in joined_norm:
                    return False, _err(
                        ErrorCode.MODAL_OBSTRUCTED,
                        f"弹窗包含高风险受限词「{kw}」，Python 导航拒绝自动点击",
                        t0,
                        data={"failure_category": "unknown_ui_stuck", "page": page, "steps": steps},
                        hint="请切入 Rescue Mode 人工或视觉确认当前弹窗内容。",
                    )

            if any(cue in joined_norm for cue in _MODAL_SKIP_CONFIRM_CUES):
                cm = self._find_mark(obs, {"btn_confirm"}, min_conf=0.45)
                if cm is not None and self._mark_safe(cm):
                    steps.append("dismiss:skip_confirm")
                    self._tap(cm.cx, cm.cy)
                    self._sleep(0.6)
                    return True, None
                return False, None

            if any(cue in joined_norm for cue in _MODAL_REWARD_CUES):
                cm = self._find_mark(obs, {"btn_confirm"}, min_conf=0.45)
                steps.append("dismiss:reward_modal")
                if cm is not None and self._mark_safe(cm):
                    self._tap(cm.cx, cm.cy)
                else:
                    self._tap(*_REWARD_TAP_XY)
                self._sleep(0.6)
                return True, None

            if any(cue in joined_norm for cue in _MODAL_CLOSE_X_CUES):
                xm = self._find_mark(obs, {"btn_close_x"}, min_conf=0.40)
                if xm is not None and self._mark_safe(xm):
                    steps.append("dismiss:modal_close_x")
                    self._tap(xm.cx, xm.cy)
                    self._sleep(0.7)
                    return True, None
                return False, None

            return False, None

        return False, None

    def _resolve_home_entry_xy(self, frame: np.ndarray, obs: Any, target: str) -> tuple[int, int]:
        ov_cls, pattern, fallback = _HOME_ENTRY_FALLBACKS[target]
        mark = self._find_mark(obs, {ov_cls}, min_conf=0.35)
        if mark is not None and self._mark_safe(mark):
            return int(mark.cx), int(mark.cy)
        for item in self._ocr_roi(frame, obs, (640, 60, SCREEN_WIDTH, SCREEN_HEIGHT)):
            if pattern.search(item["text"]):
                return int(item["cx"]), int(item["cy"])
        return fallback

    def _resolve_quickswitch_xy(self, frame: np.ndarray, obs: Any, target: str) -> tuple[int, int] | None:
        if target not in _QUICKSWITCH_FALLBACKS:
            return None
        # 1) Prefer OpenVINO YOLO button detections inside the QuickSwitch overlay band
        #    (resilient against PPOCR misreading「终端」as「络端」or splitting「终」+「端」).
        yolo_spec = _QUICKSWITCH_YOLO_CLASSES.get(target)
        if yolo_spec is not None and obs is not None:
            cls_set, min_cy, max_cy = yolo_spec
            yolo_hits = [
                m
                for m in (getattr(obs, "marks", []) or [])
                if str(getattr(m, "ui_class", "") or "") in cls_set
                and min_cy <= int(getattr(m, "cy", -1) or -1) <= max_cy
                and float(getattr(m, "confidence", 0.0) or 0.0) >= 0.35
                and self._mark_safe(m)
            ]
            if yolo_hits:
                best = max(yolo_hits, key=lambda m: float(getattr(m, "confidence", 0.0) or 0.0))
                return int(best.cx), int(best.cy)

        pattern, fallback = _QUICKSWITCH_FALLBACKS[target]
        ocr_items = self._ocr_roi(frame, obs, (0, 0, SCREEN_WIDTH, 360))
        for item in ocr_items:
            if pattern.search(item["text"].strip()):
                return int(item["cx"]), int(item["cy"])

        # Handle PPOCR splitting「终」+「端」into adjacent single-character boxes.
        if target == "terminal":
            first_hits = [it for it in ocr_items if it["text"].strip() in ("终", "络")]
            second_hits = [it for it in ocr_items if it["text"].strip() == "端"]
            for a in first_hits:
                for b in second_hits:
                    if abs(int(a["cy"]) - int(b["cy"])) <= 28 and 0 < (int(b["cx"]) - int(a["cx"])) <= 100:
                        return (int(a["cx"]) + int(b["cx"])) // 2, (int(a["cy"]) + int(b["cy"])) // 2
        return fallback

    def _tap_top_home_or_back(self, obs: Any, page: str, steps: list[str], *, prefer_back: bool = False) -> None:
        if prefer_back:
            bm = self._find_mark(obs, {"btn_back"}, min_conf=0.35, allow_dimmed=True)
            xy = (int(bm.cx), int(bm.cy)) if bm is not None else _BACK_XY
            steps.append(f"tap:back@{xy[0]},{xy[1]}")
            self._tap(*xy)
            self._sleep(0.75)
            return
        hm = self._find_mark(obs, {"btn_home"}, min_conf=0.35, allow_dimmed=True)
        if hm is not None or page in {
            "TERMINAL_MAIN",
            "THEME_CHAPTER_SELECT",
            "STAGE_MAP",
            "STAGE_DETAIL",
            "SQUAD_PREP",
            "OPERATOR_LIST",
            "OPERATOR_DETAIL",
            "OPERATOR_LEVELUP",
            "INFRAST",
            "RECRUIT",
            "DEPOT",
            "MISSION_LIST",
        }:
            xy = (int(hm.cx), int(hm.cy)) if hm is not None else _HOME_QUICKSWITCH_XY
            steps.append(f"tap:quickswitch@{xy[0]},{xy[1]}")
            self._tap(*xy)
            self._sleep(0.65)
            return
        bm = self._find_mark(obs, {"btn_back"}, min_conf=0.35, allow_dimmed=True)
        xy = (int(bm.cx), int(bm.cy)) if bm is not None else _BACK_XY
        steps.append(f"tap:back@{xy[0]},{xy[1]}")
        self._tap(*xy)
        self._sleep(0.75)

    def navigate(self, target: str, *, episode: int | None = None) -> ToolResult:
        t0 = time.perf_counter()
        clean = str(target or "").strip().lower()
        if not clean:
            return _err(ErrorCode.BAD_ARGS, "请提供有效的导航目标 target", t0)
        if clean in _FORBIDDEN_NAV_TARGETS:
            return _err(ErrorCode.SAFETY_BLOCKED, "安全红线禁止自动导航至寻访或商店页面", t0)
        if clean == "home":
            return self.go_home()
        if clean in _CORE_TARGETS:
            return self.go_core_page(clean)
        if clean == "last_battle":
            return self.go_last_battle()
        if clean == "episode":
            if type(episode) is not int or not (0 <= episode <= 17):
                return _err(ErrorCode.BAD_ARGS, "episode 必须是 0~17 的整数", t0)
            return self.go_episode(episode)
        return _err(ErrorCode.BAD_ARGS, f"未知导航目标 {target!r}", t0)

    def go_home(self) -> ToolResult:
        t0 = time.perf_counter()
        steps: list[str] = []
        last_sig: tuple[Any, ...] | None = None
        same_streak = 0
        last_page = "UNKNOWN"
        recent_pages: list[str] = []
        use_back_escape = False
        qs_escape_attempts = 0

        for _ in range(self.max_steps):
            frame, obs, page, err = self._observe_step(t0)
            if err is not None:
                return err
            last_page = page
            recent_pages.append(page)
            if len(recent_pages) >= 4 and recent_pages[-1] == recent_pages[-3] and recent_pages[-2] == recent_pages[-4] and recent_pages[-1] != recent_pages[-2]:
                use_back_escape = True
            if page == "HOME":
                steps.append("arrived:HOME")
                return _ok({"target": "home", "final_page": page, "steps": steps}, t0)

            assert frame is not None
            handled, modal_err = self._clear_obstacle(frame, obs, page, steps, t0)
            if modal_err is not None:
                return modal_err
            if handled:
                last_sig = None
                same_streak = 0
                continue

            sig_key = self._frame_sig_key(obs, page)
            if sig_key == last_sig:
                same_streak += 1
                if same_streak >= 3:
                    return _err(
                        ErrorCode.MAA_FAILED,
                        f"返回 HOME 连续 {same_streak} 帧无变化（当前 {page}）",
                        t0,
                        data={"failure_category": "nav_failed", "last_page": page, "steps": steps},
                    )
            else:
                same_streak = 0
                last_sig = sig_key

            if page != "QUICK_SWITCH_OPEN":
                qs_escape_attempts = 0

            if page == "QUICK_SWITCH_OPEN":
                if same_streak >= 1 or use_back_escape:
                    if qs_escape_attempts == 0:
                        qs_escape_attempts += 1
                        steps.append(f"tap:dismiss_qs@{_QUICKSWITCH_DISMISS_XY[0]},{_QUICKSWITCH_DISMISS_XY[1]}")
                        self._tap(*_QUICKSWITCH_DISMISS_XY)
                        self._sleep(0.65)
                        use_back_escape = True
                        continue
                    if qs_escape_attempts == 1:
                        qs_escape_attempts += 1
                        self._tap_top_home_or_back(obs, page, steps, prefer_back=True)
                        use_back_escape = True
                        continue
                    qs_escape_attempts += 1
                    qs_xy = self._resolve_quickswitch_xy(frame, obs, "home") or _QUICKSWITCH_FALLBACKS["home"][1]
                    steps.append(f"tap:qs_home_escape@{qs_xy[0]},{qs_xy[1]}")
                    self._tap(*qs_xy)
                    self._sleep(0.85)
                    if qs_escape_attempts >= 4:
                        return _err(
                            ErrorCode.MAA_FAILED,
                            "快捷导航浮层脱困失败，无法返回 HOME（持续停留在 QUICK_SWITCH_OPEN）",
                            t0,
                            data={"failure_category": "nav_failed", "last_page": page, "steps": steps},
                        )
                    continue
                qs_xy = self._resolve_quickswitch_xy(frame, obs, "home") or _QUICKSWITCH_FALLBACKS["home"][1]
                steps.append(f"tap:qs_home@{qs_xy[0]},{qs_xy[1]}")
                self._tap(*qs_xy)
                self._sleep(0.85)
                continue

            prefer_back = page == "POPUP_MODAL" or same_streak >= 1 or use_back_escape
            self._tap_top_home_or_back(obs, page, steps, prefer_back=prefer_back)

        return _err(
            ErrorCode.MAA_FAILED,
            f"在 {self.max_steps} 步内未能返回 HOME（最后页面 {last_page}）",
            t0,
            data={"failure_category": "nav_failed", "last_page": last_page, "steps": steps},
        )

    def go_core_page(self, target: str) -> ToolResult:
        t0 = time.perf_counter()
        clean = str(target or "").strip().lower()
        if clean not in _CORE_TARGETS:
            return _err(ErrorCode.BAD_ARGS, f"不支持的核心目标页 {target!r}", t0)

        desired_page = _TARGET_PAGE_MAP[clean]
        steps: list[str] = []
        last_sig: tuple[Any, ...] | None = None
        same_streak = 0
        last_page = "UNKNOWN"
        recent_pages: list[str] = []
        use_back_escape = False
        qs_escape_attempts = 0

        for _ in range(self.max_steps):
            frame, obs, page, err = self._observe_step(t0)
            if err is not None:
                return err
            last_page = page
            recent_pages.append(page)
            if len(recent_pages) >= 4 and recent_pages[-1] == recent_pages[-3] and recent_pages[-2] == recent_pages[-4] and recent_pages[-1] != recent_pages[-2]:
                use_back_escape = True
            if page == desired_page:
                steps.append(f"arrived:{desired_page}")
                return _ok({"target": clean, "final_page": page, "steps": steps}, t0)

            assert frame is not None
            handled, modal_err = self._clear_obstacle(frame, obs, page, steps, t0)
            if modal_err is not None:
                return modal_err
            if handled:
                last_sig = None
                same_streak = 0
                continue

            sig_key = self._frame_sig_key(obs, page)
            if sig_key == last_sig:
                same_streak += 1
                if same_streak >= 3:
                    return _err(
                        ErrorCode.MAA_FAILED,
                        f"导航到 {clean} 连续 {same_streak} 帧无变化（当前 {page}）",
                        t0,
                        data={"failure_category": "nav_failed", "last_page": page, "steps": steps},
                    )
            else:
                same_streak = 0
                last_sig = sig_key

            if clean == "operators" and page in {"OPERATOR_DETAIL", "OPERATOR_LEVELUP"}:
                self._tap_top_home_or_back(obs, page, steps, prefer_back=True)
                continue

            if clean == "terminal" and page in {"STAGE_MAP", "STAGE_DETAIL"}:
                self._tap_top_home_or_back(obs, page, steps, prefer_back=True)
                continue

            if page == "HOME":
                use_back_escape = False
                qs_escape_attempts = 0
                xy = self._resolve_home_entry_xy(frame, obs, clean)
                steps.append(f"tap:home_{clean}@{xy[0]},{xy[1]}")
                self._tap(*xy)
                self._sleep(0.9)
                continue

            if page != "QUICK_SWITCH_OPEN":
                qs_escape_attempts = 0

            if page == "QUICK_SWITCH_OPEN":
                if same_streak >= 1 or use_back_escape:
                    # Rotate escape tactics instead of tapping (640, 520) forever:
                    # 0 -> dismiss overlay center, 1 -> top-left back, 2 -> qs_home, >=3 -> fail fast to MaaCore.
                    if qs_escape_attempts == 0:
                        qs_escape_attempts += 1
                        steps.append(f"tap:dismiss_qs@{_QUICKSWITCH_DISMISS_XY[0]},{_QUICKSWITCH_DISMISS_XY[1]}")
                        self._tap(*_QUICKSWITCH_DISMISS_XY)
                        self._sleep(0.7)
                        use_back_escape = True
                        continue
                    if qs_escape_attempts == 1:
                        qs_escape_attempts += 1
                        self._tap_top_home_or_back(obs, page, steps, prefer_back=True)
                        use_back_escape = True
                        continue
                    if qs_escape_attempts == 2:
                        qs_escape_attempts += 1
                        home_xy = self._resolve_quickswitch_xy(frame, obs, "home") or _QUICKSWITCH_FALLBACKS["home"][1]
                        steps.append(f"tap:qs_home_escape@{home_xy[0]},{home_xy[1]}")
                        self._tap(*home_xy)
                        self._sleep(0.85)
                        continue
                    return _err(
                        ErrorCode.MAA_FAILED,
                        f"快捷导航浮层脱困失败，无法到达 {clean}（持续停留在 QUICK_SWITCH_OPEN）",
                        t0,
                        data={"failure_category": "nav_failed", "last_page": page, "steps": steps},
                    )
                qs_xy = self._resolve_quickswitch_xy(frame, obs, clean)
                if qs_xy is not None:
                    steps.append(f"tap:qs_{clean}@{qs_xy[0]},{qs_xy[1]}")
                    self._tap(*qs_xy)
                else:
                    home_xy = self._resolve_quickswitch_xy(frame, obs, "home") or _QUICKSWITCH_FALLBACKS["home"][1]
                    steps.append(f"tap:qs_home@{home_xy[0]},{home_xy[1]}")
                    self._tap(*home_xy)
                self._sleep(0.9)
                continue

            self._tap_top_home_or_back(
                obs,
                page,
                steps,
                prefer_back=(page == "POPUP_MODAL" or same_streak >= 1 or use_back_escape),
            )

        return _err(
            ErrorCode.MAA_FAILED,
            f"在 {self.max_steps} 步内未能到达 {clean}（最后页面 {last_page}）",
            t0,
            data={"failure_category": "nav_failed", "last_page": last_page, "steps": steps},
        )

    def go_last_battle(self) -> ToolResult:
        t0 = time.perf_counter()
        term_res = self.go_core_page("terminal")
        if not term_res.ok:
            return term_res
        steps = list(term_res.data.get("steps") or [])

        frame, obs, page, err = self._observe_step(t0)
        if err is not None:
            return err
        assert frame is not None

        lb_items = self._ocr_roi(frame, obs, (880, 470, 1260, 620))
        lb_xy: tuple[int, int] | None = None
        for item in lb_items:
            if re.search(r"上一次作战|前往上次|LAST", item["text"], re.IGNORECASE):
                lb_xy = (int(item["cx"]), int(item["cy"]))
                break

        # On TERMINAL_MAIN sub-tabs (资源收集 / 主题曲), 「前往上一次作战」is hidden until the first「终端」tab is active.
        if lb_xy is None:
            term_tab_xy = _TERMINAL_MAIN_TAB_XY
            for item in self._ocr_roi(frame, obs, (20, 610, 220, SCREEN_HEIGHT)):
                if "终端" in item["text"]:
                    term_tab_xy = (int(item["cx"]), int(item["cy"]))
                    break
            steps.append(f"tap:terminal_main_tab@{term_tab_xy[0]},{term_tab_xy[1]}")
            self._tap(*term_tab_xy)
            self._sleep(0.65)
            frame_t, obs_t, _, err_t = self._observe_step(t0)
            if err_t is not None:
                return err_t
            if frame_t is not None:
                frame, obs = frame_t, obs_t
                for item in self._ocr_roi(frame, obs, (880, 470, 1260, 620)):
                    if re.search(r"上一次作战|前往上次|LAST", item["text"], re.IGNORECASE):
                        lb_xy = (int(item["cx"]), int(item["cy"]))
                        break

        if lb_xy is None:
            lb_xy = (1060, 540)
        steps.append(f"tap:last_battle@{lb_xy[0]},{lb_xy[1]}")
        self._tap(*lb_xy)
        self._sleep(1.0)

        for _ in range(3):
            _, obs2, page2, err2 = self._observe_step(t0)
            if err2 is not None:
                return err2
            if page2 in {"STAGE_MAP", "STAGE_DETAIL"}:
                steps.append(f"arrived:{page2}")
                return _ok({"target": "last_battle", "final_page": page2, "steps": steps}, t0)
            if page2 == "LOADING":
                self._sleep(0.7)
                continue
            break

        return _err(
            ErrorCode.MAA_FAILED,
            f"点击前往上一次作战后未进入关卡地图（当前 {page2}）",
            t0,
            data={"failure_category": "nav_failed", "last_page": page2, "steps": steps},
        )

    def _read_episode_switcher(self, frame: np.ndarray, obs: Any) -> tuple[int | None, dict[int, tuple[int, int]]]:
        items = self._ocr_roi(frame, obs, (880, 595, SCREEN_WIDTH, SCREEN_HEIGHT))
        cur_ep: int | None = None
        buttons: dict[int, tuple[int, int]] = {}
        prog_xs = [int(it["cx"]) for it in items if "当前进度" in it["text"]]
        ep_labels = [
            it
            for it in items
            if re.fullmatch(r"(?:EPISODE|EP\.?)", it["text"].strip(), re.IGNORECASE)
        ]

        ep_hits_map: dict[int, tuple[int, int, int]] = {}
        for it in items:
            txt = it["text"].strip()
            cx, cy = int(it["cx"]), int(it["cy"])
            ep_num: int | None = None
            m = _EPISODE_NUM_RE.search(txt)
            if m:
                digits = m.group(1).translate(_EPISODE_DIGIT_MAP)
                if digits.isdigit():
                    ep_num = int(digits)
            else:
                norm_digits = txt.translate(_EPISODE_DIGIT_MAP)
                if re.fullmatch(r"\d{1,2}", norm_digits) and 0 <= int(norm_digits) <= 17:
                    paired = any(
                        abs(int(lb["cx"]) - cx) <= 60 and 0 <= cy - int(lb["cy"]) <= 55
                        for lb in ep_labels
                    )
                    if paired or (bool(ep_labels) and cy >= 660):
                        ep_num = int(norm_digits)
            if ep_num is None:
                continue
            ep_hits_map.setdefault(ep_num, (ep_num, cx, cy))
            if not it.get("dimmed", False):
                buttons.setdefault(ep_num, (cx, cy))

        ep_hits = list(ep_hits_map.values())
        if prog_xs:
            px = prog_xs[0]
            if ep_hits:
                cur_ep = min(ep_hits, key=lambda h: abs(h[1] - px))[0]
        elif len(ep_hits) == 3:
            ep_hits_sorted = sorted(ep_hits, key=lambda h: h[1])
            cur_ep = ep_hits_sorted[1][0]
        elif len(ep_hits) == 1:
            cur_ep = ep_hits[0][0]
        elif len(ep_hits) >= 2:
            ep_hits_sorted = sorted(ep_hits, key=lambda h: h[1])
            # On Episode 00, "EPISODE 00" is the left/middle active panel and "EPISODE 01" is right.
            if ep_hits_sorted[0][0] == 0:
                cur_ep = 0
            else:
                cur_ep = ep_hits_sorted[len(ep_hits_sorted) // 2][0]

        return cur_ep, buttons

    @staticmethod
    def _match_episode_card_text(text: str, episode: int) -> bool:
        raw = str(text or "").strip()
        upper = raw.upper()
        if episode == 0:
            return any(tok in upper for tok in ("PART.1", "PART1", "醒前夜", "EPISODE 00", "EPISODE00"))
        if episode == 1:
            return any(tok in upper for tok in ("PART.2", "PART2", "EVIL", "EPISODE 01", "EPISODE01"))
        if re.search(rf"(?:EPISODE|EP\.?)\s*0*{episode}\b", upper):
            return True
        if f"第{episode}章" in raw:
            return True
        return False

    def _parse_theme_chapter_select(
        self, frame: np.ndarray, obs: Any
    ) -> tuple[int | None, dict[int, tuple[int, int]], tuple[int, int]]:
        """Parse right header selected episode, bottom chapter buttons, and '前往章节' button."""
        header_items = self._ocr_roi(frame, obs, (820, 70, 1260, 300))
        header_blob = " ".join(it["text"] for it in header_items)
        selected_ep: int | None = None
        m_hdr = _EPISODE_NUM_RE.search(header_blob)
        if m_hdr:
            digits = m_hdr.group(1).translate(_EPISODE_DIGIT_MAP)
            if digits.isdigit():
                selected_ep = int(digits)
        if selected_ep is None:
            compact_hdr = re.sub(r"[\s·・]+", "", header_blob)
            if "黑暗时代上" in compact_hdr or "黑暗时代正" in compact_hdr:
                selected_ep = 0
            elif "黑暗时代下" in compact_hdr:
                selected_ep = 1
            else:
                for title, ep_idx in _EPISODE_TITLE_MAP.items():
                    if title in compact_hdr:
                        selected_ep = ep_idx
                        break

        bar_items = self._ocr_roi(frame, obs, (160, 585, 960, 715))
        bottom_ep_buttons: dict[int, tuple[int, int]] = {}
        ep_prefixes = [it for it in bar_items if re.fullmatch(r"EP\.?", it["text"].strip(), re.IGNORECASE)]
        for it in bar_items:
            txt = it["text"].strip()
            cx, cy = int(it["cx"]), int(it["cy"])
            m_ep = _EPISODE_NUM_RE.search(txt)
            if m_ep:
                digits = m_ep.group(1).translate(_EPISODE_DIGIT_MAP)
                if digits.isdigit():
                    bottom_ep_buttons.setdefault(int(digits), (cx, cy))
                continue
            compact = re.sub(r"[\s·・]+", "", txt)
            if "黑暗时代上" in compact or "黑暗时代正" in compact:
                bottom_ep_buttons.setdefault(0, (cx, cy))
                continue
            if "黑暗时代下" in compact:
                bottom_ep_buttons.setdefault(1, (cx, cy))
                continue
            matched_title = False
            for title, ep_idx in _EPISODE_TITLE_MAP.items():
                if title in compact:
                    bottom_ep_buttons.setdefault(ep_idx, (cx, cy))
                    matched_title = True
                    break
            if matched_title:
                continue
            m_zh = re.search(r"第(\d{1,2})章", compact)
            if m_zh:
                bottom_ep_buttons.setdefault(int(m_zh.group(1)), (cx, cy))
                continue
            norm_digits = txt.translate(_EPISODE_DIGIT_MAP)
            if re.fullmatch(r"\d{2}", norm_digits) and 0 <= int(norm_digits) <= 17:
                ep_num = int(norm_digits)
                near_ep = any(
                    abs(int(p["cx"]) - cx) <= 60 and 0 <= cy - int(p["cy"]) <= 60
                    for p in ep_prefixes
                )
                if near_ep or cy <= 665:
                    bottom_ep_buttons.setdefault(ep_num, (cx, cy))

        dark_items = sorted(
            [
                it
                for it in bar_items
                if "黑暗时代" in re.sub(r"[\s·・]+", "", it["text"])
            ],
            key=lambda it: int(it["cx"]),
        )
        if len(dark_items) >= 2:
            bottom_ep_buttons.setdefault(0, (int(dark_items[0]["cx"]), int(dark_items[0]["cy"])))
            bottom_ep_buttons.setdefault(1, (int(dark_items[1]["cx"]), int(dark_items[1]["cy"])))

        goto_xy = _GOTO_CHAPTER_XY
        for it in self._ocr_roi(frame, obs, (950, 560, 1265, 680)):
            if "前往章节" in it["text"]:
                goto_xy = (int(it["cx"]), int(it["cy"]))
                break

        return selected_ep, bottom_ep_buttons, goto_xy

    def _enter_from_theme_chapter_select(
        self,
        episode: int,
        frame: np.ndarray,
        obs: Any,
        steps: list[str],
        t0: float,
    ) -> ToolResult | None:
        selected_ep, bottom_buttons, goto_xy = self._parse_theme_chapter_select(frame, obs)
        cur_frame, cur_obs = frame, obs

        if selected_ep != episode:
            if episode not in bottom_buttons:
                for sw in ((860, 650, 260, 650), (860, 650, 260, 650), (260, 650, 860, 650), (260, 650, 860, 650)):
                    steps.append("swipe:theme_bottom_bar")
                    self._swipe(*sw, duration_ms=360)
                    self._sleep(0.5)
                    cur_frame, cur_obs, cur_page, cur_err = self._observe_step(t0)
                    if cur_err is not None:
                        return cur_err
                    if cur_page in {"STAGE_MAP", "STAGE_DETAIL"}:
                        return None
                    assert cur_frame is not None
                    selected_ep, bottom_buttons, goto_xy = self._parse_theme_chapter_select(cur_frame, cur_obs)
                    if episode in bottom_buttons or selected_ep == episode:
                        break

            if selected_ep != episode and episode in bottom_buttons:
                bx, by = bottom_buttons[episode]
                steps.append(f"tap:theme_ep_{episode}@{bx},{by}")
                self._tap(bx, by)
                self._sleep(0.65)
                cur_frame, cur_obs, cur_page, cur_err = self._observe_step(t0)
                if cur_err is not None:
                    return cur_err
                if cur_page in {"STAGE_MAP", "STAGE_DETAIL"}:
                    return None
                assert cur_frame is not None
                selected_ep, bottom_buttons, goto_xy = self._parse_theme_chapter_select(cur_frame, cur_obs)
            elif selected_ep != episode and episode not in bottom_buttons:
                return _err(
                    ErrorCode.MAA_FAILED,
                    f"主题曲底部章节栏未找到 Episode {episode}（当前选中 {selected_ep}，可能尚未解锁）",
                    t0,
                    data={"failure_category": "nav_failed", "episode": episode, "selected_episode": selected_ep, "steps": steps},
                )

        steps.append(f"tap:goto_chapter@{goto_xy[0]},{goto_xy[1]}")
        self._tap(*goto_xy)
        self._sleep(1.1)
        return None

    def go_episode(self, episode: int) -> ToolResult:
        t0 = time.perf_counter()
        if type(episode) is not int or not (0 <= episode <= 17):
            return _err(ErrorCode.BAD_ARGS, "episode 必须是 0~17 的整数", t0)

        steps: list[str] = []
        frame, obs, page, err = self._observe_step(t0)
        if err is not None:
            return err

        # Fast path: if already on main-story STAGE_MAP / STAGE_DETAIL, check bottom-right episode switcher.
        if page in {"STAGE_MAP", "STAGE_DETAIL"} and frame is not None:
            cur_ep, ep_buttons = self._read_episode_switcher(frame, obs)
            if cur_ep == episode:
                if page == "STAGE_DETAIL":
                    steps.append("tap:dismiss_detail_drawer")
                    self._tap(*_MAP_DISMISS_DETAIL_XY)
                    self._sleep(0.5)
                steps.append(f"already:episode_{episode}")
                return _ok({"target": "episode", "episode": episode, "final_page": page, "steps": steps}, t0)
            if episode in ep_buttons:
                bx, by = ep_buttons[episode]
                steps.append(f"tap:ep_switch_{episode}@{bx},{by}")
                self._tap(bx, by)
                self._sleep(0.9)
                frame2, obs2, page2, err2 = self._observe_step(t0)
                if err2 is not None:
                    return err2
                if frame2 is not None and page2 in {"STAGE_MAP", "STAGE_DETAIL"}:
                    cur_ep2, _ = self._read_episode_switcher(frame2, obs2)
                    if cur_ep2 == episode or cur_ep2 is None:
                        steps.append(f"arrived:episode_{episode}")
                        return _ok(
                            {"target": "episode", "episode": episode, "final_page": page2, "steps": steps}, t0
                        )

        tapped_card = False
        if page == "THEME_CHAPTER_SELECT" and frame is not None:
            th_err = self._enter_from_theme_chapter_select(episode, frame, obs, steps, t0)
            if th_err is not None:
                return th_err
            tapped_card = True

        if not tapped_card:
            # Standard path: TERMINAL_MAIN -> 主题曲 -> Episode card or THEME_CHAPTER_SELECT
            if page != "TERMINAL_MAIN":
                term_res = self.go_core_page("terminal")
                if not term_res.ok:
                    return term_res
                steps.extend(term_res.data.get("steps") or [])
                frame, obs, page, err = self._observe_step(t0)
                if err is not None:
                    return err
            assert frame is not None

            tab_xy = _THEME_TAB_XY
            for item in self._ocr_roi(frame, obs, (160, 595, 760, SCREEN_HEIGHT)):
                if "主题曲" in item["text"]:
                    tab_xy = (int(item["cx"]), int(item["cy"]))
                    break
            steps.append(f"tap:theme_tab@{tab_xy[0]},{tab_xy[1]}")
            self._tap(*tab_xy)
            self._sleep(0.75)

            swipe_seq = (None, (980, 420, 420, 420), (420, 420, 980, 420), (420, 420, 980, 420))
            for sw in swipe_seq:
                if sw is not None:
                    steps.append("swipe:theme_cards")
                    self._swipe(*sw, duration_ms=380)
                    self._sleep(0.55)
                t_frame, t_obs, t_page, t_err = self._observe_step(t0)
                if t_err is not None:
                    return t_err
                if t_page in {"STAGE_MAP", "STAGE_DETAIL"}:
                    tapped_card = True
                    break
                if t_page == "THEME_CHAPTER_SELECT" and t_frame is not None:
                    th_err = self._enter_from_theme_chapter_select(episode, t_frame, t_obs, steps, t0)
                    if th_err is not None:
                        return th_err
                    tapped_card = True
                    break
                assert t_frame is not None
                cards = self._ocr_roi(t_frame, t_obs, (180, 220, SCREEN_WIDTH, 600))
                hit_xy: tuple[int, int] | None = None
                for card in cards:
                    if self._match_episode_card_text(card["text"], episode):
                        hit_xy = (int(card["cx"]), int(card["cy"]))
                        break
                if hit_xy is not None:
                    steps.append(f"tap:ep_card_{episode}@{hit_xy[0]},{hit_xy[1]}")
                    self._tap(*hit_xy)
                    self._sleep(1.0)
                    tapped_card = True
                    break

        if not tapped_card:
            return _err(
                ErrorCode.MAA_FAILED,
                f"主题曲界面未找到 Episode {episode} 卡片",
                t0,
                data={"failure_category": "nav_failed", "episode": episode, "steps": steps},
            )

        theme_handled_post = False
        for attempt in range(4):
            f_after, o_after, p_after, e_after = self._observe_step(t0)
            if e_after is not None:
                return e_after
            if p_after in {"STAGE_MAP", "STAGE_DETAIL"} and f_after is not None:
                cur_ep, ep_buttons = self._read_episode_switcher(f_after, o_after)
                if cur_ep is not None and cur_ep != episode:
                    if episode in ep_buttons:
                        bx, by = ep_buttons[episode]
                        steps.append(f"tap:ep_switch_{episode}@{bx},{by}")
                        self._tap(bx, by)
                        self._sleep(0.9)
                        f_after2, o_after2, p_after2, e_after2 = self._observe_step(t0)
                        if e_after2 is not None:
                            return e_after2
                        p_after = p_after2
                        if f_after2 is not None:
                            cur_ep2, _ = self._read_episode_switcher(f_after2, o_after2)
                            if cur_ep2 is not None and cur_ep2 != episode:
                                return _err(
                                    ErrorCode.MAA_FAILED,
                                    f"切换章节后仍停留在 Episode {cur_ep2} 而非目标 Episode {episode}",
                                    t0,
                                    data={"failure_category": "nav_failed", "episode": episode, "actual_episode": cur_ep2, "steps": steps},
                                )
                    else:
                        return _err(
                            ErrorCode.MAA_FAILED,
                            f"当前停留在 Episode {cur_ep} 而非目标 Episode {episode}（可能尚未解锁）",
                            t0,
                            data={"failure_category": "nav_failed", "episode": episode, "actual_episode": cur_ep, "steps": steps},
                        )
                if p_after == "STAGE_DETAIL":
                    steps.append("tap:dismiss_detail_drawer")
                    self._tap(*_MAP_DISMISS_DETAIL_XY)
                    self._sleep(0.5)
                    p_after = "STAGE_MAP"
                steps.append(f"arrived:episode_{episode}")
                return _ok({"target": "episode", "episode": episode, "final_page": p_after, "steps": steps}, t0)
            if p_after == "THEME_CHAPTER_SELECT" and not theme_handled_post and f_after is not None:
                theme_handled_post = True
                th_err = self._enter_from_theme_chapter_select(episode, f_after, o_after, steps, t0)
                if th_err is not None:
                    return th_err
                continue
            if p_after in {"LOADING", "THEME_CHAPTER_SELECT", "TERMINAL_MAIN"} and attempt < 3:
                self._sleep(0.6)
                continue
            break

        return _err(
            ErrorCode.MAA_FAILED,
            f"进入 Episode {episode} 后未确认到达关卡地图",
            t0,
            data={"failure_category": "nav_failed", "episode": episode, "steps": steps},
        )

    def go_supply_family(self, family: str) -> ToolResult:
        t0 = time.perf_counter()
        norm_family = str(family or "").strip().upper()
        titles = _SUPPLY_FAMILY_TITLES.get(norm_family)
        if titles is None:
            return _err(ErrorCode.BAD_ARGS, f"未知资源关族 {family!r}", t0)

        steps: list[str] = []
        frame, obs, page, err = self._observe_step(t0)
        if err is not None:
            return err

        # Fast path: already inside this supply family map (dismiss any open STAGE_DETAIL drawer first!).
        if page in {"STAGE_MAP", "STAGE_DETAIL"} and obs is not None:
            stage_pat = re.compile(rf"(?<![A-Z0-9-]){re.escape(norm_family)}-[1-6](?![A-Z0-9])", re.IGNORECASE)
            if any(stage_pat.search(t) for t in self._obs_texts(obs)):
                if page == "STAGE_DETAIL":
                    steps.append("tap:dismiss_detail_drawer")
                    self._tap(*_MAP_DISMISS_DETAIL_XY)
                    self._sleep(0.5)
                    _, _, page_after_dismiss, err_dismiss = self._observe_step(t0)
                    if err_dismiss is not None:
                        return err_dismiss
                    page = page_after_dismiss or "STAGE_MAP"
                steps.append(f"already:supply_{norm_family}")
                return _ok({"target": f"supply:{norm_family}", "final_page": page, "steps": steps}, t0)

        if page != "TERMINAL_MAIN":
            term_res = self.go_core_page("terminal")
            if not term_res.ok:
                return term_res
            steps.extend(term_res.data.get("steps") or [])
            frame, obs, page, err = self._observe_step(t0)
            if err is not None:
                return err
        assert frame is not None

        supply_xy = _SUPPLY_TAB_XY
        for item in self._ocr_roi(frame, obs, (340, 595, 760, SCREEN_HEIGHT)):
            if "资源收集" in item["text"]:
                supply_xy = (int(item["cx"]), int(item["cy"]))
                break
        steps.append(f"tap:supply_tab@{supply_xy[0]},{supply_xy[1]}")
        self._tap(*supply_xy)
        self._sleep(0.85)

        swipe_plan = (
            None,
            (980, 360, 320, 360),
            (980, 360, 320, 360),
            (320, 360, 980, 360),
            (320, 360, 980, 360),
            (320, 360, 980, 360),
        )
        for sw in swipe_plan:
            if sw is not None:
                steps.append("swipe:supply_cards")
                self._swipe(*sw, duration_ms=400)
                self._sleep(0.5)
            s_frame, s_obs, _, s_err = self._observe_step(t0)
            if s_err is not None:
                return s_err
            assert s_frame is not None
            cards = self._ocr_roi(s_frame, s_obs, (40, 140, 1240, 600))
            matched = next(
                (it for it in cards if any(title in it["text"] for title in titles)),
                None,
            )
            if matched is None:
                continue

            cx, cy = int(matched["cx"]), int(matched["cy"])
            closed_hit = any(
                abs(int(it["cx"]) - cx) <= 150 and _SUPPLY_CLOSED_RE.search(it["text"])
                for it in cards
            )
            if closed_hit:
                return _err(
                    ErrorCode.MAA_FAILED,
                    f"资源关 {norm_family} 今日未开放",
                    t0,
                    data={"failure_category": "nav_failed", "reason": "supply_closed_today", "steps": steps},
                    hint="该资源关非今日开放日，可改推主线或刷今日开放的替代资源关。",
                )

            steps.append(f"tap:supply_{norm_family}@{cx},{cy}")
            self._tap(cx, cy)
            self._sleep(1.0)
            for _ in range(3):
                _, obs_after, page_after, err_after = self._observe_step(t0)
                if err_after is not None:
                    return err_after
                if page_after == "LOADING":
                    self._sleep(0.7)
                    continue
                if page_after in {"STAGE_MAP", "STAGE_DETAIL"}:
                    steps.append(f"arrived:supply_{norm_family}")
                    return _ok({"target": f"supply:{norm_family}", "final_page": page_after, "steps": steps}, t0)
                break

        return _err(
            ErrorCode.MAA_FAILED,
            f"在资源收集列表未找到「{'/'.join(titles)}」({norm_family}) 入口",
            t0,
            data={"failure_category": "nav_failed", "family": norm_family, "steps": steps},
        )

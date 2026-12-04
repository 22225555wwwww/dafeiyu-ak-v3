"""Layer 2 Deterministic MAA Toolkit & Lock-Free PRTS Copilot Search.

Wraps ``MaaRunnerProtocol`` with:
- ``DeviceLock`` ownership + ``ctrl.set_external_maa_busy(True/False)`` in ``try/finally``
- Semantic safety inspection ignoring benign copilot title/doc metadata
- Hard-locked ``stone = 0`` for all fight/annihilation routines
- Anti-3★-replay gate on ``maa_copilot`` unless ``force_replay=True``
- ``maa_scan_box``, ``maa_scan_depot``, ``maa_daily``, ``maa_copilot``, ``prts_search``
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import uuid

import cv2
import numpy as np

from ak_v3.contracts import (
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    BattleSubState,
    DeviceControllerProtocol,
    ErrorCode,
    MaaRunnerProtocol,
    MemoryStoreProtocol,
    SafetyGuardProtocol,
    ToolResult,
)
from ak_v3.engines.auto_planner import TacticalAutoPlanner, render_ascii_plan
from ak_v3.engines.maacore_backend import (
    DAILY_MODULES,
    DRONE_MODES,
    RAID_MODES,
    MaaCliBackend,
    PersistentMaaCoreBackend,
    copilot_id,
)
from ak_v3.gamedata import GameDataIndex
from ak_v3.guard import DeviceLock, DeviceLockedError
from ak_v3.persistence import atomic_write_bytes, atomic_write_json, read_json_safe
from ak_v3.timeutil import now_local

PRTS_QUERY_URL = "https://prts.maa.plus/copilot/query"
logger = logging.getLogger(__name__)

_DEFAULT_INFRAST_FACILITIES: tuple[str, ...] = ("Mfg", "Trade", "Power", "Control", "Reception", "Office", "Dorm")
_INFRAST_TASK_TO_FACILITY: dict[str, str] = {
    "InfrastMfgTask": "Mfg",
    "InfrastTradeTask": "Trade",
    "InfrastPowerTask": "Power",
    "InfrastControlTask": "Control",
    "InfrastReceptionTask": "Reception",
    "InfrastOfficeTask": "Office",
    "InfrastDormTask": "Dorm",
}
_VISIT_FRIENDS_ERR_MARKERS: tuple[str, ...] = ("VisitBegin", "FriendsList", "StartToVisit", "InfrastReceptionTask")


def _arknights_game_day() -> str:
    """Return Arknights CN daily reset key (YYYY-MM-DD, rolling over at 04:00 Asia/Shanghai)."""
    return (now_local() - timedelta(hours=4)).strftime("%Y-%m-%d")
_METADATA_LINE_RE = re.compile(r"^\s*(?:copilot\s+)?(?:title|doc|description)\s*[:：]", re.IGNORECASE)
_INLINE_TITLE_RE = re.compile(r'"(?:title|description)"\s*:\s*"(?:\\.|[^"\\])*"', re.IGNORECASE)
_MAA_FAILURE_RE = re.compile(r"\b(?:TaskChainError|CopilotFailed|MissionFailed)\b|任务出错|作战失败")
_COPILOT_START_ERROR_RE = re.compile(r"\b(?:BattleStartPre|BattleStartAll)\b")
_COPILOT_IN_BATTLE_RE = re.compile(
    r"\b(?:MissionFailed|BattleEnd|ActionStart|InBattle|CopilotDeploy|BattlePauseCancel|BattleProcessTask)\b|作战失败|行动失败|部署干员"
)
_COPILOT_FORMATION_FAILURE_RE = re.compile(
    r"\b(?:OperatorMissing|BattleFormationParseFailed|BattleFormationTask|UserAdditionalOperInvalid)\b"
)
_HIGH_STAT_RE = re.compile(r"精[二2]|2[69]0|603|903|专[二三23]|模组|满练|高练|单核|双核|少人", re.IGNORECASE)
_E2_TEXT_RE = re.compile(r"精[二2]|2[69]0|603|903|专[二三23]|模组", re.IGNORECASE)
_LOW_END_RE = re.compile(r"新手|低配|低练|开荒|三星队|3星队|低星|精[零0]|无精二|无精一|萌新|满编", re.IGNORECASE)

_SKIP_BTN_ROI = (1085, 8, 1265, 92)
_SKIP_BTN_OCR_ROI = (1135, 14, 1268, 86)
_SKIP_BTN_FALLBACK_XY = (1184, 53)
_SKIP_CONFIRM_ROI = (721, 290, 870, 534)
_SKIP_CONFIRM_BANNER_ROI = (280, 220, 1000, 480)
_SKIP_CONFIRM_FALLBACK_XY = (795, 485)
_SKIP_BTN_TEXT_RE = re.compile(r"跳过|SKIP", re.IGNORECASE)
_SKIP_CONFIRM_TEXT_RE = re.compile(r"是否跳过|跳过剧情|跳过此段|确认跳过|SKIP", re.IGNORECASE)
_ABORT_BATTLE_RE = re.compile(r"^放弃行动$")
_ABORT_CONFIRM_RE = re.compile(r"^(?:放弃行动|确认|确定|是)$")
_REPLAY_HINT = "该关卡已三星通关，禁止重复刷取；请推进下一主线关，除非用户明确要求刷材料。"
_STAGE_FAILURE_BREAKER_THRESHOLD = 2
_RESOURCE_STAGE_PREFIX_RE = re.compile(r"^(?:LS|CE|AP|SK|CA|PR)-", re.IGNORECASE)
_LEVELING_BREAKER_HINT = (
    "该关在当前练度下已多次未通过，建议优先切换策略（仅建议、不拦截指令）："
    "① 借好友强力助战破局（push_stage 设 support_mode='prefer'）；"
    "② 领取任务/邮件奖励并用 raise_operator 提升主力练度后刷新 Box；"
    "③ 刷已 3★ 解锁的 LS/CE 资源本攒经验书与龙门币。"
)


def _detect_inline_skip_confirm_xy(frame_720: np.ndarray) -> tuple[int, int] | None:
    """Detect in-battle horizontal skip-confirm checkmark around (796, 361) when present."""
    if frame_720.ndim < 3 or frame_720.shape[0] < 390 or frame_720.shape[1] < 825:
        return None
    gray = cv2.cvtColor(frame_720, cv2.COLOR_BGR2GRAY)
    r_roi = gray[332:388, 768:824]
    l_roi = gray[332:388, 453:509]
    if r_roi.size == 0 or l_roi.size == 0:
        return None
    r_dark = float((r_roi < 45).mean()) >= 0.45
    l_dark = float((l_roi < 45).mean()) >= 0.45
    r_bright_mask = r_roi >= 100
    r_bright = float(r_bright_mask.mean())
    l_bright = float((l_roi >= 100).mean())
    if r_dark and l_dark and 0.04 <= r_bright <= 0.55 and 0.04 <= l_bright <= 0.55:
        ys, xs = np.where(r_bright_mask)
        if len(xs) > 0:
            return (768 + int(round(float(xs.mean()))), 332 + int(round(float(ys.mean()))))
    return None


def _detect_deploy_cancel_badge_xy(frame_720: np.ndarray) -> tuple[int, int] | None:
    """Detect the red '点击取消' badge of a frozen operator-deployment diamond."""
    if frame_720.ndim < 3 or frame_720.shape[0] < 560 or frame_720.shape[1] < 1200:
        return None
    gray_center = cv2.cvtColor(frame_720[270:380, 450:830], cv2.COLOR_BGR2GRAY)
    if float(gray_center.mean()) >= 95.0:
        return None
    sub = frame_720[20:560, 240:1200]
    b = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    r = sub[:, :, 2].astype(np.int16)
    red = (r >= 130) & ((r - g) >= 85) & ((r - b) >= 85)
    num, _, stats, centroids = cv2.connectedComponentsWithStats(red.astype(np.uint8), connectivity=8)
    best_idx = -1
    best_area = 0
    for idx in range(1, num):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if 1200 <= area <= 14000 and 40 <= w <= 165 and 35 <= h <= 135 and area > best_area:
            best_area = area
            best_idx = idx
    if best_idx < 0:
        return None
    return (240 + int(round(float(centroids[best_idx][0]))), 20 + int(round(float(centroids[best_idx][1]))))


def _is_resource_or_farm_stage(stage_code: str) -> bool:
    norm = str(stage_code or "").strip().upper()
    if not norm:
        return False
    if _RESOURCE_STAGE_PREFIX_RE.match(norm):
        return True
    return norm in {"ANNIHILATION", "龙门外环", "切尔诺伯格", "大骑士领郊外"}


_COPILOT_PRE_NAV_HINT = (
    "MAA Copilot 找不到「开始行动」按钮或关卡入口（当前画面大概率不在目标关卡页）。"
    "请优先调用 maa_navigate(target='stage', stage=...) 直达目标关卡详情页（或开启 auto_navigate=true 让 MAA 自动寻路，"
    "若为教学/特殊界面则用 ui_act 点选关卡让右下角出现「开始行动」），再调用 maa_copilot(target=..., formation=true)。"
)
_NAV_TASK_MAP: dict[str, list[str]] = {
    "home": ["Dafeiyu@GoHome"],
    "terminal": ["Dafeiyu@GoTerminal"],
    "operators": ["Dafeiyu@GoOperBox"],
    "infrast": ["Dafeiyu@GoInfrast"],
    "recruit": ["Dafeiyu@GoRecruit"],
    "depot": ["Dafeiyu@GoDepot"],
    "mission": ["Dafeiyu@GoMission"],
    "last_battle": ["Dafeiyu@GoTerminal", "Dafeiyu@GoLastBattle"],
}
_FORBIDDEN_NAV_TARGETS = frozenset({"gacha", "headhunt", "store", "mall", "shop", "recharge", "pay"})
_EVENT_STAGE_KEY_RE = re.compile(r"^[A-Za-z0-9]+-[A-Za-z0-9-]+$")
_VALID_ROGUELIKE_THEMES = frozenset({"Phantom", "Mizuki", "Sami", "Sarkaz", "JieGarden", "BlackFlow"})
_VALID_ROGUELIKE_MODES = frozenset({0, 1, 4, 5, 6, 7})
_MINIGAME_TASK_RE = re.compile(r"^(?:MiniGame@[A-Za-z0-9_@-]+|BlackFlowTemporary@Begin)$")
_UTILITY_CUSTOM_ACTIONS: dict[str, list[str]] = {
    "raise_potential": ["Dafeiyu@GoOperBox", "MiniGame@AutoRaisePotential@Begin"],
    "synthesize_materials": ["MiniGame@MaterialSynthesis@Begin"],
    "green_ticket_store": ["GreenTicket@Store@Begin"],
    "yellow_ticket_store": ["YellowTicket@Store@Begin"],
    "red_ticket_store": ["RedTicket@Store@Begin"],
    "visit_friends": ["VisitBegin"],
    "collect_mail": ["MailBegin"],
    "clue_exchange": ["EndOfClueExchangeBegin"],
    "sign_in_event": ["SignInEventBegin"],
    "mining_event": ["MiningActivitiesBegin"],
    "orundum_event": ["OrundumActivitiesBegin"],
    "free_recruit_event": ["RecruitingActivitiesBegin"],
    "special_access_event": ["SpecialAccessActivitiesBegin"],
    "gacha_once": ["GachaOnce"],
    "gacha_ten": ["GachaTenTimes"],
}
_GACHA_UTILITY_ACTIONS = frozenset({"gacha_once", "gacha_ten"})
_MAA_SUPPLIES_DIRECT_STAGES = frozenset(
    {
        "LS-5",
        "LS-6",
        "CE-5",
        "CE-6",
        "SK-5",
        "AP-5",
        "CA-5",
        "PR-A-1",
        "PR-A-2",
        "PR-B-1",
        "PR-B-2",
        "PR-C-1",
        "PR-C-2",
        "PR-D-1",
        "PR-D-2",
    }
)
_LOWER_SUPPLY_STAGE_RE = re.compile(r"^(LS|CE|SK|AP|CA)-([1-4])$")
_DAILY_MODULE_ALIASES: dict[str, str] = {
    "mail": "award",
    "collect_mail": "award",
    "mailbox": "award",
    "mission": "award",
    "missions": "award",
    "quest": "award",
    "quests": "award",
    "task": "award",
    "tasks": "award",
    "daily_award": "award",
    "free_recruit_event": "award",
    "sign_in_event": "award",
    "signin": "award",
    "sign_in": "award",
    "mining_event": "award",
    "orundum_event": "award",
    "special_access_event": "award",
    "credit_shop": "mall",
    "credit": "mall",
    "shop": "mall",
    "store": "mall",
    "visit_friends": "mall",
    "friends": "mall",
    "credit_visit": "mall",
    "base": "infrast",
    "infrastructure": "infrast",
    "clue_exchange": "infrast",
    "clues": "infrast",
    "reception": "infrast",
    "open_recruit": "recruit",
}
_SUPPLY_FAMILY_RE = re.compile(r"^(PR-[A-D]|LS|CE|SK|AP|CA)-", re.IGNORECASE)
_SUPPLY_OPEN_WEEKDAYS: dict[str, frozenset[int]] = {
    "LS": frozenset({0, 1, 2, 3, 4, 5, 6}),
    "CE": frozenset({1, 3, 5, 6}),
    "SK": frozenset({0, 2, 4, 5}),
    "AP": frozenset({0, 3, 5, 6}),
    "CA": frozenset({1, 2, 4, 6}),
    "PR-A": frozenset({0, 3, 4, 6}),
    "PR-B": frozenset({0, 1, 4, 5}),
    "PR-C": frozenset({2, 3, 5, 6}),
    "PR-D": frozenset({1, 2, 5, 6}),
}
_VALID_MAA_ROLES = frozenset({"Pioneer", "Warrior", "Tank", "Sniper", "Caster", "Medic", "Support", "Special"})
_PLAN_ACTION_MAP: dict[str, str] = {
    "deploy": "Deploy",
    "skill": "Skill",
    "skillusage": "SkillUsage",
    "skill_usage": "SkillUsage",
    "retreat": "Retreat",
    "speedup": "SpeedUp",
    "speed_up": "SpeedUp",
    "skilldaemon": "SkillDaemon",
    "skill_daemon": "SkillDaemon",
    "bullettime": "BulletTime",
    "bullet_time": "BulletTime",
    "output": "Output",
}
_PLAN_DIR_MAP: dict[str, str] = {
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
    "none": "None",
    "无": "None",
}
_MAA_ROLE_CANONICAL = {r.casefold(): r for r in _VALID_MAA_ROLES}


_STAGE_CODE_CANDIDATE_RE = re.compile(
    r"(?<![A-Z0-9/])((?:TR-S-\d+|PR-[A-D]-\d+|[A-Z]{1,4}\d{0,2}-\d{1,2}|\d{1,2}-\d{1,2}))(?![A-Z0-9/])",
    re.IGNORECASE,
)
_STAGE_DETAIL_HEADER_X_MIN = 720
_STAGE_DETAIL_HEADER_Y_MAX = 260


def _stage_token_matches(text: str, stage_code: str) -> bool:
    norm_txt = re.sub(r"\s+", "", str(text or "")).upper()
    norm_target = re.sub(r"\s+", "", str(stage_code or "")).upper()
    if not norm_txt or not norm_target:
        return False
    if norm_txt == norm_target:
        return True
    return re.search(rf"(?<![A-Z0-9-]){re.escape(norm_target)}(?![A-Z0-9-])", norm_txt) is not None


def _extract_stage_codes(text: str, gamedata: GameDataIndex | None = None) -> list[str]:
    norm = re.sub(r"\s*[-－—]\s*", "-", str(text or "")).upper()
    if not norm:
        return []
    # Clear common OCR word bleed before stage codes (e.g. "OPERATION 1-3" -> "N1-3")
    norm = re.sub(r"OPERAT[A-Z]{0,4}\s*", " ", norm)
    found: list[str] = []
    seen: set[str] = set()
    for match in _STAGE_CODE_CANDIDATE_RE.finditer(norm):
        token = match.group(1).upper()
        if token in seen:
            continue
        if gamedata is not None:
            row = gamedata.lookup_stage(token)
            if isinstance(row, dict) and row.get("code"):
                canon = str(row["code"]).upper()
                if canon not in seen:
                    seen.add(canon)
                    found.append(canon)
                continue
            # Strip 1-2 stray leading OCR characters (e.g. "N1-3" -> "1-3") if suffix resolves
            repaired_canon: str | None = None
            for trim in (1, 2):
                if len(token) > trim + 2 and token[:trim].isalpha():
                    sub_row = gamedata.lookup_stage(token[trim:])
                    if isinstance(sub_row, dict) and sub_row.get("code"):
                        repaired_canon = str(sub_row["code"]).upper()
                        break
            if repaired_canon is not None:
                if repaired_canon not in seen:
                    seen.add(repaired_canon)
                    found.append(repaired_canon)
                continue
            # Skip obvious 1-letter + digit OCR bleed ghost tokens (e.g. N1-3, I1-4)
            if re.fullmatch(r"[A-Z]\d+-\d+", token):
                continue
        head, _, _ = token.partition("-")
        if head.isdigit() and int(head) > 17:
            continue
        seen.add(token)
        found.append(token)
    return found


def _is_nearly_black_frame(frame: np.ndarray | None) -> bool:
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return False
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 and frame.shape[2] >= 3 else frame
    return float(gray.mean()) < 18.0


def _is_copilot_pre_battle_failure(combined: str) -> bool:
    if _COPILOT_FORMATION_FAILURE_RE.search(combined):
        return False
    if _COPILOT_START_ERROR_RE.search(combined):
        return True
    return "SubTaskError" in combined and not _COPILOT_IN_BATTLE_RE.search(combined)


def _elapsed_ms(t0: float) -> int:
    return max(0, int(round((time.perf_counter() - t0) * 1000.0)))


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
        ok=False,
        code=code,
        data=data or {},
        error=error,
        hint=hint,
        latency_ms=_elapsed_ms(t0),
        image_b64=image_b64,
    )


def _encode_frame_jpeg_b64(frame: np.ndarray | None, quality: int = 78) -> str | None:
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    try:
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(max(1, min(100, quality)))])
        if not ok:
            return None
        return base64.b64encode(encoded.tobytes()).decode("ascii")
    except Exception:
        return None


def _toml_literal(val: Any) -> str:
    """Serialize Python primitives, lists, and dicts (for OperProgress plans) as valid TOML 1.0."""
    if isinstance(val, dict):
        inner = ", ".join(
            f"{json.dumps(str(k), ensure_ascii=False)} = {_toml_literal(v)}"
            for k, v in val.items()
        )
        return f"{{{inner}}}"
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_toml_literal(item) for item in val) + "]"
    return json.dumps(val, ensure_ascii=False)


def _task_toml(task_type: str, params: dict[str, Any]) -> str:
    fields = "\n".join(f"{k} = {_toml_literal(v)}" for k, v in params.items())
    return f'[[tasks]]\ntype = "{task_type}"\n[tasks.params]\n{fields}\n'


def _strip_benign_metadata(obj: Any) -> Any:
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if (kl == "doc" and isinstance(v, dict)) or (kl in ("title", "description") and isinstance(v, str)):
                continue
            cleaned[k] = _strip_benign_metadata(v)
        return cleaned
    if isinstance(obj, list):
        return [_strip_benign_metadata(item) for item in obj]
    return obj


def _filter_maa_lines_for_safety(output: str) -> list[str]:
    """Filter raw MAA logs so benign copilot titles/doc metadata don't trigger false halts."""
    decoder = json.JSONDecoder()
    filtered: list[str] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or _METADATA_LINE_RE.match(line):
            continue
        brace = line.find("{")
        if brace != -1:
            try:
                parsed, end = decoder.raw_decode(line, brace)
                if isinstance(parsed, dict):
                    sanitized = _strip_benign_metadata(parsed)
                    rebuilt = f"{line[:brace].strip()} {json.dumps(sanitized, ensure_ascii=False)} {line[end:].strip()}".strip()
                    filtered.append(rebuilt)
                    continue
            except ValueError:
                pass
        cleaned = _INLINE_TITLE_RE.sub("", line).strip()
        if cleaned:
            filtered.append(cleaned)
    return filtered


def _extract_own_opers(output: str) -> list[dict[str, Any]] | None:
    decoder = json.JSONDecoder()
    for match in reversed(list(re.finditer(r'"own_opers"\s*:\s*(?=\[)', output))):
        try:
            own, _ = decoder.raw_decode(output, match.end())
        except ValueError:
            continue
        if isinstance(own, list) and all(isinstance(row, dict) for row in own):
            return [row for row in own if row.get("own", True)]
    return None


def _normalize_depot_items(container: Any) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if isinstance(container, list):
        for row in container:
            if not isinstance(row, dict):
                continue
            raw_count = row.get("have", row.get("count", row.get("num")))
            if raw_count is None or isinstance(raw_count, bool):
                continue
            try:
                count = int(raw_count)
            except (TypeError, ValueError):
                continue
            if count < 0:
                continue
            item_id = str(row.get("id", row.get("itemId", ""))).strip()
            name = str(row.get("name", "")).strip()
            if item_id or name:
                items.append({"id": item_id, "name": name or item_id, "count": count})
    elif isinstance(container, dict):
        for key, val in container.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool) and int(val) >= 0:
                items.append({"id": str(key), "name": str(key), "count": int(val)})
            elif isinstance(val, dict):
                raw_count = val.get("have", val.get("count", val.get("num")))
                if raw_count is None or isinstance(raw_count, bool):
                    continue
                try:
                    count = int(raw_count)
                except (TypeError, ValueError):
                    continue
                if count >= 0:
                    items.append({"id": str(val.get("id") or key), "name": str(val.get("name") or key), "count": count})
    items.sort(key=lambda r: (-r["count"], r["id"], r["name"]))
    return items


def _extract_depot_info(output: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    for match in re.finditer(r"DepotInfo\s*(?=\{)", output):
        try:
            obj, _ = decoder.raw_decode(output, match.end())
            if isinstance(obj, dict):
                candidates.append(obj)
        except ValueError:
            continue
    if not candidates:
        for line in output.splitlines():
            if "DepotInfo" not in line or (brace := line.find("{")) == -1:
                continue
            try:
                obj, _ = decoder.raw_decode(line, brace)
                if isinstance(obj, dict) and (obj.get("what") == "DepotInfo" or "items" in obj or "details" in obj):
                    candidates.append(obj)
            except ValueError:
                continue
    if not candidates:
        return None

    chosen = next(
        (c for c in reversed(candidates) if isinstance(c.get("details"), dict) and c["details"].get("done") is True),
        candidates[-1],
    )
    details = chosen["details"] if isinstance(chosen.get("details"), dict) else chosen
    done_flag = bool(details.get("done") is True) if isinstance(chosen.get("details"), dict) else bool(details.get("done", True))
    parsed_items: list[dict[str, Any]] = []

    arkplanner = details.get("arkplanner")
    if isinstance(arkplanner, dict):
        raw_ap = arkplanner.get("data", arkplanner)
        if isinstance(raw_ap, str):
            try:
                raw_ap = json.loads(raw_ap)
            except ValueError:
                raw_ap = {}
        if isinstance(raw_ap, dict) and "items" in raw_ap:
            parsed_items = _normalize_depot_items(raw_ap["items"])

    if not parsed_items and "items" in details:
        parsed_items = _normalize_depot_items(details["items"])
    if not parsed_items and "data" in details:
        raw_data = details["data"]
        if isinstance(raw_data, str):
            try:
                raw_data = json.loads(raw_data)
            except ValueError:
                raw_data = None
        if isinstance(raw_data, dict):
            parsed_items = _normalize_depot_items(raw_data.get("items", raw_data))
        elif isinstance(raw_data, list):
            parsed_items = _normalize_depot_items(raw_data)
    if not parsed_items and "items" in chosen:
        parsed_items = _normalize_depot_items(chosen["items"])

    if done_flag and parsed_items:
        scan_status = "complete"
    elif parsed_items:
        scan_status = "partial"
    else:
        scan_status = "failed"

    return {
        "done": done_flag,
        "scan_status": scan_status,
        "item_count": len(parsed_items),
        "total_quantity": sum(row["count"] for row in parsed_items),
        "items": parsed_items,
        "raw": chosen,
    }


def _is_activity_window_active(
    start_s: Any,
    expire_s: Any,
    tz_hours: Any = 8,
    *,
    now_utc: datetime | None = None,
) -> bool:
    """Strictly validate MAA activity timestamps (fail-closed on missing or malformed dates)."""
    if not start_s or not expire_s:
        return False
    try:
        tz = timezone(timedelta(hours=int(tz_hours))) if tz_hours is not None else timezone(timedelta(hours=8))
        dt_start = datetime.strptime(str(start_s).strip(), "%Y/%m/%d %H:%M:%S").replace(tzinfo=tz)
        dt_end = datetime.strptime(str(expire_s).strip(), "%Y/%m/%d %H:%M:%S").replace(tzinfo=tz)
        cur = now_utc or datetime.now(timezone.utc)
        return dt_start <= cur <= dt_end
    except (TypeError, ValueError):
        return False


def parse_stage_activity_v2(
    raw: Any,
    *,
    server: str = "Official",
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Parse MAA StageActivityV2.json supporting single-layer & nested ``resourceCollection``."""
    cur_utc = now_utc or datetime.now(timezone.utc)
    if not isinstance(raw, dict):
        return {"active_side_stories": [], "active_minigames": [], "active_resources": [], "all_resources_open": False}

    official = raw.get(server) if isinstance(raw.get(server), dict) else (raw.get("Official") if isinstance(raw.get("Official"), dict) else {})
    side_stories: list[dict[str, Any]] = []
    raw_ss = official.get("sideStoryStage")
    if isinstance(raw_ss, dict):
        for key, entry in raw_ss.items():
            if not isinstance(entry, dict):
                continue
            act_info = entry.get("Activity") if isinstance(entry.get("Activity"), dict) else {}
            if not _is_activity_window_active(
                act_info.get("UtcStartTime"), act_info.get("UtcExpireTime"), act_info.get("TimeZone", 8), now_utc=cur_utc
            ):
                continue
            stages = [
                {"display": s.get("Display"), "value": s.get("Value"), "drop": s.get("Drop")}
                for s in (entry.get("Stages") or ())
                if isinstance(s, dict)
            ]
            side_stories.append(
                {
                    "key": str(key),
                    "title": str(act_info.get("Tip") or act_info.get("StageName") or key),
                    "expire_at": str(act_info.get("UtcExpireTime") or ""),
                    "stages": stages,
                }
            )

    minigames: list[dict[str, Any]] = []
    raw_mg = official.get("miniGame")
    if isinstance(raw_mg, list):
        for entry in raw_mg:
            if not isinstance(entry, dict):
                continue
            if not _is_activity_window_active(
                entry.get("UtcStartTime"), entry.get("UtcExpireTime"), entry.get("TimeZone", 8), now_utc=cur_utc
            ):
                continue
            minigames.append(
                {
                    "activity": str(entry.get("Activity") or ""),
                    "display": str(entry.get("Display") or ""),
                    "task_name": str(entry.get("Value") or ""),
                    "expire_at": str(entry.get("UtcExpireTime") or ""),
                }
            )

    resources: list[dict[str, Any]] = []
    raw_rc = official.get("resourceCollection")
    if isinstance(raw_rc, dict):
        # Single-layer official MAA format: {"Tip", "UtcStartTime", "UtcExpireTime", "TimeZone", "IsResourceCollection"}
        if any(k in raw_rc for k in ("UtcStartTime", "UtcExpireTime", "IsResourceCollection")):
            rc_enabled = raw_rc.get("IsResourceCollection", True)
            if bool(rc_enabled) and _is_activity_window_active(
                raw_rc.get("UtcStartTime"), raw_rc.get("UtcExpireTime"), raw_rc.get("TimeZone", 8), now_utc=cur_utc
            ):
                resources.append(
                    {
                        "key": "resourceCollection",
                        "activity": str(raw_rc.get("Tip") or "资源收集关卡全开"),
                        "expire_at": str(raw_rc.get("UtcExpireTime") or ""),
                        "stages": [
                            s.get("Value") if isinstance(s, dict) else str(s)
                            for s in (raw_rc.get("Stages") or ())
                        ],
                    }
                )
        else:
            for key, entry in raw_rc.items():
                if not isinstance(entry, dict):
                    continue
                act_info = entry.get("Activity") if isinstance(entry.get("Activity"), dict) else entry
                if not _is_activity_window_active(
                    act_info.get("UtcStartTime"), act_info.get("UtcExpireTime"), act_info.get("TimeZone", 8), now_utc=cur_utc
                ):
                    continue
                resources.append(
                    {
                        "key": str(key),
                        "activity": str(act_info.get("Tip") or key),
                        "expire_at": str(act_info.get("UtcExpireTime") or ""),
                        "stages": [s.get("Value") for s in (entry.get("Stages") or ()) if isinstance(s, dict)],
                    }
                )

    return {
        "active_side_stories": side_stories,
        "active_minigames": minigames,
        "active_resources": resources,
        "all_resources_open": bool(resources),
    }


def _names(rows: Any) -> list[str]:
    names: list[str] = []
    for row in rows if isinstance(rows, (list, tuple)) else ():
        name = row.get("name", "") if isinstance(row, dict) else row
        if isinstance(name, str) and name.strip() and (not isinstance(row, dict) or row.get("own", True)):
            names.append(name.strip())
    return list(dict.fromkeys(names))


def _missing_operators(content: dict[str, Any], owned: set[str]) -> tuple[list[str], bool, int]:
    required = _names(content.get("opers"))
    missing = [name for name in required if name not in owned]
    groups = [
        (str(group.get("name") or options[0]), options)
        for group in (content.get("groups") or ())
        if isinstance(group, dict) and (options := _names(group.get("opers")))
    ]
    available = owned.difference(required)
    assignments: dict[str, int] = {}

    def fit(index: int, tried: set[str]) -> bool:
        for name in groups[index][1]:
            if name not in available or name in tried:
                continue
            tried.add(name)
            if name not in assignments or fit(assignments[name], tried):
                assignments[name] = index
                return True
        return False

    missing_groups = [f"组·{group}" for idx, (group, _) in enumerate(groups) if not fit(idx, set())]
    return missing + missing_groups, len(missing) == 1 and not missing_groups, len(required) + len(groups)


def _safe_float(value: Any) -> float:
    try:
        num = float(value)
        return num if math.isfinite(num) else 0.0
    except (TypeError, ValueError, OverflowError):
        return 0.0


def _opt_nonneg_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = int(value)
    except (TypeError, ValueError):
        return None
    return num if num >= 0 else None


def _analyze_box_profile(box_rows: Any) -> dict[str, Any]:
    """Summarize operator Box elite/level posture and build a deterministic fingerprint."""
    owned_map: dict[str, dict[str, int | None]] = {}
    for row in box_rows if isinstance(box_rows, (list, tuple)) else ():
        if isinstance(row, dict):
            if not row.get("own", True):
                continue
            name = str(row.get("name") or "").strip()
            if not name:
                continue
            owned_map[name] = {
                "elite": _opt_nonneg_int(row.get("elite")),
                "level": _opt_nonneg_int(row.get("level")),
            }
        elif isinstance(row, str) and row.strip():
            owned_map[row.strip()] = {"elite": None, "level": None}

    has_level_info = any(
        info["elite"] is not None or info["level"] is not None for info in owned_map.values()
    )
    if has_level_info and owned_map:
        max_elite: int | None = max((info["elite"] or 0) for info in owned_map.values())
        effective_levels = sorted(
            ((info["elite"] or 0) * 55 + (info["level"] or 1) for info in owned_map.values()),
            reverse=True,
        )
        top_slice = effective_levels[:6]
        top_avg_level: float | None = round(sum(top_slice) / max(1, len(top_slice)), 1)
        is_low_level_account = bool(max_elite == 0 and top_avg_level < 35.0)
    else:
        max_elite = None
        top_avg_level = None
        is_low_level_account = False

    fp_payload = json.dumps(
        sorted((name, info["elite"], info["level"]) for name, info in owned_map.items()),
        ensure_ascii=False,
    )
    fingerprint = hashlib.sha1(fp_payload.encode("utf-8")).hexdigest()[:12]
    return {
        "owned_count": len(owned_map),
        "owned_map": owned_map,
        "has_level_info": has_level_info,
        "max_elite": max_elite,
        "top_avg_level": top_avg_level,
        "is_low_level_account": is_low_level_account,
        "fingerprint": fingerprint,
    }


def _infer_oper_requirement(oper: dict[str, Any]) -> tuple[int, int]:
    """Infer minimum (elite, level) implied by a PRTS operator entry."""
    req_elite = 0
    req_level = 0
    skill = _opt_nonneg_int(oper.get("skill"))
    if skill == 2:
        req_elite = max(req_elite, 1)
    elif skill is not None and skill >= 3:
        req_elite = max(req_elite, 2)

    reqs = oper.get("requirements")
    if isinstance(reqs, dict):
        elite = _opt_nonneg_int(reqs.get("elite"))
        if elite is not None:
            req_elite = max(req_elite, elite)
        level = _opt_nonneg_int(reqs.get("level"))
        if level is not None and level > 0:
            req_level = max(req_level, level)
        skill_lv = _opt_nonneg_int(reqs.get("skill_level"))
        if skill_lv is not None:
            if skill_lv >= 8:
                req_elite = max(req_elite, 2)
            elif skill_lv >= 5:
                req_elite = max(req_elite, 1)
        module = _opt_nonneg_int(reqs.get("module"))
        if module is not None and module > 0:
            req_elite = max(req_elite, 2)

    return req_elite, req_level


def _evaluate_copilot_fit(
    content: dict[str, Any],
    *,
    profile: dict[str, Any],
    title: str,
    details: str,
    failed_count: int = 0,
) -> dict[str, Any]:
    """Evaluate PRTS copilot viability against current Box elite/level, support cap, and history."""
    owned_map: dict[str, dict[str, int | None]] = profile["owned_map"]
    owned_names = set(owned_map.keys())
    missing, support, count = _missing_operators(content, owned_names)

    combined_text = f"{title} {details}".strip()
    high_stat_text = bool(_HIGH_STAT_RE.search(combined_text))
    low_end_text = bool(_LOW_END_RE.search(combined_text))
    warnings: list[str] = []

    raw_opers = [row for row in (content.get("opers") or ()) if isinstance(row, dict)]
    fixed_names = {str(op.get("name") or "").strip() for op in raw_opers if str(op.get("name") or "").strip()}
    missing_fixed = set(fixed_names).difference(owned_names)

    max_elite_gap = 0
    max_level_gap = 0
    support_blocked = False
    has_level_info = bool(profile["has_level_info"])
    box_max_elite = profile["max_elite"]

    if has_level_info:
        for op in raw_opers:
            name = str(op.get("name") or "").strip()
            if not name:
                continue
            req_elite, req_level = _infer_oper_requirement(op)
            if name in owned_map:
                own_elite = owned_map[name]["elite"] or 0
                own_level = owned_map[name]["level"] or 1
                if req_elite > own_elite:
                    max_elite_gap = max(max_elite_gap, req_elite - own_elite)
                elif req_elite == own_elite and req_level > own_level:
                    max_level_gap = max(max_level_gap, req_level - own_level)
            elif name in missing_fixed and support and box_max_elite is not None:
                if req_elite > box_max_elite or (count <= 2 and _E2_TEXT_RE.search(combined_text) and box_max_elite < 2):
                    support = False
                    support_blocked = True

    if support_blocked:
        warnings.append(f"当前账号最高仅精{box_max_elite}，助战受同等精英上限限制，无法借用该高练/高技能干员")
    if max_elite_gap > 0:
        warnings.append(f"作业要求精{max_elite_gap}以上干员或二/三技能，当前练度尚未达到")
    elif max_level_gap >= 15:
        warnings.append(f"作业要求干员等级高出当前约 {max_level_gap} 级，存在扛不住或输出不够风险")

    is_low_level = bool(profile["is_low_level_account"])
    fit_tier = 0
    fit_label = "recommended"

    if max_elite_gap > 0 or max_level_gap >= 15 or support_blocked:
        fit_tier = 3
        fit_label = "unmet_requirement"
    elif is_low_level and ((0 < count <= 3 and not low_end_text) or high_stat_text):
        fit_tier = 2 if count <= 1 else 1
        fit_label = "risky_low_op"
        warnings.append(
            f"仅 {count} 人少人作业或含高练标签，当前账号处于精0低练期，单卡练度压力大，优先选人数更多的低配作业"
        )

    failed_recently = failed_count > 0
    if failed_recently:
        warnings.append(f"该作业在当前练度下近期已失败 {failed_count} 次，请改选人数更多/低练作业或先升级干员")

    return {
        "missing": missing,
        "support": support,
        "count": count,
        "fit_tier": fit_tier,
        "fit_label": fit_label,
        "is_low_end_tag": low_end_text,
        "failed_recently": failed_recently,
        "warnings": warnings,
    }


class MaaToolkit:
    """High-level MAA automation tools and PRTS Copilot search engine."""

    def __init__(
        self,
        ctrl: DeviceControllerProtocol,
        runner: MaaRunnerProtocol,
        memory: MemoryStoreProtocol,
        guard: SafetyGuardProtocol,
        gamedata: GameDataIndex,
        device_lock: DeviceLock,
        maa_config_dir: Path = Path("/maa_state/config"),
        *,
        prts_cache_dir: Path | None = None,
        ocr: Any = None,
        maa_resource_dir: Path | None = None,
        perception: Any = None,
        hud_parser: Any = None,
        ui_navigator: Any | None = None,
        on_observation: Callable[[Any, np.ndarray], None] | None = None,
        dataset_recorder: Any = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        skip_poll_interval_s: float = 3.0,
        skip_confirm_wait_s: float = 0.7,
        skip_cooldown_s: float = 2.0,
    ) -> None:
        self.ctrl = ctrl
        self.runner = runner
        self.memory = memory
        self.guard = guard
        self.gamedata = gamedata
        self.device_lock = device_lock
        self.maa_config_dir = Path(maa_config_dir).resolve()
        self._prts_cache_dir = Path(prts_cache_dir).resolve() if prts_cache_dir is not None else None
        self._ocr = ocr
        self._perception = perception
        self._hud_parser = hud_parser
        self._ui_navigator = ui_navigator
        self._on_observation = on_observation
        self._dataset_recorder = dataset_recorder
        self._sleep = sleep_fn
        self._maa_resource_dir = (
            Path(maa_resource_dir).resolve()
            if maa_resource_dir is not None
            else (self.maa_config_dir.parent / "data" / "resource").resolve()
        )
        self._skip_poll_interval_s = max(0.01, float(skip_poll_interval_s))
        self._skip_confirm_wait_s = max(0.01, float(skip_confirm_wait_s))
        self._skip_cooldown_s = max(0.01, float(skip_cooldown_s))
        self._pause_stall_s: float = 12.0
        self._skip_tpl: np.ndarray | None = None
        self._skip_confirm_tpl: np.ndarray | None = None
        self._skip_tpl_loaded = False
        self._copilot_stage_ids: dict[str, str] = {}
        self._event_stage_tasks: dict[str, str] | None = None
        mem_root = getattr(self.memory, "base_dir", None)
        if not isinstance(mem_root, (Path, str)):
            mem_root = getattr(self.memory, "root", None)
        base_dir = Path(mem_root).resolve() if isinstance(mem_root, (Path, str)) else self.maa_config_dir.parent
        self._failed_copilots_path = base_dir / "failed_copilots.json"
        self._stage_failures_path = base_dir / "stage_failures.json"
        self._daily_module_guard_path = base_dir / "daily_module_guard.json"
        self._daily_guard_lock = threading.Lock()
        self._stop_checker: Callable[[], bool] | None = None

    def set_stop_checker(self, checker: Callable[[], bool] | None) -> None:
        """Register an external stop-signal callback (e.g. AutonomyRuntime stop event)."""
        self._stop_checker = checker

    def _is_stop_requested(self) -> bool:
        if self.guard.is_halted():
            return True
        if callable(self._stop_checker):
            try:
                return bool(self._stop_checker())
            except Exception:
                return False
        return False

    def _load_daily_module_guard(self) -> dict[str, Any]:
        today = _arknights_game_day()
        default = {
            "day": today,
            "visit_friends_done": False,
            "visit_friends_blocked": False,
            "blocked_infrast_facilities": [],
        }
        with self._daily_guard_lock:
            raw = read_json_safe(self._daily_module_guard_path, default=None)
            if not isinstance(raw, dict) or str(raw.get("day") or "") != today:
                return default
            blocked = [
                str(fac)
                for fac in (raw.get("blocked_infrast_facilities") or [])
                if str(fac) in _DEFAULT_INFRAST_FACILITIES
            ]
            return {
                "day": today,
                "visit_friends_done": bool(raw.get("visit_friends_done", False)),
                "visit_friends_blocked": bool(raw.get("visit_friends_blocked", False)),
                "blocked_infrast_facilities": list(dict.fromkeys(blocked)),
            }

    def _update_daily_module_guard(
        self,
        *,
        modules_run: Sequence[str],
        attempted_visit_friends: bool,
        diag_text: str,
        had_error: bool,
    ) -> None:
        if not modules_run and not diag_text:
            return
        today = _arknights_game_day()
        has_subtask_err = "SubTaskError" in diag_text
        newly_blocked_facs: list[str] = []
        if has_subtask_err or had_error:
            for task_name, fac_name in _INFRAST_TASK_TO_FACILITY.items():
                if task_name in diag_text:
                    newly_blocked_facs.append(fac_name)

        visit_failed = bool(
            (has_subtask_err or had_error)
            and any(marker in diag_text for marker in _VISIT_FRIENDS_ERR_MARKERS)
        )
        if "Reception" in newly_blocked_facs:
            visit_failed = True

        with self._daily_guard_lock:
            raw = read_json_safe(self._daily_module_guard_path, default=None)
            if isinstance(raw, dict) and str(raw.get("day") or "") == today:
                state = {
                    "day": today,
                    "visit_friends_done": bool(raw.get("visit_friends_done", False)),
                    "visit_friends_blocked": bool(raw.get("visit_friends_blocked", False)),
                    "blocked_infrast_facilities": [
                        str(f) for f in (raw.get("blocked_infrast_facilities") or []) if str(f) in _DEFAULT_INFRAST_FACILITIES
                    ],
                }
            else:
                state = {
                    "day": today,
                    "visit_friends_done": False,
                    "visit_friends_blocked": False,
                    "blocked_infrast_facilities": [],
                }
            changed = False
            for fac in newly_blocked_facs:
                if fac not in state["blocked_infrast_facilities"]:
                    state["blocked_infrast_facilities"].append(fac)
                    changed = True
            if visit_failed and not state["visit_friends_blocked"]:
                state["visit_friends_blocked"] = True
                changed = True
            elif attempted_visit_friends and "mall" in modules_run and not had_error and not visit_failed:
                if not state["visit_friends_done"]:
                    state["visit_friends_done"] = True
                    changed = True
            if changed:
                try:
                    atomic_write_json(self._daily_module_guard_path, state)
                except Exception:
                    pass

    def _screencap_fresh(self, *, allow_stale: bool = False) -> np.ndarray | None:
        """Capture a fresh frame bypassing external_maa_busy throttling when supported."""
        try:
            return self.ctrl.screencap_bgr(max_age=0.0, allow_stale=allow_stale, bypass_throttle=True)
        except TypeError:
            return self.ctrl.screencap_bgr(max_age=0.0, allow_stale=allow_stale)

    def _ensure_skip_templates(self) -> None:
        if self._skip_tpl_loaded:
            return
        self._skip_tpl_loaded = True
        btn_path = self._maa_resource_dir / "template" / "Battle" / "Plot" / "SkipThePreBattlePlot.png"
        cfm_path = self._maa_resource_dir / "template" / "Battle" / "Plot" / "SkipThePreBattlePlotConfirm.png"
        if btn_path.is_file():
            img = cv2.imread(str(btn_path), cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                self._skip_tpl = img
        if cfm_path.is_file():
            img = cv2.imread(str(cfm_path), cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                self._skip_confirm_tpl = img

    def _has_skip_templates(self) -> bool:
        self._ensure_skip_templates()
        return self._skip_tpl is not None or self._skip_confirm_tpl is not None

    def _sanitize_maa_avatar_cache(self) -> list[str]:
        """Remove pitch-black or cross-operator duplicate 60x60 avatars cached under modal/lag frames."""
        avatars_dir = self._maa_resource_dir.parent / "cache" / "avatars"
        if not avatars_dir.is_dir():
            return []
        purged: list[str] = []
        valid: list[tuple[float, Path, np.ndarray]] = []
        for p in sorted(avatars_dir.glob("*.png")):
            try:
                img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if img is None or img.shape != (60, 60, 3) or float(img.mean()) < 28.0:
                    p.unlink(missing_ok=True)
                    purged.append(p.name)
                    continue
                valid.append((p.stat().st_mtime, p, img))
            except Exception:
                continue

        valid.sort(key=lambda item: (item[0], item[1].name))
        kept: list[tuple[Path, np.ndarray]] = []
        for _, p, img in valid:
            is_dup = False
            for _, k_img in kept:
                try:
                    score = float(cv2.matchTemplate(k_img[:32, :32], img[:32, :32], cv2.TM_CCOEFF_NORMED)[0, 0])
                    if score >= 0.82:
                        is_dup = True
                        break
                except Exception:
                    continue
            if is_dup:
                try:
                    p.unlink(missing_ok=True)
                    purged.append(p.name)
                except Exception:
                    pass
            else:
                kept.append((p, img))

        if purged:
            logger.warning("purged corrupted/duplicate MaaCore avatar cache entries: %s", purged)
        return purged

    @staticmethod
    def _normalize_720(frame_bgr: np.ndarray) -> np.ndarray:
        bgr = (
            cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
            if frame_bgr.ndim == 2
            else np.ascontiguousarray(frame_bgr[:, :, :3])
        )
        if bgr.shape[:2] != (SCREEN_HEIGHT, SCREEN_WIDTH):
            return cv2.resize(bgr, (SCREEN_WIDTH, SCREEN_HEIGHT), interpolation=cv2.INTER_AREA)
        return bgr

    def _safe_ocr_crop(self, crop: np.ndarray) -> tuple[str, float]:
        if self._ocr is None or not getattr(self._ocr, "ready", True) or crop.size == 0:
            return "", 0.0
        try:
            res = self._ocr.recognize_crop(crop)
            if isinstance(res, (tuple, list)) and len(res) == 2:
                return str(res[0] or ""), float(res[1] or 0.0)
        except Exception:
            pass
        return "", 0.0

    def _detect_skip_button(self, frame_720: np.ndarray) -> tuple[int, int] | None:
        self._ensure_skip_templates()
        x1, y1, x2, y2 = _SKIP_BTN_ROI
        crop = frame_720[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        if (
            self._skip_tpl is not None
            and crop.shape[0] >= self._skip_tpl.shape[0]
            and crop.shape[1] >= self._skip_tpl.shape[1]
        ):
            res = cv2.matchTemplate(crop, self._skip_tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val >= 0.68:
                th, tw = self._skip_tpl.shape[:2]
                return (x1 + int(max_loc[0]) + tw // 2, y1 + int(max_loc[1]) + th // 2)
        if self._ocr is not None and getattr(self._ocr, "ready", True):
            ox1, oy1, ox2, oy2 = _SKIP_BTN_OCR_ROI
            ocr_crop = frame_720[oy1:oy2, ox1:ox2]
            if ocr_crop.size > 0:
                if type(self._ocr).__name__ == "PPOCREngine":
                    gray = cv2.cvtColor(ocr_crop, cv2.COLOR_BGR2GRAY)
                    if float(np.std(gray)) < 12.0 or float(np.mean(gray >= 180)) < 0.012:
                        return None
                txt, conf = self._safe_ocr_crop(ocr_crop)
                if txt and conf >= 0.50 and _SKIP_BTN_TEXT_RE.search(txt):
                    return _SKIP_BTN_FALLBACK_XY
        return None

    def _detect_skip_confirm(self, frame_720: np.ndarray) -> tuple[int, int] | None:
        self._ensure_skip_templates()
        x1, y1, x2, y2 = _SKIP_CONFIRM_ROI
        crop = frame_720[y1:y2, x1:x2]
        if (
            crop.size > 0
            and self._skip_confirm_tpl is not None
            and crop.shape[0] >= self._skip_confirm_tpl.shape[0]
            and crop.shape[1] >= self._skip_confirm_tpl.shape[1]
        ):
            res = cv2.matchTemplate(crop, self._skip_confirm_tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val >= 0.55:
                ch, cw = self._skip_confirm_tpl.shape[:2]
                return (x1 + int(max_loc[0]) + cw // 2, y1 + int(max_loc[1]) + ch // 2)
        if self._ocr is not None and getattr(self._ocr, "ready", True):
            bx1, by1, bx2, by2 = _SKIP_CONFIRM_BANNER_ROI
            banner = frame_720[by1:by2, bx1:bx2]
            txt, conf = self._safe_ocr_crop(banner)
            if txt and conf >= 0.45 and _SKIP_CONFIRM_TEXT_RE.search(txt):
                inline_xy = _detect_inline_skip_confirm_xy(frame_720)
                if inline_xy is not None:
                    return inline_xy
                return _SKIP_CONFIRM_FALLBACK_XY
        return None

    def _watcher_tap(self, x: int, y: int) -> bool:
        """Tap while DeviceLock is already held by the current operation."""
        ix, iy = int(x), int(y)
        try:
            return bool(self.ctrl.tap(ix, iy, acquire_lock=False))  # type: ignore[call-arg]
        except TypeError:
            return bool(self.ctrl.tap(ix, iy))

    def _unlocked_swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 380) -> bool:
        """Swipe while DeviceLock is already held by the current operation."""
        try:
            return bool(
                self.ctrl.swipe(  # type: ignore[call-arg]
                    int(x1), int(y1), int(x2), int(y2), duration_ms=int(duration_ms), acquire_lock=False
                )
            )
        except TypeError:
            return bool(self.ctrl.swipe(int(x1), int(y1), int(x2), int(y2), int(duration_ms)))

    def _copilot_story_watcher(
        self, stop_event: threading.Event, stats: dict[str, Any], input_lock: threading.Lock,
    ) -> None:
        """Companion watcher that skips in-battle story cutscenes and tracks HUD kill progress."""
        native_owns_pause = isinstance(self.runner, PersistentMaaCoreBackend)

        def tap(x: int, y: int) -> bool:
            with input_lock:
                if stop_event.is_set() or self.guard.is_halted():
                    return False
                return self._watcher_tap(x, y)

        skip_streak = 0
        confirm_streak = 0
        tick = 0
        last_pause_sig: tuple[int | None, int | None, bool] | None = None
        paused_since: float | None = None
        pause_recoveries = 0
        prev_thumb: np.ndarray | None = None
        zero_hp_streak = 0
        sub_state: BattleSubState | None = None
        while not stop_event.is_set() and not self.guard.is_halted():
            if stop_event.wait(self._skip_poll_interval_s):
                break
            tick += 1
            try:
                frame = self.ctrl.screencap_bgr(max_age=0.8, allow_stale=False)
                if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
                    skip_streak = 0
                    confirm_streak = 0
                    continue
                frame_720 = self._normalize_720(frame)

                if _is_nearly_black_frame(frame_720):
                    skip_streak = confirm_streak = 0
                    continue

                if tick % 2 == 0 and self._hud_parser is not None and (
                    "max_kills" in stats or "pause_recoveries" in stats
                ):
                    try:
                        thumb = cv2.resize(
                            cv2.cvtColor(frame_720, cv2.COLOR_BGR2GRAY),
                            (64, 36),
                            interpolation=cv2.INTER_AREA,
                        )
                        frame_delta = (
                            float(np.abs(thumb.astype(np.int16) - prev_thumb.astype(np.int16)).mean())
                            if prev_thumb is not None
                            else 99.0
                        )
                        prev_thumb = thumb

                        hud = self._hud_parser.parse_hud(frame_720)
                        sub_state = hud.sub_state
                        if hud.sub_state == BattleSubState.DEFEAT:
                            stats["saw_defeat"] = True
                        elif hud.sub_state == BattleSubState.VICTORY:
                            stats["saw_victory"] = True
                        if hud.sub_state == BattleSubState.FREE_COMBAT:
                            if hud.hp == 0 and hud.enemies_total and hud.enemies_left:
                                zero_hp_streak += 1
                                if zero_hp_streak >= 2:
                                    stats["confirmed_zero_hp"] = True
                            else:
                                zero_hp_streak = 0
                            if hud.enemies_total and hud.enemies_total > 0 and hud.enemies_left is not None:
                                kills = max(0, int(hud.enemies_total) - int(hud.enemies_left))
                                prev_k = stats.get("max_kills")
                                stats["max_kills"] = kills if prev_k is None else max(int(prev_k), kills)
                                stats["enemies_total"] = int(hud.enemies_total)
                            if hud.hp is not None:
                                prev_hp = stats.get("min_hp")
                                stats["min_hp"] = int(hud.hp) if prev_hp is None else min(int(prev_hp), int(hud.hp))

                        cancel_xy = (
                            _detect_deploy_cancel_badge_xy(frame_720)
                            if (
                                hud.paused
                                or hud.sub_state == BattleSubState.MODAL_OBSTRUCTED
                                or (hud.dp is not None and hud.enemies_left is None)
                            )
                            else None
                        )
                        is_stalled_pause = bool(
                            (hud.sub_state == BattleSubState.FREE_COMBAT and hud.paused)
                            or (cancel_xy is not None and hud.dp is not None)
                        )
                        if is_stalled_pause and pause_recoveries < 6:
                            sig = (hud.dp, hud.enemies_left, cancel_xy is not None)
                            now_m = time.monotonic()
                            if sig == last_pause_sig and frame_delta < 2.5:
                                if paused_since is None:
                                    paused_since = now_m
                                elif (now_m - paused_since) >= self._pause_stall_s:
                                    if native_owns_pause:
                                        # Stop the stuck job while MaaCore still owns the device.
                                        # A late tap here could cancel a valid deployment.
                                        with input_lock:
                                            if not stop_event.is_set() and not self.guard.is_halted():
                                                stats["deploy_stalled"] = True
                                                self.runner.cancel()
                                        return
                                    if cancel_xy is not None:
                                        tap(*cancel_xy)
                                        logger.warning(
                                            "copilot watcher tapped deploy-cancel=%s on frozen diamond dp=%s (recovery=%d/6)",
                                            cancel_xy,
                                            hud.dp,
                                            pause_recoveries + 1,
                                        )
                                        if not stop_event.wait(0.4):
                                            fresh2 = self._screencap_fresh(allow_stale=True)
                                            if isinstance(fresh2, np.ndarray) and fresh2.size > 0:
                                                hud2 = self._hud_parser.parse_hud(self._normalize_720(fresh2))
                                                if hud2.paused:
                                                    tap(1210, 48)
                                    else:
                                        tap(1210, 48)
                                        logger.warning(
                                            "copilot watcher tapped unpause (1210, 48) on stalled PAUSE dp=%s left=%s (recovery=%d/6)",
                                            hud.dp,
                                            hud.enemies_left,
                                            pause_recoveries + 1,
                                        )
                                    pause_recoveries += 1
                                    stats["pause_recoveries"] = pause_recoveries
                                    paused_since = now_m
                            else:
                                last_pause_sig = sig
                                paused_since = now_m
                        else:
                            last_pause_sig = None
                            paused_since = None
                    except Exception as exc:
                        logger.debug("copilot HUD probe failed: %s", exc)

                if stats["skips"] >= 12 or (
                    native_owns_pause
                    and sub_state in (BattleSubState.FREE_COMBAT, BattleSubState.VICTORY, BattleSubState.DEFEAT)
                ):
                    skip_streak = confirm_streak = 0
                    continue
                confirm_xy = self._detect_skip_confirm(frame_720)
                if confirm_xy is not None:
                    confirm_streak += 1
                    skip_streak = 0
                    if confirm_streak >= 2:
                        tap(*confirm_xy)
                        stats["skips"] += 1
                        confirm_streak = 0
                        logger.info(
                            "copilot story watcher tapped confirm=%s (total=%d)",
                            confirm_xy,
                            stats["skips"],
                        )
                        if stop_event.wait(self._skip_cooldown_s):
                            break
                    continue
                confirm_streak = 0

                skip_xy = self._detect_skip_button(frame_720)
                if skip_xy is None:
                    skip_streak = 0
                    continue
                skip_streak += 1
                if skip_streak < 2:
                    continue

                skip_streak = 0
                tap(*skip_xy)
                if stop_event.wait(self._skip_confirm_wait_s):
                    break
                cfm_xy: tuple[int, int] | None = None
                fresh = self._screencap_fresh(allow_stale=False)
                if isinstance(fresh, np.ndarray) and fresh.size > 0:
                    cfm_xy = self._detect_skip_confirm(self._normalize_720(fresh))
                    if cfm_xy is not None:
                        tap(*cfm_xy)
                stats["skips"] += 1
                logger.info(
                    "copilot story watcher tapped skip=%s confirm=%s (total=%d)",
                    skip_xy,
                    cfm_xy,
                    stats["skips"],
                )
                if stop_event.wait(self._skip_cooldown_s):
                    break
            except Exception as exc:
                logger.warning("copilot story watcher tick error: %s", exc)
                skip_streak = 0
                confirm_streak = 0

    @contextmanager
    def _watch_copilot(self, enabled: bool, stats: dict[str, Any]) -> Iterator[None]:
        if not enabled:
            yield
            return
        stop_event = threading.Event()
        input_lock = threading.Lock()
        watcher = threading.Thread(
            target=self._copilot_story_watcher,
            args=(stop_event, stats, input_lock),
            name="dafeiyu-copilot-story-watcher",
            daemon=True,
        )
        watcher.start()
        try:
            yield
        finally:
            stop_event.set()
            # Finish an in-progress ADB tap before releasing DeviceLock.
            with input_lock:
                pass
            watcher.join(timeout=2.0)

    def _load_failed_copilots(self) -> dict[str, dict[str, Any]]:
        raw = read_json_safe(self._failed_copilots_path, default={})
        if not isinstance(raw, dict):
            return {}
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}

    def _record_copilot_failure(self, prts_id: str, error_text: str) -> None:
        if not prts_id:
            return
        profile = _analyze_box_profile(self.memory.get_box())
        fp = str(profile["fingerprint"])
        records = self._load_failed_copilots()
        prev = records.get(prts_id, {})
        prev_count = int(prev.get("fail_count", 0) or 0) if prev.get("fingerprint") == fp else 0
        records[prts_id] = {
            "fingerprint": fp,
            "fail_count": prev_count + 1,
            "last_error": str(error_text or "")[:120],
            "updated_at": int(time.time()),
        }
        try:
            atomic_write_json(self._failed_copilots_path, records)
        except OSError:
            pass

    def _clear_copilot_failure(self, prts_id: str) -> None:
        if not prts_id or not self._failed_copilots_path.is_file():
            return
        records = self._load_failed_copilots()
        if prts_id in records:
            records.pop(prts_id, None)
            try:
                atomic_write_json(self._failed_copilots_path, records)
            except OSError:
                pass

    def _load_stage_failures(self) -> dict[str, dict[str, Any]]:
        raw = read_json_safe(self._stage_failures_path, default={})
        if not isinstance(raw, dict):
            return {}
        return {str(k).strip().upper(): dict(v) for k, v in raw.items() if isinstance(v, dict) and str(k).strip()}

    def _record_stage_failure(self, stage_code: str, target: str, error_text: str) -> dict[str, Any]:
        norm = str(stage_code or "").strip().upper()
        if not norm or _is_resource_or_farm_stage(norm):
            return {"stage_code": norm, "fail_count": 0, "tripped": False, "failed_targets": [], "last_error": ""}
        profile = _analyze_box_profile(self.memory.get_box())
        fp = str(profile["fingerprint"])
        records = self._load_stage_failures()
        prev = records.get(norm, {})
        same_fp = prev.get("fingerprint") == fp
        prev_count = int(prev.get("fail_count", 0) or 0) if same_fp else 0
        prev_targets = [str(t) for t in prev.get("failed_targets", []) if t] if same_fp else []
        clean_target = str(target or "").strip()
        if clean_target and clean_target not in prev_targets:
            prev_targets.append(clean_target)
        prev_targets = prev_targets[-10:]
        new_count = prev_count + 1
        entry = {
            "stage_code": norm,
            "fingerprint": fp,
            "fail_count": new_count,
            "failed_targets": prev_targets,
            "last_error": str(error_text or "")[:160],
            "updated_at": int(time.time()),
        }
        records[norm] = entry
        try:
            atomic_write_json(self._stage_failures_path, records)
        except OSError:
            pass
        return {
            **entry,
            "tripped": new_count >= _STAGE_FAILURE_BREAKER_THRESHOLD,
        }

    def _clear_stage_failure(self, stage_code: str) -> None:
        norm = str(stage_code or "").strip().upper()
        if not norm or not self._stage_failures_path.is_file():
            return
        records = self._load_stage_failures()
        if norm in records:
            records.pop(norm, None)
            try:
                atomic_write_json(self._stage_failures_path, records)
            except OSError:
                pass

    def get_stage_failure_status(self, stage_code: str = "") -> dict[str, Any]:
        """Inspect stage-level failure count & circuit-breaker state for the current operator Box."""
        profile = _analyze_box_profile(self.memory.get_box())
        fp = str(profile["fingerprint"])
        records = self._load_stage_failures()

        def _status_for(code: str, rec: dict[str, Any] | None) -> dict[str, Any]:
            if (
                not code
                or _is_resource_or_farm_stage(code)
                or self.memory.is_stage_3star_cleared(code)
                or not rec
                or rec.get("fingerprint") != fp
            ):
                return {
                    "stage_code": code,
                    "fail_count": 0,
                    "tripped": False,
                    "failed_targets": [],
                    "last_error": "",
                    "fingerprint": fp,
                }
            cnt = int(rec.get("fail_count", 0) or 0)
            return {
                "stage_code": code,
                "fail_count": cnt,
                "tripped": cnt >= _STAGE_FAILURE_BREAKER_THRESHOLD,
                "failed_targets": [str(t) for t in rec.get("failed_targets", []) if t],
                "last_error": str(rec.get("last_error") or ""),
                "fingerprint": fp,
            }

        if stage_code:
            norm = str(stage_code).strip().upper()
            return _status_for(norm, records.get(norm))

        active: dict[str, dict[str, Any]] = {}
        for code, rec in sorted(records.items()):
            st = _status_for(code, rec)
            if int(st["fail_count"]) > 0:
                active[code] = st
        return active

    def _run_runner(
        self, args: list[str], timeout_s: int, t0: float, *, is_copilot: bool = False
    ) -> tuple[str | None, ToolResult | None]:
        try:
            rc, stdout, stderr = self.runner.run_cli(args, timeout_s=timeout_s)
        except subprocess.TimeoutExpired:
            return None, _err(ErrorCode.TIMEOUT, "MAA 执行超时，作业已中止", t0)
        except OSError as exc:
            return None, _err(ErrorCode.MAA_FAILED, str(exc), t0)

        combined = "\n".join(part for part in (stdout, stderr) if part).strip()
        filtered_lines = _filter_maa_lines_for_safety(combined)
        safety = self.guard.check_screen_safety(filtered_lines)
        if not safety.safe:
            self.guard.halt(safety.reason)
            return None, _err(
                ErrorCode.SAFETY_BLOCKED, safety.reason, t0,
                data={"reason": safety.reason, "category": safety.category, **({"auth_required": True} if safety.category == "auth" else {})},
                hint="MAA 执行期间检测到安全敏感界面，已停机等待用户确认。",
            )
        if self.guard.is_halted():
            return None, _err(ErrorCode.GUARD_HALTED, self.guard.status().halt_reason or "安全保护已停机", t0)
        if rc == -9 or "cancelled" in stderr.lower() or "已取消" in stderr:
            return None, _err(ErrorCode.CANCELLED, "MAA 作业已被取消", t0, data={"returncode": rc})
        if rc == 124 or "timed out" in stderr.lower() or "超时" in stderr:
            clean_err_t = stderr.strip()
            t_data: dict[str, Any] = {
                "returncode": rc,
                "stall_timeout": "StallTimeout" in clean_err_t,
            }
            if clean_err_t:
                t_data["stderr"] = clean_err_t[:600]
            msg_t = f"MAA 执行超时：{clean_err_t.splitlines()[-1][:200]}" if clean_err_t else "MAA 执行超时，作业已中止"
            return None, _err(ErrorCode.TIMEOUT, msg_t, t0, data=t_data)
        filtered_text = "\n".join(filtered_lines)
        if rc != 0 or _MAA_FAILURE_RE.search(filtered_text):
            tail = [line[:200] for line in combined.splitlines()[-8:]]
            if is_copilot and _COPILOT_FORMATION_FAILURE_RE.search(combined):
                hint = "自动编队或助战选择失败（缺少干员/未刷出助战），建议换用其他作业或检查编队配置。"
            elif is_copilot and _is_copilot_pre_battle_failure(combined):
                hint = _COPILOT_PRE_NAV_HINT
            else:
                hint = ""
            err_msg = "MAA 作业执行失败"
            clean_stderr = stderr.strip()
            if clean_stderr:
                last_err_line = clean_stderr.splitlines()[-1][:240]
                if last_err_line and last_err_line != err_msg:
                    err_msg = f"{err_msg}：{last_err_line}"
            err_data: dict[str, Any] = {"returncode": rc, "tail": tail}
            if clean_stderr:
                err_data["stderr"] = clean_stderr[:600]
            return None, _err(ErrorCode.MAA_FAILED, err_msg, t0, data=err_data, hint=hint)
        return stdout or combined, None

    def _run_task_toml(self, toml_content: str, timeout_s: int, t0: float, *, verbose: bool = False) -> tuple[str | None, ToolResult | None]:
        stem = f"dafeiyu_{uuid.uuid4().hex[:12]}"
        toml_path = self.maa_config_dir / "tasks" / f"{stem}.toml"
        try:
            atomic_write_bytes(toml_path, toml_content.encode("utf-8"), save_backup=False)
            return self._run_runner(["run", stem, "--batch", *(["-v"] if verbose else [])], timeout_s=timeout_s, t0=t0)
        finally:
            toml_path.unlink(missing_ok=True)

    def _device_operation(self, command: str, t0: float, operation: Any) -> ToolResult:
        try:
            with self.device_lock.acquire(timeout_s=2.0, owner=command):
                if self.guard.is_halted():
                    return _err(ErrorCode.GUARD_HALTED, self.guard.status().halt_reason or "安全保护已停机", t0)
                if self.ctrl.external_maa_busy is True:
                    return _err(ErrorCode.DEVICE_BUSY, "设备正在执行其他 MAA 作业", t0)
                self.ctrl.set_external_maa_busy(True)
                try:
                    return operation()
                finally:
                    self.ctrl.set_external_maa_busy(False)
        except DeviceLockedError as exc:
            return _err(ErrorCode.DEVICE_BUSY, str(exc), t0)
        except Exception as exc:
            return _err(ErrorCode.MAA_FAILED, str(exc), t0)

    def maa_scan_box(self) -> ToolResult:
        """Run MAA ``OperBox`` scan and persist owned operators via ledger / memory gate."""
        t0 = time.perf_counter()

        def _op() -> ToolResult:
            ledger = getattr(self.memory, "ledger", None)
            epoch, op_seq = ledger.begin_device_op() if ledger is not None else (None, None)
            output, err = self._run_task_toml(_task_toml("OperBox", {"enable": True}), timeout_s=300, t0=t0, verbose=True)
            if err is not None or output is None:
                return err  # type: ignore[return-value]
            opers = _extract_own_opers(output)
            if opers is None or len(opers) == 0:
                return _err(ErrorCode.MAA_FAILED, "MAA 日志缺少有效的 own_opers 阵容", t0)
            if ledger is not None:
                commit_res = ledger.commit_box_scan(
                    opers,
                    scan_status="complete",
                    source="maa_scan_box",
                    account_epoch=epoch,
                    device_op_seq=op_seq,
                    enforce_monotonic=True,
                )
                if not commit_res.get("ok"):
                    return _err(ErrorCode.VERIFICATION_FAILED, str(commit_res.get("error") or "OperBox 校验失败"), t0)
            else:
                self.memory.save_box(opers)
            return ToolResult(ok=True, code=ErrorCode.OK, data={"count": len(opers), "operators": opers}, latency_ms=_elapsed_ms(t0))

        return self._device_operation("maa_scan_box", t0, _op)

    def maa_scan_depot(self) -> ToolResult:
        """Run MAA ``Depot`` scan and validate complete payload before committing."""
        t0 = time.perf_counter()

        def _op() -> ToolResult:
            ledger = getattr(self.memory, "ledger", None)
            epoch, op_seq = ledger.begin_device_op() if ledger is not None else (None, None)
            output, err = self._run_task_toml(_task_toml("Depot", {"enable": True}), timeout_s=300, t0=t0, verbose=True)
            if err is not None or output is None:
                return err  # type: ignore[return-value]
            depot = _extract_depot_info(output)
            if depot is None:
                return _err(ErrorCode.MAA_FAILED, "MAA 日志缺少有效的 DepotInfo 仓库数据", t0)
            if depot.get("scan_status") != "complete" or not depot.get("done") or not depot.get("items"):
                return _err(
                    ErrorCode.VERIFICATION_FAILED,
                    f"DepotInfo 扫描未完成或无有效物品（done={depot.get('done')}, status={depot.get('scan_status')}）",
                    t0,
                    data={"done": depot.get("done"), "scan_status": depot.get("scan_status")},
                )
            if ledger is not None:
                commit_res = ledger.commit_depot_scan(
                    depot["items"],
                    scan_status="complete",
                    source="maa_scan_depot",
                    account_epoch=epoch,
                    device_op_seq=op_seq,
                )
                if not commit_res.get("ok"):
                    return _err(ErrorCode.VERIFICATION_FAILED, str(commit_res.get("error") or "仓库账本落盘校验失败"), t0)
                saved = commit_res.get("snapshot")
                if hasattr(saved, "model_dump"):
                    depot["summary"] = {
                        "total_exp": int(saved.total_exp),
                        "permits_single": int(saved.permits_single),
                        "permits_ten": int(saved.permits_ten),
                        "selector_tickets": list(saved.selector_tickets),
                    }
            else:
                save_depot = getattr(self.memory, "save_depot", None)
                if callable(save_depot):
                    saved = save_depot(depot)
                    if hasattr(saved, "model_dump"):
                        depot["summary"] = {
                            "total_exp": int(saved.total_exp),
                            "permits_single": int(saved.permits_single),
                            "permits_ten": int(saved.permits_ten),
                            "selector_tickets": list(saved.selector_tickets),
                        }
            return ToolResult(ok=True, code=ErrorCode.OK, data=depot, latency_ms=_elapsed_ms(t0))

        return self._device_operation("maa_scan_depot", t0, _op)

    def _check_main_prereq_locked(self, stage_code: str, t0: float) -> ToolResult | None:
        cleared_raw = self.memory.get_cleared_stages()
        if not isinstance(cleared_raw, (set, frozenset, list, tuple)) or len(cleared_raw) == 0:
            return None
        cleared_upper = {str(x).upper() for x in cleared_raw}
        if stage_code.upper() in cleared_upper:
            return None

        # Check DAILY supply chain prerequisites (e.g. LS-2 requires LS-1) unless a higher stage in the same family is already cleared.
        supply_m = _SUPPLY_FAMILY_RE.match(stage_code.upper())
        if supply_m is not None and hasattr(self.gamedata, "stage_unlock_prereqs"):
            fam = supply_m.group(1).upper()
            try:
                target_num = int(stage_code.upper().rsplit("-", 1)[-1])
            except ValueError:
                target_num = 1
            higher_cleared = any(
                c.startswith(f"{fam}-")
                and c.rsplit("-", 1)[-1].isdigit()
                and int(c.rsplit("-", 1)[-1]) >= target_num
                for c in cleared_upper
            )
            if not higher_cleared:
                for pre in self.gamedata.stage_unlock_prereqs(stage_code) or ():
                    pre_up = str(pre).strip().upper()
                    if pre_up and pre_up not in cleared_upper:
                        return _err(
                            ErrorCode.BAD_ARGS,
                            f"关卡 {stage_code} 尚未解锁（前置关卡 {pre_up} 未通关）",
                            t0,
                            data={"stage": stage_code, "prereq": pre_up, "failure_category": "nav_failed"},
                            hint=f"资源关必须按阶数依次首通：请先通关前置关卡 {pre_up} 后，{stage_code} 才会出现在地图上！",
                        )

        adj = self.gamedata.adjacent_main_stages(stage_code)
        prev_stage = adj.get("prev")
        if prev_stage is None:
            return None

        # Trust non-quarantined Home HUD current_main_stage: if the game itself displays
        # current_main_stage at or beyond ``stage_code`` (e.g. HOME shows S2-2 while local
        # stage_facts missed 2-2), ``stage_code`` is already unlocked in-game and must NOT deadlock.
        cur_main_stage = ""
        cur_main_quarantined = False
        read_ledger_fn = getattr(self.memory, "read_ledger_snapshot", None)
        if callable(read_ledger_fn):
            try:
                lsnap = read_ledger_fn()
                cur_main_quarantined = "current_main_stage" in set(getattr(lsnap, "quarantined_fields", ()) or ())
                cur_main_stage = str(lsnap.to_account_snapshot().current_main_stage or "").strip()
            except Exception:
                cur_main_stage = ""
        if not cur_main_stage:
            get_snap_fn = getattr(self.memory, "get_snapshot", None)
            if callable(get_snap_fn):
                try:
                    snap_obj = get_snap_fn()
                    cur_main_stage = str(getattr(snap_obj, "current_main_stage", "") or "").strip()
                except Exception:
                    cur_main_stage = ""
        if cur_main_stage and not cur_main_quarantined:
            if cur_main_stage.upper() == stage_code.upper():
                return None
            target_row = self.gamedata.lookup_stage(stage_code) or {}
            cur_row = self.gamedata.lookup_stage(cur_main_stage) or {}
            target_ord = int(target_row.get("main_order") or 0)
            cur_ord = int(cur_row.get("main_order") or 0)
            if target_ord > 0 and cur_ord >= target_ord:
                return None

        prev_code = str(prev_stage.get("code", ""))
        max_cleared_order = max(
            ((self.gamedata.lookup_stage(str(c)) or {}).get("main_order") or -1)
            for c in cleared_raw
        )
        if (
            prev_code
            and prev_code.upper() not in cleared_upper
            and max_cleared_order >= 0
            and (prev_stage.get("main_order") or 0) > max_cleared_order
        ):
            return _err(
                ErrorCode.BAD_ARGS,
                f"关卡 {stage_code} 尚未解锁（前置关卡 {prev_code} 未通关）",
                t0,
                hint=(
                    f"主线必须按顺序推进：请先前往并通关前置关卡 {prev_code}"
                    f"（{prev_stage.get('name', '')}），通关后 {stage_code} 才会出现在地图上！"
                ),
            )
        return None

    def _post_nav_snapshot(self, t0: float) -> tuple[dict[str, Any], str | None, ToolResult | None]:
        if self._perception is None:
            return {}, None, None
        frame = self._screencap_fresh(allow_stale=False)
        if frame is None:
            return {}, None, None
        obs = self._perception.observe(frame, mode="full", draw_grid=True)
        safety = self.guard.check_screen_safety(obs.ocr_lines)
        img_b64 = base64.b64encode(obs.annotated_jpeg).decode("ascii") if obs.annotated_jpeg else None
        if not safety.safe:
            self.guard.halt(safety.reason)
            return {}, None, _err(
                ErrorCode.SAFETY_BLOCKED,
                safety.reason,
                t0,
                data={
                    "reason": safety.reason,
                    "category": safety.category,
                    **({"auth_required": True} if safety.category == "auth" else {}),
                },
                image_b64=img_b64,
            )
        if callable(self._on_observation):
            try:
                self._on_observation(obs, frame)
            except Exception:
                pass
        snap_data = {
            "marks": [
                {
                    "id": m.id,
                    "kind": m.kind,
                    "text": m.text,
                    "cx": m.cx,
                    "cy": m.cy,
                    "box": list(m.box),
                    "red_dot": m.has_red_dot,
                    "dimmed": m.dimmed,
                    "exhausted": m.exhausted,
                }
                for m in obs.marks
            ],
            "ocr_lines": list(obs.ocr_lines),
            "signature": obs.signature.model_dump(mode="json"),
            "has_spotlight": obs.has_spotlight,
            "spotlight_boxes": [list(b) for b in obs.spotlight_boxes],
        }
        return snap_data, img_b64, None

    @staticmethod
    def _is_detail_header_pos(cx: int, cy: int) -> bool:
        return cx >= _STAGE_DETAIL_HEADER_X_MIN and cy <= _STAGE_DETAIL_HEADER_Y_MAX

    def _scan_stage_xy_from_obs(
        self,
        obs: Any,
        frame: np.ndarray | None,
        stage_code: str,
        *,
        exclude_detail_header: bool = True,
    ) -> tuple[int, int] | None:
        marks = getattr(obs, "marks", ()) or ()
        # Level 1: Direct OCR/merged mark match
        for mark in marks:
            if exclude_detail_header and self._is_detail_header_pos(int(mark.cx), int(mark.cy)):
                continue
            if _stage_token_matches(getattr(mark, "text", ""), stage_code):
                return int(mark.cx), int(mark.cy)

        # Level 2 (A2): Crop & 1.5x upscale OpenVINO stage_node anchor boxes for angled/small fonts
        if (
            self._ocr is not None
            and getattr(self._ocr, "ready", True)
            and isinstance(frame, np.ndarray)
            and frame.ndim >= 2
            and frame.size > 0
        ):
            frame_720 = self._normalize_720(frame)
            fh, fw = frame_720.shape[:2]
            det_fn = getattr(self._ocr, "detect_and_recognize", None)
            rec_fn = getattr(self._ocr, "recognize_crop", None)
            for mark in marks:
                if getattr(mark, "ui_class", "") not in {"stage_node", "stage_node_selected"}:
                    continue
                if exclude_detail_header and self._is_detail_header_pos(int(mark.cx), int(mark.cy)):
                    continue
                box = getattr(mark, "box", None)
                if not isinstance(box, (list, tuple)) or len(box) != 4:
                    continue
                x1 = max(0, int(box[0]) - 6)
                y1 = max(0, int(box[1]) - 6)
                x2 = min(fw, int(box[2]) + 6)
                y2 = min(fh, int(box[3]) + 6)
                if x2 - x1 < 8 or y2 - y1 < 8:
                    continue
                crop = frame_720[y1:y2, x1:x2]
                up = cv2.resize(crop, (0, 0), fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)
                texts: list[str] = []
                if callable(det_fn):
                    for item in det_fn(up) or ():
                        txt = item.get("text", "") if isinstance(item, dict) else getattr(item, "text", "")
                        if txt:
                            texts.append(str(txt))
                elif callable(rec_fn):
                    txt, _ = rec_fn(up)
                    if txt:
                        texts.append(str(txt))
                for txt in texts:
                    for code in _extract_stage_codes(txt, self.gamedata):
                        if _stage_token_matches(code, stage_code):
                            return int(mark.cx), int(mark.cy)
        return None

    def _scan_stage_xy_on_frame(
        self, frame: np.ndarray, stage_code: str, *, exclude_detail_header: bool = True
    ) -> tuple[int, int] | None:
        if self._perception is not None:
            obs = self._perception.observe(frame, mode="fast", draw_grid=False)
            return self._scan_stage_xy_from_obs(
                obs, frame, stage_code, exclude_detail_header=exclude_detail_header
            )
        if self._ocr is not None and getattr(self._ocr, "ready", True):
            det_fn = getattr(self._ocr, "detect_and_recognize", None)
            if callable(det_fn):
                for item in det_fn(frame) or ():
                    txt = item.get("text", "") if isinstance(item, dict) else getattr(item, "text", "")
                    if not _stage_token_matches(txt, stage_code):
                        continue
                    box = item.get("box") if isinstance(item, dict) else getattr(item, "box", None)
                    cx = item.get("cx") if isinstance(item, dict) else getattr(item, "cx", None)
                    cy = item.get("cy") if isinstance(item, dict) else getattr(item, "cy", None)
                    if cx is not None and cy is not None:
                        px, py = int(cx), int(cy)
                    elif isinstance(box, (list, tuple)) and len(box) == 4:
                        px, py = int((box[0] + box[2]) // 2), int((box[1] + box[3]) // 2)
                    else:
                        continue
                    if exclude_detail_header and self._is_detail_header_pos(px, py):
                        continue
                    return px, py
        return None

    def _inspect_stage_detail_from_items(
        self,
        frame: np.ndarray | None,
        ocr_lines: list[str],
        positioned_items: list[tuple[str, int, int]],
        expected_stage: str = "",
        *,
        marks: Sequence[Any] | None = None,
        scene: str = "",
        scene_confidence: float = 0.0,
    ) -> dict[str, Any]:
        mark_classes = {str(getattr(m, "ui_class", "") or "") for m in (marks or ())}
        has_start = bool(mark_classes & {"btn_start_action", "btn_start_mission_red"}) or any(
            "开始行动" in str(line) or "开始作战" in str(line) for line in ocr_lines
        )
        if not has_start:
            return {
                "has_start": False,
                "drawer_stage": "",
                "matches_expected": False,
                "mismatch": False,
                "is_squad_screen": bool(
                    (scene == "SQUAD_PREP" and scene_confidence >= 0.75)
                    or ("btn_quick_squad" in mark_classes)
                ),
            }
        is_drawer_ui = any(
            k in str(line)
            for line in ocr_lines
            for k in ("演习", "敌方情报", "报酬", "OPERATION", "消耗理智", "推荐平均等级")
        )
        is_squad_screen = bool(
            (scene == "SQUAD_PREP" and scene_confidence >= 0.75)
            or bool(mark_classes & {"btn_quick_squad", "btn_start_mission_red"})
            or (
                (not is_drawer_ui)
                and any(k in str(line) for line in ocr_lines for k in ("快捷编队", "助战", "清空编队", "编队"))
            )
        )

        header_codes: list[str] = []
        if positioned_items:
            for txt, cx, cy in positioned_items:
                if self._is_detail_header_pos(cx, cy):
                    for code in _extract_stage_codes(txt, self.gamedata):
                        if code not in header_codes:
                            header_codes.append(code)
            if (
                not header_codes
                and is_drawer_ui
                and self._ocr is not None
                and getattr(self._ocr, "ready", True)
                and isinstance(frame, np.ndarray)
                and frame.ndim >= 2
                and frame.size > 0
            ):
                det_fn = getattr(self._ocr, "detect_and_recognize", None)
                if callable(det_fn):
                    frame_720 = self._normalize_720(frame)
                    crop = frame_720[50:230, 740:1150]
                    for item in det_fn(crop) or ():
                        txt = item.get("text", "") if isinstance(item, dict) else getattr(item, "text", "")
                        for code in _extract_stage_codes(str(txt), self.gamedata):
                            if code not in header_codes:
                                header_codes.append(code)
        else:
            for line in ocr_lines:
                for code in _extract_stage_codes(str(line), self.gamedata):
                    if code not in header_codes:
                        header_codes.append(code)

        drawer_stage = ""
        if header_codes:
            if expected_stage:
                matched = [c for c in header_codes if _stage_token_matches(c, expected_stage)]
                drawer_stage = matched[0] if matched else header_codes[0]
            else:
                drawer_stage = header_codes[0]

        if expected_stage and not (drawer_stage and _stage_token_matches(drawer_stage, expected_stage)):
            expected_meta = self.gamedata.lookup_stage(expected_stage) if self.gamedata is not None else None
            expected_cn = str((expected_meta or {}).get("name") or "").strip()
            if len(expected_cn) >= 2:
                header_texts = (
                    [txt for txt, cx, cy in positioned_items if self._is_detail_header_pos(cx, cy)]
                    if positioned_items
                    else list(ocr_lines)
                )
                has_cn_title = any(expected_cn in str(t) for t in header_texts) or (
                    is_drawer_ui and any(expected_cn in str(line) for line in ocr_lines)
                )
                if has_cn_title and not any(not _stage_token_matches(c, expected_stage) for c in header_codes):
                    drawer_stage = str((expected_meta or {}).get("code") or expected_stage)

        if not expected_stage:
            matches_expected = True
            mismatch = False
        elif drawer_stage:
            matches_expected = _stage_token_matches(drawer_stage, expected_stage)
            mismatch = not matches_expected
        else:
            matches_expected = (not is_squad_screen) and not (positioned_items and is_drawer_ui)
            mismatch = False

        return {
            "has_start": True,
            "drawer_stage": drawer_stage,
            "matches_expected": matches_expected,
            "mismatch": mismatch,
            "is_squad_screen": is_squad_screen,
        }

    def _inspect_stage_detail_from_obs(
        self, obs: Any, frame: np.ndarray | None, expected_stage: str = ""
    ) -> dict[str, Any]:
        marks = getattr(obs, "marks", ()) or ()
        positioned = [(str(m.text or ""), int(m.cx), int(m.cy)) for m in marks]
        lines = [str(line) for line in (getattr(obs, "ocr_lines", ()) or ())]
        ov_scene = str(getattr(obs, "scene", "") or "")
        ov_conf = float(getattr(obs, "scene_confidence", getattr(obs, "scene_conf", 0.0)) or 0.0)
        detail = self._inspect_stage_detail_from_items(
            frame,
            lines,
            positioned,
            expected_stage,
            marks=marks,
            scene=ov_scene,
            scene_confidence=ov_conf,
        )
        back_marks = [
            m for m in marks
            if getattr(m, "ui_class", "") == "btn_back"
        ]
        back_xy: tuple[int, int] | None = None
        if back_marks:
            best_back = max(back_marks, key=lambda m: float(getattr(m, "confidence", 0.0) or 0.0))
            back_xy = (int(best_back.cx), int(best_back.cy))
        detail["ov_scene"] = ov_scene
        detail["ov_scene_conf"] = ov_conf
        detail["back_xy"] = back_xy
        detail["obs"] = obs
        if detail.get("matches_expected"):
            self._last_nav_detail = detail
        return detail

    def _harvest_stage_detail_if_cleared(
        self,
        detail: dict[str, Any] | None,
        expected_stage: str,
        *,
        force_replay: bool,
        t0: float,
        target: str,
        stage_meta: dict[str, Any],
    ) -> ToolResult | None:
        if not detail or not detail.get("matches_expected") or not expected_stage:
            return None
        obs = detail.get("obs")
        ledger = getattr(self.memory, "ledger", None)
        if obs is not None and ledger is not None and self.gamedata is not None:
            try:
                from ak_v3.perception.account_hud import harvest_stage_detail_auto_deploy

                harvest_res = harvest_stage_detail_auto_deploy(
                    obs,
                    gamedata=self.gamedata,
                    ledger=ledger,
                    expected_stage=expected_stage,
                )
                if isinstance(harvest_res, dict) and harvest_res.get("contradiction_detected"):
                    logger.warning(
                        "STAGE_DETAIL pre-battle check retracted contradictory 3★ record for %s",
                        harvest_res.get("unmarked_stage") or expected_stage,
                    )
            except Exception:
                pass
        if not force_replay and self.memory.is_stage_3star_cleared(expected_stage):
            return _err(
                ErrorCode.STAGE_ALREADY_CLEARED,
                f"关卡 {expected_stage} 已三星通关（详情页现场核验）",
                t0,
                data={"target": target, "harvested_on_stage_detail": True, **stage_meta},
                hint=_REPLAY_HINT,
            )
        return None

    def _inspect_stage_detail(self, frame: np.ndarray, expected_stage: str = "") -> dict[str, Any]:
        if self._perception is not None:
            obs = self._perception.observe(frame, mode="fast", draw_grid=False)
            return self._inspect_stage_detail_from_obs(obs, frame, expected_stage)
        if self._ocr is not None and getattr(self._ocr, "ready", True):
            det_fn = getattr(self._ocr, "detect_and_recognize", None)
            if callable(det_fn):
                positioned: list[tuple[str, int, int]] = []
                lines: list[str] = []
                for item in det_fn(frame) or ():
                    txt = str(item.get("text", "") if isinstance(item, dict) else getattr(item, "text", ""))
                    if txt:
                        lines.append(txt)
                    box = item.get("box") if isinstance(item, dict) else getattr(item, "box", None)
                    cx = item.get("cx") if isinstance(item, dict) else getattr(item, "cx", None)
                    cy = item.get("cy") if isinstance(item, dict) else getattr(item, "cy", None)
                    if cx is not None and cy is not None:
                        positioned.append((txt, int(cx), int(cy)))
                    elif isinstance(box, (list, tuple)) and len(box) == 4:
                        positioned.append((txt, int((box[0] + box[2]) // 2), int((box[1] + box[3]) // 2)))
                return self._inspect_stage_detail_from_items(frame, lines, positioned, expected_stage)
        return {
            "has_start": False,
            "drawer_stage": "",
            "matches_expected": False,
            "mismatch": False,
            "is_squad_screen": False,
        }

    def _frame_has_start_action(self, frame: np.ndarray, stage_code: str = "") -> bool:
        return bool(self._inspect_stage_detail(frame, stage_code)["matches_expected"])

    def _find_text_xy(
        self, frame: np.ndarray, pattern: re.Pattern[str], *, prefer_bottom: bool = False
    ) -> tuple[int, int] | None:
        matches: list[tuple[int, int]] = []
        if self._perception is not None:
            obs = self._perception.observe(frame, mode="fast", draw_grid=False)
            for mark in obs.marks:
                if pattern.search(str(mark.text or "").strip()):
                    matches.append((int(mark.cx), int(mark.cy)))
        elif self._ocr is not None and getattr(self._ocr, "ready", True):
            det_fn = getattr(self._ocr, "detect_and_recognize", None)
            if callable(det_fn):
                for item in det_fn(frame) or ():
                    txt = str(item.get("text", "") if isinstance(item, dict) else getattr(item, "text", "")).strip()
                    if not pattern.search(txt):
                        continue
                    box = item.get("box") if isinstance(item, dict) else getattr(item, "box", None)
                    cx = item.get("cx") if isinstance(item, dict) else getattr(item, "cx", None)
                    cy = item.get("cy") if isinstance(item, dict) else getattr(item, "cy", None)
                    if cx is not None and cy is not None:
                        matches.append((int(cx), int(cy)))
                    elif isinstance(box, (list, tuple)) and len(box) == 4:
                        matches.append((int((box[0] + box[2]) // 2), int((box[1] + box[3]) // 2)))
        if not matches:
            return None
        return max(matches, key=lambda pt: pt[1]) if prefer_bottom else matches[0]

    def _dismiss_settlement_locked(self, max_taps: int = 6, *, known_settlement: bool = False) -> bool:
        """Wait for the result banner and refund screen to clear before navigating."""
        if self._hud_parser is None:
            if known_settlement:
                self._watcher_tap(640, 620)
                self._sleep(1.8)
            return False

        taps_left = max(1, int(max_taps))
        settling = known_settlement
        clear_frames = 0
        for attempt in range(taps_left + 5):
            if self.guard.is_halted():
                return False
            if attempt == 0 and known_settlement:
                needs_tap = True
            else:
                frame = self._screencap_fresh(allow_stale=False)
                needs_tap = False
                if frame is None or _is_nearly_black_frame(frame):
                    settling = True
                    clear_frames = 0
                else:
                    sub = self._hud_parser.parse_hud(frame).sub_state
                    needs_tap = sub in (BattleSubState.DEFEAT, BattleSubState.VICTORY)
                    if needs_tap:
                        settling = True
                        clear_frames = 0
                    elif sub == BattleSubState.NON_BATTLE:
                        clear_frames += 1
                        if not settling or clear_frames >= 2:
                            return True
                    else:
                        clear_frames = 0
            if needs_tap:
                if taps_left == 0:
                    return False
                if not self._watcher_tap(640, 560):
                    return False
                taps_left -= 1
            self._sleep(1.5)
        return False

    def _dismiss_settlement_for_retry(self) -> bool:
        """Ensure a previous defeat/victory banner is fully dismissed before retrying a stage."""
        try:
            with self.device_lock.acquire(timeout_s=2.0, owner="maa_auto_battle_dismiss_settlement"):
                if self.guard.is_halted():
                    return False
                was_busy = self.ctrl.external_maa_busy is True
                if was_busy:
                    self.ctrl.set_external_maa_busy(False)
                try:
                    return self._dismiss_settlement_locked(max_taps=6, known_settlement=True)
                finally:
                    if was_busy:
                        self.ctrl.set_external_maa_busy(True)
        except DeviceLockedError:
            return False

    def _abort_battle_if_in_combat_locked(self) -> bool:
        """If currently stuck inside FREE_COMBAT, cleanly exit via gear -> 放弃行动 -> confirm -> dismiss."""
        if self._hud_parser is None:
            return False
        was_busy = self.ctrl.external_maa_busy is True
        if was_busy:
            self.ctrl.set_external_maa_busy(False)
        try:
            frame = self._screencap_fresh(allow_stale=False)
            if frame is None:
                return False
            if _is_nearly_black_frame(frame):
                return self._dismiss_settlement_locked()
            hud = self._hud_parser.parse_hud(frame)
            if hud.sub_state in (BattleSubState.DEFEAT, BattleSubState.VICTORY):
                return self._dismiss_settlement_locked(max_taps=6, known_settlement=True)
            if hud.sub_state == BattleSubState.MODAL_OBSTRUCTED:
                cancel_xy = _detect_deploy_cancel_badge_xy(self._normalize_720(frame))
                if cancel_xy is None:
                    return False
                self._watcher_tap(*cancel_xy)
                self._sleep(0.6)
            elif hud.sub_state != BattleSubState.FREE_COMBAT:
                return False

            self._watcher_tap(82, 54)
            self._sleep(0.8)

            for attempt in range(10):
                cur = self._screencap_fresh(allow_stale=False)
                if cur is None or _is_nearly_black_frame(cur):
                    self._sleep(0.6)
                    continue
                confirm_xy = self._find_text_xy(cur, _ABORT_CONFIRM_RE, prefer_bottom=True)
                if confirm_xy is not None:
                    self._watcher_tap(*confirm_xy)
                    self._sleep(1.0)
                    continue
                if self._frame_has_start_action(cur):
                    return True
                cur_hud = self._hud_parser.parse_hud(cur)
                if cur_hud.sub_state in (BattleSubState.DEFEAT, BattleSubState.VICTORY):
                    return self._dismiss_settlement_locked(known_settlement=True)
                if cur_hud.sub_state == BattleSubState.NON_BATTLE:
                    return True
                if attempt == 0 and cur_hud.sub_state == BattleSubState.FREE_COMBAT:
                    # First tap may have closed an operator inspect panel; tap gear once more.
                    self._watcher_tap(82, 54)
                    self._sleep(0.8)
                else:
                    self._sleep(0.6)
            return False
        finally:
            if was_busy:
                self.ctrl.set_external_maa_busy(True)

    def _ensure_exited_battle_for_plan(self) -> bool:
        if self._hud_parser is None:
            return False
        try:
            with self.device_lock.acquire(timeout_s=2.0, owner="maa_run_plan_exit_battle"):
                if self.guard.is_halted():
                    return False
                return self._abort_battle_if_in_combat_locked()
        except DeviceLockedError:
            return False

    def _tap_node_until_detail_open_locked(
        self,
        stage_code: str,
        xy: tuple[int, int],
        *,
        prev_has_start: bool = False,
    ) -> tuple[bool, str]:
        self._watcher_tap(*xy)
        self._sleep(0.8)
        post = self._screencap_fresh(allow_stale=False)
        if post is None:
            return True, "tapped_stage_node"
        can_inspect = self._perception is not None or (
            self._ocr is not None and getattr(self._ocr, "ready", True)
        )
        post_detail = self._inspect_stage_detail(post, stage_code)
        if self._dataset_recorder is not None:
            try:
                self._dataset_recorder.record_observation(
                    post,
                    source="maa_stage_detail",
                    stage_code=stage_code,
                    extra={
                        "drawer_stage": post_detail.get("drawer_stage", ""),
                        "matches": bool(post_detail.get("matches_expected")),
                    },
                )
            except Exception:
                pass
        if post_detail["matches_expected"]:
            return True, "opened_stage_detail"
        if post_detail["mismatch"] or (prev_has_start and not post_detail["has_start"]):
            # Clicking another node while a drawer is open often only dismisses the old drawer first.
            xy2 = self._scan_stage_xy_on_frame(post, stage_code, exclude_detail_header=True) or xy
            self._watcher_tap(*xy2)
            self._sleep(0.8)
            post2 = self._screencap_fresh(allow_stale=False)
            if post2 is not None:
                post2_detail = self._inspect_stage_detail(post2, stage_code)
                if post2_detail["matches_expected"]:
                    return True, "opened_stage_detail"
                if post2_detail["mismatch"]:
                    return False, f"wrong_stage_detail_open:{post2_detail['drawer_stage']}"
                if can_inspect and not post2_detail["has_start"]:
                    return False, "stage_detail_not_opened"
        if post_detail["mismatch"]:
            return False, f"wrong_stage_detail_open:{post_detail['drawer_stage']}"
        if can_inspect and not post_detail["has_start"]:
            return False, "stage_detail_not_opened"
        return True, "tapped_stage_node"

    def _find_and_tap_stage_on_map(self, stage_code: str) -> tuple[bool, str]:
        # Sweep right (3x), then back past origin and further left (6x total) so 26-stage episodes (e.g. Ep 2) are fully covered.
        swipe_plan = (
            None,
            (980, 360, 320, 360),
            (980, 360, 320, 360),
            (980, 360, 320, 360),
            (320, 360, 980, 360),
            (320, 360, 980, 360),
            (320, 360, 980, 360),
            (320, 360, 980, 360),
            (320, 360, 980, 360),
            (320, 360, 980, 360),
        )
        for idx, swipe_coords in enumerate(swipe_plan):
            if swipe_coords is not None:
                self._unlocked_swipe(*swipe_coords, duration_ms=420)
                self._sleep(0.45)
            frame = self._screencap_fresh(allow_stale=False)
            if frame is None:
                continue
            xy: tuple[int, int] | None = None
            prev_has_start = False
            if self._perception is not None:
                obs = self._perception.observe(frame, mode="fast", draw_grid=False)
                detail = self._inspect_stage_detail_from_obs(obs, frame, stage_code)
                if detail["matches_expected"]:
                    return True, "opened_stage_detail"
                prev_has_start = bool(detail["has_start"])
                # Dismiss another stage's open STAGE_DETAIL drawer before scanning/swiping so it doesn't occlude nodes or eat swipes.
                if prev_has_start:
                    self._unlocked_tap(160, 180)
                    self._sleep(0.45)
                    frame2 = self._screencap_fresh(allow_stale=False)
                    if frame2 is not None:
                        frame = frame2
                        obs = self._perception.observe(frame, mode="fast", draw_grid=False)
                        detail = self._inspect_stage_detail_from_obs(obs, frame, stage_code)
                        if detail["matches_expected"]:
                            return True, "opened_stage_detail"
                        prev_has_start = bool(detail["has_start"])
                # Only exclude the upper-right header zone when a STAGE_DETAIL drawer is actually open!
                xy = self._scan_stage_xy_from_obs(obs, frame, stage_code, exclude_detail_header=prev_has_start)
            else:
                xy = self._scan_stage_xy_on_frame(frame, stage_code, exclude_detail_header=False)
            if xy is not None:
                ok, tap_status = self._tap_node_until_detail_open_locked(
                    stage_code, xy, prev_has_start=prev_has_start
                )
                if ok:
                    return True, tap_status
                if idx == 0 and tap_status.startswith("wrong_stage_detail_open:"):
                    return False, tap_status
        return False, "stage_not_visible_in_episode_map"

    def _get_event_stage_tasks(self) -> dict[str, str]:
        """Lazily scan MAA resource/tasks/Stages/*.json for navigable SideStory/event stage tasks."""
        if self._event_stage_tasks is not None:
            return self._event_stage_tasks
        mapping: dict[str, str] = {}
        stages_dir = self._maa_resource_dir / "tasks" / "Stages"
        if stages_dir.is_dir():
            for path in sorted(stages_dir.glob("*.json")):
                if path.stem in ("base", "Supplies"):
                    continue
                doc = read_json_safe(path, default=None)
                if not isinstance(doc, dict):
                    continue
                for key in doc:
                    if "@" in key or key.endswith(("Open", "OpenOpt")):
                        continue
                    if _EVENT_STAGE_KEY_RE.fullmatch(key):
                        mapping.setdefault(key.upper(), key)
        self._event_stage_tasks = mapping
        return mapping

    def _check_supply_open_today(
        self,
        stage_code: str,
        t0: float,
        *,
        now_dt: datetime | None = None,
    ) -> ToolResult | None:
        code_upper = str(stage_code or "").strip().upper()
        m = _SUPPLY_FAMILY_RE.match(code_upper)
        if not m:
            return None
        family = m.group(1).upper()
        open_days = _SUPPLY_OPEN_WEEKDAYS.get(family)
        if open_days is None:
            return None

        bj_tz = timezone(timedelta(hours=8))
        if now_dt is None:
            bj_now = datetime.now(bj_tz)
        else:
            bj_now = (now_dt.replace(tzinfo=bj_tz) if now_dt.tzinfo is None else now_dt).astimezone(bj_tz)

        game_weekday = (bj_now - timedelta(hours=4)).weekday()
        if game_weekday in open_days:
            return None

        # Check StageActivityV2.json for temporary "all resource stages open" events.
        now_utc = bj_now.astimezone(timezone.utc)
        for cand in (
            self.maa_config_dir.parent / "cache" / "StageActivityV2.json",
            self._maa_resource_dir.parent / "cache" / "StageActivityV2.json",
            Path("/maa_state/cache/StageActivityV2.json"),
        ):
            if not cand.is_file():
                continue
            raw = read_json_safe(cand, default=None)
            parsed_act = parse_stage_activity_v2(raw, now_utc=now_utc)
            for entry in parsed_act["active_resources"]:
                stages = entry.get("stages") or ()
                if not stages:
                    return None
                for val in stages:
                    v_up = str(val or "").strip().upper()
                    if v_up == code_upper or v_up.startswith(f"{family}-") or v_up == f"STAGE{family}":
                        return None

        return _err(
            ErrorCode.MAA_FAILED,
            f"资源关 {stage_code} 今日未开放",
            t0,
            data={"stage": stage_code, "failure_category": "nav_failed", "reason": "supply_closed_today"},
            hint="该资源关非今日开放日，可改推主线或刷今日开放的替代资源关（如每日开放的 LS 经验关）。",
        )

    def _plan_stage_nav(
        self,
        stage_code: str,
        t0: float,
    ) -> tuple[list[str], int | None, bool, ToolResult | None]:
        prereq_err = self._check_main_prereq_locked(stage_code, t0)
        if prereq_err is not None:
            return [], None, False, prereq_err
        supply_err = self._check_supply_open_today(stage_code, t0)
        if supply_err is not None:
            return [], None, False, supply_err
        if stage_code in _MAA_SUPPLIES_DIRECT_STAGES:
            return ["Dafeiyu@GoTerminal", stage_code], None, False, None
        lower_m = _LOWER_SUPPLY_STAGE_RE.fullmatch(stage_code.upper())
        if lower_m is not None:
            return ["Dafeiyu@GoTerminal", f"Dafeiyu@GoSupply{lower_m.group(1)}"], None, True, None
        event_task = self._get_event_stage_tasks().get(stage_code.upper())
        if event_task is not None:
            return ["Dafeiyu@GoTerminal", event_task], None, False, None
        resolved_ep = self.gamedata.stage_episode(stage_code)
        if resolved_ep is None or not (0 <= resolved_ep <= 17):
            return (
                [],
                None,
                False,
                _err(
                    ErrorCode.BAD_ARGS,
                    f"关卡 {stage_code} 不支持 MAA 自动章节导航，请用 ui_act 手动前往",
                    t0,
                ),
            )
        return ["Dafeiyu@GoTerminal", f"Episode{resolved_ep}"], resolved_ep, True, None

    @staticmethod
    def _build_custom_sequence_toml(task_names: list[str]) -> str:
        return "\n".join(_task_toml("Custom", {"task_names": [name]}) for name in task_names)

    def _navigate_to_stage_locked(
        self,
        stage_code: str,
        t0: float,
        *,
        attach_snapshot: bool = True,
    ) -> tuple[list[str], int | None, str, ToolResult | None]:
        """Run deterministic sequential ``GoTerminal -> Episode/Stage`` navigation inside DeviceLock."""
        self._last_nav_detail = None
        task_names, resolved_ep, map_search_needed, plan_err = self._plan_stage_nav(stage_code, t0)
        if plan_err is not None:
            return task_names, resolved_ep, "", plan_err

        # Already-on-map fast-path: ONLY run on actual STAGE_MAP / STAGE_DETAIL (never on TERMINAL_MAIN!).
        if (map_search_needed or _SUPPLY_FAMILY_RE.match(stage_code.upper())) and self._perception is not None:
            cur_frame = self._screencap_fresh(allow_stale=False)
            if cur_frame is not None:
                cur_obs = self._perception.observe(cur_frame, mode="fast", draw_grid=False)
                cur_scene = str(getattr(cur_obs, "scene", "") or "").strip().upper()
                if cur_scene in ("STAGE_MAP", "STAGE_DETAIL", ""):
                    detail_cur = self._inspect_stage_detail_from_obs(cur_obs, cur_frame, stage_code)
                    if detail_cur["matches_expected"]:
                        return ["direct_map_tap"], resolved_ep, "opened_stage_detail", None
                    has_drawer = bool(detail_cur["has_start"])
                    visible_xy = self._scan_stage_xy_from_obs(
                        cur_obs, cur_frame, stage_code, exclude_detail_header=has_drawer
                    )
                    if visible_xy is not None:
                        was_busy = self.ctrl.external_maa_busy is True
                        if was_busy:
                            self.ctrl.set_external_maa_busy(False)
                        try:
                            tap_ok, status = self._tap_node_until_detail_open_locked(
                                stage_code, visible_xy, prev_has_start=has_drawer
                            )
                        finally:
                            if was_busy:
                                self.ctrl.set_external_maa_busy(True)
                        if tap_ok:
                            return ["direct_map_tap"], resolved_ep, status, None

        if self._ui_navigator is not None:
            code_upper = stage_code.upper()
            supply_m = _SUPPLY_FAMILY_RE.match(code_upper)
            is_supply = supply_m is not None
            if is_supply or (resolved_ep is not None and 0 <= resolved_ep <= 17):
                if is_supply and supply_m is not None:
                    family = supply_m.group(1).upper()
                    py_res = self._ui_navigator.go_supply_family(family)
                    py_tag = f"supply:{family}"
                else:
                    assert resolved_ep is not None
                    py_res = self._ui_navigator.go_episode(resolved_ep)
                    py_tag = f"episode:{resolved_ep}"
                if (
                    py_res.code in (ErrorCode.SAFETY_BLOCKED, ErrorCode.GUARD_HALTED, ErrorCode.DEVICE_DISCONNECTED)
                    or (isinstance(py_res.data, dict) and py_res.data.get("reason") == "supply_closed_today")
                ):
                    return ["python_nav", py_tag], resolved_ep, "", py_res
                found = False
                stage_tap_status = ""
                if py_res.ok:
                    # go_supply_family / go_episode ALWAYS land on STAGE_MAP without tapping the target stage node
                    # (including all 15 _MAA_SUPPLIES_DIRECT_STAGES), so always find & tap the node here!
                    if map_search_needed or is_supply:
                        was_busy = self.ctrl.external_maa_busy is True
                        if was_busy:
                            self.ctrl.set_external_maa_busy(False)
                        try:
                            found, stage_tap_status = self._find_and_tap_stage_on_map(stage_code)
                        finally:
                            if was_busy:
                                self.ctrl.set_external_maa_busy(True)
                    else:
                        found = True
                        stage_tap_status = "python_nav_stage_ready"
                    if found:
                        return ["python_nav", py_tag], resolved_ep, stage_tap_status, None
                if not getattr(self._ui_navigator, "fallback_to_maa", True):
                    err_out = (
                        py_res
                        if not py_res.ok
                        else _err(
                            ErrorCode.MAA_FAILED,
                            f"已在{'资源关' if is_supply else f'第 {resolved_ep} 章'}地图搜寻关卡 {stage_code} 但未找到节点",
                            t0,
                            data={
                                "target": "stage",
                                "episode": resolved_ep,
                                "stage": stage_code,
                                "nav_status": stage_tap_status,
                                "failure_category": "nav_failed",
                            },
                        )
                    )
                    if attach_snapshot:
                        snap_data, img_b64, safety_err = self._post_nav_snapshot(t0)
                        if safety_err is not None:
                            return ["python_nav", py_tag], resolved_ep, "", safety_err
                        if snap_data:
                            err_out.data.update(snap_data)
                        if img_b64:
                            err_out.image_b64 = img_b64
                    return ["python_nav", py_tag], resolved_ep, stage_tap_status, err_out
                logger.warning(
                    "PythonUINavigator fallback to MaaCore for stage=%s (%s)",
                    stage_code,
                    py_res.error or stage_tap_status,
                )

        orig_episode_tasks = list(task_names)
        used_last_battle_shortcut = False
        pre_ep1_early = bool(map_search_needed and resolved_ep in (0, 1) and not self.memory.is_stage_3star_cleared("1-10"))
        if pre_ep1_early:
            early_ep_tasks = ["Dafeiyu@GoTerminal", f"Dafeiyu@Episode{resolved_ep}"]
            orig_episode_tasks = early_ep_tasks
            fast_tasks = ["Dafeiyu@GoTerminal", "Dafeiyu@GoLastBattle"]
            _, err = self._run_task_toml(self._build_custom_sequence_toml(fast_tasks), timeout_s=45, t0=t0)
            if err is None:
                task_names = fast_tasks
                used_last_battle_shortcut = True
            elif err.code in (ErrorCode.MAA_FAILED, ErrorCode.TIMEOUT):
                _, ep_err = self._run_task_toml(self._build_custom_sequence_toml(early_ep_tasks), timeout_s=45, t0=t0)
                if ep_err is None:
                    task_names = early_ep_tasks
                    err = None
                else:
                    err = ep_err
        else:
            primary_timeout_s = 45 if map_search_needed else 60
            toml = self._build_custom_sequence_toml(task_names)
            _, err = self._run_task_toml(toml, timeout_s=primary_timeout_s, t0=t0)
            if err is not None and map_search_needed and resolved_ep is not None and err.code in (ErrorCode.MAA_FAILED, ErrorCode.TIMEOUT):
                fallback_tasks = ["Dafeiyu@GoTerminal", "Dafeiyu@GoLastBattle"]
                _, fallback_err = self._run_task_toml(
                    self._build_custom_sequence_toml(fallback_tasks), timeout_s=45, t0=t0
                )
                if fallback_err is None:
                    task_names = fallback_tasks
                    err = None
        if err is not None:
            if attach_snapshot:
                snap_data, img_b64, safety_err = self._post_nav_snapshot(t0)
                if safety_err is not None:
                    return task_names, resolved_ep, "", safety_err
                if snap_data:
                    err.data.update(snap_data)
                if img_b64:
                    err.image_b64 = img_b64
            return task_names, resolved_ep, "", err

        stage_tap_status = ""
        if map_search_needed:
            was_busy = self.ctrl.external_maa_busy is True
            if was_busy:
                self.ctrl.set_external_maa_busy(False)
            try:
                found, stage_tap_status = self._find_and_tap_stage_on_map(stage_code)
            finally:
                if was_busy:
                    self.ctrl.set_external_maa_busy(True)
            if not found and used_last_battle_shortcut and orig_episode_tasks != task_names:
                # GoLastBattle may have landed on a resource/event/other chapter map; retry explicit Episode{N}.
                _, ep_err = self._run_task_toml(
                    self._build_custom_sequence_toml(orig_episode_tasks), timeout_s=45, t0=t0
                )
                if ep_err is None:
                    task_names = orig_episode_tasks
                    was_busy = self.ctrl.external_maa_busy is True
                    if was_busy:
                        self.ctrl.set_external_maa_busy(False)
                    try:
                        found, stage_tap_status = self._find_and_tap_stage_on_map(stage_code)
                    finally:
                        if was_busy:
                            self.ctrl.set_external_maa_busy(True)
            if not found:
                snap_data: dict[str, Any] = {}
                img_b64: str | None = None
                if attach_snapshot:
                    snap_data, img_b64, safety_err = self._post_nav_snapshot(t0)
                    if safety_err is not None:
                        return task_names, resolved_ep, stage_tap_status, safety_err
                not_found_msg = (
                    f"已在资源关地图搜寻关卡 {stage_code} 但未找到节点"
                    if resolved_ep is None
                    else f"已在第 {resolved_ep} 章地图搜寻关卡 {stage_code} 但未找到节点"
                )
                return (
                    task_names,
                    resolved_ep,
                    stage_tap_status,
                    _err(
                        ErrorCode.MAA_FAILED,
                        not_found_msg,
                        t0,
                        data={
                            "target": "stage",
                            "episode": resolved_ep,
                            "stage": stage_code,
                            "nav_status": stage_tap_status,
                            **snap_data,
                        },
                        hint="请检查截图确认该关是否已解锁或手动拖屏定位后用 ui_act 点击。",
                        image_b64=img_b64,
                    ),
                )
        return task_names, resolved_ep, stage_tap_status, None

    def maa_navigate(
        self,
        target: str,
        episode: int | None = None,
        stage: str = "",
    ) -> ToolResult:
        """Deterministic MAA UI navigation to core pages, main episodes, or stage nodes."""
        t0 = time.perf_counter()
        if not isinstance(target, str) or not target.strip():
            return _err(ErrorCode.BAD_ARGS, "请提供有效的导航目标 target", t0)
        norm_target = target.strip().lower()
        if norm_target in _FORBIDDEN_NAV_TARGETS:
            return _err(ErrorCode.SAFETY_BLOCKED, "安全红线禁止自动导航至寻访或商店页面", t0)

        stage_code = ""
        resolved_ep: int | None = None
        task_names: list[str] = []

        if norm_target in _NAV_TASK_MAP:
            task_names = list(_NAV_TASK_MAP[norm_target])
        elif norm_target == "episode":
            if type(episode) is not int or not (0 <= episode <= 17):
                return _err(ErrorCode.BAD_ARGS, "episode 必须是 0~17 的整数", t0)
            resolved_ep = episode
            task_names = ["Dafeiyu@GoTerminal", f"Episode{episode}"]
        elif norm_target == "stage":
            clean_stage = str(stage or "").strip()
            if not clean_stage:
                return _err(ErrorCode.BAD_ARGS, "target='stage' 时必须提供关卡代号 stage", t0)
            row = self.gamedata.lookup_stage(clean_stage)
            if row is not None:
                if row.get("is_story_only"):
                    return _err(ErrorCode.BAD_ARGS, f"未知或不可作战的关卡：{clean_stage}", t0)
                stage_code = str(row["code"])
            else:
                event_task = self._get_event_stage_tasks().get(clean_stage.upper())
                if event_task is None:
                    return _err(ErrorCode.BAD_ARGS, f"未知或不可作战的关卡：{clean_stage}", t0)
                stage_code = event_task
            task_names, resolved_ep, _, plan_err = self._plan_stage_nav(stage_code, t0)
            if plan_err is not None:
                return plan_err
        else:
            valid = ", ".join([*_NAV_TASK_MAP.keys(), "episode", "stage"])
            return _err(ErrorCode.BAD_ARGS, f"未知导航目标 {target!r}（支持：{valid}）", t0)

        timeout_s = 45 if norm_target in _NAV_TASK_MAP else (45 if resolved_ep == 0 else 60)
        toml = self._build_custom_sequence_toml(task_names)

        def _op() -> ToolResult:
            nonlocal task_names, resolved_ep
            self._abort_battle_if_in_combat_locked()
            stage_tap_status = ""
            nav_engine = "maa_legacy"
            nav_steps: list[str] = []
            if norm_target == "stage":
                task_names, resolved_ep, stage_tap_status, nav_err = self._navigate_to_stage_locked(
                    stage_code, t0, attach_snapshot=True
                )
                if nav_err is not None:
                    return nav_err
                if task_names == ["direct_map_tap"]:
                    nav_engine = "direct_map_tap"
                elif task_names and task_names[0] == "python_nav":
                    nav_engine = "python_ov"
                elif self._ui_navigator is not None:
                    nav_engine = "python_ov_fallback_maa"
            else:
                used_python_nav = False
                if self._ui_navigator is not None:
                    py_res = self._ui_navigator.navigate(norm_target, episode=resolved_ep)
                    if py_res.ok:
                        used_python_nav = True
                        nav_engine = "python_ov"
                        nav_steps = list((py_res.data or {}).get("steps") or [])
                        task_names = ["python_nav", norm_target]
                    elif py_res.code in (
                        ErrorCode.SAFETY_BLOCKED,
                        ErrorCode.GUARD_HALTED,
                        ErrorCode.DEVICE_DISCONNECTED,
                    ):
                        return py_res
                    elif getattr(self._ui_navigator, "fallback_to_maa", True):
                        logger.warning(
                            "PythonUINavigator fallback to MaaCore for target=%s: %s",
                            norm_target,
                            py_res.error,
                        )
                        nav_engine = "python_ov_fallback_maa"
                    else:
                        snap_data, img_b64, safety_err = self._post_nav_snapshot(t0)
                        if safety_err is not None:
                            return safety_err
                        if snap_data:
                            py_res.data.update(snap_data)
                        if img_b64:
                            py_res.image_b64 = img_b64
                        return py_res

                if not used_python_nav:
                    _, err = self._run_task_toml(toml, timeout_s=timeout_s, t0=t0)
                    if (
                        err is not None
                        and norm_target == "episode"
                        and resolved_ep in (0, 1)
                        and err.code in (ErrorCode.MAA_FAILED, ErrorCode.TIMEOUT)
                    ):
                        fallback_tasks = ["Dafeiyu@GoTerminal", f"Dafeiyu@Episode{resolved_ep}"]
                        _, fallback_err = self._run_task_toml(
                            self._build_custom_sequence_toml(fallback_tasks), timeout_s=45, t0=t0
                        )
                        if fallback_err is None:
                            task_names = fallback_tasks
                            err = None
                    if err is not None:
                        snap_data, img_b64, safety_err = self._post_nav_snapshot(t0)
                        if safety_err is not None:
                            return safety_err
                        if snap_data:
                            err.data.update(snap_data)
                        if img_b64:
                            err.image_b64 = img_b64
                        return err

            snap_data, img_b64, safety_err = self._post_nav_snapshot(t0)
            if safety_err is not None:
                return safety_err
            res_data: dict[str, Any] = {
                "target": norm_target,
                "task_names": task_names,
                "nav_engine": nav_engine,
                **({"nav_steps": nav_steps} if nav_steps else {}),
                **({"episode": resolved_ep} if resolved_ep is not None else {}),
                **({"stage": stage_code} if stage_code else {}),
                **({"nav_status": stage_tap_status} if stage_tap_status else {}),
                **snap_data,
            }
            return ToolResult(
                ok=True,
                code=ErrorCode.OK,
                data=res_data,
                latency_ms=_elapsed_ms(t0),
                image_b64=img_b64,
            )

        return self._device_operation("maa_navigate", t0, _op)

    def maa_train_operator(
        self,
        operator_name: str,
        target_elite: int | None = None,
        target_skill_level: int | None = None,
        skill_mastery: list[int] | None = None,
        role: str = "",
    ) -> ToolResult:
        """Run MAA ``OperProgress`` to level/promote/skill-up an operator deterministically."""
        t0 = time.perf_counter()
        if not isinstance(operator_name, str) or not operator_name.strip():
            return _err(ErrorCode.BAD_ARGS, "请提供干员名称 operator_name", t0)
        op_row = self.gamedata.lookup_operator(operator_name.strip())
        if op_row is None:
            return _err(ErrorCode.BAD_ARGS, f"离线图鉴未找到干员「{operator_name}」", t0)
        canonical_name = str(op_row.get("name") or operator_name.strip())

        box = self.memory.get_box()
        if box:
            owned = {
                str(r.get("name") or "").strip()
                for r in box
                if isinstance(r, dict) and r.get("name") and r.get("own", True)
            }
            if canonical_name not in owned:
                return _err(
                    ErrorCode.BAD_ARGS,
                    f"当前 Box 中未找到干员「{canonical_name}」",
                    t0,
                    hint=f"未在当前 Box 中找到干员 {canonical_name}，请先调用 maa_scan_box 刷新干员列表或核对干员名。",
                )

        if isinstance(role, str) and role.strip():
            maa_role = _MAA_ROLE_CANONICAL.get(role.strip().casefold(), "")
            if not maa_role:
                return _err(ErrorCode.BAD_ARGS, f"无效的 MAA 职业枚举：{role!r}", t0)
        else:
            maa_role = self.gamedata.operator_maa_role(canonical_name)
        if not maa_role or maa_role not in _VALID_MAA_ROLES:
            return _err(ErrorCode.BAD_ARGS, f"无法解析干员「{canonical_name}」的 MAA 职业枚举", t0)

        plan: dict[str, Any] = {"name": canonical_name, "role": maa_role}
        has_target = False

        if target_elite is not None:
            if type(target_elite) is not int or target_elite not in (1, 2):
                return _err(ErrorCode.BAD_ARGS, "target_elite 仅支持 1（精英一）或 2（精英二）", t0)
            plan["elite"] = target_elite
            has_target = True

        if target_skill_level is not None:
            if type(target_skill_level) is not int or not (2 <= target_skill_level <= 7):
                return _err(ErrorCode.BAD_ARGS, "target_skill_level 必须是 2~7 的整数", t0)
            plan["skill_level"] = target_skill_level
            has_target = True

        if skill_mastery is not None:
            if (
                not isinstance(skill_mastery, list)
                or len(skill_mastery) != 3
                or any(type(v) is not int or not (0 <= v <= 3) for v in skill_mastery)
            ):
                return _err(ErrorCode.BAD_ARGS, "skill_mastery 必须是长度为 3、元素在 0~3 的整数列表", t0)
            if any(v > 0 for v in skill_mastery):
                plan["skill_mastery"] = list(skill_mastery)
                has_target = True
            elif not has_target:
                return _err(ErrorCode.BAD_ARGS, "请至少指定一项有效培养目标（精英阶段、技能等级或专精）", t0)

        if not has_target:
            return _err(ErrorCode.BAD_ARGS, "请至少指定一项培养目标（target_elite / target_skill_level / skill_mastery）", t0)

        toml = _task_toml("OperProgress", {"enable": True, "plans": [plan]})

        def _op() -> ToolResult:
            _, err = self._run_task_toml(toml, timeout_s=420, t0=t0)
            if err is not None:
                return err
            # NEVER blindly commit unverified new_elite on OperProgress rc=0 (MAA exits 0 even if skipped
            # due to missing chips/LMD, which would brick subsequent monotonic maa_scan_box validation!).
            ledger = getattr(self.memory, "ledger", None)
            if ledger is not None:
                try:
                    if callable(getattr(ledger, "invalidate_roster", None)):
                        ledger.invalidate_roster(reason="maa_train_operator")
                    ledger.invalidate_fields(("lmd",), reason="maa_train_operator")
                    if callable(getattr(ledger, "invalidate_depot", None)):
                        ledger.invalidate_depot(reason="maa_train_operator")
                except Exception:
                    pass
            return ToolResult(
                ok=True,
                code=ErrorCode.OK,
                data={"operator": canonical_name, "role": maa_role, "plan": plan},
                hint="培养任务已执行，建议调用 maa_scan_box 刷新干员 Box 与练度档案。",
                latency_ms=_elapsed_ms(t0),
            )

        return self._device_operation("maa_train_operator", t0, _op)

    def maa_daily(
        self,
        modules: list[str],
        fight_stage: str = "",
        drones: str = "_NotUse",
        expiring_medicine: int = 0,
        medicine: int = 0,
        fight_times: int | None = None,
    ) -> ToolResult:
        """Run validated MAA daily modules with ``stone = 0`` and optional explicit ``times`` cap."""
        t0 = time.perf_counter()
        if not isinstance(modules, list) or not modules:
            return _err(ErrorCode.BAD_ARGS, "请提供有效的日常模块", t0)
        normalized_modules: list[str] = []
        for raw_mod in modules:
            if not isinstance(raw_mod, str):
                return _err(ErrorCode.BAD_ARGS, "请提供有效的日常模块", t0)
            key = raw_mod.strip().lower()
            norm = _DAILY_MODULE_ALIASES.get(key, key)
            if norm not in DAILY_MODULES:
                return _err(ErrorCode.BAD_ARGS, "请提供有效的日常模块", t0)
            normalized_modules.append(norm)
        if not isinstance(drones, str) or drones not in DRONE_MODES:
            return _err(ErrorCode.BAD_ARGS, "无效的无人机用途", t0)
        if any(type(v) is not int or not (0 <= v <= 2**31 - 1) for v in (expiring_medicine, medicine)):
            return _err(ErrorCode.BAD_ARGS, "理智药用量必须是非负整数", t0)
        if not isinstance(fight_stage, str):
            return _err(ErrorCode.BAD_ARGS, "关卡代号必须是字符串", t0)

        stage = fight_stage.strip()
        dedup = list(dict.fromkeys(normalized_modules))
        if stage:
            row = self.gamedata.lookup_stage(stage)
            if not row or row.get("is_story_only") or not re.fullmatch(r"[A-Za-z0-9_@#-]+", str(row.get("code", ""))):
                return _err(ErrorCode.BAD_ARGS, "未知或不可作战的关卡", t0)
            stage = str(row["code"])
            if row.get("is_tutorial") and "fight" in dedup:
                return _err(
                    ErrorCode.BAD_ARGS,
                    f"关卡 {stage} 为预设编队教学关，MAA Fight 无法自动刷取",
                    t0,
                    hint=(
                        f"请先用 game_lookup(kind='stage', query='{stage}') 查询可部署坐标，再调用 maa_run_plan 交给 MAA 全自动部署与开技能通关。"
                    ),
                )
            if "fight" in dedup:
                prereq_err = self._check_main_prereq_locked(stage, t0)
                if prereq_err is not None:
                    return prereq_err
                supply_err = self._check_supply_open_today(stage, t0)
                if supply_err is not None:
                    return supply_err
        explicit_nav_for_fight = bool(
            stage
            and "fight" in dedup
            and (
                not self.gamedata.is_maa_nav_supported(stage)
                or bool(_LOWER_SUPPLY_STAGE_RE.fullmatch(stage.upper()))
            )
        )
        fight_task_stage = "" if explicit_nav_for_fight else stage
        fight_params: dict[str, Any] = {
            "stage": fight_task_stage,
            "medicine": medicine,
            "stone": 0,
        }
        if expiring_medicine > 0:
            fight_params["expiring_medicine"] = expiring_medicine
        if fight_times is not None and int(fight_times) > 0:
            fight_params["times"] = int(fight_times)

        daily_guard = self._load_daily_module_guard()
        explicit_visit = any(
            str(raw_m).strip().lower() in {"visit_friends", "friends", "credit_visit"}
            for raw_m in modules
        )
        should_visit_friends = (not daily_guard["visit_friends_blocked"]) and (
            explicit_visit or not daily_guard["visit_friends_done"]
        )
        blocked_facs = set(daily_guard["blocked_infrast_facilities"])
        active_infrast_facs = [f for f in _DEFAULT_INFRAST_FACILITIES if f not in blocked_facs]
        if not active_infrast_facs:
            active_infrast_facs = ["Mfg", "Trade", "Dorm"]
        reception_available = "Reception" not in blocked_facs

        specific: dict[str, dict[str, Any]] = {
            "startup": {"client_type": "Official", "start_game_enabled": True},
            "closedown": {"client_type": "Official"},
            "recruit": {"select": [4, 5, 6], "confirm": [3, 4], "times": 4},
            "infrast": {
                "mode": 0,
                "facility": active_infrast_facs,
                "drones": drones,
                "threshold": 0.3,
                "replenish": True,
                "dorm_trust_enabled": True,
                "reception_clue_exchange": reception_available,
                "reception_send_clue": reception_available,
            },
            "mall": {
                "visit_friends": should_visit_friends,
                "shopping": True,
                "buy_first": ["招聘许可", "龙门币", "加急许可", "寻访凭证"],
                "blacklist": ["家具零件", "碳", "碳素"],
                "force_shopping_if_credit_full": True,
                "credit_fight": False,
            },
            "fight": fight_params,
            "annihilation": {"stage": "Annihilation", "medicine": 0, "stone": 0},
            "award": {
                "award": True,
                "mail": True,
                "recruit": True,
                "orundum": True,
                "mining": True,
                "specialaccess": True,
            },
        }
        has_battle = bool({"fight", "annihilation"} & set(dedup))
        non_battle_timeout_s = 300

        def _finalize_daily_ledger(executed_mods: list[str], out_text: str | None = None) -> None:
            ledger = getattr(self.memory, "ledger", None)
            mod_set = set(executed_mods)
            if not mod_set:
                return
            if "depot" in mod_set and out_text:
                try:
                    depot_parsed = _extract_json_after(out_text, "DepotInfo")
                    if isinstance(depot_parsed, dict) and callable(getattr(self.memory, "save_depot", None)):
                        self.memory.save_depot(depot_parsed)
                except Exception:
                    if ledger is not None and callable(getattr(ledger, "invalidate_depot", None)):
                        ledger.invalidate_depot(reason="maa_daily_depot")
            if ledger is None:
                return
            fields_to_inv: set[str] = set()
            if {"fight", "award", "mall", "infrast", "annihilation"} & mod_set:
                fields_to_inv.update(("sanity_cur", "lmd", "orundum"))
            if "award" in mod_set:
                fields_to_inv.add("originite")
            if fields_to_inv:
                try:
                    ledger.invalidate_fields(tuple(sorted(fields_to_inv)), reason="maa_daily")
                except Exception:
                    pass
            if ({"fight", "award", "mall", "infrast", "annihilation", "recruit"} & mod_set) and "depot" not in mod_set:
                if callable(getattr(ledger, "invalidate_depot", None)):
                    try:
                        ledger.invalidate_depot(reason="maa_daily")
                    except Exception:
                        pass
            if "recruit" in mod_set and callable(getattr(ledger, "invalidate_roster", None)):
                try:
                    ledger.invalidate_roster(reason="maa_daily_recruit")
                except Exception:
                    pass

        def _collect_daily_diag(out_s: str | None, err_obj: ToolResult | None) -> str:
            parts: list[str] = []
            if out_s:
                parts.append(str(out_s))
            if err_obj is not None:
                if err_obj.error:
                    parts.append(str(err_obj.error))
                if isinstance(err_obj.data, dict):
                    if err_obj.data.get("stderr"):
                        parts.append(str(err_obj.data["stderr"]))
                    tail_lines = err_obj.data.get("tail")
                    if isinstance(tail_lines, list):
                        parts.extend(str(ln) for ln in tail_lines if ln)
            return "\n".join(parts)

        if not explicit_nav_for_fight:
            toml = "\n".join(_task_toml(DAILY_MODULES[m], {"enable": True, **specific.get(m, {})}) for m in dedup)

            def _op() -> ToolResult:
                out_text, err = self._run_task_toml(toml, timeout_s=2700 if has_battle else non_battle_timeout_s, t0=t0)
                diag_text = _collect_daily_diag(out_text, err)
                self._update_daily_module_guard(
                    modules_run=dedup,
                    attempted_visit_friends=should_visit_friends,
                    diag_text=diag_text,
                    had_error=(err is not None),
                )
                if err is not None:
                    return err
                _finalize_daily_ledger(dedup, out_text)
                if dedup and dedup[-1] == "mall" and self._ui_navigator is not None:
                    try:
                        self._ui_navigator.navigate("home")
                    except Exception:
                        pass
                return ToolResult(
                    ok=True, code=ErrorCode.OK,
                    data={
                        "modules": dedup,
                        "fight_stage": stage,
                        "fight_times": fight_times,
                        "drones": drones,
                        "stone": 0,
                        "visit_friends": should_visit_friends,
                        "infrast_facilities": active_infrast_facs,
                    },
                    latency_ms=_elapsed_ms(t0),
                )

            return self._device_operation("maa_daily", t0, _op)

        fight_idx = dedup.index("fight")
        before_mods = dedup[:fight_idx]
        after_mods = dedup[fight_idx + 1 :]
        before_toml = "\n".join(_task_toml(DAILY_MODULES[m], {"enable": True, **specific.get(m, {})}) for m in before_mods)
        fight_toml = _task_toml(DAILY_MODULES["fight"], {"enable": True, **specific["fight"]})
        after_toml = "\n".join(_task_toml(DAILY_MODULES[m], {"enable": True, **specific.get(m, {})}) for m in after_mods)

        def _op() -> ToolResult:
            executed_mods: list[str] = []
            captured_out: list[str] = []
            try:
                if before_toml:
                    b_out, err = self._run_task_toml(before_toml, timeout_s=non_battle_timeout_s, t0=t0)
                    self._update_daily_module_guard(
                        modules_run=before_mods,
                        attempted_visit_friends=should_visit_friends,
                        diag_text=_collect_daily_diag(b_out, err),
                        had_error=(err is not None),
                    )
                    if err is not None:
                        return err
                    executed_mods.extend(before_mods)
                    if b_out:
                        captured_out.append(b_out)
                need_nav = True
                if self._perception is not None:
                    cur_frame = self._screencap_fresh(allow_stale=False)
                    if cur_frame is not None and self._frame_has_start_action(cur_frame, stage):
                        need_nav = False
                if need_nav:
                    _, _, _, nav_err = self._navigate_to_stage_locked(stage, t0, attach_snapshot=False)
                    if nav_err is not None:
                        return nav_err
                f_out, err = self._run_task_toml(fight_toml, timeout_s=2700, t0=t0)
                if err is not None:
                    return err
                executed_mods.append("fight")
                if f_out:
                    captured_out.append(f_out)
                if after_toml:
                    a_out, err = self._run_task_toml(after_toml, timeout_s=non_battle_timeout_s, t0=t0)
                    self._update_daily_module_guard(
                        modules_run=after_mods,
                        attempted_visit_friends=should_visit_friends,
                        diag_text=_collect_daily_diag(a_out, err),
                        had_error=(err is not None),
                    )
                    if err is not None:
                        return err
                    executed_mods.extend(after_mods)
                    if a_out:
                        captured_out.append(a_out)
            finally:
                if executed_mods:
                    _finalize_daily_ledger(executed_mods, "\n".join(captured_out))
                    if executed_mods[-1] == "mall" and self._ui_navigator is not None:
                        try:
                            self._ui_navigator.navigate("home")
                        except Exception:
                            pass
            return ToolResult(
                ok=True, code=ErrorCode.OK,
                data={
                    "modules": dedup,
                    "fight_stage": stage,
                    "fight_times": fight_times,
                    "drones": drones,
                    "stone": 0,
                    "visit_friends": should_visit_friends,
                    "infrast_facilities": active_infrast_facs,
                },
                latency_ms=_elapsed_ms(t0),
            )

        return self._device_operation("maa_daily", t0, _op)

    def _candidate_prts_paths(self, identifier: str) -> list[Path]:
        paths: list[Path] = []
        if self._prts_cache_dir is not None:
            paths.append(self._prts_cache_dir / f"{identifier}.json")
        runner_cache = getattr(self.runner, "prts_cache_dir", None)
        if isinstance(runner_cache, (Path, str)):
            paths.append(Path(runner_cache) / f"{identifier}.json")
        paths.append(self.maa_config_dir.parent / "cache" / "prts" / f"{identifier}.json")
        env_cache, xdg_cache = os.environ.get("MAA_CACHE_DIR"), os.environ.get("XDG_CACHE_HOME")
        root = Path(env_cache) if env_cache else Path(xdg_cache or Path.home() / ".cache") / "maa"
        paths.append(root / "copilot" / f"{identifier}.json")
        return list(dict.fromkeys(paths))

    def resolve_copilot_stage(self, target: str) -> dict[str, str]:
        """Resolve stage code/id from local JSON, cached PRTS JSON, or search metadata."""
        if not isinstance(target, str) or not target.strip() or "\x00" in target:
            return {}
        identifier = copilot_id(target)
        paths = self._candidate_prts_paths(identifier) if identifier else ([Path(target.strip()).expanduser()] if "://" not in target else [])

        stage_name = ""
        for path in paths:
            if path.suffix.lower() != ".json" or not path.is_file():
                continue
            doc = read_json_safe(path, default=None)
            if isinstance(doc, dict) and isinstance(doc.get("stage_name"), str) and doc["stage_name"].strip():
                stage_name = doc["stage_name"].strip()
                break

        inferred = self._copilot_stage_ids.get(identifier, "")
        query = stage_name.removesuffix("#f#") or inferred
        level = self.gamedata.lookup_stage(query) if query else None
        if level is None and inferred:
            level = self.gamedata.lookup_stage(inferred)
        if level:
            return {"stage_name": stage_name or str(level["stage_id"]), "stage_id": str(level["stage_id"]), "stage_code": str(level["code"])}
        return {"stage_name": stage_name} if stage_name else {}

    def _ensure_not_on_squad_prep_locked(
        self,
        cur_frame: np.ndarray | None,
        stage_code: str,
        cur_detail: dict[str, Any] | None = None,
        *,
        locked: bool = True,
    ) -> tuple[np.ndarray | None, dict[str, Any] | None]:
        """Step back up to twice when stuck on SQUAD_PREP before a formation=True MAA run."""
        if cur_frame is not None and cur_detail is None:
            cur_detail = self._inspect_stage_detail(cur_frame, stage_code)
        for _ in range(2):
            if cur_frame is None or cur_detail is None:
                break
            in_squad = bool(
                cur_detail.get("is_squad_screen")
                or (
                    cur_detail.get("ov_scene") == "SQUAD_PREP"
                    and float(cur_detail.get("ov_scene_conf", 0.0) or 0.0) >= 0.75
                )
            )
            if not in_squad:
                break
            back_xy = cur_detail.get("back_xy") or (82, 37)
            logger.info("A3 SQUAD_PREP detected before MAA launch; tapping back=%s", back_xy)
            if locked:
                self._watcher_tap(int(back_xy[0]), int(back_xy[1]))
            else:
                self.ctrl.tap(int(back_xy[0]), int(back_xy[1]))
            self._sleep(0.85)
            cur_frame = self._screencap_fresh(allow_stale=False)
            cur_detail = self._inspect_stage_detail(cur_frame, stage_code) if cur_frame is not None else None
        return cur_frame, cur_detail

    def _load_copilot_doc(self, clean_target: str, *, allow_fetch: bool = False) -> dict[str, Any] | None:
        """Load local or cached PRTS copilot JSON (optionally fetching PRTS to cache first)."""
        if "://" in clean_target:
            pid = copilot_id(clean_target)
            if not pid:
                return None
            for path in self._candidate_prts_paths(pid):
                if path.suffix.lower() == ".json" and path.is_file():
                    doc = read_json_safe(path, default=None)
                    if isinstance(doc, dict):
                        return doc
            if allow_fetch:
                resolver = getattr(self.runner, "resolve_prts_to_cache", None)
                if callable(resolver):
                    try:
                        fetched = resolver(pid)
                        if isinstance(fetched, (Path, str)):
                            fp = Path(fetched)
                            if fp.is_file():
                                doc = read_json_safe(fp, default=None)
                                if isinstance(doc, dict):
                                    return doc
                    except Exception:
                        pass
                for path in self._candidate_prts_paths(pid):
                    if path.suffix.lower() == ".json" and path.is_file():
                        doc = read_json_safe(path, default=None)
                        if isinstance(doc, dict):
                            return doc
            return None
        path = Path(clean_target).expanduser()
        if path.suffix.lower() == ".json" and path.is_file():
            doc = read_json_safe(path, default=None)
            if isinstance(doc, dict):
                return doc
        return None

    def _plan_copilot_support_and_fillers(
        self,
        clean_target: str,
        *,
        formation: bool,
        support_usage: int,
        support_unit_name: str = "",
        user_additional: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Normalize MaaCore support flags and inject own highest-elite filler for solo/low-elite support runs.

        Prevents two Arknights + MaaCore failure modes:
        1. Solo-support copilots (0 own operators) fail to start because Arknights forbids squads
           with no owned operator (MAA Issue #17311 / PR #18745: use ``user_additional``).
        2. Support elite cap in Arknights is bound to the highest elite among owned operators
           IN THE CURRENT SQUAD; injecting the account's highest-elite owned operator prevents
           silent downscaling of borrowed E1/E2 carries when copilot own operators are lower elite.
        """
        cleaned_user_add: list[dict[str, Any]] = []
        for row in user_additional or ():
            if not isinstance(row, dict):
                continue
            op_name = str(row.get("name") or "").strip()
            if not op_name:
                continue
            try:
                op_skill = int(row.get("skill", 0) or 0)
            except (TypeError, ValueError):
                op_skill = 0
            if op_skill not in range(4):
                op_skill = 0
            cleaned_user_add.append({"name": op_name, "skill": op_skill})

        eff_usage = int(support_usage)
        eff_name = str(support_unit_name or "").strip()
        eff_add_trust = False
        filler_reason = ""

        def _base_family(op_name: str) -> str:
            for sep in ("(", "（"):
                if sep in op_name:
                    return op_name.split(sep, 1)[0].strip()
            return op_name.strip()

        lookup_op = getattr(self.gamedata, "lookup_operator", None)
        has_gd_ops = bool(getattr(self.gamedata, "_operators", None))

        doc = self._load_copilot_doc(clean_target, allow_fetch=bool(formation and (eff_usage > 0 or user_additional)))
        box_rows = self.memory.get_box()
        profile = _analyze_box_profile(box_rows)
        owned_map: dict[str, dict[str, int | None]] = profile["owned_map"]
        owned_names = set(owned_map.keys())
        box_max_elite = profile["max_elite"]

        required: list[str] = []
        missing_fixed: list[str] = []
        own_fixed: list[str] = []
        groups_raw: list[tuple[str, list[str]]] = []
        missing_all: list[str] = []
        total_slots = 0
        own_in_copilot = 0
        copilot_own_max_elite = -1

        if isinstance(doc, dict):
            required = _names(doc.get("opers"))
            missing_fixed = [n for n in required if n not in owned_names]
            own_fixed = [n for n in required if n in owned_names]
            groups_raw = [
                (str(g.get("name") or opts[0]), opts)
                for g in (doc.get("groups") or ())
                if isinstance(g, dict) and (opts := _names(g.get("opers")))
            ]
            missing_all, _, total_slots = _missing_operators(doc, owned_names)
            missing_groups_count = sum(1 for m in missing_all if m.startswith("组·"))
            own_groups_count = max(0, len(groups_raw) - missing_groups_count)
            own_in_copilot = len(own_fixed) + own_groups_count
            if own_in_copilot > 0:
                copilot_own_max_elite = 0
                for name in own_fixed:
                    e_val = owned_map[name]["elite"]
                    if e_val is not None:
                        copilot_own_max_elite = max(copilot_own_max_elite, int(e_val))

        if not formation or eff_usage <= 0:
            eff_name = ""
            will_use_support = False
        else:
            if eff_usage == 2 and not eff_name:
                if len(missing_fixed) == 1:
                    eff_name = missing_fixed[0]
                else:
                    eff_usage = 1
            if eff_usage != 2:
                eff_name = ""

            if eff_usage in (2, 3):
                will_use_support = True
            elif eff_usage == 1:
                will_use_support = bool(doc is None or len(missing_all) == 1)
            else:
                will_use_support = False

        excluded: set[str] = set(required)
        for _, opts in groups_raw:
            excluded.update(opts)
        if eff_name:
            excluded.add(eff_name)
        excluded_families = {_base_family(n) for n in excluded if n}

        # Canonicalize & filter caller-supplied user_additional (e.g. extra_operators=["银灰"]).
        normalized_user_add: list[dict[str, Any]] = []
        seen_add_families: set[str] = set()
        for row in cleaned_user_add:
            raw_name = row["name"]
            canon_name = raw_name
            if callable(lookup_op):
                try:
                    gd_row = lookup_op(raw_name)
                    if isinstance(gd_row, dict) and gd_row.get("name"):
                        canon_name = str(gd_row["name"]).strip()
                except Exception:
                    pass
            fam = _base_family(canon_name)
            if not canon_name or canon_name in excluded or fam in excluded_families or fam in seen_add_families:
                continue
            if owned_names and canon_name not in owned_names:
                continue
            if total_slots + len(normalized_user_add) >= 12:
                break
            seen_add_families.add(fam)
            normalized_user_add.append({"name": canon_name, "skill": row["skill"]})
        cleaned_user_add = normalized_user_add

        if not formation or not will_use_support:
            return {
                "support_usage": eff_usage,
                "support_unit_name": "",
                "user_additional": cleaned_user_add if formation else [],
                "add_trust": False,
                "will_use_support": False,
                "auto_filler_reason": "",
            }

        # Compute effective own operators & max elite including caller-supplied user_additional.
        eff_own_count = own_in_copilot + len(cleaned_user_add)
        eff_own_max_elite = copilot_own_max_elite
        for row in cleaned_user_add:
            info = owned_map.get(row["name"])
            if info is not None:
                e_val = info.get("elite")
                eff_own_max_elite = max(eff_own_max_elite, int(e_val or 0))
            elif eff_own_max_elite < 0:
                eff_own_max_elite = 0

        need_min_own = bool(doc is not None and eff_own_count == 0)
        need_elite_anchor = bool(
            doc is not None
            and box_max_elite is not None
            and box_max_elite > eff_own_max_elite
            and (total_slots + len(cleaned_user_add)) < 12
        )
        if need_min_own or need_elite_anchor:
            all_excl_families = excluded_families | seen_add_families
            all_excl_names = excluded | {r["name"] for r in cleaned_user_add}
            candidates: list[tuple[int, int, int, str]] = []
            for op_name, info in owned_map.items():
                if op_name in all_excl_names or _base_family(op_name) in all_excl_families:
                    continue
                if has_gd_ops and callable(lookup_op) and lookup_op(op_name) is None:
                    continue
                has_paren = 1 if ("(" in op_name or "（" in op_name) else 0
                elite_val = int(info["elite"] or 0)
                level_val = int(info["level"] or 0)
                candidates.append((-elite_val, has_paren, -level_val, op_name))
            candidates.sort()
            if candidates:
                chosen_name = candidates[0][3]
                cleaned_user_add.append({"name": chosen_name, "skill": 0})
                filler_reason = "solo_support_min_own" if need_min_own else "support_elite_cap_anchor"
            elif need_min_own:
                eff_add_trust = True
                filler_reason = "solo_support_add_trust_fallback"

        return {
            "support_usage": eff_usage,
            "support_unit_name": eff_name,
            "user_additional": cleaned_user_add,
            "add_trust": eff_add_trust,
            "will_use_support": will_use_support,
            "auto_filler_reason": filler_reason,
        }

    def _wait_for_live_battle_settle(
        self,
        post_frame: np.ndarray | None,
        post_hud: BattleHUDState,
        watcher_stats: dict[str, Any],
        *,
        max_wait_s: float = 240.0,
        poll_interval_s: float = 2.0,
    ) -> tuple[np.ndarray | None, BattleHUDState | None, bool]:
        """Wait for an active live battle to naturally finish after MAA finishes scripted actions.

        Many solo-carry PRTS copilots (e.g. infinite-duration skills ending with ``SpeedUp`` and
        no trailing ``SkillDaemon``) finish ``BattleProcessTask`` cleanly while the battle is still
        in progress. Instead of falsely aborting mid-battle, poll until ``VICTORY`` or ``DEFEAT``
        while skipping post-battle story cutscenes and respecting stop/guard signals.
        """
        if self._hud_parser is None:
            return post_frame, post_hud, False

        logger.info(
            "MAA copilot finished scripted actions while battle is live (hp=%s, enemies_left=%s/%s); "
            "waiting up to %.0fs for settlement",
            post_hud.hp,
            post_hud.enemies_left,
            post_hud.enemies_total,
            max_wait_s,
        )
        start_t = time.monotonic()
        max_polls = max(1, int(max_wait_s / max(0.5, poll_interval_s)))
        cur_frame = post_frame
        cur_hud: BattleHUDState | None = post_hud
        prev_sig = (post_hud.sub_state, post_hud.dp, post_hud.hp, post_hud.enemies_left, post_hud.paused)
        noop_same_streak = 0
        non_battle_streak = 0
        modal_streak = 0
        zero_hp_streak = 0
        story_skip_acted = False
        _story_reason_prefixes = ("右上角存在跳过", "画面存在对话", "底部存在剧情")

        if post_hud.sub_state == BattleSubState.MODAL_OBSTRUCTED and post_frame is not None:
            f0 = self._normalize_720(post_frame)
            cfm0 = self._detect_skip_confirm(f0)
            if cfm0 is not None:
                self._watcher_tap(*cfm0)
                watcher_stats["skips"] = int(watcher_stats.get("skips", 0)) + 1
                story_skip_acted = True
            else:
                skp0 = self._detect_skip_button(f0)
                if skp0 is not None:
                    self._watcher_tap(*skp0)
                    story_skip_acted = True
                elif str(getattr(post_hud, "modal_reason", "") or "").startswith(_story_reason_prefixes):
                    self._watcher_tap(640, 400)
                    story_skip_acted = True

        for _ in range(max_polls):
            if (time.monotonic() - start_t) >= max_wait_s:
                break
            if self._is_stop_requested():
                return cur_frame, cur_hud, True

            sleep_t0 = time.monotonic()
            slices = max(1, int(round(poll_interval_s / 0.5)))
            slice_s = poll_interval_s / float(slices)
            for _ in range(slices):
                if self._is_stop_requested():
                    return cur_frame, cur_hud, True
                self._sleep(slice_s)
            sleep_elapsed = time.monotonic() - sleep_t0

            if self._is_stop_requested():
                return cur_frame, cur_hud, True

            fresh = self._screencap_fresh(allow_stale=False)
            if fresh is None or not isinstance(fresh, np.ndarray) or fresh.size == 0:
                non_battle_streak += 1
                if non_battle_streak >= 6:
                    break
                continue
            frame_720 = self._normalize_720(fresh)
            if _is_nearly_black_frame(frame_720):
                non_battle_streak = min(non_battle_streak + 1, 4)
                continue

            hud = self._hud_parser.parse_hud(frame_720)
            cur_frame = fresh
            cur_hud = hud

            if hud.sub_state == BattleSubState.VICTORY:
                watcher_stats["saw_victory"] = True
                return cur_frame, cur_hud, False
            if hud.sub_state == BattleSubState.DEFEAT:
                watcher_stats["saw_defeat"] = True
                return cur_frame, cur_hud, False

            if hud.sub_state == BattleSubState.FREE_COMBAT:
                non_battle_streak = 0
                modal_streak = 0
                if hud.hp == 0 and hud.enemies_total and hud.enemies_left:
                    zero_hp_streak += 1
                    if zero_hp_streak >= 2:
                        watcher_stats["confirmed_zero_hp"] = True
                else:
                    zero_hp_streak = 0
                if hud.enemies_total and hud.enemies_total > 0 and hud.enemies_left is not None:
                    kills = max(0, int(hud.enemies_total) - int(hud.enemies_left))
                    prev_k = watcher_stats.get("max_kills")
                    watcher_stats["max_kills"] = kills if prev_k is None else max(int(prev_k), kills)
                    watcher_stats["enemies_total"] = int(hud.enemies_total)
                if hud.hp is not None:
                    prev_hp = watcher_stats.get("min_hp")
                    watcher_stats["min_hp"] = int(hud.hp) if prev_hp is None else min(int(prev_hp), int(hud.hp))

                if hud.paused:
                    return cur_frame, cur_hud, False

                sig = (hud.sub_state, hud.dp, hud.hp, hud.enemies_left, hud.paused)
                if sleep_elapsed < 0.05 and sig == prev_sig:
                    noop_same_streak += 1
                    if noop_same_streak >= 3:
                        return cur_frame, cur_hud, False
                else:
                    noop_same_streak = 0
                prev_sig = sig
                continue

            confirm_xy = self._detect_skip_confirm(frame_720)
            if confirm_xy is not None:
                self._watcher_tap(*confirm_xy)
                watcher_stats["skips"] = int(watcher_stats.get("skips", 0)) + 1
                story_skip_acted = True
                modal_streak = 0
                non_battle_streak = 0
                continue
            skip_xy = self._detect_skip_button(frame_720)
            if skip_xy is not None:
                self._watcher_tap(*skip_xy)
                story_skip_acted = True
                modal_streak = 0
                non_battle_streak = 0
                continue

            if hud.sub_state == BattleSubState.MODAL_OBSTRUCTED:
                modal_streak += 1
                if (
                    story_skip_acted
                    and modal_streak in (2, 4)
                    and str(getattr(hud, "modal_reason", "") or "").startswith(_story_reason_prefixes)
                ):
                    self._watcher_tap(640, 400)
                max_modal = 6 if story_skip_acted else 4
                if modal_streak >= max_modal:
                    return cur_frame, cur_hud, False
                continue

            non_battle_streak += 1
            max_non_battle = 8 if story_skip_acted else 6
            if non_battle_streak >= max_non_battle:
                return cur_frame, cur_hud, False

        return cur_frame, cur_hud, False

    def maa_copilot(
        self,
        target: str,
        formation: bool = True,
        support_usage: int = 0,
        raid: str = "normal",
        loop_times: int = 1,
        force_replay: bool = False,
        auto_navigate: bool = True,
        *,
        support_unit_name: str = "",
        user_additional: list[dict[str, Any]] | None = None,
        _require_stage_detail: bool = False,
    ) -> ToolResult:
        """Execute MAA Copilot with Anti-3★-Replay Gate and automatic victory recording."""
        t0 = time.perf_counter()
        if not isinstance(target, str) or not target.strip() or "\x00" in target:
            return _err(ErrorCode.BAD_ARGS, "请提供作业 URI 或本地 JSON 路径", t0)

        clean_target = target.strip()
        if "://" in clean_target:
            identifier = copilot_id(clean_target)
            if not identifier:
                return _err(ErrorCode.BAD_ARGS, "作业 URI 必须使用 prts:// 后接数字 ID", t0)
            clean_target = f"prts://{identifier}"
        else:
            try:
                local = Path(clean_target).expanduser().resolve()
            except (OSError, ValueError) as exc:
                return _err(ErrorCode.BAD_ARGS, str(exc), t0)
            if local.suffix.lower() != ".json" or not local.is_file():
                return _err(ErrorCode.BAD_ARGS, "找不到本地 JSON 作业", t0)
            clean_target = str(local)

        if (
            type(formation) is not bool or type(support_usage) is not int or support_usage not in range(4)
            or raid not in RAID_MODES or type(loop_times) is not int or not (0 < loop_times <= 2**31 - 1)
            or type(force_replay) is not bool or type(auto_navigate) is not bool
        ):
            return _err(ErrorCode.BAD_ARGS, "无效的编队、助战、难度、循环次数、重刷或自动寻路标志", t0)

        stage_meta = self.resolve_copilot_stage(clean_target)
        stage_code = stage_meta.get("stage_code", "")
        if not stage_code and clean_target.startswith("prts://"):
            resolver = getattr(self.runner, "resolve_prts_to_cache", None)
            pid = copilot_id(clean_target)
            if callable(resolver) and pid:
                try:
                    resolver(pid)
                except Exception:
                    pass
                stage_meta = self.resolve_copilot_stage(clean_target)
                stage_code = stage_meta.get("stage_code", "")

        if stage_code and not force_replay and self.memory.is_stage_3star_cleared(stage_code):
            return _err(
                ErrorCode.STAGE_ALREADY_CLEARED, f"关卡 {stage_code} 已三星通关", t0,
                data={"target": clean_target, **stage_meta}, hint=_REPLAY_HINT,
            )

        support_plan = self._plan_copilot_support_and_fillers(
            clean_target,
            formation=formation,
            support_usage=support_usage,
            support_unit_name=support_unit_name,
            user_additional=user_additional,
        )
        eff_support_usage = int(support_plan["support_usage"])
        eff_support_name = str(support_plan["support_unit_name"])
        eff_user_additional = list(support_plan["user_additional"])
        eff_add_trust = bool(support_plan["add_trust"])

        stage_navigable = bool(
            stage_code
            and (
                stage_code in _MAA_SUPPLIES_DIRECT_STAGES
                or bool(_LOWER_SUPPLY_STAGE_RE.fullmatch(stage_code.upper()))
                or (
                    self.gamedata.stage_episode(stage_code) is not None
                    and self.gamedata.is_maa_nav_supported(stage_code)
                )
            )
        )
        use_auto_nav = bool(auto_navigate and loop_times == 1 and raid == "normal" and stage_navigable)
        args = ["copilot", clean_target, "--batch", "--raid", raid, "--loop-times", str(loop_times)]
        if formation:
            args.extend(["--formation", "--support-unit-usage", str(eff_support_usage)])
            if eff_support_usage == 2 and eff_support_name:
                args.extend(["--support-unit-name", eff_support_name])
            if eff_user_additional:
                args.extend(["--user-additional", json.dumps(eff_user_additional, ensure_ascii=False)])
            if eff_add_trust:
                args.append("--add-trust")

        def _op() -> ToolResult:
            if self._perception is not None and (use_auto_nav or stage_code):
                cur_frame = self._screencap_fresh(allow_stale=False)
                cur_detail = self._inspect_stage_detail(cur_frame, stage_code) if cur_frame is not None else None
                if formation:
                    cur_frame, cur_detail = self._ensure_not_on_squad_prep_locked(
                        cur_frame, stage_code, cur_detail, locked=True
                    )
                if use_auto_nav:
                    if cur_frame is None:
                        return _err(ErrorCode.DEVICE_DISCONNECTED, "无法截屏确认关卡详情，已停止进入作战", t0)
                    if cur_detail and cur_detail["matches_expected"]:
                        early_cleared = self._harvest_stage_detail_if_cleared(
                            cur_detail,
                            stage_code,
                            force_replay=force_replay,
                            t0=t0,
                            target=clean_target,
                            stage_meta=stage_meta,
                        )
                        if early_cleared is not None:
                            return early_cleared
                    else:
                        _, _, nav_status, nav_err = self._navigate_to_stage_locked(stage_code, t0, attach_snapshot=True)
                        if nav_err is not None:
                            return nav_err
                        if nav_status == "opened_stage_detail":
                            early_cleared = self._harvest_stage_detail_if_cleared(
                                getattr(self, "_last_nav_detail", None),
                                stage_code,
                                force_replay=force_replay,
                                t0=t0,
                                target=clean_target,
                                stage_meta=stage_meta,
                            )
                            if early_cleared is not None:
                                return early_cleared
                        else:
                            post_frame = self._screencap_fresh(allow_stale=False)
                            post_detail = (
                                self._inspect_stage_detail(post_frame, stage_code)
                                if post_frame is not None
                                else {"matches_expected": False, "mismatch": False, "drawer_stage": ""}
                            )
                            if post_detail["matches_expected"]:
                                early_cleared = self._harvest_stage_detail_if_cleared(
                                    post_detail,
                                    stage_code,
                                    force_replay=force_replay,
                                    t0=t0,
                                    target=clean_target,
                                    stage_meta=stage_meta,
                                )
                                if early_cleared is not None:
                                    return early_cleared
                            else:
                                snap_data, img_b64, safety_err = self._post_nav_snapshot(t0)
                                if safety_err is not None:
                                    return safety_err
                                err_text = (
                                    f"导航后打开的是「{post_detail['drawer_stage']}」而非目标关卡「{stage_code}」，已阻止错打！"
                                    if post_detail["mismatch"]
                                    else "导航后未检测到目标关卡的「开始行动」按钮，已跳过 MAA 编队空转"
                                )
                                return ToolResult(
                                    ok=False,
                                    code=ErrorCode.MAA_FAILED,
                                    data={
                                        "target": clean_target,
                                        "nav_status": nav_status,
                                        "expected_stage": stage_code,
                                        "opened_stage": post_detail["drawer_stage"],
                                        **snap_data,
                                    },
                                    error=err_text,
                                    hint=_COPILOT_PRE_NAV_HINT,
                                    latency_ms=_elapsed_ms(t0),
                                    image_b64=img_b64,
                                )
                elif cur_detail is not None and cur_detail["mismatch"]:
                    return _err(
                        ErrorCode.VERIFICATION_FAILED,
                        f"当前打开的关卡详情页是「{cur_detail['drawer_stage']}」，与作业目标「{stage_code}」不符，已阻止错打关卡！",
                        t0,
                        data={
                            "target": clean_target,
                            "expected_stage": stage_code,
                            "opened_stage": cur_detail["drawer_stage"],
                        },
                        hint=f"请先导航或点击打开「{stage_code}」详情页（或设 auto_navigate=true），严禁在「{cur_detail['drawer_stage']}」页面跑「{stage_code}」作业！",
                        image_b64=_encode_frame_jpeg_b64(cur_frame),
                    )

                elif _require_stage_detail and not (cur_detail and cur_detail["matches_expected"]):
                    return _err(
                        ErrorCode.VERIFICATION_FAILED,
                        f"开始作战前无法确认「{stage_code}」详情页",
                        t0,
                        image_b64=_encode_frame_jpeg_b64(cur_frame),
                    )
                elif cur_detail and cur_detail["matches_expected"]:
                    early_cleared = self._harvest_stage_detail_if_cleared(
                        cur_detail,
                        stage_code,
                        force_replay=force_replay,
                        t0=t0,
                        target=clean_target,
                        stage_meta=stage_meta,
                    )
                    if early_cleared is not None:
                        return early_cleared

            self._sanitize_maa_avatar_cache()

            watcher_stats: dict[str, Any] = {
                "skips": 0,
                "max_kills": None,
                "enemies_total": None,
                "min_hp": None,
                "pause_recoveries": 0,
            }
            watch = self._hud_parser is not None or self._ocr is not None or self._has_skip_templates()
            with self._watch_copilot(watch, watcher_stats):
                _, err = self._run_runner(args, timeout_s=1800, t0=t0, is_copilot=True)

            max_k = watcher_stats.get("max_kills")
            tot_k = watcher_stats.get("enemies_total")
            battle_progress: dict[str, Any] = {
                "max_kills": max_k,
                "enemies_total": tot_k,
                "kill_ratio": (
                    round(float(max_k) / float(tot_k), 3)
                    if (max_k is not None and tot_k)
                    else None
                ),
                "min_hp": watcher_stats.get("min_hp"),
                "pause_recoveries": int(watcher_stats.get("pause_recoveries", 0)),
            }

            pid = copilot_id(clean_target)
            recoverable_failure = False
            if err is not None:
                err.data["auto_skipped_cutscenes"] = watcher_stats["skips"]
                err.data["battle_progress"] = battle_progress
                if eff_support_name:
                    err.data["support_unit_name"] = eff_support_name
                if eff_user_additional:
                    err.data["user_additional"] = eff_user_additional
                if support_plan["auto_filler_reason"]:
                    err.data["auto_filler_reason"] = support_plan["auto_filler_reason"]
                tail_txt = " ".join(str(x) for x in err.data.get("tail", ()))
                combined_error = f"{err.error} {err.data.get('stderr', '')} {tail_txt}"
                is_formation_err = bool(_COPILOT_FORMATION_FAILURE_RE.search(combined_error))
                recoverable_failure = (
                    self._hud_parser is not None
                    and not is_formation_err
                    and (
                        (err.code == ErrorCode.MAA_FAILED and bool(_COPILOT_IN_BATTLE_RE.search(combined_error)))
                        or err.code == ErrorCode.TIMEOUT
                        or (err.code == ErrorCode.CANCELLED and bool(watcher_stats.get("deploy_stalled")))
                    )
                )
                if not recoverable_failure:
                    if err.code == ErrorCode.MAA_FAILED:
                        if is_formation_err:
                            if pid:
                                self._record_copilot_failure(pid, err.error)
                        elif not _is_copilot_pre_battle_failure(combined_error):
                            if pid:
                                self._record_copilot_failure(pid, err.error)
                            if stage_code and not _is_resource_or_farm_stage(stage_code):
                                sf = self._record_stage_failure(stage_code, clean_target, err.error)
                                err.data["stage_fail_count"] = sf["fail_count"]
                                err.data["stage_breaker_tripped"] = sf["tripped"]
                                if sf["tripped"] and not err.hint:
                                    err.hint = _LEVELING_BREAKER_HINT
                    return err

            final_meta = self.resolve_copilot_stage(clean_target) or stage_meta
            final_code = final_meta.get("stage_code", stage_code)

            post_frame = None
            post_hud = None
            transitioned = False
            for probe in range(4):
                if probe:
                    self._sleep(1.5)
                post_frame = self._screencap_fresh(allow_stale=False)
                if post_frame is None or _is_nearly_black_frame(post_frame):
                    post_hud = None
                    transitioned = True
                    continue
                if self._hud_parser is not None:
                    post_hud = self._hud_parser.parse_hud(post_frame)
                    weak_modal = (
                        post_hud.sub_state == BattleSubState.MODAL_OBSTRUCTED
                        and not post_hud.modal_reason.startswith(("右上角存在跳过", "画面存在对话", "底部存在剧情"))
                    )
                    transitional_ui = (
                        (transitioned or recoverable_failure)
                        and post_hud.sub_state in (BattleSubState.NON_BATTLE, BattleSubState.MODAL_OBSTRUCTED)
                    )
                    if (weak_modal or transitional_ui) and not watcher_stats.get("saw_defeat"):
                        continue
                break
            is_live_combat = bool(
                post_hud is not None
                and post_hud.sub_state == BattleSubState.FREE_COMBAT
                and not post_hud.paused
            )
            is_post_battle_story = False
            if post_hud is not None and post_hud.sub_state == BattleSubState.MODAL_OBSTRUCTED:
                m_reason = str(getattr(post_hud, "modal_reason", "") or "")
                if m_reason.startswith(("右上角存在跳过", "画面存在对话", "底部存在剧情")):
                    is_post_battle_story = True
                elif post_frame is not None:
                    f720_post = self._normalize_720(post_frame)
                    is_post_battle_story = bool(
                        self._detect_skip_confirm(f720_post) is not None
                        or self._detect_skip_button(f720_post) is not None
                    )
            if (
                err is None
                and post_hud is not None
                and (is_live_combat or is_post_battle_story)
                and not watcher_stats.get("deploy_stalled")
                and not watcher_stats.get("saw_defeat")
            ):
                post_frame, post_hud, wait_cancelled = self._wait_for_live_battle_settle(
                    post_frame,
                    post_hud,
                    watcher_stats,
                )
                max_k = watcher_stats.get("max_kills")
                tot_k = watcher_stats.get("enemies_total")
                battle_progress = {
                    "max_kills": max_k,
                    "enemies_total": tot_k,
                    "kill_ratio": (
                        round(float(max_k) / float(tot_k), 3)
                        if (max_k is not None and tot_k)
                        else None
                    ),
                    "min_hp": watcher_stats.get("min_hp"),
                    "pause_recoveries": int(watcher_stats.get("pause_recoveries", 0)),
                }
                if wait_cancelled:
                    return _err(
                        ErrorCode.CANCELLED,
                        "等待战斗结算期间收到停止信号",
                        t0,
                        data={
                            "target": clean_target,
                            "battle_outcome": "cancelled",
                            "cleared_recorded": False,
                            "auto_skipped_cutscenes": watcher_stats["skips"],
                            "battle_progress": battle_progress,
                            **final_meta,
                        },
                        image_b64=_encode_frame_jpeg_b64(post_frame),
                    )
            post_img_b64 = _encode_frame_jpeg_b64(post_frame)
            if self._hud_parser is not None and post_hud is None and not watcher_stats.get("saw_defeat"):
                if err is not None and not watcher_stats.get("deploy_stalled"):
                    if pid and err.code in (ErrorCode.MAA_FAILED, ErrorCode.TIMEOUT):
                        self._record_copilot_failure(pid, err.error)
                    return err
                outcome = "loading_transition" if _is_nearly_black_frame(post_frame) else "post_capture_failed"
                return _err(
                    ErrorCode.VERIFICATION_FAILED,
                    f"MAA 作业结束但画面仍在加载或无法截图，未确认 {final_code or clean_target} 通关",
                    t0,
                    data={
                        "target": clean_target,
                        "battle_outcome": outcome,
                        "cleared_recorded": False,
                        "auto_skipped_cutscenes": watcher_stats["skips"],
                        "battle_progress": battle_progress,
                        **final_meta,
                    },
                    image_b64=post_img_b64,
                )

            if self._dataset_recorder is not None and post_frame is not None:
                try:
                    self._dataset_recorder.record_observation(
                        post_frame,
                        source="maa_copilot_post",
                        scene_hint=post_hud.sub_state.value if post_hud is not None else "",
                        stage_code=final_code or stage_code,
                        extra={"target": clean_target},
                    )
                except Exception:
                    pass
            confirmed_defeat = (
                (post_hud is not None and post_hud.sub_state == BattleSubState.DEFEAT)
                or (
                    loop_times == 1
                    and (post_hud is None or post_hud.sub_state != BattleSubState.VICTORY)
                    and (
                        watcher_stats.get("saw_defeat")
                        or (
                            watcher_stats.get("confirmed_zero_hp")
                            and post_hud is not None
                            and post_hud.sub_state in (BattleSubState.NON_BATTLE, BattleSubState.MODAL_OBSTRUCTED)
                        )
                    )
                )
            )
            if post_hud is not None or confirmed_defeat:
                if confirmed_defeat:
                    if pid:
                        self._record_copilot_failure(pid, "作战失败/理智返还")
                    failed_code = final_code or stage_code
                    sf = (
                        self._record_stage_failure(failed_code, clean_target, "作战失败/理智返还")
                        if (failed_code and not _is_resource_or_farm_stage(failed_code))
                        else {"fail_count": 0, "tripped": False}
                    )
                    defeat_hint = (
                        _LEVELING_BREAKER_HINT
                        if sf["tripped"]
                        else "作战未通过！请先点击关闭战败结算页，复盘后更换高人数低练作业、用 maa_run_plan 或先培养干员，严禁调用 update_account_state 记为通关。"
                    )
                    return _err(
                        ErrorCode.VERIFICATION_FAILED,
                        f"MAA 作业结束但结算画面为作战失败/理智返还，未记录 {final_code or clean_target} 通关",
                        t0,
                        data={
                            "target": clean_target,
                            "battle_outcome": "defeat",
                            "cleared_recorded": False,
                            "stage_fail_count": sf["fail_count"],
                            "stage_breaker_tripped": sf["tripped"],
                            "auto_skipped_cutscenes": watcher_stats["skips"],
                            "battle_progress": battle_progress,
                            "hud": post_hud.model_dump(mode="json") if post_hud is not None else None,
                            **final_meta,
                        },
                        hint=defeat_hint,
                        image_b64=post_img_b64,
                    )
                if watcher_stats.get("deploy_stalled"):
                    return _err(
                        ErrorCode.MODAL_OBSTRUCTED,
                        "MAA 战场暂停或部署选向持续卡住，已停止作业",
                        t0,
                        data={
                            "target": clean_target, "battle_outcome": "deploy_stalled",
                            "cleared_recorded": False, "battle_progress": battle_progress, **final_meta,
                        },
                        image_b64=post_img_b64,
                    )
                assert post_hud is not None
                if post_hud.sub_state == BattleSubState.FREE_COMBAT:
                    if post_hud.paused:
                        battle_outcome = "in_battle_paused"
                        err_msg = f"MAA 作业提前中止，战场处于暂停态（未通关、未记录 {final_code or clean_target} 3★）"
                        hint = (
                            "MAA 可能因固定编队/未识别干员提前暂停退出。请看截图："
                            "直接用 battle_observe(stage_code=..., auto_pause=True) + battle_deploy / "
                            "battle_wait(until_end=True, auto_skill=True) 接管打完残局，或点设置放弃行动改用 maa_run_plan / 其他作业。"
                        )
                    else:
                        battle_outcome = "in_battle_running"
                        err_msg = f"MAA 作业已跑完脚本但战斗尚未结束（未通关、未记录 {final_code or clean_target} 3★）"
                        hint = (
                            "战斗仍在运行中！请立即调用 battle_wait(stage_code=..., until_end=True, "
                            "max_seconds=150, auto_skill=True) 自动开技能并盯到最终结算，确认胜利后再登记通关。"
                        )
                    return _err(
                        ErrorCode.VERIFICATION_FAILED,
                        err_msg,
                        t0,
                        data={
                            "target": clean_target,
                            "battle_outcome": battle_outcome,
                            "cleared_recorded": False,
                            "auto_skipped_cutscenes": watcher_stats["skips"],
                            "battle_progress": battle_progress,
                            "hud": post_hud.model_dump(mode="json"),
                            **final_meta,
                        },
                        hint=hint,
                        image_b64=post_img_b64,
                    )
                if post_hud.sub_state == BattleSubState.MODAL_OBSTRUCTED:
                    return _err(
                        ErrorCode.VERIFICATION_FAILED,
                        f"MAA 作业提前结束且画面被剧情/教学弹窗遮挡（未通关、未记录 {final_code or clean_target} 3★）",
                        t0,
                        data={
                            "target": clean_target,
                            "battle_outcome": "modal_obstructed",
                            "cleared_recorded": False,
                            "auto_skipped_cutscenes": watcher_stats["skips"],
                            "battle_progress": battle_progress,
                            "hud": post_hud.model_dump(mode="json"),
                            **final_meta,
                        },
                        hint="请先用 ui_act 点击跳过/确认清掉剧情或教学遮挡；若仍在战场立即用 battle_observe 接管打完，若已胜利结算再调用 update_account_state 登记通关。",
                        image_b64=post_img_b64,
                    )

            if post_hud is None or post_hud.sub_state != BattleSubState.VICTORY:
                if err is not None:
                    if pid and err.code in (ErrorCode.MAA_FAILED, ErrorCode.TIMEOUT):
                        self._record_copilot_failure(pid, err.error)
                    failed_code = final_code or stage_code
                    if (
                        err.code == ErrorCode.MAA_FAILED
                        and failed_code
                        and not _is_resource_or_farm_stage(failed_code)
                        and battle_progress.get("max_kills") is not None
                    ):
                        sf = self._record_stage_failure(failed_code, clean_target, err.error)
                        err.data["stage_fail_count"] = sf["fail_count"]
                        err.data["stage_breaker_tripped"] = sf["tripped"]
                        if sf["tripped"] and not err.hint:
                            err.hint = _LEVELING_BREAKER_HINT
                    return err
                if (
                    isinstance(self.runner, (PersistentMaaCoreBackend, MaaCliBackend))
                    and self._hud_parser is not None
                    and not (loop_times == 1 and watcher_stats.get("saw_victory"))
                ):
                    return _err(
                        ErrorCode.VERIFICATION_FAILED,
                        f"MAA 作业已结束，画面未确认 {final_code or clean_target} 胜利",
                        t0,
                        data={"battle_outcome": "unverified", "cleared_recorded": False, "battle_progress": battle_progress, **final_meta},
                        image_b64=post_img_b64,
                    )

            stars: int | None = None
            route_doc = None
            if final_code and hasattr(self.gamedata, "lookup_stage_routes"):
                try:
                    route_doc = self.gamedata.lookup_stage_routes(final_code)
                except Exception:
                    route_doc = None
            max_life = int(route_doc.get("max_life") or 0) if isinstance(route_doc, dict) else 0
            used_support = bool(support_plan["will_use_support"])
            if max_life == 1 and not used_support:
                stars = 3
            elif post_frame is not None and self._hud_parser is not None:
                detect_stars_fn = getattr(self._hud_parser, "detect_settlement_stars", None)
                if callable(detect_stars_fn):
                    detected_stars = detect_stars_fn(post_frame)
                    if type(detected_stars) is int and 1 <= detected_stars <= 3:
                        stars = detected_stars
                    if stars is None or stars < 3:
                        parse_hud_fn = getattr(self._hud_parser, "parse_hud", None)
                        for _ in range(4):
                            self._sleep(0.55)
                            poll_frame = self._screencap_fresh(allow_stale=False)
                            if poll_frame is None:
                                break
                            if callable(parse_hud_fn):
                                poll_hud = parse_hud_fn(poll_frame)
                                poll_sub = getattr(poll_hud, "sub_state", None)
                                if poll_sub not in (None, BattleSubState.VICTORY):
                                    break
                            cur_stars = detect_stars_fn(poll_frame)
                            if type(cur_stars) is int and 1 <= cur_stars <= 3:
                                stars = cur_stars if stars is None else max(stars, cur_stars)
                                if stars == 3:
                                    break

            if pid:
                self._clear_copilot_failure(pid)
            if final_code:
                self._clear_stage_failure(final_code)
                ledger = getattr(self.memory, "ledger", None)
                if ledger is not None:
                    ledger.commit_stage_result(
                        stage_code=final_code,
                        victory=True,
                        stars=stars,
                        used_support=used_support,
                        is_drill=False,
                        run_id=str(final_meta.get("pid") or pid or ""),
                        source="maa_copilot",
                    )
                    ledger.invalidate_fields(("sanity_cur", "lmd"), reason="maa_copilot_victory")
                    if callable(getattr(ledger, "invalidate_depot", None)):
                        ledger.invalidate_depot(reason="maa_copilot_victory")
                else:
                    self.memory.record_cleared_stage(final_code, stars=stars if stars is not None else 0)
                adj_fn = getattr(self.gamedata, "adjacent_main_stages", None)
                if callable(adj_fn):
                    nxt = (adj_fn(final_code) or {}).get("next")
                    if isinstance(nxt, dict) and nxt.get("code"):
                        try:
                            nxt_code = str(nxt["code"])
                            nxt_order = int(nxt.get("main_order") or 0)
                            cur_stage = str(self.memory.get_snapshot().current_main_stage or "").strip()
                            cur_row = self.gamedata.lookup_stage(cur_stage) if cur_stage else None
                            cur_order = int(cur_row.get("main_order") or 0) if isinstance(cur_row, dict) else 0
                            if not cur_stage or cur_order <= 0 or nxt_order >= cur_order:
                                self.memory.update_snapshot(current_main_stage=nxt_code)
                        except Exception:
                            pass
            return ToolResult(
                ok=True,
                code=ErrorCode.OK,
                data={
                    "target": clean_target,
                    "raid": raid,
                    "formation": formation,
                    "loop_times": loop_times,
                    "auto_navigate": use_auto_nav,
                    "battle_outcome": post_hud.sub_state.value if post_hud is not None else "unknown",
                    "stars": stars,
                    "used_support": used_support,
                    **({"support_unit_name": eff_support_name} if eff_support_name else {}),
                    **({"user_additional": eff_user_additional} if eff_user_additional else {}),
                    **({"auto_filler_reason": support_plan["auto_filler_reason"]} if support_plan["auto_filler_reason"] else {}),
                    "cleared_recorded": bool(final_code),
                    "auto_skipped_cutscenes": watcher_stats["skips"],
                    "battle_progress": battle_progress,
                    **final_meta,
                },
                latency_ms=_elapsed_ms(t0),
                image_b64=post_img_b64,
            )

        return self._device_operation("maa_copilot", t0, _op)

    @staticmethod
    def _query_prts(stage_id: str, limit: int, *, document: str = "") -> list[Any]:
        params: dict[str, Any] = {"page": 1, "limit": limit, "order_by": "views", "desc": "true"}
        if stage_id:
            params["level_keyword"] = stage_id
        if document:
            params["document"] = document
        query = urlencode(params)
        req = Request(f"{PRTS_QUERY_URL}?{query}", headers={"Accept": "application/json", "User-Agent": "dafeiyu-ak-v3/3.0"})
        with urlopen(req, timeout=12) as resp:
            payload = json.load(resp)
        data = payload.get("data") if isinstance(payload, dict) else payload
        items = data.get("data") if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise ValueError("PRTS 返回了无效的作业列表")
        return items

    def prts_search(
        self,
        stage: str,
        limit: int = 15,
        mode: str = "normal",
        prefer_support: bool = False,
    ) -> ToolResult:
        """Lock-free PRTS query supporting normal, paradox (mem_*), and SSS copilot search."""
        t0 = time.perf_counter()
        if not isinstance(stage, str) or type(limit) is not int or limit < 1:
            return _err(ErrorCode.BAD_ARGS, "请提供关卡和正整数条数", t0)
        norm_mode = str(mode or "normal").strip().lower()
        if norm_mode not in ("normal", "paradox", "sss"):
            return _err(ErrorCode.BAD_ARGS, f"无效的 prts_search 模式：{mode!r}（仅支持 normal/paradox/sss）", t0)

        if norm_mode == "paradox":
            clean_kw = stage.strip()
            if not clean_kw:
                return _err(ErrorCode.BAD_ARGS, "检索悖论模拟作业需要提供干员或关卡关键词（如 mem_myrtle_1 或 桃金娘）", t0)
            try:
                items = self._query_prts(clean_kw, max(20, limit * 3))
                candidates: list[dict[str, Any]] = []
                kw_lower = clean_kw.lower()
                for item in items:
                    if not isinstance(item, dict) or not re.fullmatch(r"[0-9]+", str(item.get("id"))):
                        continue
                    content = item.get("content", item)
                    try:
                        if isinstance(content, str):
                            content = json.loads(content)
                        if not isinstance(content, dict) or str(content.get("type", "")).upper() == "SSS":
                            continue
                        stage_name = str(content.get("stage_name") or item.get("stage_id") or "").strip()
                        doc = content.get("doc") if isinstance(content.get("doc"), dict) else {}
                        title = " ".join(str(doc.get("title") or item.get("title") or stage_name).split())
                        details = " ".join(str(doc.get("details") or "").split())
                        if not (stage_name.lower().startswith("mem_") or kw_lower in stage_name.lower() or kw_lower in title.lower()):
                            continue
                    except (TypeError, ValueError, RecursionError):
                        continue
                    candidates.append({
                        "id": item["id"],
                        "uri": f"prts://{item['id']}",
                        "mode": "paradox",
                        "stage_name": stage_name,
                        "title": title[:115],
                        "details": details[:160],
                        "views": int(_safe_float(item.get("views"))),
                        "rating_ratio": _safe_float(item.get("rating_ratio")),
                    })
                candidates.sort(key=lambda r: (-r["rating_ratio"], -r["views"]))
            except (OSError, ValueError) as exc:
                return _err(ErrorCode.MAA_FAILED, f"PRTS 悖论模拟查询失败（{exc}）", t0)
            return ToolResult(
                ok=True,
                code=ErrorCode.OK,
                data={"mode": "paradox", "query": clean_kw, "candidates": candidates[:limit]},
                latency_ms=_elapsed_ms(t0),
            )

        if norm_mode == "sss":
            clean_kw = stage.strip()
            keyword = "" if clean_kw.lower() in ("", "all", "sss", "保全派驻") else clean_kw
            try:
                items = self._query_prts(keyword, max(20, limit * 3), document="SSS")
                candidates_sss: list[dict[str, Any]] = []
                for item in items:
                    if not isinstance(item, dict) or not re.fullmatch(r"[0-9]+", str(item.get("id"))):
                        continue
                    content = item.get("content", item)
                    try:
                        if isinstance(content, str):
                            content = json.loads(content)
                        if not isinstance(content, dict) or str(content.get("type", "")).upper() != "SSS":
                            continue
                        stage_name = str(content.get("stage_name") or item.get("stage_id") or "").strip()
                        doc = content.get("doc") if isinstance(content.get("doc"), dict) else {}
                        title = " ".join(str(doc.get("title") or item.get("title") or stage_name).split())
                        details = " ".join(str(doc.get("details") or "").split())
                    except (TypeError, ValueError, RecursionError):
                        continue
                    candidates_sss.append({
                        "id": item["id"],
                        "uri": f"prts://{item['id']}",
                        "mode": "sss",
                        "stage_name": stage_name,
                        "title": title[:115],
                        "details": details[:160],
                        "views": int(_safe_float(item.get("views"))),
                        "rating_ratio": _safe_float(item.get("rating_ratio")),
                    })
                candidates_sss.sort(key=lambda r: (-r["rating_ratio"], -r["views"]))
            except (OSError, ValueError) as exc:
                return _err(ErrorCode.MAA_FAILED, f"PRTS 保全派驻查询失败（{exc}）", t0)
            return ToolResult(
                ok=True,
                code=ErrorCode.OK,
                data={"mode": "sss", "query": clean_kw, "candidates": candidates_sss[:limit]},
                latency_ms=_elapsed_ms(t0),
            )

        level = self.gamedata.lookup_stage(stage)
        if not level:
            return _err(ErrorCode.BAD_ARGS, "未找到关卡", t0)

        stage_id = str(level["stage_id"])
        profile = _analyze_box_profile(self.memory.get_box())
        failed_records = self._load_failed_copilots()
        friend_names: set[str] = set()
        get_friends = getattr(self.memory, "get_friend_supports", None)
        if callable(get_friends):
            try:
                for unit in get_friends() or ():
                    uname = str(getattr(unit, "name", "") or (unit.get("name") if isinstance(unit, dict) else "")).strip()
                    if uname:
                        friend_names.add(uname)
            except Exception:
                friend_names = set()
        try:
            fetch_limit = max(30, limit * 4)
            items = self._query_prts(stage_id, fetch_limit)
            allowed_stages = {stage_id, level["code"], level.get("level_id"), level.get("name"), f"{stage_id}#f#"}
            candidates: list[dict[str, Any]] = []
            for item in items:
                if not isinstance(item, dict) or not re.fullmatch(r"[0-9]+", str(item.get("id"))):
                    continue
                content = item.get("content", item)
                try:
                    if isinstance(content, str):
                        content = json.loads(content)
                    if not isinstance(content, dict) or str(content.get("type", "")).upper() == "SSS":
                        continue
                    stage_name = content.get("stage_name") or item.get("stage_id") or stage_id
                    if stage_name not in allowed_stages:
                        continue
                    doc = content.get("doc") if isinstance(content.get("doc"), dict) else {}
                    title = " ".join(str(doc.get("title") or item.get("title") or level["code"]).split())
                    details = " ".join(str(doc.get("details") or "").split())
                    fail_rec = failed_records.get(str(item["id"]), {})
                    failed_count = (
                        int(fail_rec.get("fail_count", 0) or 0)
                        if fail_rec.get("fingerprint") == profile["fingerprint"]
                        else 0
                    )
                    fit = _evaluate_copilot_fit(
                        content,
                        profile=profile,
                        title=title,
                        details=details,
                        failed_count=failed_count,
                    )
                except (TypeError, ValueError, RecursionError):
                    continue
                is_raid = str(stage_name).endswith("#f#") or _safe_float(content.get("difficulty")) == 2
                missing_list = fit["missing"]
                borrowed_op = ""
                borrowed_rarity = 0
                matches_friend = False
                if len(missing_list) == 1 and fit["support"]:
                    m0 = str(missing_list[0] or "").strip()
                    if m0 and not m0.startswith("组·"):
                        borrowed_op = m0
                        gd_op = self.gamedata.lookup_operator(borrowed_op)
                        if isinstance(gd_op, dict):
                            borrowed_rarity = int(gd_op.get("rarity", 0) or 0)
                        if friend_names and borrowed_op in friend_names:
                            matches_friend = True
                elif not missing_list and friend_names:
                    for op_row in content.get("opers") or ():
                        oname = str(op_row.get("name") or "").strip() if isinstance(op_row, dict) else ""
                        if oname and oname in friend_names:
                            gd_op = self.gamedata.lookup_operator(oname)
                            rr = int(gd_op.get("rarity", 0) or 0) if isinstance(gd_op, dict) else 0
                            if rr >= 6:
                                matches_friend = True
                                borrowed_op = oname
                                borrowed_rarity = rr
                                break

                if matches_friend:
                    support_borrowable = True
                elif len(missing_list) == 1 and fit["support"]:
                    # Never waste 70s polling friend lists for 1★-4★ low-star operators (e.g. 卡缇/蛇屠箱)
                    # that nobody shares as support units; allow 6★ carries and compact-5★ <=4-op carries.
                    support_borrowable = bool(
                        borrowed_rarity >= 6
                        or (borrowed_rarity == 5 and fit["count"] <= 4)
                        or borrowed_rarity == 0
                    )
                else:
                    support_borrowable = False

                candidates.append({
                    "id": item["id"],
                    "uri": f"prts://{item['id']}",
                    "title": title[:115],
                    "details": details[:160],
                    "is_raid": is_raid,
                    "oper_count": fit["count"],
                    "missing_opers": missing_list,
                    "missing_count": len(missing_list),
                    "support_eligible": fit["support"],
                    "matches_friend_support": matches_friend,
                    "borrowed_operator": borrowed_op,
                    "borrowed_rarity": borrowed_rarity,
                    "support_borrowable": support_borrowable,
                    "fit_tier": fit["fit_tier"],
                    "fit_label": fit["fit_label"],
                    "is_low_end_tag": fit["is_low_end_tag"],
                    "failed_recently": fit["failed_recently"],
                    "warnings": fit["warnings"],
                    "views": int(_safe_float(item.get("views"))),
                    "rating_ratio": _safe_float(item.get("rating_ratio")),
                })
            if prefer_support:
                candidates.sort(
                    key=lambda r: (
                        r["oper_count"] == 0,
                        r["failed_recently"],
                        not r["matches_friend_support"],
                        not r["support_borrowable"],
                        not (r["support_eligible"] and r["missing_count"] == 1),
                        0 if (r["borrowed_rarity"] >= 6 or r["borrowed_rarity"] == 0) else 1,
                        0 if r["oper_count"] <= 4 else 1,
                        r["fit_tier"],
                        r["missing_count"],
                        r["is_raid"],
                        -r["rating_ratio"],
                        -r["views"],
                    )
                )
            elif profile["is_low_level_account"]:
                candidates.sort(
                    key=lambda r: (
                        r["oper_count"] == 0,
                        r["failed_recently"],
                        r["missing_count"] > 0 and not r["support_eligible"],
                        r["fit_tier"],
                        r["missing_count"],
                        r["is_raid"],
                        not r["is_low_end_tag"],
                        -min(r["oper_count"], 10),
                        -r["rating_ratio"],
                        -r["views"],
                    )
                )
            else:
                candidates.sort(
                    key=lambda r: (
                        r["oper_count"] == 0,
                        r["failed_recently"],
                        r["fit_tier"],
                        r["missing_count"],
                        r["is_raid"],
                        -r["rating_ratio"],
                        -r["views"],
                    )
                )
        except (OSError, ValueError) as exc:
            return _err(ErrorCode.MAA_FAILED, f"PRTS 查询失败（{exc}）", t0)

        candidates = candidates[:limit]
        stage_ids = self._copilot_stage_ids | {copilot_id(row["uri"]): stage_id for row in candidates}
        self._copilot_stage_ids = dict(list(stage_ids.items())[-256:])
        tut_hint = ""
        if level.get("is_tutorial") and not candidates:
            tut_hint = (
                f"{level['code']} 为预设编队主线必经教学关（0 理智，无现成 PRTS 挂机作业）："
                f"请先通过 game_lookup 确认干员与坐标，优先调用 maa_run_plan(stage_code='{level['code']}', "
                "actions=[...], auto_skill_daemon=True) 将部署与自动释放技能全权交给 MAA 执行！"
            )
        sf = self.get_stage_failure_status(str(level["code"]))
        if sf["tripped"] and not tut_hint:
            tut_hint = f"关卡 {level['code']} 当前练度已连续失败 {sf['fail_count']} 次（仅参考提示，不拦截指令）：{_LEVELING_BREAKER_HINT}"
        resp_data: dict[str, Any] = {
            "stage_id": stage_id,
            "stage_code": str(level["code"]),
            "stage_fail_count": sf["fail_count"],
            "stage_breaker_tripped": sf["tripped"],
            "box_profile": {
                "owned_count": profile["owned_count"],
                "has_level_info": profile["has_level_info"],
                "max_elite": profile["max_elite"],
                "top_avg_level": profile["top_avg_level"],
                "is_low_level_account": profile["is_low_level_account"],
                "fingerprint": profile["fingerprint"],
            },
            "candidates": candidates,
        }
        if sf["tripped"]:
            resp_data["training_required_hint"] = _LEVELING_BREAKER_HINT
        return ToolResult(
            ok=True,
            code=ErrorCode.OK,
            data=resp_data,
            hint=tut_hint,
            latency_ms=_elapsed_ms(t0),
        )

    def find_support_carry_copilots(self, stage: str, *, max_candidates: int = 2) -> list[dict[str, Any]]:
        """Find ranked non-failed PRTS copilots matching a borrowable friend support carry."""
        cap = max(1, int(max_candidates))
        res = self.prts_search(stage=stage, limit=max(8, cap * 4), mode="normal", prefer_support=True)
        if not res.ok or not isinstance(res.data, dict):
            return []
        out: list[dict[str, Any]] = []
        seen_uris: set[str] = set()
        for cand in res.data.get("candidates") or ():
            if not isinstance(cand, dict) or cand.get("failed_recently") or cand.get("is_raid"):
                continue
            if cand.get("fit_label") == "unmet_requirement":
                continue
            uri = str(cand.get("uri") or "").strip()
            if not uri or uri in seen_uris:
                continue
            matches_friend = bool(cand.get("matches_friend_support"))
            missing_cnt = int(cand.get("missing_count", 0) or 0)
            borrowable = bool(cand.get("support_borrowable"))
            # Never pick 0-missing copilots (unless matched to a friend 6★) or unborrowable low-star supports.
            if matches_friend or (cand.get("support_eligible") and missing_cnt == 1 and borrowable):
                seen_uris.add(uri)
                out.append(cand)
                if len(out) >= cap:
                    break
        return out

    def find_support_carry_copilot(self, stage: str) -> dict[str, Any] | None:
        """Find best PRTS copilot matching a friend support carry or 1-missing support run."""
        cands = self.find_support_carry_copilots(stage, max_candidates=1)
        return cands[0] if cands else None

    def maa_utility(self, action: str, theme: str = "默认", custom_task: str = "") -> ToolResult:
        """Run MAA built-in Custom utilities, SwitchTheme, stores, events, or authorized gacha."""
        t0 = time.perf_counter()
        if not isinstance(action, str) or not action.strip():
            return _err(ErrorCode.BAD_ARGS, "请提供有效的功能动作 action", t0)
        norm_action = action.strip().lower()

        guard_status = self.guard.status()
        if (
            norm_action in _GACHA_UTILITY_ACTIONS
            and bool(getattr(guard_status, "enabled", False))
            and not guard_status.allow_orundum_gacha
        ):
            return _err(
                ErrorCode.SAFETY_BLOCKED,
                "未开启合成玉/自动寻访授权（allow_orundum_gacha=False）",
                t0,
                hint="请先由博士在面板或配置开启 allow_orundum_gacha=True 后再执行自动寻访。",
            )

        if norm_action == "switch_theme":
            clean_theme = str(theme or "默认").strip() or "默认"
            toml = _task_toml("SwitchTheme", {"enable": True, "themes": [clean_theme]})
            meta: dict[str, Any] = {"action": norm_action, "theme": clean_theme}
        elif norm_action == "minigame":
            clean_custom = str(custom_task or "").strip()
            if not clean_custom or not _MINIGAME_TASK_RE.fullmatch(clean_custom):
                return _err(
                    ErrorCode.BAD_ARGS,
                    f"非法或不允许的小游戏任务名：{custom_task!r}（仅允许 MiniGame@* 或 BlackFlowTemporary@Begin）",
                    t0,
                    hint="请先调用 maa_activity 获取当期可用的 miniGame task_name。",
                )
            toml = self._build_custom_sequence_toml([clean_custom])
            meta = {"action": norm_action, "task_names": [clean_custom]}
        elif norm_action in _UTILITY_CUSTOM_ACTIONS:
            task_names = list(_UTILITY_CUSTOM_ACTIONS[norm_action])
            toml = self._build_custom_sequence_toml(task_names)
            meta = {"action": norm_action, "task_names": task_names}
        else:
            valid = ", ".join([*_UTILITY_CUSTOM_ACTIONS.keys(), "switch_theme", "minigame"])
            return _err(ErrorCode.BAD_ARGS, f"未知工具动作 {action!r}（支持：{valid}）", t0)

        def _op() -> ToolResult:
            _, err = self._run_task_toml(toml, timeout_s=300, t0=t0)
            if err is not None:
                snap_data, img_b64, safety_err = self._post_nav_snapshot(t0)
                if safety_err is not None:
                    return safety_err
                if snap_data:
                    err.data.update(snap_data)
                if img_b64:
                    err.image_b64 = img_b64
                return err

            ledger = getattr(self.memory, "ledger", None)
            if ledger is not None:
                try:
                    if norm_action in _GACHA_UTILITY_ACTIONS or norm_action == "free_recruit_event":
                        ledger.invalidate_fields(("orundum",), reason=f"maa_utility:{norm_action}")
                        if callable(getattr(ledger, "invalidate_depot", None)):
                            ledger.invalidate_depot(reason=f"maa_utility:{norm_action}")
                        if callable(getattr(ledger, "invalidate_roster", None)):
                            ledger.invalidate_roster(reason=f"maa_utility:{norm_action}")
                    elif norm_action in (
                        "collect_mail",
                        "synthesize_materials",
                        "green_ticket_store",
                        "yellow_ticket_store",
                        "red_ticket_store",
                        "sign_in_event",
                        "mining_event",
                        "orundum_event",
                        "special_access_event",
                    ):
                        ledger.invalidate_fields(("lmd", "orundum", "originite"), reason=f"maa_utility:{norm_action}")
                        if callable(getattr(ledger, "invalidate_depot", None)):
                            ledger.invalidate_depot(reason=f"maa_utility:{norm_action}")
                    elif norm_action == "raise_potential":
                        if callable(getattr(ledger, "invalidate_roster", None)):
                            ledger.invalidate_roster(reason="maa_utility:raise_potential")
                except Exception:
                    pass
            snap_data, img_b64, safety_err = self._post_nav_snapshot(t0)
            if safety_err is not None:
                return safety_err
            hint = "潜能提升完成，建议调用 maa_scan_box 更新干员档案。" if norm_action == "raise_potential" else ""
            return ToolResult(
                ok=True,
                code=ErrorCode.OK,
                data={**meta, **snap_data},
                hint=hint,
                latency_ms=_elapsed_ms(t0),
                image_b64=img_b64,
            )

        return self._device_operation("maa_utility", t0, _op)

    def maa_special_copilot(self, mode: str, target: str, loop_times: int = 1) -> ToolResult:
        """Execute MAA ``ParadoxCopilot`` (mem_*) or ``SSSCopilot`` (Stationary Security Service)."""
        t0 = time.perf_counter()
        norm_mode = str(mode or "").strip().lower()
        if norm_mode not in ("paradox", "sss"):
            return _err(ErrorCode.BAD_ARGS, f"无效的专项抄作业模式：{mode!r}（仅支持 paradox/sss）", t0)
        if not isinstance(target, str) or not target.strip() or "\x00" in target:
            return _err(ErrorCode.BAD_ARGS, "请提供作业 URI（prts://<id>）或本地 JSON 路径", t0)
        if type(loop_times) is not int or not (1 <= loop_times <= 99):
            return _err(ErrorCode.BAD_ARGS, "loop_times 必须是 1~99 的整数", t0)

        clean_target = target.strip()
        resolved_target = clean_target
        if "://" in clean_target:
            pid = copilot_id(clean_target)
            if not pid:
                return _err(ErrorCode.BAD_ARGS, "作业 URI 必须使用 prts:// 后接数字 ID", t0)
            resolved_target = f"prts://{pid}"
            resolver = getattr(self.runner, "resolve_prts_to_cache", None)
            if callable(resolver):
                try:
                    cached = resolver(pid, kind=norm_mode)
                except TypeError:
                    cached = resolver(pid)
                if isinstance(cached, (Path, str)) and Path(cached).is_file():
                    resolved_target = str(Path(cached).resolve())
        else:
            try:
                local = Path(clean_target).expanduser().resolve()
            except (OSError, ValueError) as exc:
                return _err(ErrorCode.BAD_ARGS, str(exc), t0)
            if local.suffix.lower() != ".json" or not local.is_file():
                return _err(ErrorCode.BAD_ARGS, "找不到本地 JSON 作业文件", t0)
            resolved_target = str(local)

        if norm_mode == "paradox":
            toml = _task_toml("ParadoxCopilot", {"enable": True, "filename": resolved_target})
        else:
            toml = _task_toml("SSSCopilot", {"enable": True, "filename": resolved_target, "loop_times": loop_times})

        def _op() -> ToolResult:
            watcher_stats = {"skips": 0}
            watch = norm_mode == "paradox" and (self._ocr is not None or self._has_skip_templates())
            with self._watch_copilot(watch, watcher_stats):
                _, err = self._run_task_toml(toml, timeout_s=1800, t0=t0)

            if err is not None:
                err.data["auto_skipped_cutscenes"] = watcher_stats["skips"]
                return err

            post_img_b64: str | None = None
            post_outcome = "unknown"
            if self._hud_parser is not None:
                post_frame = self._screencap_fresh(allow_stale=False)
                post_img_b64 = _encode_frame_jpeg_b64(post_frame)
                if isinstance(post_frame, np.ndarray) and post_frame.size > 0:
                    post_hud = self._hud_parser.parse_hud(post_frame)
                    post_outcome = post_hud.sub_state.value
                    if post_hud.sub_state in (
                        BattleSubState.DEFEAT,
                        BattleSubState.FREE_COMBAT,
                        BattleSubState.MODAL_OBSTRUCTED,
                    ):
                        return _err(
                            ErrorCode.VERIFICATION_FAILED,
                            f"专项作业结束但画面处于 {post_hud.sub_state.value}，未确认胜利通关",
                            t0,
                            data={
                                "mode": norm_mode,
                                "target": clean_target,
                                "resolved_target": resolved_target,
                                "battle_outcome": post_outcome,
                                "auto_skipped_cutscenes": watcher_stats["skips"],
                                "hud": post_hud.model_dump(mode="json"),
                            },
                            hint="请查看截图确认专项作业是否战败、仍在战斗中或被弹窗遮挡。",
                            image_b64=post_img_b64,
                        )

            return ToolResult(
                ok=True,
                code=ErrorCode.OK,
                data={
                    "mode": norm_mode,
                    "target": clean_target,
                    "resolved_target": resolved_target,
                    "loop_times": loop_times,
                    "battle_outcome": post_outcome,
                    "auto_skipped_cutscenes": watcher_stats["skips"],
                },
                latency_ms=_elapsed_ms(t0),
                image_b64=post_img_b64,
            )

        return self._device_operation("maa_special_copilot", t0, _op)

    def maa_endgame(
        self,
        mode: str,
        theme: str = "",
        sub_mode: int = 0,
        starts_count: int = 1,
        squad: str = "指挥分队",
        roles: str = "取长补短",
        core_char: str = "",
        difficulty: int = 0,
        investment_enabled: bool = True,
        stop_when_investment_full: bool = False,
        tool_to_craft: str = "荧光棒",
        increment_mode: int = 0,
        num_craft_batches: int = 16,
    ) -> ToolResult:
        """Run MAA autonomous endgame loops: Roguelike, StrongholdProtocol, or Reclamation."""
        t0 = time.perf_counter()
        norm_mode = str(mode or "").strip().lower()
        if norm_mode not in ("roguelike", "stronghold", "reclamation"):
            return _err(ErrorCode.BAD_ARGS, f"无效的玩法模式：{mode!r}（支持 roguelike/stronghold/reclamation）", t0)

        if norm_mode == "roguelike":
            resolved_theme = (theme or "").strip() or "Phantom"
            if resolved_theme not in _VALID_ROGUELIKE_THEMES:
                return _err(
                    ErrorCode.BAD_ARGS,
                    f"无效的肉鸽主题：{resolved_theme!r}（支持：{', '.join(sorted(_VALID_ROGUELIKE_THEMES))}）",
                    t0,
                )
            if type(sub_mode) is not int or sub_mode not in _VALID_ROGUELIKE_MODES:
                return _err(ErrorCode.BAD_ARGS, "肉鸽 sub_mode 仅支持 0/1/4/5/6/7", t0)
            if type(starts_count) is not int or not (1 <= starts_count <= 20):
                return _err(ErrorCode.BAD_ARGS, "starts_count 必须是 1~20 的整数", t0)
            if type(difficulty) is not int or not (0 <= difficulty <= 18):
                return _err(ErrorCode.BAD_ARGS, "difficulty 必须是 0~18 的整数", t0)
            params: dict[str, Any] = {
                "theme": resolved_theme,
                "mode": sub_mode,
                "starts_count": starts_count,
                "investment_enabled": bool(investment_enabled),
                "stop_when_investment_full": bool(stop_when_investment_full),
                "squad": str(squad or "指挥分队").strip() or "指挥分队",
                "roles": str(roles or "取长补短").strip() or "取长补短",
                "core_char": str(core_char or "").strip(),
            }
            if resolved_theme != "Phantom":
                params["difficulty"] = difficulty
            toml = _task_toml("Roguelike", params)
            meta: dict[str, Any] = {"mode": norm_mode, "params": params}
        elif norm_mode == "stronghold":
            params = {"enable": True}
            toml = _task_toml("StrongholdProtocol", params)
            meta = {"mode": norm_mode, "params": params}
        else:
            resolved_theme = (theme or "").strip() or "Tales"
            if resolved_theme != "Tales":
                return _err(ErrorCode.BAD_ARGS, f"生息演算仅支持 theme='Tales'，收到：{resolved_theme!r}", t0)
            if type(sub_mode) is not int or sub_mode not in (0, 1):
                return _err(ErrorCode.BAD_ARGS, "生息演算 sub_mode 仅支持 0 或 1", t0)
            if type(increment_mode) is not int or increment_mode not in (0, 1):
                return _err(ErrorCode.BAD_ARGS, "increment_mode 仅支持 0 或 1", t0)
            if type(num_craft_batches) is not int or not (1 <= num_craft_batches <= 99):
                return _err(ErrorCode.BAD_ARGS, "num_craft_batches 必须是 1~99 的整数", t0)
            params = {
                "theme": resolved_theme,
                "mode": sub_mode,
                "tool_to_craft": str(tool_to_craft or "荧光棒").strip() or "荧光棒",
                "increment_mode": increment_mode,
                "num_craft_batches": num_craft_batches,
            }
            toml = _task_toml("Reclamation", params)
            meta = {"mode": norm_mode, "params": params}

        def _op() -> ToolResult:
            _, err = self._run_task_toml(toml, timeout_s=2700, t0=t0)
            if err is not None:
                return err
            return ToolResult(ok=True, code=ErrorCode.OK, data=meta, latency_ms=_elapsed_ms(t0))

        return self._device_operation("maa_endgame", t0, _op)

    def maa_activity(self) -> ToolResult:
        """Read MAA StageActivityV2 cache for currently active CN SideStory, resource & minigame events."""
        t0 = time.perf_counter()
        candidates = [
            self.maa_config_dir.parent / "cache" / "StageActivityV2.json",
            self._maa_resource_dir.parent / "cache" / "StageActivityV2.json",
            Path("/maa_state/cache/StageActivityV2.json"),
        ]
        raw: Any = None
        source_path = ""
        for cand in candidates:
            if cand.is_file():
                raw = read_json_safe(cand, default=None)
                if isinstance(raw, dict):
                    source_path = str(cand)
                    break

        event_stage_map = self._get_event_stage_tasks()
        if not isinstance(raw, dict):
            return ToolResult(
                ok=True,
                code=ErrorCode.OK,
                data={
                    "active_side_stories": [],
                    "active_minigames": [],
                    "active_resources": [],
                    "all_resources_open": False,
                    "navigable_event_stage_count": len(event_stage_map),
                },
                hint="暂未找到 StageActivityV2.json 活动缓存，仅返回本地可导航活动关数量。",
                latency_ms=_elapsed_ms(t0),
            )

        parsed = parse_stage_activity_v2(raw)
        return ToolResult(
            ok=True,
            code=ErrorCode.OK,
            data={
                "source": source_path,
                **parsed,
                "navigable_event_stage_count": len(event_stage_map),
            },
            latency_ms=_elapsed_ms(t0),
        )

    def maa_run_plan(
        self,
        stage_code: str,
        actions: list[dict[str, Any]],
        opers: list[dict[str, Any]] | None = None,
        formation: bool | None = None,
        auto_skill_daemon: bool = True,
        auto_navigate: bool = True,
        force_replay: bool = False,
        name: str = "llm_plan",
    ) -> ToolResult:
        """Compile an LLM tactical plan into valid MAA Copilot JSON and delegate full execution to MAA."""
        t0 = time.perf_counter()
        clean_stage = str(stage_code or "").strip()
        if not clean_stage:
            return _err(ErrorCode.BAD_ARGS, "请提供关卡代号 stage_code", t0)
        row = self.gamedata.lookup_stage(clean_stage)
        if row is None or row.get("is_story_only"):
            return _err(ErrorCode.BAD_ARGS, f"未知或不可作战的关卡：{clean_stage}", t0)
        code = str(row["code"])
        stage_id = str(row["stage_id"])

        if not force_replay and self.memory.is_stage_3star_cleared(code):
            return _err(
                ErrorCode.STAGE_ALREADY_CLEARED,
                f"关卡 {code} 已三星通关",
                t0,
                data={"stage_code": code},
                hint=_REPLAY_HINT,
            )

        if not isinstance(actions, list) or not actions:
            return _err(ErrorCode.BAD_ARGS, "actions 必须是非空动作字典列表", t0)

        geom = None
        geom_fn = getattr(self.gamedata, "get_stage_geometry", None)
        if callable(geom_fn):
            try:
                geom = geom_fn(code)
            except Exception:
                geom = None

        norm_actions: list[dict[str, Any]] = []
        deploy_names: list[str] = []
        has_skill_daemon = False
        timing_keys = ("costs", "cost_changes", "kills", "cooling", "pre_delay", "rear_delay", "skip_if_not_ready", "skill_times", "doc")

        for idx, raw_act in enumerate(actions):
            if not isinstance(raw_act, dict):
                return _err(ErrorCode.BAD_ARGS, f"actions[{idx}] 必须是字典", t0)
            raw_type = str(raw_act.get("type") or "").strip().lower()
            canon_type = _PLAN_ACTION_MAP.get(raw_type, "")
            if not canon_type:
                return _err(ErrorCode.BAD_ARGS, f"actions[{idx}] 含不支持的动作类型：{raw_act.get('type')!r}", t0)
            act_out: dict[str, Any] = {"type": canon_type}
            if canon_type == "SkillDaemon":
                has_skill_daemon = True
            elif canon_type == "Deploy":
                op_name = str(raw_act.get("name") or "").strip()
                if not op_name:
                    return _err(ErrorCode.BAD_ARGS, f"actions[{idx}] Deploy 必须指定干员名称 name", t0)
                loc = raw_act.get("location")
                if (
                    not isinstance(loc, (list, tuple))
                    or len(loc) != 2
                    or any(isinstance(v, bool) or not isinstance(v, int) for v in loc)
                ):
                    return _err(ErrorCode.BAD_ARGS, f"actions[{idx}] Deploy 的 location 必须是 [col, row] 整数对", t0)
                col, row_idx = int(loc[0]), int(loc[1])
                raw_dir = str(raw_act.get("direction") or "right").strip().lower()
                canon_dir = _PLAN_DIR_MAP.get(raw_dir)
                if not canon_dir:
                    return _err(ErrorCode.BAD_ARGS, f"actions[{idx}] Deploy 朝向无效：{raw_act.get('direction')!r}", t0)
                if geom is not None:
                    tile_proj = geom.tiles.get(f"{col},{row_idx}")
                    if tile_proj is None:
                        return _err(ErrorCode.BAD_ARGS, f"格位 [{col},{row_idx}] 不在关卡 {code} 地图内", t0)
                    if tile_proj.buildable_type == 0:
                        return _err(
                            ErrorCode.BAD_ARGS,
                            f"格位 [{col},{row_idx}] 为不可部署地形（role={tile_proj.role}），无法部署 {op_name}",
                            t0,
                        )
                    op_info = self.gamedata.lookup_operator(op_name)
                    if isinstance(op_info, dict):
                        op_pos = str(op_info.get("position") or "").strip()
                        if op_pos == "地面" and tile_proj.buildable_type == 2:
                            return _err(
                                ErrorCode.BAD_ARGS,
                                f"部署地形不匹配：{op_name} 为地面干员，不能部署在高台(ranged)格 [{col},{row_idx}]",
                                t0,
                            )
                        if op_pos == "高台" and tile_proj.buildable_type == 1:
                            return _err(
                                ErrorCode.BAD_ARGS,
                                f"部署地形不匹配：{op_name} 为高台干员，不能部署在地面(melee)格 [{col},{row_idx}]",
                                t0,
                            )
                act_out.update({"name": op_name, "location": [col, row_idx], "direction": canon_dir})
                if op_name not in deploy_names and op_name not in ("障碍物", "道路障碍物"):
                    deploy_names.append(op_name)
            elif canon_type in ("Skill", "Retreat"):
                op_name = str(raw_act.get("name") or "").strip()
                if op_name:
                    act_out["name"] = op_name
                loc = raw_act.get("location")
                if loc is not None:
                    if (
                        not isinstance(loc, (list, tuple))
                        or len(loc) != 2
                        or any(isinstance(v, bool) or not isinstance(v, int) for v in loc)
                    ):
                        return _err(ErrorCode.BAD_ARGS, f"actions[{idx}] {canon_type} location 必须是 [col, row]", t0)
                    act_out["location"] = [int(loc[0]), int(loc[1])]
                if not op_name and "location" not in act_out:
                    return _err(ErrorCode.BAD_ARGS, f"actions[{idx}] {canon_type} 需要提供 name 或 location", t0)
            elif canon_type == "SkillUsage":
                op_name = str(raw_act.get("name") or "").strip()
                usage = raw_act.get("skill_usage")
                if not op_name or type(usage) is not int or usage not in range(4):
                    return _err(ErrorCode.BAD_ARGS, f"actions[{idx}] SkillUsage 需要 name 与 0~3 的 skill_usage", t0)
                act_out.update({"name": op_name, "skill_usage": usage})
            for tkey in timing_keys:
                if tkey in raw_act and raw_act[tkey] is not None:
                    act_out[tkey] = raw_act[tkey]
            norm_actions.append(act_out)

        if auto_skill_daemon and not has_skill_daemon:
            norm_actions.append({"type": "SkillDaemon"})

        norm_opers: list[dict[str, Any]] = []
        if opers is not None:
            if not isinstance(opers, list):
                return _err(ErrorCode.BAD_ARGS, "opers 必须是干员配置列表", t0)
            for op in opers:
                if not isinstance(op, dict) or not str(op.get("name") or "").strip():
                    continue
                norm_opers.append({
                    "name": str(op["name"]).strip(),
                    "skill": int(op.get("skill", 1) or 1),
                    "skill_usage": int(op.get("skill_usage", 1) if op.get("skill_usage") is not None else 1),
                })
        else:
            norm_opers = [{"name": n, "skill": 1, "skill_usage": 1} for n in deploy_names]

        resolved_formation = (
            bool(formation)
            if formation is not None
            else (not bool(row.get("is_predefined") or row.get("is_tutorial")))
        )
        title = str(name or "").strip() or f"{code}_maa_plan"
        payload: dict[str, Any] = {
            "stage_name": stage_id,
            "opers": norm_opers,
            "groups": [],
            "actions": norm_actions,
            "doc": {"title": title, "details": "Dafeiyu LLM tactical plan executed by MAA"},
            "minimum_required": "v4.0.0",
        }

        plans_dir = self.maa_config_dir.parent / "cache" / "plans"
        plans_dir.mkdir(parents=True, exist_ok=True)
        plan_path = (plans_dir / f"{code}_{uuid.uuid4().hex[:8]}.json").resolve()
        atomic_write_json(plan_path, payload)

        if auto_navigate:
            need_nav = True
            self._ensure_exited_battle_for_plan()
            if self._perception is not None:
                cur_frame = self._screencap_fresh(allow_stale=False)
                if cur_frame is not None:
                    cur_detail = self._inspect_stage_detail(cur_frame, code)
                    if resolved_formation:
                        cur_frame, cur_detail = self._ensure_not_on_squad_prep_locked(
                            cur_frame, code, cur_detail, locked=False
                        )
                    if cur_detail is not None and cur_detail.get("matches_expected"):
                        need_nav = False
            if need_nav:
                nav_res = self.maa_navigate("stage", stage=code)
                if not nav_res.ok:
                    return nav_res

        res = self.maa_copilot(
            str(plan_path),
            formation=resolved_formation,
            force_replay=force_replay,
            auto_navigate=False,
            _require_stage_detail=bool(auto_navigate),
        )
        res.data["plan_path"] = str(plan_path)
        res.data["formation"] = resolved_formation
        if res.ok:
            try:
                saved = self.memory.save_copilot(code, title, payload)
                res.data["saved_copilot"] = saved
            except Exception:
                pass
        return res

    @staticmethod
    def _choose_next_auto_variant(
        tried: set[str],
        kill_ratio: float | None,
        available: list[str],
    ) -> tuple[str | None, str]:
        """Select the next untried planner variant using kill-ratio defeat attribution."""
        if kill_ratio is not None and kill_ratio < 0.25:
            attribution = "early_leak"
            priority = ["variant_b_early_rush", "variant_c_heavy_defense", "variant_a_pocket"]
        elif kill_ratio is not None and kill_ratio <= 0.85:
            attribution = "mid_collapse"
            priority = ["variant_c_heavy_defense", "variant_b_early_rush", "variant_a_pocket"]
        else:
            attribution = "late_pressure_or_unknown"
            priority = ["variant_c_heavy_defense", "variant_b_early_rush", "variant_a_pocket"]

        avail_set = set(available)
        for vid in priority:
            if vid in avail_set and vid not in tried:
                return vid, attribution
        for vid in available:
            if vid not in tried:
                return vid, attribution
        return None, attribution

    def maa_auto_battle(
        self,
        stage_code: str,
        max_attempts: int = 2,
        preferred_variant: str = "",
        auto_navigate: bool = True,
        force_replay: bool = False,
        extra_operators: Sequence[str] | None = None,
    ) -> ToolResult:
        """Locally auto-plan up to 3 stage-driven tactical variants (<5ms) and execute via MAA."""
        t0 = time.perf_counter()
        clean_stage = str(stage_code or "").strip()
        if not clean_stage:
            return _err(ErrorCode.BAD_ARGS, "请提供关卡代号 stage_code", t0)
        row = self.gamedata.lookup_stage(clean_stage)
        if row is None or row.get("is_story_only"):
            return _err(ErrorCode.BAD_ARGS, f"未知或不可作战的关卡：{clean_stage}", t0)
        code = str(row["code"])

        if not force_replay and self.memory.is_stage_3star_cleared(code):
            return _err(
                ErrorCode.STAGE_ALREADY_CLEARED,
                f"关卡 {code} 已三星通关",
                t0,
                data={"stage_code": code},
                hint=_REPLAY_HINT,
            )

        attempts_budget = max(1, min(3, int(max_attempts)))
        planner = TacticalAutoPlanner(self.gamedata)
        try:
            raw_variants = planner.generate_variants(
                code,
                self.memory.get_box(),
                extra_operators=extra_operators,
            )
        except Exception as exc:
            return _err(
                ErrorCode.BAD_ARGS,
                f"关卡 {code} 本地自动排阵失败：{exc}",
                t0,
                data={"stage_code": code},
            )

        # Deduplicate identical plans (e.g. TR-* predefined stages)
        by_id: dict[str, Any] = {}
        seen_sigs: set[Any] = set()
        available_ids: list[str] = []
        for v in raw_variants:
            device_sigs = tuple(
                (
                    a.get("type"),
                    tuple(a.get("location") or ()),
                    a.get("kills"),
                    a.get("costs"),
                    a.get("pre_delay"),
                )
                for a in (v.copilot_json.get("actions") or [])
                if a.get("type") == "Skill" and not a.get("name")
            )
            sig = (v.formation, tuple((d.name, d.location, d.direction) for d in v.placements), device_sigs)
            if sig in seen_sigs or (not v.placements and not (v.copilot_json.get("actions") or [])):
                continue
            seen_sigs.add(sig)
            by_id[v.variant_id] = v
            available_ids.append(v.variant_id)

        if not available_ids:
            return _err(ErrorCode.BAD_ARGS, f"关卡 {code} 未能生成任何合法可部署阵型", t0, data={"stage_code": code})

        plans_dir = self.maa_config_dir.parent / "cache" / "plans"
        plans_dir.mkdir(parents=True, exist_ok=True)

        plan_paths_by_id: dict[str, Path] = {}
        for vid, vplan in by_id.items():
            canonical = json.dumps(vplan.copilot_json, sort_keys=True, ensure_ascii=False)
            plan_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]
            plan_paths_by_id[vid] = (plans_dir / f"{code}_{vid}_{plan_hash}.json").resolve()

        tried: set[str] = set()
        if not force_replay and not _is_resource_or_farm_stage(code):
            sf_prev = self.get_stage_failure_status(code)
            failed_targets = [str(t) for t in (sf_prev.get("failed_targets") or []) if t]
            if failed_targets:
                for vid in available_ids:
                    det_path = str(plan_paths_by_id[vid])
                    prefix = f"{code}_{vid}_"
                    if any(
                        ft == det_path or Path(ft).name.startswith(prefix)
                        for ft in failed_targets
                    ):
                        tried.add(vid)
                if len(tried) >= len(available_ids):
                    tried.clear()

        pref = str(preferred_variant or "").strip()
        if pref in by_id and pref not in tried:
            cur_vid: str | None = pref
        else:
            default_order = ["variant_a_pocket", "variant_c_heavy_defense", "variant_b_early_rush", *available_ids]
            cur_vid = next((vid for vid in default_order if vid in by_id and vid not in tried), None)
            if cur_vid is None:
                cur_vid = pref if pref in by_id else available_ids[0]

        attempts_log: list[dict[str, Any]] = []
        last_plan = by_id[cur_vid]
        last_res: ToolResult | None = None
        best_sub3_result: ToolResult | None = None
        last_attribution = ""
        formation_retries = 0
        sub3_retries = 0

        for idx in range(1, attempts_budget + 1):
            if cur_vid is None or cur_vid not in by_id:
                break
            tried.add(cur_vid)
            plan = by_id[cur_vid]
            last_plan = plan

            plan_path = plan_paths_by_id[cur_vid]
            atomic_write_json(plan_path, plan.copilot_json)

            use_copilot_auto_nav = bool(auto_navigate)
            if auto_navigate:
                if idx == 1:
                    self._ensure_exited_battle_for_plan()
                else:
                    # Fully dismiss defeat settlement banner before starting the next variant.
                    dismissed = self._dismiss_settlement_for_retry()
                    if self._hud_parser is not None and not dismissed:
                        return _err(
                            ErrorCode.MODAL_OBSTRUCTED,
                            f"{code} 结算画面未稳定退出，已暂停换阵重试",
                            t0,
                            data={"stage_code": code, "battle_outcome": "settlement_stuck", "attempts": attempts_log},
                        )
                # TR-* / LS-1..4 / CE-1..4 etc. aren't directly indexed by MAA StageNavigationTask; navigate explicitly.
                if not self.gamedata.is_maa_nav_supported(code) or bool(_LOWER_SUPPLY_STAGE_RE.fullmatch(code)):
                    need_nav = True
                    if self._perception is not None:
                        cur_frame = self._screencap_fresh(allow_stale=False)
                        if cur_frame is not None and self._frame_has_start_action(cur_frame, code):
                            need_nav = False
                    if need_nav:
                        nav_res = self.maa_navigate("stage", stage=code)
                        if not nav_res.ok:
                            return nav_res
                    use_copilot_auto_nav = False

            res = self.maa_copilot(
                str(plan_path),
                formation=plan.formation,
                force_replay=force_replay,
                auto_navigate=use_copilot_auto_nav,
            )
            formation_retried = False
            if (
                not res.ok
                and res.code == ErrorCode.MAA_FAILED
                and "BattleFormationTask" in str(res.error or "")
                and formation_retries < 1
            ):
                formation_retries += 1
                formation_retried = True
                logger.warning(
                    "BattleFormationTask transient failure on %s (%s); stepping back and retrying once",
                    code,
                    plan.variant_id,
                )
                try:
                    self.ctrl.tap(82, 37)
                except Exception:
                    pass
                self._sleep(0.9)
                self._ensure_not_on_squad_prep_locked(
                    self._screencap_fresh(allow_stale=False),
                    code,
                    None,
                    locked=False,
                )
                res = self.maa_copilot(
                    str(plan_path),
                    formation=plan.formation,
                    force_replay=force_replay,
                    auto_navigate=use_copilot_auto_nav,
                )
            last_res = res
            progress = res.data.get("battle_progress") if isinstance(res.data, dict) else None
            outcome = str((res.data or {}).get("battle_outcome") or "")
            attempts_log.append({
                "attempt": idx,
                "variant_id": plan.variant_id,
                "variant_label": plan.variant_label,
                "solve_ms": plan.solve_ms,
                "ok": res.ok,
                "code": str(res.code),
                "battle_outcome": outcome,
                "battle_progress": progress,
                "formation_retried": formation_retried,
                "error": res.error,
                "plan_path": str(plan_path),
            })

            if res.ok:
                res_dict = res.data if isinstance(res.data, dict) else {}
                if "stars" in res_dict:
                    raw_stars = res_dict.get("stars")
                    cleared_stars: int | None = (
                        int(raw_stars) if isinstance(raw_stars, int) and not isinstance(raw_stars, bool) else None
                    )
                else:
                    cleared_stars = 3
                untried_ids = [vid for vid in available_ids if vid not in tried]
                if cleared_stars is not None and cleared_stars < 3 and sub3_retries < 1 and idx < attempts_budget and untried_ids:
                    sub3_retries += 1
                    best_sub3_result = ToolResult(
                        ok=True,
                        code=ErrorCode.OK,
                        data={
                            **res_dict,
                            "stage_code": code,
                            "winning_variant": plan.variant_id,
                            "winning_variant_label": plan.variant_label,
                            "formation": plan.formation,
                            "solve_ms": plan.solve_ms,
                            "attempts": list(attempts_log),
                            "saved_copilot": False,
                            "stars": cleared_stars,
                            "plan_ascii": render_ascii_plan(plan),
                        },
                        latency_ms=_elapsed_ms(t0),
                        image_b64=res.image_b64,
                    )
                    cur_vid = "variant_c_heavy_defense" if "variant_c_heavy_defense" in untried_ids else untried_ids[0]
                    continue

                saved = False
                title = f"{code}_{plan.variant_id}_auto"
                if cleared_stars is not None and cleared_stars >= 3:
                    try:
                        saved = self.memory.save_copilot(code, title, plan.copilot_json)
                    except Exception:
                        pass
                return ToolResult(
                    ok=True,
                    code=ErrorCode.OK,
                    data={
                        **res_dict,
                        "stage_code": code,
                        "winning_variant": plan.variant_id,
                        "winning_variant_label": plan.variant_label,
                        "formation": plan.formation,
                        "solve_ms": plan.solve_ms,
                        "attempts": attempts_log,
                        "saved_copilot": saved,
                        "stars": cleared_stars,
                        "plan_ascii": render_ascii_plan(plan),
                    },
                    latency_ms=_elapsed_ms(t0),
                    image_b64=res.image_b64,
                )

            if res.code in (ErrorCode.GUARD_HALTED, ErrorCode.SAFETY_BLOCKED) or outcome != "defeat":
                err_hint = (
                    "MAA 编队阶段发生瞬时界面识别异常（不代表干员不在 Box，严禁降级到编队页用裸坐标盲点开始行动或干员卡片！）。请先确认退回关卡详情页后直接重试 maa_auto_battle；仅在确实缺失干员时再回干员页重扫 Box。"
                    if "BattleFormationTask" in str(res.error or "")
                    else res.hint
                )
                return ToolResult(
                    ok=False,
                    code=res.code,
                    data={
                        **(res.data or {}),
                        "stage_code": code,
                        "attempts": attempts_log,
                        "last_plan_ascii": render_ascii_plan(plan),
                    },
                    error=res.error,
                    hint=err_hint,
                    latency_ms=_elapsed_ms(t0),
                    image_b64=res.image_b64,
                )

            kill_ratio = progress.get("kill_ratio") if isinstance(progress, dict) else None
            cur_vid, last_attribution = self._choose_next_auto_variant(tried, kill_ratio, available_ids)
            if cur_vid is None:
                break

        if best_sub3_result is not None:
            return best_sub3_result

        last_data = dict((last_res.data if last_res is not None else {}) or {})
        last_breaker = bool(last_data.get("stage_breaker_tripped"))
        return _err(
            ErrorCode.VERIFICATION_FAILED,
            f"本地自动排阵尝试 {len(attempts_log)} 套变体均未通过 {code}",
            t0,
            data={
                "stage_code": code,
                "attempts": attempts_log,
                "attribution": last_attribution,
                "suggest_leveling": True,
                "stage_breaker_tripped": last_breaker,
                "last_plan_ascii": render_ascii_plan(last_plan),
            },
            hint=_LEVELING_BREAKER_HINT,
            image_b64=last_res.image_b64 if last_res is not None else None,
        )

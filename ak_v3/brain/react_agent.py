"""Generalist multimodal ReAct Brain for Dafeiyu Arknights v3.

Features:
- Single-model execution (`opencode-go/deepseek-v4.1-flash`); escalates stalls ONLY
  via `deep_think=True` (`reasoning_effort="high"`) + self-reflection nudge.
- Rolling multimodal visual window (retains only the last 2 screenshots).
- Cross-tool loop detector using `signature_similarity >= 0.82`.
- Immediate auth/login pause (`AutonomyPhase.PAUSED_LOGIN` + `PAUSED_LOGIN|<reason>`),
  SafetyGuard halt check, and interruptible `stop_event` check on every step.
"""

from __future__ import annotations

from base64 import b64decode
from binascii import Error as Base64Error
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import inspect
import json
import re
import threading
import time
from typing import Any, Literal
import uuid

from pydantic import BaseModel

from ak_v3.contracts import (
    AutonomyPhase,
    ErrorCode,
    MemoryStoreProtocol,
    PageSignature,
    RuntimeEvent,
    SafetyGuardProtocol,
    ToolResult,
)
from ak_v3.timeutil import now_iso
from ak_v3.guard import SafetyGuard
from ak_v3.perception.engine import signature_similarity

from .context_manager import ContextManager, filter_meaningful_diary, select_relevant_lessons
from .llm_client import redact_credentials
from .strategist import ArknightsStrategist
from .tools import ToolRegistry

_SIMILARITY_STALL_THRESHOLD = 0.82
_STALL_STEPS_FOR_DEEP_THINK = 3
_MAX_TOOL_RESULT_CHARS = 3600
_NORMAL_MAX_TOKENS = 4096
_DEEP_THINK_MAX_TOKENS = 6144
_MAX_CONSECUTIVE_NON_TOOL_NUDGES = 3

_MUTATING_TOOL_NAMES = frozenset(
    {
        "ui_act",
        "battle_deploy",
        "battle_skill",
        "battle_retreat",
        "maa_daily",
        "maa_copilot",
        "maa_run_plan",
        "maa_auto_battle",
        "maa_navigate",
        "maa_train_operator",
        "maa_utility",
        "maa_special_copilot",
        "maa_endgame",
        "fast_squad_fill",
        "fast_levelup_operator",
        "collect_rewards",
        "farm_stage",
        "push_stage",
        "raise_operator",
        "gacha",
        "sync_state",
    }
)

_RESCUE_SAFE_SCENES = frozenset({"HOME", "TERMINAL_MAIN", "STAGE_MAP", "STAGE_DETAIL"})
_HOME_OCR_MARKERS = ("干员", "编队", "基建", "采购中心", "任务")
_VICTORY_RESULT_SCENES = frozenset({"BATTLE_RESULT", "VICTORY_3STAR", "VICTORY_SUB3"})
_VICTORY_OCR_MARKERS = ("行动结束", "行动完成", "作战成功", "MISSION ACCOMPLISHED")
_DEFEAT_OCR_MARKERS = ("行动失败", "任务失败", "作战失败", "演习失败", "理智返还", "DEFEAT")
_STAGE_CODE_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9\-])(?:PR-[A-D]-[12]|TR-(?:S-)?\d{1,2}|(?:LS|CE|AP|CA|SK|OF)-\d{1,2}|(?:JT|EX|MO|R|M|H|S)\d{1,2}-\d{1,2}|\d{1,2}-\d{1,2})(?![A-Za-z0-9\-])",
    re.IGNORECASE,
)
_RESCUE_TUTORIAL_CUE_RE = re.compile(r"TR-(?:S-)?\d{1,2}|教学|演习|教程|预设编队", re.IGNORECASE)
_START_ACTION_TEXT_RE = re.compile(r"开始行动|作战开始")
_START_ACTION_CLS = frozenset({"btn_start_action", "btn_start_battle", "btn_battle_start"})


def _extract_rescue_victory_info(
    data: Any,
    gamedata: Any | None = None,
    fallback_stage: str = "",
) -> tuple[bool, str, int | None]:
    """Detect whether UI/battle data depicts a victory settlement (never defeat) and resolve stage + verified stars."""
    if not isinstance(data, dict):
        return False, "", None
    sub_state = str(data.get("sub_state") or "").strip().lower()
    battle_outcome = str(data.get("battle_outcome") or "").strip().lower()
    if sub_state == "defeat" or battle_outcome == "defeat":
        return False, "", None
    scene = str(data.get("scene") or "").strip()
    if scene == "DEFEAT_REFUND":
        return False, "", None

    ocr_lines = [str(line or "").strip() for line in (data.get("ocr_lines") or []) if str(line or "").strip()]
    ocr_blob = " ".join(ocr_lines)
    if any(tok in ocr_blob for tok in _DEFEAT_OCR_MARKERS):
        return False, "", None

    is_victory = (
        scene in _VICTORY_RESULT_SCENES
        or sub_state == "victory"
        or battle_outcome == "victory"
        or any(tok in ocr_blob for tok in _VICTORY_OCR_MARKERS)
    )
    if not is_victory:
        return False, "", None

    resolved_stage = ""
    lookup_fn = getattr(gamedata, "lookup_stage", None)
    # Anti-fabrication guard: require direct on-screen OCR or explicit battle stage_code evidence;
    # NEVER credit a speculative frontier fallback_stage when the settlement frame lacks a stage code!
    for source_text in [*ocr_lines, str(data.get("stage_code") or "")]:
        if not source_text:
            continue
        for match in _STAGE_CODE_CANDIDATE_RE.finditer(source_text):
            tok = match.group(0).upper()
            if callable(lookup_fn):
                row = lookup_fn(tok)
                if isinstance(row, dict) and row.get("code") and not row.get("is_story_only"):
                    resolved_stage = str(row["code"])
                    break
            elif not resolved_stage:
                resolved_stage = tok
        if resolved_stage:
            break

    stars: int | None = None
    explicit_stars = data.get("stars")
    if isinstance(explicit_stars, int) and not isinstance(explicit_stars, bool) and 1 <= explicit_stars <= 3:
        stars = explicit_stars
    elif scene == "VICTORY_3STAR":
        stars = 3
    elif scene == "VICTORY_SUB3":
        stars = 2
    if resolved_stage and hasattr(gamedata, "lookup_stage_routes"):
        try:
            rdoc = gamedata.lookup_stage_routes(resolved_stage)
            if isinstance(rdoc, dict) and int(rdoc.get("max_life") or 0) == 1:
                stars = 3
        except Exception:
            pass
    return True, resolved_stage, stars


def _is_rescue_safe_data(data: Any) -> str:
    """Return safe scene label if UI data confirms Rescue Mode can hand back."""
    if not isinstance(data, dict):
        return ""
    if data.get("is_dark_modal") or data.get("has_spotlight"):
        return ""
    r_scene = str(data.get("scene") or "").strip()
    r_conf = float(data.get("scene_confidence") or 0.0)
    if r_scene in _RESCUE_SAFE_SCENES and r_conf >= 0.62:
        return r_scene
    ocr_blob = " ".join(str(line or "") for line in (data.get("ocr_lines") or []))
    if "终端" in ocr_blob and any(tok in ocr_blob for tok in _HOME_OCR_MARKERS):
        return "HOME"
    return ""

_REFLECTION_NUDGE = (
    "【自省提示】连续无进展，请跳出当前路径：改用直接坐标/拖拽/返回，"
    "或先检查弹窗/聚光灯/剧情对话框，或先升级干员练度再尝试。"
)
_STRATEGIC_REFLECTION_NUDGE = (
    "【自省提示】连续无进展，请跳出当前重试路径：改查 query_knowledge / sync_state 核对情报与家底，"
    "或切换至 farm_stage / raise_operator / collect_rewards / visual_rescue，或调用 sleep_until_next 收尾休眠。"
)
_OBSERVE_SPAM_NUDGE = (
    "【防空转提示】你已连续多次只截屏观察而未执行动作！battle_observe 已含完整网格与手牌，"
    "禁止在战斗中再调 ui_observe；请立刻 battle_deploy 下干员、battle_skill 开技能，"
    "或点击右上角「跳过」按钮清理教学对话！"
)


class CycleResult(BaseModel):
    """Structured result of one DafeiyuReActAgent.run_cycle execution."""

    phase: AutonomyPhase = AutonomyPhase.IDLE
    outcome: str = "progress"
    summary: str = ""
    sleep_minutes: int = 0
    steps: int = 0
    event_id: str = ""
    needs_user: bool = False
    auth_required: bool = False
    deep_think_used: bool = False
    error: str = ""
    rescue_reason: str = ""


@dataclass(frozen=True)
class _StepTrace:
    tool_name: str
    args_digest: str
    signature: PageSignature | None
    ok: bool
    changed: bool | None


def _utc_now_iso() -> str:
    return now_iso(timespec="milliseconds")


def _new_event_id(prefix: str = "ev") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _args_digest(arguments: dict[str, Any] | str) -> str:
    if isinstance(arguments, str):
        canonical = arguments.strip()
    else:
        canonical = json.dumps(arguments, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(canonical.encode("utf-8", errors="replace")).hexdigest()[:12]


def _extract_signature(data: dict[str, Any]) -> PageSignature | None:
    candidates: list[Any] = [data.get("signature")]
    for nested_key in ("after", "observation", "after_observation", "before"):
        nested = data.get(nested_key)
        if isinstance(nested, dict):
            candidates.append(nested.get("signature"))
    for raw in candidates:
        if isinstance(raw, PageSignature):
            return raw
        if isinstance(raw, dict) and "dhash" in raw:
            try:
                return PageSignature.model_validate(raw)
            except Exception:
                continue
    return None


def _extract_texts_for_auth(result: ToolResult) -> list[str]:
    texts: list[str] = []
    if result.error:
        texts.append(result.error)
    data = result.data if isinstance(result.data, dict) else {}

    def _collect_from_mapping(mapping: dict[str, Any]) -> None:
        for key in ("ocr_lines", "texts"):
            vals = mapping.get(key)
            if isinstance(vals, list):
                for item in vals:
                    if isinstance(item, str) and item.strip():
                        texts.append(item)
        for mark_key in ("marks", "overlay_marks"):
            marks = mapping.get(mark_key)
            if isinstance(marks, list):
                for mark in marks:
                    if isinstance(mark, dict):
                        txt = mark.get("text")
                        if isinstance(txt, str) and txt.strip():
                            texts.append(txt)
        for text_key in ("auth_reason", "modal_reason", "message", "text"):
            val = mapping.get(text_key)
            if isinstance(val, str) and val.strip():
                texts.append(val)

    _collect_from_mapping(data)
    for nested_key in ("after", "observation", "hud"):
        nested = data.get(nested_key)
        if isinstance(nested, dict):
            _collect_from_mapping(nested)
    return texts


def _detect_auth_screen(result: ToolResult, *, guard_enabled: bool = False) -> tuple[bool, str]:
    data = result.data if isinstance(result.data, dict) else {}
    if data.get("auth_required") is True:
        reason = str(data.get("auth_reason") or result.error or "检测到需要人工登录或安全验证").strip()
        return True, reason

    if result.code == ErrorCode.SAFETY_BLOCKED and str(data.get("category") or "").lower() == "auth":
        reason = str(result.error or data.get("reason") or "检测到登录或验证界面").strip()
        return True, reason

    texts = _extract_texts_for_auth(result)
    if texts:
        checker = SafetyGuard.is_login_or_auth_screen if guard_enabled else SafetyGuard.is_captcha_screen
        is_auth, reason = checker(texts)
        if is_auth:
            return True, reason
    return False, ""


def _parse_llm_response(response: Any) -> tuple[str, list[dict[str, Any]], str]:
    choices = _field(response, "choices") or []
    if not choices:
        return "", [], ""
    finish_reason = str(_field(choices[0], "finish_reason") or "").strip().lower()
    message = _field(choices[0], "message")
    if message is None:
        return "", [], finish_reason

    raw_content = _field(message, "content") or ""
    if isinstance(raw_content, list):
        parts = [
            str(_field(item, "text", ""))
            for item in raw_content
            if _field(item, "type") == "text"
        ]
        content = "\n".join(p for p in parts if p).strip()
    else:
        content = str(raw_content).strip()

    raw_calls = _field(message, "tool_calls") or []
    parsed_calls: list[dict[str, Any]] = []
    for idx, call in enumerate(raw_calls):
        fn = _field(call, "function") or {}
        name = str(_field(fn, "name") or "").strip()
        raw_args = _field(fn, "arguments")
        if isinstance(raw_args, dict):
            args_str = json.dumps(raw_args, ensure_ascii=False)
        else:
            args_str = str(raw_args or "{}")
        call_id = str(_field(call, "id") or f"call_{idx}_{uuid.uuid4().hex[:8]}")
        if name:
            parsed_calls.append({"id": call_id, "name": name, "arguments": args_str})

    return content, parsed_calls, finish_reason


def _serialize_tool_result(result: ToolResult) -> str:
    payload = result.model_dump(mode="json", exclude={"image_b64"})
    text = json.dumps(payload, ensure_ascii=False, default=str)
    if len(text) <= _MAX_TOOL_RESULT_CHARS:
        return text
    raw_data = result.data if isinstance(result.data, dict) else {}
    preserved: dict[str, Any] = {}
    for key in (
        "live_ledger",
        "mission_status",
        "failure_category",
        "stage",
        "operator",
        "summary",
        "depot_summary",
        "safe_3star_farm_stages",
        "precheck_shortage",
        "consecutive_failure_limit",
    ):
        if key in raw_data and raw_data[key] not in (None, ""):
            preserved[key] = raw_data[key]
    compact: dict[str, Any] = {
        "ok": result.ok,
        "code": result.code.value,
        "error": result.error[:300],
        "hint": result.hint[:300],
        "latency_ms": result.latency_ms,
    }
    if preserved:
        compact["data"] = preserved
    base_len = len(json.dumps(compact, ensure_ascii=False, default=str))
    rem = max(200, _MAX_TOOL_RESULT_CHARS - base_len - 40)
    compact["data_truncated"] = text[:rem] + "…"
    return json.dumps(compact, ensure_ascii=False, default=str)


def _is_rescue_manual_start_blocked(
    raw_args: str,
    last_ui_data: dict[str, Any] | None,
    *,
    rescue_reason: str,
    objective: str,
) -> bool:
    """Return True if Rescue Mode tries to click「开始行动」on a normal STAGE_DETAIL / SQUAD_PREP."""
    if not isinstance(last_ui_data, dict):
        return False
    scene = str(last_ui_data.get("scene") or "").strip()
    if scene not in ("STAGE_DETAIL", "SQUAD_PREP"):
        return False
    if _RESCUE_TUTORIAL_CUE_RE.search(f"{rescue_reason} {objective}"):
        return False
    ocr_blob = " ".join(str(line or "") for line in (last_ui_data.get("ocr_lines") or []))
    if re.search(r"(?<![A-Za-z0-9\-])TR-(?:S-)?\d{1,2}(?![A-Za-z0-9\-])", ocr_blob, re.IGNORECASE):
        return False
    try:
        parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except (json.JSONDecodeError, TypeError):
        return False
    if not isinstance(parsed, dict):
        return False
    actions = parsed.get("actions")
    if not isinstance(actions, list) or not actions:
        return False
    marks_by_id: dict[int, dict[str, Any]] = {}
    start_marks: list[dict[str, Any]] = []
    for mk in last_ui_data.get("marks") or []:
        if not isinstance(mk, dict):
            continue
        try:
            mid = int(mk.get("id"))
        except (TypeError, ValueError):
            mid = -1
        if mid >= 0:
            marks_by_id[mid] = mk
        mk_text = str(mk.get("text") or "")
        mk_cls = str(mk.get("cls") or "")
        if _START_ACTION_TEXT_RE.search(mk_text) or mk_cls in _START_ACTION_CLS:
            start_marks.append(mk)

    has_start_ocr = bool(_START_ACTION_TEXT_RE.search(ocr_blob))
    for act in actions:
        if not isinstance(act, dict):
            continue
        atype = str(act.get("type") or "").strip().lower()
        if atype == "click_mark":
            try:
                mid = int(act.get("mark_id"))
            except (TypeError, ValueError):
                continue
            mk = marks_by_id.get(mid)
            if mk is not None:
                if _START_ACTION_TEXT_RE.search(str(mk.get("text") or "")) or str(mk.get("cls") or "") in _START_ACTION_CLS:
                    return True
        elif atype == "tap":
            try:
                tx = float(act.get("x"))
                ty = float(act.get("y"))
            except (TypeError, ValueError):
                continue
            for mk in start_marks:
                bbox = mk.get("bbox")
                if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                    x1, y1, x2, y2 = (float(v) for v in bbox)
                    if x1 - 12 <= tx <= x2 + 12 and y1 - 12 <= ty <= y2 + 12:
                        return True
                elif mk.get("cx") is not None and mk.get("cy") is not None:
                    if abs(tx - float(mk["cx"])) <= 90 and abs(ty - float(mk["cy"])) <= 55:
                        return True
            if has_start_ocr and tx >= 960 and ty >= 520:
                return True
    return False


def _is_pure_ui_wait(raw_args: str) -> bool:
    try:
        parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except (json.JSONDecodeError, TypeError):
        return False
    if not isinstance(parsed, dict):
        return False
    actions = parsed.get("actions")
    if not isinstance(actions, list) or not actions:
        return False
    return all(
        isinstance(act, dict)
        and (str(act.get("type") or "").strip().lower() == "wait" or (not act.get("type") and "wait" in act))
        for act in actions
    )


class DafeiyuReActAgent:
    """Multimodal ReAct agent for autonomous Arknights progression & recovery."""

    def __init__(
        self,
        llm_client: Any,
        tools: ToolRegistry,
        memory: MemoryStoreProtocol,
        guard: SafetyGuardProtocol,
        gamedata: Any | None = None,
        *,
        max_visual_turns: int = 2,
        ui_toolkit: Any | None = None,
        system1_reflex: Any | None = None,
        context_manager: ContextManager | None = None,
        strategist: ArknightsStrategist | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.tools = tools
        self.memory = memory
        self.guard = guard
        self.gamedata = gamedata
        self.max_visual_turns = max(1, int(max_visual_turns))
        self.ui_toolkit = ui_toolkit if ui_toolkit is not None else getattr(tools, "ui_toolkit", None)
        self.system1_reflex = system1_reflex
        self.context_manager = context_manager or ContextManager()
        self.strategist = strategist or ArknightsStrategist(gamedata=gamedata, memory=memory, guard=guard)

    def _secrets(self) -> tuple[str, ...]:
        fn = getattr(self.llm_client, "secrets_for_redaction", None)
        if callable(fn):
            try:
                return tuple(fn())
            except Exception:
                return ()
        return ()

    def _pause_if_in_live_combat(self) -> dict[str, Any]:
        default = {"in_battle": False, "was_live": False, "paused": False}
        fn = getattr(self.tools.battle_engine, "ensure_paused_if_in_live_combat", None)
        if not callable(fn):
            return default
        try:
            res = fn()
        except Exception:
            return default
        if isinstance(res, dict) and isinstance(res.get("in_battle"), bool):
            return res
        return default

    def _redact(self, text: str) -> str:
        return redact_credentials(text, secrets=self._secrets())

    def _emit(
        self,
        callback: Callable[[RuntimeEvent], None] | None,
        kind: str,
        summary: str,
        detail: dict[str, Any] | None = None,
    ) -> RuntimeEvent:
        safe_detail: dict[str, Any] = {}
        if detail:
            for key, value in detail.items():
                if key == "image_b64":
                    continue
                if isinstance(value, str):
                    safe_detail[key] = self._redact(value)
                else:
                    safe_detail[key] = value
        event = RuntimeEvent(
            id=_new_event_id(kind),
            timestamp=_utc_now_iso(),
            kind=kind,  # type: ignore[arg-type]
            summary=self._redact(summary)[:500],
            detail=safe_detail,
        )
        if callback is not None:
            try:
                callback(event)
            except Exception:
                pass
        return event

    def _get_3star_stages(self) -> list[str]:
        all_cleared = sorted(self.memory.get_cleared_stages())
        return [stage for stage in all_cleared if self.memory.is_stage_3star_cleared(stage)]

    def _build_system_prompt(self) -> str:
        snap = self.memory.get_snapshot()
        cleared_3star = self._get_3star_stages()
        box = self.memory.get_box()
        raw_lessons = self.memory.get_lessons(limit=16)
        raw_diary = self.memory.get_recent_diary(limit=10)
        skills = self.tools.list_skills()

        frontier_items: list[dict[str, Any]] = []
        frontier_fn = getattr(self.gamedata, "campaign_frontier", None)
        if callable(frontier_fn):
            try:
                frontier_items = list(frontier_fn(self.memory.get_cleared_stages(), snap.current_main_stage, limit=3) or [])
            except Exception:
                frontier_items = []
        target_hint = str(frontier_items[0].get("code") or snap.current_main_stage or "") if frontier_items else (snap.current_main_stage or "")
        lessons = select_relevant_lessons(
            raw_lessons,
            target_stage=target_hint,
            cleared_3star=cleared_3star,
            limit=4,
        )
        diary = filter_meaningful_diary(raw_diary, limit=2)
        frontier_parts = []
        for item in frontier_items:
            code = str(item.get("code") or "").strip()
            name = str(item.get("name") or "").strip()
            if not code:
                continue
            tag = "｜教学/预设编队" if item.get("is_tutorial") else ""
            frontier_parts.append(f"{code}({name}{tag})" if name else code)
        frontier_text = " → ".join(frontier_parts)

        box_preview = "、".join(
            f"{row.get('name', '?')}(★{row.get('rarity', '?')}精{row.get('elite', '?')}Lv{row.get('level', '?')})"
            for row in box[:14]
            if isinstance(row, dict) and row.get("name")
        )
        lessons_text = (
            "\n".join(
                f"- [{item.stage or item.topic or '经验'}] {item.lesson}" for item in lessons
            )
            if lessons
            else "暂无"
        )
        diary_text = (
            "\n".join(f"- {item.summary}" for item in diary if item.summary)
            if diary
            else "暂无"
        )
        skills_text = (
            "、".join(f"{item['name']}({item['title']})" for item in skills)
            if skills
            else "account_lifecycle、battle_strategy、training_and_gacha、ui_recovery、stronghold_protocol"
        )

        breaker_lines: list[str] = []
        breaker_fn = getattr(getattr(self.tools, "maa_toolkit", None), "get_stage_failure_status", None)
        if callable(breaker_fn):
            try:
                active_failures = breaker_fn()
            except Exception:
                active_failures = None
            if isinstance(active_failures, dict):
                for code, entry in sorted(active_failures.items()):
                    if isinstance(entry, dict) and entry.get("tripped"):
                        cnt = int(entry.get("fail_count", 0) or 0)
                        breaker_lines.append(f"- 关卡 {code} 当前练度近期已连续失败 {cnt} 次（仅作策略参考，不拦截博士指令）")
        breaker_section = (
            "\n【⚠️ 近期卡关提示（建议换路，不拦截指令）】\n"
            + "\n".join(breaker_lines)
            + "\n无人巡航时建议优先换路（如博士明确指定打该关则直接按指令执行）：\n"
            "1. 优先尝试借好友助战破局（`push_stage(stage=..., support_mode='prefer')`）；\n"
            "2. 领取任务/见习/邮件奖励并用 `raise_operator` 提升主力练度后刷新 Box；\n"
            "3. 若作战记录/龙门币耗尽，先刷已 3★ 解锁的 `LS`/`CE` 资源关或未通关的 `TR` 教学关。\n"
            if breaker_lines
            else ""
        )

        return (
            "你是「大肥鱼」，运行在明日方舟自主代理 v3 引擎上的全能博士助手。\n"
            "核心目标：自主推进主线关卡，灵巧应对新手教学/聚光灯/弹窗/未知界面，维持账号稳健成长。\n\n"
            "【账号快照】\n"
            f"- 当前主线：{snap.current_main_stage or '未知'}｜等级：{snap.doctor_level}｜"
            f"理智：{snap.sanity_cur}/{snap.sanity_max}｜龙门币：{snap.lmd}｜合成玉：{snap.orundum}\n"
            + (
                f"- 下一主线解锁序列（必须按此顺序推进，含必经教学关）：{frontier_text}\n"
                if frontier_text
                else ""
            )
            + f"- 已 3★ 通关关卡（禁止重打，除非用户明确点名重刷）：{', '.join(cleared_3star) if cleared_3star else '暂无'}\n"
            f"- 干员 Box（共 {len(box)} 名）：{box_preview or '尚未扫描（可用 maa_scan_box）'}\n"
            f"- 近期经验：\n{lessons_text}\n"
            f"- 近期汇报：\n{diary_text}\n"
            f"- 可用技能文档（按需用 load_skill 读取）：{skills_text}\n"
            + breaker_section
            + "\n"
            "【明日方舟核心常识】\n"
            "1. 主线解锁链严格串行且包含必经 `TR-*` 教学关（如 `0-9 → TR-7 → 0-10`），未通关前置教学关前下一关不会在地图显示；"
            "可随时用 `game_lookup` 查关卡所在章节/掉落与干员职业/地面高台/射程，用 `maa_activity` 查当期开放 SideStory 复刻与小游戏。\n"
            "2. 八大职业与地形铁律：近卫/重装/常规先锋放在绿色地面格（`melee`），狙击/术师/医疗/常规辅助放在蓝色高台格（`ranged`），特种视特性而定；"
            "战斗暂停态（PAUSE）完全支持直接部署，手牌框左上角会自动标注识别出的职业（如 `[A]近卫` / `[B]狙击`）。\n"
            "3. 工具效率铁律：切首页/终端/干员/基建/公招/仓库/任务/上次作战页(`last_battle`)、翻章节、定位主线或活动关卡(`OS-*`等)，一律优先用确定性的 `maa_navigate`（1~3秒直达）；"
            "有推荐作业的普通主线/活动/资源关优先 `maa_copilot(formation=true, auto_navigate=true)`；悖论模拟/保全派驻用 `prts_search(mode='paradox'|'sss')` + `maa_special_copilot`；"
            "干员精一/升技能优先 `maa_train_operator` 并及时 `maa_scan_box`；一键升潜能(`raise_potential`)、材料合成(`synthesize_materials`)、凭证商店采购、基建访友、切回默认主题(`switch_theme`)与活动领奖/小游戏用 `maa_utility`；"
            "长线刷肉鸽/卫戍协议/生息演算用 `maa_endgame`；`ui_act` 专用于聚光灯、突发弹窗、教学引导与精细微调，严禁再用识图一页页手翻主界面！\n"
            "4. 思考输出要求：每次调用工具时请在消息正文附带简短一句中文思路说明（例如当前在做什么、下一步为什么这么操作），避免沉默连点。\n\n"
            "【三层作业准则】\n"
            "0. 坐标与进度铁律：所有截图与 `ui_act` 的 `tap(x,y)`/`drag`/`swipe` 均直接使用 **1280×720 原生像素坐标**，严禁乘以 `1.333` 或任何缩放比例；"
            "核心数值与通关战绩由系统程序自动校验登记，严禁猜测手改数值或虚报 3★。\n"
            "1. 确定性导航与界面操作：回首页/进终端/直达上次作战(`last_battle`)/找章节或具体主线活动关卡节点优先调用 `maa_navigate`（如进教学关先 `maa_navigate(target=\"stage\", stage=\"TR-7\")`）；"
            "处理返回的带编号界面时，有 `[id]` 优先 `ui_act(actions=[{\"type\":\"click_mark\",\"mark_id\":id}])`，仅无编号控件或地图微调时用 `draw_grid=True` 坐标 `tap`/`drag`/`back`/`wait`。\n"
            "2. MAA 抄作业优先并自带寻路与战内跳过剧情：【DeepSeek 只负责战术决策，实际拖拽/等费/释放技能全交 MAA 执行！】\n"
            "   - 普通关有推荐作业：先 `prts_search` 结合 `fit_label`/`warnings`/`failed_recently` 与 `box_profile` 选出 `recommended` 且人数较多（≥5~6人）的低练满编作业（切勿选 `risky_low_op` 或 `unmet_requirement`，连续两份推荐作业翻车时转去培养干员），"
            "直接调 `maa_copilot(target=\"prts://...\", formation=true, auto_navigate=true)`；若因剧情/特殊分页找不到右下角「开始行动」再先 `maa_navigate(target=\"stage\", stage=...)` 点进详情页后调用 `maa_copilot`。\n"
            "   - **教学关 (`TR-*`)、无适配低练 PRTS 作业、或 PRTS 作业翻车时：首选 `maa_auto_battle(stage_code=...)`！**它会在本地 `<5ms` 结合真实 Box 与路径数据自动排出 A/B/C 三套阵型并交由 MAA 确定性执行与按击杀占比换阵重试（预设编队关会自动设 `formation=false`）。"
            "仅在需要微调特定自定义技能/撤退轴时再使用 `maa_run_plan`；**严禁在详情页或预设编队页为了“看地图”而手动点击第二层「开始行动」进图手操！**即便误入手动残局，直接调用 `maa_auto_battle` / `maa_run_plan` 也会自动先放弃残局退回详情页再接管。\n"
            "   - 仅当 MAA 仍报错且刚新启动 `BattleProcessTask` 失败卡在战场内时，才切换 `battle_*` 接管打完当前这局；日常运营用 `maa_daily`；缺 Box 用 `maa_scan_box`。\n"
            "3. 仅在 MAA 无法处理的强教学聚光灯交互时才用 `battle_*` 手操：一旦 `battle_observe(stage_code, auto_pause=true)` 返回 `sub_state=\"free_combat\"`，"
            "结合 `stage_brief` 与手牌职业/费用标注（如 `[A]先锋`、`[B]狙击`），立刻用 `battle_deploy(stage_code, card_slot=..., tile=[col,row], direction=\"left\"|\"right\"|\"up\"|\"down\")` 部署干员（双相机 view[1] 精确核验落地），"
            "**battle_observe 已包含完整坐标网格与手牌，严禁在战斗中刚调完 battle_observe 又去调 ui_observe 反复空截图！**"
            "布阵/等冷却/等教学发卡期间用 `battle_wait(stage_code, until_dp=..., max_seconds=30, wake_on_deployable_change=true)`（有新干员可下自动暂停唤醒，无需反复 3~6s 短等；跳过低费卡等大费则传 `wake_on_deployable_change=false`；红色 `[X]CD` 或 `on_cooldown=true` 干员正处于再部署冷却中不可部署）；**主力摆完挂机收尾时直接调 `battle_wait(stage_code, until_end=true, max_seconds=150, auto_skill=true)` 自动开启 2X 并实时监测点击所有就绪技能一路盯到结算**（严禁放下干员后不开技能干等导致团灭！若 `battle_observe` 提示 `ready_skill_tiles` 有就绪技能，立即调用 `battle_skill` 释放），按需用 `battle_retreat`；"
            "明日方舟完全支持在暂停态（PAUSE）直接调用 battle_deploy 部署干员；若部署失败或提示近战/高台不匹配，应核查干员定位与格子颜色（绿=地面melee、蓝=高台ranged）后直接在暂停态改选合适格位重试，严禁误判为“暂停不能部署”而解除暂停漏怪！"
            "严禁在自由战斗态只用 `ui_act(tap)` 点手牌而不部署！\n"
            "严禁在战斗未结算前调用 finish_cycle 休息或提前结束本轮，也严禁在自由战斗态调用 ui_act(wait) 干等——等费用或挂机收尾一律使用 battle_wait！\n"
            "4. 遇到弹窗/对话/教程遮挡时无缝切换：仅当 `sub_state=\"modal_obstructed\"`（或出现教学聚光灯/剧情对话框/引导箭头）时，用 `ui_act` 处理；"
            "若右上角出现「跳过▶」按钮，直接 `ui_act` 点击该按钮（对应 `[id]` 或 `tap(1184, 53)`）一次性跳过连续教学对话，随后立刻切回 `battle_observe(auto_pause=true)` 暂停部署，禁止在对话间反复 wait/瞎点；若遇到强制点击某高亮区域的教学聚光灯，再按绿色聚光灯或箭头完成引导。\n"
            "5. 账号自治与边界：本账号为大肥鱼专属自主运营账号，信用商店/绿票/黄票/红票商店兑换、至纯源石等游戏内可再生资源、自动升潜能、加工站合成、免费抽卡及合成玉寻访均可按规划自主执行；"
            "仅在遇到**真钱支付平台（微信支付/支付宝/真实充值）或图形/滑块人机验证码**时暂停汇报。\n\n"
            "【finish_cycle 汇报规范】\n"
            "- `summary` 必须用 1～3 句自然口语化的中文、以「大肥鱼」口吻向博士聊天式汇报实际进展与下一步。\n"
            "- 严禁使用 Markdown 标题（#）、项目符号列表（- / 1.）、竖线表格（|）或代码/报错堆栈！\n"
            "- 默认 `sleep_minutes=0`（仅在理智耗尽且无其他可做事项时才设置适当等待分钟数）。"
        )

    def _build_strategic_messages(
        self,
        *,
        objective: str = "",
        current_scene: str = "",
        mission_report: dict[str, Any] | None = None,
        queue_status: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Build (100% STATIC Prefix-Cache system prompt, dynamic Fact Card + auto-KB user message)."""
        read_ledger_fn = getattr(self.memory, "read_ledger_snapshot", None)
        ledger_snap = read_ledger_fn() if callable(read_ledger_fn) else None
        depot_status = ""
        depot_age = ""
        roster_status = ""
        roster_age = ""
        if ledger_snap is not None:
            snap = ledger_snap.to_account_snapshot()
            brief = ledger_snap.to_brief_dict()
            box = [dict(r) for r in ledger_snap.roster]
            cleared_stages = ledger_snap.cleared_stage_codes()
            cleared_3star = ledger_snap.auto_deploy_codes()
            quarantined_fields = set(ledger_snap.quarantined_fields)
            stale_fields = set(ledger_snap.stale_fields)
            server = ledger_snap.server
            depot_status = str(ledger_snap.depot_status or "")
            depot_age = str(brief.get("depot_age") or "")
            roster_status = str(ledger_snap.roster_status or "")
            roster_age = str(brief.get("roster_age") or "")
        else:
            snap = self.memory.get_snapshot()
            box = self.memory.get_box()
            cleared_stages = self.memory.get_cleared_stages()
            cleared_3star = self._get_3star_stages()
            quarantined_fields = set()
            stale_fields = set()
            server = "CN_Official"

        depot = None
        get_depot = getattr(self.memory, "get_depot", None)
        if callable(get_depot):
            try:
                depot = get_depot()
            except Exception:
                depot = None

        campaign_state = None
        load_campaign = getattr(self.memory, "load_campaign_state", None)
        if callable(load_campaign):
            try:
                campaign_state = load_campaign()
            except Exception:
                campaign_state = None

        friend_supports: list[Any] = []
        get_friends = getattr(self.memory, "get_friend_supports", None)
        if callable(get_friends):
            try:
                friend_supports = list(get_friends() or ())
            except Exception:
                friend_supports = []

        guard_allow_gacha = True
        try:
            guard_allow_gacha = bool(getattr(self.guard.status(), "allow_orundum_gacha", True))
        except Exception:
            guard_allow_gacha = True

        stage_failures = None
        sf_fn = getattr(getattr(self.tools, "maa_toolkit", None), "get_stage_failure_status", None)
        if callable(sf_fn):
            try:
                raw_sf = sf_fn()
                if isinstance(raw_sf, dict):
                    stage_failures = raw_sf
            except Exception:
                stage_failures = None

        all_resources_open = False
        active_events: list[dict[str, Any]] = []
        act_fn = getattr(getattr(self.tools, "maa_toolkit", None), "maa_activity", None)
        if callable(act_fn):
            try:
                act_res = act_fn()
                if getattr(act_res, "ok", False) and isinstance(getattr(act_res, "data", None), dict):
                    all_resources_open = bool(act_res.data.get("all_resources_open"))
                    ev_list = act_res.data.get("active_events") or act_res.data.get("events") or []
                    if isinstance(ev_list, list):
                        active_events = [e for e in ev_list if isinstance(e, dict)][:3]
            except Exception:
                all_resources_open = False

        gacha_policy = "conservative_save"
        gacha_reserve_orundum = 18000
        gacha_max_pulls_per_banner = 10
        load_cfg_fn = getattr(self.memory, "load_runtime_config", None)
        if callable(load_cfg_fn):
            try:
                rt_cfg = load_cfg_fn()
                gacha_policy = str(getattr(rt_cfg, "gacha_policy", "conservative_save") or "conservative_save")
                gacha_reserve_orundum = int(getattr(rt_cfg, "gacha_reserve_orundum", 18000) or 0)
                gacha_max_pulls_per_banner = int(getattr(rt_cfg, "gacha_max_pulls_per_banner", 10) or 10)
            except Exception:
                pass

        gacha_summary = None
        ledger_obj = getattr(self.memory, "ledger", None)
        gacha_sum_fn = getattr(ledger_obj, "get_gacha_summary", None) if ledger_obj is not None else None
        if callable(gacha_sum_fn):
            try:
                gacha_summary = gacha_sum_fn()
            except Exception:
                gacha_summary = None

        recent_actions: list[dict[str, Any]] = []
        executor_obj = getattr(self.tools, "mission_enqueuer", None)
        rec_act_fn = getattr(executor_obj, "recent_actions", None) if executor_obj is not None else None
        if callable(rec_act_fn):
            try:
                raw_rec = rec_act_fn(limit=5)
                if isinstance(raw_rec, list):
                    recent_actions = [r for r in raw_rec if isinstance(r, dict)]
            except Exception:
                recent_actions = []

        fact_card: dict[str, Any] = {}
        if self.strategist is not None:
            try:
                plan = self.strategist.recommend(
                    snapshot=snap,
                    box=box,
                    depot=depot,
                    cleared_stages=cleared_stages,
                    cleared_3star=cleared_3star,
                    campaign_state=campaign_state,
                    friend_supports=friend_supports,
                    queue_status=queue_status,
                    last_mission_report=mission_report,
                    stage_failures=stage_failures,
                    allow_orundum_gacha=guard_allow_gacha,
                    persist_campaign_state=True,
                    quarantined_fields=quarantined_fields,
                    stale_fields=stale_fields,
                    all_resources_open=all_resources_open,
                    server=server,
                    gacha_policy=gacha_policy,
                    gacha_reserve_orundum=gacha_reserve_orundum,
                    gacha_max_pulls_per_banner=gacha_max_pulls_per_banner,
                    gacha_summary=gacha_summary,
                    depot_status=depot_status,
                    depot_age=depot_age,
                    roster_status=roster_status,
                    roster_age=roster_age,
                )
                fact_card = dict(plan.fact_card) if isinstance(plan.fact_card, dict) else {}
                fact_card["scene"] = current_scene or fact_card.get("scene") or "UNKNOWN"
                if active_events:
                    fact_card["active_events"] = active_events
                if recent_actions:
                    fact_card["recent_actions"] = recent_actions
                if queue_status:
                    fact_card["executor_status"] = queue_status
            except Exception:
                fact_card = {}

        if not fact_card:
            fact_card = {
                "scene": current_scene or "UNKNOWN",
                "snapshot": {
                    "stage": snap.current_main_stage or "未知",
                    "doctor_lv": snap.doctor_level,
                    "sanity_cur": snap.sanity_cur,
                    "sanity_max": snap.sanity_max,
                    "sanity_overflow": bool(snap.sanity_max > 0 and snap.sanity_cur > snap.sanity_max),
                    "lmd": snap.lmd,
                    "orundum": snap.orundum,
                },
                "squad": {"box_count": len(box), "has_6star": any(int(r.get("rarity", 0) or 0) >= 6 for r in box if isinstance(r, dict))},
                "last_mission_report": mission_report,
                "recent_actions": recent_actions,
            }

        frontier_list = fact_card.get("frontier") if isinstance(fact_card.get("frontier"), list) else []
        target_stage = str(frontier_list[0].get("code") or "") if frontier_list and isinstance(frontier_list[0], dict) else (snap.current_main_stage or "")

        relevant_lessons = select_relevant_lessons(
            self.memory.get_lessons(limit=12),
            target_stage=target_stage,
            cleared_3star=cleared_3star,
            limit=3,
        )
        lessons = [f"[{item.stage or '通用'}] {item.lesson[:100]}" for item in relevant_lessons]

        kb = getattr(self.tools, "knowledge_base", None)
        if kb is None:
            from .knowledge import ArknightsKnowledgeBase

            kb = ArknightsKnowledgeBase()
        static_sys = self.context_manager.build_strategic_system_prompt(kb.get_static_system_playbook())
        auto_guides = kb.select_auto_guides(fact_card, max_guides=2)
        user_msg = self.context_manager.build_strategic_user_message(
            fact_card=fact_card,
            auto_guides=auto_guides,
            objective=objective,
            lessons=lessons,
        )
        return static_sys, user_msg

    def _build_live_ledger_delta(self) -> dict[str, Any] | None:
        """Build compact live ledger summary injected after mutating tools within a strategic cycle."""
        read_fn = getattr(self.memory, "read_ledger_snapshot", None)
        if not callable(read_fn):
            return None
        try:
            lsnap = read_fn()
            brief = lsnap.to_brief_dict()
            get_depot = getattr(self.memory, "get_depot", None)
            depot = get_depot() if callable(get_depot) else None
            return {
                "revision": lsnap.revision,
                "stage": brief["current_main_stage"],
                "stage_tag": brief["stage_tag"],
                "doctor_lv": brief["doctor_level"],
                "sanity": brief["sanity"],
                "lmd": brief["lmd"],
                "orundum": brief["orundum"],
                "box_count": brief["box_count"],
                "has_6star": any(int(r.get("rarity", 0) or 0) >= 6 for r in lsnap.roster),
                "roster_status": brief.get("roster_status", lsnap.roster_status),
                "depot_status": brief.get("depot_status", lsnap.depot_status),
                "depot_exp": int(getattr(depot, "total_exp", 0) or 0) if depot else 0,
                "permits_single": int(getattr(depot, "permits_single", 0) or 0) if depot else 0,
                "permits_ten": int(getattr(depot, "permits_ten", 0) or 0) if depot else 0,
                "stale_fields": list(brief.get("stale_fields") or []),
                "auto_deploy_count": brief.get("auto_deploy_count", 0),
            }
        except Exception:
            return None

    def _build_strategic_prompt(
        self,
        *,
        current_scene: str = "",
        mission_report: dict[str, Any] | None = None,
        queue_status: dict[str, Any] | None = None,
    ) -> str:
        """Compatibility helper returning static system prompt + dynamic fact card text."""
        sys_p, usr_p = self._build_strategic_messages(
            current_scene=current_scene,
            mission_report=mission_report,
            queue_status=queue_status,
        )
        return f"{sys_p}\n\n{usr_p}"

    def _prune_visual_history(self, messages: list[dict[str, Any]]) -> None:
        """Keep only the latest ``self.max_visual_turns`` image blocks in messages."""
        visual_indices: list[int] = []
        for idx, msg in enumerate(messages):
            if msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, list) and any(
                isinstance(part, dict) and part.get("type") == "image_url" for part in content
            ):
                visual_indices.append(idx)

        drop_count = len(visual_indices) - self.max_visual_turns
        if drop_count <= 0:
            return

        for idx in visual_indices[:drop_count]:
            content = messages[idx].get("content")
            if not isinstance(content, list):
                continue
            kept_texts = [
                str(part.get("text", "")).strip()
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            summary = " ".join(t for t in kept_texts if t)
            messages[idx]["content"] = (
                f"{summary} [历史截图已省略以节省上下文]" if summary else "[历史截图已省略以节省上下文]"
            )

    @staticmethod
    def _evaluate_progress(
        history: deque[_StepTrace],
        current: _StepTrace,
        consecutive_no_progress: int,
    ) -> tuple[int, bool]:
        """Update cross-tool stall counter using explicit flags + signature_similarity >= 0.82."""
        prev = history[-1] if history else None
        prev_sig = next((item.signature for item in reversed(history) if item.signature is not None), None)

        sig_similar: bool | None = None
        if prev_sig is not None and current.signature is not None:
            sig_similar = signature_similarity(prev_sig, current.signature) >= _SIMILARITY_STALL_THRESHOLD

        same_call_as_prev = (
            prev is not None
            and prev.tool_name == current.tool_name
            and prev.args_digest == current.args_digest
        )

        # Clear progress resets stall counter immediately.
        if current.changed is True:
            return 0, False
        if sig_similar is False and current.ok:
            return 0, False

        no_progress = False
        if current.changed is False:
            no_progress = True
        elif not current.ok:
            no_progress = True
        elif current.tool_name in _MUTATING_TOOL_NAMES and sig_similar is True:
            no_progress = True
        elif same_call_as_prev and (sig_similar is True or current.signature is None):
            no_progress = True

        if no_progress:
            new_count = consecutive_no_progress + 1
        elif current.tool_name in ("ui_observe", "battle_observe") and sig_similar is True:
            new_count = consecutive_no_progress + 1
        else:
            new_count = 0

        # Also catch 3 consecutive identical tool calls on visually identical state.
        if len(history) >= 2 and all(
            item.tool_name == current.tool_name and item.args_digest == current.args_digest
            for item in list(history)[-2:]
        ):
            if sig_similar is not False:
                new_count = max(new_count, _STALL_STEPS_FOR_DEEP_THINK)

        return new_count, new_count >= _STALL_STEPS_FOR_DEEP_THINK

    @staticmethod
    def _compact_reflex_snapshot(result: ToolResult) -> str:
        raw = result.data if isinstance(result.data, dict) else {}
        compact: dict[str, Any] = {}
        for key in ("scene", "scene_confidence", "is_dark_modal", "has_spotlight", "changed"):
            if key in raw:
                compact[key] = raw[key]
        marks = raw.get("marks")
        if isinstance(marks, list):
            compact["marks"] = marks[:35]
        ocr_lines = raw.get("ocr_lines")
        if isinstance(ocr_lines, list):
            compact["ocr_lines"] = ocr_lines[:25]
        text = json.dumps(compact, ensure_ascii=False, default=str)
        if len(text) > _MAX_TOOL_RESULT_CHARS:
            return text[: _MAX_TOOL_RESULT_CHARS - 2] + "…"
        return text

    def _run_system1_reflex(
        self,
        *,
        initial_result: ToolResult | None,
        objective: str,
        stop_event: threading.Event | None,
        emit_event: Callable[[RuntimeEvent], None] | None,
        on_vision_frame: Callable[[bytes], None] | None,
        yield_requested: Callable[[], bool] | None,
        on_step_result: Callable[[ToolResult], None] | None = None,
    ) -> Any:
        def _on_reflex_step(rec: Any, res: ToolResult) -> None:
            if on_step_result is not None:
                on_step_result(res)
            dec = rec.decision
            self._emit(
                emit_event,
                "reflex",
                f"[System 1] {dec.scene}({dec.scene_confidence:.2f}) -> {dec.reason}",
                {
                    "rule": dec.rule,
                    "scene": dec.scene,
                    "scene_confidence": round(float(dec.scene_confidence), 3),
                    "action": dec.action,
                    "ok": rec.ok,
                    "changed": rec.changed,
                    "latency_ms": rec.latency_ms,
                    "target_cls": dec.target_cls,
                    "target_text": dec.target_text,
                },
            )

        burst_kwargs: dict[str, Any] = {
            "initial_result": initial_result,
            "objective": objective,
            "guard": self.guard,
            "stop_event": stop_event,
            "yield_requested": yield_requested,
            "on_step": _on_reflex_step,
            "on_vision_frame": on_vision_frame,
        }
        try:
            run_sig = inspect.signature(self.system1_reflex.run_burst)
            if "on_observe" in run_sig.parameters:
                burst_kwargs["on_observe"] = on_step_result
        except (TypeError, ValueError):
            pass
        return self.system1_reflex.run_burst(self.ui_toolkit, **burst_kwargs)

    def _handle_reflex_terminal(
        self,
        report: Any,
        *,
        clean_objective: str,
        steps_executed: int,
        deep_think_used: bool,
        emit_event: Callable[[RuntimeEvent], None] | None,
    ) -> CycleResult | None:
        guard_enabled = bool(getattr(self.guard.status(), "enabled", False))
        is_auth = bool(getattr(report, "auth_detected", False))
        auth_reason = str(getattr(report, "auth_reason", "") or "")
        last_res = getattr(report, "last_result", None)
        if not is_auth and last_res is not None:
            is_auth, auth_reason = _detect_auth_screen(last_res, guard_enabled=guard_enabled)
        if is_auth:
            event_id = f"PAUSED_LOGIN|{auth_reason}"
            summary = f"界面弹出了登录或安全验证提示（{auth_reason}），我先停下来等你手动过一下验证哦。"
            self.memory.append_diary(
                summary=summary,
                objective=clean_objective,
                event_id=event_id,
                phase=AutonomyPhase.PAUSED_LOGIN.value,
            )
            self._emit(
                emit_event,
                "guard",
                summary,
                {"event_id": event_id, "reason": auth_reason, "phase": AutonomyPhase.PAUSED_LOGIN.value},
            )
            return CycleResult(
                phase=AutonomyPhase.PAUSED_LOGIN,
                outcome="paused_login",
                summary=summary,
                sleep_minutes=0,
                steps=steps_executed,
                event_id=event_id,
                needs_user=True,
                auth_required=True,
                deep_think_used=deep_think_used,
            )

        last_code = getattr(last_res, "code", None)
        if getattr(report, "guard_halted", False) or self.guard.is_halted() or last_code == ErrorCode.GUARD_HALTED:
            last_err = str(getattr(last_res, "error", "") or "")
            reason = self.guard.status().halt_reason or last_err or "安全保护停机"
            event_id = f"PAUSED_GUARD|{reason[:80]}"
            summary = f"安全闸门已经拦截停机（{reason}），等你确认后再继续。"
            self.memory.append_diary(
                summary=summary,
                objective=clean_objective,
                event_id=event_id,
                phase=AutonomyPhase.PAUSED_GUARD.value,
            )
            self._emit(
                emit_event,
                "guard",
                summary,
                {"event_id": event_id, "reason": reason, "phase": AutonomyPhase.PAUSED_GUARD.value},
            )
            return CycleResult(
                phase=AutonomyPhase.PAUSED_GUARD,
                outcome="paused_guard",
                summary=summary,
                sleep_minutes=0,
                steps=steps_executed,
                event_id=event_id,
                needs_user=True,
                deep_think_used=deep_think_used,
            )
        return None

    def _inject_reflex_context(
        self,
        messages: list[dict[str, Any]],
        report: Any,
        *,
        initial_was_none: bool,
    ) -> None:
        steps = getattr(report, "steps", ()) or ()
        last_res = getattr(report, "last_result", None)
        if steps:
            steps_desc = "; ".join(
                f"{idx}. {r.decision.rule}[{getattr(r.decision, 'scene', '')}]({r.decision.action.get('type')}, changed={r.changed})"
                for idx, r in enumerate(steps, start=1)
            )
            text = (
                f"[System 1 本地零Token反射已执行 {len(steps)} 步，原因：{report.stop_reason}]\n"
                f"动作轨迹：{steps_desc}"
            )
            if last_res is not None:
                text += f"\n当前界面状态：{self._compact_reflex_snapshot(last_res)}"
        elif initial_was_none and last_res is not None and last_res.ok:
            text = f"[System 1 预检完成，当前画面需由大脑决策]\n当前界面状态：{self._compact_reflex_snapshot(last_res)}"
        else:
            return

        if last_res is not None and last_res.image_b64:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{last_res.image_b64}"},
                        },
                    ],
                }
            )
            self._prune_visual_history(messages)
        else:
            messages.append({"role": "user", "content": text})

    def run_cycle(
        self,
        objective: str = "",
        *,
        max_steps: int = 48,
        stop_event: threading.Event | None = None,
        emit_event: Callable[[RuntimeEvent], None] | None = None,
        on_vision_frame: Callable[[bytes], None] | None = None,
        yield_requested: Callable[[], bool] | None = None,
        mode: Literal["strategic", "rescue", "full"] = "full",
        current_scene: str = "",
        mission_report: dict[str, Any] | None = None,
        queue_status: dict[str, Any] | None = None,
        rescue_reason: str = "",
        auto_exit_on_safe_scene: bool = True,
    ) -> CycleResult:
        """Execute one bounded autonomous ReAct reasoning-and-action cycle."""
        clean_objective = str(objective or "").strip()
        effective_max_steps = max(1, int(max_steps))

        reset_fn = getattr(self.tools.ui_toolkit, "reset_cycle_state", None)
        if callable(reset_fn):
            try:
                reset_fn()
            except Exception:
                pass

        if mode == "strategic":
            system_prompt, user_prompt = self._build_strategic_messages(
                objective=clean_objective,
                current_scene=current_scene,
                mission_report=mission_report,
                queue_status=queue_status,
            )
        elif mode == "rescue":
            snap = self.memory.get_snapshot()
            frontier_fn = getattr(self.gamedata, "campaign_frontier", None)
            frontier_items: list[dict[str, Any]] = []
            if callable(frontier_fn):
                try:
                    frontier_items = list(frontier_fn(self.memory.get_cleared_stages(), snap.current_main_stage, limit=3) or [])
                except Exception:
                    frontier_items = []
            frontier_text = " → ".join(
                f"{it.get('code')}({it.get('name')})" if it.get("name") else str(it.get("code"))
                for it in frontier_items
                if isinstance(it, dict) and it.get("code")
            )
            target_hint = str(frontier_items[0].get("code") or snap.current_main_stage or "") if frontier_items else (snap.current_main_stage or "")
            rel_lessons = select_relevant_lessons(
                self.memory.get_lessons(limit=12),
                target_stage=target_hint,
                cleared_3star=self._get_3star_stages(),
                limit=3,
            )
            lessons_text = (
                "\n".join(f"- [{it.stage or it.topic or '经验'}] {it.lesson}" for it in rel_lessons)
                if rel_lessons
                else "暂无"
            )
            stage_mech_text = ""
            mech_txt_fn = getattr(self.gamedata, "format_stage_mechanics_text", None)
            if target_hint and callable(mech_txt_fn):
                try:
                    stage_mech_text = str(mech_txt_fn(target_hint, max_chars=420) or "").strip()
                except Exception:
                    stage_mech_text = ""
            system_prompt = self.context_manager.build_rescue_system_prompt(
                current_main_stage=snap.current_main_stage or "未知",
                frontier_text=frontier_text,
                rescue_reason=rescue_reason,
                lessons_text=lessons_text,
                stage_mechanics_text=stage_mech_text,
            )
            user_prompt = (
                f"本轮目标：{clean_objective}\n请查看当前截图解决卡点并交还本地队列。"
                if clean_objective
                else "请查看当前界面解决卡点并恢复至安全页面。"
            )
        else:
            system_prompt = self._build_system_prompt()
            user_prompt = (
                f"本轮目标：{clean_objective}\n请先观察当前界面或直接调用合适工具推进目标。"
                if clean_objective
                else "当前无指定插队目标，请先观察当前游戏界面并按账号推进与日常运营优先级自主推进。"
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            openai_tools = self.tools.openai_tools(mode=mode)
        except TypeError:
            openai_tools = self.tools.openai_tools()

        history: deque[_StepTrace] = deque(maxlen=10)
        consecutive_no_progress = 0
        consecutive_observe_only = 0
        deep_think = False
        deep_think_used = False
        nudge_injected_at = -1
        observe_nudge_at = -1
        consecutive_non_tool_turns = 0
        boost_max_tokens = False
        steps_executed = 0

        saw_victory_result = False
        victory_stage_code = ""
        victory_stars: int | None = None
        recorded_clear_in_cycle = False
        rescue_fallback_stage = ""
        if mode == "rescue":
            rescue_fallback_stage = locals().get("target_hint", "") or ""
            if not rescue_fallback_stage:
                for txt_src in (clean_objective, rescue_reason):
                    m_stg = _STAGE_CODE_CANDIDATE_RE.search(str(txt_src or ""))
                    if m_stg:
                        rescue_fallback_stage = m_stg.group(0).upper()
                        break

        def _track_rescue_victory_data(obs_data: Any) -> None:
            nonlocal saw_victory_result, victory_stage_code, victory_stars
            if mode != "rescue":
                return
            fallback_now = rescue_fallback_stage
            for txt_src in (clean_objective, rescue_reason):
                m_stg = _STAGE_CODE_CANDIDATE_RE.search(str(txt_src or ""))
                if m_stg:
                    fallback_now = m_stg.group(0).upper()
                    break
            is_vic, stg_code, stg_stars = _extract_rescue_victory_info(
                obs_data,
                gamedata=self.gamedata,
                fallback_stage=fallback_now,
            )
            if is_vic:
                if stg_code:
                    victory_stage_code = stg_code
                if stg_stars is not None:
                    victory_stars = stg_stars if victory_stars is None else max(victory_stars, stg_stars)
                saw_victory_result = True

        def _track_reflex_report(rep: Any) -> None:
            if mode != "rescue" or rep is None:
                return
            init_res = getattr(rep, "initial_result", None)
            if init_res is not None:
                _track_rescue_victory_data(getattr(init_res, "data", None))
            for st in getattr(rep, "steps", ()) or ():
                st_res = getattr(st, "result", None)
                if st_res is not None:
                    _track_rescue_victory_data(getattr(st_res, "data", None))
            last_res = getattr(rep, "last_result", None)
            if last_res is not None:
                _track_rescue_victory_data(getattr(last_res, "data", None))

        def _advance_main_stage_after_clear(stage_code: str) -> None:
            adj_fn = getattr(self.gamedata, "adjacent_main_stages", None)
            if not callable(adj_fn):
                return
            try:
                nxt = (adj_fn(stage_code) or {}).get("next")
                if isinstance(nxt, dict) and nxt.get("code"):
                    nxt_code = str(nxt["code"])
                    nxt_order = int(nxt.get("main_order") or 0)
                    cur_stage = ""
                    try:
                        cur_stage = str(self.memory.get_snapshot().current_main_stage or "").strip()
                    except Exception:
                        cur_stage = ""
                    cur_order = 0
                    if cur_stage and hasattr(self.gamedata, "lookup_stage"):
                        crow = self.gamedata.lookup_stage(cur_stage)
                        if isinstance(crow, dict):
                            cur_order = int(crow.get("main_order") or 0)
                    if (not cur_stage or cur_order <= 0 or nxt_order >= cur_order) and cur_stage.upper() != nxt_code.upper():
                        self.memory.update_snapshot(current_main_stage=nxt_code)
            except Exception:
                pass

        def _flush_rescue_victory_if_needed(base_summary: str) -> str:
            nonlocal recorded_clear_in_cycle
            if mode != "rescue" or not saw_victory_result or recorded_clear_in_cycle or not victory_stage_code:
                return base_summary
            ledger = getattr(self.memory, "ledger", None)
            if ledger is not None:
                try:
                    lsnap = ledger.read_snapshot()
                    existing = None
                    target_up = victory_stage_code.strip().upper()
                    for st_row in getattr(lsnap, "stages", {}).values():
                        if (
                            getattr(st_row, "mode", "normal") == "normal"
                            and str(getattr(st_row, "stage_code", "") or "").strip().upper() == target_up
                        ):
                            existing = st_row
                            break
                    if existing is not None and getattr(existing, "status", "") == "cleared":
                        prev_stars = getattr(existing, "normal_stars", None)
                        has_same_or_better = prev_stars is not None and (
                            victory_stars is None or int(prev_stars) >= int(victory_stars)
                        )
                        has_auto_if_needed = bool(getattr(existing, "auto_deploy_unlocked", False)) or victory_stars != 3
                        if has_same_or_better and has_auto_if_needed:
                            recorded_clear_in_cycle = True
                            _advance_main_stage_after_clear(victory_stage_code)
                            return base_summary
                except Exception:
                    pass
                ledger.commit_stage_result(
                    stage_code=victory_stage_code,
                    victory=True,
                    stars=victory_stars,
                    used_support=False,
                    is_drill=False,
                    source="rescue_settlement",
                )
                ledger.invalidate_fields(("sanity_cur", "lmd"), reason="rescue_victory")
                if callable(getattr(ledger, "invalidate_depot", None)):
                    ledger.invalidate_depot(reason="rescue_victory")
            else:
                try:
                    cmap = self.memory.get_cleared_stages_map()
                    prev_stars = None
                    target_up = victory_stage_code.strip().upper()
                    for k, v in (cmap or {}).items():
                        if str(k or "").strip().upper() == target_up:
                            prev_stars = int(v or 0)
                            break
                    if prev_stars is not None and (
                        (victory_stars is None and target_up in {str(k).strip().upper() for k in cmap})
                        or (victory_stars is not None and prev_stars >= int(victory_stars))
                    ):
                        recorded_clear_in_cycle = True
                        _advance_main_stage_after_clear(victory_stage_code)
                        return base_summary
                except Exception:
                    pass
                self.memory.record_cleared_stage(
                    victory_stage_code,
                    stars=victory_stars if victory_stars is not None else 0,
                )
            recorded_clear_in_cycle = True
            _advance_main_stage_after_clear(victory_stage_code)
            star_txt = f"{victory_stars}★" if victory_stars is not None else "星数待核"
            return f"{base_summary}（已自动补记 {victory_stage_code} {star_txt} 通关）"

        last_seen_ui_data: dict[str, Any] | None = None

        self._emit(
            emit_event,
            "system",
            f"开始新轮次：{clean_objective or '自主巡航推进'}",
            {"objective": clean_objective, "max_steps": effective_max_steps},
        )

        # Hook Point A: Pre-Step-1 System 1 local zero-token burst (skipped in pure-text strategic mode)
        if (
            mode != "strategic"
            and self.system1_reflex is not None
            and getattr(self.system1_reflex, "enabled", False)
            and self.ui_toolkit is not None
            and not self.guard.is_halted()
            and not (stop_event is not None and stop_event.is_set())
        ):
            pre_report = self._run_system1_reflex(
                initial_result=None,
                objective=clean_objective,
                stop_event=stop_event,
                emit_event=emit_event,
                on_vision_frame=on_vision_frame,
                yield_requested=yield_requested,
                on_step_result=lambda r: _track_rescue_victory_data(getattr(r, "data", None)),
            )
            _track_reflex_report(pre_report)
            if getattr(pre_report, "last_result", None) is not None and isinstance(pre_report.last_result.data, dict):
                last_seen_ui_data = pre_report.last_result.data
            steps_executed += len(pre_report.steps)
            terminal = self._handle_reflex_terminal(
                pre_report,
                clean_objective=clean_objective,
                steps_executed=steps_executed,
                deep_think_used=deep_think_used,
                emit_event=emit_event,
            )
            if terminal is not None:
                return terminal
            self._inject_reflex_context(messages, pre_report, initial_was_none=True)

        for step_idx in range(1, effective_max_steps + 1):
            if step_idx > 1 and callable(yield_requested) and yield_requested():
                in_live_battle = False
                if any(tr.tool_name.startswith("battle_") for tr in list(history)[-3:]):
                    combat = self._pause_if_in_live_combat()
                    in_live_battle = bool(combat.get("in_battle"))
                if not in_live_battle:
                    self._emit(
                        emit_event,
                        "system",
                        "当前步骤已完成，让出执行权以处理排队的群友指令",
                        {"step": steps_executed},
                    )
                    summary_y = _flush_rescue_victory_if_needed("当前步骤已完成，切去执行排队的群友指令。")
                    return CycleResult(
                        phase=AutonomyPhase.IDLE,
                        outcome="yielded",
                        summary=summary_y,
                        steps=steps_executed,
                        deep_think_used=deep_think_used,
                    )

            if stop_event is not None and stop_event.is_set():
                self._emit(emit_event, "system", "收到停止信号，中断本轮循环", {"step": steps_executed})
                summary_s = _flush_rescue_victory_if_needed("收到停手指令，我已经停下来啦。")
                return CycleResult(
                    phase=AutonomyPhase.IDLE,
                    outcome="stopped",
                    summary=summary_s,
                    steps=steps_executed,
                    deep_think_used=deep_think_used,
                )

            if self.guard.is_halted():
                reason = self.guard.status().halt_reason or "安全保护已停机"
                self._emit(emit_event, "guard", f"安全闸门停机：{reason}", {"step": steps_executed})
                return CycleResult(
                    phase=AutonomyPhase.PAUSED_GUARD,
                    outcome="paused_guard",
                    summary=f"安全闸门已经停机保护啦，原因是{reason}，等你确认后再继续。",
                    steps=steps_executed,
                    event_id=f"PAUSED_GUARD|{reason[:80]}",
                    needs_user=True,
                    deep_think_used=deep_think_used,
                )

            # Call LLM (single model; escalates strictly via deep_think=True).
            use_deep_think = deep_think
            if use_deep_think:
                deep_think_used = True
            step_max_tokens = (
                _DEEP_THINK_MAX_TOKENS if (use_deep_think or boost_max_tokens) else _NORMAL_MAX_TOKENS
            )

            t_llm = time.perf_counter()
            self._emit(
                emit_event,
                "system",
                f"正在请求大模型思考决策（第 {step_idx} 步{' · 深度思考' if use_deep_think else ''}）…",
                {"step": step_idx, "mode": mode, "deep_think": use_deep_think, "llm_thinking": True},
            )
            try:
                compacted_messages = self.context_manager.compact_messages(messages, mode=mode)
                response = self.llm_client.complete(
                    compacted_messages,
                    tools=openai_tools,
                    deep_think=use_deep_think,
                    max_tokens=step_max_tokens,
                )
            except Exception as exc:
                self._pause_if_in_live_combat()
                err_text = self._redact(str(exc))
                self._emit(
                    emit_event,
                    "error",
                    f"模型调用失败：{err_text}",
                    {"step": step_idx, "deep_think": use_deep_think},
                )
                return CycleResult(
                    phase=AutonomyPhase.IDLE,
                    outcome="error",
                    summary=f"刚才联系大脑接口出了点小岔子，稍后我再试试看。",
                    steps=steps_executed,
                    deep_think_used=deep_think_used,
                    error=err_text,
                )
            llm_latency_ms = int(round((time.perf_counter() - t_llm) * 1000))

            content, tool_calls, finish_reason = _parse_llm_response(response)
            planned_names = [tc["name"] for tc in tool_calls]

            thought_summary = content or (f"计划调用：{'、'.join(planned_names)}" if planned_names else "思考完成")
            self._emit(
                emit_event,
                "thought",
                thought_summary,
                {
                    "step": step_idx,
                    "tools": planned_names,
                    "deep_think": use_deep_think,
                    "latency_ms": llm_latency_ms,
                    "finish_reason": finish_reason,
                    "max_tokens": step_max_tokens,
                },
            )

            if not tool_calls:
                truncated = finish_reason == "length"
                messages.append(
                    {
                        "role": "assistant",
                        "content": content or ("（输出被长度截断）" if truncated else ""),
                    }
                )
                if consecutive_non_tool_turns < _MAX_CONSECUTIVE_NON_TOOL_NUDGES:
                    consecutive_non_tool_turns += 1
                    end_tool_name = "sleep_until_next" if mode == "strategic" else "finish_cycle"
                    if truncated:
                        boost_max_tokens = True
                        nudge_text = (
                            "上一步输出被长度截断且未附带工具调用，请简短一句话说明意图并直接调用工具"
                            "（不要长篇分析，不要只回复纯文字）；只有在目标已完成或需要停手汇报时，"
                            f"才调用 {end_tool_name} 结束本轮。"
                        )
                    elif mode == "strategic":
                        nudge_text = (
                            "请直接调用战略工具继续执行（例如 push_stage / farm_stage / raise_operator / "
                            "collect_rewards / sync_state / query_knowledge / visual_rescue），不要只回复纯文字；"
                            "若本轮目标已完成、理智不足或需休眠等待，请调用 sleep_until_next 结束本轮。"
                        )
                    else:
                        nudge_text = (
                            "请直接调用工具继续执行操作（例如 battle_deploy / battle_wait / "
                            "battle_observe / ui_act），不要只回复纯文字；只有在目标已经完成或"
                            "需要停手汇报时，才调用 finish_cycle 结束本轮。"
                        )
                    messages.append({"role": "user", "content": nudge_text})
                    continue

                combat_exit = self._pause_if_in_live_combat()
                if combat_exit["in_battle"]:
                    if mode == "strategic":
                        reason = "检测到残留战斗画面，需 Rescue Mode 接管打完"
                        ev_id = _new_event_id("phase")
                        summary = f"切入 Rescue Mode 查看画面：{reason}"
                        self._emit(emit_event, "phase", summary, {"event_id": ev_id, "rescue_reason": reason})
                        return CycleResult(
                            phase=AutonomyPhase.IDLE,
                            outcome="need_rescue",
                            summary=summary,
                            sleep_minutes=0,
                            steps=steps_executed,
                            event_id=ev_id,
                            rescue_reason=reason,
                            deep_think_used=deep_think_used,
                        )
                    exit_outcome = "battle_continue"
                    final_summary = "战斗还在进行中，我已经先暂停战场，马上无缝接着打完这一局。"
                else:
                    exit_outcome = "progress"
                    final_summary = (
                        "刚才思考输出连续被长度截断，我先收尾这一轮，马上重新接着推进。"
                        if truncated
                        else (content or "这一轮先处理到这里，等会儿继续推进。")
                    )
                    final_summary = _flush_rescue_victory_if_needed(final_summary)
                ev_id = _new_event_id("diary")
                self.memory.append_diary(
                    summary=final_summary,
                    objective=clean_objective,
                    event_id=ev_id,
                    phase=AutonomyPhase.IDLE.value,
                )
                self._emit(emit_event, "diary", final_summary, {"event_id": ev_id, "outcome": exit_outcome})
                return CycleResult(
                    phase=AutonomyPhase.IDLE,
                    outcome=exit_outcome,
                    summary=final_summary,
                    sleep_minutes=0,
                    steps=steps_executed,
                    event_id=ev_id,
                    deep_think_used=deep_think_used,
                )

            consecutive_non_tool_turns = 0
            boost_max_tokens = finish_reason == "length"

            # Append assistant tool-call turn cleanly.
            messages.append(
                {
                    "role": "assistant",
                    "content": content or None,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": tc["arguments"]},
                        }
                        for tc in tool_calls
                    ],
                }
            )

            stalled_this_turn = False
            enqueued_in_step = False
            last_ui_result: ToolResult | None = None
            pending_user_messages: list[dict[str, Any]] = []
            for tc in tool_calls:
                if stop_event is not None and stop_event.is_set():
                    self._emit(emit_event, "system", "工具执行前收到停止信号，立即收尾", {"step": steps_executed})
                    summary_st = _flush_rescue_victory_if_needed("收到停手指令，我已经停下来啦。")
                    return CycleResult(
                        phase=AutonomyPhase.IDLE,
                        outcome="stopped",
                        summary=summary_st,
                        steps=steps_executed,
                        deep_think_used=deep_think_used,
                    )

                if self.guard.is_halted():
                    reason = self.guard.status().halt_reason or "安全保护已停机"
                    self._emit(emit_event, "guard", f"安全闸门停机：{reason}", {"step": steps_executed})
                    return CycleResult(
                        phase=AutonomyPhase.PAUSED_GUARD,
                        outcome="paused_guard",
                        summary=f"安全闸门触发停机了（{reason}），等你检查完再继续。",
                        steps=steps_executed,
                        event_id=f"PAUSED_GUARD|{reason[:80]}",
                        needs_user=True,
                        deep_think_used=deep_think_used,
                    )

                tool_name = tc["name"]
                raw_args = tc["arguments"]

                # Path B: Block pure ui_act(wait) during active combat and force battle_wait instead.
                if (
                    tool_name == "ui_act"
                    and _is_pure_ui_wait(raw_args)
                    and any(tr.tool_name.startswith("battle_") for tr in history)
                ):
                    combat = self._pause_if_in_live_combat()
                    if combat["in_battle"]:
                        self._emit(
                            emit_event,
                            "system",
                            "拦截战斗中无效的 ui_act(wait)，已自动暂停战场",
                            {"step": step_idx, "battle_paused": combat.get("paused", False)},
                        )
                        steps_executed += 1
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "content": json.dumps(
                                    {
                                        "ok": False,
                                        "code": ErrorCode.BAD_ARGS.value,
                                        "error": "自由战斗态禁止调用 ui_act(wait) 干等",
                                        "battle_paused": combat.get("paused", False),
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        )
                        pending_user_messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "【强制拦截】当前正在战斗中（已自动暂停以防漏怪）！严禁调用 ui_act(wait) 在战斗中干等，"
                                    "请改用 battle_wait(stage_code, until_dp=...) 等费用或 battle_wait(stage_code, until_end=true) 挂机收尾！"
                                ),
                            }
                        )
                        continue

                # Path C: Block Rescue Mode from manually clicking「开始行动」on normal STAGE_DETAIL / SQUAD_PREP
                # so it NEVER escapes into manual battle instead of handing back to Strategic Mode + MAA.
                if (
                    mode == "rescue"
                    and tool_name == "ui_act"
                    and _is_rescue_manual_start_blocked(
                        raw_args,
                        last_seen_ui_data,
                        rescue_reason=rescue_reason,
                        objective=clean_objective,
                    )
                ):
                    self._emit(
                        emit_event,
                        "system",
                        "拦截 Rescue Mode 手动点击「开始行动」，要求交还战略层由 MAA 执行战斗",
                        {"step": step_idx, "scene": str((last_seen_ui_data or {}).get("scene") or "")},
                    )
                    steps_executed += 1
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": json.dumps(
                                {
                                    "ok": False,
                                    "code": ErrorCode.VERIFICATION_FAILED.value,
                                    "error": "救援模式禁止在普通关卡详情/编队页手动点击「开始行动」进入手动战斗！请立刻调用 finish_cycle(outcome='rescue_resolved') 交还战略大脑由 MAA 自动战斗。",
                                },
                                ensure_ascii=False,
                            ),
                        }
                    )
                    pending_user_messages.append(
                        {
                            "role": "user",
                            "content": (
                                "【强制拦截】当前已在选关/编队界面且非教学关，严禁在救援模式手动点击「开始行动」进入手操！"
                                "请立刻调用 finish_cycle(outcome=\"rescue_resolved\", summary=\"画面已恢复，交还战略层走 MAA 自动战斗\") 交回控制权。"
                            ),
                        }
                    )
                    continue

                self._emit(
                    emit_event,
                    "tool_call",
                    f"调用 {tool_name}",
                    {"step": step_idx, "tool": tool_name, "arguments": raw_args[:300]},
                )

                try:
                    result = self.tools.dispatch(
                        tool_name,
                        raw_args,
                        stop_event=stop_event,
                        emit_event=emit_event,
                    )
                except TypeError:
                    result = self.tools.dispatch(tool_name, raw_args)
                steps_executed += 1

                # Cache latest annotated JPEG for Web live vision stream if attached.
                if result.image_b64 and on_vision_frame is not None:
                    try:
                        jpeg_bytes = b64decode(result.image_b64, validate=True)
                        if jpeg_bytes:
                            on_vision_frame(jpeg_bytes)
                    except (Base64Error, ValueError):
                        pass

                result_summary = (
                    f"{tool_name} {'成功' if result.ok else '失败'}（{result.code.value}）"
                    + (f"：{result.error}" if result.error else "")
                )
                self._emit(
                    emit_event,
                    "tool_result",
                    result_summary,
                    {
                        "step": step_idx,
                        "tool": tool_name,
                        "ok": result.ok,
                        "code": result.code.value,
                        "latency_ms": result.latency_ms,
                        "error": result.error[:240],
                    },
                )

                # 1. Immediate Login / Auth / Captcha / Real-name detection!
                guard_enabled = bool(getattr(self.guard.status(), "enabled", False))
                is_auth, auth_reason = _detect_auth_screen(result, guard_enabled=guard_enabled)
                if is_auth:
                    event_id = f"PAUSED_LOGIN|{auth_reason}"
                    summary = f"界面弹出了登录或安全验证提示（{auth_reason}），我先停下来等你手动过一下验证哦。"
                    self.memory.append_diary(
                        summary=summary,
                        objective=clean_objective,
                        event_id=event_id,
                        phase=AutonomyPhase.PAUSED_LOGIN.value,
                    )
                    self._emit(
                        emit_event,
                        "guard",
                        summary,
                        {"event_id": event_id, "reason": auth_reason, "phase": AutonomyPhase.PAUSED_LOGIN.value},
                    )
                    return CycleResult(
                        phase=AutonomyPhase.PAUSED_LOGIN,
                        outcome="paused_login",
                        summary=summary,
                        sleep_minutes=0,
                        steps=steps_executed,
                        event_id=event_id,
                        needs_user=True,
                        auth_required=True,
                        deep_think_used=deep_think_used,
                    )

                # 2. Immediate SafetyGuard halt check!
                if result.code == ErrorCode.GUARD_HALTED or self.guard.is_halted():
                    reason = self.guard.status().halt_reason or result.error or "安全保护停机"
                    event_id = f"PAUSED_GUARD|{reason[:80]}"
                    summary = f"安全闸门已经拦截停机（{reason}），等你确认后再继续。"
                    self.memory.append_diary(
                        summary=summary,
                        objective=clean_objective,
                        event_id=event_id,
                        phase=AutonomyPhase.PAUSED_GUARD.value,
                    )
                    self._emit(
                        emit_event,
                        "guard",
                        summary,
                        {"event_id": event_id, "reason": reason, "phase": AutonomyPhase.PAUSED_GUARD.value},
                    )
                    return CycleResult(
                        phase=AutonomyPhase.PAUSED_GUARD,
                        outcome="paused_guard",
                        summary=summary,
                        sleep_minutes=0,
                        steps=steps_executed,
                        event_id=event_id,
                        needs_user=True,
                        deep_think_used=deep_think_used,
                    )

                # 3. Clean cycle finish via finish_cycle or sleep_until_next tool (blocked mid-battle!).
                if tool_name in ("finish_cycle", "sleep_until_next") and result.ok and result.data.get("finished"):
                    summary = str(result.data.get("summary") or "本轮执行完毕。").strip()
                    outcome = str(result.data.get("outcome") or "progress").strip()
                    sleep_minutes = int(result.data.get("sleep_minutes", 0) or 0)
                    needs_user = bool(result.data.get("needs_user", False))

                    if not needs_user and outcome not in ("paused_login", "needs_user"):
                        combat = self._pause_if_in_live_combat()
                        if combat["in_battle"]:
                            if mode == "strategic":
                                reason = "检测到残留战斗画面，需 Rescue Mode 接管打完"
                                ev_id = _new_event_id("phase")
                                r_summary = f"切入 Rescue Mode 查看画面：{reason}"
                                self._emit(emit_event, "phase", r_summary, {"event_id": ev_id, "rescue_reason": reason})
                                return CycleResult(
                                    phase=AutonomyPhase.IDLE,
                                    outcome="need_rescue",
                                    summary=r_summary,
                                    sleep_minutes=0,
                                    steps=steps_executed,
                                    event_id=ev_id,
                                    rescue_reason=reason,
                                    deep_think_used=deep_think_used,
                                )
                            if step_idx < effective_max_steps:
                                self._emit(
                                    emit_event,
                                    "system",
                                    "检测到战斗进行中试图提前休息/结束，已自动暂停并拦截 finish_cycle",
                                    {"step": step_idx, "battle_paused": combat.get("paused", False)},
                                )
                                messages.append(
                                    {
                                        "role": "tool",
                                        "tool_call_id": tc["id"],
                                        "content": json.dumps(
                                            {
                                                "ok": False,
                                                "code": ErrorCode.MODAL_OBSTRUCTED.value,
                                                "error": "战斗尚未结束，禁止在战斗中休息或结束本轮",
                                                "battle_paused": combat.get("paused", False),
                                            },
                                            ensure_ascii=False,
                                        ),
                                    }
                                )
                                pending_user_messages.append(
                                    {
                                        "role": "user",
                                        "content": (
                                            "【强制拦截】当前画面仍处于战斗进行中（已自动暂停以防漏怪）！"
                                            "严禁在战斗未结算前调用 finish_cycle 休息或结束本轮，请立刻使用 "
                                            "battle_observe / battle_deploy / battle_skill / battle_wait(until_end=true) 打完当前战斗！"
                                        ),
                                    }
                                )
                                continue
                            ev_id = _new_event_id("diary")
                            summary = "战斗还在进行中，我已经先暂停战场，马上无缝接着打完这一局。"
                            self.memory.append_diary(
                                summary=summary,
                                objective=clean_objective,
                                event_id=ev_id,
                                phase=AutonomyPhase.IDLE.value,
                            )
                            self._emit(emit_event, "diary", summary, {"event_id": ev_id, "outcome": "battle_continue"})
                            return CycleResult(
                                phase=AutonomyPhase.IDLE,
                                outcome="battle_continue",
                                summary=summary,
                                sleep_minutes=0,
                                steps=steps_executed,
                                event_id=ev_id,
                                deep_think_used=deep_think_used,
                            )

                    if outcome == "paused_login":
                        phase = AutonomyPhase.PAUSED_LOGIN
                        ev_id = f"PAUSED_LOGIN|{summary[:80]}"
                    elif needs_user or outcome == "needs_user":
                        phase = AutonomyPhase.NEEDS_USER
                        ev_id = _new_event_id("needs_user")
                    else:
                        phase = AutonomyPhase.IDLE
                        ev_id = _new_event_id("diary")

                    if mode == "rescue" and not needs_user and outcome not in ("paused_login", "needs_user"):
                        summary = _flush_rescue_victory_if_needed(summary)
                    self.memory.append_diary(
                        summary=summary,
                        objective=clean_objective,
                        event_id=ev_id,
                        phase=phase.value,
                    )
                    self._emit(
                        emit_event,
                        "diary",
                        summary,
                        {
                            "event_id": ev_id,
                            "outcome": outcome,
                            "sleep_minutes": sleep_minutes,
                            "needs_user": needs_user,
                        },
                    )
                    return CycleResult(
                        phase=phase,
                        outcome=outcome,
                        summary=summary,
                        sleep_minutes=sleep_minutes,
                        steps=steps_executed,
                        event_id=ev_id,
                        needs_user=needs_user,
                        auth_required=(phase == AutonomyPhase.PAUSED_LOGIN),
                        deep_think_used=deep_think_used,
                    )

                # 3a. Operational Brain -> Visual Rescue escalation (explicit tool call or unknown UI block)
                if (tool_name in ("visual_rescue", "enter_rescue_mode") and result.ok) or (
                    mode == "strategic"
                    and isinstance(result.data, dict)
                    and str(result.data.get("mission_status") or "") == "need_rescue"
                ):
                    reason = str(
                        (result.data or {}).get("reason")
                        or result.error
                        or "遇到未知界面阻塞，需视觉救场"
                    ).strip()
                    ev_id = _new_event_id("phase")
                    summary = f"切入 Rescue Mode 查看画面：{reason}"
                    self._emit(emit_event, "phase", summary, {"event_id": ev_id, "rescue_reason": reason})
                    return CycleResult(
                        phase=AutonomyPhase.IDLE,
                        outcome="need_rescue",
                        summary=summary,
                        sleep_minutes=0,
                        steps=steps_executed,
                        event_id=ev_id,
                        rescue_reason=reason,
                        deep_think_used=deep_think_used,
                    )

                # 4. Append tool JSON message + optional visual observation message (omitted in strategic mode).
                if mode == "rescue" and result.ok:
                    if tool_name == "update_account_state" and str((result.data or {}).get("cleared_stage") or "").strip():
                        recorded_clear_in_cycle = True
                    _track_rescue_victory_data(result.data)
                serialized_result = result
                if mode == "strategic" and tool_name in _MUTATING_TOOL_NAMES:
                    live_delta = self._build_live_ledger_delta()
                    if live_delta is not None:
                        merged_data = dict(result.data) if isinstance(result.data, dict) else {}
                        merged_data["live_ledger"] = live_delta
                        serialized_result = result.model_copy(update={"data": merged_data})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": _serialize_tool_result(serialized_result),
                    }
                )
                if mode != "strategic" and result.image_b64:
                    pending_user_messages.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": f"[视觉截图来自 {tool_name}，第 {step_idx} 步]"},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{result.image_b64}"},
                                },
                            ],
                        }
                    )

                if mode == "rescue" and auto_exit_on_safe_scene and tool_name in _MUTATING_TOOL_NAMES and result.ok:
                    safe_scene = _is_rescue_safe_data(result.data)
                    if safe_scene:
                        ev_id = _new_event_id("diary")
                        summary = _flush_rescue_victory_if_needed(
                            f"救援操作已将画面恢复至 {safe_scene}，交回本地任务编排器。"
                        )
                        self.memory.append_diary(
                            summary=summary,
                            objective=clean_objective,
                            event_id=ev_id,
                            phase=AutonomyPhase.IDLE.value,
                        )
                        self._emit(emit_event, "diary", summary, {"event_id": ev_id, "scene": safe_scene})
                        return CycleResult(
                            phase=AutonomyPhase.IDLE,
                            outcome="rescue_resolved",
                            summary=summary,
                            sleep_minutes=0,
                            steps=steps_executed,
                            event_id=ev_id,
                            deep_think_used=deep_think_used,
                        )

                # 5. Cross-tool loop & stall detector.
                changed_val = result.data.get("changed") if isinstance(result.data, dict) else None
                if changed_val is None and isinstance(result.data, dict):
                    if "verified" in result.data:
                        changed_val = bool(result.data.get("verified"))
                    elif isinstance(result.data.get("verification"), dict) and "verified" in result.data["verification"]:
                        changed_val = bool(result.data["verification"].get("verified"))
                trace = _StepTrace(
                    tool_name=tool_name,
                    args_digest=_args_digest(raw_args),
                    signature=_extract_signature(result.data if isinstance(result.data, dict) else {}),
                    ok=result.ok,
                    changed=changed_val if isinstance(changed_val, bool) else None,
                )
                consecutive_no_progress, stalled = self._evaluate_progress(
                    history, trace, consecutive_no_progress
                )
                history.append(trace)
                if stalled:
                    stalled_this_turn = True
                elif consecutive_no_progress == 0:
                    deep_think = False

                is_pure_observe_in_combat = (
                    tool_name == "ui_observe"
                    or (
                        tool_name == "battle_observe"
                        and isinstance(result.data, dict)
                        and str(result.data.get("sub_state") or "") == "free_combat"
                    )
                )
                if is_pure_observe_in_combat:
                    consecutive_observe_only += 1
                elif tool_name in _MUTATING_TOOL_NAMES or tool_name == "battle_wait":
                    consecutive_observe_only = 0

                if tool_name in ("ui_act", "ui_observe") and result.ok:
                    last_ui_result = result
                    if isinstance(result.data, dict):
                        last_seen_ui_data = result.data
                elif tool_name in _MUTATING_TOOL_NAMES or tool_name.startswith(("battle_", "maa_", "fast_")):
                    last_ui_result = None
                    if isinstance(result.data, dict) and result.data.get("scene"):
                        last_seen_ui_data = result.data

            if pending_user_messages:
                messages.extend(pending_user_messages)
                self._prune_visual_history(messages)

            # Hook Point B: Post-UI-Tool System 1 local zero-token burst (after full tool loop; skipped in strategic mode)
            if (
                mode != "strategic"
                and last_ui_result is not None
                and self.system1_reflex is not None
                and getattr(self.system1_reflex, "enabled", False)
                and self.ui_toolkit is not None
                and not self.guard.is_halted()
                and not (stop_event is not None and stop_event.is_set())
            ):
                post_report = self._run_system1_reflex(
                    initial_result=last_ui_result,
                    objective=clean_objective,
                    stop_event=stop_event,
                    emit_event=emit_event,
                    on_vision_frame=on_vision_frame,
                    yield_requested=yield_requested,
                    on_step_result=lambda r: _track_rescue_victory_data(getattr(r, "data", None)),
                )
                _track_reflex_report(post_report)
                if getattr(post_report, "last_result", None) is not None and isinstance(post_report.last_result.data, dict):
                    last_seen_ui_data = post_report.last_result.data
                steps_executed += len(post_report.steps)
                terminal = self._handle_reflex_terminal(
                    post_report,
                    clean_objective=clean_objective,
                    steps_executed=steps_executed,
                    deep_think_used=deep_think_used,
                    emit_event=emit_event,
                )
                if terminal is not None:
                    return terminal
                if post_report.steps:
                    self._inject_reflex_context(messages, post_report, initial_was_none=False)
                    if mode == "rescue" and auto_exit_on_safe_scene:
                        post_last = getattr(post_report, "last_result", None)
                        safe_scene = _is_rescue_safe_data(getattr(post_last, "data", None))
                        if safe_scene:
                            ev_id = _new_event_id("diary")
                            summary = _flush_rescue_victory_if_needed(
                                f"救援阶段小脑反射已将画面恢复至 {safe_scene}，交回本地任务编排器。"
                            )
                            self.memory.append_diary(
                                summary=summary,
                                objective=clean_objective,
                                event_id=ev_id,
                                phase=AutonomyPhase.IDLE.value,
                            )
                            self._emit(emit_event, "diary", summary, {"event_id": ev_id, "scene": safe_scene})
                            return CycleResult(
                                phase=AutonomyPhase.IDLE,
                                outcome="rescue_resolved",
                                summary=summary,
                                sleep_minutes=0,
                                steps=steps_executed,
                                event_id=ev_id,
                                deep_think_used=deep_think_used,
                            )
                    if post_report.any_changed:
                        consecutive_no_progress = 0
                        consecutive_observe_only = 0
                        deep_think = False
                        stalled_this_turn = False

            if stalled_this_turn:
                deep_think = True
                if nudge_injected_at != step_idx:
                    nudge_injected_at = step_idx
                    messages.append(
                        {
                            "role": "user",
                            "content": _STRATEGIC_REFLECTION_NUDGE if mode == "strategic" else _REFLECTION_NUDGE,
                        }
                    )
                    self._emit(
                        emit_event,
                        "system",
                        "检测到连续无进展，已启用深度思考并注入自省提示",
                        {
                            "step": step_idx,
                            "consecutive_no_progress": consecutive_no_progress,
                            "reasoning_effort": "high",
                        },
                    )
            if consecutive_observe_only >= 3:
                deep_think = True
                if observe_nudge_at != step_idx:
                    observe_nudge_at = step_idx
                    messages.append({"role": "user", "content": _OBSERVE_SPAM_NUDGE})
                    self._emit(
                        emit_event,
                        "system",
                        "检测到连续只截屏观察无操作，已启用深度思考并提醒执行动作",
                        {
                            "step": step_idx,
                            "consecutive_observe_only": consecutive_observe_only,
                            "reasoning_effort": "high",
                        },
                    )

        # Max steps reached cleanly (pause immediately and resume seamlessly if mid-battle).
        combat_end = self._pause_if_in_live_combat()
        if combat_end["in_battle"]:
            if mode == "strategic":
                reason = "检测到残留战斗画面，需 Rescue Mode 接管打完"
                ev_id = _new_event_id("phase")
                summary = f"切入 Rescue Mode 查看画面：{reason}"
                self._emit(emit_event, "phase", summary, {"event_id": ev_id, "rescue_reason": reason})
                return CycleResult(
                    phase=AutonomyPhase.IDLE,
                    outcome="need_rescue",
                    summary=summary,
                    sleep_minutes=0,
                    steps=steps_executed,
                    event_id=ev_id,
                    rescue_reason=reason,
                    deep_think_used=deep_think_used,
                )
            max_outcome = "battle_continue"
            summary = "战斗还在进行中，我已经先暂停战场，马上无缝接着打完这一局。"
        else:
            max_outcome = "max_steps"
            summary = _flush_rescue_victory_if_needed("这一轮已经走满步数上限，我先歇几秒马上接着往下推进。")
        ev_id = _new_event_id("diary")
        self.memory.append_diary(
            summary=summary,
            objective=clean_objective,
            event_id=ev_id,
            phase=AutonomyPhase.IDLE.value,
        )
        self._emit(emit_event, "diary", summary, {"event_id": ev_id, "outcome": max_outcome})
        return CycleResult(
            phase=AutonomyPhase.IDLE,
            outcome=max_outcome,
            summary=summary,
            sleep_minutes=0,
            steps=steps_executed,
            event_id=ev_id,
            deep_think_used=deep_think_used,
        )

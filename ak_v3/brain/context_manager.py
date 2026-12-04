"""Context lifecycle management and token-budget compaction for Dafeiyu v3.

Separates durable memory tiers from per-cycle prompt budgets:
- Filters boilerplate operational noise from diary entries.
- Ranks lessons by target-stage & chapter relevance while down-ranking 3★-cleared stages.
- Compacts OpenAI chat histories in two stages (older tool-result folding, then atomic
  whole-turn sliding window) without ever orphaning ``role="tool"`` messages.
- Provides concise mode-specific system prompts for Strategic & Rescue modes.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from copy import deepcopy
import json
import re
from typing import Any, Literal

_DEFAULT_BUDGETS: dict[str, int] = {
    "strategic": 28000,
    "rescue": 12000,
    "full": 16000,
}

_BOILERPLATE_DIARY_MARKERS: tuple[str, ...] = (
    "走满步数上限",
    "已将画面恢复至",
    "交回本地任务编排器",
    "歇几秒马上接着",
    "小脑反射已将画面恢复至",
)

_CHAPTER_RE = re.compile(r"(?:^|[A-Z]*?)(\d+)-\d+$", re.IGNORECASE)


def filter_meaningful_diary(entries: Iterable[Any], limit: int = 3) -> list[Any]:
    """Filter out repetitive system boilerplate from diary entries, keeping latest N."""
    if limit <= 0:
        return []
    kept: list[Any] = []
    for entry in reversed(list(entries)):
        summary = str(getattr(entry, "summary", "") or (entry.get("summary") if isinstance(entry, dict) else "")).strip()
        if not summary:
            continue
        if any(marker in summary for marker in _BOILERPLATE_DIARY_MARKERS):
            continue
        kept.append(entry)
        if len(kept) >= limit:
            break
    kept.reverse()
    return kept


def _extract_chapter(stage_code: str) -> int | None:
    clean = str(stage_code or "").strip().upper()
    if not clean or clean.startswith(("TR-", "LS-", "CE-", "AP-", "SK-", "CA-", "PR-")):
        return None
    m = _CHAPTER_RE.match(clean)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    return None


def select_relevant_lessons(
    entries: Iterable[Any],
    *,
    target_stage: str = "",
    cleared_3star: Iterable[str] = (),
    limit: int = 4,
) -> list[Any]:
    """Rank lessons by relevance to ``target_stage`` while down-ranking 3★-cleared stages."""
    if limit <= 0:
        return []
    raw = list(entries)
    if not raw:
        return []

    target_norm = str(target_stage or "").strip().upper()
    target_ch = _extract_chapter(target_norm)
    cleared_set = {str(s or "").strip().upper() for s in cleared_3star if str(s or "").strip()}

    scored: list[tuple[int, int, Any]] = []
    total = len(raw)
    for idx, entry in enumerate(raw):
        if isinstance(entry, dict):
            stage = str(entry.get("stage") or "").strip().upper()
            text = str(entry.get("lesson") or "").strip()
        else:
            stage = str(getattr(entry, "stage", "") or "").strip().upper()
            text = str(getattr(entry, "lesson", "") or "").strip()
        if not text:
            continue

        score = 0
        if target_norm and stage == target_norm:
            score += 100
        elif target_ch is not None and stage and _extract_chapter(stage) == target_ch:
            score += 30
        elif not stage:
            score += 10

        if stage and stage in cleared_set and stage != target_norm:
            score -= 80

        # Tie-breaker: newer entries have higher index.
        recency = idx - total
        scored.append((score, recency, entry))

    scored.sort(key=lambda item: (-item[0], -item[1]))
    chosen = [item[2] for item in scored[:limit]]
    return chosen


def _message_text_chars(msg: dict[str, Any]) -> int:
    """Count text characters in a chat message, excluding base64 image URLs."""
    total = 0
    content = msg.get("content")
    if isinstance(content, str):
        total += len(content)
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                total += len(str(part.get("text") or ""))
    for tc in msg.get("tool_calls") or ():
        if isinstance(tc, dict):
            fn = tc.get("function") or {}
            total += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or ""))
    return total


def _total_text_chars(messages: Sequence[dict[str, Any]]) -> int:
    return sum(_message_text_chars(m) for m in messages)


def _compact_tool_payload(raw_content: Any, tool_name: str = "") -> str:
    """Collapse bulky older tool result JSON into a compact, ALWAYS-VALID JSON summary."""
    text = str(raw_content or "").strip()
    if len(text) <= 220:
        return text
    summary: dict[str, Any] = {}
    if tool_name:
        summary["tool"] = tool_name
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        parsed = None

    if isinstance(parsed, dict):
        if "ok" in parsed:
            summary["ok"] = bool(parsed.get("ok"))
        if parsed.get("code"):
            summary["code"] = parsed.get("code")
        data = parsed.get("data") if isinstance(parsed.get("data"), dict) else parsed
        for key in (
            "scene",
            "sub_state",
            "changed",
            "verified",
            "stage",
            "stage_code",
            "operator",
            "current_main_stage",
            "battle_outcome",
            "mission_status",
            "failure_category",
            "precheck_shortage",
            "consecutive_failure_limit",
        ):
            if key in data and data[key] not in (None, ""):
                summary[key] = data[key]
        if isinstance(data.get("live_ledger"), dict):
            ll = data["live_ledger"]
            summary["live_ledger"] = {
                k: ll[k]
                for k in ("revision", "stage", "sanity", "lmd", "orundum", "depot_exp", "stale_fields")
                if k in ll
            }
        if isinstance(data.get("safe_3star_farm_stages"), list):
            summary["safe_3star_farm_stages"] = data["safe_3star_farm_stages"][:4]
        if parsed.get("error"):
            summary["error"] = str(parsed["error"])[:80]
    else:
        summary["raw"] = text[:120]

    compact = json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
    max_compact = 360 if "live_ledger" in summary else 240
    if len(compact) <= max_compact:
        return compact

    # Trim verbose fields progressively while guaranteeing valid JSON output.
    for drop_key in ("raw", "safe_3star_farm_stages", "error", "live_ledger"):
        if len(compact) <= max_compact:
            break
        if drop_key == "error" and "error" in summary:
            summary["error"] = str(summary["error"])[:32] + "…"
            compact = json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
            if len(compact) <= max_compact:
                break
        summary.pop(drop_key, None)
        compact = json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
    if len(compact) > max_compact:
        minimal = {k: summary[k] for k in ("tool", "ok", "code", "scene", "mission_status", "failure_category") if k in summary}
        compact = json.dumps(minimal, ensure_ascii=False, separators=(",", ":"))
    return compact


def _group_turns(tail: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group messages into atomic OpenAI conversation turns preserving tool-call pairs."""
    groups: list[list[dict[str, Any]]] = []
    i = 0
    n = len(tail)
    while i < n:
        msg = tail[i]
        role = msg.get("role")
        if role == "assistant":
            grp = [msg]
            j = i + 1
            while j < n and tail[j].get("role") == "tool":
                grp.append(tail[j])
                j += 1
            while j < n and tail[j].get("role") == "user":
                grp.append(tail[j])
                j += 1
            groups.append(grp)
            i = j
        else:
            groups.append([msg])
            i += 1
    return groups


def _summarize_dropped_group(grp: Sequence[dict[str, Any]]) -> str:
    tools: list[str] = []
    errors: list[str] = []
    for msg in grp:
        if msg.get("role") == "assistant":
            for tc in msg.get("tool_calls") or ():
                if isinstance(tc, dict):
                    name = str((tc.get("function") or {}).get("name") or "").strip()
                    if name:
                        tools.append(name)
        elif msg.get("role") == "tool":
            try:
                parsed = json.loads(str(msg.get("content") or "{}"))
            except (json.JSONDecodeError, TypeError):
                parsed = {}
            if isinstance(parsed, dict) and parsed.get("error"):
                errors.append(str(parsed["error"])[:30])
    label = "+".join(tools[:3]) if tools else "观察/思考"
    if errors:
        return f"{label}(错:{errors[0]})"
    return label


class ContextManager:
    """Enforces mode-aware prompt budgets and OpenAI-safe message compaction."""

    def __init__(self, budgets: dict[str, int] | None = None) -> None:
        self.budgets = {**_DEFAULT_BUDGETS, **(budgets or {})}

    def compact_messages(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        mode: Literal["strategic", "rescue", "full"] | str = "rescue",
        max_chars: int | None = None,
        keep_recent_tool_turns: int = 2,
    ) -> list[dict[str, Any]]:
        """Return a budget-compliant copy of ``messages`` without orphaning tool results."""
        if not messages:
            return []

        budget = max_chars if max_chars is not None else self.budgets.get(str(mode), 12000)
        copied: list[dict[str, Any]] = [deepcopy(m) for m in messages]
        if _total_text_chars(copied) <= budget:
            return copied

        # Build tool_call_id -> tool_name lookup for clean Stage-1 summaries.
        call_names: dict[str, str] = {}
        assistant_tool_indices: list[int] = []
        for idx, msg in enumerate(copied):
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                assistant_tool_indices.append(idx)
                for tc in msg.get("tool_calls") or ():
                    if isinstance(tc, dict) and tc.get("id"):
                        call_names[str(tc["id"])] = str((tc.get("function") or {}).get("name") or "")

        # Stage 1: Compact older tool results in-place, preserving the newest N tool turns verbatim.
        keep_n = max(0, int(keep_recent_tool_turns))
        protected_start = (
            assistant_tool_indices[-keep_n]
            if keep_n > 0 and len(assistant_tool_indices) >= keep_n
            else (assistant_tool_indices[0] if keep_n > 0 and assistant_tool_indices else len(copied))
        )

        for idx, msg in enumerate(copied):
            if idx >= protected_start:
                continue
            role = msg.get("role")
            if role == "tool":
                tc_id = str(msg.get("tool_call_id") or "")
                msg["content"] = _compact_tool_payload(msg.get("content"), tool_name=call_names.get(tc_id, ""))
            elif role == "assistant" and msg.get("tool_calls") and isinstance(msg.get("content"), str):
                if len(msg["content"]) > 120:
                    msg["content"] = msg["content"][:117] + "..."

        if _total_text_chars(copied) <= budget:
            return copied

        # Stage 2: Atomic whole-turn sliding window, preserving header (messages[0..1]) and latest 2 turns.
        header_end = min(2, len(copied))
        header = copied[:header_end]
        tail = copied[header_end:]
        groups = _group_turns(tail)

        dropped_labels: list[str] = []
        min_keep_groups = 2
        while len(groups) > min_keep_groups:
            candidate_msgs = [*header]
            if dropped_labels:
                summary_msg = {
                    "role": "user",
                    "content": f"[历史已折叠 {len(dropped_labels)} 轮：{' → '.join(dropped_labels[-6:])}]",
                }
                candidate_msgs.append(summary_msg)
            for grp in groups:
                candidate_msgs.extend(grp)
            if _total_text_chars(candidate_msgs) <= budget:
                return candidate_msgs
            oldest = groups.pop(0)
            dropped_labels.append(_summarize_dropped_group(oldest))

        result = [*header]
        if dropped_labels:
            result.append(
                {
                    "role": "user",
                    "content": f"[历史已折叠 {len(dropped_labels)} 轮：{' → '.join(dropped_labels[-6:])}]",
                }
            )
        for grp in groups:
            result.extend(grp)
        return result

    @staticmethod
    def build_rescue_system_prompt(
        *,
        current_main_stage: str = "",
        frontier_text: str = "",
        rescue_reason: str = "",
        lessons_text: str = "",
        stage_mechanics_text: str = "",
    ) -> str:
        """Build a lean, focused Rescue Mode system prompt for UI/battle recovery."""
        lines = [
            "你是「大肥鱼」L4 视觉救援引擎（Rescue Mode）。核心任务：看图解开卡点（弹窗/教学聚光灯/未知页面/残局战斗），把画面恢复至 HOME / TERMINAL_MAIN / STAGE_MAP / STAGE_DETAIL 后即可交还本地队列。",
            f"当前主线：{current_main_stage or '未知'}" + (f"｜解锁链：{frontier_text}" if frontier_text else ""),
        ]
        if rescue_reason:
            lines.append(f"【触发原因】{rescue_reason}")
        if stage_mechanics_text:
            lines.append(f"【本关地形与场景装置】\n{stage_mechanics_text}")
        if lessons_text and lessons_text != "暂无":
            lines.append(f"【相关经验】\n{lessons_text}")
        lines.extend(
            [
                "【操作铁律】",
                "1. 坐标与编号：有 `[id]` 优先 `ui_act(actions=[{\"type\":\"click_mark\",\"mark_id\":id}])`；无编号按钮/地图微调使用 **1280×720 原生坐标** `tap`/`drag`/`back`，严禁乘任何缩放比例；返回核心页面优先 `maa_navigate`（1~3秒直达）。",
                "2. **严禁替 MAA 手打普通关卡**：在 `STAGE_DETAIL` 或编队准备页（`SQUAD_PREP`）**严禁手动点击「开始行动」进入战斗**！只有【预设编队教学关（`TR-*`）】或【进入救援时已经处于战局内（`BATTLE_HUD`）】才允许在救援模式中打完；普通主线/资源本只要画面已清掉弹窗/恢复到 `HOME` / `TERMINAL_MAIN` / `STAGE_MAP` / `STAGE_DETAIL`，立刻调用 `finish_cycle(outcome=\"rescue_resolved\", summary=\"...\")` 交还战略大脑走 MAA 自动战斗！",
                "3. 战中处理（仅限已在战局内或 `TR-*` 教学关）：遇剧情对话直接点右上角「跳过▶」`tap(1184, 53)`；遇教学聚光灯按绿色高亮或箭头完成引导；一旦进入 `sub_state=\"free_combat\"`，暂停态可直接 `battle_deploy`（近卫/重装/先锋放地面 `melee`，狙击/术师/医疗放高台 `ranged`；红色 `[X]CD` 或 `on_cooldown=true`/`deployable=false` 的卡处于再部署冷却中禁止部署！）。布阵/等费用/等冷却/等教学发新卡期间请用 `battle_wait(stage_code, max_seconds=30, wake_on_deployable_change=true)`，系统会在有新干员可部署时自动暂停唤醒（不要反复 3~6s 短等查岗！若想跳过手头低费卡专心攒大费，传 `until_dp=..., wake_on_deployable_change=false`）；若场上有可激活装置（如震撼装置/侦测器/指挥终端），等敌人进范围且费用充足时调 `battle_skill(stage_code, tile=[col, row])` 启动；主力阵型摆完收尾时调 `battle_wait(stage_code, until_end=true, max_seconds=150, auto_skill=true)` 一路盯到结算。严禁在自由战斗态用 `ui_act(tap)` 点手牌或 `ui_act(wait)` 干等！",
                "4. 结算处理：只要在救援过程中看到胜利结算（如 `行动结束` / 战果页），点掉结算画面回到选关/终端页即可，系统会自动由程序依据像素与战果校验并登记通关，严禁猜测或伪造星数。",
                "5. 注意事项：至纯源石和信用交易所均为游戏内常规资源，不视为现金充值；仅遇真实 RMB 支付结算或人机图形验证码时停手汇报。`finish_cycle.summary` 用 1~3 句口语化中文（禁 Markdown/表格）。",
            ]
        )
        return "\n".join(lines)

    @staticmethod
    def build_strategic_system_prompt(static_playbook: str | dict[str, Any] = "") -> str:
        """Build 100% STATIC Strategic Mode System Prompt for maximum LLM Prefix Cache hit rate.

        Dynamic account facts & stage-attached guides MUST go into ``build_strategic_user_message``
        so the system prefix stays byte-identical across turns.
        """
        if isinstance(static_playbook, str) and static_playbook.strip():
            playbook = static_playbook.strip()
        else:
            from .knowledge import ArknightsKnowledgeBase

            playbook = ArknightsKnowledgeBase().get_static_system_playbook()
        return (
            "你是「大肥鱼」，《明日方舟》自主运营大脑（知识驱动 · 单步原子执行 · 0截图巡航）。\n"
            "【工作方式】\n"
            "1. 你拥有完全自主的运营思考权：根据下方《明日方舟老博士运营总纲》、User 消息中的「当前账号事实卡」与「自动挂载专题知识」，自己判断下一步最高价值行动。\n"
            "2. 每次调用一个原子工具（collect_rewards / farm_stage / push_stage / raise_operator / gacha / sync_state / query_knowledge / visual_rescue / save_lesson），立刻观察真实返回结果后再决定下一步；无需臆测多步队列。\n"
            "3. 遇到陌生关卡/活动/机制时先用 `query_knowledge` 查专题知识库或官方离线数据；遇到未知弹窗/教学聚光灯/卡界面时调用 `visual_rescue` 看图解围；本轮事毕或理智不足时调用 `sleep_until_next` 汇报并休眠。\n"
            "4. 运营规范：绝不触碰真实 RMB 充值结算；严禁擅自开自选券；绝不对未 3★ 关卡调用 `farm_stage`；绝不给 1★/2★ 喂经验书；无人巡航时同一动作连败 ≥ 2 次建议换路（借好友助战/补练度），但博士明确指令随时优先执行。\n\n"
            f"{playbook}"
        )

    @staticmethod
    def build_strategic_user_message(
        *,
        fact_card: dict[str, Any],
        auto_guides: Sequence[dict[str, str]] = (),
        objective: str = "",
        lessons: Sequence[str] = (),
    ) -> str:
        """Build dynamic per-turn User Message carrying live Fact Card + stage-attached KB guides."""
        parts: list[str] = []
        if objective:
            parts.append(f"【本轮指令目标】\n{objective}")
        else:
            parts.append("【本轮模式】全权自主托管巡航（请根据当前账号事实与明日方舟运营知识自主决策下一步行动）。")

        card_json = json.dumps(fact_card, ensure_ascii=False, separators=(",", ":"), default=str)
        parts.append(f"【当前账号事实卡（权威账本，纯客观事实）】\n{card_json}")

        if lessons:
            parts.append("【近期相关实战经验】\n" + "\n".join(f"- {ln}" for ln in lessons))

        if auto_guides:
            guide_blocks = []
            for g in auto_guides:
                title = g.get("title") or g.get("name") or "专题"
                content = str(g.get("content") or "").strip()
                if content:
                    guide_blocks.append(f"### {title} (`{g.get('name', '')}`)\n{content}")
            if guide_blocks:
                parts.append(
                    "【系统按当前账号阶段自动挂载的深度专题知识（可直接参考，其余专题随时用 query_knowledge(kind='kb', ...) 查阅）】\n"
                    + "\n\n".join(guide_blocks)
                )

        parts.append("请先简短分析当前核心矛盾（缺6★/体力溢出/练度缺口/卡关原因/活动优先级），再调用最合适的单个原子工具推进；无事可做则调用 sleep_until_next。")
        return "\n\n".join(parts)

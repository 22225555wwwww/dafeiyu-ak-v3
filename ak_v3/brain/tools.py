"""Typed OpenAI function-calling ToolRegistry for Dafeiyu Arknights v3.

Uses structural Protocols / duck typing for Layer 2 engines (UIToolkit,
TacticalBattleEngine, MaaToolkit) so Layer 3 stays decoupled from Layer 2
concrete imports while matching every parameter type 100%.
"""

from __future__ import annotations

from collections.abc import Callable
import inspect
import json
from pathlib import Path
import re
import time
from typing import Any, Literal, Protocol, runtime_checkable

from ak_v3.contracts import (
    ErrorCode,
    MemoryStoreProtocol,
    SafetyGuardProtocol,
    ToolResult,
)

from .llm_client import redact_credentials

_SKILL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+(?:\.md)?$")
_VALID_DIRECTIONS = frozenset({"up", "down", "left", "right"})
_VALID_OUTCOMES = frozenset({"progress", "completed", "blocked", "out_of_sanity", "needs_user", "paused_login"})
_VALID_DAILY_MODULES = (
    "startup",
    "recruit",
    "infrast",
    "mall",
    "fight",
    "annihilation",
    "award",
    "depot",
    "closedown",
)
_RAID_INT_MAP = {0: "normal", 1: "raid", 2: "both"}
_VALID_RAID_MODES = frozenset({"normal", "raid", "both"})

_LEGACY_ALIASES: dict[str, str] = {
    "look_som": "ui_observe",
    "act_ui": "ui_act",
    "update_goals": "update_account_state",
}

_MUTATING_TOOLS = frozenset(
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
        "enqueue_push_stages",
        "enqueue_raise_operators",
        "enqueue_daily_routine",
        "enqueue_account_action",
    }
)

_STRATEGIC_DIRECT_NAMES = frozenset(
    {
        "maa_utility",
        "maa_endgame",
        "maa_special_copilot",
        "maa_scan_box",
        "maa_scan_depot",
        "maa_activity",
        "prts_search",
        "game_lookup",
        "load_skill",
        "save_lesson",
        "update_account_state",
        "finish_cycle",
    }
)


@runtime_checkable
class UIToolkitProtocol(Protocol):
    def ui_observe(self, mode: Literal["fast", "full"] = "full", draw_grid: bool = True) -> ToolResult: ...
    def ui_act(
        self,
        actions: list[dict[str, Any]],
        mode: Literal["fast", "full"] = "full",
        draw_grid: bool = True,
    ) -> ToolResult: ...


@runtime_checkable
class BattleEngineProtocol(Protocol):
    def battle_observe(self, stage_code: str, auto_pause: bool = False) -> ToolResult: ...
    def battle_deploy(
        self,
        stage_code: str,
        card_slot: str = "",
        card_xy: list[int] | None = None,
        tile: list[int] | None = None,
        direction: str = "right",
        operator_name: str = "",
    ) -> ToolResult: ...
    def battle_skill(self, stage_code: str, tile: list[int]) -> ToolResult: ...
    def battle_retreat(self, stage_code: str, tile: list[int]) -> ToolResult: ...
    def battle_wait(
        self,
        stage_code: str,
        until_dp: int | None = None,
        max_seconds: float = 8.0,
        auto_pause: bool = True,
        until_end: bool = False,
        ensure_2x: bool = True,
        auto_skill: bool = True,
    ) -> ToolResult: ...
    def battle_export_copilot(self, stage_code: str, name: str = "") -> ToolResult: ...


@runtime_checkable
class MaaToolkitProtocol(Protocol):
    def maa_daily(
        self,
        modules: list[str],
        fight_stage: str = "",
        drones: str = "_NotUse",
        expiring_medicine: int = 0,
        medicine: int = 0,
    ) -> ToolResult: ...
    def maa_scan_box(self) -> ToolResult: ...
    def maa_scan_depot(self) -> ToolResult: ...
    def maa_copilot(
        self,
        target: str,
        formation: bool = True,
        support_usage: int = 0,
        raid: str = "normal",
        loop_times: int = 1,
        force_replay: bool = False,
        auto_navigate: bool = True,
    ) -> ToolResult: ...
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
    ) -> ToolResult: ...
    def maa_auto_battle(
        self,
        stage_code: str,
        max_attempts: int = 2,
        preferred_variant: str = "",
        auto_navigate: bool = True,
        force_replay: bool = False,
    ) -> ToolResult: ...
    def maa_navigate(self, target: str, episode: int | None = None, stage: str = "") -> ToolResult: ...
    def maa_train_operator(
        self,
        operator_name: str,
        target_elite: int | None = None,
        target_skill_level: int | None = None,
        skill_mastery: list[int] | None = None,
        role: str = "",
    ) -> ToolResult: ...
    def maa_utility(self, action: str, theme: str = "默认", custom_task: str = "") -> ToolResult: ...
    def maa_special_copilot(self, mode: str, target: str, loop_times: int = 1) -> ToolResult: ...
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
    ) -> ToolResult: ...
    def maa_activity(self) -> ToolResult: ...
    def prts_search(self, stage: str, limit: int = 15, mode: str = "normal") -> ToolResult: ...


def _fn_tool(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required or [],
                "additionalProperties": False,
            },
        },
    }


def _coerce_tool_result(raw: Any, latency_ms: int) -> ToolResult:
    if isinstance(raw, ToolResult):
        if raw.latency_ms == 0 and latency_ms > 0:
            return raw.model_copy(update={"latency_ms": latency_ms})
        return raw
    if isinstance(raw, dict):
        if "ok" in raw:
            return ToolResult.model_validate({"latency_ms": latency_ms, **raw})
        return ToolResult(ok=True, code=ErrorCode.OK, data=raw, latency_ms=latency_ms)
    return ToolResult(ok=True, code=ErrorCode.OK, data={"result": raw}, latency_ms=latency_ms)


def _as_int(value: Any, *, field_name: str, default: int | None = None) -> int | None:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, not bool")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an integer") from exc


def _as_int_pair(value: Any, *, field_name: str) -> list[int]:
    """Accept either ``[a, b]`` / ``(a, b)`` or ``'a,b'`` and return ``[int, int]``."""
    if isinstance(value, str):
        parts = [p.strip() for p in value.replace("，", ",").split(",") if p.strip()]
        if len(parts) == 2:
            a = _as_int(parts[0], field_name=f"{field_name}[0]")
            b = _as_int(parts[1], field_name=f"{field_name}[1]")
            assert a is not None and b is not None
            return [a, b]
        raise ValueError(f"{field_name} 必须是 [col, row] 列表或 'col,row' 字符串")
    if isinstance(value, (list, tuple)) and len(value) == 2:
        a = _as_int(value[0], field_name=f"{field_name}[0]")
        b = _as_int(value[1], field_name=f"{field_name}[1]")
        assert a is not None and b is not None
        return [a, b]
    raise ValueError(f"{field_name} 必须是 2 个整数的坐标对")


def _normalize_raid(value: Any) -> str:
    if value is None:
        return "normal"
    if isinstance(value, int) and not isinstance(value, bool):
        if value in _RAID_INT_MAP:
            return _RAID_INT_MAP[value]
        raise ValueError(f"无效的 raid 难度值：{value!r}")
    text = str(value).strip().lower()
    if text in ("0", "normal"):
        return "normal"
    if text in ("1", "raid", "hard"):
        return "raid"
    if text in ("2", "both"):
        return "both"
    raise ValueError(f"无效的 raid 难度值：{value!r}（仅支持 normal/raid/both）")


class ToolRegistry:
    """OpenAI function-calling schema registry and typed dispatcher."""

    def __init__(
        self,
        *,
        ui_toolkit: Any,
        battle_engine: Any,
        maa_toolkit: Any,
        gamedata: Any,
        memory: MemoryStoreProtocol,
        guard: SafetyGuardProtocol,
        skills_dir: Path | str,
        allow_stage_replay: Callable[[], bool] | bool = False,
        secrets_provider: Callable[[], tuple[str, ...]] | None = None,
        fast_skills: Any | None = None,
        mission_enqueuer: Any | None = None,
    ) -> None:
        self.ui_toolkit = ui_toolkit
        self.battle_engine = battle_engine
        self.maa_toolkit = maa_toolkit
        self.gamedata = gamedata
        self.memory = memory
        self.guard = guard
        self.skills_dir = Path(skills_dir).resolve()
        self._allow_stage_replay = allow_stage_replay
        self._secrets_provider = secrets_provider
        self.fast_skills = fast_skills
        self.mission_enqueuer = mission_enqueuer

    def _stage_replay_allowed(self) -> bool:
        return bool(self._allow_stage_replay()) if callable(self._allow_stage_replay) else bool(self._allow_stage_replay)

    def _redact(self, text: str) -> str:
        secrets = self._secrets_provider() if self._secrets_provider is not None else ()
        return redact_credentials(text, secrets=secrets)

    def list_skills(self) -> list[dict[str, str]]:
        if not self.skills_dir.is_dir():
            return []
        items: list[dict[str, str]] = []
        for path in sorted(self.skills_dir.glob("*.md")):
            if path.is_symlink() or not path.is_file():
                continue
            resolved = path.resolve()
            if not resolved.is_relative_to(self.skills_dir):
                continue
            try:
                content = resolved.read_text(encoding="utf-8-sig")
            except OSError:
                continue
            lines = [line.strip() for line in content.splitlines() if line.strip()]
            title = lines[0].lstrip("# ").strip() if lines else resolved.stem
            summary = lines[1] if len(lines) > 1 and not lines[1].startswith("#") else title
            items.append({"name": resolved.stem, "title": title, "summary": summary[:90]})
        return items

    def _load_skill(self, name: str) -> ToolResult:
        if not isinstance(name, str):
            return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="技能名称必须是字符串")
        cleaned = name.strip()
        if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned or not _SKILL_NAME_RE.fullmatch(cleaned):
            return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error=f"非法技能名称：{name!r}")

        filename = cleaned if cleaned.endswith(".md") else f"{cleaned}.md"
        candidate = (self.skills_dir / filename).resolve()
        if not candidate.is_relative_to(self.skills_dir) or candidate.is_symlink() or not candidate.is_file():
            return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error=f"未找到技能文档：{cleaned}")

        try:
            content = candidate.read_text(encoding="utf-8-sig")
        except OSError as exc:
            return ToolResult(ok=False, code=ErrorCode.INTERNAL_ERROR, error=f"读取技能失败：{exc}")
        return ToolResult(ok=True, code=ErrorCode.OK, data={"name": candidate.stem, "filename": candidate.name, "content": content})

    def openai_tools(self, mode: Literal["strategic", "rescue", "full"] = "full") -> list[dict[str, Any]]:
        tile_schema = {
            "type": "array",
            "items": {"type": "integer"},
            "minItems": 2,
            "maxItems": 2,
            "description": "目标格子坐标 [col, row]",
        }
        tools = [
            _fn_tool(
                "ui_observe",
                "截屏并识别当前界面（并行 OCR + OmniParser 图标 + 聚光灯/弹窗检测），返回带编号标注图与文本。",
                {
                    "mode": {"type": "string", "enum": ["fast", "full"], "default": "full"},
                    "draw_grid": {"type": "boolean", "default": True},
                },
            ),
            _fn_tool(
                "ui_act",
                "执行界面操作并核验变化。凡是画面中存在 [id] 编号的控件，优先使用 click_mark(mark_id)；仅当目标按钮或地图节点无编号时，才使用 1280×720 像素坐标 tap(x,y)/double_tap(x,y)/drag/swipe(x1,y1,x2,y2,duration_ms)，另支持 back、wait(seconds)、input_text(text, clear?, press_enter?)（ADB input_text 仅支持 ASCII 英文/数字/#）。",
                {
                    "actions": {"type": "array", "items": {"type": "object"}, "minItems": 1},
                    "mode": {"type": "string", "enum": ["fast", "full"], "default": "full"},
                    "draw_grid": {"type": "boolean", "default": True},
                },
                required=["actions"],
            ),
            _fn_tool(
                "battle_observe",
                "观察战斗态势（费用/生命/剩余敌人、手牌、双相机可部署格子与弹窗/教学聚光灯遮挡）。",
                {"stage_code": {"type": "string"}, "auto_pause": {"type": "boolean", "default": True}},
                required=["stage_code"],
            ),
            _fn_tool(
                "battle_deploy",
                "双相机 view[1] 拖拽部署干员并划定朝向，执行后物理核验是否真实落地。",
                {
                    "stage_code": {"type": "string"},
                    "tile": tile_schema,
                    "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
                    "card_slot": {"type": "string", "default": ""},
                    "card_xy": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                    "operator_name": {"type": "string", "default": ""},
                },
                required=["stage_code", "tile", "direction"],
            ),
            _fn_tool("battle_skill", "选中已部署干员或地图可激活装置（如震撼装置、侦测器）开启主动技能并核验。", {"stage_code": {"type": "string"}, "tile": tile_schema}, required=["stage_code", "tile"]),
            _fn_tool("battle_retreat", "撤退指定格子干员并核验。", {"stage_code": {"type": "string"}, "tile": tile_schema}, required=["stage_code", "tile"]),
            _fn_tool(
                "battle_wait",
                (
                    "取消暂停并超快轮询战斗 HUD（自动开启 2X 倍速，并默认 auto_skill=true 在监测到已部署干员技能就绪时自动释放）。"
                    "布阵期用 until_dp 等费（max_seconds<=30）；"
                    "阵型摆完挂机收尾时请直接传 until_end=true（max_seconds=120~180），一路盯到结算、"
                    "弹窗/剧情中断、漏怪掉血或干员减员才暂停返回，不要反复短等查岗。"
                ),
                {
                    "stage_code": {"type": "string"},
                    "until_dp": {"type": "integer"},
                    "max_seconds": {"type": "number", "default": 8.0},
                    "auto_pause": {"type": "boolean", "default": True},
                    "until_end": {"type": "boolean", "default": False},
                    "ensure_2x": {"type": "boolean", "default": True},
                    "auto_skill": {"type": "boolean", "default": True},
                },
                required=["stage_code"],
            ),
            _fn_tool("battle_export_copilot", "将已核验部署序列导出为本地 MAA Copilot JSON（仅 3★ 胜利且有真实部署时可用）。", {"stage_code": {"type": "string"}, "name": {"type": "string", "default": "autosave"}}, required=["stage_code"]),
            _fn_tool(
                "maa_daily",
                "使用 MAA 确定性执行日常模块（startup/recruit/infrast/mall/fight/annihilation/award/depot/closedown）。",
                {
                    "modules": {"type": "array", "items": {"type": "string", "enum": list(_VALID_DAILY_MODULES)}, "minItems": 1},
                    "fight_stage": {"type": "string", "default": ""},
                    "drones": {"type": "string", "default": "_NotUse"},
                    "expiring_medicine": {"type": "integer", "default": 0},
                    "medicine": {"type": "integer", "default": 0},
                },
                required=["modules"],
            ),
            _fn_tool("maa_scan_box", "使用 MAA 扫描干员列表并持久化干员 Box。", {}),
            _fn_tool("maa_scan_depot", "使用 MAA 扫描仓库材料库存。", {}),
            _fn_tool(
                "maa_copilot",
                (
                    "执行 MAA 抄作业（含 prts://<id>）。默认 auto_navigate=true 且 formation=true，支持自动导航进入普通主线/资源关卡并自动编队（"
                    "若遇 TR-* 教学关或自动寻路失败找不到右下角「开始行动」时，可先调用 maa_navigate 或 ui_act 点进目标关卡详情页）。"
                    "已 3★ 主线默认禁止重打。"
                ),
                {
                    "target": {"type": "string"},
                    "formation": {"type": "boolean", "default": True},
                    "support_usage": {"type": "integer", "default": 0},
                    "raid": {"type": "string", "enum": ["normal", "raid", "both"], "default": "normal"},
                    "loop_times": {"type": "integer", "default": 1},
                    "force_replay": {"type": "boolean", "default": False},
                    "auto_navigate": {"type": "boolean", "default": True},
                },
                required=["target"],
            ),
            _fn_tool(
                "maa_run_plan",
                (
                    "【DeepSeek 决策 → MAA 全自动执行】将你的战术部署/技能/撤退计划直接编成标准 MAA Copilot JSON 并交给 MAA 确定性完成（"
                    "包含等费拖拽部署、自动开技能 SkillDaemon、自动跳过战中剧情）。教学关（如 TR-7）或无 PRTS 现成作业时优先用它，"
                    "预设编队关会自动关闭自动编队（formation=false）。"
                ),
                {
                    "stage_code": {"type": "string"},
                    "actions": {
                        "type": "array",
                        "items": {"type": "object"},
                        "minItems": 1,
                        "description": "动作列表，如 [{'type':'Deploy','name':'蛇屠箱','location':[2,3],'direction':'right'},{'type':'SkillDaemon'}]",
                    },
                    "opers": {"type": "array", "items": {"type": "object"}},
                    "formation": {"type": "boolean"},
                    "auto_skill_daemon": {"type": "boolean", "default": True},
                    "auto_navigate": {"type": "boolean", "default": True},
                    "force_replay": {"type": "boolean", "default": False},
                    "name": {"type": "string", "default": "llm_plan"},
                },
                required=["stage_code", "actions"],
            ),
            _fn_tool(
                "maa_auto_battle",
                (
                    "【本地 <5ms 零 Token 自动排阵 + MAA 闭环通关】根据当前干员 Box 与关卡路径自动生成 3 套阵型变体"
                    "（A 标准口袋防线 / B 速费防漏前压 / C 重装双奶法伤）并交由 MAA 自动编队、下人与开技能通关。"
                    "若某套失败会根据击杀占比自动切换下一套变体重试，通关后自动入库永久复用；教学关 (`TR-*`) 或无适配低练 PRTS 作业时优先调用！"
                ),
                {
                    "stage_code": {"type": "string"},
                    "max_attempts": {"type": "integer", "default": 2},
                    "preferred_variant": {
                        "type": "string",
                        "enum": ["", "variant_a_pocket", "variant_b_early_rush", "variant_c_heavy_defense"],
                        "default": "",
                    },
                    "auto_navigate": {"type": "boolean", "default": True},
                    "force_replay": {"type": "boolean", "default": False},
                },
                required=["stage_code"],
            ),
            _fn_tool(
                "maa_navigate",
                (
                    "确定性直达游戏内核心页面、上次作战页、主线章节、主线关卡或当期活动/资源关（1~3秒完成，无需消耗大模型翻页识图；游戏内切页/找关一律优先用它）。"
                    "注意：仅在明日方舟游戏已在前台运行后使用；若当前还在安卓桌面游戏未启动，请先调 maa_daily(modules=[\"startup\"]) 唤起游戏。"
                    "target='last_battle' 可直达当前进度/上次作战关；target='episode' 时配 episode(0~17)；"
                    "target='stage' 时配 stage 关卡代号（如 'TR-7'、'0-10'、'LS-5'、'OS-7'）。"
                ),
                {
                    "target": {
                        "type": "string",
                        "enum": [
                            "home",
                            "terminal",
                            "operators",
                            "infrast",
                            "recruit",
                            "depot",
                            "mission",
                            "last_battle",
                            "episode",
                            "stage",
                        ],
                    },
                    "episode": {"type": "integer"},
                    "stage": {"type": "string", "default": ""},
                },
                required=["target"],
            ),
            _fn_tool(
                "maa_train_operator",
                "调用 MAA 原生 OperProgress 确定性自动培养干员（精英化精一/精二、常规技能升级 2~7 级、专精 1~3 级；执行前先看 Box 与资源）。",
                {
                    "operator_name": {"type": "string"},
                    "target_elite": {"type": "integer", "enum": [1, 2]},
                    "target_skill_level": {"type": "integer"},
                    "skill_mastery": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3},
                    "role": {"type": "string", "default": ""},
                },
                required=["operator_name"],
            ),
            _fn_tool(
                "maa_utility",
                (
                    "调用 MAA 内置确定性小工具：一键升潜能(raise_potential)、加工站合成(synthesize_materials)、"
                    "绿/黄/红票商店采购(green_ticket_store/yellow_ticket_store/red_ticket_store)、"
                    "基建访友(visit_friends)、收邮件(collect_mail)、线索收尾(clue_exchange)、"
                    "限时活动签到/采矿/合成玉/免费公招/特惠领奖(sign_in_event/mining_event/orundum_event/free_recruit_event/special_access_event)、"
                    "切默认主题(switch_theme)、授权后自动寻访(gacha_once/gacha_ten)或当期活动小游戏(minigame)。"
                ),
                {
                    "action": {
                        "type": "string",
                        "enum": [
                            "raise_potential",
                            "synthesize_materials",
                            "green_ticket_store",
                            "yellow_ticket_store",
                            "red_ticket_store",
                            "visit_friends",
                            "collect_mail",
                            "clue_exchange",
                            "sign_in_event",
                            "mining_event",
                            "orundum_event",
                            "free_recruit_event",
                            "special_access_event",
                            "switch_theme",
                            "gacha_once",
                            "gacha_ten",
                            "minigame",
                        ],
                    },
                    "theme": {"type": "string", "default": "默认"},
                    "custom_task": {"type": "string", "default": ""},
                },
                required=["action"],
            ),
            _fn_tool(
                "maa_special_copilot",
                "调用 MAA 原生 ParadoxCopilot（干员悖论模拟抄作业）或 SSSCopilot（保全派驻自动抄作业），支持 prts://<id> 与本地 JSON。",
                {
                    "mode": {"type": "string", "enum": ["paradox", "sss"]},
                    "target": {"type": "string"},
                    "loop_times": {"type": "integer", "default": 1},
                },
                required=["mode", "target"],
            ),
            _fn_tool(
                "maa_endgame",
                (
                    "调用 MAA 原生中后期长线模式：roguelike（集成战略自动刷分/投源石锭，支持 Phantom/Mizuki/Sami/Sarkaz/JieGarden/BlackFlow）、"
                    "stronghold（卫戍协议极速模拟刷角标）、reclamation（生息演算自动刷资源）。"
                ),
                {
                    "mode": {"type": "string", "enum": ["roguelike", "stronghold", "reclamation"]},
                    "theme": {"type": "string", "default": ""},
                    "sub_mode": {"type": "integer", "default": 0},
                    "starts_count": {"type": "integer", "default": 1},
                    "squad": {"type": "string", "default": "指挥分队"},
                    "roles": {"type": "string", "default": "取长补短"},
                    "core_char": {"type": "string", "default": ""},
                    "difficulty": {"type": "integer", "default": 0},
                    "investment_enabled": {"type": "boolean", "default": True},
                    "stop_when_investment_full": {"type": "boolean", "default": False},
                    "tool_to_craft": {"type": "string", "default": "荧光棒"},
                    "increment_mode": {"type": "integer", "default": 0},
                    "num_craft_batches": {"type": "integer", "default": 16},
                },
                required=["mode"],
            ),
            _fn_tool(
                "maa_activity",
                "查询当前生效中的 SideStory 复刻/活动关、当期开放小游戏 task_name 与可直达活动关数量（只读，不占设备锁）。",
                {},
            ),
            _fn_tool(
                "prts_search",
                (
                    "检索关卡 PRTS 作业（支持 mode='normal' 普通关、'paradox' 悖论模拟、'sss' 保全派驻）。"
                    "普通关会结合当前 Box 的干员、精英阶段与等级进行实战适配度评分与助战校验"
                    "（精0低练期自动优先推荐 0 缺人、人数更多的低练作业并标出高练/近期失败警告）。"
                ),
                {
                    "stage": {"type": "string"},
                    "limit": {"type": "integer", "default": 6},
                    "mode": {"type": "string", "enum": ["normal", "paradox", "sss"], "default": "normal"},
                },
                required=["stage"],
            ),
            _fn_tool("game_lookup", "查询离线数据库：operator / stage / enemy。查 stage 时返回精确可部署格位坐标（melee_tile_coords/ranged_tile_coords/start_tiles/end_tiles），可直接用于 maa_run_plan 制定部署与技能计划，无需手动进图踩点。", {"kind": {"type": "string", "enum": ["operator", "stage", "enemy"]}, "query": {"type": "string"}}, required=["kind", "query"]),
            _fn_tool("load_skill", "读取本地运维与战术技能文档。", {"name": {"type": "string"}}, required=["name"]),
            _fn_tool("save_lesson", "记录可复用实战经验或战败复盘到持久记忆。仅记录经核实的关卡/阵容/战术事实，切勿把单次操作失误臆测为引擎限制写入记忆。", {"lesson": {"type": "string"}, "stage": {"type": "string", "default": ""}, "topic": {"type": "string", "default": ""}}, required=["lesson"]),
            _fn_tool(
                "update_account_state",
                "更新账号快照（主线进度、等级、理智、龙门币、合成玉）或登记通关星级。",
                {
                    "current_main_stage": {"type": "string"},
                    "doctor_level": {"type": "integer"},
                    "sanity_cur": {"type": "integer"},
                    "sanity_max": {"type": "integer"},
                    "lmd": {"type": "integer"},
                    "orundum": {"type": "integer"},
                    "originite": {"type": "integer"},
                    "cleared_stage": {"type": "string"},
                    "stars": {"type": "integer", "default": 3},
                },
            ),
            _fn_tool(
                "finish_cycle",
                "结束本轮并向博士自然汇报。summary 须用 1~3 句口语化中文（禁止 Markdown/表格/堆栈），默认 sleep_minutes=0。",
                {
                    "summary": {"type": "string"},
                    "outcome": {"type": "string", "enum": sorted(_VALID_OUTCOMES), "default": "progress"},
                    "sleep_minutes": {"type": "integer", "default": 0},
                    "needs_user": {"type": "boolean", "default": False},
                },
                required=["summary"],
            ),
        ]
        if mode == "strategic":
            strategic_queue_tools = [
                _fn_tool(
                    "enqueue_push_stages",
                    "将一组顺序推进的主线/活动关卡压入 NAS 本地 0-Token 执行队列，由本地编排器依次通过 MAA 与自动排阵推图（支持 support_mode='prefer'|'auto'|'off' 借好友助战破局）。",
                    {
                        "stages": {"type": "array", "items": {"type": "string"}},
                        "stop_on_failure": {"type": "boolean", "default": True},
                        "allow_auto_planner": {"type": "boolean", "default": True},
                        "support_mode": {"type": "string", "enum": ["auto", "prefer", "off"], "default": "auto"},
                    },
                    required=["stages"],
                ),
                _fn_tool(
                    "enqueue_account_action",
                    "下发单步确定性账号运营动作至 NAS 本地执行队列（scan_depot/scan_box/gacha_ten/gacha_once/raise_potential/collect_mail）。",
                    {
                        "action": {
                            "type": "string",
                            "enum": ["scan_depot", "scan_box", "gacha_ten", "gacha_once", "raise_potential", "collect_mail"],
                        }
                    },
                    required=["action"],
                ),
                _fn_tool(
                    "enqueue_raise_operators",
                    "批量下发干员培养任务至 NAS 本地执行队列（支持 target_level 喂录像带升级、target_elite 精英化、target_skill_level 技能升级）。",
                    {
                        "targets": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "operator_name": {"type": "string"},
                                    "target_level": {"type": "integer"},
                                    "target_elite": {"type": "integer"},
                                    "target_skill_level": {"type": "integer"},
                                },
                                "required": ["operator_name"],
                            },
                        }
                    },
                    required=["targets"],
                ),
                _fn_tool(
                    "enqueue_daily_routine",
                    (
                        "下发日常清剿/基建收菜/公招/指定资源关连续刷取任务至 NAS 本地执行队列。"
                        "modules 仅支持以下标准模块（含邮件/免费公招/签到→award，访友/信用商店→mall，基建/线索→infrast）："
                        "startup, award, mall, recruit, infrast, fight, annihilation。"
                    ),
                    {
                        "modules": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": ["startup", "award", "mall", "recruit", "infrast", "fight", "annihilation"],
                            },
                            "description": "标准 MAA 日常模块列表：startup/award/mall/recruit/infrast/fight/annihilation",
                        },
                        "fight_stage": {"type": "string", "default": ""},
                        "repeat": {"type": "integer", "default": 1},
                        "drones": {"type": "string", "default": "_NotUse"},
                    },
                    required=["modules"],
                ),
                _fn_tool(
                    "enter_rescue_mode",
                    "当战略模式需要亲眼查看游戏画面以解围未知界面、强教学聚光灯关或回答视觉提问时，请求切换至 Rescue Mode（带截图+全量手操工具）。",
                    {"reason": {"type": "string"}},
                    required=["reason"],
                ),
            ]
            filtered = [t for t in tools if t["function"]["name"] in _STRATEGIC_DIRECT_NAMES]
            return strategic_queue_tools + filtered

        if self.fast_skills is not None:
            tools.extend(
                [
                    _fn_tool(
                        "fast_squad_fill",
                        "在编队准备页 SQUAD_PREP 一键切换快捷编队多选模式，本地 0 Token 批量选中最多 12 名干员并确认返回（自动跳过已选中干员防误取消）。",
                        {
                            "operator_names": {"type": "array", "items": {"type": "string"}},
                            "clear_first": {"type": "boolean", "default": False},
                        },
                        required=["operator_names"],
                    ),
                    _fn_tool(
                        "fast_levelup_operator",
                        "本地 0 Token 自动导航并喂作战记录将指定干员升级至 target_level（严禁消耗源石；遇精英上限返回 elite_cap_reached 建议改调 maa_train_operator）。",
                        {
                            "operator_name": {"type": "string"},
                            "target_level": {"type": "integer"},
                            "dry_run": {"type": "boolean", "default": False},
                        },
                        required=["operator_name", "target_level"],
                    ),
                ]
            )
        return tools

    def dispatch(self, name: str, arguments: dict[str, Any] | str | None = None) -> ToolResult:
        t0 = time.perf_counter()
        raw_name = str(name or "").strip()
        canonical = _LEGACY_ALIASES.get(raw_name, raw_name)

        if arguments is None:
            args: dict[str, Any] = {}
        elif isinstance(arguments, str):
            text = arguments.strip()
            if not text:
                args = {}
            else:
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError as exc:
                    return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error=f"工具参数 JSON 解析失败：{exc}", latency_ms=int(round((time.perf_counter() - t0) * 1000)))
                if not isinstance(parsed, dict):
                    return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="工具参数必须是 JSON 对象", latency_ms=int(round((time.perf_counter() - t0) * 1000)))
                args = parsed
        elif isinstance(arguments, dict):
            args = dict(arguments)
        else:
            return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="工具参数必须是字典或 JSON 字符串", latency_ms=int(round((time.perf_counter() - t0) * 1000)))

        if raw_name == "act_ui" and "actions" not in args and "steps" in args:
            args["actions"] = args.pop("steps")

        if canonical in _MUTATING_TOOLS and self.guard.is_halted():
            reason = self.guard.status().halt_reason or "安全保护触发停机"
            return ToolResult(ok=False, code=ErrorCode.GUARD_HALTED, error=f"安全闸门已停机：{reason}", latency_ms=int(round((time.perf_counter() - t0) * 1000)))

        try:
            result = self._execute(canonical, args, raw_name=raw_name)
        except ValueError as exc:
            return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error=self._redact(str(exc)), latency_ms=int(round((time.perf_counter() - t0) * 1000)))
        except Exception as exc:
            return ToolResult(ok=False, code=ErrorCode.INTERNAL_ERROR, error=self._redact(f"工具 {canonical} 执行异常：{exc}"), latency_ms=int(round((time.perf_counter() - t0) * 1000)))

        return _coerce_tool_result(result, int(round((time.perf_counter() - t0) * 1000)))

    def _execute(self, name: str, args: dict[str, Any], *, raw_name: str) -> Any:
        if name == "ui_observe":
            mode = str(args.get("mode") or "full")
            mode = mode if mode in ("fast", "full") else "full"
            return self.ui_toolkit.ui_observe(mode=mode, draw_grid=bool(args.get("draw_grid", True)))

        if name == "ui_act":
            actions = args.get("actions")
            if not isinstance(actions, list) or not actions:
                raise ValueError("ui_act 需要非空 actions 动作列表")
            mode = str(args.get("mode") or "full")
            mode = mode if mode in ("fast", "full") else "full"
            return self.ui_toolkit.ui_act(actions=actions, mode=mode, draw_grid=bool(args.get("draw_grid", True)))

        if name == "battle_observe":
            stage_code = str(args.get("stage_code") or "").strip()
            return self.battle_engine.battle_observe(stage_code=stage_code, auto_pause=bool(args.get("auto_pause", True)))

        if name == "battle_deploy":
            stage_code = str(args.get("stage_code") or "").strip()
            if not stage_code:
                raise ValueError("battle_deploy 需要 stage_code")
            tile = _as_int_pair(args.get("tile"), field_name="tile")
            direction = str(args.get("direction") or "").strip().lower()
            if direction not in _VALID_DIRECTIONS:
                raise ValueError(f"battle_deploy 朝向无效：{direction!r}")
            card_xy = _as_int_pair(args["card_xy"], field_name="card_xy") if args.get("card_xy") is not None else None
            return self.battle_engine.battle_deploy(
                stage_code=stage_code,
                card_slot=str(args.get("card_slot") or "").strip(),
                card_xy=card_xy,
                tile=tile,
                direction=direction,
                operator_name=str(args.get("operator_name") or "").strip(),
            )

        if name in ("battle_skill", "battle_retreat"):
            stage_code = str(args.get("stage_code") or "").strip()
            if not stage_code:
                raise ValueError(f"{name} 需要 stage_code")
            tile = _as_int_pair(args.get("tile"), field_name="tile")
            fn = self.battle_engine.battle_skill if name == "battle_skill" else self.battle_engine.battle_retreat
            return fn(stage_code=stage_code, tile=tile)

        if name == "battle_wait":
            stage_code = str(args.get("stage_code") or "").strip()
            until_dp = _as_int(args.get("until_dp"), field_name="until_dp", default=None)
            until_end = bool(args.get("until_end", False))
            ensure_2x = bool(args.get("ensure_2x", True))
            auto_skill = bool(args.get("auto_skill", True))
            default_max = 120.0 if until_end else 8.0
            raw_max = args.get("max_seconds")
            max_seconds = max(0.5, min(180.0, float(default_max if raw_max is None else raw_max)))
            wait_kwargs: dict[str, Any] = {
                "stage_code": stage_code,
                "until_dp": until_dp,
                "max_seconds": max_seconds,
                "auto_pause": bool(args.get("auto_pause", True)),
                "until_end": until_end,
                "ensure_2x": ensure_2x,
            }
            try:
                sig = inspect.signature(self.battle_engine.battle_wait)
                if "auto_skill" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    wait_kwargs["auto_skill"] = auto_skill
            except (TypeError, ValueError):
                wait_kwargs["auto_skill"] = auto_skill
            return self.battle_engine.battle_wait(**wait_kwargs)

        if name == "battle_export_copilot":
            stage_code = str(args.get("stage_code") or "").strip()
            if not stage_code:
                raise ValueError("battle_export_copilot 需要 stage_code")
            return self.battle_engine.battle_export_copilot(stage_code=stage_code, name=str(args.get("name") or "autosave").strip())

        if name == "maa_daily":
            raw_modules = args.get("modules")
            fight_stage = str(args.get("fight_stage") or "").strip()
            if raw_modules is None and fight_stage:
                modules = ["fight"]
            elif isinstance(raw_modules, list) and raw_modules:
                modules = [str(m).strip().lower() for m in raw_modules if str(m).strip()]
            else:
                raise ValueError(f"maa_daily 需要非空 modules 列表（可选：{', '.join(_VALID_DAILY_MODULES)}）")
            drones = str(args.get("drones") or "_NotUse").strip() or "_NotUse"
            exp_med = _as_int(args.get("expiring_medicine"), field_name="expiring_medicine", default=0) or 0
            med = _as_int(args.get("medicine"), field_name="medicine", default=0) or 0
            return self.maa_toolkit.maa_daily(
                modules=modules, fight_stage=fight_stage, drones=drones, expiring_medicine=exp_med, medicine=med
            )

        if name == "maa_scan_box":
            return self.maa_toolkit.maa_scan_box()

        if name == "maa_scan_depot":
            return self.maa_toolkit.maa_scan_depot()

        if name == "maa_copilot":
            target = str(args.get("target") or "").strip()
            if not target:
                raise ValueError("maa_copilot 需要非空 target")
            raw_formation = args.get("formation")
            formation = True if raw_formation is None else bool(raw_formation)
            raw_auto_nav = args.get("auto_navigate")
            auto_nav = True if raw_auto_nav is None else bool(raw_auto_nav)
            return self.maa_toolkit.maa_copilot(
                target=target,
                formation=formation,
                support_usage=_as_int(args.get("support_usage"), field_name="support_usage", default=0) or 0,
                raid=_normalize_raid(args.get("raid", "normal")),
                loop_times=max(1, _as_int(args.get("loop_times"), field_name="loop_times", default=1) or 1),
                force_replay=bool(args.get("force_replay", False) or self._stage_replay_allowed()),
                auto_navigate=auto_nav,
            )

        if name == "maa_run_plan":
            stage_code = str(args.get("stage_code") or "").strip()
            actions = args.get("actions")
            if not stage_code:
                raise ValueError("maa_run_plan 需要 stage_code")
            if not isinstance(actions, list) or not actions:
                raise ValueError("maa_run_plan 需要非空 actions 列表")
            raw_opers = args.get("opers")
            raw_formation = args.get("formation")
            raw_auto_sd = args.get("auto_skill_daemon")
            raw_auto_nav = args.get("auto_navigate")
            return self.maa_toolkit.maa_run_plan(
                stage_code=stage_code,
                actions=actions,
                opers=raw_opers if isinstance(raw_opers, list) else None,
                formation=None if raw_formation is None else bool(raw_formation),
                auto_skill_daemon=True if raw_auto_sd is None else bool(raw_auto_sd),
                auto_navigate=True if raw_auto_nav is None else bool(raw_auto_nav),
                force_replay=bool(args.get("force_replay", False) or self._stage_replay_allowed()),
                name=str(args.get("name") or "llm_plan").strip() or "llm_plan",
            )

        if name == "maa_auto_battle":
            stage_code = str(args.get("stage_code") or "").strip()
            if not stage_code:
                raise ValueError("maa_auto_battle 需要 stage_code")
            max_attempts = _as_int(args.get("max_attempts"), field_name="max_attempts", default=2) or 2
            preferred_variant = str(args.get("preferred_variant") or "").strip()
            raw_auto_nav = args.get("auto_navigate")
            auto_nav = True if raw_auto_nav is None else bool(raw_auto_nav)
            return self.maa_toolkit.maa_auto_battle(
                stage_code=stage_code,
                max_attempts=max(1, min(3, max_attempts)),
                preferred_variant=preferred_variant,
                auto_navigate=auto_nav,
                force_replay=bool(args.get("force_replay", False) or self._stage_replay_allowed()),
            )

        if name == "maa_navigate":
            target = str(args.get("target") or "").strip().lower()
            if not target:
                raise ValueError("maa_navigate 需要 target")
            episode = _as_int(args.get("episode"), field_name="episode", default=None)
            stage = str(args.get("stage") or "").strip()
            return self.maa_toolkit.maa_navigate(target=target, episode=episode, stage=stage)

        if name == "maa_train_operator":
            operator_name = str(args.get("operator_name") or "").strip()
            if not operator_name:
                raise ValueError("maa_train_operator 需要 operator_name")
            target_elite = _as_int(args.get("target_elite"), field_name="target_elite", default=None)
            target_skill_level = _as_int(args.get("target_skill_level"), field_name="target_skill_level", default=None)
            raw_mastery = args.get("skill_mastery")
            skill_mastery: list[int] | None = None
            if raw_mastery is not None:
                if not isinstance(raw_mastery, list) or len(raw_mastery) != 3:
                    raise ValueError("skill_mastery 必须是包含 3 个整数的列表")
                skill_mastery = [_as_int(v, field_name=f"skill_mastery[{idx}]") or 0 for idx, v in enumerate(raw_mastery)]
            return self.maa_toolkit.maa_train_operator(
                operator_name=operator_name,
                target_elite=target_elite,
                target_skill_level=target_skill_level,
                skill_mastery=skill_mastery,
                role=str(args.get("role") or "").strip(),
            )

        if name == "maa_utility":
            return self.maa_toolkit.maa_utility(
                action=str(args.get("action") or "").strip(),
                theme=str(args.get("theme") or "默认").strip() or "默认",
                custom_task=str(args.get("custom_task") or "").strip(),
            )

        if name == "maa_special_copilot":
            return self.maa_toolkit.maa_special_copilot(
                mode=str(args.get("mode") or "").strip(),
                target=str(args.get("target") or "").strip(),
                loop_times=max(1, _as_int(args.get("loop_times"), field_name="loop_times", default=1) or 1),
            )

        if name == "maa_endgame":
            raw_inv = args.get("investment_enabled")
            inv_enabled = True if raw_inv is None else bool(raw_inv)
            return self.maa_toolkit.maa_endgame(
                mode=str(args.get("mode") or "").strip(),
                theme=str(args.get("theme") or "").strip(),
                sub_mode=_as_int(args.get("sub_mode"), field_name="sub_mode", default=0) or 0,
                starts_count=max(1, _as_int(args.get("starts_count"), field_name="starts_count", default=1) or 1),
                squad=str(args.get("squad") or "指挥分队").strip() or "指挥分队",
                roles=str(args.get("roles") or "取长补短").strip() or "取长补短",
                core_char=str(args.get("core_char") or "").strip(),
                difficulty=_as_int(args.get("difficulty"), field_name="difficulty", default=0) or 0,
                investment_enabled=inv_enabled,
                stop_when_investment_full=bool(args.get("stop_when_investment_full", False)),
                tool_to_craft=str(args.get("tool_to_craft") or "荧光棒").strip() or "荧光棒",
                increment_mode=_as_int(args.get("increment_mode"), field_name="increment_mode", default=0) or 0,
                num_craft_batches=max(1, _as_int(args.get("num_craft_batches"), field_name="num_craft_batches", default=16) or 16),
            )

        if name == "fast_squad_fill":
            if self.fast_skills is None:
                return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="fast_skills 未初始化，无法执行 fast_squad_fill")
            operator_names = args.get("operator_names")
            if not isinstance(operator_names, list) or not operator_names:
                raise ValueError("fast_squad_fill 需要非空 operator_names 列表")
            return self.fast_skills.fast_squad_fill(
                operator_names=operator_names,
                clear_first=bool(args.get("clear_first", False)),
            )

        if name == "fast_levelup_operator":
            if self.fast_skills is None:
                return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="fast_skills 未初始化，无法执行 fast_levelup_operator")
            operator_name = str(args.get("operator_name") or "").strip()
            if not operator_name:
                raise ValueError("fast_levelup_operator 需要非空 operator_name")
            target_level = _as_int(args.get("target_level"), field_name="target_level")
            if target_level is None:
                raise ValueError("fast_levelup_operator 需要 target_level")
            return self.fast_skills.fast_levelup_operator(
                operator_name=operator_name,
                target_level=target_level,
                dry_run=bool(args.get("dry_run", False)),
            )

        if name == "enqueue_push_stages":
            if self.mission_enqueuer is None:
                return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="mission_enqueuer 未初始化")
            stages = args.get("stages")
            if not isinstance(stages, list) or not stages:
                raise ValueError("enqueue_push_stages 需要非空 stages 列表")
            push_kwargs: dict[str, Any] = {
                "stages": stages,
                "stop_on_failure": bool(args.get("stop_on_failure", True)),
                "allow_auto_planner": bool(args.get("allow_auto_planner", True)),
            }
            if "support_mode" in args and args["support_mode"] is not None:
                push_kwargs["support_mode"] = str(args["support_mode"]).strip().lower() or "auto"
            return self.mission_enqueuer.enqueue_push_stages(**push_kwargs)

        if name == "enqueue_account_action":
            if self.mission_enqueuer is None:
                return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="mission_enqueuer 未初始化")
            action = str(args.get("action") or "").strip().lower()
            if not action:
                raise ValueError("enqueue_account_action 需要非空 action")
            return self.mission_enqueuer.enqueue_account_action(action=action)

        if name == "enqueue_raise_operators":
            if self.mission_enqueuer is None:
                return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="mission_enqueuer 未初始化")
            targets = args.get("targets")
            if not isinstance(targets, list) or not targets:
                raise ValueError("enqueue_raise_operators 需要非空 targets 列表")
            return self.mission_enqueuer.enqueue_raise_operators(targets=targets)

        if name == "enqueue_daily_routine":
            if self.mission_enqueuer is None:
                return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error="mission_enqueuer 未初始化")
            raw_modules = args.get("modules")
            modules = [str(m) for m in raw_modules] if isinstance(raw_modules, list) else []
            return self.mission_enqueuer.enqueue_daily_routine(
                modules=modules,
                fight_stage=str(args.get("fight_stage") or "").strip(),
                repeat=max(1, _as_int(args.get("repeat"), field_name="repeat", default=1) or 1),
                drones=str(args.get("drones") or "_NotUse").strip() or "_NotUse",
            )

        if name == "enter_rescue_mode":
            clean_reason = str(args.get("reason") or "").strip() or "战略大脑主动申请视觉查看界面"
            return ToolResult(
                ok=True,
                code=ErrorCode.OK,
                data={"enter_rescue_mode": True, "reason": clean_reason},
            )

        if name == "maa_activity":
            return self.maa_toolkit.maa_activity()

        if name == "prts_search":
            stage = str(args.get("stage") or "").strip()
            search_mode = str(args.get("mode") or "normal").strip().lower() or "normal"
            if not stage and search_mode != "sss":
                raise ValueError("prts_search 需要 stage 关卡代号")
            limit = max(1, min(20, _as_int(args.get("limit"), field_name="limit", default=6) or 6))
            search_kwargs: dict[str, Any] = {"stage": stage or "all", "limit": limit}
            try:
                sig = inspect.signature(self.maa_toolkit.prts_search)
                if "mode" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    search_kwargs["mode"] = search_mode
                else:
                    search_kwargs["stage"] = stage
            except (TypeError, ValueError):
                search_kwargs["mode"] = search_mode
            return self.maa_toolkit.prts_search(**search_kwargs)

        if name == "game_lookup":
            kind = str(args.get("kind") or "").strip()
            query = str(args.get("query") or "").strip()
            if not kind or not query:
                raise ValueError("game_lookup 需要 kind 与 query")
            payload: dict[str, Any] = {"kind": kind, "query": query, "brief": self.gamedata.format_brief(kind, query)}
            if kind.lower() in ("stage", "关卡"):
                stage_info = self.gamedata.lookup_stage(query)
                if stage_info is not None:
                    payload["stage"] = stage_info
                    canonical_code = str(stage_info.get("code") or query)
                    payload["already_3star_cleared"] = self.memory.is_stage_3star_cleared(canonical_code)
                    adj_fn = getattr(self.gamedata, "adjacent_main_stages", None)
                    if callable(adj_fn):
                        adj = adj_fn(canonical_code) or {}
                        payload["prev_main_stage"] = adj.get("prev")
                        payload["next_main_stage"] = adj.get("next")
                    ep_fn = getattr(self.gamedata, "stage_episode", None)
                    if callable(ep_fn):
                        payload["episode"] = ep_fn(canonical_code)
                    nav_fn = getattr(self.gamedata, "is_maa_nav_supported", None)
                    if callable(nav_fn):
                        payload["maa_nav_supported"] = nav_fn(canonical_code)
                    geom = None
                    geom_fn = getattr(self.gamedata, "get_stage_geometry", None)
                    if callable(geom_fn):
                        try:
                            geom = geom_fn(canonical_code)
                        except Exception:
                            geom = None
                    brief_fn = getattr(self.gamedata, "format_stage_tactical_brief", None)
                    if geom is not None and callable(brief_fn):
                        payload["stage_brief"] = brief_fn(canonical_code, geom)
                    mech_fn = getattr(self.gamedata, "lookup_stage_mechanics", None)
                    if callable(mech_fn):
                        payload["stage_mechanics"] = mech_fn(canonical_code)
            elif kind.lower() in ("operator", "干员"):
                op_info = self.gamedata.lookup_operator(query)
                if op_info is not None:
                    payload["operator"] = {
                        "name": query,
                        "profession": op_info.get("profession", ""),
                        "sub_profession": op_info.get("sub_profession", ""),
                        "position": op_info.get("position", ""),
                        "maa_role": op_info.get("maa_role", ""),
                        "cost": op_info.get("cost"),
                        "block": op_info.get("block"),
                        "range_brief": op_info.get("range_brief", ""),
                    }
            return ToolResult(ok=True, code=ErrorCode.OK, data=payload)

        if name == "load_skill":
            return self._load_skill(str(args.get("name") or ""))

        if name == "save_lesson":
            lesson = str(args.get("lesson") or "").strip()
            if not lesson:
                raise ValueError("save_lesson 需要非空 lesson 经验正文")
            entry = self.memory.save_lesson(lesson=lesson, stage=str(args.get("stage") or "").strip(), topic=str(args.get("topic") or "").strip())
            return ToolResult(ok=True, code=ErrorCode.OK, data=entry.model_dump(mode="json"))

        if name == "update_account_state":
            snap_fields: dict[str, Any] = {}
            for int_field in ("doctor_level", "sanity_cur", "sanity_max", "lmd", "orundum", "originite"):
                if int_field in args and args[int_field] is not None:
                    snap_fields[int_field] = _as_int(args[int_field], field_name=int_field)
            if "current_main_stage" in args and args["current_main_stage"] is not None:
                snap_fields["current_main_stage"] = str(args["current_main_stage"]).strip()
            snap = self.memory.update_snapshot(**snap_fields) if snap_fields else self.memory.get_snapshot()

            cleared_stage = str(args.get("cleared_stage") or "").strip()
            explicit_stage = snap_fields.get("current_main_stage", "")
            if explicit_stage and explicit_stage.upper() != cleared_stage.upper():
                unmark_fn = getattr(self.memory, "unmark_cleared_stage", None)
                if callable(unmark_fn):
                    existing = set(self.memory.get_cleared_stages())
                    if any(str(c).upper() == explicit_stage.upper() for c in existing):
                        unmark_fn(explicit_stage)
                    lookup_fn = getattr(self.gamedata, "lookup_stage", None)
                    if callable(lookup_fn):
                        target_row = lookup_fn(explicit_stage)
                        target_order = target_row.get("main_order") if isinstance(target_row, dict) else None
                        if isinstance(target_order, int) and target_order >= 0:
                            for code in existing:
                                if str(code).upper() == cleared_stage.upper():
                                    continue
                                row = lookup_fn(str(code))
                                row_order = row.get("main_order") if isinstance(row, dict) else None
                                if isinstance(row_order, int) and row_order > target_order:
                                    unmark_fn(str(code))

            if cleared_stage:
                stars = _as_int(args.get("stars"), field_name="stars", default=3)
                assert stars is not None
                self.memory.record_cleared_stage(cleared_stage, stars=stars)
                if "current_main_stage" not in snap_fields:
                    adj_fn = getattr(self.gamedata, "adjacent_main_stages", None)
                    if callable(adj_fn):
                        nxt = (adj_fn(cleared_stage) or {}).get("next")
                        if isinstance(nxt, dict) and nxt.get("code"):
                            snap = self.memory.update_snapshot(current_main_stage=str(nxt["code"]))
            if raw_name == "update_goals" and not snap_fields and not cleared_stage:
                goal_text = str(args.get("text") or "").strip()
                if goal_text:
                    self.memory.save_lesson(lesson=goal_text[:200], topic="goal_note")
            return ToolResult(ok=True, code=ErrorCode.OK, data={"snapshot": snap.model_dump(mode="json"), "cleared_stage": cleared_stage, "cleared_stages": sorted(self.memory.get_cleared_stages())})

        if name == "finish_cycle":
            summary = str(args.get("summary") or "").strip()
            if not summary:
                raise ValueError("finish_cycle 需要非空 summary 汇报正文")
            raw_outcome = str(args.get("outcome") or "progress").strip().lower()
            outcome = raw_outcome if raw_outcome in _VALID_OUTCOMES else "progress"
            needs_user = bool(args.get("needs_user", False)) or outcome in ("needs_user", "paused_login")
            raw_sleep = _as_int(args.get("sleep_minutes"), field_name="sleep_minutes", default=0)
            assert raw_sleep is not None
            clamped_sleep = max(0, min(30 if outcome == "out_of_sanity" else 15, raw_sleep))
            return ToolResult(ok=True, code=ErrorCode.OK, data={"finished": True, "summary": summary, "outcome": outcome, "sleep_minutes": clamped_sleep, "needs_user": needs_user})

        return ToolResult(ok=False, code=ErrorCode.BAD_ARGS, error=f"未知工具：{raw_name}")

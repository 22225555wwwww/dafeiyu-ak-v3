"""Authoritative contracts, schemas, and Protocols for Dafeiyu Arknights v3.

All layers (L0 Device, L1 Perception, L2 Engines, L3 Brain/Runtime, L4 Web/AstrBot)
MUST import and adhere to these types so cross-module contract drift is impossible.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


# ============================================================================
# Common constants & enums
# ============================================================================

SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720


class ErrorCode(str, Enum):
    OK = "OK"
    BAD_ARGS = "BAD_ARGS"
    DEVICE_BUSY = "DEVICE_BUSY"
    DEVICE_DISCONNECTED = "DEVICE_DISCONNECTED"
    GUARD_HALTED = "GUARD_HALTED"
    SAFETY_BLOCKED = "SAFETY_BLOCKED"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"
    MODAL_OBSTRUCTED = "MODAL_OBSTRUCTED"
    STAGE_ALREADY_CLEARED = "STAGE_ALREADY_CLEARED"
    TIMEOUT = "TIMEOUT"
    CANCELLED = "CANCELLED"
    MAA_FAILED = "MAA_FAILED"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class Direction(str, Enum):
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"


class AutonomyPhase(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    SLEEPING = "sleeping"
    PAUSED_LOGIN = "paused_login"
    PAUSED_GUARD = "paused_guard"
    NEEDS_USER = "needs_user"


class BattleSubState(str, Enum):
    FREE_COMBAT = "free_combat"
    MODAL_OBSTRUCTED = "modal_obstructed"
    VICTORY = "victory"
    DEFEAT = "defeat"
    NON_BATTLE = "non_battle"


class FailureCategory(str, Enum):
    """Unified failure attribution taxonomy across L2/L3 engines and L4 brain."""

    NAV_FAILED = "nav_failed"
    COPILOT_MISSING = "copilot_missing"
    COMBAT_EARLY_LEAK = "combat_early_leak"
    COMBAT_MID_DEFEAT = "combat_mid_defeat"
    COMBAT_LATE_DEFEAT = "combat_late_defeat"
    ELITE_CAP_REACHED = "elite_cap_reached"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    UNKNOWN_UI_STUCK = "unknown_ui_stuck"
    AUTH_OR_GUARD_HALTED = "auth_or_guard_halted"


# ============================================================================
# Standard Tool Envelope (used by every L1/L2/L3 tool)
# ============================================================================


class ToolResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool
    code: ErrorCode = ErrorCode.OK
    data: dict[str, Any] = Field(default_factory=dict)
    error: str = ""
    hint: str = ""
    latency_ms: int = 0
    image_b64: str | None = None  # optional base64 JPEG attached for VLM context


# ============================================================================
# Layer 0 — Device, Tile Projection & Verified Action Results
# ============================================================================


class TileProjection(BaseModel):
    """Exact Arknights-Tile-Pos dual-camera projection for a single tile."""

    col: int
    row: int
    tile_key: str = ""
    buildable_type: int = 0  # 0=none, 1=melee, 2=ranged, 3=all
    height_type: int = 0  # 0=lowground, 1=highground
    is_start: bool = False
    is_end: bool = False
    view0: tuple[int, int]  # idle/paused camera center (x, y) in 1280x720
    view1: tuple[int, int]  # drag-deploy / selected-operator shifted camera (x, y)

    @property
    def role(self) -> Literal["melee", "ranged", "all", "start", "end", "forbidden"]:
        if self.is_start:
            return "start"
        if self.is_end:
            return "end"
        if self.buildable_type == 1:
            return "melee"
        if self.buildable_type == 2:
            return "ranged"
        if self.buildable_type == 3:
            return "all"
        return "forbidden"


class StageMapGeometry(BaseModel):
    stage_id: str
    stage_code: str
    level_id: str = ""
    width: int
    height: int
    view0_cam: tuple[float, float, float]
    view1_cam: tuple[float, float, float]
    tiles: dict[str, TileProjection]  # key: "col,row"


class GestureVerification(BaseModel):
    """Physical evidence collected before and after any Layer 0 action."""

    verified: bool
    changed: bool
    global_delta: float = 0.0
    roi_delta: float = 0.0
    dp_before: int | None = None
    dp_after: int | None = None
    hand_delta: float = 0.0
    tile_delta: float = 0.0
    reason: str = ""
    latency_ms: int = 0


# ============================================================================
# Layer 1 — Fast Tiered Perception Models
# ============================================================================


class UIMark(BaseModel):
    """Single interactive mark produced by parallel OCR + OmniParser + Spotlight + OpenVINO UI."""

    id: int
    kind: Literal["text", "icon", "spotlight", "button"]
    text: str = ""
    ui_class: str = ""
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in 1280x720
    cx: int
    cy: int
    confidence: float = 1.0
    source: Literal["ocr", "omniparser", "spotlight", "heuristic", "yolo_ov"] = "ocr"
    has_red_dot: bool = False
    dimmed: bool = False
    exhausted: bool = False


class PageSignature(BaseModel):
    """Resilient page signature using stable text tokens + masked dHash."""

    dhash: str
    stable_tokens: list[str] = Field(default_factory=list)
    median_gray: float = 128.0
    is_dark_modal: bool = False
    is_loading: bool = False


class PerceptionObservation(BaseModel):
    """Output of PerceptionEngine.observe()."""

    timestamp: float
    mode: Literal["fast", "full"] = "full"
    scene: str = ""
    scene_confidence: float = 0.0
    scene_top3: list[tuple[str, float]] = Field(default_factory=list)
    marks: list[UIMark] = Field(default_factory=list)
    ocr_lines: list[str] = Field(default_factory=list)
    signature: PageSignature
    has_spotlight: bool = False
    spotlight_boxes: list[tuple[int, int, int, int]] = Field(default_factory=list)
    annotated_jpeg: bytes | None = Field(default=None, exclude=True)
    latency_ms: int = 0
    timings_ms: dict[str, int] = Field(default_factory=dict)


class BattleHUDState(BaseModel):
    """Fast ROI-only battle HUD reading (<100ms)."""

    dp: int | None = None
    hp: int | None = None
    enemies_left: int | None = None
    enemies_total: int | None = None
    paused: bool = False
    speed_2x: bool | None = None
    sub_state: BattleSubState = BattleSubState.FREE_COMBAT
    modal_reason: str = ""
    latency_ms: int = 0


class HandCardSlot(BaseModel):
    """Detected deployable operator card in the bottom hand bar."""

    slot: str  # "A", "B", "C", ... (right-to-left)
    index: int  # 0-based from right
    cx: int
    cy: int
    box: tuple[int, int, int, int]
    cost: int | None = None
    affordable: bool | None = None  # None when unknown; NEVER blindly True!
    dimmed: bool = False
    on_cooldown: bool = False
    deployable: bool = False
    profession: str = ""
    placement: str = ""
    signature: str = ""  # lightweight visual patch hash for landing delta check

    @model_validator(mode="after")
    def _sync_deployable(self) -> "HandCardSlot":
        if "deployable" not in self.model_fields_set:
            self.deployable = bool(
                self.affordable is True and not self.on_cooldown and not self.dimmed
            )
        return self


class BattleObservation(BaseModel):
    """Unified battle view surfacing BOTH tactical grid AND modal/spotlight overlays."""

    stage_code: str
    stage_id: str = ""
    hud: BattleHUDState
    hand: list[HandCardSlot] = Field(default_factory=list)
    deployed: dict[str, str] = Field(default_factory=dict)  # "col,row" -> label
    available_tiles: list[dict[str, Any]] = Field(default_factory=list)
    overlay_marks: list[UIMark] = Field(default_factory=list)
    annotated_jpeg: bytes | None = Field(default=None, exclude=True)
    latency_ms: int = 0


# ============================================================================
# Layer 2 & 3 — Guard, Memory, Runtime & Control Plane Contracts
# ============================================================================


class GuardStatus(BaseModel):
    enabled: bool = False
    halted: bool = False
    halt_reason: str = ""
    halted_at: str = ""
    allow_orundum_gacha: bool = False


class SafetyCheckResult(BaseModel):
    safe: bool
    reason: str = ""
    category: Literal["ok", "payment", "originite", "gacha", "auth"] = "ok"


class AccountSnapshot(BaseModel):
    """Matches AstrBot /api/bridge/brief snapshot contract."""

    current_main_stage: str = ""
    doctor_level: int = -1
    lmd: int = -1
    orundum: int = -1
    originite: int = -1
    sanity_cur: int = -1
    sanity_max: int = -1
    updated_at: str = ""


class DepotItem(BaseModel):
    id: str = ""
    name: str = ""
    count: int = 0


class DepotSnapshot(BaseModel):
    items: list[DepotItem] = Field(default_factory=list)
    updated_at: str = ""
    total_exp: int = 0
    permits_single: int = 0
    permits_ten: int = 0
    selector_tickets: list[str] = Field(default_factory=list)


class CampaignMilestone(BaseModel):
    id: str
    title: str
    status: Literal["pending", "in_progress", "completed", "waiting_user"] = "pending"
    steps: list[str] = Field(default_factory=list)
    notes: str = ""


class CampaignState(BaseModel):
    phase_label: str = "early_progression"
    active_milestone_id: str = ""
    target_stage: str = ""
    milestones: list[CampaignMilestone] = Field(default_factory=list)
    core_squad: list[str] = Field(default_factory=list)
    pending_user_decisions: list[str] = Field(default_factory=list)
    last_strategy_summary: str = ""
    training_roadmap: dict[str, Any] = Field(default_factory=dict)
    gacha_plan: dict[str, Any] = Field(default_factory=dict)
    updated_at: str = ""


class FriendSupportUnit(BaseModel):
    name: str
    elite: int = 2
    level: int = 60
    skill: int = 3
    owner: str = ""


class LessonEntry(BaseModel):
    timestamp: str = ""
    stage: str = ""
    topic: str = ""
    lesson: str


class DiaryEntry(BaseModel):
    timestamp: str = ""
    event_id: str = ""
    objective: str = ""
    summary: str
    phase: str = ""


class MissionItem(BaseModel):
    """Queued deterministic mission item executed at 0 LLM tokens by LocalMissionOrchestrator."""

    id: str
    kind: Literal["push_stage", "raise_operator", "daily_routine", "farm_stage", "account_action"]
    params: dict[str, Any] = Field(default_factory=dict)
    status: Literal["pending", "running", "completed", "failed", "skipped"] = "pending"
    attempts: int = 0
    stop_on_failure: bool = True
    created_at: str = ""


class MissionReport(BaseModel):
    """Structured result emitted by LocalMissionOrchestrator to Strategic/Rescue L4 brain."""

    mission_id: str
    kind: str
    target: str
    status: Literal["completed", "failed", "need_rescue", "paused_auth", "paused_guard", "out_of_sanity"]
    failure_category: str = ""
    attempts: list[dict[str, Any]] = Field(default_factory=list)
    box_avg_level: float = 0.0
    stage_danger_level: str = ""
    suggested_next: str = ""
    summary: str = ""
    timestamp: str = ""


class RuntimeConfig(BaseModel):
    enabled: bool = False
    continuous: bool = True
    guard_enabled: bool = False
    allow_orundum_gacha: bool = False
    gacha_policy: Literal["newbie_only", "conservative_save", "role_gap_fill"] = "conservative_save"
    gacha_reserve_orundum: int = 18000
    gacha_max_pulls_per_banner: int = 10
    default_sleep_minutes: int = 0  # HARD INVARIANT: default 0 (no 60-min cooldown)
    inter_cycle_seconds: int = 4
    max_steps_per_cycle: int = 48
    preferred_provider_id: str = "opencode-go/deepseek-v4.1-flash"
    allow_stage_replay: bool = False
    daily_routine_enabled: bool = True
    daily_routine_times: list[str] = Field(default_factory=lambda: ["04:15", "18:00"])
    strategic_mode: bool = True


class OperatorResourceShortage(BaseModel):
    expires_at: datetime
    reason: str


class RuntimeState(BaseModel):
    """Crash-safe persisted scheduler state surviving host/container reboots."""

    active_objective: str = ""
    pending_objective: str = ""
    queued_objectives: list[str] = Field(default_factory=list)
    resume_objective: str = ""
    daily_routine_last_slots: dict[str, str] = Field(default_factory=dict)
    continuous: bool = True
    phase: AutonomyPhase = AutonomyPhase.IDLE
    last_step: str = ""
    last_diary: str = ""
    last_report: str = ""
    latest_event_id: str = ""
    next_wake_at: str = ""
    updated_at: str = ""
    mission_queue: list[MissionItem] = Field(default_factory=list)
    last_mission_report: dict[str, Any] | None = None
    operator_resource_shortage: OperatorResourceShortage | None = None


class RuntimeEvent(BaseModel):
    id: str
    timestamp: str
    kind: Literal[
        "phase",
        "thought",
        "tool_call",
        "tool_result",
        "reflex",
        "diary",
        "guard",
        "error",
        "system",
    ]
    summary: str
    detail: dict[str, Any] = Field(default_factory=dict)


class RuntimeStatusResponse(BaseModel):
    """Unified status returned by /api/v3/status and /api/v2/status."""

    ok: bool = True
    running: bool = False
    busy: bool = False
    phase: AutonomyPhase = AutonomyPhase.IDLE
    current_objective: str = ""
    pending_objective: str = ""
    queued_objectives: list[str] = Field(default_factory=list)
    resume_objective: str = ""
    autonomous_mode: bool = True
    last_step: str = ""
    last_diary: str = ""
    next_wake_at: str = ""
    next_daily_at: str = ""
    cycle_count: int = 0
    step_count: int = 0
    provider: str = ""
    model: str = ""
    device_connected: bool = False
    maa_mode: str = "unknown"
    mission_queue_active: list[dict[str, Any]] = Field(default_factory=list)
    campaign_milestone: dict[str, Any] = Field(default_factory=dict)
    config: RuntimeConfig = Field(default_factory=RuntimeConfig)
    guard: GuardStatus = Field(default_factory=GuardStatus)


class BridgeBriefResponse(BaseModel):
    """EXACT 100% compatible contract for AstrBot GET /api/bridge/brief."""

    ok: bool = True
    autonomy_running: bool = False
    autonomy_phase: str = "idle"
    busy: bool = False
    current_job: str = ""
    next_wake_at: str = ""
    last_diary: str = ""
    last_report: str = ""
    latest_event_id: str = ""
    guard_halted: bool = False
    guard_reason: str = ""
    box_count: int = 0
    box_top: list[str] = Field(default_factory=list)
    recent_lessons: list[dict[str, Any]] = Field(default_factory=list)
    local_copilots_count: int = 0
    ledger_revision: int = 0
    snapshot: AccountSnapshot = Field(default_factory=AccountSnapshot)


class LessonsResponse(BaseModel):
    """Fixes v2 bug: AstrBot expects {'lessons': [...]} object, not raw list."""

    ok: bool = True
    lessons: list[LessonEntry] = Field(default_factory=list)


# ============================================================================
# Cross-Layer Protocols (for strict mypy & unittest.mock.create_autospec)
# ============================================================================


@runtime_checkable
class DeviceControllerProtocol(Protocol):
    adb_path: str
    adb_target: str
    connected: bool

    def ensure_connected(self) -> bool: ...
    def screencap_bgr(
        self, max_age: float = 0.0, allow_stale: bool = False, *, bypass_throttle: bool = False
    ) -> np.ndarray | None: ...
    def screencap_bgr_with_seq(
        self, max_age: float = 0.0, allow_stale: bool = False, *, bypass_throttle: bool = False
    ) -> tuple[np.ndarray | None, int, float]: ...
    def screencap_jpeg(self, quality: int = 80, max_age: float = 0.25, allow_stale: bool = False) -> bytes | None: ...
    def screencap_png(self, max_age: float = 0.0, allow_stale: bool = False) -> bytes | None: ...
    def tap(self, x: int, y: int, *, acquire_lock: bool = True) -> bool: ...
    def swipe(
        self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300, *, acquire_lock: bool = True
    ) -> bool: ...
    def keyevent(self, keycode: str | int, *, acquire_lock: bool = True) -> bool: ...
    def input_text(self, text: str, *, acquire_lock: bool = True) -> bool: ...
    def launch_arknights(self, *, acquire_lock: bool = True) -> bool: ...
    def set_external_maa_busy(self, busy: bool) -> None: ...
    @property
    def external_maa_busy(self) -> bool: ...


@runtime_checkable
class PerceptionEngineProtocol(Protocol):
    def observe(
        self,
        frame: np.ndarray,
        mode: Literal["fast", "full"] = "full",
        draw_grid: bool = False,
        exhausted_keys: set[str] | None = None,
    ) -> PerceptionObservation: ...
    def verify_mark_local(
        self,
        frame: np.ndarray,
        mark: UIMark,
        reference_frame: np.ndarray | None = None,
    ) -> tuple[bool, tuple[int, int], float]: ...
    def latest_annotated_jpeg(self) -> bytes | None: ...


@runtime_checkable
class MemoryStoreProtocol(Protocol):
    def get_snapshot(self) -> AccountSnapshot: ...
    def update_snapshot(self, **fields: Any) -> AccountSnapshot: ...
    def get_cleared_stages(self) -> set[str]: ...
    def get_3star_cleared_stages(self) -> set[str]: ...
    def record_cleared_stage(self, stage_code: str, stars: int = 3) -> None: ...
    def is_stage_3star_cleared(self, stage_code: str) -> bool: ...
    def save_box(self, operators: list[dict[str, Any]]) -> None: ...
    def get_box(self) -> list[dict[str, Any]]: ...
    def get_depot(self) -> DepotSnapshot: ...
    def save_depot(self, raw_depot: dict[str, Any] | DepotSnapshot) -> DepotSnapshot: ...
    def consume_depot_exp(self, used_exp: int, *, reason: str = "local_levelup") -> DepotSnapshot: ...
    def load_campaign_state(self) -> CampaignState: ...
    def save_campaign_state(self, state: CampaignState) -> None: ...
    def save_lesson(self, lesson: str, stage: str = "", topic: str = "") -> LessonEntry: ...
    def get_lessons(self, limit: int = 12) -> list[LessonEntry]: ...
    def append_diary(self, summary: str, objective: str = "", event_id: str = "", phase: str = "") -> DiaryEntry: ...
    def get_recent_diary(self, limit: int = 10) -> list[DiaryEntry]: ...
    def load_runtime_state(self) -> RuntimeState: ...
    def save_runtime_state(self, state: RuntimeState) -> None: ...
    def load_runtime_config(self) -> RuntimeConfig: ...
    def save_runtime_config(self, config: RuntimeConfig) -> None: ...
    def save_copilot(self, stage_code: str, name: str, payload: dict[str, Any]) -> str: ...
    def list_copilots(self, stage_code: str = "") -> list[str]: ...
    def count_copilots(self) -> int: ...


@runtime_checkable
class SafetyGuardProtocol(Protocol):
    def status(self) -> GuardStatus: ...
    def is_halted(self) -> bool: ...
    def halt(self, reason: str) -> GuardStatus: ...
    def reset(self) -> GuardStatus: ...
    def set_enabled(self, enabled: bool) -> GuardStatus: ...
    def set_allow_orundum_gacha(self, allowed: bool) -> GuardStatus: ...
    def check_screen_safety(self, texts: list[str]) -> SafetyCheckResult: ...
    def check_action_safety(self, text: str, allow_orundum_gacha: bool | None = None) -> SafetyCheckResult: ...


@runtime_checkable
class MaaRunnerProtocol(Protocol):
    mode: str

    def run_cli(self, args: list[str], timeout_s: int = 600) -> tuple[int, str, str]: ...
    def cancel(self) -> None: ...
    def close(self) -> None: ...

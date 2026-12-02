"""Crash-safe persistent CoALA memory implementing MemoryStoreProtocol.

All disk I/O is delegated exclusively to ``ak_v3.persistence`` (atomic tempfiles,
fsync, parent dir fsync, .bak fallback, and orphan temp sweep) so N100 NAS power
loss never corrupts account state, cleared stages, or runtime recovery state.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
import threading
from typing import Any
import unicodedata

from ak_v3.contracts import (
    AccountSnapshot,
    CampaignState,
    DepotItem,
    DepotSnapshot,
    DiaryEntry,
    FriendSupportUnit,
    LessonEntry,
    MemoryStoreProtocol,
    RuntimeConfig,
    RuntimeState,
)
from ak_v3.persistence import (
    append_jsonl_safe,
    atomic_write_json,
    read_json_safe,
    read_jsonl_safe,
    sweep_orphan_temps,
)
from ak_v3.timeutil import now_iso

_UNSAFE_SEGMENT_RE = re.compile(r"[^\w.\-\u4e00-\u9fff]+")

_EXP_CARD_VALUES_BY_ID: dict[str, int] = {
    "2001": 200,
    "2002": 400,
    "2003": 1000,
    "2004": 2000,
}
_EXP_CARD_VALUES_BY_NAME: dict[str, int] = {
    "基础作战记录": 200,
    "初级作战记录": 400,
    "中级作战记录": 1000,
    "高级作战记录": 2000,
}
_SELECTOR_TICKET_RE = re.compile(r"(?:自选|干员聘用|特训邀请函)")


def _compute_depot_derived(items: list[DepotItem]) -> tuple[int, int, int, list[str]]:
    total_exp = 0
    permits_single = 0
    permits_ten = 0
    selectors: list[str] = []
    for item in items:
        if item.count <= 0:
            continue
        item_id = str(item.id or "").strip()
        name = str(item.name or "").strip()
        exp_unit = _EXP_CARD_VALUES_BY_ID.get(item_id) or _EXP_CARD_VALUES_BY_NAME.get(name) or 0
        if exp_unit > 0:
            total_exp += exp_unit * item.count
        if item_id == "7003" or name == "寻访凭证":
            permits_single += item.count
        elif item_id == "7004" or name == "十连寻访凭证":
            permits_ten += item.count
        elif name and _SELECTOR_TICKET_RE.search(name):
            selectors.append(f"{name}×{item.count}" if item.count > 1 else name)
    return total_exp, permits_single, permits_ten, selectors


def _utc_now_iso() -> str:
    return now_iso(timespec="seconds")


def _normalize_stage_code(stage_code: str) -> str:
    return unicodedata.normalize("NFKC", str(stage_code or "")).strip().upper()


def _sanitize_segment(raw: str, *, field_name: str = "name") -> str:
    if not isinstance(raw, str):
        raise ValueError(f"{field_name} must be a string")
    cleaned = unicodedata.normalize("NFKC", raw).strip()
    if not cleaned or cleaned in (".", "..") or "/" in cleaned or "\\" in cleaned:
        raise ValueError(f"Invalid {field_name}: {raw!r}")
    sanitized = _UNSAFE_SEGMENT_RE.sub("_", cleaned).strip(".")
    if not sanitized or sanitized in (".", ".."):
        raise ValueError(f"Invalid {field_name}: {raw!r}")
    return sanitized


def _copilot_has_deploy_action(document: Any) -> bool:
    """Return True only if a copilot JSON document contains >= 1 real deploy action."""
    if not isinstance(document, dict):
        return False
    actions = document.get("actions")
    if not isinstance(actions, list) or not actions:
        return False
    for action in actions:
        if not isinstance(action, dict):
            continue
        action_type = str(action.get("type") or "").strip().lower()
        if action_type == "deploy":
            return True
    return False


class CoalaMemory(MemoryStoreProtocol):
    """Durable file-backed CoALA memory for Dafeiyu Arknights v3."""

    def __init__(self, base_dir: Path | str, *, migrate_from: Path | str | None = None) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.copilots_dir = self.base_dir / "copilots"
        self._lock = threading.RLock()

        self._account_path = self.base_dir / "account_state.json"
        self._cleared_path = self.base_dir / "cleared_stages.json"
        self._box_path = self.base_dir / "operator_box.json"
        self._lessons_path = self.base_dir / "lessons.jsonl"
        self._diary_path = self.base_dir / "diary.jsonl"
        self._runtime_state_path = self.base_dir / "runtime_state.json"
        self._runtime_config_path = self.base_dir / "runtime_config.json"
        self._depot_path = self.base_dir / "depot_inventory.json"
        self._campaign_path = self.base_dir / "campaign_state.json"
        self._friend_supports_path = self.base_dir / "friend_supports.json"

        sweep_orphan_temps(self.base_dir, recursive=True)

        if migrate_from is not None:
            self._migrate_from_v2(Path(migrate_from))

    # ------------------------------------------------------------------
    # One-time safe migration from v2 memory directory
    # ------------------------------------------------------------------

    def _migrate_from_v2(self, source_dir: Path) -> None:
        src = Path(source_dir).resolve()
        if not src.is_dir() or src == self.base_dir:
            return

        with self._lock:
            # 1. Account progress (+ recent cleared stages if available).
            src_account = src / "account_state.json"
            if not self._account_path.is_file() and src_account.is_file():
                raw = read_json_safe(src_account, default=None)
                if isinstance(raw, dict):
                    nested = raw.get("last_snapshot")
                    merged = dict(raw)
                    if isinstance(nested, dict):
                        merged.update(nested)
                    valid_fields = {
                        k: v for k, v in merged.items() if k in AccountSnapshot.model_fields and v is not None
                    }
                    try:
                        snap = AccountSnapshot.model_validate(valid_fields)
                    except Exception:
                        snap = AccountSnapshot()
                    if not snap.updated_at:
                        snap = snap.model_copy(update={"updated_at": _utc_now_iso()})
                    atomic_write_json(self._account_path, snap.model_dump(mode="json"))

                    recent_cleared = raw.get("recent_cleared_stages")
                    if not self._cleared_path.is_file() and isinstance(recent_cleared, list):
                        cleared_map: dict[str, int] = {}
                        for code in recent_cleared:
                            norm = _normalize_stage_code(code) if isinstance(code, str) else ""
                            if norm:
                                cleared_map[norm] = 3
                        if cleared_map:
                            atomic_write_json(self._cleared_path, cleared_map)

            # 2. Operator box.
            src_box = src / "operator_box.json"
            if not self._box_path.is_file() and src_box.is_file():
                raw_box = read_json_safe(src_box, default=None)
                if isinstance(raw_box, dict) and isinstance(raw_box.get("operators"), list):
                    raw_box = raw_box["operators"]
                if isinstance(raw_box, list):
                    cleaned_box = [row for row in raw_box if isinstance(row, dict)]
                    atomic_write_json(self._box_path, cleaned_box)

            # 3. Lessons journal.
            src_lessons = src / "lessons.jsonl"
            if not self._lessons_path.is_file() and src_lessons.is_file():
                for row in read_jsonl_safe(src_lessons):
                    lesson_text = str(row.get("lesson") or "").strip()
                    if not lesson_text:
                        continue
                    entry = LessonEntry(
                        timestamp=str(row.get("timestamp") or _utc_now_iso()),
                        stage=str(row.get("stage") or "").strip(),
                        topic=str(row.get("topic") or "").strip(),
                        lesson=lesson_text,
                    )
                    append_jsonl_safe(self._lessons_path, entry.model_dump(mode="json"))

            # 4. Valid non-empty copilots ONLY (explicitly skips broken 0-deploy copilots
            #    such as v2's 0-7/autosave.json, and NEVER copies v2_runtime_config.json).
            src_copilots = src / "copilots"
            if src_copilots.is_dir() and not self.copilots_dir.exists():
                for candidate in sorted(src_copilots.glob("*/*.json")):
                    if not candidate.is_file() or candidate.is_symlink():
                        continue
                    doc = read_json_safe(candidate, default=None)
                    if not _copilot_has_deploy_action(doc):
                        continue
                    try:
                        self.save_copilot(candidate.parent.name, candidate.stem, doc)
                    except ValueError:
                        continue

    # ------------------------------------------------------------------
    # Account snapshot
    # ------------------------------------------------------------------

    def get_snapshot(self) -> AccountSnapshot:
        with self._lock:
            raw = read_json_safe(self._account_path, default={})
            if not isinstance(raw, dict):
                return AccountSnapshot()
            try:
                return AccountSnapshot.model_validate(raw)
            except Exception:
                return AccountSnapshot()

    def update_snapshot(self, **fields: Any) -> AccountSnapshot:
        with self._lock:
            current = self.get_snapshot()
            updates: dict[str, Any] = {}
            for key, value in fields.items():
                if key not in AccountSnapshot.model_fields or value is None:
                    continue
                if key == "current_main_stage":
                    updates[key] = str(value).strip()
                else:
                    updates[key] = value
            if not updates:
                return current
            updates.setdefault("updated_at", _utc_now_iso())
            updated = current.model_copy(update=updates)
            validated = AccountSnapshot.model_validate(updated.model_dump())
            atomic_write_json(self._account_path, validated.model_dump(mode="json"))
            return validated

    # ------------------------------------------------------------------
    # Cleared stages (stage_code -> max stars)
    # ------------------------------------------------------------------

    def _read_cleared_map(self) -> dict[str, int]:
        raw = read_json_safe(self._cleared_path, default={})
        if not isinstance(raw, dict):
            return {}
        cleaned: dict[str, int] = {}
        for key, value in raw.items():
            norm = _normalize_stage_code(str(key))
            if not norm:
                continue
            try:
                stars = max(0, min(3, int(value)))
            except (TypeError, ValueError):
                continue
            cleaned[norm] = max(cleaned.get(norm, 0), stars)
        return cleaned

    def get_cleared_stages_map(self) -> dict[str, int]:
        with self._lock:
            return self._read_cleared_map()

    def get_cleared_stages(self) -> set[str]:
        with self._lock:
            return {code for code, stars in self._read_cleared_map().items() if stars >= 1}

    def get_3star_cleared_stages(self) -> set[str]:
        with self._lock:
            return {code for code, stars in self._read_cleared_map().items() if stars >= 3}

    def record_cleared_stage(self, stage_code: str, stars: int = 3) -> None:
        norm = _normalize_stage_code(stage_code)
        if not norm:
            return
        clamped_stars = max(0, min(3, int(stars)))
        with self._lock:
            mapping = self._read_cleared_map()
            prev = mapping.get(norm, 0)
            new_val = max(prev, clamped_stars)
            if mapping.get(norm) != new_val:
                mapping[norm] = new_val
                atomic_write_json(self._cleared_path, mapping)

    def unmark_cleared_stage(self, stage_code: str) -> bool:
        """Remove a mistakenly recorded cleared stage from persisted memory."""
        norm = _normalize_stage_code(stage_code)
        if not norm:
            return False
        with self._lock:
            mapping = self._read_cleared_map()
            removed = False
            for key in list(mapping):
                if key.upper() == norm.upper():
                    mapping.pop(key, None)
                    removed = True
            if removed:
                atomic_write_json(self._cleared_path, mapping)
            return removed

    def is_stage_3star_cleared(self, stage_code: str) -> bool:
        norm = _normalize_stage_code(stage_code)
        if not norm:
            return False
        with self._lock:
            return self._read_cleared_map().get(norm, 0) >= 3

    # ------------------------------------------------------------------
    # Operator Box
    # ------------------------------------------------------------------

    def save_box(self, operators: list[dict[str, Any]]) -> None:
        if not isinstance(operators, list):
            raise ValueError("operators must be a list of dicts")
        cleaned = [dict(row) for row in operators if isinstance(row, dict)]
        with self._lock:
            atomic_write_json(self._box_path, cleaned)

    def get_box(self) -> list[dict[str, Any]]:
        with self._lock:
            raw = read_json_safe(self._box_path, default=[])
            if isinstance(raw, dict) and isinstance(raw.get("operators"), list):
                raw = raw["operators"]
            if not isinstance(raw, list):
                return []
            return [row for row in raw if isinstance(row, dict)]

    # ------------------------------------------------------------------
    # Lessons & Diary JSONL journals
    # ------------------------------------------------------------------

    def save_lesson(self, lesson: str, stage: str = "", topic: str = "") -> LessonEntry:
        text = str(lesson or "").strip()
        if not text:
            raise ValueError("lesson must be a non-empty string")
        entry = LessonEntry(
            timestamp=_utc_now_iso(),
            stage=str(stage or "").strip(),
            topic=str(topic or "").strip(),
            lesson=text,
        )
        with self._lock:
            append_jsonl_safe(self._lessons_path, entry.model_dump(mode="json"))
        return entry

    def get_lessons(self, limit: int = 12) -> list[LessonEntry]:
        if limit <= 0:
            return []
        with self._lock:
            rows = read_jsonl_safe(self._lessons_path, limit=limit)
        entries: list[LessonEntry] = []
        for row in rows:
            try:
                entries.append(LessonEntry.model_validate(row))
            except Exception:
                continue
        return entries

    def append_diary(
        self,
        summary: str,
        objective: str = "",
        event_id: str = "",
        phase: str = "",
    ) -> DiaryEntry:
        entry = DiaryEntry(
            timestamp=_utc_now_iso(),
            event_id=str(event_id or "").strip(),
            objective=str(objective or "").strip(),
            summary=str(summary or "").strip(),
            phase=str(phase or "").strip(),
        )
        with self._lock:
            append_jsonl_safe(self._diary_path, entry.model_dump(mode="json"))
        return entry

    def get_recent_diary(self, limit: int = 10) -> list[DiaryEntry]:
        if limit <= 0:
            return []
        with self._lock:
            rows = read_jsonl_safe(self._diary_path, limit=limit)
        entries: list[DiaryEntry] = []
        for row in rows:
            try:
                entries.append(DiaryEntry.model_validate(row))
            except Exception:
                continue
        return entries

    # ------------------------------------------------------------------
    # Durable RuntimeState & RuntimeConfig
    # ------------------------------------------------------------------

    def load_runtime_state(self) -> RuntimeState:
        with self._lock:
            raw = read_json_safe(self._runtime_state_path, default={})
            if not isinstance(raw, dict):
                return RuntimeState()
            try:
                return RuntimeState.model_validate(raw)
            except Exception:
                return RuntimeState()

    def save_runtime_state(self, state: RuntimeState) -> None:
        if not isinstance(state, RuntimeState):
            state = RuntimeState.model_validate(state)
        stamped = state.model_copy(update={"updated_at": _utc_now_iso()})
        with self._lock:
            atomic_write_json(self._runtime_state_path, stamped.model_dump(mode="json"))

    def load_runtime_config(self) -> RuntimeConfig:
        with self._lock:
            raw = read_json_safe(self._runtime_config_path, default={})
            if not isinstance(raw, dict):
                return RuntimeConfig()
            try:
                return RuntimeConfig.model_validate(raw)
            except Exception:
                return RuntimeConfig()

    def save_runtime_config(self, config: RuntimeConfig) -> None:
        if not isinstance(config, RuntimeConfig):
            config = RuntimeConfig.model_validate(config)
        with self._lock:
            atomic_write_json(self._runtime_config_path, config.model_dump(mode="json"))

    # ------------------------------------------------------------------
    # Local MAA Copilots (copilots/<sanitized_stage>/<name>.json)
    # ------------------------------------------------------------------

    def _safe_copilot_path(self, stage_code: str, name: str) -> Path:
        safe_stage = _sanitize_segment(_normalize_stage_code(stage_code), field_name="stage_code")
        raw_name = name[:-5] if isinstance(name, str) and name.lower().endswith(".json") else name
        safe_name = _sanitize_segment(raw_name, field_name="name")
        root = self.copilots_dir.resolve()
        candidate = (root / safe_stage / f"{safe_name}.json").resolve()
        if not candidate.is_relative_to(root):
            raise ValueError("Copilot path escapes copilots directory")
        return candidate

    def save_copilot(self, stage_code: str, name: str, payload: dict[str, Any]) -> str:
        if not isinstance(payload, dict):
            raise ValueError("Copilot payload must be a JSON object dict")
        target = self._safe_copilot_path(stage_code, name)
        with self._lock:
            atomic_write_json(target, payload)
        return str(target)

    def list_copilots(self, stage_code: str = "") -> list[str]:
        root = self.copilots_dir.resolve()
        if not root.is_dir():
            return []
        with self._lock:
            if stage_code:
                try:
                    safe_upper = _sanitize_segment(_normalize_stage_code(stage_code), field_name="stage_code")
                    safe_raw = _sanitize_segment(stage_code, field_name="stage_code")
                except ValueError:
                    return []
                candidates: list[Path] = []
                for seg in dict.fromkeys((safe_upper, safe_raw)):
                    stage_dir = (root / seg).resolve()
                    if stage_dir.is_relative_to(root) and stage_dir.is_dir():
                        candidates.extend(sorted(stage_dir.glob("*.json")))
                candidates = list(dict.fromkeys(candidates))
            else:
                candidates = sorted(root.glob("*/*.json"))

            results: list[str] = []
            seen_inodes: set[tuple[int, int]] = set()
            for path in candidates:
                if path.is_symlink() or not path.is_file():
                    continue
                resolved = path.resolve()
                if resolved.is_relative_to(root) and resolved.suffix.lower() == ".json":
                    try:
                        st = resolved.stat()
                        inode_key = (st.st_dev, st.st_ino)
                    except OSError:
                        continue
                    if inode_key in seen_inodes:
                        continue
                    seen_inodes.add(inode_key)
                    results.append(str(resolved))
            return results

    def count_copilots(self) -> int:
        return len(self.list_copilots())

    # ------------------------------------------------------------------
    # Depot inventory, Campaign working state & Friend supports
    # ------------------------------------------------------------------

    def save_depot(self, snapshot_or_dict: DepotSnapshot | dict[str, Any] | list[dict[str, Any]]) -> DepotSnapshot:
        """Normalize and atomically persist depot snapshot with derived EXP/gacha totals."""
        raw_items: Any
        explicit_updated_at = ""
        if isinstance(snapshot_or_dict, DepotSnapshot):
            raw_items = [it.model_dump() for it in snapshot_or_dict.items]
            explicit_updated_at = snapshot_or_dict.updated_at
        elif isinstance(snapshot_or_dict, dict):
            raw_items = snapshot_or_dict.get("items", [])
            explicit_updated_at = str(snapshot_or_dict.get("updated_at") or "")
        elif isinstance(snapshot_or_dict, list):
            raw_items = snapshot_or_dict
        else:
            raise ValueError("depot payload must be DepotSnapshot, dict, or list")

        items: list[DepotItem] = []
        for row in raw_items or []:
            if isinstance(row, DepotItem):
                if row.count >= 0:
                    items.append(row)
                continue
            if not isinstance(row, dict):
                continue
            try:
                count = int(row.get("count", row.get("have", row.get("num", 0))))
            except (TypeError, ValueError):
                continue
            if count < 0:
                continue
            item_id = str(row.get("id") or row.get("itemId") or "").strip()
            name = str(row.get("name") or item_id).strip()
            if item_id or name:
                items.append(DepotItem(id=item_id, name=name, count=count))

        total_exp, permits_single, permits_ten, selectors = _compute_depot_derived(items)
        snap = DepotSnapshot(
            items=items,
            updated_at=explicit_updated_at or _utc_now_iso(),
            total_exp=total_exp,
            permits_single=permits_single,
            permits_ten=permits_ten,
            selector_tickets=selectors,
        )
        with self._lock:
            atomic_write_json(self._depot_path, snap.model_dump(mode="json"))
        return snap

    def get_depot(self) -> DepotSnapshot:
        with self._lock:
            raw = read_json_safe(self._depot_path, default={})
            if not isinstance(raw, dict):
                return DepotSnapshot()
            try:
                snap = DepotSnapshot.model_validate(raw)
            except Exception:
                return DepotSnapshot()
            if snap.items and snap.total_exp == 0 and snap.permits_single == 0 and snap.permits_ten == 0:
                total_exp, permits_single, permits_ten, selectors = _compute_depot_derived(snap.items)
                snap = snap.model_copy(
                    update={
                        "total_exp": total_exp,
                        "permits_single": permits_single,
                        "permits_ten": permits_ten,
                        "selector_tickets": selectors,
                    }
                )
            return snap

    def consume_depot_exp(self, used_exp: int) -> DepotSnapshot:
        """Optimistically decrement cached EXP cards after local operator leveling."""
        remaining = max(0, int(used_exp or 0))
        with self._lock:
            snap = self.get_depot()
            if remaining <= 0 or not snap.items:
                return snap
            items = [it.model_copy() for it in snap.items]
            # Spend largest/lowest-waste cards greedily from 2004 down to 2001.
            for card_id, card_name, card_val in (
                ("2004", "高级作战记录", 2000),
                ("2003", "中级作战记录", 1000),
                ("2002", "初级作战记录", 400),
                ("2001", "基础作战记录", 200),
            ):
                if remaining <= 0:
                    break
                for it in items:
                    if it.count <= 0:
                        continue
                    if it.id == card_id or it.name == card_name:
                        can_use = min(it.count, remaining // card_val)
                        if can_use > 0:
                            it.count -= can_use
                            remaining -= can_use * card_val
            # If small remainder < 200, consume one smallest remaining card.
            if remaining > 0:
                for card_id, card_name in (
                    ("2001", "基础作战记录"),
                    ("2002", "初级作战记录"),
                    ("2003", "中级作战记录"),
                    ("2004", "高级作战记录"),
                ):
                    used_small = False
                    for it in items:
                        if it.count > 0 and (it.id == card_id or it.name == card_name):
                            it.count -= 1
                            used_small = True
                            break
                    if used_small:
                        break
            return self.save_depot({"items": [it.model_dump() for it in items], "updated_at": snap.updated_at})

    def save_campaign_state(self, state: CampaignState | dict[str, Any]) -> CampaignState:
        if not isinstance(state, CampaignState):
            state = CampaignState.model_validate(state)
        stamped = state.model_copy(update={"updated_at": _utc_now_iso()})
        with self._lock:
            atomic_write_json(self._campaign_path, stamped.model_dump(mode="json"))
        return stamped

    def load_campaign_state(self) -> CampaignState:
        with self._lock:
            raw = read_json_safe(self._campaign_path, default={})
            if not isinstance(raw, dict):
                return CampaignState()
            try:
                return CampaignState.model_validate(raw)
            except Exception:
                return CampaignState()

    def save_friend_supports(self, units: list[FriendSupportUnit | dict[str, Any]]) -> list[FriendSupportUnit]:
        parsed: list[FriendSupportUnit] = []
        for row in units or []:
            if isinstance(row, FriendSupportUnit):
                if row.name.strip():
                    parsed.append(row)
            elif isinstance(row, dict) and str(row.get("name") or "").strip():
                parsed.append(FriendSupportUnit.model_validate(row))
        with self._lock:
            atomic_write_json(self._friend_supports_path, [u.model_dump(mode="json") for u in parsed])
        return parsed

    def get_friend_supports(self) -> list[FriendSupportUnit]:
        with self._lock:
            raw = read_json_safe(self._friend_supports_path, default=[])
            if not isinstance(raw, list):
                return []
            out: list[FriendSupportUnit] = []
            for row in raw:
                if not isinstance(row, dict):
                    continue
                try:
                    u = FriendSupportUnit.model_validate(row)
                    if u.name.strip():
                        out.append(u)
                except Exception:
                    continue
            return out

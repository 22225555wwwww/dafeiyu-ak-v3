"""Single-transaction SQLite WAL authoritative account ledger and same-revision views.

Implements the v3 accuracy specification:
- Single SQLite WAL transaction store (``account_ledger.sqlite3``) with synchronous
  in-transaction ``state_audit`` and ``idempotency_keys`` logs.
- All device I/O / OCR / MAA execution occurs OUTSIDE ledger transactions. Commits
  enforce ``(account_epoch, device_op_seq, idempotency_key)`` guards.
- Invariant gate against official ``playerApMap``, lexicographical ``(elite, level)``
  operator evolution, full-scan coverage checks, and official item-table mapping.
- Field-level quarantine for invalid legacy values (e.g. ``doctor_level=3, sanity_max=999``),
  allowing downward correction back to valid official values.
- Explicit separation of victory, star evidence (``None`` when unverified — NEVER default 3★),
  friend support usage, drill runs, and ``auto_deploy_unlocked``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache
import json
from pathlib import Path
import re
import shutil
import sqlite3
import threading
from typing import Any
import unicodedata

from ak_v3.contracts import AccountSnapshot, DepotItem, DepotSnapshot
from ak_v3.persistence import atomic_write_json, read_json_safe
from ak_v3.timeutil import local_tz, now_iso, now_local

_REPO_DATA_DIR = Path(__file__).resolve().parents[2] / "data"

_CURRENCY_ITEM_TO_FIELD: dict[str, str] = {
    "4001": "lmd",
    "4002": "originite",
    "4003": "orundum",
    "4004": "green_cert",
    "4005": "yellow_cert",
    "4006": "red_cert",
}

_EXP_CARD_VALUES: dict[str, int] = {
    "2001": 200,
    "2002": 400,
    "2003": 1000,
    "2004": 2000,
}

_SCALAR_INT_FIELDS: frozenset[str] = frozenset(
    {
        "doctor_level",
        "sanity_cur",
        "sanity_max",
        "lmd",
        "orundum",
        "originite",
        "green_cert",
        "yellow_cert",
        "red_cert",
        "credit",
    }
)
_ALL_SCALAR_FIELDS: frozenset[str] = _SCALAR_INT_FIELDS | frozenset({"current_main_stage"})
_FIELD_TTL_SECONDS: dict[str, int] = {
    "sanity_cur": 1800,
    "lmd": 1800,
    "orundum": 3600,
    "current_main_stage": 3600,
    "doctor_level": 21600,
    "sanity_max": 21600,
    "originite": 21600,
}
_DEPOT_TTL_SECONDS: int = 21600
_ROSTER_TTL_SECONDS: int = 21600
_PRECISE_LMD_PROTECT_WINDOW_S: int = 900
_DEFAULT_AP_OFFSETS: tuple[int, ...] = (0, 45, 75)
_DEFAULT_BASE_AP_TUPLE: tuple[int, ...] = (82, 84, 86, 88, 90, *range(91, 136))
_DEFAULT_MAX_AP_SET: frozenset[int] = frozenset(
    x + off for x in _DEFAULT_BASE_AP_TUPLE for off in _DEFAULT_AP_OFFSETS
)
_TRAINING_NAME_RE = re.compile(r"(?:特训邀请函|特训装置|技巧集)")
_FALLBACK_SELECTOR_RE = re.compile(r"(?:干员自选|干员聘用|干员兑换券|调用凭证|招募券|庆典干员凭证|资深干员.*凭证)")


@lru_cache(maxsize=4)
def _load_default_json(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
    return {}


@lru_cache(maxsize=1)
def _fallback_gamedata() -> Any | None:
    if (_REPO_DATA_DIR / "stages_compact.json").is_file() and (_REPO_DATA_DIR / "operators_compact.json").is_file():
        try:
            from ak_v3.gamedata import GameDataIndex

            return GameDataIndex(_REPO_DATA_DIR)
        except Exception:
            return None
    return None


def _default_rules() -> dict[str, Any]:
    return _load_default_json(str(_REPO_DATA_DIR / "progression_rules_compact.json"))


def _default_items() -> dict[str, dict[str, Any]]:
    raw = _load_default_json(str(_REPO_DATA_DIR / "items_compact.json"))
    return {str(k): v for k, v in raw.items() if isinstance(v, dict)}


def _norm_stage_code(raw: str) -> str:
    return unicodedata.normalize("NFKC", str(raw or "")).strip().upper()


def _utc_iso() -> str:
    return now_iso(timespec="seconds")


def _parse_iso_dt(raw: str) -> datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=local_tz())
    return dt


def _age_label(verified_at: str, now_dt: datetime) -> str:
    dt = _parse_iso_dt(verified_at)
    if dt is None:
        return "待核"
    secs = max(0, int((now_dt - dt.astimezone(now_dt.tzinfo or local_tz())).total_seconds()))
    if secs < 60:
        return f"{secs}s前"
    if secs < 3600:
        return f"{secs // 60}m前"
    return f"{secs // 3600}h前"


@dataclass(frozen=True, slots=True)
class FieldRecord:
    field: str
    value: Any
    status: str  # verified | estimated | stale | quarantined | unknown
    source: str = ""
    confidence: float = 0.0
    verified_at: str = ""
    evidence_seq: int = 0
    frame_seq: int = 0
    account_epoch: int = 1
    updated_revision: int = 0


@dataclass(frozen=True, slots=True)
class StageFact:
    server: str
    stage_id: str
    mode: str
    stage_code: str
    status: str  # unknown | locked | uncleared | cleared
    normal_stars: int | None
    used_support: bool
    auto_deploy_unlocked: bool
    challenge_cleared: bool
    first_clear_originite_claimed: bool
    run_id: str
    source: str
    verified_at: str
    updated_revision: int


@dataclass(frozen=True, slots=True)
class LedgerSnapshot:
    """Consistent single-revision view consumed by Strategist, ReAct, Web & AstrBot."""

    revision: int
    account_epoch: int
    device_op_seq: int
    server: str
    account_fingerprint: str
    fields: dict[str, FieldRecord] = field(default_factory=dict)
    roster: tuple[dict[str, Any], ...] = ()
    stages: dict[tuple[str, str, str], StageFact] = field(default_factory=dict)
    depot_items: tuple[dict[str, Any], ...] = ()
    depot_status: str = "unknown"
    depot_updated_at: str = ""
    roster_status: str = "unknown"
    roster_updated_at: str = ""
    estimated_sanity_cur: int = -1
    quarantined_fields: frozenset[str] = frozenset()
    stale_fields: frozenset[str] = frozenset()

    def to_account_snapshot(self) -> AccountSnapshot:
        """Project authoritative fields to AstrBot-compatible AccountSnapshot (quarantined -> -1)."""

        def _int_val(key: str) -> int:
            rec = self.fields.get(key)
            if rec is None or rec.status in ("quarantined", "unknown") or rec.value is None:
                return -1
            try:
                return int(rec.value)
            except (TypeError, ValueError):
                return -1

        main_rec = self.fields.get("current_main_stage")
        main_stage = ""
        if main_rec is not None and main_rec.status not in ("quarantined", "unknown") and main_rec.value:
            main_stage = str(main_rec.value).strip()

        sanity_val = self.estimated_sanity_cur if self.estimated_sanity_cur >= 0 else _int_val("sanity_cur")
        timestamps = [
            rec.verified_at
            for rec in self.fields.values()
            if rec.verified_at and rec.status in ("verified", "estimated", "stale")
        ]
        updated_at = max(timestamps) if timestamps else ""
        return AccountSnapshot(
            current_main_stage=main_stage,
            doctor_level=_int_val("doctor_level"),
            lmd=_int_val("lmd"),
            orundum=_int_val("orundum"),
            originite=_int_val("originite"),
            sanity_cur=sanity_val,
            sanity_max=_int_val("sanity_max"),
            updated_at=updated_at,
        )

    def cleared_stage_codes(self, *, mode: str = "normal") -> set[str]:
        return {
            fact.stage_code
            for fact in self.stages.values()
            if fact.mode == mode and fact.status == "cleared" and fact.stage_code
        }

    def verified_3star_codes(self) -> set[str]:
        return {
            fact.stage_code
            for fact in self.stages.values()
            if fact.mode == "normal" and fact.status == "cleared" and fact.normal_stars == 3 and fact.stage_code
        }

    def auto_deploy_codes(self) -> set[str]:
        return {
            fact.stage_code
            for fact in self.stages.values()
            if fact.mode == "normal" and fact.auto_deploy_unlocked and fact.stage_code
        }

    def cleared_stars_map(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for fact in self.stages.values():
            if fact.mode == "normal" and fact.status == "cleared" and fact.stage_code:
                stars = int(fact.normal_stars) if fact.normal_stars is not None else 0
                out[fact.stage_code] = max(out.get(fact.stage_code, 0), stars)
        return out

    def to_brief_dict(self, *, now_dt: datetime | None = None) -> dict[str, Any]:
        dt_now = now_dt or now_local()
        snap = self.to_account_snapshot()

        def _tag(key: str) -> str:
            rec = self.fields.get(key)
            if rec is None or rec.status == "unknown":
                return "未知"
            if rec.status == "quarantined":
                return "隔离待复测"
            if rec.status == "stale":
                return "陈旧待核"
            prefix = "推算" if rec.status == "estimated" else "实测"
            return f"{prefix} {_age_label(rec.verified_at, dt_now)}"

        main_rec = self.fields.get("current_main_stage")
        return {
            "revision": self.revision,
            "account_epoch": self.account_epoch,
            "server": self.server,
            "current_main_stage": snap.current_main_stage or "未知",
            "stage_tag": _tag("current_main_stage"),
            "stage_source": main_rec.source if main_rec is not None else "",
            "doctor_level": snap.doctor_level,
            "sanity": f"{snap.sanity_cur}/{snap.sanity_max}",
            "sanity_tag": _tag("sanity_cur"),
            "lmd": snap.lmd,
            "lmd_tag": _tag("lmd"),
            "orundum": snap.orundum,
            "originite": snap.originite,
            "quarantined_fields": sorted(self.quarantined_fields),
            "stale_fields": sorted(self.stale_fields),
            "box_count": len(self.roster),
            "roster_status": self.roster_status,
            "roster_age": _age_label(self.roster_updated_at, dt_now),
            "depot_status": self.depot_status,
            "depot_age": _age_label(self.depot_updated_at, dt_now),
            "verified_3star_count": len(self.verified_3star_codes()),
            "auto_deploy_count": len(self.auto_deploy_codes()),
        }


class AccountLedgerService:
    """Thread-safe single-transaction account state authority backed by SQLite WAL."""

    def __init__(
        self,
        base_dir: Path | str,
        *,
        gamedata: Any | None = None,
        maa_item_index_path: Path | str | None = None,
    ) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.base_dir / "account_ledger.sqlite3"
        self.gamedata = gamedata
        self._lock = threading.RLock()
        self._local_items = _default_items()
        self._local_rules = _default_rules()
        self._maa_item_index: dict[str, dict[str, Any]] = {}
        if maa_item_index_path is not None:
            raw_idx = read_json_safe(Path(maa_item_index_path), default=None)
            if isinstance(raw_idx, dict):
                self._maa_item_index = {str(k): v for k, v in raw_idx.items() if isinstance(v, dict)}

        self._conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._init_schema_locked()
            self._migrate_legacy_files_locked()

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_conn", None) is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None  # type: ignore[assignment]

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @contextmanager
    def _tx(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._conn is None:
                raise RuntimeError("AccountLedgerService database connection is closed")
            if write:
                self._conn.execute("BEGIN IMMEDIATE")
            else:
                self._conn.execute("BEGIN DEFERRED")
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                try:
                    self._conn.rollback()
                except Exception:
                    pass
                raise

    def _init_schema_locked(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS fact_fields (
                field TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                status TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT '',
                confidence REAL NOT NULL DEFAULT 0.0,
                verified_at TEXT NOT NULL DEFAULT '',
                evidence_seq INTEGER NOT NULL DEFAULT 0,
                frame_seq INTEGER NOT NULL DEFAULT 0,
                account_epoch INTEGER NOT NULL DEFAULT 1,
                updated_revision INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS roster_facts (
                char_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                rarity INTEGER NOT NULL DEFAULT 3,
                elite INTEGER NOT NULL DEFAULT 0,
                level INTEGER NOT NULL DEFAULT 1,
                potential INTEGER NOT NULL DEFAULT 1,
                own INTEGER NOT NULL DEFAULT 1,
                skill_level INTEGER,
                masteries_json TEXT NOT NULL DEFAULT '[]',
                module_stage INTEGER,
                trust INTEGER,
                status TEXT NOT NULL DEFAULT 'verified',
                source TEXT NOT NULL DEFAULT '',
                verified_at TEXT NOT NULL DEFAULT '',
                updated_revision INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS stage_facts (
                server TEXT NOT NULL,
                stage_id TEXT NOT NULL,
                mode TEXT NOT NULL,
                stage_code TEXT NOT NULL,
                status TEXT NOT NULL,
                normal_stars INTEGER,
                used_support INTEGER NOT NULL DEFAULT 0,
                auto_deploy_unlocked INTEGER NOT NULL DEFAULT 0,
                challenge_cleared INTEGER NOT NULL DEFAULT 0,
                first_clear_originite_claimed INTEGER NOT NULL DEFAULT 0,
                run_id TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT '',
                verified_at TEXT NOT NULL DEFAULT '',
                updated_revision INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (server, stage_id, mode)
            );
            CREATE TABLE IF NOT EXISTS depot_facts (
                item_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                classify_type TEXT NOT NULL DEFAULT '',
                count INTEGER NOT NULL DEFAULT 0,
                source TEXT NOT NULL DEFAULT '',
                verified_at TEXT NOT NULL DEFAULT '',
                updated_revision INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS operation_periods (
                server TEXT NOT NULL,
                period_type TEXT NOT NULL,
                period_key TEXT NOT NULL,
                op_key TEXT NOT NULL,
                value_json TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (server, period_type, period_key, op_key)
            );
            CREATE TABLE IF NOT EXISTS idempotency_keys (
                idempotency_key TEXT PRIMARY KEY,
                account_epoch INTEGER NOT NULL,
                committed_revision INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS state_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                revision INTEGER NOT NULL,
                account_epoch INTEGER NOT NULL,
                action TEXT NOT NULL,
                decision TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT '',
                payload_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS gacha_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                banner_type TEXT NOT NULL DEFAULT 'unknown',
                pulls INTEGER NOT NULL DEFAULT 1,
                cost_type TEXT NOT NULL DEFAULT 'unknown',
                orundum_spent INTEGER NOT NULL DEFAULT 0,
                permits_spent INTEGER NOT NULL DEFAULT 0,
                got_six_star INTEGER NOT NULL DEFAULT 0,
                operators_json TEXT NOT NULL DEFAULT '[]',
                notes TEXT NOT NULL DEFAULT ''
            );
            """
        )
        defaults = {
            "revision": "0",
            "account_epoch": "1",
            "device_op_seq": "0",
            "server": "CN_Official",
            "account_fingerprint": "",
            "last_mutation_at": "",
            "depot_status": "unknown",
            "depot_updated_at": "",
            "migrated_legacy": "0",
            "gacha_pity_count": "0",
            "newbie_banner_pulls": "0",
        }
        for k, v in defaults.items():
            self._conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)", (k, v))
        self._conn.commit()

    # ------------------------------------------------------------------
    # Official lookup & invariant helpers
    # ------------------------------------------------------------------

    def _valid_ap_max_set(self) -> frozenset[int]:
        if self.gamedata is not None and callable(getattr(self.gamedata, "valid_ap_max_values", None)):
            vals = self.gamedata.valid_ap_max_values()
            if vals:
                return frozenset(vals)
        ap_map = self._local_rules.get("player_ap_map")
        raw_offsets = self._local_rules.get("known_ap_offsets")
        offsets = (
            tuple(int(o) for o in raw_offsets if isinstance(o, (int, float)))
            if isinstance(raw_offsets, list) and raw_offsets
            else _DEFAULT_AP_OFFSETS
        )
        if isinstance(ap_map, list) and ap_map:
            return frozenset(int(x) + off for x in ap_map for off in offsets)
        return _DEFAULT_MAX_AP_SET

    def _expected_ap_max(self, doctor_level: int, *, ap_offset: int = 0) -> int | None:
        if self.gamedata is not None and callable(getattr(self.gamedata, "expected_ap_max", None)):
            try:
                res = self.gamedata.expected_ap_max(doctor_level, ap_offset=ap_offset)
            except TypeError:
                res = self.gamedata.expected_ap_max(doctor_level)
                if res is not None:
                    res = int(res) + int(ap_offset)
            if res is not None:
                return int(res)
        ap_map = self._local_rules.get("player_ap_map")
        if isinstance(ap_map, list) and 1 <= int(doctor_level) <= len(ap_map):
            return int(ap_map[int(doctor_level) - 1]) + int(ap_offset)
        return None

    def _is_valid_ap_pair(self, doctor_level: int, sanity_max: int) -> bool:
        if self.gamedata is not None and callable(getattr(self.gamedata, "is_valid_ap_pair", None)):
            return bool(self.gamedata.is_valid_ap_pair(doctor_level, sanity_max))
        lv = int(doctor_level)
        mx = int(sanity_max)
        if not (1 <= lv <= 120):
            return False
        ap_map = self._local_rules.get("player_ap_map")
        raw_offsets = self._local_rules.get("known_ap_offsets")
        offsets = (
            tuple(int(o) for o in raw_offsets if isinstance(o, (int, float)))
            if isinstance(raw_offsets, list) and raw_offsets
            else _DEFAULT_AP_OFFSETS
        )
        if isinstance(ap_map, list) and 1 <= lv <= len(ap_map):
            base = int(ap_map[lv - 1])
            return (mx - base) in offsets
        if 1 <= lv <= len(_DEFAULT_BASE_AP_TUPLE):
            base = _DEFAULT_BASE_AP_TUPLE[lv - 1]
            return (mx - base) in offsets
        base = _DEFAULT_BASE_AP_TUPLE[-1]
        return (mx - base) in offsets

    def _resolve_item_meta(self, item_id: str, raw_name: str = "") -> dict[str, Any]:
        iid = str(item_id or "").strip()
        meta: dict[str, Any] | None = None
        if self.gamedata is not None and callable(getattr(self.gamedata, "lookup_item", None)):
            meta = self.gamedata.lookup_item(iid) or (self.gamedata.lookup_item(raw_name) if raw_name else None)
        if meta is None:
            meta = self._local_items.get(iid)
        if meta is None and raw_name:
            for row in self._local_items.values():
                if row.get("name") == raw_name:
                    meta = row
                    break
        if meta is not None:
            return meta
        maa_row = self._maa_item_index.get(iid) if iid else None
        if isinstance(maa_row, dict) and maa_row.get("name"):
            name = str(maa_row["name"]).strip()
            return {
                "id": iid or name,
                "name": name,
                "classify_type": str(maa_row.get("classifyType") or ""),
                "item_type": "",
                "exp_value": _EXP_CARD_VALUES.get(iid, 0),
                "currency_key": _CURRENCY_ITEM_TO_FIELD.get(iid, ""),
                "is_training_voucher": bool(_TRAINING_NAME_RE.search(name)),
                "is_selector_ticket": bool(_FALLBACK_SELECTOR_RE.search(name) and not _TRAINING_NAME_RE.search(name)),
            }
        clean_name = str(raw_name or iid).strip()
        is_training = bool(_TRAINING_NAME_RE.search(clean_name))
        return {
            "id": iid or clean_name,
            "name": clean_name,
            "classify_type": "",
            "item_type": "",
            "exp_value": _EXP_CARD_VALUES.get(iid, 0),
            "currency_key": _CURRENCY_ITEM_TO_FIELD.get(iid, ""),
            "is_training_voucher": is_training,
            "is_selector_ticket": bool(_FALLBACK_SELECTOR_RE.search(clean_name) and not is_training),
        }

    def _resolve_stage_ids(self, stage_query: str) -> tuple[str, str]:
        clean = _norm_stage_code(stage_query)
        if not clean:
            return "", ""
        if self.gamedata is not None and callable(getattr(self.gamedata, "lookup_stage", None)):
            row = self.gamedata.lookup_stage(clean)
            if isinstance(row, dict) and row.get("code"):
                code = _norm_stage_code(str(row["code"]))
                sid = str(row.get("stage_id") or code).strip()
                return sid, code
        return clean, clean

    # ------------------------------------------------------------------
    # Low-level SQLite transaction helpers (caller holds tx lock)
    # ------------------------------------------------------------------

    @staticmethod
    def _meta_int(conn: sqlite3.Connection, key: str, default: int = 0) -> int:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return int(row["value"])
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _meta_str(conn: sqlite3.Connection, key: str, default: str = "") -> str:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else default

    @staticmethod
    def _set_meta(conn: sqlite3.Connection, key: str, value: Any) -> None:
        conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)),
        )

    def _bump_revision(self, conn: sqlite3.Connection) -> int:
        rev = self._meta_int(conn, "revision", 0) + 1
        self._set_meta(conn, "revision", rev)
        self._set_meta(conn, "last_mutation_at", _utc_iso())
        return rev

    def _audit(
        self,
        conn: sqlite3.Connection,
        *,
        revision: int,
        epoch: int,
        action: str,
        decision: str,
        reason: str = "",
        source: str = "",
        payload: dict[str, Any] | None = None,
    ) -> None:
        conn.execute(
            "INSERT INTO state_audit(ts, revision, account_epoch, action, decision, reason, source, payload_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                _utc_iso(),
                int(revision),
                int(epoch),
                action,
                decision,
                reason[:300],
                source[:80],
                json.dumps(payload or {}, ensure_ascii=False, default=str)[:1500],
            ),
        )

    @staticmethod
    def _upsert_field(
        conn: sqlite3.Connection,
        *,
        field: str,
        value: Any,
        status: str,
        source: str,
        confidence: float,
        verified_at: str,
        evidence_seq: int,
        frame_seq: int,
        epoch: int,
        revision: int,
    ) -> None:
        conn.execute(
            """
            INSERT INTO fact_fields(
                field, value_json, status, source, confidence, verified_at,
                evidence_seq, frame_seq, account_epoch, updated_revision
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(field) DO UPDATE SET
                value_json=excluded.value_json,
                status=excluded.status,
                source=excluded.source,
                confidence=excluded.confidence,
                verified_at=excluded.verified_at,
                evidence_seq=excluded.evidence_seq,
                frame_seq=excluded.frame_seq,
                account_epoch=excluded.account_epoch,
                updated_revision=excluded.updated_revision
            """,
            (
                field,
                json.dumps(value, ensure_ascii=False),
                status,
                source,
                float(confidence),
                verified_at,
                int(evidence_seq),
                int(frame_seq),
                int(epoch),
                int(revision),
            ),
        )

    def _get_field_row(self, conn: sqlite3.Connection, field: str) -> FieldRecord | None:
        row = conn.execute("SELECT * FROM fact_fields WHERE field = ?", (field,)).fetchone()
        if row is None:
            return None
        try:
            val = json.loads(row["value_json"])
        except Exception:
            val = None
        return FieldRecord(
            field=str(row["field"]),
            value=val,
            status=str(row["status"]),
            source=str(row["source"]),
            confidence=float(row["confidence"]),
            verified_at=str(row["verified_at"]),
            evidence_seq=int(row["evidence_seq"]),
            frame_seq=int(row["frame_seq"]),
            account_epoch=int(row["account_epoch"]),
            updated_revision=int(row["updated_revision"]),
        )

    # ------------------------------------------------------------------
    # Legacy one-time migration (with field-level quarantine!)
    # ------------------------------------------------------------------

    def _migrate_legacy_files_locked(self) -> None:
        if self._meta_str(self._conn, "migrated_legacy", "0") == "1":
            return
        now_s = _utc_iso()
        epoch = self._meta_int(self._conn, "account_epoch", 1)
        rev = self._meta_int(self._conn, "revision", 0)
        valid_ap = self._valid_ap_max_set()

        # 1. account_state.json -> fact_fields with field-level quarantine
        acc_path = self.base_dir / "account_state.json"
        if acc_path.is_file():
            raw_acc = read_json_safe(acc_path, default={})
            if isinstance(raw_acc, dict):
                upd_at = str(raw_acc.get("updated_at") or now_s)
                doc_lv = raw_acc.get("doctor_level")
                ap_max = raw_acc.get("sanity_max")
                for key in _ALL_SCALAR_FIELDS:
                    val = raw_acc.get(key)
                    if val is None:
                        continue
                    if isinstance(val, int) and val < 0:
                        continue
                    if isinstance(val, str) and not val.strip():
                        continue
                    status = "verified"
                    reason = ""
                    if key == "sanity_max":
                        try:
                            max_i = int(val)
                        except (TypeError, ValueError):
                            max_i = -1
                        if max_i not in valid_ap:
                            status = "quarantined"
                            reason = f"legacy sanity_max={max_i} not in official playerApMap"
                        elif isinstance(doc_lv, int) and doc_lv > 0:
                            if not self._is_valid_ap_pair(doc_lv, max_i):
                                status = "quarantined"
                                base_ap = self._expected_ap_max(doc_lv)
                                reason = f"legacy sanity_max={max_i} mismatches Lv.{doc_lv} base={base_ap}"
                    elif key == "doctor_level":
                        try:
                            lv_i = int(val)
                        except (TypeError, ValueError):
                            lv_i = -1
                        if not (1 <= lv_i <= 120):
                            status = "quarantined"
                            reason = f"legacy doctor_level={lv_i} out of [1..120]"
                    rev += 1
                    self._upsert_field(
                        self._conn,
                        field=key,
                        value=val,
                        status=status,
                        source="legacy_migrated",
                        confidence=0.6 if status == "verified" else 0.0,
                        verified_at=upd_at,
                        evidence_seq=0,
                        frame_seq=0,
                        epoch=epoch,
                        revision=rev,
                    )
                    if status == "quarantined":
                        self._audit(
                            self._conn,
                            revision=rev,
                            epoch=epoch,
                            action="migrate_legacy_field",
                            decision="quarantined",
                            reason=reason,
                            source="legacy_migrated",
                            payload={"field": key, "value": val},
                        )

        # 2. cleared_stages.json -> stage_facts
        cleared_path = self.base_dir / "cleared_stages.json"
        if cleared_path.is_file():
            raw_cleared = read_json_safe(cleared_path, default={})
            if isinstance(raw_cleared, dict):
                server = self._meta_str(self._conn, "server", "CN_Official")
                for raw_code, raw_stars in raw_cleared.items():
                    sid, scode = self._resolve_stage_ids(str(raw_code))
                    if not sid:
                        continue
                    try:
                        stars = max(1, min(3, int(raw_stars)))
                    except (TypeError, ValueError):
                        stars = None
                    rev += 1
                    self._conn.execute(
                        """
                        INSERT OR IGNORE INTO stage_facts(
                            server, stage_id, mode, stage_code, status, normal_stars,
                            used_support, auto_deploy_unlocked, challenge_cleared,
                            first_clear_originite_claimed, run_id, source, verified_at, updated_revision
                        ) VALUES (?, ?, 'normal', ?, 'cleared', ?, 0, ?, 0, 1, '', 'legacy_migrated', ?, ?)
                        """,
                        (server, sid, scode, stars, 1 if stars == 3 else 0, now_s, rev),
                    )

        # 3. operator_box.json -> roster_facts
        box_path = self.base_dir / "operator_box.json"
        if box_path.is_file():
            raw_box = read_json_safe(box_path, default=[])
            if isinstance(raw_box, dict) and isinstance(raw_box.get("operators"), list):
                raw_box = raw_box["operators"]
            if isinstance(raw_box, list):
                for row in raw_box:
                    if not isinstance(row, dict) or not row.get("own", True):
                        continue
                    name = str(row.get("name") or "").strip()
                    if not name:
                        continue
                    cid = str(row.get("id") or "").strip()
                    if not cid and self.gamedata is not None and callable(getattr(self.gamedata, "lookup_operator", None)):
                        gd_op = self.gamedata.lookup_operator(name) or {}
                        cid = str(gd_op.get("id") or "")
                    cid = cid or name
                    rev += 1
                    self._conn.execute(
                        """
                        INSERT OR IGNORE INTO roster_facts(
                            char_id, name, rarity, elite, level, potential, own,
                            status, source, verified_at, updated_revision
                        ) VALUES (?, ?, ?, ?, ?, ?, 1, 'verified', 'legacy_migrated', ?, ?)
                        """,
                        (
                            cid,
                            name,
                            int(row.get("rarity") or 3),
                            int(row.get("elite") or 0),
                            int(row.get("level") or 1),
                            int(row.get("potential") or 1),
                            now_s,
                            rev,
                        ),
                    )

                if raw_box:
                    self._set_meta(self._conn, "roster_status", "verified")
                    self._set_meta(self._conn, "roster_updated_at", now_s)

        # 4. depot_inventory.json -> depot_facts
        depot_path = self.base_dir / "depot_inventory.json"
        if depot_path.is_file():
            raw_depot = read_json_safe(depot_path, default={})
            if isinstance(raw_depot, dict) and isinstance(raw_depot.get("items"), list):
                dep_upd = str(raw_depot.get("updated_at") or now_s)
                for row in raw_depot["items"]:
                    if not isinstance(row, dict):
                        continue
                    try:
                        cnt = int(row.get("count", 0))
                    except (TypeError, ValueError):
                        continue
                    if cnt < 0:
                        continue
                    meta = self._resolve_item_meta(str(row.get("id") or ""), str(row.get("name") or ""))
                    iid = str(meta.get("id") or "").strip()
                    if not iid:
                        continue
                    rev += 1
                    self._conn.execute(
                        """
                        INSERT OR IGNORE INTO depot_facts(
                            item_id, name, classify_type, count, source, verified_at, updated_revision
                        ) VALUES (?, ?, ?, ?, 'legacy_migrated', ?, ?)
                        """,
                        (iid, meta["name"], meta.get("classify_type", ""), cnt, dep_upd, rev),
                    )
                if raw_depot["items"]:
                    self._set_meta(self._conn, "depot_status", "verified")
                    self._set_meta(self._conn, "depot_updated_at", dep_upd)

        self._set_meta(self._conn, "revision", rev)
        self._set_meta(self._conn, "migrated_legacy", "1")
        self._conn.commit()

    # ------------------------------------------------------------------
    # Public operations (acquisition happens OUTSIDE transactions!)
    # ------------------------------------------------------------------

    def begin_device_op(self) -> tuple[int, int]:
        """Allocate monotonic ``(account_epoch, device_op_seq)`` before starting device I/O."""
        with self._tx(write=True) as conn:
            epoch = self._meta_int(conn, "account_epoch", 1)
            seq = self._meta_int(conn, "device_op_seq", 0) + 1
            self._set_meta(conn, "device_op_seq", seq)
            return epoch, seq

    def _check_epoch_and_idempotency(
        self,
        conn: sqlite3.Connection,
        *,
        action: str,
        account_epoch: int | None,
        device_op_seq: int | None,
        idempotency_key: str,
        source: str,
    ) -> tuple[bool, str]:
        cur_epoch = self._meta_int(conn, "account_epoch", 1)
        cur_rev = self._meta_int(conn, "revision", 0)
        if account_epoch is not None and int(account_epoch) != cur_epoch:
            self._audit(
                conn,
                revision=cur_rev,
                epoch=cur_epoch,
                action=action,
                decision="rejected_stale_epoch",
                reason=f"callback epoch {account_epoch} != active epoch {cur_epoch}",
                source=source,
            )
            return False, f"过期账号代次回调已拦截（epoch={account_epoch}, active={cur_epoch}）"

        if idempotency_key:
            dup = conn.execute(
                "SELECT committed_revision FROM idempotency_keys WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if dup is not None:
                self._audit(
                    conn,
                    revision=cur_rev,
                    epoch=cur_epoch,
                    action=action,
                    decision="duplicate",
                    reason=f"idempotency_key={idempotency_key}",
                    source=source,
                )
                return False, f"重复幂等提交已忽略：{idempotency_key}"

        if device_op_seq is not None:
            latest_seq = self._meta_int(conn, "device_op_seq", 0)
            if int(device_op_seq) < latest_seq:
                self._audit(
                    conn,
                    revision=cur_rev,
                    epoch=cur_epoch,
                    action=action,
                    decision="rejected_stale_seq",
                    reason=f"device_op_seq={device_op_seq} < latest={latest_seq}",
                    source=source,
                )
                return False, f"过期设备操作序号已拦截（seq={device_op_seq} < {latest_seq}）"

        return True, ""

    def commit_telemetry(
        self,
        *,
        doctor_level: int | None = None,
        sanity_cur: int | None = None,
        sanity_max: int | None = None,
        lmd: int | None = None,
        orundum: int | None = None,
        originite: int | None = None,
        current_main_stage: str | None = None,
        source: str,
        confidence: float = 0.9,
        frame_seq: int = 0,
        captured_at: str = "",
        account_epoch: int | None = None,
        device_op_seq: int | None = None,
        idempotency_key: str = "",
        allow_overwrite_quarantined: bool = True,
    ) -> dict[str, Any]:
        """Validate & commit deterministic telemetry fields in one transaction."""
        ts = captured_at or _utc_iso()
        valid_ap = self._valid_ap_max_set()
        rejected: dict[str, str] = {}
        accepted: dict[str, Any] = {}

        with self._tx(write=True) as conn:
            ok, msg = self._check_epoch_and_idempotency(
                conn,
                action="commit_telemetry",
                account_epoch=account_epoch,
                device_op_seq=device_op_seq,
                idempotency_key=idempotency_key,
                source=source,
            )
            if not ok:
                return {"ok": False, "error": msg, "revision": self._meta_int(conn, "revision", 0)}

            epoch = self._meta_int(conn, "account_epoch", 1)
            cur_lv_rec = self._get_field_row(conn, "doctor_level")
            cur_max_rec = self._get_field_row(conn, "sanity_max")

            eff_lv = doctor_level
            if eff_lv is not None and not (1 <= int(eff_lv) <= 120):
                rejected["doctor_level"] = f"doctor_level={eff_lv} out of range 1..120"
                eff_lv = None

            eff_max = sanity_max
            if eff_max is not None:
                if int(eff_max) not in valid_ap:
                    rejected["sanity_max"] = f"sanity_max={eff_max} not in official playerApMap"
                    eff_max = None
                elif eff_lv is not None:
                    if not self._is_valid_ap_pair(int(eff_lv), int(eff_max)):
                        # If sanity_max already matches the ledger's verified sanity_max (crisp white-on-black pill),
                        # the contradictory doctor_level reading is the OCR glitch (e.g. background arch turning "6" -> "16").
                        if (
                            cur_max_rec is not None
                            and cur_max_rec.status in ("verified", "estimated")
                            and isinstance(cur_max_rec.value, int)
                            and int(cur_max_rec.value) == int(eff_max)
                        ):
                            rejected["doctor_level"] = (
                                f"doctor_level={eff_lv} mismatches verified sanity_max={eff_max}"
                            )
                            eff_lv = None
                        else:
                            base_ap = self._expected_ap_max(int(eff_lv))
                            rejected["sanity_max"] = f"sanity_max={eff_max} mismatches Lv.{eff_lv} base={base_ap}"
                            eff_max = None
                elif (
                    cur_lv_rec is not None
                    and cur_lv_rec.status in ("verified", "estimated")
                    and isinstance(cur_lv_rec.value, int)
                ):
                    if not self._is_valid_ap_pair(int(cur_lv_rec.value), int(eff_max)):
                        # Only terminal-style higher valid AP max marks doctor_level stale;
                        # if cur_max was quarantined we allow clean correction.
                        if cur_max_rec is not None and cur_max_rec.status == "quarantined":
                            pass
                        else:
                            # Mark doctor_level stale so next home scan reconciles level.
                            rev_st = self._bump_revision(conn)
                            self._upsert_field(
                                conn,
                                field="doctor_level",
                                value=cur_lv_rec.value,
                                status="stale",
                                source=cur_lv_rec.source,
                                confidence=cur_lv_rec.confidence,
                                verified_at=cur_lv_rec.verified_at,
                                evidence_seq=cur_lv_rec.evidence_seq,
                                frame_seq=cur_lv_rec.frame_seq,
                                epoch=epoch,
                                revision=rev_st,
                            )

            if eff_lv is not None:
                accepted["doctor_level"] = int(eff_lv)
            if eff_max is not None:
                accepted["sanity_max"] = int(eff_max)

            if sanity_cur is not None:
                if not (0 <= int(sanity_cur) <= 9999):
                    rejected["sanity_cur"] = f"sanity_cur={sanity_cur} out of bounds"
                else:
                    accepted["sanity_cur"] = int(sanity_cur)

            for curr_key, curr_val in (("lmd", lmd), ("orundum", orundum), ("originite", originite)):
                if curr_val is not None:
                    if int(curr_val) < 0:
                        rejected[curr_key] = f"{curr_key}={curr_val} < 0"
                    else:
                        accepted[curr_key] = int(curr_val)

            if current_main_stage is not None and str(current_main_stage).strip():
                norm_stg = _norm_stage_code(str(current_main_stage))
                gd = self.gamedata if (self.gamedata is not None and callable(getattr(self.gamedata, "lookup_stage", None))) else _fallback_gamedata()
                if gd is not None and callable(getattr(gd, "lookup_stage", None)):
                    srow = gd.lookup_stage(norm_stg)
                    if not isinstance(srow, dict) or not srow.get("code"):
                        rejected["current_main_stage"] = f"unknown stage_code={norm_stg!r}"
                    else:
                        accepted["current_main_stage"] = _norm_stage_code(str(srow["code"]))
                else:
                    accepted["current_main_stage"] = norm_stg

            rev = self._meta_int(conn, "revision", 0)
            if accepted:
                rev = self._bump_revision(conn)
                for field_name, val in accepted.items():
                    old_rec = self._get_field_row(conn, field_name)
                    if (
                        not allow_overwrite_quarantined
                        and old_rec is not None
                        and old_rec.status == "quarantined"
                    ):
                        rejected[field_name] = "overwrite of quarantined field disallowed"
                        continue
                    self._upsert_field(
                        conn,
                        field=field_name,
                        value=val,
                        status="verified",
                        source=source,
                        confidence=confidence,
                        verified_at=ts,
                        evidence_seq=int(device_op_seq or 0),
                        frame_seq=int(frame_seq),
                        epoch=epoch,
                        revision=rev,
                    )
                self._audit(
                    conn,
                    revision=rev,
                    epoch=epoch,
                    action="commit_telemetry",
                    decision="committed",
                    source=source,
                    payload={"accepted": accepted, "rejected": rejected, "frame_seq": frame_seq},
                )
            elif rejected:
                self._audit(
                    conn,
                    revision=rev,
                    epoch=epoch,
                    action="commit_telemetry",
                    decision="rejected",
                    reason="; ".join(rejected.values()),
                    source=source,
                    payload={"rejected": rejected},
                )

            if idempotency_key:
                conn.execute(
                    "INSERT OR IGNORE INTO idempotency_keys(idempotency_key, account_epoch, committed_revision, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (idempotency_key, epoch, rev, _utc_iso()),
                )

        if rejected and not accepted:
            return {"ok": False, "error": "; ".join(rejected.values()), "rejected": rejected, "revision": rev}
        self._mirror_legacy_snapshot()
        return {"ok": True, "accepted": accepted, "rejected": rejected, "revision": rev}

    def invalidate_fields(self, fields: Iterable[str], *, reason: str = "state_mutation") -> int:
        """Mark L1 fields stale immediately after a game action alters them."""
        targets = [f for f in fields if f in _ALL_SCALAR_FIELDS]
        if not targets:
            return 0
        with self._tx(write=True) as conn:
            epoch = self._meta_int(conn, "account_epoch", 1)
            changed = 0
            rev = self._meta_int(conn, "revision", 0)
            for field_name in targets:
                rec = self._get_field_row(conn, field_name)
                if rec is not None and rec.status in ("verified", "estimated"):
                    if changed == 0:
                        rev = self._bump_revision(conn)
                    changed += 1
                    self._upsert_field(
                        conn,
                        field=field_name,
                        value=rec.value,
                        status="stale",
                        source=rec.source,
                        confidence=rec.confidence,
                        verified_at=rec.verified_at,
                        evidence_seq=rec.evidence_seq,
                        frame_seq=rec.frame_seq,
                        epoch=epoch,
                        revision=rev,
                    )
            if changed:
                self._audit(
                    conn,
                    revision=rev,
                    epoch=epoch,
                    action="invalidate_fields",
                    decision="stale_marked",
                    reason=reason,
                    payload={"fields": targets},
                )
            return rev

    def invalidate_depot(self, *, reason: str = "state_mutation") -> int:
        """Mark depot inventory stale immediately after rewards, farming, gacha, or training."""
        with self._tx(write=True) as conn:
            cur_status = self._meta_str(conn, "depot_status", "unknown")
            rev = self._meta_int(conn, "revision", 0)
            if cur_status in ("verified", "estimated"):
                epoch = self._meta_int(conn, "account_epoch", 1)
                rev = self._bump_revision(conn)
                self._set_meta(conn, "depot_status", "stale")
                self._audit(
                    conn,
                    revision=rev,
                    epoch=epoch,
                    action="invalidate_depot",
                    decision="stale_marked",
                    reason=reason,
                    payload={"previous_status": cur_status},
                )
            return rev

    def invalidate_roster(self, *, reason: str = "state_mutation") -> int:
        """Mark operator box stale immediately after gacha, recruit, or external training."""
        with self._tx(write=True) as conn:
            cur_status = self._meta_str(conn, "roster_status", "unknown")
            has_rows = conn.execute("SELECT 1 FROM roster_facts LIMIT 1").fetchone() is not None
            rev = self._meta_int(conn, "revision", 0)
            if cur_status in ("verified", "estimated") or (cur_status == "unknown" and has_rows):
                epoch = self._meta_int(conn, "account_epoch", 1)
                rev = self._bump_revision(conn)
                self._set_meta(conn, "roster_status", "stale")
                self._audit(
                    conn,
                    revision=rev,
                    epoch=epoch,
                    action="invalidate_roster",
                    decision="stale_marked",
                    reason=reason,
                    payload={"previous_status": cur_status},
                )
            return rev

    def commit_box_scan(
        self,
        operators: Sequence[dict[str, Any]],
        *,
        scan_status: str = "complete",
        source: str = "maa_oper_box",
        account_epoch: int | None = None,
        device_op_seq: int | None = None,
        idempotency_key: str = "",
        enforce_monotonic: bool = True,
    ) -> dict[str, Any]:
        """Validate full OperBox scan and persist atomically."""
        cleaned = [dict(row) for row in (operators or ()) if isinstance(row, dict) and row.get("own", True)]
        if scan_status != "complete" or not cleaned:
            with self._tx(write=True) as conn:
                rev = self._meta_int(conn, "revision", 0)
                epoch = self._meta_int(conn, "account_epoch", 1)
                self._audit(
                    conn,
                    revision=rev,
                    epoch=epoch,
                    action="commit_box_scan",
                    decision="rejected",
                    reason=f"incomplete or empty box scan (status={scan_status}, count={len(cleaned)})",
                    source=source,
                )
            return {"ok": False, "error": f"OperBox 扫描不完整或为空（status={scan_status}, count={len(cleaned)}）"}

        now_s = _utc_iso()
        normalized: list[dict[str, Any]] = []
        for row in cleaned:
            name = str(row.get("name") or "").strip()
            if not name:
                continue
            cid = str(row.get("id") or "").strip()
            if not cid and self.gamedata is not None and callable(getattr(self.gamedata, "lookup_operator", None)):
                gd_op = self.gamedata.lookup_operator(name) or {}
                cid = str(gd_op.get("id") or "")
            cid = cid or name
            normalized.append(
                {
                    "id": cid,
                    "name": name,
                    "rarity": int(row.get("rarity") or 3),
                    "elite": int(row.get("elite") or 0),
                    "level": int(row.get("level") or 1),
                    "potential": int(row.get("potential") or 1),
                    "own": True,
                }
            )
        if not normalized:
            return {"ok": False, "error": "OperBox 缺少有效干员条目"}

        with self._tx(write=True) as conn:
            ok, msg = self._check_epoch_and_idempotency(
                conn,
                action="commit_box_scan",
                account_epoch=account_epoch,
                device_op_seq=device_op_seq,
                idempotency_key=idempotency_key,
                source=source,
            )
            if not ok:
                return {"ok": False, "error": msg}

            epoch = self._meta_int(conn, "account_epoch", 1)
            prev_rows = conn.execute("SELECT * FROM roster_facts").fetchall()
            prev_by_id = {str(r["char_id"]): r for r in prev_rows}

            if enforce_monotonic and prev_rows:
                # 1. Coverage check: >15% shrinkage or vanished 5*/6*
                if len(prev_rows) >= 6 and len(normalized) < int(len(prev_rows) * 0.85):
                    rev = self._meta_int(conn, "revision", 0)
                    reason = f"box count shrank >15%: {len(prev_rows)} -> {len(normalized)}"
                    self._audit(conn, revision=rev, epoch=epoch, action="commit_box_scan", decision="rejected", reason=reason, source=source)
                    return {"ok": False, "error": f"Box 人数异常骤降（{len(prev_rows)} -> {len(normalized)}），疑似漏截或已切换账号"}

                new_ids = {op["id"] for op in normalized}
                vanished_high = [
                    str(r["name"])
                    for r in prev_rows
                    if int(r["rarity"]) >= 5 and str(r["char_id"]) not in new_ids
                ]
                if vanished_high:
                    rev = self._meta_int(conn, "revision", 0)
                    reason = f"high-rarity operators vanished: {vanished_high[:5]}"
                    self._audit(conn, revision=rev, epoch=epoch, action="commit_box_scan", decision="rejected", reason=reason, source=source)
                    return {"ok": False, "error": f"已有高星干员消失（{', '.join(vanished_high[:5])}），疑似漏截或换号"}

                # 2. Monotonic lexicographical (elite, level) and potential per char_id!
                for op in normalized:
                    old = prev_by_id.get(op["id"])
                    if old is None:
                        continue
                    old_prog = (int(old["elite"]), int(old["level"]))
                    new_prog = (int(op["elite"]), int(op["level"]))
                    if new_prog < old_prog:
                        rev = self._meta_int(conn, "revision", 0)
                        reason = f"regression on {op['name']}: {old_prog} -> {new_prog}"
                        self._audit(conn, revision=rev, epoch=epoch, action="commit_box_scan", decision="rejected", reason=reason, source=source)
                        return {"ok": False, "error": f"干员 {op['name']} 练度异常倒退（{old_prog} -> {new_prog}）"}
                    if int(op["potential"]) < int(old["potential"]):
                        rev = self._meta_int(conn, "revision", 0)
                        reason = f"potential regression on {op['name']}: {old['potential']} -> {op['potential']}"
                        self._audit(conn, revision=rev, epoch=epoch, action="commit_box_scan", decision="rejected", reason=reason, source=source)
                        return {"ok": False, "error": f"干员 {op['name']} 潜能异常倒退"}

            new_six_star_acquired = False
            if prev_by_id:
                for op in normalized:
                    if int(op.get("rarity") or 0) >= 6:
                        old = prev_by_id.get(op["id"])
                        if old is None or int(op["potential"]) > int(old["potential"]):
                            new_six_star_acquired = True
                            break

            rev = self._bump_revision(conn)
            for op in normalized:
                old = prev_by_id.get(op["id"])
                skill_lv = int(old["skill_level"]) if old is not None and old["skill_level"] is not None else None
                mast_json = str(old["masteries_json"]) if old is not None else "[]"
                mod_stg = int(old["module_stage"]) if old is not None and old["module_stage"] is not None else None
                trust_v = int(old["trust"]) if old is not None and old["trust"] is not None else None
                conn.execute(
                    """
                    INSERT INTO roster_facts(
                        char_id, name, rarity, elite, level, potential, own,
                        skill_level, masteries_json, module_stage, trust,
                        status, source, verified_at, updated_revision
                    ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, 'verified', ?, ?, ?)
                    ON CONFLICT(char_id) DO UPDATE SET
                        name=excluded.name,
                        rarity=excluded.rarity,
                        elite=excluded.elite,
                        level=excluded.level,
                        potential=excluded.potential,
                        own=1,
                        status='verified',
                        source=excluded.source,
                        verified_at=excluded.verified_at,
                        updated_revision=excluded.updated_revision
                    """,
                    (
                        op["id"],
                        op["name"],
                        op["rarity"],
                        op["elite"],
                        op["level"],
                        op["potential"],
                        skill_lv,
                        mast_json,
                        mod_stg,
                        trust_v,
                        source,
                        now_s,
                        rev,
                    ),
                )
            self._set_meta(conn, "roster_status", "verified")
            self._set_meta(conn, "roster_updated_at", now_s)
            if new_six_star_acquired and self._meta_int(conn, "gacha_pity_count", 0) > 0:
                latest_pull = conn.execute(
                    "SELECT id, banner_type, got_six_star FROM gacha_history ORDER BY id DESC LIMIT 1"
                ).fetchone()
                if (
                    latest_pull is not None
                    and str(latest_pull["banner_type"] or "").lower() not in ("newbie", "limited")
                    and int(latest_pull["got_six_star"] or 0) == 0
                ):
                    conn.execute("UPDATE gacha_history SET got_six_star=1 WHERE id=?", (int(latest_pull["id"]),))
                    self._set_meta(conn, "gacha_pity_count", "0")
            if idempotency_key:
                conn.execute(
                    "INSERT OR IGNORE INTO idempotency_keys(idempotency_key, account_epoch, committed_revision, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (idempotency_key, epoch, rev, now_s),
                )
            self._audit(
                conn,
                revision=rev,
                epoch=epoch,
                action="commit_box_scan",
                decision="committed",
                source=source,
                payload={"count": len(normalized)},
            )

        self._mirror_legacy_box()
        return {"ok": True, "count": len(normalized), "revision": rev}

    def commit_operator_delta(
        self,
        operator_name: str,
        *,
        new_elite: int | None = None,
        new_level: int | None = None,
        new_skill_level: int | None = None,
        source: str = "local_raise",
    ) -> dict[str, Any]:
        """Update single operator progression incrementally without clobbering others."""
        clean_name = str(operator_name or "").strip()
        if not clean_name:
            return {"ok": False, "error": "missing operator_name"}
        now_s = _utc_iso()
        with self._tx(write=True) as conn:
            row = conn.execute("SELECT * FROM roster_facts WHERE name = ?", (clean_name,)).fetchone()
            if row is None:
                return {"ok": False, "error": f"operator {clean_name!r} not in roster"}
            cur_e, cur_lv = int(row["elite"]), int(row["level"])
            cur_sk = int(row["skill_level"]) if row["skill_level"] is not None else None
            tgt_e = cur_e if new_elite is None else int(new_elite)
            # Promoting in Arknights always resets operator level to 1 unless caller specifies post-promo level.
            if new_level is not None:
                tgt_lv = int(new_level)
            elif tgt_e > cur_e:
                tgt_lv = 1
            else:
                tgt_lv = cur_lv
            tgt_sk = cur_sk if new_skill_level is None else max(int(cur_sk or 1), int(new_skill_level))
            if (tgt_e, tgt_lv) < (cur_e, cur_lv):
                return {"ok": False, "error": f"operator regression denied: {(cur_e, cur_lv)} -> {(tgt_e, tgt_lv)}"}
            rev = self._bump_revision(conn)
            epoch = self._meta_int(conn, "account_epoch", 1)
            conn.execute(
                "UPDATE roster_facts SET elite=?, level=?, skill_level=?, status='estimated', source=?, verified_at=?, updated_revision=? WHERE char_id=?",
                (tgt_e, tgt_lv, tgt_sk, source, now_s, rev, row["char_id"]),
            )
            if self._meta_str(conn, "roster_status", "unknown") != "stale":
                self._set_meta(conn, "roster_status", "estimated")
            self._set_meta(conn, "roster_updated_at", now_s)
            self._audit(
                conn,
                revision=rev,
                epoch=epoch,
                action="commit_operator_delta",
                decision="committed",
                source=source,
                payload={
                    "operator": clean_name,
                    "from": [cur_e, cur_lv, cur_sk],
                    "to": [tgt_e, tgt_lv, tgt_sk],
                },
            )
        self._mirror_legacy_box()
        return {"ok": True, "revision": rev}

    def commit_depot_scan(
        self,
        items: Sequence[dict[str, Any]],
        *,
        scan_status: str = "complete",
        source: str = "maa_depot_scan",
        account_epoch: int | None = None,
        device_op_seq: int | None = None,
        idempotency_key: str = "",
        updated_at: str = "",
    ) -> dict[str, Any]:
        """Resolve item names via official items table, sync currencies atomically, and write audit."""
        if scan_status != "complete" or not items:
            with self._tx(write=True) as conn:
                rev = self._meta_int(conn, "revision", 0)
                epoch = self._meta_int(conn, "account_epoch", 1)
                self._audit(
                    conn,
                    revision=rev,
                    epoch=epoch,
                    action="commit_depot_scan",
                    decision="rejected",
                    reason=f"incomplete/empty depot scan (status={scan_status}, len={len(items)})",
                    source=source,
                )
            return {"ok": False, "error": f"仓库扫描不完整或为空（status={scan_status}）"}

        now_s = updated_at or _utc_iso()
        parsed_rows: list[dict[str, Any]] = []
        currency_updates: dict[str, int] = {}

        for raw in items:
            if not isinstance(raw, dict):
                continue
            raw_count = raw.get("count", raw.get("have", raw.get("num")))
            if raw_count is None or isinstance(raw_count, bool):
                continue
            try:
                cnt = int(raw_count)
            except (TypeError, ValueError):
                continue
            if cnt < 0:
                continue
            raw_id = str(raw.get("id") or raw.get("itemId") or "").strip()
            raw_name = str(raw.get("name") or "").strip()
            if not raw_id and not raw_name:
                continue
            meta = self._resolve_item_meta(raw_id, raw_name)
            iid = str(meta.get("id") or raw_id or raw_name).strip()
            parsed_rows.append(
                {
                    "id": iid,
                    "name": str(meta.get("name") or raw_name or iid),
                    "classify_type": str(meta.get("classify_type") or ""),
                    "count": cnt,
                    "meta": meta,
                }
            )
            ckey = str(meta.get("currency_key") or _CURRENCY_ITEM_TO_FIELD.get(iid, "")).strip()
            if ckey in _SCALAR_INT_FIELDS:
                currency_updates[ckey] = cnt

        if not parsed_rows:
            return {"ok": False, "error": "仓库扫描未包含有效数量条目"}

        with self._tx(write=True) as conn:
            ok, msg = self._check_epoch_and_idempotency(
                conn,
                action="commit_depot_scan",
                account_epoch=account_epoch,
                device_op_seq=device_op_seq,
                idempotency_key=idempotency_key,
                source=source,
            )
            if not ok:
                return {"ok": False, "error": msg}

            epoch = self._meta_int(conn, "account_epoch", 1)
            rev = self._bump_revision(conn)
            conn.execute("DELETE FROM depot_facts")
            for row in parsed_rows:
                conn.execute(
                    """
                    INSERT INTO depot_facts(item_id, name, classify_type, count, source, verified_at, updated_revision)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (row["id"], row["name"], row["classify_type"], row["count"], source, now_s, rev),
                )
            now_dt_parsed = _parse_iso_dt(now_s) or now_local()
            synced_currencies: dict[str, int] = {}
            for ckey, cval in currency_updates.items():
                # Guard: MAA Depot OCR truncates >=10,000 LMD ("1.1万" -> 11000).
                # Do NOT overwrite a fresh, verified exact LMD reading in the same 0.1万 bucket!
                if ckey == "lmd" and cval >= 10000 and cval % 1000 == 0:
                    existing_lmd = self._get_field_row(conn, "lmd")
                    if (
                        existing_lmd is not None
                        and existing_lmd.status == "verified"
                        and isinstance(existing_lmd.value, int)
                        and existing_lmd.value % 1000 != 0
                        and abs(int(existing_lmd.value) - int(cval)) < 1000
                    ):
                        old_dt = _parse_iso_dt(existing_lmd.verified_at)
                        if old_dt is not None:
                            age_s = abs((now_dt_parsed - old_dt.astimezone(now_dt_parsed.tzinfo or local_tz())).total_seconds())
                            if age_s <= _PRECISE_LMD_PROTECT_WINDOW_S:
                                continue
                self._upsert_field(
                    conn,
                    field=ckey,
                    value=cval,
                    status="verified",
                    source=source,
                    confidence=0.95,
                    verified_at=now_s,
                    evidence_seq=int(device_op_seq or 0),
                    frame_seq=0,
                    epoch=epoch,
                    revision=rev,
                )
                synced_currencies[ckey] = cval
            self._set_meta(conn, "depot_status", "verified")
            self._set_meta(conn, "depot_updated_at", now_s)
            if idempotency_key:
                conn.execute(
                    "INSERT OR IGNORE INTO idempotency_keys(idempotency_key, account_epoch, committed_revision, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (idempotency_key, epoch, rev, now_s),
                )
            self._audit(
                conn,
                revision=rev,
                epoch=epoch,
                action="commit_depot_scan",
                decision="committed",
                source=source,
                payload={"item_count": len(parsed_rows), "currencies": synced_currencies},
            )

        snap = self._mirror_legacy_depot()
        self._mirror_legacy_snapshot()
        return {"ok": True, "snapshot": snap, "currencies_synced": synced_currencies, "revision": rev}

    def commit_stage_result(
        self,
        *,
        stage_code: str,
        stage_id: str = "",
        mode: str = "normal",
        victory: bool = True,
        stars: int | None = None,
        used_support: bool = False,
        is_drill: bool = False,
        run_id: str = "",
        source: str = "battle_settlement",
        account_epoch: int | None = None,
        idempotency_key: str = "",
    ) -> dict[str, Any]:
        """Record battle settlement cleanly without fabricating missing 3★ evidence."""
        resolved_sid, resolved_code = self._resolve_stage_ids(stage_code)
        sid = str(stage_id or resolved_sid).strip()
        scode = resolved_code or _norm_stage_code(stage_code)
        clean_mode = str(mode or "normal").strip().lower() or "normal"
        if not sid:
            return {"ok": False, "error": "missing stage_code"}

        if is_drill or not victory:
            with self._tx(write=True) as conn:
                rev = self._meta_int(conn, "revision", 0)
                epoch = self._meta_int(conn, "account_epoch", 1)
                self._audit(
                    conn,
                    revision=rev,
                    epoch=epoch,
                    action="commit_stage_result",
                    decision="ignored_non_victory_or_drill",
                    reason=f"stage={scode}, is_drill={is_drill}, victory={victory}",
                    source=source,
                )
            return {"ok": True, "recorded": False, "reason": "drill_or_defeat"}

        if stars is not None:
            stars_val: int | None = max(1, min(3, int(stars)))
        else:
            stars_val = None

        now_s = _utc_iso()
        with self._tx(write=True) as conn:
            ok, msg = self._check_epoch_and_idempotency(
                conn,
                action="commit_stage_result",
                account_epoch=account_epoch,
                device_op_seq=None,
                idempotency_key=idempotency_key,
                source=source,
            )
            if not ok:
                return {"ok": False, "error": msg}

            server = self._meta_str(conn, "server", "CN_Official")
            epoch = self._meta_int(conn, "account_epoch", 1)
            prev = conn.execute(
                "SELECT * FROM stage_facts WHERE server=? AND stage_id=? AND mode=?",
                (server, sid, clean_mode),
            ).fetchone()

            prev_stars = int(prev["normal_stars"]) if prev is not None and prev["normal_stars"] is not None else None
            if prev_stars is not None and stars_val is not None:
                merged_stars: int | None = max(prev_stars, stars_val)
            elif stars_val is not None:
                merged_stars = stars_val
            else:
                merged_stars = prev_stars

            prev_auto = bool(prev is not None and int(prev["auto_deploy_unlocked"]) == 1)
            new_auto = prev_auto or bool(clean_mode == "normal" and stars_val == 3 and not used_support)
            prev_chal = bool(prev is not None and int(prev["challenge_cleared"]) == 1)
            new_chal = prev_chal or bool(clean_mode == "challenge")
            rev = self._bump_revision(conn)

            conn.execute(
                """
                INSERT INTO stage_facts(
                    server, stage_id, mode, stage_code, status, normal_stars,
                    used_support, auto_deploy_unlocked, challenge_cleared,
                    first_clear_originite_claimed, run_id, source, verified_at, updated_revision
                ) VALUES (?, ?, ?, ?, 'cleared', ?, ?, ?, ?, 1, ?, ?, ?, ?)
                ON CONFLICT(server, stage_id, mode) DO UPDATE SET
                    stage_code=excluded.stage_code,
                    status='cleared',
                    normal_stars=excluded.normal_stars,
                    used_support=excluded.used_support,
                    auto_deploy_unlocked=excluded.auto_deploy_unlocked,
                    challenge_cleared=excluded.challenge_cleared,
                    run_id=excluded.run_id,
                    source=excluded.source,
                    verified_at=excluded.verified_at,
                    updated_revision=excluded.updated_revision
                """,
                (
                    server,
                    sid,
                    clean_mode,
                    scode,
                    merged_stars,
                    1 if used_support else 0,
                    1 if new_auto else 0,
                    1 if new_chal else 0,
                    run_id,
                    source,
                    now_s,
                    rev,
                ),
            )
            if idempotency_key:
                conn.execute(
                    "INSERT OR IGNORE INTO idempotency_keys(idempotency_key, account_epoch, committed_revision, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (idempotency_key, epoch, rev, now_s),
                )
            self._audit(
                conn,
                revision=rev,
                epoch=epoch,
                action="commit_stage_result",
                decision="committed",
                source=source,
                payload={
                    "stage_code": scode,
                    "stage_id": sid,
                    "stars": merged_stars,
                    "used_support": used_support,
                    "auto_deploy_unlocked": new_auto,
                    "run_id": run_id,
                },
            )

        self._mirror_legacy_cleared()
        return {
            "ok": True,
            "recorded": True,
            "stage_code": scode,
            "stars": merged_stars,
            "auto_deploy_unlocked": new_auto,
            "revision": rev,
        }

    def unmark_stage(self, stage_code: str, *, source: str = "system_reconcile") -> bool:
        _, norm = self._resolve_stage_ids(stage_code)
        if not norm:
            return False
        with self._tx(write=True) as conn:
            server = self._meta_str(conn, "server", "CN_Official")
            epoch = self._meta_int(conn, "account_epoch", 1)
            cur = conn.execute(
                "DELETE FROM stage_facts WHERE server=? AND UPPER(stage_code)=?",
                (server, norm.upper()),
            )
            if cur.rowcount > 0:
                rev = self._bump_revision(conn)
                self._audit(
                    conn,
                    revision=rev,
                    epoch=epoch,
                    action="unmark_stage",
                    decision="committed",
                    source=source,
                    payload={"stage_code": norm},
                )
        if cur.rowcount > 0:
            self._mirror_legacy_cleared()
            return True
        return False

    def reconcile_main_stage(
        self,
        stage_code: str,
        *,
        source: str,
        confidence: float = 0.9,
        frame_seq: int = 0,
        account_epoch: int | None = None,
        device_op_seq: int | None = None,
        reason: str = "home_progress_reconcile",
    ) -> dict[str, Any]:
        """Reconcile authoritative uncleared main-story node and retract contradictory main-line clears."""
        gd = self.gamedata if (self.gamedata is not None and callable(getattr(self.gamedata, "main_stages_from", None))) else _fallback_gamedata()
        canonical = ""
        tail: list[dict[str, Any]] = []
        if gd is not None and callable(getattr(gd, "main_stages_from", None)):
            canonical, tail = gd.main_stages_from(str(stage_code or "").strip())

        if not canonical or not tail:
            with self._tx(write=True) as conn:
                rev = self._meta_int(conn, "revision", 0)
                epoch = self._meta_int(conn, "account_epoch", 1)
                self._audit(
                    conn,
                    revision=rev,
                    epoch=epoch,
                    action="reconcile_main_stage",
                    decision="rejected",
                    reason=f"invalid or non-mainline stage_code={stage_code!r}",
                    source=source,
                )
            return {"ok": False, "error": f"无效主线/教学关卡代号：{stage_code!r}"}

        tail_ids = {str(s.get("stage_id") or "").strip() for s in tail if s.get("stage_id")}
        tail_codes = {_norm_stage_code(str(s.get("code") or "")) for s in tail if s.get("code")}

        prereq_stages: list[dict[str, str]] = []
        prereqs_fn = getattr(gd, "stage_unlock_prereqs", None) if gd is not None else None
        lookup_fn = getattr(gd, "lookup_stage", None) if gd is not None else None
        if callable(prereqs_fn) and callable(lookup_fn):
            visited_prereqs: set[str] = {canonical.upper()}
            queue_prereqs: list[str] = [canonical]
            seen_ids: set[str] = set()
            steps = 0
            while queue_prereqs and steps < 300:
                cur_q = queue_prereqs.pop(0)
                steps += 1
                try:
                    raw_prereqs = list(prereqs_fn(cur_q) or ())
                except Exception:
                    raw_prereqs = []
                for pcode in raw_prereqs:
                    p_norm = _norm_stage_code(str(pcode or ""))
                    if not p_norm or p_norm.upper() in visited_prereqs:
                        continue
                    visited_prereqs.add(p_norm.upper())
                    queue_prereqs.append(p_norm)
                    prow = lookup_fn(p_norm)
                    if not isinstance(prow, dict) or prow.get("is_story_only"):
                        continue
                    psid = str(prow.get("stage_id") or "").strip()
                    p_canon = _norm_stage_code(str(prow.get("code") or p_norm))
                    if not psid or not p_canon or psid in seen_ids:
                        continue
                    if psid in tail_ids or p_canon in tail_codes:
                        continue
                    seen_ids.add(psid)
                    prereq_stages.append({"stage_id": psid, "stage_code": p_canon})

        now_s = _utc_iso()
        retracted: list[str] = []
        backfilled: list[str] = []

        with self._tx(write=True) as conn:
            ok, msg = self._check_epoch_and_idempotency(
                conn,
                action="reconcile_main_stage",
                account_epoch=account_epoch,
                device_op_seq=device_op_seq,
                idempotency_key="",
                source=source,
            )
            if not ok:
                return {"ok": False, "error": msg, "revision": self._meta_int(conn, "revision", 0)}

            server = self._meta_str(conn, "server", "CN_Official")
            epoch = self._meta_int(conn, "account_epoch", 1)
            rev = self._bump_revision(conn)

            self._upsert_field(
                conn,
                field="current_main_stage",
                value=canonical,
                status="verified",
                source=source,
                confidence=float(confidence),
                verified_at=now_s,
                evidence_seq=int(device_op_seq or 0),
                frame_seq=int(frame_seq),
                epoch=epoch,
                revision=rev,
            )

            rows = conn.execute(
                "SELECT stage_id, stage_code FROM stage_facts WHERE server = ? AND mode = 'normal'",
                (server,),
            ).fetchall()
            existing_ids: set[str] = set()
            for r in rows:
                sid = str(r["stage_id"] or "").strip()
                scode = _norm_stage_code(str(r["stage_code"] or ""))
                if sid in tail_ids or scode in tail_codes:
                    conn.execute(
                        "DELETE FROM stage_facts WHERE server = ? AND stage_id = ? AND mode = 'normal'",
                        (server, sid),
                    )
                    retracted.append(str(r["stage_code"] or sid))
                elif sid:
                    existing_ids.add(sid)

            for item in prereq_stages:
                psid = item["stage_id"]
                pcode = item["stage_code"]
                if psid in existing_ids:
                    continue
                conn.execute(
                    """
                    INSERT OR IGNORE INTO stage_facts(
                        server, stage_id, mode, stage_code, status, normal_stars,
                        used_support, auto_deploy_unlocked, challenge_cleared,
                        first_clear_originite_claimed, run_id, source, verified_at, updated_revision
                    ) VALUES (?, ?, 'normal', ?, 'cleared', NULL, 0, 0, 0, 1, '', 'reconcile_prereq_inferred', ?, ?)
                    """,
                    (server, psid, pcode, now_s, rev),
                )
                existing_ids.add(psid)
                backfilled.append(pcode)

            self._audit(
                conn,
                revision=rev,
                epoch=epoch,
                action="reconcile_main_stage",
                decision="committed",
                reason=reason,
                source=source,
                payload={
                    "current_main_stage": canonical,
                    "retracted_stages": retracted,
                    "backfilled_stages": backfilled,
                },
            )

        self._mirror_legacy_snapshot()
        self._mirror_legacy_cleared()
        return {
            "ok": True,
            "current_main_stage": canonical,
            "retracted_stages": retracted,
            "backfilled_stages": backfilled,
            "revision": rev,
        }

    def rebind_account(
        self,
        *,
        server: str = "CN_Official",
        account_fingerprint: str,
        reason: str = "account_switch",
    ) -> dict[str, Any]:
        """Archive current ledger snapshot and start a clean epoch for a switched account."""
        clean_fp = str(account_fingerprint or "").strip()
        if not clean_fp:
            return {"ok": False, "error": "account_fingerprint required"}
        ts_dir = now_local().strftime("%Y%m%d_%H%M%S")
        archive_dir = self.base_dir / "archive" / ts_dir
        archive_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("account_state.json", "cleared_stages.json", "operator_box.json", "depot_inventory.json"):
            src = self.base_dir / fname
            if src.is_file():
                shutil.copy2(src, archive_dir / fname)

        with self._tx(write=True) as conn:
            old_epoch = self._meta_int(conn, "account_epoch", 1)
            new_epoch = old_epoch + 1
            rev = self._bump_revision(conn)
            conn.execute("DELETE FROM fact_fields")
            conn.execute("DELETE FROM roster_facts")
            conn.execute("DELETE FROM stage_facts")
            conn.execute("DELETE FROM depot_facts")
            conn.execute("DELETE FROM operation_periods")
            conn.execute("DELETE FROM gacha_history")
            self._set_meta(conn, "account_epoch", new_epoch)
            self._set_meta(conn, "server", server)
            self._set_meta(conn, "account_fingerprint", clean_fp)
            self._set_meta(conn, "depot_status", "unknown")
            self._set_meta(conn, "depot_updated_at", "")
            self._set_meta(conn, "roster_status", "unknown")
            self._set_meta(conn, "roster_updated_at", "")
            self._set_meta(conn, "gacha_pity_count", "0")
            self._set_meta(conn, "newbie_banner_pulls", "0")
            self._audit(
                conn,
                revision=rev,
                epoch=new_epoch,
                action="rebind_account",
                decision="committed",
                reason=reason,
                source="system",
                payload={"server": server, "fingerprint": clean_fp, "archive_dir": str(archive_dir)},
            )

        self._mirror_legacy_snapshot()
        self._mirror_legacy_cleared()
        self._mirror_legacy_box()
        self._mirror_legacy_depot()
        return {"ok": True, "account_epoch": new_epoch, "archive_dir": str(archive_dir), "revision": rev}

    def ensure_account_fingerprint(self, fingerprint: str, *, source: str = "hud_roi:home") -> dict[str, Any]:
        """Bind or verify the non-destructive observed Doctor UID fingerprint."""
        fp = str(fingerprint or "").strip()
        if not fp:
            return {"ok": False, "status": "empty"}
        with self._tx(write=True) as conn:
            cur = self._meta_str(conn, "account_fingerprint", "").strip()
            rev = self._meta_int(conn, "revision", 0)
            epoch = self._meta_int(conn, "account_epoch", 1)
            if not cur:
                rev = self._bump_revision(conn)
                self._set_meta(conn, "account_fingerprint", fp)
                self._audit(
                    conn,
                    revision=rev,
                    epoch=epoch,
                    action="bind_fingerprint",
                    decision="committed",
                    source=source,
                    payload={"fingerprint": fp},
                )
                return {"ok": True, "status": "bound", "fingerprint": fp, "revision": rev}
            if cur == fp:
                return {"ok": True, "status": "matched", "fingerprint": fp}
            self._audit(
                conn,
                revision=rev,
                epoch=epoch,
                action="bind_fingerprint",
                decision="warning_mismatch",
                reason=f"observed fingerprint {fp} differs from stored {cur}",
                source=source,
                payload={"stored": cur, "observed": fp},
            )
            return {"ok": False, "status": "mismatch", "stored": cur, "observed": fp}

    def record_operation_period(
        self,
        *,
        period_type: str,
        period_key: str,
        op_key: str,
        value: Any,
        source: str = "maa_daily",
    ) -> int:
        now_s = _utc_iso()
        with self._tx(write=True) as conn:
            server = self._meta_str(conn, "server", "CN_Official")
            rev = self._bump_revision(conn)
            epoch = self._meta_int(conn, "account_epoch", 1)
            conn.execute(
                """
                INSERT INTO operation_periods(server, period_type, period_key, op_key, value_json, source, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(server, period_type, period_key, op_key) DO UPDATE SET
                    value_json=excluded.value_json,
                    source=excluded.source,
                    updated_at=excluded.updated_at
                """,
                (server, period_type, period_key, op_key, json.dumps(value, ensure_ascii=False), source, now_s),
            )
            self._audit(
                conn,
                revision=rev,
                epoch=epoch,
                action="record_operation_period",
                decision="committed",
                source=source,
                payload={"period": f"{period_type}:{period_key}", "op_key": op_key, "value": value},
            )
            return rev

    def get_operation_period(self, *, period_type: str, period_key: str, op_key: str, default: Any = None) -> Any:
        with self._tx(write=False) as conn:
            server = self._meta_str(conn, "server", "CN_Official")
            row = conn.execute(
                "SELECT value_json FROM operation_periods WHERE server=? AND period_type=? AND period_key=? AND op_key=?",
                (server, period_type, period_key, op_key),
            ).fetchone()
            if row is None:
                return default
            try:
                return json.loads(row["value_json"])
            except Exception:
                return default

    def get_audit_entries(self, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._tx(write=False) as conn:
            rows = conn.execute(
                "SELECT id, ts, revision, account_epoch, action, decision, reason, source, payload_json "
                "FROM state_audit ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in reversed(rows):
            try:
                payload = json.loads(r["payload_json"])
            except Exception:
                payload = {}
            out.append(
                {
                    "id": int(r["id"]),
                    "ts": str(r["ts"]),
                    "revision": int(r["revision"]),
                    "account_epoch": int(r["account_epoch"]),
                    "action": str(r["action"]),
                    "decision": str(r["decision"]),
                    "reason": str(r["reason"]),
                    "source": str(r["source"]),
                    "payload": payload,
                }
            )
        return out

    # ------------------------------------------------------------------
    # Single-revision consistent read view
    # ------------------------------------------------------------------

    def read_snapshot(self, *, now_dt: datetime | None = None) -> LedgerSnapshot:
        """Read a single-revision snapshot of all account facts in one SQLite read txn."""
        dt_now = now_dt or now_local()
        with self._tx(write=False) as conn:
            rev = self._meta_int(conn, "revision", 0)
            epoch = self._meta_int(conn, "account_epoch", 1)
            seq = self._meta_int(conn, "device_op_seq", 0)
            server = self._meta_str(conn, "server", "CN_Official")
            fp = self._meta_str(conn, "account_fingerprint", "")
            depot_status = self._meta_str(conn, "depot_status", "unknown")
            depot_updated_at = self._meta_str(conn, "depot_updated_at", "")
            roster_status = self._meta_str(conn, "roster_status", "unknown")
            roster_updated_at = self._meta_str(conn, "roster_updated_at", "")

            fields: dict[str, FieldRecord] = {}
            quarantined: set[str] = set()
            stale: set[str] = set()
            for r in conn.execute("SELECT * FROM fact_fields").fetchall():
                try:
                    val = json.loads(r["value_json"])
                except Exception:
                    val = None
                eff_status = str(r["status"])
                field_name = str(r["field"])
                ver_at = str(r["verified_at"])
                ttl_s = _FIELD_TTL_SECONDS.get(field_name, 0)
                if ttl_s > 0 and eff_status in ("verified", "estimated"):
                    vdt = _parse_iso_dt(ver_at)
                    if vdt is not None:
                        age_s = (dt_now - vdt.astimezone(dt_now.tzinfo or local_tz())).total_seconds()
                        if age_s > ttl_s:
                            eff_status = "stale"
                rec = FieldRecord(
                    field=field_name,
                    value=val,
                    status=eff_status,
                    source=str(r["source"]),
                    confidence=float(r["confidence"]),
                    verified_at=ver_at,
                    evidence_seq=int(r["evidence_seq"]),
                    frame_seq=int(r["frame_seq"]),
                    account_epoch=int(r["account_epoch"]),
                    updated_revision=int(r["updated_revision"]),
                )
                fields[rec.field] = rec
                if rec.status == "quarantined":
                    quarantined.add(rec.field)
                elif rec.status == "stale":
                    stale.add(rec.field)

            roster_list: list[dict[str, Any]] = []
            roster_latest_ts = ""
            roster_has_est = False
            for r in conn.execute("SELECT * FROM roster_facts ORDER BY rarity DESC, elite DESC, level DESC, name ASC").fetchall():
                r_ts = str(r["verified_at"] or "")
                if r_ts and r_ts > roster_latest_ts:
                    roster_latest_ts = r_ts
                if str(r["status"] or "") == "estimated":
                    roster_has_est = True
                roster_list.append(
                    {
                        "id": str(r["char_id"]),
                        "name": str(r["name"]),
                        "rarity": int(r["rarity"]),
                        "elite": int(r["elite"]),
                        "level": int(r["level"]),
                        "potential": int(r["potential"]),
                        "own": bool(int(r["own"])),
                        "skill_level": r["skill_level"],
                        "masteries": json.loads(r["masteries_json"]) if r["masteries_json"] else [],
                        "module_stage": r["module_stage"],
                        "trust": r["trust"],
                    }
                )
            if not roster_updated_at and roster_latest_ts:
                roster_updated_at = roster_latest_ts
            if roster_status == "unknown" and roster_list:
                roster_status = "estimated" if roster_has_est else "verified"

            if depot_status in ("verified", "estimated") and depot_updated_at:
                d_dt = _parse_iso_dt(depot_updated_at)
                if d_dt is not None:
                    d_age = (dt_now - d_dt.astimezone(dt_now.tzinfo or local_tz())).total_seconds()
                    if d_age > _DEPOT_TTL_SECONDS:
                        depot_status = "stale"
            if roster_status in ("verified", "estimated") and roster_updated_at:
                r_dt = _parse_iso_dt(roster_updated_at)
                if r_dt is not None:
                    r_age = (dt_now - r_dt.astimezone(dt_now.tzinfo or local_tz())).total_seconds()
                    if r_age > _ROSTER_TTL_SECONDS:
                        roster_status = "stale"

            stages_dict: dict[tuple[str, str, str], StageFact] = {}
            for r in conn.execute("SELECT * FROM stage_facts").fetchall():
                sf = StageFact(
                    server=str(r["server"]),
                    stage_id=str(r["stage_id"]),
                    mode=str(r["mode"]),
                    stage_code=str(r["stage_code"]),
                    status=str(r["status"]),
                    normal_stars=int(r["normal_stars"]) if r["normal_stars"] is not None else None,
                    used_support=bool(int(r["used_support"])),
                    auto_deploy_unlocked=bool(int(r["auto_deploy_unlocked"])),
                    challenge_cleared=bool(int(r["challenge_cleared"])),
                    first_clear_originite_claimed=bool(int(r["first_clear_originite_claimed"])),
                    run_id=str(r["run_id"]),
                    source=str(r["source"]),
                    verified_at=str(r["verified_at"]),
                    updated_revision=int(r["updated_revision"]),
                )
                stages_dict[(sf.server, sf.stage_id, sf.mode)] = sf

            depot_list: list[dict[str, Any]] = []
            for r in conn.execute("SELECT * FROM depot_facts ORDER BY count DESC, item_id ASC").fetchall():
                depot_list.append(
                    {
                        "id": str(r["item_id"]),
                        "name": str(r["name"]),
                        "classify_type": str(r["classify_type"]),
                        "count": int(r["count"]),
                    }
                )

        # Compute estimated current sanity cleanly:
        # - ONLY when cur < max does natural regen (+1 / 360s) apply, capped at sanity_max.
        # - When cur >= max (overflow), preserve exact overflow without capping or adding!
        est_sanity = -1
        sc_rec = fields.get("sanity_cur")
        sm_rec = fields.get("sanity_max")
        if sc_rec is not None and sc_rec.status not in ("quarantined", "unknown") and isinstance(sc_rec.value, int):
            base_cur = int(sc_rec.value)
            est_sanity = base_cur
            if (
                sm_rec is not None
                and sm_rec.status not in ("quarantined", "unknown")
                and isinstance(sm_rec.value, int)
                and int(sm_rec.value) > 0
                and base_cur < int(sm_rec.value)
            ):
                verified_dt = _parse_iso_dt(sc_rec.verified_at)
                if verified_dt is not None:
                    elapsed_s = max(0.0, (dt_now - verified_dt.astimezone(dt_now.tzinfo or local_tz())).total_seconds())
                    gained = int(elapsed_s // 360.0)
                    est_sanity = min(int(sm_rec.value), base_cur + gained)

        return LedgerSnapshot(
            revision=rev,
            account_epoch=epoch,
            device_op_seq=seq,
            server=server,
            account_fingerprint=fp,
            fields=fields,
            roster=tuple(roster_list),
            stages=stages_dict,
            depot_items=tuple(depot_list),
            depot_status=depot_status,
            depot_updated_at=depot_updated_at,
            roster_status=roster_status,
            roster_updated_at=roster_updated_at,
            estimated_sanity_cur=est_sanity,
            quarantined_fields=frozenset(quarantined),
            stale_fields=frozenset(stale),
        )

    def build_depot_snapshot(self) -> DepotSnapshot:
        snap = self.read_snapshot()
        items = [DepotItem(id=it["id"], name=it["name"], count=it["count"]) for it in snap.depot_items]
        total_exp = 0
        permits_single = 0
        permits_ten = 0
        selectors: list[str] = []
        for it in items:
            if it.count <= 0:
                continue
            meta = self._resolve_item_meta(it.id, it.name)
            exp_unit = int(meta.get("exp_value") or _EXP_CARD_VALUES.get(it.id, 0) or 0)
            if exp_unit > 0:
                total_exp += exp_unit * it.count
            if it.id == "7003" or meta.get("currency_key") == "permit_single" or it.name == "寻访凭证":
                permits_single += it.count
            elif it.id == "7004" or meta.get("currency_key") == "permit_ten" or it.name == "十连寻访凭证":
                permits_ten += it.count
            elif meta.get("is_selector_ticket"):
                selectors.append(f"{meta['name']}×{it.count}" if it.count > 1 else str(meta["name"]))
        return DepotSnapshot(
            items=items,
            updated_at=snap.depot_updated_at,
            total_exp=total_exp,
            permits_single=permits_single,
            permits_ten=permits_ten,
            selector_tickets=selectors,
        )

    def consume_depot_exp(self, used_exp: int, *, reason: str = "local_levelup") -> DepotSnapshot:
        """Decrement cached EXP cards and mark depot as estimated (NEVER reuse old L1 timestamp as verified!)."""
        remaining = max(0, int(used_exp or 0))
        if remaining <= 0:
            return self.build_depot_snapshot()

        now_s = _utc_iso()
        with self._tx(write=True) as conn:
            rows = conn.execute("SELECT * FROM depot_facts ORDER BY item_id DESC").fetchall()
            if not rows:
                return DepotSnapshot()
            counts = {str(r["item_id"]): dict(r) for r in rows}

            def _find_card_id(cid: str, cname: str) -> str | None:
                if cid in counts:
                    return cid
                for k, v in counts.items():
                    if str(v.get("name")) == cname:
                        return k
                return None

            modified_keys: set[str] = set()
            for cid, cname, val in (
                ("2004", "高级作战记录", 2000),
                ("2003", "中级作战记录", 1000),
                ("2002", "初级作战记录", 400),
                ("2001", "基础作战记录", 200),
            ):
                if remaining <= 0:
                    break
                key = _find_card_id(cid, cname)
                if key and int(counts[key]["count"]) > 0:
                    use_n = min(int(counts[key]["count"]), remaining // val)
                    if use_n > 0:
                        counts[key]["count"] = int(counts[key]["count"]) - use_n
                        modified_keys.add(key)
                        remaining -= use_n * val

            if remaining > 0:
                for cid, cname in (
                    ("2001", "基础作战记录"),
                    ("2002", "初级作战记录"),
                    ("2003", "中级作战记录"),
                    ("2004", "高级作战记录"),
                ):
                    key = _find_card_id(cid, cname)
                    if key and int(counts[key]["count"]) > 0:
                        counts[key]["count"] = int(counts[key]["count"]) - 1
                        modified_keys.add(key)
                        break

            rev = self._bump_revision(conn)
            epoch = self._meta_int(conn, "account_epoch", 1)
            for k in modified_keys:
                v = counts[k]
                conn.execute(
                    "UPDATE depot_facts SET count=?, source='estimated_consume', verified_at=?, updated_revision=? WHERE item_id=?",
                    (int(v["count"]), now_s, rev, k),
                )
            cur_status = self._meta_str(conn, "depot_status", "unknown")
            if cur_status != "stale":
                self._set_meta(conn, "depot_status", "estimated")
                self._set_meta(conn, "depot_updated_at", now_s)
            self._audit(
                conn,
                revision=rev,
                epoch=epoch,
                action="consume_depot_exp",
                decision="estimated_decrement",
                reason=reason,
                source="estimated_consume",
                payload={"requested_exp": int(used_exp or 0)},
            )

        return self._mirror_legacy_depot()

    def record_gacha_pull(
        self,
        pulls: int,
        *,
        banner_type: str = "standard",
        cost_type: str = "orundum",
        orundum_spent: int = 0,
        permits_spent: int = 0,
        got_six_star: bool = False,
        operators: Sequence[str] = (),
        notes: str = "",
    ) -> dict[str, Any]:
        """Atomically log gacha pulls and update soft-pity / newbie counters in WAL ledger."""
        cnt = max(1, int(pulls or 1))
        btype = str(banner_type or "standard").strip().lower() or "standard"
        now_s = now_iso()
        ops_clean = [str(o).strip() for o in (operators or ()) if str(o).strip()]
        with self._tx(write=True) as conn:
            rev = self._bump_revision(conn)
            epoch = self._meta_int(conn, "account_epoch", 1)
            cur_pity = self._meta_int(conn, "gacha_pity_count", 0)
            shares_standard_pity = btype not in ("newbie", "limited")
            if shares_standard_pity:
                new_pity = 0 if got_six_star else (cur_pity + cnt)
            else:
                new_pity = cur_pity
            newbie_pulls = self._meta_int(conn, "newbie_banner_pulls", 0)
            if btype == "newbie":
                newbie_pulls += cnt
            conn.execute(
                """
                INSERT INTO gacha_history(
                    ts, banner_type, pulls, cost_type, orundum_spent, permits_spent, got_six_star, operators_json, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_s,
                    btype,
                    cnt,
                    str(cost_type or "unknown"),
                    max(0, int(orundum_spent or 0)),
                    max(0, int(permits_spent or 0)),
                    1 if got_six_star else 0,
                    json.dumps(ops_clean, ensure_ascii=False),
                    str(notes or "")[:200],
                ),
            )
            self._set_meta(conn, "gacha_pity_count", str(new_pity))
            self._set_meta(conn, "newbie_banner_pulls", str(newbie_pulls))
            self._audit(
                conn,
                revision=rev,
                epoch=epoch,
                action="record_gacha_pull",
                decision="committed",
                reason=f"{btype} x{cnt}",
                source="gacha_ledger",
                payload={"pity_count": new_pity, "got_six_star": bool(got_six_star)},
            )
        return self.get_gacha_summary()

    def get_gacha_summary(self) -> dict[str, Any]:
        """Return persisted gacha pity counter and recent pull history."""
        with self._tx(write=False) as conn:
            row_pity = conn.execute("SELECT value FROM meta WHERE key='gacha_pity_count'").fetchone()
            row_newbie = conn.execute("SELECT value FROM meta WHERE key='newbie_banner_pulls'").fetchone()
            row_tot = conn.execute("SELECT COALESCE(SUM(pulls), 0) AS total FROM gacha_history").fetchone()
            recent_rows = conn.execute(
                "SELECT ts, banner_type, pulls, cost_type, got_six_star, operators_json FROM gacha_history ORDER BY id DESC LIMIT 5"
            ).fetchall()
        pity = int(row_pity["value"]) if row_pity is not None else 0
        newbie_pulls = int(row_newbie["value"]) if row_newbie is not None else 0
        total_pulls = int(row_tot["total"]) if row_tot is not None else 0
        recent = [
            {
                "ts": r["ts"],
                "banner_type": r["banner_type"],
                "pulls": int(r["pulls"]),
                "cost_type": r["cost_type"],
                "got_six_star": bool(r["got_six_star"]),
                "operators": json.loads(r["operators_json"] or "[]"),
            }
            for r in recent_rows
        ]
        return {
            "pity_count": pity,
            "soft_pity_active": pity >= 50,
            "newbie_pulls": newbie_pulls,
            "total_pulls": total_pulls,
            "recent_pulls": recent,
        }

    # ------------------------------------------------------------------
    # Legacy JSON read projections (kept synchronized for compatibility)
    # ------------------------------------------------------------------

    def _mirror_legacy_snapshot(self) -> None:
        snap = self.read_snapshot().to_account_snapshot()
        atomic_write_json(self.base_dir / "account_state.json", snap.model_dump(mode="json"))

    def _mirror_legacy_cleared(self) -> None:
        mapping = self.read_snapshot().cleared_stars_map()
        atomic_write_json(self.base_dir / "cleared_stages.json", mapping)

    def _mirror_legacy_box(self) -> None:
        roster = [
            {
                "id": op["id"],
                "name": op["name"],
                "rarity": op["rarity"],
                "elite": op["elite"],
                "level": op["level"],
                "potential": op["potential"],
                "own": op["own"],
            }
            for op in self.read_snapshot().roster
        ]
        atomic_write_json(self.base_dir / "operator_box.json", roster)

    def _mirror_legacy_depot(self) -> DepotSnapshot:
        snap = self.build_depot_snapshot()
        atomic_write_json(self.base_dir / "depot_inventory.json", snap.model_dump(mode="json"))
        return snap

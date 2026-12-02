"""Local timezone helpers defaulting to Asia/Shanghai (UTC+8)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone, tzinfo
import os
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_CST = timezone(timedelta(hours=8))


def local_tz() -> tzinfo:
    """Return configured container timezone (default ``Asia/Shanghai`` / UTC+8)."""
    tz_name = str(os.environ.get("TZ") or "Asia/Shanghai").strip() or "Asia/Shanghai"
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError):
        return _CST


def now_local() -> datetime:
    """Return timezone-aware current datetime in local TZ."""
    return datetime.now(local_tz())


def now_iso(timespec: str = "seconds") -> str:
    """Return ISO-8601 timestamp with explicit local offset (e.g. ``+08:00``)."""
    return now_local().isoformat(timespec=timespec)

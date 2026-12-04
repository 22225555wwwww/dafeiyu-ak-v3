"""Layer 2 Persistent MaaCore Python backend + PRTS native cache + MaaCli fallback.

Strictly implements ``MaaRunnerProtocol`` (``.mode``, ``run_cli``, ``cancel``, ``close``)
with four v3 upgrades:
1. Native ``prts://`` / ``maa://`` JSON fetch-to-cache via ``persistence.atomic_write_json``
   feeding cached local ``.json`` directly into persistent ``MaaCore`` (zero CLI cold start).
2. ZERO dual-MaaTouch contention: ``_fallback()`` ALWAYS calls ``_dispose()`` first.
3. No sticky ``_load_error`` + instant ``cancel()`` stopping native ``Asst`` and/or
   ``SIGKILL``ing active ``maa-cli`` process group via ``os.killpg``.
4. Hard-locked ``stone = 0`` and ``use_sanity_potion = False``.
"""

from __future__ import annotations

from collections.abc import Callable
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from threading import Event, Lock
import time
import tomllib
from types import ModuleType
from typing import Any
from urllib.request import Request, urlopen
import weakref

from ak_v3.contracts import MaaRunnerProtocol
from ak_v3.engines.maatouch_pacing_adb import detect_touch_pacing_needed
from ak_v3.persistence import atomic_write_bytes, atomic_write_json, read_json_safe

PRTS_GET_URL = "https://prts.maa.plus/copilot/get/{identifier}"
DAILY_MODULES: dict[str, str] = {
    "startup": "StartUp", "recruit": "Recruit", "infrast": "Infrast", "mall": "Mall",
    "fight": "Fight", "annihilation": "Fight", "award": "Award", "depot": "Depot",
    "closedown": "CloseDown",
}
DRONE_MODES: tuple[str, ...] = (
    "_NotUse", "Money", "SyntheticJade", "CombatRecord", "PureGold", "OriginStone", "Chip",
)
RAID_MODES: tuple[str, ...] = ("normal", "raid", "both")

_MESSAGES: dict[int, str] = {
    0: "InternalError", 1: "InitFailed", 2: "ConnectionInfo", 3: "AllTasksCompleted",
    10000: "TaskChainError", 10002: "TaskChainCompleted", 10004: "TaskChainStopped",
    20000: "SubTaskError", 20003: "SubTaskExtraInfo",
}
_RESULTS = {"OperBoxInfo", "DepotInfo"}
_FAILURES = {"InternalError", "InitFailed", "TaskChainError", "TaskChainStopped"}
_CONNECTION_LOST = {"Disconnect", "Disconnected", "ConnectFailed", "ResolutionChanged"}
_NATIVE_TASKS = set(DAILY_MODULES.values()) | {
    "OperBox",
    "Depot",
    "Custom",
    "OperProgress",
    "ParadoxCopilot",
    "SSSCopilot",
    "StrongholdProtocol",
    "Roguelike",
    "Reclamation",
    "SwitchTheme",
}
_DEFAULT_NAV_RESOURCE_DIR = Path(__file__).resolve().parents[1] / "maa_nav_tasks"
_BINDINGS: dict[tuple[Path, Path | None], type] = {}
_BINDINGS_LOCK = Lock()
_ERROR_DETAIL_KEYS: tuple[str, ...] = (
    "first",
    "cur_task",
    "subtask",
    "task",
    "taskchain",
    "why",
    "to_be_recognized",
    "reason",
    "message",
)
_NATIVE_ONLY_COPILOT_SWITCHES = frozenset({"--auto-nav", "--add-trust"})
_NATIVE_ONLY_COPILOT_VALUES = frozenset({"--support-unit-name", "--user-additional"})


def _strip_native_only_copilot_args(args: list[str]) -> list[str]:
    """Strip MaaCore-native-only copilot flags before falling back to ``maa-cli``."""
    out: list[str] = []
    it = iter(args)
    for token in it:
        if token in _NATIVE_ONLY_COPILOT_SWITCHES:
            continue
        if token in _NATIVE_ONLY_COPILOT_VALUES:
            next(it, None)
            continue
        out.append(token)
    return out


def _normalize_event_value(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        parts = [str(item).strip() for item in value if str(item).strip()]
        return ",".join(parts[:6])
    return ""


def _format_error_event(label: str, payload: dict[str, Any]) -> str:
    details = payload.get("details") if isinstance(payload.get("details"), dict) else {}
    fields: list[str] = []
    seen: set[tuple[str, str]] = set()
    for key in _ERROR_DETAIL_KEYS:
        for src in (payload, details):
            if key not in src:
                continue
            val = _normalize_event_value(src.get(key))
            if not val:
                continue
            pair = (key, val)
            if pair in seen:
                continue
            seen.add(pair)
            fields.append(f"{key}={val[:120]}")
    what = _normalize_event_value(payload.get("what"))
    if what and what != label and ("what", what) not in seen:
        fields.append(f"what={what[:80]}")
    return f"{label}({', '.join(fields)})" if fields else str(label)


def copilot_id(target: str) -> str:
    """Extract normalized numeric ID from ``prts://<id>`` or ``maa://<id>``."""
    match = re.fullmatch(r"(?:prts|maa)://([0-9]+)", str(target or "").strip())
    return (match[1].lstrip("0") or "0") if match else ""


def _validate_copilot_payload(doc: Any) -> bool:
    if not isinstance(doc, dict) or str(doc.get("type", "")).upper() == "SSS":
        return False
    stage_name = doc.get("stage_name")
    return isinstance(stage_name, str) and bool(stage_name.strip()) and isinstance(doc.get("actions"), list)


def _validate_sss_payload(doc: Any) -> bool:
    if not isinstance(doc, dict) or str(doc.get("type", "")).upper() != "SSS":
        return False
    stage_name = doc.get("stage_name")
    return isinstance(stage_name, str) and bool(stage_name.strip()) and isinstance(doc.get("stages"), list)


def _fetch_prts_payload(identifier: str, timeout_s: float = 12.0) -> dict[str, Any]:
    url = PRTS_GET_URL.format(identifier=identifier)
    req = Request(url, headers={"Accept": "application/json", "User-Agent": "dafeiyu-ak-v3/3.0"})
    with urlopen(req, timeout=timeout_s) as resp:
        payload = json.load(resp)
    if not isinstance(payload, dict):
        raise ValueError("PRTS copilot response is not a JSON object")
    return payload


def _extract_prts_content(payload: dict[str, Any], *, kind: str = "copilot") -> dict[str, Any]:
    data = payload.get("data")
    if isinstance(data, dict) and "content" in data:
        raw_content = data.get("content")
    elif "content" in payload:
        raw_content = payload.get("content")
    else:
        raw_content = payload

    if isinstance(raw_content, str):
        doc = json.loads(raw_content)
    elif isinstance(raw_content, dict):
        doc = raw_content
    else:
        raise ValueError("Unrecognized PRTS copilot content field")
    validator = _validate_sss_payload if kind == "sss" else _validate_copilot_payload
    if not validator(doc):
        raise ValueError("Invalid or unsupported PRTS copilot schema")
    return doc


def _call_asst_load(factory: Any, data_dir: Path, incremental_path: Path | None = None) -> bool:
    """Invoke ``factory.load`` passing ``incremental_path`` only when supported by signature."""
    kwargs: dict[str, Any] = {"path": data_dir}
    if incremental_path is not None and incremental_path.is_dir():
        try:
            sig = inspect.signature(factory.load)
            if "incremental_path" in sig.parameters:
                kwargs["incremental_path"] = incremental_path
        except (TypeError, ValueError):
            pass
    return bool(factory.load(**kwargs))


def _load_binding(data_dir: Path, incremental_path: Path | None = None) -> type:
    resolved_inc = incremental_path.resolve() if (incremental_path is not None and incremental_path.is_dir()) else None
    cache_key = (data_dir, resolved_inc)
    with _BINDINGS_LOCK:
        if cache_key in _BINDINGS:
            return _BINDINGS[cache_key]
        package = data_dir / "Python" / "asst"
        if not (package / "asst.py").is_file():
            raise ImportError(f"找不到 MaaCore Python 绑定 {package}")
        name = f"_dafeiyu_v3_maacore_asst_{len(_BINDINGS)}"
        init = package / "__init__.py"
        if init.is_file():
            spec = importlib.util.spec_from_file_location(name, init, submodule_search_locations=[str(package)])
            if spec is None or spec.loader is None:
                raise ImportError(f"无法为 {init} 创建模块规范")
            module = importlib.util.module_from_spec(spec)
        else:
            spec = None
            module = ModuleType(name)
            module.__path__ = [str(package)]
        sys.modules[name] = module
        try:
            if spec is not None and spec.loader is not None:
                spec.loader.exec_module(module)
            factory = importlib.import_module(f"{name}.asst").Asst
            if not _call_asst_load(factory, data_dir, resolved_inc):
                raise RuntimeError("Asst.load 无法加载 MaaCore 资源")
        except Exception:
            for mod_name in tuple(sys.modules):
                if mod_name == name or mod_name.startswith(name + "."):
                    sys.modules.pop(mod_name, None)
            raise
        _BINDINGS[cache_key] = factory
        return factory


def _bind_factory(factory: Callable[..., Any], callback: Any) -> Any:
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(callback=callback)
    for args, kwargs in (((), {"callback": callback}), ((callback,), {}), ((), {})):
        try:
            sig.bind(*args, **kwargs)
        except TypeError:
            continue
        native = factory(*args, **kwargs)
        if not args and not kwargs:
            register = getattr(native, "set_callback", None)
            if register is not None:
                register(callback)
        return native
    raise TypeError("Asst 工厂无法接受回调")


def _run_tasks(
    args: list[str],
    config_dir: Path,
    *,
    prts_resolver: Callable[..., Path | None] | None = None,
) -> list[tuple[str, dict[str, Any]]] | None:
    if len(args) < 2 or not re.fullmatch(r"[\w-]+", args[1]) or set(args[2:]) - {"--batch", "-v", "--verbose"}:
        return None
    with (config_dir / "tasks" / f"{args[1]}.toml").open("rb") as source:
        document = tomllib.load(source)
    if set(document) - {"tasks", "client_type"} or not isinstance(document.get("tasks"), list):
        return None
    tasks: list[tuple[str, dict[str, Any]]] = []
    for entry in document["tasks"]:
        if not isinstance(entry, dict) or set(entry) - {"type", "name", "params"}:
            return None
        task, params = entry.get("type"), entry.get("params", {})
        if not isinstance(task, str) or task not in _NATIVE_TASKS or not isinstance(params, dict):
            return None
        clean = dict(params)
        if task in {"StartUp", "Fight", "CloseDown"}:
            default_ct = document.get("client_type") or ("Official" if task in {"StartUp", "CloseDown"} else "")
            if default_ct:
                clean.setdefault("client_type", default_ct)
        if task == "Fight":
            clean["stone"] = 0  # HARD INVARIANT
        if task in {"ParadoxCopilot", "SSSCopilot"}:
            raw_file = str(clean.get("filename", "")).strip()
            if "://" in raw_file:
                pid = copilot_id(raw_file)
                resolved_path = None
                if pid and prts_resolver is not None:
                    kind = "sss" if task == "SSSCopilot" else "paradox"
                    try:
                        resolved_path = prts_resolver(pid, kind=kind)
                    except TypeError:
                        resolved_path = prts_resolver(pid)
                if resolved_path is None:
                    return None
                clean["filename"] = str(resolved_path)
        tasks.append((task, clean))
    return tasks or None


def _copilot_task(
    args: list[str],
    *,
    prts_resolver: Callable[[str], Path | None] | None = None,
) -> list[tuple[str, dict[str, Any]]] | None:
    if len(args) < 2:
        return None
    raw_target = args[1].strip()
    if "://" in raw_target:
        identifier = copilot_id(raw_target)
        file = prts_resolver(identifier) if (identifier and prts_resolver is not None) else None
        if file is None:
            return None
    else:
        file = Path(raw_target).expanduser().resolve()
    if file.suffix.lower() != ".json" or not file.is_file():
        return None

    switches = {"--formation", "--batch", "-v", "--verbose", "--auto-nav", "--add-trust"}
    values = {"--raid", "--support-unit-usage", "--loop-times", "--support-unit-name", "--user-additional"}
    flags: dict[str, Any] = {}
    rest = iter(args[2:])
    for opt in rest:
        if opt in switches and opt not in flags:
            flags[opt] = True
        elif opt in values and opt not in flags:
            flags[opt] = next(rest, "")
        else:
            return None

    raid = str(flags.get("--raid", "normal"))
    count = int(flags.get("--loop-times", 1))
    support = int(flags.get("--support-unit-usage", 0))
    if raid not in RAID_MODES or count <= 0 or support not in range(4):
        return None

    formation_on = bool(flags.get("--formation"))
    params: dict[str, Any] = {
        "formation": formation_on,
        "support_unit_usage": support,
        "use_sanity_potion": False,  # HARD INVARIANT
    }
    support_name = str(flags.get("--support-unit-name", "") or "").strip()
    if formation_on and support == 2 and support_name:
        params["support_unit_name"] = support_name
    if formation_on and flags.get("--add-trust"):
        params["add_trust"] = True
    raw_user_add = str(flags.get("--user-additional", "") or "").strip()
    if formation_on and raw_user_add:
        try:
            parsed_add = json.loads(raw_user_add)
        except ValueError:
            return None
        if not isinstance(parsed_add, list):
            return None
        cleaned_add: list[dict[str, Any]] = []
        for row in parsed_add:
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
            cleaned_add.append({"name": op_name, "skill": op_skill})
        if cleaned_add:
            params["user_additional"] = cleaned_add
    if flags.get("--auto-nav") and count == 1:
        modes = [False, True] if raid == "both" else ([True] if raid == "raid" else [False])
        params["copilot_list"] = [{"filename": str(file), "is_raid": mode} for mode in modes]
    elif raid == "normal":
        params.update(filename=str(file), loop_times=count)
    elif count == 1:
        modes = [False, True] if raid == "both" else [True]
        params["copilot_list"] = [{"filename": str(file), "is_raid": mode} for mode in modes]
    else:
        return None
    return [("Copilot", params)]


class MaaCliBackend(MaaRunnerProtocol):
    """Subprocess ``maa-cli`` runner with process-group SIGKILL cancellation."""

    def __init__(
        self,
        executable: str = "maa",
        config_dir: Path = Path("/maa_state/config"),
        env_extra: dict[str, str] | None = None,
    ) -> None:
        self.mode: str = "cli"
        self.executable = executable
        self.config_dir = Path(config_dir).resolve()
        self.env_extra = dict(env_extra or {})
        self._proc_lock = Lock()
        self._active_proc: subprocess.Popen[str] | None = None
        self._cancelled = Event()

    def _kill_proc_group(self, proc: subprocess.Popen[str]) -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass

    def cancel(self) -> None:
        """Immediately terminate any active ``maa-cli`` process group via SIGKILL."""
        self._cancelled.set()
        with self._proc_lock:
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            self._kill_proc_group(proc)

    def close(self) -> None:
        self.cancel()

    def run_cli(
        self,
        args: list[str],
        timeout_s: int = 600,
        *,
        cancel_event: Event | None = None,
    ) -> tuple[int, str, str]:
        self._cancelled.clear()
        if cancel_event is not None and cancel_event.is_set():
            return -9, "", "maa-cli cancelled"
        cli_args = _strip_native_only_copilot_args(args)
        env = os.environ | {"MAA_CONFIG_DIR": str(self.config_dir)} | self.env_extra
        try:
            proc = subprocess.Popen(
                [self.executable, *cli_args],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                text=True, encoding="utf-8", errors="replace", start_new_session=True, env=env,
            )
        except OSError as exc:
            return 127, "", str(exc)

        with self._proc_lock:
            self._active_proc = proc
            already_cancelled = self._cancelled.is_set() or (cancel_event is not None and cancel_event.is_set())
        if already_cancelled:
            self._kill_proc_group(proc)

        try:
            deadline = time.monotonic() + max(1, int(timeout_s))
            while True:
                cancelled = self._cancelled.is_set() or (cancel_event is not None and cancel_event.is_set())
                remaining = deadline - time.monotonic()
                if cancelled or remaining <= 0:
                    self._kill_proc_group(proc)
                    try:
                        stdout, stderr = proc.communicate(timeout=0.5)
                    except subprocess.TimeoutExpired as exc:
                        # A detached descendant can keep inherited pipes open
                        # after the maa-cli process group has been killed.
                        stdout = (exc.stdout or b"").decode("utf-8", errors="replace")
                        stderr = (exc.stderr or b"").decode("utf-8", errors="replace")
                        if proc.stdout is not None:
                            proc.stdout.close()
                        if proc.stderr is not None:
                            proc.stderr.close()
                        proc.poll()
                    rc, reason = (-9, "maa-cli cancelled") if cancelled else (124, "maa-cli execution timed out")
                    return rc, stdout or "", f"{stderr or ''}\n{reason}".strip()
                try:
                    stdout, stderr = proc.communicate(timeout=min(0.25, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue

            if self._cancelled.is_set() or (cancel_event is not None and cancel_event.is_set()):
                return -9, stdout or "", f"{stderr or ''}\nmaa-cli cancelled".strip()
            return int(proc.returncode if proc.returncode is not None else 1), stdout or "", stderr or ""
        except BaseException:
            self._kill_proc_group(proc)
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
            raise
        finally:
            with self._proc_lock:
                if self._active_proc is proc:
                    self._active_proc = None


class PersistentMaaCoreBackend(MaaRunnerProtocol):
    """Persistent in-process MaaCore runner with native PRTS caching and safe CLI fallback."""

    def __init__(
        self,
        maa_data_dir: Path = Path("/maa_state/data"),
        maa_config_dir: Path = Path("/maa_state/config"),
        prts_cache_dir: Path | None = None,
        adb_address: str = "",
        adb_path: str = "adb",
        touch_mode: str = "MaaTouch",
        fallback: MaaRunnerProtocol | None = None,
        asst_factory: Callable[..., Any] | None = None,
        prts_fetcher: Callable[[str], dict[str, Any]] | None = None,
        incremental_resource_dir: Path | None = None,
        touch_pacing: str | None = None,
    ) -> None:
        self.maa_data_dir = Path(maa_data_dir).resolve()
        self.maa_config_dir = Path(maa_config_dir).resolve()
        if incremental_resource_dir is not None:
            self.incremental_resource_dir: Path | None = Path(incremental_resource_dir).resolve()
        elif (_DEFAULT_NAV_RESOURCE_DIR / "resource" / "tasks").is_dir():
            self.incremental_resource_dir = _DEFAULT_NAV_RESOURCE_DIR.resolve()
        else:
            self.incremental_resource_dir = None
        if prts_cache_dir is not None:
            self.prts_cache_dir = Path(prts_cache_dir).resolve()
        elif os.environ.get("MAA_CACHE_DIR"):
            self.prts_cache_dir = (Path(os.environ["MAA_CACHE_DIR"]) / "copilot").resolve()
        else:
            self.prts_cache_dir = (self.maa_config_dir.parent / "cache" / "prts").resolve()

        self.adb_address, self.adb_path, self.touch_mode = adb_address, adb_path, touch_mode
        self.touch_pacing = touch_pacing
        self._touch_pacing_active = False
        self._touch_pacing_reason = ""
        self.fallback: MaaRunnerProtocol = (
            fallback
            if fallback is not None
            else MaaCliBackend(
                config_dir=self.maa_config_dir,
                env_extra={"MAA_DATA_DIR": str(self.maa_data_dir)},
            )
        )
        self.asst_factory = asst_factory
        self._prts_fetcher = prts_fetcher if prts_fetcher is not None else _fetch_prts_payload

        self._run_lock, self._state_lock = Lock(), Lock()
        self._updated, self._cancel = Event(), Event()
        self._asst: Any = None
        self._callback: Any = None
        self._factory: Any = None
        self._connected = self._in_task = False
        self._generation = 0
        self._mode, self._last_error = "cli_fallback", ""
        self._logs: list[str] = []
        self._error_events: list[str] = []
        self._results: dict[str, dict[str, Any]] = {}
        self._finished = self._failed = False
        self.stall_timeout_s: float | None = None
        self._last_callback_at: float = 0.0

    @property
    def mode(self) -> str:
        with self._state_lock:
            return self._mode

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "mode": self._mode,
                "connected": self._connected,
                "last_error": self._last_error,
                "touch_pacing_active": self._touch_pacing_active,
                "touch_pacing_reason": self._touch_pacing_reason,
            }

    def resolve_prts_to_cache(self, identifier: str, *, kind: str = "copilot") -> Path | None:
        """Fetch and atomically cache PRTS copilot/SSS/paradox JSON via ``persistence.atomic_write_json``."""
        if not identifier or not re.fullmatch(r"[0-9]+", identifier):
            return None
        cache_path = self.prts_cache_dir / f"{identifier}.json"
        validator = _validate_sss_payload if kind == "sss" else _validate_copilot_payload
        if validator(read_json_safe(cache_path, default=None)):
            return cache_path
        try:
            doc = _extract_prts_content(self._prts_fetcher(identifier), kind=kind)
            atomic_write_json(cache_path, doc)
            return cache_path
        except Exception as exc:
            with self._state_lock:
                self._last_error = f"PRTS cache fetch failed ({identifier}): {exc}"
            return None

    def _callback_for(self, factory: Callable[..., Any]) -> Any:
        owner = weakref.ref(self)
        with self._state_lock:
            self._generation += 1
            generation = self._generation

        def receive(message: Any, raw: Any, _arg: Any = None) -> None:
            backend = owner()
            if backend is not None:
                backend._receive(generation, message, raw)

        wrapper = getattr(factory, "CallBackType", None) if inspect.getattr_static(factory, "CallBackType", None) else None
        return wrapper(receive) if wrapper is not None else receive

    def _record_error_event_locked(self, label: str, payload: dict[str, Any]) -> None:
        entry = _format_error_event(str(label), payload)
        if entry and entry not in self._error_events:
            self._error_events.append(entry)
            if len(self._error_events) > 16:
                self._error_events.pop(0)

    def _format_error_events(self) -> str:
        with self._state_lock:
            if not self._error_events:
                return ""
            summary = "; ".join(self._error_events)
        return summary[:600]

    def _receive(self, generation: int, message: Any, raw: Any) -> None:
        event = _MESSAGES.get(message, getattr(message, "name", message))
        try:
            payload = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
        except ValueError:
            payload = {"message": str(raw)[:500]}
        if not isinstance(payload, dict):
            payload = {}
        what = payload.get("what") or event
        with self._state_lock:
            if generation != self._generation:
                return
            disconnected = event == "ConnectionInfo" and what in _CONNECTION_LOST
            if disconnected:
                self._connected = False
            if not self._in_task:
                return
            is_progress_msg = (
                what in _RESULTS
                or event in ("AllTasksCompleted", "TaskChainCompleted", "TaskChainStart", "SubTaskStart", "SubTaskCompleted")
                or message in (10001, 10002, 20001, 20002)
            )
            if is_progress_msg:
                self._last_callback_at = time.monotonic()
            if what in _RESULTS:
                prev = self._results.get(what)
                prev_details = prev.get("details", prev) if isinstance(prev, dict) else None
                details = payload.get("details", payload)
                if isinstance(details, dict) and (
                    not isinstance(prev_details, dict)
                    or prev_details.get("done") is not True
                    or details.get("done") is True
                ):
                    self._results[what] = payload
            elif event == "AllTasksCompleted" or what == "AllTasksCompleted":
                self._finished = True
            elif event in _FAILURES or what in _FAILURES or disconnected:
                self._failed = True
                label = event if event in _FAILURES else what
                self._record_error_event_locked(str(label), payload)
                self._logs.append(f"{label} {json.dumps(payload, ensure_ascii=False, default=str)}")
            elif event == "SubTaskError" or what == "SubTaskError":
                self._record_error_event_locked("SubTaskError", payload)
                self._logs.append(f"SubTaskError {json.dumps(payload, ensure_ascii=False, default=str)}")
                details = payload.get("details") if isinstance(payload.get("details"), dict) else {}
                first_list = payload.get("first") or details.get("first") or []
                taskchain = str(payload.get("taskchain") or details.get("taskchain") or "")
                if taskchain == "Copilot" and isinstance(first_list, list) and "BattleStartPre" in first_list:
                    self._failed = True
                    self._finished = True
            elif what == "ExceededLimit" and event == "SubTaskExtraInfo":
                details = payload.get("details") or {}
                if isinstance(details, dict) and details.get("task") == "BattlePauseCancel":
                    self._record_error_event_locked("ExceededLimit", payload)
                    self._logs.append(f"ExceededLimit {json.dumps(payload, ensure_ascii=False, default=str)}")
            elif event == "TaskChainCompleted":
                self._logs.append(f"{event} {json.dumps(payload, ensure_ascii=False, default=str)}")
            if len(self._logs) > 32:
                self._logs.pop(0)
        self._updated.set()

    def _ensure_native(self) -> Any:
        with self._state_lock:
            existing, connected = self._asst, self._connected
        if existing is not None and connected:
            return existing
        if existing is not None:
            self._dispose()
        if not self.adb_address:
            raise RuntimeError("MaaCore 未配置 ADB 地址")
        if self._factory is None:
            factory = (
                self.asst_factory
                if self.asst_factory is not None
                else _load_binding(self.maa_data_dir, self.incremental_resource_dir)
            )
            if self.asst_factory is not None and inspect.getattr_static(factory, "load", None) is not None:
                if not _call_asst_load(factory, self.maa_data_dir, self.incremental_resource_dir):
                    raise RuntimeError("Asst.load 无法加载 MaaCore 资源")
            self._factory = factory

        factory = self._factory
        callback = self._callback_for(factory)
        native = _bind_factory(factory, callback)
        with self._state_lock:
            self._asst, self._callback = native, callback
        option = getattr(native, "set_instance_option", None)
        if option is not None and option(2, self.touch_mode.casefold()) is False:
            raise RuntimeError("MaaCore 无法设置触控模式")
        if option is not None and option(3, "1") is False:
            raise RuntimeError("MaaCore 无法启用部署暂停")
        connect_adb_path = self.adb_path
        if self.touch_mode.casefold() == "maatouch" and (self.asst_factory is None or self.touch_pacing is not None):
            active, reason = detect_touch_pacing_needed(self.adb_path, self.adb_address, mode=self.touch_pacing)
            wrapper = Path(__file__).resolve().with_name("maatouch_pacing_adb.py")
            if active:
                if not wrapper.is_file():
                    raise RuntimeError("MaaTouch 低帧率触控代理不存在")
                try:
                    os.chmod(wrapper, 0o755)
                except OSError:
                    pass
                if not os.access(wrapper, os.X_OK):
                    raise RuntimeError("MaaTouch 低帧率触控代理不可执行")
                os.environ["MAA_REAL_ADB"] = self.adb_path
                connect_adb_path = str(wrapper)
            with self._state_lock:
                self._touch_pacing_active, self._touch_pacing_reason = active, reason
        if not native.connect(connect_adb_path, self.adb_address):
            raise RuntimeError("MaaCore 无法连接 ADB 设备")
        with self._state_lock:
            self._connected = True
        return native

    def _dispose(self) -> None:
        with self._state_lock:
            native, callback = self._asst, self._callback
            self._asst, self._callback = None, None
            self._generation += 1
            self._connected = False
            self._touch_pacing_active = False
        if native is not None:
            for method in ("stop", "close"):
                try:
                    fn = getattr(native, method, None)
                    if fn is not None:
                        fn()
                except Exception:
                    pass
        del native, callback

    def cancel(self) -> None:
        """Immediately stop native ``Asst`` and/or kill active CLI subprocess."""
        self._cancel.set()
        self._updated.set()
        with self._state_lock:
            native = self._asst
        if native is not None:
            try:
                stop_fn = getattr(native, "stop", None)
                if stop_fn is not None:
                    stop_fn()
            except Exception:
                pass
        try:
            self.fallback.cancel()
        except Exception:
            pass

    def close(self) -> None:
        self.cancel()
        with self._run_lock:
            self._dispose()
            with self._state_lock:
                self._mode = "cli_fallback"
            self._cancel.clear()

    def _sync_nav_resource_for_cli(self) -> None:
        if self.incremental_resource_dir is None:
            return
        src = self.incremental_resource_dir / "resource" / "tasks" / "dafeiyu_nav.json"
        if not src.is_file():
            return
        dst = self.maa_config_dir / "resource" / "tasks" / "dafeiyu_nav.json"
        try:
            raw = src.read_bytes()
            if dst.is_file() and dst.read_bytes() == raw:
                return
            atomic_write_bytes(dst, raw, save_backup=False)
        except OSError:
            pass

    def _sanitize_fallback_toml_stone(self, cli_args: list[str]) -> None:
        if len(cli_args) < 2 or cli_args[0] != "run" or not re.fullmatch(r"[\w-]+", cli_args[1]):
            return
        toml_path = self.maa_config_dir / "tasks" / f"{cli_args[1]}.toml"
        if not toml_path.is_file():
            return
        try:
            raw = toml_path.read_text(encoding="utf-8")
        except OSError:
            return
        sanitized = re.sub(r"(?m)^(\s*stone\s*=\s*)(?!0\b)\S+", r"\g<1>0", raw)
        if sanitized != raw:
            try:
                atomic_write_bytes(toml_path, sanitized.encode("utf-8"), save_backup=False)
            except OSError:
                pass

    def _sync_cli_touch_pacing(self) -> None:
        """Align maa-cli profile ``adb_path`` & env with low-FPS MaaTouch pacing wrapper when needed."""
        if self.touch_mode.casefold() != "maatouch":
            return
        profile_path = self.maa_config_dir / "profiles" / "default.toml"
        if not profile_path.is_file():
            return
        wrapper = Path(__file__).resolve().with_name("maatouch_pacing_adb.py")
        active = False
        try:
            active, reason = detect_touch_pacing_needed(self.adb_path, self.adb_address, mode=self.touch_pacing)
            with self._state_lock:
                self._touch_pacing_active, self._touch_pacing_reason = active, reason
        except Exception:
            return
        try:
            raw = profile_path.read_text(encoding="utf-8")
        except OSError:
            return
        desired_adb = self.adb_path
        if active and wrapper.is_file():
            try:
                os.chmod(wrapper, 0o755)
            except OSError:
                pass
            if os.access(wrapper, os.X_OK):
                desired_adb = str(wrapper)
                if isinstance(self.fallback, MaaCliBackend):
                    self.fallback.env_extra["MAA_REAL_ADB"] = self.adb_path
        elif "maatouch_pacing_adb.py" not in raw:
            return
        escaped = desired_adb.replace("\\", "\\\\").replace('"', '\\"')
        updated = re.sub(r'(?m)^(\s*adb_path\s*=\s*)"[^"]*"', rf'\g<1>"{escaped}"', raw)
        if updated != raw:
            try:
                atomic_write_bytes(profile_path, updated.encode("utf-8"), save_backup=False)
            except OSError:
                pass

    def _fallback(self, args: list[str], timeout_s: int, reason: str) -> tuple[int, str, str]:
        # HARD INVARIANT: Always dispose persistent Asst BEFORE invoking maa-cli.
        self._dispose()
        if self._cancel.is_set():
            return -9, "", "MaaCore 作业已取消"
        with self._state_lock:
            self._mode, self._last_error = "cli_fallback", reason
        cli_args = _strip_native_only_copilot_args(args)
        self._sync_nav_resource_for_cli()
        self._sync_cli_touch_pacing()
        self._sanitize_fallback_toml_stone(cli_args)
        if self._cancel.is_set():
            return -9, "", "MaaCore 作业已取消"
        try:
            if isinstance(self.fallback, MaaCliBackend):
                rc, out, err = self.fallback.run_cli(cli_args, timeout_s=timeout_s, cancel_event=self._cancel)
            else:
                rc, out, err = self.fallback.run_cli(cli_args, timeout_s=timeout_s)
            if self._cancel.is_set():
                return -9, out or "", "MaaCore 作业已取消"
            return rc, out, err
        except Exception as exc:
            msg = f"{reason}\nmaa-cli 无法执行（{exc}）"
            with self._state_lock:
                self._last_error = msg
            return 127, "", msg

    def _stdout(self) -> str:
        with self._state_lock:
            results = [f"{k} {json.dumps(v, ensure_ascii=False, default=str)}" for k, v in self._results.items()]
            return "\n".join([*results, *self._logs, *(["AllTasksCompleted"] if self._finished else [])])

    def _wait_native(self, native: Any, deadline: float, *, stall_timeout_s: float = 0.0) -> str:
        idle_since: float | None = None
        while True:
            if self._cancel.is_set():
                return "cancelled"
            with self._state_lock:
                finished, failed, connected = self._finished, self._failed, self._connected
                last_cb = self._last_callback_at
            if not connected or failed:
                return "failed"
            now = time.monotonic()
            if native.running():
                idle_since = None
                if stall_timeout_s > 0 and last_cb > 0 and (now - last_cb) >= stall_timeout_s:
                    with self._state_lock:
                        self._record_error_event_locked(
                            "StallTimeout",
                            {"message": f"MaaCore 连续 {int(round(stall_timeout_s))}s 无进度回调，疑似卡在当前界面"},
                        )
                    return "timeout"
            elif finished:
                return "ok"
            elif idle_since is None:
                idle_since = now
            elif now - idle_since >= 0.5:
                # Native sets its running flag before the callback thread can
                # deliver its terminal message. Idle by itself proves no success.
                return "failed"
            if now >= deadline:
                return "timeout"
            wait_cap = max(0.0, deadline - now)
            if stall_timeout_s > 0 and last_cb > 0:
                wait_cap = min(wait_cap, max(0.01, stall_timeout_s - (now - last_cb)))
            self._updated.wait(min(0.04, wait_cap))
            self._updated.clear()

    def _resolve_tasks(self, args: list[str]) -> list[tuple[str, dict[str, Any]]] | None:
        if not args:
            return None
        try:
            if args[0] == "run":
                return _run_tasks(args, self.maa_config_dir, prts_resolver=self.resolve_prts_to_cache)
            if args[0] == "copilot":
                return _copilot_task(args, prts_resolver=self.resolve_prts_to_cache)
        except (ImportError, OSError, ValueError, RuntimeError):
            return None
        return None

    def run_cli(self, args: list[str], timeout_s: int = 600) -> tuple[int, str, str]:
        with self._run_lock:
            self._cancel.clear()
            tasks = self._resolve_tasks(args)
            if not tasks:
                return self._fallback(args, timeout_s, "此任务使用 maa-cli")
            try:
                native = self._ensure_native()
            except Exception as exc:
                return self._fallback(args, timeout_s, str(exc))

            with self._state_lock:
                self._logs.clear()
                self._error_events.clear()
                self._results.clear()
                self._finished = self._failed = False
                self._in_task = True
                self._last_callback_at = time.monotonic()
                self._mode, self._last_error = "persistent_maacore", ""
            self._updated.clear()

            try:
                for task, params in tasks:
                    if not native.append_task(task, params):
                        raise ValueError(f"MaaCore 拒绝添加 {task} 任务")
            except Exception as exc:
                with self._state_lock:
                    self._in_task = False
                return self._fallback(args, timeout_s, str(exc))

            has_battle_task = any(
                t in ("Fight", "Copilot", "SSSCopilot", "ParadoxCopilot", "Roguelike", "Reclamation", "StrongholdProtocol")
                for t, _ in tasks
            )
            eff_stall_s = (
                float(self.stall_timeout_s)
                if self.stall_timeout_s is not None
                else (480.0 if has_battle_task else 150.0)
            )

            try:
                if self._cancel.is_set():
                    self._dispose()
                    return -9, "", "MaaCore 作业已取消"
                deadline = time.monotonic() + max(1, int(timeout_s))
                outcome = (
                    self._wait_native(native, deadline, stall_timeout_s=eff_stall_s)
                    if native.start()
                    else "failed"
                )
                stdout = self._stdout()
                if outcome == "ok":
                    return 0, stdout, ""
                if outcome == "cancelled":
                    with self._state_lock:
                        self._last_error = "MaaCore 作业已取消"
                    self._dispose()
                    return -9, stdout, "MaaCore 作业已取消"
                err_detail = self._format_error_events()
                if outcome == "timeout":
                    msg = f"MaaCore 作业超时（{err_detail}）" if err_detail else "MaaCore 作业超时"
                    with self._state_lock:
                        self._last_error = msg
                    self._dispose()
                    return 124, stdout, msg
                msg = f"MaaCore 作业失败或已停止: {err_detail}" if err_detail else "MaaCore 作业失败或已停止"
                with self._state_lock:
                    self._last_error = msg
                self._dispose()
                return 1, stdout or msg, msg
            except Exception as exc:
                err_detail = self._format_error_events()
                msg = f"MaaCore 作业异常（{exc}）: {err_detail}" if err_detail else f"MaaCore 作业异常（{exc}）"
                with self._state_lock:
                    self._last_error = msg
                self._dispose()
                return 1, self._stdout(), msg
            finally:
                with self._state_lock:
                    self._in_task = False

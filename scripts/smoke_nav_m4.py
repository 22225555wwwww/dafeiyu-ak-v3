#!/usr/bin/env python3
"""30-second zero-sanity live smoke gate for Python OpenVINO UI navigation on M4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Any
import urllib.error
import urllib.request

_OCR_SLOW_RE = re.compile(r"ocr.*?(?:cost|leave),?\s*(\d+)\s*ms", re.IGNORECASE)


def _http_json(method: str, url: str, payload: dict[str, Any] | None = None, timeout_s: float = 25.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(raw) if raw.strip() else {}
    return parsed if isinstance(parsed, dict) else {"raw": parsed}


def _scan_asst_log_delta(path: Path, start_offset: int) -> list[str]:
    if not path.is_file():
        return []
    size = path.stat().st_size
    if size <= start_offset:
        return []
    with path.open("rb") as fh:
        fh.seek(start_offset)
        chunk = fh.read().decode("utf-8", errors="replace")
    issues: list[str] = []
    for line in chunk.splitlines():
        if "[ERR]" in line or "SubTaskError" in line or "TaskChainError" in line:
            issues.append(line.strip())
            continue
        m = _OCR_SLOW_RE.search(line)
        if m and int(m.group(1)) > 2000:
            issues.append(f"SLOW_OCR({m.group(1)}ms): {line.strip()}")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Run zero-sanity live UI navigation smoke gate.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8765", help="Agent control plane base URL")
    parser.add_argument("--pause-autonomy", action="store_true", help="Pause running autonomy before smoke hops")
    parser.add_argument("--resume", action="store_true", help="Resume autonomy after all smoke hops pass")
    parser.add_argument("--asst-log", default="", help="Optional path to asst.log to check for errors/slow OCR")
    parser.add_argument(
        "--allow-maa-fallback",
        action="store_true",
        help="Allow python_ov_fallback_maa instead of failing when fallback happens",
    )
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    t_all = time.perf_counter()

    try:
        status = _http_json("GET", f"{base}/api/status", timeout_s=8.0)
    except Exception as exc:
        print(f"FAIL: cannot reach {base}/api/status: {exc}", file=sys.stderr)
        return 1

    if not status.get("connected"):
        print(f"FAIL: device not connected: {json.dumps(status, ensure_ascii=False)}", file=sys.stderr)
        return 1
    maa_mode = str(status.get("maa_mode") or "")
    if maa_mode == "cli_fallback":
        print("NOTE: maa_mode='cli_fallback' (PersistentMaaCore initializes lazily on first MAA battle/daily task)")
    elif maa_mode != "persistent_maacore":
        print(f"FAIL: unexpected maa_mode={maa_mode!r}", file=sys.stderr)
        return 1

    try:
        perc = _http_json("GET", f"{base}/api/v3/perception/status", timeout_s=8.0)
    except Exception as exc:
        print(f"FAIL: cannot reach {base}/api/v3/perception/status: {exc}", file=sys.stderr)
        return 1

    if not (perc.get("ready") and perc.get("cls_ready") and perc.get("det_ready")):
        print(f"FAIL: OpenVINO perception not fully ready: {json.dumps(perc, ensure_ascii=False)}", file=sys.stderr)
        return 1

    was_running = bool(status.get("running"))
    if args.pause_autonomy and was_running:
        print("Pausing autonomy for smoke check...")
        _http_json("POST", f"{base}/api/v3/stop", {}, timeout_s=10.0)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            cur = _http_json("GET", f"{base}/api/status", timeout_s=5.0)
            if not cur.get("busy"):
                break
            time.sleep(0.5)
        else:
            print("FAIL: autonomy remained busy after 20s stop wait", file=sys.stderr)
            return 1

    asst_path = Path(args.asst_log).expanduser() if args.asst_log else None
    asst_offset = asst_path.stat().st_size if (asst_path is not None and asst_path.is_file()) else 0

    hops = [
        ("home", {"target": "home"}, 10_000, {"python_ov"}),
        ("stage:1-5", {"target": "stage", "stage": "1-5"}, 15_000, {"python_ov", "direct_map_tap"}),
        ("stage:LS-1", {"target": "stage", "stage": "LS-1"}, 15_000, {"python_ov", "direct_map_tap"}),
        ("operators", {"target": "operators"}, 10_000, {"python_ov"}),
        ("home_end", {"target": "home"}, 8_000, {"python_ov"}),
    ]

    all_ok = True
    rows: list[dict[str, Any]] = []
    for label, payload, max_ms, allowed_engines in hops:
        t_hop = time.perf_counter()
        try:
            res = _http_json("POST", f"{base}/api/v3/smoke/navigate", payload, timeout_s=max(25.0, max_ms / 1000.0 + 10.0))
        except Exception as exc:
            all_ok = False
            rows.append(
                {
                    "hop": label,
                    "ok": False,
                    "engine": "error",
                    "ms": int((time.perf_counter() - t_hop) * 1000),
                    "steps": [],
                    "err": str(exc),
                }
            )
            if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower():
                break
            continue

        elapsed_ms = int(res.get("latency_ms") or round((time.perf_counter() - t_hop) * 1000))
        engine = str(res.get("nav_engine") or "")
        ok = bool(res.get("ok"))
        engine_ok = (engine in allowed_engines) or (args.allow_maa_fallback and engine == "python_ov_fallback_maa")
        within_budget = elapsed_ms <= max_ms
        hop_pass = ok and engine_ok and within_budget
        if not hop_pass:
            all_ok = False
        err_msg = str(res.get("error") or "")
        if ok and not engine_ok:
            err_msg = f"disallowed nav_engine={engine!r}"
        elif ok and not within_budget:
            err_msg = f"latency {elapsed_ms}ms exceeded budget {max_ms}ms"
        rows.append(
            {
                "hop": label,
                "ok": hop_pass,
                "engine": engine,
                "ms": elapsed_ms,
                "steps": res.get("nav_steps") or res.get("task_names") or [],
                "err": err_msg,
                "ocr_sample": res.get("ocr_sample") or [],
            }
        )

    log_issues = _scan_asst_log_delta(asst_path, asst_offset) if asst_path is not None else []
    if log_issues:
        all_ok = False

    print(f"\n{'HOP':<12} {'PASS':<6} {'ENGINE':<22} {'MS':>6}  STEPS / ERROR")
    print("-" * 80)
    for row in rows:
        steps_str = " -> ".join(str(s) for s in row["steps"][:8])
        detail = row["err"] if row["err"] else steps_str
        print(f"{row['hop']:<12} {str(row['ok']):<6} {row['engine']:<22} {row['ms']:>6}  {detail}")
        if not row["ok"] and steps_str and row["err"]:
            print(f"             steps={steps_str}")
        if not row["ok"] and row.get("ocr_sample"):
            print(f"             ocr_sample={row['ocr_sample']}")

    if log_issues:
        print("\nasst.log issues detected during smoke window:")
        for line in log_issues[:10]:
            print(f"  - {line}")

    total_s = time.perf_counter() - t_all
    print(f"\nSmoke gate {'PASSED' if all_ok else 'FAILED'} in {total_s:.2f}s")

    if all_ok and args.resume:
        _http_json("POST", f"{base}/api/v3/start", {"continuous": True}, timeout_s=10.0)
        print("Resumed autonomy (/api/v3/start).")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

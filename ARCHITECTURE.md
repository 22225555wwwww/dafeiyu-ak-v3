# Dafeiyu Arknights Autonomous Agent — v3 Architecture Charter

## Core Mission
Build a clean-room, high-robustness autonomous Arknights agent (`dafeiyu-ak-v3`) capable of pushing Main Story stages autonomously, handling unexpected game situations (tutorials, spotlights, dialogues, popups, locked buttons, unfamiliar UIs, mid-battle interruptions) **without hardcoded stage or popup patches**, combining **MAA deterministic automation** with a **Universal Vision-Action AI Agent**, and maintaining **100% zero-touch compatibility** with the existing AstrBot QQ plugin ("大肥鱼") plus a brand-new, responsive Web Mission Control UI.

## Non-Negotiable Architectural Invariants

1. **Zero Hardcoded Stage/Popup Branches**: Never write `if stage == "TR-6"` or hardcoded popup skip coordinates in Python code. All stage/enemy/operator knowledge comes from `data/*_compact.json` + `Arknights-Tile-Pos`, and operational strategy lives in `skills/*.md`.
2. **No Rigid Wall Between UI & Battle**: Tutorials in Arknights mix battle grids, spotlighted cards/tiles, and dialogue modals freely. `battle_observe` ALWAYS surfaces active modal/spotlight overlays alongside the tactical grid, and the Brain can seamlessly mix `ui_act` (SoM clicks + raw coordinate tap/drag) and `battle_*` tactical tools on any frame.
3. **Honest Physical Verification (Layer 0)**:
   - Dual-camera `Arknights-Tile-Pos` projection: `view[0]` for observation & selecting deployed operators; `view[1]` for drag-deploy drop target, direction origin, and skill/retreat ring.
   - Directional deploy swipe: `0.32s` settle wait + `260px` edge-safe clamped swipe (`>= 180px` travel) — never inside the `110px` cancel deadzone.
   - Mandatory post-action landing verification (DP drop OR hand slot change OR tile visual delta). Never mutate `deployed` or record copilot actions unless physically verified.
   - Auto-export local MAA Copilot JSON ONLY when `verified_deploy_count >= 1` and stage ended in 3★ victory.
4. **Sub-2.5s Tiered Parallel Perception (Layer 1)**:
   - Zero-copy `screencap_bgr()` hot path (no PNG encode/decode loop).
   - Parallel PPOCR + OmniParser v2 ONNX + Spotlight/Modal cutout detector (`ThreadPoolExecutor`, GIL released by ONNXRuntime).
   - `ui_act` reuses published SoM marks with soft local ROI tolerance — NEVER rejects valid clicks due to global `page_hash` drift on Live2D/animated screens.
   - Subtle coordinate ruler overlay + direct `tap(x,y)` / `drag(x1,y1,x2,y2)` fallback so the VLM is NEVER paralyzed if a widget lacks a SoM mark.
   - Battle `battle_wait` polls ultra-fast (`<100ms`) cropped HUD ROIs only — never runs full-frame PPOCR in a wait loop.
5. **Deterministic MAA First & Safe Resource Ownership (Layer 2)**:
   - Persistent `MaaCore` Python binding natively executes dailies, box scan, depot scan, AND locally cached `prts://<id>` copilots (zero cold-start subprocess overhead).
   - Before any `maa-cli` subprocess fallback, dispose persistent `Asst` so dual MaaTouch handles never fight over `redroid:5555`.
   - `runtime.stop()` immediately cancels active MAA execution.
   - All screen-mutating actions (Agent, MAA, and Web manual `/api/tap`/`/api/swipe`) share the single process-safe `DeviceLock`.
6. **Single-Model Generalist Brain & Hard Safety Rules (Layer 3)**:
   - Strictly pinned to `opencode-go/deepseek-v4.1-flash` (`https://opencode.ai/zen/go/v1`, header `x-opencode-session: <uuid4>`, strict non-chat provider filter). NEVER switch to `deepseek-v4-pro`; escalate on stall only via `reasoning_effort="high"` + reflection prompt.
   - Zero 60-minute forced cooldowns (`default_sleep_minutes = 0`; short 3–5s inter-cycle cadence unless out of sanity or user-paused).
   - Semantic-only SafetyGuard: block top-up / originite purchase or exchange / unauthorized orundum gacha / login / captcha / real-name screens. NEVER halt on OCR balance-number drops.
   - Block replaying already 3★-cleared main stages unless explicitly ordered by the user.
   - Crash-safe persistence (`tempfile` + `fsync` + `replace` + `dir_fd fsync` + `.bak` fallback + startup `.tmp` sweep) persisting active objectives & cleared stages across host/container reboots.
7. **Slim Control Plane & 100% AstrBot Compatibility (Layer 4)**:
   - Drop all v1 monolith modules & legacy routes (except 200 no-op stubs for `POST /api/autonomy/stop` and `POST /api/account/stop` called by AstrBot).
   - Serve all 10 AstrBot endpoints cleanly, including fixing `GET /api/v2/lessons` to return `{"ok": true, "lessons": [...]}`.
   - Standalone static Mission Control UI (`web/static/`) with WebCodecs H.264 22FPS stream, MJPEG fallback, SSE live thinking/status stream, and interactive takeover.

#!/usr/bin/env python3
"""Minimalist local Web annotation review UI for Dafeiyu M1."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
import uvicorn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ak_v3.dataset.ontology import DETECTION_CLASSES, SCENE_CLASSES, ontology_metadata
from ak_v3.dataset.pipeline import (
    append_annotation_entries,
    clamp_xyxy,
    export_training_bundle,
    load_latest_annotations,
    xyxy_to_box_1000,
)
from ak_v3.timeutil import now_iso

_VALID_STATUSES = frozenset({"auto", "approved", "golden_val", "discarded"})
_SCENE_SET = frozenset(SCENE_CLASSES)
_DET_SET = frozenset(DETECTION_CLASSES)


class SaveReviewRequest(BaseModel):
    id: str
    scene: str
    status: str = "approved"
    boxes: list[dict[str, Any]] = Field(default_factory=list)
    grounding_phrases: list[dict[str, Any]] | None = None


class ExportRequest(BaseModel):
    val_ratio: float = 0.15
    only_approved: bool = False


_REVIEW_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>大肥鱼 M1 极简标注审校台</title>
<style>
  :root {
    --bg: #0f131a; --panel: #171d27; --border: #283243;
    --text: #e6ecf5; --muted: #8b9bb4; --accent: #38bdf8;
    --ok: #22c55e; --warn: #f59e0b; --bad: #ef4444; --gold: #eab308;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); }
  header {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
    padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  .tabs { display: flex; gap: 6px; flex-wrap: wrap; }
  button, select, input {
    background: #202836; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font-size: 13px; cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  button.active { background: #1e3a5f; border-color: var(--accent); color: #fff; }
  button.primary { background: #166534; border-color: var(--ok); }
  button.gold { background: #713f12; border-color: var(--gold); }
  button.danger { background: #7f1d1d; border-color: var(--bad); }
  button.export { background: #0369a1; border-color: var(--accent); }
  main { display: grid; grid-template-columns: 1fr 330px; gap: 12px; padding: 12px; height: calc(100vh - 58px); }
  .stage-wrap {
    background: #090c10; border: 1px solid var(--border); border-radius: 8px;
    display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 8px; overflow: hidden;
  }
  canvas { max-width: 100%; max-height: calc(100vh - 115px); border: 1px solid #334155; cursor: crosshair; background: #000; }
  .hint-bar { margin-top: 6px; font-size: 12px; color: var(--muted); text-align: center; }
  aside {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 12px; display: flex; flex-direction: column; gap: 10px; overflow-y: auto;
  }
  .row { display: flex; gap: 6px; align-items: center; }
  .row > * { flex: 1; }
  .label { font-size: 12px; color: var(--muted); margin-bottom: 3px; }
  .box-list { flex: 1; min-height: 150px; overflow-y: auto; border: 1px solid var(--border); border-radius: 6px; padding: 4px; background: #11161f; }
  .box-item {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    padding: 5px 7px; border-radius: 5px; font-size: 12px; cursor: pointer; margin-bottom: 3px;
  }
  .box-item.selected { background: #1e3a5f; border: 1px solid var(--accent); }
  .pill { font-size: 11px; padding: 2px 6px; border-radius: 99px; background: #263142; }
  .reading-box {
    font-size: 12px; line-height: 1.45; color: #cbd5e1; background: #11161f;
    border: 1px solid var(--border); border-radius: 6px; padding: 7px 8px;
    max-height: 92px; overflow-y: auto; white-space: pre-wrap; word-break: break-word;
  }
  .pill.overlay { background: #78350f; color: #fde68a; }
  #toast { font-size: 12px; color: var(--accent); min-height: 18px; word-break: break-all; }
</style>
</head>
<body>
<header>
  <div class="tabs" id="filterTabs">
    <button data-filter="needs_review" class="active">待审疑难 (<span id="cnt-needs">0</span>)</button>
    <button data-filter="auto">全部未审 (<span id="cnt-auto">0</span>)</button>
    <button data-filter="approved">已通过 (<span id="cnt-approved">0</span>)</button>
    <button data-filter="golden_val">黄金验证 (<span id="cnt-golden">0</span>)</button>
    <button data-filter="all">全部 (<span id="cnt-total">0</span>)</button>
  </div>
  <div class="row" style="flex: 0 0 auto;">
    <span id="counter" class="pill">0 / 0</span>
    <button id="btnPrev">← 上张</button>
    <button id="btnNext">下张 →</button>
    <button id="btnExport" class="export">导出训练集 Zip</button>
  </div>
</header>

<main>
  <section class="stage-wrap">
    <canvas id="cv" width="1280" height="720"></canvas>
    <div class="hint-bar">
      快捷键：<b>Y / Enter</b> 放行通过并下一张 · <b>G</b> 设为黄金验证 · <b>S</b> 废弃跳过 · <b>Shift+拖拽 / N键</b> 画新框 · <b>X / Del</b> 删选中框 · <b>← / →</b> 翻页
    </div>
  </section>

  <aside>
    <div>
      <div class="label">样本 ID / 状态 <span id="overlayBadge" class="pill" style="display:none;">教程/遮罩锁定</span></div>
      <div class="row">
        <span id="metaId" class="pill">-</span>
        <span id="metaStatus" class="pill">-</span>
      </div>
    </div>

    <div>
      <div class="label">子代理读屏结果（先看文字再框按钮）</div>
      <div id="screenReading" class="reading-box">（无）</div>
    </div>

    <div>
      <div class="label">场景分类 (Scene)</div>
      <select id="sceneSelect" style="width: 100%;"></select>
    </div>

    <div>
      <div class="label">画新框类别 / 修改选中框类别</div>
      <div class="row">
        <select id="clsSelect"></select>
        <button id="btnDrawMode" style="flex: 0 0 auto;">画框模式 (N)</button>
      </div>
    </div>

    <div class="row">
      <button id="btnApprove" class="primary">通过 (Y)</button>
      <button id="btnGolden" class="gold">黄金验证 (G)</button>
      <button id="btnDiscard" class="danger">废弃 (S)</button>
    </div>

    <div class="label">标注框 (<span id="boxCount">0</span>) — 点击选中，拖动四边/内部调整</div>
    <div class="box-list" id="boxList"></div>

    <div id="toast"></div>
  </aside>
</main>

<script>
const W = 1280, H = 720;
const PALETTE = ["#22c55e", "#38bdf8", "#f59e0b", "#ec4899", "#a78bfa", "#2dd4bf"];
let meta = { scene_classes: [], scene_class_zh: {}, detection_classes: [], detection_class_zh: {}, counts: {} };
let items = [];
let idx = 0;
let curFilter = "needs_review";
let didInitialFallback = false;
let curBoxes = [];
let selectedIdx = -1;
let drawMode = false;
let imgObj = new Image();
let dragState = null;

const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");
const sceneSelect = document.getElementById("sceneSelect");
const clsSelect = document.getElementById("clsSelect");
const boxList = document.getElementById("boxList");
const toastEl = document.getElementById("toast");

function toast(msg) { toastEl.textContent = msg; }
function clsColor(clsName) {
  const i = Math.max(0, meta.detection_classes.indexOf(clsName));
  return PALETTE[i % PALETTE.length];
}

function updateCountsUI() {
  const c = meta.counts || {};
  document.getElementById("cnt-needs").textContent = c.needs_review ?? 0;
  document.getElementById("cnt-auto").textContent = c.auto ?? 0;
  document.getElementById("cnt-approved").textContent = c.approved ?? 0;
  document.getElementById("cnt-golden").textContent = c.golden_val ?? 0;
  document.getElementById("cnt-total").textContent = c.total ?? 0;
}

function clsZh(clsName) {
  return (meta.detection_class_zh && meta.detection_class_zh[clsName]) || "";
}
function sceneZh(sceneName) {
  return (meta.scene_class_zh && meta.scene_class_zh[sceneName]) || "";
}

async function fetchMeta() {
  const res = await fetch("/api/meta");
  meta = await res.json();
  if (!sceneSelect.options.length) {
    for (const s of meta.scene_classes) {
      const opt = document.createElement("option");
      const sz = sceneZh(s);
      opt.value = s; opt.textContent = sz ? `${s} (${sz})` : s;
      sceneSelect.appendChild(opt);
    }
    for (const d of meta.detection_classes) {
      const opt = document.createElement("option");
      const dz = clsZh(d);
      opt.value = d; opt.textContent = dz ? `${d} (${dz})` : d;
      clsSelect.appendChild(opt);
    }
  }
  updateCountsUI();
}

async function loadItems(keepId = null) {
  await fetchMeta();
  if (!didInitialFallback && curFilter === "needs_review" && (meta.counts?.needs_review ?? 0) === 0 && (meta.counts?.auto ?? 0) > 0) {
    didInitialFallback = true;
    curFilter = "auto";
    document.querySelectorAll("#filterTabs button").forEach(b => {
      b.classList.toggle("active", b.dataset.filter === "auto");
    });
  } else {
    didInitialFallback = true;
  }
  const res = await fetch(`/api/items?filter=${encodeURIComponent(curFilter)}`);
  const data = await res.json();
  items = data.items || [];
  if (keepId) {
    const found = items.findIndex(x => x.id === keepId);
    idx = found >= 0 ? found : Math.min(idx, Math.max(0, items.length - 1));
  } else {
    idx = Math.min(idx, Math.max(0, items.length - 1));
  }
  loadCurrent();
}

function loadCurrent() {
  selectedIdx = -1;
  if (!items.length) {
    document.getElementById("counter").textContent = "0 / 0";
    document.getElementById("metaId").textContent = "空队列";
    document.getElementById("metaStatus").textContent = "-";
    document.getElementById("overlayBadge").style.display = "none";
    document.getElementById("screenReading").textContent = "（无）";
    curBoxes = [];
    ctx.clearRect(0, 0, W, H);
    renderBoxList();
    return;
  }
  const it = items[idx];
  document.getElementById("counter").textContent = `${idx + 1} / ${items.length}`;
  document.getElementById("metaId").textContent = it.id;
  document.getElementById("metaStatus").textContent = it.status + (it.needs_review ? " (疑难)" : "");
  const badge = document.getElementById("overlayBadge");
  badge.style.display = it.has_blocking_overlay ? "inline-block" : "none";
  badge.className = "pill" + (it.has_blocking_overlay ? " overlay" : "");
  const clickList = (it.clickable_summary || []).length ? `\n[可点击] ${(it.clickable_summary || []).join("、")}` : "";
  document.getElementById("screenReading").textContent = (it.screen_reading || "（无读屏记录）") + clickList;
  sceneSelect.value = it.scene || meta.scene_classes[0] || "";
  curBoxes = JSON.parse(JSON.stringify(it.boxes || []));
  imgObj = new Image();
  imgObj.onload = () => drawCanvas();
  imgObj.src = `/api/image/${encodeURIComponent(it.id)}?t=${Date.now()}`;
  renderBoxList();
}

function drawCanvas() {
  ctx.clearRect(0, 0, W, H);
  if (imgObj.complete && imgObj.naturalWidth) {
    ctx.drawImage(imgObj, 0, 0, W, H);
  }
  curBoxes.forEach((b, i) => {
    const [x1, y1, x2, y2] = b.bbox_xyxy;
    const col = clsColor(b.cls);
    const sel = i === selectedIdx;
    ctx.lineWidth = sel ? 3 : 2;
    ctx.strokeStyle = sel ? "#ffffff" : col;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    if (sel) {
      ctx.fillStyle = "rgba(56, 189, 248, 0.14)";
      ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
      ctx.fillStyle = "#fff";
      for (const [hx, hy] of [[x1, y1], [x2, y1], [x1, y2], [x2, y2]]) {
        ctx.fillRect(hx - 4, hy - 4, 8, 8);
      }
    }
    const dz = clsZh(b.cls);
    const shortTag = dz ? `${b.cls}·${dz}` : b.cls;
    const label = `${i + 1}:${shortTag}${b.text ? "(" + b.text + ")" : ""}`;
    ctx.font = "13px monospace";
    const tw = ctx.measureText(label).width + 8;
    const ly = Math.max(18, y1);
    ctx.fillStyle = col;
    ctx.fillRect(x1, ly - 18, tw, 18);
    ctx.fillStyle = "#081018";
    ctx.fillText(label, x1 + 4, ly - 4);
  });
  if (dragState && dragState.mode === "new") {
    const [x1, y1, x2, y2] = dragState.preview;
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 4]);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.setLineDash([]);
  }
}

function renderBoxList() {
  document.getElementById("boxCount").textContent = curBoxes.length;
  boxList.innerHTML = "";
  curBoxes.forEach((b, i) => {
    const div = document.createElement("div");
    div.className = "box-item" + (i === selectedIdx ? " selected" : "");
    const dz = clsZh(b.cls);
    const zhSpan = dz ? ` <span style="color:var(--muted);">[${dz}]</span>` : "";
    div.innerHTML = `<span>${i + 1}. <b>${b.cls}</b>${zhSpan} ${b.text || ""}</span><button data-del="${i}" style="padding:2px 6px;">×</button>`;
    div.onclick = (ev) => {
      if (ev.target.dataset.del !== undefined) {
        curBoxes.splice(Number(ev.target.dataset.del), 1);
        selectedIdx = -1;
        renderBoxList(); drawCanvas();
        return;
      }
      selectedIdx = i;
      clsSelect.value = b.cls;
      renderBoxList(); drawCanvas();
    };
    boxList.appendChild(div);
  });
}

function canvasXY(ev) {
  const rect = cv.getBoundingClientRect();
  return [
    Math.max(0, Math.min(W, Math.round((ev.clientX - rect.left) * W / rect.width))),
    Math.max(0, Math.min(H, Math.round((ev.clientY - rect.top) * H / rect.height))),
  ];
}

function hitHandle(x, y, box) {
  const [x1, y1, x2, y2] = box;
  const r = 10;
  if (Math.abs(x - x1) <= r && Math.abs(y - y1) <= r) return "tl";
  if (Math.abs(x - x2) <= r && Math.abs(y - y1) <= r) return "tr";
  if (Math.abs(x - x1) <= r && Math.abs(y - y2) <= r) return "bl";
  if (Math.abs(x - x2) <= r && Math.abs(y - y2) <= r) return "br";
  return null;
}

cv.addEventListener("mousedown", (ev) => {
  if (!items.length) return;
  const [x, y] = canvasXY(ev);
  if (drawMode || ev.shiftKey) {
    dragState = { mode: "new", sx: x, sy: y, preview: [x, y, x, y] };
    return;
  }
  if (selectedIdx >= 0 && curBoxes[selectedIdx]) {
    const corner = hitHandle(x, y, curBoxes[selectedIdx].bbox_xyxy);
    if (corner) {
      dragState = { mode: "resize", corner, orig: [...curBoxes[selectedIdx].bbox_xyxy] };
      return;
    }
  }
  for (let i = curBoxes.length - 1; i >= 0; i--) {
    const [x1, y1, x2, y2] = curBoxes[i].bbox_xyxy;
    if (x >= x1 && x <= x2 && y >= y1 && y <= y2) {
      selectedIdx = i;
      clsSelect.value = curBoxes[i].cls;
      dragState = { mode: "move", sx: x, sy: y, orig: [x1, y1, x2, y2] };
      renderBoxList(); drawCanvas();
      return;
    }
  }
  selectedIdx = -1;
  renderBoxList(); drawCanvas();
});

window.addEventListener("mousemove", (ev) => {
  if (!dragState) return;
  const [x, y] = canvasXY(ev);
  if (dragState.mode === "new") {
    dragState.preview = [Math.min(dragState.sx, x), Math.min(dragState.sy, y), Math.max(dragState.sx, x), Math.max(dragState.sy, y)];
  } else if (dragState.mode === "move" && selectedIdx >= 0) {
    const [ox1, oy1, ox2, oy2] = dragState.orig;
    const dx = x - dragState.sx, dy = y - dragState.sy;
    const bw = ox2 - ox1, bh = oy2 - oy1;
    const nx1 = Math.max(0, Math.min(W - bw, ox1 + dx));
    const ny1 = Math.max(0, Math.min(H - bh, oy1 + dy));
    curBoxes[selectedIdx].bbox_xyxy = [nx1, ny1, nx1 + bw, ny1 + bh];
  } else if (dragState.mode === "resize" && selectedIdx >= 0) {
    let [x1, y1, x2, y2] = dragState.orig;
    if (dragState.corner.includes("l")) x1 = Math.min(x2 - 4, x);
    if (dragState.corner.includes("r")) x2 = Math.max(x1 + 4, x);
    if (dragState.corner.includes("t")) y1 = Math.min(y2 - 4, y);
    if (dragState.corner.includes("b")) y2 = Math.max(y1 + 4, y);
    curBoxes[selectedIdx].bbox_xyxy = [x1, y1, x2, y2];
  }
  drawCanvas();
});

window.addEventListener("mouseup", () => {
  if (!dragState) return;
  if (dragState.mode === "new") {
    const [x1, y1, x2, y2] = dragState.preview;
    if ((x2 - x1) >= 8 && (y2 - y1) >= 8) {
      curBoxes.push({ cls: clsSelect.value, bbox_xyxy: [x1, y1, x2, y2], text: "", confidence: 1.0 });
      selectedIdx = curBoxes.length - 1;
      drawMode = false;
      document.getElementById("btnDrawMode").classList.remove("active");
      renderBoxList();
    }
  }
  dragState = null;
  drawCanvas();
});

clsSelect.addEventListener("change", () => {
  if (selectedIdx >= 0 && curBoxes[selectedIdx]) {
    curBoxes[selectedIdx].cls = clsSelect.value;
    renderBoxList(); drawCanvas();
  }
});

async function saveCurrent(newStatus) {
  if (!items.length) return;
  const it = items[idx];
  const res = await fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      id: it.id,
      scene: sceneSelect.value,
      status: newStatus,
      boxes: curBoxes,
    }),
  });
  const data = await res.json();
  if (!res.ok || !data.ok) {
    toast("保存失败: " + JSON.stringify(data));
    return;
  }
  toast(`已保存 ${it.id} -> ${newStatus}`);
  const nextId = items[idx + 1]?.id || items[idx - 1]?.id || null;
  await loadItems(nextId);
}

document.getElementById("btnApprove").onclick = () => saveCurrent("approved");
document.getElementById("btnGolden").onclick = () => saveCurrent("golden_val");
document.getElementById("btnDiscard").onclick = () => saveCurrent("discarded");
document.getElementById("btnPrev").onclick = () => { if (idx > 0) { idx--; loadCurrent(); } };
document.getElementById("btnNext").onclick = () => { if (idx + 1 < items.length) { idx++; loadCurrent(); } };
document.getElementById("btnDrawMode").onclick = () => {
  drawMode = !drawMode;
  document.getElementById("btnDrawMode").classList.toggle("active", drawMode);
};
document.getElementById("btnExport").onclick = async () => {
  toast("正在打包导出训练集...");
  const res = await fetch("/api/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ val_ratio: 0.15, only_approved: false }),
  });
  const data = await res.json();
  toast(res.ok ? `导出成功：共 ${data.total} 张 (train=${data.train}, val=${data.val}) -> ${data.zip_path}` : JSON.stringify(data));
};

document.querySelectorAll("#filterTabs button").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll("#filterTabs button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    curFilter = btn.dataset.filter;
    idx = 0;
    loadItems();
  };
});

window.addEventListener("keydown", (ev) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(ev.target.tagName)) return;
  const k = ev.key.toLowerCase();
  if (k === "y" || ev.key === "Enter") { ev.preventDefault(); saveCurrent("approved"); }
  else if (k === "g") { ev.preventDefault(); saveCurrent("golden_val"); }
  else if (k === "s") { ev.preventDefault(); saveCurrent("discarded"); }
  else if (k === "n") { ev.preventDefault(); document.getElementById("btnDrawMode").click(); }
  else if ((k === "x" || ev.key === "Delete" || ev.key === "Backspace") && selectedIdx >= 0) {
    ev.preventDefault();
    curBoxes.splice(selectedIdx, 1);
    selectedIdx = -1;
    renderBoxList(); drawCanvas();
  }
  else if (ev.key === "ArrowLeft" && idx > 0) { idx--; loadCurrent(); }
  else if (ev.key === "ArrowRight" && idx + 1 < items.length) { idx++; loadCurrent(); }
});

loadItems();
</script>
</body>
</html>
"""


def _compute_counts(records: dict[str, dict[str, Any]]) -> dict[str, int]:
    counts = {"needs_review": 0, "auto": 0, "approved": 0, "golden_val": 0, "discarded": 0, "total": len(records)}
    for row in records.values():
        status = str(row.get("status") or "auto").lower()
        if status in counts:
            counts[status] += 1
        if status == "auto" and bool(row.get("needs_review")):
            counts["needs_review"] += 1
    return counts


def create_review_app(dataset_root: Path | str) -> FastAPI:
    """Create the minimalist local Web annotation review FastAPI application."""
    root = Path(dataset_root).resolve()
    app = FastAPI(title="Dafeiyu M1 Dataset Review UI", version="1.0.0")
    app.state.dataset_root = root

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(_REVIEW_HTML)

    @app.get("/api/meta")
    def api_meta() -> dict[str, Any]:
        records = load_latest_annotations(root)
        return {**ontology_metadata(), "counts": _compute_counts(records)}

    @app.get("/api/items")
    def api_items(filter: str = Query(default="needs_review")) -> dict[str, Any]:
        records = load_latest_annotations(root)
        flt = filter.strip().lower()
        selected: list[dict[str, Any]] = []
        for item_id in sorted(records):
            row = records[item_id]
            status = str(row.get("status") or "auto").lower()
            if flt == "needs_review" and not (status == "auto" and bool(row.get("needs_review"))):
                continue
            elif flt in {"auto", "approved", "golden_val", "discarded"} and status != flt:
                continue
            selected.append(row)
        return {"ok": True, "items": selected}

    @app.get("/api/image/{item_id}")
    def api_image(item_id: str) -> FileResponse:
        records = load_latest_annotations(root)
        row = records.get(item_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Annotation item not found")
        rel = str(row.get("image_path") or "").strip()
        if not rel:
            raise HTTPException(status_code=404, detail="Missing image_path")
        target = (root / rel).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise HTTPException(status_code=404, detail="Image file missing")
        return FileResponse(target, media_type="image/jpeg")

    @app.post("/api/save")
    def api_save(req: SaveReviewRequest) -> dict[str, Any]:
        records = load_latest_annotations(root)
        existing = records.get(req.id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Unknown item id: {req.id}")
        scene = req.scene.strip().upper()
        if scene not in _SCENE_SET:
            raise HTTPException(status_code=422, detail=f"Invalid scene: {req.scene}")
        status = req.status.strip().lower()
        if status not in _VALID_STATUSES:
            raise HTTPException(status_code=422, detail=f"Invalid status: {req.status}")

        cleaned_boxes: list[dict[str, Any]] = []
        for b in req.boxes:
            if not isinstance(b, dict):
                continue
            cls_name = str(b.get("cls") or "").strip()
            if cls_name not in _DET_SET:
                raise HTTPException(status_code=422, detail=f"Invalid detection class: {cls_name}")
            xyxy = clamp_xyxy(b.get("bbox_xyxy") or ())
            if xyxy is None:
                continue
            cleaned_boxes.append(
                {
                    "cls": cls_name,
                    "bbox_xyxy": xyxy,
                    "box_1000": xyxy_to_box_1000(xyxy),
                    "text": str(b.get("text") or "").strip(),
                    "confidence": float(b.get("confidence", 1.0)),
                }
            )

        grounding = req.grounding_phrases
        if grounding is None:
            grounding = [
                {
                    "phrase": f"{b['cls'].replace('_', ' ')} {b['text']}".strip(),
                    "bbox_xyxy": b["bbox_xyxy"],
                    "box_1000": b["box_1000"],
                }
                for b in cleaned_boxes
            ]

        updated = {
            **existing,
            "scene": scene,
            "status": status,
            "needs_review": False if status in {"approved", "golden_val", "discarded"} else bool(existing.get("needs_review")),
            "boxes": cleaned_boxes,
            "grounding_phrases": grounding,
            "reviewed_at": now_iso(timespec="seconds"),
        }
        append_annotation_entries(root, [updated])
        return {"ok": True, "item": updated}

    @app.post("/api/export")
    def api_export(req: ExportRequest = Body(default_factory=ExportRequest)) -> dict[str, Any]:
        summary = export_training_bundle(
            root,
            root / "export",
            val_ratio=req.val_ratio,
            only_approved=req.only_approved,
        )
        return {"ok": True, **summary}

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="Start Dafeiyu M1 local annotation review UI")
    parser.add_argument("--dataset-root", type=Path, default=REPO_ROOT / "datasets")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8777)
    args = parser.parse_args()

    app = create_review_app(args.dataset_root)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Antigravity `run_workflow` script using parallel Gemini vision subagents for M1 UI labeling.

V1.2 enforces Buttons-Only & Full-Widget-Bounds labeling:
1. Read visible text ONLY into `screen_reading` to understand context and clickability.
2. NEVER box pure text, speech bubbles, subtitles, or stage descriptions.
3. Box ONLY genuinely clickable buttons, nav tabs, shop/mission items, and cards using
   each widget's FULL visual tile/button boundary (never shrunk to inner characters).
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

_FALLBACK_REPO = Path.cwd()
_THIS_REPO = Path(__file__).resolve().parents[1] if "__file__" in globals() else _FALLBACK_REPO
REPO_ROOT = Path(args.get("repo_root") or (_THIS_REPO if (_THIS_REPO / "ak_v3").is_dir() else _FALLBACK_REPO))
VENV_PY = str(REPO_ROOT / ".venv" / "bin" / "python")
SYNC_SCRIPT = str(REPO_ROOT / "scripts" / "m1_dataset_sync.py")

DATASET_ROOT = Path(args.get("dataset_root") or (REPO_ROOT / "datasets")).resolve()
QUEUE_FILE = Path(args.get("queue_path") or (DATASET_ROOT / "work" / "queue.jsonl")).resolve()
BATCH_SIZE = max(1, min(6, int(args.get("batch_size", 2))))
MAX_ITEMS = max(1, int(args.get("max_items", 100)))
MODEL_TIER = str(args.get("model", "inherit") or "inherit")


def _load_latest_ontology() -> tuple[dict, list[str], list[str], dict[str, str]]:
    out = subprocess.check_output(
        [
            VENV_PY,
            "-c",
            "import json; from ak_v3.dataset.ontology import ontology_metadata; print(json.dumps(ontology_metadata(), ensure_ascii=False))",
        ],
        text=True,
    )
    meta = json.loads(out)
    meta_path = DATASET_ROOT / "dataset_meta.json"
    if meta_path.is_file():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing.get("ontology_version") != meta.get("ontology_version"):
            existing.update(meta)
            meta_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return (
        meta,
        list(meta["scene_classes"]),
        list(meta["detection_classes"]),
        dict(meta.get("detection_class_zh") or {}),
    )


META, SCENE_CLASSES, DETECTION_CLASSES, DETECTION_CLASS_ZH = _load_latest_ontology()

ANNOTATION_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "screen_reading": {"type": "string"},
                    "has_blocking_overlay": {"type": "boolean"},
                    "clickable_summary": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "scene": {"type": "string", "enum": SCENE_CLASSES},
                    "scene_confidence": {"type": "number"},
                    "boxes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "cls": {"type": "string", "enum": DETECTION_CLASSES},
                                "box_2d": {
                                    "type": "array",
                                    "items": {"type": "integer"},
                                    "minItems": 4,
                                    "maxItems": 4,
                                },
                                "text": {"type": "string"},
                                "clickable": {"type": "boolean"},
                                "confidence": {"type": "number"},
                            },
                            "required": ["cls", "box_2d", "clickable"],
                        },
                    },
                    "grounding_phrases": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "phrase": {"type": "string"},
                                "box_2d": {
                                    "type": "array",
                                    "items": {"type": "integer"},
                                    "minItems": 4,
                                    "maxItems": 4,
                                },
                            },
                            "required": ["phrase", "box_2d"],
                        },
                    },
                },
                "required": [
                    "id",
                    "screen_reading",
                    "has_blocking_overlay",
                    "clickable_summary",
                    "scene",
                    "scene_confidence",
                    "boxes",
                ],
            },
        }
    },
    "required": ["items"],
}


def _build_batch_prompt(batch: list[dict]) -> str:
    compact_items = [
        {
            "id": item["id"],
            "gridded_image_path": item["abs_gridded_path"],
            "stage_code_hint": item.get("stage_code", ""),
            "scene_hint": item.get("scene_hint", ""),
            "ocr_lines": item.get("ocr_lines", [])[:20],
        }
        for item in batch
    ]
    cls_glossary = [f"{cls}={DETECTION_CLASS_ZH.get(cls, cls)}" for cls in DETECTION_CLASSES]
    return (
        "你是明日方舟 UI 目标检测标注专家。请逐张调用 `read_file` 查看下列 1280×720（已叠加青色 0..1000 坐标网格刻度）截图，严格执行 V1.2「只标按钮、框全按钮、不标纯文字」标注协议：\n\n"
        f"可选场景 `scene`（{len(SCENE_CLASSES)}类）：{json.dumps(SCENE_CLASSES, ensure_ascii=False)}\n"
        f"可选按钮/控件 `cls`（{len(DETECTION_CLASSES)}类）：{json.dumps(cls_glossary, ensure_ascii=False)}\n\n"
        "### 三条铁律（违反一条即判定不合格）：\n"
        "1. **铁律一 · 严禁标注任何纯文字 / 对话框 / 字幕 / 标题 / 数字**：\n"
        "   - 先把画面文字读出来放进 `screen_reading` 和 `clickable_summary` 里（用来判断场景与按钮语义），**绝不允许把纯文字、可露希尔教学气泡、底部剧情对话条、关卡简介、装饰英文、理智/龙门币数字画进 `boxes`！**\n"
        "2. **铁律二 · 必须框住完整按钮 / 卡片 / 页签的外框边界（Full Visual Button Bounds）**：\n"
        "   - 严禁只紧贴按钮中间几个汉字画小框！必须沿着按钮底色/边框/图标外缘画完整矩形框：\n"
        "     * 主界面 `btn_shop`（采购中心）、`btn_combat`（作战）、`btn_squad`（编队）、`btn_operator`（干员）、`btn_mission`（任务）、`btn_base`（基建）、`btn_depot`（仓库）、`btn_recruit`（公开招募）、`btn_headhunt`（干员寻访）等 → 必须包住**整个磁贴底板 + 图标 + 文字**；\n"
        "     * 顶部/左侧页签 `nav_tab`（如可露希尔推荐/源石交易所/凭证交易所/家具商店/信用交易所/月卡等）→ 必须包住**整格页签矩形（含小图标与左右竖线边界）**；\n"
        "     * `operator_card` → 必须包住**整张竖向干员立绘卡片**；\n"
        "     * `btn_start_action`、`btn_start_mission_red`、`btn_quick_squad`、`btn_support_unit`、`btn_shop_item`（如「免费领取」/商品卡）、`btn_sort_filter` → 必须包住**完整按钮矩形底板**。\n"
        "3. **铁律三 · 按场景用准语义类别，尽量少用 `btn_generic`**：\n"
        "   - **主界面 (`HOME`)**：标齐所有可见入口磁贴与图标：`btn_combat`、`btn_squad`、`btn_operator`、`btn_shop`、`btn_recruit`、`btn_headhunt`、`btn_mission`、`btn_base`、`btn_depot`、`btn_mail`、`btn_settings`、`btn_friends`、`btn_activity`、`red_dot`。\n"
        "   - **采购中心/商店 (`GACHA_SHOP`, `has_blocking_overlay=false`)**：`btn_back`、`btn_home`、`btn_info`、顶部与左侧每一格 `nav_tab`、主区「免费领取」或商品购买卡 `btn_shop_item`、`red_dot`。\n"
        "   - **编队准备 (`SQUAD_PREP`)**：`btn_back`、`btn_home`、可见干员槽 `operator_card`、`btn_quick_squad`（快捷编队）、`btn_support_unit`（助战干员）、`btn_start_mission_red`（红色开始行动）。\n"
        "   - **干员列表 (`OPERATOR_LIST`)**：`btn_back`、`btn_home`、顶部排序筛选钮 `btn_sort_filter`（等级/稀有度/获取时间等）、每张干员卡 `operator_card`、右下确认/取消按钮 `btn_confirm`/`btn_cancel`。\n"
        "   - **选关/关卡详情 (`STAGE_MAP`/`STAGE_DETAIL`)**：`btn_back`、`btn_home`、`stage_node`/`stage_node_selected`、`proxy_checkbox_on`/`proxy_checkbox_off`、`btn_start_action`。\n"
        "   - **战斗中 (`BATTLE_RUNNING`)**：`battle_pause_btn`、`battle_speed_btn`、底部待部署 `battle_hand_card`、就绪技能 `battle_skill_ready`、`battle_retreat_btn`。\n"
        "   - **新手教学 (`TUTORIAL_GUIDE`, `has_blocking_overlay=true`)**：\n"
        "     * 若有黑色半透明遮罩 + 白色高亮发光的可点按钮 → **只框那个唯一发亮的目标按钮 `tutorial_spotlight`**（框住整个按钮轮廓，绝不框教学气泡文字！）+ 未压暗的 `skip_btn`（若有）；严禁框被压暗的背景按钮；\n"
        "     * 若只有教学弹窗/说话提示、画面上没有单独发亮目标按钮（点击任意处继续）→ `boxes=[]`（宁空勿框文字！）。\n"
        "   - **剧情对话 (`DIALOGUE_STORY`)**：有右上角「跳过」才标 `skip_btn`，否则 `boxes=[]`。\n"
        "   - **非游戏界面 (`NON_GAME`)**：`boxes=[]`。\n\n"
        "### 坐标格式：\n"
        "- `box_2d` 严格使用 `[ymin, xmin, ymax, xmax]`（0..1000，对照青色坐标刻度），并把 `clickable` 设为真实可点击性。\n"
        "- 为关键按钮生成简短中文或英文 `grounding_phrases`（如 `商店按钮 采购中心`、`btn_shop 采购中心`、`btn_start_action 开始行动`、`nav_tab 凭证交易所`）。\n\n"
        f"待标注批次（共 {len(compact_items)} 张）：\n"
        f"{json.dumps(compact_items, ensure_ascii=False, indent=2)}\n\n"
        "完成后调用 `finish` 返回满足 schema 的 JSON。"
    )


async def _run() -> dict:
    phase("Prepare Unlabeled Queue")
    if not QUEUE_FILE.is_file():
        subprocess.run(
            [
                VENV_PY,
                SYNC_SCRIPT,
                "--dataset-root",
                str(DATASET_ROOT),
                "--prepare-queue",
                "--force-regrid",
                "--queue-file",
                str(QUEUE_FILE),
                "--limit",
                str(MAX_ITEMS),
            ],
            check=True,
        )
    queue: list[dict] = []
    if QUEUE_FILE.is_file():
        for line in QUEUE_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
            raw = line.strip()
            if raw:
                queue.append(json.loads(raw))
    queue = queue[:MAX_ITEMS]

    if not queue:
        log("No unlabeled frames in queue.")
        return {"labeled": 0, "needs_review": 0, "scenes": {}}

    batches = [queue[i : i + BATCH_SIZE] for i in range(0, len(queue), BATCH_SIZE)]
    log(
        f"Loaded {len(queue)} items into {len(batches)} parallel batch(es) "
        f"(model={MODEL_TIER}, ontology={META['ontology_version']})."
    )

    phase("Parallel Gemini Vision Subagent Labeling")
    batch_results = await parallel(
        batches,
        lambda batch: agent(
            _build_batch_prompt(batch),
            schema=ANNOTATION_SCHEMA,
            role=f"UI Button Labeler ({batch[0]['id']})",
            type_name="research",
            model=MODEL_TIER,
        ),
    )

    phase("Normalize & Save Annotations")
    raw_items: list[dict] = []
    for res in batch_results:
        for raw_item in (res or {}).get("items", []):
            if isinstance(raw_item, dict):
                raw_items.append(raw_item)

    raw_out = DATASET_ROOT / "work" / "raw_subagent_batch.json"
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    raw_out.write_text(json.dumps({"items": raw_items}, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_out = subprocess.check_output(
        [
            VENV_PY,
            SYNC_SCRIPT,
            "--dataset-root",
            str(DATASET_ROOT),
            "--queue-file",
            str(QUEUE_FILE),
            "--apply-raw",
            str(raw_out),
            "--annotator",
            f"gemini_{MODEL_TIER}",
        ],
        text=True,
    )
    summary = json.loads(summary_out.strip().splitlines()[-1])
    log("M1 Subagent Labeling Summary:", json.dumps(summary, ensure_ascii=False))
    return summary


result = await _run()
result

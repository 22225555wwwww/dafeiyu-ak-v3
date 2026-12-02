# 阶段 A 详细工程设计文档：止血当前阻塞与本地 0 Token 快手

> 关联总纲：[V4_FAST_SLOW_ARCHITECTURE_PLAN.md](./V4_FAST_SLOW_ARCHITECTURE_PLAN.md)
> 适用分支：`main`（当前基线 `dbf8ffa`）｜本文档仅定义可落地的工程设计与验收标准，严格分两批实施。

---

## 1. 总览与分批交付策略

结合 2026-11-30 19:10–20:03 NAS 实机事件流定位出的 5 个阻塞问题，阶段 A 按风险与收益拆为 **两批增量交付**：

| 批次 | 包含子项 | 目标文件 | 收益与上线风险 |
| :--- | :--- | :--- | :--- |
| **A-Batch 1（止血修复）** | **A1** OCR 串字纠偏与双因子校验<br>**A2** 地图 `stage_node` 锚框局部 OCR<br>**A3** `SQUAD_PREP` 自动单步回退<br>**A5-1** `deploy_operator` 悬置取消复位 | [maa_toolkit.py](../ak_v3/engines/maa_toolkit.py)<br>[gestures.py](../ak_v3/device/gestures.py) | 不新增工具、不改大脑 Prompt；立即根除 `"N1-3"` 误拦截、`BattleStartPre`、`29s` 找不到关卡节点与战内压暗残留 |
| **A-Batch 2（本地快操作技能）** | **A5-2** `fast_squad_fill` 快捷编队闭环<br>**A4** `fast_levelup_operator` 喂经验升级 | `ak_v3/engines/fast_skills.py`（新建）<br>[tools.py](../ak_v3/brain/tools.py)<br>[runtime.py](../ak_v3/brain/runtime.py) | 用确定性 OpenVINO-FSM 替代大模型多步手点编队与喂录像带，单步 `<0.3s`、0 Token；其中 A4 内置 `dry_run` 首帧采集门控，确保 0 误点 |

```mermaid
flowchart LR
    U["MAA Copilot / RunPlan 入口"] --> C1{"A3: 当前处于 SQUAD_PREP?"}
    C1 -- "是 (OpenVINO>=0.75 或 btn_quick_squad)" --> B1["点击 btn_back 退回 STAGE_DETAIL"]
    B1 --> C2{"A1: 目标关卡匹配?"}
    C1 -- "否" --> C2
    C2 -- "已匹配 (纠偏 N1-3 + 中文名双因子)" --> MAA["移交 MaaCore 秒速编队+自动打关"]
    C2 -- "在地图页或未打开抽屉" --> A2["A2: OpenVINO stage_node 局部 OCR 定位点击"]
    A2 --> MAA
```

---

## 2. A1 详细设计：关卡详情页 OCR 串字纠偏与双因子校验

### 2.1 问题定位
- 代码位置：[maa_toolkit.py](../ak_v3/engines/maa_toolkit.py#L174-L215)（`_extract_stage_codes`）、[maa_toolkit.py](../ak_v3/engines/maa_toolkit.py#L1219-L1307)（`_inspect_stage_detail_from_items` / `_inspect_stage_detail_from_obs`）。
- 实机故障（20:02:21）：右侧详情页标题为 `OPERATION 1-3`，PPOCR 将 `OPERATION` 结尾的 `N` 与 `1-3` 粘连成 `"N1-3"`。当前 `_extract_stage_codes` 对 `gamedata.lookup_stage("N1-3")` 未命中的 token 仅过滤 `head.isdigit() and int(head) > 17`，仍把 `"N1-3"` 保留为有效 `header_codes`，引发 `当前打开的关卡详情页是「N1-3」，与作业目标「1-3」不符` 的致命误拦截。
- 次生风险：在部分详情页上，右侧橙/蓝色大按钮里的 `"开始行动"` 竖排文字常被 PPOCR 拆成 `"开始"` 与 `"行动"` 两行，导致仅依赖 `ocr_lines` 的 `has_start` 漏检。

### 2.2 代码级改造方案
1. **在 `_extract_stage_codes(text, gamedata)` 中清理前缀串字与拦截伪代号**：
   - 归一化后先剥离 `OPERATION` 系列粘连前缀：`re.sub(r"OPERAT(?:ION|IO|I)?\s*", " ", norm)`。
   - 正则命中每个候选 `token` 后按以下优先级解析：
     - **Step 1**：查 `gamedata.lookup_stage(token)`；命中则返回规范 `code`。
     - **Step 2**：若未命中且 `token` 匹配 `^[A-Z]{1,2}(\d{1,2}-\d{1,2})$`（如 `"N1-3"`、`"ON1-3"`），提取数字主线尾部 `stripped = m.group(1)`（`"1-3"`）再查 `gamedata.lookup_stage(stripped)`；若存在，纠正为规范代号！
     - **Step 3**：当 `gamedata is not None` 时，若原 `token`、去前缀后均未命中 `gamedata`（且不构成已知格式），**禁止写入返回值**（彻底杜绝不存在的 `"N1-3"` 进入 `header_codes`）。
2. **双因子关卡中文名校验（`_inspect_stage_detail_from_items`）**：
   - 新增可选参数 `marks: Sequence[Any] | None = None`（由 `_inspect_stage_detail_from_obs` 直接透传 `obs.marks`）与 `scene: str = ""`。
   - `has_start` 判定升级为：`OCR 文本含"开始行动"/"开始作战"` **OR** `obs.marks` 中检出 `cls in {"btn_start_action", "btn_start_mission_red"}`。
   - `is_squad_screen` 判定升级为：优先以 `scene == "SQUAD_PREP"` 或检出 `btn_quick_squad` / `btn_start_mission_red` 为准，再辅以 `"快捷编队"/"助战"/"清空编队"` 文本。
   - 若 `has_start` 且 `not is_squad_screen`（确认为关卡详情抽屉），当 `header_codes` 为空或未匹配时，读取 `expected_row = gamedata.lookup_stage(expected_stage)` 中的中文关卡名（`stage_name = str(expected_row.get("name") or "").strip()`，要求 `len(stage_name) >= 2`，如 `"狂奔"`）；若 `stage_name` 出现在 `ocr_lines` 中，直接判定 `drawer_stage = expected_stage`、`matches_expected = True`！
   - 若 `header_codes` 命中了**另一个真实存在于 `gamedata` 的不同关卡**（如打开了 `"1-2"`，目标 `"1-3"`），依然保持 `mismatch = True` 严格拦截错打。

### 2.3 边界与验证用例
- `["OPERATION", "N1-3", "狂奔", "开始行动"]`（`expected="1-3"`）→ `matches_expected=True, mismatch=False, drawer_stage="1-3"`。
- `["开始", "行动", "狂奔"]` + `marks=[btn_start_action]`（`expected="1-3"`）→ `matches_expected=True`。
- `["1-2", "开始行动"]`（`expected="1-3"`）→ `matches_expected=False, mismatch=True, drawer_stage="1-2"`。

---

## 3. A2 详细设计：章节地图找关升级（OpenVINO `stage_node` 锚框 + 局部裁剪 OCR）

### 3.1 问题定位
- 代码位置：[maa_toolkit.py](../ak_v3/engines/maa_toolkit.py#L1187-L1217)（`_scan_stage_xy_on_frame`）与 `#L1470-L1509`（`_find_and_tap_stage_on_map`）。
- 实机故障（20:00:50、20:01:33）：`_find_and_tap_stage_on_map` 在全图 OCR 漏读斜体关卡号时（例如只读到了 `"1-1"`、`"1-2"` 没读到 `"1-3"`），盲目左滑右滑消耗 29s 后报错找不到节点。

### 3.2 代码级改造方案
1. **复用 A1 提前放行**：`_find_and_tap_stage_on_map` 第 0 帧即检查 `_inspect_stage_detail_from_obs`，若已在目标 `STAGE_DETAIL`，`0.2s` 直接返回 `opened_stage_detail`。
2. **两级节点定位（升级 `_scan_stage_xy_on_frame`）**：
   - **Level 1（零额外推理）**：直接遍历 `obs.marks`（含全图 OCR 与已语义融合的 OpenVINO `stage_node` / `stage_node_selected`）匹配 `_stage_token_matches(mark.text, stage_code)`，排除右上详情抽屉头部区（`cx >= 720 and cy <= 260`）。
   - **Level 2（`stage_node` 局部增强裁剪 OCR 补盲）**：若 Level 1 未命中，从 `obs.marks` 筛出所有 `ui_class in {"stage_node", "stage_node_selected"}` 且不在抽屉头部区的边框：
     1. 将 `[x1, y1, x2, y2]` 四个方向外扩 `6px`（夹紧在 `1280x720` 内）裁剪出单节点小图；
     2. 做 `1.5x` 线性放大提升小号斜体数字清晰度，调用 `self._ocr.detect_and_recognize(crop)`（单框平均 `<5ms`）；
     3. 用 A1 修复后的 `_extract_stage_codes` 提取代号，命中 `stage_code` 立刻返回节点中心 `(cx, cy)`。
3. **滑屏循环内复用两级定位**：`_find_and_tap_stage_on_map` 每次滑屏（`不滑 → 左滑×2 → 右滑×2`）均允许进入 `_scan_stage_xy_on_frame` 的 Level 1 + Level 2，避免只有 `idx == 0` 用 OpenVINO 而滑动帧回退纯全图 OCR 的断档。

---

## 4. A3 详细设计：`SQUAD_PREP` 自动单步回退，根除 `SubTaskError(first=BattleStartPre)`

### 4.1 问题定位
- 实机故障（20:01:57）：上一步已进入 `SQUAD_PREP` 编队页，调用 `maa_copilot(formation=true)` 时 MAA 只在 `STAGE_DETAIL` 寻找蓝色「开始行动」，直接抛出 `SubTaskError(first=BattleStartPre)`。

### 4.2 代码级改造方案
1. **新增内部原子方法 `_ensure_not_on_squad_prep_locked(self, frame, stage_code) -> np.ndarray | None`**：
   - 调用位置：
     - `maa_copilot` 内部 `_op()`（[maa_toolkit.py](../ak_v3/engines/maa_toolkit.py#L2063)）预检查最前端（**仅当 `formation is True` 时触发**；若 `formation is False` 说明玩家已手动布好队且希望直接点红色开战，保留原地行为）；
     - `maa_run_plan` 内部（[maa_toolkit.py](../ak_v3/engines/maa_toolkit.py#L3042)）进入自动导航前（仅当 `resolved_formation is True`）。
   - 判定条件（满足任一即视作处于 `SQUAD_PREP`）：
     - `obs.scene == "SQUAD_PREP"` 且 `obs.scene_confidence >= 0.75`；
     - **OR** `obs.marks` 中存在 `ui_class in {"btn_quick_squad", "btn_start_mission_red"}`；
     - **OR** `_inspect_stage_detail_from_obs(obs, frame, stage_code)["is_squad_screen"]` 为真。
   - 执行步骤：
     1. 定位返回键：优先取 `obs.marks` 中 `ui_class == "btn_back"` 最高置信度边框中心，其次 OCR 文本 `"返回"`，兜底固定坐标 `(82, 37)`；
     2. 使用 `self._watcher_tap(*back_xy)`（安全释放/恢复 `external_maa_busy`）轻点 1 次并等待 `0.85s`；
     3. 重采新帧并返回给后续逻辑——若回退后恰好落在目标 `STAGE_DETAIL`（最常见路径），直接通过 A1 检查并秒进 `MaaCore` 抄作业；若退到了 `STAGE_MAP` 且 `use_auto_nav=True`，自动衔接 A2 进关；
     4. 若仍在 `SQUAD_PREP`，最多再补退 1 次（上限 2 次），防死循环。

---

## 5. A5-1 详细设计：战内 `deploy_operator` 悬置残留态自动复位

### 5.1 问题定位
- 代码位置：[gestures.py](../ak_v3/device/gestures.py#L322-L423)（`deploy_operator`）。
- 实机故障（19:10:53）：`battle_deploy` 拖拽超时或被系统手势吞掉后，画面卡在「压暗背景 + 选中框 + 左上角“点击取消”」的待定子弹时间，但 `deploy_operator` 直接返回 `VERIFICATION_FAILED`，导致后续任何操作都被 `BattleHUDParser` 判定 `MODAL_OBSTRUCTED`。

### 5.2 代码级改造方案
1. 在 `deploy_operator` 计算出 `verified == False` 后，执行**低成本悬置检测**（`<5ms`，仅纯像素统计）：
   - `after_gray_mean = float(cv2.cvtColor(after[:, :, :3], cv2.COLOR_BGR2GRAY).mean())`；
   - `before_gray_mean = float(cv2.cvtColor(before[:, :, :3], cv2.COLOR_BGR2GRAY).mean())`；
   - 当 `(after_gray_mean < before_gray_mean - 8.0) or (g_delta >= 5.0 and not dp_dropped)` 时，高度疑似处于拖拽悬置态（压暗或 `view1` 视角偏航未归位）。
2. 自动安全复位动作：
   - 点击左上安全取消区 `(260, 48)`（避开 `(82, 54)` 战斗设置齿轮与 `(420, 4)` 敌方计数栏，落在明日方舟「点击取消」与非交互顶栏安全区）；
   - `sleep_fn(0.28)` 后重新采集 `clean_after = ctrl.screencap_bgr(max_age=0.0, allow_stale=False)`；
   - 若成功采回 `clean_after`，返回 `(GestureVerification(verified=False, ..., reason="deploy_not_confirmed_cancelled_hover"), clean_after)`，保证调用方拿到的永远是解除悬置后的干净画面。

---

## 6. A5-2 详细设计：本地 0 Token 快捷编队技能 `fast_squad_fill`

### 6.1 问题定位
- 实机故障（19:59:59）：大肥鱼点击编队页空位进入“单格替换选人”模式，在同一张单人选择面板连点 4 个干员，由于单格模式每次点击都会覆盖选中或直接跳出详情，导致连续空转无效。

### 6.2 模块划分与工具签名
- 新建独立服务模块 `ak_v3/engines/fast_skills.py`，定义 `FastOperatorSkills(ctrl, perception, ocr, gamedata, guard, memory, device_lock, maa_toolkit=None, dataset_recorder=None)`。
- 在 [tools.py](../ak_v3/brain/tools.py) 与 `_MUTATING_TOOLS` 中注册 `fast_squad_fill`：
  - `operator_names: list[str]`（必填，1~12 名规范干员名，提前通过 `gamedata.lookup_operator` 校验）
  - `clear_first: bool = False`（是否先清空当前编队）

### 6.3 确定性 OpenVINO 状态机流程
1. **前置核验（持 `DeviceLock`）**：
   - 采帧跑 OpenVINO `fast` 感知，确认当前处于 `SQUAD_PREP`（或已检出 `btn_quick_squad`）；若不在编队页，立即返回 `ErrorCode.MODAL_OBSTRUCTED / BAD_ARGS` 提示先导航至编队页，不越权乱退关。
2. **强制切换为「快捷编队」多选模式**：
   - 定位并点击 OpenVINO `btn_quick_squad`（右上 `[863, 13, 1171, 63]` 附近）；
   - 等待 `0.5s` 并检测特征变化（例如 `btn_confirm` 出现、`operator_card` 网格展开或 OCR 出现 `"已选择"` / `"清空"`）。
3. **可选清空旧编队**：若 `clear_first=True`，定位右下/顶部 `"清空"` 按钮点击一次并确认选人计数归零。
4. **卡片裁剪 OCR + 已选去重（防误取消选中！）**：
   - 至多横向右滑翻页 `5` 次（`swipe(980, 400, 320, 400)`，同时记录上一页名字集合，连续 2 页完全相同即判断触底停止）：
   - 对每张 OpenVINO 检出的 `operator_card`（`[x1, y1, x2, y2]`）：
     - **裁剪底部 26% 名字带** `[y2 - max(22, int(0.26 * h)) : y2, x1:x2]`，做快速局部 OCR 读出干员名；与 `operator_names` 做精确及 1 字容错匹配（先经过 `gamedata.lookup_operator` 核验或最长公共子串匹配，兼容 `"阿娅"` → `"阿米娅"` 这类 OCR 漏字）；
     - **检查选中角标（关键防呆）**：检测卡片右上角小块 ROI `[x2 - int(0.28*w) : x2, y1 : y1 + int(0.22*h)]` 是否存在**高饱和亮青/亮白数字序号块**（或顶部已选条状态），**已在队中的目标不重复点击**，避免把本来选好的核心干员反手点掉；
     - 未选中则点击卡片中心，等待 `0.18s`，标记已选。
   - 目标全部勾选完成立即提前终止翻页。
5. **确认保存**：定位并点击 `btn_confirm`（或 OCR `"确认"`）返回 `SQUAD_PREP`，校验场景回到 `SQUAD_PREP` 后返回结构化结果：
   - `{"ok": true, "selected": [...], "already_in_squad": [...], "missing": [...], "pages_scanned": N}`。

---

## 7. A4 详细设计：本地 0 Token 喂作战记录升级技能 `fast_levelup_operator`

### 7.1 问题定位与安全边界
- MAA 的 `maa_train_operator` 仅支持精英化、技能 1→7 与专精，完全不支持“喂作战记录提升干员等级”。
- 约束：**当前 V2 模型中 `OPERATOR_LEVELUP` 与 `exp_card_slot`、`btn_levelup_confirm` 仍为 0 帧**，因此设计必须包含「**首轮 `dry_run` 采样门控 + 硬性源石拦截**」。

### 7.2 工具签名
在 [tools.py](../ak_v3/brain/tools.py) 注册 `fast_levelup_operator`：
- `operator_name: str`
- `target_level: int`（`2 <= target_level <= 90`）
- `dry_run: bool = False`（为 `True` 时走到 `OPERATOR_LEVELUP` 界面完成截图录制与控件/余额解析后安全返回，不点确认扣资源；用于 V3 样本尚未就绪前的首轮像素校验）

### 7.3 状态机执行流
```mermaid
stateDiagram-v2
    [*] --> NavOperators: "不在 OPERATOR_LIST/DETAIL"
    NavOperators --> FindCard: "maa_navigate('operators')"
    FindCard --> OpDetail: "operator_card 裁剪 OCR 定位点击"
    OpDetail --> DoneAlready: "当前等级 >= target_level"
    OpDetail --> NeedElite: "当前等级 == 当前精英上限(需 maa_train_operator)"
    OpDetail --> OpLevelUp: "点击 btn_levelup_entry + 录制 V3 样本"
    OpLevelUp --> DryRunExit: "dry_run=True"
    OpLevelUp --> FeedLoop: "安全词检查通过"
    FeedLoop --> FeedLoop: "选 exp_card_slot 点按直到 preview_lv>=目标 或 资源不足"
    FeedLoop --> ConfirmLevelUp: "点击 btn_levelup_confirm + System1Reflex 清弹窗"
    ConfirmLevelUp --> [*]: "核验 after_lv > before_lv 并提示刷新 Box"
```

关键细节与护栏：
1. **入场导航与找人**：复用 A5-2 同款 `operator_card` 底部名字带裁剪 OCR + 翻页找人进入 `OPERATOR_DETAIL`（若已在 `OPERATOR_LIST`/`OPERATOR_DETAIL` 则直接复用当前页）。
2. **上限前置判断**：在 `OPERATOR_DETAIL` 读取 `LV <cur> / <cap>`（如 `LV 10 / 45`）：
   - `cur >= target_level` → 直接返回 `ok=True, skipped=True, reason="already_reached_target"`；
   - `cur >= cap` → 返回 `ok=False, reason="elite_cap_reached"`，明确提示大脑改调 `maa_train_operator(operator_name=..., target_elite=...)`。
3. **进入 `OPERATOR_LEVELUP` 顺带喂数据飞轮**：点击 OpenVINO `btn_levelup_entry`（`[872, 87, 1242, 193]` 附近）进入升级页后，第一时间触发 `dataset_recorder.record_observation(frame, source="fast_levelup", scene_hint="OPERATOR_LEVELUP")`，天然填补 V3 最后缺失的场景样本。
4. **安全与资源防溢出加卡循环**（最多 `15` 轮，每轮耗时 ~0.25s）：
   - 每轮先过 `guard.check_screen_safety(ocr_lines)` 与关键词安全门（命中 `"源石"`/`"购买"`/`"充值"` 立即中止）；
   - 解析当前预览等级 `preview_lv`、上限 `cap` 与龙门币状态；
   - 获取经验卡槽位：优先使用 OpenVINO `exp_card_slot`，未检出时扫描右侧标准 4 张作战记录槽位（基础/初级/中级/高级），通过亮暗与下方数量文字过滤数量为 `0` 的空槽；
   - 按 `gap = min(target_level, cap) - preview_lv` 选档：缺口大时用高经验卡，缺口 `< 5` 级切基础/初级卡，减少经验溢出浪费；
   - 达标或经验卡耗尽或龙门币不足时，若已投放了经验卡（`preview_lv > before_lv`），点击 `btn_levelup_confirm`（OpenVINO 框优先，OCR 右下 `"确认"` 兜底）并调用 `System1Reflex` 清掉弹窗，读取 `after_lv` 返回结构化战报 `{ok, operator, before_lv, after_lv, cap, spent_confirm, need_scan_box}`。
   - **安全不变量**：默认禁用任何消费源石补充资源逻辑，不碰任何非确认按钮；`System1Reflex` 仅放行安全升级完成提示。

---

## 8. 测试与验收矩阵

| 子项 | 离线单元测试（100% Mock，不改 `test_layer1_perception.py`） | NAS 实机验收标准 |
| :--- | :--- | :--- |
| **A1** | 测试 `"OPERATION N1-3"` / `"N1-3"` / `"ON1-3"` / 仅中文名 `"狂奔"` 正确匹配 `1-3`；测试 `"1-2"` 打开时仍严格拦截 `mismatch=True` | `1-3` 详情页再调用 `maa_copilot` 零 `"N1-3"` 误报 |
| **A2** | 测试全图 OCR 未读到 `"1-3"`、但 OpenVINO `stage_node` 边框裁剪 OCR 读出 `"1-3"` 时成功返回中心坐标并点击打开抽屉 | `maa_navigate("stage", "1-3")` 稳定打开详情页（`<10s`） |
| **A3** | 测试处于 `SQUAD_PREP` 且 `formation=True` 时自动点 `btn_back` 退回 `STAGE_DETAIL` 并继续起跑；`formation=False` 时不回退 | 实机停在编队页调 `maa_copilot` 不再报 `BattleStartPre` |
| **A5-1** | 测试 `deploy_operator` 失败且画面压暗时自动点击 `(260, 48)` 并返回复位后干净帧；成功时不额外点击 | 战内拖拽偶发失败后不会卡在压暗「点击取消」态 |
| **A5-2** | 测试 `fast_squad_fill` 正确进入 `btn_quick_squad`、裁剪卡片名匹配、跳过已选中干员、点 `btn_confirm` 返回 | 在 `1-3` 编队页 2 秒内完成 4～8 人批量换阵且不误取消已有核心 |
| **A4** | 测试 `fast_levelup_operator`：`cur>=target` 早退、`cur==cap` 提示精英化、`dry_run=True` 只观测不点确认、正常加经验确认链路 | 首轮用 `dry_run=True` 采集 `OPERATOR_LEVELUP` 样本入库后，实测单干员喂书升级 `<4s` 完成 |

# 阶段 C 详细工程设计文档：大肥鱼升格为「战略大脑」与本地任务编排器

> 关联总纲：[V4_FAST_SLOW_ARCHITECTURE_PLAN.md](./V4_FAST_SLOW_ARCHITECTURE_PLAN.md)｜前置依赖：[STAGE_A_DETAILED_DESIGN.md](./STAGE_A_DETAILED_DESIGN.md)（阶段 A）、阶段 B 本地排阵与 MAA 接入。
> 本文档定义「控制权反转」架构、双模式工具面隔离、本地任务编排器、统一失败归因总线及远期轻量模型落地门槛。

---

## 1. 现状诊断与核心目标

对照当前 `dafeiyu-ak-v3` 源码可见，大肥鱼目前“慢且容易陷进底层微操”的根因来自 3 处结构性耦合：

1. **外循环被云端 LLM 绑架**（[runtime.py](../ak_v3/brain/runtime.py#L734-L777)）：`AutonomousRuntime._loop()` 每一轮直接调用 `DafeiyuReActAgent.run_cycle(max_steps=48)`，即使后续动作是高度确定的“领奖 → 升 2 个干员 → 连推 3 关”，也必须每一小步唤醒云端 DeepSeek（5～18s/步）。
2. **跨层工具平铺暴露**（[tools.py](../ak_v3/brain/tools.py#L327-L600)）：`ui_act` / `battle_deploy`（像素手操）、`maa_copilot` / `maa_navigate`（确定性自动化）、`game_lookup` / `prts_search`（只读查询）、`maa_endgame`（宏观长线）全部堆在同一个 24 工具列表中，上层遇到微弱摩擦就会滑落到底层微操。
3. **重上下文开销**：24 个长描述 Schema + 长篇系统提示 + 最多 2 张 Base64 视觉截图，令单纯决定“下一步推 1-4”也要等待 5～18 秒。

**阶段 C 的核心目标**：**控制权反转（Inversion of Control）**——外循环下沉到 NAS 本地 `LocalMissionOrchestrator`（0 Token 执行），大肥鱼退居低频 **L4 战略大脑**（默认纯文本极简输入 1.5～3s 下发任务包；仅遇未知界面或群友视觉提问才按需切入视觉救援）。

```mermaid
flowchart TB
    subgraph L4["L4 大肥鱼（Cloud DeepSeek — 低频战略大脑）"]
        SM["Strategic Mode（默认）<br/>0 截图 · 约 10 宏观工具 · max_steps=6<br/>单次思考 1.5~3s，下发多步骤任务包"]
        RM["Rescue Mode（按需唤醒）<br/>带视觉截图 · 全量工具 · max_steps=12<br/>解决未知界面或强教学遮罩后立刻交还"]
    end

    subgraph L3["L3 LocalMissionOrchestrator（NAS 本地 0 Token 外循环）"]
        MQ["持久化任务队列 RuntimeState.mission_queue"]
        H1["push_stages → 缓存/PRTS低练/阶段B排阵3变体"]
        H2["raise_operators → 阶段A快技能(喂书+精一+扫Box)"]
        H3["daily_routine → maa_daily + System1Reflex"]
    end

    subgraph L1L2["L1+L2 本地快手（OpenVINO V2 + MAA + System1Reflex）"]
        EX["0.05~0.25s/步 · 0 Token 执行与战报采集"]
    end

    SM -- "下发宏观任务包（每 10~30 分钟 1 次）" --> MQ
    MQ --> H1 & H2 & H3 --> EX
    EX -- "正常推进（期间云端调用 = 0）" --> MQ
    EX -- "队列清空 / 归因失败 / 理智耗尽 / 群友抢占" --> SM
    EX -- "unknown_ui_stuck（本地兜底 2 次未脱困）" --> RM
    RM -- "OpenVINO 确认回到 HOME / STAGE_MAP / STAGE_DETAIL" --> MQ
```

---

## 2. 支柱 C1：双模式工具面隔离（`Strategic Mode` vs `Rescue Mode`）

### 2.1 向后兼容的 `ToolRegistry` 改造
在 [tools.py](../ak_v3/brain/tools.py) 升级 `openai_tools` 签名：
- `def openai_tools(self, mode: Literal["strategic", "rescue", "full"] = "full") -> list[dict[str, Any]]:`
- 默认 `"full"` 保留全部已有工具定义，确保所有既有单元测试 100% 兼容不破。

### 2.2 `Strategic Mode`（默认态：纯文本、0 截图、`max_steps=6`）
- **输入裁剪**：构造超紧凑战略上下文（目标 `<800 tokens`，**不附带任何图片**）：
  - `snapshot`（主线进度、博士等级、理智、龙门币、合成玉）；
  - `current_scene`（仅传 OpenVINO 识别出的 1 个场景枚举 + 置信度，如 `"HOME (0.94)"`）；
  - `box_summary`（Top 主力练度与各职业数量摘要）；
  - `last_mission_report`（上一轮本地编排器的结构化 `MissionReport`）；
  - `lessons`（最近 4 条经验）+ `queue_status` + `user_objective`。
- **仅开放 ~12 个高层战略工具**（**物理隐藏 `ui_observe`、`ui_act`、`battle_*` 等全部底层像素接口**）：
  - **任务队列下发（新增）**：
    - `enqueue_push_stages(stages: list[str], stop_on_failure: bool = True, allow_auto_planner: bool = True)`
    - `enqueue_raise_operators(targets: list[dict])`（支持 `target_level` / `target_elite` / `target_skill_level`）
    - `enqueue_daily_routine(modules: list[str], fight_stage: str = "", repeat: int = 1)`
  - **高维直接工具与查询**：
    - `maa_utility`（授权后寻访 / 凭证商店 / 加工站 / 升潜能 / 活动领奖 / 小游戏）
    - `maa_endgame`（肉鸽 / 卫戍协议 / 生息演算）
    - `maa_special_copilot`（悖论模拟 / 保全派驻）
    - `game_lookup`、`maa_activity`、`prts_search`、`load_skill`、`save_lesson`、`update_account_state`、`finish_cycle`
  - **救援切换入口（新增）**：
    - `enter_rescue_mode(reason: str)`：当大肥鱼在战略模式下判定必须亲眼看图才能决策时（如群友让“看看仓库/池子详情”）主动申请切换。

### 2.3 `Rescue Mode`（按需态：带截图、全量工具、`max_steps=12`）
- **严格触发条件（仅满足以下 3 者之一时激活）**：
  1. 本地编排器上报 `failure_category == "unknown_ui_stuck"`（本地 `System1Reflex` + L2.5 兜底连续两次失败）；
  2. 遇到强教学聚光灯关卡等 MAA 无法接管的关卡（需使用 `battle_*` / `ui_act` 混合突破）；
  3. 群友显式指令要求查看屏幕或进行未知自定义交互，或大肥鱼主动调用 `enter_rescue_mode`。
- **自动退出机制**：每次在救援模式下完成工具执行且画面变化后，检测 OpenVINO 当前 `scene`——一旦回到安全标准态（`HOME` / `TERMINAL_MAIN` / `STAGE_MAP` / `STAGE_DETAIL`）且最近报错已解除，自动写入摘要并退出救援模式，把控制权交回 L3 编排器。

---

## 3. 支柱 C2：本地任务编排器（`ak_v3/brain/orchestrator.py`）

新增 `LocalMissionOrchestrator`，作为 `AutonomousRuntime` 与 `DafeiyuReActAgent` 之间的 **本地 0 Token 执行中枢**。

### 3.1 持久化数据结构（扩展 `ak_v3/contracts.py`）
- **`MissionItem`**：
  - `id: str`
  - `kind: Literal["push_stage", "raise_operator", "daily_routine", "farm_stage"]`
  - `params: dict[str, Any]`（例如 `{"stage": "1-4", "allow_auto_planner": True}`）
  - `status: Literal["pending", "running", "completed", "failed", "skipped"]`
  - `attempts: int = 0`
  - `created_at: str`
- **`MissionReport`**：
  - `mission_id: str`、`kind: str`、`target: str`
  - `status: Literal["completed", "failed", "need_rescue", "paused_auth", "paused_guard", "out_of_sanity"]`
  - `failure_category: str`（见第 4 节枚举）
  - `attempts: list[dict[str, Any]]`（每次尝试的来源、结果、击杀比 `kills`、耗时）
  - `box_avg_level: float`、`stage_danger_level: str`、`suggested_next: str`
- 在 `RuntimeState` 中新增 `mission_queue: list[MissionItem]` 与 `last_mission_report: dict[str, Any] | None`，继续使用现有 `CoalaMemory` 的原子落盘（`tempfile + fsync + replace + .bak`），**NAS 意外断电或重启后可从断点队列无缝续跑**。

### 3.2 外循环状态机与 5 类唤醒策略
```python
# Runtime 主循环逻辑示意：
# 1. 若有紧急群友指令 / 阻塞性救援请求 -> 直接进入唤醒态；
# 2. 否则若 mission_queue 非空 -> 由 LocalMissionOrchestrator 本地执行队头 1 项任务（0 LLM Token！）；
#    - 成功且队列仍有后续项 -> 发一条 SSE progress 事件，继续本地跑下一项（不唤醒云端）；
#    - 遇失败且可本地重试（如阶段B 变体切换） -> 本地切换变体执行（最多共 3 次）；
#    - 遇到需决策的终点状态 -> 生成 MissionReport 写入 last_mission_report，唤醒大肥鱼（Strategic 或 Rescue）；
# 3. 若 mission_queue 为空 -> 唤醒大肥鱼 Strategic Mode（纯文本 1.5~3s）规划下一批宏观任务！
```

**精确唤醒大肥鱼的 5 个事件**：
1. 任务队列全部圆满完工（清空队列，汇报战果并请大脑规划下一批）；
2. 子任务确定性失败需要宏观改策（如连败转刷级、经验书与龙门币双空转刷 `LS`/`CE`）；
3. 理智耗尽进入可休息评估（决定是否用即将过期的理智药或设定准确休眠分钟数）；
4. 遇到 `unknown_ui_stuck` 需要切换 `Rescue Mode` 视觉接管；
5. QQ 群友发来新自然语言指令抢占。

---

## 4. 支柱 C3：统一失败归因总线（`FailureCategory`）

所有本地执行器（MAA、OpenVINO-FSM、阶段 B 排阵器）失败时不再只抛一行报错文本，必须归一化为下列标准 `failure_category` 之一：

| `failure_category` | 触发条件示例 | 本地自动补救（L2/L3） | 上报大肥鱼（L4）后的推荐策略 |
| :--- | :--- | :--- | :--- |
| `nav_failed` | 章节未解锁或 A2 找关仍失败 | 先调 A1/A2 本地纠偏与滑屏找关 | 检查主线进度快照是否超前（含必经 `TR-*` 教学关），调用 `update_account_state` 回正 |
| `copilot_missing` | `prts_search` 无低练适配作业 | **自动移交阶段 B 本地排阵器生成剧本** | 仅当排阵也无法启动时才介入 |
| `combat_early_leak` | 击杀比 `< 25%` 失败（开局漏怪） | 自动切阶段 B **变体 B（双低费先锋快攻防漏）** | 若变体 B 仍早期漏怪，提示调整先锋/狙击练度或核查关前编队 |
| `combat_mid_defeat` | 击杀比 `25%~85%` 失败（倒 T/缺伤） | 自动切阶段 B **变体 C（重防双奶保线）** | **停止送理智**，明确建议优先提升指定前排/医疗等级 |
| `combat_late_defeat` | 击杀比 `> 85%` 惜败（尾波高压） | 若有候选变体且剩余次数允许可再试 1 次 | 仅差一点伤害，微调提升核心输出等级 2~3 级即可复打 |
| `elite_cap_reached` | A4 喂书时干员等级已达精英上限 | 直接早退不浪费操作 | 改调 `maa_train_operator(target_elite=1)` 精英化或换练其他干员 |
| `resource_exhausted` | 作战记录或龙门币不足 | 自动切入停手并汇总缺口 | 下发刷对应已解锁 `LS-*`（经验）或 `CE-*`（龙门币）资源关 |
| `unknown_ui_stuck` | `System1Reflex` + 本地策略 2 次未推进 | 自动保存现场截图与最后 10 条 OCR | 触发 L4 **`Rescue Mode`** 视觉接管（若后续接入 L2.5 小副手则先走小副手） |
| `auth_or_guard_halted` | 验证码 / 登录 / 安全红线触发 | **硬停机并立即释放设备锁** | 保持 `PAUSED_LOGIN` / `PAUSED_GUARD`，通知博士人工介入 |

---

## 5. 支柱 C4：AstrBot QQ 群聊与 Web 控制面板 100% 兼容协议

- **10 个 AstrBot HTTP 接口零破坏**：继续保留 `/api/bridge/brief`、`/api/v2/start`、`/api/v2/stop`、`/api/v2/lessons` 等全部契约。
- **可观测性增强**：`LocalMissionOrchestrator` 每推进一个队列任务，自动写入 `RuntimeEvent(kind="phase" / "reflex")` 并实时更新 `RuntimeState.current_job`（例如 `"本地执行：推主线 1-4 [自动排阵变体A] (2/4)"`）与 `last_step`，Web 控制台与群友查询 brief 都能秒级看到精确进度。
- **群友指令智能路由**：
  - 执行型指令（如“刷 5 把 1-7”“收基建做日常”“给阿米娅升到 30 级”）→ 由 `Strategic Mode` 1 次思考（<3s）拆成结构化队列任务下发本地跑完；
  - 问答/视觉评估型指令（如“看看现在卡池有什么值得抽的”“仓库还缺什么材料精一”）→ 自动按需打开 `Rescue Mode` 观图分析后以大肥鱼口吻自然答复。

---

## 6. 支柱 C5：远期「本地小模型」启动门槛与 EQ13 N100 硬件预算

仅当 A+B+C 主架构稳健运行并沉淀出充足高质量线上样本后，才按以下**严格门槛与 EQ13 硬件红线**引入本地机器学习模型：

### 6.1 小模型 ①：`<5ms` 战术胜率打分器（LightGBM / 2 层 MLP）
- **启动门槛**：在 `datasets/combat_outcomes.jsonl` 积累 `>= 150` 局真实作战日志（记录 `stage_features`, `box_stats`, `plan_coverage_features` → `stars_earned` / `kills_ratio`）。
- **收益与资源占用**：内存 `<10 MB`，推理 `<5 ms`，无功耗波动；开打前先对 PRTS 候选与本地排阵 3 变体打通关概率分，预测胜率 `< 40%` 直接劝退跳过不送理智、直转练级。

### 6.2 小模型 ②：L2.5 结构化 UI 兜底副手（`Qwen2.5-0.5B` / `1.5B` INT4，复用 NAS 已有 `ollama`）
- **启动门槛**：`Rescue Mode` 下累计沉淀 `>= 500` 条验证成功的脱困轨迹，且**严格纯文本结构化训练**（输入：`<200 字节` OpenVINO 场景 + 按钮清单 + 目标；输出：单个标准工具动作 JSON；**绝不输入原始图像**）。
- **Beelink EQ13 N100 实测约束**（12W 限功 + 当前可用内存约 `5.0 GiB`）：
  - **严格限线程**：`ollama` 推理强制限制 `num_threads=2`、`keep_alive="5m"`，防止 N100 多核瞬时满载导致整机卡死风险；
  - `Qwen2.5-0.5B (Q4_K_M)`：占内存 **~450 MB**，25 token 动作 JSON 约 **0.8～1.2s**（首选）；
  - `Qwen2.5-1.5B (Q4_K_M)`：占内存 **~1.1 GB**，约 **2.0～3.0s**（备用）。
- **职责边界**：仅插在 `System1Reflex`（硬规则）与 `L4 云端 Rescue Mode` 之间，处理白名单外的新活动通知弹窗，成功则免去云端调用，失败仍安全上交 L4。

---

## 7. 测试与验收矩阵

| 验证项 | 离线单元测试要求（全 Mock，0 修改 `test_layer1_perception.py`） | NAS 实机验收指标 |
| :--- | :--- | :--- |
| **双模式工具隔离** | 验证 `openai_tools("strategic")` 彻底不含 `ui_act` / `battle_*`，`openai_tools("full")` 保留全量工具，且不 attach Base64 图片时 payload 体积极简 | 战略思考单步耗时从 `5~18s` 降至 `1.5~3.5s` |
| **本地队列断点续传** | 模拟 `mission_queue` 执行 2 项后重启 `AutonomousRuntime`，验证第 3 项无缝续跑且 `MissionItem.attempts` 状态不丢失 | NAS 容器重启后队列自动接着推关 |
| **失败归因总线** | 验证 `0/36`（`<25%`）归类 `combat_early_leak` 自动切变体 B、`22/36` 归类 `combat_mid_defeat` 切变体 C 并触发练级建议 | 不死磕必败关，自动生成完整 `MissionReport` |
| **云端调用降频** | 模拟 `[daily_award, raise_op, push 1-3, push 1-4]` 连跑全程，`llm_client.complete` 仅在前置下发与最终总结时被调用 2 次 | 连续多关推进阶段云端 LLM 调用次数下降 **≥75%** |
| **AstrBot 兼容回归** | 全量现有 `test_layer4_web_astrbot_compat.py` 10 个兼容端点测试 100% 绿灯 | QQ 群插件查 brief 与发指令零异常 |

# 大肥鱼 v4「快慢双系统」架构规划与分阶段实施文档（阶段 A / B / C）

> 本文档整理于 2026-11-30，基于 Beelink EQ13 fnOS NAS（N100 限频 2.5 GHz / 12 W、可用内存约 5 GiB、无独立显卡）实机日志与现有 `dafeiyu-ak-v3` 代码底座沉淀而成，作为后续阶段 A / B / C 开发与验收的统一蓝图。

---

## 1. 背景与第一性原理：为什么同类 AI 自动玩手游项目普遍失败？

开源社区中「大模型 / 强化学习自动玩明日方舟或手游」的 Demo 很多，但能 **7×24 小时无人值守推动新号开荒与长期运营** 的极少，核心死因集中在以下 5 个结构性陷阱：

1. **云端大模型逐帧当“操作手”，遭遇复利错误率爆炸**
   - 云端 VLM/LLM（如 `deepseek-v4.1-flash`）每看一帧图决策一步平均耗时 **5～18 秒**。即使单步准确率达 90%，一个 15 步连贯操作（退地图 → 找关 → 进编队 → 选人 → 确认 → 进图 → 放 6 名干员）一次全通概率仅 $0.9^{15} \approx 20.6\%$；一旦中间漏点一次或动画未播完，模型又要花 5～8 步自救，90% 的耗时与 Token 消耗在“进进出出同一页”。
2. **纯像素猜 UI 状态导致系统性幻觉**
   - 手游界面充满 Live2D 动效、流光边框、稀有度色带与半透明遮罩。没有领域视觉底座时，通用 CV 启发式规则极易误触发（例如已抓到的实机 Bug：干员卡底部 3★ 青条 / 5★ 琥珀条曾导致 `has_spotlight` 在 57 帧测试中误报 61.4%，使大脑产生“聚光灯指向阿米娅”的幻觉）。
3. **试图用端到端视觉小模型 / RL 直接“看图打塔防”**
   - 塔防策略空间呈组合爆炸（12 干员 × 数十格位 × 4 朝向 × 实时 DP/技能节奏）。端到端视觉小模型通常只能过训练过的 1～2 张固定图（如 0-1 / 1-7），换一张地图、换一批干员或新机制后几乎 **零泛化**，且在 N100 CPU 上推理 2B~3B VLM 也要 3～8 秒/帧。
4. **缺少跨局「失败归因」与状态区分**
   - 把“导航失败 / 作业缺核或高练 / 真·练度不够 / 战斗中途弹教学遮罩”混为一谈，导致无限重开送理智或反复死磕同一份不适配作业。
5. **与成熟确定性脚本系统割裂、重复造轮子**
   - 纯 AI 派自己从零写基建、公招与战斗下人，稳定性远不如 MAA；纯脚本派则完全无法应对新号养号规划、无作业开荒、突发弹窗与用户自然语言指令。

---

## 2. MAA 底层实现机制与双引擎互补边界

### 2.1 MAA（`MaaCore`）底层如何工作？
MAA 本质上是 **C++ 确定性视觉状态机 + 精密触控执行引擎**（不含宏观 AI 规划）：
- **Pipeline 状态图**：以声明式 JSON 定义页面模板匹配（TemplateMatch）、区域 OCR 与重试跳转，执行极快、零幻觉，但强依赖预先人工标定的界面模板与固定导航入口。
- **Copilot 抄作业引擎（`BattleProcessTask` + `TileCalc2`）**：MAA **自己不会排阵**，它读取一份标准 Copilot JSON（`opers` + `actions`），依赖逆向透视相机公式 `TileCalc2`（支持 `view[0]` 常态与 `view[1]` 拖拽偏航态）按费用/击杀数/干员头像精准拖拽部署，并通过 `SkillDaemon` 自动检测与释放就绪技能。
- **MAA 的三大天花板**：① 不懂宏观策略（不知推哪关、练谁、何时停推图补练度）；② 无法在无现成低练 PRTS 作业或教学遮罩下自编阵型；③ 前置页面只要偏离预置流程（如已在 `SQUAD_PREP` 而非 `STAGE_DETAIL`，或关卡节点刚被前置弹窗挡住），直接报 `SubTaskError` 退出。

### 2.2 V4 四层互补架构与轻量模型定位

结合 Beelink EQ13 的算力边界（N100 12W、可用内存 ~5 GiB、无独显），唯一兼顾高智商、毫秒级响应与 7×24 稳定性的路线是 **四层各司其职的神经符号 + 确定性引擎互补架构**：

| 层级 | 执行主体 | 单步延迟 / 成本 | 核心职责 | 严格边界（不做） |
| :--- | :--- | :--- | :--- | :--- |
| **L4 战略大脑** | 大肥鱼（云端 `deepseek-v4.1-flash`） | 5～15s / 次（低频触发） | 宏观运营（选关/抽卡/优先练度目标）、失败归因拍板、群聊交互、未知长尾页面接管 | 不逐帧手点常规按钮、不逐格手操下干员 |
| **L3 战术规划层** | PRTS 优选器 + **本地 `<50ms` 自动排阵器** | `<50ms` / 0 Token | 优先匹配适配当前 Box 的低练 PRTS 作业；无适配作业时基于 `gamedata` 自动算出排阵并生成标准 MAA Copilot JSON | 不做端到端看图微操 |
| **L2 双引擎快手** | **MAA（主力执行） + OpenVINO-FSM（界面补位）** | 0.05～0.25s / 步，0 Token | MAA 执行日常/基建/公招/扫 Box/精一升技能/Copilot 打关；OpenVINO-FSM + `System1Reflex` 处理剧情跳过、弹窗、喂录像带升级、编队补位、导航兜底 | 不越权决定账号长线策略 |
| **L1 领域视觉底座** | **OpenVINO `ak_ui_v2` INT8 + 轻量 OCR** | ~185ms / 帧，0 Token | 18 类场景毫秒级秒判（`14ms`）+ 50 类纯按钮控件精确框选（`171ms`，`mAP50=84.0%`、`mAP50-95=69.6%`）+ 场景门控聚光灯 | 不放过稀有度流光假警报误导上游 |

**小模型使用铁律**：
1. 视觉模型先做强（`ak_ui_v2` 已实机验证有效，后续随飞轮迭代至 V3 补齐 24 场景）；
2. 确定性操作与自动排阵优先使用 **OpenVINO 状态机 + 图论/约束算法**，稳定透明可控；
3. 积累数百～上千条真实轨迹后，再视收益训练两类超轻量辅助模型：① `<5ms` **排阵变体胜率打分器**（LightGBM / 小型 MLP）；② **只吃 200 字节结构化 JSON、不看原图** 的 `Qwen2.5-0.5B/1.5B (INT4)` 文本副手（~1 GB RAM，N100 `<1s`/步）用于长尾未知界面兜底。

---

## 3. 阶段 A 深度设计：止血当前阻塞与补齐本地确定性快手

> 代码级详细设计与交付拆解见：[STAGE_A_DETAILED_DESIGN.md](./STAGE_A_DETAILED_DESIGN.md)。

根据 `19:10`–`20:03` NAS 实机事件流与代码审计，当前拖慢大肥鱼与阻碍 MAA 接管的直接根因有 **5 个**，均应在阶段 A 一次性彻底根除：

### A1. 关卡详情页 OCR 串字污染（导致 `VERIFICATION_FAILED: 当前为「N1-3」与目标「1-3」不符`）
- **实机现象**：`20:02:21` 大肥鱼已正确打开 `1-3「狂奔」` 详情页准备执行 MAA Copilot，却被 `maa_toolkit` 拦下报错“当前打开的关卡详情页是「N1-3」”。
- **代码根因**（[maa_toolkit.py](../ak_v3/engines/maa_toolkit.py#L174-L215) `_extract_stage_codes` 与 `#L1219-L1299` `_inspect_stage_detail_from_items`）：
  1. 游戏详情页右上角展示 `"OPERATION 1-3"`，PPOCR 偶发把结尾字母 `"N"` 与 `"1-3"` 粘连识别成 `"N1-3"`；
  2. `_extract_stage_codes` 正则 `[A-Z]{1,4}\d?-\d{1,2}` 命中 `"N1-3"`，查询 `gamedata.lookup_stage("N1-3")` 返回 `None` 后，代码只拦截 `head.isdigit() and int(head) > 17`，**依然把根本不存在的 `"N1-3"` 作为有效 `drawer_stage` 放进 `header_codes`**，触发 `mismatch=True` 误拦截！
- **修复方案**：
  1. OCR 归一化时先清除 `OPERATION` / `OP` 与关卡号之间的粘连（如匹配 `OPERATION\s*` 后截取，或当整 token 在 `gamedata` 中查无此关且剥离前 1~2 位干扰字母后能命中合法主线/活动关如 `1-3` 时，自动纠正为 `1-3`）；
  2. 未知伪代号（`gamedata.lookup_stage` 与 `_get_event_stage_tasks` 均未命中）禁止单独触发 `mismatch` 阻断；
  3. 增加 **关卡中文名辅助校验**（`STAGE_DETAIL` 抽屉同时展示 `"狂奔"` / `"TR-7"` 等可读名称），命中 `"开始行动"` + 关卡中文名时直接判定匹配放行。

### A2. 章节地图找关升级为「OpenVINO `stage_node` 锚框 + 局部裁剪 OCR」
- **实机现象**：`20:00:50` 与 `20:01:33` 连续出现 `maa_navigate("stage", "1-3")` 耗时 ~29s 仍报错 `已在第 1 章地图搜寻关卡 1-3 但未找到节点`，即使该节点就在屏幕上或详情页抽屉已微展开。
- **代码根因**：`_scan_stage_xy_on_frame` / `_find_and_tap_stage_on_map`（[maa_toolkit.py](../ak_v3/engines/maa_toolkit.py#L1187-L1509)）仅按 `mark.text` 文本匹配（全图 PPOCR 容易漏掉小字或受背景斜体字体影响），没有利用 OpenVINO V2 检测到的 `stage_node` / `stage_node_selected` 物理锚框。
- **修复方案**：
  1. 若全图 OCR 未直接命中目标代号，自动遍历 OpenVINO 检出的所有 `stage_node` / `stage_node_selected` 边框，略外扩后做 `<5ms` 局部灰度增强/放大 OCR，精准定位关卡节点坐标；
  2. 合并 A1 修正后的 `STAGE_DETAIL` 快速放行，避免明明已在目标详情页却重跑一轮耗时 20~30s 的 `GoTerminal -> Episode`。

### A3. `SQUAD_PREP` 自动回退 1 步，根除 `SubTaskError(first=BattleStartPre)`
- **实机现象**：`20:01:57` 大肥鱼已在编队页（`SQUAD_PREP`），调用 `maa_copilot(formation=true)`，MAA 因找不到详情页蓝色「开始行动」而直接抛出 `BattleStartPre` 失败；随后大肥鱼反复自己退出、观察、再重入。
- **代码根因**：MAA `Copilot` 在 `formation=true` 时预设起点必须是 `STAGE_DETAIL`（关卡详情页），不能从 `SQUAD_PREP` 起跑。
- **修复方案**：在 `maa_copilot` / `maa_run_plan` 执行 `_ensure_ready_for_copilot_locked` 时，用 OpenVINO 快速判定当前场景若为 `SQUAD_PREP`（置信度 `>= 0.75`），**本地直接点击一次 `btn_back`（~0.6s，0 Token）退回上一级 `STAGE_DETAIL`** 并复核预期关卡名，然后无缝起跑 MAA。

### A4. 补齐 MAA 空白区：本地零 Token「喂作战记录升级干员」快技能 `fast_levelup_operator`
- **实机痛点**：`maa_train_operator` 底层调用 MAA `OperProgress`（[maa_toolkit.py](../ak_v3/engines/maa_toolkit.py#L1772-L1858)），**仅支持精英化、技能 1→7 与专精，不支持普通喂经验书升级**！目前大肥鱼遇到「练度不足熔断」去升级干员时，必须靠云端 VLM 手动翻找干员列表、进详情、点培养、反复点作战记录与确认，一次耗时 1～3 分钟且极易误操作。
- **OpenVINO 18 场景驱动闭环设计**（`<0.3s`/步，0 Token）：
  1. `maa_navigate(target="operators")` 直达 `OPERATOR_LIST`；
  2. 通过 OpenVINO 识别 `operator_card` 网格 + 卡片底部名字 ROI 裁剪 OCR 找人（找不到则横向翻页扫描），点击进入 `OPERATOR_DETAIL`（V2 新增已覆盖该场景）；
  3. 识别左上当前等级与 `btn_levelup_entry`（“干员培养/升级”），点击进入 `OPERATOR_LEVELUP`；
  4. **首轮安全上线说明**：目前样本库中 `OPERATOR_LEVELUP` 仍为 0 帧，需先在首次进入 `OPERATOR_LEVELUP` 时让记录器采集 3~5 帧真实界面（含 `exp_card_slot` 与 `btn_levelup_confirm`）并入库 V3 权重，确保 `exp_card_slot` 坐标/龙门币不足判定 100% 稳定；
  5. 循环勾选/长按合适档位 `exp_card_slot`，OCR 实时读取目标预览等级与龙门币余额（安全红线：绝不消耗源石），达到目标等级或经验/龙门币上限后点击 `btn_levelup_confirm`，弹窗由 `System1Reflex` 自动确认，返回结构化结果 `{operator, before_level, after_level, reason}`；
  6. 大肥鱼只需发一条调用（如 `fast_levelup_operator(name="阿米娅", target_level=30)`），无需逐帧参与。

### A5. 快捷编队本地闭环 `fast_squad_fill` 与战内悬置态自动复位
- **问题 1（19:59:59 实机）**：大肥鱼进入 `SQUAD_PREP` 后试图在“单格选人”界面连点 4 个干员，因为该界面同一时刻只能选 1 人而连续无效空转。
  - **方案**：新增或内置本地快操作 `fast_squad_fill(names=[...])`，在 `SQUAD_PREP` 识别并点击 `btn_quick_squad`（快捷编队批量多选模式），逐一选中最多 12 名目标干员（自动翻页扫描）后点击 `btn_confirm`，1~2 秒完成整队切换。
- **问题 2（19:10:53 实机）**：`deploy_operator`（[gestures.py](../ak_v3/device/gestures.py#L322-L423)）两段拖拽失败后，游戏会残留“拖拽中+左上角点击取消”的半透明压暗子弹时间，导致后续工具全部报错 `MODAL_OBSTRUCTED`。
  - **方案**：`deploy_operator` 返回 `verified=False` 时，若检测到仍处于压暗悬置态，立即安全点击左上「取消」区域/空位复位，不把脏界面留给下一轮。

---

## 4. 阶段 B 深度设计：对局内放干员方案与 `<50ms` 本地战术自动排阵器

### 4.1 进入对局内如何稳定放干员？
对局内手操存在 4 个物理壁垒：① `view[0]` 与 `view[1]` 拖拽偏航透视差（40～110px）；② 两段拖拽+朝向（且不能落入 110px 取消死区）；③ 部署后底部手牌动态左移重排；④ 云端思考延迟被迫反复暂停。因此必须采用 **95% + 5% 双轨制**：
- **95% 主力走 MAA（[maa_run_plan](../ak_v3/engines/maa_toolkit.py#L2886-L3069)）**：上层只生成包含 `opers` 与 `actions`（`Deploy` + `SkillDaemon`）的标准 Copilot JSON，交给 `MaaCore` 自动编队、按干员头像锁定手牌、以 `TileCalc2` 双视角毫秒级拖拽与自动开技能；3★ 通关后自动保存至本地作业库永久复用。
- **5% 兜底走加固后的 `battle_*`**：仅用于 MAA 无法接管的强教学聚光灯关卡。

### 4.2 补齐 2 份轻量离线静态数据（总计约 2 MB）
目前本地 [data/](../data) 已有 438 名干员（含 `range_ids`）与关卡元信息，NAS 已有 `Arknights-Tile-Pos` 全关卡格位矩阵（`width`、`height`、`tiles` 的地面/高台/红门/蓝门/`tileKey` 与 `view`）。阶段 B 需一次性从开源 `ArknightsGameData` 抽取并精简补充：
1. **`data/range_table_compact.json`（~20 KB）**：将 `range_ids`（如 `"3-1"`）映射为基准朝右时的 `(dx, dy)` 相对偏移列表，并在代码中支持 `up / down / left / right` 旋转，精准计算任意干员站在任意 `[col, row]` 面向任意方向时覆盖的所有格位（攻击与治疗通用）。
2. **`data/stage_routes_compact.json`（~2 MB）**：抽取各关真实出怪路线 `routes`（途经格位序列、是否 `FLY` 飞行无人机路线、是否含可进攻我方单位）以及关卡初始 DP、敌怪特性摘要（是否有空中单位、高防/高法伤/隐匿标签）。
   - **兜底机制**：对未收录的新活动图，直接基于 `Arknights-Tile-Pos` 以 `isStart -> isEnd` 在可通行地面格执行 BFS 最短路径，保证永不报错。

### 4.3 `<50ms` 四步自动排阵核心算法
1. **路网热力图与口袋阵防线**：计算每个可部署地面格的 `flow(tile)`（经过路线条数，优先选双路汇合点且避开孤立红门口，偏向距蓝门 1～3 格）与 `ranged_support(tile)`（周围高台可覆盖它的最大火力格数）；若有 `FLY` 航线，单独叠加防空热点权重。
2. **基于真实 Box 的开荒自动选队**：从 `memory.get_box()` 按真实练度与核心定位选出 8～12 人（先锋 1~2、速狙 1~2、医疗 1~2、术师 1~2、近卫/重装 2~4），按敌情动态调高对空狙或法伤术师权重。
3. **基于 `range_table` 逐位枚举最优 `(格位, 朝向)`**：依次确定①低费回费先锋（主交汇地面格）→ ②速狙（高台格×4 朝向覆盖主卡点+下游及防空航线）→ ③副阻挡（未覆盖分路或主点前后协同）→ ④核心医疗（单次覆盖最多已选前排与输出位）→ ⑤术师/主重装/副奶/补位输出。
4. **编译为费用稳健的 MAA Copilot JSON**：严格按低费先下、输出紧随抗伤的顺序产出 `Deploy` 列表，**不依赖易错位的 `kills` 时间轴**，末尾追加 `SkillDaemon` 自动开技能。

### 4.4 强制「原型先行、人工审阵后再实机」验收流程
为避免排阵逻辑不合理导致盲目进图浪费理智，阶段 B **严格按两步推进**：
1. **第一步（纯本地离线原型）**：补齐 `range_table_compact.json` 与 `stage_routes_compact.json` → 编写纯本地排阵原型脚本 → 使用大肥鱼当前账号真实 Box，针对 **`1-3`、`1-4`、`1-5`、`TR-7`** 四张代表性关卡生成 **带符号图例的可读 ASCII 地形/路径图 + 完整部署列表（序号、干员、费用、坐标 `[col, row]`、朝向、覆盖格）**。
2. **第二步（审阅后接 MAA 实机闭环）**：经用户审阅确认阵型合情合理后，接入 `maa_run_plan` 实机验证，并启用 **3 变体候选 + `kills/total` 失败归因**（`<25%` 漏怪切双路快攻变体 B；`25%~85%` 倒 T 切重防双奶变体 C；2 次仍败立即止损上报 L4 大肥鱼去升练度，不死磕）。

---

## 5. 阶段 C 规划：大肥鱼升格为纯战略大脑 & 远期轻量副手

> 代码级详细设计见：[STAGE_C_DETAILED_DESIGN.md](./STAGE_C_DETAILED_DESIGN.md)。

当阶段 A（稳定进入与快操）与阶段 B（自动排阵与抄作业闭环）全部跑通后：
- **L4 大肥鱼**：系统 Prompt 与工具列表收敛为宏观运营接口（推哪关、调哪套方案、是否抽卡、练谁到几级、异常复盘汇报），单轮步数从 48 步大幅收敛，云端调用间隔从“每几秒 1 次”降到“阶段切换/异常复盘时 1 次”。
- **数据飞轮 V3 同步收益**：阶段 A 打开 `OPERATOR_LEVELUP` / 商店 / 基建 / 结算界面后，被动录制器自然补齐当前缺失的最后 5 个场景（`VICTORY_3STAR`、`VICTORY_SUB3`、`OPERATOR_LEVELUP`、`RECRUIT`、`BASE_OVERVIEW`），推向 24/24 全场景识别与 `System1Reflex` 全自动清场。
- **远期可选小模型**：基于积累的实战轨迹，再训练 `<5ms` 排阵胜率打分器或 `Qwen2.5-0.5B/1.5B (INT4)` 结构化 JSON 兜底小副手。

---

## 6. 建议实施顺序与里程碑验收标准

1. **里程碑 M3-A（阶段 A 止血与快手）**：
   - 交付：A1 OCR 串字防误判 + A2 OpenVINO `stage_node` 找关 + A3 `SQUAD_PREP` 自动回退 + A5 悬置态自动取消 + 快捷编队 `fast_squad_fill`；随后在采集 `OPERATOR_LEVELUP` 样本后落地 A4 `fast_levelup_operator`。
   - 验收：`maa_navigate("stage", "1-3")` 与 `maa_copilot` 不再出现 `"N1-3"` / `BattleStartPre` / 手动编队空转。
2. **里程碑 M3-B1（阶段 B 离线原型审阅）**：
   - 交付：离线 `range_table_compact.json` + `stage_routes_compact.json` + 纯本地排阵原型（暂不接实机）。
   - 验收：输出 **`1-3`、`1-4`、`1-5`、`TR-7`** 的 ASCII 地图与部署方案供博士审阅通过。
3. **里程碑 M3-B2（阶段 B MAA 实机闭环）**：
   - 交付：接入 `maa_run_plan` + 3 变体失败归因与自动切换 + 成功作业固化入库。
   - 验收：无 PRTS 低练作业的主线/教学关实现本地 0 Token 自动排阵与 3★ 通关。
4. **里程碑 M3-C（阶段 C 控制权反转与战略大脑）**：
   - 交付：`ToolRegistry` 双模式工具面隔离 + `LocalMissionOrchestrator` 断点任务队列 + 统一失败归因总线 + 远期轻量模型准入门槛。
   - 验收：连续推多关期间云端 LLM 调用次数大幅降低（≥75%），10 个 AstrBot 接口零破坏。

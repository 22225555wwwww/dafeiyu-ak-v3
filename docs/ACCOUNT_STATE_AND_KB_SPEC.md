# 账号运营状态与活知识库高精度规范（v3）

> 版本：`v3.0`（2026-12-02，结合线上 M4 实测故障复盘与第三方架构红队审稿定稿）  
> 适用范围：`dafeiyu-ak-v3` 账号运营事实存储、状态采集/校验管线、0-Token 军师、ReAct 大脑、执行编排器与开源知识库同步机制。

---

## 0. 背景与痛点（为什么必须立这套规范）

线上实测已出现以下系统性账本失真问题：
1. **核心资源无自动校准且产生脏数冲突**：`account_state.json` 未接入 HOME/Depot 确定性双帧 ROI 校准，且 `depot_inventory.json` 中的 `4001/4002/4003` 与 `account_state.json` 货币数值双轨冲突（源石 `9` vs `21`），缺乏基于官方规则的异常读数隔离与纠错门禁。
2. **LLM 拥有危险的直接写账与删史权限**：`update_account_state` / `update_goals` 允许模型手填六项数值、默认记 3★，甚至通过传入较小的 `current_main_stage` 批量删除后续已实测通关记录。
3. **缺证据默认 3★ 焊死假战绩**：战斗引擎、救援收尾、MAA Copilot 结算在缺星数/HP 证据时默认写入 `stars=3`，且不区分助战 3★ 与代理指挥解锁（`auto_deploy_unlocked`）。
4. **MAA 回调与仓库数据缺陷**：`DepotInfo` 未校验 `done=true`、缺 `count` 行变 `0`、写盘失败被吞并返回 `ok=True`；`depot_inventory.json` 全是数字 ID 导致自选券/经验书识别失准；`_SELECTOR_TICKET_RE` 还会把精二特训券误判为干员自选券。
5. **刷本执行与活动解析缺陷**：`repeat=1` 刷本未包含 `fight` 导致空跳过，`repeat>1` 未显式限次 `times` 导致 MAA 默认 `2147483647` 烧干理智；`StageActivityV2.json` 单层 `resourceCollection` 解析错误导致活动期资源全开被忽略。
6. **开源知识库与 AGPL 合规风险**：运行期若直接改写仓库 `data/` 会污染 `git pull`；`MaaResource` 为 AGPL-3.0 协议，MIT 主仓库不得云端打包再分发 `MaaResource` 内容。

---

## 1. 六大精度与防崩塌铁律

### 1.1 写入权限隔离（禁止 LLM 直接写核心事实）
- 在 **Tool Dispatch 层（`ToolRegistry.dispatch`）硬拦截**任何来自大模型的数值/战绩改写请求：
  - `doctor_level`、`sanity_cur`、`sanity_max`、`lmd`、`orundum`、`originite`、`cleared_stage`、`stars` 一律禁止 LLM 写入；
  - 禁止通过设置 `current_main_stage` 删除或回退任何已通关记录；
  - 仅保留目标备注写入（如 `update_goals({"text": ...})` 写入 `goal_note`）；
  - LLM 发现画面与快照不一致时，只能发起重扫/校准请求，由**确定性程序**（MAA 结构化回调、像素结算检测、严格 ROI 视觉采集器）写入事实库。

### 1.2 证据与结算解耦（严禁缺证据默认 3★）
每一条关卡事实必须严格区分四个独立事实：
1. `victory`：是否确认胜利结算；
2. `normal_stars`：`1 / 2 / 3 / None (unknown)`——**缺乏实测证据时必须记为 `None (unknown)`，严禁默认写 `3`**；
   - 仅在明确 `VICTORY_3STAR`、像素三颗亮星全部确认、全程无漏怪（`min_hp == initial_hp`）或 `(max_life == 1 and not used_support)` 时才可记 `3★`；
3. `used_support`：是否使用了好友助战；
4. `auto_deploy_unlocked`：代理指挥资格——**仅当 `victory == True and normal_stars == 3 and not used_support and mode == "normal"` 时才为 `True`**；演习（`is_drill=True`）绝不记录任何通关与星数。

事实键固定为 `(server, stage_id, mode)`（`mode ∈ {"normal", "challenge", "annihilation", "event"}`），展示代号 `stage_code` 作为索引字段。

### 1.3 来源分级与变更即失效（Provenance & Mutation Invalidation）
所有状态字段显式携带元数据：
- `status`：`verified`（实测可信） / `estimated`（确定性推算） / `stale`（已发生消耗/变化，待复测） / `quarantined`（违反官方规则，隔离禁用） / `unknown`（未采集）
- `source`、`confidence`、`verified_at`、`account_epoch`、`device_op_seq`、`evidence_seq`、`updated_revision`
- 优先级别：`L1 权威实测` > `L2 确定性增量` > `L3 逻辑推断`。低级别来源禁止覆盖尚未过期的 `L1` 数据。
- **事件失效铁律**：只要发生战斗结束、升级/精英化、抽卡、理智药使用、或手动视觉接管（Rescue），**立即将相关关联字段（如 `sanity_cur`、`lmd`、经验卡）标记为 `stale`**，不依赖固定 TTL 假装仍准。

### 1.4 写盘前硬不变量校验门禁（Invariant Gate）
所有写盘前必须经过统一硬门禁校验，不合法**直接拒写**并记录 `state_audit`：
1. **博士等级与理智上限联合约束（支持向下纠错）**：
   - 官方 `gamedata_const.json` 的 `playerApMap` 基础表（`Lv.1=82, Lv.3=86, ..., max=135`）在现网会叠加全局理智上限补丁偏移（`offset ∈ {0, 45, 75}`；国服现网 `+75` 后 `Lv.1=157, Lv.3=161, Lv.120=210`）。合法 `sanity_max` 必须落在 `playerApMap[lv - 1] + offset` 集合内；像 `999`、`50`、`245161` 或 `Lv.3 → 190` 之类非法数值在迁移或读取时**按字段隔离为 `quarantined`**，决不阻断合法较低真值（如 `86` / `161`）的向下纠错；
   - 同帧同时读到 `doctor_level` 与 `sanity_max` 时，必须满足 `(sanity_max - base_ap_max(doctor_level)) ∈ {0, 45, 75}`；
   - 若仅在终端页读到合法且与当前 `doctor_level` 不匹配的 `sanity_max`，允许更新 `sanity_max` 并将 `doctor_level` 标为 `stale`。
2. **理智自然恢复推算规则**：
   - 仅当 `0 <= sanity_cur < sanity_max` 时按 `360 秒 = +1` 自然恢复推算，并**严格封顶至 `sanity_max`**；
   - 当 `sanity_cur >= sanity_max`（溢出态）时，**绝不截断至 `sanity_max`，也绝不继续自增**；
   - 当核心遥测处于 `unknown` 或 `quarantined` 时，军师禁止把未知当 `0` 或把未知上限当 `100`，必须明确标注需先校准。
3. **干员 Box 完整性与练度演进约束**：
   - 仅接受完整全量扫描（`scan_status == "complete"` 且非空）；
   - 按同一 `char_id` 校验 **`(elite, level)` 词典序单调不降**（`E0 满级 → E1 Lv.1` 为合法晋升，`E0 Lv.30 → E0 Lv.10` 拒写）且 `potential` 不降；
   - 若已知人数骤降 `>15%` 或已有 5★/6★ 凭空消失，拒写并标为“待核对换号/重扫”。
4. **仓库（Depot）与货币单源投影**：
   - `DepotInfo` 必须 `done=True` 且包含有效结构化条目；缺少明确非负 `have/count/num` 的条目直接跳过（绝不填 `0`）；写盘失败严禁吞异常返回 `ok=True`；
   - 所有 `item_id` 通过官方 `items_compact.json` 映射标准中文名与类型；明确区分 **干员自选券** 与 **特训邀请函（精二/升阶券）**；
   - 货币（`4001 龙门币 / 4002 至纯源石 / 4003 合成玉 / 4004..4006 凭证`）以 `fact_fields` 为唯一真相源，扫仓时在同一事务内同步更新。
5. **换号归档逃生舱（Rebind）**：
   - 通过 `server + account_fingerprint` 绑定当前账本；切换账号时递增 `account_epoch`，停止旧队列，并将旧账本归档至 `archive/<timestamp>/` 后再开启新代次。

### 1.5 采集事务分离与并发防线（防死锁 / 防 ABA / 防缓存双帧）
1. **绝不在账本锁或 SQLite 写事务内做任何设备 I/O、OCR 或 MAA 调用**，彻底杜绝与 `DeviceLock` 之间的锁反转死锁。
2. 所有采集动作启动前调用 `begin_device_op()` 获取 `(account_epoch, device_op_seq)`；提交写盘时校验：
   - `account_epoch` 必须匹配当前账号代次（拦截换号后晚到的旧回调）；
   - `idempotency_key` 幂等去重（防止同一回调重放）；
   - `device_op_seq` 未被更新操作反超（拦截过时视觉帧回滚）。
3. **独立帧序号双帧共识（绕过 MAA `0.8s` 帧缓存）**：
   - `DeviceController` 维护单调递增的物理抓屏帧号 `_frame_seq`；
   - 双帧 ROI 采集必须强制 `bypass_throttle=True, max_age=0.0`，间隔 `0.3s` 采两帧并断言 **`seq2 > seq1`**，遇暗罩弹窗/聚光灯直接拒收；
   - 解析器使用独立严格语法（如 `^\s*(\d{1,3})\s*[/／]\s*(\d{2,3})\s*$` 与 `万` 单位换算），禁止复用战斗 HUD 粗放数字清洗，防止 `245/161 → 245161` 或 `2.0万 → 20`；
   - 页面置信度分级：`DEPOT / SHOP` 深色固定顶栏（`0.95`） > `TERMINAL_MAIN`（`0.90`） > `HOME` 透明动态顶栏（`0.82`）。

---

## 2. 单事务事实账本与同 `revision` 读视图

为避免多文件 JSON 联动写撕裂与跨日归零竞态，底层事实采用**单库 SQLite WAL 事务存储**（`<v3_memory>/account_ledger.sqlite3`），对外保留 `CoalaMemory` 兼容门面及 AstrBot `-1` 兼容投影：
- `meta`：`revision`、`account_epoch`、`device_op_seq`、`server`、`account_fingerprint`、`last_mutation_at`
- `fact_fields`：核心标量真值与元数据（`status / source / verified_at / confidence / updated_revision`）
- `roster_facts`：全员基础练度 + 核心干员按需深扫（策略 1：技能等级 1–7 / 专精 / 模组 / 信赖）
- `stage_facts`：按 `(server, stage_id, mode)` 记录实测通关、星数、助战、代理资格、演习隔离
- `depot_facts`：标准中文物品清单（同事务同步货币标量）
- `operation_periods`：按 `(server, period_type, period_key, op_key)` 存储日常/周常/月常及**当周实测剿灭上限与当前进度**（不写死 `1800`）
- `idempotency_keys` & `state_audit`：幂等与全量变更/拦截审计与事务同行提交。

**同 `revision` 读视图（`LedgerSnapshot`）**：
`ArknightsStrategist`、ReAct 战略大脑与 Web 状态面板在单次只读事务内读取同一 `revision` 下的快照简报，并携带 `[实测 Xm前]` / `[推算]` / `[隔离待复测]` / `[未知]` 标签，消除多路读撕裂与逐关重复 I/O。

---

## 3. 执行与规则同步关键规范

1. **官方精确成长表与完整资源关**：
   - `progression_rules_compact.json` 直接提取自官方 `gamedata_const.json`（含 `playerApMap`、E0/E1/E2 精确经验/龙门币表、精英化费用、等级上限），彻底废除拟合二次多项式近似估算；
   - 补全 `LS-1..6`、`CE-1..6`、`SK-1..5`、`CA-1..5`、`AP-1..5`、`PR-A/B/C/D-1..2`，并确保升级扣除经验卡时使用干员**真实 `elite` 阶数**且明确标为 `estimated` 增量（不再沿用旧 `updated_at` 假冒实测）。
2. **刷本预算绝对可控**：
   - `enqueue_daily_routine` 只要包含 `fight_stage`，无论 `repeat=1` 还是 `repeat>1` 一律拆为独立 `farm_stage` 任务；
   - 调用 MAA `Fight` 时显式传入 `times=N`（默认逐把或明确上限），绝不留空导致上游默认 `2147483647` 烧光理智；按实测关卡名、次数和是否开启代理来扣账。
3. **活动解析统一（单层 `resourceCollection` + 跨服时区）**：
   - 统一 `parse_stage_activity_v2` 解析 MAA `StageActivityV2.json`，同时支持真实单层 `resourceCollection` dict 与嵌套结构；**缺失或畸形日期一律 fail-closed 视为非开放**；
   - 按 `server` 计算 04:00 跨日星期与活动时间窗，供军师与 MAA 导航共同消费。

---

## 4. 开源活知识库分发规范（MIT 合规 & 安全更新）

1. **开源协议边界（MIT vs AGPL-3.0）**：
   - 主仓库保持 MIT 开源；云端预构建产出的静态表（`items_compact.json`、`progression_rules_compact.json` 等）**仅源自 `Kengxxiao/ArknightsGameData`** 并记录固定 commit SHA，**严禁在公开分支打包再分发 AGPL-3.0 的 `MaaResource` 内容**；
   - 凡需结合 `MaaResource` 的数据（如本机 `item_index.json`、`StageActivityV2.json`、`Tile-Pos`），由用户本机运行期只读融合本地 MAA 资源目录。
2. **构建门禁（禁止“成功的半包”）**：
   - 构建脚本锁定上游 commit SHA，在临时目录完整构建整代后执行硬门禁校验（条目数下限、核心 ID/关卡存在性、`playerApMap` 边界、SHA256），任一门禁不通过即非零退出。
3. **双层整代 Overlay 与 TUF-lite 发布（阶段 2 上线）**：
   - `<repo>/data/`（Docker 为 `/app/gamedata/`，`_resolve_gamedata_dir` 完善兜底）作为只读基线永不运行期覆写；
   - 云端发布到独立分支 `kb-data`，`manifest.json` 含单调 `release_seq`、`schema_version`、`min_app_version`、`expires_at` 及 **Ed25519 签名**；
   - 客户端在冷启动时验收整代完整包（白名单文件、防 Tar Slip、SHA256、签名与版本兼容性）后原子切换整代并保留上一代回滚目录。

---

## 5. 分阶段落地路线与验收标准

| 阶段 | 核心目标 | 验收准入要求 |
| :--- | :--- | :--- |
| **Phase 1（P0 止血与单事务精度闭环）** | 1. 封死 LLM 改数/删战绩后门；<br>2. 落地官方 `items` + `progression_rules` 精度表；<br>3. 上线 `AccountLedgerService` SQLite WAL 事务库与 `CoalaMemory` 兼容门面（含旧脏数隔离）；<br>4. 消除默认 3★、假全仓、假双帧缓存、`repeat=1/times` 刷本漏洞，修复单层 `resourceCollection`；<br>5. 落地 `AccountHUDReader` 独立帧号双帧 ROI 采数。 | 故障验收测试全绿：LLM 写拦截、脏上限向下纠错、跨号晚到回调、缓存同帧拒绝、半仓拒写、`E0→E1` 晋升、特训券区分、缺星证记 `unknown`、演习隔离、助战不解锁代理、`repeat=1/2` 限次、单层活动解析、SQLite 重启恢复。 |
| **Phase 2（开源自动更新知识库）** | 上线云端锁定 commit 构建 + Ed25519 签名 + GitHub Actions `kb-data` 分支 + 客户端冷启动整代下载校验/多源降级与状态栏透出。 | 完成手动发布、断网启动、过期 `manifest` 拒绝、旧 Schema 拦截与半包回滚演练。 |
| **Phase 3（扩展维度与控制台整合）** | 核心干员按需深扫（技能/专精/模组/信赖）、剿灭动态周上限与代理状态、活动代币进度与临期药批次、整合 Web 操作台指令生命周期。 | 端到端线上压测验证。 |

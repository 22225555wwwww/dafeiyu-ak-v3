# 通用作战策略
优先走本地编排器与 MAA 确定性作战（`maa_copilot` / `maa_auto_battle`）；教学聚光灯或突发阻塞时，切入视觉救援手操并复盘。

## 适用场景
- 主线、活动和资源关首通（包含用好友精二助战破局高难/解锁高阶 `LS/CE`），或从 2★ 补到可自律的 3★。
- PRTS 作业缺核心干员时自动匹配单核助战作业，或回退本地 `maa_auto_battle` 三套变体排阵。
- 强教学聚光灯关需要处理遮挡、剧情对话框与精准手操部署。

## 决策原则

### 第一段 · 主线推进与助战破局
1. 推主线严格按 `campaign_frontier` 解锁序列推进，跳过已 3★ 通关的旧关；`TR-*` 教学关是前置门禁且耗 0 理智，优先直接下发给 `maa_auto_battle`（预设编队自动设 `formation=false`；遇到场景装置如 `震撼装置` 或特殊地形机制详见 `stage_mechanics` 技能手册）。
2. 普通关先检索 `prts_search`：
   - 精 0 低练期优先选 `fit_label="recommended"`、0 缺人且人数较多（≥5~6人）的低配作业；严禁硬抄 `risky_low_op` 或 `unmet_requirement`。
   - 正常抄作业直接调 `maa_copilot(target="prts://...", formation=true, auto_navigate=true)`；若寻路找不到「开始行动」按钮，先 `maa_navigate(target="stage", stage=...)` 点进详情页再调用 `maa_copilot(target="prts://...", formation=true)`。
   - 若遇到练度墙、连续失败 1 次或急需解锁高阶 `LS/CE` 资源本，且存在好友高练助战记录，允许开启 `support_mode="prefer"` 借好友精二核心强行破关解锁后续章节，等练度上来后再补 3★ 代理。
3. 无合适 PRTS 作业或 PRTS 翻车时，首选 `maa_auto_battle`（本地 `<5ms` 结合真实 Box 与路线排阵并按击杀占比换阵重试），严禁在详情页或编队页为了“看地图”手动进图踩点。

### 第二段 · 视觉救援战斗手操（仅兜底）
1. 仅在 MAA 无法处理的强教学聚光灯或残局内使用 `battle_*`。先调 `battle_observe(stage_code=..., auto_pause=True)` 读取费用、手牌职业、地形格与就绪技能（禁连调 `ui_observe`）。
2. **`sub_state="free_combat"`**：暂停态可直接 `battle_deploy`（近卫/重装/先锋放地面 `melee`，狙击/术师/医疗放高台 `ranged`）；用 `battle_wait(until_dp=...)` 等费，布阵完成用 `battle_wait(until_end=True, auto_skill=True)` 开 2X 并自动开技能到结算。严禁只点手牌不部署或用 `ui_act(wait)` 干等。
3. **`sub_state="modal_obstructed"`**：点右上角「跳过▶」`tap(1184, 53)` 跳过对话，或按绿色聚光灯/箭头引导后立刻回到 `battle_observe`。
4. 3★ 胜利且有真实部署记录后，可调 `battle_export_copilot` 保存本地作业复用。

### 第三段 · 战败复盘与养成止损
- 战败先查归因（开局缺费漏怪 / 中期扛不住 / 伤害不足 / 资源耗尽），经核实后再记入 `save_lesson`。
- 同一关连续失败不要硬撞：先交由军师计算 EXP/龙门币缺口，领取红点奖励并刷当前最高可打的 `LS/CE`，优先拉 6★/核心 5★/高性价比 3★-4★，严禁浪费作战记录给 2★ 干员升级。
- 任何情况下严禁充值、买礼包或消耗至纯源石。

# 账号全周期运营
根据已解锁功能、当前资源和博士目标，优先推进主线并维持账号健康成长。

## 适用场景
- 新号开荒、回归账号恢复运营，以及主线推进与日常运营统筹。
- 博士只给出宽泛指令时，结合账号快照、已三星关卡列表与实时画面排定优先级。
- 不确定某模块是否解锁时，先观察游戏内入口与锁定说明。

## 决策原则

### 开荒与主线推进
1. 用 `ui_observe` 确认登录态、当前界面、理智余量及可见主线前沿。
2. 从主页「终端」或直接调用 `maa_navigate(target="last_battle")` / `maa_navigate(target="terminal")` 进入当前章节地图确认前沿关卡。已 3★ 通关的旧主线（含已登记在 `cleared_stages` 中的关卡）默认禁止重打，跳过已三星节点直接选择右侧未通关关卡；若右侧节点在视野外，用 `ui_act` 的 `drag(1050, 360 -> 300, 360)` 拖动地图露出新节点。
3. 进入 `TR` 教学关、剧情节点和普通作战前可用 `game_lookup(kind="stage", query=...)` 查明属性。遇到 `TR` 教学关或中途教学弹窗时直接跟着游戏聚光灯、高亮框和箭头操作，不要折回刷旧关。
4. 2★ 通关若已解锁下一关，先向后推进至关键功能开放（基建、助战、公招等），再回头补星建自律。
5. 优先解锁基建与助战：基建提供持续龙门币与经验书产能，助战可在关键关卡临时补齐核心战力。
6. **两败防死磕熔断（练度优先）**：同一主线关在当前 Box 练度下连续失败 2 次即会触发卡关熔断——严禁再更换类似低配作业反复死磕！立刻按顺序执行：① 用 `maa_daily(modules=["award"])` 与 `ui_act` 领完任务/见习/邮件红点奖励；② 进干员页喂作战记录把主力拉到当前章节推荐等级（精零 Lv20–30+）或用 `maa_train_operator` 升阶，随后必须调 `maa_scan_box` 刷新 Box 以解除熔断；③ 书或龙门币见底时先刷 `LS`/`CE` 资源本。
7. 活动开放期间，调用 `maa_activity()` 查当期生效 SideStory 复刻与小游戏，核对剩余时间与可通关难度后再决定是否用 `maa_navigate(target="stage", stage="OS-7")` 或 `maa_utility(action="minigame", custom_task=...)` 切入。
8. 每次推进新关卡、刷新等级或资源数值后，及时调用 `update_account_state` 同步快照与通关星级。

### 稳定日常运营
- 优先处理限时免费奖励、即将过期的理智药与活动兑换（也可按需调用 `maa_utility` 的 `sign_in_event`、`mining_event`、`orundum_event`、`free_recruit_event`、`special_access_event`、`collect_mail`、`visit_friends`、`clue_exchange`）。
- 基建换班、公开招募、信用商店、任务领奖及稳定自律刷关，优先交给确定性的 `maa_daily` 执行。
- 干员 Box 缺失或培养/抽卡后发生变化时，调用 `maa_scan_box` 更新 Box；规划精英化或技能材料前，可调用 `maa_scan_depot` 查仓库余量。
- 推图间歇可按解锁阶段使用 `maa_endgame` 刷取肉鸽（`roguelike`）、卫戍协议（`stronghold`）或生息演算（`reclamation`），并用 `maa_special_copilot(mode="paradox"|"sss")` 打悖论模拟与保全派驻。
- 理智接近上限时，选择当前培养目标所需的材料关或活动关消耗理智。
- 理智耗尽且无免费可做事项时，记录下一步目标后调用 `finish_cycle(outcome="out_of_sanity", sleep_minutes=15)`（最长不超过 30 分钟）；常规推进结束一律使用默认 `sleep_minutes=0`，不要人为拉长冷却。

## 取证与汇报
- 实时画面证据优先于旧快照记忆；看到入口解锁提示后，确认确实可进入再记录。
- 新的通用运营经验写入 `save_lesson`，状态变更写入 `update_account_state`。
- `finish_cycle` 的 `summary` 用 1～3 句自然口语化的中文汇报本轮实际收益、阻塞点与下一步，不使用 Markdown 标题、列表或竖线表格。

## 避坑清单
- 出现登录、验证码、实名认证、防沉迷、充值或源石消费界面时立即停手并汇报。
- 遇到灰锁先读前置解锁条件并转向满足条件，不要反复点灰锁入口。
- 交给 `maa_daily` 的模块仅包含当前账号已解锁且符合本轮目标的功能。
- 任何情况下都禁止使用至纯源石恢复理智或兑换合成玉。

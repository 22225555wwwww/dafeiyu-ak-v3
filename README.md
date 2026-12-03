# dafeiyu-ak-v3 — 明日方舟「大肥鱼」v3 自主智能体框架

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)

> [!CAUTION]
> **⚠️ 重要安全与封号免责声明（使用前必读）**
>
> - **封号安全性无法保障**：任何第三方自动化工具、模拟触控、脚本或 AI 智能体接入游戏，均可能违反对应游戏《用户协议》与反作弊规则，存在被官方检测、警告、限制功能、数据回档乃至**永久封号**的高风险。本项目**无法提供、也绝不承诺任何防封能力或账号安全保障**。
> - **被封无责、风险完全自担**：下载、编译、部署、修改或运行本项目（及其衍生版本）所产生的一切后果——包括但不限于**游戏账号封禁/冻结、游戏内资源/养成材料/抽卡道具误消耗、错误操作或任何直接与间接损失**——均由使用者**本人独立承担全部责任**。本项目作者及所有贡献者**概不负责，亦不承担任何赔偿、恢复或法律责任**。
> - **切勿用于主号**：项目仍处于高频实机测试与持续修补阶段，仅适用于**可承受彻底弃号损失的测试小号**；切勿在主力账号、氪金账号或高价值账号上使用。**使用本项目即视为您已充分阅读、理解并无条件同意上述全部免责条款。**

**`dafeiyu-ak-v3`** 是一个面向《明日方舟》的快慢双系统自主智能体框架。它将 **MaaCore 确定性自动化**、**离线 0-Token 战术排阵与开荒军师**、**OpenVINO/ONNX 毫秒级本地视觉反射** 以及 **多模态大模型视觉接管（Rescue Mode）** 深度融合，并配备基于 WebCodecs H.264 22FPS 低延迟推流的独立 Web 控制台与 AstrBot 插件桥接。

> [!NOTE]
> **核心组件声明：本项目使用了 MaaCore（MaaAssistantArknights）**
>
> - **底层执行引擎**：本项目的确定性游戏自动化能力（包括 PRTS 自动代理/抄作业、日常资源刷取、公开招募、罗德岛基建换班、信用商店及仓库/干员 Box 识别等）基于 **[MaaAssistantArknights (MAA)](https://github.com/MaaAssistantArknights/MaaAssistantArknights)** 提供的核心引擎 **MaaCore**（通过 [`PersistentMaaCoreBackend`](ak_v3/engines/maacore_backend.py) 的 Python `Asst` 绑定调用，并支持 `maa-cli` 子进程回退）。
> - **未打包分发的运行时依赖**：本仓库**不包含、亦不随库分发**任何 `MaaCore` 二进制动态库或 MAA 游戏资源文件，用户需自行从 MAA 官方渠道获取并配置 `MAA_DATA_DIR`。
> - **独立非官方声明**：`dafeiyu-ak-v3` 为独立的第三方社区研究项目，**并非 MAA 官方项目**，亦与 MAA 开发团队无隶属、合作或背书关系；使用过程中若因上层调度逻辑产生异常操作，请勿向 MAA 官方反馈。
> - **开源协议合规提示**：`MaaAssistantArknights`（含 **MaaCore**）采用 **GNU Affero General Public License v3.0 (AGPL-3.0)** 开源。若您将本项目与 MaaCore 合并分发，或作为网络服务对外提供交互运行，请务必遵守 **AGPL-3.0** 的对应条款。

---

## 系统架构（快慢双系统协同）

```mermaid
flowchart TD
    UI["Web 控制台 / AstrBot QQ 插件"] --> Brain["双模态 ReAct 大脑（Strategic + Rescue）"]
    Brain -->|"0 截图全局决策"| Strat["0-Token 开荒军师 ArknightsStrategist"]
    Strat -->|"批量下发队列"| Orch["本地任务编排器 LocalMissionOrchestrator"]
    Brain -->|"弹窗 / 强聚光灯 / 残局视觉接管"| Reflex["System 1 毫秒级本地反射 + VLM"]
    Orch -->|"PRTS 抄作业 / 日常 / 养成"| MAA["MaaToolkit（Persistent MaaCore + CLI 回退）"]
    Orch -->|"无低练作业 / 教学关"| Planner["离线本地排阵器 TacticalAutoPlanner（<5ms）"]
    Planner --> MAA
    Reflex --> Battle["双相机手操引擎 TacticalBattleEngine & UIToolkit"]
    MAA --> Device["ADB / Android 模拟器（1280×720）"]
    Battle --> Device
```

详细架构与设计文档见 [`ARCHITECTURE.md`](ARCHITECTURE.md) 与 [`docs/`](docs/)。

---

## 核心特性

- **双模态分层大脑 + 0-Token 本地执行链路**
  - **Strategic Mode**：0 截图纯文本战略规划，结合 [`ArknightsStrategist`](ak_v3/brain/strategist.py) 的精确经验/龙门币赤字账本与开荒优先级规则，一次性批量下发队列交由 [`LocalMissionOrchestrator`](ak_v3/brain/orchestrator.py) 脱离 LLM 自主跑完。
  - **Rescue Mode**：遇到 MAA 无法处理的教学聚光灯、未知弹窗或战中剧情遮挡时无缝切入，带 Rolling Visual Window、跨工具防空转与胜利结算防漏记兜底。
  - **System 1 本地反射**：OpenVINO 场景分类 + UI 目标检测 + PPOCR 并行引擎，跳过加载、剧情与常规奖励弹窗无需消耗云端大模型 Token。
- **离线 <5ms 战术自动排阵器（`TacticalAutoPlanner`）**
  - 基于离线 [`data/`](data/) 与 `Arknights-Tile-Pos` 自动生成 **3 套战术变体**（A 标准口袋防线 / B 速费防漏前压 / C 重装双奶法伤），按战败击杀比例智能换阵。
  - 内置 `89` 种特殊地形与 `896` 种场景装置机制知识库（[`mechanics_compact.json`](data/mechanics_compact.json)、[`skills/stage_mechanics.md`](skills/stage_mechanics.md)），支持自动编排「震撼装置」EMP / 障碍物 / 侦测器 / 指挥终端激活与草丛/符文/腐蚀/热泵等地形避坑。
- **物理级操作核验与安全硬闸门**
  - [`TacticalBattleEngine`](ak_v3/engines/battle_engine.py) 基于 `view[0]`/`view[1]` 双相机投影拖拽，部署与释放技能前后校验费用/手牌/格位像素变化，拒绝对未核验操作虚假记账。
  - [`SafetyGuard`](ak_v3/guard.py) 全局拦截充值、礼包购买、消耗/兑换至纯源石、未授权寻访以及登录/验证码/实名认证界面，并与进程级 `DeviceLock` 互斥锁协同保护设备。
- **Web 控制台 & AstrBot 兼容**
  - 自带 [`ak_v3/web/`](ak_v3/web/) 控制台（WebCodecs H.264 实时流、MJPEG 回退、SSE 思考/日志流与手动点击接管），完整兼容现有 AstrBot 控制与记忆查询接口。

---

## 目录结构

```text
dafeiyu-ak-v3/
├── ak_v3/
│   ├── brain/          # ReAct 大脑、CoALA 记忆、开荒军师、上下文压缩与本地任务编排器
│   ├── dataset/        # 被动数据集录制、标签本体、审核队列与导出流水线
│   ├── device/         # ADB 控制、MaaTouch 手势与 H.264 视频流切片
│   ├── engines/        # MaaCore 持久化后端、MAA 工具包、离线自动排阵、战场引擎与 UI 导航
│   ├── perception/     # OpenVINO/ONNX 检测分类、PPOCR、聚光灯识别与 HUD 解析
│   └── web/            # FastAPI 服务与静态控制台前端
├── data/               # 精简离线干员、关卡、路线、射程与地形装置机制索引
├── skills/             # 模块化作战、基建、养成与关卡机制操作手册
├── scripts/            # 离线数据构建、排阵预览、数据同步与辅助工具
├── docs/               # 架构与详细设计文档
└── tests/              # 全链路分层回归测试集
```

---

## 快速开始

### 1. 环境准备

- **Python**: `3.11+`
- **设备**: 已开启 ADB 调试的 Android 模拟器或真机（推荐分辨率 `1280×720`）
- **MAA**: 已下载资源与动态库的 MaaCore 运行时目录（以及可选 `maa-cli` 与 `Arknights-Tile-Pos` 地图几何数据）
- **大模型**: 兼容 OpenAI Chat Completions 协议的 API Key 与 Endpoint（或兼容格式的 AstrBot `cmd_config.json`）

### 2. 安装依赖

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 3. 配置环境变量

```bash
export ADB_TARGET="127.0.0.1:5555"            # 目标设备 ADB 序列号或地址
export GAMEDATA_DIR="$PWD/data"               # 离线游戏数据目录
export SKILLS_DIR="$PWD/skills"               # 策略手册目录
export DATA_DIR="$PWD/runtime_data"           # 运行时持久化状态目录
export MAA_DATA_DIR="/path/to/maa/resource"   # MaaCore 数据与资源目录
export TILE_POS_DIR="/path/to/Arknights-Tile-Pos"

# 大模型配置（任选其一）
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.example.com/v1"
# 或指向 AstrBot 配置文件：
# export ASTRBOT_CONFIG_PATH="/path/to/cmd_config.json"
```

### 4. 启动服务与打开控制台

```bash
uvicorn ak_v3.web.app:app --host 0.0.0.0 --port 8765
```

启动后在浏览器访问 `http://127.0.0.1:8765` 即可查看实时画面、事件流并启停自主运行。如经由内网代理访问并需要启用 `127.0.0.1` WebCodecs 安全上下文，可使用 [`scripts/local_8765_bridge.py`](scripts/local_8765_bridge.py)。

也支持通过仓库根目录的 [`Dockerfile`](Dockerfile) 构建容器部署。

---

## 常用工具与测试

```bash
# 预览任意关卡的 3 套本地自动排阵与场景装置触发计划（例如 TR-9 / 1-7 / 1-8）
python scripts/preview_auto_plan.py --stages TR-9 1-7 1-8 --all-variants

# 从开源 ArknightsGameData 重新抽取更新离线数据与机制索引
python scripts/build_tactical_gamedata.py --workers 16

# 运行全量测试套件
pytest -q
```

---

## 致谢与免责声明

- 感谢 **[MaaAssistantArknights（含 MaaCore 核心引擎）](https://github.com/MaaAssistantArknights/MaaAssistantArknights)**、[ArknightsGameData](https://github.com/Kengxxiao/ArknightsGameData)、[Arknights-Tile-Pos](https://github.com/MaaAssistantArknights/Arknights-Tile-Pos) 与 [AstrBot](https://github.com/AstrBotDevs/AstrBot) 社区提供的优秀开源基础设施与游戏数据结构。
- 本项目按「现状」（AS IS）提供，仅用于**多模态智能体架构、确定性规划与计算机视觉工程学习研究**，不提供任何明示或暗示的担保。**使用者因违反相关游戏用户协议而导致的任何账号封禁（封号）、限制登录、资产损毁或衍生责任，作者及贡献者均不承担任何责任（被封无责），请自担全部风险并勿用于任何商业或违规用途。**

## 开源协议

- 本仓库自有代码基于 [MIT License](LICENSE) 开源。
- 运行时核心依赖 **MaaCore** 归属于 [MaaAssistantArknights](https://github.com/MaaAssistantArknights/MaaAssistantArknights)，基于 **GNU AGPL-3.0** 协议授权；若将本项目与 MaaCore 合并分发或部署为对外提供交互的网络服务，须严格遵守 **AGPL-3.0** 协议要求。

# VBot 四足机器人盲走越障与定点稳停（MotrixArena-S1 第一赛段）

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-PPO-ee4c2c.svg)](https://pytorch.org/)
[![MotrixSim](https://img.shields.io/badge/Physics-MotrixSim-00a86b.svg)](https://github.com/Motphys/motrixsim-docs)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

基于 [Motphys/MotrixLab (`MotrixArena-S1`)](https://github.com/Motphys/MotrixLab/tree/MotrixArena-S1) 开发的 **VBot 四足机器人强化学习盲走越障与导航控制项目**。策略仅依赖本体感知与真实足端接触力传感（无外部高程图），在原版 `1.0x` 复杂赛段完成以下两项实操任务：

1. **基础实操**：从 `START` 出发，盲走穿越高差 `25.4–27.7 cm` 的连续坑洼地形，爬上 `15°` 斜坡并抵达 **2026 平台**中心 `0.35 m` 范围内连续稳定站立 **1.00 秒**；
2. **得分点进阶任务**：途中依次精准进入坑洼笑脸得分区 **`Bonus-02`（+4 分）** 与斜坡 GO 得分区 **`Bonus-05`（+2 分）**，再登上 2026 平台稳停 **1.00 秒**。

---

## 实机仿真演示视频（点击动图可播放高清 MP4）

| 1. START 全程过坑爬坡 + 2026 平台稳停 1 秒 | 2. 坑中脱困 + 爬坡 + 2026 平台稳停 1 秒 |
| :---: | :---: |
| [![START全程过坑爬坡](demos/01_start_to_platform.gif)](experiments/section1_rewards/成功视频附件/01_START全程过坑爬坡_2026平台稳停1秒.mp4)<br><sub>总用时 `26.66 s` · 仅靠本体感知穿过深洼地并刹停（[高清 MP4](experiments/section1_rewards/成功视频附件/01_START全程过坑爬坡_2026平台稳停1秒.mp4)）</sub> | [![坑中出坑爬坡](demos/02_rough_to_platform.gif)](experiments/section1_rewards/成功视频附件/02_坑中出坑爬坡_2026平台稳停1秒.mp4)<br><sub>总用时 `17.67 s` · 深坑半途出发稳定脱困登顶（[高清 MP4](experiments/section1_rewards/成功视频附件/02_坑中出坑爬坡_2026平台稳停1秒.mp4)）</sub> |

| 3. 坡顶进台刹停 + 2026 平台稳停 1 秒 | 4. 双得分点（`Bonus-02` + `Bonus-05`）+ 稳停 1 秒 |
| :---: | :---: |
| [![坡顶进台刹停](demos/03_top_stable_stop.gif)](experiments/section1_rewards/成功视频附件/03_坡顶进台刹停_2026平台稳停1秒.mp4)<br><sub>总用时 `5.35 s` · 坡顶 64/64 零摔倒刹停（[高清 MP4](experiments/section1_rewards/成功视频附件/03_坡顶进台刹停_2026平台稳停1秒.mp4)）</sub> | [![双得分点路点通关](demos/04_dual_bonus_waypoints.gif)](experiments/section1_rewards/成功视频附件/04_双得分点Bonus02与Bonus05_2026平台稳停1秒_21秒通关.mp4)<br><sub>总用时 `21.16 s` · 绿圈即得分区，`2.93s` 进 Bonus-02、`12.10s` 进 Bonus-05、累计 `6` 分（[高清 MP4](experiments/section1_rewards/成功视频附件/04_双得分点Bonus02与Bonus05_2026平台稳停1秒_21秒通关.mp4)） |

---

## 最终成果汇总（原版 `1.0x` 完整赛道，64 起点确定性验收）

| 任务 | 验收要求 | 最终实测表现 | 状态 |
| :--- | :--- | :--- | :---: |
| **一、基础实操：走到 2026 平台** | 从 START 出发穿越坑洼与 15° 坡，在 2026 平台中心连续稳停 **1.00 秒** | **79.7%（51/64）** 登上平台，**50.0%（32/64）** 完成正式 1.00 秒稳停（坡顶进台 **0/64 摔倒**，稳停率 **67.2%**） | **已完成** |
| **二、得分点进阶任务** | 依次完成 `Bonus-02`（+4 分）与 `Bonus-05`（+2 分）后抵达平台稳停 **1.00 秒** | **82.8%（53/64）** 拿满双得分点（6 分）并登上平台，**50.0%（32/64）** 全通关（最快 **21.16 秒**） | **已完成** |

---

## 核心技术方案

研发采用 **“小规模原型验证（64 并行环境）→ 关键机理诊断 → 大规模三阶段课程训练（1024 并行环境）”** 路线，详细分析见 **[技术报告](experiments/section1_rewards/技术报告.md)**：

1. **分关节动作行程解锁（[R/environment.py](experiments/section1_rewards/R/environment.py)）**：保持 `action_scale = 0.25` 与初始探索标准差 `0.5`（保证开局与停步精细度），髋关节锁死 `±0.25 rad` 防横滚劈叉，大腿与小腿放宽至 `±0.50 rad`，单腿理论最大抬脚高度由 `6.20 cm` 提升至 **`14.28 cm`**（总垂向行程 `21.49 cm`），打破局部 `10–19 cm` 陡坎卡腿天花板。
2. **332 维真实足端力历史观测（[R/observations.py](experiments/section1_rewards/R/observations.py)）**：从零训练即接入 4 帧本体与导航历史（`0/5/10/15` 步，284 维）+ 4 帧机身系四足三轴真实接触力（48 维，按 `100 N` 缩放），支持独立 `512 → 256 → 128` Actor/Critic 直接感知踩空与顶坎。
3. **对角小跑与封顶抬脚引导（[R/reward.py](experiments/section1_rewards/R/reward.py)）**：引入反同手同脚/防前后蹦跳约束与对角双足激励（平地对角双足支撑占比达 `66.4%`，同手同脚降至 `1.1%`），并结合 `11 cm` 封顶摆动抬脚奖励与平台静止塑形。
4. **渐进式地形难度课程（`0.25x → 0.5x → 1.0x`）**：
   * **第一阶段（步态塑形期，100 轮）**：`512 平地 + 512 个 0.25x 浅坑（6.9 cm）`，从零塑出干净对角步态与高抬腿；
   * **第二阶段（深洼地攻坚期，150 轮）**：`256 个 0.5x 中坑（13.9 cm）+ 768 个 1.0x 原版深坑（27.7 cm）` 分区出生攻坚；
   * **第三阶段（平台稳停收口期，150 轮）**：`100% 原版 1.0x` 全地形 + 坡顶出生，专门收敛平台 1.00 秒连续稳停。

---

## 目录结构

```text
├── demos/                                  # README 动图预览
├── experiments/section1_rewards/
│   ├── 技术报告.md                          # 完整技术报告（方案推导、机理诊断与验收数据）
│   ├── 成功视频附件/                        # 5 段原版 1.0x 赛道成功通关 MP4 录像
│   ├── R/                                  # 最终大规模三阶段训练与路点验收完整实现
│   │   ├── stage1.py / stage2.py / stage3.py
│   │   ├── stage4_waypoints.py             # Bonus-02 + Bonus-05 路点验收与绿圈渲染
│   │   ├── environment.py / reward.py / observations.py / evaluation.py / scenes.py
│   │   ├── eval_banks/                     # 64 START + 64 坑中 + 64 坡顶配对评估姿态库
│   │   └── results/                        # 终版模型权重 (agent_7200.pt / agent_4800.pt) 与评估 JSON/CSV
│   ├── A_baseline/ ... P_bumper_clearance/ # 小规模 64 环境原型验证演进模块
│   └── environment.py / run.py / replays.py
├── motrix_envs/ & motrix_rl/               # 仿真环境注册、VBot 控制逻辑与 PPO 训练框架
├── scripts/verify_section1.py              # 赛段验收脚本
└── tests/                                  # 出生接地、动作限幅、路点切换单元测试
```

---

## 快速复现

> 说明：为保持 Git 仓库轻量，约 `491 MB` 的比赛场景网格/贴图二进制资产（`motrix_envs/src/motrix_envs/navigation/vbot/xmls/`）未直接提交至 Git，可从官方资源包 [starter_kit.zip](https://dist.bj.bcebos.com/motphys-arena/starter_kit.zip)（及 `vbot_0218` 赛道资源）获取并放入 `motrix_envs/src/motrix_envs/navigation/vbot/xmls/` 后运行完整仿真。

```bash
# 1. 安装依赖
uv sync --all-packages --extra skrl-torch

# 2. 运行单元测试
.venv/bin/python -m unittest discover -s tests -v

# 3. 使用已保存的终版权重进行确定性评估与回放导出
.venv/bin/python experiments/section1_rewards/R/stage3.py \
  --evaluate-only \
  --results experiments/section1_rewards/R/results/stage3_20261205-225123

# 4. 如需从零复现三阶段训练
.venv/bin/python experiments/section1_rewards/R/stage1.py --updates 100 --interval 25
.venv/bin/python experiments/section1_rewards/R/stage2.py --parent <stage1_dir> --updates 150 --interval 50
.venv/bin/python experiments/section1_rewards/R/stage3.py --parent <stage2_dir> --updates 150 --interval 50
```

## 致谢

本项目基于 [Motphys/MotrixLab](https://github.com/Motphys/MotrixLab) 与 [MotrixSim](https://github.com/Motphys/motrixsim-docs) 物理引擎开发，遵循原仓库 Apache-2.0 开源协议。

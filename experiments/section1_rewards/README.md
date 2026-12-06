# VBot 第一赛段强化学习实验目录

> 对应任务：**一、基础实操：自己训练机器人走到 2026 平台**

本目录已清理无意义探索与失败弯路分支（已移入系统回收站），仅保留**从“小规模原型验证”到“大规模三阶段课程训练（步态塑形期 → 深洼地攻坚期 → 平台稳停收口期）”的有效研发主线**。

完整研发总结、机理诊断与最终成果请直接查阅 **[技术报告.md](技术报告.md)**。

---

## 目录结构（有效主线）

### 1. 小规模原型验证主线（64 并行环境，128-128-64 网络）
用于快速定位并验证奖励函数、观测空间与课程学习的核心机制：
* `A_baseline/`：基础距离进度基线，确立评估口径并暴露侧行与坑内停滞问题。
* `D_forward_progress/`：机身朝向与目标方向余弦加权正向进度奖励。
* `F_posture/`：倾角门控与倾角惩罚，并将初始探索标准差收敛至 `0.5`。
* `G_goal_velocity/`：机头坐标 `0.5 m/s` 前进指令、目标速度跟踪与平地步态先导验证。
* `H_terrain_curriculum/`、`I_rough_375/`、`J_rough_50/`：平地 → 浅坑分阶段课程、`MixedTerrainBatch` 混合批次防遗忘、姿态门控速度奖励。
* `K_foot_contacts/`、`N_observation_history/`：真实物理四足接地信号（71 维）与 4 帧历史观测（284 维）。
* `P_bumper_clearance/`：前挡板 `3.5 cm` 净空惩罚、`SpawnTerrain` 地形校验出生池、`RewardAudit` 审计与 `1024` 环境扩展基础。

### 2. 大规模三阶段最终通关主线（1024 并行环境，512-256-128 独立网络，332 维观测）
* **`R/`**（完全自包含，整合了分关节放宽行程、332 维足端力历史观测、配平奖励、对角步态与封顶抬脚引导、以及正式 1.00 秒连续稳停训练）：
  * [R/environment.py](R/environment.py)：分关节限幅（髋 `±0.25 rad`，大腿/小腿 `±0.50 rad`）、分区出生校验及正式 1.00 秒平台稳停环境。
  * [R/reward.py](R/reward.py)：配平后的过坑奖励（`diagonal_gait`、`bad_gait_sync`、`foot_clearance` 11 cm 封顶）与停步区密集静止塑形。
  * [R/observations.py](R/observations.py)、[R/scenes.py](R/scenes.py)：332 维三轴真实足端力观测包装与多档地形场景生成。
  * [R/stage1.py](R/stage1.py) → [R/stage2.py](R/stage2.py) → [R/stage3.py](R/stage3.py)：三阶段完整训练、并行评估与录像导出入口。
  * [R/results/](R/results/)：三阶段完整检查点、验收统计与 `.mp4` 代表回放。

---

## 最终成绩一览（原版 `1.0x` 完整赛道）

| 阶段 | 评估组 | 过 3 米 / 上坡进平台 | **正式稳停 1.00s 通关** | 完整统计 |
| :--- | :--- | ---: | ---: | :--- |
| **Stage 1**（100 轮） | 平地 8s / `0.25x` 浅坑 40s | — / 14/16（登顶 10/16） | — | [stage1 summary](R/results/stage1_20261204-222114/summary.json) |
| **Stage 2**（250 轮） | 原版 `1.0x` START 64 / 坑中 64 | 43/64（67.2%） / 49/64（76.6%） | —（冲线版，零超时） | [stage2 summary](R/results/stage2_20261205-092627/summary.json) |
| **Stage 3**（400 轮） | 原版 `1.0x` START 64 | **53/64 / 51/64（79.7%）** | **32/64（50.0%）** | [stage3 summary](R/results/stage3_20261205-225123/summary.json) |
| **Stage 3**（400 轮） | 原版 `1.0x` 坑中 64 / 坡顶 64 | **54/64（84.4%） / 64/64（100%）** | **41/64（64.1%） / 43/64（67.2%）** | [stage3 summary](R/results/stage3_20261205-225123/summary.json) |

---

## 快速复现

```bash
# Stage 1: 平地 + 0.25x 浅坑从零起训（100 轮）
.venv/bin/python experiments/section1_rewards/R/stage1.py --updates 100 --interval 25

# Stage 2: 0.5x 中坑 + 1.0x 原版深坑分区出生续训（150 轮）
.venv/bin/python experiments/section1_rewards/R/stage2.py --parent <stage1_result_dir> --updates 150 --interval 50

# Stage 3: 100% 原版 1.0x + 坡顶出生 + 正式 1.00 秒连续稳停（150 轮）
.venv/bin/python experiments/section1_rewards/R/stage3.py --parent <stage2_result_dir> --updates 150 --interval 50
```

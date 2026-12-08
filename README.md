# WL 6-DoF MuJoCo + ONNX Runtime Sim2Sim Suite

面向 **6-DoF 轮足机器人 (`wl`)** 的独立跨引擎 **MuJoCo 3.5.0 + ONNX Runtime 1.20.0** Sim2Sim 验证套件（[`wl_sim2sim/`](wl_sim2sim/)），与训练主仓 [CountryRat/wheel-legged-vmc-isaaclab](https://github.com/CountryRat/wheel-legged-vmc-isaaclab) 配套使用。无需启动 Isaac Lab 或 ROS 2，即可完成 URDF→MJCF 自动建模、160 帧逐帧离线数值对齐、共享粗糙/高难地形评测、单变量抗扰压测与双视角对比视频录制。

![MuJoCo Dual-View Comparison Showcase](wl_sim2sim/docs_assets/step4_final_showcase_preview.jpg)

---

## 支持范围与控制合同

| 项目 | 实测配置 |
| --- | --- |
| 操作系统 / Python | Ubuntu 22.04 x86_64 / Python `3.11` |
| 物理引擎 | MuJoCo `3.5.0`（200 Hz 物理步长 `dt = 0.005 s`），支持离屏 EGL/OSMesa 渲染 |
| 推理后端 | ONNX Runtime `1.20.0` CPU（100 Hz 策略推理，2 physics substeps / step） |
| 策略输入合同 | HIM：`policy_hist float32[1,135]`；DreamWaQ：`policy float32[1,27]` + `policy_hist float32[1,135]` |
| 动作与底层控制 | `actions float32[1,6]` → 200 Hz 修正解析 VMC（或 Joint-PD），限幅腿 `±30 Nm` / 轮 `±5 Nm` |
| 共享地形 | 从 Isaac Lab Warp 网格直接采样导出的 `.npz` hfield（13 块缓坡 + 15 块高难地形） |
| 压测能力 | 地面摩擦（`μ = 0.20..1.50`）、动作延迟队列（`0..30 ms`）、定时外力侧推（`±30..120 N`） |

---

## 数据流与核心模块

```mermaid
flowchart LR
    A[训练仓导出 ONNX<br/>HIM / DreamWaQ] --> B[controllers.py<br/>27D 观测 / 135D 历史 / ORT]
    B -->|100 Hz 6D 动作 + 可选延迟队列| C[200 Hz VMC / Joint-PD<br/>float32 逐子步计算]
    C -->|6 轴力矩 ctrl| D[MuJoCo 3.5.0<br/>URDF 自动生成 MJCF + 共享 hfield]
    D -->|qpos / qvel / contact| B
    D --> E[run_eval.py / make_step4_showcase.py<br/>量化 JSON + 波形图 + 双视角 MP4]
```

| 模块 | 功能 |
| --- | --- |
| [`wl_sim2sim/mjcf_builder.py`](wl_sim2sim/mjcf_builder.py) | 从 `wl_continuous.urdf` 自动生成自由基 MJCF，动态注入共享 hfield 地形与地面摩擦 |
| [`wl_sim2sim/controllers.py`](wl_sim2sim/controllers.py) | 纯 NumPy `float32` 200 Hz VMC（修正解析雅可比）与 Joint-PD、27D/135D 观测构造、ONNX 封装 |
| [`wl_sim2sim/verify_offline_alignment.py`](wl_sim2sim/verify_offline_alignment.py) | 160 帧逐帧离线对齐校验（质量、轮位、hfield `mj_ray`、观测、ONNX 动作、200 Hz 力矩） |
| [`wl_sim2sim/sim_runner.py`](wl_sim2sim/sim_runner.py) | 确定性配对初态、200 Hz/100 Hz 闭环仿真、摔倒判定与遥测记录 |
| [`wl_sim2sim/run_eval.py`](wl_sim2sim/run_eval.py) | 自动化平地、12 组共享粗糙地形与单变量压测 CLI |
| [`wl_sim2sim/make_step4_showcase.py`](wl_sim2sim/make_step4_showcase.py) | 生成 45 秒 6 段双视角（Side + Top）对比视频、分镜预览图与摩擦 DR 汇总图 |

---

## 离线对齐精度与核心验证结果

### 1. Isaac Lab ↔ MuJoCo 160 帧逐帧离线对齐

| 对齐项 | 最大绝对误差 |
| --- | --- |
| 整机总质量（URDF → MJCF） | `2.69e-7 kg` |
| 默认位姿左右轮心相对位置 | `1.01e-6 m` |
| 共享地形 hfield（Warp 网格 vs `mj_ray`） | `3.92e-7 m` |
| 27D 本体观测 / 135D 5 帧历史 | `5.96e-7` |
| ONNX Runtime vs PyTorch 策略输出 | `1.01e-6 .. 1.55e-6` |
| 200 Hz VMC / Joint-PD 6 轴输出力矩 | `5.72e-6 .. 1.91e-5 Nm` |

### 2. 跨引擎消融与极端压测结论

- **DreamWaQ 潜变量重采样修复**：12 组共享粗糙地形直行由原地画圈（`dx = -0.15 m`、`+275°`）提升至 **`dx = +5.02 m`、`max|dy| = 0.10 m`、`1.7°`**，`±50 / +70 / +120 N` 侧推全部由 `0/3` 升至 **`3/3`**。
- **单变量低摩擦 DR（`μ ∈ [0.22, 1.40]`）**：`μ = 0.20 / 0.25 / 0.30` 冰面全部由 `0/3` 提升至 **`3/3`（稳跑 `5.23–5.32 m`）**，平地站立高度误差压至 **`2.5 mm`**，`+120 N` 侧推与 `30 ms` 延迟保持 **`3/3`**。

![Single-Variable Friction DR Summary](wl_sim2sim/docs_assets/step4d_friction_dr_summary.png)

---

## 快速开始

### 1. 前置依赖安装（无需 ROS 2 / Isaac Lab）

```bash
pip install -r wl_sim2sim/requirements.txt
```

> 使用训练仓导出的参考轨迹、共享地形（`wl_sim2sim/ref_data/`）及 ONNX 权重前，请先在训练主仓运行 `scripts/utils/export_wl_step3_ref.py`。

### 2. 离线对齐、全套评测与视频录制

```bash
# 1. 160 帧逐帧离线数值对齐校验
python -m wl_sim2sim.verify_offline_alignment

# 2. 运行平地 / 12 组共享粗糙地形 / 单变量压力测试
python -m wl_sim2sim.run_eval --suite all

# 3. 录制 45s 6 段双视角对比视频与汇总图（输出至 wl_sim2sim/results_step4d/）
python -m wl_sim2sim.make_step4_showcase
```

---

## 致谢与上游代码说明

- 本仓库 fork 自 [SCUTRobotLab/wheelbipe_ros2_sim2sim](https://github.com/scutrobotlab/wheelbipe_ros2_sim2sim)（MIT），原版 V14 的 ROS 2 / `ros2_control` 真机部署框架（`src/`、`scripts/`、`DEPLOY.md`、`PARAMETERS.md`）完整保留未作修改；
- 新增的 6-DoF WL 独立 MuJoCo 验证套件全部位于 `wl_sim2sim/`（BSD-3-Clause）。

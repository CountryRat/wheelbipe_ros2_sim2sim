# `wl_sim2sim`: 6-DoF Wheel-Legged (WL) Standalone MuJoCo + ONNX Runtime Sim2Sim Suite

独立的 Python + MuJoCo 3.5.0 + ONNX Runtime 1.20.0 跨引擎 Sim2Sim 验证工具包，用于在脱离 Isaac Lab / ROS 2 的纯物理与推理环境下对 [CountryRat/wheel-legged-vmc-isaaclab](https://github.com/CountryRat/wheel-legged-vmc-isaaclab) 训练出的 6-DoF 轮足策略进行数值对齐、共享地形评测、单变量抗扰压测与双视角演示录制。

## 模块结构

| 文件 | 功能 |
| --- | --- |
| `mjcf_builder.py` | 直接从 `wl_continuous.urdf` 生成 6-DoF 自由基 MuJoCo MJCF，支持加载 Isaac Lab Warp 网格导出的共享 `.npz` hfield 地形 |
| `controllers.py` | 纯 NumPy `float32` 200 Hz VMC（修正解析雅可比）与 Joint-PD 控制器、27D 观测 / 135D 5 帧历史构造、命名输入 ONNX Runtime 封装 |
| `verify_offline_alignment.py` | 160 帧逐帧离线对齐校验（质量、轮位、hfield `mj_ray`、观测/历史、ONNX 动作、200 Hz 限幅前后力矩） |
| `sim_runner.py` | 确定性配对初始状态与 200 Hz 物理 / 100 Hz 策略闭环仿真执行器（支持地面摩擦、动作延迟队列、定时外力侧推） |
| `run_eval.py` | Step 3 自动化评测 CLI（平地基线、12 组共享 RM 粗糙地形、单变量压力测试） |
| `make_demo_and_plots.py` | Step 3 跨引擎 200 Hz 波形图与 60s 双视角演示视频生成器 |
| `make_step4_showcase.py` | Step 4 最终版 45s 6 段双视角对比视频（修复前 → 4A 潜变量修复 → 4D 冰面摩擦 DR → `+120 N` 侧推 → 未见方块障碍）与汇总图生成器 |

## 离线数值对齐结果（Isaac Lab ↔ MuJoCo 3.5.0）

- 整机质量误差：`2.69e-7 kg`
- 默认位姿轮心位置误差：`1.01e-6 m`
- 共享 hfield `mj_ray` vs Isaac Warp 网格：`3.92e-7 m`
- 160 帧 27D 观测 & 135D 历史：`5.96e-7`
- ONNX Runtime vs PyTorch 策略输出：`1.01e-6 .. 1.55e-6`
- 200 Hz VMC / Joint-PD 6 轴输出力矩：`5.72e-6 .. 1.91e-5 Nm`

## 图示结果

### Step 4A：DreamWaQ 潜变量重采样修复同预算消融

![Step 4A Ablation](docs_assets/step4a_dreamwaq_ablation.png)

### Step 4D：单变量低摩擦 DR 冰面救活与零退化回归

![Step 4D Friction DR](docs_assets/step4d_friction_dr_summary.png)

### Step 4 综合双视角对比分镜

![Step 4 Showcase](docs_assets/step4_final_showcase_preview.jpg)

## 快速运行

```bash
cd /mnt/rl_data/wheelbipe_ros2_sim2sim

# 1. 160 帧逐帧离线对齐校验
python -m wl_sim2sim.verify_offline_alignment

# 2. Step 3 平地 / 12 组共享粗糙地形 / 单变量压力测试
python -m wl_sim2sim.run_eval --suite all

# 3. 生成 Step 4 最终版 45s 双视角对比视频与汇总图
python -m wl_sim2sim.make_step4_showcase
```

# =============================================================================
# Copyright (c) 2026 CountryRat
# SPDX-License-Identifier: BSD-3-Clause
# =============================================================================
"""Generate Step 3 cross-engine delta summary, 200Hz waveform plots, and 60s dual-view MuJoCo Demo."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from wl_sim2sim.controllers import (
    WLControlCfg,
    WLOnnxPolicy,
    build_27d_obs_np,
    compute_substep_efforts_np,
    compute_virtual_leg_state_np,
    euler_xyz_to_quat_wxyz,
    preprocess_action_targets_np,
    quat_rotate_inverse_wxyz,
    quat_wxyz_to_euler_xyz,
)
from wl_sim2sim.mjcf_builder import (
    WL_DEFAULT_JOINT_POS,
    WL_INIT_BASE_HEIGHT,
    WL_JOINT_NAMES,
    load_wl_mujoco_model,
)
from wl_sim2sim.run_eval import MODELS, TERRAIN_DIR
from wl_sim2sim.sim_runner import _base_contact_force_norm, _query_ground_z

SIM2SIM_ROOT = Path("/mnt/rl_data/wheelbipe_ros2_sim2sim")
RES_DIR = SIM2SIM_ROOT / "wl_sim2sim/results"
ART_DIR = Path("/home/megaten/.gemini/antigravity/brain/2308895f-8ac4-45dd-a688-def9b3f5f639")
ISAAC_REPLAY_DIR = Path("/mnt/rl_data/wheeled-legged_RL/logs/rsl_rl/step2_replay_audit")


def _draw_banner(img: np.ndarray, header: str, lines: list[str], alert: str | None = None) -> np.ndarray:
    frame = img.copy()
    h_box = 26 + 18 * len(lines) + (22 if alert else 0)
    overlay = frame.copy()
    cv2.rectangle(overlay, (6, 6), (min(frame.shape[1] - 6, 626), 6 + h_box), (14, 17, 24), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0.0, frame)
    cv2.putText(frame, header, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 225, 110), 1, cv2.LINE_AA)
    for i, txt in enumerate(lines):
        cv2.putText(frame, txt, (14, 43 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (238, 244, 255), 1, cv2.LINE_AA)
    if alert:
        y_a = 45 + 18 * len(lines)
        cv2.putText(frame, alert, (14, y_a), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 85, 85), 2, cv2.LINE_AA)
    return frame


def render_60s_demo() -> dict[str, Any]:
    """Render a 60.0s (6 x 10.0s) annotated side+top MuJoCo Sim2Sim Demo including failure clip."""
    manifest = json.loads((TERRAIN_DIR / "manifest.json").read_text(encoding="utf-8"))
    cfg = WLControlCfg()
    slope_meta = manifest["slope_for_wl_low_r3_c2"]
    slope_hf = TERRAIN_DIR / slope_meta["file"]

    segments = [
        {
            "idx": 1,
            "name": "HIM+VMC | Flat Straight",
            "model": "HIM+VMC",
            "terrain_label": "Flat Plane (mu=1.0)",
            "hfield": None,
            "origin": (0.0, 0.0, 0.0),
            "clearance": 0.0,
            "cmd": (0.5, 0.0, 0.15),
            "friction": 1.0,
            "delay": 0,
            "push": None,
            "duration_s": 10.0,
        },
        {
            "idx": 2,
            "name": "HIM+VMC | Shared RM Slope",
            "model": "HIM+VMC",
            "terrain_label": "Shared slope_for_wl_low (r3,c2)",
            "hfield": slope_hf,
            "origin": tuple(slope_meta["origin"]),
            "clearance": 0.02,
            "cmd": (0.5, 0.0, 0.15),
            "friction": 1.0,
            "delay": 0,
            "push": None,
            "duration_s": 10.0,
        },
        {
            "idx": 3,
            "name": "HIM+VMC | Stress: +50N Push",
            "model": "HIM+VMC",
            "terrain_label": "Shared slope (r3,c2) + 50N Y-Push @ 4.0s",
            "hfield": slope_hf,
            "origin": tuple(slope_meta["origin"]),
            "clearance": 0.02,
            "cmd": (0.5, 0.0, 0.15),
            "friction": 1.0,
            "delay": 0,
            "push": {"t_start": 4.0, "duration": 0.20, "force_xyz": [0.0, 50.0, 0.0]},
            "duration_s": 10.0,
        },
        {
            "idx": 4,
            "name": "HIM+JointPD | Shared RM Slope",
            "model": "HIM+JointPD",
            "terrain_label": "Shared slope (r3,c2) [JointPD +14.4cm high]",
            "hfield": slope_hf,
            "origin": tuple(slope_meta["origin"]),
            "clearance": 0.02,
            "cmd": (0.5, 0.0, 0.15),
            "friction": 1.0,
            "delay": 0,
            "push": None,
            "duration_s": 10.0,
        },
        {
            "idx": 5,
            "name": "DreamWaQ+VMC | Shared RM Slope",
            "model": "DreamWaQ+VMC",
            "terrain_label": "Shared slope (r3,c2) [Yaw spin drift]",
            "hfield": slope_hf,
            "origin": tuple(slope_meta["origin"]),
            "clearance": 0.02,
            "cmd": (0.5, 0.0, 0.15),
            "friction": 1.0,
            "delay": 0,
            "push": None,
            "duration_s": 10.0,
        },
        {
            "idx": 6,
            "name": "DreamWaQ+VMC | Failure Clip (+50N Push)",
            "model": "DreamWaQ+VMC",
            "terrain_label": "Shared slope (r3,c2) + 50N Y-Push @ 4.0s",
            "hfield": slope_hf,
            "origin": tuple(slope_meta["origin"]),
            "clearance": 0.02,
            "cmd": (0.5, 0.0, 0.15),
            "friction": 1.0,
            "delay": 0,
            "push": {"t_start": 4.0, "duration": 0.20, "force_xyz": [0.0, 50.0, 0.0]},
            "duration_s": 10.0,
        },
    ]

    policies = {m: WLOnnxPolicy(MODELS[m]["onnx"]) for m in MODELS}
    out_mp4 = RES_DIR / "demo_60s_side_top.mp4"
    fps = 50  # stride=2 of 100Hz
    writer = imageio.get_writer(str(out_mp4), fps=fps, codec="libx264", quality=7, macro_block_size=16)

    seg_logs = []
    global_frame = 0
    W, H = 640, 480

    for seg in segments:
        m_name = seg["model"]
        mode = MODELS[m_name]["mode"]
        pol = policies[m_name]
        model, _ = load_wl_mujoco_model(
            timestep=0.005,
            ground_friction=seg["friction"],
            hfield_npz_path=seg["hfield"],
        )
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=H, width=W)
        is_flat = seg["hfield"] is None

        base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        base_col_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "base_link_col")
        j_qpos = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in WL_JOINT_NAMES]
        j_qvel = [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in WL_JOINT_NAMES]

        x0, y0, oz = seg["origin"]
        z0 = oz + WL_INIT_BASE_HEIGHT + seg["clearance"]
        data.qpos[:] = 0.0
        data.qvel[:] = 0.0
        data.qpos[0:3] = [x0, y0, z0]
        data.qpos[3:7] = euler_xyz_to_quat_wxyz(0.0, 0.0, 0.0)
        for i, jn in enumerate(WL_JOINT_NAMES):
            data.qpos[j_qpos[i]] = WL_DEFAULT_JOINT_POS[jn]
        mujoco.mj_forward(model, data)

        cmd = np.asarray(seg["cmd"], dtype=np.float32)
        last_act = np.zeros(6, dtype=np.float32)

        def _read():
            pw = data.qpos[0:3].astype(np.float32).copy()
            qw = data.qpos[3:7].astype(np.float32).copy()
            lv = quat_rotate_inverse_wxyz(qw, data.qvel[0:3].astype(np.float32))
            av = data.qvel[3:6].astype(np.float32).copy()
            jp = np.array([data.qpos[qa] for qa in j_qpos], dtype=np.float32)
            jv = np.array([data.qvel[va] for va in j_qvel], dtype=np.float32)
            return pw, qw, lv, av, jp, jv

        pw, qw, lv, av, jp, jv = _read()
        obs_27 = build_27d_obs_np(av, qw, cmd, jp, jv, last_act, cfg)
        pol.reset_history(obs_27)

        cam_side = mujoco.MjvCamera()
        cam_side.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam_side.distance = 1.40
        cam_side.elevation = -14.0
        cam_side.azimuth = 90.0

        cam_top = mujoco.MjvCamera()
        cam_top.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam_top.distance = 2.65
        cam_top.elevation = -84.0
        cam_top.azimuth = 90.0

        failed = False
        fail_time = None
        fail_reason = "none"
        n_steps = int(round(seg["duration_s"] / 0.01))
        push = seg["push"]

        for step in range(n_steps):
            raw_a = pol.infer(obs_27)
            targets = preprocess_action_targets_np(raw_a, mode=mode, cfg=cfg)
            last_act = targets["clipped_action"]

            push_active = False
            for sub in range(2):
                t_sub = (step * 2 + sub) * 0.005
                data.xfrc_applied[base_bid, :] = 0.0
                if push is not None and push["t_start"] <= t_sub < (push["t_start"] + push["duration"]):
                    data.xfrc_applied[base_bid, :3] = push["force_xyz"]
                    push_active = True
                _, _, _, _, jp_s, jv_s = _read()
                eff, _ = compute_substep_efforts_np(jp_s, jv_s, targets, mode=mode, cfg=cfg)
                data.ctrl[:] = eff
                mujoco.mj_step(model, data)
            data.xfrc_applied[base_bid, :] = 0.0

            pw, qw, lv, av, jp, jv = _read()
            gz = _query_ground_z(model, data, pw[:2], is_flat)
            h_rel = float(pw[2]) - gz
            pg = quat_rotate_inverse_wxyz(qw, np.array([0.0, 0.0, -1.0], dtype=np.float32))
            llen, _, _, _, _, sing = compute_virtual_leg_state_np(jp, jv, cfg)

            if not failed:
                bf = _base_contact_force_norm(model, data, base_col_gid)
                if bf > 1.0:
                    failed, fail_time, fail_reason = True, (step + 1) * 0.01, "base_contact"
                elif float(pg[2]) > -0.35 or h_rel < 0.06:
                    failed, fail_time, fail_reason = True, (step + 1) * 0.01, "flipped"

            obs_27 = build_27d_obs_np(av, qw, cmd, jp, jv, last_act, cfg)
            pol.push_history(obs_27)

            if step % 2 == 0:
                t_seg = (step + 1) * 0.01
                t_tot = global_frame / float(fps)
                cam_side.lookat[:] = [float(pw[0]), float(pw[1]), float(pw[2]) + 0.05]
                cam_top.lookat[:] = [float(pw[0]), float(pw[1]), float(pw[2])]

                renderer.update_scene(data, camera=cam_side)
                img_s = renderer.render()
                renderer.update_scene(data, camera=cam_top)
                img_t = renderer.render()

                dx_now = float(pw[0]) - x0
                dy_now = float(pw[1]) - y0
                r_d, p_d, y_d = [math.degrees(v) for v in quat_wxyz_to_euler_xyz(qw)]
                alert = None
                if failed:
                    alert = f"FAILED ({fail_reason} @ {fail_time:.2f}s) - No reset"
                elif push_active:
                    alert = f"PERTURBATION ACTIVE: +50N Lateral Push (t=4.0-4.2s)"

                hud_side = [
                    f"Engine: MuJoCo {mujoco.__version__} + ORT | Seg {seg['idx']}/6 ({t_seg:4.1f}/10s, Total {t_tot:4.1f}/60s)",
                    f"Terrain: {seg['terrain_label']}",
                    f"Cmd: vx={cmd[0]:.1f} wz={cmd[1]:.1f} h={cmd[2]:.2f} | Actual: vx={lv[0]:+.2f} wz={av[2]:+.2f} h={h_rel:.3f}m",
                    f"dx={dx_now:+.2f}m dy={dy_now:+.2f}m | L0=({llen[0]:.3f},{llen[1]:.3f})m | R/P/Y={r_d:+.1f}/{p_d:+.1f}/{y_d:+.1f}d",
                ]
                hud_top = [
                    f"TOP VIEW | {seg['name']} | Total {t_tot:4.1f}/60.0s",
                    f"dx={dx_now:+.2f}m  dy={dy_now:+.2f}m  yaw={y_d:+.1f} deg  wz={av[2]:+.2f} rad/s",
                ]
                f_s = _draw_banner(img_s, f"SIDE VIEW | {seg['name']}", hud_side, alert=alert)
                f_t = _draw_banner(img_t, f"TOP VIEW | Seg {seg['idx']}/6", hud_top, alert=alert)
                writer.append_data(np.hstack([f_s, f_t]))
                global_frame += 1

        renderer.close()
        seg_logs.append(
            {
                "segment": seg["idx"],
                "name": seg["name"],
                "duration_s": seg["duration_s"],
                "failed": failed,
                "fail_time_s": fail_time,
                "fail_reason": fail_reason,
                "final_dx_m": round(float(pw[0]) - x0, 3),
            }
        )
        print(f"  [DEMO Seg {seg['idx']}/6] {seg['name']} -> failed={failed} ({fail_time}), final_dx={float(pw[0]) - x0:+.2f}m", flush=True)

    writer.close()
    meta = {"video": str(out_mp4), "total_frames": global_frame, "fps": fps, "duration_s": global_frame / float(fps), "segments": seg_logs}
    (RES_DIR / "demo_60s_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DEMO DONE] {out_mp4} ({global_frame} frames = {global_frame / fps:.1f}s @ {fps}fps)", flush=True)
    return meta


def render_waveforms_plot() -> Path:
    """Plot cross-engine waveforms (XY, vx, h_rel, roll/pitch, L0_L/R, and 200Hz joint torques)."""
    wf_dir = RES_DIR / "waveforms"
    models = [
        ("HIM_VMC", "HIM + VMC", "#1f77b4"),
        ("DreamWaQ_VMC", "DreamWaQ + VMC", "#ff7f0e"),
        ("HIM_JointPD", "HIM + JointPD", "#2ca02c"),
    ]
    mj = {k: np.load(wf_dir / f"mujoco_{k}.npz") for k, _, _ in models}
    is_d = {k: np.load(ISAAC_REPLAY_DIR / k / "telemetry.npz") for k, _, _ in models}

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), dpi=135)
    fig.suptitle(
        "Step 3 Cross-Engine Sim2Sim Waveforms (Shared slope_for_wl_low r3,c2 | cmd: vx=0.5 m/s, wz=0, h=0.15 m | Solid=MuJoCo, Dashed=Isaac)",
        fontsize=12.5,
        fontweight="bold",
    )

    # 1. XY Trajectory (distinguishes DreamWaQ circular turning from straight driving)
    ax = axes[0, 0]
    for k, lbl, col in models:
        ax.plot(mj[k]["xy_rel"][:, 0], mj[k]["xy_rel"][:, 1], color=col, lw=2.0, label=f"{lbl} (MuJoCo)")
        ax.plot(is_d[k]["xy_rel"][:, 0], is_d[k]["xy_rel"][:, 1], color=col, lw=1.3, ls="--", alpha=0.65, label=f"{lbl} (Isaac)")
    ax.axhline(0.0, color="gray", ls=":", lw=1)
    ax.set_title("XY Trajectory (MuJoCo vs Isaac)")
    ax.set_xlabel("x - x0 (m)"); ax.set_ylabel("y - y0 (m)"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7, ncol=2)

    # 2. Target vs actual vx
    ax = axes[0, 1]
    for k, lbl, col in models:
        ax.plot(mj[k]["t"], mj[k]["lin_vel_b"][:, 0], color=col, lw=1.6, label=f"{lbl} (MJ)")
        ax.plot(is_d[k]["t"], is_d[k]["lin_vel_b"][:, 0], color=col, lw=1.0, ls="--", alpha=0.55)
    ax.axhline(0.5, color="red", ls="--", lw=1.2, label="Target 0.5 m/s")
    ax.set_title("Body Forward Velocity vx(t)")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("vx (m/s)"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    # 3. Signed Ground-Relative Height h_rel(t) (proves JointPD is +14.4 cm TOO HIGH!)
    ax = axes[0, 2]
    for k, lbl, col in models:
        ax.plot(mj[k]["t"], mj[k]["h_rel"], color=col, lw=1.8, label=f"{lbl} (MJ)")
        ax.plot(is_d[k]["t"], is_d[k]["h_rel"], color=col, lw=1.1, ls="--", alpha=0.55)
    ax.axhline(0.15, color="red", ls="--", lw=1.2, label="Target 0.15 m")
    ax.set_title("Ground-Relative Height h_rel(t)")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("h_rel (m)"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    # 4. Roll & Pitch (MuJoCo)
    ax = axes[1, 0]
    for k, lbl, col in models:
        ax.plot(mj[k]["t"], mj[k]["rpy_deg"][:, 0], color=col, lw=1.3, ls="-", label=f"{lbl} roll")
        ax.plot(mj[k]["t"], mj[k]["rpy_deg"][:, 1], color=col, lw=1.3, ls="--", label=f"{lbl} pitch")
    ax.axhline(0.0, color="gray", ls=":", lw=1)
    ax.set_title("MuJoCo Roll (solid) & Pitch (dashed)")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Angle (deg)"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7, ncol=2)

    # 5. Left & Right Virtual Leg Lengths L0
    ax = axes[1, 1]
    for k, lbl, col in models:
        ax.plot(mj[k]["t"], mj[k]["L0"][:, 0], color=col, lw=1.5, ls="-", label=f"{lbl} L0_L")
        ax.plot(mj[k]["t"], mj[k]["L0"][:, 1], color=col, lw=1.2, ls=":", label=f"{lbl} L0_R")
    ax.set_title("MuJoCo Left (solid) & Right (dotted) Leg Length L0")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("L0 (m)"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7, ncol=2)

    # 6. 200 Hz Joint Torques (zoomed 2.0-4.0s window to clearly show 200 Hz substep waveform!)
    ax = axes[1, 2]
    for k, lbl, col in models:
        t2 = mj[k]["t_200hz"]
        mask = (t2 >= 2.0) & (t2 <= 5.0)
        e2 = mj[k]["efforts_200hz"][mask]
        ax.plot(t2[mask], np.abs(e2[:, 1]), color=col, lw=1.1, ls="-", alpha=0.9, label=f"{lbl} |L_knee| 200Hz")
        ax.plot(t2[mask], np.abs(e2[:, 0]), color=col, lw=0.9, ls=":", alpha=0.75, label=f"{lbl} |L_hip| 200Hz")
    ax.set_title("200 Hz Joint Torques (t=2.0..5.0s, Knee solid / Hip dotted)")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("|Torque| (Nm)"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7, ncol=2)

    plt.tight_layout()
    out_png = RES_DIR / "step3_cross_engine_waveforms.png"
    plt.savefig(out_png)
    plt.savefig(ART_DIR / "step3_cross_engine_waveforms.png")
    plt.close()
    print(f"[PLOT DONE] {out_png}", flush=True)
    return out_png


def print_cross_engine_delta_tables() -> None:
    """Load matched Isaac & MuJoCo JSONs and print exact cross-engine comparison tables."""
    mj_flat = json.loads((RES_DIR / "mujoco_flat.json").read_text(encoding="utf-8"))
    mj_rough = json.loads((RES_DIR / "mujoco_rough.json").read_text(encoding="utf-8"))
    is_dir = RES_DIR / "isaac"

    print("\n================ [CROSS-ENGINE DELTA SUMMARY] ================", flush=True)
    for m in ("HIM+VMC", "DreamWaQ+VMC", "HIM+JointPD"):
        safe = m.replace("+", "_")
        is_f = json.loads((is_dir / f"{safe}_flat.json").read_text(encoding="utf-8"))
        is_r = json.loads((is_dir / f"{safe}_rough.json").read_text(encoding="utf-8"))
        for sc in ("stand", "straight", "turn"):
            a = is_f["groups"][sc]["summary"]
            b = mj_flat[m]["scenarios"][sc]["summary"]
            print(
                f"FLAT  | {m:12s} | {sc:8s} | ISAAC surv={a['survival_str']} dx={a['net_d_cmd_m']:+.2f} vx={a['vx_rmse']:.3f} wz={a['wz_rmse']:.3f} hb={a['h_bias_m']:+.4f} hR={a['h_rmse']:.4f} sat={a['act_clip_rate']:.1%}/{a['leg_sat_rate']:.1%}/{a['whl_sat_rate']:.1%} "
                f"|| MJ surv={b['survival_str']} dx={b['net_d_cmd_m']:+.2f} vx={b['vx_rmse']:.3f} wz={b['wz_rmse']:.3f} hb={b['h_bias_m']:+.4f} hR={b['h_rmse']:.4f} sat={b['act_clip_rate']:.1%}/{b['leg_sat_rate']:.1%}/{b['whl_sat_rate']:.1%} "
                f"|| d_vx={b['vx_rmse']-a['vx_rmse']:+.3f} d_wz={b['wz_rmse']-a['wz_rmse']:+.3f} d_hR={b['h_rmse']-a['h_rmse']:+.4f}",
                flush=True,
            )
        a = is_r["overall"]
        b = mj_rough[m]["overall"]
        print(
            f"ROUGH | {m:12s} | OVERALL  | ISAAC surv={a['survival_str']} dx={a['net_d_cmd_m']:+.2f} vx={a['vx_rmse']:.3f} wz={a['wz_rmse']:.3f} hb={a['h_bias_m']:+.4f} hR={a['h_rmse']:.4f} sat={a['act_clip_rate']:.1%}/{a['leg_sat_rate']:.1%}/{a['whl_sat_rate']:.1%} "
            f"|| MJ surv={b['survival_str']} dx={b['net_d_cmd_m']:+.2f} vx={b['vx_rmse']:.3f} wz={b['wz_rmse']:.3f} hb={b['h_bias_m']:+.4f} hR={b['h_rmse']:.4f} sat={b['act_clip_rate']:.1%}/{b['leg_sat_rate']:.1%}/{b['whl_sat_rate']:.1%} "
            f"|| d_dx={b['net_d_cmd_m']-a['net_d_cmd_m']:+.2f} d_vx={b['vx_rmse']-a['vx_rmse']:+.3f} d_wz={b['wz_rmse']-a['wz_rmse']:+.3f} d_hR={b['h_rmse']-a['h_rmse']:+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    print_cross_engine_delta_tables()
    render_waveforms_plot()
    render_60s_demo()

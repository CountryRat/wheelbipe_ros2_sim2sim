# =============================================================================
# Copyright (c) 2026 CountryRat
# SPDX-License-Identifier: BSD-3-Clause
# =============================================================================
"""Standalone MuJoCo 200Hz/100Hz closed-loop runner for WL ONNX policies."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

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


@dataclass
class PairedInitState:
    """Reproducible initial condition shared between Isaac Lab and MuJoCo."""

    seed: int
    terrain_key: str  # "flat" or e.g. "slope_for_wl_low_r3_c2"
    origin: tuple[float, float, float]
    dx: float
    dy: float
    dyaw: float
    d_hip: float
    d_knee: float
    spawn_z_clearance: float
    cmd: tuple[float, float, float]  # (vx, wz, h)


def make_paired_init_state(
    *,
    seed: int,
    terrain_key: str,
    origin: tuple[float, float, float],
    cmd: tuple[float, float, float],
    spawn_z_clearance: float,
    zero_perturb: bool = False,
) -> PairedInitState:
    """Deterministic per-seed initial state matching check_wl_step2.py identically."""
    if zero_perturb:
        dx = dy = dyaw = d_hip = d_knee = 0.0
    else:
        rng = np.random.default_rng(int(seed))
        dx = float(rng.uniform(-0.25, 0.25))
        dy = float(rng.uniform(-0.25, 0.25))
        dyaw = float(rng.uniform(-0.35, 0.35))
        d_hip = float(rng.uniform(-0.06, 0.06))
        d_knee = float(rng.uniform(-0.06, 0.06))
    return PairedInitState(
        seed=int(seed),
        terrain_key=terrain_key,
        origin=(float(origin[0]), float(origin[1]), float(origin[2])),
        dx=dx,
        dy=dy,
        dyaw=dyaw,
        d_hip=d_hip,
        d_knee=d_knee,
        spawn_z_clearance=float(spawn_z_clearance),
        cmd=(float(cmd[0]), float(cmd[1]), float(cmd[2])),
    )


def _query_ground_z(model: mujoco.MjModel, data: mujoco.MjData, base_xy: np.ndarray, is_flat: bool) -> float:
    """Query exact local terrain height under base_link (matching Isaac Lab center rays)."""
    if is_flat:
        return 0.0
    geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    geomid = np.zeros(1, dtype=np.int32)
    vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    # 5-point center patch matching Isaac Lab's center_ray_ids (0, +/-0.12m)
    offsets = [(0.0, 0.0), (0.12, 0.0), (-0.12, 0.0), (0.0, 0.12), (0.0, -0.12)]
    zs = []
    for ox, oy in offsets:
        pnt = np.array([float(base_xy[0]) + ox, float(base_xy[1]) + oy, 10.0], dtype=np.float64)
        dist = mujoco.mj_ray(model, data, pnt, vec, geomgroup, 1, -1, geomid)
        if dist > 0.0:
            zs.append(10.0 - dist)
    return float(np.mean(zs)) if zs else 0.0


def _base_contact_force_norm(model: mujoco.MjModel, data: mujoco.MjData, base_col_gid: int) -> float:
    """Return max contact force norm on base_link_col."""
    max_f = 0.0
    c_force = np.zeros(6, dtype=np.float64)
    for i in range(data.ncon):
        con = data.contact[i]
        if con.geom1 == base_col_gid or con.geom2 == base_col_gid:
            mujoco.mj_contactForce(model, data, i, c_force)
            fn = float(np.linalg.norm(c_force[:3]))
            if fn > max_f:
                max_f = fn
    return max_f


def run_mujoco_rollout(
    *,
    policy: WLOnnxPolicy,
    mode: Literal["vmc", "jointpd"],
    init_state: PairedInitState,
    duration_s: float = 10.0,
    hfield_npz_path: str | Path | None = None,
    ground_friction: float = 1.0,
    action_delay_steps: int = 0,
    push_cfg: dict[str, Any] | None = None,
    record_telemetry: bool = False,
    cfg: WLControlCfg = WLControlCfg(),
) -> dict[str, Any]:
    """Run one deterministic MuJoCo rollout at 200Hz physics / 100Hz policy and return metrics (+ optional telemetry)."""
    model, _ = load_wl_mujoco_model(
        timestep=0.005,
        ground_friction=ground_friction,
        hfield_npz_path=hfield_npz_path,
    )
    data = mujoco.MjData(model)
    is_flat = hfield_npz_path is None

    # Cache IDs
    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    base_col_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "base_link_col")
    j_qpos = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in WL_JOINT_NAMES]
    j_qvel = [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in WL_JOINT_NAMES]

    # Set exact initial pose & joints
    x0 = init_state.origin[0] + init_state.dx
    y0 = init_state.origin[1] + init_state.dy
    z0 = init_state.origin[2] + WL_INIT_BASE_HEIGHT + init_state.spawn_z_clearance
    q0 = euler_xyz_to_quat_wxyz(0.0, 0.0, init_state.dyaw)

    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.qpos[0:3] = [x0, y0, z0]
    data.qpos[3:7] = q0
    def_j = [WL_DEFAULT_JOINT_POS[jn] for jn in WL_JOINT_NAMES]
    def_j[0] += init_state.d_hip
    def_j[1] += init_state.d_knee
    def_j[3] -= init_state.d_hip
    def_j[4] -= init_state.d_knee
    for i, qa in enumerate(j_qpos):
        data.qpos[qa] = def_j[i]
    mujoco.mj_forward(model, data)

    cmd = np.asarray(init_state.cmd, dtype=np.float32)
    last_clipped_act = np.zeros(6, dtype=np.float32)

    def _read_state():
        pos_w = data.qpos[0:3].astype(np.float32).copy()
        quat_w = data.qpos[3:7].astype(np.float32).copy()
        # MuJoCo freejoint qvel[0:3] is world linear velocity; qvel[3:6] is BODY angular velocity!
        lin_vel_b = quat_rotate_inverse_wxyz(quat_w, data.qvel[0:3].astype(np.float32))
        ang_vel_b = data.qvel[3:6].astype(np.float32).copy()
        jp = np.array([data.qpos[qa] for qa in j_qpos], dtype=np.float32)
        jv = np.array([data.qvel[va] for va in j_qvel], dtype=np.float32)
        return pos_w, quat_w, lin_vel_b, ang_vel_b, jp, jv

    # Initial frame obs & 5-frame history fill
    pos_w, quat_w, lin_vel_b, ang_vel_b, jp, jv = _read_state()
    obs_27 = build_27d_obs_np(ang_vel_b, quat_w, cmd, jp, jv, last_clipped_act, cfg)
    policy.reset_history(obs_27)

    # Action delay queue (FIFO of raw actions; delay=0 executes current action immediately)
    delay_k = max(int(action_delay_steps), 0)
    action_queue: list[np.ndarray] = [np.zeros(6, dtype=np.float32) for _ in range(delay_k)]

    decimation = 2
    step_dt = 0.005 * decimation
    n_steps = int(round(duration_s / step_dt))

    # Pre-allocate accumulators / optional telemetry
    p0_xy = np.array([x0, y0], dtype=np.float64)
    heading_vec = np.array([math.cos(init_state.dyaw), math.sin(init_state.dyaw)], dtype=np.float64)
    lat_vec = np.array([-math.sin(init_state.dyaw), math.cos(init_state.dyaw)], dtype=np.float64)

    first_fall_s = float(duration_s)
    failed = False
    term_reason = "none"
    valid_steps = 0

    vx_sq_sum = 0.0
    wz_sq_sum = 0.0
    h_err_sum = 0.0
    h_sq_sum = 0.0
    act_clip_steps = 0
    leg_sat_steps = 0
    whl_sat_steps = 0
    last_valid_xy = p0_xy.copy()
    path_len = 0.0
    prev_xy = p0_xy.copy()

    if record_telemetry:
        tel_t = np.zeros(n_steps, dtype=np.float32)
        tel_xy = np.zeros((n_steps, 2), dtype=np.float32)
        tel_pos_w = np.zeros((n_steps, 3), dtype=np.float32)
        tel_h_rel = np.zeros(n_steps, dtype=np.float32)
        tel_rpy_deg = np.zeros((n_steps, 3), dtype=np.float32)
        tel_lin_vel_b = np.zeros((n_steps, 3), dtype=np.float32)
        tel_ang_vel_b = np.zeros((n_steps, 3), dtype=np.float32)
        tel_L0 = np.zeros((n_steps, 2), dtype=np.float32)
        tel_efforts_100hz = np.zeros((n_steps, 6), dtype=np.float32)
        tel_efforts_200hz = np.zeros((n_steps * decimation, 6), dtype=np.float32)
        tel_t_200hz = np.zeros(n_steps * decimation, dtype=np.float32)
        tel_raw_act = np.zeros((n_steps, 6), dtype=np.float32)

    for step in range(n_steps):
        # 100 Hz policy inference
        raw_act_now = policy.infer(obs_27)
        if delay_k > 0:
            action_queue.append(raw_act_now)
            exec_raw_act = action_queue.pop(0)
        else:
            exec_raw_act = raw_act_now

        targets = preprocess_action_targets_np(exec_raw_act, mode=mode, cfg=cfg)
        last_clipped_act = targets["clipped_action"]

        # 2 x 200 Hz physics substeps (recompute VMC/JointPD on EVERY substep!)
        step_leg_sat = False
        step_whl_sat = False
        for sub in range(decimation):
            sub_idx = step * decimation + sub
            t_sub = sub_idx * 0.005
            # Optional external push disturbance
            data.xfrc_applied[base_bid, :] = 0.0
            if push_cfg is not None:
                if push_cfg["t_start"] <= t_sub < (push_cfg["t_start"] + push_cfg["duration"]):
                    data.xfrc_applied[base_bid, :3] = push_cfg["force_xyz"]

            _, _, _, _, jp_s, jv_s = _read_state()
            efforts, raw_efforts = compute_substep_efforts_np(jp_s, jv_s, targets, mode=mode, cfg=cfg)
            data.ctrl[:] = efforts
            mujoco.mj_step(model, data)

            if np.any(np.abs(raw_efforts[[0, 1, 3, 4]]) > cfg.leg_effort_limit):
                step_leg_sat = True
            if np.any(np.abs(raw_efforts[[2, 5]]) > cfg.wheel_effort_limit):
                step_whl_sat = True
            if record_telemetry:
                tel_efforts_200hz[sub_idx] = efforts
                tel_t_200hz[sub_idx] = (sub_idx + 1) * 0.005

        data.xfrc_applied[base_bid, :] = 0.0

        # Post-integration state
        pos_w, quat_w, lin_vel_b, ang_vel_b, jp, jv = _read_state()
        gz = _query_ground_z(model, data, pos_w[:2], is_flat)
        h_rel = float(pos_w[2]) - gz
        proj_grav = quat_rotate_inverse_wxyz(quat_w, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        leg_len, _, _, _, _, sing = compute_virtual_leg_state_np(jp, jv, cfg)

        # Termination checks (exact mirror of Isaac Lab env.py)
        base_f = _base_contact_force_norm(model, data, base_col_gid)
        is_base_contact = base_f > 1.0
        is_flipped = (float(proj_grav[2]) > -0.35) or (h_rel < 0.06)
        is_non_finite = (
            (not np.all(np.isfinite(pos_w)))
            or (not np.all(np.isfinite(quat_w)))
            or (not np.all(np.isfinite(jp)))
            or (not np.all(np.isfinite(jv)))
            or bool(np.any(sing))
        )
        term_now = is_base_contact or is_flipped or is_non_finite
        if term_now and not failed:
            failed = True
            first_fall_s = (step + 1) * step_dt
            if is_non_finite:
                term_reason = "non_finite"
            elif is_base_contact:
                term_reason = "base_contact"
            else:
                term_reason = "flipped"

        if record_telemetry:
            roll, pitch, yaw = quat_wxyz_to_euler_xyz(quat_w)
            tel_t[step] = (step + 1) * step_dt
            tel_pos_w[step] = pos_w
            tel_xy[step] = pos_w[:2] - p0_xy.astype(np.float32)
            tel_h_rel[step] = h_rel
            tel_rpy_deg[step] = np.degrees([roll, pitch, yaw])
            tel_lin_vel_b[step] = lin_vel_b
            tel_ang_vel_b[step] = ang_vel_b
            tel_L0[step] = leg_len
            tel_efforts_100hz[step] = efforts
            tel_raw_act[step] = exec_raw_act

        if not failed:
            valid_steps += 1
            vx_sq_sum += float((lin_vel_b[0] - cmd[0]) ** 2)
            wz_sq_sum += float((ang_vel_b[2] - cmd[1]) ** 2)
            h_err = h_rel - float(cmd[2])
            h_err_sum += h_err
            h_sq_sum += h_err * h_err
            if np.any(np.abs(exec_raw_act) > cfg.action_clip):
                act_clip_steps += 1
            if step_leg_sat:
                leg_sat_steps += 1
            if step_whl_sat:
                whl_sat_steps += 1
            cur_xy = pos_w[:2].astype(np.float64)
            path_len += float(np.linalg.norm(cur_xy - prev_xy))
            prev_xy = cur_xy
            last_valid_xy = cur_xy

        # Advance observation & history ONCE per policy step
        obs_27 = build_27d_obs_np(ang_vel_b, quat_w, cmd, jp, jv, last_clipped_act, cfg)
        policy.push_history(obs_27)

        if failed and not record_telemetry:
            break

    denom = max(valid_steps, 1)
    dp = last_valid_xy - p0_xy
    net_d_cmd = float(np.dot(dp, heading_vec))
    net_d_lat = float(np.dot(dp, lat_vec))

    result: dict[str, Any] = {
        "engine": "mujoco",
        "seed": init_state.seed,
        "terrain_key": init_state.terrain_key,
        "cmd": list(init_state.cmd),
        "survived_10s": not failed,
        "first_fall_s": round(first_fall_s, 3),
        "term_reason": term_reason,
        "valid_steps": int(valid_steps),
        "net_d_cmd_m": net_d_cmd,
        "net_d_lat_m": net_d_lat,
        "path_len_m": path_len,
        "vx_rmse": math.sqrt(vx_sq_sum / denom),
        "wz_rmse": math.sqrt(wz_sq_sum / denom),
        "h_bias_m": h_err_sum / denom,
        "h_rmse": math.sqrt(h_sq_sum / denom),
        "act_clip_rate": act_clip_steps / denom,
        "leg_sat_rate": leg_sat_steps / denom,
        "whl_sat_rate": whl_sat_steps / denom,
    }
    if record_telemetry:
        result["telemetry"] = {
            "t": tel_t,
            "xy_rel": tel_xy,
            "pos_w": tel_pos_w,
            "h_rel": tel_h_rel,
            "rpy_deg": tel_rpy_deg,
            "yaw_unwrapped_deg": np.degrees(np.unwrap(np.radians(tel_rpy_deg[:, 2]))),
            "lin_vel_b": tel_lin_vel_b,
            "ang_vel_b": tel_ang_vel_b,
            "L0": tel_L0,
            "efforts_100hz": tel_efforts_100hz,
            "efforts_200hz": tel_efforts_200hz,
            "t_200hz": tel_t_200hz,
            "raw_act": tel_raw_act,
        }
    return result

# =============================================================================
# Copyright (c) 2026 CountryRat
# SPDX-License-Identifier: BSD-3-Clause
# =============================================================================
"""Offline frame-by-frame numerical interface verification: Isaac Lab vs MuJoCo/ONNX adapter."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

from wl_sim2sim.controllers import (
    WLControlCfg,
    WLOnnxPolicy,
    build_27d_obs_np,
    compute_substep_efforts_np,
    preprocess_action_targets_np,
)
from wl_sim2sim.mjcf_builder import (
    WL_DEFAULT_JOINT_POS,
    WL_INIT_BASE_HEIGHT,
    WL_JOINT_NAMES,
    load_wl_mujoco_model,
)

OBS_FIELD_NAMES = [
    "ang_vel_x", "ang_vel_y", "ang_vel_z",
    "proj_grav_x", "proj_grav_y", "proj_grav_z",
    "cmd_vx", "cmd_wz", "cmd_h",
    "theta_L", "theta_R", "dtheta_L", "dtheta_R",
    "L0_L", "L0_R", "dL0_L", "dL0_R",
    "wpos_L", "wpos_R", "wvel_L", "wvel_R",
    "act_0", "act_1", "act_2", "act_3", "act_4", "act_5",
]

RL_LOGS_ROOT = Path("/mnt/rl_data/wheeled-legged_RL/logs/rsl_rl")
FROZEN_ONNX_MODELS = {
    "HIM+VMC": RL_LOGS_ROOT / "wheelbipe_wl_vmc_rough_him/2026-12-08_13-42-47_wl_rough_him_vmc_800/exported/policy.onnx",
    "DreamWaQ+VMC": RL_LOGS_ROOT / "wheelbipe_wl_vmc_rough_dreamwaq/2026-12-08_13-49-44_wl_rough_dreamwaq_vmc_800/exported/policy.onnx",
    "HIM+JointPD": RL_LOGS_ROOT / "wheelbipe_wl_jointpd_rough_him/2026-12-08_13-57-16_wl_rough_him_jointpd_800/exported/policy.onnx",
}


def _periodic_angle_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest angular difference on S^1 in radians."""
    d = a - b
    return np.abs(np.arctan2(np.sin(d), np.cos(d)))


def main() -> None:
    ref_dir = Path("/mnt/rl_data/wheelbipe_ros2_sim2sim/wl_sim2sim/ref_data")
    kin_ref = json.loads((ref_dir / "isaac_kinematics_ref.json").read_text(encoding="utf-8"))
    tr = np.load(ref_dir / "offline_alignment_traces.npz")
    cfg = WLControlCfg()

    report: dict = {}

    # 1. Kinematics & Mass check: Isaac Lab vs MuJoCo MJCF at default pose
    model, meta = load_wl_mujoco_model()
    data = mujoco.MjData(model)
    data.qpos[0:3] = [0.0, 0.0, WL_INIT_BASE_HEIGHT]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for jn in WL_JOINT_NAMES:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        data.qpos[model.jnt_qposadr[jid]] = WL_DEFAULT_JOINT_POS[jn]
    mujoco.mj_forward(model, data)

    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    lw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_wheel_Link")
    rw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_wheel_Link")
    lw_mj = data.xpos[lw_bid] - data.xpos[base_bid]
    rw_mj = data.xpos[rw_bid] - data.xpos[base_bid]
    lw_is = np.asarray(kin_ref["default_pose_wheel_body_rel_base_m"]["left"], dtype=np.float64)
    rw_is = np.asarray(kin_ref["default_pose_wheel_body_rel_base_m"]["right"], dtype=np.float64)
    mass_diff = abs(meta["total_mass"] - kin_ref["total_mass_kg"])
    wheel_pos_err = max(float(np.max(np.abs(lw_mj - lw_is))), float(np.max(np.abs(rw_mj - rw_is))))
    print(f"[1/4 KINEMATICS] mass_diff={mass_diff:.2e} kg | wheel_body_rel_base max_err={wheel_pos_err:.2e} m", flush=True)
    assert mass_diff < 1e-5 and wheel_pos_err < 1e-4
    report["kinematics"] = {
        "total_mass_isaac_kg": kin_ref["total_mass_kg"],
        "total_mass_mujoco_kg": meta["total_mass"],
        "mass_diff_kg": mass_diff,
        "wheel_body_rel_base_left_isaac": lw_is.tolist(),
        "wheel_body_rel_base_left_mujoco": lw_mj.tolist(),
        "wheel_body_rel_base_right_isaac": rw_is.tolist(),
        "wheel_body_rel_base_right_mujoco": rw_mj.tolist(),
        "wheel_pos_max_err_m": wheel_pos_err,
    }

    # 2. Shared terrain hfield elevation verification (MuJoCo mj_ray vs Isaac Warp z_grid)
    hf_path = ref_dir / "shared_terrains/slope_for_wl_low_r3_c2.npz"
    m_hf, meta_hf = load_wl_mujoco_model(hfield_npz_path=hf_path)
    d_hf = mujoco.MjData(m_hf)
    mujoco.mj_forward(m_hf, d_hf)
    hf_spec = meta_hf["hfield_spec"]
    z_grid = hf_spec["z_grid"]
    xs, ys = hf_spec["x_coords"], hf_spec["y_coords"]
    geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    geomid = np.zeros(1, dtype=np.int32)
    rng = np.random.default_rng(0)
    ray_errs = []
    for _ in range(200):
        ri = int(rng.integers(5, len(ys) - 5))
        ci = int(rng.integers(5, len(xs) - 5))
        px, py, z_ref = float(xs[ci]), float(ys[ri]), float(z_grid[ri, ci])
        pnt = np.array([px, py, 10.0], dtype=np.float64)
        vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        dist = mujoco.mj_ray(m_hf, d_hf, pnt, vec, geomgroup, 1, -1, geomid)
        assert dist > 0.0, f"Ray miss at ({px}, {py})"
        z_mj = 10.0 - dist
        ray_errs.append(abs(z_mj - z_ref))
    hf_max_err = float(np.max(ray_errs))
    print(f"[2/4 SHARED TERRAIN] 200-pt MuJoCo mj_ray vs Isaac Warp z_grid max_err={hf_max_err:.2e} m", flush=True)
    assert hf_max_err < 1e-3, f"Shared hfield mismatch: {hf_max_err}"
    report["shared_terrain_ray_max_err_m"] = hf_max_err

    # 3. Raw state -> 27D obs + 135D history offline replay check (including wheel +/-pi wrap)
    N = tr["policy_27"].shape[0]
    obs_errs = np.zeros((N, 27), dtype=np.float64)
    hist_errs = np.zeros(N, dtype=np.float64)
    dummy_pol = WLOnnxPolicy(FROZEN_ONNX_MODELS["HIM+VMC"])

    for t in range(N):
        obs_calc = build_27d_obs_np(
            tr["root_ang_vel_b"][t],
            tr["root_quat_w"][t],
            tr["commands"][t],
            tr["jpos"][t],
            tr["jvel"][t],
            tr["last_clipped_action"][t],
            cfg,
        )
        obs_ref = tr["policy_27"][t]
        diff = np.abs(obs_calc - obs_ref).astype(np.float64)
        # Periodic comparison for wrapped wheel angles (dims 17, 18)
        diff[17:19] = _periodic_angle_diff(obs_calc[17:19], obs_ref[17:19])
        obs_errs[t] = diff

        hist_calc = dummy_pol.reset_history(obs_calc) if t == 0 else dummy_pol.push_history(obs_calc)
        h_diff = np.abs(hist_calc - tr["policy_hist_135"][t]).reshape(5, 27)
        for fi in range(5):
            h_diff[fi, 17:19] = _periodic_angle_diff(
                hist_calc.reshape(5, 27)[fi, 17:19], tr["policy_hist_135"][t].reshape(5, 27)[fi, 17:19]
            )
        hist_errs[t] = float(np.max(h_diff))

    max_obs_idx = np.unravel_index(int(np.argmax(obs_errs)), obs_errs.shape)
    max_obs_err = float(obs_errs[max_obs_idx])
    max_obs_field = OBS_FIELD_NAMES[int(max_obs_idx[1])]
    max_hist_err = float(np.max(hist_errs))
    print(
        f"[3/4 OBS & HIST] {N} frames: max_obs_err={max_obs_err:.2e} (field={max_obs_field} @ step {max_obs_idx[0]}) | "
        f"max_hist_err={max_hist_err:.2e} | threshold=1e-4",
        flush=True,
    )
    assert max_obs_err < 1e-4 and max_hist_err < 1e-4
    report["obs_alignment"] = {
        "num_frames": int(N),
        "max_obs_err": max_obs_err,
        "max_obs_field": max_obs_field,
        "max_obs_step": int(max_obs_idx[0]),
        "max_hist_err": max_hist_err,
    }

    # 4. ONNX actions vs PyTorch actions (all 3 models) + VMC & JointPD pre/post-clip efforts
    act_report = {}
    ref_act_keys = {"HIM+VMC": "act_him_vmc", "DreamWaQ+VMC": "act_dw_vmc", "HIM+JointPD": "act_him_jpd"}
    for name, onnx_path in FROZEN_ONNX_MODELS.items():
        pol = WLOnnxPolicy(onnx_path)
        errs = []
        for t in range(N):
            a_ort = pol.infer(tr["policy_27"][t], tr["policy_hist_135"][t])
            errs.append(np.abs(a_ort - tr[ref_act_keys[name]][t]))
        errs_arr = np.asarray(errs, dtype=np.float64)
        idx = np.unravel_index(int(np.argmax(errs_arr)), errs_arr.shape)
        merr = float(errs_arr[idx])
        print(
            f"  [ONNX {name:12s}] sha256={pol.sha256[:16]}... inputs={pol.input_names} | "
            f"max_act_err={merr:.2e} (dim={idx[1]} @ step {idx[0]}) | threshold=1e-4",
            flush=True,
        )
        assert merr < 1e-4, f"{name} ONNX action mismatch: {merr}"
        act_report[name] = {
            "onnx_path": str(pol.onnx_path),
            "sha256": pol.sha256,
            "inputs": pol.input_names,
            "input_shapes": pol.input_shapes,
            "max_action_err": merr,
            "max_err_dim": int(idx[1]),
            "max_err_step": int(idx[0]),
        }
    report["onnx_actions"] = act_report

    # Efforts check: VMC and JointPD (pre-clip and post-clip, including final 10 extreme clipping stress frames)
    effort_report = {}
    for mode, raw_k, clip_k in [
        ("vmc", "vmc_raw_efforts", "vmc_efforts"),
        ("jointpd", "jpd_raw_efforts", "jpd_efforts"),
    ]:
        raw_errs = np.zeros((N, 6), dtype=np.float64)
        clip_errs = np.zeros((N, 6), dtype=np.float64)
        n_act_clipped = 0
        n_eff_clipped = 0
        for t in range(N):
            raw_a = tr["applied_action_for_effort"][t]
            if np.any(np.abs(raw_a) > cfg.action_clip):
                n_act_clipped += 1
            targets = preprocess_action_targets_np(raw_a, mode=mode, cfg=cfg)
            eff_c, raw_c = compute_substep_efforts_np(tr["substep_jpos"][t], tr["substep_jvel"][t], targets, mode=mode, cfg=cfg)
            if np.any(np.abs(raw_c - eff_c) > 1e-6):
                n_eff_clipped += 1
            raw_errs[t] = np.abs(raw_c - tr[raw_k][t])
            clip_errs[t] = np.abs(eff_c - tr[clip_k][t])
        ri = np.unravel_index(int(np.argmax(raw_errs)), raw_errs.shape)
        ci = np.unravel_index(int(np.argmax(clip_errs)), clip_errs.shape)
        r_max, c_max = float(raw_errs[ri]), float(clip_errs[ci])
        print(
            f"  [EFFORT {mode:7s}] pre_clip_max_err={r_max:.2e} Nm ({WL_JOINT_NAMES[ri[1]]} @ step {ri[0]}) | "
            f"post_clip_max_err={c_max:.2e} Nm ({WL_JOINT_NAMES[ci[1]]} @ step {ci[0]}) | "
            f"clipped_frames(act/eff)={n_act_clipped}/{n_eff_clipped} | threshold=1e-3 Nm",
            flush=True,
        )
        assert r_max < 1e-3 and c_max < 1e-3, f"{mode} effort mismatch: raw={r_max}, clip={c_max}"
        effort_report[mode] = {
            "pre_clip_max_err_nm": r_max,
            "pre_clip_max_joint": WL_JOINT_NAMES[int(ri[1])],
            "post_clip_max_err_nm": c_max,
            "post_clip_max_joint": WL_JOINT_NAMES[int(ci[1])],
            "action_clipped_frames": int(n_act_clipped),
            "effort_clipped_frames": int(n_eff_clipped),
        }
    report["efforts"] = effort_report

    out_json = ref_dir / "offline_alignment_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[4/4 DONE] ALL OFFLINE ALIGNMENT CHECKS PASSED -> {out_json}", flush=True)


if __name__ == "__main__":
    main()

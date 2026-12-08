# =============================================================================
# Copyright (c) 2026 CountryRat
# Derived from clearlab-sustech/Wheel-Legged-Gym (commit c354431, BSD-3-Clause)
# and SCUTRobotLab/wheeled-legged_RL (MIT)
# SPDX-License-Identifier: BSD-3-Clause
# =============================================================================
"""Exact NumPy/float32 WL observation builder, VMC/JointPD controllers, and ONNX Runtime policy wrapper."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort

HALF_PI: float = 0.5 * math.pi


@dataclass(frozen=True)
class WLControlCfg:
    """Frozen Step 2 WL control, observation, and limit configuration (exact mirror of env_cfg.py v3)."""

    # Geometry
    hip_offset_x: float = 0.054
    l1: float = 0.15
    l2: float = 0.25
    min_leg_len: float = 1.0e-4

    # Action & reference limits
    action_clip: float = 2.0
    action_scale_theta: float = 0.5
    action_scale_l0: float = 0.1
    action_scale_vel: float = 10.0
    l0_offset: float = 0.175
    l0_ref_range: tuple[float, float] = (0.10, 0.30)
    theta_ref_range: tuple[float, float] = (-0.65, 0.65)
    wheel_vel_ref_range: tuple[float, float] = (-25.0, 25.0)

    # VMC gains & feedforward
    feedforward_force: float = 40.0
    kp_l0: float = 900.0
    kd_l0: float = 20.0
    kp_theta: float = 50.0
    kd_theta: float = 3.0
    wheel_kd: float = 0.5

    # Joint-PD params (use_vmc=False)
    default_leg_pos: tuple[float, float, float, float] = (0.50, 0.35, -0.50, -0.35)
    leg_hard_lower: tuple[float, float, float, float] = (-0.3363, -1.0, -1.3479, -1.25)
    leg_hard_upper: tuple[float, float, float, float] = (1.3479, 1.25, 0.3363, 1.0)
    joint_pd_action_scale_hip: float = 0.6
    joint_pd_action_scale_knee: float = 0.6
    joint_pd_kp: float = 40.0
    joint_pd_kd: float = 1.5

    # Torque limits
    leg_effort_limit: float = 30.0
    wheel_effort_limit: float = 5.0

    # Observation scaling (27D)
    obs_scale_ang_vel: float = 0.25
    obs_scale_cmd_vx: float = 2.0
    obs_scale_cmd_wz: float = 0.25
    obs_scale_cmd_height: float = 5.0
    obs_scale_theta: float = 1.0
    obs_scale_dtheta: float = 0.05
    obs_scale_l0: float = 5.0
    obs_scale_dl0: float = 0.25
    obs_scale_wheel_pos: float = 1.0
    obs_scale_wheel_vel: float = 0.05
    obs_clip: float = 100.0

    # History
    num_obs_hist: int = 5


def wrap_to_pi_np(angles: np.ndarray) -> np.ndarray:
    """Wrap angles in radians to [-pi, pi] matching torch.remainder(a + pi, 2*pi) - pi."""
    a = np.asarray(angles, dtype=np.float32)
    two_pi = np.float32(2.0 * math.pi)
    pi = np.float32(math.pi)
    return np.remainder(a + pi, two_pi) - pi


def quat_rotate_inverse_wxyz(quat_wxyz: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate world-frame 3D vector into body frame using wxyz quaternion (matching Isaac Lab)."""
    q = np.asarray(quat_wxyz, dtype=np.float32)
    v = np.asarray(vec, dtype=np.float32)
    q_w = q[0]
    q_vec = q[1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = np.cross(q_vec, v) * (2.0 * q_w)
    c = q_vec * (2.0 * np.dot(q_vec, v))
    return (a - b + c).astype(np.float32)


def quat_wxyz_to_euler_xyz(quat_wxyz: np.ndarray) -> tuple[float, float, float]:
    """Convert wxyz quaternion to intrinsic XYZ (roll, pitch, yaw) radians in [-pi, pi]."""
    w, x, y, z = [float(v) for v in quat_wxyz]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.asin(max(-1.0, min(1.0, sinp)))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def euler_xyz_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert roll/pitch/yaw radians to wxyz quaternion."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.array([w, x, y, z], dtype=np.float32)


def compute_virtual_leg_state_np(
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    cfg: WLControlCfg = WLControlCfg(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (L, theta, dL, dtheta, J, singular_mask) in float32 matching vmc.py identically."""
    jp = np.asarray(joint_pos, dtype=np.float32)
    jv = np.asarray(joint_vel, dtype=np.float32)
    half_pi = np.float32(HALF_PI)

    q1 = np.array([jp[0], -jp[3]], dtype=np.float32)
    q2 = np.array([jp[1] + half_pi, -jp[4] + half_pi], dtype=np.float32)
    dq1 = np.array([jv[0], -jv[3]], dtype=np.float32)
    dq2 = np.array([jv[1], -jv[4]], dtype=np.float32)

    q12 = q1 + q2
    cos12 = np.cos(q12)
    sin12 = np.sin(q12)
    offset = np.float32(cfg.hip_offset_x)
    l1 = np.float32(cfg.l1)
    l2 = np.float32(cfg.l2)
    min_l = np.float32(cfg.min_leg_len)

    x = offset + l1 * np.cos(q1) + l2 * cos12
    y = l1 * np.sin(q1) + l2 * sin12
    leg_len = np.hypot(x, y).astype(np.float32)
    theta = (np.arctan2(y, x) - half_pi).astype(np.float32)

    singular_mask = leg_len < min_l
    l_safe = np.maximum(leg_len, min_l)
    l_sq = l_safe * l_safe

    dx_dq1 = -y
    dy_dq1 = x - offset
    dx_dq2 = -l2 * sin12
    dy_dq2 = l2 * cos12

    j00 = (x * dx_dq1 + y * dy_dq1) / l_safe
    j01 = (x * dx_dq2 + y * dy_dq2) / l_safe
    j10 = (-y * dx_dq1 + x * dy_dq1) / l_sq
    j11 = (-y * dx_dq2 + x * dy_dq2) / l_sq

    J = np.stack([np.stack([j00, j01], axis=-1), np.stack([j10, j11], axis=-1)], axis=-2).astype(np.float32)
    d_leg_len = (j00 * dq1 + j01 * dq2).astype(np.float32)
    d_theta = (j10 * dq1 + j11 * dq2).astype(np.float32)
    return leg_len, theta, d_leg_len, d_theta, J, singular_mask


def build_27d_obs_np(
    root_ang_vel_b: np.ndarray,
    root_quat_wxyz: np.ndarray,
    commands: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    last_clipped_action: np.ndarray,
    cfg: WLControlCfg = WLControlCfg(),
) -> np.ndarray:
    """Build exact 27D proprioceptive policy observation matching WheelbipeWLEnv._compute_single_policy_and_critic."""
    leg_len, theta, d_leg_len, d_theta, _, _ = compute_virtual_leg_state_np(joint_pos, joint_vel, cfg)

    ang_vel = np.asarray(root_ang_vel_b, dtype=np.float32) * np.float32(cfg.obs_scale_ang_vel)
    proj_grav = quat_rotate_inverse_wxyz(root_quat_wxyz, np.array([0.0, 0.0, -1.0], dtype=np.float32))
    cmd_scale = np.array([cfg.obs_scale_cmd_vx, cfg.obs_scale_cmd_wz, cfg.obs_scale_cmd_height], dtype=np.float32)
    cmds_scaled = np.asarray(commands, dtype=np.float32) * cmd_scale

    w_pos = wrap_to_pi_np(np.array([joint_pos[2], joint_pos[5]], dtype=np.float32)) * np.float32(cfg.obs_scale_wheel_pos)
    w_vel = np.array([joint_vel[2], joint_vel[5]], dtype=np.float32) * np.float32(cfg.obs_scale_wheel_vel)

    obs = np.concatenate(
        [
            ang_vel,  # 0:3
            proj_grav,  # 3:6
            cmds_scaled,  # 6:9
            theta * np.float32(cfg.obs_scale_theta),  # 9:11
            d_theta * np.float32(cfg.obs_scale_dtheta),  # 11:13
            leg_len * np.float32(cfg.obs_scale_l0),  # 13:15
            d_leg_len * np.float32(cfg.obs_scale_dl0),  # 15:17
            w_pos,  # 17:19
            w_vel,  # 19:21
            np.asarray(last_clipped_action, dtype=np.float32),  # 21:27
        ]
    ).astype(np.float32)
    obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(obs, -cfg.obs_clip, cfg.obs_clip).astype(np.float32)


def preprocess_action_targets_np(
    raw_action: np.ndarray,
    mode: Literal["vmc", "jointpd"],
    cfg: WLControlCfg = WLControlCfg(),
) -> dict[str, np.ndarray]:
    """Clip raw policy action to +/-action_clip and compute secondary-clamped controller targets."""
    raw = np.nan_to_num(np.asarray(raw_action, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    clipped = np.clip(raw, -cfg.action_clip, cfg.action_clip).astype(np.float32)

    wheel_vel_ref = np.array([clipped[2], clipped[5]], dtype=np.float32) * np.float32(cfg.action_scale_vel)
    wheel_vel_ref = np.clip(wheel_vel_ref, cfg.wheel_vel_ref_range[0], cfg.wheel_vel_ref_range[1]).astype(np.float32)

    out: dict[str, np.ndarray] = {
        "raw_action": raw,
        "clipped_action": clipped,
        "wheel_vel_ref": wheel_vel_ref,
    }
    if mode == "vmc":
        theta_ref = np.array([clipped[0], clipped[3]], dtype=np.float32) * np.float32(cfg.action_scale_theta)
        l0_ref = np.array([clipped[1], clipped[4]], dtype=np.float32) * np.float32(cfg.action_scale_l0) + np.float32(cfg.l0_offset)
        out["theta_ref"] = np.clip(theta_ref, cfg.theta_ref_range[0], cfg.theta_ref_range[1]).astype(np.float32)
        out["l0_ref"] = np.clip(l0_ref, cfg.l0_ref_range[0], cfg.l0_ref_range[1]).astype(np.float32)
    else:
        delta_leg = np.array(
            [
                clipped[0] * cfg.joint_pd_action_scale_hip,
                clipped[1] * cfg.joint_pd_action_scale_knee,
                -clipped[3] * cfg.joint_pd_action_scale_hip,
                -clipped[4] * cfg.joint_pd_action_scale_knee,
            ],
            dtype=np.float32,
        )
        q_def = np.asarray(cfg.default_leg_pos, dtype=np.float32)
        q_lo = np.asarray(cfg.leg_hard_lower, dtype=np.float32)
        q_hi = np.asarray(cfg.leg_hard_upper, dtype=np.float32)
        out["leg_pos_ref"] = np.clip(q_def + delta_leg, q_lo, q_hi).astype(np.float32)
    return out


def compute_substep_efforts_np(
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    targets: dict[str, np.ndarray],
    mode: Literal["vmc", "jointpd"],
    cfg: WLControlCfg = WLControlCfg(),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (clipped_efforts, raw_efforts) in canonical WL_JOINT_NAMES order at 200 Hz substep."""
    jp = np.asarray(joint_pos, dtype=np.float32)
    jv = np.asarray(joint_vel, dtype=np.float32)
    wheel_vel = np.array([jv[2], jv[5]], dtype=np.float32)
    tau_wheel = np.float32(cfg.wheel_kd) * (targets["wheel_vel_ref"] - wheel_vel)

    if mode == "vmc":
        leg_len, theta, d_leg_len, d_theta, J, _ = compute_virtual_leg_state_np(jp, jv, cfg)
        v_force = (
            np.float32(cfg.feedforward_force)
            + np.float32(cfg.kp_l0) * (targets["l0_ref"] - leg_len)
            - np.float32(cfg.kd_l0) * d_leg_len
        )
        theta_err = wrap_to_pi_np(targets["theta_ref"] - theta)
        v_torque = np.float32(cfg.kp_theta) * theta_err - np.float32(cfg.kd_theta) * d_theta

        tau1 = J[:, 0, 0] * v_force + J[:, 1, 0] * v_torque
        tau2 = J[:, 0, 1] * v_force + J[:, 1, 1] * v_torque
        raw_efforts = np.array(
            [tau1[0], tau2[0], tau_wheel[0], -tau1[1], -tau2[1], tau_wheel[1]],
            dtype=np.float32,
        )
    else:
        leg_pos = np.array([jp[0], jp[1], jp[3], jp[4]], dtype=np.float32)
        leg_vel = np.array([jv[0], jv[1], jv[3], jv[4]], dtype=np.float32)
        tau_leg = np.float32(cfg.joint_pd_kp) * (targets["leg_pos_ref"] - leg_pos) - np.float32(cfg.joint_pd_kd) * leg_vel
        raw_efforts = np.array(
            [tau_leg[0], tau_leg[1], tau_wheel[0], tau_leg[2], tau_leg[3], tau_wheel[1]],
            dtype=np.float32,
        )

    raw_efforts = np.nan_to_num(raw_efforts, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    limits = np.array(
        [
            cfg.leg_effort_limit,
            cfg.leg_effort_limit,
            cfg.wheel_effort_limit,
            cfg.leg_effort_limit,
            cfg.leg_effort_limit,
            cfg.wheel_effort_limit,
        ],
        dtype=np.float32,
    )
    efforts = np.clip(raw_efforts, -limits, limits).astype(np.float32)
    return efforts, raw_efforts


class WLOnnxPolicy:
    """ONNX Runtime wrapper binding inputs strictly by name with 5-frame history management."""

    def __init__(self, onnx_path: str | Path, num_hist: int = 5):
        self.onnx_path = Path(onnx_path).resolve()
        self.sha256 = hashlib.sha256(self.onnx_path.read_bytes()).hexdigest()
        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.input_shapes = {i.name: i.shape for i in self.session.get_inputs()}
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.num_hist = int(num_hist)
        self._hist = np.zeros((self.num_hist, 27), dtype=np.float32)

    def reset_history(self, first_obs_27: np.ndarray) -> np.ndarray:
        """Initialize all 5 history frames with frame 0 (oldest -> newest)."""
        f0 = np.asarray(first_obs_27, dtype=np.float32).reshape(27)
        self._hist[:] = f0[None, :]
        return self.policy_hist_flat()

    def push_history(self, obs_27: np.ndarray) -> np.ndarray:
        """Advance history by exactly one policy step (oldest -> newest; last 27 == obs_27)."""
        f = np.asarray(obs_27, dtype=np.float32).reshape(27)
        self._hist[:-1] = self._hist[1:]
        self._hist[-1] = f
        return self.policy_hist_flat()

    def policy_hist_flat(self) -> np.ndarray:
        return self._hist.reshape(-1).copy()

    def infer(self, obs_27: np.ndarray, policy_hist_135: np.ndarray | None = None) -> np.ndarray:
        """Run deterministic ONNX inference binding inputs strictly by tensor name."""
        obs_arr = np.asarray(obs_27, dtype=np.float32).reshape(1, 27)
        hist_arr = (
            self._hist.reshape(1, -1).astype(np.float32)
            if policy_hist_135 is None
            else np.asarray(policy_hist_135, dtype=np.float32).reshape(1, -1)
        )
        feed: dict[str, np.ndarray] = {}
        for name in self.input_names:
            if name == "policy":
                feed[name] = obs_arr
            elif name == "policy_hist":
                feed[name] = hist_arr
            else:
                raise KeyError(f"Unexpected ONNX input name '{name}' in {self.onnx_path}")
        out = self.session.run(self.output_names, feed)[0]
        return np.asarray(out, dtype=np.float32).reshape(6)

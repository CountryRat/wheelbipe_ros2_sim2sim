# =============================================================================
# Copyright (c) 2026 CountryRat
# SPDX-License-Identifier: BSD-3-Clause
# =============================================================================
"""Automated MuJoCo Sim2Sim evaluation CLI for Step 3 (flat, shared-rough, stress, waveforms)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort

from wl_sim2sim.controllers import WLControlCfg, WLOnnxPolicy
from wl_sim2sim.sim_runner import make_paired_init_state, run_mujoco_rollout

RL_ROOT = Path("/mnt/rl_data/wheeled-legged_RL")
SIM2SIM_ROOT = Path("/mnt/rl_data/wheelbipe_ros2_sim2sim")
REF_DIR = SIM2SIM_ROOT / "wl_sim2sim/ref_data"
TERRAIN_DIR = REF_DIR / "shared_terrains"

MODELS: dict[str, dict[str, Any]] = {
    "HIM+VMC": {
        "mode": "vmc",
        "onnx": RL_ROOT / "logs/rsl_rl/wheelbipe_wl_vmc_rough_him/2026-12-08_13-42-47_wl_rough_him_vmc_800/exported/policy.onnx",
        "ckpt": RL_ROOT / "logs/rsl_rl/wheelbipe_wl_vmc_rough_him/2026-12-08_13-42-47_wl_rough_him_vmc_800/model_799.pt",
        "isaac_task_flat": "Robotics-Wheelbipe-WL-VMC-Flat-HIM-v0",
        "isaac_task_rough": "Robotics-Wheelbipe-WL-VMC-Rough-HIM-v0",
    },
    "DreamWaQ+VMC": {
        "mode": "vmc",
        "onnx": RL_ROOT / "logs/rsl_rl/wheelbipe_wl_vmc_rough_dreamwaq/2026-12-08_13-49-44_wl_rough_dreamwaq_vmc_800/exported/policy.onnx",
        "ckpt": RL_ROOT / "logs/rsl_rl/wheelbipe_wl_vmc_rough_dreamwaq/2026-12-08_13-49-44_wl_rough_dreamwaq_vmc_800/model_799.pt",
        "isaac_task_flat": "Robotics-Wheelbipe-WL-VMC-Flat-DreamWaQ-v0",
        "isaac_task_rough": "Robotics-Wheelbipe-WL-VMC-Rough-DreamWaQ-v0",
    },
    "HIM+JointPD": {
        "mode": "jointpd",
        "onnx": RL_ROOT / "logs/rsl_rl/wheelbipe_wl_jointpd_rough_him/2026-12-08_13-57-16_wl_rough_him_jointpd_800/exported/policy.onnx",
        "ckpt": RL_ROOT / "logs/rsl_rl/wheelbipe_wl_jointpd_rough_him/2026-12-08_13-57-16_wl_rough_him_jointpd_800/model_799.pt",
        "isaac_task_flat": "Robotics-Wheelbipe-WL-JointPD-Rough-HIM-v0",
        "isaac_task_rough": "Robotics-Wheelbipe-WL-JointPD-Rough-HIM-v0",
    },
}

FLAT_SCENARIOS = [
    ("stand", (0.0, 0.0, 0.15)),
    ("straight", (0.5, 0.0, 0.15)),
    ("turn", (0.3, 0.8, 0.15)),
]

ROUGH_GROUPS = [
    ("plane_for_wl", [(1, 0), (3, 1), (5, 0)], (0.5, 0.0, 0.15)),
    ("slope_for_wl_low", [(1, 2), (3, 3), (5, 2)], (0.5, 0.0, 0.15)),
    ("inv_slope_for_wl_low", [(1, 4), (3, 5), (5, 4)], (0.5, 0.0, 0.15)),
    ("random_uniform_for_wl", [(1, 6), (3, 7), (5, 6)], (0.5, 0.0, 0.15)),
]


def _git_rev(repo: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def aggregate_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(trials)
    surv = sum(1 for t in trials if t["survived_10s"])
    return {
        "n_trials": n,
        "survived": surv,
        "survival_str": f"{surv}/{n}",
        "first_fall_s_mean": float(np.mean([t["first_fall_s"] for t in trials])),
        "first_fall_s_min": float(np.min([t["first_fall_s"] for t in trials])),
        "first_fall_list": [t["first_fall_s"] for t in trials],
        "term_reasons": [t["term_reason"] for t in trials if t["term_reason"] != "none"],
        "net_d_cmd_m": float(np.mean([t["net_d_cmd_m"] for t in trials])),
        "net_d_lat_abs_m": float(np.mean([abs(t["net_d_lat_m"]) for t in trials])),
        "vx_rmse": float(np.mean([t["vx_rmse"] for t in trials])),
        "wz_rmse": float(np.mean([t["wz_rmse"] for t in trials])),
        "h_bias_m": float(np.mean([t["h_bias_m"] for t in trials])),
        "h_rmse": float(np.mean([t["h_rmse"] for t in trials])),
        "act_clip_rate": float(np.mean([t["act_clip_rate"] for t in trials])),
        "leg_sat_rate": float(np.mean([t["leg_sat_rate"] for t in trials])),
        "whl_sat_rate": float(np.mean([t["whl_sat_rate"] for t in trials])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="WL Step 3 MuJoCo Sim2Sim automated benchmark.")
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=["flat", "rough", "stress", "waveform", "all"],
    )
    parser.add_argument("--models", type=str, nargs="+", default=list(MODELS.keys()))
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--duration_s", type=float, default=10.0)
    parser.add_argument("--out_dir", type=str, default=str(SIM2SIM_ROOT / "wl_sim2sim/results"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((TERRAIN_DIR / "manifest.json").read_text(encoding="utf-8"))
    cfg = WLControlCfg()

    policies = {m: WLOnnxPolicy(MODELS[m]["onnx"]) for m in args.models}
    provenance = {
        "mujoco_version": mujoco.__version__,
        "onnxruntime_version": ort.__version__,
        "rl_repo_commit": _git_rev(RL_ROOT),
        "sim2sim_repo_commit": _git_rev(SIM2SIM_ROOT),
        "seeds": args.seeds,
        "duration_s": args.duration_s,
        "models": {
            m: {
                "mode": MODELS[m]["mode"],
                "onnx_path": str(policies[m].onnx_path),
                "sha256": policies[m].sha256,
                "inputs": policies[m].input_names,
                "input_shapes": policies[m].input_shapes,
            }
            for m in args.models
        },
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    # 1. FLAT BASELINE SUITE
    if args.suite in ("flat", "all"):
        print("\n================ [MUJOCO FLAT BASELINE] ================", flush=True)
        flat_res: dict[str, Any] = {}
        for m in args.models:
            mode = MODELS[m]["mode"]
            pol = policies[m]
            m_res: dict[str, Any] = {"scenarios": {}}
            all_trials = []
            for sc_name, cmd in FLAT_SCENARIOS:
                trials = []
                for sd in args.seeds:
                    init = make_paired_init_state(
                        seed=sd,
                        terrain_key="flat",
                        origin=(0.0, 0.0, 0.0),
                        cmd=cmd,
                        spawn_z_clearance=0.0,
                    )
                    tr = run_mujoco_rollout(
                        policy=pol,
                        mode=mode,
                        init_state=init,
                        duration_s=args.duration_s,
                        hfield_npz_path=None,
                        ground_friction=1.0,
                        cfg=cfg,
                    )
                    trials.append(tr)
                agg = aggregate_trials(trials)
                m_res["scenarios"][sc_name] = {"summary": agg, "trials": trials}
                all_trials.extend(trials)
                print(
                    f"  [{m:12s} | flat/{sc_name:8s}] surv={agg['survival_str']} (fall_min={agg['first_fall_s_min']:.2f}s) | "
                    f"dx={agg['net_d_cmd_m']:+.2f}m | vx={agg['vx_rmse']:.3f} | wz={agg['wz_rmse']:.3f} | "
                    f"h_bias={agg['h_bias_m']:+.4f}m (RMSE={agg['h_rmse']:.4f}m) | "
                    f"sat(act/leg/whl)={agg['act_clip_rate']:.1%}/{agg['leg_sat_rate']:.1%}/{agg['whl_sat_rate']:.1%}",
                    flush=True,
                )
            m_res["overall"] = aggregate_trials(all_trials)
            flat_res[m] = m_res
        (out_dir / "mujoco_flat.json").write_text(json.dumps(flat_res, indent=2), encoding="utf-8")

    # 2. SHARED ROUGH BASELINE SUITE
    if args.suite in ("rough", "all"):
        print("\n================ [MUJOCO SHARED ROUGH BASELINE] ================", flush=True)
        rough_res: dict[str, Any] = {}
        for m in args.models:
            mode = MODELS[m]["mode"]
            pol = policies[m]
            m_res = {"terrains": {}}
            all_trials = []
            for tname, rc_list, cmd in ROUGH_GROUPS:
                trials = []
                for s_i, sd in enumerate(args.seeds):
                    r, c = rc_list[s_i % len(rc_list)]
                    tkey = f"{tname}_r{r}_c{c}"
                    meta_t = manifest[tkey]
                    hf_path = TERRAIN_DIR / meta_t["file"]
                    init = make_paired_init_state(
                        seed=sd,
                        terrain_key=tkey,
                        origin=tuple(meta_t["origin"]),
                        cmd=cmd,
                        spawn_z_clearance=0.02,
                    )
                    tr = run_mujoco_rollout(
                        policy=pol,
                        mode=mode,
                        init_state=init,
                        duration_s=args.duration_s,
                        hfield_npz_path=hf_path,
                        ground_friction=1.0,
                        cfg=cfg,
                    )
                    trials.append(tr)
                agg = aggregate_trials(trials)
                m_res["terrains"][tname] = {"summary": agg, "trials": trials}
                all_trials.extend(trials)
                print(
                    f"  [{m:12s} | {tname:21s}] surv={agg['survival_str']} (fall_min={agg['first_fall_s_min']:.2f}s) | "
                    f"dx={agg['net_d_cmd_m']:+.2f}m | vx={agg['vx_rmse']:.3f} | wz={agg['wz_rmse']:.3f} | "
                    f"h_bias={agg['h_bias_m']:+.4f}m (RMSE={agg['h_rmse']:.4f}m) | "
                    f"sat(act/leg/whl)={agg['act_clip_rate']:.1%}/{agg['leg_sat_rate']:.1%}/{agg['whl_sat_rate']:.1%}",
                    flush=True,
                )
            ov = aggregate_trials(all_trials)
            m_res["overall"] = ov
            print(
                f"  >>> [{m:12s} | ROUGH OVERALL (12)] surv={ov['survival_str']} | dx={ov['net_d_cmd_m']:+.2f}m | "
                f"vx={ov['vx_rmse']:.3f} | wz={ov['wz_rmse']:.3f} | h_bias={ov['h_bias_m']:+.4f}m (RMSE={ov['h_rmse']:.4f}m) | "
                f"sat(act/leg/whl)={ov['act_clip_rate']:.1%}/{ov['leg_sat_rate']:.1%}/{ov['whl_sat_rate']:.1%}",
                flush=True,
            )
            rough_res[m] = m_res
        (out_dir / "mujoco_rough.json").write_text(json.dumps(rough_res, indent=2), encoding="utf-8")

    # 3. SINGLE-VARIABLE STRESS TESTS (on shared slope_for_wl_low_r3_c2, 3 seeds, cmd=(0.5, 0.0, 0.15))
    if args.suite in ("stress", "all"):
        print("\n================ [MUJOCO SINGLE-VARIABLE STRESS TESTS (slope_r3_c2)] ================", flush=True)
        tkey = "slope_for_wl_low_r3_c2"
        meta_t = manifest[tkey]
        hf_path = TERRAIN_DIR / meta_t["file"]
        stress_cases = [
            ("nominal_mu1.0", {"ground_friction": 1.0, "action_delay_steps": 0, "push_cfg": None}),
            ("friction_low_0.4", {"ground_friction": 0.4, "action_delay_steps": 0, "push_cfg": None}),
            ("friction_high_1.5", {"ground_friction": 1.5, "action_delay_steps": 0, "push_cfg": None}),
            ("action_delay_10ms", {"ground_friction": 1.0, "action_delay_steps": 1, "push_cfg": None}),
            (
                "lateral_push_30N_0.2s",
                {
                    "ground_friction": 1.0,
                    "action_delay_steps": 0,
                    "push_cfg": {"t_start": 4.0, "duration": 0.20, "force_xyz": [0.0, 30.0, 0.0]},
                },
            ),
            (
                "lateral_push_50N_0.2s",
                {
                    "ground_friction": 1.0,
                    "action_delay_steps": 0,
                    "push_cfg": {"t_start": 4.0, "duration": 0.20, "force_xyz": [0.0, 50.0, 0.0]},
                },
            ),
        ]
        stress_res: dict[str, Any] = {}
        for m in args.models:
            mode = MODELS[m]["mode"]
            pol = policies[m]
            stress_res[m] = {}
            for cname, kwargs in stress_cases:
                trials = []
                for sd in args.seeds:
                    init = make_paired_init_state(
                        seed=sd,
                        terrain_key=tkey,
                        origin=tuple(meta_t["origin"]),
                        cmd=(0.5, 0.0, 0.15),
                        spawn_z_clearance=0.02,
                    )
                    tr = run_mujoco_rollout(
                        policy=pol,
                        mode=mode,
                        init_state=init,
                        duration_s=args.duration_s,
                        hfield_npz_path=hf_path,
                        cfg=cfg,
                        **kwargs,
                    )
                    trials.append(tr)
                agg = aggregate_trials(trials)
                stress_res[m][cname] = {"params": kwargs, "summary": agg, "trials": trials}
                print(
                    f"  [{m:12s} | {cname:21s}] surv={agg['survival_str']} (fall_min={agg['first_fall_s_min']:.2f}s {agg['term_reasons']}) | "
                    f"dx={agg['net_d_cmd_m']:+.2f}m | vx={agg['vx_rmse']:.3f} | wz={agg['wz_rmse']:.3f} | "
                    f"h_bias={agg['h_bias_m']:+.4f}m | sat(act/leg/whl)={agg['act_clip_rate']:.1%}/{agg['leg_sat_rate']:.1%}/{agg['whl_sat_rate']:.1%}",
                    flush=True,
                )
        (out_dir / "mujoco_stress.json").write_text(json.dumps(stress_res, indent=2), encoding="utf-8")

    # 4. PAIRED SINGLE-TILE WAVEFORM RECORDING (slope_for_wl_low_r3_c2, zero_perturb, 200Hz torques)
    if args.suite in ("waveform", "all"):
        print("\n================ [MUJOCO WAVEFORM TELEMETRY (slope_r3_c2)] ================", flush=True)
        tkey = "slope_for_wl_low_r3_c2"
        meta_t = manifest[tkey]
        hf_path = TERRAIN_DIR / meta_t["file"]
        wf_dir = out_dir / "waveforms"
        wf_dir.mkdir(parents=True, exist_ok=True)
        wf_summary = {}
        for m in args.models:
            mode = MODELS[m]["mode"]
            pol = policies[m]
            init = make_paired_init_state(
                seed=0,
                terrain_key=tkey,
                origin=tuple(meta_t["origin"]),
                cmd=(0.5, 0.0, 0.15),
                spawn_z_clearance=0.02,
                zero_perturb=True,
            )
            res = run_mujoco_rollout(
                policy=pol,
                mode=mode,
                init_state=init,
                duration_s=args.duration_s,
                hfield_npz_path=hf_path,
                ground_friction=1.0,
                record_telemetry=True,
                cfg=cfg,
            )
            tel = res.pop("telemetry")
            safe_name = m.replace("+", "_")
            np.savez(wf_dir / f"mujoco_{safe_name}.npz", **tel)
            wf_summary[m] = res
            print(
                f"  [WAVEFORM {m:12s}] surv={res['survived_10s']} (fall={res['first_fall_s']:.2f}s {res['term_reason']}) | "
                f"dx={res['net_d_cmd_m']:+.3f}m | dy={res['net_d_lat_m']:+.3f}m | "
                f"vx_rmse={res['vx_rmse']:.3f} | wz_rmse={res['wz_rmse']:.3f} | "
                f"h_bias={res['h_bias_m']:+.4f}m (RMSE={res['h_rmse']:.4f}m)",
                flush=True,
            )
        (wf_dir / "mujoco_waveform_summary.json").write_text(json.dumps(wf_summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

# =============================================================================
# Copyright (c) 2026 CountryRat
# Derived from clearlab-sustech/Wheel-Legged-Gym (commit c354431, BSD-3-Clause)
# and SCUTRobotLab/wheeled-legged_RL (MIT)
# SPDX-License-Identifier: BSD-3-Clause
# =============================================================================
"""Generate and verify a floating-base MuJoCo MJCF directly from WL's URDF."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

DEFAULT_WL_SOURCE_DIR = Path(
    os.environ.get("WL_ASSET_SOURCE_DIR", "/mnt/rl_data/Wheel-Legged-Gym/resources/robots/wl")
)

WL_JOINT_NAMES: tuple[str, ...] = (
    "lf0_Joint",
    "lf1_Joint",
    "l_wheel_Joint",
    "rf0_Joint",
    "rf1_Joint",
    "r_wheel_Joint",
)

WL_DEFAULT_JOINT_POS: dict[str, float] = {
    "lf0_Joint": 0.50,
    "lf1_Joint": 0.35,
    "l_wheel_Joint": 0.0,
    "rf0_Joint": -0.50,
    "rf1_Joint": -0.35,
    "r_wheel_Joint": 0.0,
}

WL_INIT_BASE_HEIGHT: float = 0.178
WL_WHEEL_RADIUS: float = 0.0675
WL_WHEEL_LENGTH: float = 0.025


def _parse_floats(s: str) -> list[float]:
    return [float(x) for x in s.strip().split()]


def _fmt(vals: list[float] | tuple[float, ...]) -> str:
    return " ".join(f"{v:.8g}" for v in vals)


def parse_wl_urdf(urdf_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Parse links and joints from wl.urdf without altering inertial/kinematic numbers."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    links: dict[str, dict[str, Any]] = {}
    joints: dict[str, dict[str, Any]] = {}

    for link_el in root.findall("link"):
        name = link_el.attrib["name"]
        iner = link_el.find("inertial")
        org = iner.find("origin")
        mass_val = float(iner.find("mass").attrib["value"])
        in_el = iner.find("inertia")
        com = _parse_floats(org.attrib.get("xyz", "0 0 0"))
        # MuJoCo fullinertia order: ixx iyy izz ixy ixz iyz
        fullinertia = [
            float(in_el.attrib["ixx"]),
            float(in_el.attrib["iyy"]),
            float(in_el.attrib["izz"]),
            float(in_el.attrib["ixy"]),
            float(in_el.attrib["ixz"]),
            float(in_el.attrib["iyz"]),
        ]
        vis = link_el.find("visual")
        vis_mesh = vis.find("geometry/mesh").attrib["filename"] if vis is not None else None
        col = link_el.find("collision")
        col_info: dict[str, Any] = {}
        if col is not None:
            c_org = col.find("origin")
            col_info["xyz"] = _parse_floats(c_org.attrib.get("xyz", "0 0 0")) if c_org is not None else [0.0, 0.0, 0.0]
            col_info["rpy"] = _parse_floats(c_org.attrib.get("rpy", "0 0 0")) if c_org is not None else [0.0, 0.0, 0.0]
            cyl = col.find("geometry/cylinder")
            msh = col.find("geometry/mesh")
            if cyl is not None:
                col_info["type"] = "cylinder"
                col_info["radius"] = float(cyl.attrib["radius"])
                col_info["length"] = float(cyl.attrib["length"])
            elif msh is not None:
                col_info["type"] = "mesh"
                col_info["filename"] = msh.attrib["filename"]
        links[name] = {
            "mass": mass_val,
            "com": com,
            "fullinertia": fullinertia,
            "visual_mesh": vis_mesh,
            "collision": col_info,
        }

    for j_el in root.findall("joint"):
        name = j_el.attrib["name"]
        org = j_el.find("origin")
        axis = j_el.find("axis")
        lim = j_el.find("limit")
        is_wheel = "wheel" in name
        joints[name] = {
            "parent": j_el.find("parent").attrib["link"],
            "child": j_el.find("child").attrib["link"],
            "xyz": _parse_floats(org.attrib.get("xyz", "0 0 0")),
            "rpy": _parse_floats(org.attrib.get("rpy", "0 0 0")),
            "axis": _parse_floats(axis.attrib.get("xyz", "0 0 1")),
            "limited": (not is_wheel) and (lim is not None and "lower" in lim.attrib and "upper" in lim.attrib),
            "lower": float(lim.attrib["lower"]) if (not is_wheel and lim is not None and "lower" in lim.attrib) else None,
            "upper": float(lim.attrib["upper"]) if (not is_wheel and lim is not None and "upper" in lim.attrib) else None,
            "effort": float(lim.attrib["effort"]) if (lim is not None and "effort" in lim.attrib) else (5.0 if is_wheel else 30.0),
        }
    return links, joints


def build_wl_mjcf_xml(
    *,
    wl_source_dir: Path = DEFAULT_WL_SOURCE_DIR,
    timestep: float = 0.005,
    ground_friction: float = 1.0,
    hfield_spec: dict[str, Any] | None = None,
) -> str:
    """Build floating-base WL MJCF XML string with optional shared rough hfield terrain.

    Collision conventions matching Isaac Lab (self_collision=False):
        - Terrain geom: contype=1, conaffinity=2
        - Robot collision geoms: contype=2, conaffinity=1
        - Robot visual meshes: contype=0, conaffinity=0 (group=1)
    """
    urdf_path = wl_source_dir / "urdf" / "wl.urdf"
    mesh_dir = (wl_source_dir / "meshes").resolve()
    links, joints = parse_wl_urdf(urdf_path)

    # Map parent -> child joints
    children_of: dict[str, list[str]] = {}
    for jname, jinfo in joints.items():
        children_of.setdefault(jinfo["parent"], []).append(jname)

    def _emit_body(link_name: str, joint_name: str | None, indent: str) -> list[str]:
        lk = links[link_name]
        lines: list[str] = []
        if joint_name is None:
            lines.append(f'{indent}<body name="{link_name}" pos="0 0 {WL_INIT_BASE_HEIGHT:.6f}">')
            lines.append(f'{indent}  <freejoint name="root"/>')
        else:
            ji = joints[joint_name]
            lines.append(
                f'{indent}<body name="{link_name}" pos="{_fmt(ji["xyz"])}" euler="{_fmt(ji["rpy"])}">'
            )
            lim_str = (
                f'limited="true" range="{ji["lower"]:.6f} {ji["upper"]:.6f}"'
                if ji["limited"]
                else 'limited="false"'
            )
            lines.append(
                f'{indent}  <joint name="{joint_name}" type="hinge" axis="{_fmt(ji["axis"])}" '
                f'{lim_str} damping="0" frictionloss="0" armature="0"/>'
            )

        lines.append(
            f'{indent}  <inertial pos="{_fmt(lk["com"])}" mass="{lk["mass"]:.8g}" '
            f'fullinertia="{_fmt(lk["fullinertia"])}"/>'
        )
        # Visual mesh (non-colliding)
        if lk["visual_mesh"]:
            mname = Path(lk["visual_mesh"]).stem
            mat = "wheel_mat" if "wheel" in link_name else ("base_mat" if link_name == "base_link" else "leg_mat")
            lines.append(
                f'{indent}  <geom name="{link_name}_vis" type="mesh" mesh="{mname}" '
                f'contype="0" conaffinity="0" group="1" material="{mat}"/>'
            )
        # Collision geom (robot vs terrain only: contype=2, conaffinity=1)
        col = lk["collision"]
        if col.get("type") == "cylinder":
            half_len = 0.5 * col["length"]
            lines.append(
                f'{indent}  <geom name="{link_name}_col" type="cylinder" pos="{_fmt(col["xyz"])}" '
                f'size="{col["radius"]:.6f} {half_len:.6f}" contype="2" conaffinity="1" group="3" '
                f'condim="3" friction="{ground_friction:.4f} 0.005 0.0001" '
                f'solref="0.02 1.0" solimp="0.9 0.95 0.001"/>'
            )
        elif col.get("type") == "mesh":
            mname = Path(col["filename"]).stem
            lines.append(
                f'{indent}  <geom name="{link_name}_col" type="mesh" mesh="{mname}" '
                f'contype="2" conaffinity="1" group="3" condim="3" '
                f'friction="{ground_friction:.4f} 0.005 0.0001" '
                f'solref="0.02 1.0" solimp="0.9 0.95 0.001"/>'
            )

        for cj in children_of.get(link_name, []):
            lines.extend(_emit_body(joints[cj]["child"], cj, indent + "  "))
        lines.append(f"{indent}</body>")
        return lines

    mesh_assets = []
    for lname, lk in links.items():
        if lk["visual_mesh"]:
            mfile = Path(lk["visual_mesh"]).name
            mname = Path(mfile).stem
            mesh_assets.append(f'    <mesh name="{mname}" file="{(mesh_dir / mfile).as_posix()}"/>')

    hfield_asset = ""
    if hfield_spec is not None:
        nrows = int(hfield_spec["nrow"])
        ncols = int(hfield_spec["ncol"])
        rx = float(hfield_spec["radius_x"])
        ry = float(hfield_spec["radius_y"])
        z_span = max(float(hfield_spec["z_span"]), 1e-4)
        base_z = float(hfield_spec["base_depth"])
        hfield_asset = (
            f'    <hfield name="shared_rough_hf" nrow="{nrows}" ncol="{ncols}" '
            f'size="{rx:.6f} {ry:.6f} {z_span:.6f} {base_z:.6f}"/>'
        )
        cx, cy, zmin = float(hfield_spec["center_x"]), float(hfield_spec["center_y"]), float(hfield_spec["z_min"])
        ground_geom = (
            f'    <geom name="ground" type="hfield" hfield="shared_rough_hf" '
            f'pos="{cx:.6f} {cy:.6f} {zmin:.6f}" contype="1" conaffinity="2" condim="3" '
            f'friction="{ground_friction:.4f} 0.005 0.0001" '
            f'solref="0.02 1.0" solimp="0.9 0.95 0.001" material="terrain_mat"/>'
        )
    else:
        ground_geom = (
            f'    <geom name="ground" type="plane" pos="0 0 0" size="80 80 0.1" '
            f'contype="1" conaffinity="2" condim="3" '
            f'friction="{ground_friction:.4f} 0.005 0.0001" '
            f'solref="0.02 1.0" solimp="0.9 0.95 0.001" material="grid_mat"/>'
        )

    body_lines = _emit_body("base_link", None, "    ")
    actuator_lines = []
    for jname in WL_JOINT_NAMES:
        lim = 5.0 if "wheel" in jname else 30.0
        actuator_lines.append(
            f'    <motor name="{jname}_motor" joint="{jname}" gear="1" ctrllimited="true" ctrlrange="{-lim:.1f} {lim:.1f}"/>'
        )

    xml_lines = [
        '<mujoco model="wl_floating">',
        '  <compiler angle="radian" eulerseq="xyz" autolimits="true"/>',
        f'  <option timestep="{timestep:.6f}" gravity="0 0 -9.81" integrator="implicitfast" solver="Newton" iterations="50" tolerance="1e-8"/>',
        '  <visual>',
        '    <global offwidth="1280" offheight="720"/>',
        '    <headlight diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.35" specular="0.15 0.15 0.15"/>',
        '  </visual>',
        '  <asset>',
        '    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.24 0.27 0.31" rgb2="0.30 0.34 0.39" width="512" height="512"/>',
        '    <material name="grid_mat" texture="grid_tex" texrepeat="40 40" texuniform="true" reflectance="0.05"/>',
        '    <texture name="terrain_tex" type="2d" builtin="checker" rgb1="0.28 0.33 0.29" rgb2="0.34 0.40 0.35" width="512" height="512"/>',
        '    <material name="terrain_mat" texture="terrain_tex" texrepeat="24 24" texuniform="true" reflectance="0.02"/>',
        '    <material name="base_mat" rgba="0.86 0.88 0.94 1.0"/>',
        '    <material name="leg_mat" rgba="0.65 0.72 0.84 1.0"/>',
        '    <material name="wheel_mat" rgba="0.20 0.22 0.26 1.0"/>',
        *mesh_assets,
        *([] if not hfield_asset else [hfield_asset]),
        '  </asset>',
        '  <worldbody>',
        '    <light pos="0 0 8" dir="0 0 -1" directional="true" diffuse="0.85 0.85 0.85"/>',
        ground_geom,
        *body_lines,
        '  </worldbody>',
        '  <actuator>',
        *actuator_lines,
        '  </actuator>',
        '</mujoco>',
    ]
    return "\n".join(xml_lines) + "\n"


def load_wl_mujoco_model(
    *,
    wl_source_dir: Path = DEFAULT_WL_SOURCE_DIR,
    timestep: float = 0.005,
    ground_friction: float = 1.0,
    hfield_npz_path: str | Path | None = None,
    save_xml_path: str | Path | None = None,
) -> tuple[mujoco.MjModel, dict[str, Any]]:
    """Build and load an MjModel for WL (flat or shared rough hfield)."""
    hfield_spec = None
    hfield_data = None
    if hfield_npz_path is not None:
        npz = np.load(hfield_npz_path, allow_pickle=True)
        z_grid = np.asarray(npz["z_grid"], dtype=np.float32)  # shape (nrow, ncol): row=y ascending, col=x ascending
        z_min = float(np.min(z_grid))
        z_max = float(np.max(z_grid))
        z_span = max(z_max - z_min, 1e-4)
        hfield_data = np.clip((z_grid - z_min) / z_span, 0.0, 1.0).astype(np.float32)
        hfield_spec = {
            "nrow": int(z_grid.shape[0]),
            "ncol": int(z_grid.shape[1]),
            "radius_x": float(npz["radius_x"]),
            "radius_y": float(npz["radius_y"]),
            "center_x": float(npz["center_x"]),
            "center_y": float(npz["center_y"]),
            "z_min": z_min,
            "z_max": z_max,
            "z_span": z_span,
            "base_depth": 0.5,
            "z_grid": z_grid,
            "x_coords": np.asarray(npz["x_coords"], dtype=np.float32),
            "y_coords": np.asarray(npz["y_coords"], dtype=np.float32),
        }

    xml_str = build_wl_mjcf_xml(
        wl_source_dir=wl_source_dir,
        timestep=timestep,
        ground_friction=ground_friction,
        hfield_spec=hfield_spec,
    )
    if save_xml_path is not None:
        Path(save_xml_path).parent.mkdir(parents=True, exist_ok=True)
        Path(save_xml_path).write_text(xml_str, encoding="utf-8")

    model = mujoco.MjModel.from_xml_string(xml_str)
    if hfield_data is not None:
        model.hfield_data[:] = hfield_data.reshape(-1)
        mujoco.mj_setConst(model, mujoco.MjData(model))

    meta = {
        "timestep": float(model.opt.timestep),
        "total_mass": float(np.sum(model.body_mass)),
        "ground_friction": float(ground_friction),
        "hfield_spec": hfield_spec,
    }
    return model, meta

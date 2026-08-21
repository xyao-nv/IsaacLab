# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Benchmark primitive drop settlement in a bin with Newton MJWarp.

The benchmark drops primitives onto a maple-colored plane representing the
70 cm by 100 cm tabletop in the Arena drop experiment. A four-wall bin keeps
rolling objects on the drop surface. The benchmark uses a 5 cm sphere and
cuboid plus bottle-sized capsule and cylinder primitives. The bottle primitives
approximate Arena's scaled ketchup bottle at 5 cm wide and 18 cm tall. Each
body has a mass of 0.1 kg. Four experiments mirror the Arena layouts:

1. Drop two primitives with lateral separation and no initial contact.
2. Drop two primitives as one contact pair.
3. Drop ten primitives with no initial contact.
4. Drop ten primitives as one connected contact pile.

.. code-block:: bash

    uv run --extra isaacsim python scripts/benchmarks/benchmark_newton_primitive_drop.py \
        --experiment all --num_envs 1 --viz newton_gl \
        --screenshot_dir newton_primitive_drop_screenshots

"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from isaaclab.app import add_launcher_args, launch_simulation

if TYPE_CHECKING:
    import torch

    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.physics import PhysicsCfg

_PRIMITIVE_TYPES = {
    "sphere": "sphere",
    "box": "box",
    "capsule": "capsule",
    "cylinder": "cylinder",
    "sphere_2": "sphere",
    "box_2": "box",
    "capsule_2": "capsule",
    "cylinder_2": "cylinder",
    "sphere_3": "sphere",
    "box_3": "box",
}
_PRIMITIVE_NAMES = tuple(_PRIMITIVE_TYPES)
_TWO_PRIMITIVE_NAMES = ("sphere", "cylinder")
_PRIMITIVE_MASS_KG = 0.1
_LINEAR_DAMPING = 0.05
_ANGULAR_DAMPING = 0.005
_STATIC_FRICTION = 0.8
_DYNAMIC_FRICTION = 0.6
_DETERMINISTIC_MODE = "run_to_run"
_DEFAULT_DROP_HEIGHT_M = 0.02
_SPHERE_DIAMETER_M = 0.05
_BOX_SIZE_M = 0.05
_BOTTLE_DIAMETER_M = 0.05
_BOTTLE_HEIGHT_M = 0.18
_CAPSULE_CYLINDER_HEIGHT_M = _BOTTLE_HEIGHT_M - _BOTTLE_DIAMETER_M
_ARENA_KETCHUP_BOTTLE_SCALED_SIZE_XYZ_M = (0.0346945584, 0.0516110420, 0.1783293664)
_ARENA_TABLETOP_SIZE_XY_M = (0.7, 1.0)
_MAPLE_COLOR_RGB = (0.73, 0.52, 0.30)
_BIN_INNER_SIZE_XY_M = (0.4, 0.4)
_BIN_WALL_THICKNESS_M = 0.02
_BIN_WALL_HEIGHT_M = 0.10
_BIN_WALL_COLOR_RGB = (0.58, 0.38, 0.20)
_BOX_TILT_RAD = math.radians(20.0)
_CYLINDER_TILT_RAD = math.radians(-25.0)
_PARKED_Z_M = -10.0
_VIEWER_LOOKAT = (0.0, 0.0, 0.08)
_VIEWER_EYE = (0.45, -0.45, 0.65)


def _x_axis_quaternion(angle_rad: float) -> tuple[float, float, float, float]:
    """Return an XYZW quaternion for an X-axis rotation [rad]."""
    return (math.sin(angle_rad / 2.0), 0.0, 0.0, math.cos(angle_rad / 2.0))


def _y_axis_quaternion(angle_rad: float) -> tuple[float, float, float, float]:
    """Return an XYZW quaternion for a Y-axis rotation [rad]."""
    return (0.0, math.sin(angle_rad / 2.0), 0.0, math.cos(angle_rad / 2.0))


@dataclass(frozen=True)
class PrimitiveSpec:
    """Physical and visual properties for one drop primitive.

    Attributes:
        size_xyz_m: Unrotated axis-aligned bounding size [m].
        contact_radius_m: Horizontal contact radius [m].
        color_rgb: Diffuse RGB color.
    """

    size_xyz_m: tuple[float, float, float]
    contact_radius_m: float
    color_rgb: tuple[float, float, float]


@dataclass(frozen=True)
class DropLayout:
    """Initial primitive positions for one drop experiment.

    Attributes:
        name: Stable experiment name.
        description: Human-readable experiment description.
        positions_xyz_m: Primitive root positions [m] keyed by name.
        rotations_xyzw: Primitive XYZW orientations keyed by name.
        active_primitive_names: Primitive instances active in the experiment.
        initial_contact_pairs: Primitive pairs that begin in contact.
    """

    name: str
    description: str
    positions_xyz_m: dict[str, tuple[float, float, float]]
    rotations_xyzw: dict[str, tuple[float, float, float, float]]
    active_primitive_names: tuple[str, ...]
    initial_contact_pairs: tuple[tuple[str, str], ...]


_PRIMITIVE_SPECS = {
    "sphere": PrimitiveSpec(
        size_xyz_m=(_SPHERE_DIAMETER_M,) * 3,
        contact_radius_m=_SPHERE_DIAMETER_M / 2.0,
        color_rgb=(0.4, 0.4, 0.8),
    ),
    "box": PrimitiveSpec(
        size_xyz_m=(_BOX_SIZE_M,) * 3,
        contact_radius_m=_BOX_SIZE_M / 2.0,
        color_rgb=(0.4, 0.8, 0.4),
    ),
    "capsule": PrimitiveSpec(
        size_xyz_m=(_BOTTLE_DIAMETER_M, _BOTTLE_DIAMETER_M, _BOTTLE_HEIGHT_M),
        contact_radius_m=_BOTTLE_DIAMETER_M / 2.0,
        color_rgb=(0.8, 0.4, 0.4),
    ),
    "cylinder": PrimitiveSpec(
        size_xyz_m=(_BOTTLE_DIAMETER_M, _BOTTLE_DIAMETER_M, _BOTTLE_HEIGHT_M),
        contact_radius_m=_BOTTLE_DIAMETER_M / 2.0,
        color_rgb=(0.8, 0.8, 0.4),
    ),
}


def _primitive_spec(name: str) -> PrimitiveSpec:
    """Return the shape specification for a primitive instance."""
    return _PRIMITIVE_SPECS[_PRIMITIVE_TYPES[name]]


def _initial_vertical_half_extent(name: str, tilt_rad: float) -> float:
    """Return a primitive's vertical half-extent at an X-axis tilt [rad]."""
    primitive_type = _PRIMITIVE_TYPES[name]
    if primitive_type == "sphere":
        return _SPHERE_DIAMETER_M / 2.0
    if primitive_type == "box":
        return (_BOX_SIZE_M / 2.0) * (abs(math.cos(tilt_rad)) + abs(math.sin(tilt_rad)))
    if primitive_type == "capsule":
        return (_BOTTLE_DIAMETER_M / 2.0) + (_CAPSULE_CYLINDER_HEIGHT_M / 2.0) * abs(math.cos(tilt_rad))
    return (_BOTTLE_HEIGHT_M / 2.0) * abs(math.cos(tilt_rad)) + (_BOTTLE_DIAMETER_M / 2.0) * abs(math.sin(tilt_rad))


def _parked_position(name: str) -> tuple[float, float, float]:
    """Return an isolated below-surface position for an inactive primitive."""
    index = _PRIMITIVE_NAMES.index(name)
    return (0.08 * (index - len(_PRIMITIVE_NAMES) / 2.0), 0.0, _PARKED_Z_M)


def make_drop_layout(experiment: int, drop_height_m: float) -> DropLayout:
    """Create one primitive drop layout.

    Args:
        experiment: Experiment number: 1 (two separate), 2 (two in contact),
            3 (ten separate), or 4 (ten in contact).
        drop_height_m: Initial clearance beneath each primitive [m].

    Returns:
        The selected initial primitive layout.

    Raises:
        ValueError: If ``experiment`` is not 1, 2, 3, or 4.
    """

    def position(name: str, x: float, y: float, tilt_rad: float) -> tuple[float, float, float]:
        return (x, y, drop_height_m + _initial_vertical_half_extent(name, tilt_rad))

    if experiment == 1:
        return DropLayout(
            name="two_primitives_separate",
            description="A sphere and bottle-sized cylinder dropped separately with no initial contact.",
            positions_xyz_m={
                "sphere": position("sphere", -0.12, 0.0, 0.0),
                "cylinder": position("cylinder", 0.12, 0.0, _CYLINDER_TILT_RAD),
            },
            rotations_xyzw={
                "sphere": (0.0, 0.0, 0.0, 1.0),
                "cylinder": _x_axis_quaternion(_CYLINDER_TILT_RAD),
            },
            active_primitive_names=_TWO_PRIMITIVE_NAMES,
            initial_contact_pairs=(),
        )
    if experiment == 2:
        contact_distance = _primitive_spec("sphere").contact_radius_m + _primitive_spec("cylinder").contact_radius_m
        half_contact_distance = contact_distance / 2.0
        return DropLayout(
            name="two_primitives_contact",
            description="A sphere and bottle-sized cylinder dropped as one contact pair.",
            positions_xyz_m={
                "sphere": position("sphere", -half_contact_distance, 0.0, 0.0),
                "cylinder": position("cylinder", half_contact_distance, 0.0, 0.0),
            },
            rotations_xyzw={name: (0.0, 0.0, 0.0, 1.0) for name in _TWO_PRIMITIVE_NAMES},
            active_primitive_names=_TWO_PRIMITIVE_NAMES,
            initial_contact_pairs=(("sphere", "cylinder"),),
        )
    if experiment == 3:
        return DropLayout(
            name="ten_primitives_separate",
            description="Ten primitives dropped separately with no initial contact.",
            positions_xyz_m={
                "sphere": position("sphere", -0.12, -0.10, 0.0),
                "box": position("box", -0.04, -0.10, _BOX_TILT_RAD),
                "capsule": position("capsule", 0.04, -0.10, 0.0),
                "cylinder": position("cylinder", 0.12, -0.10, 0.0),
                "sphere_2": position("sphere_2", -0.12, 0.0, 0.0),
                "box_2": position("box_2", -0.04, 0.0, -_BOX_TILT_RAD),
                "capsule_2": position("capsule_2", 0.04, 0.0, 0.0),
                "cylinder_2": position("cylinder_2", 0.12, 0.0, 0.0),
                "sphere_3": position("sphere_3", -0.04, 0.10, 0.0),
                "box_3": position("box_3", 0.04, 0.10, _BOX_TILT_RAD),
            },
            rotations_xyzw={
                "sphere": (0.0, 0.0, 0.0, 1.0),
                "box": _x_axis_quaternion(_BOX_TILT_RAD),
                "capsule": (0.0, 0.0, 0.0, 1.0),
                "cylinder": (0.0, 0.0, 0.0, 1.0),
                "sphere_2": (0.0, 0.0, 0.0, 1.0),
                "box_2": _x_axis_quaternion(-_BOX_TILT_RAD),
                "capsule_2": (0.0, 0.0, 0.0, 1.0),
                "cylinder_2": (0.0, 0.0, 0.0, 1.0),
                "sphere_3": (0.0, 0.0, 0.0, 1.0),
                "box_3": _y_axis_quaternion(_BOX_TILT_RAD),
            },
            active_primitive_names=_PRIMITIVE_NAMES,
            initial_contact_pairs=(),
        )
    if experiment == 4:
        rotations = {name: (0.0, 0.0, 0.0, 1.0) for name in _PRIMITIVE_NAMES}
        rotations["cylinder_2"] = _y_axis_quaternion(math.pi / 2.0)
        columns = (
            (-0.06, ("box", "sphere", "capsule")),
            (0.0, ("cylinder", "box_2", "sphere_2")),
            (0.06, ("capsule_2", "box_3", "sphere_3")),
        )
        positions = {}
        support_top_z_m = None
        for column_x_m, column_names in columns:
            bottom_z_m = drop_height_m
            for name in column_names:
                height_m = _primitive_spec(name).size_xyz_m[2]
                positions[name] = (column_x_m, 0.0, bottom_z_m + height_m / 2.0)
                bottom_z_m += height_m
            if support_top_z_m is None:
                support_top_z_m = bottom_z_m
            else:
                assert math.isclose(bottom_z_m, support_top_z_m)
        assert support_top_z_m is not None
        positions["cylinder_2"] = (0.0, 0.0, support_top_z_m + _BOTTLE_DIAMETER_M / 2.0)
        return DropLayout(
            name="ten_primitives_contact_pile",
            description="Ten primitives dropped as three contact stacks joined by a horizontal cylinder.",
            positions_xyz_m=positions,
            rotations_xyzw=rotations,
            active_primitive_names=_PRIMITIVE_NAMES,
            initial_contact_pairs=(
                ("box", "sphere"),
                ("sphere", "capsule"),
                ("cylinder", "box_2"),
                ("box_2", "sphere_2"),
                ("capsule_2", "box_3"),
                ("box_3", "sphere_3"),
                ("capsule", "cylinder_2"),
                ("sphere_2", "cylinder_2"),
                ("sphere_3", "cylinder_2"),
            ),
        )
    raise ValueError(f"experiment must be 1, 2, 3, or 4, got {experiment}")


def parse_args() -> argparse.Namespace:
    """Parse benchmark and application-launch arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        choices=("1", "2", "3", "4", "all"),
        default="all",
        help="Drop layout: 1=two separate, 2=two in contact, 3=ten separate, 4=ten in contact, all=every layout.",
    )
    parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel environments.")
    parser.add_argument("--runs", type=int, default=3, help="Number of reset-and-drop trials per experiment.")
    parser.add_argument("--steps", type=int, default=600, help="Physics steps per drop trial.")
    parser.add_argument("--seed", type=int, default=42, help="Seed applied at every reset.")
    parser.add_argument(
        "--drop_height_m",
        type=float,
        default=_DEFAULT_DROP_HEIGHT_M,
        help="Initial clearance beneath each primitive [m].",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    parser.add_argument(
        "--screenshot_dir",
        type=Path,
        default=Path("newton_primitive_drop_screenshots"),
        help="Directory for initial and settled Newton GL screenshots.",
    )
    parser.add_argument(
        "--no_screenshots",
        action="store_true",
        help="Disable initial and settled screenshots.",
    )
    add_launcher_args(parser)
    parser.set_defaults(visualizer=["newton_gl"])
    args = parser.parse_args()

    if args.num_envs < 1:
        parser.error("--num_envs must be at least 1")
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.drop_height_m <= 0.0:
        parser.error("--drop_height_m must be greater than zero")
    if args.output is not None:
        args.output = args.output.expanduser().resolve()
    if args.no_screenshots:
        args.screenshot_dir = None
    else:
        if args.visualizer is None or "newton_gl" not in args.visualizer:
            parser.error("screenshots require --viz newton_gl; pass --no_screenshots to disable capture")
        args.screenshot_dir = args.screenshot_dir.expanduser().resolve()
    return args


def reset_primitive_pose(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    primitive_name: str,
) -> None:
    """Reset one primitive to the selected drop layout."""
    import torch

    if env_ids is None:
        return

    layout = make_drop_layout(int(env.cfg.experiment), env.cfg.drop_height_m)
    position = layout.positions_xyz_m.get(primitive_name, _parked_position(primitive_name))
    rotation = layout.rotations_xyzw.get(primitive_name, (0.0, 0.0, 0.0, 1.0))
    root_pose = torch.tensor(
        [(*position, *rotation)] * len(env_ids),
        device=env.device,
        dtype=torch.float32,
    )
    root_pose[:, :3] += env.scene.env_origins[env_ids]
    root_velocity = torch.zeros((len(env_ids), 6), device=env.device, dtype=torch.float32)
    asset = env.scene[asset_cfg.name]
    asset.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
    asset.write_root_velocity_to_sim_index(root_velocity=root_velocity, env_ids=env_ids)


def root_pose_in_env_frame(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return root pose [m] and XYZW orientation in each environment frame."""
    root_pose = env.scene[asset_cfg.name].data.root_pose_w.torch.clone()
    root_pose[:, :3] -= env.scene.env_origins
    return root_pose


def root_velocity(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return world-frame linear [m/s] and angular [rad/s] root velocity."""
    import torch

    asset = env.scene[asset_cfg.name]
    return torch.cat((asset.data.root_lin_vel_w.torch, asset.data.root_ang_vel_w.torch), dim=-1).clone()


def build_env_cfg(args: argparse.Namespace, physics_cfg: PhysicsCfg) -> ManagerBasedEnvCfg:
    """Build the passive manager-based primitive drop environment configuration."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.envs import ManagerBasedEnvCfg
    from isaaclab.managers import EventTermCfg as EventTerm
    from isaaclab.managers import ObservationGroupCfg as ObsGroup
    from isaaclab.managers import ObservationTermCfg as ObsTerm
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils.configclass import configclass
    from isaaclab.visualizers import VisualizerCfg

    default_layout = make_drop_layout(1, args.drop_height_m)
    rigid_props = sim_utils.RigidBodyPropertiesCfg(
        disable_gravity=False,
        linear_damping=_LINEAR_DAMPING,
        angular_damping=_ANGULAR_DAMPING,
    )
    collision_props = sim_utils.CollisionPropertiesCfg(collision_enabled=True)
    mass_props = sim_utils.MassPropertiesCfg(mass=_PRIMITIVE_MASS_KG)

    def physics_material_cfg() -> sim_utils.RigidBodyMaterialCfg:
        return sim_utils.RigidBodyMaterialCfg(
            static_friction=_STATIC_FRICTION,
            dynamic_friction=_DYNAMIC_FRICTION,
            restitution=0.0,
        )

    def bin_wall_cfg(
        name: str,
        size_xyz_m: tuple[float, float, float],
        pos_xyz_m: tuple[float, float, float],
    ) -> AssetBaseCfg:
        return AssetBaseCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}",
            spawn=sim_utils.CuboidCfg(
                size=size_xyz_m,
                collision_props=collision_props,
                physics_material=physics_material_cfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=_BIN_WALL_COLOR_RGB),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=pos_xyz_m),
        )

    def primitive_cfg(name: str) -> RigidObjectCfg:
        primitive_type = _PRIMITIVE_TYPES[name]
        spec = _primitive_spec(name)
        if primitive_type == "sphere":
            spawn = sim_utils.SphereCfg(radius=_SPHERE_DIAMETER_M / 2.0)
        elif primitive_type == "box":
            spawn = sim_utils.CuboidCfg(size=(_BOX_SIZE_M,) * 3)
        elif primitive_type == "capsule":
            spawn = sim_utils.CapsuleCfg(
                radius=_BOTTLE_DIAMETER_M / 2.0,
                height=_CAPSULE_CYLINDER_HEIGHT_M,
                axis="Z",
            )
        else:
            spawn = sim_utils.CylinderCfg(
                radius=_BOTTLE_DIAMETER_M / 2.0,
                height=_BOTTLE_HEIGHT_M,
                axis="Z",
            )
        spawn.rigid_props = rigid_props
        spawn.collision_props = collision_props
        spawn.mass_props = mass_props
        spawn.physics_material = physics_material_cfg()
        spawn.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=spec.color_rgb)
        return RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}",
            spawn=spawn,
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=default_layout.positions_xyz_m.get(name, _parked_position(name)),
                rot=default_layout.rotations_xyzw.get(name, (0.0, 0.0, 0.0, 1.0)),
            ),
        )

    @configclass
    class PrimitiveDropSceneCfg(InteractiveSceneCfg):
        """Maple tabletop, containing bin, and ten dynamic primitive rigid objects."""

        maple_tabletop = AssetBaseCfg(
            prim_path="/World/MapleTabletop",
            spawn=sim_utils.GroundPlaneCfg(
                color=_MAPLE_COLOR_RGB,
            ),
        )
        bin_wall_x_positive = bin_wall_cfg(
            "BinWallXPositive",
            (
                _BIN_WALL_THICKNESS_M,
                _BIN_INNER_SIZE_XY_M[1] + 2.0 * _BIN_WALL_THICKNESS_M,
                _BIN_WALL_HEIGHT_M,
            ),
            (
                (_BIN_INNER_SIZE_XY_M[0] + _BIN_WALL_THICKNESS_M) / 2.0,
                0.0,
                _BIN_WALL_HEIGHT_M / 2.0,
            ),
        )
        bin_wall_x_negative = bin_wall_cfg(
            "BinWallXNegative",
            (
                _BIN_WALL_THICKNESS_M,
                _BIN_INNER_SIZE_XY_M[1] + 2.0 * _BIN_WALL_THICKNESS_M,
                _BIN_WALL_HEIGHT_M,
            ),
            (
                -(_BIN_INNER_SIZE_XY_M[0] + _BIN_WALL_THICKNESS_M) / 2.0,
                0.0,
                _BIN_WALL_HEIGHT_M / 2.0,
            ),
        )
        bin_wall_y_positive = bin_wall_cfg(
            "BinWallYPositive",
            (
                _BIN_INNER_SIZE_XY_M[0] + 2.0 * _BIN_WALL_THICKNESS_M,
                _BIN_WALL_THICKNESS_M,
                _BIN_WALL_HEIGHT_M,
            ),
            (
                0.0,
                (_BIN_INNER_SIZE_XY_M[1] + _BIN_WALL_THICKNESS_M) / 2.0,
                _BIN_WALL_HEIGHT_M / 2.0,
            ),
        )
        bin_wall_y_negative = bin_wall_cfg(
            "BinWallYNegative",
            (
                _BIN_INNER_SIZE_XY_M[0] + 2.0 * _BIN_WALL_THICKNESS_M,
                _BIN_WALL_THICKNESS_M,
                _BIN_WALL_HEIGHT_M,
            ),
            (
                0.0,
                -(_BIN_INNER_SIZE_XY_M[1] + _BIN_WALL_THICKNESS_M) / 2.0,
                _BIN_WALL_HEIGHT_M / 2.0,
            ),
        )
        sphere = primitive_cfg("sphere")
        box = primitive_cfg("box")
        capsule = primitive_cfg("capsule")
        cylinder = primitive_cfg("cylinder")
        sphere_2 = primitive_cfg("sphere_2")
        box_2 = primitive_cfg("box_2")
        capsule_2 = primitive_cfg("capsule_2")
        cylinder_2 = primitive_cfg("cylinder_2")
        sphere_3 = primitive_cfg("sphere_3")
        box_3 = primitive_cfg("box_3")
        light = AssetBaseCfg(
            prim_path="/World/DomeLight",
            spawn=sim_utils.DomeLightCfg(color=(0.8, 0.8, 0.8), intensity=2500.0),
        )

    @configclass
    class ActionsCfg:
        """Empty action space for passive drop physics."""

        pass

    @configclass
    class ObservationsCfg:
        """Primitive root pose and velocity observations."""

        @configclass
        class PolicyCfg(ObsGroup):
            sphere_pose = ObsTerm(func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("sphere")})
            sphere_velocity = ObsTerm(func=root_velocity, params={"asset_cfg": SceneEntityCfg("sphere")})
            box_pose = ObsTerm(func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("box")})
            box_velocity = ObsTerm(func=root_velocity, params={"asset_cfg": SceneEntityCfg("box")})
            capsule_pose = ObsTerm(func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("capsule")})
            capsule_velocity = ObsTerm(func=root_velocity, params={"asset_cfg": SceneEntityCfg("capsule")})
            cylinder_pose = ObsTerm(func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("cylinder")})
            cylinder_velocity = ObsTerm(func=root_velocity, params={"asset_cfg": SceneEntityCfg("cylinder")})
            sphere_2_pose = ObsTerm(func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("sphere_2")})
            sphere_2_velocity = ObsTerm(func=root_velocity, params={"asset_cfg": SceneEntityCfg("sphere_2")})
            box_2_pose = ObsTerm(func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("box_2")})
            box_2_velocity = ObsTerm(func=root_velocity, params={"asset_cfg": SceneEntityCfg("box_2")})
            capsule_2_pose = ObsTerm(func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("capsule_2")})
            capsule_2_velocity = ObsTerm(func=root_velocity, params={"asset_cfg": SceneEntityCfg("capsule_2")})
            cylinder_2_pose = ObsTerm(func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("cylinder_2")})
            cylinder_2_velocity = ObsTerm(func=root_velocity, params={"asset_cfg": SceneEntityCfg("cylinder_2")})
            sphere_3_pose = ObsTerm(func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("sphere_3")})
            sphere_3_velocity = ObsTerm(func=root_velocity, params={"asset_cfg": SceneEntityCfg("sphere_3")})
            box_3_pose = ObsTerm(func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("box_3")})
            box_3_velocity = ObsTerm(func=root_velocity, params={"asset_cfg": SceneEntityCfg("box_3")})

            def __post_init__(self) -> None:
                self.enable_corruption = False
                self.concatenate_terms = False

        policy: PolicyCfg = PolicyCfg()

    @configclass
    class EventsCfg:
        """Deterministic primitive reset events."""

        reset_sphere = EventTerm(
            func=reset_primitive_pose,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("sphere"), "primitive_name": "sphere"},
        )
        reset_box = EventTerm(
            func=reset_primitive_pose,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("box"), "primitive_name": "box"},
        )
        reset_capsule = EventTerm(
            func=reset_primitive_pose,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("capsule"), "primitive_name": "capsule"},
        )
        reset_cylinder = EventTerm(
            func=reset_primitive_pose,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("cylinder"), "primitive_name": "cylinder"},
        )
        reset_sphere_2 = EventTerm(
            func=reset_primitive_pose,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("sphere_2"), "primitive_name": "sphere_2"},
        )
        reset_box_2 = EventTerm(
            func=reset_primitive_pose,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("box_2"), "primitive_name": "box_2"},
        )
        reset_capsule_2 = EventTerm(
            func=reset_primitive_pose,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("capsule_2"), "primitive_name": "capsule_2"},
        )
        reset_cylinder_2 = EventTerm(
            func=reset_primitive_pose,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("cylinder_2"), "primitive_name": "cylinder_2"},
        )
        reset_sphere_3 = EventTerm(
            func=reset_primitive_pose,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("sphere_3"), "primitive_name": "sphere_3"},
        )
        reset_box_3 = EventTerm(
            func=reset_primitive_pose,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("box_3"), "primitive_name": "box_3"},
        )

    @configclass
    class PrimitiveDropEnvCfg(ManagerBasedEnvCfg):
        """Passive Newton primitive drop-settlement environment configuration."""

        scene: PrimitiveDropSceneCfg = PrimitiveDropSceneCfg(
            num_envs=args.num_envs,
            env_spacing=0.4,
            replicate_physics=True,
        )
        observations: ObservationsCfg = ObservationsCfg()
        actions: ActionsCfg = ActionsCfg()
        events: EventsCfg = EventsCfg()
        experiment: str = "1" if args.experiment == "all" else args.experiment
        drop_height_m: float = args.drop_height_m

        def __post_init__(self) -> None:
            self.seed = args.seed
            self.decimation = 1
            self.sim.dt = 1.0 / 120.0
            self.sim.device = args.device
            self.sim.render_interval = 1
            self.sim.default_visualizer_cfg = VisualizerCfg(
                eye=_VIEWER_EYE,
                lookat=_VIEWER_LOOKAT,
                focal_length=18.0,
            )
            self.sim.physics = physics_cfg

    return PrimitiveDropEnvCfg()


def capture_state(env: ManagerBasedEnv, primitive_names: tuple[str, ...]) -> list[dict[str, Any]]:
    """Capture JSON-ready final primitive states for every environment."""
    import torch

    poses = {}
    velocities = {}
    for name in primitive_names:
        asset = env.scene[name]
        pose = asset.data.root_pose_w.torch.clone()
        pose[:, :3] -= env.scene.env_origins
        poses[name] = pose
        velocities[name] = torch.cat(
            (asset.data.root_lin_vel_w.torch, asset.data.root_ang_vel_w.torch),
            dim=-1,
        ).clone()

    states = []
    for env_id in range(env.num_envs):
        objects = {}
        for name in primitive_names:
            velocity = velocities[name][env_id]
            objects[name] = {
                "pose_xyz_xyzw": poses[name][env_id].cpu().tolist(),
                "velocity_xyz_rpy": velocity.cpu().tolist(),
                "linear_speed_m_s": float(torch.linalg.vector_norm(velocity[:3]).item()),
                "angular_speed_rad_s": float(torch.linalg.vector_norm(velocity[3:]).item()),
            }
        states.append({"env_id": env_id, "objects": objects})
    return states


def capture_newton_gl_screenshot(env: ManagerBasedEnv, screenshot_path: Path) -> Path:
    """Capture the current Newton GL viewer framebuffer to a PNG file."""
    from PIL import Image

    visualizer = next(
        (
            candidate
            for candidate in env.sim.visualizers
            if getattr(candidate.cfg, "visualizer_type", None) == "newton_gl"
        ),
        None,
    )
    if visualizer is None:
        raise RuntimeError("Cannot capture a screenshot because the Newton GL visualizer is not active.")

    env.sim.set_camera_view(eye=_VIEWER_EYE, target=_VIEWER_LOOKAT)
    env.sim.render()
    frame = None
    for _ in range(3):
        # Refresh the Newton state and drain buffered GL frames after resets and long step loops.
        visualizer.step(0.0)
        frame = visualizer.render_rgb_array()
    assert frame is not None
    screenshot_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(screenshot_path)
    if not screenshot_path.is_file() or screenshot_path.stat().st_size == 0:
        raise RuntimeError(f"Newton GL did not write a screenshot to: {screenshot_path}")
    return screenshot_path


def assert_primitive_state_is_finite(env: ManagerBasedEnv, experiment: int, step: int) -> None:
    """Raise if a primitive has a non-finite pose or velocity."""
    import torch

    for name in _PRIMITIVE_NAMES:
        primitive = env.scene[name]
        state_tensors = (
            primitive.data.root_pose_w.torch,
            primitive.data.root_lin_vel_w.torch,
            primitive.data.root_ang_vel_w.torch,
        )
        if not all(torch.isfinite(state_tensor).all().item() for state_tensor in state_tensors):
            raise RuntimeError(
                f"Newton produced a non-finite {name} state in experiment {experiment} after step {step}. "
                "No settled screenshot was written. Check contact-capacity warnings and the first unstable step."
            )


def assert_primitives_are_inside_bin(env: ManagerBasedEnv, layout: DropLayout, experiment: int, step: int) -> None:
    """Raise if an active primitive center leaves the bin after a drop."""
    import torch

    half_inner_size_xy_m = torch.tensor(_BIN_INNER_SIZE_XY_M, device=env.device) / 2.0
    for name in layout.active_primitive_names:
        position_xy_m = env.scene[name].data.root_pose_w.torch[:, :2] - env.scene.env_origins[:, :2]
        if _PRIMITIVE_TYPES[name] == "sphere":
            center_limit_xy_m = half_inner_size_xy_m - _primitive_spec(name).contact_radius_m + 0.005
        else:
            center_limit_xy_m = half_inner_size_xy_m + 0.005
        outside_env_ids = torch.nonzero(torch.any(torch.abs(position_xy_m) > center_limit_xy_m, dim=1)).flatten()
        if outside_env_ids.numel() > 0:
            raise RuntimeError(
                f"{name} left the bin in experiment {experiment} after step {step} for environment IDs "
                f"{outside_env_ids.cpu().tolist()}. Increase the wall height or bin size."
            )


def run_benchmark(env: ManagerBasedEnv, args: argparse.Namespace) -> dict[str, Any]:
    """Run repeated drop trials and return timing and final-state measurements."""
    import torch
    import warp as wp

    zero_actions = torch.zeros_like(env.action_manager.action)
    trials = []
    experiments = (1, 2, 3, 4) if args.experiment == "all" else (int(args.experiment),)
    with torch.inference_mode():
        for experiment in experiments:
            layout = make_drop_layout(experiment, args.drop_height_m)
            env.cfg.experiment = str(experiment)
            for run_index in range(args.runs):
                env.reset(seed=args.seed)
                assert_primitive_state_is_finite(env, experiment, 0)
                screenshots = None
                if args.screenshot_dir is not None:
                    settled_path = (
                        args.screenshot_dir
                        / f"experiment_{experiment}_run_{run_index:03d}_settled_step_{args.steps:06d}.png"
                    )
                    settled_path.unlink(missing_ok=True)
                    initial_path = capture_newton_gl_screenshot(
                        env,
                        args.screenshot_dir / f"experiment_{experiment}_run_{run_index:03d}_initial.png",
                    )
                    screenshots = {"initial": str(initial_path)}
                wp.synchronize_device(env.device)
                start_time = time.perf_counter()
                for _ in range(args.steps):
                    env.step(zero_actions)
                wp.synchronize_device(env.device)
                elapsed_s = time.perf_counter() - start_time
                assert_primitive_state_is_finite(env, experiment, args.steps)
                assert_primitives_are_inside_bin(env, layout, experiment, args.steps)
                if screenshots is not None:
                    settled_path = capture_newton_gl_screenshot(env, settled_path)
                    screenshots["settled"] = str(settled_path)
                trial = {
                    "experiment": experiment,
                    "run": run_index,
                    "elapsed_s": elapsed_s,
                    "environment_steps_per_second": args.steps * args.num_envs / elapsed_s,
                    "final_state": capture_state(env, layout.active_primitive_names),
                }
                if screenshots is not None:
                    trial["screenshots"] = screenshots
                trials.append(trial)
                print(
                    f"[primitive-drop] experiment {experiment}, run {run_index + 1}/{args.runs}: "
                    f"{elapsed_s:.3f} s, {trial['environment_steps_per_second']:.1f} env-steps/s",
                    flush=True,
                )

    return {
        "benchmark": "newton_primitive_drop_settlement",
        "physics_backend": "newton_mjwarp",
        "deterministic_mode": _DETERMINISTIC_MODE,
        "source_configuration": "source/isaaclab_newton/test/physics/physics_test_utils.py",
        "experiment": args.experiment,
        "requested_device": str(args.device),
        "resolved_device": str(env.device),
        "num_envs": args.num_envs,
        "runs": args.runs,
        "steps_per_run": args.steps,
        "seed": args.seed,
        "drop_height_m": args.drop_height_m,
        "primitive_mass_kg": _PRIMITIVE_MASS_KG,
        "linear_damping": _LINEAR_DAMPING,
        "angular_damping": _ANGULAR_DAMPING,
        "static_friction": _STATIC_FRICTION,
        "dynamic_friction": _DYNAMIC_FRICTION,
        "arena_ketchup_bottle_scaled_size_xyz_m": _ARENA_KETCHUP_BOTTLE_SCALED_SIZE_XYZ_M,
        "arena_tabletop_size_xy_m": _ARENA_TABLETOP_SIZE_XY_M,
        "tabletop_top_z_m": 0.0,
        "tabletop_appearance": "maple-colored",
        "bin_inner_size_xy_m": _BIN_INNER_SIZE_XY_M,
        "bin_wall_thickness_m": _BIN_WALL_THICKNESS_M,
        "bin_wall_height_m": _BIN_WALL_HEIGHT_M,
        "primitive_specs": {name: asdict(spec) for name, spec in _PRIMITIVE_SPECS.items()},
        "primitive_instances": dict(_PRIMITIVE_TYPES),
        "screenshot_directory": str(args.screenshot_dir) if args.screenshot_dir is not None else None,
        "physics_dt_s": env.physics_dt,
        "environment_step_dt_s": env.step_dt,
        "simulated_duration_per_run_s": args.steps * env.step_dt,
        "layouts": [
            {"experiment": experiment, **asdict(make_drop_layout(experiment, args.drop_height_m))}
            for experiment in (1, 2, 3, 4)
            if args.experiment == "all" or args.experiment == str(experiment)
        ],
        "trials": trials,
    }


def print_final_state_summary(report: dict[str, Any]) -> None:
    """Print final primitive speeds from the last benchmark trial."""
    print("\nFinal state (last run):")
    print(f"{'env':>4} {'primitive':>10} {'linear [m/s]':>14} {'angular [rad/s]':>16}")
    for state in report["trials"][-1]["final_state"]:
        for name, object_state in state["objects"].items():
            print(
                f"{state['env_id']:>4} {name:>10} {object_state['linear_speed_m_s']:>14.6f} "
                f"{object_state['angular_speed_rad_s']:>16.6f}"
            )


def main() -> None:
    """Launch Newton, create the primitive drop environment, and run the benchmark."""
    args = parse_args()
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    from isaaclab.envs import ManagerBasedEnv

    requested_physics_cfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=300,
            nconmax=200,
            ls_iterations=20,
            cone="elliptic",
            integrator="implicitfast",
            use_mujoco_contacts=False,
            disable_sensors=True,
        ),
        num_substeps=1,
        debug_mode=False,
        use_cuda_graph=False,
        deterministic_mode=_DETERMINISTIC_MODE,
    )
    with launch_simulation(cfg=requested_physics_cfg, launcher_args=args) as physics_cfg:
        env = ManagerBasedEnv(cfg=build_env_cfg(args, physics_cfg))
        try:
            report = run_benchmark(env, args)
            print_final_state_summary(report)
            if args.screenshot_dir is not None:
                print(f"[primitive-drop] wrote screenshots: {args.screenshot_dir}")
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                print(f"[primitive-drop] wrote report: {args.output}")
        finally:
            env.close()


if __name__ == "__main__":
    main()

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests composing the MDP2 Franka Reach task with scene objects that a relation solver places.

The objects, the robot, and the task are Isaac Lab's. Only the relations and the placement come from the relation
solver package, which this test skips without.
"""

import sys

import pytest
import torch
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnv, MDP2RLEnvCfg
from isaaclab_tasks_experimental.mdp2.reach.franka_env_cfg import FRANKA_ROBOT_CFG, FRANKA_TASK
from isaaclab_tasks_experimental.mdp2.reach.reach_env_cfg import ReachPhysicsCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg

relation_placement = pytest.importorskip("isaaclab_arena.mdp2.placement", reason="needs the relation solver package")

from isaaclab_arena.relations.placeable_scene_object import PlaceableSceneObject  # noqa: E402
from isaaclab_arena.relations.relations import IsAnchor, On  # noqa: E402
from isaaclab_arena.utils.pose import Pose  # noqa: E402

pytestmark = [pytest.mark.kitless, pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton needs a GPU")]

NUM_ENVS = 4
CUBE_SIZE = 0.05
TABLE_TOP_Z = 0.0

SOLVER_PACKAGE_MODULES = (
    "isaaclab_arena.relations",
    "isaaclab_arena.utils",
    "isaaclab_arena.mdp2.placement",
    "isaaclab_arena.mdp2.variations",
    "isaaclab_arena.variations.sampler_base",
    "isaaclab_arena.assets.object_type",
)
"""The modules of the relation solver package: the solver, its utilities, its MDP2 part, and their enum and sampler
base. The packages that hold them are part of it too."""


def _scene_objects() -> list[PlaceableSceneObject]:
    """Return the Reach table, anchored where the Reach scene puts it, and a cube that a relation puts on it."""
    table = PlaceableSceneObject(
        "table",
        AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            spawn=sim_utils.CuboidCfg(size=(0.9, 1.3, 1.0), collision_props=sim_utils.UsdPhysicsCollisionCfg()),
        ),
    )
    table.set_initial_pose(Pose(position_xyz=(0.5, 0.0, TABLE_TOP_Z - 0.5)), create_reset_event=False)
    table.add_relation(IsAnchor())
    cube = PlaceableSceneObject(
        "cube",
        RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Cube",
            spawn=sim_utils.CuboidCfg(
                size=(CUBE_SIZE,) * 3,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            ),
        ),
    )
    cube.add_relation(On(table))
    return [table, cube]


def test_reach_composes_with_relation_placement():
    """Lab's Franka Reach composes with a table and a cube that relation placement puts on it, in each world."""
    objects = _scene_objects()
    placement = relation_placement.RelationPlacement.solve(objects, num_envs=NUM_ENVS, seed=7, layout_pool_size=16)
    ground = mdp2.TaskCfg(
        scene={
            "ground": AssetBaseCfg(
                prim_path="/World/ground",
                spawn=sim_utils.GroundPlaneCfg(),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
            )
        }
    )
    robot = mdp2.TaskCfg(scene={"robot": FRANKA_ROBOT_CFG})
    task_cfg = mdp2.compose(ground, robot, *objects, FRANKA_TASK, placement)
    assert list(task_cfg.scene) == ["ground", "robot", "table", "cube"]
    assert list(task_cfg.events)[-1] == relation_placement.LAYOUT_EVENT_NAME

    env_cfg = MDP2RLEnvCfg(
        sim=SimulationCfg(dt=1 / 120, render_interval=4, physics=ReachPhysicsCfg().newton_mjwarp, device="cuda:0"),
        scene=InteractiveSceneCfg(num_envs=NUM_ENVS, env_spacing=2.5),
        task=task_cfg,
        decimation=4,
        seed=7,
    )
    env = MDP2RLEnv(env_cfg)
    try:
        env.reset()
        origins = env.scene.env_origins
        # Each world starts from one of the solved layouts, with the cube on the table.
        t_E_C = env.scene["cube"].data.root_link_pose_w.torch[:, :3] - origins
        t_E_layouts = [layout.poses["cube"].position_xyz for layout in placement.layouts]
        t_E_layouts = torch.tensor(t_E_layouts, device=env.device)
        distance = torch.cdist(t_E_C, t_E_layouts).min(dim=1).values
        assert (distance < 1e-4).all(), f"The cube does not start from a solved layout: {distance.tolist()}"
        assert torch.allclose(t_E_C[:, 2], torch.full_like(t_E_C[:, 2], TABLE_TOP_Z + CUBE_SIZE / 2), atol=0.02)
        assert (t_E_C[:, 0] > 0.05).all() and (t_E_C[:, 0] < 0.95).all(), "The cube is off the table"
        # Holding the arm at its default joints, the cube stays on the table.
        actions = torch.zeros(NUM_ENVS, 7, device=env.device)
        for _ in range(20):
            env.step(actions)
        t_E_C = env.scene["cube"].data.root_link_pose_w.torch[:, :3] - origins
        assert torch.allclose(t_E_C[:, 2], torch.full_like(t_E_C[:, 2], TABLE_TOP_Z + CUBE_SIZE / 2), atol=0.02)
    finally:
        env.close()

    # Nothing of Arena but the relation solver package was imported.
    other_modules = []
    for module in sys.modules:
        in_package = module.startswith(SOLVER_PACKAGE_MODULES) or any(
            prefix.startswith(module + ".") for prefix in SOLVER_PACKAGE_MODULES
        )
        if module.startswith("isaaclab_arena") and not in_package:
            other_modules.append(module)
    assert not other_modules, f"Imported Arena modules outside the relation solver package: {other_modules}"

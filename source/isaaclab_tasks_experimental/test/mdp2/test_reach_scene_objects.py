# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests composing the MDP2 Franka Reach task with scene objects, as ``mdp2.compose(cube, table, robot, task)``.

The objects, the robot, and the task are Isaac Lab's. The placement test also places the objects with a relation
solver, from the ``isaaclab-arena-relations`` distribution, and skips without it.
"""

import importlib.util
import sys

import pytest
import torch
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnv, MDP2RLEnvCfg
from isaaclab_tasks_experimental.mdp2.reach.config.franka.franka_reach_env_cfg import FRANKA_ROBOT_CFG
from isaaclab_tasks_experimental.mdp2.reach.config.franka.franka_reach_env_cfg import TASK as FRANKA_TASK
from isaaclab_tasks_experimental.mdp2.reach.reach_env_cfg import ReachPhysicsCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg

pytestmark = [pytest.mark.kitless, pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton needs a GPU")]

NUM_ENVS = 4
CUBE_SIZE = 0.05
TABLE_TOP_Z = 0.0
TABLE_SIZE = (0.9, 1.3, 1.0)


def _table_cfg() -> AssetBaseCfg:
    """Return the Reach table, a static cuboid whose top is at ``TABLE_TOP_Z``."""
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(size=TABLE_SIZE, collision_props=sim_utils.UsdPhysicsCollisionCfg()),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5, 0.0, TABLE_TOP_Z - TABLE_SIZE[2] / 2)),
    )


def _ground_cfg() -> AssetBaseCfg:
    """Return a ground plane under the table."""
    return AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
    )


def _cube_cfg(t_E_C: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> RigidObjectCfg:
    """Return a 5 cm rigid cube that starts at ``t_E_C`` in its world's frame."""
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE,) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=t_E_C),
    )


def _make_env(task_cfg: mdp2.TaskCfg) -> MDP2RLEnv:
    """Return a Reach environment on Newton MuJoCo Warp that runs the task in ``NUM_ENVS`` worlds."""
    env_cfg = MDP2RLEnvCfg(
        sim=SimulationCfg(dt=1 / 120, render_interval=4, physics=ReachPhysicsCfg().newton_mjwarp, device="cuda:0"),
        scene=InteractiveSceneCfg(num_envs=NUM_ENVS, env_spacing=2.5),
        task=task_cfg,
        decimation=4,
        seed=7,
    )
    return MDP2RLEnv(env_cfg)


def _cube_positions(env: MDP2RLEnv) -> torch.Tensor:
    """Return the cube's position in each world's frame, as ``t_E_C``."""
    return env.scene["cube"].data.root_link_pose_w.torch[:, :3] - env.scene.env_origins


def _step_holding_arm(env: MDP2RLEnv, num_steps: int = 20) -> None:
    """Step the environment with the arm held at its default joints."""
    actions = torch.zeros(NUM_ENVS, 7, device=env.device)
    for _ in range(num_steps):
        env.step(actions)


def _assert_cube_on_table(t_E_C: torch.Tensor) -> None:
    """Assert that the cube rests on the table top in every world."""
    t_E_C_z = torch.full_like(t_E_C[:, 2], TABLE_TOP_Z + CUBE_SIZE / 2)
    assert torch.allclose(t_E_C[:, 2], t_E_C_z, atol=0.02), f"The cube is not on the table: {t_E_C[:, 2].tolist()}"


def test_reach_composes_with_object_background_and_robot():
    """Lab's Franka Reach composes with a cube, a table that brings its ground plane, and the robot, from Lab's asset
    configs alone, and the cube starts where its config puts it and stays on the table."""
    t_E_C = (0.5, 0.1, TABLE_TOP_Z + CUBE_SIZE / 2)
    cube = mdp2.Object("cube", _cube_cfg(t_E_C))
    table = mdp2.Background("table", _table_cfg(), ground=_ground_cfg())
    robot = mdp2.Robot("robot", FRANKA_ROBOT_CFG)
    task_cfg = mdp2.compose(cube, table, robot, FRANKA_TASK)
    assert list(task_cfg.scene) == ["cube", "table", "ground", "robot"]

    env = _make_env(task_cfg)
    try:
        env.reset()
        expected = torch.tensor(t_E_C, device=env.device).expand(NUM_ENVS, 3)
        assert torch.allclose(_cube_positions(env), expected, atol=1e-3)
        _step_holding_arm(env)
        _assert_cube_on_table(_cube_positions(env))
    finally:
        env.close()


@pytest.mark.skipif(
    importlib.util.find_spec("isaaclab_arena_relations") is None, reason="needs isaaclab-arena-relations"
)
def test_reach_composes_with_relation_placement():
    """Lab's Franka Reach composes with a table and a cube that relation placement puts on it, in each world, and the
    relation solver distribution brings no other part of Arena."""
    from isaaclab_arena_relations.mdp2.placement import LAYOUT_EVENT_NAME, RelationPlacement
    from isaaclab_arena_relations.placeable_scene_object import PlaceableSceneObject
    from isaaclab_arena_relations.relations import IsAnchor, On
    from isaaclab_arena_relations.utils.pose import Pose

    table = PlaceableSceneObject("table", _table_cfg())
    table.set_initial_pose(Pose(position_xyz=(0.5, 0.0, TABLE_TOP_Z - TABLE_SIZE[2] / 2)), create_reset_event=False)
    table.add_relation(IsAnchor())
    cube = PlaceableSceneObject("cube", _cube_cfg())
    cube.add_relation(On(table))
    placement = RelationPlacement.solve([table, cube], num_envs=NUM_ENVS, seed=7, layout_pool_size=16)

    ground = mdp2.Object("ground", _ground_cfg())
    robot = mdp2.Robot("robot", FRANKA_ROBOT_CFG)
    task_cfg = mdp2.compose(ground, robot, table, cube, FRANKA_TASK, placement)
    assert list(task_cfg.scene) == ["ground", "robot", "table", "cube"]
    assert list(task_cfg.events)[-1] == LAYOUT_EVENT_NAME

    env = _make_env(task_cfg)
    try:
        env.reset()
        # Each world starts from one of the solved layouts, with the cube on the table.
        t_E_C = _cube_positions(env)
        t_E_layouts = torch.tensor(
            [layout.poses["cube"].position_xyz for layout in placement.layouts], device=env.device
        )
        distance = torch.cdist(t_E_C, t_E_layouts).min(dim=1).values
        assert (distance < 1e-4).all(), f"The cube does not start from a solved layout: {distance.tolist()}"
        _assert_cube_on_table(t_E_C)
        assert (t_E_C[:, 0] > 0.05).all() and (t_E_C[:, 0] < 0.95).all(), "The cube is off the table"
        _step_holding_arm(env)
        _assert_cube_on_table(_cube_positions(env))
    finally:
        env.close()

    arena_modules = [module for module in sys.modules if module.split(".")[0] == "isaaclab_arena"]
    assert not arena_modules, f"The relation solver package imported Arena modules: {arena_modules}"

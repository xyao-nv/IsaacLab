# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run repeated drop-settlement trials and report final pose/velocity reproducibility.

The file has no IsaacLab-Arena Python-package dependency. It can be launched by
either an Arena container's Isaac Lab runtime or a standalone Isaac Lab checkout.

Examples:
    /isaac-sim/python.sh scripts/arena_drop_settlement_reproducibility.py \\
        --run_all_experiments --viz none --parallel_envs 4 \\
        --num_fresh_processes 3 --runs 5 --steps 720

    cd ~/workspaces/IsaacLab
    uv run python scripts/arena_drop_settlement_reproducibility.py \\
        --viz kit --num_envs 4 --runs 5 --steps 720 --keep_gui_open
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import traceback
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

ENV_ID = "Isaac-Drop-Settlement-Repro-v0"
STARTUP_COMPLETE_MARKER = "[drop-settlement] AppLauncher initialization complete"
REPRODUCIBILITY_METRICS = (
    "max_position_abs_delta_vs_run0",
    "max_position_l2_delta_vs_run0",
    "max_quaternion_abs_delta_vs_run0",
    "max_quaternion_angle_delta_rad_vs_run0",
    "max_velocity_abs_delta_vs_run0",
    "max_final_linear_speed",
    "max_final_angular_speed",
)
FINAL_STATE_COMPARISON_METRICS = (
    "max_position_abs_delta",
    "max_position_l2_delta",
    "max_quaternion_abs_delta",
    "max_quaternion_angle_delta_rad",
    "max_velocity_abs_delta",
)
DEFAULT_SUITE_DEVICES = ("cpu", "cuda:0")

DROP_OBJECT_NAMES = (
    "orange_01",
    "ketchup_bottle",
    "alphabet_soup_can",
    "spoon",
    "sugar_box",
    "banana",
    "mustard_bottle",
    "mug",
    "tomato_soup_can",
    "wood_block",
)
ARENA_OBJECT_MASSES_KG = {
    "ketchup_bottle": 0.05,
    "alphabet_soup_can": 0.05,
    "spoon": 0.005,
    "sugar_box": 0.1,
    "banana": 0.012,
    "mustard_bottle": 0.03,
    "mug": 0.03,
    "tomato_soup_can": 0.045,
    "wood_block": 0.25,
}
ARENA_OBJECT_DIAGONAL_INERTIAS_KG_M2 = {
    "banana": (4.0e-5, 4.0e-5, 4.0e-5),
    "spoon": (1.0e-5, 1.0e-5, 1.0e-5),
}
ORANGE_DENSITY_KG_PER_M3 = 100.0
TABLETOP_CENTER_XY_M = (0.5485909044742584, 0.02206302247941494)
TABLETOP_XY_BOUNDS_M = (
    (0.19859091043472288, 0.8985908985137939),
    (-0.47793697752058506, 0.5220630224794149),
)
TABLETOP_Z_M = 0.0
MAPLE_COLOR_RGB = (0.73, 0.52, 0.30)
BIN_WALL_THICKNESS_M = 0.02
BIN_WALL_HEIGHT_M = 0.10
DEFAULT_DROP_HEIGHT_ABOVE_TABLE_M = 0.20
DROP_OBJECT_ROTATIONS = {
    "orange_01": (0.0, 0.0, 0.0, 1.0),
    "ketchup_bottle": (0.0, 0.0, 0.0, 1.0),
    "alphabet_soup_can": (0.0, 0.0, 0.0, 1.0),
    "spoon": (0.0, 0.0, 0.382683, 0.92388),
    "sugar_box": (0.0, 0.0, 0.0, 1.0),
    "banana": (0.0, 0.0, 0.258819, 0.965926),
    "mustard_bottle": (0.0, 0.0, 0.0, 1.0),
    "mug": (0.0, 0.0, -0.258819, 0.965926),
    "tomato_soup_can": (0.0, 0.0, 0.0, 1.0),
    "wood_block": (0.0, 0.0, 0.707107, 0.707107),
}


def drop_position_over_tabletop(relative_x_m: float, relative_y_m: float) -> tuple[float, float, float]:
    """Return a drop position relative to the Maple tabletop center."""
    return (
        TABLETOP_CENTER_XY_M[0] + relative_x_m,
        TABLETOP_CENTER_XY_M[1] + relative_y_m,
        TABLETOP_Z_M + DEFAULT_DROP_HEIGHT_ABOVE_TABLE_M,
    )


DROP_LAYOUTS = (
    {
        "name": "env_1_2_objects_separate",
        "description": "Two active objects dropped far apart on the tabletop.",
        "positions": {
            "orange_01": drop_position_over_tabletop(-0.20, 0.0),
            "ketchup_bottle": drop_position_over_tabletop(0.20, 0.0),
        },
    },
    {
        "name": "env_2_2_objects_close",
        "description": "Two active objects dropped with a 1 mm contact margin.",
        "positions": {
            "orange_01": drop_position_over_tabletop(-0.027288, 0.0),
            "ketchup_bottle": drop_position_over_tabletop(0.027288, 0.0),
        },
        "initial_contact_pairs": (("orange_01", "ketchup_bottle"),),
    },
    {
        "name": "env_3_10_objects_separate",
        "description": "Ten active objects dropped separately with safe margins inside the tabletop bounds.",
        "positions": {
            "orange_01": drop_position_over_tabletop(-0.21, -0.30),
            "ketchup_bottle": drop_position_over_tabletop(0.0, -0.30),
            "alphabet_soup_can": drop_position_over_tabletop(0.21, -0.30),
            "spoon": drop_position_over_tabletop(-0.12, -0.10),
            "sugar_box": drop_position_over_tabletop(0.12, -0.10),
            "banana": drop_position_over_tabletop(-0.12, 0.10),
            "mustard_bottle": drop_position_over_tabletop(0.12, 0.10),
            "mug": drop_position_over_tabletop(-0.21, 0.30),
            "tomato_soup_can": drop_position_over_tabletop(0.0, 0.30),
            "wood_block": drop_position_over_tabletop(0.21, 0.30),
        },
    },
    {
        "name": "env_4_10_objects_close",
        "description": "Ten active objects dropped as five 1 mm contact-margin pairs.",
        "positions": {
            "orange_01": drop_position_over_tabletop(-0.027288, -0.20),
            "ketchup_bottle": drop_position_over_tabletop(0.027288, -0.20),
            "alphabet_soup_can": drop_position_over_tabletop(-0.210424, 0.0),
            "spoon": drop_position_over_tabletop(0.2208405, 0.0),
            "sugar_box": drop_position_over_tabletop(0.1391595, 0.0),
            "banana": drop_position_over_tabletop(0.0966615, 0.20),
            "mustard_bottle": drop_position_over_tabletop(-0.149576, 0.0),
            "mug": drop_position_over_tabletop(-0.223342, 0.20),
            "tomato_soup_can": drop_position_over_tabletop(0.2233385, 0.20),
            "wood_block": drop_position_over_tabletop(-0.096658, 0.20),
        },
        "initial_contact_pairs": (
            ("orange_01", "ketchup_bottle"),
            ("alphabet_soup_can", "mustard_bottle"),
            ("sugar_box", "spoon"),
            ("mug", "wood_block"),
            ("banana", "tomato_soup_can"),
        ),
    },
)

from isaaclab.app import AppLauncher, launch_simulation  # noqa: E402

if TYPE_CHECKING:
    from isaaclab.physics import PhysicsCfg


def _spawn_arena_object(
    prim_path: str,
    cfg: Any,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Spawn an Arena USD and apply its benchmark mass at the rigid-body root."""
    from pxr import Gf, UsdPhysics

    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd

    prim = spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    mass_api = UsdPhysics.MassAPI(prim)
    if not mass_api:
        mass_api = UsdPhysics.MassAPI.Apply(prim)
    object_name = prim.GetName()
    if object_name == "orange_01":
        mass_api.CreateDensityAttr(ORANGE_DENSITY_KG_PER_M3)
    else:
        mass_api.CreateMassAttr(ARENA_OBJECT_MASSES_KG[object_name])
    if object_name in ARENA_OBJECT_DIAGONAL_INERTIAS_KG_M2:
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*ARENA_OBJECT_DIAGONAL_INERTIAS_KG_M2[object_name]))
    return prim


def parse_args() -> argparse.Namespace:
    """Parse measurement and AppLauncher arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env_id", default=ENV_ID, help="Environment label stored in reports.")
    parser.add_argument(
        "--physics",
        choices=("isaacsim_physx", "newton_mjwarp"),
        default="isaacsim_physx",
        help="Physics backend used to drop the actual Arena USD assets.",
    )
    parser.add_argument(
        "--object_library_root",
        default=None,
        help="Optional local path or URL for the Arena srl_robolab_assets directory.",
    )
    parser.add_argument("--num_envs", type=int, default=4, help="Parallel environments per run.")
    parser.add_argument(
        "--parallel_envs",
        type=int,
        default=4,
        help="Parallel environment count used by each --run_all_experiments comparison.",
    )
    parser.add_argument(
        "--suite_devices",
        nargs="+",
        default=list(DEFAULT_SUITE_DEVICES),
        help="Physics devices tested by --run_all_experiments (default: cpu cuda:0).",
    )
    parser.add_argument(
        "--suite_experiments",
        nargs="+",
        type=int,
        choices=range(1, 5),
        default=list(range(1, 5)),
        help="Experiment layouts tested by --run_all_experiments (default: 1 2 3 4).",
    )
    parser.add_argument("--runs", type=int, default=5, help="Number of repeated reset-and-settle runs.")
    parser.add_argument(
        "--num_fresh_processes",
        type=int,
        default=1,
        help=(
            "Fresh simulator processes per layout/device/environment-count case in --run_all_experiments. "
            "Each process performs --runs reset-and-settle trials."
        ),
    )
    parser.add_argument("--steps", type=int, default=720, help="Environment steps to simulate after each reset.")
    parser.add_argument("--seed", type=int, default=42, help="Seed applied to env construction and each reset.")
    parser.add_argument(
        "--drop_height_cm",
        type=float,
        default=20.0,
        help="Active object root height above the tabletop, in centimeters.",
    )
    parser.add_argument(
        "--experiment_layout",
        type=int,
        choices=range(1, 5),
        default=None,
        help="Run only one numbered layout in every environment.",
    )
    parser.add_argument(
        "--run_all_experiments",
        action="store_true",
        help=(
            "Run all four layouts as isolated single-env and parallel-env child processes, repeated according to "
            "--num_fresh_processes."
        ),
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON file for the full report.")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/drop_settlement_reproducibility"),
        help="Directory for report files when --output is omitted.",
    )
    parser.add_argument(
        "--screenshot_dir",
        type=Path,
        default=None,
        help="Directory for run_XXX_init.png and run_XXX_final.png viewport captures.",
    )
    parser.add_argument(
        "--no_screenshots",
        action="store_true",
        help="Disable automatic init/final viewport screenshots for --viz kit runs.",
    )
    parser.add_argument(
        "--keep_gui_open",
        action="store_true",
        help="After printing the report, keep stepping the final scene until the Kit window is closed.",
    )
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    assert args.num_envs > 0, "num_envs must be greater than zero"
    assert args.parallel_envs > 1, "parallel_envs must be greater than one"
    assert args.runs > 0, "runs must be greater than zero"
    assert args.num_fresh_processes > 0, "num_fresh_processes must be greater than zero"
    assert args.steps >= 0, "steps must be non-negative"
    assert args.drop_height_cm > 0.0, "drop_height_cm must be greater than zero"
    assert len(args.suite_devices) > 0, "suite_devices must contain at least one device"
    assert len(set(args.suite_devices)) == len(args.suite_devices), "suite_devices must not contain duplicates"
    assert len(set(args.suite_experiments)) == len(args.suite_experiments), (
        "suite_experiments must not contain duplicates"
    )
    assert all(device == "cpu" or device == "cuda" or device.startswith("cuda:") for device in args.suite_devices), (
        "suite_devices entries must be cpu, cuda, or cuda:N"
    )
    if args.run_all_experiments:
        assert args.experiment_layout is None, "--run_all_experiments cannot be combined with --experiment_layout"
        assert not args.keep_gui_open, "--keep_gui_open cannot be used with --run_all_experiments"
    visualizers = set(args.visualizer or ())
    if args.physics == "newton_mjwarp" and "kit" in visualizers:
        parser.error("--physics newton_mjwarp cannot use --viz kit; use --viz newton_gl or --viz none")
    if args.keep_gui_open:
        assert args.visualizer is not None and "kit" in args.visualizer, "--keep_gui_open requires --viz kit"
    if args.screenshot_dir is not None:
        assert visualizers.intersection({"kit", "newton_gl"}), "--screenshot_dir requires --viz kit or --viz newton_gl"
    assert not (args.no_screenshots and args.screenshot_dir is not None), (
        "--no_screenshots cannot be combined with --screenshot_dir"
    )
    if args.output is not None:
        args.output = args.output.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.screenshot_dir is not None:
        args.screenshot_dir = args.screenshot_dir.expanduser().resolve()
    return args


def require_full_isaac_sim_runtime() -> None:
    """Fail before spawning workers when running from a kitless Isaac Lab environment."""
    is_available = getattr(AppLauncher, "is_available", None)
    if callable(is_available) and not is_available():
        raise RuntimeError(
            "The full Isaac Sim runtime is unavailable in this Python environment. "
            "For an IsaacLab uv checkout, re-run with `uv run --extra isaacsim python ...`. "
            "For a binary installation, run through Isaac Sim's python.sh."
        )


def _kill_child_processes() -> None:
    """SIGKILL all direct child processes of the current process via /proc."""
    import signal

    my_pid = os.getpid()
    with suppress(FileNotFoundError, PermissionError):
        for entry in os.scandir("/proc"):
            if not entry.name.isdigit():
                continue
            try:
                with open(f"/proc/{entry.name}/status") as f:
                    for line in f:
                        if line.startswith("PPid:"):
                            if int(line.split()[1]) == my_pid:
                                os.kill(int(entry.name), signal.SIGKILL)
                            break
            except (FileNotFoundError, PermissionError, ProcessLookupError, ValueError):
                continue


class SimulationAppContext:
    """Context manager for launching and closing a SimulationApp."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.app_launcher = None

    def is_running(self) -> bool:
        """Return whether the SimulationApp is still running."""
        return self.app_launcher.app.is_running()

    def is_exiting(self) -> bool:
        """Return whether the SimulationApp has begun exiting."""
        return self.app_launcher.app.is_exiting()

    def __enter__(self):
        import time

        t0 = time.monotonic()
        self.app_launcher = AppLauncher(self.args)
        elapsed = time.monotonic() - t0
        sys.__stderr__.write(f"{STARTUP_COMPLETE_MARKER} ({elapsed:.1f}s)\n")
        sys.__stderr__.flush()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        print("Closing simulation app")
        if exc_type is not None:
            print(f"Exception caught in SimulationAppContext: {exc_type.__name__}: {exc_val}")
            print("Traceback:")
            traceback.print_exception(exc_type, exc_val, exc_tb)
            print("Killing the process without cleaning up")
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)

        if os.environ.get("ISAACLAB_DROP_SETTLEMENT_FORCE_EXIT_ON_COMPLETE") == "1":
            print("Force-exiting subprocess (ISAACLAB_DROP_SETTLEMENT_FORCE_EXIT_ON_COMPLETE=1)")
            sys.stdout.flush()
            sys.stderr.flush()
            _kill_child_processes()
            os._exit(0)

        self.app_launcher.app.close()


def default_report_path(args: argparse.Namespace) -> Path:
    """Return the default full-report path for this measurement run."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.run_all_experiments:
        filename = (
            f"drop_settlement_suite_seed{args.seed}_parallel{args.parallel_envs}_"
            f"processes{args.num_fresh_processes}_runs{args.runs}_steps{args.steps}_{timestamp}.json"
        )
    else:
        layout = "mixed" if args.experiment_layout is None else f"layout{args.experiment_layout}"
        filename = (
            f"drop_settlement_{layout}_seed{args.seed}_envs{args.num_envs}_"
            f"runs{args.runs}_steps{args.steps}_{timestamp}.json"
        )
    return args.output_dir / filename


def resolve_screenshot_dir(args: argparse.Namespace, output_path: Path) -> Path | None:
    """Return screenshot directory for this run, if viewport captures are enabled."""
    if args.no_screenshots:
        return None
    visualizers = set(args.visualizer or ())
    if not visualizers.intersection({"kit", "newton_gl"}):
        return None
    if args.screenshot_dir is not None:
        return args.screenshot_dir
    return output_path.with_name(f"{output_path.stem}_screenshots")


def _max_abs_difference(a: list, b: list) -> float:
    """Return max absolute scalar difference between two nested numeric lists."""
    if isinstance(a, (int, float)):
        return abs(float(a) - float(b))
    return max((_max_abs_difference(x, y) for x, y in zip(a, b, strict=True)), default=0.0)


def _subtract_nested(a: list, b: list) -> list | float:
    """Return ``b - a`` for two same-shaped nested numeric lists."""
    if isinstance(a, (int, float)):
        return float(b) - float(a)
    return [_subtract_nested(x, y) for x, y in zip(a, b, strict=True)]


def _vector_l2_difference(a: list[float], b: list[float]) -> float:
    """Return Euclidean distance between two vectors."""
    return math.sqrt(sum((float(y) - float(x)) ** 2 for x, y in zip(a, b, strict=True)))


def _max_vector_l2_difference(a: list[list[float]], b: list[list[float]]) -> float:
    """Return max Euclidean distance across same-shaped vector rows."""
    return max((_vector_l2_difference(x, y) for x, y in zip(a, b, strict=True)), default=0.0)


def _pose_positions(pose_xyz_xyzw: list[list[float]]) -> list[list[float]]:
    """Return position rows from pose rows."""
    return [pose[:3] for pose in pose_xyz_xyzw]


def _pose_quaternions(pose_xyz_xyzw: list[list[float]]) -> list[list[float]]:
    """Return quaternion rows from pose rows."""
    return [pose[3:] for pose in pose_xyz_xyzw]


def _normalize_quaternion(quat_xyzw: list[float]) -> list[float]:
    """Return a normalized xyzw quaternion."""
    norm = math.sqrt(sum(float(value) ** 2 for value in quat_xyzw))
    assert norm > 0.0, "quaternion norm must be greater than zero"
    return [float(value) / norm for value in quat_xyzw]


def _align_quaternion_sign(reference_xyzw: list[float], quat_xyzw: list[float]) -> list[float]:
    """Return quat with sign chosen nearest to reference."""
    dot = sum(float(a) * float(b) for a, b in zip(reference_xyzw, quat_xyzw, strict=True))
    if dot < 0.0:
        return [-float(value) for value in quat_xyzw]
    return [float(value) for value in quat_xyzw]


def _quaternion_delta_xyzw(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Return sign-aligned quaternion component deltas as ``b - a``."""
    deltas = []
    for baseline_quat, object_quat in zip(a, b, strict=True):
        aligned_quat = _align_quaternion_sign(baseline_quat, object_quat)
        deltas.append([float(y) - float(x) for x, y in zip(baseline_quat, aligned_quat, strict=True)])
    return deltas


def _quaternion_angle_difference(a: list[float], b: list[float]) -> float:
    """Return sign-invariant angular distance between two xyzw quaternions in radians."""
    baseline_quat = _normalize_quaternion(a)
    object_quat = _normalize_quaternion(b)
    dot = abs(sum(x * y for x, y in zip(baseline_quat, object_quat, strict=True)))
    dot = min(1.0, max(-1.0, dot))
    return 2.0 * math.acos(dot)


def _max_quaternion_angle_difference(a: list[list[float]], b: list[list[float]]) -> float:
    """Return max sign-invariant angular quaternion distance across rows."""
    return max((_quaternion_angle_difference(x, y) for x, y in zip(a, b, strict=True)), default=0.0)


def _state_position(state: dict[str, list], env_id: int) -> list[float]:
    """Return one env row's xyz position from an object state."""
    return state["pose_xyz_xyzw"][env_id][:3]


def _state_quaternion(state: dict[str, list], env_id: int) -> list[float]:
    """Return one env row's xyzw quaternion from an object state."""
    return state["pose_xyz_xyzw"][env_id][3:]


def _state_velocity(state: dict[str, list], env_id: int) -> list[float]:
    """Return one env row's root velocity from an object state."""
    return state["velocity_xyz_rpy"][env_id]


def diff_reproducibility(runs: list[dict[str, dict]], layout_metadata: list[dict]) -> list[dict[str, Any]]:
    """Return active per-env/per-object deltas against run 0."""
    baseline = runs[0]
    diffs = []
    for layout in layout_metadata:
        env_id = layout["env_id"]
        object_diffs = {}
        for object_name in layout["active_objects"]:
            baseline_state = baseline[object_name]
            baseline_position = _state_position(baseline_state, env_id)
            baseline_quaternion = _state_quaternion(baseline_state, env_id)
            baseline_velocity = _state_velocity(baseline_state, env_id)
            run_diffs = []
            for run_idx, run_state in enumerate(runs[1:], start=1):
                object_state = run_state[object_name]
                object_position = _state_position(object_state, env_id)
                object_quaternion = _state_quaternion(object_state, env_id)
                object_velocity = _state_velocity(object_state, env_id)
                quaternion_delta = _quaternion_delta_xyzw([baseline_quaternion], [object_quaternion])[0]
                run_diffs.append(
                    {
                        "run": run_idx,
                        "baseline_run": 0,
                        "position_delta_xyz": _subtract_nested(baseline_position, object_position),
                        "quaternion_delta_xyzw": quaternion_delta,
                        "quaternion_angle_delta_rad": _quaternion_angle_difference(
                            baseline_quaternion, object_quaternion
                        ),
                        "velocity_delta_xyz_rpy": _subtract_nested(baseline_velocity, object_velocity),
                        "max_position_abs_delta": _max_abs_difference(baseline_position, object_position),
                        "max_position_l2_delta": _vector_l2_difference(baseline_position, object_position),
                        "max_quaternion_abs_delta": _max_abs_difference([0.0, 0.0, 0.0, 0.0], quaternion_delta),
                        "max_quaternion_angle_delta_rad": _quaternion_angle_difference(
                            baseline_quaternion, object_quaternion
                        ),
                        "max_velocity_abs_delta": _max_abs_difference(baseline_velocity, object_velocity),
                    }
                )
            object_diffs[object_name] = run_diffs
        diffs.append(
            {
                "env_id": env_id,
                "env_label": f"env_{env_id + 1}",
                "layout": layout["layout"],
                "active_objects": layout["active_objects"],
                "object_diffs": object_diffs,
            }
        )
    return diffs


def summarize_reproducibility(runs: list[dict[str, dict]], layout_metadata: list[dict]) -> list[dict[str, Any]]:
    """Compare every run against run 0 for each active object in each layout."""
    baseline = runs[0]
    summary = []
    for layout in layout_metadata:
        env_id = layout["env_id"]
        objects = {}
        for object_name in layout["active_objects"]:
            baseline_state = baseline[object_name]
            baseline_position = _state_position(baseline_state, env_id)
            baseline_quaternion = _state_quaternion(baseline_state, env_id)
            baseline_velocity = _state_velocity(baseline_state, env_id)
            max_position_abs_delta = 0.0
            max_position_l2_delta = 0.0
            max_quaternion_abs_delta = 0.0
            max_quaternion_angle_delta_rad = 0.0
            velocity_delta = 0.0
            max_linear_speed = baseline_state["linear_speed"][env_id]
            max_angular_speed = baseline_state["angular_speed"][env_id]
            for run_state in runs[1:]:
                object_state = run_state[object_name]
                object_position = _state_position(object_state, env_id)
                object_quaternion = _state_quaternion(object_state, env_id)
                object_velocity = _state_velocity(object_state, env_id)
                quaternion_delta = _quaternion_delta_xyzw([baseline_quaternion], [object_quaternion])[0]
                max_position_abs_delta = max(
                    max_position_abs_delta,
                    _max_abs_difference(baseline_position, object_position),
                )
                max_position_l2_delta = max(
                    max_position_l2_delta,
                    _vector_l2_difference(baseline_position, object_position),
                )
                max_quaternion_abs_delta = max(
                    max_quaternion_abs_delta,
                    _max_abs_difference([0.0, 0.0, 0.0, 0.0], quaternion_delta),
                )
                max_quaternion_angle_delta_rad = max(
                    max_quaternion_angle_delta_rad,
                    _quaternion_angle_difference(baseline_quaternion, object_quaternion),
                )
                velocity_delta = max(
                    velocity_delta,
                    _max_abs_difference(baseline_velocity, object_velocity),
                )
                max_linear_speed = max(max_linear_speed, object_state["linear_speed"][env_id])
                max_angular_speed = max(max_angular_speed, object_state["angular_speed"][env_id])
            objects[object_name] = {
                "max_position_abs_delta_vs_run0": max_position_abs_delta,
                "max_position_l2_delta_vs_run0": max_position_l2_delta,
                "max_quaternion_abs_delta_vs_run0": max_quaternion_abs_delta,
                "max_quaternion_angle_delta_rad_vs_run0": max_quaternion_angle_delta_rad,
                "max_velocity_abs_delta_vs_run0": velocity_delta,
                "max_final_linear_speed": max_linear_speed,
                "max_final_angular_speed": max_angular_speed,
            }
        summary.append(
            {
                "env_id": env_id,
                "env_label": f"env_{env_id + 1}",
                "layout": layout["layout"],
                "active_objects": layout["active_objects"],
                "objects": objects,
            }
        )
    return summary


def print_diff_summary(report: dict[str, Any]) -> None:
    """Print compact per-env/per-object diff lines for each run compared to run 0."""
    print("[drop-settlement] active per-env/per-object diffs vs run 0:", flush=True)
    for env_diff in report["per_object_diffs"]:
        env_label = f"env {env_diff['env_id'] + 1} ({env_diff['layout']})"
        for object_name, object_diffs in env_diff["object_diffs"].items():
            if not object_diffs:
                print(f"  {env_label} {object_name}: no comparison runs", flush=True)
                continue
            for diff in object_diffs:
                print(
                    "  "
                    f"{env_label} {object_name} run {diff['run']}: "
                    f"max_pos_abs_delta={diff['max_position_abs_delta']:.9g}, "
                    f"max_pos_l2_delta={diff['max_position_l2_delta']:.9g}, "
                    f"max_quat_abs_delta={diff['max_quaternion_abs_delta']:.9g}, "
                    f"max_quat_angle_delta_rad={diff['max_quaternion_angle_delta_rad']:.9g}, "
                    f"max_velocity_abs_delta={diff['max_velocity_abs_delta']:.9g}",
                    flush=True,
                )


def write_report_files(report: dict[str, Any], output_path: Path) -> dict[str, Path]:
    """Write full, summary, and per-object diff reports."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output_path.with_name(f"{output_path.stem}_summary{output_path.suffix}")
    diff_path = output_path.with_name(f"{output_path.stem}_per_object_diffs{output_path.suffix}")

    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps(report["summary"], indent=2) + "\n", encoding="utf-8")
    diff_path.write_text(json.dumps(report["per_object_diffs"], indent=2) + "\n", encoding="utf-8")
    return {
        "full_report": output_path,
        "summary": summary_path,
        "per_object_diffs": diff_path,
    }


def print_report_paths(paths: dict[str, Path]) -> None:
    """Print paths for persisted report files."""
    print("[drop-settlement] wrote report files:", flush=True)
    for name, path in paths.items():
        print(f"  {name}: {path}", flush=True)


def _aggregate_report_metrics(report: dict[str, Any]) -> dict[str, Any]:
    """Take the worst reproducibility metric across envs for each active object."""
    per_object: dict[str, dict[str, float]] = {}
    for env_summary in report["summary"]:
        for object_name, object_metrics in env_summary["objects"].items():
            aggregate = per_object.setdefault(object_name, {metric: 0.0 for metric in REPRODUCIBILITY_METRICS})
            for metric in REPRODUCIBILITY_METRICS:
                aggregate[metric] = max(aggregate[metric], float(object_metrics[metric]))
    overall = {
        metric: max((object_metrics[metric] for object_metrics in per_object.values()), default=0.0)
        for metric in REPRODUCIBILITY_METRICS
    }
    return {"overall": overall, "per_object": per_object}


def _report_env_metrics(report: dict[str, Any], env_id: int) -> dict[str, Any]:
    """Return per-object and overall reproducibility metrics for one environment."""
    env_summary = next(summary for summary in report["summary"] if summary["env_id"] == env_id)
    per_object = {
        object_name: {metric: float(object_metrics[metric]) for metric in REPRODUCIBILITY_METRICS}
        for object_name, object_metrics in env_summary["objects"].items()
    }
    overall = {
        metric: max((object_metrics[metric] for object_metrics in per_object.values()), default=0.0)
        for metric in REPRODUCIBILITY_METRICS
    }
    return {"overall": overall, "per_object": per_object}


def _compare_single_parallel(single_report: dict[str, Any], parallel_report: dict[str, Any]) -> dict[str, Any]:
    """Compare worst reset reproducibility errors from single and parallel processes."""
    single = _report_env_metrics(single_report, env_id=0)
    parallel_env0 = _report_env_metrics(parallel_report, env_id=0)
    parallel_worst = _aggregate_report_metrics(parallel_report)

    def compare_metrics(
        single_metrics: dict[str, float],
        parallel_env0_metrics: dict[str, float],
        parallel_worst_metrics: dict[str, float],
    ) -> dict[str, dict]:
        comparison = {}
        for metric in REPRODUCIBILITY_METRICS:
            single_value = single_metrics[metric]
            parallel_env0_value = parallel_env0_metrics[metric]
            parallel_worst_value = parallel_worst_metrics[metric]
            comparison[metric] = {
                "single": single_value,
                "parallel_env0": parallel_env0_value,
                "parallel_worst_env": parallel_worst_value,
                "parallel_env0_minus_single": parallel_env0_value - single_value,
                "parallel_worst_env_minus_single": parallel_worst_value - single_value,
                "parallel_env0_over_single": parallel_env0_value / single_value if single_value != 0.0 else None,
                "parallel_worst_env_over_single": parallel_worst_value / single_value if single_value != 0.0 else None,
            }
        return comparison

    object_names = sorted(set(single["per_object"]) | set(parallel_worst["per_object"]))
    return {
        "overall": compare_metrics(single["overall"], parallel_env0["overall"], parallel_worst["overall"]),
        "per_object": {
            object_name: compare_metrics(
                single["per_object"][object_name],
                parallel_env0["per_object"][object_name],
                parallel_worst["per_object"][object_name],
            )
            for object_name in object_names
        },
    }


def _compare_reproducibility_reports(
    reference_report: dict[str, Any], candidate_report: dict[str, Any]
) -> dict[str, Any]:
    """Compare worst reproducibility errors from two device-matched report types."""
    reference = _aggregate_report_metrics(reference_report)
    candidate = _aggregate_report_metrics(candidate_report)

    def compare_metrics(
        reference_metrics: dict[str, float], candidate_metrics: dict[str, float]
    ) -> dict[str, dict[str, float | None]]:
        comparison = {}
        for metric in REPRODUCIBILITY_METRICS:
            reference_value = reference_metrics[metric]
            candidate_value = candidate_metrics[metric]
            comparison[metric] = {
                "reference": reference_value,
                "candidate": candidate_value,
                "candidate_minus_reference": candidate_value - reference_value,
                "candidate_over_reference": candidate_value / reference_value if reference_value != 0.0 else None,
            }
        return comparison

    object_names = sorted(set(reference["per_object"]) | set(candidate["per_object"]))
    return {
        "overall": compare_metrics(reference["overall"], candidate["overall"]),
        "per_object": {
            object_name: compare_metrics(
                reference["per_object"][object_name],
                candidate["per_object"][object_name],
            )
            for object_name in object_names
        },
    }


def _compare_matched_final_states(reference_report: dict[str, Any], candidate_report: dict[str, Any]) -> dict[str, Any]:
    """Compare matching run final states between two physics-device reports."""
    reference_runs = reference_report["run_states"]
    candidate_runs = candidate_report["run_states"]
    assert len(reference_runs) == len(candidate_runs), "device reports must contain the same number of runs"
    assert reference_report["layout_metadata"] == candidate_report["layout_metadata"], (
        "device reports must use identical layouts"
    )

    environments = []
    for layout in reference_report["layout_metadata"]:
        env_id = layout["env_id"]
        object_comparisons = {}
        for object_name in layout["active_objects"]:
            metrics = {metric: 0.0 for metric in FINAL_STATE_COMPARISON_METRICS}
            for reference_run, candidate_run in zip(reference_runs, candidate_runs, strict=True):
                reference_state = reference_run[object_name]
                candidate_state = candidate_run[object_name]
                reference_position = _state_position(reference_state, env_id)
                candidate_position = _state_position(candidate_state, env_id)
                reference_quaternion = _state_quaternion(reference_state, env_id)
                candidate_quaternion = _state_quaternion(candidate_state, env_id)
                quaternion_delta = _quaternion_delta_xyzw([reference_quaternion], [candidate_quaternion])[0]
                metrics["max_position_abs_delta"] = max(
                    metrics["max_position_abs_delta"],
                    _max_abs_difference(reference_position, candidate_position),
                )
                metrics["max_position_l2_delta"] = max(
                    metrics["max_position_l2_delta"],
                    _vector_l2_difference(reference_position, candidate_position),
                )
                metrics["max_quaternion_abs_delta"] = max(
                    metrics["max_quaternion_abs_delta"],
                    _max_abs_difference([0.0, 0.0, 0.0, 0.0], quaternion_delta),
                )
                metrics["max_quaternion_angle_delta_rad"] = max(
                    metrics["max_quaternion_angle_delta_rad"],
                    _quaternion_angle_difference(reference_quaternion, candidate_quaternion),
                )
                metrics["max_velocity_abs_delta"] = max(
                    metrics["max_velocity_abs_delta"],
                    _max_abs_difference(
                        _state_velocity(reference_state, env_id),
                        _state_velocity(candidate_state, env_id),
                    ),
                )
            object_comparisons[object_name] = metrics
        environments.append(
            {
                "env_id": env_id,
                "env_label": f"env_{env_id + 1}",
                "layout": layout["layout"],
                "objects": object_comparisons,
            }
        )

    overall = {
        metric: max(
            (
                object_metrics[metric]
                for environment in environments
                for object_metrics in environment["objects"].values()
            ),
            default=0.0,
        )
        for metric in FINAL_STATE_COMPARISON_METRICS
    }
    return {"overall": overall, "environments": environments}


def _merge_fresh_process_reports(process_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge fresh-process reports into one aggregate report with flattened runs."""
    assert process_reports, "at least one fresh-process report is required"
    reference_report = process_reports[0]
    invariant_fields = (
        "env_id",
        "physics_backend",
        "deterministic_mode",
        "seed",
        "experiment_layout",
        "num_envs",
        "steps",
        "decimation",
        "physics_steps",
        "physics_dt_s",
        "environment_step_dt_s",
        "drop_height_cm",
        "physics_device",
        "physx_enhanced_determinism",
        "enabled_objects",
        "disabled_objects",
        "layout_metadata",
    )
    runs_per_process = int(reference_report["runs"])
    run_states = []
    screenshots = []
    process_run_ranges = []
    for process_index, report in enumerate(process_reports):
        assert int(report["runs"]) == runs_per_process, "fresh processes must contain the same run count"
        for field in invariant_fields:
            assert report[field] == reference_report[field], f"fresh-process reports differ in {field}"

        run_start = len(run_states)
        run_states.extend(report["run_states"])
        run_stop = len(run_states)
        process_run_ranges.append(
            {
                "fresh_process": process_index,
                "aggregate_run_start": run_start,
                "aggregate_run_stop_exclusive": run_stop,
            }
        )
        screenshots.extend({"fresh_process": process_index, **record} for record in report["screenshots"])

    aggregate_report = dict(reference_report)
    aggregate_report.update(
        {
            "runs": len(run_states),
            "runs_per_process": runs_per_process,
            "num_fresh_processes": len(process_reports),
            "run_trigger": "fresh process, then env.reset(seed=seed) for each in-process run",
            "same_simapp_instance": len(process_reports) == 1,
            "same_env_instance": len(process_reports) == 1,
            "same_simapp_instance_within_process": True,
            "same_env_instance_within_process": True,
            "fresh_process_run_ranges": process_run_ranges,
            "summary": summarize_reproducibility(run_states, reference_report["layout_metadata"]),
            "per_object_diffs": diff_reproducibility(run_states, reference_report["layout_metadata"]),
            "screenshots": screenshots,
            "run_states": run_states,
        }
    )
    return aggregate_report


def _compare_fresh_process_reports(process_reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare every fresh process against process zero using matching in-process runs."""
    if len(process_reports) < 2:
        return []
    reference_report = process_reports[0]
    return [
        {
            "reference_process": 0,
            "candidate_process": process_index,
            "within_process_reproducibility_metrics": _compare_reproducibility_reports(
                reference_report,
                candidate_report,
            ),
            "matched_run_final_state": _compare_matched_final_states(reference_report, candidate_report),
        }
        for process_index, candidate_report in enumerate(process_reports[1:], start=1)
    ]


def _device_key(device: str) -> str:
    """Return a path- and JSON-key-safe device label."""
    return device.replace(":", "_")


def _child_visualizer_args(args: argparse.Namespace) -> list[str]:
    """Return AppLauncher visualization arguments for a suite child process."""
    if args.visualizer is None:
        return []
    values = args.visualizer if isinstance(args.visualizer, (list, tuple)) else [args.visualizer]
    return ["--viz", *(str(value) for value in values)]


def _suite_child_command(
    args: argparse.Namespace,
    experiment_layout: int,
    num_envs: int,
    device: str,
    output_path: Path,
    screenshot_dir: Path | None,
) -> list[str]:
    """Build one isolated worker command for the experiment suite."""
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--env_id",
        args.env_id,
        "--physics",
        args.physics,
        "--experiment_layout",
        str(experiment_layout),
        "--num_envs",
        str(num_envs),
        "--runs",
        str(args.runs),
        "--steps",
        str(args.steps),
        "--seed",
        str(args.seed),
        "--drop_height_cm",
        str(args.drop_height_cm),
        "--device",
        device,
        "--output",
        str(output_path),
    ]
    if args.object_library_root is not None:
        command.extend(["--object_library_root", args.object_library_root])
    command.extend(_child_visualizer_args(args))
    if getattr(args, "deterministic", False):
        command.append("--deterministic")
    if args.no_screenshots:
        command.append("--no_screenshots")
    elif screenshot_dir is not None:
        command.extend(["--screenshot_dir", str(screenshot_dir)])
    return command


def run_experiment_suite(args: argparse.Namespace, output_path: Path) -> None:
    """Run every layout/device/env-count case in repeated isolated simulator processes."""
    suite_dir = output_path.with_suffix("")
    suite_dir.mkdir(parents=True, exist_ok=True)
    experiments = []
    child_env = os.environ.copy()
    child_env["ISAACLAB_DROP_SETTLEMENT_FORCE_EXIT_ON_COMPLETE"] = "1"

    for experiment_layout in args.suite_experiments:
        experiment_dir = suite_dir / f"experiment_{experiment_layout}"
        experiment_dir.mkdir(parents=True, exist_ok=True)
        device_records = {}
        device_mode_reports = {}
        for device in args.suite_devices:
            device_key = _device_key(device)
            device_dir = experiment_dir / device_key
            device_dir.mkdir(parents=True, exist_ok=True)
            mode_records = {}
            mode_reports = {}
            for mode, num_envs in (("single", 1), ("parallel", args.parallel_envs)):
                aggregate_report_path = device_dir / f"{mode}_envs{num_envs}.json"
                process_reports = []
                process_records = []
                for process_index in range(args.num_fresh_processes):
                    process_dir = device_dir / f"{mode}_envs{num_envs}" / f"fresh_process_{process_index:03d}"
                    process_dir.mkdir(parents=True, exist_ok=True)
                    report_path = process_dir / "report.json"
                    log_path = process_dir / "run.log"
                    screenshot_dir = None
                    if args.screenshot_dir is not None:
                        screenshot_dir = (
                            args.screenshot_dir
                            / f"experiment_{experiment_layout}"
                            / device_key
                            / mode
                            / f"fresh_process_{process_index:03d}"
                        )
                    command = _suite_child_command(
                        args,
                        experiment_layout,
                        num_envs,
                        device,
                        report_path,
                        screenshot_dir,
                    )
                    print(
                        f"[drop-settlement-suite] experiment {experiment_layout}/4 "
                        f"{device} {mode} ({num_envs} envs) fresh process "
                        f"{process_index + 1}/{args.num_fresh_processes}: starting simulator",
                        flush=True,
                    )
                    with log_path.open("w", encoding="utf-8") as log_file:
                        result = subprocess.run(
                            command,
                            env=child_env,
                            stdout=log_file,
                            stderr=subprocess.STDOUT,
                            check=False,
                        )
                    assert result.returncode == 0, (
                        f"Experiment {experiment_layout} {device} {mode} fresh process {process_index} "
                        f"failed with exit code {result.returncode}. See {log_path}"
                    )
                    assert report_path.is_file(), f"Experiment child did not write report: {report_path}"
                    process_report = json.loads(report_path.read_text(encoding="utf-8"))
                    process_reports.append(process_report)
                    process_records.append(
                        {
                            "fresh_process": process_index,
                            "runs": process_report["runs"],
                            "report": str(report_path),
                            "log": str(log_path),
                        }
                    )
                    print(
                        f"[drop-settlement-suite] experiment {experiment_layout}/4 "
                        f"{device} {mode} fresh process {process_index + 1}/{args.num_fresh_processes}: "
                        "simulator exited",
                        flush=True,
                    )

                aggregate_report = _merge_fresh_process_reports(process_reports)
                aggregate_paths = write_report_files(aggregate_report, aggregate_report_path)
                mode_reports[mode] = aggregate_report
                mode_records[mode] = {
                    "num_envs": num_envs,
                    "num_fresh_processes": args.num_fresh_processes,
                    "runs_per_process": args.runs,
                    "total_runs": aggregate_report["runs"],
                    "report": str(aggregate_paths["full_report"]),
                    "summary": str(aggregate_paths["summary"]),
                    "per_object_diffs": str(aggregate_paths["per_object_diffs"]),
                    "fresh_processes": process_records,
                    "fresh_process_comparisons": _compare_fresh_process_reports(process_reports),
                }
            device_mode_reports[device_key] = mode_reports
            device_records[device_key] = {
                "physics_device": device,
                "single": mode_records["single"],
                "parallel": mode_records["parallel"],
                "single_vs_parallel": _compare_single_parallel(mode_reports["single"], mode_reports["parallel"]),
            }

        reference_key = _device_key(args.suite_devices[0])
        device_comparisons = {}
        for candidate_device in args.suite_devices[1:]:
            candidate_key = _device_key(candidate_device)
            comparison_key = f"{reference_key}_vs_{candidate_key}"
            device_comparisons[comparison_key] = {
                "reference_device": args.suite_devices[0],
                "candidate_device": candidate_device,
                "single": {
                    "reproducibility_error": _compare_reproducibility_reports(
                        device_mode_reports[reference_key]["single"],
                        device_mode_reports[candidate_key]["single"],
                    ),
                    "matched_run_final_state": _compare_matched_final_states(
                        device_mode_reports[reference_key]["single"],
                        device_mode_reports[candidate_key]["single"],
                    ),
                },
                "parallel": {
                    "reproducibility_error": _compare_reproducibility_reports(
                        device_mode_reports[reference_key]["parallel"],
                        device_mode_reports[candidate_key]["parallel"],
                    ),
                    "matched_run_final_state": _compare_matched_final_states(
                        device_mode_reports[reference_key]["parallel"],
                        device_mode_reports[candidate_key]["parallel"],
                    ),
                },
            }

        experiments.append(
            {
                "experiment": experiment_layout,
                "layout": device_mode_reports[reference_key]["single"]["layout_metadata"][0]["layout"],
                "devices": device_records,
                "device_comparisons": device_comparisons,
            }
        )

    suite_report = {
        "physics_backend": args.physics,
        "deterministic_mode": device_mode_reports[reference_key]["single"]["deterministic_mode"],
        "seed": args.seed,
        "fresh_processes_per_case": args.num_fresh_processes,
        "runs_per_process": args.runs,
        "total_runs_per_case": args.num_fresh_processes * args.runs,
        "steps_per_run": args.steps,
        "step_unit": "environment_step",
        "environment_steps_per_run": args.steps,
        "decimation": device_mode_reports[reference_key]["single"]["decimation"],
        "physics_steps_per_run": device_mode_reports[reference_key]["single"]["physics_steps"],
        "physics_dt_s": device_mode_reports[reference_key]["single"]["physics_dt_s"],
        "environment_step_dt_s": device_mode_reports[reference_key]["single"]["environment_step_dt_s"],
        "simulated_duration_s_per_run": device_mode_reports[reference_key]["single"]["simulated_duration_s"],
        "drop_height_cm": args.drop_height_cm,
        "parallel_envs": args.parallel_envs,
        "physics_devices": args.suite_devices,
        "experiment_layouts": args.suite_experiments,
        "physx_enhanced_determinism": device_mode_reports[reference_key]["single"]["physx_enhanced_determinism"],
        "deterministic_rendering": bool(getattr(args, "deterministic", False)),
        "process_isolation": (
            "fresh process for every experiment/device/mode/fresh-process index; previous process fully exited"
        ),
        "worker_run_trigger": "env.reset(seed=seed)",
        "experiments": experiments,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(suite_report, indent=2) + "\n", encoding="utf-8")
    comparison_path = output_path.with_name(f"{output_path.stem}_comparison{output_path.suffix}")
    comparison_path.write_text(
        json.dumps(
            [
                {
                    "experiment": experiment["experiment"],
                    "layout": experiment["layout"],
                    "devices": {
                        device_key: {
                            "physics_device": device_record["physics_device"],
                            "single_vs_parallel": device_record["single_vs_parallel"],
                            "fresh_process_comparisons": {
                                "single": device_record["single"]["fresh_process_comparisons"],
                                "parallel": device_record["parallel"]["fresh_process_comparisons"],
                            },
                        }
                        for device_key, device_record in experiment["devices"].items()
                    },
                    "device_comparisons": experiment["device_comparisons"],
                }
                for experiment in experiments
            ],
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[drop-settlement-suite] wrote suite report: {output_path}", flush=True)
    print(f"[drop-settlement-suite] wrote comparison report: {comparison_path}", flush=True)


def inactive_object_position(object_name: str) -> tuple[float, float, float]:
    """Return a unique off-scene parking pose used by mixed-layout runs."""
    return (100.0 + 2.0 * DROP_OBJECT_NAMES.index(object_name), 100.0, 0.5)


def drop_layout_for_env_id(env_id: int, experiment_layout_index: int | None = None) -> dict:
    """Return the selected layout, or cycle layouts when none is selected."""
    layout_index = env_id % len(DROP_LAYOUTS) if experiment_layout_index is None else experiment_layout_index
    assert 0 <= layout_index < len(DROP_LAYOUTS), f"experiment_layout_index must be in [0, {len(DROP_LAYOUTS) - 1}]"
    return DROP_LAYOUTS[layout_index]


def _with_drop_height(
    position_xyz: tuple[float, float, float], drop_height_above_table_m: float
) -> tuple[float, float, float]:
    """Return a drop position with the requested tabletop-relative z height."""
    return (position_xyz[0], position_xyz[1], TABLETOP_Z_M + drop_height_above_table_m)


def get_drop_layout_metadata(
    num_envs: int,
    drop_height_above_table_m: float = DEFAULT_DROP_HEIGHT_ABOVE_TABLE_M,
    experiment_layout_index: int | None = None,
) -> list[dict]:
    """Return JSON-ready layout metadata for the requested environments."""
    metadata = []
    for env_id in range(num_envs):
        layout = drop_layout_for_env_id(env_id, experiment_layout_index)
        initial_positions = {
            object_name: _with_drop_height(position, drop_height_above_table_m)
            for object_name, position in layout["positions"].items()
        }
        metadata.append(
            {
                "env_id": env_id,
                "layout": layout["name"],
                "description": layout["description"],
                "active_objects": list(layout["positions"]),
                "initial_contact_pairs": [list(pair) for pair in layout.get("initial_contact_pairs", ())],
                "initial_positions_xyz": initial_positions,
                "drop_height_above_table_m": drop_height_above_table_m,
                "drop_height_above_table_cm": drop_height_above_table_m * 100.0,
                "tabletop_center_xy_m": TABLETOP_CENTER_XY_M,
                "tabletop_xy_bounds_m": TABLETOP_XY_BOUNDS_M,
                "tabletop_z_m": TABLETOP_Z_M,
            }
        )
    return metadata


def reset_rigid_body_root_state_by_layout(
    env,
    env_ids,
    asset_cfg,
    object_name: str,
    linear_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
    angular_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    """Reset one rigid body's root state using the configured layout."""
    import torch

    if env_ids is None:
        return

    asset = env.scene[asset_cfg.name]
    poses = []
    velocities = []
    for env_id_tensor in env_ids:
        env_id = int(env_id_tensor.item())
        layout = drop_layout_for_env_id(env_id, getattr(env.cfg, "experiment_layout_index", None))
        if object_name in layout["positions"]:
            position = _with_drop_height(
                layout["positions"][object_name],
                getattr(env.cfg, "drop_height_above_table_m", DEFAULT_DROP_HEIGHT_ABOVE_TABLE_M),
            )
        else:
            position = inactive_object_position(object_name)
        poses.append((*position, *DROP_OBJECT_ROTATIONS[object_name]))
        velocities.append((*linear_velocity, *angular_velocity))

    root_pose = torch.tensor(poses, device=env.device, dtype=torch.float32)
    root_pose[:, :3] += env.scene.env_origins[env_ids]
    root_velocity = torch.tensor(velocities, device=env.device, dtype=torch.float32)
    asset.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
    asset.write_root_velocity_to_sim_index(root_velocity=root_velocity, env_ids=env_ids)


def root_pose_in_env_frame(env, asset_cfg):
    """Return root pose as xyz plus xyzw in each environment frame."""
    root_pose = env.scene[asset_cfg.name].data.root_pose_w.torch.clone()
    root_pose[:, :3] -= env.scene.env_origins
    return root_pose


def root_velocity(env, asset_cfg):
    """Return world-frame linear and angular root velocity."""
    import torch

    asset = env.scene[asset_cfg.name]
    return torch.cat(
        [
            asset.data.root_lin_vel_w.torch.clone(),
            asset.data.root_ang_vel_w.torch.clone(),
        ],
        dim=-1,
    )


def capture_drop_state(env, object_names: tuple[str, ...] = DROP_OBJECT_NAMES) -> dict[str, dict]:
    """Capture env-local pose and velocity readouts for dropped objects."""
    import torch

    state = {}
    for object_name in object_names:
        asset = env.scene[object_name]
        pose = asset.data.root_pose_w.torch.clone()
        pose[:, :3] -= env.scene.env_origins
        velocity = torch.cat(
            [
                asset.data.root_lin_vel_w.torch.clone(),
                asset.data.root_ang_vel_w.torch.clone(),
            ],
            dim=-1,
        )
        state[object_name] = {
            "pose_xyz_xyzw": pose.cpu().tolist(),
            "velocity_xyz_rpy": velocity.cpu().tolist(),
            "linear_speed": velocity[:, :3].norm(dim=-1).cpu().tolist(),
            "angular_speed": velocity[:, 3:].norm(dim=-1).cpu().tolist(),
        }
    return state


def build_env_cfg(args: argparse.Namespace, physics_cfg: PhysicsCfg):
    """Build the standalone ManagerBasedRLEnv configuration for the selected backend."""
    import isaaclab.envs.mdp as mdp
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.envs import ManagerBasedRLEnvCfg
    from isaaclab.managers import EventTermCfg as EventTerm
    from isaaclab.managers import ObservationGroupCfg as ObsGroup
    from isaaclab.managers import ObservationTermCfg as ObsTerm
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.managers import TerminationTermCfg as DoneTerm
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim.schemas import MeshCollisionBaseCfg
    from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
    from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
    from isaaclab.utils.configclass import configclass

    arena_nucleus_dir = ISAACLAB_NUCLEUS_DIR.replace("omniverse-content-production", "omniverse-content-staging")
    object_library_root = (
        args.object_library_root
        if args.object_library_root is not None
        else f"{arena_nucleus_dir}/Arena/assets/object_library/srl_robolab_assets"
    )
    object_usd_paths = {
        "orange_01": f"{object_library_root}/objects/fruits_veggies/orange_01.usd",
        "ketchup_bottle": f"{object_library_root}/objects/hope/ketchup_bottle.usd",
        "alphabet_soup_can": f"{object_library_root}/objects/hope/alphabet_soup_can.usd",
        "spoon": f"{object_library_root}/objects/handal/spoon.usd",
        "sugar_box": f"{object_library_root}/objects/ycb/sugar_box.usd",
        "banana": f"{object_library_root}/objects/ycb/banana.usd",
        "mustard_bottle": f"{object_library_root}/objects/hope/mustard_bottle.usd",
        "mug": f"{object_library_root}/objects/ycb/mug.usd",
        "tomato_soup_can": f"{object_library_root}/objects/ycb/tomato_soup_can.usd",
        "wood_block": f"{object_library_root}/objects/ycb/wood_block.usd",
    }
    use_newton = physics_cfg.__class__.__name__ == "NewtonCfg"

    def arena_object_spawn_cfg(object_name: str, scale: tuple[float, float, float] | None = None) -> UsdFileCfg:
        spawn_cfg = UsdFileCfg(usd_path=object_usd_paths[object_name], scale=scale)
        spawn_cfg.func = _spawn_arena_object
        if use_newton:
            from isaaclab_newton.sim.schemas import NewtonMeshCollisionPropertiesCfg

            if object_name in ("banana", "spoon"):
                mesh_collision_property = MeshCollisionBaseCfg(mesh_approximation_name="boundingCube")
            else:
                mesh_collision_property = NewtonMeshCollisionPropertiesCfg(
                    mesh_approximation_name="convexHull",
                    max_hull_vertices=64,
                )
            spawn_cfg.collision_props = sim_utils.CollisionPropertiesCfg(
                mesh_collision_property=mesh_collision_property
            )
        return spawn_cfg

    def newton_bin_wall_cfg(name: str, size: tuple[float, float, float], pos: tuple[float, float, float]):
        if not use_newton:
            return None
        return AssetBaseCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}",
            spawn=sim_utils.CuboidCfg(
                size=size,
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
        )

    if use_newton:
        maple_table_cfg = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/MapleTabletop",
            spawn=sim_utils.CuboidCfg(
                size=(
                    TABLETOP_XY_BOUNDS_M[0][1] - TABLETOP_XY_BOUNDS_M[0][0],
                    TABLETOP_XY_BOUNDS_M[1][1] - TABLETOP_XY_BOUNDS_M[1][0],
                    BIN_WALL_THICKNESS_M,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(TABLETOP_CENTER_XY_M[0], TABLETOP_CENTER_XY_M[1], -BIN_WALL_THICKNESS_M / 2.0)
            ),
        )
        table_cfg = None
    else:
        maple_table_cfg = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/maple_table_robolab",
            spawn=UsdFileCfg(usd_path=f"{object_library_root}/scenes/maple_table.usda"),
        )
        table_cfg = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/maple_table_robolab/table",
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0)),
        )

    tabletop_size_x_m = TABLETOP_XY_BOUNDS_M[0][1] - TABLETOP_XY_BOUNDS_M[0][0]
    tabletop_size_y_m = TABLETOP_XY_BOUNDS_M[1][1] - TABLETOP_XY_BOUNDS_M[1][0]
    center_x_m, center_y_m = TABLETOP_CENTER_XY_M

    @configclass
    class DropSettlementSceneCfg(InteractiveSceneCfg):
        """Maple table and rigid objects loaded directly from their USD URLs."""

        maple_table_robolab = maple_table_cfg
        table = table_cfg
        bin_wall_x_positive = newton_bin_wall_cfg(
            "BinWallXPositive",
            (BIN_WALL_THICKNESS_M, tabletop_size_y_m, BIN_WALL_HEIGHT_M),
            (
                TABLETOP_XY_BOUNDS_M[0][1] + BIN_WALL_THICKNESS_M / 2.0,
                center_y_m,
                BIN_WALL_HEIGHT_M / 2.0,
            ),
        )
        bin_wall_x_negative = newton_bin_wall_cfg(
            "BinWallXNegative",
            (BIN_WALL_THICKNESS_M, tabletop_size_y_m, BIN_WALL_HEIGHT_M),
            (
                TABLETOP_XY_BOUNDS_M[0][0] - BIN_WALL_THICKNESS_M / 2.0,
                center_y_m,
                BIN_WALL_HEIGHT_M / 2.0,
            ),
        )
        bin_wall_y_positive = newton_bin_wall_cfg(
            "BinWallYPositive",
            (tabletop_size_x_m + 2.0 * BIN_WALL_THICKNESS_M, BIN_WALL_THICKNESS_M, BIN_WALL_HEIGHT_M),
            (
                center_x_m,
                TABLETOP_XY_BOUNDS_M[1][1] + BIN_WALL_THICKNESS_M / 2.0,
                BIN_WALL_HEIGHT_M / 2.0,
            ),
        )
        bin_wall_y_negative = newton_bin_wall_cfg(
            "BinWallYNegative",
            (tabletop_size_x_m + 2.0 * BIN_WALL_THICKNESS_M, BIN_WALL_THICKNESS_M, BIN_WALL_HEIGHT_M),
            (
                center_x_m,
                TABLETOP_XY_BOUNDS_M[1][0] - BIN_WALL_THICKNESS_M / 2.0,
                BIN_WALL_HEIGHT_M / 2.0,
            ),
        )
        orange_01 = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/orange_01",
            spawn=arena_object_spawn_cfg("orange_01"),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=DROP_LAYOUTS[2]["positions"]["orange_01"], rot=DROP_OBJECT_ROTATIONS["orange_01"]
            ),
        )
        ketchup_bottle = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/ketchup_bottle",
            spawn=arena_object_spawn_cfg("ketchup_bottle", scale=(0.8, 0.8, 1.2)),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=DROP_LAYOUTS[2]["positions"]["ketchup_bottle"],
                rot=DROP_OBJECT_ROTATIONS["ketchup_bottle"],
            ),
        )
        alphabet_soup_can = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/alphabet_soup_can",
            spawn=arena_object_spawn_cfg("alphabet_soup_can"),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=DROP_LAYOUTS[2]["positions"]["alphabet_soup_can"],
                rot=DROP_OBJECT_ROTATIONS["alphabet_soup_can"],
            ),
        )
        spoon = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/spoon",
            spawn=arena_object_spawn_cfg("spoon"),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=DROP_LAYOUTS[2]["positions"]["spoon"], rot=DROP_OBJECT_ROTATIONS["spoon"]
            ),
        )
        sugar_box = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/sugar_box",
            spawn=arena_object_spawn_cfg("sugar_box"),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=DROP_LAYOUTS[2]["positions"]["sugar_box"], rot=DROP_OBJECT_ROTATIONS["sugar_box"]
            ),
        )
        banana = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/banana",
            spawn=arena_object_spawn_cfg("banana"),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=DROP_LAYOUTS[2]["positions"]["banana"], rot=DROP_OBJECT_ROTATIONS["banana"]
            ),
        )
        mustard_bottle = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/mustard_bottle",
            spawn=arena_object_spawn_cfg("mustard_bottle"),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=DROP_LAYOUTS[2]["positions"]["mustard_bottle"],
                rot=DROP_OBJECT_ROTATIONS["mustard_bottle"],
            ),
        )
        mug = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/mug",
            spawn=arena_object_spawn_cfg("mug"),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=DROP_LAYOUTS[2]["positions"]["mug"], rot=DROP_OBJECT_ROTATIONS["mug"]
            ),
        )
        tomato_soup_can = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/tomato_soup_can",
            spawn=arena_object_spawn_cfg("tomato_soup_can"),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=DROP_LAYOUTS[2]["positions"]["tomato_soup_can"],
                rot=DROP_OBJECT_ROTATIONS["tomato_soup_can"],
            ),
        )
        wood_block = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/wood_block",
            spawn=arena_object_spawn_cfg("wood_block"),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=DROP_LAYOUTS[2]["positions"]["wood_block"], rot=DROP_OBJECT_ROTATIONS["wood_block"]
            ),
        )
        light = AssetBaseCfg(
            prim_path="/World/DomeLight",
            spawn=sim_utils.DomeLightCfg(color=(0.8, 0.8, 0.8), intensity=1000.0),
        )

    @configclass
    class ActionsCfg:
        """Empty action space for passive physics."""

        pass

    @configclass
    class ObservationsCfg:
        """Pose and velocity observations for every possible dropped object."""

        @configclass
        class PolicyCfg(ObsGroup):
            orange_01_pose = ObsTerm(func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("orange_01")})
            orange_01_velocity = ObsTerm(func=root_velocity, params={"asset_cfg": SceneEntityCfg("orange_01")})
            ketchup_bottle_pose = ObsTerm(
                func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("ketchup_bottle")}
            )
            ketchup_bottle_velocity = ObsTerm(
                func=root_velocity, params={"asset_cfg": SceneEntityCfg("ketchup_bottle")}
            )
            alphabet_soup_can_pose = ObsTerm(
                func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("alphabet_soup_can")}
            )
            alphabet_soup_can_velocity = ObsTerm(
                func=root_velocity, params={"asset_cfg": SceneEntityCfg("alphabet_soup_can")}
            )
            spoon_pose = ObsTerm(func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("spoon")})
            spoon_velocity = ObsTerm(func=root_velocity, params={"asset_cfg": SceneEntityCfg("spoon")})
            sugar_box_pose = ObsTerm(func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("sugar_box")})
            sugar_box_velocity = ObsTerm(func=root_velocity, params={"asset_cfg": SceneEntityCfg("sugar_box")})
            banana_pose = ObsTerm(func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("banana")})
            banana_velocity = ObsTerm(func=root_velocity, params={"asset_cfg": SceneEntityCfg("banana")})
            mustard_bottle_pose = ObsTerm(
                func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("mustard_bottle")}
            )
            mustard_bottle_velocity = ObsTerm(
                func=root_velocity, params={"asset_cfg": SceneEntityCfg("mustard_bottle")}
            )
            mug_pose = ObsTerm(func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("mug")})
            mug_velocity = ObsTerm(func=root_velocity, params={"asset_cfg": SceneEntityCfg("mug")})
            tomato_soup_can_pose = ObsTerm(
                func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("tomato_soup_can")}
            )
            tomato_soup_can_velocity = ObsTerm(
                func=root_velocity, params={"asset_cfg": SceneEntityCfg("tomato_soup_can")}
            )
            wood_block_pose = ObsTerm(func=root_pose_in_env_frame, params={"asset_cfg": SceneEntityCfg("wood_block")})
            wood_block_velocity = ObsTerm(func=root_velocity, params={"asset_cfg": SceneEntityCfg("wood_block")})

            def __post_init__(self) -> None:
                self.enable_corruption = False
                self.concatenate_terms = False

        policy: PolicyCfg = PolicyCfg()

    @configclass
    class EventsCfg:
        """Deterministic object resets selected by experiment layout."""

        reset_orange_01 = EventTerm(
            func=reset_rigid_body_root_state_by_layout,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("orange_01"), "object_name": "orange_01"},
        )
        reset_ketchup_bottle = EventTerm(
            func=reset_rigid_body_root_state_by_layout,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("ketchup_bottle"), "object_name": "ketchup_bottle"},
        )
        reset_alphabet_soup_can = EventTerm(
            func=reset_rigid_body_root_state_by_layout,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("alphabet_soup_can"), "object_name": "alphabet_soup_can"},
        )
        reset_spoon = EventTerm(
            func=reset_rigid_body_root_state_by_layout,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("spoon"), "object_name": "spoon"},
        )
        reset_sugar_box = EventTerm(
            func=reset_rigid_body_root_state_by_layout,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("sugar_box"), "object_name": "sugar_box"},
        )
        reset_banana = EventTerm(
            func=reset_rigid_body_root_state_by_layout,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("banana"), "object_name": "banana"},
        )
        reset_mustard_bottle = EventTerm(
            func=reset_rigid_body_root_state_by_layout,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("mustard_bottle"), "object_name": "mustard_bottle"},
        )
        reset_mug = EventTerm(
            func=reset_rigid_body_root_state_by_layout,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("mug"), "object_name": "mug"},
        )
        reset_tomato_soup_can = EventTerm(
            func=reset_rigid_body_root_state_by_layout,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("tomato_soup_can"), "object_name": "tomato_soup_can"},
        )
        reset_wood_block = EventTerm(
            func=reset_rigid_body_root_state_by_layout,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("wood_block"), "object_name": "wood_block"},
        )

    @configclass
    class TerminationsCfg:
        time_out = DoneTerm(func=mdp.time_out, time_out=True)

    @configclass
    class DropSettlementEnvCfg(ManagerBasedRLEnvCfg):
        scene: DropSettlementSceneCfg = DropSettlementSceneCfg(num_envs=4, env_spacing=1.5, replicate_physics=False)
        observations: ObservationsCfg = ObservationsCfg()
        actions: ActionsCfg = ActionsCfg()
        events: EventsCfg = EventsCfg()
        terminations: TerminationsCfg = TerminationsCfg()
        commands = None
        rewards = None
        curriculum = None
        drop_height_above_table_m: float = DEFAULT_DROP_HEIGHT_ABOVE_TABLE_M
        experiment_layout_index: int | None = None

        def __post_init__(self) -> None:
            self.seed = 42
            self.decimation = 8
            self.episode_length_s = 3.0
            self.sim.dt = 1 / 120
            self.sim.render_interval = self.decimation
            self.sim.physics = physics_cfg

    cfg = DropSettlementEnvCfg()
    cfg.drop_settlement_object_library_root = object_library_root
    return cfg


def reapply_viewer_cfg(env) -> None:
    """Apply the configured viewer camera after visualizer initialization."""
    unwrapped = env.unwrapped
    viewport_camera_controller = getattr(unwrapped, "viewport_camera_controller", None)
    if viewport_camera_controller is not None:
        viewport_camera_controller.update_view_location()


def front_view_camera(
    num_envs: int,
    env_spacing: float,
    tabletop_center_xy: tuple[float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return a centered front camera that frames the table grid and its floor area."""
    num_rows = int(math.ceil(num_envs / math.sqrt(num_envs)))
    num_cols = int(math.ceil(num_envs / num_rows))
    grid_width = (num_rows - 1) * env_spacing
    grid_depth = (num_cols - 1) * env_spacing
    max_grid_span = max(grid_width, grid_depth)
    camera_distance = 3.0 + 1.1 * max_grid_span
    camera_height = 1.05 + 0.2 * grid_depth
    center_x, center_y = tabletop_center_xy
    eye = (center_x, center_y - camera_distance, camera_height)
    lookat = (center_x, center_y, -0.30)
    return eye, lookat


def step_environment(env, actions, num_steps: int) -> None:
    """Advance the environment with passive zero actions."""
    for _ in range(num_steps):
        env.step(actions)


def assert_drop_state_is_finite(env, object_names: tuple[str, ...], run_index: int, step: int) -> None:
    """Raise if any active Arena object has a non-finite pose or velocity."""
    import torch

    non_finite_objects = []
    for object_name in object_names:
        asset = env.scene[object_name]
        state_tensors = (
            asset.data.root_pose_w.torch,
            asset.data.root_lin_vel_w.torch,
            asset.data.root_ang_vel_w.torch,
        )
        if not all(torch.isfinite(state_tensor).all().item() for state_tensor in state_tensors):
            non_finite_objects.append(object_name)
    if non_finite_objects:
        raise RuntimeError(
            f"Non-finite state for {', '.join(non_finite_objects)} in run {run_index} after step {step}. "
            "Check the imported mass, inertia, collision geometry, and contact-capacity warnings."
        )


def sync_viewport_to_physics_state(env) -> None:
    """Render tensor-written reset poses without advancing physics."""
    env.sim.render()


def pump_app_without_physics(app, count: int = 1) -> None:
    """Pump Kit UI/render frames without advancing physics."""
    import carb.settings

    settings = carb.settings.get_settings()
    previous_play = settings.get("/app/player/playSimulations")
    settings.set_bool("/app/player/playSimulations", False)
    for _ in range(count):
        app.update()
    if previous_play is None:
        settings.set_bool("/app/player/playSimulations", True)
    else:
        settings.set_bool("/app/player/playSimulations", bool(previous_play))


def wait_for_screenshot(app, screenshot_path: Path, max_updates: int = 60) -> None:
    """Wait for Kit to write a viewport screenshot."""
    for _ in range(max_updates):
        pump_app_without_physics(app)
        if screenshot_path.exists() and screenshot_path.stat().st_size > 0:
            return


def capture_viewport_screenshot(
    simulation_app: SimulationAppContext,
    screenshot_path: Path,
    *,
    pre_capture_updates: int = 5,
) -> Path:
    """Capture the active Kit viewport to a PNG file."""
    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

    app = simulation_app.app_launcher.app
    screenshot_path.parent.mkdir(parents=True, exist_ok=True)
    pump_app_without_physics(app, count=pre_capture_updates)
    capture_viewport_to_file(get_active_viewport(), str(screenshot_path))
    wait_for_screenshot(app, screenshot_path)
    assert screenshot_path.exists() and screenshot_path.stat().st_size > 0, (
        f"Failed to capture screenshot: {screenshot_path}"
    )
    return screenshot_path


def capture_newton_gl_screenshot(env, screenshot_path: Path) -> Path:
    """Capture the current Newton GL framebuffer to a PNG file."""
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

    env.sim.render()
    frame = None
    for _ in range(3):
        visualizer.step(0.0)
        frame = visualizer.render_rgb_array()
    assert frame is not None
    screenshot_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(screenshot_path)
    assert screenshot_path.is_file() and screenshot_path.stat().st_size > 0, (
        f"Newton GL did not write a screenshot to: {screenshot_path}"
    )
    return screenshot_path


def capture_drop_screenshot(
    env,
    simulation_app: SimulationAppContext | None,
    args: argparse.Namespace,
    screenshot_path: Path,
) -> Path:
    """Capture a drop scene with the active Kit or Newton GL visualizer."""
    if args.visualizer is not None and "kit" in args.visualizer:
        assert simulation_app is not None
        return capture_viewport_screenshot(simulation_app, screenshot_path)
    return capture_newton_gl_screenshot(env, screenshot_path)


def configure_layout_objects(cfg, experiment_layout: int | None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Remove rigid assets and manager terms unused by a fixed experiment layout."""
    if experiment_layout is None:
        return DROP_OBJECT_NAMES, ()

    layout = DROP_LAYOUTS[experiment_layout - 1]
    active_objects = tuple(layout["positions"])
    inactive_objects = tuple(name for name in DROP_OBJECT_NAMES if name not in active_objects)
    for object_name in active_objects:
        object_cfg = getattr(cfg.scene, object_name)
        object_cfg.init_state.pos = _with_drop_height(
            layout["positions"][object_name],
            cfg.drop_height_above_table_m,
        )
        object_cfg.init_state.rot = DROP_OBJECT_ROTATIONS[object_name]
    for object_name in inactive_objects:
        setattr(cfg.scene, object_name, None)
        setattr(cfg.observations.policy, f"{object_name}_pose", None)
        setattr(cfg.observations.policy, f"{object_name}_velocity", None)
        setattr(cfg.events, f"reset_{object_name}", None)
    return active_objects, inactive_objects


def create_env(args: argparse.Namespace, physics_cfg: PhysicsCfg):
    """Create the standalone native Lab drop-settlement env."""
    from isaaclab.envs import ManagerBasedRLEnv

    device = getattr(args, "device", "cuda:0")
    cfg = build_env_cfg(args, physics_cfg)
    cfg.sim.device = device
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.drop_height_above_table_m = args.drop_height_cm / 100.0
    cfg.experiment_layout_index = None if args.experiment_layout is None else args.experiment_layout - 1
    # Trials are delimited only by the explicit seeded reset in run_measurement().
    cfg.terminations.time_out = None
    enabled_objects, disabled_objects = configure_layout_objects(cfg, args.experiment_layout)
    if args.physics == "newton_mjwarp" and args.experiment_layout in (2, 4):
        safe_layout = DROP_LAYOUTS[args.experiment_layout - 2]
        cfg.experiment_layout_index = args.experiment_layout - 2
        for object_name in enabled_objects:
            object_cfg = getattr(cfg.scene, object_name)
            object_cfg.init_state.pos = _with_drop_height(
                safe_layout["positions"][object_name],
                cfg.drop_height_above_table_m,
            )
            object_cfg.init_state.rot = DROP_OBJECT_ROTATIONS[object_name]
    viewer_eye, viewer_lookat = front_view_camera(
        args.num_envs,
        cfg.scene.env_spacing,
        TABLETOP_CENTER_XY_M,
    )
    if args.physics == "newton_mjwarp":
        from isaaclab.visualizers import VisualizerCfg

        cfg.sim.default_visualizer_cfg = VisualizerCfg(eye=viewer_eye, lookat=viewer_lookat, focal_length=18.0)
    else:
        cfg.viewer.eye = viewer_eye
        cfg.viewer.lookat = viewer_lookat
        cfg.viewer.origin_type = "world"
    env = ManagerBasedRLEnv(cfg=cfg)
    env.cfg.experiment_layout_index = None if args.experiment_layout is None else args.experiment_layout - 1
    env.drop_settlement_enabled_objects = enabled_objects
    env.drop_settlement_disabled_objects = disabled_objects
    reapply_viewer_cfg(env)
    return env


def run_measurement(
    env,
    args: argparse.Namespace,
    simulation_app: SimulationAppContext | None,
    screenshot_dir: Path | None,
) -> dict[str, Any]:
    """Run repeated reset-triggered trials and return a JSON-ready report."""
    import torch

    runs = []
    screenshots = []
    experiment_layout_index = None if args.experiment_layout is None else args.experiment_layout - 1
    layout_metadata = get_drop_layout_metadata(
        args.num_envs,
        args.drop_height_cm / 100.0,
        experiment_layout_index,
    )
    zero_actions = torch.zeros(env.action_space.shape, device=env.device)
    with torch.inference_mode():
        for run_idx in range(args.runs):
            # Every trial reuses this env and the surrounding SimulationApp; reset is the trial trigger.
            env.reset(seed=args.seed)
            assert_drop_state_is_finite(env, env.drop_settlement_enabled_objects, run_idx, 0)
            screenshot_record = {"run": run_idx}
            if screenshot_dir is not None:
                sync_viewport_to_physics_state(env)
                init_path = capture_drop_screenshot(
                    env,
                    simulation_app,
                    args,
                    screenshot_dir / f"run_{run_idx:03d}_init.png",
                )
                screenshot_record["init"] = str(init_path)
            step_environment(env, zero_actions, args.steps)
            assert_drop_state_is_finite(env, env.drop_settlement_enabled_objects, run_idx, args.steps)
            if screenshot_dir is not None:
                final_path = capture_drop_screenshot(
                    env,
                    simulation_app,
                    args,
                    screenshot_dir / f"run_{run_idx:03d}_final.png",
                )
                screenshot_record["final"] = str(final_path)
            run_state = capture_drop_state(env, object_names=env.drop_settlement_enabled_objects)
            runs.append(run_state)
            if screenshot_dir is not None:
                screenshots.append(screenshot_record)
            print(f"[drop-settlement] completed run {run_idx + 1}/{args.runs}", flush=True)

    viewer_cfg = env.cfg.sim.default_visualizer_cfg if args.physics == "newton_mjwarp" else env.cfg.viewer
    return {
        "env_id": args.env_id,
        "physics_backend": args.physics,
        "deterministic_mode": getattr(env.cfg.sim.physics, "deterministic_mode", None),
        "seed": args.seed,
        "experiment_layout": args.experiment_layout,
        "num_envs": args.num_envs,
        "runs": args.runs,
        "steps": args.steps,
        "step_unit": "environment_step",
        "environment_steps": args.steps,
        "decimation": env.cfg.decimation,
        "physics_steps": args.steps * env.cfg.decimation,
        "physics_dt_s": env.physics_dt,
        "environment_step_dt_s": env.step_dt,
        "simulated_duration_s": args.steps * env.step_dt,
        "drop_height_cm": args.drop_height_cm,
        "physics_device": str(getattr(args, "device", "cuda:0")),
        "physx_enhanced_determinism": bool(getattr(env.cfg.sim.physics, "enable_enhanced_determinism", False)),
        "deterministic_rendering": bool(getattr(args, "deterministic", False)),
        "viewer": {
            "view": "front_all_tables_and_floor",
            "eye": list(viewer_cfg.eye),
            "lookat": list(viewer_cfg.lookat),
        },
        "script_path": str(Path(__file__).resolve()),
        "object_library_root": env.cfg.drop_settlement_object_library_root,
        "run_trigger": "env.reset(seed=seed)",
        "same_simapp_instance": True,
        "same_env_instance": True,
        "enabled_objects": list(env.drop_settlement_enabled_objects),
        "disabled_objects": list(env.drop_settlement_disabled_objects),
        "layout_metadata": layout_metadata,
        "summary": summarize_reproducibility(runs, layout_metadata),
        "per_object_diffs": diff_reproducibility(runs, layout_metadata),
        "screenshots": screenshots,
        "run_states": runs,
    }


def keep_gui_open(env, simulation_app: SimulationAppContext) -> None:
    """Keep the final settled scene visible until Kit closes."""
    import torch

    zero_actions = torch.zeros(env.action_space.shape, device=env.device)
    print("[drop-settlement] Kit GUI is open. Close the Kit window or press Ctrl-C to exit.", flush=True)
    try:
        while simulation_app.is_running() and not simulation_app.is_exiting():
            step_environment(env, zero_actions, 1)
    except KeyboardInterrupt:
        print("\n[drop-settlement] Exiting.", flush=True)


def _make_physics_cfg(args: argparse.Namespace) -> PhysicsCfg:
    """Return the configured PhysX or Newton MJWarp backend."""
    if args.physics == "isaacsim_physx":
        from isaaclab_physx.physics import PhysxCfg

        return PhysxCfg(enable_enhanced_determinism=True)

    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    return NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=1000,
            nconmax=1000,
            ls_iterations=20,
            cone="elliptic",
            integrator="implicitfast",
            use_mujoco_contacts=True,
            disable_sensors=True,
        ),
        num_substeps=1,
        debug_mode=False,
        use_cuda_graph=False,
        deterministic_mode="run_to_run",
    )


def _run_single_measurement(
    args: argparse.Namespace,
    physics_cfg: PhysicsCfg,
    output_path: Path,
    screenshot_dir: Path | None,
    simulation_app: SimulationAppContext | None,
) -> None:
    """Create one environment and write its reproducibility report."""
    env = create_env(args, physics_cfg)
    try:
        report = run_measurement(env, args, simulation_app, screenshot_dir)
        print_diff_summary(report)
        print_report_paths(write_report_files(report, output_path))
        if screenshot_dir is not None:
            print(f"[drop-settlement] wrote screenshots: {screenshot_dir}", flush=True)
        if args.keep_gui_open:
            assert simulation_app is not None
            keep_gui_open(env, simulation_app)
    finally:
        env.close()


def main() -> None:
    """Run the reproducibility measurement."""
    args = parse_args()
    output_path = args.output if args.output is not None else default_report_path(args)
    if args.run_all_experiments:
        run_experiment_suite(args, output_path)
        return
    screenshot_dir = resolve_screenshot_dir(args, output_path)
    requested_physics_cfg = _make_physics_cfg(args)
    if args.physics == "isaacsim_physx":
        require_full_isaac_sim_runtime()
        with SimulationAppContext(args) as simulation_app:
            _run_single_measurement(args, requested_physics_cfg, output_path, screenshot_dir, simulation_app)
        return

    with launch_simulation(cfg=requested_physics_cfg, launcher_args=args) as physics_cfg:
        assert physics_cfg is not None
        sys.__stderr__.write(f"{STARTUP_COMPLETE_MARKER} (Newton MJWarp)\n")
        sys.__stderr__.flush()
        _run_single_measurement(args, physics_cfg, output_path, screenshot_dir, None)

    if os.environ.get("ISAACLAB_DROP_SETTLEMENT_FORCE_EXIT_ON_COMPLETE") == "1":
        print("Force-exiting subprocess (ISAACLAB_DROP_SETTLEMENT_FORCE_EXIT_ON_COMPLETE=1)")
        sys.stdout.flush()
        sys.stderr.flush()
        _kill_child_processes()
        os._exit(0)


if __name__ == "__main__":
    main()

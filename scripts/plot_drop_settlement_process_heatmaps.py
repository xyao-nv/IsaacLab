# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Generate pose-error heatmaps from saved drop-settlement JSON.

This script only reads existing JSON reports and does not import Isaac Lab or
launch Isaac Sim. It accepts Arena process reports and Newton primitive-drop
benchmark reports.

Example:
    python scripts/plot_drop_settlement_process_heatmaps.py \
        outputs/drop_settlement/four_experiments_fresh.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

DEFAULT_POSITION_TOLERANCE_M = 5.0e-3
DEFAULT_ORIENTATION_TOLERANCE_RAD = math.radians(5.0)


def parse_args() -> argparse.Namespace:
    """Parse report and plotting arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        type=Path,
        help="Suite JSON or one aggregate/full measurement report JSON.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Directory for PNG heatmaps and manifest JSON.",
    )
    parser.add_argument(
        "--position_tolerance_m",
        type=float,
        default=DEFAULT_POSITION_TOLERANCE_M,
        help="Position L2 threshold in meters (default: 0.005).",
    )
    parser.add_argument(
        "--orientation_tolerance_rad",
        type=float,
        default=DEFAULT_ORIENTATION_TOLERANCE_RAD,
        help="Sign-invariant quaternion-angle threshold in radians (default: 5 degrees).",
    )
    parser.add_argument("--devices", nargs="+", default=None, help="Only plot selected suite devices.")
    parser.add_argument(
        "--experiments",
        nargs="+",
        type=int,
        default=None,
        help="Only plot selected experiments.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("single", "parallel"),
        default=("single", "parallel"),
        help="Suite modes to plot (default: single parallel).",
    )
    args = parser.parse_args()
    assert args.position_tolerance_m >= 0.0, "position_tolerance_m must be non-negative"
    assert args.orientation_tolerance_rad >= 0.0, "orientation_tolerance_rad must be non-negative"
    args.input = args.input.expanduser().resolve()
    assert args.input.is_file(), f"Input report does not exist: {args.input}"
    if args.output_dir is None:
        args.output_dir = args.input.with_name(f"{args.input.stem}_process_heatmaps")
    else:
        args.output_dir = args.output_dir.expanduser().resolve()
    return args


def position_l2(reference: list[float], candidate: list[float]) -> float:
    """Return Euclidean position error in meters."""
    return math.sqrt(sum((float(y) - float(x)) ** 2 for x, y in zip(reference, candidate, strict=True)))


def quaternion_angle(reference: list[float], candidate: list[float]) -> float:
    """Return sign-invariant quaternion angular error in radians."""
    if reference == candidate:
        return 0.0
    reference_norm = math.sqrt(sum(float(value) ** 2 for value in reference))
    candidate_norm = math.sqrt(sum(float(value) ** 2 for value in candidate))
    assert reference_norm > 0.0 and candidate_norm > 0.0, "quaternion norms must be positive"
    dot = abs(
        sum(float(x) * float(y) for x, y in zip(reference, candidate, strict=True)) / (reference_norm * candidate_norm)
    )
    return 2.0 * math.acos(min(1.0, max(-1.0, dot)))


def mean_position(positions: list[list[float]]) -> list[float]:
    """Return the component-wise mean position."""
    assert positions, "at least one position is required"
    return [sum(float(position[index]) for position in positions) / len(positions) for index in range(3)]


def mean_quaternion(reference: list[float], quaternions: list[list[float]]) -> list[float]:
    """Return the normalized sign-aligned quaternion mean."""
    assert quaternions, "at least one quaternion is required"
    reference_norm = math.sqrt(sum(float(value) ** 2 for value in reference))
    assert reference_norm > 0.0, "reference quaternion norm must be positive"
    normalized_reference = [float(value) / reference_norm for value in reference]
    aligned_quaternions = []
    for quaternion in quaternions:
        norm = math.sqrt(sum(float(value) ** 2 for value in quaternion))
        assert norm > 0.0, "quaternion norm must be positive"
        normalized = [float(value) / norm for value in quaternion]
        if sum(x * y for x, y in zip(normalized_reference, normalized, strict=True)) < 0.0:
            normalized = [-value for value in normalized]
        aligned_quaternions.append(normalized)
    component_mean = [
        sum(quaternion[index] for quaternion in aligned_quaternions) / len(aligned_quaternions) for index in range(4)
    ]
    mean_norm = math.sqrt(sum(value**2 for value in component_mean))
    assert mean_norm > 0.0, "mean quaternion norm must be positive"
    return [value / mean_norm for value in component_mean]


def _matches_device_filter(device_key: str, device_name: str, requested: list[str] | None) -> bool:
    """Return whether a suite device matches the optional filter."""
    if requested is None:
        return True
    aliases = {device_key, device_name, device_name.replace(":", "_")}
    return any(item in aliases for item in requested)


def _resolve_mode_report_path(
    suite_path: Path,
    experiment_number: int,
    device_key: str,
    mode: str,
    mode_record: dict[str, Any],
) -> Path:
    """Resolve one suite mode's aggregate report path."""
    recorded_path = Path(mode_record["report"]).expanduser()
    if recorded_path.is_file():
        return recorded_path.resolve()
    fallback = (
        suite_path.with_suffix("")
        / f"experiment_{experiment_number}"
        / device_key
        / f"{mode}_envs{int(mode_record['num_envs'])}.json"
    )
    assert fallback.is_file(), f"Could not find report at {recorded_path} or {fallback}"
    return fallback.resolve()


def collect_cases(
    input_path: Path,
    data: dict[str, Any],
    *,
    devices: list[str] | None,
    experiments: list[int] | None,
    modes: tuple[str, ...] | list[str],
) -> list[tuple[str, tuple[str, ...], Path, dict[str, Any]]]:
    """Collect aggregate reports and output path components."""
    if "run_states" in data:
        return [(input_path.stem, (input_path.stem,), input_path, data)]

    assert "experiments" in data, "Input must be a suite JSON or a full report with run_states"
    cases = []
    for experiment in data["experiments"]:
        experiment_number = int(experiment["experiment"])
        if experiments is not None and experiment_number not in experiments:
            continue
        for device_key, device_record in experiment["devices"].items():
            device_name = str(device_record["physics_device"])
            if not _matches_device_filter(device_key, device_name, devices):
                continue
            for mode in modes:
                mode_record = device_record[mode]
                report_path = _resolve_mode_report_path(
                    input_path,
                    experiment_number,
                    device_key,
                    mode,
                    mode_record,
                )
                report = json.loads(report_path.read_text(encoding="utf-8"))
                label = f"experiment {experiment_number} | {device_name} | {mode}"
                output_parts = (f"experiment_{experiment_number}", device_key, mode)
                cases.append((label, output_parts, report_path, report))
    assert cases, "No reports matched the requested filters"
    return cases


def collect_single_parallel_pairs(
    input_path: Path,
    data: dict[str, Any],
    *,
    devices: list[str] | None,
    experiments: list[int] | None,
) -> list[tuple[str, tuple[str, ...], Path, dict[str, Any], Path, dict[str, Any]]]:
    """Collect matching single and parallel aggregate reports from a suite."""
    if "run_states" in data:
        return []

    pairs = []
    for experiment in data["experiments"]:
        experiment_number = int(experiment["experiment"])
        if experiments is not None and experiment_number not in experiments:
            continue
        for device_key, device_record in experiment["devices"].items():
            device_name = str(device_record["physics_device"])
            if not _matches_device_filter(device_key, device_name, devices):
                continue
            single_path = _resolve_mode_report_path(
                input_path,
                experiment_number,
                device_key,
                "single",
                device_record["single"],
            )
            parallel_path = _resolve_mode_report_path(
                input_path,
                experiment_number,
                device_key,
                "parallel",
                device_record["parallel"],
            )
            label = f"experiment {experiment_number} | {device_name} | single and parallel mean"
            pairs.append(
                (
                    label,
                    (f"experiment_{experiment_number}", device_key, "single_vs_parallel"),
                    single_path,
                    json.loads(single_path.read_text(encoding="utf-8")),
                    parallel_path,
                    json.loads(parallel_path.read_text(encoding="utf-8")),
                )
            )
    return pairs


def process_run_groups(report: dict[str, Any]) -> list[tuple[int, list[dict[str, Any]]]]:
    """Split flattened run states into fresh-process groups."""
    run_states = report["run_states"]
    process_ranges = report.get("fresh_process_run_ranges")
    if not process_ranges:
        return [(0, run_states)]

    groups = []
    for process_range in sorted(process_ranges, key=lambda item: int(item["fresh_process"])):
        process_index = int(process_range["fresh_process"])
        run_start = int(process_range["aggregate_run_start"])
        run_stop = int(process_range["aggregate_run_stop_exclusive"])
        assert 0 <= run_start < run_stop <= len(run_states), "invalid fresh-process run range"
        groups.append((process_index, run_states[run_start:run_stop]))
    return groups


def render_environment_heatmap(
    *,
    output_path: Path,
    title: str,
    process_labels: list[str],
    run_labels: list[str],
    position_errors_m: list[list[float]],
    orientation_errors_rad: list[list[float]],
    position_tolerance_m: float,
    orientation_tolerance_rad: float,
    row_axis_label: str = "Fresh process (one-based indexing)",
) -> None:
    """Render one annotated pass/fail heatmap."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    passed = [
        [
            position_error <= position_tolerance_m and orientation_error <= orientation_tolerance_rad
            for position_error, orientation_error in zip(position_row, orientation_row, strict=True)
        ]
        for position_row, orientation_row in zip(position_errors_m, orientation_errors_rad, strict=True)
    ]
    columns = len(run_labels)
    rows = len(process_labels)
    figure_width = max(8.0, 1.8 * columns + 3.0)
    figure_height = max(5.0, 1.0 * rows + 2.8)
    figure, axis = plt.subplots(figsize=(figure_width, figure_height), constrained_layout=True)
    axis.imshow(
        [[int(value) for value in row] for row in passed],
        cmap=ListedColormap(["#ef9a9a", "#81c784"]),
        vmin=0,
        vmax=1,
        aspect="auto",
    )
    axis.set_xticks(range(columns), labels=run_labels)
    axis.set_yticks(range(rows), labels=process_labels)
    axis.set_xlabel("Run (one-based indexing)")
    axis.set_ylabel(row_axis_label)
    axis.set_title(title)
    axis.set_xticks([index - 0.5 for index in range(columns + 1)], minor=True)
    axis.set_yticks([index - 0.5 for index in range(rows + 1)], minor=True)
    axis.grid(which="minor", color="white", linewidth=1.5)
    axis.tick_params(which="minor", bottom=False, left=False)

    for row_index in range(rows):
        for column_index in range(columns):
            position_mm = position_errors_m[row_index][column_index] * 1000.0
            orientation_degrees = math.degrees(orientation_errors_rad[row_index][column_index])
            axis.text(
                column_index,
                row_index,
                f"{position_mm:.3g} mm\n{orientation_degrees:.3g} deg",
                ha="center",
                va="center",
                fontsize=7,
                color="#17351f" if passed[row_index][column_index] else "#571515",
            )

    axis.legend(
        handles=(
            Patch(facecolor="#81c784", label="position and quaternion pass"),
            Patch(facecolor="#ef9a9a", label="position or quaternion fails"),
        ),
        title=(
            f"Pass thresholds: position <= {position_tolerance_m * 1000.0:.6g} mm, "
            f"quaternion angle <= {math.degrees(orientation_tolerance_rad):.6g} deg"
        ),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        frameon=False,
        ncol=2,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def process_primitive_benchmark(
    *,
    report_path: Path,
    report: dict[str, Any],
    output_dir: Path,
    experiments: list[int] | None,
    position_tolerance_m: float,
    orientation_tolerance_rad: float,
) -> list[dict[str, Any]]:
    """Generate per-experiment heatmaps from a Newton primitive-drop report."""
    trials_by_experiment: dict[int, list[dict[str, Any]]] = {}
    for trial in report["trials"]:
        experiment = int(trial["experiment"])
        if experiments is None or experiment in experiments:
            trials_by_experiment.setdefault(experiment, []).append(trial)
    assert trials_by_experiment, "No primitive benchmark trials matched the requested experiments"

    layout_names = {int(layout["experiment"]): str(layout["name"]) for layout in report.get("layouts", [])}
    records = []
    for experiment, trials in sorted(trials_by_experiment.items()):
        trials.sort(key=lambda trial: int(trial["run"]))
        reference_trial = trials[0]
        reference_run = int(reference_trial["run"])
        run_labels = [f"R{int(trial['run']) + 1}" for trial in trials]
        reference_states = {int(state["env_id"]): state for state in reference_trial["final_state"]}
        assert all(
            {int(state["env_id"]) for state in trial["final_state"]} == set(reference_states) for trial in trials
        ), "all primitive benchmark runs must contain matching environments"

        for env_id, reference_state in sorted(reference_states.items()):
            object_names = list(reference_state["objects"])
            position_errors_m = []
            orientation_errors_rad = []
            for object_name in object_names:
                reference_pose = reference_state["objects"][object_name]["pose_xyz_xyzw"]
                object_position_errors = []
                object_orientation_errors = []
                for trial in trials:
                    state = next(state for state in trial["final_state"] if int(state["env_id"]) == env_id)
                    pose = state["objects"][object_name]["pose_xyz_xyzw"]
                    object_position_errors.append(position_l2(reference_pose[:3], pose[:3]))
                    object_orientation_errors.append(quaternion_angle(reference_pose[3:], pose[3:]))
                position_errors_m.append(object_position_errors)
                orientation_errors_rad.append(object_orientation_errors)

            layout_name = layout_names.get(experiment, f"experiment_{experiment}")
            output_path = output_dir / f"experiment_{experiment}" / f"env_{env_id + 1}.png"
            render_environment_heatmap(
                output_path=output_path,
                title=(f"Experiment {experiment}: {layout_name} | env {env_id + 1} | reference R{reference_run + 1}"),
                process_labels=object_names,
                run_labels=run_labels,
                position_errors_m=position_errors_m,
                orientation_errors_rad=orientation_errors_rad,
                position_tolerance_m=position_tolerance_m,
                orientation_tolerance_rad=orientation_tolerance_rad,
                row_axis_label="Primitive",
            )
            pass_matrix = [
                [
                    position_error <= position_tolerance_m and orientation_error <= orientation_tolerance_rad
                    for position_error, orientation_error in zip(position_row, orientation_row, strict=True)
                ]
                for position_row, orientation_row in zip(position_errors_m, orientation_errors_rad, strict=True)
            ]
            records.append(
                {
                    "case": f"experiment {experiment}: {layout_name}",
                    "report": str(report_path),
                    "env": env_id + 1,
                    "reference": f"R{reference_run + 1}",
                    "heatmap": str(output_path),
                    "all_cells_pass": all(value for row in pass_matrix for value in row),
                    "passing_cells": sum(value for row in pass_matrix for value in row),
                    "total_cells": sum(len(row) for row in pass_matrix),
                    "max_position_l2_error_m": max(value for row in position_errors_m for value in row),
                    "max_quaternion_angle_error_rad": max(value for row in orientation_errors_rad for value in row),
                }
            )
    return records


def process_primitive_suite_case(
    *,
    report_path: Path,
    report: dict[str, Any],
    output_dir: Path,
    output_parts: tuple[str, ...],
    case_label: str,
    experiments: list[int] | None,
    position_tolerance_m: float,
    orientation_tolerance_rad: float,
) -> list[dict[str, Any]]:
    """Generate process-by-run heatmaps for one primitive suite case."""
    trials_by_experiment: dict[int, list[dict[str, Any]]] = {}
    for trial in report["trials"]:
        experiment = int(trial["experiment"])
        if experiments is None or experiment in experiments:
            trials_by_experiment.setdefault(experiment, []).append(trial)
    assert trials_by_experiment, "No primitive suite trials matched the requested experiments"

    records = []
    for experiment, trials in sorted(trials_by_experiment.items()):
        trials.sort(key=lambda trial: (int(trial["fresh_process"]), int(trial["process_run"])))
        process_indices = sorted({int(trial["fresh_process"]) for trial in trials})
        runs_per_process = int(report["runs_per_process"])
        grouped_trials = {
            process_index: [trial for trial in trials if int(trial["fresh_process"]) == process_index]
            for process_index in process_indices
        }
        assert all(len(process_trials) == runs_per_process for process_trials in grouped_trials.values()), (
            "every fresh process must contain the expected number of trials"
        )
        reference_trial = grouped_trials[process_indices[0]][0]
        reference_states = {int(state["env_id"]): state for state in reference_trial["final_state"]}
        process_labels = [f"P{process_index + 1}" for process_index in process_indices]
        run_labels = [f"R{run_index + 1}" for run_index in range(runs_per_process)]

        for env_id, reference_state in sorted(reference_states.items()):
            object_names = list(reference_state["objects"])
            position_errors_m = []
            orientation_errors_rad = []
            for process_index in process_indices:
                process_position_errors = []
                process_orientation_errors = []
                for trial in grouped_trials[process_index]:
                    state = next(state for state in trial["final_state"] if int(state["env_id"]) == env_id)
                    object_position_errors = []
                    object_orientation_errors = []
                    for object_name in object_names:
                        reference_pose = reference_state["objects"][object_name]["pose_xyz_xyzw"]
                        pose = state["objects"][object_name]["pose_xyz_xyzw"]
                        object_position_errors.append(position_l2(reference_pose[:3], pose[:3]))
                        object_orientation_errors.append(quaternion_angle(reference_pose[3:], pose[3:]))
                    process_position_errors.append(sum(object_position_errors) / len(object_names))
                    process_orientation_errors.append(sum(object_orientation_errors) / len(object_names))
                position_errors_m.append(process_position_errors)
                orientation_errors_rad.append(process_orientation_errors)

            output_path = output_dir.joinpath(*output_parts, f"experiment_{experiment}", f"env_{env_id + 1}.png")
            render_environment_heatmap(
                output_path=output_path,
                title=(
                    f"Experiment {experiment} | {case_label} | env {env_id + 1} | "
                    "mean over primitives | reference P1/R1"
                ),
                process_labels=process_labels,
                run_labels=run_labels,
                position_errors_m=position_errors_m,
                orientation_errors_rad=orientation_errors_rad,
                position_tolerance_m=position_tolerance_m,
                orientation_tolerance_rad=orientation_tolerance_rad,
            )
            pass_matrix = [
                [
                    position_error <= position_tolerance_m and orientation_error <= orientation_tolerance_rad
                    for position_error, orientation_error in zip(position_row, orientation_row, strict=True)
                ]
                for position_row, orientation_row in zip(position_errors_m, orientation_errors_rad, strict=True)
            ]
            records.append(
                {
                    "case": f"experiment {experiment} | {case_label}",
                    "report": str(report_path),
                    "env": env_id + 1,
                    "reference": "P1/R1, matching environment",
                    "value": "mean pose error across active primitives",
                    "heatmap": str(output_path),
                    "all_cells_pass": all(value for row in pass_matrix for value in row),
                    "passing_cells": sum(value for row in pass_matrix for value in row),
                    "total_cells": sum(len(row) for row in pass_matrix),
                    "max_mean_position_l2_error_m": max(value for row in position_errors_m for value in row),
                    "max_mean_quaternion_angle_error_rad": max(
                        value for row in orientation_errors_rad for value in row
                    ),
                }
            )
    return records


def process_primitive_single_parallel_pair(
    *,
    single_path: Path,
    single_report: dict[str, Any],
    parallel_path: Path,
    parallel_report: dict[str, Any],
    output_dir: Path,
    device_key: str,
    device: str,
    experiments: list[int] | None,
    position_tolerance_m: float,
    orientation_tolerance_rad: float,
) -> list[dict[str, Any]]:
    """Combine primitive single and mean-parallel process rows in each heatmap."""
    records = []
    available_experiments = sorted({int(trial["experiment"]) for trial in single_report["trials"]})
    for experiment in available_experiments:
        if experiments is not None and experiment not in experiments:
            continue
        single_trials = sorted(
            (trial for trial in single_report["trials"] if int(trial["experiment"]) == experiment),
            key=lambda trial: (int(trial["fresh_process"]), int(trial["process_run"])),
        )
        parallel_trials = sorted(
            (trial for trial in parallel_report["trials"] if int(trial["experiment"]) == experiment),
            key=lambda trial: (int(trial["fresh_process"]), int(trial["process_run"])),
        )
        single_by_key = {(int(trial["fresh_process"]), int(trial["process_run"])): trial for trial in single_trials}
        parallel_by_key = {(int(trial["fresh_process"]), int(trial["process_run"])): trial for trial in parallel_trials}
        assert single_by_key.keys() == parallel_by_key.keys(), "single and parallel trials must match"
        process_indices = sorted({key[0] for key in single_by_key})
        runs_per_process = int(single_report["runs_per_process"])
        baseline_state = single_by_key[(process_indices[0], 0)]["final_state"][0]
        object_names = list(baseline_state["objects"])
        process_labels = []
        position_errors_m = []
        orientation_errors_rad = []

        for process_index in process_indices:
            process_labels.append(f"Single P{process_index + 1}")
            position_row = []
            orientation_row = []
            for run_index in range(runs_per_process):
                state = single_by_key[(process_index, run_index)]["final_state"][0]
                object_position_errors = []
                object_orientation_errors = []
                for object_name in object_names:
                    baseline_pose = baseline_state["objects"][object_name]["pose_xyz_xyzw"]
                    pose = state["objects"][object_name]["pose_xyz_xyzw"]
                    object_position_errors.append(position_l2(baseline_pose[:3], pose[:3]))
                    object_orientation_errors.append(quaternion_angle(baseline_pose[3:], pose[3:]))
                position_row.append(sum(object_position_errors) / len(object_names))
                orientation_row.append(sum(object_orientation_errors) / len(object_names))
            position_errors_m.append(position_row)
            orientation_errors_rad.append(orientation_row)

        for process_index in process_indices:
            process_labels.append(f"Parallel mean P{process_index + 1}")
            position_row = []
            orientation_row = []
            for run_index in range(runs_per_process):
                states = parallel_by_key[(process_index, run_index)]["final_state"]
                object_position_errors = []
                object_orientation_errors = []
                for object_name in object_names:
                    baseline_pose = baseline_state["objects"][object_name]["pose_xyz_xyzw"]
                    poses = [state["objects"][object_name]["pose_xyz_xyzw"] for state in states]
                    averaged_position = mean_position([pose[:3] for pose in poses])
                    averaged_quaternion = mean_quaternion(baseline_pose[3:], [pose[3:] for pose in poses])
                    object_position_errors.append(position_l2(baseline_pose[:3], averaged_position))
                    object_orientation_errors.append(quaternion_angle(baseline_pose[3:], averaged_quaternion))
                position_row.append(sum(object_position_errors) / len(object_names))
                orientation_row.append(sum(object_orientation_errors) / len(object_names))
            position_errors_m.append(position_row)
            orientation_errors_rad.append(orientation_row)

        run_labels = [f"R{run_index + 1}" for run_index in range(runs_per_process)]
        output_path = output_dir / device_key / "single_vs_parallel" / f"experiment_{experiment}.png"
        render_environment_heatmap(
            output_path=output_path,
            title=(
                f"Experiment {experiment} | {device} | single and parallel mean | "
                "mean over primitives | baseline single P1/R1"
            ),
            process_labels=process_labels,
            run_labels=run_labels,
            position_errors_m=position_errors_m,
            orientation_errors_rad=orientation_errors_rad,
            position_tolerance_m=position_tolerance_m,
            orientation_tolerance_rad=orientation_tolerance_rad,
        )
        pass_matrix = [
            [
                position_error <= position_tolerance_m and orientation_error <= orientation_tolerance_rad
                for position_error, orientation_error in zip(position_row, orientation_row, strict=True)
            ]
            for position_row, orientation_row in zip(position_errors_m, orientation_errors_rad, strict=True)
        ]
        records.append(
            {
                "case": f"experiment {experiment} | {device} | single and parallel mean",
                "single_report": str(single_path),
                "parallel_report": str(parallel_path),
                "reference": "single P1/R1",
                "parallel_value": "mean pose across environments, then mean error across active primitives",
                "heatmap": str(output_path),
                "all_cells_pass": all(value for row in pass_matrix for value in row),
                "passing_cells": sum(value for row in pass_matrix for value in row),
                "total_cells": sum(len(row) for row in pass_matrix),
                "max_mean_position_l2_error_m": max(value for row in position_errors_m for value in row),
                "max_mean_quaternion_angle_error_rad": max(value for row in orientation_errors_rad for value in row),
            }
        )
    return records


def process_case(
    *,
    label: str,
    output_parts: tuple[str, ...],
    report_path: Path,
    report: dict[str, Any],
    output_dir: Path,
    position_tolerance_m: float,
    orientation_tolerance_rad: float,
) -> list[dict[str, Any]]:
    """Generate every environment heatmap for one experiment/device/mode case."""
    process_groups = process_run_groups(report)
    assert process_groups and process_groups[0][1], f"No run states found in {report_path}"
    reference_run = process_groups[0][1][0]
    runs_per_process = len(process_groups[0][1])
    assert all(len(process_runs) == runs_per_process for _, process_runs in process_groups), (
        "all fresh processes must contain the same number of runs"
    )
    process_labels = [f"P{process_index + 1}" for process_index, _ in process_groups]
    run_labels = [f"R{run_index + 1}" for run_index in range(runs_per_process)]
    records = []

    for layout in report["layout_metadata"]:
        env_id = int(layout["env_id"])
        active_objects = list(layout["active_objects"])
        position_errors_m = []
        orientation_errors_rad = []
        for _, process_runs in process_groups:
            process_position_errors = []
            process_orientation_errors = []
            for run_state in process_runs:
                object_position_errors = []
                object_orientation_errors = []
                for object_name in active_objects:
                    reference_pose = reference_run[object_name]["pose_xyz_xyzw"][env_id]
                    pose = run_state[object_name]["pose_xyz_xyzw"][env_id]
                    object_position_errors.append(position_l2(reference_pose[:3], pose[:3]))
                    object_orientation_errors.append(quaternion_angle(reference_pose[3:], pose[3:]))
                process_position_errors.append(sum(object_position_errors) / len(active_objects))
                process_orientation_errors.append(sum(object_orientation_errors) / len(active_objects))
            position_errors_m.append(process_position_errors)
            orientation_errors_rad.append(process_orientation_errors)

        output_path = output_dir.joinpath(*output_parts, f"env_{env_id + 1}.png")
        render_environment_heatmap(
            output_path=output_path,
            title=f"{label} | env {env_id + 1} | mean over all objects | reference P1/R1",
            process_labels=process_labels,
            run_labels=run_labels,
            position_errors_m=position_errors_m,
            orientation_errors_rad=orientation_errors_rad,
            position_tolerance_m=position_tolerance_m,
            orientation_tolerance_rad=orientation_tolerance_rad,
        )
        pass_matrix = [
            [
                position_error <= position_tolerance_m and orientation_error <= orientation_tolerance_rad
                for position_error, orientation_error in zip(position_row, orientation_row, strict=True)
            ]
            for position_row, orientation_row in zip(position_errors_m, orientation_errors_rad, strict=True)
        ]
        records.append(
            {
                "case": label,
                "report": str(report_path),
                "env": env_id + 1,
                "layout": layout["layout"],
                "reference": "P1/R1",
                "heatmap": str(output_path),
                "all_cells_pass": all(value for row in pass_matrix for value in row),
                "passing_cells": sum(value for row in pass_matrix for value in row),
                "total_cells": sum(len(row) for row in pass_matrix),
                "max_mean_position_l2_error_m": max(value for row in position_errors_m for value in row),
                "max_mean_quaternion_angle_error_rad": max(value for row in orientation_errors_rad for value in row),
            }
        )
    return records


def process_single_parallel_pair(
    *,
    label: str,
    output_parts: tuple[str, ...],
    single_path: Path,
    single_report: dict[str, Any],
    parallel_path: Path,
    parallel_report: dict[str, Any],
    output_dir: Path,
    position_tolerance_m: float,
    orientation_tolerance_rad: float,
) -> dict[str, Any]:
    """Plot single and mean-parallel errors against single process one, run one."""
    single_groups = process_run_groups(single_report)
    parallel_groups = process_run_groups(parallel_report)
    assert [index for index, _ in single_groups] == [index for index, _ in parallel_groups], (
        "single and parallel reports must contain matching fresh processes"
    )
    assert single_groups and single_groups[0][1], "single report must contain at least one run"
    runs_per_process = len(single_groups[0][1])
    assert all(
        len(single_runs) == runs_per_process and len(parallel_runs) == runs_per_process
        for (_, single_runs), (_, parallel_runs) in zip(single_groups, parallel_groups, strict=True)
    ), "single and parallel fresh processes must contain matching runs"

    single_layout = single_report["layout_metadata"][0]
    active_objects = list(single_layout["active_objects"])
    single_env_id = int(single_layout["env_id"])
    parallel_env_ids = [int(layout["env_id"]) for layout in parallel_report["layout_metadata"]]
    assert all(list(layout["active_objects"]) == active_objects for layout in parallel_report["layout_metadata"]), (
        "single and parallel reports must contain matching active objects"
    )
    baseline_run = single_groups[0][1][0]

    position_errors_m = []
    orientation_errors_rad = []
    process_labels = []
    for process_index, single_runs in single_groups:
        process_labels.append(f"Single P{process_index + 1}")
        process_position_errors = []
        process_orientation_errors = []
        for run_state in single_runs:
            object_position_errors = []
            object_orientation_errors = []
            for object_name in active_objects:
                baseline_pose = baseline_run[object_name]["pose_xyz_xyzw"][single_env_id]
                pose = run_state[object_name]["pose_xyz_xyzw"][single_env_id]
                object_position_errors.append(position_l2(baseline_pose[:3], pose[:3]))
                object_orientation_errors.append(quaternion_angle(baseline_pose[3:], pose[3:]))
            process_position_errors.append(sum(object_position_errors) / len(active_objects))
            process_orientation_errors.append(sum(object_orientation_errors) / len(active_objects))
        position_errors_m.append(process_position_errors)
        orientation_errors_rad.append(process_orientation_errors)

    for process_index, parallel_runs in parallel_groups:
        process_labels.append(f"Parallel mean P{process_index + 1}")
        process_position_errors = []
        process_orientation_errors = []
        for run_state in parallel_runs:
            object_position_errors = []
            object_orientation_errors = []
            for object_name in active_objects:
                baseline_pose = baseline_run[object_name]["pose_xyz_xyzw"][single_env_id]
                parallel_poses = [run_state[object_name]["pose_xyz_xyzw"][env_id] for env_id in parallel_env_ids]
                parallel_mean_position = mean_position([pose[:3] for pose in parallel_poses])
                parallel_mean_quaternion = mean_quaternion(baseline_pose[3:], [pose[3:] for pose in parallel_poses])
                object_position_errors.append(position_l2(baseline_pose[:3], parallel_mean_position))
                object_orientation_errors.append(quaternion_angle(baseline_pose[3:], parallel_mean_quaternion))
            process_position_errors.append(sum(object_position_errors) / len(active_objects))
            process_orientation_errors.append(sum(object_orientation_errors) / len(active_objects))
        position_errors_m.append(process_position_errors)
        orientation_errors_rad.append(process_orientation_errors)

    run_labels = [f"R{run_index + 1}" for run_index in range(runs_per_process)]
    output_path = output_dir.joinpath(*output_parts, "combined.png")
    render_environment_heatmap(
        output_path=output_path,
        title=f"{label} | mean over all objects | baseline single P1/R1",
        process_labels=process_labels,
        run_labels=run_labels,
        position_errors_m=position_errors_m,
        orientation_errors_rad=orientation_errors_rad,
        position_tolerance_m=position_tolerance_m,
        orientation_tolerance_rad=orientation_tolerance_rad,
    )
    pass_matrix = [
        [
            position_error <= position_tolerance_m and orientation_error <= orientation_tolerance_rad
            for position_error, orientation_error in zip(position_row, orientation_row, strict=True)
        ]
        for position_row, orientation_row in zip(position_errors_m, orientation_errors_rad, strict=True)
    ]
    return {
        "case": label,
        "single_report": str(single_path),
        "parallel_report": str(parallel_path),
        "reference": "single P1/R1",
        "parallel_value": "mean pose across parallel environments, then mean error across active objects",
        "heatmap": str(output_path),
        "all_cells_pass": all(value for row in pass_matrix for value in row),
        "passing_cells": sum(value for row in pass_matrix for value in row),
        "total_cells": sum(len(row) for row in pass_matrix),
        "max_mean_position_l2_error_m": max(value for row in position_errors_m for value in row),
        "max_mean_quaternion_angle_error_rad": max(value for row in orientation_errors_rad for value in row),
    }


def main() -> None:
    """Generate heatmaps and a compact manifest from saved JSON."""
    args = parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    if data.get("suite") == "newton_primitive_drop_reproducibility":
        heatmaps = []
        suite_case_reports = {}
        for case in data["cases"]:
            device = str(case["device"])
            if not _matches_device_filter(str(case["device_key"]), device, args.devices):
                continue
            mode = str(case["mode"])
            if mode not in args.modes:
                continue
            report_path = Path(case["aggregate_report"]).expanduser()
            if not report_path.is_file():
                report_path = (
                    args.input.with_suffix("")
                    / str(case["device_key"])
                    / f"{mode}_envs{int(case['num_envs'])}"
                    / "aggregate.json"
                )
            assert report_path.is_file(), f"Could not find primitive suite report: {report_path}"
            report_path = report_path.resolve()
            report = json.loads(report_path.read_text(encoding="utf-8"))
            suite_case_reports[(device, mode)] = (report_path, report, str(case["device_key"]))
            heatmaps.extend(
                process_primitive_suite_case(
                    report_path=report_path,
                    report=report,
                    output_dir=args.output_dir,
                    output_parts=(str(case["device_key"]), f"{mode}_envs{int(case['num_envs'])}"),
                    case_label=f"{device} | {int(case['num_envs'])} envs",
                    experiments=args.experiments,
                    position_tolerance_m=args.position_tolerance_m,
                    orientation_tolerance_rad=args.orientation_tolerance_rad,
                )
            )
        assert heatmaps, "No primitive suite cases matched the requested filters"
        single_parallel_heatmaps = []
        if "single" in args.modes and "parallel" in args.modes:
            for device in data["devices"]:
                single_case = suite_case_reports.get((device, "single"))
                parallel_case = suite_case_reports.get((device, "parallel"))
                if single_case is None or parallel_case is None:
                    continue
                single_path, single_report, device_key = single_case
                parallel_path, parallel_report, _ = parallel_case
                single_parallel_heatmaps.extend(
                    process_primitive_single_parallel_pair(
                        single_path=single_path,
                        single_report=single_report,
                        parallel_path=parallel_path,
                        parallel_report=parallel_report,
                        output_dir=args.output_dir,
                        device_key=device_key,
                        device=device,
                        experiments=args.experiments,
                        position_tolerance_m=args.position_tolerance_m,
                        orientation_tolerance_rad=args.orientation_tolerance_rad,
                    )
                )
        reference = "process 1, run 1, matched by case, experiment, environment, and primitive"
    elif "trials" in data:
        heatmaps = process_primitive_benchmark(
            report_path=args.input,
            report=data,
            output_dir=args.output_dir,
            experiments=args.experiments,
            position_tolerance_m=args.position_tolerance_m,
            orientation_tolerance_rad=args.orientation_tolerance_rad,
        )
        single_parallel_heatmaps = []
        reference = "first run, matched by experiment, environment, and primitive"
    else:
        cases = collect_cases(
            args.input,
            data,
            devices=args.devices,
            experiments=args.experiments,
            modes=args.modes,
        )
        single_parallel_pairs = collect_single_parallel_pairs(
            args.input,
            data,
            devices=args.devices,
            experiments=args.experiments,
        )
        heatmaps = []
        for label, output_parts, report_path, report in cases:
            heatmaps.extend(
                process_case(
                    label=label,
                    output_parts=output_parts,
                    report_path=report_path,
                    report=report,
                    output_dir=args.output_dir,
                    position_tolerance_m=args.position_tolerance_m,
                    orientation_tolerance_rad=args.orientation_tolerance_rad,
                )
            )

        single_parallel_heatmaps = [
            process_single_parallel_pair(
                label=label,
                output_parts=output_parts,
                single_path=single_path,
                single_report=single_report,
                parallel_path=parallel_path,
                parallel_report=parallel_report,
                output_dir=args.output_dir,
                position_tolerance_m=args.position_tolerance_m,
                orientation_tolerance_rad=args.orientation_tolerance_rad,
            )
            for label, output_parts, single_path, single_report, parallel_path, parallel_report in single_parallel_pairs
        ]
        reference = "process 1, run 1, matched by case, env, and object"

    manifest = {
        "source": str(args.input),
        "reference": reference,
        "indexing": "one-based in plots",
        "thresholds": {
            "position_l2_m": args.position_tolerance_m,
            "quaternion_angle_rad": args.orientation_tolerance_rad,
        },
        "heatmaps": heatmaps,
        "single_parallel_heatmaps": single_parallel_heatmaps,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[drop-settlement-heatmap] wrote {len(heatmaps)} heatmaps to {args.output_dir}")
    print(f"[drop-settlement-heatmap] wrote {len(single_parallel_heatmaps)} single-vs-parallel heatmaps")
    print(f"[drop-settlement-heatmap] wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()

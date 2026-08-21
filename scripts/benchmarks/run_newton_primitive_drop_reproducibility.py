# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the Newton primitive-drop benchmark in isolated processes.

The default matrix runs four reset-and-drop trials in each of three fresh
processes for CPU and GPU, using one and four parallel environments.

.. code-block:: bash

    uv run --extra isaacsim python scripts/benchmarks/run_newton_primitive_drop_reproducibility.py

"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    """Parse reproducibility-suite arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh_processes", type=int, default=3, help="Fresh processes per matrix case.")
    parser.add_argument("--runs", type=int, default=4, help="Reset-and-drop trials per fresh process.")
    parser.add_argument("--steps", type=int, default=600, help="Environment steps per trial.")
    parser.add_argument("--seed", type=int, default=42, help="Seed applied at every reset.")
    parser.add_argument("--parallel_envs", type=int, default=4, help="Environment count for the parallel case.")
    parser.add_argument("--devices", nargs="+", default=("cpu", "cuda:0"), help="Physics devices to evaluate.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("newton_primitive_drop_reproducibility.json"),
        help="Suite JSON path; case reports and logs are written beside it in a stem-named directory.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse valid fresh-process reports already present in the output directory.",
    )
    args = parser.parse_args()
    if args.fresh_processes < 1:
        parser.error("--fresh_processes must be at least 1")
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.parallel_envs < 2:
        parser.error("--parallel_envs must be at least 2")
    args.output = args.output.expanduser().resolve()
    return args


def _device_key(device: str) -> str:
    """Return a path-safe device key."""
    return device.replace(":", "_")


def _position_l2(reference: list[float], candidate: list[float]) -> float:
    """Return position L2 error [m]."""
    return math.sqrt(sum((float(y) - float(x)) ** 2 for x, y in zip(reference, candidate, strict=True)))


def _quaternion_angle(reference: list[float], candidate: list[float]) -> float:
    """Return the sign-invariant quaternion angle error [rad]."""
    if reference == candidate:
        return 0.0
    reference_norm = math.sqrt(sum(float(value) ** 2 for value in reference))
    candidate_norm = math.sqrt(sum(float(value) ** 2 for value in candidate))
    assert reference_norm > 0.0 and candidate_norm > 0.0
    dot = abs(
        sum(float(x) * float(y) for x, y in zip(reference, candidate, strict=True)) / (reference_norm * candidate_norm)
    )
    return 2.0 * math.acos(min(1.0, max(-1.0, dot)))


def _trial_key(trial: dict[str, Any]) -> tuple[int, int, int]:
    """Return experiment, process, and in-process run indices."""
    return (int(trial["experiment"]), int(trial["fresh_process"]), int(trial["process_run"]))


def _state_by_env(trial: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Index a trial's final states by environment ID."""
    return {int(state["env_id"]): state for state in trial["final_state"]}


def _summarize_case(report: dict[str, Any]) -> dict[str, Any]:
    """Summarize reproducibility, validity, and throughput for one matrix case."""
    trials = sorted(report["trials"], key=_trial_key)
    summaries = []
    for experiment in sorted({int(trial["experiment"]) for trial in trials}):
        experiment_trials = [trial for trial in trials if int(trial["experiment"]) == experiment]
        reference_trial = next(
            trial for trial in experiment_trials if int(trial["fresh_process"]) == 0 and int(trial["process_run"]) == 0
        )
        reference_states = _state_by_env(reference_trial)
        exact_match = True
        finite = True
        contained = True
        max_position_error_m = 0.0
        max_quaternion_error_rad = 0.0
        half_bin_x_m, half_bin_y_m = (float(value) / 2.0 for value in report["bin_inner_size_xy_m"])
        for trial in experiment_trials:
            states = _state_by_env(trial)
            assert states.keys() == reference_states.keys()
            for env_id, state in states.items():
                reference_objects = reference_states[env_id]["objects"]
                assert state["objects"].keys() == reference_objects.keys()
                for object_name, object_state in state["objects"].items():
                    pose = object_state["pose_xyz_xyzw"]
                    reference_pose = reference_objects[object_name]["pose_xyz_xyzw"]
                    finite = finite and all(math.isfinite(float(value)) for value in pose)
                    finite = finite and all(math.isfinite(float(value)) for value in object_state["velocity_xyz_rpy"])
                    contained = contained and abs(float(pose[0])) <= half_bin_x_m + 0.005
                    contained = contained and abs(float(pose[1])) <= half_bin_y_m + 0.005
                    exact_match = exact_match and pose == reference_pose
                    max_position_error_m = max(
                        max_position_error_m,
                        _position_l2(reference_pose[:3], pose[:3]),
                    )
                    max_quaternion_error_rad = max(
                        max_quaternion_error_rad,
                        _quaternion_angle(reference_pose[3:], pose[3:]),
                    )
        throughputs = [float(trial["environment_steps_per_second"]) for trial in experiment_trials]
        summaries.append(
            {
                "experiment": experiment,
                "reference": "fresh process 1, run 1, matching environment",
                "exact_pose_match": exact_match,
                "all_states_finite": finite,
                "all_object_centers_contained": contained,
                "max_position_l2_error_m": max_position_error_m,
                "max_quaternion_angle_error_rad": max_quaternion_error_rad,
                "mean_environment_steps_per_second": sum(throughputs) / len(throughputs),
                "min_environment_steps_per_second": min(throughputs),
                "max_environment_steps_per_second": max(throughputs),
            }
        )
    return {
        "experiments": summaries,
        "all_experiments_exact_pose_match": all(item["exact_pose_match"] for item in summaries),
        "all_states_finite": all(item["all_states_finite"] for item in summaries),
        "all_object_centers_contained": all(item["all_object_centers_contained"] for item in summaries),
        "max_position_l2_error_m": max(item["max_position_l2_error_m"] for item in summaries),
        "max_quaternion_angle_error_rad": max(item["max_quaternion_angle_error_rad"] for item in summaries),
        "mean_environment_steps_per_second": sum(float(trial["environment_steps_per_second"]) for trial in trials)
        / len(trials),
    }


def _compare_cases(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Compare matched trials between single-env or equal-sized matrix cases."""
    reference_num_envs = int(reference["num_envs"])
    candidate_num_envs = int(candidate["num_envs"])
    assert reference_num_envs == 1 or reference_num_envs == candidate_num_envs
    reference_trials = {_trial_key(trial): trial for trial in reference["trials"]}
    candidate_trials = {_trial_key(trial): trial for trial in candidate["trials"]}
    assert reference_trials.keys() == candidate_trials.keys()

    experiment_summaries = []
    for experiment in sorted({key[0] for key in reference_trials}):
        exact_match = True
        max_position_error_m = 0.0
        max_quaternion_error_rad = 0.0
        for key, candidate_trial in candidate_trials.items():
            if key[0] != experiment:
                continue
            reference_states = _state_by_env(reference_trials[key])
            for candidate_env_id, candidate_state in _state_by_env(candidate_trial).items():
                reference_env_id = candidate_env_id if reference_num_envs > 1 else 0
                reference_objects = reference_states[reference_env_id]["objects"]
                assert candidate_state["objects"].keys() == reference_objects.keys()
                for object_name, object_state in candidate_state["objects"].items():
                    reference_pose = reference_objects[object_name]["pose_xyz_xyzw"]
                    candidate_pose = object_state["pose_xyz_xyzw"]
                    exact_match = exact_match and candidate_pose == reference_pose
                    max_position_error_m = max(
                        max_position_error_m,
                        _position_l2(reference_pose[:3], candidate_pose[:3]),
                    )
                    max_quaternion_error_rad = max(
                        max_quaternion_error_rad,
                        _quaternion_angle(reference_pose[3:], candidate_pose[3:]),
                    )
        experiment_summaries.append(
            {
                "experiment": experiment,
                "exact_pose_match": exact_match,
                "max_position_l2_error_m": max_position_error_m,
                "max_quaternion_angle_error_rad": max_quaternion_error_rad,
            }
        )

    reference_throughput = float(reference["summary"]["mean_environment_steps_per_second"])
    candidate_throughput = float(candidate["summary"]["mean_environment_steps_per_second"])
    return {
        "environment_matching": (
            "matching environment IDs" if reference_num_envs > 1 else "every candidate env against reference env 1"
        ),
        "experiments": experiment_summaries,
        "all_experiments_exact_pose_match": all(item["exact_pose_match"] for item in experiment_summaries),
        "max_position_l2_error_m": max(item["max_position_l2_error_m"] for item in experiment_summaries),
        "max_quaternion_angle_error_rad": max(item["max_quaternion_angle_error_rad"] for item in experiment_summaries),
        "reference_mean_environment_steps_per_second": reference_throughput,
        "candidate_mean_environment_steps_per_second": candidate_throughput,
        "candidate_throughput_ratio": candidate_throughput / reference_throughput,
    }


def _merge_reports(process_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge benchmark reports while retaining process and in-process run indices."""
    assert process_reports
    reference = process_reports[0]
    invariant_fields = (
        "benchmark",
        "physics_backend",
        "deterministic_mode",
        "experiment",
        "requested_device",
        "resolved_device",
        "num_envs",
        "runs",
        "steps_per_run",
        "seed",
        "drop_height_m",
        "primitive_mass_kg",
        "physics_dt_s",
        "environment_step_dt_s",
        "layouts",
    )
    trials = []
    process_ranges = []
    for process_index, report in enumerate(process_reports):
        for field in invariant_fields:
            assert report[field] == reference[field], f"fresh-process reports differ in {field}"
        start = len(trials)
        for trial in report["trials"]:
            trials.append(
                {
                    **trial,
                    "fresh_process": process_index,
                    "process_run": int(trial["run"]),
                    "run": len(trials),
                }
            )
        process_ranges.append(
            {
                "fresh_process": process_index,
                "aggregate_trial_start": start,
                "aggregate_trial_stop_exclusive": len(trials),
            }
        )
    aggregate = {
        **reference,
        "runs": len(trials),
        "runs_per_process": int(reference["runs"]),
        "num_fresh_processes": len(process_reports),
        "fresh_process_trial_ranges": process_ranges,
        "trials": trials,
    }
    aggregate["summary"] = _summarize_case(aggregate)
    return aggregate


def _valid_process_report(path: Path, args: argparse.Namespace, device: str, num_envs: int) -> bool:
    """Return whether an existing child report matches the requested case."""
    if not path.is_file():
        return False
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return (
        report.get("physics_backend") == "newton_mjwarp"
        and report.get("experiment") == "all"
        and report.get("requested_device") == device
        and int(report.get("num_envs", 0)) == num_envs
        and int(report.get("runs", 0)) == args.runs
        and int(report.get("steps_per_run", 0)) == args.steps
        and int(report.get("seed", -1)) == args.seed
        and len(report.get("trials", ())) == 4 * args.runs
        and (device == "cpu" or device.startswith("cuda"))
    )


def _child_command(args: argparse.Namespace, device: str, num_envs: int, report_path: Path) -> list[str]:
    """Build the command for one isolated benchmark process."""
    benchmark_path = Path(__file__).with_name("benchmark_newton_primitive_drop.py")
    return [
        sys.executable,
        str(benchmark_path),
        "--experiment",
        "all",
        "--num_envs",
        str(num_envs),
        "--runs",
        str(args.runs),
        "--steps",
        str(args.steps),
        "--seed",
        str(args.seed),
        "--device",
        device,
        "--viz",
        "none",
        "--no_screenshots",
        "--output",
        str(report_path),
    ]


def main() -> None:
    """Launch the matrix and write aggregate and comparison reports."""
    args = parse_args()
    suite_dir = args.output.with_suffix("")
    cases = []
    case_reports = {}
    for device in args.devices:
        for mode, num_envs in (("single", 1), ("parallel", args.parallel_envs)):
            case_dir = suite_dir / _device_key(device) / f"{mode}_envs{num_envs}"
            process_reports = []
            process_records = []
            for process_index in range(args.fresh_processes):
                process_dir = case_dir / f"fresh_process_{process_index:03d}"
                process_dir.mkdir(parents=True, exist_ok=True)
                report_path = process_dir / "report.json"
                log_path = process_dir / "run.log"
                reused = args.resume and _valid_process_report(report_path, args, device, num_envs)
                if not reused:
                    command = _child_command(args, device, num_envs, report_path)
                    print(
                        f"[primitive-drop-suite] {device}, {num_envs} envs, process "
                        f"{process_index + 1}/{args.fresh_processes}: starting",
                        flush=True,
                    )
                    with log_path.open("w", encoding="utf-8") as log_file:
                        result = subprocess.run(
                            command,
                            cwd=Path(__file__).resolve().parents[2],
                            stdout=log_file,
                            stderr=subprocess.STDOUT,
                            check=False,
                        )
                    if result.returncode != 0:
                        raise RuntimeError(
                            f"{device}, {num_envs} envs, process {process_index + 1} failed with exit code "
                            f"{result.returncode}; see {log_path}"
                        )
                report = json.loads(report_path.read_text(encoding="utf-8"))
                process_reports.append(report)
                process_records.append(
                    {
                        "fresh_process": process_index,
                        "report": str(report_path),
                        "log": str(log_path),
                        "reused": reused,
                    }
                )
                print(
                    f"[primitive-drop-suite] {device}, {num_envs} envs, process "
                    f"{process_index + 1}/{args.fresh_processes}: {'reused' if reused else 'finished'}",
                    flush=True,
                )

            aggregate = _merge_reports(process_reports)
            aggregate_path = case_dir / "aggregate.json"
            aggregate_path.write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
            cases.append(
                {
                    "device": device,
                    "device_key": _device_key(device),
                    "mode": mode,
                    "num_envs": num_envs,
                    "aggregate_report": str(aggregate_path),
                    "fresh_processes": process_records,
                    "summary": aggregate["summary"],
                }
            )
            case_reports[(device, mode)] = aggregate

    comparisons = []
    for device in args.devices:
        comparisons.append(
            {
                "comparison": "single_vs_parallel",
                "device": device,
                "reference": {"device": device, "num_envs": 1},
                "candidate": {"device": device, "num_envs": args.parallel_envs},
                "metrics": _compare_cases(case_reports[(device, "single")], case_reports[(device, "parallel")]),
            }
        )
    reference_device = args.devices[0]
    for candidate_device in args.devices[1:]:
        for mode, num_envs in (("single", 1), ("parallel", args.parallel_envs)):
            comparisons.append(
                {
                    "comparison": "device",
                    "mode": mode,
                    "num_envs": num_envs,
                    "reference": {"device": reference_device, "num_envs": num_envs},
                    "candidate": {"device": candidate_device, "num_envs": num_envs},
                    "metrics": _compare_cases(
                        case_reports[(reference_device, mode)],
                        case_reports[(candidate_device, mode)],
                    ),
                }
            )

    suite = {
        "suite": "newton_primitive_drop_reproducibility",
        "fresh_processes_per_case": args.fresh_processes,
        "runs_per_process": args.runs,
        "steps_per_run": args.steps,
        "seed": args.seed,
        "devices": list(args.devices),
        "environment_counts": [1, args.parallel_envs],
        "process_isolation": "Each case run completed in a fresh child process; cases ran sequentially.",
        "cases": cases,
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
    comparison_path = args.output.with_name(f"{args.output.stem}_comparison.json")
    comparison_path.write_text(
        json.dumps(
            {
                "suite": suite["suite"],
                "reference_within_each_case": "fresh process 1, run 1, matching experiment and environment",
                "cases": [
                    {
                        "device": case["device"],
                        "num_envs": case["num_envs"],
                        "summary": case["summary"],
                    }
                    for case in cases
                ],
                "comparisons": comparisons,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[primitive-drop-suite] wrote suite: {args.output}", flush=True)
    print(f"[primitive-drop-suite] wrote comparison: {comparison_path}", flush=True)


if __name__ == "__main__":
    main()

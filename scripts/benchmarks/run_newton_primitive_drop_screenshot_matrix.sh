#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repository_root="$(cd -- "${script_dir}/../.." && pwd)"
output_root="${1:-${repository_root}/newton_primitive_drop_screenshot_matrix}"

runs_per_process="${RUNS_PER_PROCESS:-4}"
steps_per_run="${STEPS_PER_RUN:-600}"
fresh_processes="${FRESH_PROCESSES:-3}"
seed="${SEED:-42}"
physics_devices=(cpu cuda:0)
environment_counts=(1 4)

cd "${repository_root}"

for physics_device in "${physics_devices[@]}"; do
    device_dir="${physics_device/:/_}"
    for num_envs in "${environment_counts[@]}"; do
        for ((process_index = 1; process_index <= fresh_processes; process_index++)); do
            process_dir="${output_root}/${device_dir}/envs${num_envs}/fresh_process_$(printf '%03d' "${process_index}")"
            screenshot_dir="${process_dir}/screenshots"
            report_path="${process_dir}/report.json"
            mkdir -p "${screenshot_dir}"

            echo "[primitive-drop-screenshots] device=${physics_device} envs=${num_envs} process=${process_index}/${fresh_processes}"
            WARP_CACHE_PATH="${WARP_CACHE_PATH:-/tmp/isaaclab-warp-cache}" \
                MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-cache}" \
                UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}" \
                uv run --extra isaacsim python scripts/benchmarks/benchmark_newton_primitive_drop.py \
                    --experiment all \
                    --num_envs "${num_envs}" \
                    --runs "${runs_per_process}" \
                    --steps "${steps_per_run}" \
                    --seed "${seed}" \
                    --device "${physics_device}" \
                    --viz newton_gl \
                    --screenshot_dir "${screenshot_dir}" \
                    --output "${report_path}"
        done
    done
done

echo "[primitive-drop-screenshots] completed matrix: ${output_root}"

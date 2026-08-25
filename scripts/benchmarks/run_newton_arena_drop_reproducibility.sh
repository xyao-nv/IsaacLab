#!/usr/bin/env bash

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

set -euo pipefail

isaaclab_root="$(git rev-parse --show-toplevel)"
output_root="${1:-${isaaclab_root}/outputs/newton_arena_drop_reproducibility}"
report_path="${output_root}/suite.json"
screenshot_root="${output_root}/screenshots"
object_library_args=()

if [[ -n "${ARENA_OBJECT_LIBRARY_ROOT:-}" ]]; then
    object_library_args=(--object_library_root "${ARENA_OBJECT_LIBRARY_ROOT}")
fi

mkdir -p "${output_root}"
cd "${isaaclab_root}"

WARP_CACHE_PATH="${WARP_CACHE_PATH:-/tmp/isaaclab-warp-cache}" \
UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}" \
uv run --extra isaacsim python scripts/arena_drop_settlement_reproducibility.py \
    --physics newton_mjwarp \
    --run_all_experiments \
    --suite_experiments 1 2 3 4 \
    --suite_devices cpu cuda:0 \
    --parallel_envs 4 \
    --num_fresh_processes 3 \
    --runs 4 \
    --steps 600 \
    --drop_height_cm 20 \
    --deterministic \
    --viz newton_gl \
    --screenshot_dir "${screenshot_root}" \
    --output "${report_path}" \
    "${object_library_args[@]}"

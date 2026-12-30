#!/usr/bin/env bash
# HUGSIM 4 s two-stage planning with optional search. The simulator may invoke this with zsh.
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

CUDA_ID="${1:-0}"
OUTPUT_DIR="${2:?Missing HUGSIM output directory}"
shift 2

: "${LAGYM_PYTHON:?Set LAGYM_PYTHON to the LaGym Python executable}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAGYM_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$LAGYM_REPO_ROOT"
export PYTHONPATH="$LAGYM_REPO_ROOT:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="$CUDA_ID"
export HYDRA_FULL_ERROR=1

export PLANNER_CHECKPOINT="$LAGYM_REPO_ROOT/ckpts/lagym_planner_context.ckpt"
export WORLD_MODEL_CHECKPOINT="$LAGYM_REPO_ROOT/ckpts/lagym_wm_reward.ckpt"
export DEVICE=cuda:0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

: "${HUGSIM_CAMERA_PATH:?HUGSIM runner must provide HUGSIM_CAMERA_PATH}"

exec "$LAGYM_PYTHON" -u "$SCRIPT_DIR/hugsim_lagym_client.py" \
  --output "$OUTPUT_DIR" \
  --camera-path "$HUGSIM_CAMERA_PATH" \
  "$@"

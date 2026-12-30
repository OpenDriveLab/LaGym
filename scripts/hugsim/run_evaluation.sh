#!/usr/bin/env bash
# Launch HUGSIM with one worker per GPU.
set -euo pipefail

# ENABLE_SEARCH=true uses two-stage search. Set it to false to disable guidance and reward scoring.
export ENABLE_SEARCH="${ENABLE_SEARCH:-true}"

split=436
positional=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      cat <<'EOF'
Usage: bash scripts/hugsim/run_evaluation.sh [--split {436,345}] [GPU_IDS] [RUN_DIR] [runner options...]

Defaults: ENABLE_SEARCH=true, split 436, GPU 0, output in exp/hugsim_<split>.
Set ENABLE_SEARCH=false to run without search and append _no_search to the default directory.
Set DATA_ROOT to the HUGSIM workspace. SIM_PYTHON defaults to its HUGSIM Pixi environment.
Activate LaGym before launch or set LAGYM_PYTHON to its Python executable.

Examples:
  ENABLE_SEARCH=true bash scripts/hugsim/run_evaluation.sh
  ENABLE_SEARCH=false bash scripts/hugsim/run_evaluation.sh
  bash scripts/hugsim/run_evaluation.sh --split 345 0,1 /path/to/run --timeout 3600
EOF
      exit 0
      ;;
    --split) split="${2:?--split requires 436 or 345}"; shift ;;
    --split=*) split="${1#*=}" ;;
    --*) break ;;  # Forward remaining options to the runner.
    *) positional+=("$1") ;;
  esac
  shift
done

if [[ "$split" != 436 && "$split" != 345 ]]; then
  echo "--split must be 436 or 345." >&2
  exit 1
fi
gpu_ids="${positional[0]:-0}"
if [[ ! "$gpu_ids" =~ ^[0-9]+(,[0-9]+)*$ || ${#positional[@]} -gt 2 ]]; then
  echo "Expected a GPU index or comma-separated indices (e.g. 0,1) and an optional output directory." >&2
  exit 1
fi

# Keep the virtual environment's Python symlink intact across directory changes.
resolve_python() {
  local executable
  executable="$(command -v -- "$2" || true)"
  if [[ ! -f "$executable" || ! -x "$executable" ]]; then
    echo "Cannot run '$2'. Set $1 to a Python executable." >&2
    return 1
  fi
  [[ "$executable" == /* ]] || executable="$PWD/$executable"
  printf '%s\n' "$executable"
}

: "${DATA_ROOT:?Set DATA_ROOT to the HUGSIM workspace directory}"
[[ "$DATA_ROOT" == /* ]] || DATA_ROOT="$PWD/$DATA_ROOT"
SIM_PYTHON="$(resolve_python SIM_PYTHON "${SIM_PYTHON:-$DATA_ROOT/HUGSIM/.pixi/envs/default/bin/python}")"
LAGYM_PYTHON="$(resolve_python LAGYM_PYTHON "${LAGYM_PYTHON:-python}")"
export LAGYM_PYTHON

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
cd "$repo_root"

default_dir="$repo_root/exp/hugsim_${split}"
if [[ "$ENABLE_SEARCH" == false ]]; then
  default_dir+="_no_search"
elif [[ "$ENABLE_SEARCH" != true ]]; then
  echo "ENABLE_SEARCH must be true or false." >&2
  exit 1
fi
run_dir="${positional[1]:-$default_dir}"

exec "$SIM_PYTHON" "$script_dir/hugsim_runner.py" run --split "$split" \
  --data-root "$DATA_ROOT" --gpu "$gpu_ids" --run-dir "$run_dir" "$@"

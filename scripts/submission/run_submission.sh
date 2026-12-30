#!/usr/bin/env bash
# Export NAVSIM v1.1 trajectories with optional reward-guided search.
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: bash scripts/submission/run_submission.sh [Hydra overrides...]

Defaults: navtest, ckpts/lagym_planner_avgpool.ckpt, search enabled.
Set OPENSCENE_DATA_ROOT to the dataset directory (default: dataset/).
Output: exp/navsim_v1/<timestamp>/submission.pkl or exp/navsim_v1_no_search/<timestamp>/submission.pkl.
Set OUTPUT_DIR to choose a specific directory.

Examples:
  bash scripts/submission/run_submission.sh
  ENABLE_SEARCH=false bash scripts/submission/run_submission.sh
  bash scripts/submission/run_submission.sh agent.config.planning.objective.reward_routing=hard --cfg job --resolve
EOF
  exit 0
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
export PYTHONPATH="$repo_root:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$repo_root/dataset/maps}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$repo_root/exp}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$repo_root/dataset}"

enable_search="${ENABLE_SEARCH:-true}"
case "$enable_search" in
  true)
    name=navsim_v1
    # Resolve after Hydra overrides so reward and WM follow the planner checkpoint.
    overrides=('agent.config.reward.checkpoint_path=${agent.checkpoint_path}')
    ;;
  false)
    name=navsim_v1_no_search
    overrides=(agent.config.planning.search.navsim.guidance.enabled=false)
    ;;
  *) echo "ENABLE_SEARCH must be true or false." >&2; exit 1 ;;
esac

# Hydra supplies the timestamp and output directory unless explicitly overridden.
[[ -n "${RUN_ID:-}" ]] && overrides+=(experiment_uid="$RUN_ID")
[[ -n "${OUTPUT_DIR:-}" ]] && overrides+=(output_dir="$OUTPUT_DIR")

exec python scripts/submission/create_submission.py \
  train_test_split="${TRAIN_TEST_SPLIT:-navtest}" agent=lagym_agent \
  experiment_name="${EXPERIMENT_NAME:-$name}" \
  team_name="${TEAM_NAME:-not-set}" authors="${AUTHORS:-not-set}" \
  email="${EMAIL:-not-set}" institution="${INSTITUTION:-not-set}" country="${COUNTRY:-not-set}" \
  agent.checkpoint_path="${PLANNER_CHECKPOINT:-$repo_root/ckpts/lagym_planner_avgpool.ckpt}" \
  agent.device="${DEVICE:-cuda}" \
  agent.config.reward.enabled="$enable_search" \
  agent.config.planning.search.navsim.enabled="$enable_search" \
  "${overrides[@]}" "$@"

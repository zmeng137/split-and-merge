#!/bin/bash
set -euo pipefail
build_replay_args() {
  local queue=$1
  local resource_plan=${2:-}
  local workload_case=${3:-}
  REPLAY_ARGS=(prepare-submit --queue "$queue")
  if [[ -n "$resource_plan" ]]; then
    REPLAY_ARGS+=(--resource-plan "$resource_plan")
  fi
  if [[ -n "$workload_case" ]]; then
    REPLAY_ARGS+=(--case "$workload_case")
  fi
}
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
trap 'code=$?; printf "%s\n" "$code" > "$ROOT/controller-exit-code"' EXIT
QUEUE=${1:-q_shanghanshu}
CACHE=${2:-/home/share/fangtianyao/sam-integrated-build-cache}
RESOURCE_PLAN=${3:-}
WORKLOAD_CASE=${4:-}
saved_scheduler_path=$PATH
source "$ROOT/tools/lingsheng_probe/lib/site_env.sh"
export PROBE_KML_BLAS_THREAD_TYPE=OMP
load_lingsheng_site_env
export PATH="$PATH:$saved_scheduler_path"
mkdir -p "$CACHE"
exec 9>"$CACHE/build.lock"
flock -n 9 || { printf 'Shared build cache is in use; controller stopped.\n' >&2; exit 1; }
python3 -B "$ROOT/tools/sam_measure_bench/delivery_build.py" --cache "$CACHE"
flock -u 9
exec 9>&-
build_replay_args "$QUEUE" "$RESOURCE_PLAN" "$WORKLOAD_CASE"
python3 -B "$ROOT/tools/sam_measure_bench/replay.py" "${REPLAY_ARGS[@]}"

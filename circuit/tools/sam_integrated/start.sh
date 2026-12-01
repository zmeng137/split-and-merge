#!/usr/bin/env bash
set -euo pipefail
R=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
CACHE=${SAM_BUILD_CACHE:-/home/share/fangtianyao/sam-integrated-build-cache}
STATE=${1:?absolute fresh controller directory required}
if [[ ${2:-} == --circuit-only ]]; then
  QUEUE=${3:-q_hpcapp}
  delivery_args=(--circuit-only --queue "$QUEUE")
else
  OLD=${2:?original source attempt required}
  INDEX=${3:?original external integrity index required}
  QUEUE=${4:-q_shanghanshu}
  delivery_args=(--old-attempt "$OLD" --old-index "$INDEX" --queue "$QUEUE")
fi
if [[ -n ${SAM_MAX_NODES_PER_JOB:-} ]]; then
  delivery_args+=(--max-nodes-per-job "$SAM_MAX_NODES_PER_JOB")
fi
mkdir -p -- "$CACHE"
exec 9>"$CACHE/build.lock"
echo 'Waiting for shared build lock; no nodes reserved or job submitted.'
flock 9
saved_scheduler_path=$PATH
source "$R/tools/lingsheng_probe/lib/site_env.sh"
export PROBE_KML_BLAS_THREAD_TYPE=OMP
load_lingsheng_site_env
export PATH="$PATH:$saved_scheduler_path"
python3 -B "$R/tools/sam_integrated/build.py" --cache "$CACHE" --jobs "${SAM_VALIDATION_BUILD_JOBS:-4}"
# Release only after all compiler children exit; running jobs use immutable copied binaries.
flock -u 9
python3 -B "$R/tools/sam_integrated/delivery.py" prepare-submit \
  "${delivery_args[@]}" \
  --memory-wait-forever \
  --work-root /home/share/fangtianyao/sam-integrated-runs --record "$STATE/run.json"

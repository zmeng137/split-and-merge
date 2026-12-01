#!/usr/bin/env bash
# Restore scheduler discovery after HPCKit setup; only run inside an allocation.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
sam_root=${1:?SAM root is required}
attempt=${2:?attempt is required}
submit_path=${3:?submission PATH is required}
if [[ -z "${CCS_JOB_ID:-}" || -z "${CCS_ALLOC_FILE:-}" || ${HOSTNAME:-} == login* ]]; then
    printf 'This script requires a compute-node Donau allocation.\n' >&2
    exit 1
fi
python3 -B "$here/driver.py" verify --attempt "$attempt"
job_path=$PATH
source "$sam_root/tools/lingsheng_probe/lib/site_env.sh"
export PROBE_KML_BLAS_THREAD_TYPE=OMP
if load_lingsheng_site_env >"$attempt/environment.log" 2>&1; then
    export PATH="$PATH:$job_path:$submit_path"
else
    printf 'Environment setup failed; inspect %s/environment.log\n' "$attempt" >&2
    exit 1
fi
exec python3 -B "$here/driver.py" run --attempt "$attempt"

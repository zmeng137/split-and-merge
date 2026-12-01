#!/bin/bash
set -eo pipefail
source /work_ssd/software/HPCKit/26.0.RC1/setvars.sh >/dev/null 2>&1
set -u
root="$HOME/mzn/runs/SAM-qr-experiment-20261113"
cd "$root"
trap 'rc=$?; printf "%s\n" "$rc" > capture.exit; exit "$rc"' EXIT
export OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE KML_BLAS_NUM_THREADS=1 KML_BLAS_THREAD_TYPE=OMP
export UCX_TLS=self,sm,ud UCX_WARN_UNUSED_ENV_VARS=n UCX_IB_FORK_INIT=no RDMAV_HUGEPAGES_SAFE=1
export SAM_ZN_PARTIAL_SVD=1 SAM_ZN_PARTIAL_TRACE=1
python3 -u "$HOME/mzn/jobs/SAM/SAM-qr-experiment-20261113/run_capture.py"

#!/bin/bash
set -eo pipefail
source /work_ssd/software/HPCKit/26.0.RC1/setvars.sh >/dev/null 2>&1
set -u
root="$HOME/mzn/runs/SAM-qr-experiment-20261113"
jobs="$HOME/mzn/jobs/SAM/SAM-qr-experiment-20261113"
cd "$root"
trap 'rc=$?; printf "%s\n" "$rc" > build-qualification.exit; exit "$rc"' EXIT
export OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE KML_BLAS_NUM_THREADS=1 KML_BLAS_THREAD_TYPE=OMP
export UCX_TLS=self,sm,ud UCX_WARN_UNUSED_ENV_VARS=n UCX_IB_FORK_INIT=no RDMAV_HUGEPAGES_SAFE=1
python3 "$jobs/build.py" "$root/assembled-build"
mpirun -np 32 --map-by core --bind-to core "$root/assembled-build/qr-benchmark" \
  "$root/study-v1/controls/manifest.json" "$root/assembled-build/controls-r32.jsonl" 1 0
python3 - <<'PY'
import json,pathlib
r=pathlib.Path.home()/'mzn/runs/SAM-qr-experiment-20261113'
rows=[json.loads(x) for x in (r/'assembled-build/controls-r32.jsonl').read_text().splitlines()]
assert len(rows)==36
for x in rows:
    assert x['validation']['passed'] or (x['matrix']=='zero' and x['method']=='mgs2' and x['status']=='breakdown'),x
print('ASSEMBLED_BUILD_QUALIFIED',len(rows))
PY

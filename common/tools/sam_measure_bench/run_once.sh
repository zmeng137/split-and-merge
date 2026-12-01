#!/usr/bin/env bash
set -euo pipefail
P=${1:?existing verified LingSheng helper package required}
A=${2:?source attempt with checkpoints/FINAL.samdpc2 required}
I=${3:-}
SHOTS=${4:-10000}
R=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
S="$R-runs"
test ! -e "$S" || { echo 'Measurement state exists; inspect it, do not resubmit.' >&2; exit 1; }
P=$(cd -- "$P" && pwd -P)
A=$(cd -- "$A" && pwd -P)
cd "$R"
python3 -B - "$R" <<'PY'
import sys
sys.path.insert(0,sys.argv[1]+'/tools/sam_measure_bench')
import campaign
campaign.verify_package()
PY
saved_scheduler_path=$PATH
source "$P/tools/lingsheng_probe/lib/site_env.sh"
export PROBE_KML_BLAS_THREAD_TYPE=OMP
load_lingsheng_site_env
export PATH="$PATH:$saved_scheduler_path"
test ! -e "$R/bin/sam-measure-bench.out" && test ! -L "$R/bin/sam-measure-bench.out" || { echo 'Package executable already exists; inspect prior controller state.' >&2; exit 1; }
# Caller holds locks covering every package that shares build/. Force source
# recompilation: archive timestamps cannot establish shared-object freshness.
# Link into this revision only; never replace a prior running executable.
make -B -f tools/sam_measure_bench/build.mk -f tools/sam_measure_bench/lingsheng.mk -j2 all BUILD=build EXE=bin/sam-measure-bench.out > "$R/build.log" 2>&1
chmod 0555 "$R/bin/sam-measure-bench.out"
python3 -B - "$R" <<'PY'
import json,hashlib,sys,shutil
from pathlib import Path
r=Path(sys.argv[1])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
value=dict(schema='sam.measurement-benchmark.build.v1',
    manifest_sha256=sha(r/'measurement-package.json'),
    binary_sha256=sha(r/'bin/sam-measure-bench.out'),
    binary_path='bin/sam-measure-bench.out',
    build_directory=str((r/'build').resolve()),
    rebuild_policy='force source rebuild under shared build locks',
    provider=json.loads((r/'provider-receipt.json').read_text()))
p=r/'build-receipt.json'
if p.exists():
    if json.loads(p.read_text())!=value:raise SystemExit('Existing build receipt differs')
else:
    with p.open('x') as f:json.dump(value,f,indent=2);f.write('\n')
PY
if test -n "$I"; then
  python3 -B tools/sam_measure_bench/campaign.py prepare --state "$S" --legacy-package "$P" --source-attempt "$A" --integrity-index "$I" --shots "$SHOTS"
else
  python3 -B tools/sam_measure_bench/campaign.py prepare --state "$S" --legacy-package "$P" --source-attempt "$A" --shots "$SHOTS"
fi
python3 -B tools/sam_measure_bench/campaign.py submit --state "$S"
python3 -B tools/sam_measure_bench/campaign.py watch --state "$S"

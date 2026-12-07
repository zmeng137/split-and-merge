#!/bin/sh
# Run the three SAM workloads end to end on this machine (8 MPI ranks) and
# print their key results. Prerequisite: `make install` (or run `make demo`).
#
#   1. Torus: periodic 3x3 transverse-field Ising time evolution (dense MPS),
#      checked against an exact state-vector reference.
#   2. Circuit: 12-qubit random circuit (2x6 grid, 5 cycles), chi_max = 4.
#   3. Measurement: observables, amplitudes and Born samples of the MPS saved by (2).
#
# Every run is a directory under build/demo/<name>/<attempt>/ ; see
# docs/guide/RESULT-FILES.md for what each output file means.
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
PREFIX=${SAM_PREFIX:-$PWD/build/x86-install}
DEPS=${SAM_DEPS:-$HOME/.cache/sam-deps}
if ! command -v mpicxx >/dev/null 2>&1 && [ -x "$DEPS/bin/mpicxx" ]; then
  PATH=$DEPS/bin:$PATH
  LD_LIBRARY_PATH=$DEPS/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export PATH LD_LIBRARY_PATH
fi
[ -d "$DEPS/python" ] && export PYTHONPATH="$DEPS/python${PYTHONPATH:+:$PYTHONPATH}"
: "${SAM_X86_MEMORY_BYTES:=$((32 << 30))}"   # cap the local memory budget at 32 GiB
export SAM_X86_MEMORY_BYTES
OUT=$PWD/build/demo
rm -rf "$OUT"
mkdir -p "$OUT"

submit() {  # submit PARAMS NAME -> prints the attempt directory
  "$PREFIX/bin/sam-submit" --cluster local --params "$1" --state-root "$OUT/$2" --foreground \
    > "$OUT/$2.log" 2>&1 || { tail -20 "$OUT/$2.log" >&2; exit 1; }
  sed -n 's/^Attempt: //p' "$OUT/$2.log" | tail -1
}

echo "== 1. Torus Ising 3x3 (examples/torus/torus-3x3.json)"
torus=$(submit examples/torus/torus-3x3.json torus)
echo "   result: $torus/result/measurements.csv"
python3 - "$torus" examples/torus/torus-3x3.json <<'PY'
import csv, subprocess, sys
rows = list(csv.DictReader(open(sys.argv[1] + '/result/measurements.csv')))
print('   step   time    norm2              mz')
for r in rows[::max(1, len(rows) // 5)]:
    print(f"   {r['step']:>4}  {float(r['time']):5.2f}  {float(r['norm2']):.15f}  {float(r['mz']):+.12f}")
try:
    exact = subprocess.run([sys.executable, 'tests/reference/torus_exact.py', sys.argv[2]],
                           check=True, capture_output=True, text=True).stdout.split()
    ref = {int(l.split(',')[0]): float(l.split(',')[2]) for l in exact if l[0].isdigit()}
    err = max(abs(float(r['mz']) - ref[int(r['step'])]) for r in rows)
    print(f'   max |mz - exact state vector| = {err:.2e}')
except Exception as error:  # numpy missing: skip the reference
    print('   (exact reference skipped: %s)' % str(error).splitlines()[-1][:80])
PY

echo "== 2. Random circuit, 12 qubits, chi_max=4 (examples/circuit/circuit-parallel-chi4.json)"
circuit=$(submit examples/circuit/circuit-parallel-chi4.json circuit)
echo "   result: $circuit/result/stage6/"
python3 - "$circuit" <<'PY'
import json, sys
stage6 = sys.argv[1] + '/result/stage6/'
norm = json.load(open(stage6 + 'norm_evidence.json'))['evidence']
summary = json.load(open(stage6 + 'truncation_journal.json'))['overall_summary']
print(f"   norm^2 before final normalization = {norm['measured_pre_normalization_norm2']:.12f}")
for key, value in summary.items():
    if isinstance(value, (int, float)) and 'weight' in key:
        print(f'   {key} = {value}')
PY

echo "== 3. Measure the saved circuit MPS (examples/measurement/measure-circuit-9site.json)"
python3 - "$circuit" "$OUT" <<'PY'
import json, sys
request = json.load(open('examples/measurement/measure-circuit-9site.json'))
request['source_attempt'] = sys.argv[1]
request['deployment']['state'] = sys.argv[2] + '/measure'
json.dump(request, open(sys.argv[2] + '/measure-request.json', 'w'), indent=1)
PY
measure=$(submit "$OUT/measure-request.json" measure)
echo "   result: $measure/result.json"
python3 - "$measure" <<'PY'
import json, sys
result = json.load(open(sys.argv[1] + '/result.json'))
for entry in result['measurements'][:6]:
    value = {k: v for k, v in entry.items() if k != 'query'}
    print(f"   {entry['query'].get('label'):>12}: {json.dumps(value)[:90]}")
PY
echo "Done. All outputs are under $OUT/."

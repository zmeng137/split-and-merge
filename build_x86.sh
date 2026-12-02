#!/bin/sh
# User-space build from common/ + component overlays; no system changes.
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
: "${SAM_X86_SCALAPACK_LIBS:=-lscalapack-openmpi}"
: "${SAM_X86_BUILD_JOBS:=4}"
if [ -z "${SAM_X86_SOURCE_COMMIT:-}" ]; then
  if [ -f source-manifest.json ]; then
    SAM_X86_SOURCE_COMMIT=$(python3 -c 'import json; print(json.load(open("source-manifest.json"))["baseline_commit"])')
  else
    SAM_X86_SOURCE_COMMIT=$(git rev-parse HEAD)
  fi
fi
python3 -B source_tree.py circuit --output build/x86-circuit-source/source
python3 -B source_tree.py measurement --output build/x86-measurement-source
# Drop objects whose source was deleted, so they never enter the build receipt.
python3 - <<'PY'
from pathlib import Path
for objects, source in (('build/x86-circuit-source/objects', 'build/x86-circuit-source/source'),
                        ('build/x86-measurement-objects', 'build/x86-measurement-source')):
    for dep in Path(objects).rglob('*.d'):
        primary = dep.read_text().replace('\\\n', ' ').split(':', 1)[1].split()[:1]
        if primary and not primary[0].startswith('/') and not (Path(source) / primary[0]).exists():
            dep.with_suffix('.o').unlink(missing_ok=True)
            dep.unlink()
            for exe in ('build/x86-circuit-source/sam.out', 'build/x86-circuit-source/sam-qualify.out',
                        'build/x86-measurement-bin/sam-measure-bench.out'):
                Path(exe).unlink(missing_ok=True)  # relink without the removed object
PY
make -C build/x86-circuit-source/source -f Makefile -f config/x86.mk -j"$SAM_X86_BUILD_JOBS" \
  sam-x86 sam-x86-qualify SAM_X86_SCALAPACK_LIBS="$SAM_X86_SCALAPACK_LIBS" \
  SAM_X86_SOURCE_COMMIT="$SAM_X86_SOURCE_COMMIT"
make -C build/x86-measurement-source -f tools/sam_measure_bench/build.mk -f mk/sam_x86_measurement.mk -j"$SAM_X86_BUILD_JOBS" \
  BUILD=../x86-measurement-objects EXE=../x86-measurement-bin/sam-measure-bench.out \
  SCALAPACK_LIBS="$SAM_X86_SCALAPACK_LIBS -lopenblas"
PYTHONPATH=build/x86-measurement-source/tools python3 -B -m sam_x86.build_receipt "$PWD"
printf '%s\n' 'Build complete. Run the explicit sam_x86.install qualification before submitting JSON.'

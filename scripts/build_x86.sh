#!/bin/sh
# Build the x86 (Open MPI + OpenBLAS + Netlib ScaLAPACK) executables from src/.
# Outputs: build/x86/{sam.out,sam-qualify.out,sam-measure-bench.out,build-receipt.json}
# No system changes; objects live under build/x86/.
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
: "${SAM_X86_SCALAPACK_LIBS:=-lscalapack-openmpi}"
: "${SAM_X86_BUILD_JOBS:=4}"
: "${SAM_X86_SOURCE_COMMIT:=$(git rev-parse HEAD)}"
# Drop objects whose source was deleted, so they never enter the build receipt.
python3 - <<'PY'
from pathlib import Path
for objects in ('build/x86/objects', 'build/x86/measure-objects'):
    for dep in Path(objects).rglob('*.d'):
        primary = dep.read_text().replace('\\\n', ' ').split(':', 1)[1].split()[:1]
        if primary and not primary[0].startswith('/') and not (Path('src') / primary[0]).exists():
            dep.with_suffix('.o').unlink(missing_ok=True)
            dep.unlink()
            for exe in ('sam.out', 'sam-qualify.out', 'sam-measure-bench.out'):
                Path('build/x86', exe).unlink(missing_ok=True)  # relink without the removed object
PY
make -C src -f Makefile -f config/x86.mk -j"$SAM_X86_BUILD_JOBS" \
  sam-x86 sam-x86-qualify SAM_X86_SCALAPACK_LIBS="$SAM_X86_SCALAPACK_LIBS" \
  SAM_X86_SOURCE_COMMIT="$SAM_X86_SOURCE_COMMIT"
make -C src -f mk/measure.mk -f mk/sam_x86_measurement.mk -j"$SAM_X86_BUILD_JOBS" \
  BUILD=../build/x86/measure-objects EXE=../build/x86/sam-measure-bench.out \
  SCALAPACK_LIBS="$SAM_X86_SCALAPACK_LIBS -lopenblas"
PYTHONPATH=python python3 -B -m sam_x86.build_receipt "$PWD"
printf '%s\n' 'Build complete. Next: make install (qualifies the binaries and installs bin/sam-submit).'

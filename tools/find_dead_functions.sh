#!/bin/sh
# Build every production binary and native test program with per-function
# sections at -O0 -fno-inline, link with --gc-sections, then report functions
# no binary keeps: python3 tools/dead_functions.py build/gc/logs
# Needs mpicxx, ScaLAPACK and OpenBLAS (see tools/check.py for SAM_DEPS).
set -eu
cd "$(dirname "$0")/.."
ROOT=$PWD
G=$ROOT/build/gc
W=$ROOT/tools/gc_cxx.sh
J=${JOBS:-$(nproc)}
C=$(git rev-parse HEAD)
rm -rf "$G"
python3 -B source_tree.py circuit --output build/gc/circuit >/dev/null
python3 -B source_tree.py measurement --output build/gc/measurement >/dev/null
export SAM_GC_LOG_DIR=$G/logs
FLAGS='-std=c++17 -fno-fast-math -ffp-contract=off -I. -Isam -isystem third_party -DSAM_LOCAL_MATH_BACKEND_SYSTEM=1 -DOMPI_SKIP_MPICXX=1 -DSAM_JOB_ENTRY_NO_MAIN=1 -DSAM_PRODUCT_RUNTIME_DISABLE_DENSE_VALIDATION=1 -DSAM_PRODUCT_DISABLE_FACTOR_ARTIFACTS=1 -DSAM_CHECKPOINT_OPENSSL=1 -DSAM_MEASUREMENT_SCALAPACK_ENABLED=1 -fopenmp'
LIBS='SAM_PRODUCT_LOCAL_MATH_LDLIBS=-llapacke -lopenblas'
MPI_LIBS='SAM_GENERIC_MPI_PRODUCT_LDLIBS=-lscalapack-openmpi -lopenblas'
cd "$G/circuit"
make -j"$J" -f Makefile -f config/x86.mk sam-x86 sam-x86-qualify SAM_X86_MPICXX="$W" \
  SAM_X86_SCALAPACK_LIBS=-lscalapack-openmpi SAM_X86_SOURCE_COMMIT="$C" \
  SAM_X86_EXE="$G/x86-sam.out" SAM_X86_QUALIFY_EXE="$G/x86-qualify.out" > "$G/x86.log" 2>&1
make -j"$J" -f Makefile -f sam_lingsheng/validation/site.mk -f sam_lingsheng/validation/telemetry.mk \
  sam-lingsheng-validation-binaries SAM_STAGE2B4A_MPICXX="$W" MPICXX="$W" \
  SAM_LINGSHENG_SOURCE_COMMIT="$C" "SAM_LINGSHENG_PRODUCT_FLAGS=$FLAGS" "$LIBS" "$MPI_LIBS" \
  > "$G/lingsheng.log" 2>&1
for test in optimization-compatibility sector-completion local-threading layout-handoff projected-core; do
  make -j"$J" -f Makefile -f "tools/sam_zn_validation/native-$test.mk" "native-$test" \
    SAM_STAGE2B4A_MPICXX="$W" MPICXX="$W" SAM_LINGSHENG_SOURCE_COMMIT="$C" \
    "SAM_LINGSHENG_PRODUCT_FLAGS=$FLAGS" "$LIBS" "$MPI_LIBS" > "$G/native-$test.log" 2>&1
done
cd "$G/measurement"
make -j"$J" -f tools/sam_measure_bench/build.mk all MPICXX="$W" BUILD="$G/mobj" EXE="$G/measure.out" \
  > "$G/measure.log" 2>&1
cd "$ROOT"
python3 -B tools/dead_functions.py "$G/logs" "$@"

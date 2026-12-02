#!/bin/sh
# Reassemble build/gc views and build every product with strict warnings,
# continuing past errors; prints the log path for remove_dead_functions.py --unused-log.
set -u
cd "$(dirname "$0")/.."
G=build/gc; C=$(git rev-parse HEAD); J=${JOBS:-$(nproc)}
python3 -B source_tree.py circuit --output $G/circuit >/dev/null
python3 -B source_tree.py measurement --output $G/measurement >/dev/null
STRICT='-std=c++17 -O0 -fno-fast-math -ffp-contract=off -I. -Isam -isystem third_party -DSAM_LOCAL_MATH_BACKEND_SYSTEM=1 -DOMPI_SKIP_MPICXX=1 -DSAM_JOB_ENTRY_NO_MAIN=1 -DSAM_PRODUCT_RUNTIME_DISABLE_DENSE_VALIDATION=1 -DSAM_PRODUCT_DISABLE_FACTOR_ARTIFACTS=1 -DSAM_CHECKPOINT_OPENSSL=1 -DSAM_MEASUREMENT_SCALAPACK_ENABLED=1 -Wall -Wextra -Wpedantic -Werror -fopenmp'
{
  (cd $G/circuit && make -k -j"$J" -f Makefile -f sam_lingsheng/validation/site.mk -f sam_lingsheng/validation/telemetry.mk \
    sam-lingsheng-validation-binaries SAM_LINGSHENG_SOURCE_COMMIT="$C" "SAM_LINGSHENG_PRODUCT_FLAGS=$STRICT" \
    'SAM_PRODUCT_LOCAL_MATH_LDLIBS=-llapacke -lopenblas' 'SAM_GENERIC_MPI_PRODUCT_LDLIBS=-lscalapack-openmpi -lopenblas')
  (cd $G/circuit && make -k -j"$J" -f Makefile -f config/x86.mk sam-x86 sam-x86-qualify SAM_X86_SCALAPACK_LIBS=-lscalapack-openmpi \
    SAM_X86_SOURCE_COMMIT="$C" SAM_X86_EXE=../x86.out SAM_X86_QUALIFY_EXE=../x86q.out SAM_X86_BUILD_DIR=../x86obj)
  (cd $G/measurement && make -k -j"$J" -f tools/sam_measure_bench/build.mk all BUILD=../mobj2 EXE=../m.out)
} > $G/cascade.log 2>&1
echo "$G/cascade.log: $(grep -c ' error:' $G/cascade.log) errors"

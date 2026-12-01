# Distributed checkpoint overlap

Build with `make -f tools/sam_checkpoint_overlap/build.mk`. The site may override
`MPICXX`, `BUILD`, `EXE`, `SCALAPACK_LIBS` and `BACKEND_FLAGS` as for the saved-MPS
measurement tool. Launch under MPI with disjoint CPU affinity:

```bash
sam-checkpoint-overlap.out LEFT_CHECKPOINT RIGHT_CHECKPOINT OUTPUT_DIRECTORY MEMORY_BYTES_PER_RANK THREADS [LEFT_INTEGRITY_INDEX|-] [RIGHT_INTEGRITY_INDEX|-]
```

Either checkpoint can be a native SAMNCP1 directory or a legacy SAMDPC2 file.
Optional legacy integrity indexes must already exist; they are read-only. Native
checkpoints take `-` for the index. The output directory must be new and outside
both inputs. Checkpoint files and indexes are never modified or deleted.

Both recovered states share one per-rank memory ledger. Allocation, panel sizes,
communication frames and LP64 limits are checked. Insufficient admitted memory
fails; the tool does not reduce memory guards or silently switch to serial work.
The two states must have identical ordered physical blocks/site order. Bond
dimensions and gauges may differ. Arbitrary repartitioning is not implemented.

For each block it evaluates `E' = sum_s A_s^H E B_s` using actual ScaLAPACK
`PZGEMM`, including each state's own Schmidt weights once. Bounded physical
panels reuse the existing distributed measurement importer and routing. The
cross environment remains distributed between blocks; only the final scalar is
collected. There is no dense `2^N` state or global MPS gather. Both norms are
explicitly contracted, irrespective of stored gauge or normalization labels.

`result.json` (schema `sam.checkpoint_overlap.v1`) binds canonical input paths to
verified manifest/header/payload identity. It saves raw complex overlap, both
complex norm squares, normalized complex overlap, its magnitude, and the exact
computed `error = 1 - abs(normalized_overlap)` without clamping. The test is
strictly `error < 1e-13`. Norms must be finite, positive and have relative
imaginary residual at most `1e-13`. A magnitude overshoot up to `1e-13` is
explicitly marked `ROUND_OFF_OVERSHOOT`; a larger overshoot is
`INVALID_OVERSHOOT` and fails even though its raw error is negative. Invalid norm
normalization is recorded as null, with a failure reason.

Exit codes: `0` passed, `2` completed diagnostic but failed the numerical test,
`1` runtime/input/integrity error. Each completed contraction and recovery is
saved immediately. Numerical `.log` files hold bounded JSON progress at existing
block/panel/kernel boundaries, approximately every 30 seconds; library calls and
native recovery are not interruptibly observable. Explicit routing statistics
exclude internal PBLAS traffic. `memory_status=NOT_VERIFIED` is intentional until
the job's external cgroup evidence is available.

Development-only tests (never upload these): `sam_test/mpi_mps_overlap.mk`,
`sam_test/test_mpi_mps_overlap.cc`, and `integration.py`. They use independent
dense small states, different complex gauges/bond dimensions, empty source ranks,
bounded multiple panels, insufficient memory, finite-output failure injection,
native/legacy recovery, integrity rejection and source immutability.

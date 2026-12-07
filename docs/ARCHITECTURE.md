# Architecture

## What happens in one run

```
params.json ──► sam-submit (python/sam_submit) ──► backend launcher (python/sam_x86, or a cluster's registered launcher)
                                                     │
          ┌──────────────────────────────────────────┘
          ▼
 sam.out science-plan   models/ + io/ parse the input; planning/ derives matrix sizes per block
 sam.out plan           planning/ + runtime/ choose ranks, process grid, memory admission  -> plan.json
 mpirun sam.out run     app/ services drive the engine:
                          mps/        merge a block of columns into one distributed tensor (parallel/)
                                      apply gates (models/ gate matrices)
                                      split back by truncated SVD/QR (parallel/ ScaLAPACK providers)
                          symmetry/   same, per Z_n charge sector (zn-swap-run)
                          measurement/ observables / samples along the way or at the end
                          io/         checkpoints, result bundles, CSV/JSONL logs
                          profiling/  per-rank profiles and frontend progress events
          ▼
 result/ (measurements.csv, summary.json, final MPS, stage6/ bundle, ...) — docs/guide/RESULT-FILES.md
```

## Layers of `src/sam/`

Bottom to top. The "Includes" column is the intended direction. Measured at the 2026-12
reorganization, 773 of the 849 cross-layer includes (91%) follow it. The 76 upward ones are real
couplings in the code, not misfiled files. Most come from three pairs:

- `mps` → `io` (13): the engine writes and reads checkpoint formats.
- `mps` → `planning` (9): the engine asks the SVD-backend planner which route to take.
- `runtime` ↔ `profiling` (10): environment probes and profiles instrument each other.

Removing these would mean changing code, which the reorganization deliberately did not do.

| # | Layer | Responsibility | Includes |
|---|---|---|---|
| 0 | `core/` | types, strict JSON, SHA-256, deterministic RNG, checked arithmetic, errors | — |
| 1 | `linalg/` | single-rank dense matrices, LAPACK/BLAS/KML backends, exact/truncated factorizations, memory budgets | core |
| 1 | `runtime/` | MPI identity, thread budgets, CPU affinity, memory limits, platform and filesystem qualification | core |
| 1 | `profiling/` | performance-profile schema, interval ledgers, process telemetry, frontend events | core, runtime |
| 2 | `parallel/` | block-cyclic layouts, collective transport/transcripts, process groups, tensor shards, distributed SVD/QR/GEMM interfaces and their ScaLAPACK providers | core, linalg, runtime, profiling |
| 3 | `models/` | circuit IR and compiler, gate matrices, topology, experiment spec, Torus Ising definition | core |
| 3 | `mps/` | split-and-merge engine: block MPS, merge/split transactions, layer compiler/executor, regroup, SVD retention. `local/` single-rank engine, `native/` ScaLAPACK-resident engine, `swap/` Torus swap evolution | layers 0–2, models |
| 3 | `symmetry/` | Z_n bases, sector tensor layouts, sector-wise randomized/partial SVD with certification; `distributed/` ScaLAPACK Z_n kernels and `zn-swap-run` runtime | layers 0–2, mps/swap |
| 4 | `measurement/` | transfer environments, expectation values, connected correlators, amplitudes, Born sampling | layers 0–3 |
| 4 | `planning/` | resource/scientific planning: chi → matrix shapes → nodes, ranks, grids; SVD backend selection | layers 0–3 |
| 4 | `io/` | input parsers (QASM 2.0, QSIM, circuit IR v2), checkpoint formats, result bundles, collective file I/O | layers 0–3 |
| 5 | `app/` | `sam.out` product services: job contract, plan/run CLIs, circuit/swap/measure services | everything below |

Above `src/sam/`:

- `src/platforms/x86/`: `main.cc` of the x86 `sam.out` and the `sam-qualify.out` reference program.
- `src/platforms/lingsheng/`: `main.cc` of the cluster `sam.out` (also built locally by `make product`
  as the generic MPI build that runs `zn-swap-run`), launch runtime, resource plan decoding.
- `src/apps/`: `measure/` (`sam-measure-bench.out`, standalone measurement), `checkpoint_overlap/`,
  `zn_resource_plan/` (host-only Z_n resource planner).

## Executables and build targets

All builds run in `src/` and write only to `build/`.

| Command | Output | Make rules |
|---|---|---|
| `make` (`scripts/build_x86.sh`) | `build/x86/sam.out`, `sam-qualify.out`, `sam-measure-bench.out` | `src/config/x86.mk`, `src/mk/sam_x86.mk`, `src/mk/measure.mk` |
| `make product` | `build/product/sam.out`, `sam-context.out` | `src/mk/sam_lingsheng.mk`, `lingsheng_site.mk`, `lingsheng_telemetry.mk` |
| `make -C src zn-resource-plan` | `build/zn-resource/zn-resource-plan` | `src/Makefile` |
| cluster (Kunpeng/KML) | same as `make product` with `-f config/lingsheng.mk` | `src/config/lingsheng.mk` |

Shared source lists are in `src/mk/product_sources.mk`. Numerics are compiled with
`-fno-fast-math -ffp-contract=off -Werror`.

## Python (`python/`)

`python/` is the single `PYTHONPATH` root.

- `sam_submit`: `sam-submit --cluster NAME --params FILE` front end. It dispatches to the backend
  launcher registered for that cluster in `clusters.json`.
- `sam_x86`: install/qualify the x86 binaries; local prepare → plan → `mpirun` → status.
- `sam_job`: job preparation shared by backends (JSON I/O, problem normalization, scientific plan, swap plan).
- `sam_measure`: measurement request validation, checkpoint probing and result checks.
- `sam_resources.py`, `sam_large_resources.py`, `zn_resource_launch.py`: resource planners (outputs pinned
  by `tests/golden/`). `zn/read_native_zn_state.py`: independent reader of saved Z_n states.

The Lingsheng/Donau cluster launch scripts were removed in the 2026-12 reorganization; git history
still has them. The cluster C++ (`src/platforms/lingsheng`, `src/config/lingsheng.mk`) is kept and
compile-checked. A cluster backend registers its own launcher in `clusters.json` (docs/guide/CLUSTERS.md).

## Tests (`tests/`)

`python3 tests/check.py [--tier portable|native|all]` runs all of these:

| Tier | What |
|---|---|
| portable | source manifest; Python unit tests (`tests/python`); 34 Z_n C++ controls (`tests/zn/validation/portable.py`); Z7 basis/layout/truncation (`tests/unit/zn`); standalone C++ tests; golden planner outputs |
| native | Lingsheng/KML syntax check; native MPI test programs (`tests/zn/validation/native-*.mk`); product, measurement, Pauli and x86 builds; x86 install qualification; `tests/e2e.py` |

`tests/e2e.py` runs the inputs in `examples/` through the installed `sam-submit` and checks them three ways:

- against independent references: an exact state vector for Torus (`tests/reference/torus_exact.py`),
  and parallel = serial agreement for circuits;
- against goldens in `tests/golden/e2e/expected.json`;
- against benchmark timings (reported, not gating).

`--only NAME` runs one case.

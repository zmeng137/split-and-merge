# What SAM computes, how, and what it outputs

Functional inventory used as the baseline for the refactor. Every behaviour
listed here is pinned by a check in `tools/check.py` (column "Guarded by").

## Workloads

| Input `schema` | Workload | Numerical engine | Main outputs | Guarded by |
|---|---|---|---|---|
| `sam.job.v2` (experiment / circuit IR / QSIM / QASM 2.0) | Quantum circuit simulation on a 2D qubit grid: gates applied to an MPS, column blocks merged, gates applied, split back by truncated SVD | `sam/distributed` (parallel ScaLAPACK runner) or serial runner; `sam/experiment` parses/materializes circuit sources | `result/stage6/` bundle (norm evidence, truncation journal, timings, final MPS `FINAL.samdpc2` or native shards), `measurement/measurement_result.json`, `measurement/samples.txt` | e2e `circuit-{parallel,serial}-{chi4,exact}`, `qasm-8`: parallel = serial on untruncated state, NORM = 1, goldens; planner goldens |
| `sam.swap_ising.v1` | Periodic 2D transverse-field Ising ("Torus") time evolution, Strang steps RX·ZZ·RX, column partitions P/Q or automatic pairs | Dense swap runtime (`sam/platform/mpi_swap_mps_runtime`) | `measurements.csv` (`step,time,norm2,mz,mz2`), `summary.json`, `operations.jsonl`, `program.json`, `final-mps/` | e2e `torus-3x3`, `torus-4x3-auto`: exact state vector (`tools/reference/torus_exact.py`) to 1e-11 |
| same, via `sam.out zn-swap-run` (`sam.zn_swap_run.v1` config) | Same physics with the rows-fold Z_n translation symmetry: tensors stored per charge sector, sector-wise (randomized/partial) SVD | `sam/platform/scalapack_zn_*`, `sam/symmetry` | `moments.jsonl`, `spectra/`, per-rank operation logs, `final-state/`, `acceptance.json`, optional checkpoints | e2e `torus-3x4-zn` (exact, 1e-11), `torus-3x4-zn-chi4` (golden), `zn-5x6-partial` (default partial SVD vs complete-backend golden); ZN portable controls |
| `sam.measurement.job.v1` | Observables, amplitudes, connected correlators and Born sampling of a saved MPS | `sam/measurement` (distributed transfer environments, shared-prefix sampling) | `result.json`, sample files, numerical progress logs | e2e `*-measure` runs: every value and every Born sample pinned |
| Pauli/MPO (opt-in) | Reverse Pauli propagation from a saved Z_n state | `pauli_propagation/` overlay on the circuit core | matched-time moments | Pauli step tests; native build |

## Entry points

- `sam.out` (circuit view, LingSheng/x86 build): `science-plan`, `plan`, `run`,
  `verify-plan`, `attest-plan`, `verify-result`, `swap-plan`/`swap-run` (legacy
  aliases), `zn-swap-run`, `build-identity`.
- `sam-measure-bench.out` (`common/tools/sam_measure_bench`): measurement product.
- `sam-submit --cluster local|lingsheng|…` (`common/tools/sam_submit`): one
  submission front end; `sam_x86` installs, qualifies and launches on x86.
- Resource planners: `sam_resources.py`, `sam_large_resources.py`,
  `zn_resource_plan.cc` (pinned by `tools/golden/*.json`).

## Source map (after refactor)

| Directory | Responsibility | Lines |
|---|---|---:|
| `common/sam/distributed` | Block MPS, merge/split transactions, distributed SVD/QR orchestration, checkpoint formats | 61.7k |
| `common/sam/platform` | MPI/ScaLAPACK/OpenBLAS/KML backends, Z_n tensors and factorizations, swap runtimes | 45.3k |
| `common/sam/local` | Single-rank tensors, truncation policy and ledgers, memory budgets | 10.2k |
| `common/sam/app` | Product services: job contracts, CLI, result bundles | 8.8k |
| `common/sam/measurement` | Environments, observables, correlators, Born sampling | 7.7k |
| `common/sam/benchmark` | Profiling schema, matched resume payloads | 7.5k |
| `common/sam/experiment` | Circuit sources: QASM, QSIM, circuit IR, materialization | 5.0k |
| `common/sam/resource`, `planning`, `contracts`, `symmetry` | Resource planning, hashing/contracts, Z_n bases | 10.7k |
| `common/sam_lingsheng`, `common/sam_x86` | Cluster (Kunpeng/KML) and x86 platform adapters | |
| `circuit/` | Overlay with circuit-only tests and tools; the measurement view is `common/` alone | |

## Benchmarks

A broader accuracy/performance/memory study across lattice sizes, field
strengths, chi and circuit depth is in [STUDY-REPORT.md](STUDY-REPORT.md)
(`tools/study.py`).


`tools/e2e.py` times every case and compares with
`tools/golden/e2e/benchmark-baseline.json` (reported, not gating; >1.25× is
flagged `SLOWER`). Dedicated benchmark cases: `bench-torus-5x5` (dense Torus,
25 spins) and `bench-circuit-21` (21-qubit circuit). Refresh the baseline with
`python3 tools/e2e.py --update-benchmark` on an idle machine.

### Refactor benchmark record (2026-12-02, 64-core x86, OpenBLAS, 8 ranks)

| Case | Pre-refactor baseline (56ac045) | After refactor | Ratio |
|---|---:|---:|---:|
| bench-torus-5x5 | 47.05 s | 46.95 s | 1.00 |
| bench-circuit-21 | 12.57 s | 12.59 s | 1.00 |
| torus-3x4-zn (Z_n backend; baseline at c962b29) | 1.45 s | 1.35 s | 0.93 |

All 1186 end-to-end scientific outputs (observables, norms, truncation
weights, measurement values, Born samples) match the pre-refactor goldens.

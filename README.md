# SAM — split-and-merge MPS simulator

SAM evolves matrix product states (MPS) on 2D lattices with MPI + ScaLAPACK.
Lattice columns (or rows) are grouped into blocks. Each block is **merged** into one
distributed tensor, the gates are applied, and the block is **split** back into MPS sites
with truncated SVD/QR. Z_n charge sectors are exploited when the model has the symmetry.

| Workload | Input `schema` | Example |
|---|---|---|
| Random / QASM / QSIM quantum circuits on a qubit grid | `sam.job.v2` | `examples/circuit/` |
| Periodic 2D transverse-field Ising ("Torus") time evolution, dense or Z_n | `sam.swap_ising.v1` | `examples/torus/` |
| Observables, amplitudes, connected correlators, Born samples of a saved MPS | `sam.measurement.job.v1` | `examples/measurement/` |

## Quick start (one Linux x86 machine)

Requirements: `g++`, `python3`, Open MPI, OpenBLAS, Netlib ScaLAPACK, LAPACKE, OpenSSL
(Ubuntu: `libopenmpi-dev openmpi-bin libscalapack-openmpi-dev libopenblas-dev liblapacke-dev libssl-dev`).
A user-space copy in `~/.cache/sam-deps` (`bin/ lib/ include/ python/`) is picked up automatically.

```sh
make            # build build/x86/{sam.out, sam-qualify.out, sam-measure-bench.out}   (~1 min)
make install    # numerical qualification on 8 ranks, installs build/x86-install/bin/sam-submit
make demo       # Torus (vs exact state vector), random circuit, measurement of its MPS
make test       # portable tests (no MPI needed); `make test-all` adds builds + end-to-end goldens
```

Run your own input:

```sh
build/x86-install/bin/sam-submit --cluster local --params examples/torus/torus-3x3.json \
    --state-root runs/ --foreground
# prints "Attempt: runs/<id>"; Torus results are in runs/<id>/result/measurements.csv
```

The local backend uses 1 node, 8 MPI ranks and 1 thread per rank. `SAM_X86_MEMORY_BYTES`
caps its memory budget. Input fields: [docs/guide/PLATFORM-PARAMS.md](docs/guide/PLATFORM-PARAMS.md).
Output files: [docs/guide/RESULT-FILES.md](docs/guide/RESULT-FILES.md).

## Repository layout

```
Makefile              build / install / demo / test entry points (see above)
src/                  all C++; the build root (make -C src ...)
  sam/                numerical library, one directory per layer (below)
  platforms/x86/      x86 executable: plan/run CLI, qualification program
  platforms/lingsheng/ Kunpeng/KML cluster executable and launch runtime (also the generic MPI product build)
  apps/               small standalone executables: measure (sam-measure-bench), checkpoint_overlap, zn_resource_plan
  Makefile mk/ config/  build rules: product_sources.mk (source lists), sam_x86.mk, measure.mk, ...
  third_party/        nlohmann json.hpp
python/               submission front end (PYTHONPATH root)
  sam_submit/          `sam-submit --cluster NAME` unified front end
  sam_x86/             x86 install, qualification, local prepare -> plan -> mpirun -> status
  sam_job/             shared job preparation: JSON I/O, problem normalization, scientific plan, swap plan
  sam_measure/         measurement request validation, checkpoint probing, result checks
  sam_resources.py     resource planner (chi/core dimension -> nodes, ranks, grid); zn_resource_launch.py
  zn/read_native_zn_state.py  independent reader of a saved Z_n final state (NumPy)
examples/             runnable inputs: circuit/ torus/ measurement/ benchmark/ planning/, run_demo.sh
tests/                check.py (all tests), e2e.py (end-to-end vs exact + goldens), unit/ zn/ python/ golden/ reference/
scripts/              build_x86.sh, cluster build-profile verifiers, study.py (parameter study), update_source_manifest.py
extensions/pauli_propagation/  opt-in reverse Pauli / MPO measurement (own assemble.py + build.py)
docs/                 ARCHITECTURE.md, guide/ (inputs, outputs, clusters), design/ (algorithms), contracts/ (JSON schemas)
```

## Source architecture (`src/sam/`)

Layers from the bottom up. A layer includes only layers below it, with the few
exceptions listed in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

| Layer | Responsibility |
|---|---|
| `core/` | Basic types, strict JSON, SHA-256, deterministic RNG, checked arithmetic, errors |
| `linalg/` | Single-rank dense matrices, LAPACK/BLAS/KML backends, truncated factorizations, memory budgets |
| `runtime/` | Process environment: MPI identity, thread budgets, CPU affinity, memory limits, platform qualification |
| `profiling/` | Performance profiles, interval ledgers, telemetry, frontend progress events |
| `parallel/` | Distributed linear algebra: block-cyclic layouts, collective transport, process groups, ScaLAPACK QR/LQ/SVD/GEMM providers |
| `models/` | Physics input: circuit IR, compiler, gate matrices, topology, Torus Ising definition |
| `mps/` | **The split-and-merge engine**: block MPS, merge/split transactions, layer compiler/executor, regroup, distributed SVD retention. `mps/local/` single-rank version, `mps/native/` ScaLAPACK-resident backend, `mps/swap/` Torus swap evolution |
| `symmetry/` | Z_n charge sectors: bases, tensor layouts, sector-wise (randomized/partial) SVD; `symmetry/distributed/` ScaLAPACK Z_n kernels and the `zn-swap-run` runtime |
| `measurement/` | Transfer environments, observables, connected correlators, Born sampling |
| `planning/` | Resource and scientific planning: chi -> matrix sizes -> nodes/ranks/grids, SVD backend selection |
| `io/` | Input parsers (QASM, QSIM, circuit IR), checkpoint formats, result bundles, collective file I/O |
| `app/` | Product services behind `sam.out`: job contract, plan/run CLIs, circuit/swap/measure services |

Main executable `sam.out` subcommands: `science-plan`, `plan`, `run`, `verify-plan`,
`zn-swap-run`, `build-identity`. The Python front end calls them for you.

## Further reading

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): data flow of a run, layer dependencies, build targets
- [docs/guide/](docs/guide/): input JSON (`PLATFORM-PARAMS`, `CIRCUIT-FILE-INPUTS`, `QASM-CONTRACT`, `TORUS-ISING`), outputs (`RESULT-FILES`, `FRONTEND-JSON`, `PROFILING`), clusters (`CLUSTERS`, `SUBMISSION-FLOW`, `x86`)
- [docs/design/](docs/design/): Z_n SVD certification/communication, checkpoints, resource policy, study report

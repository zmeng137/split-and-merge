# SAM

This branch is **`pauli-propagation`**: it adds [reverse Pauli evolution and MPO measurement](docs/pauli-propagation.md) on top of the mainline. This is a separate development branch; full 28-site three-layer acceptance is not yet complete; the default mainline entry point does not enable reversal, and it is not merged into `main`.

New on 2026-11-25: [Z7 single-column resource planning and launch hand-off](docs/zn-resource-planning.md). Chooses nearby configurations from validated timing runs and supports a fixed node count; keeps χ, truncation and certification precision, and keeps the original input/output layout interfaces. The policy is enabled explicitly; performance scope and local/native validation boundaries are in the document.

Mainline update on 2026-11-16: [Adaptive SVD and direct measurement](docs/ZN-ADAPTIVE-SVD-MEASUREMENT.md). The 710 production files of the currently selected `sam-v26-combined-20261115` have been mapped into this repository's stable directories; the exact source and validation boundaries are in that document. The earlier freeze records below keep their historical context.

The current source freeze is the **swap/Torus and Sycamore update (2026-10-19)**. Torus uses swap evolution and direct measurement; Sycamore supports row/column blocking and the current resource and data-movement optimizations. See the [freeze notes](docs/FREEZE.md) and the [validation record](records/swap-sycamore-freeze-20261019.md).

Quantum circuit computation, standalone measurement of saved MPS, and Born sampling. The current source keeps one selected implementation per feature; historical implementations and test records are traced through Git history rather than kept as parallel version directories.

Day-to-day maintenance follows this repository's **`main` trunk**; QSIM, QASM and connected are in the trunk source, and archives are just exports of frozen commits. Experimental approaches are kept on `experiment/*` branches, and only changes that are validated and confirmed for adoption are merged into the trunk. v28 is kept on `experiment/measurement-v28` and is not part of the default implementation. Directory, branch and delivery rules are in [Trunk and experiment branches](docs/BRANCHES.md).

| Directory | Purpose |
|---|---|
| [common/](common/) | Source, build and runtime dependencies shared by computation and measurement, stored only once |
| [circuit/](circuit/) | Files specific to the current computation implementation relative to the shared source |
| [measurement/](measurement/) | Files specific to the current measurement and sampling implementation |
| [Parameter interface](docs/PLATFORM-PARAMS.md) | JSON input specification, deployment boundaries and invocation |
| [Frontend mode and progress JSON](docs/FRONTEND-JSON.md) | Parallel/serial selection, QR/SVD boundary events and incremental progress queries |
| [QASM integration contract](docs/QASM-CONTRACT.md) | File input, indexing, terminal measurement, Schema and receipt examples |
| [Serial incremental QR and layout optimization](docs/SERIAL-INCREMENTAL-QR.md) | Optional serial center moves, transposed QR, block contraction, batched routing and validation scope |
| [General ZN mainline optimizations](docs/ZN-MAINLINE-OPTIMIZATIONS.md) | Intra-rank threads, sector allocation, layout reuse, wide SVD and boundary certificates |
| [Resource policy](docs/RESOURCE-POLICY.md) | Current configuration selection, memory planning and unverified boundaries |
| [Submission planning flow](docs/SUBMISSION-FLOW.md) | Matrix sizes are first derived from the JSON, then resources are matched by the Lingsheng/x86 adaptation layer |
| [Validation and provenance](docs/VALIDATION.md) | Current changes, validation results and historical provenance |
| [χ8192 job optimization notes](docs/Z7-TFIM-CHI8192-2088719.md) | Enable/disable switches, version selection rationale and precision scope for 7×8 TFIM job 2088719 |
| [Linux x86 single machine](docs/x86.md) | 1N 8R 1T Sycamore, Torus and measurement backend for the same scientific JSON |

Sycamore and periodic 2D Ising both use `plan → run` through the [unified cluster entry point](docs/CLUSTERS.md). Torus input is `sam.swap_ising.v1`; parameters and output are in [Periodic Ising](docs/TORUS-ISING.md). The old ring-parallel, MC and full-wavefunction measurement implementations have been removed from the current source.

## JSON input

The user entry point is `sam-submit --cluster <cluster-name> --params params.json`; Sycamore and Torus share the prepare, submit and status commands, and platform differences live in backend configuration. The old Lingsheng backend remains compatible with `sam-submit job.json`. Standalone measurement can still use `tools/sam_measure_bench/submit.py --params params.json` from the deployed measurement package; the x86 unified entry point also keeps this kind of input.

Integration examples are the [circuit JSON](docs/params/circuit.json) and [measurement JSON](docs/params/measurement.json). Paths and deployment fields in the examples must be filled in by a trusted backend; the preparation stage may query nodes, and removing `--prepare-only` submits a job.

## Source and build

Both platforms use the same executable names by purpose; the main program is uniformly **`sam.out`**:

| File name | Purpose |
|---|---|
| `sam.out` | Main computation entry point; the Lingsheng production build includes the existing I/O performance recording and supports Sycamore circuits and Torus swap |
| `sam-context.out` | Lingsheng launch context, file system and runtime environment checks |
| `sam-qualify.out` | Explicit x86 install qualification |
| `sam-measure-bench.out` | Standalone measurement and Born sampling of saved MPS |
| `sam-checkpoint-overlap.out` | Checkpoint overlap tool |

Auxiliary programs are distinguished by responsibility, and file names no longer include a platform tag. After x86 installs into `bin/`, the names stay the same.
Compilers, math libraries, platform identity and build directories are still configured separately; binaries for different architectures cannot be mixed or placed in the same directory to overwrite each other.
x86 is fixed at 1N 8R 1T and includes Sycamore circuits, Torus swap and standalone measurement; circuits keep the test configuration limit of at most 27 sites, and Torus is admitted by actual tensors and memory. QR, SVD and the underlying process selection keep using the shared implementation.

The external `sam_lingsheng.validation.campaign` adaptation layer in the full deployment package must also register the main program and the context program as `sam.out` and `sam-context.out` respectively, and regenerate build and install receipts. Frozen old deployments, old task receipts and repair tools bound to historical commits keep their original identities and are not simply renamed while keeping old hashes.

Identical files are concentrated in `common/`, and differing current implementations stay in the corresponding feature directories. Use the root `source_tree.py` to assemble the full source; do not compile or run entry points directly in these three directories. The assembled `sam/` contains the algorithm and distributed runtime implementation, `sam_lingsheng/` contains the platform implementation, `tools/` contains run and build entry points, and `third_party/json.hpp` keeps its original copyright notice.

This is a production source repository, **not a complete deployment package that can be submitted directly to Lingsheng**. Source assembly also does not generate a deployment package or install receipt. Some old deployment entry points depend on modules in the external deployment package; the original `bundle.py create` requires a separate Git root and cannot be used directly on the assembled directory. Deployment requires full packaging and re-acceptance; an existing deployment cannot be overwritten while keeping old hashes. Current numerical and resource changes are detailed in the freeze records.

From the repository root, first generate source copies (Python 3.9+):

```sh
python3 source_tree.py circuit
python3 source_tree.py measurement
```

Output goes to the Git-ignored `build/circuit-source/` and `build/measurement-source/`. They keep the original relative paths, and computation and measurement use their respective selected files. Repeated assembly preserves timestamps and compile caches of unchanged files; if manual edits are detected in a copy, it refuses to overwrite. Edit the canonical sources in `common/` or the corresponding feature directory, then reassemble. `--output` only allows a subdirectory under this repository's `build/`.

After an ordinary write error, simply rerun; if the process was killed and left `.sam-source-tree.lock`, first confirm no assembly process is running, then delete the lock and retry. For structural changes such as swapping a file and a directory, choose a new output subdirectory.

On Linux with the corresponding C++17, MPI and ScaLAPACK/BLAS toolchain, use the original production build entry points:

```sh
# Inside build/circuit-source/, build the circuit program and production launch context.
make -f Makefile -f config/lingsheng.mk \
  -f sam_lingsheng/validation/site.mk -f sam_lingsheng/validation/telemetry.mk \
  SAM_LINGSHENG_OPT_LEVEL=3 \
  SAM_LINGSHENG_SOURCE_COMMIT="$(git rev-parse HEAD)" \
  -j4 sam-lingsheng-validation-binaries

# Inside build/measurement-source/, build the standalone measurement and sampling entry point.
make -f tools/sam_measure_bench/build.mk \
  -f tools/sam_integrated/measurement-lingsheng.mk \
  BUILD=build/measurement EXE=bin/sam-measure-bench.out -j4 all
```

Compile flags and link libraries follow the original configuration; this round's file parser and connected aggregation modules have been added to the production source dependency list. The root Makefile only keeps the Lingsheng production entry point, with default target `sam-lingsheng`. The generic `sam-job` standalone entry point used for local tests, old development test targets and unused historical benchmark build rules have been removed. Low-level modules named `generic` or `local` are still called by Lingsheng and cannot be deleted based on their names; the launch context, file system checks and I/O observation in `sam_lingsheng/validation/` are also production dependencies. `tools/sam_measure_bench/benchmark.cc` is the actual measurement program.

## Freeze and resource boundaries

[CURRENT.json](CURRENT.json) records the selected implementation and its source. For SVD of dimension about 120k, 32 nodes, 128 processes, 32 threads per process and an 8×16 grid are provisionally chosen, based on a 67 min 17.36 s test of a standalone 120000 square matrix. SAM performance at that tier and actual peak memory are still unverified, overall resource planning is provisional, and above 128 nodes is untested; 128 is not a hard limit in the code. Configuration selection and memory planning will be revised together later.

Only the current source, build/runtime dependencies, interface examples and brief validation records are committed; development tests, raw run logs, checkpoints, downloaded packages, binaries and caches stay outside the publication scope. Old directories, original package manifests and past reports can be recovered from the source commits.

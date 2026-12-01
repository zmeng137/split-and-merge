# Current validation entry points

The combined check of the unified cluster entry point and QR process grid/transpose protection is in the [2026-10-22 integration validation record](../records/cluster-qr-integration-20261022.md).

Local validation of the unified cluster entry point and x86 Torus integration is in the [2026-10-22 validation record](../records/cluster-interface-20261022.md). Earlier swap/Torus and Sycamore freeze evidence is in the [2026-10-19 freeze record](../records/swap-sycamore-freeze-20261019.md). The text below keeps historical records, each applying only to the old source it names. The old ring path is not part of the current implementation.

# Validation and provenance

The 2026-09-28 file input and connected measurement are included in the [local source freeze](FREEZE.md); this round's validation is listed separately in the [feature validation record](INPUT-DEVELOPMENT-VALIDATION.md). The "Current reorganization" and unchanged-numerical-source conclusions below describe an earlier source reorganization and cannot substitute for validation of new features or target-environment acceptance.

## Current reorganization

Source identical between computation and measurement is concentrated in `common/`, and differing current files stay in `circuit/` and `measurement/` respectively. `source_tree.py` generates a full source copy according to an explicit feature selection; generated directories are not committed to Git. The root Makefile keeps only production targets; old development test targets and unreferenced historical benchmark build rules were deleted.

Numerical kernels, resource policy, JSON input, checkpoint format compatibility and production run checks are all unchanged. The generic `sam-job` standalone main used only for local tests, its build target and the dense reconstruction reference header were removed; `RunSamJobMain`, called by the Lingsheng main program, is kept. Names such as `generic`, `local`, `validation` and `benchmark` do not mean every file in them is a development test, so actual production dependencies are kept. Overridable toolchain variables in the low-level build rules are used by the shared compile logic, and the production measurement entry point explicitly loads the Lingsheng configuration.

## Provenance and traceability

This reorganization is based on `8f7cea849e22b38e176a2b865a756836a75f6eb6`. That commit already contains the parameter JSON adaptation and keeps only the selected implementation for each feature. An earlier source snapshot is at `360f82e1574d39fdb27560929f57cf715434bf01`; source hashes are in the root `CURRENT.json`. Old directories, original package manifests and historical reports can be retrieved from Git history and are no longer copied into the current directory.

## Local validation

- In the assembled computation tree, 581 original files are byte-identical; in the measurement tree, 607. Each set changes 4 build files, deletes the old benchmark build files and the dense reference header, and adds a condensed production source list; `sam_job_main.cc` only removes the standalone main that the Lingsheng build already disabled. All other C++, headers, Python run entry points, Shell entry points and resource configuration match this baseline.
- The expanded lists of 177 base production sources, 200 circuit sources and 201 launch-context sources in each set are unchanged. The full compile/link commands of the computation, measurement and checkpoint diagnostic paths each match the original dry-run. The expanded compile flags, libraries, hashes and install checks of the Lingsheng profile are unchanged.
- After deleting the standalone main, the preprocessed output of `sam_job_main.cc` under production macros is byte-identical, and the affected modules recompile; the removed `sam-job` target can no longer be built.
- Actually compiled on local Ubuntu: circuit launch context, profiler program, standalone measurement program and checkpoint diagnostic program. Temporary build directories and binaries have been deleted.
- 13 source assembly regressions passed: feature isolation, incremental timestamps, cache preservation, collision and out-of-bounds rejection, local modification protection, locking, stale file handling, and recovery after an interrupted write of a new file. 12 of them pass on Windows; the symlink check was done on Ubuntu.
- 16 post-assembly parameter interface regressions pass on Windows and Ubuntu, covering old entry points, input constraints, hash binding and tamper rejection, memory admission and checkpoint indexing. The help commands of both public Python entry points run.
- The 140 Python files of both sets pass Python 3.9 syntax checks, 11 Shell files pass syntax checks, and JSON parses. The production C++ local header closures cover 487 and 511 files respectively; old test headers disabled by production macros are not build dependencies.

Detailed validation logs and development tests stay outside the publication repository; the PR keeps the review and exact commit records.

## Unverified boundaries

Full numerical computation was not rerun, and nothing was compiled, installed, submitted or performance-tested on Lingsheng. Local compilation and source consistency cannot substitute for target-environment acceptance. The repository is still a source subset; some deployment entry points need external deployment modules; source assembly does not produce a full deployment package, and the old `bundle.py create` cannot directly package the assembled directory. Updating a deployment requires rebuilding the full manifest and install receipt.

The selected 120k-dimension resource tier and overall resource planning are still provisional; SAM performance and actual peak memory are unverified, and above 128 nodes is untested. See [Resource policy](RESOURCE-POLICY.md).


## 2026-10-07 Unified torus submission frontend

Schema dispatch and a small torus adapter were added to the existing sam-submit/--params chain; numerical C++ and kernels are unchanged. Development evidence is kept outside the repository in `peps/local-validation/sam-torus-submit/`. Focused tests cover real Python controller/planning/runtime routing; install/site discovery and native qualified execution use explicit simulated boundaries; generated launch/submit scripts pass real Bash syntax checks. Output files from fault injection are used only for metadata validation, not as scientific run evidence.

Additionally, using a real locally built C++ plan and verify-plan with a synthetic 480 GiB node resource snapshot, four plans were validated: old circuit, 3x4 torus, odd 3x3 and 7x8/chi64/20 steps (4/4). This test validates the interface and resource/path binding and does not include site discovery, scheduler submission, qualification execution or scientific evolution. The existing torus scientific backend was independently accepted in the previous stage, and this round does not claim to revalidate it; a full qualified torus-run on BiSheng/KML, cluster performance and node cgroup memory safety are still NOT_VERIFIED. The freeze manifest is updated independently at final close-out.

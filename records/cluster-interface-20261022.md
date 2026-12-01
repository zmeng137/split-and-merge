# Unified Cluster Entry Point and x86 Torus Local Validation

Date: 2026-10-22. This round is an uncommitted working-tree modification based on `f0a032014d033083667b5d91a2064d57e7e6791a`; Gitea, remote installs and production jobs were not updated. Another task's QR/memory-related changes were kept as-is; the actual build snapshot contains their version at the time. This record does not mean those parallel changes have completed acceptance.

## Scope of changes

- Users use the same `sam-submit --cluster NAME` entry point for preparation, submission and status queries. The scientific JSON for Sycamore and Torus does not change with the platform; backend configuration selects install, queue and resources. Specific commands and the administrator registry are in [Unified cluster entry point](../docs/CLUSTERS.md).
- Both kinds of computation on both platforms use `science-plan → plan → run`, keeping the old Torus aliases and x86 `run --job` compatibility. Cluster binding, frozen inputs and launcher identity are re-checked before submission.
- The actual x86 build wires in the existing Torus swap/direct measurement implementation, fixed at 1 node, 8 MPI processes, 1 numerical thread per process. Resource policy and checks are encapsulated in the backend adapter; logical tensors share the MPI process group, and each one's memory lease is still counted in admission. The Lingsheng default resource planning does not enable this fixed mode.

## Actual validation

- Local WSL Ubuntu: strict GCC compile and link passed, including the computation, standalone measurement and install qualification programs. The generic Lingsheng entry point was actually compiled with local Open MPI/OpenBLAS/ScaLAPACK and ran Torus; it additionally passed Clang strict syntax checks.
- After passing real install qualification, the installed unified entry point completed `prepare → run → status`. Both tasks ended with status `COMPLETE`, run resources were both 1N/8R/1T, and the original JSON saved at preparation is byte-identical to the input.
- Sycamore: 9 sites, 5 cycles, `chi=4`; a small standalone measurement case on the saved MPS was also completed.
- Torus: periodic 3×3, `J=-1`, `h=-2`, `dt=0.05`, 2 steps, initial state `uniform_ry(theta=0.25)`, `chi_max=16`, `trunc_tol=0`, two P/Q column partitions. An independent NumPy full-state reference constructs the periodic graph and Strang evolution itself and reconstructs the final state from all native shards. Max absolute errors of the norm and first/second magnetization moments are within `1.34e-15`, max absolute error of the final state within `4.01e-16`, fidelity `0.9999999999999996`; the absolute tolerance used was `2e-11`.
- Local native, old entry point and measurement regressions cover thread argument compatibility, relative profile paths, consistent scientific plans across the two platforms, old frozen commands, wrong process counts, insufficient memory, unconfirmed deployments and file tamper rejection. Frontend protocol tests cover routing to both backends, cluster binding and old-install compatibility; the Donau backend uses an explicit protocol stand-in in this set of frontend tests.
- For the same Torus scientific input, generic default planning gives 3N/24R/1T while the x86 backend gives 1N/8R/1T; the scientific partitions are the same. This is planning validation; the 3-node case was not executed.

Last round's actual task identifiers:

| Task | Local attempt |
|---|---|
| Sycamore | `20261022T030836Z-f6ac5b3386e7` |
| Torus | `20261022T030839Z-afe85bdec6ff` |

Development tests, per-file source hashes, build receipts, commands and logs are saved outside the publication repository in `reports/sam-x86-torus-20261022/`; test programs are saved in `tools/sam_x86_torus/`. Temporary compile and run products were cleaned up after keeping JSON/log evidence, and are not added to the SAM source.

## Validation boundaries

This round did not recompile BiSheng/HMPI/KML on the Lingsheng target hardware, nor submit actual jobs to Donau; local generic entry point validation cannot replace acceptance in that environment. No production-scale peak memory or performance conclusions were obtained. The backend memory budget for small cases was limited to 4 GiB, still going through the original host/cgroup available capacity admission.

At this stage it was not committed, at the user's request. Later, under new authorization, the parallel QR changes were checked and `CURRENT.json` and `SOURCE-MANIFEST.json` were updated together; see the [integration validation record](cluster-qr-integration-20261022.md). Target-environment acceptance boundaries still apply.

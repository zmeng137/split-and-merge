# Current Source Freeze

2026-10-22: based on main `f0a032014d033083667b5d91a2064d57e7e6791a`, consolidates the unified cluster entry point, x86 Torus, QR mirrored process grid and bounded transpose crash protection. On the user side only the cluster is chosen, and the backend uniformly performs `science-plan → plan → run`; x86 is fixed at 1N/8R/1T. The current integration scope, provenance of the Lingsheng fix and validation boundaries are in the [integration validation record](../records/cluster-qr-integration-20261022.md); usage is in [Unified cluster entry point](CLUSTERS.md). The full new tree has not been deployed to Lingsheng; committing source cannot replace target-environment acceptance.

## Earlier baseline

2026-10-19: under user authorization, consolidated the current swap/Torus, Sycamore resource planning and row/column blocking updates, integrated on main `79d96267eba9ba82829575890e48decafdef2edc`.

Torus keeps only swap evolution and direct measurement; the old ring-parallel, MC and wavefunction-contraction measurement and their dedicated entry points/build dependencies were deleted. Conjugate-transpose QR for wide matrices, separation of compute and storage layouts, batched movement and necessary failure coordination are kept. Sycamore includes plan reuse, direct output of the NEXT layout and row/column blocking. The original circuit and standalone saved-MPS measurement interfaces are kept.

Development numerical self-tests, fault injection, test programs, raw logs and tensor results do not go into commits; only source, runtime dependencies and brief validation records are kept. Production keeps the necessary failure detection for input, identity, ownership, dimensions, MPI, memory allocation, solvers, non-finite values and I/O.

Validation methodology and known boundaries are in [this round's record](../records/swap-sycamore-freeze-20261019.md). The first four steps of 25 sites with the same configuration have returned to around historical v14; earlier the full 20 steps were still about 18% slower than historical v14, and the prefix cannot substitute for the full long-run conclusion. 56-site and target-scale Sycamore performance are unverified.

`SOURCE-MANIFEST.json` covers the final controlled files; `CURRENT.json` indicates the currently selected implementation. Build, install and cluster run are different stages, and merging source does not update a running old install. The merge gate is full Gitea CI success on the current PR commit.

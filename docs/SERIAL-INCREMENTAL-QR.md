# Serial Incremental QR and Layout Optimization

This branch is based on main `1a60f06a62f1666e16ba098a2667ba34d939e8ab` and keeps PR #14's removal of the matrix aspect-ratio admission limit. It adds native distributed serial center moves and wires in the existing SVD transposed QR, center LQ transposed QR, adjacent-block panel contraction and budget-constrained batched layout routing. The default execution mode and default routing are unchanged.

## How to enable

The scientific job specifies `execution.regroup_mode="serial_incremental_qr"` and sets `execution.retention={"kind":"bond-dimension","maximum_bond_dimension":256}`. `min(chi, full_rank)` is kept strictly, including zero-singular-value directions; each subsequent truncation uses the environment updated by the previous truncation. Serial mode currently requires a product initial state and does not accept general checkpoint resume.

The deployment backend can explicitly enable the options below; these are backend resource/algorithm choices and should not be extra required fields of ordinary scientific input:

| Deployment option | Optimized value | Default |
|---|---|---|
| `svd_factor_policy` | `rectangular-area-v1` | `legacy-v1` |
| `svd_wide_route` | `adjoint-qr-v1` | `native-lq-v1` |
| `center_lq_route` | `adjoint-qr-v1` | `native-lq-v1` |
| `center_contract_route` | `right-bond-panels-v1` | `natural-v1` |
| `resident_tensor_route` | `admitted-batch-v1` | `legacy-frame-v1` |

The native v2 resident memory plan is the admission basis for these optimizations; configurations not meeting compatibility conditions are rejected. The transposed grid/local conjugate-transpose kernel for wide-matrix SVD already exists in main; this branch makes the new serial flow reuse it and does not claim to have implemented a new decomposition algorithm.

On applicable wide matrices, center LQ computes `A^H=Qr R` and returns `L=R^H, Q=Qr^H`, still explicitly generating the needed orthogonal factor. Adjacent-block panel contraction is used only on the last leftward move when the layout meets the conditions, keeping the matrix layout for the next SVD, without changing the order of gates, center moves or truncation. Batched routing reuses the existing reorder implementation, passing the planned workspace into the serial runtime, and together with incremental coordinate mapping reduces framing and repeated decoding.

## Memory and compatibility

The center-move memory envelope covers the coexistence of the source state, refinement, QR/Q, connection matrices and contraction output. Bounded GEMM limits PBLAS panel size; at runtime it outputs the node budget, reserve, rank count and rejection reasons. The batched routing budget is `frame*(56+24*world)+28*world` bytes, from the existing v2 lifecycle budget, and does not raise this round's resource plan cap. Default/invalid options, insufficient budget and cross-rank parameter mismatches all have existing regression evidence.

The experimental launcher also checks actual MemAvailable, scheduler allowance, readable cgroup, CPU/NUMA and MPI binding after allocation, after binding/communication, and before solving. That external launcher is not part of this repository's deployment package; unreadable cgroup fields are still marked unknown, and planning values or the program ledger cannot be called measured RSS.

This branch does not include `fused-adjoint-qr-v1` input fusion, does not force standard QR, does not disable KML numerical protections, and does not implement P→Q→P deferred materialization or selective SVD.

## Completed target validation

53 effective qubits, χ=256, 525/4224 partitions, physical layer 5 with real truncation; each round used the same binary, 5 exclusive nodes, 40 MPI × 16 math threads, one run per configuration. Each round's comparison is independent and the percentages cannot be added; the 6th internal record is the prefix-output closing layer.

| Direction | Layer 5 before / s | After / s | Time reduction |
|---|---:|---:|---:|
| SVD wide-matrix transposed QR wired into the serial flow | 728.748 | 544.580 | 25.27% |
| Center LQ transposed QR | 547.983 | 471.699 | 13.92% |
| Adjacent-block panel contraction | 474.076 | 375.923 | 20.70% |
| Batched routing and incremental coordinate mapping | 375.713 | 358.410 | 4.61% |

Each round passed small-matrix/layout correctness, memory rejection and release, an independent 14-qubit exact state, target-layer truncation/norm and checkpoint read-back checks. In the latest round the fidelity of both 14-qubit exact states is `0.9999999999999999`; for 53 qubits, the relative L2 difference over 50 sampled amplitudes is `9.45e-13`, and the max truncation weight difference is `2.39e-15`. This is not full 53-qubit state fidelity.

The aggregated record is [acceptance.json](../records/serial-optimization-20261023/acceptance.json). The scientific kernels match the frozen source of job 1947908 file by file; relative to that tested tree, only the resource planning `.cc/.h` keep the latest main's aspect-ratio admission fix. Historical experiments cannot replace the current PR's CI: the existing workflow handles GCC/Clang, computation, standalone measurement and x86 builds, and the current commit's results must be checked before merging. The cumulative gain of χ=2048 over the full 20 layers, and numerical behavior on all backends, are unverified.

Per the repository freeze convention, development tests, raw logs, matrices, checkpoints and binaries do not go into production commits; external evidence is kept locally in `hpc/sam-{main-lq,center-lq,center-panels,route-batch}-20261022` and in the Lingsheng directories of the same name. The validation boundaries of other backends and resource policies in the existing CURRENT continue to apply.

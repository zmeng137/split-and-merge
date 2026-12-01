# Center neighbor panel regression

The optional deployment field center_contract_route=right-bond-panels-v1
targets the final leftward center move into a block about to be split.
The default natural-v1 retains the existing execution.

The optimized path applies only if the existing matrix axes already match the
next split and the right bond is the innermost column axis. It multiplies each
spectator column slab by the connector, writing directly into the split layout.
Each PBLAS operand remains bounded to 256 MiB. Inputs remain read-only and the
output is a separate, ledger-charged allocation. Unsupported geometry uses the
original center contraction. QR, LQ, SVD, retained rank, truncation order, and
center movement order are unchanged.

This branch excludes the separate fused-adjoint-qr-v1 input preparation
experiment. Its preserved source and results remain in the local
hpc/sam-center-input-fused-20261022 experiment directory.

Following docs/FREEZE.md, development tests and raw logs remain outside the PR.
The exact target-platform kernel test and regression.mk are retained in the
local hpc/sam-center-panels-20261022/scripts directory.
Run before and after once each, with 16 MPI ranks, a 2x8 process grid, and
16 KML/OpenMP threads per rank. Use independently qualified whole-node exclusive
allocations and the existing memory/binding admission checks. Do not execute
science or architecture-specific builds on the login node.

The independent oracle covers complex dense and sparse connectors, rectangular
bonds, zero and rank-deficient inputs, extreme finite scales, reversed rank
maps, permuted row axes, nonaligned tiles, empty rank shards, and a partial
bounded row panel. Inputs are checked unchanged and all leases must release.
Negative tests cover one-rank workspace exhaustion, metadata disagreement,
output aliasing, nonfinite values, and unsupported-layout fallback.

Representative performance inputs are [4096,32,256] and [65537,3,256],
with tile 64. Timing includes output allocation and both baseline tensor
redistributions, excluding input initialization and oracle evaluation.
Only after correctness, memory, and performance acceptance may the paired
14-qubit exact regression run. Only after that gate passes may the original
53-qubit chi=256, 525/4224 prefix run through physical layer 5.

The local campaign and full evidence are retained under
hpc/sam-center-panels-20261022. Acceptance is recorded in acceptance.json and source-bindings.json. Physical
layer 5: 474.076368 -> 375.923179 seconds,
1.261x in this one-shot comparison. The full 53-qubit state fidelity
was not measured; checkpoint readback and fixed amplitude regression passed.

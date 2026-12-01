# Z7 kernel optimizations, 2026-11-09

This change is stacked on sector-parallel PR #29, commit `6a4717a53769ca77498fdde8ed55bcfabfa3bf7f`.
It preserves the previous PRs, global chi definition, Householder QR, residual/spectrum-coverage checks,
cutoff-band tolerance and complete-SVD fallback. No quantum-advantage or high-chi convergence claim is made.

## Implementation

1. Large tensor merge routes the left/right charge-fusion panels once to the relevant process-row/column roots,
   broadcasts only the required local panels, and computes each output shard with bounded ordinary BLAS.
   The output matrix stays distributed. The legacy LP64-safe PBLAS implementation remains the fallback.
   Default `SAM_ZN_MERGE_PANELS=1`; set 0 for the old path. `SAM_ZN_MERGE_PANEL_BYTES` bounds per-rank
   packed payload/workspace (default 512 MiB, maximum 1 GiB). Empty charges and reordered rank maps are tested.
   Seven recorded local-GEMM stages each contain bounded BLAS panels; these counters do not mean seven BLAS calls.
2. Adaptive SVD retains the distributed Q range only within one immutable split and continues 8-to-12 power
   iterations with four extra steps. Matrix identity, width, grid and shape changes invalidate reuse; complete
   fallback and return release the cache. Independent posterior probes and all acceptance criteria remain.
   The retry uses the original range instead of restarting with another random seed; finite-chi trajectories
   therefore need numerical comparison, not a bitwise-identity claim. Default `SAM_ZN_SVD_REUSE=1`; 0 restores retries.
3. Distributed moment advancement computes each A^H E A once and adds its weighted contributions to all required
   output moments. It keeps an extra distributed dR-by-dR temporary and collectively falls back when it cannot
   fit. Default `SAM_ZN_MOMENT_REUSE=1`; 0 restores the old contraction. The compact path already reused this work.

The switches must agree across MPI ranks. To restore the old numerical paths, export all three switches as 0.
Resource configuration remains separate from these mathematical changes.

## Measured validation

All cases have one timing sample per configuration, no extra warmup, verified actual allocation/NUMA binding,
transport, dynamic libraries, source and executable hashes. Builds ran on compute nodes. Kernel comparisons
use the same input, binary and allocation; trajectory timing uses separate exclusive 7-node allocations.

| Case | Baseline | Optimized | Ratio |
|---|---:|---:|---:|
| Seven-sector chi4096-size merge, 28 nodes | 220.258 s | 3.784 s | 58.21x |
| Real chi1024 q0, retry to 12 powers, 16 nodes | 7.151 s | 2.698 s | 2.65x |
| chi1024 moment transfer, 16 nodes | 11.373 s | 6.250 s | 1.82x |
| Complete 7x4 chi256, 20 steps, 7 nodes | 281.134 s | 216.792 s | 1.30x |

Large merge full-output relative Frobenius difference is 4.95e-16; the edge case is 1.36e-16 and forced
workspace fallback matches exactly. Moment full-output difference is 4.46e-16. Retry continuation matches
same-seed fresh12 singular values exactly in this real fixture; the old new-seed comparison differs by at most
4.29e-15 in retained singular values. Factored distance checks have cancellation resolution around 1e-8.

The complete regression checks 660 operations, 160 globally capped splits, 21 moments including step zero,
normalization, final-state export and source/input/binary identities. Across all steps, the largest new/old
m_z^2 difference divided by the exact ED value is 0.00029535 (0.029535%), below the 0.5% added-error regression
limit. This is added algorithmic error at finite chi, not total physical error. The candidate exercised 157
panel merges and 17 continued retries, saving 136 previously repeated power steps. Both trajectories had one
complete-SVD fallback. Its split stage itself was 114.59 s versus 110.47 s; do not attribute the full-circuit
speedup to measured aggregate split acceleration.

## Scope and evidence

Synthetic large matrices test arithmetic and resource behavior, not late-time physical spectra. A new full
7x8 chi4096 trajectory has not been run. The 58x merge result is not a whole-circuit speedup. Matrix-free
operator reformulation is a separate research direction and is not implemented here; stable Householder QR
is retained. The same28-node/input/binary threading test measured89.310 s with8 threads and90.761 s with16 threads.
The1.6% difference from one sample is insufficient evidence to replace the validated16-thread layout; QR
and the core SVD were slightly slower with8 threads. All12 test jobs are terminal (9 succeeded;3 failed
driver attempts preserved), totaling17.7 reserved node-hours including builds and failed attempts.

Compact raw results, source manifests and the integrated compile/link receipt are included here; runnable
MPI drivers are under `circuit/tools/sam_z7_kernel_bench`. Full experiment evidence (including allocation,
binding, stderr, failed drivers and actual outputs) is retained at
`E:/鐏垫櫉/experiments/sam-z7-tfim-20261104/kernel-optimization-20261109` and the matching cluster directory.
`analyze-experiment.py` is the archived analysis script and expects that original experiment layout.

Two first-attempt retry drivers stopped because a progress-file writer refused overwrite; the moment driver
first failed compilation because it used an incorrect basis accessor. All were repaired in new directories;
these failures are not counted as successful numerical validation. Failed allocation time is included in cost.

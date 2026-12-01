# Z7 layout optimization, 2026-11-09

Based on PR #31 commit `3b447677cebc75a13af2e2b2db4ef43c5e298844`.
This version targets `main` and preserves earlier PR versions.

## Accepted layout changes

One bounded route maps retained U/Vh values to final MPS blocks and absorbs lambda,
replacing individual block copies and right-factor reshape temporaries.
It defaults on only when actual total retained rank is at most256, matching the
improved complete trajectory. Larger factors require `SAM_ZN_SPLIT_DIRECT=1`
because large-factor timings were mixed. Setting0 restores the legacy output route.
The subgroup-to-world factor transfer still exists; this does not remove every intermediate.

An eligible two-column swap immediately followed by a split can map the physical
indices during the world-to-sector-group transfer. It avoids the intermediate
world-sized swapped matrix. `SAM_ZN_FUSE_SWAP_SVD=0` restores explicit swapping.
The path requires equal physical spaces, fixed global chi, no reflection pairing,
and the already-eligible seven-sector adaptive backend with 3 or 7 groups.
Other routes retain their original behavior.

The panel merge now halves the contracted-dimension slab when the full panel cannot
meet the existing collective scratch budget. Full panels remain preferred;
`SAM_ZN_MERGE_STREAMING=0` restores immediate PBLAS fallback and
`SAM_ZN_MERGE_PANEL_K` can constrain the slab width for diagnostics.
At a one-element slab, failure still falls back to the original full PBLAS computation.

## Measured one-shot comparisons

| Operation | Previous seconds | Candidate seconds | Ratio |
|---|---:|---:|---:|
| Swap plus group input transfer, chi1024 shapes, 7 nodes | 22.182 | 10.942 | 2.027x |
| Split frame4096, lambda left | 114.952 | 8.940 | 12.858x |
| Split frame4096, lambda right | 7.001 | 8.814 | 0.794x |
| Complete 7x4 chi256, 20 steps, 7 nodes | 226.927 | 189.797 | 1.196x |

The large split cases use global chi8192 factors on 28 exclusive nodes, grid16x28,
16 MPI ranks/node and 16 threads/rank. They measure factor redistribution and lambda
absorption, not SVD or a complete chi8192 circuit. Inputs are deterministic synthetic
factors; both absorption sides are checked. All old/new pairs share one allocation,
binary and input; comparison, input generation and startup are excluded from kernel timing.
No extra warmup or repetitions were used. Explicit swap plus transfer and both split
implementations agree elementwise exactly and preserve the input.

The first frame4096 legacy sample took114.95s, while its later right-absorption
sample took7.00s; the direct samples took8.94s and8.81s. Fixed test order and
first-use communication effects prevent interpreting the first12.9x ratio as
a steady-state gain. The later direct sample was26% slower. A frame16384 probe
matching the production trajectory configuration was submitted as2075803, but
neither queue had an idle admitted node and it never started. It was cancelled
before execution, with zero allocation cost. The input and driver remain available
for later validation. No frame16384 large-factor speedup is claimed, and the
large-factor direct route is not enabled by default.

Edge tests cover empty charges, uneven dimensions, reversed rank order and differing
source/target tiles. Streamed merge differs from PBLAS by about1.73e-16 in relative
Frobenius norm. Forced K=8 streaming is slower than whole panels, so it is not the
normal path. The balanced chi8192/192-node model predicts about263 MiB peak panel
scratch/process below the existing512 MiB limit. This is a shape model, not a peak-RSS
measurement or proof of speedup on every large layout.

The complete trajectory checks660 operations,160 splits,21 moments,112 rank receipts,
normalization, global chi, source/config/binary identities and final manifest.
It exercised 40 fused permutations.
Maximum additional m_z^2 difference divided by the exact ED observable is
0.031676778% (acceptance limit0.5% added error).
That is algorithmic regression error, not the total finite-chi physical error.
No complete7x8 chi4096/8192 trajectory was run for this version.

## Boundary refinement remains experimental and disabled

`SAM_ZN_SVD_BOUNDARY_REFINE=1` adds at most two cutoff-resolution rounds to relevant
incomplete sectors: first12 power iterations with range reuse, then bounded width
expansion when permitted. Residual checks, omitted-spectrum coverage, the1e-5 cutoff
band limit and complete-SVD fallback are unchanged. The default remains0.

The independent7x4 test triggered 14 sector refinement events,
and still had 1 fallback split(s).
Its maximum additional observable difference was 0.0314074302%
and numerical status was PASS. Its 182.868s trajectory used a
different allocation, so its ratio against the baseline is not a controlled timing result.
This candidate has not established a fallback-performance benefit and is not enabled
for production. All reported checks are local numerical diagnostics, not a true-state
fidelity guarantee or evidence that a quantum-advantage claim has been disproved.

## Evidence and cost

All campaign jobs, including build/package harness failures, are retained in
`campaign-cost.json`. Total allocation cost is 7.986 node-hours;
configured active cores and reserved cores are reported separately. Cost includes
compilation, startup, checks and comparison, not only kernel timings.
Raw evidence is retained under `E:/灵晟/experiments/sam-z7-tfim-20261104/layout-opt-20261109`
and the matching cluster directory. Scripts archived here expect that experiment layout.
Source hashes and any default-only changes after testing are in `tested-source-note.json`.
Build CI must pass on the exact published PR head; it is separate from HPC numerical acceptance.

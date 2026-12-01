# ZN SVD, Center Moves and Communication Optimization

This branch integrates the validated general ZN optimizations into the PR #35 mainline; the 693 archive members are byte-identical to the source archive of jobs 2106603/2107177. The actual build additionally used a verified site profile override, see below; the archived profile must not be treated as the complete as-compiled input. No Z₂ branch or two-branch independent truncation experiment was introduced. The source still consists only of the current implementations under `common/`, `circuit/` and `measurement/`, assembled with the original `source_tree.py` entry point.

## Behavior and switches

| Feature | Behavior and boundaries |
|---|---|
| Boundary error certification | After the original truncation boundary protection rejects, candidates are certified using two-sided residuals, weighted Gram error and an independent omitted-spectrum check. If not passed, it still falls back to full; this is not a strict interval-arithmetic proof. |
| Two-level bounded retry | The first retry continues power iteration in the same-width subspace, with the count increased by 50% rounded up; the second recomputes once with the candidate width increased by 20% rounded up, within the original memory admission; if it fails again, full fallback. Each cut is reset independently. |
| General ZN grouping and grids | Subgroups are planned from actual sector shapes, rank counts and budget, keeping non-divisible, empty-sector and insufficient-resource checks. The full-SVD core grid defaults to `inherit`; `near-square` is not yet a measured optimization conclusion of this round. |
| SVD communication | Reuses forward/adjoint row caches, subgroup communicators and BLACS sessions; subgroups write directly to the final owning layout, reducing intermediate movement. |
| Center QR/LQ | Reuses general sector planning, performs distributed QR/LQ in subgroups and absorbs the triangular factor. Input goes directly to subgroups and output directly back to MPS blocks, using a separate session cache. This operation does not truncate or normalize. |
| Measurement | Processes three-channel environments in budgeted batches, reuses tensor panels, Gram and GEMM results, and merges valid reductions. Cross-column correlation terms and the original measurement load are kept. |
| Timing | Records actual preparation, routing, solve, return and cache information. Nested stages cannot be added (double counting); KML-internal communication is not directly observed. |

These optimizations keep runtime switches and do not change the global default precision policy. The key environment for this round's 56-site experiment was:

```sh
export SAM_ZN_PARTIAL_SVD=1
export SAM_ZN_SECTOR_GROUPS=7
export SAM_ZN_SECTOR_GRID=auto
export SAM_ZN_BOUNDARY_CERT=1
export SAM_ZN_SVD_BOUNDED_RETRY=1
export SAM_ZN_SVD_BOUNDARY_REFINE=0
export SAM_ZN_SVD_CUTOFF_MILLI=1
export SAM_ZN_SVD_CHECKED_NO_FALLBACK=0
export SAM_ZN_CENTER_PARALLEL=1
```

The full environment and input identity are in `records/zn-svd-communication/parameters.json`. The `1e-3` above is the optional truncation-boundary guard band distance budget, distinct from the physical truncation `tol=1e-10` in the input. The strict boundary certificate itself still uses the original 1e-5 gate; enabling the 1e-3 guard band must not be interpreted as a 1e-5 full-state guarantee for arbitrary input.

A positive tolerance selects the number of states within the global χ hard cap. If the target still cannot be met at the χ cap, `tolerance_satisfied=false` and the actual discarded weight are recorded and computation continues; the input tol is not proof that every cut met the target. Discarded weight and approximate-spectrum uncertainty must be checked together.

## Build and development checks

The production build keeps the original toolchain and strict floating-point options; tests are not built by default. The site configuration actually used by the original job is saved in `records/zn-svd-communication/build-profile.mk`, with SHA `ccaa3918f2cc5c8c93be57680092b4b67c86e38aa765cfbda7e9bf36dcc559fe`; the archived profile is `8c692e535eaaa12f4da457893a945313d54883b78734d6171412fbcc6b1cce95`. Differences include KService changing from sve512 to the neon path actually used by the original baseline, with the corresponding rpath/library identities; when reproducing, explicitly select the recorded profile and check all toolchain/library hashes rather than applying the archived default directly. Assembly:

```sh
python3 source_tree.py circuit
python3 source_tree.py measurement
python3 circuit/tools/sam_zn_validation/portable.py --jobs 4
```

The eight portable controls cover retry counts/overflow/probability budget, cache coordinates, grid and session planning, positive-tolerance semantics, analytic boundary certification and an independent center oracle. `sam_zn_center_bench/` keeps the native MPI correctness and performance test sources; these tests stay in the development environment and are not embedded in the production numerical flow. The full target MPI/HMPI/KML build and run evidence are in the [handoff](../HANDOFF.md); portable checks cannot replace target distributed numerical acceptance.

Parallel compilation needs actual multi-core affinity. Lingsheng reuses the existing build method with separate drun workers, make -j8 distributing the frozen recipe; merely setting -jN while inheriting a single-core binding does not count as parallel. Build products can only be reused when source, dependencies, recipe and object identity match.

## Result boundaries

- Center independent validation 2103787: Z3/Z4/Z7, left/right/round-trip, non-uniform and empty sectors, non-WORLD, rank reordering, cache hit/invalidation and collective rejection all passed. Four synthetic center cases were about 4.02–7.08× in a warm session, which cannot be taken as full routing gains.
- 2105349 with the saved operation60 input: under the original strict policy all seven sectors fell back; with the 1e-3 guard band all were randomized accepted, normalized reconstruction distance 3.1769e-14, discarded weight difference 5.4778e-15. Three-node sequential replay 1868.53→96.66 seconds, which is not a 16-node whole-trajectory speedup.
- 2106603: tol0, full three steps 936.50 seconds; three small cuts fell back to full after randomized, 23 large cuts had no full fallback, and the operation60 two-level retry succeeded. Only 2.83% faster than the recent 2098507, but tol differs, so it cannot all be attributed to the optimization.
- 2107177: tol1e-10, three steps of 240 operations completed, 808.818 seconds vs. 963.816 seconds, 16.08% shorter; native 759.043 seconds vs. 933.545 seconds, 18.69% shorter. 34 randomized accepted, 26 direct full, 0 fallback after randomized; OP60 accepted on first try, 259.100→23.041 seconds; two-level retry enabled but not triggered. Center operations 37.042→26.718 seconds, a 27.87% reduction in a historical comparison, with no single-factor communication ablation. Final-step mz/mz2 differences 5.2873e-8/4.1319e-8, passing the original regression gate; 40/60 cuts did not reach tol because of the χ hard cap, consistent with the reference, so 1e-10 precision cannot be claimed for all cuts.

All performance figures are for the limited cases described, each case once; there is no same-input single-factor communication ablation, nor conclusions on global R/T and grid optimality. Node peak memory is still `NOT_VERIFIED`. Raw matrices, MPS, logs, binaries and caches do not go into Git.

# Current mainline: adaptive SVD and direct measurement

This round syncs the user-selected `sam-v26-combined-20261115` into the stable `common/`, `circuit/` layout. On long, thin cuts the solver can now choose full SVD directly, avoiding two rounds of futile randomized attempts first; near-degenerate weak spectral clusters use distance certification with evidence from residuals, orthogonality and the uncomputed spectral tail; direct measurement allocates worker processes and reuses environments according to the actual workspace budget and the size of the physical terms.

This branch includes PR #38's threading, sector balancing, layout hand-off and wide-matrix optimizations, and can serve as its complete follow-up review version. The Gitea main baseline is `b355ec2744de77826344cffdcf6daf200c681c89`. This round did not modify the existing independent upstream QR experiments, nor introduce TSQR/MGS, implicit transpose or the Z₂ branch.

## Numerical and runtime policy

- The physical `trunc_tol` and the state distance allowed by the certificate are independent parameters. The selected run configuration uses `trunc_tol=1e-10`, `SAM_ZN_SVD_STATE_DISTANCE_TOL=0.005`, `SAM_ZN_SVD_CLUSTER_GAP_MULTIPLIER=2`; these are explicit run configuration and do not mean the defaults of all entry points were changed to the same values.
- On reaching the input `chi_max`, it still continues per the established policy, outputting the actual discarded weight, unmet tol and spectral-cluster boundary conflicts; passing the certificate must not be interpreted as physical truncation reaching `1e-10`.
- Bounded retry first increases the power iteration count by 100%, then the next time increases the subspace width by 20%; full SVD is kept when necessary. Automatic transposition uses strict `n > 1.5*m`, with integer comparison to avoid overflow and floating-point boundary misjudgment.
- The long-thin full path is chosen from the matrix shape, the available rank per charge and the budget; it does not fix the node count, bond dimension or any particular saved state.
- Measurement keeps the NORM, mz, mz² load, memory admission, MPI error coordination and the existing stage profiler; the workspace ledger is not the same as the actual node memory peak.

## Provenance and validation boundaries

The 710 production source files match the selected manifest of `4861e8bb294a3856bcddf18252d726ccc6a94e9c` on GitHub `feature/sam-measurement-adaptive` item by item. Per-file repository paths and SHA256 are in [source-binding.json](../records/mainline-adaptive-svd/source-binding.json). Of these, 709 implementation files match the historically tested install, and `config/lingsheng.mk` is a source template; the toolchain identity of the target install is pinned separately. The historical product SHA256 is `c68966ddde9f79e0cf0819a427f20fe9654ced4d7e3d4f8c870bafa52478e07b`.

Historical acceptance 2131400 (strict compilation and native controls), 2131369 (cross-node) and 2131421 (χ1024 ten steps) all recorded success. Independent analytic/small-state controls pass at `1e-10`; the 56-site full trajectory has no exact-state reference. The χ1024 measured configuration N16/R512/T8, parent grid 256×2, subgrid cols2, tile32: total time 2596.143→2484.533 seconds, 4.30% less; measurement 3.232→3.581 seconds, no speedup in this case. 145 cuts did not meet the physical tol because of the χ cap, with max discarded about 4.915%. These are historical cases on different nodes and partly different per-charge ranks, and cannot be taken as same-matrix ABBA performance proof.

This sync does not rerun HPC scientific tasks. Full Linux/MPI build CI of the current PR must pass separately; the large-χ full-evolution gains and actual cgroup peak memory of the current merged product are still `NOT_VERIFIED`. The running 2130898 still uses the earlier product, and this PR will not switch it.

## Local regression entry points

```sh
python3 -B circuit/tools/sam_zn_validation/portable.py --jobs 4
python3 source_tree.py circuit
python3 source_tree.py measurement
python3 -B build/circuit-source/tools/sam_zn_validation/portable.py --jobs 4
```

Portable controls cover exact weak double degeneracy, analytic perturbation, cross-charge aggregation, hidden spectral-tail rejection, scaling, physical tol, χ cap, retry overflow, the strict 1.5 boundary, the long-thin path and empty charge budgets; numerical compilation keeps strict warnings, `-Werror`, forbids fast-math and disables FMA contraction. Development controls are separate from the production build.

The existing native optimization compatibility tests additionally wire in the published cluster/gap controls and sync the 100% retry expectation; their entry point is still `native-optimization-compatibility.mk`. This round's local Windows regression does not replace that native MPI test.

# Unified Cluster Entry Point and QR Fix Integration Validation

2026-10-22, based on `f0a032014d033083667b5d91a2064d57e7e6791a`; at the user's request, the unified cluster entry point, x86 Torus integration, the QR process grid fix and the Lingsheng transpose crash protection were packaged together as one PR. Committing the source does not mean the whole new version has been merged or deployed.

## QR changes integrated

- When a wide matrix goes through conjugate-transpose QR, the process grid and `rank_order` are mirrored together, preserving the process ownership of each element. The current hotspot layout correspondingly changes from `1×128` to `128×1`, and the next step's descriptor is constructed directly by local block transpose, without extra whole-matrix cross-node movement.
- The core SVD keeps separate resources and parent communicator mapping; even if grid/tile are the same but rank_order differs, the layout is not wrongly reused. Returned factors restore the original grid.
- Same-grid transpose keeps bounded `PZTRANU` blocking, tile alignment and LP64 integer/byte count protection, avoiding the count overflow of the earlier whole-block transpose path. Wide-matrix QR now uses mirrored local transpose and no longer goes through the whole-block library call that previously crashed.
- Memory planning now also counts the padding, TAU, separate core, output restoration and session metadata of mirrored ranks. Necessary MPI failure coordination and memory admission are kept.

The call chain was checked to be `SwapExecutionBindings::Options → native MPS split → FactorizeScalapackNativeBalancedSvdConsuming`; builds on both platforms include this implementation. No configuration forcing KML TSQR off or changing its numerical fallback policy was added.

## Evidence and review

The current three key source files are byte-identical to the earlier Lingsheng build/test receipts:

| Source file | SHA256 |
|---|---|
| `common/sam/platform/scalapack_native_factorization.cc` | `8c48a3ba3b3035288ba4b21e2860af63a6760bf4785ddc596f2b0a3d0dfc9978` |
| `common/sam/platform/bounded_transpose.h` | `3d48152747f1781434a8989fda63db06d273932901e8b9f884b6a779b523488c` |
| `common/sam_lingsheng/native_resident_memory.h` | `4dc16f8456b6f0c2118d7bb21c6d151f37153681f0c192bd412302ed7a91df74` |

Existing Lingsheng evidence: development job `1939590`'s 20 independent LAPACK numerical/memory cases passed, covering non-default rank order, explicit/default core mapping, empty shards, truncation, rank deficiency and output in the original layout; the old-grid negative control `1939541` failed as expected; the bounded transpose coverage check and the old whole-block overflow negative control passed. The receipt is saved outside the repository in `experiments/torus56-factor-grid-20261022/collect_final-result.json`. This is a saved result; remote jobs were not re-queried this round.

This round reran GCC and Clang strict compilation of the current production headers, boundary/coverage checks and the old overflow negative control, all as expected; a read-only focused review found no blocking issues. All current compile inputs also match the full x86 build snapshot of the [unified entry point small-case validation](cluster-interface-20261022.md), so the existing Sycamore and Torus actual runs and independent numerical comparisons include these QR changes.

This round's review is recorded outside the repository in `reports/sam-cluster-qr-pr-20261022/`; development tests, logs and test binaries do not go into SAM. Temporary check binaries have been cleaned up.

## Boundaries

This round did not rerun the BiSheng/HMPI/KML build of the full new source or the whole Donau submission flow. The startup record of the earlier production 56-site job cannot prove completion of all 20 rounds, and there is no formal large-matrix speedup or cgroup peak acceptance for that job. Rank-deficient input may still trigger KML's safe QR fallback, and this fix does not claim to eliminate all numerical fallbacks.

`CURRENT.json` and `SOURCE-MANIFEST.json` have been synced to this integration scope; merging still requires the current PR's Gitea CI to succeed.

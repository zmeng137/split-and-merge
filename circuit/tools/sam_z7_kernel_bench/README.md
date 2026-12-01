# Z7 kernel validation drivers

These MPI drivers were run on LingSheng with the existing KML/ScaLAPACK build.
They use `common/sam` headers and `common` for `sam_lingsheng/thread_policy.h`.
Link each driver in place of the production `zn_main` object; include the updated tensor,
partial-factorization and moments objects. Do not mix old and new inline partial-SVD headers.
The exact compute-node compile/link commands and source hashes are retained in
`records/z7-kernel-optimization-20261109` and the experiment evidence directory.

- `merge_bench`: `edge output.json 4 4` on 16 ranks, or `large output.json 16 28` on 448 ranks.
  One legacy and one packed-panel sample; edge also forces budget fallback.
- `retry_bench`: `capture-dir output.json threads` on 256 ranks with a 16x16 grid.
  Requires the checksummed real chi1024 capture with per-rank q0 shards. Tests 8-to-12
  continuation, same-seed fresh12, legacy new-seed12 and changed-width invalidation.
- `moment_bench`: `output.json` on 256 ranks. Compares every entry of all three output
  environments for legacy/reused Gram contractions at global chi1024.
- `threads_bench`: `shape4096 unused output.json 16 28 threads` on 448 ranks.
  Deterministic synthetic chi4096-sized input; tests arithmetic and threading, not physical convergence.

Use a new output path for every case. Runtime thread count must match the admitted NUMA rank binding.
Timing excludes numerical comparison and input creation; the initial library invocation is not warmed up.

`reconstruction_check_test.cc` is a portable test of the checked-SVD residual
acceptance rule, scale invariance, rejection cases and bounded cutoff policy.
CI compiles and runs it with strict warnings. Distributed positive/negative
controls, the real chi8192 paired event and the complete small-trajectory results
are retained in `records/z7-checked-svd-20261110`; see its README for the two opt-in
flags and the explicit refusal of unresolved complete-SVD retries.

`checked_fallback_test.cc` runs on one allocated node with 16 MPI ranks and
one thread per rank. It exercises both adaptive solver implementations using
a known 2048-by-2048 identity spectrum that requires a complete retry and a
nearly rank-one matrix that should pass checked reconstruction. It verifies
legacy refusal, checked acceptance with fallback, rank/weight/reconstruction
residuals, and collective rejection of invalid or inconsistent policy flags.
Link against the current production objects, excluding the production main.
Run as `checked-fallback-test.out /absolute/new/result.json`. This is a small
synthetic correctness regression, not a full large-chi performance test.

Layout drivers and their compute-node build receipts are retained in
`records/z7-layout-optimization-20261109`:

- `streamed_merge_bench`: `edge output.json 4 4`; old PBLAS, whole panels,
  forced K=8 streaming, and a one-byte-budget fallback.
- `split_bench`: `edge output.json 4 4` or `large output.json 16 28 [frame]`.
  Large means global chi8192-shaped synthetic factors, not an SVD. Both lambda
  absorption sides are compared exactly. The default frame is4096; production
  trajectory configuration uses16384. First-use transport costs and fixed order
  mean a single unusually slow first sample is not a steady-state speedup.
- `swap_bench`: `large output.json 8 14`; compares explicit swap plus subgroup
  input redistribution with the fused mapping on chi1024-shaped synthetic data.

These drivers require the updated factorization, partial factorization, tensor,
and swap-runtime objects. Do not link a new public adapter to an old partial
factorization object; its internal optional-layout argument is part of this build.

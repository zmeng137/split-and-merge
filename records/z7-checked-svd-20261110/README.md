# Checked partial SVD without expensive complete-SVD retries

This directory records the historical PR33 tests and source versions below.
The current production policy can retain checked acceptance while allowing full
SVD retries: see `SAM_ZN_SVD_CHECKED` in [Z7-SAM.md](../../docs/Z7-SAM.md).
The verifier binds these measurements to their original tested Git source,
not to the current checkout; they are not a new-version trajectory validation.

Near-zero cutoff values can make the existing spectrum/boundary test inconclusive
even when a retained rank-chi reconstruction already reproduces the input closely.
On a real 7x8 chi8192 split this caused seven full sector SVDs and 135.72 minutes
of work. A directly checked reconstruction completed the same event in 8.68 minutes.

This version includes the PR #32 layout implementation and targets `main`.
PR #32 remains a separate version. Its tested head `474a3385` and repaired head
`badd78c2` have the same Git tree, verified in `pr32-current-tree-audit.json`.

## Opt-in policies

- `SAM_ZN_SVD_CHECKED_NO_FALLBACK=1`: retain the original singular-vector residual
  checks and adaptive partial refinements. If the ordinary cutoff checks cannot
  resolve an almost untruncated input, directly measure `A-U_kept Sigma Vh_kept`
  on the distributed sector matrices. Accept only if the normalized distance
  upper estimate `4r/(norm(A)-r)` is at most `1e-5`. The residual includes a
  floating-point allowance; it is not interval arithmetic. Diagnostic discarded
  weight must be at most `1e-10`, and every sector input must still be intact.
  This alternative does not depend on identifying the exact ordering of negligible
  singular values, but still requires the retained-vector residual checks.
- If checks remain unresolved, refuse an expensive complete-SVD **retry** and
  stop with a diagnostic. This does not remove small/direct SVDs or the bounded
  projected-core SVD. It does not promise that every full trajectory will finish.
- `SAM_ZN_SVD_CUTOFF_MILLI=1`, only with the checked policy enabled, changes the
  computed local cutoff-band distance limit from `1e-5` to `1e-3`. It does not
  change the retained-vector residual thresholds or the reconstruction limit,
  and does not bypass missing-spectrum separation in the boundary-band test.
  Both flags default to 0; the original complete-SVD fallback remains the default.

Set the same values on every MPI rank and explicitly forward them through the
launcher. For the tested combined option use both flags above. Keep PR #32's
default layout policies: eligible fused swap input is enabled; do not force the
large-factor direct split route or the experimental boundary-refinement flag.

The reconstruction temporary is matrix-sized and distributed. It uses the existing
memory ledger, and allocation/check failures stop rather than silently accepting
an unchecked result. Startup resource admission must include the extra workspace.

## Single-shot evidence

| Comparison | Baseline | Candidate | Speedup | Numerical comparison |
|---|---:|---:|---:|---|
| Real 7x8 chi8192 split, 192 nodes, job 2078163 | 8143.447 s | 521.012 s | 15.630x | normalized tensor distance 2.882e-8; kept-weight relative difference 5.744e-15 |
| Complete 7x4 chi512, 20 steps, 7 nodes, job 2078296 | 264.990 s | 248.588 s | 1.066x | max extra mz2 difference / exact mz2 = 3.418e-7, or 0.00003418% |
| PR #32 swap/transfer, chi8192 shapes, 192 nodes, job 2078374 | 167.426 s | 44.279 s | 3.781x | every transferred element identical |

Every pair uses one allocation, binary and immutable input, without extra warmup
or repetitions. The large SVD timing includes checks, retries and redistribution;
it excludes input cloning and the old/new comparison. The swap test uses synthetic
values at the stopped production operation42's actual sector shapes (about
150000 by 150000); it is not a physical-accuracy test. Ratios cannot be multiplied
or presented as a full chi8192 trajectory speedup.

The full small trajectory verifies all 660 operations, 160 splits, 21 moments and
112 rank completion receipts, global chi, normalized finite moments, source/input/
binary identities and final-state manifest. Its candidate has zero full-SVD retries;
the strict baseline has two. The maximum **physical** finite-chi mz2 error remains
29.592%; the small added algorithmic difference does not fix that approximation error.

The large test uses commit `520bf70bf770890b69ae828803ce25e8f34b86b6`, binary
`c09e901c8c5f3896aeef669ed88753470c64888525a90be855dd74988231a872`.
It accepts at the unchanged 1e-5 boundary policy through the reconstruction route;
the measured residual check takes 16.109 s and estimates a distance bound 5.034e-7.
The factored-overlap comparison has cancellation resolution around 1e-8.

The complete small test uses commit `bf21f5ea76a5039a232de70fc3dc11e1b65c96bd`, binary
`6914834c4a3320331808c0bb8d03a27e4be62bde26c6793d5f8fe476ed34fe9f`.
It additionally permits reconstruction to resolve tiny omitted spectra, and enables
the 1e-3 local boundary budget. The reconstruction and partial-SVD kernels are
byte-identical between the two versions; their control policies are not identical.
`publication.json` checks the current numerical sources against this final tested
small-case commit. No full latest-version 7x8 chi8192 trajectory is claimed.

## Rejections, resources and scope

Earlier checked-policy tests correctly stopped rather than retrying a complete
SVD: job2078146 encountered unresolved near-zero omitted spectra; job2078214
encountered a boundary distance around 8.60e-4 exceeding 1e-5. They are incomplete,
not passing trajectories. The predeclared one-variant 1e-3 contingency passed the
full small trajectory. Two earlier startup attempts had harness metadata errors;
their records and resource costs are retained.

Distributed positive/negative controls accept a known 1e-7 residual and reject
1e-2. The portable unit test also rejects nonfinite values, invalid norms and
out-of-budget residuals. These checks are included in CI; CI does not rerun HPC.

The 192-node tests use 16 ranks/node, 16 threads/rank, grid48x64, seven sector
groups and 441 GiB requested memory/node. Actual bindings and memory admission
were checked. Total campaign allocation, including builds, failed starts and the
full reference, is 549.2778 node-hours, 325172.4444 reserved core-hours and
140615.1111 configured-active core-hours. The latter is not measured utilization.
The single large strict/candidate event costs 434.3172/27.7873 node-hours respectively.
The old production job2075571 was cancelled at the user's request and is accounted
separately in `stopped-baseline-cost.json`.

Run `python3 records/z7-checked-svd-20261110/verify_records.py` to check the selected
evidence without cluster access. `publication.json` lists copied originals and
their hashes. Per-job raw-file indexes identify full logs, allocation, binding,
input and provenance artifacts retained in the original local/cluster campaign
directories. `harness/` preserves the scientific drivers and original preparation/
analysis scripts; those scripts retain their original external campaign layout.

Local numerical bounds and small-system agreement do not guarantee every target
observable is within 5%, nor establish a quantum-advantage refutation.

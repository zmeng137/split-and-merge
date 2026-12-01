# Z7 adaptive effort, 2026-11-09

Based on PR #30 commit `a250c018d1277379d40764d8a2d6fdd4b74455b2`; this version targets `main` and preserves earlier PRs.

## Implementation and default decision

The adaptive SVD backend now tests the existing acceptance criteria after 2, 4 and 8 power iterations,
continuing its cached distributed range when its width is unchanged. Early probes do not consume the
original three full-effort retries. Both the serial-sector and grouped-sector solvers use the same policy.
`SAM_ZN_SVD_EARLY_EXIT=1` is the new default for global chi>=4096 within the opt-in adaptive backend;
below4096 it defaults to0 because the small complete trajectory did not improve. This is a conservative
default selected from measured cases, not a proof that every high-chi spectrum benefits. Explicit values override it.

`SAM_ZN_SVD_COMPACT_WIDTH=1` proposes a padded share of the global chi as the initial per-sector prefix,
with expansion for nonuniform spectra. It is implemented but defaults to **0**: the two real inputs
required the legacy width, and the full small trajectory became slower. No fixed per-sector chi cap is imposed.
Setting both switches to 0 restores the previous effort policy. Invalid or rank-inconsistent settings fail collectively.

The retained residual tests, missing-spectrum coverage, global chi, 1e-5 cutoff-band limit, Householder QR,
independent posterior probes and complete-SVD fallback are unchanged. This is an effort optimization,
not an observable-error certificate or an extrapolation method.

## Measured comparison

Real7x8 chi4096 first large seven-sector split, 98 exclusive nodes, 16 MPI ranks/node and 16 threads/rank.
Same input, binary, allocation and solver acceptance. Timings include retries, checks and redistribution;
input cloning and comparison contractions are excluded. One run per policy, legacy first; no extra warmup.

| Policy | Seconds | Baseline / candidate |
|---|---:|---:|
| legacy | 132.307 | - |
| early_only | 54.826 | 2.413x |
| compact_only | 195.133 | 0.678x |
| combined | 209.322 | 0.632x |

Early-only used two powers in all seven sectors, versus eight in the baseline. Its phase-aligned retained-state
distance was 7.3468e-08, and relative kept-weight difference was 3.95817e-16.
The contraction distance has a numerical resolution near1e-8. Shape is about75,000 by75,000 per sector.
This is one genuine first-step input, not a representative sample of every late-time spectrum.

The genuine chi1024 late split used16 nodes. Legacy took64.465 s, early-only45.040 s, compact-only58.869 s,
and combined64.651 s. All ultimately used eight powers and the legacy width, so the timing advantage
for early-only in that sample is not evidence of fewer iterations; fixed order, caching and runtime variability
limit interpretation. Combined provided no measured benefit.

Complete7x4 chi25620-step regression checks660 operations,160 splits,21 moments, all112 rank receipts,
normalization, global chi, output export and input/config/binary identities. Against the previous implementation,
the maximum additional m_z^2 difference divided by the exact ED observable was
0.000791% for early-only and
0.037359% for combined (0.5% added-error acceptance limit).
These are additional algorithmic differences; they are not total errors relative to ideal evolution.

Full trajectory times: legacy 236.138 s; early-only 253.538 s;
combined 263.312 s. Legacy and combined shared the same allocation; early-only reused
the binary on a separate exclusive7-node allocation, without rerunning the baseline. Do not treat its runtime
ratio as controlled same-node scaling. No new complete7x8 chi4096 trajectory was run and no full-trajectory
speedup of2.4x or quantum-advantage claim is established.

## Evidence and cost

The six jobs, including a pre-compute transport-config stop and a rejected callback-envelope configuration,
are all terminal. Total allocation cost was 45.467 node-hours, including compilation, startup,
validation, failures and shutdown. The repaired chi4096 run reused the identical verified binary; it did not
recompile it on98 nodes. `campaign-cost.json` reports configured active-core and reserved-core costs separately.

Raw compact results, compile/link and source hashes, actual binding receipts and per-step observables are
retained here. MPI comparison drivers and the CI policy test are in `circuit/tools/sam_z7_kernel_bench`.
Full evidence remains under `E:/灵晟/experiments/sam-z7-tfim-20261104/adaptive-effort-20261109` and the matching
cluster directory. Archived analysis/preparation scripts expect that original experiment layout.
`tested-source-note.json` records the final default-selection changes after explicitly configured numerical
tests; exact-head CI independently builds the published source and runs the updated policy test.

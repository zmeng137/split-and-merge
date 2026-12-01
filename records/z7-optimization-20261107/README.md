# Z7 SAM adaptive partial-SVD evidence

This version adds opt-in distributed partial SVD to the independently preserved
baseline commit `475e06816ea149260c4cf1fdc95942677db35254` (PR #27).
Set `SAM_ZN_PARTIAL_SVD=1` on every MPI rank; the default remains the complete
solver. Physical gates, routing, global total chi and retained-weight meanings
are unchanged. See [Z7-SAM.md](../../docs/Z7-SAM.md) for algorithm and log details.

The original large matrices remain distributed. Eight two-sided Householder
power iterations form the initial range; distributed LQ reduces the projected
problem to a bounded owner-rank LAPACK core. Global prefix selection accounts
for the full input norm and unknown tails. Inadequate prefixes or residuals
trigger refinement or complete factorization. A negligible ambiguous cutoff
band can be accepted under an explicit normalized component-distance budget;
this does not group near-equal values or certify accumulated physical error.

## Measured validation and timing

| Case | Reference | Candidate | Scope |
| --- | ---: | ---: | --- |
| Full 7x4, chi128, 20 steps | 1126.530 s | v15: 391.043 s | 2.881x evolution speedup; same configuration |
| Seven real late-time chi1024 sectors | 457.872 s | v14: 209.539 s | 2.185x complete split; retained-state overlap/weights passed |
| Earlier seven-sector candidate | 457.872 s | v6: 66.171 s | 6.920x complete split; earlier sample, not final-version guaranteed timing |
| Actual 7x8 chi4096, operation42 | No matched full4096 timing | v15: 476.103 s | 48 nodes, 768 ranks, 24 threads; seven sectors, global4096 retained |

The v15 full 7x4 regression passed runtime, norm and export checks. The largest
change in mz2 divided by the exact 7x4 value was 0.1300%; the largest increase
in physical relative error was 0.1077 percentage points. Finite-chi trajectories
are not identical: near-degenerate cutoff choices can propagate, including
choices made by the complete solver. The chi128 baseline itself has large
physical truncation error, so these differences validate implementation
compatibility, not target-system accuracy.

The 3x4 chi64 exact check covered all 20 steps: maximum absolute moment error
2.204e-14 and final-state phase-aligned L2 error 4.391e-14. Partial SVD was not
invoked in that case. Portable basis, tensor-layout and prefix tests passed;
the prefix test independently compares complete spectra and rejects unsafe
prefixes. The v15 4096 sample accepted all seven partial sectors on their first
attempt, with normalized aggregate retained residuals below1e-12 and cutoff
band distance5.662e-6. This is one completed physical split, not a completed
first step or an exact 56-spin comparison.

The slower v14 real-kernel sample spends most of its additional time in the
first charge's initial QR/projected solve; subsequent charge iterations are
close to v6. First-call overhead is a hypothesis, not an established cause.
No extra warmups or repeated measurements were added to remove this cost.
Neither a final 30x speedup nor full4096 trajectory acceleration is established.

## Resource decision and runtime forecast

On 48 nodes, matched first-pass factor components took444.621,470.024 and
466.153 seconds at256,384 and512 cores/node respectively. These are single
samples, not complete-operation comparisons:256/512 use v14 and384 uses v15;
the cutoff policy differs after the measured factor components. Choose256
cores/node (16 ranks x16 threads) and grid24x32 for production. The completed
384-core operation supplies a conservative timing anchor.

The96-node trial stalled at physical ZZ operation24 for over ten minutes,
versus0.114 seconds on48 nodes. It was stopped with logs and terminal status
preserved. Its root cause is unresolved; this is not evidence that more nodes
are inherently slower. The unvalidated192-node proposal is not used here.

The conditional model uses the historical complete1024 trajectory's176 large
splits,224 other splits and non-SVD work. It allows50% additional partial-solve
time for later spectra/retries, models complete-fallback cost with cubic chi
scaling, doubles other-split time, and conservatively scales non-SVD work
cubically with chi and inversely with node count. These are engineering
assumptions, not measured late4096 timings or statistical confidence bounds.

With0%,5%,10% and15% full-fallback scenarios, modeled compute times are55.9,
78.6,101.4 and124.1 hours. The5% scenario is a planning allowance, not an
inferred failure probability. Use80 hours for planning: below the user's
120-hour threshold, so select4096. If new pre-submission evidence raises that
estimate above120 hours, select2048. Queue time is separate. The estimate is
not a five-day deadline guarantee; late-time fallback behavior remains unknown.

The80-hour plan costs3840 node-hours,2,273,280 allocated schedulable core-hours
and983,040 configured science core-hours. Exclusive allocation reserves592
schedulable cores/node although the solver uses256. These are capacity costs,
not measured CPU utilization. The completed optimization campaign used273.852
node-hours and162,120.516 allocated core-hours across43 jobs, including builds,
failed/stopped trials and validation. Reused historical1024 computation is
separate. See the JSON records for all job IDs and accounting boundaries.

## Provenance and limitations

`source-manifest.json` maps all38 numerical overlay files to the tested v15
build (job2061667), binary SHA256
`2639df6692f8731621067f16f31ebb6853698d9868271b071b30ba30a44e218d`.
The compiled commit banner names the frozen base; overlay and binary hashes
identify the actual tested candidate. Source additions, build integration,
portable tests and the evidence records are versioned together in this PR.

The retained-weight product is a diagnostic. Local residuals, the computed
cutoff-band budget and small-system agreement do not prove the 56-spin
observable has less than5% error. Production submission and its actual job ID
are recorded separately after PR creation; this evidence package contains no
claim that the production trajectory has finished.

# Z7 SAM and opt-in distributed partial SVD

Entry: `sam.out zn-swap-run --config /absolute/config.json`. Dispatch passes
`argc-1, argv+1` to `sam::lingsheng::RunZnSwapMain`. No independent MPI init
or finalization is added; the existing product lifecycle owns both.

The configuration is strict JSON with schema `sam.zn_swap_run.v1`. Required
fields are `program_path`, `program_sha256`, `output_root`, `grid`, `rank_order`,
`tile`, `threads`, `tensor_budget_bytes`, `workspace_budget_bytes`,
`total_budget_bytes`, `factor_workspace_limit_bytes`, `frame_elements`,
`reflection_partners`, `measurement_max_team_ranks`, `source_commit`, and `source_sha256`. Paths must be
absolute and normalized; output_root must not exist, and its parent must exist.
Grid and rank_order must match the actual MPI communicator.

Per-step asynchronous checkpoints and authenticated cross-resource resume are
described in [ZN checkpoints](ZN-CHECKPOINTS.md). They support single-column,
automatic-pair and supported fixed P/Q programs through the same save/recovery
path; scientific and numerical compatibility checks remain mandatory.

The physical `numerics.trunc_tol` remains the discarded squared singular-value
weight divided by the full input Frobenius weight. `chi_max` is a hard global
cap across all charges; the implicit minimum total rank is one. A cap-limited
split may report `tolerance_satisfied=false`; that is distinct from a failed
numerical SVD check. This tolerance is not the residual/cutoff acceptance budget
and is not a final observable error bound.

For nonzero tolerance the adaptive path first computes and checks the original
fixed-cap result, with unchanged refinement and complete-SVD fallback. It then
discards additional computed directions only within the remaining physical
weight budget, including the already uncomputed tail. The fast owner, partial,
and fused swap paths remain eligible. This deliberately does not reduce effort
inside the current randomized SVD; smaller output bonds can reduce later work.
`trunc_tol=0` retains the existing policy. A nonzero production value requires
trajectory accuracy and runtime validation for the intended task.

Optional fields and defaults:

| Field | Default |
| --- | ---: |
| input_metadata_budget_bytes | 2147483648 |
| callback_budget_bytes | 67108864 |
| provider_safety_bytes | 1048576 |
| export_metadata_budget_bytes | 16777216; with per-step checkpoints, plus 4096 × world_ranks |
| export_io_buffer_bytes | 1048576 |
| partner_rtol | 1e-10 |
| partner_atol | 1e-14 |
| thread_api | `kml`; `openblas` for OpenBLAS builds (used by `tools/e2e.py`) |

Each rank uses distinct finite numerical, input, callback, and bootstrap
ledgers. The recorded configured ceiling is
`total_budget_bytes + input_metadata_budget_bytes + callback_budget_bytes + 16777216`.
Export metadata/buffers are charged inside the numerical ledger and are not
added twice. MPI/BLAS opaque memory requires a separate external node reserve.
The launcher must compare each node's rank-count times this ceiling, plus that
reserve, with its admitted memory. Do not substitute global memory/ranks.

The 64 KiB config and 16 MiB program limits are input-size bounds, not execution
timeouts. Program reading/parsing/authentication reserves `128*file_bytes + 1 MiB`
inside the configured input cap. Output admission includes the full-spectrum
upper bound `(2^rows * chi + chi)` with a conservative JSON envelope.

The CLI checks the actual program file SHA-256, broadcasts agreed bytes, checks
their SHA-256 again, and uses `ParseAuthenticatedSwapProgram`. It hashes each
rank's running `/proc/self/exe`, agrees binary/build identities, and records the
compiled commit. `source_commit` and `source_sha256` remain explicitly labelled
caller declarations; the CLI does not claim to have inspected a source tree.
KML/OpenMP setter/getter policy is checked before and throughout the run.

Fresh outputs include frozen config/program bytes; provenance; rank-local
operation and SVD-statistics JSONL; unnormalized spectra and normalized
retained lambdas for every split; step 0 through the final-step moments; and
the versioned distributed final state. For 20 steps there must be 21 moment
records. Retained-weight products/logs are diagnostics, never fidelity.
The default backend writes complete spectra. The opt-in partial backend below
explicitly distinguishes projected spectra from complete spectra.

`acceptance.json` is published only after runtime completion, closed logs,
successful final-state export, and all rank completion receipts. Its status
does not assert physical convergence or performance improvement.

The baseline commit `475e06816ea149260c4cf1fdc95942677db35254` is the source bundle used for the accepted 7x8,
global chi=1024, 20-step `single_columns` run (job 2052643). It includes the
previously validated owner/selective small-block and auto-pair routing paths.
It is preserved independently from the subsequent partial-SVD changes.

The row-translation basis is exact; the Schmidt-rank truncation is approximate.
Chi is the sum of retained vectors over all charges. Near-degenerate cutoffs
can select different sector ranks under roundoff, so finite-chi trajectories
are not promised bitwise identical across numerical layouts.

Validation evidence and the immutable source-file manifest are in
[`records/z7-baseline-20261107`](../records/z7-baseline-20261107/README.md).
The accepted 56-spin run is not a proof of late-time physical convergence.
No whole-trajectory chi4096 or 30x speedup follows from that baseline evidence.

## Opt-in adaptive partial SVD

Set and propagate `SAM_ZN_PARTIAL_SVD=1` to every MPI rank. The default is `0`;
only `0` and `1` are accepted, and ranks must agree. The adaptive path is used
for fixed global chi (`trunc_tol=0`), without reflection-paired truncation,
when a charge matrix has physical rank at least 2048. Other cases retain the
complete backend. Chi remains the sum of retained vectors across charges.
At least one initial subspace must actually fit the partial policy (width
less than half the physical rank, and at most 8192); otherwise the existing
owner/selective route remains active instead of a complete-only adaptive run.
Logical cropped views also use the complete backend; the adaptive helpers
require each logical shape to match its backing global shape.

The adaptive path forms a distributed randomized range and uses two-sided
power iteration with Householder QR. It factors the projected matrix through
distributed LQ and a small owner-rank LAPACK core. Only that bounded projected
square core is gathered; the original physical matrix and its matrix products
remain distributed. `SAM_ZN_SVD_EARLY_EXIT=1` starts with two power iterations,
then checks at four and eight before using the original higher-effort retries;
this switch defaults to `1` for global chi >= 4096 and `0` below that, within
the opt-in adaptive SVD backend. This conservative threshold follows the
measured large-block benefit and lack of complete small-trajectory speedup;
it is not a claim that every high-chi input becomes faster. An explicit value overrides it.
`SAM_ZN_SVD_COMPACT_WIDTH=1` proposes a smaller initial prefix based on the
number of nonempty sectors, with padding and oversampling. It defaults to `0`:
the matched-input tests required expansion back to the original width, and
combining both policies slowed the complete small-system trajectory.
These switches change computational effort only: global selection still determines each
charge's retained rank, and all original acceptance thresholds remain.
Insufficient compact prefixes restore the legacy width; failed early checks
do not consume the original three full-effort attempts. Unresolved cases
still fall back to complete factorization. Both switches must agree across
ranks. Set both to `0` to restore approximately chi/4 candidates, equal
oversampling and eight initial power iterations. `SAM_ZN_SVD_REUSE=1`
continues a range only for the same immutable input and unchanged width.

Selection uses a global cutoff over the candidate prefixes, each input's
actual Frobenius norm, a bound on potentially missing singular values, and
retained triplet relative residuals no larger than 1e-10, or their aggregate
absolute Frobenius residual no larger than 1e-12 times the input Frobenius norm.
The latter prevents roundoff in tiny singular values from forcing repeated
solves; both residuals are recorded. It does not establish physical accuracy
or true state fidelity. Unknown tails are never padded
with zeros. Total/kept/discarded weights and normalized lambdas retain their
original meanings. Near an unresolved cutoff, complete factorization is used
unless the normalized distance bound for changes within the ambiguous computed
band is at most 1e-5 and the missing tail lies strictly below it. The bound is
`2*sqrt(band_weight/(kept_weight-band_weight))`; the band is enlarged by
the projection diagnostic and floating-point guard. Selection still sorts
the individual computed values with the original global chi; no near-equal
values are grouped. Logs record its padded weight and the normalized distance
bound for changing choices within that computed band. This diagnostic does
not bound error against the true state or its accumulation over the circuit.

The missing-spectrum diagnostic uses 32 separately seeded complex Gaussian
probes and two residual power iterations. Its nominal failure probability is
1e-12 under the independent Gaussian model, plus a floating-point guard.
This is a reproducible probabilistic diagnostic, not interval arithmetic, a
true-fidelity bound, or a proof that the finite-chi physical prediction is
converged. See [Halko, Martinsson and Tropp](https://arxiv.org/abs/0909.4061) for
the randomized range and posterior norm-estimation framework.
The deterministic probe seed differs from the range seed within a solve but
is reused across splits; no joint failure probability for the trajectory is
claimed.

Adaptive splits use `sam.zn_split_spectra.v2` and `sam.zn_split_rank.v2`.
For each sector, `spectrum_complete=true` accompanies `complete_spectrum`;
otherwise only `projected_spectrum` is present, with explicit subspace,
verified-prefix, residual, missing-tail and probability metadata. Projected
singular values are not the complete physical spectrum. The
`verified_prefix` field counts candidates whose residuals were evaluated;
only the globally retained vectors must pass the acceptance thresholds. The
legacy `retain_complete_spectra` internal option retains the available spectrum when
this opt-in path is active. Consumers requiring complete spectra must keep
partial SVD disabled.

`partial_solver_seconds` measures the full seven-sector adaptive solve,
including retries and fallbacks. Legacy per-sector native statistics are not
collected for this path; their zero placeholders are marked
`statistics_available=false` and must not be used as performance measurements.

For large MPI worlds, size `frame_elements` so that
`frame_elements * world_ranks * sizeof(native_runtime::Entry) <= INT_MAX`.
The byte count describes a worst concentrated route. A conservative 32-byte
entry bound gives 32768 elements for 1536 ranks and 16384 for 3072 ranks;
65536 is unsuitable for these layouts. This changes transport batching only.
Final-state encoding and independent readback are unchanged.
For diagnosis, propagate `SAM_ZN_PARTIAL_TRACE=1` to emit rank-zero stage,
attempt, tail-bound and retained-vector residual records on stderr. These
live records do not constitute numerical acceptance or final-state export.

`SAM_ZN_SPLIT_DIRECT=1` scatters retained U/Vh factors into the final MPS blocks
in one bounded route and absorbs lambda during that transfer. It defaults on
only when the actual total retained rank is at most256; larger factors require
explicit opt-in because their one-shot timing was mixed. The complete chi256
trajectory improved; this does not establish a universal large-chi speedup.
`SAM_ZN_FUSE_SWAP_SVD=1` fuses an immediately-before-split physical swap with
the world-to-sector-group transfer for equal Z7 physical spaces and eligible
3/7-group adaptive SVD. Other layouts retain explicit swapping. The factors
still return from the subgroup to the world before the output scatter.
Set either switch to0 to restore its legacy route; propagate switches to all MPI ranks.

Merge panels always stream: they keep full contracted-dimension panels when
they fit, and otherwise halve their width before falling back to distributed
PBLAS. `SAM_ZN_MERGE_PANEL_K` optionally limits this width for diagnostics;
forcing small panels when full panels fit can be slower.
`SAM_ZN_MERGE_PANEL_BYTES` sets the scratch budget (default 512 MiB, at most
1 GiB; 0 uses distributed PBLAS directly). The former `SAM_ZN_MERGE_PANELS`,
`SAM_ZN_MERGE_STREAMING` and `SAM_ZN_MOMENT_REUSE` switches were removed: their
default-on routes are unconditional, with the same budget fallbacks.

`SAM_ZN_SVD_BOUNDARY_REFINE=1` is an experimental, default-off effort policy.
It allows at most two extra cutoff-resolution rounds without changing any
acceptance threshold. The tested small trajectory still required full fallback,
so no fallback speedup is established and it is not a production recommendation.
See [paired layout measurements and numerical scope](../records/z7-layout-optimization-20261109/README.md).

`SAM_ZN_SVD_CHECKED=1` enables the checked reconstruction alternative while
retaining complete distributed SVD as the final fallback when the existing
residual, missing-spectrum or cutoff checks cannot accept a partial result.
Use `SAM_ZN_SVD_CHECKED_NO_FALLBACK=0` (the default) with it. Set
`SAM_ZN_SVD_CUTOFF_MILLI=1` to retain the previously tested local cutoff-band
limit of 1e-3; reconstruction still requires a distance estimate at most 1e-5
and diagnostic discarded weight at most 1e-10. None of these options skips
the retained-vector or missing-spectrum checks, changes global chi, or proves
a bound on the complete trajectory's physical observables.

For reproducibility, the old `SAM_ZN_SVD_CHECKED_NO_FALLBACK=1` still implies
checked reconstruction and refuses complete retries, including when the new
flag is unset. It is an explicitly requested diagnostic policy, not the
recommended production setting. Forward all three flags to every MPI rank;
invalid or inconsistent values fail collectively. The adaptive and grouped
solvers use the same policy. The numerical kernels and all acceptance thresholds
are unchanged by this separation.

Portable basis/gate and tensor-layout tests:

```sh
python common/tests/zn/run_portable.py --cxx g++ --build-dir /absolute/fresh/build
```

Build the full MPI product using the repository's existing LingSheng build
procedure on an allocated compute node. The `common/mk/sam_lingsheng.mk`
source list includes the Z7 modules; no separate production binary is needed.
Use `source_tree.py` to assemble the circuit source tree before building;
see the [main README](../README.md) for the environment and build entry.

The independent final-state reader requires Python 3.9+ and NumPy:

```sh
python common/tools/zn/read_native_zn_state.py --help
```

It validates payload hashes and reconstructs moments, with an optional
full-spin reference for small systems. It is not a 56-spin exact oracle.

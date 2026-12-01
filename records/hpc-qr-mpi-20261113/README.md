# QR library-internal MPI attribution

Completed successfully. See [the measured report](QR-MPI-REPORT.md) and
[region timings](qr-regions.csv). All four cases and all profile checks passed.
The local summaries are `r16-qr-summary.json`, `r32-qr-summary.json`, and
`smoke-qr-summary.json`; the evidence archive preserves remote per-case paths.

Follow-up to the 12 November subspace investigation. Job 2115740 runs on
cn12060 with 32 MPI slots on one exclusive node, one numerical thread per rank.
The frozen 7x6, chi256, two-step trajectory is unchanged. The production
executable is not overwritten.

The benchmark uses linker wrapping of `pzgeqrf_`, `pzungqr_`, and `pzgemr2d_`
at application call sites. Function pointers are covered by the same link-time
symbol resolution. The library runs unchanged. Nested intercepted C MPI calls
are charged to the current library-call region. Workspace queries are separate
from execution; status agreement after each library call belongs to SAM's wrapper.

Required link options:

```
-Wl,--export-dynamic -Wl,--wrap=pzgeqrf_,--wrap=pzungqr_,--wrap=pzgemr2d_
```

There are six exclusive regions: PZGEQRF execution, PZUNGQR execution,
PZGEMR2D execution, the two workspace queries, and the SAM wrapper residual.
MPI API times are nested in these elapsed times, not additive. Pack/Unpack
is reported separately as local memory work. MPI metadata APIs remain
unintercepted, so the remainder is not pure arithmetic. This measures time
inside blocking or progress APIs, including waiting, not physical network time.

`prepare.py` copies yesterday's isolated source inputs, substitutes the profiler,
assembles the source, and retains the original build command and object inputs.
`run.sh`/`run.py` build, verify exported symbols, and run:

1. 7x4, 32-rank smoke test with profiling enabled.
2. 7x6, 32-rank profiling-off control.
3. 7x6, 32-rank profiling-on measurement.
4. 7x6, 16-rank profiling-on comparison.

Each case must complete/export, match the executable hash, preserve total
retained ranks and fallback decisions, and match recorded observables within
1e-8. Charge-by-charge ranks are recorded but not required to be identical,
following yesterday's documented near-cutoff variability. These are engineering
consistency checks, not a new scientific acceptance claim.

`analyze.py` checks all rank profiles, invocation geometry, exactly one call of
each library routine/query per QR, nonnegative residuals, elapsed-time partition,
and an exact MPI call/payload partition (time within 1e-8 s). The reported
components all use the rank with maximum accumulated subspace time.
`test_analyze.py` exercises valid input and rejection of missing interception,
double-counted MPI, excessive MPI duration, and negative wrapper time.

Remote run: `/home/share/zhanglei/mzn/runs/SAM-qr-mpi-20261113`.
Remote scripts: `/home/share/zhanglei/mzn/jobs/SAM/SAM-qr-mpi-20261113`.

Single samples at each rank count and one on/off pair cannot separate timing
variability from profiler cost. No overhead subtraction is applied.

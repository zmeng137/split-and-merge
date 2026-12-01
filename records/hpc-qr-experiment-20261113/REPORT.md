# Standalone QR experiment: initial HPC2 results

All runs use one exclusive node and one numerical thread per rank. This is an initial single-allocation study.
All algorithms return explicit thin Q in the original 2-D layout and replicated R. MGS2/TSQR conversion costs are included.
Each input/method has five measured repetitions after one warmup, with deterministically shuffled method order.

## Correctness and numerical stability

- scalapack: 1320 passing results; 0 failures (0 on practical inputs); maximum practical ||Q^H Q-I||_F 1.04e-13, relative reconstruction 3.4e-15, relative spectrum error 7.03e-15.
- mgs2: 1314 passing results; 6 failures (0 on practical inputs); maximum practical ||Q^H Q-I||_F 9.71e-14, relative reconstruction 1.65e-16, relative spectrum error 3.13e-15.
- tsqr: 1320 passing results; 0 failures (0 on practical inputs); maximum practical ||Q^H Q-I||_F 3.54e-14, relative reconstruction 1.73e-15, relative spectrum error 3.61e-15.

Failures are retained in `analysis.json`; failed methods/cases must not be counted as valid speedups.
- zero / mgs2: breakdown.

## Scaling and comparisons

The timing subset is selected by geometry, Z/Y phase and first/last power step before timing.
Speedup below is the geometric mean of per-matrix median ScaLAPACK time divided by candidate time.
The sum of case medians equally weights this subset; it is not a predicted SAM trajectory runtime.

- 1 ranks, scalapack: sum of case medians 2.298201 s; geometric-mean speedup 1.000x; 0/30 cases >=10% faster; 0/30 have nonoverlapping faster sample ranges.
- 1 ranks, mgs2: sum of case medians 9.312075 s; geometric-mean speedup 0.254x; 0/30 cases >=10% faster; 0/30 have nonoverlapping faster sample ranges.
- 1 ranks, tsqr: sum of case medians 4.620674 s; geometric-mean speedup 0.476x; 0/30 cases >=10% faster; 0/30 have nonoverlapping faster sample ranges.
- 2 ranks, scalapack: sum of case medians 2.051711 s; geometric-mean speedup 1.000x; 0/30 cases >=10% faster; 0/30 have nonoverlapping faster sample ranges.
- 2 ranks, mgs2: sum of case medians 5.163117 s; geometric-mean speedup 0.412x; 0/30 cases >=10% faster; 0/30 have nonoverlapping faster sample ranges.
- 2 ranks, tsqr: sum of case medians 2.846916 s; geometric-mean speedup 0.714x; 0/30 cases >=10% faster; 0/30 have nonoverlapping faster sample ranges.
- 4 ranks, scalapack: sum of case medians 1.233956 s; geometric-mean speedup 1.000x; 0/30 cases >=10% faster; 0/30 have nonoverlapping faster sample ranges.
- 4 ranks, mgs2: sum of case medians 2.642317 s; geometric-mean speedup 0.489x; 0/30 cases >=10% faster; 0/30 have nonoverlapping faster sample ranges.
- 4 ranks, tsqr: sum of case medians 1.880042 s; geometric-mean speedup 0.687x; 0/30 cases >=10% faster; 0/30 have nonoverlapping faster sample ranges.
- 8 ranks, scalapack: sum of case medians 1.059427 s; geometric-mean speedup 1.000x; 0/30 cases >=10% faster; 0/30 have nonoverlapping faster sample ranges.
- 8 ranks, mgs2: sum of case medians 1.328080 s; geometric-mean speedup 0.870x; 8/30 cases >=10% faster; 8/30 have nonoverlapping faster sample ranges.
- 8 ranks, tsqr: sum of case medians 1.650943 s; geometric-mean speedup 0.740x; 0/30 cases >=10% faster; 0/30 have nonoverlapping faster sample ranges.
- 16 ranks, scalapack: sum of case medians 0.639647 s; geometric-mean speedup 1.000x; 0/30 cases >=10% faster; 0/30 have nonoverlapping faster sample ranges.
- 16 ranks, mgs2: sum of case medians 0.687450 s; geometric-mean speedup 0.957x; 6/30 cases >=10% faster; 14/30 have nonoverlapping faster sample ranges.
- 16 ranks, tsqr: sum of case medians 1.687750 s; geometric-mean speedup 0.459x; 0/30 cases >=10% faster; 0/30 have nonoverlapping faster sample ranges.
- 32 ranks, scalapack: sum of case medians 0.557196 s; geometric-mean speedup 1.000x; 0/30 cases >=10% faster; 0/30 have nonoverlapping faster sample ranges.
- 32 ranks, mgs2: sum of case medians 0.606526 s; geometric-mean speedup 0.934x; 14/30 cases >=10% faster; 14/30 have nonoverlapping faster sample ranges.
- 32 ranks, tsqr: sum of case medians 1.673935 s; geometric-mean speedup 0.398x; 0/30 cases >=10% faster; 0/30 have nonoverlapping faster sample ranges.

## Decision boundaries

These results establish the behavior of these implementations on this corpus and allocation. Five repeats are descriptive, not a confidence interval.
Rank-deficient MGS breakdown is a limitation even when all practical samples pass. Production integration would need an explicit policy for those inputs.
Replicated R is part of this benchmark contract; SAM discards R here. Benchmark a Q-only contract before projecting integration gains.
A method should be repeated on another allocation and tested on larger chi/longer trajectories before a production decision.
No candidate is integrated into SAM by this experiment.

Evidence: `analysis.json`, `per-matrix.csv`, `scaling.csv`, input manifests, build/study identities and per-run JSONL records.

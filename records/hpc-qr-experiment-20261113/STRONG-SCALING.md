# Strong scaling of captured SAM QR panels

The fixed 30-panel corpus was run on HPC2 cn12069, job 2116606, with 1,2,4,8,16,32
MPI ranks and one numerical thread per rank. Each case has five measurements
after one warmup. All practical numerical checks passed. This is a single-node,
single-allocation result, not an inter-node communication measurement.

Define T(p) as the sum of the 30 per-panel median times, S(p)=T(1)/T(p), and
E(p)=S(p)/p. This equally weights the selected panels; it does not predict a SAM
trajectory's runtime. Each method has its own one-rank reference.

![Fixed-input strong scaling](figures/strong-scaling.png)

At 32 ranks:

- ScaLAPACK: 4.12x strong-scaling speedup, 12.9% efficiency; T(32)=0.5572 s.
- MGS2: 15.35x speedup, 48.0% efficiency; T(32)=0.6065 s.
- TSQR: 2.76x speedup, 8.6% efficiency; T(32)=1.6739 s.

MGS2 scales close to linearly through 16 ranks (13.55x, 84.7% efficiency), then
gains only 1.13x from 16 to 32. ScaLAPACK gains 1.15x over the same doubling.
TSQR is approximately flat from 8 through 32 ranks. MGS2's better speedup is
relative to its slower serial starting point; ScaLAPACK remains fastest on the
aggregate at 32 ranks. Per-panel and width-group results must accompany this
aggregate, since the implementations behave differently across shapes.

![Strong-scaling efficiency](figures/efficiency.png)

## What the existing timings say about communication

MGS2's layout conversion is about 0.1265 s at 32 ranks, approximately 20.9% of
its full-contract aggregate time. Its measured core aggregate decreases from
0.5593 s at 16 ranks to 0.4802 s at 32, while conversion stays around 0.128 s.
Conversion therefore contributes a visible floor, but core scaling also slows.

TSQR conversion is about 0.1251 s at 32 ranks, approximately 7.5% of total time.
Its core aggregate stays near 1.49-1.56 s over 8-32 ranks. The measured plateau
is mainly inside the core, rather than explained by the layout adapter alone.
This does not identify whether tree factorization, Q construction, waiting or
transport dominates that core: those phases have not yet been measured.

Conversion includes local allocation/copies and PZGEMR2D; it is **not pure
communication time**. Component medians are computed independently and need
not add exactly to the total median. ScaLAPACK's zero adapter time means it
already consumes the required layout, not that it has zero communication.
Its core includes PZGEQRF, R agreement and PZUNGQR.

Code inspection identifies the next hypotheses: MGS2 performs 766 or 1534
Allreduce calls for widths 128 or 256; TSQR has five upward/downward tree levels
at 32 ranks, with local QR work on every merge. Actual MPI timings, logical
payloads, rank imbalance and inter-node effects remain to be measured using
the [communication campaign](../../circuit/tools/sam_qr_experiment/COMMUNICATION.md).

## Reproduction and evidence

Run `analyze-strong-scaling.ps1`, then `render-figures.ps1` from this directory.
The scripts derive `strong-scaling.csv` and `strong-scaling-per-matrix.csv` from
the retained `per-matrix.csv`; no new HPC measurements are implied. The CSVs
include per-case speedup/efficiency, width-group summaries, and m/(p*n).

The [original report](REPORT.md), `analysis.json`, manifests and evidence archive
retain the numerical checks and initial absolute-runtime comparison. The archive
SHA-256 was checked against `evidence.sha256`. Scheduler receipts confirm both
the suite and assembled-build qualification succeeded; eight analyzer tests
passed. Raw matrix binaries remain on HPC2 under
`/home/share/zhanglei/mzn/runs/SAM-qr-experiment-20261113/corpus`.

No production QR selection has been changed. The next priority is instrumented
single-node attribution followed by equal-rank cross-node placement comparisons,
before a decision about integrating either candidate.

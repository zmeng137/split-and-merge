# Standalone QR experiment workflow

This directory develops and compares QR algorithms independently of SAM's
production solver. Work belongs on `experiment/qr-orthogonalization` until
the evidence has been reviewed and an integration is separately chosen.

The primary performance focus is **strong scaling and data communication**.
See [the communication campaign](COMMUNICATION.md) for per-method speedup and
efficiency definitions, phase/MPI attribution, explicit multi-node placement,
and decision criteria. Initial results cover a single node; they do not yet
measure inter-node communication or MPI time within these standalone kernels.

## Experiment contract

Every successful method consumes the same complex128 matrix and returns
explicit thin Q in the original 2-D block-cyclic layout, plus replicated R.
The current methods are:

- `scalapack`: PZGEQRF, upper-R extraction/agreement, then PZUNGQR, using
  the same KML libraries and tile size 16 as the SAM baseline.
- `mgs2`: right-looking modified Gram-Schmidt with batched trailing-column
  projections, followed by a full second MGS pass. If A=Q1 R1 and
  Q1=Q2 R2, the returned R is R2 R1. Exact zero/nonfinite pivots produce
  an explicit breakdown; there is no hidden fallback or column dropping.
- `tsqr`: local Householder QR, a binary reduction of variable-height R
  factors, and a downward pass constructing explicit Q. Empty ranks,
  short local matrices, and non-power-of-two process counts are supported.

MGS2 and TSQR operate on contiguous row blocks internally. Their complete
timing includes conversion from SAM's 2-D layout and conversion of Q back
to that layout. Kernel time is also recorded separately. The replicated-R
output is a benchmark contract; SAM currently discards R in this loop,
so these results do not directly measure a future Q-only integration.

## Stage 1: freeze and extract practical inputs

`prepare_capture.py` creates an isolated source view from the previously
validated profile build, injects `capture.h`, and assembles it using
`source_tree.py`. `capture.sh` builds and runs the frozen 7x6, chi256,
two-step trajectory on HPC2 with 32 ranks and one numerical thread/rank.

Capture reads the actual matrices immediately before consuming QR, at the
first and last power steps of every subspace invocation, for both
Z=A^H Q and Y=AV. The initial random-range QR and projected small-core SVD
are outside this corpus. The expected corpus has 168 matrices from 42
invocations, including accepted and eventually rejected randomized work.

Each matrix has a canonical column-major little-endian complex128 file,
dimensions, phase, invocation/power indices, source grid/tile, and SHA-256.
MPI-IO writes the distributed entries without modifying them. After the
trajectory completes, `run_capture.py` verifies every file and checks final
state export, executable identity, total retained ranks, fallback decisions,
and recorded observables against the earlier control (maximum delta <1e-8).
Extraction timings are not performance measurements.

Large matrix files stay under the remote experiment root. Retain the small
manifest locally; never commit raw matrix binaries or built executables.

## Stage 2: independent correctness and numerical stability

`make_controls.py` creates deterministic complex Fourier-based matrices
with nominal condition numbers 1 through 1e16, scales 1e-150 and 1e150,
one-column inputs, short local blocks, empty ranks, duplicate columns and
zero matrices. At high condition numbers the stored floating-point matrix
may differ from the ideal spectrum; report measured LAPACK reference
singular values and never assume the nominal condition was attained.

The controls run at 1, 3, 4, 8, 16 and 32 ranks. Every successful result is
checked for finite values, ||Q^H Q-I||_F, ||A-QR||_F/||A||_F, and the maximum
singular-value difference from a serial LAPACK QR+SVD reference normalized
by sigma_max(A). All three error tolerances are fixed at 1e-10 before runs.
For zero A, reconstruction uses the absolute residual.

Column phases/signs and basis completion in a nullspace are nonunique;
raw Q/R entries are therefore not compared. MGS breakdown on a rank-deficient
control is recorded as a supported-domain limitation, not a successful QR.
All other control failures stop the campaign for investigation. Practical
inputs are then tested in full at 32 ranks. Their failures are retained and
prevent an unqualified performance recommendation for the failing method.

## Stage 3: controlled runtime scaling

`run_suite.py` freezes a timing subset using the first capture for each
(rows, columns, Z/Y, first/last power) signature. Selection occurs before
timing and is not based on which method wins. It executes 1, 2, 4, 8, 16,
and 32 ranks on the same exclusive node, one numerical thread per rank,
with one warmup and five measured repetitions per matrix/method. Method
order is shuffled deterministically each repetition.

Input loading, input copies and numerical validation are outside timers.
Workspace queries/allocation, explicit Q, replicated R and required layout
conversions are inside. Each total is the maximum-rank elapsed time. Its
to-row/core/from-row/remaining components all come from that same rank.
Report medians and ranges; do not add maxima from different ranks. The
memory footprint includes an untimed canonical input copy on every rank,
so this harness is intended for the captured panel sizes, not arbitrary
large dense matrices. Initial scaling is single-node; it establishes no
multi-node communication result.

## Stage 4: decision before integration

A method cannot be recommended globally if any practical input fails the
fixed checks, even if it is fast. Report the failure inputs, conditioning,
and supported domain. For passing methods, compare full-contract runtime
with ScaLAPACK, kernel-only runtime, conversion costs, and scaling. A useful
initial signal is >=10% median gain with repeat ranges supporting the
direction across the relevant shape/conditioning groups. Five samples are
descriptive, not a statistical confidence guarantee: repeat on another
allocation before making a production performance claim.

Only after this review should a separate proposal select a method or a
guarded dispatch rule for SAM. Integration would additionally require
full-trajectory validation, original acceptance/fallback protections,
memory-budget checks, and end-to-end timings. This suite does not alter
production QR selection or scientific tolerances.

## Files and HPC2 execution

- `linalg.h`: standalone LAPACK/ScaLAPACK, layout and validation primitives.
- `mgs2.h`, `tsqr.h`: independent candidate algorithms.
- `benchmark.cc`: repeatable MPI runner and numerical checks.
- `build.py`: source assembly, strict-warning compilation and build identity.
- `prepare_capture.py`, `run_capture.py`, `capture.sh`: corpus extraction.
- `make_controls.py`, `run_suite.py`, `run_suite.sh`: tests and timing campaign.
- `test_suite.py`: analyzer and deterministic-control regression tests; run with
  `python3 -m unittest discover -s circuit/tools/sam_qr_experiment -p test_suite.py -v`.
- `analyze.py`, `collect.py`: result summaries and hashed remote evidence archive.
- `qualify_build.sh`: assembled-build verification on HPC2.

Initial remote roots:

```
/home/share/zhanglei/mzn/jobs/SAM/SAM-qr-experiment-20261113
/home/share/zhanglei/mzn/runs/SAM-qr-experiment-20261113
```

The suite is submitted with a successful-capture dependency. Both jobs use
one exclusive node, 32 task slots, and 8192 MB per task. `SAM_QR_STUDY` selects
a new `study-*` directory for a revised campaign; existing results are never
overwritten. `capture.exit` and `suite.exit` record process exit codes.

These scripts replay the dated HPC2 experiment and require its frozen profile
source, build commands and reference trajectory under
`/home/share/zhanglei/mzn/runs/SAM-qr-mpi-20261113`. They are not yet a portable
fresh-machine build interface. Matrix binaries and compressed evidence archives
remain external to Git; retained manifests identify their paths and hashes.

Reference for TSQR construction and comparisons with Gram-Schmidt:
[Demmel, Grigori, Hoemmen and Langou](https://arxiv.org/abs/0806.2159).

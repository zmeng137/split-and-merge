# Strong scaling and communication campaign

Strong scaling and communication behavior are the primary performance questions.
Numerical correctness remains a gate. The initial single-node campaign is complete;
the MPI attribution and multi-node campaign below have not yet been run.

## Fixed work and primary metrics

Freeze the existing 30-panel subset and its input hashes. For each matrix and
method, report T(p), S(p)=T(1)/T(p), efficiency S(p)/p, and the gain from each
doubling of p. Keep each method's own one-rank reference. Also retain absolute
time and comparison with ScaLAPACK: a slower serial implementation can have
better strong scaling without being the faster parallel implementation.

Publish per-matrix curves and groups by width, global aspect ratio, and m/(p*n),
the average local height relative to width. Local row blocks becoming shorter
than n is a relevant boundary for TSQR. For an aggregate, define T(p) as the sum
of fixed-subset panel medians, and separately report the geometric mean of
per-panel speedups. Do not substitute a growing matrix for the fixed matrix
when adding ranks; larger captured matrices form separate strong-scaling series.

The initial postprocessor and plots are retained in
`records/hpc-qr-experiment-20261113/analyze-strong-scaling.ps1` and
`render-figures.ps1`. The present runner covers only 1,2,4,8,16,32 ranks on one
node. Multi-node execution needs the explicit placement controls below before
it can implement this campaign.

## Communication attribution

Keep an uninstrumented timing binary and a separate profiling binary. Use
PMPI interception plus algorithm phase scopes, including communication inside
the installed ScaLAPACK/BLACS library, not just MPI calls written in this suite.
Reuse the interception coverage established by `sam_z7_kernel_bench` as a
starting point, and verify coverage on the standalone executable and linked
libraries. Record unresolved or bypassed MPI entry points as coverage limits.

Required phases:

- Common: input redistribution, output redistribution, allocation/copy overhead.
- ScaLAPACK: workspace queries, PZGEQRF, R extraction/agreement, PZUNGQR.
- MGS2: first/second pass; norm reductions; projection reductions; local
  projections/updates; final R multiplication.
- TSQR: local leaf QR, upward tree communication, QR at each tree level,
  replicated-R broadcast, downward communication, local Q propagation and
  final Q assembly. Record tree level and actual block height.

For each phase and rank, retain wall time, MPI residence time, calls by MPI
operation, communicator size, logical payload bytes, message-size distribution,
and local matrix shape. Collect records outside the timed region. Report the
rank with maximum total time and its own phase partition, plus rank min/median/
max and distributions to reveal imbalance. Preserve phase order; do not add
unrelated maxima or sum rank-seconds and label them wall time.

MPI residence time includes waiting for other ranks and MPI progress. It is
not pure transport time. Collective arguments describe logical payload, not
actual network bytes: the MPI collective algorithm determines wire traffic.
For nonblocking operations, account separately for initiation, completion and
overlap; do not add overlapping intervals as elapsed cost. Avoid adding
barriers inside the algorithm to simplify profiling, since that changes its
communication behavior. Rank arrival skew requires a trace with aligned clocks
or an explicit calibration; a long collective alone cannot identify its cause.

Run clean and instrumented binaries on the same allocation and inputs with
alternating order to quantify instrumentation overhead, especially for short
panels. Use clean measurements for scaling conclusions. A profile whose overhead
changes the ranking is diagnostic evidence only.

## Source-level hypotheses to test

The current full-rank MGS2 implementation makes 6*n-2 blocking Allreduce calls
per factorization: two scaled-norm reductions per column and one batched
trailing projection per nonfinal column, repeated for both passes. That is 766
calls at n=128 and 1534 at n=256, excluding redistribution and validation.
Each rank contributes n*(n-1) complex values across projection reductions and
4*n scalar doubles across norm reductions. These are logical contributions,
not network-volume measurements. Test whether latency dominates once local
work becomes small or crosses a node boundary.

The current TSQR uses a binary tree of depth ceil(log2(p)); at p=32 it has five
upward and five downward levels on the longest path, plus an R broadcast.
Each tree edge sends an R-height header and at most n*n complex values upward,
and at most n*n complex values downward. The implementation sends dense blocks,
including triangular zeros. When blocks are full height, each merge performs
a dense QR of a 2*n by n matrix. Fewer communication rounds therefore do not
guarantee a lower total time: tree QR and explicit-Q work may dominate.

ScaLAPACK uses the installed KML implementation. Measure its actual MPI behavior;
do not infer its internals from a Netlib routine name. The retained
`vendor-notices.json` records KML fallback notices on synthetic inputs, which
can select a different path from ordinary practical panels.

## Placement experiment

1. Repeat the single-node 1,2,4,8,16,32-rank series with phase attribution.
   Record CPU model, sockets/NUMA topology, affinity and physical rank placement.
2. Hold total ranks fixed, especially p=16 and p=32, and spread them over
   1,2,4 nodes with explicit equal ranks per node. This isolates the effect of
   placement at equal arithmetic work; retain NUMA and memory-bandwidth changes
   as possible contributors, not just network latency.
3. Run a fixed-ranks-per-node strong-scaling series, initially 16 ranks/node
   over 1,2,4 nodes (p=16,32,64), subject to the allocation. Retain p=1 from
   matching hardware for full efficiency and also report speedup relative to
   the 16-rank starting point with that normalization stated.
4. For ScaLAPACK, separate the current near-square process-grid policy from a
   grid-shape sensitivity study. Save nprow, npcol, tile size, row/column
   ownership and empty local extents. Changing grid with p is part of the
   policy, and can change both work distribution and communication.

Record processor names and rank bindings from every rank, and verify the
requested mapping before timing. Keep one numerical thread per rank and
avoid oversubscription. Run multiple repetitions with rotated rank-count order
and repeat on another allocation; the initial five repeats on one allocation
only describe that run's variation.

## Integration relevance and decision

Retain complete-contract timing (2-D input to explicit 2-D Q plus replicated R).
Add a row-distributed core experiment with conversion outside the timer to
isolate algorithm behavior; label it as requiring a different input layout.
Then benchmark a Q-only contract because SAM discards R here. These are
separate experiments, not permission to subtract a guessed R cost or conversion
time from an existing measurement.

Prioritize the largest panels and the intended production node range. Require
passing numerical checks, repeatable absolute gains, an understood scaling
limit, and a layout strategy before proposing SAM integration. If the small
chi256 panels saturate before multi-node use, capture larger practical panels
and rerun the same fixed-input protocol. Do not extrapolate their behavior from
synthetic tall-skinny matrices alone.

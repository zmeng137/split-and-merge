# Saved-MPS measurement inputs

The frozen v16 replay selects `all-sites`: Sx/Sy/Sz on every site and all nine
ordered component correlators on every (i,j), including i=j. At 54 sites this
means 26406 spin values, plus NORM and four legacy amplitudes: 26411 entries.
It retains 10000 shots, seed 20260916 and the prior N16/R128/T16 resource plan.
This is a new workload baseline; do not compare its total time directly with
the historical 26-entry run. The generic generator retains `legacy-v82` as an
explicit compatibility preset. Operators are spin-1/2 (Pauli/2); diagonal
mixed correlators may be imaginary, and their mathematical order is preserved.

Automatic fixed measurement uses a bounded shared-prefix query graph when the
backend can fuse closures and valid right environments are available. Aliased
spin products reuse a scalar; unfinished prefixes retain matrices only while
descendants need them. Closed siblings share panels and virtual-index dot
products. A scalar result does not allocate its own chi-squared output matrix.
Graph metadata, retained parent boundaries and backend result metadata count
against live memory admission. Explicit fixed batch sizes bound ready waves
while retaining shared computation when supported; very long graphs can require
more metadata than the basic executor and fail admission safely. Fixed
measurements and sampling still run sequentially.
No cross-phase first-block probability cache or independent rank split is
introduced in v16. Profiler includes graph nodes/aliases, local_dot_batches,
fixed completion counts and per-stage rank timing summaries.

The campaign accepts exactly one final checkpoint under the source run's checkpoints directory:
- FINAL.samdpc2: legacy SAMDPC2, optionally accompanied by its existing SAMCIDX1 integrity sidecar.
- FINAL.native/: SAMNCP1 directory containing manifest.json, COMPLETE.json, and rank-N.bin files.

SAMNCP1 carries per-chunk SHA256 hashes produced during native checkpoint writing. The benchmark checks bounded metadata, restores via RecoverNativeCheckpointV1, and never builds a legacy integrity sidecar. Passing an explicit legacy sidecar for native input is an error. Each chunk has one reader/verifier; bounded routing installs the target shards even when the target world size differs. Results identify SAMNCP1, manifest SHA, per-chunk integrity, and rank-local read/SHA/mapping/routing counters. Provisional tensors cannot escape until all chunk digests and target coverage agree. Progress distinguishes metadata, read/route, and verified payload.

Legacy requests run parallel mode once with 10000 conditional Born samples, in
addition to the original 26 NORM/amplitude/VEV/correlator entries. Explicit
`--shots 0` requests fixed measurements only. Batch size defaults to automatic
live-memory admission. This tool does not modify checkpoint sources or upgrade
an old producer binary. Existing SAMDPC2 files remain readable; reuse a verified
existing integrity sidecar rather than rebuilding it.

After authenticated recovery, a valid generation-bound norm observation or
matching normalization transaction can supply the NORM result. Its recorded
value is used (including pre-normalization norm times scale squared); norm=1
is never inferred from storage or gauge labels. Missing usable evidence keeps
the general-MPS norm contraction. norm_source and contracted_query_ids identify
this distinction. No gauge, QR or SVD preparation is performed.

Final checkpoint production already writes the applied normalization record
and generation-bound norm evidence. `recovery-rank-N.json` now also records
`normalization.source`, `generation`, `norm2` and `checkpoint_evidence_reused`
after payload recovery. This makes norm reuse visible without rescanning the
MPS; missing evidence is recorded with a null norm until contraction completes.

Native chunk ownership is recorded for the writer's layout. Recovery verifies
each chunk at its designated reader and routes data into the target layout;
it does not require each target rank to reread every source chunk.

Local correctness checks: test_probe, test_campaign, test_suite, integration_native (independent Python encoding and dense oracle), and integration --indexed (legacy compatibility). They are developer checks, not part of production execution.

The v8 numerical path uses distributed PZGEMM for fixed observables, amplitudes,
right environments and Born sampling. It borrows the evolution code's native
ScaLAPACK sessions, tensor redistribution and BLAS/OpenMP thread policy.
Physical panels and MPI routing frames follow actual geometry and live memory;
there is no fixed network, chi or process-count configuration. Intermediate
native tensors move directly to the following multiplication layout. Boundaries
are retained across physical panels, and communication counters distinguish
explicit routed bytes/frames from unobserved library-internal PBLAS traffic.

Each rank flushes numerical stage entry/exit and throttled panel/kernel progress
to numerical-rank-N-repeat-mode.jsonl. Completed fixed queries and right
environments have separate JSON summaries, available before sampling finishes.
Every completed fixed query additionally flushes its original request ID, raw
value and elapsed time to completed-queries-rank-N-repeat-mode.jsonl; this uses
the existing scalar completion boundary without extra MPI or breaking batching.
Fixed summaries persist all values immediately. Fixed-only requests may prepare
shared right environments when useful; they mark sampling NOT_REQUESTED.
Configured library threads and observed packing threads are separate evidence.
The cgroup memory peak remains NOT_VERIFIED when unavailable; RSS is not proof
of node memory safety.

The v27 replay config has two independently selectable frozen cases. `full`
preserves the v24 request exactly (26411 entries, including NORM and four
amplitude probes, plus 10000 Born shots). `sampling` requests 500000
shots and normalization evidence only. Verified checkpoint normalization is
reused; an unknown norm is computed through the existing numerical path.
No physical observables or amplitude probes are inserted into sampling-only.
Environment preparation, fixed work and sampling retain separate timers.

Pass `--case full|sampling` to `replay.py prepare-submit`; the fourth
optional argument of `start-replay.sh` forwards the same selector. Each run
uses its own package/run directory, state and controller logs. The prepared
request must match the selected frozen request exactly before submission.
Create a separate extracted or copied package directory for each case; the
case selector itself does not create a new run directory. Reusing a directory
with existing state is rejected to preserve its previous results.
`watch` and `collect` operate on that run directory and its recorded case.
Automatic batching, live memory limits and streamed sample output apply to all
cases; 500000 shots does not imply keeping all probability panels in memory.
Runtime scaling and absence of regression require matched target measurements;
the case labels and source-level work estimates are not performance evidence.

Large all-site requests opt in with `result_storage: "shared-rank0"`. Rank 0
retains the complete fixed values, original query-ID mapping, completed-query
JSONL and streamed sample file. Other ranks still run every completion callback
and its finite/norm checks, but their fixed and final summaries contain only
`value_count`, a deterministic FNV-1a fingerprint of the ordered raw values,
and references to the corresponding rank-0 summary, together with their normal
timing, numerical, transport, thread, memory and recovery evidence. A bounded
rank-0 `fixed-progress-repeat-mode.jsonl` reports completed versus requested
queries at the first completion, every 256 completions, and completion. This
layout does not change query IDs or scientific values, add a collective, or
claim that matching rank fingerprints independently prove numerical correctness.
Requests without `result_storage` retain the legacy per-rank files.
The labeled all-site request itself may exceed the historical 1 MiB JSON cap;
its bounded read limit is `max(1 MiB, memory_bytes_per_rank / 64)`, and the
existing parsed-query admission check still accounts against per-rank memory.

For LingSheng use build.mk with lingsheng.mk: the compiler and numerical library
paths/hashes come from the same explicit config/lingsheng.mk profile as evolution.
run_once.sh performs this build without development numerical tests. The caller
must hold every controller lock sharing build/. A forced source rebuild avoids
stale objects from archive timestamps; linking targets this package's immutable
bin/sam-measure-bench.out, leaving older executable paths unchanged. Rebuilding
the same revision after an executable exists is refused. For local
development the standalone default uses Netlib ScaLAPACK and OpenBLAS.

The development packager requires explicit --revision and --parent-manifest,
records parent SHA256 plus added/changed/removed source files, and excludes all
development tests/integration scripts from the runtime archive.

## v8.3 input reuse and request controls

The default `legacy-v82` preset retains the identical 26-query list (for three
selected sites): NORM, four amplitude entries, nine one-site values and twelve
ordered correlator entries. Duplicate and same-site entries remain in the
request/result, while their shared work may be cached. It is not the complete
nine-correlator family set. `--query-preset all-components --vev-sites 0,27,53
--correlator-pairs 0:27,0:53` explicitly selects all three spin components per
site and all nine ordered pairs per site pair, plus NORM. This separate preset
does not add amplitudes. Both support `--shots` (default 10000); inspect request.json
before submitting if changing the workload. Site IDs come from the checkpoint.

`--batch-size 0` (default) selects a live-memory-admitted fixed-query batch.
An explicit positive value sets its maximum for fixed queries and requests that
sampling batch (or the remaining shots). The automatic sampler leaves space for
prefixes, control/output buffers, distributed panels, GEMM and routing workspaces.
There is no fixed 10000-shot batch cap. 10000 is this delivery's total shot count.

General-MPS sampling consumes physical-major probability panels immediately.
It does not store a batch-by-full-physical-dimension weight table. The initial
block has a shared scalar prefix: calculate one distribution and use sorted
counter-RNG thresholds to draw the whole batch. Later prefixes are normalized by
the chosen raw probability, so the cached right environment gives total mass one.
The first total mass reuses the authenticated NORM observation or the fixed-query
NORM just computed; otherwise right contraction supplies it. No extra full first
block contraction is performed when NORM is already available. Finite, negative,
Hermitian and total-mass consistency checks are fused into probability consumption.
This does not transform the MPS gauge or copy the MPS per sample.

Selected prefix updates group rows by their chosen physical outcome. Each group
imports its slice once and multiplies only matching rows. The terminal block does
not compute an unused next prefix. First and NEXT tiles for right environments,
conditional weights and selected products also use the evolution tile planner.

The production driver writes root-only `samples-0-parallel.bits`, one bitstring
per line, in request `site_ids` order, flushing each completed batch. Result JSON
contains count, file, format and a streaming FNV64 fingerprint, with an empty
`samples` array; this non-cryptographic fingerprint is sequence evidence, not an
integrity authentication mechanism. `sampling-progress-0-parallel.json` records
completed/requested shots. Incomplete or failed runs must not be treated as a
complete sample set. The compatibility API can still retain bitstrings; an
already right-canonical snapshot or a backend without streaming support retains
the existing table sampler. The recovered-MPS production path uses streaming.

A bounded invocation-local prefix cache reuses completed owner boundaries across
query batches. It includes cache leases in workspace reporting, and a full cache
falls back to normal contraction. Source panels paired by a high-bit XOR reuse
both directions, and single-left-boundary expectation-only panels import directly
into the following Gram GEMM layout. Producer/consumer tiles use evolution's
SelectRuntimeMatrixTile. Routing frame bounds use actual active producers;
zero-source ranks remain receivers. General ScaLAPACK callers retain ordinary
finite checks; only measurement's private adapter certifies input checks fused
into complete packing, and every GEMM output is still checked collectively.

Profiler adds gemm_shape (m,n,k), gemm_grid, gemm_tiles (A,B,C), paired-panel reuse,
prefix cache counters, and preparation/protocol/finite/library timers. These
GEMM timers are children of kernel_seconds, not additive peer stages. Library
time includes unobserved internal PBLAS communication. Progress on a paired
panel is a monotonic count, not the physical index. No extra profiler MPI calls.

The v16 `replay.py collect` command includes the full `.bits` sample file,
scientific results and profiler within explicit file/total byte bounds. It
reports skipped files and excludes the MPS payload. The older generic
`collect.py` has a separate bounded policy. There are no
production dense oracles, reconstruction tests, microbenchmarks or sample rereads.
Large-machine wall time and actual cgroup peak must be measured in the submitted
job; local small-system correctness does not establish a performance speedup.

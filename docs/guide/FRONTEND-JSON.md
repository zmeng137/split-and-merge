# Frontend JSON: Execution Mode and In-Progress Status

Scientific input continues to use `sam.job.v2`. The frontend dropdown writes "Parallel" as
`execution.regroup_mode="parallel"` and "Serial" as
`execution.regroup_mode="serial_incremental_qr"`. When unset, parallel is kept.
This selects the execution chain; MPI/threads/nodes are still planned by backend resource planning and are not filled in by the browser.

```json
{
  "execution": {
    "regroup_mode": "serial_incremental_qr",
    "retention": {"kind": "bond-dimension", "maximum_bond_dimension": 256},
    "performance_profile": {"enabled": true}
  }
}
```

The above is the execution field within a complete circuit JSON. Complete submittable samples are
[parallel](../../examples/circuit/circuit.json) and [serial](../../examples/circuit/circuit-serial.json).
The submitter keeps performance recording and each path's existing animation progress output. The optional `performance_profile.interval_capacity`
controls per-process recording capacity, default 2 million entries; the value is frozen at planning time and must not be enlarged at runtime.
The backend's unified CLI and override rules are in [PROFILING.md](PROFILING.md).
Serial mode only supports a product initial state and a fixed bond dimension; when using the experiment source,
you must explicitly set `experiment.numerics.trunc_tol=0`, and its chi_max produces the fixed-rank policy.
A non-zero tolerance is not silently ignored. Torus `sam.swap_ising.v1` keeps using the existing swap method
and does not accept these two Sycamore execution mode fields.

The frontend can read the options and defaults before preparing a task, without connecting to the scheduler:

```sh
sam-submit --capabilities
```

The `sam.frontend_capabilities.v1` response provides `mode_field/default_mode/modes`,
with each option carrying `value/label`. Actual input is still checked by native scientific planning and resource matching.
`animation.scope="block_operations"` and `animation.gate_list_required=false`
indicate that the block-level animation below does not require a complete gate list.

## Torus routing selection

Torus uses `sam.swap_ising.v1`; its mode selection is separate from the circuit execution modes above.
The frontend adds a "User partitions / Free routing" choice and generates the scientific input according to these rules:

| Frontend choice | Scientific fields sent |
|---|---|
| User partitions | Keep the original two `partitions`, omit `routing` |
| Free routing | Omit `partitions`, send `"routing": {"mode": "auto_pairs"}` |

Do not send unused partitions as an empty array or `null`; both fields present at once is still an error.
Model, initial state, time steps and numerical parameters follow the original contract; rows and columns are each at least 3.
The frontend does not need to generate internal partitions, nor specify N/R/T, process grid, tile or storage layout.
Ordinary free routing does not add `extraction`, which belongs to the separate CAMPS experimental feature.
The existing `modes` in `--capabilities` above describe circuit execution modes and cannot be used directly as Torus routing options.
Full input, output and admission boundaries are in the [Torus contract](TORUS-ISING.md).

## Minimal input for block-level animation

Animation of P/Q blocks, QR/LQ, SVD, merges, redistribution and "this block is applying the circuit"
**does not require a gate list** and must not be blocked because the preparation stage has no `resolved_circuit.json`.
The preparation stage provides verified site IDs/coordinates/topology, the ordered site set of each block and site_order,
and the scientific-plan's compiled_schedule; the run stage uses the real events and layer-completion records below.
Temporary block mappings are supplied by site_ids known from the plan and events; when missing, only the stage is shown, and blocks must not be guessed from matrix sizes.
Parallel blocks may finish independently; do not wait for all ranks to finish before updating the view.

Per-physical-gate names, parameters, control/target qubits and exact gate highlighting are optional enhancements, which are what need
the resolved circuit and execution mapping. One apply may execute several fused gates in a batch, and site_ids
may represent a whole block, so it must not be passed off as the start/end of a single gate. SAM's science-plan.operations
is a list of resource shapes, not a complete execution timeline; the existing gate list is still published in the final stage6 result.
If reading that result, the single-qubit/two-qubit sublayers of resolved_circuit cannot be used directly as execution layers; they should be aligned via
lowering_receipt's transport_layer_index with the dynamic plan's compiled_schedule.layers[].layer_ordinal.

Torus uses the operations and before/after layouts in sam.swap_program.v1, together with
the ordinal in operations.jsonl; no Circuit gate list needs to be added. Torus column reordering is a change of representation
and must not be drawn as extra physical SWAP gates. Files for ordinary users to download are described in [RESULT-FILES.md](RESULT-FILES.md).

## Progress JSON

Use the unified cluster entry point on an existing attempt; this operation does not submit or rerun jobs:

```sh
sam-submit --cluster compute-a --progress /absolute/attempt
sam-submit --cluster compute-a --progress /absolute/attempt --cursor cursor.json
sam-submit --cluster compute-a --progress /absolute/attempt --cursor cursor.json --rank-offset 256
```

The response is a single `sam.frontend_progress.v1` JSON object. A browser backend can use it directly as
the HTTP response body; with SSE/WebSocket, push `events` one by one and save the returned
`cursor` object as the cursor for the next request. A Python backend can call
`sam_submit.progress.snapshot(attempt, cursor)` directly. This repository provides the JSON adapter and CLI;
it does not create a web service or open a listening port; the server must first choose a trusted attempt path according to user permissions.

| Field | Meaning |
|---|---|
| identity | Attempt ID, path binding digest and known scheduler job ID; cursors cannot be mixed |
| regroup_mode | The parallel or serial_incremental_qr actually submitted for this task |
| current | The last active decomposition or operation observed on the representative rank; null if none observed |
| ranks | For each rank read: last event, file age and whether it came from an old sampled log |
| events | Start/end/failure events after this cursor, grouped by rank and ordered within each group |
| cursor | The complete cursor object for the next query, not the whole response |
| rank_page | This page's offset, total rank count and next_offset; for larger jobs, read later pages by next_offset |
| completed_layer | The last complete layer scalar; absence does not mean layer 0 |
| observed_status / result_receipt | Original backend status and result receipt; not a substitute for scientific acceptance |
| incomplete_history | History is incomplete because of a bounded log tail or rank cap; resync |
| phase_percent | Always null; the underlying code has no internal QR/SVD iteration percentage |

Each `sam.frontend_event.v1` contains `rank/sequence/monotonic_ns`, `operation`
and `phase`. `operation` contains the rank-unique instance, kind, layer, local ordinal,
block, input/output matrix shapes, MPI group, threads and storage grid; center QR/LQ also contains
`center_from/center_to`. The actual SVD core size, grid and rank count are given separately when available as
`actual_core_*`; storage_grid must not be taken as the compute grid of the transposed QR or the core SVD.
`phase.kind` is qr / svd / back_transform / operation, `detail` keeps the specific stage name,
and `status` is running / completed / failed. Nanosecond times and sequence numbers are decimal strings,
to avoid JavaScript 53-bit integer truncation.
`active_factor_stages` keeps the coarse-grained nested stack state; when an inner QR step ends while the outer QR/LQ
is still active, the outer stage continues to be shown. center_from/center_to are zero-based block indices.

The new `operation.layer_ordinal` is the zero-based Circuit execution layer that is unified across serial and parallel:
it corresponds to the dynamic plan's compiled_schedule.layers[].layer_ordinal, and after that layer completes, completed_layer_count equals
layer_ordinal+1. The field is captured at the common execution-layer boundary, and nested operations keep the same layer number.
The compiled_schedule of old fixed-block plans is a partition object and does not contain this layers array.
The old `operation.layer` keeps its original value for compatibility and is not given a unified interpretation. Initialization, standalone measurement, Torus
and old records whose layer cannot be determined return null; old raw events may also lack the field. The adapter does not guess the layer from
mode, raw layer or gate ID, and null must not be treated as layer 0.
Not every layer produces decomposition boundary events; e.g. the serial path may report QR/SVD only when switching blocks.
Whether a layer is complete is determined by sam.layer_scalars.v1.completed_layer_count; a lack of decomposition events must not be taken as not executed.

x86 parallel follows the same contract. When `phase.kind="operation"`, `operation.kind`
distinguishes split (whole decomposition), merge, apply (local gate application), apply_panels
(sharded application and transfer), apply_worker_dispatch_join (worker dispatch until the existing join),
and apply_cross_block_occurrence (cross-block application and commit). The last two include waiting or commit protocols
and should not be labeled pure compute time; workers do not write events internally, and the main thread records at the dispatch and join boundaries.
Several blocks may finish asynchronously; do not wait for all ranks to finish before updating completed blocks.

Parallel events may contain `operation.site_ids` (participating physical site IDs) and `source_block`;
when a temporary block ID exceeds the JavaScript safe integer range it is a decimal string, and the frontend should treat it as an opaque ID.
In the optional `phase.execution` object, `matrix_shape/process_grid/tile` are two-element arrays,
and `ranks/kernel` are the actual kernel's process count and name; it takes precedence over the operation's storage grid.
Small-core SVD is recorded only by the rank that actually executes it, shown as a 1×1 grid with 1 process.
Unknown shapes, threads or owner counts in coarse-grained operations stay 0, and execution resources must not be invented from them.
A split's `output_shape` is the shape of the returned left factor; a merge's input shape refers to the left operand,
and its output shape refers to the merged matrix; the exact semantics are supplemented by `operation.detail`.

The adapter keeps not-yet-finished parent operations within a bounded same-rank event history; after a child step ends it can still show
the split or a worker waiting on join. When the parent start event has left the log tail, its state is not guessed.
The accumulated time of `current` here is only updated up to the moment of that rank's latest record and does not represent a backend heartbeat.

## Sampling, completion and deployment boundaries

Enable performance_profile at launch and point `SAM_LIVE_PROBE_ROOT` to a newly created
shared log directory. The unified Donau circuit backend already has this path, and the x86 circuit backend now enables it too.
Key QR/SVD/back-multiplication and the parallel operation boundaries above are written to each rank's `.progress.jsonl` and flushed immediately;
the original `.live.jsonl` keeps its 30-second rate-limited detailed diagnostics. When reading an old install the interface can fall back to
`.live.jsonl`, in which case `sampled=true` and it cannot be guaranteed that every substage has a record.

Events are triggered by the actual entry/exit of numerical calls; running during a long library call means "entered,
not yet returned"; internal iteration percentages are not fabricated, and the absence of new events is not judged as a hang.
At most 64 events are returned per rank per call, at most 256 ranks are read, and only the last 256 KiB of each file is read.
Beyond the rank page cap, query the remaining ranks by rank_page.next_offset; the cursor keeps the progress of earlier pages.
Exceeding the visible history is explicitly marked incomplete_history. End boundaries are rank-local
and must not be taken as whole-job completion; do not compare or subtract monotonic_ns across nodes.
Kernel completion only means that call and the status checks it contains have returned. After small-core SVD there are still redistribution and
caller checks; the final failure status of the outer split must be kept, and substage success must not replace acceptance of the whole operation.

operation.instance is a rank-unique identifier; the original ordinal is a local number for the corresponding kind,
not the contiguous global numbering of the attached Torus program.json. When wiring up animation, mark calls with
`identity + rank + operation.instance` and locate blocks and layers using your own circuit plan.
The unified layer_ordinal is only for Circuit; the raw layer cannot be used directly as a Trotter round. The 73 Torus operations in the attachment must not be
applied to Sycamore tasks; full-chain layout animation is still adapted from the circuit plan/topology, and partitions are not guessed from matrix sizes.

The interface only reads logs and receipts; it does not modify numerical execution order, MPI synchronization or truncation criteria.
Failed log writes are still recorded as diagnostic errors and do not change scientific control flow. Old installs and prepared tasks keep
using their frozen programs; before installing a new version you must rebuild, qualify and generate a new install receipt.

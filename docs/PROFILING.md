# Profiling and live animation events

The supplied circuit (parallel and serial) and Torus submitters keep profiling
enabled to preserve the existing progress and diagnostic streams.
Scientific measurements, truncation and final MPS output are separate controls.
Profiling does not report progress inside a blocking numerical-library call.
The native circuit path (including x86 serial), Torus and x86 parallel expose
detailed QR/LQ, SVD and back-transform boundaries. The x86 parallel path also
emits split, merge and gate-application boundaries through the existing
`sam.frontend_event.v1` contract. Frontends must use the events actually emitted,
not invent fine-grained progress between two observed boundaries.

Parallel operation events use `phase.kind="operation"`; `operation.kind`
identifies `split`, `merge`, `apply`, `apply_panels`,
`apply_worker_dispatch_join` or `apply_cross_block_occurrence`. Worker events
span dispatch through the existing join, including any wait; panel and
cross-block events include their existing transfer/commit protocol. They are
not pure arithmetic timings. The main thread writes these records; no extra
MPI synchronization or worker-thread recorder calls are introduced.

Optional `operation.site_ids` identifies the participating physical sites.
`phase.execution` supplies actual matrix shape, grid, tile, ranks and kernel
when known; a rank-zero small-core SVD is reported as 1 rank on a 1x1 grid.
Unknown coarse-operation metadata remains zero. A completed kernel boundary
means that call and its included status checks returned, not that the whole
split or job was accepted: in particular, small-core SVD completion precedes
redistribution and caller validation. Keep the parent operation's final status.
All boundaries are rank-local; never synchronize their display by assuming
that all blocks finish together. See [FRONTEND-JSON.md](FRONTEND-JSON.md).

Both x86 and LingSheng accept the same planning flags for both algorithms:

```sh
sam.out science-plan --job JOB --output SCIENCE
sam.out plan --job JOB --deployment DEPLOYMENT --scientific-plan SCIENCE \
  --output PLAN --performance-profile --performance-profile-capacity 2000000
# Launch with the MPI geometry admitted in PLAN.resources:
sam.out run --plan PLAN --thread-api BACKEND_API --performance-profile-root PROFILE
```

`PROFILE` must be a fresh existing directory. Direct integrations that need
live factor-stage events must also configure `SAM_LIVE_PROBE_ROOT`; the supplied
launchers retain their existing observer policy. The CLI enable flag takes
precedence over `execution.performance_profile.enabled=false` and writes the
effective choice into the generated circuit companion. Without the flag, the
job's enable setting remains supported. Direct calls may still disable profiling.

The default capacity is **2,000,000 interval records per rank**. An explicit
capacity is an integer from 1 to 8,000,000 and requires profiling to be enabled.
Circuit JSON may set `execution.performance_profile.interval_capacity`;
deployment JSON may set `budget.performance_profile_interval_capacity`.
Selection order is CLI capacity, job capacity, deployment capacity,
`SAM_PROFILE_INTERVAL_CAPACITY` at planning time, then the default. Conflicting
job/deployment capacities are rejected unless the CLI explicitly overrides them.

The selected value is frozen in the plan/companion. Memory estimation covers
record storage, analysis, counters and publication buffers using that value;
reducing capacity does not remove fixed publication/counter overhead. Planning
rejects insufficient memory. Runtime uses the frozen capacity and rejects a
conflicting `SAM_PROFILE_INTERVAL_CAPACITY` before allocating the recorder, then
checks the value against the authenticated job/plan before numerical work.
Do not change the environment to resize an already prepared run: re-plan it.

Legacy capacity-less plans retain their previous maximum-capacity admission
and environment/default runtime behavior. New plans do not silently inherit
that maximum. Capacity is a bounded diagnostic buffer, not a promise that every
interval of an arbitrarily long run fits; retain overflow/incomplete-profile
indicators when presenting diagnostic results.

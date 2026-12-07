# Formal swap memory planning

New formal swap resource requests explicitly serialize
`native_resident_memory.memory_admission_policy = "node-total-v1"`.
The policy requires native memory version 2 and
`storage_grid_policy = "owner-or-row-v1"`. Unknown values, non-string values,
and explicitly empty values are rejected. An omitted field preserves the legacy
rank-and-node policy and its canonical serialization. The C++ default is empty.
Sycamore builders do not enable this policy. Full saved swap plan
validation replays the policy recorded in the resource request.

Admission keeps the configured node memory capacity and existing headroom.
All rank contributions are included in checked node sums. The serialized
`rank_memory_ceiling` equals `node_memory_ceiling` under `node-total-v1`: it is
a redundant compatibility bound, not a per-rank quota or reservation.
`rank_peak_bytes` remains an estimate vector. The required positive
`budget.rank_memory_bytes` is compatibility input; changing it does not change
admission, geometry, finite-tile closure, or modeled peaks in this mode.

The finite-tile tensor envelope, phase coexistence, replicated common memory,
exclusive workspace maximum, moment/cache guards, solver bounds, node sums,
owner conflicts and selected profile N/R/T floors remain unchanged. No live
memory, cgroup, CPU availability or affinity admission is introduced. Actual
allocation, descriptor, overflow, solver, MPI and I/O errors still propagate.

Optional `budget.performance_profile_enabled=true` admits the shared profiler's
record storage, analysis and publication envelope on every rank. Omission/false
preserves plans without profiling. `plan --performance-profile` sets this flag;
the supplied Torus submitters request it because they enable runtime profiling.
A profiled run rejects a plan without this admission before numerical setup.
The shared pre-MPI profiler initialization still precedes that runtime check.
New plans freeze `budget.performance_profile_interval_capacity` (default 2M,
configurable through `--performance-profile-capacity`, maximum 8M). Admission
uses this capacity independently of the available budget. Legacy capacity-less
plans retain the previous supported-maximum envelope. Runtime rejects a capacity
that differs from the frozen plan; actual RSS and cgroup peaks remain unmeasured.
See [PROFILING.md](../guide/PROFILING.md) for the shared circuit/Torus interface.

Formal swap uses the direct structural reader and accounting runtime. Do not
route node-total plans through legacy consumers that interpret the rank ceiling
as a process quota. The direct reader recognizes the explicit policy through
the shared strict decoder without recompiling or replanning the saved job.
The scheduler adapter must request one replica per node and reserve the planned
full node CPU/memory envelope separately from MPI R=N×D and T; it must not derive
an equal-share request from the compatibility rank budget. Actual mapping/binding is recorded in target runs; scheduler cgroup enforcement
and measured memory peaks remain NOT_VERIFIED.

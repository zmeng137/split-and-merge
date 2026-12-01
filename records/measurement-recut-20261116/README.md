# Parallel moments and sector-streamed recut

This change builds on PR #39 (`acd1931a6e94873a19550295c4c544d23798471f`).
The 15 changed production files match the completed target-platform qualification
2143708 byte for byte; `qualification-summary.json` binds them to the retained
source manifest and executable. Raw job logs and state files remain outside Git.

## Behavior and controls

NORM, Mz and Mz² share contraction intermediates and the known canonical prefix.
Streamed routing maps independent coordinates with rank-local threads. Adjacent
contractions reuse environments, including compatible output layouts, to avoid
unnecessary world redistribution. Optional same-node teams share input panels
and distribute output columns, using otherwise idle ranks. MPI collectives stay
outside threaded coordinate mapping. Statistics distinguish selected workers
from ranks that actually issued GEMM/PZGEMM.

The existing measurement controls retain their defaults:

- `measurement_reuse_environment`: `true`.
- `measurement_parallel_route_mapping`: `true`.
- `measurement_max_team_ranks`: `1`; use a larger value to opt into output teams.
  `measurement_max_workers` still caps all workers across groups and lanes.

Recut constructs one natural-charge sector at a time, routes it directly into
the final cut/grouped-column layout, and releases that sector before constructing
the next. This removes simultaneous complete merged and repartitioned tensors.
The target is private until uniqueness, coverage and collective error checks
finish. `SAM_ZN_MERGE_CUT_STREAMING=1` is the default; `0` selects the legacy path
for A/B validation. `SAM_ZN_MERGE_CUT_HANDOFF` is the separate existing layout
handoff control. SVD selection and truncation rules are unchanged.

## Validation and observed performance

| Evidence | Result | Scope |
| --- | --- | --- |
| 2142660, same saved χ4096 state, mapping ABBA, 28 nodes / R448 T32 | Measurement 60.194578659 → 38.884491356 s (35.40% less); 448 compute ranks in both | Printed moments identical; reference error ≤ 3.6793e-13. Restore time excluded. |
| 2143019, representative-width product state, output-team ABBA | Team 3: 0.85741990 → 0.69167209 s (19.33% less); first three blocks 2 → 6 compute ranks | Last block remains 2 ranks. This is not a late entangled χ8192 trajectory. |
| Same output-team qualification | Team 4: 0.84710250 → 0.74188950 s (12.42% less); first three blocks 2 → 8 compute ranks | Last block remains 2 ranks; moments agree. |
| 2143708, native recut R4 T8 and R8 T4 | Each configuration passed 78 recut, 9 grouped-column and 9 error cases | Completed target-platform qualification on the exact production sources in this change. |
| 2143708, full small trajectories and restored-state A/B | Fresh state distance 2.053440373766792e-15; restored 0; independent dense state distance ≤ 1.1986160356422285e-14 | Rechecked with the corrected verifier, which rejects non-finite comparisons. |

These measurements exercise different changes and workloads; their speedups
must not be multiplied. Very short small-double tests did not show a speedup.

The recut logical allocation ledger changed from 59,170,088 to 45,770,272 bytes
and from 32,130,408 to 25,390,000 bytes in two native cases. These are tracked
allocation values, **not OS/node peak RSS**. They do not prove χ4096 step 2 fits
196 nodes × 440 GiB: downstream SVD storage can still dominate.

The χ2048 two-step job 2144143 was last observed queued. It has no confirmed
runtime, physical peak-memory or second-step correctness result in this record.
Monitoring was stopped at the user's request; this publication does not resume it.

## Reproducing portable controls

Run `python3 circuit/tools/sam_zn_validation/portable.py --jobs 4` in the canonical
checkout. After `python3 source_tree.py circuit`, the corresponding assembled
runner is `build/circuit-source/tools/sam_zn_validation/portable.py`.
Both include the independent complex long-double moment oracle and exhaustive
same-node team-planning control added here. Target-platform MPI qualification
and full Gitea build CI remain distinct from these portable controls.

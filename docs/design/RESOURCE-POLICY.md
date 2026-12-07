# Provisional Resource Planning and Freeze Boundaries

## Frontend resource estimate for circuit serial mode

The `resource_estimate` output by `sam.out science-plan` now distinguishes
`execution.regroup_mode=serial_incremental_qr`. The frontend still supplies the scientific input, and the backend reads:

| Field | Meaning |
| --- | --- |
| `estimated_memory_bytes` | Provisional memory estimate for the whole task, in bytes; not a per-process allowance or a measured peak |
| `reference_peak_svd_cores` | MPI × threads of the largest single SVD among those executed sequentially; blocks are not summed |
| `reference_peak_factor_cores` | Historical area-tier reference for full parent-matrix QR/LQ/SVD, so that a large parent matrix is not ignored by looking only at the small core |
| `reference_total_cores` | Reference whole-job core count from a colleague's serial configuration, and its extrapolation, covering at least the parent-matrix reference; not an approved scheduler request |
| `reference_threads_per_rank` | The thread count of 16 from the Lingsheng reference above; must not be taken as the actual x86 thread count |
| `memory_components`, `basis` | Memory composition, reference source, extrapolation status and uncounted parts; when a value is `null` the reason must be shown and it must not be treated as 0 |

Memory is estimated from the actual partitions and transition matrices, including source blocks, subdivided blocks, merge output and center moves.
For example, in `2|3|4 → 234 → 23|4`, the full physical dimension of the intermediate `234` and the parent matrix decomposed afterwards are both counted;
it cannot be estimated from just the final `23|4` or χ². Taking the maximum storage P over all source/target/subdivided layouts,
and the sum C of the bond square matrices at both ends of each layout, it gives `9P + 2C + max(operation temporaries)`:
source data plus four working copies each of source/subdivision, covering center QR/LQ, connection matrices and coexistence of old/new data.
Complex double precision is 16 bytes; decomposition temporaries are `16*(4mn+4min(m,n)^2)`,
and merges `16*(mk+kn+mn)`. This is a platform-independent conservative estimate; grid padding, library-queried workspace,
MPI/allocator and measurement overhead must still be admitted by the full lifecycle computation of the later native `plan`.

When the SVD core is 4096/8192/16384, the colleague's resource table is followed:
1/16/32 MPI with 16 threads per process, and whole-job references of 32/64/128 MPI respectively.
Intermediate sizes round up to the next tier. Below 4096, the whole-job MPI reference is scaled by area and rounded up to a power of two,
at least 1 MPI; SVD still references 1 MPI. Above 16384, SVD MPI is extrapolated as
`pow2ceil(32*(k/16384)^2)`, the whole-job reference is four times that, and threads stay at 16.
All of these numbers are only references; existing timings only correspond to the specific Sycamore53 input in the resource table.
Other blocks, extrapolated sizes and this round's code have not gained new performance measurements from this; extrapolations are explicitly marked
`EXTRAPOLATED_NOT_BENCHMARKED`. When the parent matrix exceeds the existing reference range, the whole-job core count returns `null`.

Resource display is separate from actual execution: x86 is currently still **1N, 8R, 1T**; the Lingsheng reference numbers cannot be written back directly into
the x86 launch configuration. The N/R/T and memory caps actually needed for submission are read from `PLAN.resources`, and all
CPU, matrix dimension, integer overflow and node/process memory checks continue to run. Estimation rules for parallel circuits and Torus are unchanged.
The serial report adds mode, center operations and subdivided layouts; old serial scientific reports must be regenerated before being paired with planning; already-run tasks are unaffected.

## Current swap and Sycamore policy

The x86 backend is first fixed at 1N 8R 1T; Torus uses an explicit `shared_world` to place logical tensors in the same process group, storage leases are still counted separately in total memory, and gates execute sequentially within the group. This configuration does not change the Lingsheng default policy or the underlying QR/process selection implementation. Users choose the backend through the [cluster entry point](../guide/CLUSTERS.md).

Torus uses the [swap memory policy](SWAP-MEMORY-POLICY.md), keeping a node memory safety margin, full tensor and decomposition lifecycles, and communication and workspace constraints. Storage owners and numerical compute groups are derived separately; the actual matrix shapes of GEMM, QR, core SVD and back-multiplication determine the compute configuration, avoiding an overly fine compute grid cut for the next output layout. Wide matrices recover the needed factors via QR of the conjugate transpose.

The shared planner of x86 and Lingsheng no longer rejects SVD/GEMM requests by matrix aspect ratio. `budget.max_aspect_ratio` in old deployment JSON keeps its original field and numeric format for compatible reading and writing back, but its value no longer participates in admission; backend generators may keep carrying the old value, and frontend scientific JSON needs no fields added or changed. Checks on positive dimensions, the LP64 dimension cap, integer add/multiply overflow, CPU/process grid, node/process memory, workspace and tensor lifecycles remain in force. What is removed here is an extra admission threshold; QR/LQ/SVD shape routing conditions are unchanged. Source updates only affect new tasks after rebuild and redeployment; frozen running tasks are unchanged.

Sycamore reuses the plan after one certification and writes the valid NEXT layout directly, reducing intermediate full-layout movement. Row/column blocking is in [Sycamore partitions](SYCAMORE-PARTITIONS.md). These policies do not guarantee optimality at all scales; 56-site and target large-Sycamore performance still need actual runs.

The standalone SVD tiers below are historical reference calibration, not the configuration automatically selected by Torus this time or a full task time. The old ring 56-site N128 plan no longer applies to the current swap.

## Current selection

The configuration whose SVD took **4037.36 seconds (67 min 17.36 s)** in a standalone 120000×120000 matrix test is the preferred choice among currently measured candidates; test job ID 1705896:

| Parameter | Current large SVD core configuration |
|---|---:|
| Nodes N | 32 |
| Participating processes R | 128 |
| Threads per process T | 32 |
| Participating processes per node | 4 |
| Process grid | 8×16 |
| tile | 128 |

This selection applies to the tier with area-equivalent size `(113138, 126993]` in the default power-of-two grid policy. The large core of chi3800 is 121600×121600, so it uses this tier. The 67 minutes here is only the timing of a standalone 120000 square SVD and **cannot be taken as a verified time for the full chi3800 computation or its 121600 square SVD**.

The whole job is still 80 nodes, 640 MPI processes, 8 processes per node, T32; MPS owner blocks are still 32/16/16/16 nodes. The target SVD runs on its own 32 nodes, using 4 of the existing 8 processes per node; the remaining processes still belong to the original job. MPS storage, other operator tiers and grids are unchanged. The old policy of explicitly choosing non-power-of-two grids is also unchanged.

## Configuration and memory planning use the same source

The default target tier is defined as `SELECTED_120K_CORE` in `python/sam_auto/resource_policy.py`. `planning.default_svd_core_profiles()` applies this configuration after the power-of-two grid conversion, then passes the same deployment policy to the original C++ resource planner. The C++ planner uses it to compute participating ranks, workspace, MPS resident data, stage lifecycles and node/process peaks, and performs memory admission.

**Overall resource planning is provisional; configuration selection and memory planning will be revised together after further testing.** No configuration above 128 nodes has been run; this is only the boundary of measured evidence, not a maximum node limit in the code, and it does not mean all combinations up to 128 nodes have been validated. Larger scales must still satisfy actual cluster limits, library integer ranges, CPU, grid and memory constraints.

This round keeps the request of 52 GiB per process and 416 GiB per node; the startup MemAvailable threshold is still 420 GiB, and the original memory margin and fast-fail checks are kept. The 400 GiB request of the standalone SVD test was not carried over to the full SAM job. The node CPU request is still 8×(32+1)=264, where each process includes the existing 1 auxiliary CPU budget.

The local native planner estimates a node peak of about 141.363 GiB with a planning cap of 395.2 GiB; **these are estimates; actual peak memory and SAM performance are unverified**. The planning entry point writes `resource-policy-status.json`, noting the provisional status, configuration reference and test boundary.

## Freeze and later revisions

- The current selection is in the root `CURRENT.json`; the source commit and verification results are in `docs/VALIDATION.md`; historical per-file manifests can be recovered from `records/` in the source commit.
- The current native planning check proves the default policy is consistent with the delivered v19.1 experiment, and the MPS layout and memory estimate are consistent; it does not prove remote performance.
- Later tests adjust the same policy module, rerun planning, memory checks and the corresponding cluster tests, and record the new version and hashes; do not just modify R/T in the launch command.
- Historical source and records are kept in Git history. Investigation of the PENDING cause is on hold; this round does not claim to solve the scheduling problem and does not submit new cluster jobs.
- This repository stays within source-archive scope; test inputs and full deployment configurations are not uploaded with the source; the original package manifest is historical provenance evidence and is not used to validate a source subset as a full deployment package.

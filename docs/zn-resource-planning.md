# Z7 Single-Column Resource Planning

Status: uses existing qualified timing runs to select the best measured execution configuration, and uses a cost model when there is no nearby evidence. Multi-round certification and local acceptance at order 300k are complete; this round's new calibration, fixed N and launch hand-off were validated locally. The new cost model is not enabled in default runs. Nothing submits jobs automatically.

## Inputs, outputs and boundaries

The offline tool takes the lattice column height, number of columns, χ, charge order, physical truncation tolerance and state-distance threshold, plus an explicit node cap, cores per node, **memory per node**, reserved memory and the allowed R/T pairs. The 300G storage quota must not be put into the memory field.

`hardware.fixed_nodes` is optional; when given, R/T and the grid are chosen only at that node count, and it must be a positive integer no greater than `max_nodes`. When absent, fewer nodes within the cap may be chosen. The current objective is still the one-time candidate cost of the largest predicted split; it does not claim global optimization over the whole trajectory.

The output recommends N, R per node, T per rank, the parent grid, per-sector-group grids, tile, core subgroup, the initial randomized workload per split, and memory estimates. The output time is **the one-time candidate cost of the largest predicted split**, not the time of one step or of the whole trajectory. It does not change the physical χ, truncation rules, certification thresholds, the independent-probe failure probability or the original full-SVD fallback protection.

The launch allocation is fixed. At runtime the compute grid is re-chosen from the real sector matrices; completion mode likewise uses the same cost to choose the existing inter-group rank allocation. The core SVD can shrink to a smaller subgroup. Re-binding threads mid-way through each GEMM/QR is not implemented, nor can ranks of an arbitrary partial parent communicator exit the whole randomized solve; the single-group shortcut path still uses the real parent grid. These boundaries must not be described as "all stages are automatically optimal".

## Prediction and the unified entry point

The local dimension for column height h is d=2^h. A single-column split is estimated as m≈d D_left/s, n≈d D_right/s, where s is the model's actual charge order. D is limited both by χ and by the Hilbert space dimensions on either side of the cut. Rounding up an even distribution gives a size sequence from the edge to the center; at runtime the real non-uniform charge sizes of `ZnTwoColumnLayout` take precedence. For 7 rows, χ16384, Z7, the saturated single sector is about order 299594, which does not mean every step reaches that size.

`local/zn_resource_cost.h` is the cost function shared by offline and production. `zn_resource_plan.h` enumerates N/R/T/tile within budget and reuses the production `PlanSectorGroups/PlanSectorGrid`. Both production `sector_grid_plan.h` and `sector_completion_plan.h` call the same function, comparing solve + one complex certification estimate + input/output movement.

`ZnPlanInitialSvdWork` provides a shared initial description for both solve entry points and planning. The current χ/4, legal widths, early-stop q=2 or standard q=8, and thin-matrix rules are unchanged; subsequent q, prefix and width are still determined by the existing certification/memory admission. **This round does not present the q4/width 6144 from geometric-spectrum timing as universally optimal parameters.** Size alone cannot predict the spectral gap, the number of retries or whether certification passes.

Layout comparison includes the grid, tile, parent rank range and known rank order. Unknown/permuted orders and tensor swaps cannot be counted as zero movement. The existing `placement` direct-split path keeps the subgroup factors; the cost still includes downstream slicing/routing, and avoiding one parent-grid relay must not be treated as all communication disappearing. The existing layout handoff still needs to be enabled by its original configuration.

## Calibration sources and uncertainty

From 2026-11-25, timing history is consolidated in the project's `reports/sam-benchmarks/history.json`, keyed by the original report's relative path; the old download directories have been cleaned up. New single results go in the same directory as `<job>-<case>.json`; the whole project is not copied and matrices/MPS are not kept permanently.

Only 25 condensed kernel timings are built in:

- 119808²: 2162933/2162996, 4 nodes, grid and owner/group comparisons of R4/T128, R8/T64, R16/T32; solve times come from the retained `resource-comparison-20261118T045558Z.md`, with input/output routing in that table excluded.
- 299638×299664: 16 configurations at 35 nodes, recorded from `v6/calibration-evidence-20261122.json`, original snapshot SHA256 `25707b266b8ed601593c7f9de3a670fade8c350cd99d6a10a9e19ef926c6ffee`. Uses the sum of non-overlapping solver stages, without additionally adding the nested core time within them.
- Core order 6144/T16 observed at 1/16/32/64 ranks as 50.2898/40.6962/24.2630/27.4322 seconds, from 2166764, 2167422, 2167423 and 2167424 respectively. Only the core is fitted; speed fluctuations in the earlier parts of different runs are not all attributed to core parallelism.

Every configuration was run only once. The old 300k sample's certification threshold was 0.005; **only its kernel timings are borrowed, and the old precision threshold or success labels are never adopted as certification for new computations**. Calibration requires matching T, R/node and tile, and the two matrix axes, width, total ranks and both grid axes within a factor-of-2 neighborhood; everything else is labeled analytic-extrapolation. "calibrated" here is still a model estimate, not a measurement of that new configuration.

Except for the narrow-neighborhood catalog below, certification and communication are estimated from workload, layout and conservative bandwidth parameters; local timings are not treated as measured full trajectories. The model includes both multiplication directions, thin-QR panel cost, block-cyclic imbalance, core decomposition and movement. By default only the well-supported tile32 is searched; users may supply other tiles, but without evidence they are labeled extrapolation. Linear node/thread terms do not mean linear strong scaling has been proven.

A narrow-neighborhood catalog `QualifiedCalibration()` for the current certification version was added: 2259259/2259398 keep q8, prefix 4096, width 8192, tile32, R16×T32 per node and a 32-rank/4×8 core. Input 299638×299664, χ16384, physical 1e-10, state distance 1e-3; the first candidate kept 2380 with 0 full fallbacks. Randomized solve at 35 nodes 20×28 and 24 nodes 16×24 took 3539.824/3237.817 seconds, certification 119.475/120.283 seconds, totals including hand-off 3660.216/3358.480 seconds; 24 nodes was 8.24% faster. The original model ranked them the other way, which this evidence has corrected.

This catalog takes precedence only when the execution tuple and q/prefix/width are exactly the same and both axis sizes are within 2%; among such usable candidates, ranking uses the total estimate of solve + certification + current-layout movement. Without a nearby record it falls back to the historical kernel/analytic model. `selection_basis` distinguishes the two. A sample's successful certification is not grounds for accepting a new input; the current candidate must still go through the original certification; different spectra, saturated χ and total multi-round retry time cannot be inferred from shape. Updating only requires adding catalog records measured the same way and passing independent precision checks, without lowering numerical parameters. The randomized-solve clock excludes the separately listed triplet validation; the projection probe is subtracted from the randomized stage and counted in certification to avoid double timing. QR/LQ is included in the solve cost.

For example, a 7×8, χ16384 example allowing up to 245 nodes selects 168 nodes, R16×T32: seven 24-node groups, each 16×24, core 4×8. This is a whole-task resource recommendation extrapolated from single-sector measurements, **not a timing of the full evolution at 168 nodes**; a fixed 245 nodes stays at 245 nodes. The new Lingsheng NUMA/HBM binding experiment has not been run and is not described as a proven default optimization. Condensed sources, errors and RSS sampling are in `records/zn-resource-planning/acceptance.json`; the real cgroup peak is still unverified.

The memory estimate includes the MPS, world input copies, subgroup inputs/outputs and initial temporary arrays, checked against the largest local block; it is a planning envelope, not an operating-system peak. Actual library workspace, widening retries and full fallback are still admitted by the existing ledger, LP64 limits and workspace queries. The per-node reserve must be supplied by the deployer; runtime protection must not be removed because an estimate passes.

## Local use

In `SAM/common`, an ordinary C++17 compiler is enough to build (no MPI/BLAS linking):

```sh
make zn-resource-plan ZN_RESOURCE_CXX=c++
build/zn-resource/zn-resource-plan < tools/zn_resource_request.example.json > plan.json
```

The example hardware is only an input demonstration, not a snapshot of current queue resources. Local Windows validation reuses the project's existing GCC relative-link method to avoid Unicode toolchain path forwarding issues.

After reviewing plan.json, the existing job generator sets the output tile, parent grid and N/R/T, and confirms actual core binding and math library threads. `runtime_environment` is a performance configuration suggestion, **not a complete environment that can directly override any existing task**. It must match the effort in the output and keep the original numerical/certification/fallback configuration; whole-node grouping cannot be combined with completion placement, and an automatic core cannot be combined with an old explicit core subgroup (explicit configuration takes precedence).

Use the offline hand-off tool to generate a configuration consumed by the existing launcher, instead of copying fields by hand:

```sh
python3 common/tools/zn_resource_launch.py --plan plan.json --config existing-run.json \
  --environment existing-environment.json --program program.json --output planned-launch.json
```

It validates the program SHA, single-column lattice/charge order, χ, physical tolerance, certification distance and initial effort; it keeps save/measurement, numerical policy, fallback protection and per-rank memory limits, and only updates grid/rank_order/tile/threads and the performance environment. It refuses to generate output if the old rank order is non-contiguous, contains completion/explicit core overrides, or the new R makes the original memory budget no longer fit the node cap. The `config` in the output serves as the original `sam.zn_swap_run.v1` configuration, `environment` is imported into the same MPI task environment, and `allocation` is handed to the existing scheduler launcher; actual core binding and library threads still need to be verified. It does not start processes, does not submit jobs, and does not replace native program certification. The single-group shortcut path strictly uses the real parent grid; subgroup results continue to return to the parent layout or use the existing placement direct-split interface.

Runtime switches:

| Switch | Behavior |
|---|---|
| `SAM_ZN_RESOURCE_MODEL=lingsheng-202611` | Historical kernel calibration + total cost estimate |
| `SAM_ZN_RESOURCE_MODEL=analytic` | Shape/compute/communication model only |
| RESOURCE_MODEL unset | Keep the original grid scoring |
| `SAM_ZN_RESOURCE_THREADS`, `...RANKS_PER_NODE` | Must match the real launch; do not change threads; the native driver checks config and actual math library threads |
| `SAM_ZN_SECTOR_GRID=auto` | Allow choosing the grid by total cost; explicit row/column constraints still take precedence |
| `SAM_ZN_PROJECTED_CORE=auto` | Choose the core subgroup by actual width, parent ranks and T; explicit owner/group still supported |
| `SAM_ZN_GROUP_TRACE=1` | Output estimated solve/certification/movement/total cost and the actual group grid |
| `SAM_ZN_COMM_PROFILE=1` | Use the existing actual stage and routing timing, distinguishing estimates from observations |

Memory queries and execution for the automatic core are first resolved to the same explicit subgroup. Widening retries query memory per segment as the core provider changes; workspace cannot be assumed monotonic across providers; the original parent input and returned-factor interfaces are kept. Configuration consistency uses the existing MPI protocol, only extending existing message fields; no per-GEMM collective was added for the cost model.

## Acceptance and next steps

Local coverage includes edge/saturated shapes, integer overflow, out-of-memory, invalid JSON, same layout/changed tile/changed rank range, selection with routing included, equivalence with the old initial policy, core query/execution consistency and retry provider boundaries; the existing portable controls and strict compilation of direct callers were also run.

2250133 completed the BiSheng native build, interface/subgroup/post-fallback hand-off controls and a same-input local A/B; 2250749 added independent precision and timing for the projected core owner/32 ranks. 2254051's seven-sector 37450² completed a multi-round successful comparison of the current two-level certification on the same 4 nodes: old R16T32/sector grid 16×1, new model R64T8/8×8; with the same input and 3 rounds of effort, the total including certification and hand-off went 887.4664→399.7771 seconds, QR/LQ 47.9496→26.7258 seconds. Both arms' final certification distance bound was about 2.25e-7, analytic spectrum/retained rank passed, full fallbacks 0; the width-512 core was still single-rank. Node RSS sampling 121.610→128.826 GiB; the real cgroup peak is unverified. An adjacent 3-node configuration passed at the same effort with a total of 555.2952 seconds and RSS sampling 164.553 GiB, slower than 4 nodes; the 300k current precision/layout comparison is in the new catalog above; the 2.22× speedup on one shape must not be generalized into a guarantee for whole trajectories. The gentler 8192²/decay1024 was rejected in both arms after four rounds with no qualified solution and is not included in speed rankings. All new jobs went to q_hpcapp; jobs without dependencies ran in parallel sharing the single frozen build. Current progress and failure boundaries are in the unified timing directory; nothing depends on deleted MPS, and full trajectories are not rerun.

# SAM Serial Incremental QR Resource Configuration

The entry point is `circuit/tools/sam_resources.py`. The script only accepts `serial_incremental_qr`; it generates configuration and a native resource plan and does not submit jobs. With no input file it defaults to serial; when a job is provided it must explicitly use serial mode. A parallel job is rejected before any output is created or the native program is called, and is not converted even if `--mode serial` is passed as well.

```bash
python3 circuit/tools/sam_resources.py --chi 128
python3 circuit/tools/sam_resources.py --mode serial --core-dimension 8192
```

To generate a full plan with the current cluster binary, first load the site environment, then provide the original job and deployment:

```bash
source /home/share/zhoujingren/hpc_env.sh
python3 circuit/tools/sam_resources.py \
  --job input.json --deployment site.json \
  --sam-bin /path/to/serial-resource-build/sam.out \
  --output new-run
```

The output directory must not already exist. Main products:

- `job.json`, `deployment.json`: separate output and checkpoint paths, explicit core configuration.
- `science-plan.json`: first computes matrix upper bounds from the scientific case, using `max(min(m,n))` to determine the SVD core size after QR/LQ.
- `plan.json`, `resources.json`: whole-job node count, MPI count and per-rank peak memory computed by the native planner.
- `configuration.json`: full measurement sources, candidates, scope and planning status.
- `environment.sh`: threads, single-MPI SVD backend and KML HBM configuration used after loading the site environment.

Single MPI refers to the SVD core. Tensors, QR/LQ, reordering and communication can still use multiple MPI processes. Recommended configurations for the reference case:

| Scale | χ | Representative SVD core | SVD MPI × threads | Whole-job nodes / MPI |
|---|---:|---:|---:|---:|
| Small | 128 | 4096² | 1 × 16 | 4 / 32 |
| Medium | 256 | 8192² | 16 × 16 | 8 / 64 |
| Large | 512 | 16384² | 32 × 16 | 16 / 128 |

These three tiers are only for serial incremental QR. The whole-job resources in the table correspond only to the original Sycamore53 circuit, P=[5,2,5], Q=[4,2,2,4]; other inputs are recomputed by the native planner.

## Selection rule and evidence

Selection is by wall time of the full physical layer 5; the first four layers of preparation and the final closing record are not counted in the target time. Each candidate was measured only once; a larger configuration is adopted only if the added resources give at least a 10% speedup. This rule selects an approximate configuration among this round's candidates.

The three serial resource comparisons directly reuse six measurements of the original frozen version, one per candidate. They are explicitly marked `reused_historical_measurement` in the catalog; they are not new timings of the current PR head. Exact binary hashes, job IDs and the two-tier candidates are saved in `sam_resources_catalog.json`.

Intermediate sizes use the next tier up; above χ512 or core dimension 16384, the large-χ candidate search below is used. `--allow-unmeasured` is kept as a compatibility argument and no longer means a fixed fallback to 32 MPI.

`PLANNED_AWAITING_ALLOCATION_ADMISSION` only means planning passed. Before computation, the actual whole-node exclusive allocation, CPU/NUMA binding, communication, available memory per node and scheduler/cgroup limits must still be checked per project conventions, and checked again after qualification.

## Planning above χ512

Large χ requires a full job/deployment before the script gives a memory-feasible estimated configuration:

```bash
source /home/share/zhoujingren/hpc_env.sh
python3 circuit/tools/sam_resources.py \
  --job input.json --deployment site.json --chi 2048 \
  --sam-bin /path/to/serial-resource-build/sam.out \
  --max-nodes 64 --output plan-chi2048
```

`--max-nodes` only explicitly sets the planning cap; it does not request nodes. When omitted, the cap in the deployment is kept and is not relaxed automatically. Node memory, per-rank memory, workspace and safety margins are all kept. Giving only `--chi 2048` outputs `CANDIDATES_REQUIRE_INPUT` and a candidate list, which cannot replace memory acceptance.

The flow is:

1. The native `science-plan` gives matrix upper bounds for the current circuit and blocks, and the core size after QR/LQ determines the search starting point; `32*chi` is not taken as the actual size for arbitrary input.
2. Enumerate at most 12 candidates: several power-of-two SVD cores, 8/16/32 MPI per node, with threads at the known large-χ starting point of 16. Small cores keep the small tiers and large cores expand tier by tier, so that not every small task occupies the largest core group.
3. Each candidate only runs `plan` and `verify-plan`. Infeasible options are excluded by native rank/node peaks, the original node cap and the launcher's unified per-rank allowance: node memory reserve `max(16 GiB, 5%)`, with an additional 2 GiB/rank on top of the peak. Physically available memory must still be measured after the actual allocation.
4. Only among feasible candidates, rank by an estimated score built from historical SVD breakdowns; relative to the most resource-frugal option, a larger configuration is selected only if the score improves by at least 10%. The per-tier core MPI counts actually used by the native planner are recorded, including its memory-driven expansion.

Historical χ2048 records provide candidate seeds of 128/256 MPI cores and 32 MPI/node. The historical circuits, blocks and versions differ; the records serve only as a candidate source, and historical layer times are not taken as predictions for the current version. An evidence summary and original file hashes are in `sam_large_history.json`.

For large χ, `svd_stage_score` is an **SVD stage ranking score**, accumulating the estimated cost of serial SVDs one by one over the current scientific plan. The large-core model comes from the two-tier SVD breakdown at χ512, and small cores use the χ128 single-MPI SVD breakdown. It does not predict the time of parent QR/LQ, GEMM, tensor routing, initialization or final output, and cannot be interpreted as whole-layer or whole-job time. Large-χ recommendations are explicitly marked `ESTIMATED_NOT_BENCHMARKED`.

The main products are still the selected configuration and resource plan in the root directory, plus `large-search.json` and `candidates/` saving candidates, rejection reasons, memory targets and the estimation model. Large χ uses the native size-tiered policy, so a single job can have several SVD core MPI counts; small cores can use `SAM_LOCAL_CORE_SVD=1`, while distributed cores still go through PZGESVD.

The success status is `PLANNED_ESTIMATE_AWAITING_ALLOCATION_ADMISSION`. If none of the enumerated candidates is feasible within the current budget, `NO_FEASIBLE_CONFIGURATION` is saved and no executable selected `plan.json` is generated; this only means this candidate set did not pass. Check the node cap, blocks, dimensions or memory limits in the report; do not simply raise the memory allowance to bypass the rejection. Candidate density and large-χ performance still require runtime qualification/acceptance.

Read-only validation examples on the retained serial reference input: χ1024 within a 32-node cap gives an estimated option of 32 nodes, 256 MPI, 16 threads, with the largest SVD core at 64 MPI. χ2048, with the planning cap explicitly set to 64, gives 56 nodes/448 MPI, 16 threads, with the largest SVD core at 128 MPI. These are estimated options under the current blocks and budget, not new performance measurements. For χ4096, none of the candidates tried this time passed, even with a planning cap of 128 nodes; the report keeps the native planner's rejection reasons, and this is not taken to mean other blocks or configurations are infeasible.

## Backend dependencies and validation boundaries

The small serial tiers use `SAM_LOCAL_CORE_SVD=1` to explicitly enable the single-MPI LAPACK backend: full-spectrum ZGESDD constrained by the memory ledger, with a current size cap of 8192; multi-MPI cores keep using PZGESVD. This option is not enabled by default. `fixed-core-v1` fixes the sub-core configuration, while expansion of surrounding owners and all memory checks are still performed by the native planner. These two are the backend support needed by the serial resource script.

This PR does not include fixed-χ numerical null-space handling. The MPS evolution, truncation and numerical receipt sources of the parallel version are identical to the current main. Serial planning still uses the distributed MPI backend; "serial" here refers to the algorithmic mode of incremental QR/successive truncation.

The 8 retained native planning/rejection path records come from an earlier version and serve only as a basis for serial planning; the current version additionally validates the configuration rules, parallel input rejection, source manifest and source assembly; the full build is judged by Gitea Actions on the current head. This round adds no scientific jobs or performance measurements.

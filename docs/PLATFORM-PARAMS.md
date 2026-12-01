# SAM Parameter JSON Interface

The Sycamore frontend can choose `parallel` (default) or
`serial_incremental_qr` via `execution.regroup_mode`. The structured interface for in-progress QR/SVD status and complete examples are in
[Frontend mode and progress JSON](FRONTEND-JSON.md).

Sycamore and Torus both use `sam-submit --cluster <cluster-name> --params <file>`: a platform-independent plan is first generated from the scientific JSON, then the backend matches resources, math libraries and the scheduler. Users only choose the cluster; install and resource differences are in [Backend configuration](CLUSTERS.md). For details see [Task planning and platform resource matching](SUBMISSION-FLOW.md). The historical delivery notes below do not mean this flow change has been deployed.

2026-09-28 freeze addendum: the JSON circuit source gains a standalone `qasm`, and the existing `qsim/qsim_package` are wired in; see the [circuit file contract](CIRCUIT-FILE-INPUTS.md). Connected queries are in the [measurement extension](CONNECTED-CORRELATORS.md). This round is included in the [source freeze](FREEZE.md); it contains C++ changes and requires recompilation; not yet deployed. The description of "4 Python files" below only applies to the earlier params adapter delivery.

QASM backend integration fields, index mapping, Schema, success receipts and error boundaries are described separately in the [QASM integration contract](QASM-CONTRACT.md).

This is a Python input adaptation layer; the source consists of `common/` plus the dedicated files in the corresponding `circuit/` and `measurement/`; the selected sources are listed in the root `CURRENT.json`. First assemble the full source per the [build instructions](../README.md#source-and-build), then use the source-relative paths below. This change did not alter resource planning, process grids, MPS/SVD kernels or measurement kernels. The new interface only takes effect on the server after repackaging and installation.

## Invocation

Horizontal/vertical blocking of Sycamore circuits is selected by `partition_program.unit`, and the number of rows or columns is set by `candidate_layouts[].group_sizes`. Both directions reuse the same computation flow; Torus parameters are unchanged. Full description and examples are in [Sycamore partitions](SYCAMORE-PARTITIONS.md).

Usage with the new unified frontend is as follows; the original Lingsheng backend still keeps the compatible `sam-submit job.json` entry point:

```bash
sam-submit --cluster compute-a --params params.json
```

The corresponding source entry point is `tools/sam_auto/__main__.py`. The input's `schema` directly selects the computation type: `sam.job.v2` keeps the original circuit contract; `sam.swap_ising.v1` selects periodic 2D Ising, with full fields in [Periodic Ising](TORUS-ISING.md). No network selection field or nested wrapper is added. `--params` cannot be passed together with a positional argument; `--report`, `--run` and `--submit-attempt` cannot accept a new task input at the same time. The existing `--prepare-only` and `--record` remain available.

Standalone measurement uses a new submission entry point (can be named `sam-measure-submit` at install time):

```bash
python3 -B /deployed-measurement-package/tools/sam_measure_bench/submit.py --params params.json
```

It calls the existing `campaign.prepare` and `campaign.submit` in order, so the platform does not need to wrap another layer of Donau jobs. `--prepare-only` only prepares and does not submit; the preparation stage still checks existing binaries, checkpoints and resource budgets and queries/waits for qualified nodes. Afterwards you can use the original `campaign.py submit --state ...` to submit that prepared record.

## Full JSON for standalone measurement

```json
{
  "schema": "sam.measurement.job.v1",
  "source_attempt": "/home/share/fangtianyao/REPLACE-completed-circuit-attempt",
  "deployment": {
    "state": "/home/share/fangtianyao/REPLACE-new-measurement-state",
    "legacy_package": "/home/share/fangtianyao/REPLACE-verified-helper-package",
    "queue": "q_hpcapp",
    "account": "common",
    "min_available_gib": 420,
    "memory_poll_seconds": 60
  },
  "request": {
    "schema": "sam.saved_mps_benchmark.request.v1",
    "site_ids": [0, 1],
    "shots": 10000,
    "seed": 1234,
    "repeats": 1,
    "modes": ["parallel"],
    "batch_size": 0,
    "result_storage": "shared-rank0",
    "queries": [
      {"kind": "expectation", "operators": [], "label": "NORM"},
      {"kind": "expectation", "operators": [[0, "Sz"]]},
      {"kind": "expectation", "operators": [[1, "Sy"], [0, "Sx"]], "label": "Sx(0)Sy(1)"}
    ]
  }
}
```

The example above illustrates the format; paths must be replaced and it must match a real two-site MPS; the delivered examples additionally provide a nine-site version matching the existing minimal circuit. The MPS chosen by the user is resolved by the backend into `source_attempt`; it must have a final checkpoint accepted by the original flow, `checkpoints/FINAL.native` or `FINAL.samdpc2` (exactly one), and `verified-resources.json`. The JSON contains all measurement input; the MPS is a referenced data file and is not embedded in the JSON.

`deployment` and server paths are filled in by the trusted backend and are not exposed directly to web users. The backend remains responsible for account permissions, which MPS may be accessed and the scope of working directories. The keys below fully list the outer contract added by this adaptation layer; unknown keys are errors and are not silently ignored.

| Outer field | Type / default | Purpose |
|---|---|---|
| schema | Required `sam.measurement.job.v1` | Submission request version |
| source_attempt | Required absolute path | Source record of a completed circuit; read-only |
| request | Required object | The native measurement request below |
| deployment.state | Required absolute path | New measurement record; error if it already exists; not overwritten and not automatically resubmitted |
| deployment.legacy_package | Required absolute path | Validated launch dependency package; must pass the existing helper consistency check |
| deployment.queue | Required string | Current Donau queue, following the original queue-name rules; not fixed to a particular queue |
| deployment.account | String, `common` | Scheduler account |
| deployment.job_name | String, `sam-measure-bench` | 1–64 letters/digits/underscores/hyphens, starting with a letter or digit |
| deployment.resource_plan | Absolute path or null, default null | Defaults to the source's `verified-resources.json`; a specified value must still pass the original resource and memory admission |
| deployment.integrity_index | Absolute path or null, default null | Old SAMDPC2 only; must be null for SAMNCP1 |
| deployment.min_available_gib | Positive integer, 420 | Lower memory bound for dynamic filtering; does not change the original estimate and runtime checks |
| deployment.memory_wait_seconds | Non-negative integer or null, default null | null waits indefinitely; 0 filters once; positive is a wait deadline |
| deployment.memory_poll_seconds | Integer 30–3600, 60 | Original node query interval |
| deployment.exclude_nodes | String, empty | Original explicit node exclusion list; by default no exclusion, nodes chosen dynamically |
| deployment.expected_sites | Positive integer or null, default null | Optional assertion on the source site count, at most 1000000 |
| deployment.expected_layers | Non-negative integer or null, default null | Optional assertion on the source's completed layer count |

`request` only accepts `schema/site_ids/queries/shots/seed/repeats/modes/batch_size/result_storage`. The existing measurement kernel contract continues to apply, and the adaptation layer fills in these production defaults: `repeats=1`, `modes=["parallel"]`, `batch_size=0`, `result_storage="shared-rank0"`. When `shots>0`, a uint64 `seed` must be given; when `shots=0`, a missing seed is filled with 0. The shots cap is 1000000, repeats is 1–4, and the number of queries is 1–1000000. site_ids must be strictly ascending without duplicates and exactly equal to all site IDs of the actual MPS; listing only the measured sites is not allowed.

The first query must be NORM with empty operators; subsequent queries support expectation values of 0–2 Sx/Sy/Sz operators, or binary amplitude queries the same length as site_ids. The operator array is the native application order and must not be sorted; order matters especially for mixed components on the same site. Duplicate queries are also kept. Labels are text only and do not drive computation. Old generator statistics such as `query_preset` and `observable_values` are not inputs to this public JSON and cannot be stuffed in unchanged along with old profiler requests; pick the execution fields above instead.

The JSON read limit is 16 MiB, UTF-8 / UTF-8 BOM supported; duplicate keys, NaN/Inf, overflowing floats, booleans posing as integers, and invalid operators and bit strings are rejected. Source site matching, memory budget and dynamic node selection still go through the original prepare chain. The actually written `state/request.json` and the original bytes of `state/params.json` as read are both included in the hash binding of `campaign.json`; modifying them after preparation is rejected by the existing verify.

## Receipts, compatibility and scope

- After a measurement is submitted successfully, `job_id` is still read from `state/submission.json`; record `state` so the original `watch` / collection tools can be called. Program exit 0 means preparation succeeded or submission was accepted, **not that the scientific computation is complete**. The platform tracks the task using the confirmed asynchronous Donau mode.
- The computation `Attempt:` and original receipt rules are unchanged; this change did not turn the old computation receipt into a new standard job_id interface.
- The presets of the old measurement `campaign.py prepare ...` are unchanged, and the internal binary positional arguments and their order are unchanged. JSON shots and seed go into the existing kernel, not through a separate sampling implementation.
- Unified progress, SIGUSR1, platform working-directory lifecycle, KML directory mapping and real resource calibration are still pending target-platform acceptance.

## Deployment boundaries

The current frozen source includes the file parser, circuit compilation integration, connected query planning and result aggregation, and must be recompiled and repackaged before deployment. The old v19.2/v27.3 binaries do not gain these capabilities automatically; this round only completed the local source freeze, with no remote install or job submission. The following two paragraphs record the origin of the earlier pure-Python `--params` adaptation.

This repository contains the current source; the input adaptation only touches **4 Python files**; deployment requires repackaging and generating an install receipt, and cannot directly overwrite the run package. The selected source comes from Git `360f82e`; the corresponding code diff is kept by Git, and numerical sources and build configuration are unchanged file by file. A brief origin and validation conclusions are in the [validation record](VALIDATION.md).

The existing install checks identity records such as `installation.json` and `measurement-package.json`. Publishers should apply the increment in a new directory following the original install/packaging flow and generate a new manifest and install receipt; do not directly overwrite the old frozen directory, delete checks, or keep using old hashes for a new package. Old running/prepared tasks keep referencing the old package. The pure-Python adaptation itself does not require recompiling SVD or measurement kernels.

Local validation covers input, compatibility with original calls, and the real prepare/hash/receipt chain at a simulated HPC boundary; not deployed to the cluster and not run on Donau. A complete new install package and a minimal case in the target environment still require platform deployment acceptance.

## Request size and examples

The input parameter JSON limit is 16 MiB. A complete measurement request is additionally checked, in its actual written format, against the compute kernel metadata limit `max(1 MiB, rank_memory_ceiling / 64)` (integer division) before the state directory is created and nodes are queried. If over the limit, reduce the request size; the memory check cannot be bypassed.

Interface examples: [circuit](params/circuit.json), [QASM circuit](params/qasm.json), [standalone measurement](params/measurement.json). A connected two-point expectation query adds boolean `connected: true` inside the original query object; omitting it keeps the original behavior; specific limits and result fields are in the [connected contract](CONNECTED-CORRELATORS.md). Validation boundaries and the selected source are in the [validation record](VALIDATION.md).


## Unified submission for periodic Ising

`sam-submit --cluster compute-a --params ising.json --prepare-only` selects the current swap and direct measurement path. The scientific JSON does not inject the circuit's execution/measurement fields; resources are derived from the scientific plan and site deployment configuration. Full input and output are in [Periodic Ising](TORUS-ISING.md), and prepare/submit/execute boundaries in [Submission flow](SUBMISSION-FLOW.md). The old ring/async/MC inputs and old Torus commands have been removed; old prepared tasks keep using the original install.

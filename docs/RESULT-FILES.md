# User results and downloads

Paths below are relative to the native result directory, usually `result/`.
Circuit serial and parallel modes use the same result contract. This is a
download/display selection, not permission to remove files from a native bundle.

## Default scientific downloads

| Workflow | File | Contents and availability |
|---|---|---|
| Circuit | `measurement/measurement_result.json` | Main scientific result (`sam.measurement_result.v1`): requested observables/correlators, queried amplitudes/probabilities, XEB, sampling summary, norm and truncation metadata. Only requested measurements are evaluated. |
| Circuit | `measurement/samples.txt` | Only when sampling was requested. One sampled bitstring per line; use `bit_order_site_ids` from the result JSON, and retain its sample count/hash. |
| Torus | `measurements.csv` | Initial state and each completed evolution step: `step,time,norm2,mz,mz2`, plus measurement timing/counters. Partial trajectories must be labelled partial. |
| Torus | `summary.json` | Completion status, steps, measurement row count, evolution/measurement/export timings, provenance and final MPS reference (`sam.swap.product.v1`). It does not embed the full measurement trajectory. |

When Circuit `measurement.enabled=false`, no measurement directory is expected;
display `not_requested`, not zero measurements or an error. Circuit results are
for the requested source state, not automatically a per-layer observable trace.
Torus does not have a universal final measurement JSON: the backend may expose
CSV rows as an API array while preserving the original CSV for download.

Preserve numerical conventions. Circuit currently labels spin observables
`operator_convention="spin_half"`. Torus uses normalized Pauli moments
`mz=<sum Z>/N` and `mz2=<(sum Z)^2>/N^2`; do not treat these as the same convention
or replace `mz2` with `mz*mz`.

## Optional scientific detail and state downloads

| Purpose | Circuit | Torus |
|---|---|---|
| Input parameters | `input_job.json` | `input.json` |
| Truncation evidence | `stage6/truncation_journal.json`, when declared in the bundle | Split records in `operations.jsonl` |
| Calculation timings | `stage6/timings.json` | `summary.json` |
| Final MPS | Follow `stage6/bundle_manifest.json`: e.g. `FINAL.samdpc2`, or `FINAL.native.json` plus all referenced manifests/chunks; other supported formats follow the manifest | Entire `final-mps/`, including its manifest and declared shards |

The MPS may be large; offer it separately, not inline with ordinary result JSON.
A manifest/reference JSON alone is not the state. Preserve all referenced data
and relative paths. A reduced scientific download is not a runnable checkpoint
or a complete native result bundle. Truncation products are diagnostics, not
exact state fidelity or observable-error guarantees.

## Backend-only by default

- Publication validation: Circuit `job_manifest.json`, top-level `status.json`
  and `SUCCESS`, `stage6/bundle_manifest.json`, measurement manifest/status and
  their declared payloads. Use the native verifier; `SUCCESS` alone is not enough.
- Torus validation: input/plan/program identities, `summary.json`, the complete
  logical-operation sequence and expected measurements, final MPS manifest/shards,
  absence of failure, and the backend process/result receipt. Do not require
  Circuit's top-level `SUCCESS` marker for Torus.
- Animation: Circuit scientific schedule, `.progress.jsonl` boundary events,
  `.live.jsonl` sampled diagnostics and `sam.layer_scalars.v1` log records;
  Torus program/operation records. See [FRONTEND-JSON.md](FRONTEND-JSON.md).
- Diagnostics: `performance_profile.json`, rank profiles, numerical-progress,
  placement and scheduler logs. Expose through an optional diagnostic download,
  not the main measurement download.

Keep complete native bundles intact for validation. Hiding profiler downloads
does not disable profiling: current detailed animation streams depend on it.
Keep calculation, measurement and publication status separate, and preserve
`CompletedWithWarnings` and partial/failure evidence.

## Shared-filesystem publication

Circuit on Linux (x86 and LingSheng, serial and parallel) checks publication on
the actual output filesystem before evolution. Stage 6 and measurement retain
the no-replace rename fast path. If the filesystem does not support it, SAM
exclusively reserves the destination and hard-links verified regular payloads,
then publishes the completion file last (`SUCCESS`, or `status.json` for a
Stage 6 bundle without success; `measurement_manifest.json` for measurement).
This fallback does not require renaming over an existing empty directory.
Hard links and file/directory synchronization must be supported; otherwise the
preflight rejects the run before evolution. Existing destinations are not reused.

The fallback directory can be visible before completion. Directory existence is
not success: retain the native manifest/hash checks and top-level job status.
If failure cleanup cannot durably revoke completion, SAM reports
`publication_state=indeterminate` and preserves evidence; do not accept that
bundle or blindly retry into the same directory. Torus publication is unchanged.

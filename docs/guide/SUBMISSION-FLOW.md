# Unified cluster submission and direct swap flow

The user-facing contract is `sam-submit --cluster NAME --params FILE`, with
`--prepare-only`, `--run-prepared ATTEMPT` and `--status ATTEMPT` on both backends.
See [cluster configuration](CLUSTERS.md). The following Donau details are backend
implementation; the local adapter uses fixed 1N/8R/1T and the same Torus engine.

For ordinary Torus jobs, explicit `partitions` and `routing: {"mode":"auto_pairs"}`
enter this same submission pipeline. Both compile a complete operation program
before resource planning. The common planner derives resources from that program;
execution, measurement, export and publication use the existing frozen operation
bindings. The frontend adds only the routing choice, without new resource fields.
Research-only extraction modes are not accepted by this production contract.

New `sam.swap_ising.v1` prepare writes `launch_mode=swap-direct-node-total-v1`.
One `science-plan` report process precedes one prepared `plan` process.
The latter consumes the saved report structurally and emits compact
`sam.lingsheng.swap_job_plan.v2`, `resource_diagnostics=mps-slices-omitted-v1`,
and the unchanged `PLAN.job.json` companion. Read resources from the generated
plan; `verified-resources.json` is a compatibility filename with provenance
`resources-from-generated-plan`, not an independent rebuild or attestation.

Installed hardware in site.json is explicit, dated configuration. Busy and
maintenance nodes do not reduce it; Donau owns scheduling. Physical node memory
is rounded down to integral GiB before planning. Native node-total-v1 keeps
the conservative node envelope; rank_memory_ceiling equals node_memory_ceiling
only as a compatibility field, never an independent rank quota.

Scheduler geometry is one exclusive replica per node: `-N N -rpn 1 -nn N`,
CPU/node `D*(T+aux)`, full configured node memory. Actual MPI is `R=N*D`, T
threads/rank. allocation-summary.json gives estimated R*T, planned rank/node
peaks and source-plan hashes; scheduler-request.json records physical requests.
Installed node CPUs, requested CPUs and estimated compute threads are separate.

Submit verifies frozen small/file identities and selected executable identity,
then exclusively creates submission-started.json before invoking dsub once.
Transport/command errors persist submission_failed_or_unknown; never retry an
unknown result. New runtime acquires run-started.json before fallible identity
or allocation checks and writes a failed result on every caught error.
It invokes exactly one MPI SAM process:

```
./sam.out run --plan PLAN --thread-api kml --performance-profile-root DIR
```

No developer campaign, numerical oracle, qualifier executable, attest/replan,
live inventory or equal-rank memory admission is on this path. File/schema/identity,
MPI world/descriptor/overflow/allocation/solver/I/O and nonfinite failures remain.
HMPI uses native Donau components, sorted private allocation and node-major ppr;
oversubscribe handles process slots within the node replica. Actual placement is recorded by rank entry. Target evidence is case-specific;
cgroup enforcement and measured memory peaks are NOT_VERIFIED.

Completion needs exit0 plus native completion, absence of failure.json, exact
input/plan/program provenance, steps+1 measurements, operation cadence, safe
shard geometry/counts and exact lengths. Writer hashes are retained; normal
publication does not reread .bin payloads. Explicit offline
swap.validate_publication(..., rehash_payloads=True) verifies all payload hashes.
This is publication verification, not an independent scientific comparison.

result.json schema sam.auto-result.v1 returns completed/failed, phase/error,
returncode and MPI launch wall time when available. Completed step_report holds
the final CSV row; moment_rows/moments_path reference every step's norm2/mz/mz2
and timings. operations_path, native_summary, profile_root and final_checkpoint
reference native outputs. Native summary fields evolution_seconds,
measurement_seconds, record_io_seconds, final_export_seconds and
method_total_seconds remain in summary.json. Optional profiler and actual memory
are NOT_VERIFIED when no validated measurement exists. Result-write failures
propagate nonzero and preserve earlier evidence.

Three stages: Stage1 is scientific JSON and its science-plan report. Stage2 is
operation/resource planning: installed_capacity -> plan -> plan.resources
-> allocation-summary/scheduler-request. Stage3 is backend-owned Donau
submission, execution and returned result. The backend can call the supplied
Stage2 once, then replace the supplied submit.sh/launch.sh integration using
the saved plan, scheduler request and exact direct CLI. It must not repeat
Stage2 during submit/run. The supplied reference Stage3 calls controller.submit;
Donau enters controller.run -> swap_runtime -> MPI SAM -> result.json. Backend
owns HTTP, job-id mapping and queue monitoring; this adapter has no HTTP callback.

Old ring/async/MC attempts are unsupported by this source tree and must use
their original immutable installation. Circuit and standalone saved-MPS
measurement remain separate supported products.

The native exec environment sets UCX_IB_FORK_INIT=no with RDMAV_HUGEPAGES_SAFE=1.
This avoids libibverbs fork-tracking scans after MPI initialization; the native
application does not fork after MPI startup. Placement enforces disjoint,
permitted NUMA CPU masks and records the actual rank bindings.

24/25-site target execution and the matched four-step performance comparison
are recorded in records/swap-sycamore-freeze-20261019.md. Full 56-site execution
with this launch policy and actual cgroup peak memory remain NOT_VERIFIED.
Source assembly does not create a deployment or installation identity.

## Shared circuit plan and run interface

Both platform binaries expose the same two-stage CLI for circuits and Torus:

```
sam.out plan --job JOB --deployment DEPLOYMENT --output PLAN [--scientific-plan REPORT]
sam.out run --plan PLAN [options]
```

Plan runs without MPI and prints the absolute output path. It exclusively
publishes `PLAN.job.json`, then `PLAN`. Both use the same circuit plan argument
parser, scientific input validator and deployment JSON decoder. The backend
supplies a job with runtime paths/retention/local qualification and a deployment
budget; neither platform's native planner reserves resources. The x86 submitter
discovers CPU/host/cgroup capacity, verifies installation and calls the native
planner; it no longer builds the launch plan itself. Its separate `prepared.json`
freezes auxiliary inputs. The scientific report is not a launch plan.

Read `PLAN.resources.required_nodes`, `world_ranks`, `ranks_per_node`,
`threads_per_rank`, `rank_memory_ceiling` and `node_memory_ceiling` on either
platform. x86 uses fixed 1/8/8/1 and limits per-rank memory by both the deployment
rank ceiling and one eighth of the node ceiling; job memory limits can tighten
these further before the shared `headroom_fraction` reserve is applied. A deployment
with `requires_site_configuration=true` is rejected. Deployment N/R/T profile
selection remains platform-specific.
Plan internals are platform-specific: LingSheng retains its existing format,
x86 emits `sam.x86.launch.v2` and binds its companion with `job_sha256`.

Plan options `--scientific-plan` and `--diagnostic-retention` retain their meaning.
The shared syntax also accepts `--resume`; x86 rejects it explicitly because its
execution adapter does not implement checkpoint resume. Never silently restart
a requested resume as a fresh scientific run. Torus uses the same `plan/run`; `swap-plan/swap-run` remain compatible aliases.
Torus plans share the existing swap schema, with backend-selected deployment
policy. The local adapter uses one shared WORLD owner while preserving all
independent tensor leases and their aggregate memory envelope.

The x86 submitter passes `--plan launch.json --thread-api openblas`; its legacy
`run --job FILE` remains available. Existing v1 prepared directories are verified
and launched through that legacy job mode. Native v1 `--plan` callers should
regenerate their plan. x86 accepts the LingSheng run option names,
ignores only the documented adapter options, and still enforces one host,
eight MPI ranks and one numerical thread. Layer-gate and performance-profile
options remain effective. See [the option contract](x86.md).

LingSheng plan authentication, resource selection and required options remain
in force. Common job options are forwarded explicitly; plan-receipt options
remain in the platform adapter instead of leaking into the lower job parser.
Torus shares `run --plan` and keeps circuit-only option exclusions on both backends.
Its `--result-root` planning option defaults to `PLAN`'s sibling `result/`; circuit
output paths remain in the prepared job. Unified run dispatch reads the plan
collectively after MPI initialization, preserving root-only filesystem access.

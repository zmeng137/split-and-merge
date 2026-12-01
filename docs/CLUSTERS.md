# Unified Cluster Entry Point

Users only choose a compute cluster; the same scientific JSON does not specify architecture, node count, MPI process count, thread count, math library or queue. Sycamore uses `sam.job.v2` and Torus uses `sam.swap_ising.v1`. Both kinds of scientific task use the commands below:

```sh
sam-submit --cluster compute-a --params job.json --prepare-only
sam-submit --cluster compute-a --run-prepared /absolute/attempt
sam-submit --cluster compute-a --status /absolute/attempt
# Or prepare and submit in one go:
sam-submit --cluster compute-a --params job.json
```

When preparation completes it prints `Attempt: /absolute/attempt`. Switching clusters only changes `--cluster`; each cluster generates its own run plan suited to its platform, and old plans are not carried across clusters. `cluster.json` records the cluster name, backend command configuration and launcher identity, re-checked at submission. Querying status after submission does not submit again. Unknown clusters, configuration changes, the wrong cluster or changed prepared files are errors and are not resubmitted automatically.

After submission, a local backend may already be running, and a scheduler backend may still be queued; only each backend's completion receipt means the computation is complete. The status command takes the same arguments, and the returned content keeps each backend's local process or scheduler status.

## Administrator configuration

The unified frontend executes through installed backend launchers. Install locations, site resources, queues, qualification and environment loading are maintained in backend configuration. The frontend should be installed on a management or login node that can access these launchers, inputs and run directories; it does not establish SSH connections or copy remote data itself.

Example registry (all paths must be replaced with actual install paths):

```json
{
  "schema": "sam.clusters.v1",
  "default_cluster": "compute-a",
  "clusters": {
    "compute-a": {
      "backend": "x86",
      "command": ["/opt/sam/local/bin/sam-submit-backend", "--state-root", "/work/sam/local-runs"]
    },
    "compute-b": {
      "backend": "donau",
      "command": ["/opt/sam/donau/tools/sam-submit"]
    }
  }
}
```

`command` is an argument array, not concatenated into a shell string; the first element must be an absolute path. The Donau entry points to the original launcher of a validated install, which continues to read its validated site configuration. Do not point it at the new unified frontend itself. Leave the old install and launcher untouched, and install the unified entry point in a separate prefix:

```sh
python3 source_tree.py circuit
PYTHONPATH="$PWD/build/circuit-source/tools" python3 -B -m sam_submit.install \
  --config /absolute/clusters.json --prefix "$HOME/.local/opt/sam-front"
"$HOME/.local/opt/sam-front/bin/sam-submit" --cluster compute-b --params job.json
```

The x86 installer automatically generates `clusters.json`, `bin/sam-submit-backend` and the unified `bin/sam-submit`, with default cluster name `local`. This install's internal registry is also part of the qualification receipt and must be reinstalled and revalidated after modification; when a custom cluster name or multiple backends are needed, use the separate frontend prefix and external registry above. When running the Python module directly, `SAM_CLUSTERS` specifies the registry path.

The x86 backend is fixed at **1 node, 8 MPI processes, 1 numerical thread per process**, using OpenBLAS. All Torus logical tensors share this process group but keep separate storage leases and full memory admission; gates in the same group run sequentially under the existing execution mechanism. Lingsheng keeps its original resource planning, math libraries and scheduling policy.

Administrators can set `SAM_X86_MEMORY_BYTES` in the backend environment to limit the total memory budget of local tasks (integer, at least 1 GiB). The value can only tighten the available budget after host/cgroup reservations; it is not a memory reservation and cannot bypass the pre-launch capacity check. A fixed smaller allowance keeps preparation plans for small cases from depending on small fluctuations in whole-machine free memory. The actual cgroup peak of production tasks still needs to be obtained separately.

## Backend native interface

Both kinds of task on both platforms use:

```sh
sam.out science-plan --job JOB --output SCIENCE
sam.out plan --job JOB --deployment DEPLOYMENT --output PLAN --scientific-plan SCIENCE --performance-profile
# The backend configures MPI according to PLAN.resources, then runs:
sam.out run --plan PLAN --thread-api BACKEND_API --performance-profile-root PROFILE
```

These paths and backend arguments are filled in by the submitter; ordinary users are not required to supply them. Torus can specify `--result-root`, defaulting to `result/` next to the plan; circuit result paths still come from the job prepared by the backend. `PLAN.job.json` is the plan's companion job; `scientific-plan.json` is a scientific report and cannot be passed to `run`. Torus does not support `--resume` or `--diagnostic-retention`; circuits keep the original resume/diagnostic contract.

Both platforms and both task kinds support the profiler switches above, keeping each path's existing progress output for dynamic charts.
x86 parallel also outputs the actual boundaries of QR/LQ, SVD, back-multiplication, merges and gate application;
it follows `sam.frontend_event.v1`, with fields and parallel display rules in [FRONTEND-JSON.md](FRONTEND-JSON.md).
Recording capacity defaults to 2 million entries/process and can be adjusted at plan time with `--performance-profile-capacity N`;
memory and runtime follow that frozen capacity; see [PROFILING.md](PROFILING.md).

The old `swap-plan` and `swap-run` are compatibility aliases; frozen commands of old prepared Torus tasks execute unchanged. The old x86 `run --job` and prepared directories without a cluster binding remain compatible. The old `--installation` only applies to local calls that do not explicitly specify a cluster and cannot override tasks with an existing `cluster.json`. Interfaces of the old Lingsheng backend launcher such as positional job/`--record` are still provided by the original backend; the new unified entry point uses the common options above.

The main program is uniformly called `sam.out`, but each architecture must still be compiled, installed and qualified separately. The same name does not mean binaries can run across architectures. This round's source changes and local validation do not mean remote installs have been updated.

# Torus Ising: swap evolution and direct measurement

Doubly periodic square lattices are currently computed with the swap method on an open-chain canonical MPS. The 2D physical boundary is still periodic; blocking and physical-axis permutations are controlled by the saved swap plan. The old ring-parallel evolution, asynchronous MC and full-wavefunction contraction measurement entry points have been deleted; historical code can be recovered from Git.

## Scientific input

The input schema is `sam.swap_ising.v1`, with model
\(H=J\sum_{\langle i,j\rangle}Z_iZ_j+h\sum_iX_i\), using Pauli matrices and \(\hbar=1\). Each undirected nearest-neighbor edge is counted once. The ferromagnetic convention `-J0 ZZ` corresponds to `J=-J0`.

```json
{
  "schema": "sam.swap_ising.v1",
  "grid": {"rows": 5, "columns": 5},
  "hamiltonian": {"J": -1.0, "h": -2.0},
  "evolution": {"dt": 0.05, "steps": 20},
  "initial_state": {"kind": "uniform_ry", "theta": 0.25},
  "partitions": [
    {"name": "P", "columns": [[5,1],[2,3],[4]]},
    {"name": "Q", "columns": [[1,2],[3,4],[5]]}
  ],
  "numerics": {"chi_max": 64, "trunc_tol": 0.0}
}
```

This is a format example, not a performance or precision guarantee. Rows and columns are each at least 3. When choosing user partitions, provide exactly two ordered partition schemes, each fully covering all columns without duplicates or omissions. Column numbers start at 1 and order is meaningful; they are not cyclically sorted. The internal site index is `(column-1)*rows+row`, with row starting at 0. The initial state may be `zero` or `uniform_ry`; the latter is `cos(theta/2)|0>+sin(theta/2)|1>` per site.

When choosing ordinary free routing, delete the whole `partitions` field and use instead:

```json
"routing": {"mode": "auto_pairs"}
```

All other scientific fields and the `sam.swap_ising.v1` schema are unchanged. Exactly one of `routing` and `partitions` must be given; providing both or neither is an error. Free routing internally generates initial two-column blocks and a single-column block for odd column counts, and compiles the full operation plan before evolution; entanglement extraction is not enabled automatically. Resident blocks have at most two columns and temporary blocks at most three, supporting odd/even rows and columns. The physical dimension of a whole column grows exponentially with the number of rows, so the runnable size is still determined by integer limits, plan expansion and actual resource admission.

Ordinary free routing and user partitions use the same resource planning entry point, choosing nodes, ranks, threads, compute grid and NEXT storage layout from their respective operations, matrix shapes, storage lifetimes and site resource configuration. Input does not need to specify these resources, and the two modes are not guaranteed to get the same allocation. The current production entry point only accepts ordinary free routing; the research branch's CAMPS extraction and dynamic WORLD envelope are not part of this input contract.

Each time step uses second-order Strang evolution. The compiler generates center moves, merges, physical-axis permutations, splits and gate operations; the actual number of operations is given by `scientific-plan.json`. The path for wide matrices of distributed QR on the conjugate transpose, then recovering the needed decomposition, is kept. Storage process groups and compute process grids are planned separately and cannot be arbitrarily fragmented to exactly match the next input.

## Measurement and output

For the initial state and each completed time step, `norm2`, normalized `mz=<sum Z>/N` and `mz2=<(sum Z)^2>/N^2` are computed directly. `mz2` is not the square of `mz`. This path has no MC parameters and does not construct the full wavefunction for formal measurement. Finite bond-dimension truncation error and time discretization error still need independent analysis.

`result/measurements.csv` saves steps+1 rows of measurements; `operations.jsonl` saves operations and communication statistics at completion boundaries; `summary.json` separately records evolution, measurement, record I/O, final export and total method time. `final-mps/manifest.json` and its shards save the final MPS. Success requires process exit 0, complete results and the identity/dimension/length contract together; failures are not resubmitted automatically. Production publication does not rescan all tensors for an independent numerical self-check.

## Submission

In a validated new install, use:

```sh
sam-submit --cluster compute-a --params ising.json --prepare-only
```

Removing `--prepare-only` submits; you can also use `--run-prepared` to launch the returned prepared directory. Users only choose the cluster; deployment and queue are supplied by backend configuration. `science-plan` first generates the scientific plan, then a single `plan` generates the compact v2 resource plan; formal execution is `run`. x86 and Lingsheng use the same scientific JSON and flow, with x86 first fixed at 1N 8R 1T. The old `swap-plan/swap-run` are kept as compatibility aliases. See [cluster entry point](CLUSTERS.md), [submission flow](SUBMISSION-FLOW.md), [memory policy](SWAP-MEMORY-POLICY.md). The old `sam.torus_ising.v1` is explicitly rejected; one cannot just rename it and assume the scientific plans are equivalent; old tasks keep using their original frozen install.

Performance and independent reference records for the target 24/25 sites are in the [freeze validation record](../records/swap-sycamore-freeze-20261019.md). 56-site large-scale performance, full-scale target-platform retesting of the final published tree and the actual cgroup peak are unverified.

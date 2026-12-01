# Pauli propagation (development branch)

Adds reverse operator evolution and MPO measurement on top of the SAM mainline. This directory is the currently selected implementation; the default
`circuit` and `measurement` source views and launch entry points are unchanged, and reversal is not enabled by default.
Whether to reverse and the reversal depth are chosen by the user; reversal is not automatically reduced or turned off based on predicted gains.

Full description is in [features, build and validation boundaries](../docs/pauli-propagation.md).

| Directory | Contents |
|---|---|
| `runtime/` | Native MPI/ScaLAPACK operator construction, MPO contraction, forward takeover, full-moment aggregation, scheduling and profiler |
| `core/` | Checkpoint reading interfaces and block support needed by this feature; only overlays the reverse build view |
| `platform/x86/` | Linux physical core/memory admission, rank binding and process-tree memory recording |
| `platform/lingsheng/` | Existing Donau role launch, memory domains and qualification support; deployment dependencies need to be rebound |
| `mpo_backward/` | Python/NumPy real-valued Pauli reference builder, not the native production backend |

```sh
python3 pauli_propagation/assemble.py
python3 pauli_propagation/build.py build/pauli-propagation --dry-run
# Linux x86, in an approved build environment with MPI + ScaLAPACK + OpenBLAS configured:
python3 pauli_propagation/build.py build/pauli-propagation --workers 4
```

Assembly only generates a Git-ignored source view; it does not submit jobs or run physical computation. Build and run use
separate, verified platform allocations. This branch remains in development state; full 28-site three-layer acceptance is not yet complete.

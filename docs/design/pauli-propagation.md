# Pauli propagation: reverse evolution and measurement

Status: **experimental development branch; full 28-site three-layer Mz/Mz² acceptance not yet complete**.
The branch was created from Gitea `main` at `a4d12f2f826d588bdd0a72ebac51cc150ad68694`
and includes the merged resource planning PR #42. Earlier platform validation must not be taken as full native acceptance of this combination with the mainline.

## Scope of implementation

The user explicitly chooses reversal and depth. The fixed compiled gate sequence determines the operator window and source; a preparation pool on separate resources
constructs operators in reverse; after forward evolution reaches the source time, the original MPI processes stay resident and take over measurement. Reading a saved MPS is also supported,
sealing the operator pool before measuring. Preparation, waiting, takeover, contraction, publication and total wall clock are recorded separately; concurrent times cannot be added.

The native operator path keeps complex double precision, distributed QR/LQ/SVD/GEMM and the original 1e-13 truncation threshold;
no MPO bond cap is added, and precision is not lowered in exchange for speed. MPS χ and MPO bond are different parameters.
The Python real-valued Pauli builder is kept as an independent reference entry point and does not silently replace the native backend.

Full moments are aggregated as weighted sums over single sites and site pairs of the whole lattice, including the diagonal identity terms. Deduplication is done only when the program satisfies the corresponding translation symmetry;
the 28-site Z7 example has 4 single-site and 54 distinct pair representatives per layer, 174 bindings over three layers.
Missing items, duplicates or window/identity mismatches cannot produce a complete success result. Timing that pairs the saved step-20 state with the original 17→18/19/20
operators must be marked `performance_only` and must not be passed off as the physical trajectory of steps 18–20.

Existing optimizations include: a ready-task queue, sharing of exact common prefixes/independent suffixes, parallel column-reordering subgroups, matrix shape and
communication cost descriptions, column operator pre-conversion, reuse of in-column MPS layouts, batched contraction and asynchronous state publication.
The grid is chosen by actual size, resources and memory admission with fallback kept; insufficient cold-start prediction does not mean optimal balancing has been achieved.
A persistent cross-query layout cache and having the preparation pool reclaim idle forward resources are still to be improved.

## Building and integration

`python3 extensions/pauli_propagation/assemble.py` takes the core sources from `src/`,
overlays this feature's six checkpoint-reading files, and generates `build/pauli-propagation/{core,overlay}`.
`source-manifest.json` authenticates the actual inputs file by file; it does not copy an old full SAM core or overwrite default sources.
`core/canonical-source.json` is this round's assembly manifest, not a historical platform qualification receipt.

The optional interfaces of the mainline and the earlier experimental core differ: the current mainline has no separate ZZ routing workspace option or
forward layout-handoff option; defaults follow the mainline, and non-default requests are explicitly rejected. Forward
gate routing details not provided by the mainline are recorded as `null` with `details_available=false`, rather than fabricated zero timings. The fine-grained profilers of MPO contraction and operator
preparation themselves are kept. This adaptation does not bring the experimental core's other SVD/routing changes over to the mainline.

`python3 extensions/pauli_propagation/build.py build/pauli-propagation --dry-run` checks the manifest and build targets.
The default Linux x86 build uses `mpicxx`, ScaLAPACK LP64, OpenBLAS, OpenSSL and OpenMP,
keeping C++17, O3, strict warnings and fast-math disabled. `--workers` must be within the actual CPU affinity range.
Objects are reused when dependencies/parameters/compiler are unchanged. Three production programs:

- `native-live.out`: forward source state or saved-state restore, resident measurement, full moments and profiler.
- `prepare-workflow.out`: operator window construction and the persistent preparation work group.
- `program-compile.out`: compiles an explicit gate sequence from SAM input.

The Lingsheng build explicitly specifies `--backend kml`, an authenticated `--compiler` and a set of `--library` link arguments;
the actual HPCKit environment and library paths are supplied by deployment. The existing Donau support files keep historical toolchain/install identities;
a valid receipt must be generated for a new deployment; old paths, old hashes or old job authorizations cannot be reused as-is.

The platform launcher supplies the complete spec needed by `live_workflow.py`, including the authenticated program, `reverse`,
`reverse_depth`, `moment_scope=full_register`, allocation, forward, preparation,
measurement, controller memory and an absolute deadline. `launch_argv` must correspond to already-approved, non-overlapping
allocations and real core binding; a bare mpirun command cannot be treated as resource admission. The existing low-level invocation is:

```sh
python3 build/pauli-propagation/overlay/live_workflow.py SPEC.json SPEC_SHA256 BOOTSTRAP_BYTES OUTPUT
```

The spec path, hash, budget and output are all filled in by this deployment. A saved state additionally needs the source program, manifest
and shard authentication information. This branch adds no new entry point that automatically requests nodes, automatically restarts or automatically chooses the reversal depth.
The general low-level layer and platform wiring already exist; productized deployment behind the unified frontend checkbox still cannot be considered fully accepted.

### Reading the state saved at a given step and outputting physical-step results

For example, starting from the matrix product state (MPS) at step 16, perform two steps of Pauli propagation (PP) and output the
average longitudinal magnetization and its second moment at steps 17 and 18. Output uses the physical step numbers of the full circuit.

1. Point the top-level `program` and `program_sha256` at the compiled file of the full target circuit and its SHA-256 digest.
   Set `reverse=true`, `reverse_depth=2`, `performance_only=false` and
   `moment_scope="full_register"`.
2. In the existing `saved_state`, point `checkpoint` at the published, measurement-complete saved-state directory of step 16,
   e.g. `checkpoints/step-000016`; on retry choose the actual generation that has a completion marker. Fill in its
   `manifest_sha256`, the source program `program` and `program_sha256`, the source code and executable digests,
   and the read budget. Set `completed_steps=16`, and copy `completed_operation` from the manifest's `state.completed_operation`.
   This is the index of the measurement operation in the compiled circuit, counting from zero.
3. Run with the workflow command above. On restore, the manifest, completion marker, shards, actual measurement boundary and spin order are checked.
   If the saved state was exported by a shorter source program, the evolution and routing operations of both programs up to that step are also checked.
4. Read `moments` in `moments.json` or `result.json`. Both rows have `source_step` 16,
   `physical_target_step` 17 and 18 respectively, and `matched_time=true` means the physical time has been checked.
   `mz` is the expectation value of the average longitudinal magnetization over the selected sites, and `mz2` is the expectation value of the square of that average magnetization.
   Source-state truncation error from the finite bond dimension still propagates to both rows.

The native entry point reads v2 checkpoints in the actual column order of that measurement step, allowing each tensor to contain one or two columns.
The older `sam.zn_mps.final_state.v1` keeps the natural-order single-column format convention.

Trajectories with an ordinary forward prefix always measure all sites. If only some sites are needed, set
`moment_scope="selected_sites"` and `sites` in the saved-state workflow, and the whole output window is normalized over those sites.
Explicitly setting `performance_only=true` reproduces the old mismatched-step timing; values are written to
`performance-moments.json` and the physical result list is empty.

If you plan to read back an arbitrary step after the full 20 steps complete, configure the forward `checkpoint` with
`every_steps=1`, `async_io=true`, `keep_last=20`, and keep the compiled program files that produced those states.
Each step has its own completion marker; the default `keep_last=1` cleans up earlier generations after a new step is published.

The following standard-library tests cover step numbers, window gate order and observable definitions.

```sh
python3 -B -m unittest discover -s extensions/pauli_propagation/tests -p test_matched_steps.py -v
```

The Linux native numerical comparison entry point is `extensions/pauli_propagation/tests/native_saved_steps.py`.
Use `--help` to see the required built directory, a new output directory and three actually allocated physical cores.

The window was re-checked on a frozen 7×8, bond dimension 1024, 20-step circuit.
Step 16 corresponds to operation 1291, producing two sets of target queries for steps 17 and 18.
Each step covers 56 spins and 1540 distinct spin pairs; using the seven-row translation symmetry, the two steps need 456 independent queries in total.
This check ran up to query plan compilation. The target circuit SHA-256 digest is
`ac110213314a8de6ffaa0a2e4914ab7cfe5220431fcaee2cb2ed73e6821d5e09`.

The 4×3 single-column, bond dimension 16 native comparison uses non-zero interactions and Clifford gate angles.
Reading back from the asynchronously written step-1 checkpoint, the full-lattice magnetization second moments at steps 2 and 3 are
0.8738831715895814 and 0.08333333333333336, with absolute differences from ordinary forward evolution of
4.44×10⁻¹⁶ and 2.78×10⁻¹⁷ respectively. Both steps also pass comparisons of the first and second moments against an independent full state.

Another 3×3 case uses general gate angles. Automatic routing stores the step-1 state as two groups of tensors, with physical columns
`[3,2]` and `[1]`. Reading back from that state gives full-lattice magnetization second moments at steps 2 and 3 of
0.5076859090877417 and 0.43219151206808526. The maximum absolute difference of the first and second moments of both steps relative to the independent
full state is 3.89×10⁻¹⁵.

## Validation obtained (different sources and scopes; not interchangeable)

| Evidence | Actual coverage | Boundary |
|---|---|---|
| Lingsheng 2223648 | 3×3, χ16, J=0: forward 0–1, reverse 1/2/3 layers giving full moments at 2–4; 45 queries, max difference from independent analytic 1.78e-15; original-rank takeover | Small special case; does not prove performance on large interacting states |
| Lingsheng 2229651 | 28 sites, χ512, 7 nodes, one layer of 10 queries on the saved step-20 state; difference before/after optimization 4.48e-16 | Performance validation, not the three-layer 174 items; not a physical step-18 result |
| x86 10783 | 28 sites, χ64, 16 physical cores/128 GiB budget; ordinary 0–20 and reverse prefix 0–17 consistent; takeover and Z14 layer-1 and layer-2 queries | Only 2/174; layer-3 operator preparation timed out, full tail moments missing |
| x86 10796 | Small-scale dense numerical controls in both SWAP directions passed | Stopped after actual CPU contention; no trustworthy same-scope speed comparison; native preparation optimization not complete |

In 10783, ordinary forward evolution of the last three steps plus measurement took about 74.752 seconds; the reverse branch ran about 1812.54 seconds and was still incomplete at the cutoff.
In the completed preparation stage, SVD took about 89.5%. There is no evidence yet of a full three-layer net speedup, and the roughly 12-second
max group active time for 10 queries must not be taken as the full three-layer measurement time. A shared cgroup peak cannot be taken as this task's exclusive memory peak.

This round only organizes and publishes the separate development branch: no forward rerun, no HPC job submission, no merge into the mainline.
Raw logs, MPS/matrices, binaries, credentials and copies of experimental source do not go into this branch.

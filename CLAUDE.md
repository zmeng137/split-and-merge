# SAM — split-and-merge distributed MPS simulator

## What it computes
- Time evolution of matrix product states (MPS) on 2D lattices, distributed with MPI + ScaLAPACK
  (block-cyclic QR/LQ/SVD/GEMM). Blocks of lattice columns (or rows) are merged, gates applied,
  then split back by truncated SVD ("split and merge"). Z_n charge sectors are exploited in the ZN path.
- Workloads (input `schema` selects): Sycamore-style circuits `sam.job.v2` (sources: experiment,
  circuit IR, QSIM, QASM 2.0); periodic 2D transverse Ising "Torus" `sam.swap_ising.v1`;
  standalone measurement / Born sampling of a saved MPS `sam.measurement.job.v1`.
- Outputs: final MPS shards + manifest, per-step observables (norm², mz, mz², connected
  correlators, samples), operations/profile JSON. See docs/TORUS-ISING.md, docs/PLATFORM-PARAMS.md.

## Layout (overlay model)
- `common/` holds all product source; `circuit/` is an overlay with circuit-only tests and tools
  (the measurement component has no overlay). Never build in these dirs:
  `python3 source_tree.py circuit|measurement` assembles `build/<component>-source/`
  (a path may exist in common OR the overlay, never both). See docs/ARCHITECTURE.md.
- C++: `common/sam/{distributed,platform,local,symmetry,measurement,app,...}` numerics;
  `common/sam_lingsheng/` Huawei Kunpeng/KML cluster platform; `common/sam_x86/` x86 platform.
  Main binary `sam.out` subcommands: science-plan, plan, run, verify-plan, zn-swap-run, swap-plan/run.
- Python: `*/tools/sam_auto` (submission controller), `common/tools/sam_submit` (unified
  `sam-submit --cluster`), `sam_x86` (x86 install/launch), `sam_donau_*` (Donau scheduler),
  `sam_resources.py` / `zn_resource_plan.cc` (resource planners).
- `pauli_propagation/` experimental reverse-Pauli/MPO feature with its own assemble/build scripts.
- `records/` and `docs/` are evidence and contracts; Chinese text left in records is filesystem paths.

## Checks
- `python3 tools/check.py` — all tests. `--tier portable` needs only g++/python3; `--tier native`
  needs mpicxx + ScaLAPACK + OpenBLAS (CI packages in .gitea/workflows/sam.yml).
- Golden planner outputs live in `tools/golden/`; regenerate (`--update-golden`) only for an
  intended behaviour change, and say so in the commit.
- `tools/e2e.py` (native tier) runs circuits, Torus and the Z_n `zn-swap-run` backend on 8/4
  MPI ranks against exact references and `tools/golden/e2e/expected.json`. Goldens for new
  cases must be recorded from a tree without the change under test.
- Dead code: `tools/find_dead_functions.sh` + `tools/remove_dead_functions.py` (gc-sections);
  the toolchain prefix is `~/.cache/sam-deps` (picked up by `check.py`).
- `python3 tools/source_reachability.py` lists C/C++ files no build or test reaches.

## Repository rules
- CI requires `SOURCE-MANIFEST.json` to hash every tracked file. After staging changes:
  `python3 tools/update_source_manifest.py --write --revision <name>`, then stage the manifest.
- `.gitignore` excludes `**/tests/` and `**/test_*`; existing tests are force-added (`git add -f`).
- Numerics are compiled with `-fno-fast-math -ffp-contract=off -Werror`; keep it that way.
- Lingsheng/Donau paths cannot run outside that cluster — they can only be compile-checked here.

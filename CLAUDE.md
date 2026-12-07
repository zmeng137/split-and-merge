# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# SAM — split-and-merge distributed MPS simulator

## What it computes
- Time evolution of MPS on 2D lattices with MPI + ScaLAPACK (block-cyclic QR/LQ/SVD/GEMM): blocks of
  lattice columns (or rows) are merged, gates applied, then split back by truncated SVD. Z_n charge
  sectors are exploited in the `symmetry/` path (`sam.out zn-swap-run`).
- Inputs (`schema` selects): circuits `sam.job.v2` (experiment, circuit IR, QSIM, QASM 2.0); periodic
  2D transverse Ising "Torus" `sam.swap_ising.v1`; measurement of a saved MPS `sam.measurement.job.v1`.
  Examples in `examples/<workload>/`; fields in docs/guide/PLATFORM-PARAMS.md, outputs in docs/guide/RESULT-FILES.md.

## Layout
- `src/` is all C++ and the build root (`make -C src ...`, objects/binaries go to `../build/`).
  `src/sam/<layer>/` is the library, layered bottom-up: core → linalg/runtime/profiling → parallel →
  models/mps/symmetry → measurement/planning/io → app. Includes are written relative to `src/sam`
  (`"mps/distributed_block_mps.h"`) or to `src` for platforms (`"platforms/x86/plan.h"`).
  See docs/ARCHITECTURE.md for the layer table and run data flow.
- `src/platforms/{x86,lingsheng}` hold the `main.cc` of each `sam.out`; `src/apps/` small executables.
  Source lists: `src/mk/product_sources.mk` (+ `sam_lingsheng.mk`, `sam_x86.mk`, `measure.mk`).
  Adding a `.cc` means adding it there.
- `python/` is the single PYTHONPATH root: sam_submit (front end), sam_x86 (local backend), sam_job
  (shared job preparation), sam_measure, resource planners. Cluster launch scripts live only in git history.
- `tests/` (check.py, e2e.py, golden/, unit/, zn/), `scripts/`, `extensions/pauli_propagation/` (opt-in,
  own assemble.py/build.py that copies `src/` as its core).

## Commands
- `make` / `make install` / `make demo` / `make product`: build x86 binaries → qualify + install
  `build/x86-install/bin/sam-submit` → run examples/run_demo.sh. The user-space toolchain
  `~/.cache/sam-deps` is picked up automatically.
- `python3 tests/check.py [--tier portable|native|all] [-v]`: all tests. Portable needs only g++/python3.
- Single pieces: `python3 tests/zn/validation/portable.py`,
  `PYTHONPATH=python python3 -m unittest discover -s tests/python -p 'test_*.py'`,
  `python3 tests/e2e.py --only torus-3x3` (needs `make` + `make product`; case names in `SCIENCE`/`BENCHMARK`).
- Goldens: `tests/golden/` (planners) and `tests/golden/e2e/expected.json`. Regenerate
  (`--update-golden`) only for an intended behaviour change, from a tree without the change under test,
  and say so in the commit.

## Repository rules
- CI requires `SOURCE-MANIFEST.json` to hash every tracked file. After staging:
  `python3 scripts/update_source_manifest.py --write --revision <name>`, then stage the manifest.
- Numerics are compiled with `-fno-fast-math -ffp-contract=off -Werror`; keep it that way.
- `__has_include("...")` guards in tests silently skip when a path is wrong. Keep them in sync when moving headers.
- Lingsheng/Donau (cluster) paths cannot run outside that cluster. Here they are only syntax-checked (`check.py`).
- Pre-reorganization history (records/, freeze notes, handoffs, dead-code tools) is in git history.

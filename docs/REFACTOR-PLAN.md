# Refactor plan

Evidence-based map of where the code is redundant, and the order in which to remove it.
Every step must keep `python3 tools/check.py` (both tiers) green; native-tier golden
end-to-end outputs must be recorded **before** step 1 (needs MPI + ScaLAPACK + OpenBLAS).

## Findings

| Area | Size | Redundancy |
|---|---|---|
| Dead files (`tools/source_reachability.py`) | 55 files, ~8.7k lines | Mostly hand-linked MPI benchmarks/tests; 96% of C++ is reachable from builds and CI |
| `SAM_ZN_*` runtime switches | 55 switches (89 `SAM_*` getenv sites) | Each keeps ≥2 numerical paths alive; production choice is documented |
| Checkpoint formats | 13 files, ~9.1k lines | canonical v1/v2, distributed v1/v2, native v1 (+recovery), factor v1 |
| circuit/ vs measurement/ forks | 32 files | measurement copies are older forks of circuit copies (e.g. `mpi_measurement_backend.cc` 782/1031 lines differ, `campaign.py`, `controller.py`, `planning.py`, `suite.py`) |
| `legacy`/`compat` paths | ~500 marker lines; hotspots `truncation_ledger.cc`, `distributed_svd_backend.*`, `lingsheng_platform_context_loader.cc`, `product_platform_context.cc`, `resource_plan.h` | Old plan/launch formats (`launch.v1`, `budget-upper-bound`), legacy factor policies |
| Experiment code in product tree | `sam/experiment/` (5.6k lines), `circuit/tools/sam_qr_experiment/` | Self-described as belonging on experiment branches |
| Very large translation units | 10 files > 1.4k lines | `adaptive_core_svd_orchestrator.cc` 4.0k, `distributed_within_block_gate_executor.cc` 3.9k, `mpi_collective_transport.cc` 3.7k |

## Switch decisions already recorded (docs/Z7-TFIM-CHI8192-2088719.md)

- Adopted in production — make the path unconditional, delete the off branch:
  `OWNER_SVD`, `SELECTIVE_SVD`, `PARTIAL_SVD`, `SECTOR_GROUPS`, `MERGE_PANELS`, `SVD_REUSE`,
  `MERGE_STREAMING`, `MOMENT_REUSE`, `SVD_EARLY_EXIT`, `FUSE_SWAP_SVD`, `SVD_CHECKED`.
- Rejected after measurement — delete the path: `SVD_COMPACT_WIDTH`, `SPLIT_DIRECT`,
  `SVD_BOUNDARY_REFINE`.
- Keep as parameters (they are numerical policy, not variants): `SVD_CUTOFF_MILLI`,
  `SVD_STATE_DISTANCE_TOL`, `SVD_CLUSTER_GAP_MULTIPLIER`, `SVD_CHECKED_NO_FALLBACK`,
  resource/budget byte limits, trace/profile switches.
- Undecided (later PRs: `SECTOR_BALANCE`, `MERGE_CUT_HANDOFF`, `SVD_ORIENTATION`,
  `BOUNDED_RETRY`, `PROJECTED_CORE*`, `CENTER_PARALLEL`) — need an owner decision before removal.

## Order

1. Install toolchain; run `tools/check.py --tier native`; record golden end-to-end outputs
   (small circuit, 3×3 Torus vs exact state, saved-MPS measurement) and timings.
2. Link with `-Wl,--gc-sections,--print-gc-sections` to list unused functions; delete them.
3. Collapse adopted/rejected switches above, one switch per commit.
4. Merge circuit/measurement forks into `common/` (take the newer circuit behaviour unless a
   measurement-only difference is intentional), removing the overlay where it becomes empty.
5. Keep checkpoint *readers* needed for existing data; route all *writers* to v2.
6. Move experiment code out of the product tree (git history keeps it).
7. Re-evaluate provenance machinery (`SOURCE-MANIFEST.json` per-file hashing) once the tree is stable.

Lingsheng/Donau paths can only be compile-checked locally; flag them in each PR.

## Status (2026-12-01)

Done; every step kept `python3 tools/check.py --tier all` green (18 checks):

| Step | Commit | Effect |
|---|---|---|
| 1 | 56ac045, c962b29 | e2e tier: exact references, goldens, benchmarks; Z_n backend (`zn-swap-run`) cases vs exact state vector, goldens recorded from the pre-refactor tree |
| unreachable files | d753b98 | 25 hand-linked drivers + `sam_qr_experiment`; `source_reachability.py` now reports 0 |
| 2 | f2eab61 | gc-sections dead functions, two rounds + static cascade (−6.5k lines); Pauli build added to `check.py` |
| 3 (partial) | dae7797 | `MERGE_PANELS`, `MERGE_STREAMING`, `MOMENT_REUSE` collapsed |
| 4 (C++) | f7c482b | measurement stack + SVD route merged into `common/` (−5.9k lines); measurement overlay 70 → 19 files |
| dead Python | 9507816 | 5 unimported modules |
| duplicates | 34b868e | 4 SHA-256 implementations → 1, with FIPS test |
| inventory, Python forks | 6e70829 | `docs/ARCHITECTURE.md` (workloads, outputs, guards, benchmark record); 3 superset Python forks merged |
| 2, round 3 | 18bbf3f | dead functions after the fork merge |

Total since bb0d772: −17.1k lines. Benchmarks unchanged (see ARCHITECTURE.md).

Remaining, each needing a decision or cluster validation that cannot be done locally:

- Switches in the checkpoint numerical contract (`ZnCheckpointNumericsPolicy`:
  `SVD_REUSE`, `FUSE_SWAP_SVD`, `SPLIT_DIRECT`, `SVD_COMPACT_WIDTH`,
  `SVD_BOUNDARY_REFINE`): removing a key breaks resume of existing checkpoints.
  `OWNER_SVD`, `SELECTIVE_SVD`, `PARTIAL_SVD` default to off in code and are
  enabled by the launchers; making them unconditional changes default numerics.
  Local e2e cannot reach the partial SVD (needs sector rank >= 2048).
- Python fork pairs (`sam_auto`, `sam_integrated`, `sam_donau_validation`,
  `sam_node_admission`, root `native_site.py`/`execution_overlay.py`,
  lingsheng `host_inventory.py`) diverged both ways with product-specific
  behaviour; merging needs a behaviour union validated on Donau.
- Steps 5–7 (checkpoint writers, legacy plan formats, provenance) change
  compatibility with existing cluster data.
- CI (`.gitea/workflows/sam.yml`) duplicates `check.py` by hand and does not run
  the e2e tier or the SHA-256 test; its `verify_records.py` step needs commit
  bf21f5ea, which is not in this repository's history (fails at every revision).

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

## Status (2026-12-02)

Every step kept `python3 tools/check.py --tier all` green (18 checks, including
end-to-end exact references and pre-refactor goldens).

| Step | Commits | Effect |
|---|---|---|
| tests | 56ac045, c962b29, 34b868e | e2e tier (circuit, Torus, Z_n vs exact state vector; goldens; benchmarks), SHA-256 FIPS test, Pauli build |
| unreachable files | d753b98 | 25 hand-linked drivers + `sam_qr_experiment` |
| dead functions | f2eab61, 18bbf3f, 0acc954 | linker gc-sections analysis, fixed point over dead call chains |
| dead translation units | b73ecd3 | `tools/dead_objects.py`: 7 sources no binary reaches |
| switches | dae7797, b5f2f81, 2c7f61f | MERGE_PANELS/STREAMING, MOMENT_REUSE, SVD_REUSE, FUSE_SWAP_SVD unconditional; SPLIT_DIRECT (non-placement), COMPACT_WIDTH, BOUNDARY_REFINE removed; OWNER/SELECTIVE always on; PARTIAL default on (`=0` forces complete for reference runs) |
| formats | da1168c | factor-MPS representation (SAMFPC1/SAMFCJ1) and dead build-macro branches removed |
| forks | f7c482b, 6e70829, 043269c, 5d7b078 | measurement stack, SVD route, sam_measure_bench and all Python controllers merged into `common/`; measurement overlay removed |
| duplicates | 34b868e | 4 SHA-256 implementations → 1 |

Owner decisions applied (2026-12-02): old Z_n checkpoints are not resumable
after the contract-key removal; default Z_n SVD routes changed; factor
format dropped; all Python forks merged.

Status of every item the original plan listed:

- Python controllers: all merged into `common/` (the measurement copies were
  older snapshots of the circuit controllers); `native_site.py` unions both
  admission policies. The measurement overlay no longer exists.
- Checked and kept because they are current, not legacy: `kLegacyGeneric` is the
  identity of every non-LingSheng (x86) build; `sam.x86.launch.v1` is the x86
  launch record; `budget-upper-bound` is the parallel x86 memory-plan kind;
  native checkpoint v1 is what serial circuit runs write and canonical v2 what
  parallel runs write. The only dead format (factor SAMFPC1/SAMFCJ1) is removed.
- Kept by owner decision (2026-12-02): the opt-in, default-off Z_n paths
  `SECTOR_BALANCE`, `MERGE_CUT_HANDOFF`/`MERGE_CUT_STREAMING`, `SVD_ORIENTATION`,
  `SVD_BOUNDED_RETRY`, `PROJECTED_CORE_*`, `CENTER_PARALLEL`, and the
  matched-input benchmark knobs (`SVD_INITIAL_*`, `SVD_BENCHMARK_NO_COMPLETE`,
  `SVD_REFUSE_COMPLETE_RETRY`). The other `SAM_ZN_*` variables are resource
  limits, tolerances and trace switches (parameters, not variants).
- Large translation units were not split: splitting moves code without
  removing redundancy.
- The default Z_n partial SVD is now executed locally: e2e case
  `zn-5x6-partial` (sector rank >= 512, 11 partial splits) matches the complete
  backend (`SAM_ZN_PARTIAL_SVD=0`) golden; measured agreement 2e-15, 2.7x faster.
- Not locally executable: the two-node native comparison programs and the
  LingSheng/KML and Donau paths (compile-checked and import-checked only).
- CI now runs `tools/check.py --tier all` (both tiers, e2e included) plus the
  clang syntax check; the hand-copied steps and the unrunnable
  `verify_records.py` step (needs commit bf21f5ea) were removed. Goldens were
  recorded with OpenBLAS 0.3.26; a different BLAS may require re-recording
  Born samples (values have 1e-10 tolerance).

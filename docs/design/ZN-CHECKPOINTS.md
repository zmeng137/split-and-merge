# ZN Per-Step Saving and Resume

`sam.out zn-swap-run --config /absolute/config.json` can add the following to an existing configuration:

```json
"checkpoint": {
  "every_steps": 1,
  "root": "/absolute/new-run/checkpoints",
  "async_io": true,
  "keep_last": 1
}
```

After each step's evolution completes, a restorable MPS is saved, overlapping with that step's measurement. The last evolution operation of the current compiled circuit applies RX to all blocks; the asynchronous path hands a read-only view to the disk-writer thread as soon as all of a block's RX updates are complete, while subsequent blocks keep computing. A block cannot be saved before its last modification. Worker threads only perform encoding, checksums and local POSIX I/O; MPI is still called by the main thread. The whole MPS is not copied, and at most one generation of in-flight saving is kept. If measurement finishes first, the main thread waits for saving and publication to complete before entering the next step's evolution.

Single-column, automatic double-column and user-fixed P/Q share this mechanism. Fixed grouping follows the scope of the current numerical implementation: stable blocks have at most two columns, temporary merged blocks at most three, and pass the existing ZZ translation orbit closure check. The save feature does not bypass circuit and grouping validity checks.

Each generation's directory is `step-000001` etc.; retries use separate `-attempt-N` directories. `keep_last` defaults to 1, keeping only the latest restorable MPS; it can be set to a larger positive integer for independent validation that needs historical inputs. After shards complete and metadata is verified, `COMPLETE.json` is published last, then old generations in the same save root are cleaned up according to the certified ownership records. The old MPS is never destroyed before the new data is written, and other inputs, external restore sources or unrelated directories are not scanned and deleted. Restore only accepts manifests certified by a completion marker and data that actually passes SHA-256 verification. If the evolution state was saved but measurement failed, that state can be restored and the pending measurement completed; it is not treated as a measured step. A failure to clean up old files is explicitly recorded, and the newly published checkpoint can still be used for restore.

When resuming, keep the original program file used when that generation was saved, and add to the new configuration:

```json
"resume": {
  "state_root": "/absolute/previous-run/checkpoints/step-000001",
  "program_path": "/absolute/previous-run/program-step1.json",
  "manifest_sha256": "64-hex-digit SHA256 of the actual manifest.json",
  "metadata_budget_bytes": 67108864
}
```

The outer `program_path`/`program_sha256` still specify the new target program, e.g. the full 20 steps. The inner `resume.program_path` refers to the original program at save time and cannot be replaced by the new program. Both must have the same completed physical operation prefix, basis, truncation semantics and numerical policy. Restore can change nodes, ranks, threads, grid, tile and rank order; data is redistributed in a bounded way to the target layout. v2 checkpoints allow validated compatible performance builds, but the provenance of the saving source and executable is still recorded. The old final-state format keeps its original stricter identity constraints.

The numerical contract version is `sam.zn_swap.numerical_contract.v1`, recording the raw values of relevant environment parameters. It does not automatically prove compatibility after any new implementation or change of default parameters; publishers still need version management and independent qualification. The program, manifest and shards in an existing checkpoint directory should be kept together as one complete data set.

`async_io=false` uses the same file format and publication contract, writing synchronously at the measurement boundary, suitable for same-input comparisons. The deployer can set `SAM_ZN_CHECKPOINT_IO_CPU` for each rank, specifying a separate CPU actually allocated to that rank and not overlapping the compute thread mask. CPU, metadata, I/O buffers and snapshot storage must all be counted in actual node admission; you cannot just set an environment variable to add unallocated cores. When per-step saving is on, the default export metadata budget is `16 MiB + 4096 × world_ranks`, which must still pass the actual metadata upper bound and memory checks.

The operation profiler records the time of RX/measurement/disk writes, actual overlap, final waiting, publication and data volume. Time waiting for a block to be ready is not counted as active I/O overlap; when block-wise writing is not enabled the RX overlap field is `null`. These metrics overlap and cannot be added to give exclusive time. Passing small-system functional validation does not mean the I/O of a large MPS is fully hidden, nor that arbitrary grouping or physical precision has been validated.

# Pre-Optimization Frozen Baseline

This version keeps the Z7 SAM implementation that completed 7×8 TFIM, global χ1024, 20 steps.
It already includes the previously accepted owner/selective small-block decomposition and automatic routing support; "pre-optimization" means
before the new round of large-block distributed truncated SVD optimization that began on 2026-11-07.

- Based on trunk `0597995a7aec492cd3700d0cab7707ddd431a21f`.
- [source-manifest.json](source-manifest.json) lists SHA-256 of all frozen sources.
  32 of those files are byte-identical to the source package that was run; the build manifest comes from the same experiment working tree.
- The [full result report](RESULT-7x8-chi1024-16nodes-c256.md) contains 21 time points,
  input/binary hashes, actual resources, timing methodology and precision limits.
- Historical job 2052643: 16 nodes, 256 MPI ranks × 16 threads, full run 24.475 hours;
  final mz=0.10836066743072872, mz²=0.383720144422198.
  This is evidence that the circuit completed successfully; the true late-time error still has no independent 56-spin reference.
- χ256/512 come from different binaries and resource layouts; comparisons in the report are only a sensitivity reference.
- `chi1024-input.json` and `chi1024-config.json` are historical frozen inputs; paths are for provenance,
  and a rerun must change them to a new directory and regenerate/check the program file and hashes.

Raw evidence is kept on the cluster at
`/home/share/zhoujingren/sam-z7-tfim-20261104/target-7x8-chi1024-16nodes-c256-v1`.
Large program files, MPI logs, binaries and final-state payloads are not committed to Git.

Earlier small-system validation of the same version: 3×4, χ64, no truncation, full-state phase-aligned L2 error
about 1.87e-14; 7×4, χ32 automatic routing and single column took 72.70 seconds and 43.46 seconds respectively,
with mz² MAE over steps 1–20 of 0.160755 and 0.253716 respectively.
Automatic routing improved precision for this case and increased time; this cannot be used to conclude that high χ is faster.
Near-degenerate truncation changes the number of states retained per sector at finite χ, with an existing max mz² trajectory difference of about 0.001173,
so it is not claimed that all numerical path trajectories are strictly identical point by point.

The new round of optimization is delivered via a separate branch and a second PR; this baseline branch stays unchanged.

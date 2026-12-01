# Serial Resource Planning Evidence

This PR only adds small/medium/large-tier resource planning for serial incremental QR, keeping the single-MPI SVD and fixed-core planning support it requires.

- `circuit/tools/sam_resources_catalog.json`: three serial resource tiers, six existing timings and the original binary hashes. Full physical layer 5 is the selection target; preparation layers and the closing record are not counted. The largest measured core is 16384 × 16384.
- `large-planning-validation.json`: the serial subset (8 items) of the earlier 17 read-only checks. The source and binary corresponding to the original records are labeled, and they are not new acceptance of the current PR head. The 128 nodes for χ4096 is only a validation cap; the check found no feasible candidate.
- `publication-validation.json`: current local configuration rules, parallel input rejection, source manifest and assembly checks. The full Ubuntu build status of the current PR head is determined by Gitea Actions.

The parallel version's null-space fix, resource recommendations, timing records and dedicated regressions are not in this PR. No new scientific jobs were added; the original external experiment directories were not modified. Historical χ2048 serial records for large χ are only used to generate candidates, and the estimated score does not represent full layer or job time.

Detailed usage and boundaries are in `docs/CALIBRATED-RESOURCES.md`.

# Submission planning and advisory resources

The submission order is now task JSON → scientific planning → platform resource matching/admission → submission. Scientific planning emits the compiled partition schedule, paired SVD/GEMM geometry bounds and logical tensor bounds before querying node specifications, queues or qualified math libraries. LingSheng and x86 share this geometry. The existing task JSON remains valid.

The scientific report also contains advisory total memory and peak parallel SVD core estimates. Memory uses the maximum candidate-partition MPS payload sum, multiplied by 3 for circuit/OBC or 10 for Torus. Core estimates use the current LingSheng reference R/T table: maximum across sequential SVDs in each block, summed across parallel blocks, then maximum across transitions. Torus applies an additional provisional 1.5 multiplier, rounded up. These outputs are fingerprinted but do not select or override third-stage allocations. Table entries and memory multipliers remain provisional, not measured guarantees; uncovered reference sizes return an explicit unknown value.

Platform matching retains the existing LingSheng N/R/T and detailed memory admission. x86 remains one host with R8T1, at most 27 sites and no Torus. Source inspection, old/new allocation comparison and protected-file hashes confirm the advisory-output addition did not alter platform allocation settings or numerical kernels.

Validation on 2026-10-09/10:

- Both native CLI targets built locally on Linux x86 with strict GCC warnings; changed planning modules also passed strict Clang syntax checks.
- The final combined change passed 24 Python/native integration tests, including scientific-before-discovery ordering, retained failure evidence, tamper rejection, legacy CLI compatibility, cross-target report identity and x86 restrictions. Focused native tests additionally exercised geometry and 24 estimator assertions covering serial/parallel grouping, Torus multipliers, rectangular routes, profile boundaries, missing coverage and overflow.
- Complete resource outputs for the retained circuit and 3×4 Torus fixtures remained byte-identical before/after the change: SHA-256 `8d438dac75c87213a984761c11f65eb73127886add81b7014646de4f17b13d0a`.
- Publication preparation reran 14 local Python checks and verified the complete change against the validated source hashes. Detailed local logs, developer fixtures and cleanup receipts remain outside the production tree.
- Independent reviews of the staged flow and advisory estimator found no remaining actionable issues. Gitea CI on the final commit is the publication build gate.

These are local source/build/planning checks, not new numerical accuracy, performance, cgroup memory or ARM/BiSheng/KML qualification results. No target installation or production job is changed by publication. Deployment requires rebuilding, installing and regenerating the relevant qualification receipts and scientific reports.

The complete field definitions and limitations are in [SUBMISSION-FLOW.md](../docs/SUBMISSION-FLOW.md). The repository retains stable source paths and this concise record; no experimental source copies, test payloads or binaries are added.

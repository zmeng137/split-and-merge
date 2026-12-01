# Selected verification records

This directory retains selected original verification records for the accepted
SAM torus implementation and unified submission frontend. No test source, fixture,
raw tensor payload or binary is included. Original local paths in the records are
provenance, not required runtime paths. SOURCE-MANIFEST.json binds these exact bytes.

The native numerical scope and tolerances are summarized in
[TORUS-VALIDATION.md](../docs/TORUS-VALIDATION.md). The frontend acceptance,
fixed memory-grant and final-scale checks, independent review, actual C++ planner
integration, and the native source closure are in `sam-torus-submit/`.
The closure records bind the unchanged native implementation to its tested source.
The new Gitea build checks are described in [CI.md](../docs/CI.md).

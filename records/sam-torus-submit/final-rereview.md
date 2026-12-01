# Independent re-review of unified torus submit fixes

Date: 2026-10-07. Canonical repository: `C:/Users/蜗牛狗狗/OneDrive/Desktop/熵函数项目/sam-gitea-publish-20260922`. Previous reviewed head: `1f39e8e7fc1692bfad3f30b70d4d47102dddaf8b`. Re-reviewed head: `fed877e04ad81a378586a60f6c3cec6048ff89ca`, branch `feature/torus-submit`.

## Verdict

**Spec compliance: PASS. Code quality / merge readiness: APPROVED.** Both P2 findings in `final-review.md` are resolved. No unresolved actionable finding was identified in the consolidated feature and the narrow repair diff. The full frontend is ready for the parent's authorized merge and source-freeze steps, within the existing local-validation scope. This verdict does not certify target BiSheng/KML qualified execution, cluster performance, scientific accuracy, or observed node/cgroup memory safety.

The original `final-review.md` remains unchanged as the historical review of the previous head. This document supersedes its changes-requested readiness verdict only for the new head above.

## Finding closure

### Former P2: physical allocation RSS collection — resolved

Current source: `circuit/tools/sam_auto/torus.py:300-301`.

The adapter now constructs `scheduler_resources(read_json(attempt/'plan.json'), resources)` and passes that physical allocation view to the unchanged real collector. It therefore uses the same authenticated pre-reserve rank share as submission, allocation and placement preparation. The existing helper deep-copies resources and preserves native planned peaks and ceilings. The separate `replica` comparison remains at line 304; source/executable identities and profile trace checks still execute in the generic collector. Native resources and the shared legacy collector were not changed.

Inspected regression implementation: `test_frontend.py:237-294`. It uses the saved actual C++ torus-even plan, the real generic collector, and explicitly synthetic eight-rank receipts. Tests accept RSS 113, 115 and exactly 120 GiB under the 120 GiB physical share, while rejecting 120 GiB plus one byte. They verify unchanged in-memory resources and exact unchanged bytes for persisted plan/resources, unchanged planned peak reporting, and memory_status=NOT_VERIFIED. Separate tests reject source/executable identity mismatches and modified trace data; direct legacy collection retains its original 114 GiB limit.

The decisive red log shows the 115/120 GiB cases failing against the former native limit. The green log passes the boundary checks. This directly covers the production-contract mismatch found in the first review.

### Former P2: final moment/checkpoint amplitude binding — resolved

Current source: `circuit/tools/sam_auto/torus.py:174-175`.

After the existing finite-string validation, the checkpoint now requires its final `log_amplitude_scale` to equal the last moment's scale. Exact string comparison is appropriate for these two outputs: `sam_torus_product_service.cc:31-33` delegates moment decimal formatting to `RingCheckpointLongDouble`, also used by checkpoint state serialization at `ring_checkpoint.cc:35`. The same final state supplies both values; the producer does not change that state between the last boundary measurement and final checkpoint publication.

Inspected tests: `test_frontend.py:216-235`. The complete fixture first passes. A last-moment-only mutation from `"0"` to `"99"` now raises the intended mismatch error. NaN, Infinity, invalid text and a non-string numeric value also reject. The red log records the former missing exception; the green log records the repaired rejection.

This fix binds duplicated final-state metadata without floating-point conversion, extra tensor operations, numerical norm revalidation, or a norm=1 assumption. The broader log-normalization formula was inspected as producer context; the narrow fix intentionally does not add a new derived-numerical-tolerance validator, consistent with the parent scope clarification recorded in `fix-report.md` and the original brief's no-extra-numerical-calculations constraint.

## Scope and evidence assessment

The actual Git diff contains only `circuit/tools/sam_auto/torus.py`, three inserted lines and one replaced line. It does not modify schema dispatch, scientific planning, resource reconciliation, scheduler rendering, qualification manifests, CLI/controller behavior, failure orchestration, native sources, or documentation. The positive full-feature coverage and qualified-execution limitations recorded in the original review therefore remain applicable. No new pipeline or shared legacy behavior was introduced.

Read and inspected: `fix-brief.md`, the repair diff package, `fix-report.md`, exact new test code, decisive red/green logs, full frontend log, `fix-verification.json`, and parent `final-assembly-verification.json`. Evidence records:

- Focused repairs: 5/5 tests passed, with expected pre-fix red failures.
- Full frontend regression: 27/27 passed, including the original 22 tests.
- In-memory Python syntax compilation, LF and diff whitespace checks passed in the retained fix verification.
- Final parent assembly: 639 files; 555 native-closure files unchanged from baseline; actual assembled CLI help exit 0.
- Existing native planning integration remains applicable because neither planning nor native code changed in this repair.

The reviewer independently read current HEAD and clean status (tool chunk `331987`) and checked current SHA-256 values against the retained fix inventory (tool chunk `e86520`). All five listed production/native files, three decisive test logs and `test_frontend.py` matched. Current torus.py SHA-256 is `4ada9ab4bba8bbf05cddf90a862ff590d4e30adb7013f15653d1d9bcaced89b6`.

No passed suite was rerun by this re-review. No source, Git index, HEAD, native artifact, original review, or remote state was changed. Only this separate re-review report was written. The parent remains responsible for merge, final freeze metadata and authorized cleanup; those intentionally pending delivery actions are not unresolved code-review findings.

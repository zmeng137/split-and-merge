# Swap/Torus and Sycamore source freeze — 2026-10-19

Base: `79d96267eba9ba82829575890e48decafdef2edc`. This record summarizes development/target evidence; raw logs, scientific tensors, test programs and build products are not source deliveries. Final source integration and original target runs are distinct validation scopes.

## Selected implementation

- Torus: canonical open-MPS swap evolution and direct norm2/mz/mz2 measurements. Remove the old cyclic ring evolution, asynchronous MC and full-wavefunction measurement implementation, CLI and build inputs. Reject old `sam.torus_ising.v1`; current scientific input is `sam.swap_ising.v1`.
- Preserve wide-matrix conjugate transpose → distributed QR → restored factors; compute groups separate from retained storage groups; bounded batched routing and moment geometry selection. No routing rollback was needed to resolve the measured regression.
- Launch repair: native exec uses `UCX_IB_FORK_INIT=no`, retaining `RDMAV_HUGEPAGES_SAFE=1`. The MPI application does not fork after MPI startup. Same-allocation four-cell comparison isolated repeated libibverbs `/proc/PID/smaps` fork-tracking scans: v14 also slowed when the problematic policy was enabled. The repaired production launcher avoids those scans.
- Publication accepts legitimate zero panels/GEMMs for product-state direct moments, retaining finite values, cadence, identities and shard completeness checks.
- Sycamore: reuse immutable admitted planning; preserve owner-aware direct NEXT output; add `partition_program.unit=rows` alongside columns with the same numerical engine. No forced fragmented compute grid merely to match a subsequent layout.
- Shared failure coordination was moved from the removed Torus service into `sam_product_stage`; shared ownership rules into `native_group_requests`. Original circuit and standalone saved-MPS measurement/Born sampling remain supported. No development numerical oracle runs in the new swap production path; existing necessary fail-fast checks remain.

## Target Torus evidence before source integration

The repaired `port-v19.1-fork-policy` native binary is byte-identical to the preceding v19 native binary: SHA256 `7dbd30a95c59b972b71549bab425fcd37646b45d8b65adf51a1e30590c9adb3c`. The repair changed Python launch/publication behavior. v14 comparison binary SHA256: `27a2a6cf025a045caee16df775776b8e7a99292ee0a319322c644b60e630d4c7`.

Completed full 20-step runs, times in seconds:

| sites / job / queue | N/R/T | evolution | measurement | method total |
|---|---|---:|---:|---:|
| 24 / 1928757 / shanghanshu | 10/80/16 | 272.263195865 | 28.758984852 | 301.645248156 |
| historical v14 24-site | 10/80/16 | 288.646285010 | 34.336467272 | 323.577740042 |
| 25 / 1928758 / hpcapp | 14/112/16 | 496.273353787 | 111.963529252 | 609.391456662 |
| historical v14 25-site | 14/112/16 | 446.406446591 | 69.416110048 | 516.724908214 |

Each completed run published 20 steps and 21 measurement rows. Independent Artensor postprocessing job **1928784 SUCCEEDED**; final normalized fidelity was 0.9999999993301794 (24 sites) and 0.9999999999973459 (25 sites). Native consistency tolerance was 1e-9 and reference-observable agreement approximately 1e-8; this is not a 1e-13 state-accuracy claim. The full 25-site method time was still about 17.93% above historical v14 and had cross-allocation/queue confounding.

The later matched four-step job **1928818 SUCCEEDED** on hpcapp, 2026-10-19 18:40:43–18:47:00 China time. N14/R112/T16; identical actual disjoint CPU placement on all 112 ranks, same allocation and effective fork policy. v14 ran before repaired v19.1. The 72 compute task geometries and operation sequence matched the intended prefix.

| four-step scope | evolution | direct measurement | sum |
|---|---:|---:|---:|
| historical v14 prefix | 42.913977150 | 5.229864864 | 48.143842014 |
| repaired prefix | 36.682296991 | 5.074185344 | 41.756482335 |
| contemporary v14, first in allocation | 148.209567372 | 52.515665626 | 200.725232998 |

Scope: evolution indices 0–3, measurement indices 0–4; excludes queue, launcher, final export and record I/O. Repaired sum is 13.27% below historical v14. This met the user's prefix-speed publication gate. Fixed order and first-use effects prevent interpreting the contemporary ratio as a code-only speedup. It does not supersede the full 20-step comparison. Max norm2/mz/mz2 difference was <=7.66e-15 versus contemporary v14, <=1.31e-14 versus historical prefix.

The second queue comparison **1928808 SUCCEEDED** on shanghanshu, 2026-10-19 19:01:15–19:05:39 China time. Both cases completed four steps / five measurements at N14/R112/T16 with identical disjoint actual binding on all ranks and identical operation sequences. Same compute+measurement scope:

| shanghanshu four-step comparison | evolution | direct measurement | sum |
|---|---:|---:|---:|
| historical v14 prefix | 42.913977150 | 5.229864864 | 48.143842014 |
| repaired prefix | 33.529480105 | 4.851628708 | 38.381108813 |
| contemporary v14, first in allocation | 78.025929073 | 25.096901568 | 103.122830641 |

The repaired prefix is 20.28% below historical v14. Its total method time including record/export is 38.901345805 s. Scalar differences have the same <=1.31e-14 historical / <=7.66e-15 contemporary bounds. This independently reproduces prefix recovery on the second queue, while retaining the fixed-order cold/warm and full-20-step limitations above.

56-site performance under the repaired fork policy remains **NOT_VERIFIED**. A separate hugepage probe failed at mmap with ENOMEM before registration, so it did not establish large-registration behavior. Running/pending remote jobs and frozen installations were not changed by this source publication.

## Sycamore development evidence before source integration

Planning/NEXT changes: strict GCC/Clang checks of 24 native units, 17 Python tests and 15 bounded MPI runs over 1/2/4/5 ranks; independent dense oracle tolerance 2e-12. Full resource plans for 54-site chi=3800 T16 N80/R640 and chi=5000 T32 N112/R896 were unchanged. Direct NEXT output reduced the compared transient layout allocation count from 5 to 4. Target full-scale performance is **NOT_VERIFIED**.

Row/column partition changes: 8 numerical cases (5/9/10/14 sites, each orientation), R8/T1, 20 layers, against an independent dense complex state. Normalized-overlap error <=2.5e-15, relative L2 <=2e-14; acceptance remained |overlap−1|<1e-13 and L2<1e-10. Site-flip negative controls failed as intended. A 14-site row-layout checkpoint resumed across layout changes and matched the dense reference and uninterrupted execution. Eighteen input/plan checks plus 10 tests / 44 assertions passed on the row-only development source; strict GCC complete x86 build and Clang checks passed there.

54-site row partitions [4,2,3] ↔ [3,2,4] produce physical blocks [24,12,18] ↔ [18,12,24]. For the exact sequence `ACBD` repeated five times, the plan has 9 regroups / 18 split SVDs. These counts do not replace the user's different historical layer sequence with 28 SVDs and are not timing estimates.

## Final publication candidate validation

- Existing direct-adapter development suite: **21 tests passed** against the assembled candidate.
- Existing placement/fork-policy development suite: **15 tests passed** against the assembled candidate.
- Scientific-first regression: four invalid platform configurations failed before scientific planning in the RED run; after repair all four retained scientific evidence and a failed preparation receipt. The 21 direct-adapter tests passed again.
- Full strict GCC production circuit build/link passed; actual native CLI checks passed for swap and 54-site row-partition scientific plans, rejected the retired schema and all four retired commands. Local Clang 21 checked 31/33 changed native units successfully; two were blocked solely by the local missing OpenMP header. Complete strict Clang with installed OpenMP, standalone measurement and x86 builds are required in current-head Gitea CI before merge, not waived.
- Source composition uses the original collision-rejecting assembler after removal of the obsolete heterogeneous-MC overlay. Final review had no remaining Critical/Important findings.
- CI exposed a source-composition mismatch: standalone measurement compiled the circuit resource planner against older component declarations and SVD policy. The selected planner headers and JSON implementation now live once in `common/`. The unchanged runtime tile selector was extracted into its own shared translation unit; standalone measurement and checkpoint-overlap builds link that helper without the unused full circuit planner. Measurement keeps its existing SVD implementation and policy. All build gates remain required.
- No final-tree full-scale cluster deployment or new scientific production run is implied by build/CI success. Actual cgroup peak memory remains **NOT_VERIFIED** without valid per-node cgroup evidence.

## Executable naming maintenance — 2026-10-21

Corresponding platform builds now expose `sam.out`, `sam-context.out`, and `sam-qualify.out` according to their roles; the already neutral `sam-measure-bench.out` and `sam-checkpoint-overlap.out` retain their names. The x86 installer preserves the build filenames. Current build, launch, submission, progress-stage, CI and documentation references were updated. The historical repair tool tied to commit `1978623` deliberately retains that accepted package's names and hashes.

The production telemetry fragment extends the single main link recipe. Its observer remains in `sam.out`, and a link-context stamp invalidates the cached link when wrapper flags change. A development regression first failed because `sam.out` was absent, then passed real native ordinary/instrumented/ordinary linking with observed results 1/2/1; unchanged mode avoided unnecessary relinking.

Validation used the local source edits on parent `1cb090f8fefafec0892c7d310eb79bab39c5059e`, bound by a separate full source SHA256 snapshot. On local Linux with GCC 15.2, strict O0 circuit/context compilation and strict O2 x86 circuit, qualifier and standalone measurement compilation/linking passed. All six original I/O/MPI observer symbols were present. The actual LingSheng make recipe retained the HPCKit compiler/provider configuration and produced the two new filenames; this was recipe validation, not target-platform compilation.

- Python syntax: 119 files; JSON parsing: 22 files; shell syntax: 9 scripts passed.
- Numerical source audit: 606 C++/header/implementation files unchanged; three other native files differed only in executable help text or comments.
- New-name native scientific planning passed for 9-site Sycamore and 3×3 Torus. The x86 and generic product emitted identical Sycamore scientific plans. Torus installation-manifest authentication, swap-plan/swap-run command construction and Sycamore submission-script rendering passed.
- Actual x86 installation at R8/T1 completed the existing four independent qualification scenarios with zero failures. The installed `sam-submit` then ran the documented 9-site, five-cycle Sycamore case to `COMPLETE` using `sam.out`.
- Independent read-only review found no blocking naming defect. The source manifest was refreshed after the final documentation edits. Development checks remain outside the production source inventory. The staged source hashes were rechecked, evidence was retained, and this round's 471 temporary native products were removed after verifying no test process remained.

BiSheng/HMPI/KML compilation, Torus numerical execution on LingSheng, external deployment-adapter integration and cluster production jobs were not rerun. This maintenance does not extend x86 to Torus. The external campaign adapter must register `sam.out` and `sam-context.out`; the integrated build rejects an old adapter before compilation. Existing frozen installations and job receipts were not modified. Local test logs and receipts are retained in the parent workspace's `reports/sam-binary-names-20261021` directory.

## Unified run interface — 2026-10-21

The public circuit entry is `sam.out run --plan PLAN [options]` on both platforms.
Each platform prepares its own plan. x86 consumes its existing `launch.json`
(`sam.x86.launch.v1`) and sibling `job.json`, retains `--job`, accepts the shared
LingSheng option names, and ignores the documented platform adapter arguments.
The existing 1N/8R/1T, site limit, local qualification and memory checks remain.
Layer-gate and performance-profile arguments are still effective. The x86 guard
binds the plan's job SHA-256 to the exact bytes already read by the shared MPI
entry; it does not reread the job. The submitter still verifies the full frozen
attempt, installation and current resource capacity before launching MPI.

Both platforms use the shared syntax parser. LingSheng authentication and
numerical execution are unchanged. Explicit job-option forwarding also keeps
plan-receipt arguments in the platform adapter, fixing their previous accidental
forwarding to the lower job parser. Torus retains `swap-run` and its exclusions.

Validation used a 792-file SHA-256 source snapshot on parent `796c6a1`; the
merged main commit `28276e4` has the identical source tree. Evidence is in the
parent workspace's `reports/sam-run-cli-20261021`:

- The old x86 parser rejected the shared run arguments in the recorded RED test;
  the new shared parser/adapter passed 39 checks, including invalid arguments,
  repeated qualifications, effective shared options and frozen-plan rejection.
- Strict GCC 15.2 builds passed for the generic LingSheng circuit/context and
  x86 circuit/qualifier/standalone measurement. The two new parser/adapter units
  also passed strict Clang 21 syntax checks using the installed GCC 15 library.
- The actual installed x86 binaries passed four independent qualification cases
  with zero failures. The new `sam-submit` plan route completed the documented
  9-site, five-cycle Sycamore case. Direct `--plan` and legacy `--job`, each with
  all compatibility arguments pointing at nonexistent platform files, also
  completed at R8/T1 and published performance records.
- Nine additional integration cases passed: both successful routes, changed-job
  digest, foreign-plan schema, wrong MPI size, mixed plan/job modes, mixed valid
  and invalid per-rank syntax, unknown option, and Torus circuit-only option
  rejection. Failed runs did not publish success receipts.
- Sycamore scientific plans matched across the platform builds. Torus 3x3
  scientific planning, manifest/launch command construction and submission
  rendering passed. Independent read-only review found no blocking issue.

The local MPI launcher crashed with signal 11 for colon-separated MPMD commands,
including a `/bin/true` control with no SAM code. The mixed-rank negative tests
therefore used one MPI launch with a developer-only rank argument dispatcher;
both rejected cleanly without a hang. This did not require a production change.
Initial Clang discovery selected an incomplete GCC 16 installation; explicitly
selecting the existing GCC 15 installation resolved the missing standard header.
No system toolchain or library was modified.

Test receipts were retained and 474 owned native products were removed after
checking that no test process remained. Developer checks are outside this source
inventory. BiSheng/HMPI/KML compilation, LingSheng/Torus numerical runs and full
external deployment were not repeated; x86 Torus support and performance claims
are outside this change. No installed production binary or remote job was changed.

## Native x86 plan interface — 2026-10-21

This completes the planning stage omitted by the preceding run-only change.
Both circuit binaries expose `plan --job J --deployment D --output P`, followed
by `run --plan P`. The shared plan parser and deployment decoder retain common
flag and budget semantics. x86 emits `sam.x86.launch.v2`, `P.job.json`, and the
common resource fields N/R/D/T = 1/8/8/1 with bounded per-rank/node memory.
Job limits tighten deployment limits before applying the existing headroom
calculation. Unconfirmed deployment templates are rejected. Python submission
calls the native planner and freezes auxiliary evidence in `prepared.json`.
Legacy v1 prepared submissions still run through `--job`; direct native v1
plan callers regenerate their plan. x86 checkpoint resume is explicitly
unsupported rather than silently restarting. Torus keeps swap-plan/swap-run.

Validation on local GCC 15.2/Open MPI/OpenBLAS, parent `1efb9a7`, used a frozen
796-file source snapshot; evidence is retained outside the production tree in
`reports/sam-plan-cli-20261021` in the parent workspace:

- Baseline executable reproduced the missing plan command. A second failing
  regression exposed ignored nonzero deployment headroom; this was fixed by
  reusing the existing bounded ceiling calculation. Independent review also
  caught the unconfirmed-site flag; both findings were fixed and re-reviewed.
- Strict GCC O2 x86 circuit/qualifier/standalone measurement and O0 generic
  LingSheng circuit/context builds passed. New/changed parser/planner units
  passed strict Clang 21 syntax checks; 41 focused argument/plan checks passed.
- Actual installation passed its four independent numerical qualification
  cases. Scripted preparation invokes native plan, then the installed submitter
  completed the nine-site, five-cycle Sycamore job. Direct native plan/run with
  every compatibility option and legacy job mode also completed.
- 33 native integration cases passed, including common CLI errors, headroom,
  companion digest/resource/schema rejection, multiple output names, exclusive
  publication, scientific report binding, unsupported resume and MPI rank count.
  The LingSheng circuit planner and its native verify-plan passed unchanged.
- Seven additional checks covered a complete legacy v1 --run-prepared job,
  saved-MPS standalone measurement completion, native Torus 3x3 swap planning
  and its current Python plan consumer, Torus circuit-option exclusion, job
  memory cap tightening and LingSheng rejection of an unconfirmed deployment.
- The first submit test hit the existing available-memory-decreased guard.
  The developer harness then limited its admitted test budget to at most 1 GiB
  per rank, below the real host admission; the real launch still rechecked host
  capacity. No production resource guard was weakened. Torus tests use its
  resident deployment policy and v2 plan consumer, not circuit verify-plan.

No calculation kernel was changed. BiSheng/HMPI/KML target compilation and
LingSheng/Torus numerical execution were not rerun. These local results do not
establish cluster deployment, peak memory or performance. Developer tests and
their fixtures remain outside the production source inventory.

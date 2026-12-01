# SAM General ZN Optimization Handoff

## 2026-11-25 Measured resource planning and launch hand-off

This change merges the general cost model, automatic core subgroup and their validated certification/memory-admission dependencies into a separate PR. For the current order-300k case with the same input/effort/precision, 24 nodes beat 35 nodes, and this is used as narrow-neighborhood priority evidence; other configurations are labeled cost-model estimates, to be updated later in `zn_resource_calibration.h`. Fixed N is supported; the ordinary and direction-conversion entry points share one ranking, and single groups keep the real parent grid. `zn_resource_launch.py` validates scientific identity and the original memory budget, then generates the existing native config/environment; it does not submit jobs.

Sources are in the [condensed acceptance](records/zn-resource-planning/acceptance.json); entry points and scope are in [resource planning](docs/zn-resource-planning.md). This change excludes the checkpoint/ZZ experiments, the un-run NUMA binding scheme and other projects. This round only did local validation; the Lingsheng core-hour quota is rejecting new jobs, so there is no new HPC ID. Linux/MPI CI on the exact PR commit must still pass; local timing does not guarantee whole-trajectory optimality.

## 2026-11-17 Input routing and per-step saving

On top of the previously selected mainline, this implements bounded sector input routing, range-stage cache admission, per-block asynchronous saving and cross-resource resume. After each step's new MPS is persisted, it replaces this task's old save; physical truncation and the randomized SVD certification/retry policy are kept. The target-platform build and 16 independent small-system controls passed; the first-step MPS of the χ16384 configuration has been saved, and the production resume 2150149 passed about 10 minutes of startup observation; monitoring stopped at 08:57 CST; the last observed point was step 2 OP104, with no observed full fallback on large matrices; the OP126 speedup is not yet verified. Exact identities, resource starting points and unverified boundaries are in [this round's handoff](records/zn-checkpoint-routing/HANDOFF.md); configuration entry points are in [Per-step saving and resume](docs/ZN-CHECKPOINTS.md).

The sections below keep the sources and results of their own dates and must not be taken as the latest job status.

## 2026-11-16 Selected mainline sync

The current version is `sam-v26-combined-20261115`, from `4861e8bb294a3856bcddf18252d726ccc6a94e9c` on private GitHub `feature/sam-measurement-adaptive`. 710 production files match one by one, using the existing stable `common/` and `circuit/` directories; it includes the earlier PR #38 optimizations. Parameters, historical acceptance and unverified boundaries are in [Adaptive SVD and measurement](docs/ZN-ADAPTIVE-SVD-MEASUREMENT.md); the exact mapping and this round's checks are in `records/mainline-adaptive-svd/`.

This is a source and handoff publication; it does not switch 2130898 and does not submit or restart HPC jobs. Native compilation/cross-node/χ1024 ten-step evidence comes from historical 2131400/2131369/2131421; full Linux/MPI CI of the current PR and the benefit for full large-χ evolution are validated separately. Earlier records must not be taken as this round's live job status.

## PR #38 historical handoff

The 2026-11-13 mainline optimization is based on `b355ec2744de77826344cffdcf6daf200c681c89`, keeping PR #37, two CI fixes and the mainline's existing independent experiments. Design, switches and validation limits are in [General ZN mainline optimizations](docs/ZN-MAINLINE-OPTIMIZATIONS.md); production source hashes and small-sample qualification records are in [validation.json](records/zn-mainline-optimization/validation.json).

Full qualification 2117461 succeeded. Production 56-site jobs 2117617/2117618 passed about five minutes of startup checks; there are no complete performance results yet. Physical peak memory is unverified. The PR #37 handoff below is the historical record of an earlier baseline.

## PR #37 historical handoff

2026-11-12, Beijing time. This branch only delivers the general ZN randomized SVD fallback improvements, communication/measurement reuse and center QR/LQ sector parallelism. Based on Gitea mainline `73582cf624b0e969217902d9b19bf1841d997242` (PR #35); 55 production files come from the frozen source archive that was run; the Z₂ experiments were not merged, and the existing main branch was not replaced.

Source entry points and switches are in [ZN-SVD-COMMUNICATION.md](docs/ZN-SVD-COMMUNICATION.md); parameters and condensed evidence are in `records/zn-svd-communication/`. Other experiments in the working tree and old privately synced branches are still kept; this branch must not be understood as all SAM experiments having been merged.

## Source identity

- Numerical source manifest SHA256: `21eee9bd27e8fe9203bc6bd5fdd469d83f4d35d3f1bac8b821ca6388b73d7c41`.
- 693-file archive SHA256: `eef6d478175a244c7085a3eb1a2ea35837a596414c78f40093484f72256f8757`. The archive itself is not uploaded; the current source and source mapping are recorded by `production-closure.json`.
- Binary SHA256 reused by 2106603 and 2107177: `7172ffc1ff41b766ade4ff4a5d85639c64a3d02c33fbacb0604f2953e98b43df`. Binaries are not uploaded.
- The original build used a separate site profile override: archive `8c692e535eaaa12f4da457893a945313d54883b78734d6171412fbcc6b1cce95`, as compiled `ccaa3918f2cc5c8c93be57680092b4b67c86e38aa765cfbda7e9bf36dcc559fe`. The as-compiled configuration is saved in `records/zn-svd-communication/build-profile.mk`; full provider identity is in `production-closure.json`; KService uses neon, BLAS still uses the original sme multithreaded library.
- The old source_commit field `3a8cf1220e69219120184a323fe11813ba979dff` is a v8 source identifier and does not represent later dirty-tree changes; per-file hashes must be checked as well.

## Existing results

| Job | Scope and conclusion |
|---|---|
| 2098507 | 56-site/χ1024/tol1e-10, 3 steps. Full launcher 963.815597 s, native 933.544813 s; of 60 cuts, 33 randomized, 26 direct full, 1 randomized-then-full (OP60). 40 cuts did not reach tol because of the χ hard cap. |
| 2103787 | Two-node center-move independent validation succeeded. Independent merged-state and orthogonality gates 1e-10, max errors 9.1614e-16 and 1.5754e-15; four finite synthetic performance cases about 4.02–7.08×. |
| 2105349 | Saved-matrix same-input precision passed; the 1e-3 guard band avoided fallback on all seven sectors, distance 3.1769e-14, weight difference 5.4778e-15. Adaptivity off; does not prove a strict 1e-5 bound for arbitrary input. |
| 2106603 | 56-site/χ1024/tol0, 3 steps succeeded, 936.502592 s; 40 randomized, 17 direct full, 3 randomized-then-full. No full fallback on the 23 large cuts; OP60 accepted after 512 width 8 rounds → 512 width 12 rounds → 615 width 12 rounds. |
| 2107177 | tol1e-10 full three steps succeeded, 808.818288 s; 34 randomized accepted, 26 direct full, 0 randomized-then-full. OP60 accepted on the first 512 width/8 rounds; the two-level retry was not triggered. |

2106603 is 1.9773× faster than the earlier 2093743's 1851.747935 s, but only 2.8338% faster than the recent 2098507. tol0 raised the early retained state from 99→128 and some sectors from order 1812→2344, crossing the 2048 randomized admission gate, which added small-block fallbacks at OP25/29/33. Time differences under different input loads must not be attributed entirely to communication or boundary certification gains. 2106603's third-step mz/mz2 max differences from the old reference were 5.16e-8/1.31e-7, passing the original regression gate; there is no independent full-SVD fidelity reference for the final state of the whole trajectory.

## 2107177 completion check

Started 2026-11-12 18:39:37, finished successfully 18:54:52; collected read-only at 18:57 after the user's notification. 240 operations, 60 splits, 4 measurement points, exit 0 from 256 ranks, and final save metadata/payload sizes all passed. 21 downloaded files were SHA-verified; a further re-read of 1540 rank logs/metadata exactly reproduced the existing results. No MPS was re-executed and no new job was submitted.

Configuration: 7×8, single_columns, χ1024, 3 steps, truncation tol1e-10; 1e-3 guard band, two-level bounded retry and center QR/LQ. N16/R256/T16, parent 16×16, tile32, 360 GiB/node, 592 scheduled CPUs exclusive, 256 actual compute CPUs/node, q_hpcapp. The program is byte-identical to 2098507; the two runs are still a historical comparison across different allocation dates and 440 vs. 360 GiB requests.

| Measure | 2098507 | 2107177 | Time reduction |
|---|---:|---:|---:|
| Production launcher wall clock, including startup/final save, excluding compile/smoke | 963.815597 s | 808.818288 s | 16.08% (1.1916×) |
| Native run | 933.544813 s | 759.043147 s | 18.69% (1.2299×) |
| Cumulative per-operation max-rank timing | 933.358913 s | 743.826640 s | 20.31% |
| Cumulative center operations | 37.041568 s | 26.718223 s | 27.87% |

Of 60 cuts, 34 randomized accepted and 26 direct full; randomized-then-full fallbacks were 0; all 21 large cuts with short side ≥18000 were randomized accepted. The old sole fallback OP60 dropped from 259.099989 to 23.040762 seconds, passing on the first 512 candidate/8 rounds, with guard-band distance bound 9.885018e-4≤1e-3. The two-level retry was not triggered this time; only the earlier tol0 2106603 actually validated the two-level success path 8→12→width 615. The savings this time must not be attributed to the added iterations or widening.

OP60 saved 236.059 seconds, but other operations together increased by 46.527 seconds, so operations net saved 189.532 seconds in total; the launcher net saved 154.997 seconds. Although cumulative center time dropped by 10.323 seconds, there is no single-factor communication ablation, so the overall change must not be credited entirely to communication optimization or solely to fewer fallbacks.

Precision: final-step mz/mz2 absolute differences from 2098507 were 5.28725e-8/4.13191e-8, original regression gate PASS; max normalization error 2.44e-15, retained-spectrum residual check passed. 20 cuts met tol, 40 cuts did not reach tol because of the χ1024 hard cap, 0 undetermined; max actual relative discarded weight 0.00793168. The reference was likewise 20/40. This is regression and local residual evidence, not a proof of final-state fidelity of the whole trajectory against full SVD, nor a per-cut 1e-10 guarantee. Peak memory is still NOT_VERIFIED.

Condensed machine record: `records/zn-svd-communication/validation.json`. Remote retained directory `/home/share/fangtianyao/sam-56-center-combined-20261112-v12.3`, deployment SHA `8b42db37c018fb506dde57915fc29d3842d337ea6aa9653636182f8ed99e13bd`. This round's 8 portable controls passed in parallel with 4 workers; fixed a problem where the coordinate control failed to link two existing implementation units; numerical sources unchanged. Full Gitea CI is accepted separately on the exact commit; publication does not mean merged.

## Failure lessons and open items

- 2105990's compile and smoke passed, but production cross-node environment validation failed: Donau re-injected five known HPCKit variables. The fix only normalizes these exact values; unknown/wrong values are still rejected; 2106349 two-node positive/negative cases and the 2106603 full trajectory passed. Do not revert this launch fix or open up all environment variables.
- The actual 608-core/0-reserved and 592-schedulable/16-truly-reserved layouts are allowed; do not artificially add reserved cores again. OK does not mean no jobs; nodes must satisfy the current CPU, memory and exclusive requests. Queuing is not failure and does not trigger automatic resubmission.
- The current 1e-3 guard band is an explicit experimental policy; the default strict gate is kept. The net benefit of the full-fallback `near-square` core, single/double-column full same-precision comparisons, and overall R/T and grid tuning are all pending.
- Physical node peak memory is `NOT_VERIFIED` and cannot be replaced by a sum of RSS or static estimates.
- Do not automatically submit, restart or cancel remote jobs or resume monitoring from this handoff. New computations proceed under the current user's authorization; this Git publication does not touch any job.

Raw evidence stays locally in `reports/sam-56-center-combined-20261112/`, `reports/sam-op60-matrix-replay-20261112/`, `reports/sam-zn-center-parallel-20261112/` and the remote private directory above. Git only stores current source, necessary tests, parameters and condensed conclusions, not raw output, saved states, credentials or duplicate source packages.

## 2026-11-13: PR37 portable entry point CI fix

The original head 9c5cd90's CI run999/job2590 failed in the portable controls step, missing common/sam headers. The cause was that portable.py misidentified the existing circuit/sam local overlay as a complete assembled view; the earlier Windows validation helper specified common/sam directly and did not cover the real entry-point path selection. Now the canonical common/sam is preferred, and the assembled view still uses its own sam/.

The original failure was reproduced through the same portable.py entry point; after the fix, both the canonical and assembled layouts passed 8 controls each in parallel with 4 workers; strict warnings and floating-point options unchanged. The 693 numerical source members are byte-identical, so there is no need to rerun MPS or change the original precision conclusions. Condensed red/green evidence is in records/zn-svd-communication/ci-repair.json. The same PR37 was resubmitted; full CI must be judged by the actual Gitea checks on the fix commit, and a local pass does not substitute for it.

### Follow-up fix for the old tolerance test interface

The new CI run1009/job2632's 8 portable controls passed; the assembled old tolerance_policy_test.cc still called a removed post-processing interface and then failed. Only that test was updated to the current full-norm-based SelectZnPrefixTruncation, keeping acceptance of omitted spectrum, hard χ cap, whole-cluster/conflict, Dmin and invalid tolerance; the 3 related CI controls passed locally in parallel. The 693 archived source members, numerical parameters, strict warnings and CI steps are all unchanged; full CI is still judged on the latest head.

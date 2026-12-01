# Linux x86 Adaptation and Validation Record

Date: 2026-10-09. The adaptation adds a separate x86 build, install qualification and JSON launch entry point; it reuses the existing distributed numerical kernels, the whole task is R8T1, at most 27 sites, torus not supported, and Lingsheng N/R/T tiers are not used. ScaLAPACK/OpenBLAS/MPI must be installed separately; the source repository does not carry their binary packages.

## Target host validation that was run

Ubuntu 22.04.5, AMD EPYC 9555, GCC 11.4, Open MPI 4.1.2, OpenBLAS 0.3.20, ScaLAPACK 2.1.0 LP64. ScaLAPACK was installed in a user directory; strict compilation passed. Real 8-rank, 2×4 grid, non-divisible tile=3 independent analytic/scalar reference checks: PZGEMM max relative error 7.6682e-16, PZGESVD singular value relative error 1.2298e-15, reconstruction relative error 1.3246e-15. Install qualification summarized 498 passed assertions, binding the application and the hashes of the dynamic libraries actually loaded.

5-site end-to-end computation and standalone measurement completed; 273 fixed queries against an independent dense reference, max absolute error 3.3306690738754696e-15. Two runs of 512 Born samples each gave identical results with the same seed. 19 Python tests covering input, resources and the delivery package passed.

The 20-layer standard circuit used pattern `ABCDCDABABCDCDABABCD`, fSim theta=0.73, phi=-0.19, chi_max=16384, trunc_tol=1e-15; each configuration measured once.

| Test | Seed | Actual max chi | Total time | Absolute difference of normalized complex overlap from 1 |
|---|---:|---:|---:|---:|
| 21-site, 434343 | 2026081904 | 1024 | 14.751072 s | 2.71909e-16 |
| 27-site, 545454 | 2026082205 | 8192 | 2231.452392 s | 1.91680e-16 |

Neither had log-visible truncation loss, and both satisfied overlap difference below 1e-13. The independent reference is the complex128 full state of Artensor `11f10a52313fa8b314b233c86c9af80e68ceb55a`; all 2^21/2^27 amplitudes were checked, with bit order and Schmidt weights handled explicitly and overlap not clipped. The reference was computed on another machine, so its time cannot be used for same-machine performance comparison. Phase-aligned vector L2 differences were 3.15235e-14 and 1.05286e-13 respectively, a different metric from overlap. The 21-site wrong-state negative control correctly failed.

The largest 27-site 8192×8192 core PZGESVD took 1127.253204 seconds; final norm and normalization took 455.569861 seconds, with norm contraction executed only on rank 0. Overall job peak memory is **NOT_VERIFIED**, and passing these two inputs cannot be generalized to arbitrary 27-site parameters or deeper circuits.

## Provenance and validation boundaries

The remote measurements above used the source delivery package SHA256 `2dc7268757de8e518d59fd0c032feb173a6d2aa80559ac30983b243f909c1ab9`, whose source baseline is `b79d2ce359c27c1c520db5cb5443aa5281d49c7d` plus adaptation changes. This commit is based on Gitea trunk `afcdd4c3049507f7237d86e03e3224db001c8562`; the committed source trees of the two are identical.

This round keeps the tested x86 adaptation source and, after commit review, fixed a launch memory admission condition: if 180 GiB was approved with 200 GiB available at preparation, and availability drops to 190 GiB at launch, it must be rejected according to the new 171 GiB safe allowance, rather than released after deducting only a fixed 4 GiB. This shared launch check covers both computation and standalone measurement and does not change input, R/T or numerical algorithms. The new regression first reproduced the failure and passes after the fix, also checking that launch still works when memory is unchanged or increases.

The first CI's x86 O2 build on GCC 13 hit an existing routing template's `std::optional` empty-value payload warning (`-Werror=maybe-uninitialized`); local GCC 13.4 reproduced it too. The private routing parameter was changed to two always-initialized fields, indicating whether a single target is specified and its rank; after the fix both the computation and measurement source files pass GCC 13 O2 strict compilation. Reviewing all 17 call sites one by one confirmed that the meanings of default empty target, explicit empty target, rank 0 and non-zero targets are unchanged, and the Gather/Scatter/Alltoall selection, payload and exception boundaries are unchanged; optimization level was not lowered and warnings were not disabled. This is another source difference from the historically measured package, and the large scientific tests above were not rerun.

The remote package additionally contained three pre-existing profiler header changes: `factor_stage_profile.h`, `live_probe.h`, `native_operation_profile.h`. These belong to separate log rate-limiting work and are not brought in by this commit, which keeps the trunk's logging implementation. They did not replace numerical kernels but may affect logging overhead, so the times above are historical measurements of the specified delivery package and **are not exact performance results of this commit**. The launch check fix has not yet replaced the install on the target host; a deployment update requires regenerating the install qualification record.

SHA256 of the final MPS:

- 21-site: `9068187b495610dcc65d7145aa896e552ed581e6c9d07b9b52b7a2dad78f012e`
- 27-site: `2af3047c2886db53cc63a63195a10eedc8f9a25c2777c2e7e87c911089c224ad`

Local raw computation results and downloaded packages were deleted at the user's request, keeping detailed test records; this repository only commits this summary, not raw logs, test data, MPS or archives.

## Pre-commit review

21 Python regressions run against a separate commit worktree passed (including the existing 19 and 2 new memory re-admission checks). The memory margin issue found by an independent read-only review was fixed, and re-review found no remaining Critical/Important issues. The routing parameter compatibility fix was also independently reviewed with no blocking issues. A Windows sandbox temp-directory permission failure and a failure from missing a helper module when moving tests are both kept in local records; final validation was done on Linux. CI adds builds of x86 computation, standalone measurement and the install validation program plus Python entry-point checks, and runs strict Clang checks on both routing implementations; merging is only allowed after CI succeeds on the current commit.

# QR: communication inside ScaLAPACK and the SAM wrapper

Measured 13 November 2026, job 2115740.
Allocation: cn12060 32 32.

Frozen 7x6, chi256, two-step trajectory; one thread per MPI rank.
All components in each case use the rank with maximum accumulated subspace time.
MPI communication API time includes waiting and progress. It is nested inside elapsed time.
Pack/Unpack is separate local work. The remaining time includes uninstrumented metadata and copying;
it is not a measurement of pure arithmetic. Wrapper time includes profiling bookkeeping.

## 16 MPI ranks

Selected rank: 9; QR calls: 672; accumulated QR elapsed time: 13.502875 s.
Intercepted communication API time: 8.956090 s (66.33% of QR).

- sam_wrapper: 1.558084 s elapsed; 0.773032 s communication (49.61% of region); 0.000000 s Pack/Unpack; 0.785052 s remaining.
- pzgeqrf: 8.335899 s elapsed; 6.380444 s communication (76.54% of region); 0.007552 s Pack/Unpack; 1.947902 s remaining.
- pzungqr: 3.110469 s elapsed; 1.738125 s communication (55.88% of region); 0.000000 s Pack/Unpack; 1.372344 s remaining.
- pzgemr2d: 0.422564 s elapsed; 0.015350 s communication (3.63% of region); 0.000000 s Pack/Unpack; 0.407214 s remaining.
- pzgeqrf_query: 0.054068 s elapsed; 0.033071 s communication (61.17% of region); 0.000000 s Pack/Unpack; 0.020996 s remaining.
- pzungqr_query: 0.021792 s elapsed; 0.016068 s communication (73.73% of region); 0.000000 s Pack/Unpack; 0.005724 s remaining.

Vendor calls and queries account for 91.37% of intercepted QR communication time; the SAM wrapper accounts for 8.63%.

Across individual ranks, the vendor share ranges from 89.91% to 97.97%. These are per-rank ratios, not a sum of rank times.

## 32 MPI ranks

Selected rank: 7; QR calls: 672; accumulated QR elapsed time: 12.179485 s.
Intercepted communication API time: 8.746549 s (71.81% of QR).

- sam_wrapper: 0.870137 s elapsed; 0.424875 s communication (48.83% of region); 0.000000 s Pack/Unpack; 0.445262 s remaining.
- pzgeqrf: 8.372087 s elapsed; 7.063430 s communication (84.37% of region); 0.000000 s Pack/Unpack; 1.308657 s remaining.
- pzungqr: 2.254809 s elapsed; 1.164454 s communication (51.64% of region); 0.000000 s Pack/Unpack; 1.090354 s remaining.
- pzgemr2d: 0.580130 s elapsed; 0.021787 s communication (3.76% of region); 0.000000 s Pack/Unpack; 0.558343 s remaining.
- pzgeqrf_query: 0.069931 s elapsed; 0.046050 s communication (65.85% of region); 0.000000 s Pack/Unpack; 0.023881 s remaining.
- pzungqr_query: 0.032391 s elapsed; 0.025951 s communication (80.12% of region); 0.000000 s Pack/Unpack; 0.006440 s remaining.

Vendor calls and queries account for 95.14% of intercepted QR communication time; the SAM wrapper accounts for 4.86%.

Across individual ranks, the vendor share ranges from 87.74% to 95.14%. These are per-rank ratios, not a sum of rank times.

## QR input shapes

For sector matrix A of shape m by n and subspace width w, the two QR inputs are n by w (A^H Q) and m by w (AV).

- Width 128: 2340-4688 rows; aspect ratio 18.28-36.62; 560 QR calls.
- Width 256: 2340-2344 rows; aspect ratio 9.14-9.16; 112 QR calls.

The 32-rank grid is 4 by 8 with tile size 16. Each process column owns 16 columns at width 128 and 32 at width 256.
These are tall, skinny inputs. This establishes geometry, not the performance of an alternative QR implementation.

## Controls and validation

- smoke-7x4-r32: program 115.986150 s; maximum observable delta 7.95e-10; reference `/home/share/zhanglei/mzn/runs/SAM-subspace-20261112/detail-v2/smoke-7x4-r32`.
- 7x6-r32-off: program 742.402373 s; maximum observable delta 4.6e-11; reference `/home/share/zhanglei/mzn/runs/SAM-subspace-20261112/detail-v2/7x6-r32-baseline`.
- 7x6-r32-on: program 747.738800 s; maximum observable delta 1.82e-10; reference `/home/share/zhanglei/mzn/runs/SAM-qr-mpi-20261113/7x6-r32-off`.
- 7x6-r16-on: program 761.390106 s; maximum observable delta 7.11e-10; reference `/home/share/zhanglei/mzn/runs/SAM-qr-mpi-20261113/7x6-r32-off`.

32-rank profiling-on runtime differs from profiling-off by +0.72%. One sequential pair includes run variability; no overhead subtraction is applied.
Every measured rank passed call-count, invocation-geometry, nonnegative-residual, elapsed partition and MPI partition checks.
All runs completed/exported and matched total retained ranks, fallback decisions, and recorded observables within 1e-8.
This is scoped engineering consistency evidence. Single-node, single-sample scaling is not a confidence interval.

Library boundaries are measured directly using linker wrapping. SAM status checks after vendor return belong to the wrapper.
Internal vendor subroutine calls remain charged to their enclosing vendor entry point.
No production algorithm, acceptance threshold, process grid, or scientific input was changed.

Evidence: `qr-regions.csv`, per-case `qr-summary.json`, `progress.json`, `build-identity.json`, and remote rank-local profiles.

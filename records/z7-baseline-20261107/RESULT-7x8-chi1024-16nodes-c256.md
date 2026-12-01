# 7×8 TFIM χ1024 Sixteen-Node Result

Sixteen-node job 2052643 completed 20 steps, 21 measurement points; scheduler terminal state SUCCEEDED, exit code 0, and the full check_run local re-check passed.
Routing is single_columns. M=ΣᵢZᵢ/56; mz=⟨M⟩, mz2=⟨M²⟩. χ is the truncation dimension summed over all Z₇ charge sectors.

| χ | Status / last step | Nodes / MPI×threads | Wall-clock hours | Actual compute core-hours | Max single-rank RSS GiB | Final mz / mz2 |
|---:|---|---|---:|---:|---:|---|
| 256 | complete_20_steps / 20 | 1 / 16×38 | 10.6200 | 6456.98 | 0.90173 | 0.4060809536 / 0.4629643026 |
| 512 | complete_20_steps / 20 | 1 / 16×38 | 34.9888 | 21273.17 | 2.24691 | 0.2175780271 / 0.4223512139 |
| 1024 | complete_20_steps / 20 | 16 / 256×16 | 24.4750 | 100249.79 | 1.49980 | 0.1083606674 / 0.3837201444 |

χ256/512 and χ1024 differ in binary and node layout. The table below only quantifies empirical sensitivity and cannot be interpreted as a strict single-factor χ error or error bound; wall clock at different χ also cannot be taken as an optimization speedup.

| Comparison | Available late steps | Late max Δmz | Late max Δmz2 | Full 9–20 window |
|---|---|---:|---:|---|
| chi256_to_chi1024 | 9–20 | 0.34162768 | 0.18560773 | Yes |
| chi256_to_chi512 | 9–20 | 0.21357028 | 0.10119883 | Yes |
| chi512_to_chi1024 | 9–20 | 0.12805741 | 0.084408904 | Yes |

Comparison against independent ideal values for the first two steps of the same discrete circuit:

| χ | t | Ideal mz / mz2 | Absolute error mz | Absolute error mz2 |
|---:|---:|---|---:|---:|
| 256 | 0.25 | 0.724625490166 / 0.537777059104 | 1.773061e-05 | 1.9953864e-05 |
| 512 | 0.25 | 0.724625490166 / 0.537777059104 | 4.0854596e-07 | 4.4586353e-07 |
| 1024 | 0.25 | 0.724625490166 / 0.537777059104 | 1.9653477e-07 | 2.1309619e-07 |
| 256 | 0.50 | 0.290279310211 / 0.131020783172 | 0.0048502376 | 0.0021030366 |
| 512 | 0.50 | 0.290279310211 / 0.131020783172 | 0.0020070358 | 0.00074358242 |
| 1024 | 0.50 | 0.290279310211 / 0.131020783172 | 0.00068778781 | 0.00026389089 |

Run evidence and resource cost:

- χ256: node cn11370; largest actual charge block 4730×4738 (op 615, q0), corresponding to core 4730×4738, 4×4 grid, 16 ranks.
  Core SVD timing proxy 32346.571 s, 84.61% of launch wall; full split operations 33532.438 s, 87.71%. Max |norm²−1|=1.1e-14.
  Measured process CPU time 5734.54 h; node time 10.62 h; node core-hours including system-reserved capacity 6456.98 h. Independent final-state read-back: PASS.
  binary SHA-256 `d1f613d54a8410ece1025c62f7c82108b4b0b4286b93c430f1e70f03e912bf45`; config `4d16d0cb07a3e9ff3cfb2fa6ce832f6ee554408132006b4024e9d40bf011118e`; program `124fc32990c62df470eb66cb334cef51b494316869de21278dc75c32915cd5d0`.
  compiled commit `0597995a7aec492cd3700d0cab7707ddd431a21f`; declared source bundle `597a07038bf3fed8092d23468a249fa882c21b4a35c5633657f0d3dc19f1dd06` (caller_declared_not_locally_verified).
- χ512: node cn11370; largest actual charge block 9420×9442 (op 612, q0), corresponding to core 9420×9442, 4×4 grid, 16 ranks.
  Core SVD timing proxy 108691.181 s, 86.29% of launch wall; full split operations 110673.615 s, 87.86%. Max |norm²−1|=2.14e-14.
  Measured process CPU time 18722.74 h; node time 34.99 h; node core-hours including system-reserved capacity 21273.17 h. Independent final-state read-back: PASS.
  binary SHA-256 `d1f613d54a8410ece1025c62f7c82108b4b0b4286b93c430f1e70f03e912bf45`; config `56fae72d6652591fc967e7861bd41098c761d9c96a49374eb9e0df455b4e65cb`; program `07876766eb2ad096150ab885d97158aee93a7c301c30f13f1e05241783174ed5`.
  compiled commit `0597995a7aec492cd3700d0cab7707ddd431a21f`; declared source bundle `597a07038bf3fed8092d23468a249fa882c21b4a35c5633657f0d3dc19f1dd06` (caller_declared_not_locally_verified).
- χ1024: nodes cn19618, cn19630, cn19631, cn19632, cn19633, cn19638, cn19647, cn19648, cn19649, cn19652, cn19654, cn19656, cn19658, cn19660, cn19662, cn19711; largest actual charge block 18800×18826 (op 612, q0), corresponding to core 18800×18826, 16×16 grid, 256 ranks.
  Core SVD timing proxy 83824.219 s, 95.14% of launch wall; full split operations 84844.435 s, 96.29%. Max |norm²−1|=1.3e-14.
  Measured process CPU time 97183.36 h; node time 391.60 h; node core-hours including system-reserved capacity 238093.26 h. Independent final-state read-back: not_performed.
  binary SHA-256 `5b19c1107d8fc65050501db2f78045de09d0471ba1f98ffdf4c998c90b93c4fd`; config `5e5de8999170036debbef4267532387d4483876da7f814036e9cba5c01e4d29b`; program `ac110213314a8de6ffaa0a2e4914ab7cfe5220431fcaee2cb2ed73e6821d5e09`.
  compiled commit `0597995a7aec492cd3700d0cab7707ddd431a21f`; declared source bundle `eaa0d29368072097c9f0e53c03da6390b6a4e428bcb9acfacb6405f7d2147040` (caller_declared_not_locally_verified).

The core SVD fraction sums, over splits, the cumulative core timing of the slowest rank in each split, to avoid adding parallel owners' time across ranks; this is a bottleneck proxy, not a mutually exclusive interval profile. RSS is the max single-process peak and cannot be regarded as the whole-node peak. Actual compute core-hours use 256×16=4096 cores, with 256 actual compute cores per node; the occupied core-hours of 16×592=9472 exclusive schedulable cores are counted separately, and the physical total capacity of 16 nodes is 9728 cores.

Beyond the first two steps there is no independent 56-spin ideal trajectory; late-time differences do not constitute a strict convergence proof. This report does not compute true state fidelity, nor does it treat retained truncation weight as fidelity.

Full per-step data is in [RESULT-7x8-chi1024-16nodes-c256.csv](RESULT-7x8-chi1024-16nodes-c256.csv); input file hashes, resources and timing methodology are in [RESULT-7x8-chi1024-16nodes-c256.json](RESULT-7x8-chi1024-16nodes-c256.json).

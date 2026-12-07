# SAM study: accuracy, performance and memory across problem settings

Measured 2026-12-02 on one x86 node (AMD Threadripper PRO 3975WX, 32 cores / 64 threads, 503 GiB RAM, Open MPI 4.1,
OpenBLAS 0.3.26, ScaLAPACK), 8 MPI ranks with one thread each, using the
refactored tree. Reproduce with `python3 scripts/study.py` (after
`tests/check.py --tier native` has built and installed the products) and
`python3 scripts/study_report.py`. Memory is the peak resident set summed over
all SAM processes, sampled every 50 ms; it includes MPI/BLAS runtime overhead.

## What the algorithm does

SAM evolves a matrix product state (MPS) laid out over the columns of a 2D
lattice. Neighbouring column blocks are **merged**, gates are applied to the
merged block, and the block is **split** back by a truncated SVD that keeps at
most `chi` singular values per cut (the bond dimension). Accuracy is controlled
by `chi`: when `chi` reaches the true Schmidt rank the result is exact, below it
the discarded singular-value weight is the error source. All linear algebra is
distributed (ScaLAPACK block-cyclic QR/LQ/SVD/GEMM). The Z_n backend
additionally exploits the lattice's row-translation symmetry and stores the
state as charge sectors.

## Findings

- **Accuracy is controlled by chi, and converges to exact.** Torus observables
  (`mz`, `mz2`) match an independent state-vector simulation to ~1e-14 once
  `chi` reaches the exact Schmidt rank (3x3: chi 16; 4x4 and 4x5: chi 256).
  Below it the error falls steadily: 4x4 goes 2e-2 (chi 4) -> 4e-3 (16) ->
  9e-5 (64) -> 5e-15 (256); 5x5 goes 8e-3 -> 9e-4 -> 2e-5. Field strength
  (h = -2 vs -0.5) changes the error only modestly at fixed chi (within 2x).
- **Circuits: the built-in fidelity estimate tracks the true error.** For random
  fSim circuits the estimated truncation fidelity and the deviation of every
  `<Sz_i>` from the untruncated run move together: 21 qubits / 12 cycles give
  fidelity 0.003 / 0.09 / 0.58 / 1.0 and max `<Sz>` error 0.24 / 0.12 / 0.04 / 0
  at chi 4 / 16 / 64 / 256. Small or shallow circuits (9 qubits) are exact even
  at chi 4.
- **Z_n backend:** same accuracy behaviour, far less memory (250-930 MiB total
  versus 1.1-2.6 GiB for the dense path), and it reaches 30 spins at chi 256.
  When sector ranks pass 512 the adaptive partial SVD switches on
  (11 splits at chi 256), keeping 4x6 and 5x6 at chi 256 within ~1 minute.
- **Cost grows with chi and system size, not with the 2^N state.** 5x5 (25 spins)
  at chi 64 runs in 44 s on 8 ranks while the exact state vector takes 80 s on
  one core; the MPS cost is polynomial in chi, the state vector doubles per spin.
  Small problems are dominated by fixed startup (~2-3 s, 8-rank MPI launch,
  qualification and I/O).
- **Memory:** the dense path has a fixed ~140 MiB per rank runtime baseline;
  state data shows only at larger chi (5x5 chi 64+: ~330 MiB/rank). Circuit runs
  stay ~220-240 MiB/rank up to 21 qubits / chi 256.
- **Sampling** from a saved 21-qubit MPS: 100 to 100,000 Born samples in
  1.7-4.0 s (about 25,000 shots/s at volume) with ~0.5-0.6 GiB total memory;
  cost is dominated by one-time environment construction.

## Results

### Torus TFIM, dense split-and-merge (8 ranks, 8 steps, dt 0.1)

| lattice | spins | h | chi | max |err| vs exact | time s | peak RSS MiB (all ranks) | peak RSS MiB / rank | exact sv time s |
|---|---|---|---|---|---|---|---|---|
| 3x3 | 9 | -2.0 | 4 | 6.8e-03 | 2.3 | 1,099 | 138 | 0.1 |
| 3x3 | 9 | -2.0 | 16 | 1.8e-15 | 2.3 | 1,100 | 138 | 0.1 |
| 3x3 | 9 | -2.0 | 64 | 1.8e-15 | 2.3 | 1,099 | 138 | 0.1 |
| 4x4 | 16 | -2.0 | 4 | 2.1e-02 | 2.8 | 1,128 | 141 | 0.3 |
| 4x4 | 16 | -0.5 | 4 | 2.0e-02 | 2.9 | 1,129 | 142 | 0.3 |
| 4x4 | 16 | -2.0 | 16 | 5.1e-03 | 3.1 | 1,139 | 143 | 0.3 |
| 4x4 | 16 | -0.5 | 16 | 3.2e-03 | 3.0 | 1,138 | 143 | 0.3 |
| 4x4 | 16 | -2.0 | 64 | 8.7e-05 | 3.2 | 1,139 | 143 | 0.3 |
| 4x4 | 16 | -0.5 | 64 | 9.6e-05 | 3.3 | 1,139 | 143 | 0.3 |
| 4x4 | 16 | -2.0 | 256 | 5.4e-15 | 3.5 | 1,143 | 143 | 0.3 |
| 4x4 | 16 | -0.5 | 256 | 1.1e-14 | 3.4 | 1,143 | 143 | 0.3 |
| 4x5 | 20 | -2.0 | 16 | 5.1e-03 | 4.6 | 1,181 | 148 | 3.4 |
| 4x5 | 20 | -2.0 | 64 | 2.1e-04 | 5.8 | 1,188 | 149 | 3.4 |
| 4x5 | 20 | -2.0 | 256 | 2.5e-14 | 10.7 | 1,284 | 165 | 3.4 |
| 5x5 | 25 | -2.0 | 16 | 8.3e-03 | 11.9 | 1,535 | 195 | 79.5 |
| 5x5 | 25 | -2.0 | 64 | 8.8e-04 | 44.0 | 2,622 | 328 | 79.5 |
| 5x5 | 25 | -2.0 | 256 | 2.3e-05 | 107.8 | 2,619 | 328 | 79.5 |

### Torus TFIM, Z_n row-symmetric backend (8 ranks, 4 steps, dt 0.2)

| lattice | spins | chi | max |err| vs exact | partial-SVD splits | time s | peak RSS MiB (all ranks) | peak RSS MiB / rank |
|---|---|---|---|---|---|---|---|
| 3x4 | 12 | 4 | 5.4e-02 | 0 | 3.9 | 249 | 32 |
| 3x4 | 12 | 16 | 4.4e-03 | 0 | 3.9 | 251 | 33 |
| 3x4 | 12 | 64 | 2.7e-15 | 0 | 4.0 | 251 | 32 |
| 5x4 | 20 | 16 | 2.2e-02 | 0 | 4.5 | 259 | 34 |
| 5x4 | 20 | 64 | 2.5e-03 | 0 | 5.4 | 272 | 37 |
| 5x4 | 20 | 256 | 6.4e-05 | 0 | 6.9 | 278 | 37 |
| 4x6 | 24 | 16 | 2.0e-02 | 0 | 5.7 | 264 | 35 |
| 4x6 | 24 | 64 | 2.5e-03 | 0 | 7.3 | 276 | 39 |
| 4x6 | 24 | 256 | 8.7e-05 | 11 | 55.7 | 490 | 64 |
| 5x6 | 30 | 64 | — | 0 | 12.9 | 326 | 46 |
| 5x6 | 30 | 256 | — | 11 | 84.5 | 931 | 125 |

### Random circuits (Sycamore-style RCS, fSim, 8 ranks)

| qubits | cycles | chi | estimated fidelity | max |<Sz> err| vs hi256 | truncations | time s | peak RSS MiB (all ranks) | peak RSS MiB / rank |
|---|---|---|---|---|---|---|---|---|
| 9 | 8 | 4 | 1.0000 | 7.3e-17 | 6 | 4.5 | 1,731 | 217 |
| 9 | 8 | 16 | 1.0000 | 0 | 6 | 4.5 | 1,730 | 217 |
| 9 | 8 | 64 | 1.0000 | 0 | 6 | 4.9 | 1,475 | 185 |
| 9 | 8 | 256 | 1.0000 | 0 | 6 | 4.6 | 1,731 | 217 |
| 15 | 10 | 4 | 0.0793 | 7.6e-02 | 8 | 5.9 | 1,751 | 219 |
| 15 | 10 | 16 | 0.6011 | 2.1e-02 | 8 | 6.1 | 1,751 | 219 |
| 15 | 10 | 64 | 1.0000 | 1.9e-16 | 8 | 6.1 | 1,753 | 219 |
| 15 | 10 | 256 | 1.0000 | 0 | 8 | 6.4 | 1,753 | 219 |
| 21 | 12 | 4 | 0.0031 | 2.4e-01 | 10 | 9.0 | 1,778 | 223 |
| 21 | 12 | 16 | 0.0934 | 1.2e-01 | 10 | 14.7 | 1,867 | 235 |
| 21 | 12 | 64 | 0.5773 | 4.0e-02 | 10 | 15.3 | 1,886 | 242 |
| 21 | 12 | 256 | 1.0000 | 0 | 10 | 16.4 | 1,873 | 234 |

### Born sampling from a saved MPS

| qubits | shots | time s | shots / s | peak RSS MiB (all ranks) |
|---|---|---|---|---|
| 21 | 100 | 1.7 | 59 | 517 |
| 21 | 1000 | 1.7 | 590 | 514 |
| 21 | 10000 | 2.6 | 3,816 | 519 |
| 21 | 100000 | 4.0 | 25,190 | 586 |

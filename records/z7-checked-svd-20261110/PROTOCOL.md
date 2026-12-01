# PR32 and checked partial-SVD validation

Frozen before new scientific results: 2026-11-10 UTC.

User requested cancellation of production job 2075571 and validation, not a new full production run. Job 2075571 reached scheduler FAILED after the requested cancellation at 2026-11-10 01:30:05 UTC. This terminal label is not a numerical-failure diagnosis. Its logs and initial observable remain preserved; no validated restart checkpoint exists.

Baseline: SAM PR32 head 474a3385ca107992399b04a4f8c51b6014ae7809. The new policy is an opt-in experimental patch in a separate worktree. Default behavior stays unchanged. Source manifests, reused-object hashes and binary hashes distinguish the test binary, including its explicitly enabled one-event benchmark interception, from a production executable.

## Acceptance rules

- Keep global chi, circuit, routing, normalization, retained-vector residual checks and missing-spectrum coverage checks unchanged.
- Only if the old boundary-band check fails, all sectors still have intact partial-solve inputs, and the diagnostic discarded weight is at most 1e-10, measure the distributed residual A-U Sigma Vh directly. Never estimate this tiny residual by subtracting two nearly equal norm squares.
- Add a floating-point allowance to each measured sector residual and combine their squared upper estimates. Accept only when 4r/(norm(A)-r) <= 1e-5. This follows from optimal rank-chi approximation and triangle/normalization inequalities. The numerical allowance is not interval arithmetic, and this is not a full-trajectory physical error bound.
- If the existing checks and reconstruction check remain unresolved after the adaptive refinements, refuse an expensive complete-SVD retry. Stop with an explicit diagnostic instead of forcing acceptance. Small/direct SVD paths and the bounded projected-core SVD remain in use.
- Unit and distributed positive/negative controls must accept a tiny known residual and reject substantial residual, nonfinite values, invalid input norms and an exceeded bound.

## Minimal measurements

1. Revalidate existing PR32 artifacts: full 7x4 chi256 paired trajectory, exact-reference observable differences, exact swap/split data movement comparisons, and chi8192-shaped two-node split test. Do not turn a small-case or synthetic-kernel speedup into a 192-node trajectory claim.
2. Full 7x4 chi512, all 20 steps: baseline PR32 and checked policy on the same seven nodes and binary. Require completed trajectories, finite and normalized moments, global rank cap, and maximum additional mz2 difference divided by the exact 7x4 observable <= 0.005 (0.5%). Also report each curve's actual physical error against the exact reference, independently of the added error.
3. Real 7x8 chi8192 input at the first naturally large split (sector rank >= 140000), 192 nodes: checked candidate first, then unchanged strict PR32 on the identical immutable input, binary and allocation. Include all retries, validation, and redistribution in timing. Require normalized retained-state distance <= 2e-5, kept-weight difference <= 1e-9, unchanged input fingerprints, and original residual checks. Factored-overlap cancellation near 1e-8 must be disclosed; clipped zero is not exact equality.

Independent cases run concurrently after the shared build is available. Each is measured once. No broad resource scan, no full8192 restart, and no automatic merge/publication.

Predeclared contingency: if the strict 1e-5 checked policy refuses the small full trajectory, test one additional variant using the previously studied 1e-3 *computed boundary-band distance* budget, with the same missing-spectrum and retained-vector checks and the same 1e-5 reconstruction bound. This is a separate relaxed policy, not a success of the original strict policy. Keep the same 0.5% added-observable budget; do not fit tolerances to individual steps. No further tolerance sweep is planned.

Report solver/event, full small trajectory, and projected full target runtime separately. Report actual allocation node-hours and configured active-core-hours; these are not measured CPU utilization. A passing local comparison and small trajectory cannot guarantee all 56-qubit, 20-step physical observable errors or a quantum-advantage refutation.

## Evidence-driven revision after the first small trajectory

The strict baseline of job2078146 completed all20 steps in286.2624seconds. Its checked counterpart correctly refused operation13 before step1: missing-spectrum bounds exceeded a cutoff of about6e-18 even though all retained-vector aggregate residuals were around1e-15. The boundary test was not reached. No candidate accuracy success is claimed for this incomplete trajectory.

Revision at local commit5ee31022ab5747c97726b9a9a0da4fc6c8a9f95a: allow the SAME directly measured reconstruction bound (limit1e-5) as an alternative to unresolved tiny-spectrum coverage, while still requiring the retained-vector residual check, rank cap, near-zero diagnostic discarded weight and intact inputs. The mathematical rank-chi triangle bound does not depend on identifying the exact top-chi ordering. No tolerance was loosened. Re-run the full small paired trajectory once with this version. The running192-node one-event comparison remains frozen at520bf70 and exercises the unchanged reconstruction calculation at the boundary-check call site; distinguish these source versions in the report.

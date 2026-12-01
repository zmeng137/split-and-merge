# Ordinary Torus routing through the common production pipeline

Prepared 2026-11-02 on main `9db64cab06e63f1462d5f55df1ce0d0e43be5f5c`.

`sam.swap_ising.v1` accepts either the existing two explicit `partitions`, or
`routing: {"mode":"auto_pairs"}` with no partitions. Automatic routing generates
the initial one/two-column blocks and a complete deterministic operation program
before resource planning. Both modes use the existing resource planner, frozen
owners/compute groups/NEXT layouts, direct run, moments, export and publication.
Rows and columns must each be at least three. Odd/even rectangles are supported
subject to checked integer sizes, bounded plan expansion and resource admission.

This PR selects the ordinary routing compiler from the previously validated
research worktree. The research-only CAMPS extraction, deferred measurement,
dynamic WORLD envelope and candidate-publication repair are not part of this
production change. Main's newer v1/v2 plan authentication, performance recording,
animation interfaces and production numerical kernels remain unchanged. The
research worktree and its uncommitted changes are preserved separately.

## Current-source local validation

- Strict portable Zig 0.13.0 / Clang 18.1.6 compilation with `-std=c++17 -O2 -UNDEBUG
  -Wall -Wextra -Wpedantic -Werror -fno-fast-math -ffp-contract=off`.
  Developer assertions are explicitly enabled. The original main rejects the
  automatic input (`swap: missing scientific field`); the selected source passes.
- Geometry/authenticated-plan round trips for 3x3, 3x4, 4x3, 4x4, 5x6, 3x5 and
  5x3; all periodic edges checked independently. Rows/columns of one or two are
  rejected. The route search's independent action interpreter covers randomized
  graphs and column orders for 3 through 16 columns, deterministic replay,
  fallback, temporary width-three normalization and saturated shape estimates.
- 28 complete compiled programs (seven shapes, one/three steps, both modes) are
  exactly equal to the reviewed research compiler. The 14 grouped programs also
  exactly match main. Comparisons include canonical fingerprints, operations,
  layouts and shape bounds, plus structural/authenticated decoding. Independent
  per-step checks cover RX/ZZ Strang cadence and every periodic physical edge.
  Seven malformed, conflicting or research-only input variants are rejected.
- Three Python entry/publication tests pass, including five deliberate
  corruptions: owner binding, NEXT axes, saved program, journal and payload hash.
  Publication validates the ordinary automatic plan with no WORLD envelope.
  `sam_auto/swap.py` remains byte-identical to main. The Python input classifier's
  old rejection and new acceptance are both checked.
- Both circuit and measurement source views assemble successfully, including the
  new route module in their production source lists. No developer tests, fixture,
  raw output, compiler or binary is included in this PR.

Developer commands/evidence are retained outside the source-only repository in
the project `tools/torus_routing_pr` and `reports/torus-routing-pr`. Initial local
compiler/temp-directory sandbox failures and the disabled-assert test build are
retained there; they are not numerical failures and are not counted as passes.

## Earlier native evidence and its boundary

The ordinary compiler and frozen execution path were exercised on LingSheng in
job 2009736 before this main-branch port: grouped 3x3, automatic 3x3/3x4/4x3/4x4,
and the separate legacy WORLD compatibility case. Independent dense final-state
and moment errors were below 4.38e-15 and 2.72e-14 respectively. Those tests used
one physical node; planner logical-node counts are not multi-node runtime tests.
Job 2009797 covered CPU/memory/node-cap rejection; job 2009993 covered the common
prepare/science-plan/plan path and frozen artifact/script validation. Its generated
production requests were not submitted. Their exact source/evidence inventory is
retained in the project `reports/torus-unified-routing`.

Those results are supporting evidence for the unchanged selected algorithm, not
a claim that this exact rebased PR head has been rerun with MPI on LingSheng.
Current-head full production builds are checked by the existing Gitea workflow;
successful current-head CI is required before merge. No new cluster job, deployment
or monitor is part of publishing this PR. Multi-node performance and cgroup peak
memory remain unverified. No new accuracy or speedup claim is made here.

# Trunk and Experiment Branches

Maintained in the way the user confirmed on 2026-09-28: keep one fixed set of day-to-day source directories and use Git to manage approaches and history, instead of copying a folder per version.

"Freeze" here by default means merging confirmed updates into `main` as the current run source version; by default it does not include packaging, deployment or submitting supercomputer jobs. Currently maintained by the user alone; after local regression and code review are confirmed complete, incremental PRs can be submitted and merged; CI is not yet a merge prerequisite. Corresponding checks will be added when CI is configured or otherwise required.

## Where to work now

`sam-gitea-publish-20260922/` under the project root is the current SAM main repository, currently checked out on `main`. The date in the directory name is historical naming and does not mean the code in it stopped at that date; maintenance continues in the original directory, and no separate source directory is created per version. Source is organized by function in `common/`, `circuit/` and `measurement/`.

The initial freeze commit for QSIM, OpenQASM 2.0 and connected measurement is `7752b5813b6f28bf414d003b6207b3cfcb9aa67f`, with historical tag `sam-input-connected-20260928`. The historical fix release `sam-input-connected-20260928.1` adds lexical type validation for QASM expressions. The current freeze `sam-torus-ising-20261007` adds the toroidal Ising network, cyclic split/regroup, direct magnetization and toroidal checkpoints; old tags are left unchanged. Source assembly still uses the same `build/circuit-source/` and `build/measurement-source/`; these are rebuildable build copies, not a second independently maintained source.

Other `work/*` directories, old local serial projects and extracted historical delivery directories in the root cannot be judged to be the latest trunk by their names; they did not automatically sync this new feature. Old source, tests and run records will be cleaned up from an explicit list after their ownership is confirmed and they are preserved, not batch-deleted in this reorganization.

## Branch layout

| Branch or tag | Purpose |
|---|---|
| `main` | Currently confirmed code; computation v19.2 and measurement v27.3 numerical parent baselines, plus accepted new features |
| `pauli-propagation` | Development branch based on main for reverse Pauli evolution/MPO measurement; full three-layer acceptance not complete; per user request not merged into the mainline |
| `experiment/measurement-v28` | Historical v28 experiment, not selected for the trunk; archive commit `50c827a6a940af0ee2769dc7b6697ffda3d3d933` |
| `experiment/<approach-name>` | Future algorithm, performance or resource experiments; stay on the branch until results are confirmed |
| `feature/<feature-name>`, `fix/<issue-name>` | New features or fixes; merged into the trunk after the corresponding validation is done and adoption is confirmed |
| `sam-input-connected-20260928` | Existing historical freeze tag, left unchanged; `.1` is the freeze identifier of the previous CURRENT |
| `sam-torus-ising-20261007` | Current local source freeze; adds the toroidal network; target-platform runs still pending acceptance |

A Git branch is a commit pointer in the repository and does not need a permanent folder. Normally switch branches in the same repository; when there are uncommitted changes or a build is using the working directory, preserve and handle the current work first, then switch. Use a temporary worktree only when parallel isolation is truly needed and authorized, and tidy up afterwards.

The v28 branch was forked from trunk `89d407a`, before the new input and connected, and stores in the stable directories all 8 run-file differences of the original v28 package relative to v27.3, checked file by file against the original package. It keeps the parent commit's build cleanup and params adaptation, does not pretend to be a complete byte-for-byte restoration of the original deployment package, and does not include the later QASM/connected features. The full historical package and measurement records are still kept in the project's `dist/retained/measurement/` and `reports/`; exact hashes and mappings are in that branch's `EXPERIMENT-PROVENANCE.json`.

v28 was observed to increase run time, but different queues and node allocations may still affect the comparison; without a controlled comparison on the same allocation, an algorithmic error cannot be asserted as confirmed. It stays in the state "archived experiment, not selected for production"; if useful parts are extracted in the future, they should be revalidated on the current trunk, avoiding overwriting the trunk wholesale with the old branch.

## Merge and delivery rules

1. Modify on a feature or experiment branch, reusing the original build directory; development tests and detailed reports stay outside the published source.
2. First check correctness, input compatibility and scope. Performance optimizations also need measured gains under the same methodology; without target-environment evidence, mark them explicitly as unverified.
3. After adoption is confirmed, merge into `main` and sync the necessary interface documentation and source manifest. The trunk means selected code and does not automatically mean it has been deployed on Lingsheng or performance-accepted.
4. Each formal freeze is traced with a new commit and tag, without copying `vXX/` source directories. Export packages only when upload, deployment or delivery is needed; day-to-day changes need not be re-archived, and existing freeze packages are not overwritten.
5. This round only organizes the local Git. Remote pushes, deployment and job submission proceed under their own authorizations.

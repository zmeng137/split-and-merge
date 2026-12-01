# SAM publication checks

The 2026-10-08 publication requires a successful Gitea Actions run on the PR's
current head before merging. An absent, skipped, cancelled or pending check is
not a successful check. The previous 2026-09-29 CI exception does not apply.

Each Z7 version PR targets `main`. Stage intended changes, run
`python3 tools/update_source_manifest.py --write --revision <version-name>`,
then stage `SOURCE-MANIFEST.json`. Run the same tool without arguments to verify
the inventory. It hashes staged Git blobs, including every retained record, so
Windows checkout line endings cannot change the published hashes. The workflow
still independently verifies the actual checkout before building.

`SAM source and production build` verifies the complete tracked SHA256 inventory,
retained evidence, Python syntax and JSON. It assembles both selected source views,
builds and links the production circuit and measurement executables with strict GCC
warnings against Ubuntu OpenMPI/ScaLAPACK/OpenBLAS, and checks changed native
translation units with strict Clang warnings. No scientific campaign is launched.

The workflow contains the CI commands. Serial resource-policy regressions
accompany the current change, including rejection of parallel inputs before any
output or native command. Generated objects and executables remain in the runner's
disposable build directory. Pushes to `fix/**` and pull requests targeting `main`
run the same checks.

Existing independent native numerical validation is summarized in
[TORUS-VALIDATION.md](TORUS-VALIDATION.md). Selected original frontend and integration
records are retained under [records](../records/README.md), with SHA256 values in
SOURCE-MANIFEST.json. The CI build does not substitute for those numerical checks.
Serial calibration timings are historical. Retained serial-only metadata checks
under `records/resource-planning-20261024` cover native planning and rejection
paths, not current-head performance acceptance. The change contains no parallel
resource entry or null-padding algorithm. These scoped checks do not establish
general 56-site performance. The torus service still measures at t=0 and each completed
Trotter step.

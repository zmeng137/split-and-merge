# Actual planner integration

The new Python planning loop and torus adapter were exercised against the actual SAM executable built from unchanged C++ source at baseline 6910c38dc4701223aaaac06b31967e935164d79a. Native source hashes are in native-build/cpp-closure.json; build commands and exits are in native-build/commands.json. The binary SHA256 is 66ceeba367f48afd5ece958229b108fa18b4882e19b62f74744cf993b636e3c8. This is a local GCC/OpenMPI/ScaLAPACK/OpenBLAS build with strict production warning flags, not the target BiSheng/KML provider.

Command: `wsl -e python3 -B /mnt/c/Users/蜗牛狗狗/OneDrive/Desktop/peps/local-validation/sam-torus-submit/native_integration.py`.

Four cases passed through actual `planning.plan_for_queue`, actual C++ `plan` or `torus-plan`, and actual `verify-plan`: the existing documented legacy circuit, 3x4 torus, 3x3 torus with odd columns, and 7x8 torus with chi=64 and 20 physical steps. Each used a synthetic queue inventory with 128 CPUs and a 480 GiB allocation cap per node. These are input fixtures, not measured or queried LingSheng hardware. Exact records and per-density plans are under native-integration/summary.json and its case directories.

Assertions verify that the scientific input is not mutated, torus job.json contains no injected legacy fields, the generated context is plan.json.context/context.json, result is not precreated, C++ verified resources match saved resources, requested physical node memory equals authenticated deployment memory, and internal native ceilings fit the reserved allocation. Torus's internal per-rank budget is 114 GiB while the scheduler allocation view correctly requests 120 GiB per replica; the native resource authority remains unchanged.

No dsub command, remote connection, target qualification or scientific evolution was run. This evidence establishes frontend/native planner integration only. The prior accepted native numerical tests retain their original scope and were not rerun.

The first development build invocation computed the parent directory incorrectly and stopped before assembly. Its original failed command/log remain as native-build/path-failed-commands.json and assemble-path-failed.log. After correcting only the development script path, assembly, full actual executable build/link, build-identity and help completed with exit 0. WSL emitted its existing localhost-proxy environment notice; this is separate from compiler diagnostics.

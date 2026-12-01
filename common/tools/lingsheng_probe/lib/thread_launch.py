#!/usr/bin/env python3
"""Select and launch one SAM job without running performance benchmarks."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pathlib
import socket
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence

from tools.lingsheng_probe.lib.thread_catalog_bundle import (
    PlatformContextVerifier,
    VerifiedThreadCatalogBundle,
    discover_thread_catalog_bundles,
    subprocess_platform_context_verifier,
    verify_execution_environment_profile_bytes,
)


_PLAN_V1_V2_KEYS = (
    "schema",
    "affinity_policy_sha256",
    "affinity_layout_sha256",
    "assignments",
    "selection",
    "environment",
)
_PLAN_V3_KEYS = (
    "schema",
    "environment_profile_sha256",
    "affinity_policy_sha256",
    "affinity_layout_sha256",
    "assignments",
    "selection",
    "environment",
)
_ASSIGNMENT_KEYS = (
    "scheduler_node_index",
    "node_topology_identity",
    "local_rank",
    "numa_id",
    "cpu_ids",
    "role",
)
_BUDGET_KEYS = (
    "blas_threads",
    "panel_compute_workers",
    "fully_local_workers",
    "progress_threads",
)
_SELECTION_V1_KEYS = ("status", "selection_identity", "reason", "budget")
_SELECTION_V2_KEYS = (
    "requested_mode",
    "status",
    "budget",
    "selection_identity",
    "reason",
    "catalog_sha256",
    "manual_threads",
    "fallback_threads",
)
_ENVIRONMENT_KEYS = (
    "OMP_NUM_THREADS",
    "OMP_DYNAMIC",
    "OMP_PROC_BIND",
    "OMP_PLACES",
    "OMP_MAX_ACTIVE_LEVELS",
    "KML_BLAS_THREAD_TYPE",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)
_THREAD_ENVIRONMENT_ORDER = (
    "OMP_NUM_THREADS",
    "OMP_DYNAMIC",
    "OMP_PROC_BIND",
    "OMP_PLACES",
    "OMP_MAX_ACTIVE_LEVELS",
    "KML_BLAS_THREAD_TYPE",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)
_LOWER_SHA256 = set("0123456789abcdef")


@dataclasses.dataclass(frozen=True)
class RankAffinityAssignment:
    scheduler_node_index: int
    node_topology_identity: str
    local_rank: int
    numa_id: int
    cpu_ids: tuple[int, ...]
    role: str


@dataclasses.dataclass(frozen=True)
class ThreadLaunchPlan:
    schema: str
    environment_profile_sha256: str | None
    affinity_policy_sha256: str
    affinity_layout_sha256: str
    assignments: tuple[RankAffinityAssignment, ...]
    requested_mode: str
    selection_status: str
    selection_identity: str
    selection_reason: str
    catalog_sha256: str | None
    manual_threads: int | None
    fallback_threads: int | None
    budget: Mapping[str, int]
    environment: Mapping[str, int | str]


@dataclasses.dataclass(frozen=True)
class LaunchIntent:
    mode: str
    manual_threads: int | None


@dataclasses.dataclass(frozen=True)
class LiveLaunchInputs:
    request_path: pathlib.Path
    platform_context_path: pathlib.Path
    environment_profile_path: pathlib.Path
    environment_profile_sha256: str


@dataclasses.dataclass(frozen=True)
class PreparedLaunch:
    plan: ThreadLaunchPlan
    bundle_directory: pathlib.Path | None
    plan_path: pathlib.Path
    rankfile_path: pathlib.Path
    platform_context_path: pathlib.Path
    environment_profile_path: pathlib.Path
    thread_context_path: pathlib.Path | None
    catalog_path: pathlib.Path | None


@dataclasses.dataclass(frozen=True)
class _SelectedPlan:
    plan: ThreadLaunchPlan
    document: str
    bundle: VerifiedThreadCatalogBundle | None


def _object_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _strict_json(document: str, label: str = "launch plan") -> dict[str, object]:
    try:
        value = json.loads(
            document,
            object_pairs_hook=_object_without_duplicates,
            parse_constant=lambda constant: (_ for _ in ()).throw(
                ValueError(f"invalid JSON constant: {constant}")
            ),
        )
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {label} JSON: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    canonical = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    if canonical != document:
        raise ValueError(f"{label} is not canonical JSON")
    return value


def _exact_keys(
    value: Mapping[str, object], expected: Sequence[str], label: str
) -> None:
    if tuple(value) != tuple(expected):
        raise ValueError(f"{label} has missing, unexpected, or reordered fields")


def _nonnegative_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _positive_int(value: object, label: str) -> int:
    result = _nonnegative_int(value, label)
    if result == 0:
        raise ValueError(f"{label} must be positive")
    return result


def _optional_positive_int(value: object, label: str) -> int | None:
    return None if value is None else _positive_int(value, label)


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _sha256(value: object, label: str) -> str:
    result = _string(value, label)
    if len(result) != 64 or any(character not in _LOWER_SHA256 for character in result):
        raise ValueError(f"{label} must be canonical lowercase SHA-256")
    return result


def _optional_sha256(value: object, label: str) -> str | None:
    return None if value is None else _sha256(value, label)


def _assignment_json(assignment: RankAffinityAssignment) -> dict[str, object]:
    return {
        "scheduler_node_index": assignment.scheduler_node_index,
        "node_topology_identity": assignment.node_topology_identity,
        "local_rank": assignment.local_rank,
        "numa_id": assignment.numa_id,
        "cpu_ids": list(assignment.cpu_ids),
        "role": assignment.role,
    }


def _parse_assignment(value: object) -> RankAffinityAssignment:
    if not isinstance(value, dict):
        raise ValueError("rank affinity assignment must be an object")
    _exact_keys(value, _ASSIGNMENT_KEYS, "rank affinity assignment")
    cpu_value = value["cpu_ids"]
    if not isinstance(cpu_value, list) or not cpu_value:
        raise ValueError("rank affinity CPU list must be nonempty")
    cpu_ids = tuple(_nonnegative_int(cpu, "CPU id") for cpu in cpu_value)
    if tuple(sorted(set(cpu_ids))) != cpu_ids:
        raise ValueError("rank affinity CPU list must be sorted and unique")
    role = _string(value["role"], "rank role")
    if role != "compute":
        raise ValueError("rank affinity role must be compute")
    return RankAffinityAssignment(
        scheduler_node_index=_nonnegative_int(
            value["scheduler_node_index"], "scheduler node index"
        ),
        node_topology_identity=_string(
            value["node_topology_identity"], "node topology identity"
        ),
        local_rank=_nonnegative_int(value["local_rank"], "local rank"),
        numa_id=_nonnegative_int(value["numa_id"], "NUMA id"),
        cpu_ids=cpu_ids,
        role=role,
    )


def compute_affinity_layout_sha256(
    assignments: Sequence[Mapping[str, object] | RankAffinityAssignment],
    affinity_policy_sha256: str,
) -> str:
    """Recompute the C++ canonical affinity-layout digest."""

    policy = _sha256(affinity_policy_sha256, "affinity policy digest")
    parsed = [
        item if isinstance(item, RankAffinityAssignment) else _parse_assignment(item)
        for item in assignments
    ]
    parsed.sort(key=lambda item: (item.scheduler_node_index, item.local_rank))
    payload = {
        "affinity_policy_sha256": policy,
        "assignments": [_assignment_json(item) for item in parsed],
    }
    canonical = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _parse_budget(value: object, affinity_cpu_count: int) -> dict[str, int]:
    if not isinstance(value, dict):
        raise ValueError("launch plan budget must be an object")
    _exact_keys(value, _BUDGET_KEYS, "launch plan budget")
    budget = {
        "blas_threads": _positive_int(value["blas_threads"], "blas_threads"),
        "panel_compute_workers": _nonnegative_int(
            value["panel_compute_workers"], "panel_compute_workers"
        ),
        "fully_local_workers": _nonnegative_int(
            value["fully_local_workers"], "fully_local_workers"
        ),
        "progress_threads": _nonnegative_int(
            value["progress_threads"], "progress_threads"
        ),
    }
    if budget["progress_threads"] != 0:
        raise ValueError("progress thread count must be zero")
    for field in ("blas_threads", "panel_compute_workers", "fully_local_workers"):
        if budget[field] >= affinity_cpu_count:
            raise ValueError(f"{field} must reserve one affinity CPU")
    return budget


def _parse_selection(
    value: object, schema: str, affinity_cpu_count: int
) -> tuple[str, str, str, str, str | None, int | None, int | None, dict[str, int]]:
    if not isinstance(value, dict):
        raise ValueError("launch plan selection must be an object")
    if schema == "sam.thread-launch-plan.v1":
        _exact_keys(value, _SELECTION_V1_KEYS, "launch plan selection-v1")
        status = _string(value["status"], "selection status")
        if status not in ("qualified", "safe-affinity-fallback"):
            raise ValueError("unsupported legacy selection status")
        budget = _parse_budget(value["budget"], affinity_cpu_count)
        fallback = 1 if status == "safe-affinity-fallback" else None
        if fallback is not None and budget["blas_threads"] != 1:
            raise ValueError("legacy fallback must use one BLAS thread")
        return (
            "auto",
            status,
            _string(value["selection_identity"], "selection identity"),
            _string(value["reason"], "selection reason"),
            None,
            None,
            fallback,
            budget,
        )

    _exact_keys(value, _SELECTION_V2_KEYS, "launch plan selection-v2")
    mode = _string(value["requested_mode"], "requested mode")
    status = _string(value["status"], "selection status")
    identity = _string(value["selection_identity"], "selection identity")
    reason = _string(value["reason"], "selection reason")
    catalog = _optional_sha256(value["catalog_sha256"], "catalog digest")
    manual = _optional_positive_int(value["manual_threads"], "manual threads")
    fallback = _optional_positive_int(value["fallback_threads"], "fallback threads")
    budget = _parse_budget(value["budget"], affinity_cpu_count)
    threads = budget["blas_threads"]
    if status == "qualified":
        valid = (
            mode == "auto"
            and catalog is not None
            and manual is None
            and fallback is None
            and identity.startswith("qualified:")
        )
    elif status == "manual":
        valid = (
            mode == "manual"
            and catalog is None
            and manual == threads
            and fallback is None
            and identity == f"manual:{threads}"
            and reason == "user-selected-thread-count"
        )
    elif status == "safe-affinity-fallback":
        valid = (
            mode == "auto"
            and catalog is None
            and manual is None
            and fallback == 1
            and threads == 1
            and identity.startswith("safe-affinity-fallback:")
        )
    else:
        raise ValueError("unsupported selection status")
    if not valid:
        raise ValueError("launch plan selection provenance is inconsistent")
    return mode, status, identity, reason, catalog, manual, fallback, budget


def parse_launch_plan(document: str) -> ThreadLaunchPlan:
    """Strictly parse v1/v2/v3 plans and independently check derived facts."""

    value = _strict_json(document)
    schema = _string(value.get("schema"), "launch plan schema")
    if schema not in (
        "sam.thread-launch-plan.v1",
        "sam.thread-launch-plan.v2",
        "sam.thread-launch-plan.v3",
    ):
        raise ValueError("unsupported launch plan schema")
    if schema == "sam.thread-launch-plan.v3":
        _exact_keys(value, _PLAN_V3_KEYS, "launch plan")
        environment_profile_sha256 = _sha256(
            value["environment_profile_sha256"], "environment profile digest"
        )
    else:
        _exact_keys(value, _PLAN_V1_V2_KEYS, "launch plan")
        environment_profile_sha256 = None
    policy = _sha256(value["affinity_policy_sha256"], "affinity policy digest")
    supplied_layout = _sha256(
        value["affinity_layout_sha256"], "affinity layout digest"
    )
    assignment_values = value["assignments"]
    if not isinstance(assignment_values, list) or not assignment_values:
        raise ValueError("launch plan assignments must be a nonempty array")
    assignments = tuple(_parse_assignment(item) for item in assignment_values)
    canonical_assignments = tuple(
        sorted(assignments, key=lambda item: (item.scheduler_node_index, item.local_rank))
    )
    if canonical_assignments != assignments:
        raise ValueError("launch plan assignments are not canonical")
    affinity_cpu_count = len(assignments[0].cpu_ids)
    if any(len(item.cpu_ids) != affinity_cpu_count for item in assignments):
        raise ValueError("all ranks must have the same affinity CPU count")
    seen_local: dict[int, set[int]] = {}
    topology_by_node: dict[int, str] = {}
    next_local_rank: dict[int, int] = {}
    next_node = 0
    for assignment in assignments:
        if assignment.scheduler_node_index > next_node:
            raise ValueError("scheduler node indices are not contiguous")
        if assignment.scheduler_node_index == next_node:
            next_node += 1
        topology = topology_by_node.setdefault(
            assignment.scheduler_node_index, assignment.node_topology_identity
        )
        if topology != assignment.node_topology_identity:
            raise ValueError("one node has contradictory topology identities")
        expected_local_rank = next_local_rank.get(assignment.scheduler_node_index, 0)
        if assignment.local_rank != expected_local_rank:
            raise ValueError("local ranks are not contiguous in node order")
        next_local_rank[assignment.scheduler_node_index] = expected_local_rank + 1
        claimed = seen_local.setdefault(assignment.scheduler_node_index, set())
        if claimed.intersection(assignment.cpu_ids):
            raise ValueError("same-node rank affinity masks overlap")
        claimed.update(assignment.cpu_ids)
    if compute_affinity_layout_sha256(assignments, policy) != supplied_layout:
        raise ValueError("launch plan affinity-layout digest mismatch")

    (
        mode,
        status,
        identity,
        reason,
        catalog,
        manual,
        fallback,
        budget,
    ) = _parse_selection(value["selection"], schema, affinity_cpu_count)

    environment = value["environment"]
    if not isinstance(environment, dict):
        raise ValueError("launch plan environment must be an object")
    _exact_keys(environment, _ENVIRONMENT_KEYS, "launch plan environment")
    threads = budget["blas_threads"]
    expected_environment: dict[str, int | str] = {
        "OMP_NUM_THREADS": threads,
        "OMP_DYNAMIC": "FALSE",
        "OMP_PROC_BIND": "close",
        "OMP_PLACES": "cores",
        "OMP_MAX_ACTIVE_LEVELS": 1,
        "KML_BLAS_THREAD_TYPE": "OMP",
        "OPENBLAS_NUM_THREADS": threads,
        "MKL_NUM_THREADS": threads,
    }
    if environment != expected_environment:
        raise ValueError("launch plan environment is not derived from its budget")
    return ThreadLaunchPlan(
        schema=schema,
        environment_profile_sha256=environment_profile_sha256,
        affinity_policy_sha256=policy,
        affinity_layout_sha256=supplied_layout,
        assignments=assignments,
        requested_mode=mode,
        selection_status=status,
        selection_identity=identity,
        selection_reason=reason,
        catalog_sha256=catalog,
        manual_threads=manual,
        fallback_threads=fallback,
        budget=budget,
        environment=expected_environment,
    )


def require_rank_count(plan: ThreadLaunchPlan, ranks: int) -> None:
    if ranks <= 0 or len(plan.assignments) != ranks:
        raise ValueError("requested rank count does not match launch plan")


def _cpu_ranges(cpu_ids: Sequence[int]) -> str:
    ranges: list[str] = []
    begin = previous = cpu_ids[0]
    for cpu in cpu_ids[1:]:
        if cpu == previous + 1:
            previous = cpu
            continue
        ranges.append(str(begin) if begin == previous else f"{begin}-{previous}")
        begin = previous = cpu
    ranges.append(str(begin) if begin == previous else f"{begin}-{previous}")
    return ",".join(ranges)


def build_rankfile(plan: ThreadLaunchPlan, allocated_nodes: Sequence[str]) -> str:
    node_count = 1 + max(item.scheduler_node_index for item in plan.assignments)
    if len(allocated_nodes) != node_count or any(not node for node in allocated_nodes):
        raise ValueError("allocated node list does not match launch plan")
    lines = []
    for world_rank, assignment in enumerate(plan.assignments):
        host = allocated_nodes[assignment.scheduler_node_index]
        lines.append(f"rank {world_rank}={host} slot={_cpu_ranges(assignment.cpu_ids)}")
    return "\n".join(lines) + "\n"


def build_environment(
    inherited: Mapping[str, str], plan: ThreadLaunchPlan
) -> dict[str, str]:
    result = dict(inherited)
    for key, value in plan.environment.items():
        result[key] = str(value)
    return result


def build_mpi_command(
    *,
    mpiexec: pathlib.Path,
    hmpi_prefix: pathlib.Path,
    ssh_wrapper: pathlib.Path,
    plan: ThreadLaunchPlan,
    ranks: int,
    rankfile: pathlib.Path,
    sam_job: pathlib.Path,
    job: pathlib.Path,
    platform_context: pathlib.Path,
    environment_profile: pathlib.Path | None,
    thread_context: pathlib.Path | None,
    catalog: pathlib.Path | None,
    launch_plan: pathlib.Path,
) -> list[str]:
    environment_args = ["-x", "PATH", "-x", "LD_LIBRARY_PATH"]
    for name in _THREAD_ENVIRONMENT_ORDER:
        environment_args.extend(("-x", f"{name}={plan.environment[name]}"))
    environment_args.extend(("-x", "HPCKIT_ROOT", "-x", "OPAL_PREFIX", "-x", "KML_ROOT"))
    command = [
        str(mpiexec),
        "--prefix",
        str(hmpi_prefix),
        "--mca",
        "plm_rsh_agent",
        str(ssh_wrapper),
        *environment_args,
        "--mca",
        "rmaps_rank_file_physical",
        "true",
        "--rf",
        str(rankfile),
        "-n",
        str(ranks),
        str(sam_job),
        "--job",
        str(job),
        "--platform-context",
        str(platform_context),
    ]
    if plan.schema == "sam.thread-launch-plan.v1":
        if environment_profile is not None or thread_context is None or catalog is None:
            raise ValueError("legacy v1 runtime requires thread context and catalog only")
        command.extend(("--thread-context", str(thread_context)))
        command.extend(("--thread-catalog", str(catalog)))
    elif plan.schema == "sam.thread-launch-plan.v2":
        raise ValueError("v2 is parser-compatible but is not execution authority")
    else:
        if environment_profile is None or thread_context is not None:
            raise ValueError("v3 runtime requires environment profile and no thread context")
        command.extend(("--environment-profile", str(environment_profile)))
        if plan.selection_status == "qualified":
            if catalog is None:
                raise ValueError("qualified v3 runtime requires selected catalog")
            command.extend(("--thread-catalog", str(catalog)))
        elif catalog is not None:
            raise ValueError("manual/fallback v3 runtime rejects catalog")
    command.extend(("--thread-launch-plan", str(launch_plan)))
    return command


def _require_regular(path: pathlib.Path, label: str) -> pathlib.Path:
    resolved = pathlib.Path(path).resolve()
    if not resolved.is_file():
        raise ValueError(f"{label} is not a regular file: {resolved}")
    return resolved


def _require_executable(path: pathlib.Path, label: str) -> pathlib.Path:
    resolved = _require_regular(path, label)
    if not os.access(resolved, os.X_OK):
        raise ValueError(f"{label} is not executable: {resolved}")
    return resolved


def _validate_mode_arguments(thread_mode: str, threads: int | None) -> LaunchIntent:
    if thread_mode not in ("auto", "manual"):
        raise ValueError("thread mode must be auto or manual")
    if thread_mode == "auto":
        if threads is not None:
            raise ValueError("automatic mode rejects manual threads")
        return LaunchIntent("auto", None)
    if isinstance(threads, bool) or not isinstance(threads, int) or threads <= 0:
        raise ValueError("manual mode requires a positive thread count")
    return LaunchIntent("manual", threads)


def _validate_live_paths(
    live_request: pathlib.Path,
    platform_context: pathlib.Path,
    environment_profile: pathlib.Path,
) -> LiveLaunchInputs:
    request = _require_regular(live_request, "live thread request")
    platform = _require_regular(platform_context, "live platform context")
    environment = _require_regular(environment_profile, "live environment profile")
    try:
        environment_sha = verify_execution_environment_profile_bytes(
            environment.read_bytes()
        )
    except OSError as error:
        raise ValueError(f"live environment profile cannot be read: {error}") from error
    return LiveLaunchInputs(request, platform, environment, environment_sha)


def _write_new_bytes(path: pathlib.Path, data: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        offset = 0
        while offset < len(data):
            written = os.write(descriptor, data[offset:])
            if written <= 0:
                raise OSError("short write while publishing launch artifact")
            offset += written
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_new(path: pathlib.Path, contents: str) -> None:
    _write_new_bytes(path, contents.encode("utf-8"))


def _invoke_selector(
    *,
    selector: pathlib.Path,
    live: LiveLaunchInputs,
    intent: LaunchIntent,
    bundle: VerifiedThreadCatalogBundle | None,
    output: pathlib.Path,
    run_selector: Callable[[list[str]], None] | None,
) -> _SelectedPlan:
    command = [
        str(selector),
        "--request",
        str(live.request_path),
        "--platform-context",
        str(live.platform_context_path),
        "--environment-profile",
        str(live.environment_profile_path),
        "--thread-mode",
        intent.mode,
    ]
    if intent.manual_threads is not None:
        command.extend(("--threads", str(intent.manual_threads)))
    if bundle is not None:
        snapshot_prefix = output.with_suffix("")
        thread_context_snapshot = snapshot_prefix.with_name(
            snapshot_prefix.name + "-thread-context.json"
        )
        catalog_snapshot = snapshot_prefix.with_name(
            snapshot_prefix.name + "-catalog.json"
        )
        _write_new_bytes(thread_context_snapshot, bundle.thread_context_bytes)
        _write_new_bytes(catalog_snapshot, bundle.catalog_bytes)
        command.extend(("--thread-context", str(thread_context_snapshot)))
        command.extend(("--catalog", str(catalog_snapshot)))
    command.extend(("--output", str(output)))
    if run_selector is None:
        subprocess.run(command, check=True)
    else:
        run_selector(command)
    try:
        document = output.read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(f"thread selector did not publish a readable plan: {error}") from error
    plan = parse_launch_plan(document)
    if plan.schema != "sam.thread-launch-plan.v3":
        raise ValueError("selector must publish current launch-plan v3")
    if plan.environment_profile_sha256 != live.environment_profile_sha256:
        raise ValueError("selector plan targets another environment profile")
    if plan.requested_mode != intent.mode:
        raise ValueError("selector plan differs from requested thread mode")
    if intent.mode == "manual":
        if plan.selection_status != "manual" or plan.manual_threads != intent.manual_threads:
            raise ValueError("selector did not preserve the manual thread request")
    elif bundle is not None and plan.selection_status == "qualified":
        if (
            plan.catalog_sha256 != bundle.catalog_sha256
            or plan.budget["blas_threads"] != bundle.selected_blas_threads
        ):
            raise ValueError("qualified plan differs from imported catalog authority")
    elif plan.selection_status not in ("qualified", "safe-affinity-fallback"):
        raise ValueError("automatic selector returned an invalid status")
    return _SelectedPlan(plan, document, bundle if plan.selection_status == "qualified" else None)


def _run_selector(
    *,
    selector: pathlib.Path,
    live: LiveLaunchInputs,
    intent: LaunchIntent,
    bundles: Sequence[VerifiedThreadCatalogBundle],
    temporary_directory: pathlib.Path,
    run_selector: Callable[[list[str]], None] | None,
) -> _SelectedPlan:
    if intent.mode == "manual":
        return _invoke_selector(
            selector=selector,
            live=live,
            intent=intent,
            bundle=None,
            output=temporary_directory / "manual-plan.json",
            run_selector=run_selector,
        )

    qualified: list[_SelectedPlan] = []
    for index, bundle in enumerate(bundles):
        candidate = _invoke_selector(
            selector=selector,
            live=live,
            intent=intent,
            bundle=bundle,
            output=temporary_directory / f"candidate-{index}.json",
            run_selector=run_selector,
        )
        if candidate.plan.selection_status == "qualified":
            qualified.append(candidate)
    if len(qualified) > 1:
        raise ValueError("multiple imported bundles exactly match the live allocation")
    if qualified:
        return qualified[0]
    fallback = _invoke_selector(
        selector=selector,
        live=live,
        intent=intent,
        bundle=None,
        output=temporary_directory / "fallback-plan.json",
        run_selector=run_selector,
    )
    if fallback.plan.selection_status != "safe-affinity-fallback":
        raise ValueError("catalog-free automatic selection did not produce fallback")
    return fallback


def prepare_launch(
    *,
    ranks: int,
    thread_mode: str,
    threads: int | None,
    live_request: pathlib.Path,
    platform_context: pathlib.Path,
    environment_profile: pathlib.Path,
    site_root: pathlib.Path | None,
    qualification_platform_verifier: PlatformContextVerifier | None,
    run_directory: pathlib.Path,
    selector: pathlib.Path,
    allocated_nodes: Sequence[str],
    run_selector: Callable[[list[str]], None] | None = None,
) -> PreparedLaunch:
    """Select from verified catalog facts and create immutable launch artifacts."""

    if ranks <= 0:
        raise ValueError("rank count must be positive")
    intent = _validate_mode_arguments(thread_mode, threads)
    live = _validate_live_paths(live_request, platform_context, environment_profile)
    bundles: tuple[VerifiedThreadCatalogBundle, ...] = ()
    if intent.mode == "auto" and site_root is not None:
        if qualification_platform_verifier is None:
            raise ValueError("automatic catalog import requires a platform verifier")
        bundles = discover_thread_catalog_bundles(
            pathlib.Path(site_root),
            ranks,
            live.environment_profile_sha256,
            qualification_platform_verifier,
        )

    run_directory = pathlib.Path(run_directory).resolve()
    if run_directory.exists():
        raise ValueError(f"run directory already exists: {run_directory}")
    if not run_directory.parent.is_dir():
        raise ValueError(f"run directory parent does not exist: {run_directory.parent}")
    with tempfile.TemporaryDirectory(
        prefix="sam-thread-selection-", dir=run_directory.parent
    ) as temporary:
        selected = _run_selector(
            selector=pathlib.Path(selector),
            live=live,
            intent=intent,
            bundles=bundles,
            temporary_directory=pathlib.Path(temporary),
            run_selector=run_selector,
        )
    require_rank_count(selected.plan, ranks)
    run_directory.mkdir(parents=False, exist_ok=False)
    plan_path = (run_directory / "thread-plan.json").resolve()
    rankfile_path = (run_directory / "rankfile").resolve()
    _write_new(plan_path, selected.document)
    _write_new(rankfile_path, build_rankfile(selected.plan, allocated_nodes))
    bundle = selected.bundle
    catalog_path = None
    if bundle is not None:
        catalog_path = (run_directory / "thread-catalog.json").resolve()
        _write_new_bytes(catalog_path, bundle.catalog_bytes)
    return PreparedLaunch(
        plan=selected.plan,
        bundle_directory=None if bundle is None else bundle.directory,
        plan_path=plan_path,
        rankfile_path=rankfile_path,
        platform_context_path=live.platform_context_path,
        environment_profile_path=live.environment_profile_path,
        thread_context_path=None,
        catalog_path=catalog_path,
    )


def _configured(value: str | None, environment_name: str) -> str | None:
    return value if value is not None else os.environ.get(environment_name)


def _required_path(value: str | None, environment_name: str) -> pathlib.Path:
    selected = _configured(value, environment_name)
    if not selected:
        raise ValueError(f"{environment_name} is not configured")
    return pathlib.Path(selected).resolve()


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch SAM with automatic or manual job-wide BLAS threads"
    )
    parser.add_argument("--thread-mode", choices=("auto", "manual"), default="auto")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--ranks", type=int, required=True)
    parser.add_argument("--job", type=pathlib.Path, required=True)
    parser.add_argument("--live-request")
    parser.add_argument("--platform-context")
    parser.add_argument("--environment-profile")
    parser.add_argument("--site-root")
    parser.add_argument("--qualification-platform-verifier")
    parser.add_argument("--run-directory")
    parser.add_argument("--selector")
    parser.add_argument("--sam-job")
    parser.add_argument("--mpiexec")
    parser.add_argument("--hmpi-prefix")
    parser.add_argument("--ssh-wrapper")
    parser.add_argument(
        "--nodes",
        help="comma-separated allocated hosts; defaults to SAM_ALLOCATED_NODES",
    )
    return parser.parse_args(argv)


def main() -> int:
    arguments = _arguments()
    intent = _validate_mode_arguments(arguments.thread_mode, arguments.threads)
    live_request = _required_path(arguments.live_request, "SAM_THREAD_LIVE_REQUEST")
    platform_context = _required_path(arguments.platform_context, "SAM_PLATFORM_CONTEXT")
    environment_profile = _required_path(
        arguments.environment_profile, "SAM_EXECUTION_ENVIRONMENT_PROFILE"
    )
    site_root = None
    platform_verifier = None
    if intent.mode == "auto":
        site_text = _configured(
            arguments.site_root, "SAM_THREAD_CATALOG_SITE_ROOT"
        )
        if site_text:
            site_root = pathlib.Path(site_text).resolve()
            verifier_path = _required_path(
                arguments.qualification_platform_verifier,
                "SAM_THREAD_PLATFORM_VERIFIER",
            )
            platform_verifier = subprocess_platform_context_verifier(
                _require_executable(verifier_path, "thread platform verifier")
            )

    run_directory = _required_path(
        arguments.run_directory, "SAM_THREAD_RUN_DIRECTORY"
    )
    selector = _require_executable(
        _required_path(arguments.selector, "SAM_THREAD_SELECTOR"),
        "thread selector",
    )
    sam_job = _require_executable(
        _required_path(arguments.sam_job, "SAM_JOB_BINARY"), "SAM job binary"
    )
    mpiexec = _require_executable(
        _required_path(arguments.mpiexec, "SAM_MPIEXEC"), "MPI executable"
    )
    hmpi_prefix = _required_path(arguments.hmpi_prefix, "SAM_HMPI_PREFIX")
    ssh_wrapper = _require_executable(
        _required_path(arguments.ssh_wrapper, "SAM_MPI_SSH_WRAPPER"),
        "MPI SSH wrapper",
    )
    job = _require_regular(arguments.job.resolve(), "SAM job")
    node_text = arguments.nodes or os.environ.get("SAM_ALLOCATED_NODES")
    nodes = (
        [item for item in node_text.split(",") if item]
        if node_text
        else [socket.gethostname()]
    )
    prepared = prepare_launch(
        ranks=arguments.ranks,
        thread_mode=intent.mode,
        threads=intent.manual_threads,
        live_request=live_request,
        platform_context=platform_context,
        environment_profile=environment_profile,
        site_root=site_root,
        qualification_platform_verifier=platform_verifier,
        run_directory=run_directory,
        selector=selector,
        allocated_nodes=nodes,
    )
    command = build_mpi_command(
        mpiexec=mpiexec,
        hmpi_prefix=hmpi_prefix,
        ssh_wrapper=ssh_wrapper,
        plan=prepared.plan,
        ranks=arguments.ranks,
        rankfile=prepared.rankfile_path,
        sam_job=sam_job,
        job=job,
        platform_context=prepared.platform_context_path,
        environment_profile=prepared.environment_profile_path,
        thread_context=prepared.thread_context_path,
        catalog=prepared.catalog_path,
        launch_plan=prepared.plan_path,
    )
    os.execvpe(command[0], command, build_environment(os.environ, prepared.plan))
    return 127


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Strictly verify immutable LingSheng thread catalog-v2 bundles."""

from __future__ import annotations

import dataclasses
import decimal
import hashlib
import json
import os
import pathlib
import re
import stat
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence


_SUITE = "lingsheng-svd8192x4096-ten-gate-v1"
_SELECTION_BASIS = "pzgesvd-primary"
_FILES = (
    "request.json",
    "platform-context.json",
    "environment-profile.json",
    "benchmark-evidence.json",
    "catalog.json",
    "thread-context.json",
    "summary.json",
    "SUCCESS",
)
_JSON_FILES = _FILES[:-1]
_MAXIMUM_FILE_BYTES = 32 * 1024 * 1024
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_HARDWARE_RE = re.compile(r"linux-cpu-fnv-[0-9a-f]{16}\Z")
_DECIMAL_RE = re.compile(
    r"(?:0|[1-9][0-9]*(?:\.[0-9]*[1-9])?(?:e-?[1-9][0-9]*)?)\Z"
)
_ENVIRONMENT_KEYS = (
    "schema",
    "memory_placement",
    "hugepage_mode",
    "numa_policy",
    "hmpi_controls_sha256",
    "math_runtime_sha256",
    "resource_policy_sha256",
    "profile_sha256",
)
_REQUEST_KEYS = (
    "schema",
    "qualification_run_id",
    "benchmark_suite",
    "selection_basis",
    "qualification_binding",
    "candidate_blas_threads",
    "warmup_runs",
    "timed_runs",
    "request_fingerprint",
)
_BINDING_KEYS = (
    "schema",
    "platform_context_sha256",
    "provider_identity",
    "backend_build_identity",
    "validation_manifest_identity",
    "hardware_identity",
    "node_count",
    "world_ranks",
    "ranks_per_node",
    "process_grid",
    "affinity_cpu_count",
    "affinity_policy_sha256",
    "affinity_assignments",
    "affinity_layout_sha256",
    "environment_profile_sha256",
    "binding_fingerprint",
)
_ASSIGNMENT_KEYS = (
    "scheduler_node_index",
    "node_topology_identity",
    "local_rank",
    "numa_id",
    "cpu_ids",
    "role",
)
_EXACT_KEY_KEYS = (
    "provider_identity",
    "backend_build_identity",
    "validation_manifest_identity",
    "hardware_identity",
    "node_count",
    "world_ranks",
    "ranks_per_node",
    "process_grid",
    "affinity_cpu_count",
    "affinity_layout_sha256",
    "environment_profile_sha256",
)
_BENCHMARK_KEYS = (
    "schema",
    "qualification_run_id",
    "benchmark_suite",
    "selection_basis",
    "key",
    "warmup_runs",
    "timed_runs",
    "candidate_blas_threads",
    "pzgesvd_evidence",
    "ten_gate_evidence",
    "selected_blas_threads",
    "evidence_fingerprint",
)
_EVIDENCE_CLASS_KEYS = ("schema", "observations")
_PZGESVD_OBSERVATION_KEYS = (
    "blas_threads",
    "correctness_status",
    "complete_spectrum",
    "residual_max",
    "orthogonality_u_max",
    "orthogonality_vh_max",
    "tolerance",
    "rank_max_elapsed_ns",
    "median_rank_max_elapsed_ns",
    "raw_evidence_sha256",
)
_TEN_GATE_OBSERVATION_KEYS = (
    "blas_threads",
    "correctness_status",
    "gate_count",
    "max_abs_error",
    "tolerance",
    "rank_max_elapsed_ns",
    "median_rank_max_elapsed_ns",
    "raw_evidence_sha256",
)
_CATALOG_KEYS = ("schema", "records", "payload_fingerprint")
_RECORD_KEYS = (
    "key",
    "budget",
    "selection_basis",
    "benchmark_suite",
    "pzgesvd_evidence_sha256",
    "ten_gate_evidence_sha256",
    "qualification_fingerprint",
)
_BUDGET_KEYS = (
    "blas_threads",
    "panel_compute_workers",
    "fully_local_workers",
    "progress_threads",
)
_THREAD_CONTEXT_KEYS = (
    "schema",
    "catalog_sha256",
    "environment_profile_sha256",
    "benchmark_evidence_sha256",
    "affinity_policy_sha256",
    "qualification_run_id",
    "fingerprint",
)
_SUMMARY_KEYS = (
    "schema",
    "qualification_run_id",
    "benchmark_suite",
    "selection_basis",
    "provider_identity",
    "backend_build_identity",
    "validation_manifest_identity",
    "hardware_identity",
    "request_sha256",
    "platform_context_sha256",
    "environment_profile_document_sha256",
    "environment_profile_sha256",
    "benchmark_evidence_sha256",
    "catalog_sha256",
    "catalog_payload_fingerprint",
    "thread_context_sha256",
    "qualification_fingerprint",
    "selected_blas_threads",
    "status",
)
_FACT_KEYS = (
    "schema",
    "provider_identity",
    "backend_build_identity",
    "validation_manifest_identity",
    "world_ranks",
    "process_grid",
    "platform_context_sha256",
)


@dataclasses.dataclass(frozen=True)
class VerifiedPlatformContextFacts:
    provider_identity: str
    backend_build_identity: str
    validation_manifest_identity: str
    world_ranks: int
    process_grid: tuple[int, int]
    platform_context_sha256: str


PlatformContextVerifier = Callable[
    [bytes, str, str, int], VerifiedPlatformContextFacts
]


@dataclasses.dataclass(frozen=True)
class ThreadCatalogExactKey:
    provider_identity: str
    backend_build_identity: str
    validation_manifest_identity: str
    hardware_identity: str
    node_count: int
    world_ranks: int
    ranks_per_node: tuple[int, ...]
    process_grid: tuple[int, int]
    affinity_cpu_count: int
    affinity_layout_sha256: str
    environment_profile_sha256: str


@dataclasses.dataclass(frozen=True)
class VerifiedThreadCatalogBundle:
    directory: pathlib.Path
    request_path: pathlib.Path
    qualification_platform_context_path: pathlib.Path
    environment_profile_path: pathlib.Path
    benchmark_evidence_path: pathlib.Path
    catalog_path: pathlib.Path
    thread_context_path: pathlib.Path
    summary_path: pathlib.Path
    catalog_bytes: bytes
    thread_context_bytes: bytes
    catalog_sha256: str
    environment_profile_sha256: str
    benchmark_evidence_sha256: str
    qualification_run_id: str
    qualification_binding_fingerprint: str
    qualification_fingerprint: str
    selected_blas_threads: int
    exact_key: ThreadCatalogExactKey


@dataclasses.dataclass(frozen=True)
class _RequestAuthority:
    qualification_run_id: str
    binding: Mapping[str, object]
    exact_key: ThreadCatalogExactKey
    affinity_policy_sha256: str
    candidate_threads: tuple[int, ...]
    warmup_runs: int
    timed_runs: int


def _hash_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def _object_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> object:
    raise ValueError(f"non-standard JSON constant is forbidden: {value}")


def _strict_json(value: bytes, label: str) -> dict[str, object]:
    try:
        text = value.decode("utf-8")
        document = json.loads(
            text,
            object_pairs_hook=_object_without_duplicates,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise ValueError(f"invalid {label} JSON: {error}") from error
    if not isinstance(document, dict):
        raise ValueError(f"{label} must be one JSON object")
    if _canonical(document) != value:
        raise ValueError(f"{label} is not canonical JSON")
    return document


def _require_keys(
    value: Mapping[str, object], expected: Sequence[str], label: str
) -> None:
    if tuple(value) != tuple(expected):
        raise ValueError(f"{label} has missing, unexpected, or reordered fields")


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _sha256(value: object, label: str) -> str:
    result = _string(value, label)
    if _SHA256_RE.fullmatch(result) is None:
        raise ValueError(f"{label} must be canonical lowercase SHA-256")
    return result


def _nonnegative_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _positive_int(value: object, label: str) -> int:
    result = _nonnegative_int(value, label)
    if result == 0:
        raise ValueError(f"{label} must be positive")
    return result


def _positive_int_array(value: object, label: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a nonempty array")
    return tuple(_positive_int(item, label) for item in value)


def _verify_fingerprint(
    value: Mapping[str, object], field: str, label: str
) -> str:
    if not value or tuple(value)[-1] != field:
        raise ValueError(f"{label} fingerprint must be the final field")
    supplied = _sha256(value[field], f"{label} fingerprint")
    payload = dict(list(value.items())[:-1])
    if _hash_bytes(_canonical(payload)) != supplied:
        raise ValueError(f"{label} fingerprint mismatch")
    return supplied


def _require_real_directory(path: pathlib.Path, label: str) -> None:
    try:
        info = os.lstat(path)
    except OSError as error:
        raise ValueError(f"{label} cannot be inspected: {error}") from error
    if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
        raise ValueError(f"{label} must be a real directory")
    try:
        if path.resolve(strict=True) != path.absolute():
            raise ValueError(f"{label} path contains a symbolic-link alias")
    except OSError as error:
        raise ValueError(f"{label} cannot be resolved: {error}") from error


def _read_regular_file(path: pathlib.Path, expected: os.stat_result) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise ValueError(f"bundle file cannot be opened: {path.name}: {error}") from error
    try:
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_nlink != 1
            or (opened.st_dev, opened.st_ino) != (expected.st_dev, expected.st_ino)
        ):
            raise ValueError(f"bundle file changed or is aliased: {path.name}")
        if opened.st_size <= 0 or opened.st_size > _MAXIMUM_FILE_BYTES:
            raise ValueError(f"bundle file size is invalid: {path.name}")
        chunks: list[bytes] = []
        size = 0
        while True:
            chunk = os.read(descriptor, min(1024 * 1024, _MAXIMUM_FILE_BYTES + 1))
            if not chunk:
                break
            size += len(chunk)
            if size > _MAXIMUM_FILE_BYTES:
                raise ValueError(f"bundle file is too large: {path.name}")
            chunks.append(chunk)
        finished = os.fstat(descriptor)
        before = (
            opened.st_dev,
            opened.st_ino,
            opened.st_size,
            opened.st_mtime_ns,
            opened.st_ctime_ns,
        )
        after = (
            finished.st_dev,
            finished.st_ino,
            finished.st_size,
            finished.st_mtime_ns,
            finished.st_ctime_ns,
        )
        if size != opened.st_size or before != after:
            raise ValueError(f"bundle file changed while being read: {path.name}")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _read_leaf(directory: pathlib.Path) -> dict[str, bytes]:
    _require_real_directory(directory, "catalog leaf")
    try:
        entries = {entry.name: entry for entry in os.scandir(directory)}
    except OSError as error:
        raise ValueError(f"catalog leaf cannot be enumerated: {error}") from error
    if tuple(sorted(entries)) != tuple(sorted(_FILES)):
        raise ValueError("catalog leaf does not have the exact eight-file allowlist")

    documents: dict[str, bytes] = {}
    inodes: set[tuple[int, int]] = set()
    for name in _FILES:
        path = directory / name
        try:
            info = os.lstat(path)
        except OSError as error:
            raise ValueError(f"bundle file cannot be inspected: {name}: {error}") from error
        if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
            raise ValueError(f"bundle entry must be a real regular file: {name}")
        if info.st_nlink != 1:
            raise ValueError(f"bundle file is a hard-link alias: {name}")
        identity = (info.st_dev, info.st_ino)
        if identity in inodes:
            raise ValueError("two bundle files alias the same inode")
        inodes.add(identity)
        documents[name] = _read_regular_file(path, info)
    return documents


def _verify_success(documents: Mapping[str, bytes]) -> None:
    expected = (_hash_bytes(documents["summary.json"]) + "\n").encode("ascii")
    if documents["SUCCESS"] != expected:
        raise ValueError("SUCCESS marker does not authenticate summary.json")


def _verify_summary_digests(
    summary: Mapping[str, object], documents: Mapping[str, bytes]
) -> None:
    _require_keys(summary, _SUMMARY_KEYS, "qualification summary")
    if summary["schema"] != "sam.thread-qualification-summary.v2":
        raise ValueError("unsupported qualification summary schema")
    digest_fields = {
        "request_sha256": "request.json",
        "platform_context_sha256": "platform-context.json",
        "environment_profile_document_sha256": "environment-profile.json",
        "benchmark_evidence_sha256": "benchmark-evidence.json",
        "catalog_sha256": "catalog.json",
        "thread_context_sha256": "thread-context.json",
    }
    for field, name in digest_fields.items():
        if _sha256(summary[field], field) != _hash_bytes(documents[name]):
            raise ValueError(f"summary digest mismatch for {name}")


def _verify_environment(value: Mapping[str, object]) -> str:
    _require_keys(value, _ENVIRONMENT_KEYS, "environment profile")
    if value["schema"] != "sam.execution-environment-profile.v1":
        raise ValueError("unsupported environment profile schema")
    if value["memory_placement"] not in ("ordinary", "hbm"):
        raise ValueError("environment memory placement is invalid")
    if value["hugepage_mode"] not in (
        "disabled",
        "transparent",
        "explicit-hugetlb",
    ):
        raise ValueError("environment HugePage mode is invalid")
    _string(value["numa_policy"], "environment NUMA policy")
    for field in (
        "hmpi_controls_sha256",
        "math_runtime_sha256",
        "resource_policy_sha256",
    ):
        _sha256(value[field], field)
    return _verify_fingerprint(value, "profile_sha256", "environment profile")


def verify_execution_environment_profile_bytes(document: bytes) -> str:
    """Return the authenticated identity from canonical environment bytes."""

    return _verify_environment(_strict_json(document, "environment profile"))


def _parse_assignment(value: object) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError("affinity assignment must be an object")
    _require_keys(value, _ASSIGNMENT_KEYS, "affinity assignment")
    _nonnegative_int(value["scheduler_node_index"], "scheduler node index")
    _string(value["node_topology_identity"], "node topology identity")
    _nonnegative_int(value["local_rank"], "local rank")
    _nonnegative_int(value["numa_id"], "NUMA id")
    cpus = value["cpu_ids"]
    if not isinstance(cpus, list) or not cpus:
        raise ValueError("affinity CPU ids must be a nonempty array")
    parsed_cpus = tuple(_nonnegative_int(cpu, "CPU id") for cpu in cpus)
    if parsed_cpus != tuple(sorted(set(parsed_cpus))):
        raise ValueError("affinity CPU ids must be sorted and unique")
    if value["role"] != "compute":
        raise ValueError("affinity assignment role must be compute")
    return value


def _verify_assignments(
    values: object, node_count: int, world_ranks: int, affinity_cpu_count: int
) -> tuple[Mapping[str, object], ...]:
    if not isinstance(values, list) or len(values) != world_ranks:
        raise ValueError("affinity assignment count does not match world ranks")
    assignments = tuple(_parse_assignment(value) for value in values)
    order = tuple(
        (int(item["scheduler_node_index"]), int(item["local_rank"]))
        for item in assignments
    )
    if order != tuple(sorted(order)):
        raise ValueError("affinity assignments are not canonically ordered")

    by_node: dict[int, list[Mapping[str, object]]] = {}
    for assignment in assignments:
        node = int(assignment["scheduler_node_index"])
        by_node.setdefault(node, []).append(assignment)
        if len(assignment["cpu_ids"]) != affinity_cpu_count:
            raise ValueError("rank affinity CPU count is inconsistent")
    if tuple(sorted(by_node)) != tuple(range(node_count)):
        raise ValueError("scheduler node indices are not contiguous")
    for node, items in by_node.items():
        local_ranks = tuple(int(item["local_rank"]) for item in items)
        if local_ranks != tuple(range(len(items))):
            raise ValueError("local rank indices are not contiguous")
        topology = {str(item["node_topology_identity"]) for item in items}
        if len(topology) != 1:
            raise ValueError("same-node topology identities disagree")
        claimed: set[int] = set()
        for item in items:
            cpus = {int(cpu) for cpu in item["cpu_ids"]}
            if claimed.intersection(cpus):
                raise ValueError(f"same-node affinity masks overlap on node {node}")
            claimed.update(cpus)
    return assignments


def _affinity_layout_sha256(
    assignments: Sequence[Mapping[str, object]], policy_sha256: str
) -> str:
    payload = {
        "affinity_policy_sha256": policy_sha256,
        "assignments": list(assignments),
    }
    return _hash_bytes(_canonical(payload))


def _parse_exact_key(value: object, label: str) -> ThreadCatalogExactKey:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    _require_keys(value, _EXACT_KEY_KEYS, label)
    ranks_per_node = _positive_int_array(value["ranks_per_node"], "ranks per node")
    process_grid = _positive_int_array(value["process_grid"], "process grid")
    if len(process_grid) != 2:
        raise ValueError("process grid must contain two dimensions")
    return ThreadCatalogExactKey(
        provider_identity=_string(value["provider_identity"], "provider identity"),
        backend_build_identity=_string(
            value["backend_build_identity"], "backend build identity"
        ),
        validation_manifest_identity=_string(
            value["validation_manifest_identity"], "validation manifest identity"
        ),
        hardware_identity=_string(value["hardware_identity"], "hardware identity"),
        node_count=_positive_int(value["node_count"], "node count"),
        world_ranks=_positive_int(value["world_ranks"], "world ranks"),
        ranks_per_node=ranks_per_node,
        process_grid=(process_grid[0], process_grid[1]),
        affinity_cpu_count=_positive_int(
            value["affinity_cpu_count"], "affinity CPU count"
        ),
        affinity_layout_sha256=_sha256(
            value["affinity_layout_sha256"], "affinity layout digest"
        ),
        environment_profile_sha256=_sha256(
            value["environment_profile_sha256"], "environment profile identity"
        ),
    )


def _binding_exact_key(binding: Mapping[str, object]) -> ThreadCatalogExactKey:
    return _parse_exact_key(
        {
            field: binding[field]
            for field in _EXACT_KEY_KEYS
        },
        "qualification binding exact key",
    )


def _verify_request(
    request: Mapping[str, object],
    environment_sha256: str,
    platform_bytes: bytes,
    expected_ranks: int,
    platform_context_verifier: PlatformContextVerifier,
) -> _RequestAuthority:
    _require_keys(request, _REQUEST_KEYS, "qualification request")
    if request["schema"] != "sam.thread-qualification-request.v3":
        raise ValueError("formal catalog-v2 import requires request-v3")
    run_id = _string(request["qualification_run_id"], "qualification run id")
    if request["benchmark_suite"] != _SUITE or request["selection_basis"] != _SELECTION_BASIS:
        raise ValueError("qualification workload contract is unsupported")
    binding = request["qualification_binding"]
    if not isinstance(binding, dict):
        raise ValueError("qualification binding must be an object")
    _require_keys(binding, _BINDING_KEYS, "qualification binding")
    if binding["schema"] != "sam.thread-qualification-platform-binding.v1":
        raise ValueError("unsupported qualification platform binding schema")
    _verify_fingerprint(binding, "binding_fingerprint", "qualification binding")
    _verify_fingerprint(request, "request_fingerprint", "qualification request")

    provider = _string(binding["provider_identity"], "binding provider identity")
    build = _string(binding["backend_build_identity"], "binding build identity")
    ranks = _positive_int(binding["world_ranks"], "binding world ranks")
    if ranks != expected_ranks:
        raise ValueError("binding world ranks differ from requested rank directory")
    facts = platform_context_verifier(platform_bytes, provider, build, ranks)
    if not isinstance(facts, VerifiedPlatformContextFacts):
        raise ValueError("platform verifier returned an untrusted result type")
    if facts.provider_identity != provider or facts.backend_build_identity != build:
        raise ValueError("platform verifier identities differ from binding")
    if facts.validation_manifest_identity != _string(
        binding["validation_manifest_identity"], "binding validation identity"
    ):
        raise ValueError("platform validation manifest differs from binding")
    platform_sha = _hash_bytes(platform_bytes)
    if (
        facts.platform_context_sha256 != platform_sha
        or _sha256(binding["platform_context_sha256"], "binding platform digest")
        != platform_sha
    ):
        raise ValueError("platform context digest differs from binding")
    if facts.world_ranks != expected_ranks:
        raise ValueError("platform rank count differs from requested rank directory")

    node_count = _positive_int(binding["node_count"], "binding node count")
    affinity_count = _positive_int(
        binding["affinity_cpu_count"], "binding affinity CPU count"
    )
    assignments = _verify_assignments(
        binding["affinity_assignments"], node_count, ranks, affinity_count
    )
    ranks_per_node = tuple(
        sum(int(item["scheduler_node_index"]) == node for item in assignments)
        for node in range(node_count)
    )
    binding_ranks_per_node = _positive_int_array(
        binding["ranks_per_node"], "binding ranks per node"
    )
    if (
        len(binding_ranks_per_node) != node_count
        or binding_ranks_per_node != ranks_per_node
    ):
        raise ValueError("binding ranks-per-node does not match assignments")
    process_grid_values = _positive_int_array(binding["process_grid"], "process grid")
    if len(process_grid_values) != 2:
        raise ValueError("binding process grid must have two dimensions")
    process_grid = (process_grid_values[0], process_grid_values[1])
    if (
        process_grid[0] * process_grid[1] != ranks
        or facts.process_grid != process_grid
        or sum(ranks_per_node) != ranks
    ):
        raise ValueError("binding rank topology differs from platform context")
    hardware = _string(binding["hardware_identity"], "binding hardware identity")
    if _HARDWARE_RE.fullmatch(hardware) is None:
        raise ValueError("binding hardware identity is not LingSheng v1 canonical")
    policy = _sha256(binding["affinity_policy_sha256"], "affinity policy digest")
    layout = _affinity_layout_sha256(assignments, policy)
    if _sha256(binding["affinity_layout_sha256"], "affinity layout digest") != layout:
        raise ValueError("binding affinity layout digest mismatch")
    if _sha256(
        binding["environment_profile_sha256"], "binding environment identity"
    ) != environment_sha256:
        raise ValueError("binding environment identity mismatch")

    candidates = _positive_int_array(
        request["candidate_blas_threads"], "candidate BLAS threads"
    )
    if candidates != tuple(sorted(set(candidates))):
        raise ValueError("candidate BLAS threads must be strictly increasing")
    if any(thread >= affinity_count for thread in candidates):
        raise ValueError("candidate BLAS threads exceed affinity budget")
    warmup_runs = _positive_int(request["warmup_runs"], "warmup runs")
    timed_runs = _positive_int(request["timed_runs"], "timed runs")
    if timed_runs < 3 or timed_runs % 2 == 0:
        raise ValueError("timed runs must be odd and at least three")
    exact_key = _binding_exact_key(binding)
    if exact_key.ranks_per_node != ranks_per_node or exact_key.process_grid != process_grid:
        raise ValueError("binding exact key topology is inconsistent")
    return _RequestAuthority(
        qualification_run_id=run_id,
        binding=binding,
        exact_key=exact_key,
        affinity_policy_sha256=policy,
        candidate_threads=candidates,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
    )


def _decimal_value(value: object, label: str) -> decimal.Decimal:
    text = _string(value, label)
    if _DECIMAL_RE.fullmatch(text) is None:
        raise ValueError(f"{label} is not a canonical nonnegative decimal")
    result = decimal.Decimal(text)
    if not result.is_finite() or result < 0:
        raise ValueError(f"{label} must be finite and nonnegative")
    return result


def _verify_observations(
    evidence: object,
    *,
    pzgesvd: bool,
    candidates: tuple[int, ...],
    timed_runs: int,
) -> tuple[int, ...]:
    label = "PZGESVD evidence" if pzgesvd else "ten-gate evidence"
    if not isinstance(evidence, dict):
        raise ValueError(f"{label} must be an object")
    _require_keys(evidence, _EVIDENCE_CLASS_KEYS, label)
    expected_schema = (
        "sam.pzgesvd-thread-evidence.v1"
        if pzgesvd
        else "sam.ten-gate-thread-evidence.v1"
    )
    if evidence["schema"] != expected_schema:
        raise ValueError(f"unsupported {label} schema")
    observations = evidence["observations"]
    if not isinstance(observations, list) or len(observations) != len(candidates):
        raise ValueError(f"{label} observation count mismatch")
    medians: list[int] = []
    for expected_thread, observation in zip(candidates, observations):
        if not isinstance(observation, dict):
            raise ValueError(f"{label} observation must be an object")
        _require_keys(
            observation,
            _PZGESVD_OBSERVATION_KEYS if pzgesvd else _TEN_GATE_OBSERVATION_KEYS,
            f"{label} observation",
        )
        if _positive_int(observation["blas_threads"], "observation threads") != expected_thread:
            raise ValueError(f"{label} thread order mismatch")
        if observation["correctness_status"] != "pass":
            raise ValueError(f"{label} correctness did not pass")
        tolerance = _decimal_value(observation["tolerance"], "tolerance")
        if pzgesvd:
            if observation["complete_spectrum"] is not True:
                raise ValueError("PZGESVD evidence lacks the complete spectrum")
            error_fields = (
                "residual_max",
                "orthogonality_u_max",
                "orthogonality_vh_max",
            )
        else:
            if _positive_int(observation["gate_count"], "gate count") != 10:
                raise ValueError("ten-gate evidence does not contain ten gates")
            error_fields = ("max_abs_error",)
        for field in error_fields:
            if _decimal_value(observation[field], field) > tolerance:
                raise ValueError(f"{label} error exceeds tolerance")
        times = _positive_int_array(
            observation["rank_max_elapsed_ns"], "rank-max elapsed time"
        )
        if len(times) != timed_runs:
            raise ValueError(f"{label} timing count mismatch")
        median = sorted(times)[timed_runs // 2]
        if _positive_int(
            observation["median_rank_max_elapsed_ns"], "stored timing median"
        ) != median:
            raise ValueError(f"{label} stored median mismatch")
        _sha256(observation["raw_evidence_sha256"], "raw evidence digest")
        medians.append(median)
    return tuple(medians)


def _verify_benchmark(
    value: Mapping[str, object], authority: _RequestAuthority
) -> tuple[int, str, str, str]:
    _require_keys(value, _BENCHMARK_KEYS, "benchmark evidence")
    if value["schema"] != "sam.thread-benchmark-evidence.v2":
        raise ValueError("unsupported benchmark evidence schema")
    _verify_fingerprint(value, "evidence_fingerprint", "benchmark evidence")
    if (
        value["qualification_run_id"] != authority.qualification_run_id
        or value["benchmark_suite"] != _SUITE
        or value["selection_basis"] != _SELECTION_BASIS
    ):
        raise ValueError("benchmark identity differs from request")
    if _positive_int(value["warmup_runs"], "benchmark warmup runs") != authority.warmup_runs:
        raise ValueError("benchmark warmup count differs from request")
    if _positive_int(value["timed_runs"], "benchmark timed runs") != authority.timed_runs:
        raise ValueError("benchmark timing count differs from request")
    candidates = _positive_int_array(
        value["candidate_blas_threads"], "benchmark candidate threads"
    )
    if candidates != authority.candidate_threads:
        raise ValueError("benchmark candidates differ from request")
    exact_key = _parse_exact_key(value["key"], "benchmark exact key")
    if exact_key != authority.exact_key:
        raise ValueError("benchmark exact key differs from request binding")
    pzgesvd_medians = _verify_observations(
        value["pzgesvd_evidence"],
        pzgesvd=True,
        candidates=candidates,
        timed_runs=authority.timed_runs,
    )
    _verify_observations(
        value["ten_gate_evidence"],
        pzgesvd=False,
        candidates=candidates,
        timed_runs=authority.timed_runs,
    )
    selected = _positive_int(value["selected_blas_threads"], "selected threads")
    expected_selected = min(zip(pzgesvd_medians, candidates))[1]
    if selected != expected_selected:
        raise ValueError("selected threads do not minimize PZGESVD median and T")
    pzgesvd_sha = _hash_bytes(_canonical(value["pzgesvd_evidence"]))
    ten_gate_sha = _hash_bytes(_canonical(value["ten_gate_evidence"]))
    return selected, pzgesvd_sha, ten_gate_sha, _hash_bytes(_canonical(value))


def _verify_catalog(
    value: Mapping[str, object],
    authority: _RequestAuthority,
    selected_threads: int,
    pzgesvd_sha256: str,
    ten_gate_sha256: str,
) -> tuple[str, str]:
    _require_keys(value, _CATALOG_KEYS, "thread catalog")
    if value["schema"] != "sam.thread-qualification-catalog.v2":
        raise ValueError("strict bundle importer requires catalog-v2")
    records = value["records"]
    if not isinstance(records, list) or len(records) != 1:
        raise ValueError("one leaf catalog must contain exactly one record")
    record = records[0]
    if not isinstance(record, dict):
        raise ValueError("catalog record must be an object")
    _require_keys(record, _RECORD_KEYS, "catalog record")
    qualification_fingerprint = _verify_fingerprint(
        record, "qualification_fingerprint", "catalog record"
    )
    if _parse_exact_key(record["key"], "catalog exact key") != authority.exact_key:
        raise ValueError("catalog exact key differs from benchmark/request")
    budget = record["budget"]
    if not isinstance(budget, dict):
        raise ValueError("catalog budget must be an object")
    _require_keys(budget, _BUDGET_KEYS, "catalog budget")
    if (
        _positive_int(budget["blas_threads"], "catalog BLAS threads")
        != selected_threads
        or _positive_int(budget["panel_compute_workers"], "panel workers") != 1
        or _positive_int(budget["fully_local_workers"], "local workers") != 1
        or _nonnegative_int(budget["progress_threads"], "progress threads") != 0
        or selected_threads >= authority.exact_key.affinity_cpu_count
    ):
        raise ValueError("catalog budget differs from qualified selection")
    if record["selection_basis"] != _SELECTION_BASIS or record["benchmark_suite"] != _SUITE:
        raise ValueError("catalog workload identity is unsupported")
    if _sha256(record["pzgesvd_evidence_sha256"], "PZGESVD evidence digest") != pzgesvd_sha256:
        raise ValueError("catalog PZGESVD evidence digest mismatch")
    if _sha256(record["ten_gate_evidence_sha256"], "ten-gate evidence digest") != ten_gate_sha256:
        raise ValueError("catalog ten-gate evidence digest mismatch")
    payload_fingerprint = _verify_fingerprint(value, "payload_fingerprint", "catalog")
    return qualification_fingerprint, payload_fingerprint


def _verify_thread_context(
    value: Mapping[str, object],
    *,
    catalog_sha256: str,
    environment_sha256: str,
    benchmark_sha256: str,
    authority: _RequestAuthority,
) -> None:
    _require_keys(value, _THREAD_CONTEXT_KEYS, "thread context")
    if value["schema"] != "sam.product-thread-context.v2":
        raise ValueError("unsupported product thread-context schema")
    _verify_fingerprint(value, "fingerprint", "thread context")
    expected = {
        "catalog_sha256": catalog_sha256,
        "environment_profile_sha256": environment_sha256,
        "benchmark_evidence_sha256": benchmark_sha256,
        "affinity_policy_sha256": authority.affinity_policy_sha256,
        "qualification_run_id": authority.qualification_run_id,
    }
    for field, expected_value in expected.items():
        actual = _sha256(value[field], field) if field.endswith("sha256") else _string(value[field], field)
        if actual != expected_value:
            raise ValueError(f"thread-context {field} mismatch")


def _verify_summary_values(
    summary: Mapping[str, object],
    authority: _RequestAuthority,
    *,
    environment_sha256: str,
    catalog_payload_fingerprint: str,
    qualification_fingerprint: str,
    selected_threads: int,
) -> None:
    binding = authority.binding
    expected = {
        "qualification_run_id": authority.qualification_run_id,
        "benchmark_suite": _SUITE,
        "selection_basis": _SELECTION_BASIS,
        "provider_identity": binding["provider_identity"],
        "backend_build_identity": binding["backend_build_identity"],
        "validation_manifest_identity": binding["validation_manifest_identity"],
        "hardware_identity": binding["hardware_identity"],
        "environment_profile_sha256": environment_sha256,
        "catalog_payload_fingerprint": catalog_payload_fingerprint,
        "qualification_fingerprint": qualification_fingerprint,
        "status": "qualified",
    }
    for field, expected_value in expected.items():
        if summary[field] != expected_value:
            raise ValueError(f"summary {field} mismatch")
    if _positive_int(
        summary["selected_blas_threads"], "summary selected BLAS threads"
    ) != selected_threads:
        raise ValueError("summary selected_blas_threads mismatch")
    for field in (
        "environment_profile_sha256",
        "catalog_payload_fingerprint",
        "qualification_fingerprint",
    ):
        _sha256(summary[field], f"summary {field}")


def _verify_directory_names(
    directory: pathlib.Path,
    *,
    expected_ranks: int,
    environment_sha256: str,
    qualification_fingerprint: str,
) -> None:
    if directory.name != qualification_fingerprint:
        raise ValueError("catalog leaf name differs from qualification fingerprint")
    if directory.parent.name != environment_sha256:
        raise ValueError("environment directory differs from profile identity")
    if directory.parent.parent.name != f"rank-{expected_ranks}":
        raise ValueError("rank directory differs from bundle rank count")
    _sha256(directory.name, "qualification directory name")
    _sha256(directory.parent.name, "environment directory name")


def verify_thread_catalog_bundle(
    directory: pathlib.Path,
    expected_ranks: int,
    platform_context_verifier: PlatformContextVerifier,
) -> VerifiedThreadCatalogBundle:
    """Verify and return one immutable external qualification bundle."""

    if expected_ranks <= 0:
        raise ValueError("expected rank count must be positive")
    if not callable(platform_context_verifier):
        raise ValueError("platform-context verifier is required")
    directory = pathlib.Path(directory)
    documents = _read_leaf(directory)
    _verify_success(documents)
    parsed = {
        name: _strict_json(documents[name], name) for name in _JSON_FILES
    }
    summary = parsed["summary.json"]
    _verify_summary_digests(summary, documents)
    environment_sha256 = _verify_environment(parsed["environment-profile.json"])
    authority = _verify_request(
        parsed["request.json"],
        environment_sha256,
        documents["platform-context.json"],
        expected_ranks,
        platform_context_verifier,
    )
    selected, pzgesvd_sha, ten_gate_sha, benchmark_sha256 = _verify_benchmark(
        parsed["benchmark-evidence.json"], authority
    )
    qualification_fingerprint, catalog_payload_fingerprint = _verify_catalog(
        parsed["catalog.json"],
        authority,
        selected,
        pzgesvd_sha,
        ten_gate_sha,
    )
    catalog_sha256 = _hash_bytes(documents["catalog.json"])
    _verify_thread_context(
        parsed["thread-context.json"],
        catalog_sha256=catalog_sha256,
        environment_sha256=environment_sha256,
        benchmark_sha256=benchmark_sha256,
        authority=authority,
    )
    _verify_summary_values(
        summary,
        authority,
        environment_sha256=environment_sha256,
        catalog_payload_fingerprint=catalog_payload_fingerprint,
        qualification_fingerprint=qualification_fingerprint,
        selected_threads=selected,
    )
    _verify_directory_names(
        directory,
        expected_ranks=expected_ranks,
        environment_sha256=environment_sha256,
        qualification_fingerprint=qualification_fingerprint,
    )
    return VerifiedThreadCatalogBundle(
        directory=directory,
        request_path=directory / "request.json",
        qualification_platform_context_path=directory / "platform-context.json",
        environment_profile_path=directory / "environment-profile.json",
        benchmark_evidence_path=directory / "benchmark-evidence.json",
        catalog_path=directory / "catalog.json",
        thread_context_path=directory / "thread-context.json",
        summary_path=directory / "summary.json",
        catalog_bytes=documents["catalog.json"],
        thread_context_bytes=documents["thread-context.json"],
        catalog_sha256=catalog_sha256,
        environment_profile_sha256=environment_sha256,
        benchmark_evidence_sha256=benchmark_sha256,
        qualification_run_id=authority.qualification_run_id,
        qualification_binding_fingerprint=_sha256(
            authority.binding["binding_fingerprint"], "binding fingerprint"
        ),
        qualification_fingerprint=qualification_fingerprint,
        selected_blas_threads=selected,
        exact_key=authority.exact_key,
    )


def discover_thread_catalog_bundles(
    site_root: pathlib.Path,
    expected_ranks: int,
    live_environment_profile_sha256: str,
    platform_context_verifier: PlatformContextVerifier,
) -> tuple[VerifiedThreadCatalogBundle, ...]:
    """Verify every leaf for one live rank/environment directory."""

    if expected_ranks <= 0:
        raise ValueError("expected rank count must be positive")
    environment_sha256 = _sha256(
        live_environment_profile_sha256, "live environment profile identity"
    )
    site_root = pathlib.Path(site_root)
    rank_directory = site_root / f"rank-{expected_ranks}"
    environment_directory = rank_directory / environment_sha256
    if not os.path.lexists(environment_directory):
        return ()
    _require_real_directory(site_root, "catalog site root")
    _require_real_directory(rank_directory, "catalog rank directory")
    _require_real_directory(environment_directory, "catalog environment directory")
    try:
        names = sorted(entry.name for entry in os.scandir(environment_directory))
    except OSError as error:
        raise ValueError(f"catalog environment cannot be enumerated: {error}") from error
    verified = tuple(
        verify_thread_catalog_bundle(
            environment_directory / name, expected_ranks, platform_context_verifier
        )
        for name in names
    )
    seen: set[ThreadCatalogExactKey] = set()
    for bundle in verified:
        if bundle.exact_key in seen:
            raise ValueError("catalog environment contains duplicate exact keys")
        seen.add(bundle.exact_key)
    return verified


def _parse_platform_facts(
    document: bytes,
    expected_provider: str,
    expected_build: str,
    expected_ranks: int,
    platform_bytes: bytes,
) -> VerifiedPlatformContextFacts:
    value = _strict_json(document, "platform facts")
    _require_keys(value, _FACT_KEYS, "platform facts")
    if value["schema"] != "sam.thread-qualification-platform-facts.v1":
        raise ValueError("unsupported platform facts schema")
    process_grid = _positive_int_array(value["process_grid"], "facts process grid")
    if len(process_grid) != 2:
        raise ValueError("facts process grid must have two dimensions")
    facts = VerifiedPlatformContextFacts(
        provider_identity=_string(value["provider_identity"], "facts provider"),
        backend_build_identity=_string(value["backend_build_identity"], "facts build"),
        validation_manifest_identity=_sha256(
            value["validation_manifest_identity"], "facts validation identity"
        ),
        world_ranks=_positive_int(value["world_ranks"], "facts world ranks"),
        process_grid=(process_grid[0], process_grid[1]),
        platform_context_sha256=_sha256(
            value["platform_context_sha256"], "facts platform digest"
        ),
    )
    if (
        facts.provider_identity != expected_provider
        or facts.backend_build_identity != expected_build
        or facts.world_ranks != expected_ranks
        or facts.process_grid[0] * facts.process_grid[1] != expected_ranks
        or facts.platform_context_sha256 != _hash_bytes(platform_bytes)
    ):
        raise ValueError("platform verifier output differs from its input expectations")
    return facts


def subprocess_platform_context_verifier(
    executable: pathlib.Path,
) -> PlatformContextVerifier:
    """Return a strict snapshot adapter around sam-thread-platform-verify.out."""

    executable = pathlib.Path(executable)

    def verify(
        platform_bytes: bytes, expected_provider: str, expected_build: str, ranks: int
    ) -> VerifiedPlatformContextFacts:
        if not isinstance(platform_bytes, bytes) or not platform_bytes:
            raise ValueError("platform-context snapshot must be nonempty bytes")
        with tempfile.TemporaryDirectory(prefix="sam-thread-platform-") as temporary:
            snapshot = pathlib.Path(temporary) / "platform-context.json"
            with snapshot.open("xb") as output:
                output.write(platform_bytes)
                output.flush()
                os.fsync(output.fileno())
            try:
                result = subprocess.run(
                    [
                        os.fspath(executable),
                        "--platform-context",
                        os.fspath(snapshot),
                        "--expected-provider",
                        expected_provider,
                        "--expected-build",
                        expected_build,
                        "--expected-ranks",
                        str(ranks),
                    ],
                    check=False,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=30,
                )
            except (OSError, subprocess.SubprocessError) as error:
                raise ValueError(f"platform verifier could not run: {error}") from error
        if result.returncode != 0:
            diagnostic = result.stderr[:1024].decode("utf-8", errors="replace").strip()
            raise ValueError(
                f"platform verifier rejected context with status {result.returncode}: {diagnostic}"
            )
        if not result.stdout.endswith(b"\n") or result.stdout.count(b"\n") != 1:
            raise ValueError("platform verifier output must be one canonical JSON line")
        return _parse_platform_facts(
            result.stdout[:-1],
            expected_provider,
            expected_build,
            ranks,
            platform_bytes,
        )

    return verify

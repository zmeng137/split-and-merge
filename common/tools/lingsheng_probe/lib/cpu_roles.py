#!/usr/bin/env python3
"""Derive LingSheng compute/housekeeping CPU roles from sourced facts."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping, Sequence


@dataclasses.dataclass(frozen=True)
class HostCpuRoleLayout:
    host: str
    topology_identity: str
    numa_ids: tuple[int, ...]
    numa_compute_cpus: tuple[tuple[int, ...], ...]
    compute_cpus: tuple[int, ...]
    housekeeping_cpus: tuple[int, ...]
    multithread_qualification_eligible: bool
    fallback_reason: str


@dataclasses.dataclass(frozen=True)
class RankCpuAssignment:
    scheduler_node_index: int
    node_topology_identity: str
    local_rank: int
    numa_id: int
    cpu_ids: tuple[int, ...]
    role: str = "compute"


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _nonnegative_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _cpu_list(value: object, label: str, *, allow_empty: bool = False) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    cpus = tuple(_nonnegative_int(cpu, label) for cpu in value)
    if (not cpus and not allow_empty) or tuple(sorted(set(cpus))) != cpus:
        raise ValueError(f"{label} must be sorted, unique, and valid")
    return cpus


def _policy(value: Mapping[str, object]) -> tuple[int, int, int, tuple[int, ...]]:
    expected = {
        "schema",
        "cpu_bearing_numa_count",
        "online_cpus_per_numa",
        "compute_cpus_per_numa",
        "housekeeping_cpu_ids",
    }
    if set(value) != expected or value["schema"] != "sam.lingsheng-cpu-roles.v1":
        raise ValueError("LingSheng CPU-role policy is invalid")
    numa_count = _positive_int(value["cpu_bearing_numa_count"], "NUMA count")
    online_per_numa = _positive_int(
        value["online_cpus_per_numa"], "online CPUs per NUMA"
    )
    compute_per_numa = _positive_int(
        value["compute_cpus_per_numa"], "compute CPUs per NUMA"
    )
    housekeeping = _cpu_list(value["housekeeping_cpu_ids"], "housekeeping CPUs")
    if compute_per_numa + 1 != online_per_numa or len(housekeeping) != numa_count:
        raise ValueError("LingSheng CPU-role policy counts are inconsistent")
    return numa_count, online_per_numa, compute_per_numa, housekeeping


def housekeeping_cpu_ids(policy: Mapping[str, object]) -> tuple[int, ...]:
    """Return the validated site-policy housekeeping CPU identities."""

    return _policy(policy)[3]


def derive_host_cpu_roles(
    inventory: Mapping[str, object],
    policy: Mapping[str, object],
    *,
    effective_cgroup_cpus: Sequence[int],
) -> HostCpuRoleLayout:
    """Derive placement CPUs without trusting the launcher-parent mask."""

    numa_count, online_per_numa, compute_per_numa, expected_housekeeping = _policy(
        policy
    )
    if inventory.get("schema_version") != 2:
        raise ValueError("host inventory schema is unsupported")
    host = inventory.get("host")
    if not isinstance(host, str) or not host:
        raise ValueError("host inventory identity is missing")
    online = _cpu_list(inventory.get("online_cpus"), "online CPUs")
    isolated = _cpu_list(
        inventory.get("isolated_cpus"), "isolated CPUs", allow_empty=True
    )
    affinity = _cpu_list(inventory.get("affinity_cpus"), "parent affinity CPUs")
    cgroup = tuple(sorted(set(_nonnegative_int(cpu, "cgroup CPU") for cpu in effective_cgroup_cpus)))
    if not cgroup:
        raise ValueError("effective cgroup CPU set is empty")
    if not set(affinity) <= set(online) or not set(cgroup) <= set(online):
        raise ValueError("affinity or cgroup contains an offline CPU")

    raw_nodes = inventory.get("numa_nodes")
    if not isinstance(raw_nodes, list):
        raise ValueError("host inventory NUMA rows are missing")
    nodes: list[tuple[int, tuple[int, ...]]] = []
    for raw in raw_nodes:
        if not isinstance(raw, dict):
            raise ValueError("host inventory NUMA row is invalid")
        node_id = _nonnegative_int(raw.get("id"), "NUMA id")
        cpus = _cpu_list(raw.get("cpus"), f"NUMA {node_id} CPUs", allow_empty=True)
        if cpus:
            nodes.append((node_id, cpus))
    nodes.sort()
    if len(nodes) != numa_count or len({node for node, _ in nodes}) != numa_count:
        raise ValueError("CPU-bearing NUMA count differs from site policy")

    compute_by_numa: list[tuple[int, ...]] = []
    housekeeping: list[int] = []
    covered: set[int] = set()
    for ordinal, (_, cpus) in enumerate(nodes):
        if len(cpus) != online_per_numa or covered.intersection(cpus):
            raise ValueError("NUMA CPU membership differs from site policy")
        compute = cpus[:compute_per_numa]
        house = cpus[compute_per_numa]
        if house != expected_housekeeping[ordinal]:
            raise ValueError("housekeeping CPU identity differs from site policy")
        compute_by_numa.append(compute)
        housekeeping.append(house)
        covered.update(cpus)
    if covered != set(online):
        raise ValueError("online CPUs are not exactly covered by CPU-bearing NUMA rows")
    compute = tuple(cpu for row in compute_by_numa for cpu in row)
    if not set(compute) <= set(cgroup):
        raise ValueError("effective cgroup does not authorize every compute CPU")
    multithread = set(compute) <= set(isolated)
    reason = "" if multithread else "compute CPUs are not fully isolated"
    topology_payload = {
        "policy": dict(policy),
        "numa": [
            {"id": node_id, "compute_cpus": list(compute_by_numa[index]),
             "housekeeping_cpu": housekeeping[index]}
            for index, (node_id, _) in enumerate(nodes)
        ],
        "effective_cgroup_cpus": list(cgroup),
    }
    canonical = json.dumps(topology_payload, separators=(",", ":"), sort_keys=True)
    identity = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return HostCpuRoleLayout(
        host=host,
        topology_identity=identity,
        numa_ids=tuple(node for node, _ in nodes),
        numa_compute_cpus=tuple(compute_by_numa),
        compute_cpus=compute,
        housekeeping_cpus=tuple(housekeeping),
        multithread_qualification_eligible=multithread,
        fallback_reason=reason,
    )


def build_rank_assignments(
    hosts: Sequence[HostCpuRoleLayout], ranks_per_node: Sequence[int]
) -> tuple[RankCpuAssignment, ...]:
    """Assign each rank one NUMA domain in scheduler-node order."""

    if not hosts or len(hosts) != len(ranks_per_node):
        raise ValueError("host and rank-count lists differ")
    assignments: list[RankCpuAssignment] = []
    for scheduler_node, (host, count_value) in enumerate(zip(hosts, ranks_per_node)):
        count = _positive_int(count_value, "ranks per node")
        if count > len(host.numa_ids):
            raise ValueError("rank count exceeds CPU-bearing NUMA domains")
        for local_rank in range(count):
            assignments.append(
                RankCpuAssignment(
                    scheduler_node_index=scheduler_node,
                    node_topology_identity=host.topology_identity,
                    local_rank=local_rank,
                    numa_id=host.numa_ids[local_rank],
                    cpu_ids=host.numa_compute_cpus[local_rank],
                )
            )
    return tuple(assignments)

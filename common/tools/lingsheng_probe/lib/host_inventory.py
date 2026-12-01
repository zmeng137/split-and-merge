#!/usr/bin/env python3
"""Collect one host's CPU-role evidence without starting MPI."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import re
import socket
import sys


CPU_ROOT = pathlib.Path("/sys/devices/system/cpu")
NODE_ROOT = pathlib.Path("/sys/devices/system/node")
_SAFE_HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_CPU_ROLE_SOURCES = {
    "online": "/sys/devices/system/cpu/online",
    "isolated": "/sys/devices/system/cpu/isolated",
    "affinity": "sched_getaffinity(0)",
}


def parse_cpu_list(text: str) -> list[int]:
    """Expand a Linux cpulist while rejecting malformed or overlapping input."""

    cpus: set[int] = set()
    normalized = text.strip()
    if not normalized:
        return []
    for item in normalized.split(","):
        if not item:
            raise ValueError("empty CPU list item")
        try:
            if "-" in item:
                first, last = (int(value) for value in item.split("-", 1))
                if first < 0 or last < first:
                    raise ValueError(f"invalid CPU range: {item}")
                selected = set(range(first, last + 1))
            else:
                value = int(item)
                if value < 0:
                    raise ValueError(f"invalid CPU identifier: {item}")
                selected = {value}
        except ValueError as error:
            raise ValueError(f"invalid CPU list item: {item}") from error
        if cpus & selected:
            raise ValueError(f"duplicate CPU identifier: {item}")
        cpus.update(selected)
    return sorted(cpus)


def _memory_bytes(path: pathlib.Path, key: str) -> int:
    pattern = re.compile(rf"(?:^|\s){re.escape(key)}:\s*(\d+)\s+kB\b")
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.search(line)
        if match:
            value = int(match.group(1)) * 1024
            if value > 0:
                return value
            break
    raise ValueError(f"{path}: missing positive {key}")


def _read_cpu_role(name: str) -> list[int]:
    path = CPU_ROOT / name
    try:
        cpus = parse_cpu_list(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: invalid CPU-role input") from error
    if not cpus:
        raise ValueError(f"{path}: CPU-role input is empty")
    return cpus


def _short_host(value: str, *, label: str) -> str:
    short = value.split(".", 1)[0]
    if not short or _SAFE_HOST.fullmatch(short) is None or ".." in value:
        raise ValueError(f"{label} is unsafe")
    return short


def collect_inventory(*, expected_host: str | None = None) -> dict[str, object]:
    """Return schema-2 online, isolated, and diagnostic affinity CPU evidence."""

    online = _read_cpu_role("online")
    isolated = _read_cpu_role("isolated")
    affinity = sorted(os.sched_getaffinity(0))
    if not affinity:
        raise ValueError("sched_getaffinity(0) returned no CPUs")
    if not set(isolated) <= set(online):
        raise ValueError("isolated CPUs contain an offline CPU")
    if not set(affinity) <= set(online):
        raise ValueError("process affinity contains an offline CPU")
    host = _short_host(socket.gethostname(), label="host inventory host name")
    if expected_host is not None and host != _short_host(expected_host, label="expected host"):
        raise ValueError("host inventory does not match expected host")

    nodes = []
    for path in sorted(NODE_ROOT.glob("node[0-9]*"), key=lambda item: int(item.name[4:])):
        if re.fullmatch(r"node\d+", path.name) is None:
            continue
        nodes.append({
            "id": int(path.name[4:]),
            "cpus": parse_cpu_list((path / "cpulist").read_text(encoding="utf-8")),
            "memory_bytes": _memory_bytes(path / "meminfo", "MemTotal"),
        })
    if not nodes:
        raise ValueError("host inventory is missing NUMA data")
    return {
        "schema_version": 2,
        "host": host,
        "online_cpus": online,
        "isolated_cpus": isolated,
        "affinity_cpus": affinity,
        "cpu_role_inputs": {
            name: {"source": source, "status": "parsed"}
            for name, source in _CPU_ROLE_SOURCES.items()
        },
        "numa_nodes": nodes,
        "mem_available_bytes": _memory_bytes(pathlib.Path("/proc/meminfo"), "MemAvailable"),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
    }


def write_rank_local_inventory(output_dir: pathlib.Path, *, expected_host: str | None = None) -> pathlib.Path:
    """Publish one exclusive, mode-0600 host-named inventory document."""

    document = collect_inventory(expected_host=expected_host)
    host_value = document.get("host")
    if not isinstance(host_value, str):
        raise ValueError("host inventory contains an unsafe host name")
    host = _short_host(host_value, label="host inventory host name")
    if expected_host is not None and host != _short_host(expected_host, label="expected host"):
        raise ValueError("host inventory does not match expected host")
    output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = output_dir / f"{host}.json"
    payload = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(payload)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--json", type=pathlib.Path)
    output.add_argument("--output-dir", type=pathlib.Path)
    parser.add_argument("--expected-host")
    arguments = parser.parse_args()
    if arguments.output_dir is not None:
        write_rank_local_inventory(arguments.output_dir, expected_host=arguments.expected_host)
        return 0
    document = collect_inventory(expected_host=arguments.expected_host)
    payload = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if str(arguments.json) == "-":
        sys.stdout.write(payload)
    else:
        arguments.json.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

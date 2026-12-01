"""Strict parsing of the read-only Donau discovery commands."""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Sequence, Tuple


class DiscoveryError(ValueError):
    """Raised when scheduler output cannot be interpreted unambiguously."""


class DiscoveryUnavailable(DiscoveryError):
    """No trustworthy node capacity is currently observable; retry read-only discovery."""
    retryable = True


_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_RANGE_RE = re.compile(r"^(\d+)-(\d+)$")
_FIELD_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*:?\s+(\S.*?)\s*$")
_MAX_EXPANDED_HOSTS = 100_000


def _split_top_level(text: str) -> List[str]:
    parts: List[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(text):
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth < 0:
                raise DiscoveryError("unmatched host-list bracket")
        elif char == "," and depth == 0:
            parts.append(text[start:index].strip())
            start = index + 1
    if depth != 0:
        raise DiscoveryError("unmatched host-list bracket")
    parts.append(text[start:].strip())
    return parts


def expand_hosts(text: str) -> List[str]:
    """Expand scheduler bracket notation without assuming a hostname prefix."""
    hosts: List[str] = []
    seen = set()
    for expression in _split_top_level(text.strip()):
        if not expression:
            raise DiscoveryError("empty hostname expression")
        if "[" not in expression:
            candidates = [expression]
        else:
            match = re.fullmatch(r"([^\[\]]*)\[([^\[\]]+)\]([^\[\]]*)", expression)
            if match is None:
                raise DiscoveryError(f"malformed hostname expression: {expression}")
            prefix, body, suffix = match.groups()
            candidates = []
            for item in body.split(","):
                item = item.strip()
                range_match = _RANGE_RE.fullmatch(item)
                if range_match:
                    first_text, last_text = range_match.groups()
                    first, last = int(first_text), int(last_text)
                    if first > last:
                        raise DiscoveryError(f"descending hostname range: {item}")
                    count = last - first + 1
                    if len(hosts) + len(candidates) + count > _MAX_EXPANDED_HOSTS:
                        raise DiscoveryError("host list exceeds expansion limit")
                    padded = first_text.startswith("0") or last_text.startswith("0")
                    width = max(len(first_text), len(last_text)) if padded else 0
                    candidates.extend(
                        f"{prefix}{number:0{width}d}{suffix}" if width
                        else f"{prefix}{number}{suffix}"
                        for number in range(first, last + 1)
                    )
                elif item.isdigit():
                    candidates.append(f"{prefix}{item}{suffix}")
                else:
                    raise DiscoveryError(f"malformed hostname range item: {item}")
        for host in candidates:
            if len(hosts) >= _MAX_EXPANDED_HOSTS:
                raise DiscoveryError("host list exceeds expansion limit")
            if not _HOST_RE.fullmatch(host):
                raise DiscoveryError(f"invalid hostname: {host}")
            if host in seen:
                raise DiscoveryError(f"duplicate hostname: {host}")
            hosts.append(host)
            seen.add(host)
    if not hosts:
        raise DiscoveryError("empty host list")
    return hosts


def parse_queues(text: str) -> Dict[str, List[str]]:
    """Parse ``dinfo -q`` membership, retaining busy queue rows."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or lines[0].split() != ["QUEUE", "STATE", "NODES", "NODELIST"]:
        raise DiscoveryError("missing QUEUE STATE NODES NODELIST header")
    queues: Dict[str, List[str]] = {}
    for line in lines[1:]:
        columns = line.split(None, 3)
        if len(columns) != 4:
            raise DiscoveryError(f"malformed queue row: {line}")
        queue, _state, count_text, host_text = columns
        if not count_text.isdigit() or int(count_text) <= 0:
            raise DiscoveryError(f"invalid node count for queue {queue}")
        hosts = expand_hosts(host_text)
        if len(hosts) != int(count_text):
            raise DiscoveryError(f"node count does not match membership for queue {queue}")
        members = queues.setdefault(queue, [])
        overlap = set(members).intersection(hosts)
        if overlap:
            raise DiscoveryError(f"duplicate queue membership: {sorted(overlap)[0]}")
        members.extend(hosts)
    if not queues:
        raise DiscoveryError("no queue rows")
    return queues


def _unique_root_field(text: str, key: str) -> Tuple[int, str]:
    """Return one root field and its line; nested records have separate keys."""
    lines = text.splitlines()
    root_indent = min((_indent(line) for line in lines if _FIELD_RE.match(line)),
                      default=0)
    values = []
    for index, line in enumerate(lines):
        if _indent(line) != root_indent:
            continue
        match = _FIELD_RE.match(line)
        if match and match.group(1) == key:
            values.append((index, match.group(2).strip()))
    if len(values) != 1:
        raise DiscoveryError(f"expected exactly one top-level {key} field (found {len(values)})")
    return values[0]


def _unique_field(text: str, key: str) -> str:
    return _unique_root_field(text, key)[1]


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _sections(text: str) -> Dict[str, List[str]]:
    """Keep immediate children; nested sections own their resource fields."""
    sections: Dict[str, List[str]] = {}
    lines = text.splitlines()
    headers = []
    for index, line in enumerate(lines):
        header = re.fullmatch(r"([A-Za-z][A-Za-z0-9_]*)\s*:?", line.strip())
        if header:
            headers.append((index, _indent(line), header.group(1)))
    for index, indentation, name in headers:
        if name in sections:
            raise DiscoveryError(f"duplicate section: {name}")
        body = []
        for line in lines[index + 1:]:
            if line.strip() and _indent(line) <= indentation:
                break
            body.append(line)
        child_indent = min((_indent(line) for line in body if line.strip()),
                           default=indentation + 1)
        sections[name] = [line for line in body
                          if line.strip() and _indent(line) == child_indent]
    return sections


def _section_integer(sections: Dict[str, List[str]], section: str, key: str) -> int:
    if section not in sections:
        raise DiscoveryError(f"missing section: {section}")
    values = []
    for line in sections[section]:
        match = _FIELD_RE.match(line)
        if match and match.group(1) == key:
            values.append(match.group(2).strip())
    if len(values) != 1 or not re.fullmatch(r"\d+", values[0]):
        raise DiscoveryError(f"expected one integer {section}.{key}")
    return int(values[0])


def parse_node(text: str, host: str) -> dict:
    """Parse capacity from native resources minus OS-reserved resources."""
    actual_host = _unique_field(text, "nodeName")
    if actual_host != host:
        raise DiscoveryError(f"node output is for {actual_host}, expected {host}")
    sections = _sections(text)
    if "numaInfo" not in sections:
        raise DiscoveryError("missing section: numaInfo")
    architecture_values = []
    for line in sections["numaInfo"]:
        match = _FIELD_RE.match(line)
        if match and match.group(1) == "architecture":
            architecture_values.append(match.group(2).strip())
    if len(architecture_values) != 1 or not architecture_values[0]:
        raise DiscoveryError("expected one numaInfo.architecture")
    architecture = architecture_values[0]
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", architecture) or
            architecture.lower() in {"unknown", "none", "null"}):
        raise DiscoveryError(f"unknown numaInfo.architecture: {architecture!r}")
    native_cpu = _section_integer(sections, "nativeResources", "cpu")
    native_mem = _section_integer(sections, "nativeResources", "mem")
    reserved_cpu = _section_integer(sections, "osReservedResources", "cpu")
    reserved_mem = _section_integer(sections, "osReservedResources", "mem")
    cpu_capacity = native_cpu - reserved_cpu
    memory_mib = native_mem - reserved_mem
    if cpu_capacity <= 0 or memory_mib <= 0:
        raise DiscoveryError(f"nonpositive capacity for node {host}")
    return {
        "host": host,
        "architecture": architecture,
        "cpu_capacity": cpu_capacity,
        "memory_capacity_bytes": memory_mib * 1024**2,
    }


def parse_queue(text: str, queue: str) -> dict:
    """Parse queue identity and state; an unlimited job count is not a node cap."""
    name = _unique_field(text, "name")
    if name != queue:
        raise DiscoveryError(f"queue output is for {name}, expected {queue}")
    status_index, status = _unique_root_field(text, "status")
    lines = text.splitlines()
    continuation = []
    status_indent = _indent(lines[status_index])
    for line in lines[status_index + 1:]:
        if not line.strip() or _indent(line) <= status_indent:
            break
        value = line.strip()
        if re.fullmatch(r"[A-Z][A-Z0-9_-]*", value):
            continuation.append(value)
        else:
            break
    state = " ".join([status] + continuation)
    if not state:
        raise DiscoveryError("empty queue state")
    return {
        "queue": queue,
        "state": state,
        "per_job_node_limit": None,
    }


def queue_host_states(text: str, queue: str) -> dict:
    """Keep state from the same strictly validated membership snapshot."""
    queues=parse_queues(text)
    if queue not in queues:raise DiscoveryError('queue not present: '+queue)
    states={}
    for line in text.splitlines()[1:]:
        if not line.strip():continue
        q,state,_count,hosts=line.split(None,3)
        if q==queue:
            states.update((h,state) for h in expand_hosts(hosts))
    return states


def discover(queue: str, runner: Callable[[Sequence[str]], str], *, planning_sample=0, excluded_hosts=()) -> dict:
    """Collect and strictly parse one queue discovery snapshot."""
    raw_queues = runner(["dinfo", "-q"])
    queues = parse_queues(raw_queues)
    if queue not in queues:
        raise DiscoveryError(f"queue not present: {queue}")
    raw_queue = runner(["dqueue", "-l", queue])
    queue_info = parse_queue(raw_queue, queue)
    hosts = queues[queue]
    if type(planning_sample) is not int or planning_sample<0:
        raise DiscoveryError('invalid hardware sample size')
    states=queue_host_states(raw_queues,queue)
    excluded_set=set(excluded_hosts)
    prospective=[h for h in hosts if h not in excluded_set and states[h] in ('OK','CLOSE_FULL')]
    inspect_hosts=sorted(prospective,key=lambda h:states[h]!='OK') if planning_sample else hosts
    nodes = []
    raw_nodes = {}
    excluded = []
    for host in inspect_hosts:
        try:
            output = runner(["dnode", "-l", host])
            raw_nodes[host] = output
            if _unique_field(output, "nodeName") != host:
                raise DiscoveryError("node identity mismatch")
            status = _unique_field(output, "status")
            # Busy healthy nodes still provide hardware capacity for planning.
            # Admission separately requires fresh OK/idle/CPU/memory evidence.
            if status not in ("OK", "CLOSE_FULL"):
                excluded.append(dict(host=host, reason="node_unavailable", status=status))
                continue
            nodes.append(parse_node(output, host))
            if planning_sample and len(nodes)>=planning_sample:break
        except ValueError as error:
            if planning_sample and getattr(error,'retryable',False):raise
            if not isinstance(error, DiscoveryError) and not getattr(error, "retryable", False):
                raise
            excluded.append(dict(host=host, reason="query_or_parse_failed", error=str(error)))
    if not nodes:
        raise DiscoveryUnavailable("no usable node capacity; all %d nodes excluded" % len(hosts))
    architectures = {node["architecture"] for node in nodes}
    if len(architectures) != 1:
        raise DiscoveryError(f"nonuniform queue architectures: {sorted(architectures)}")
    return {
        "queue": queue,
        "hosts": [node["host"] for node in nodes],
        "nodes": nodes,
        "capacity_nodes": len(prospective) if planning_sample else len(nodes),
        "hardware_sample_only": bool(planning_sample),
        "capacity_is_upper_bound": bool(planning_sample),
        "allocation_verified": False,
        "queue_members": list(hosts),
        "excluded_nodes": excluded,
        "per_job_node_limit": queue_info["per_job_node_limit"],
        "state": queue_info["state"],
        "raw": {"queues": raw_queues, "queue": raw_queue, "nodes": raw_nodes},
    }

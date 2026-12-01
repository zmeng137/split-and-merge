"""Admission for one already allocated set of disjoint preparation teams.

Host keys identify physical machines (never aliases). Limits are enforceable byte
entitlements. Host/group reserves and controller allowances are inclusive of the
corresponding child domains and exclude per-rank process margins. Supply all
limiting cgroup ancestors on each host. A rank with no observable cgroup uses
its enforced scheduler host allocation. CPU IDs are scheduler-allocated cores.
"""
from math import isfinite
from hashlib import sha256
from itertools import chain
from pathlib import PurePosixPath


LP64_MAX = (1 << 31) - 1


def _integer(n, minimum=0, maximum=(1 << 63) - 1):
    if type(n) is not int or not minimum <= n <= maximum:
        raise ValueError("invalid capacity or dimension")
    return n


def _evidence(record):
    text = record.get("evidence")
    if not isinstance(text, str) or not text or str.isspace(text):
        raise ValueError("missing allocation or margin evidence")


def _ids(values):
    unique = set(values)
    if len(unique) != len(values):
        raise ValueError("duplicate identity or CPU")
    return unique


def rank_id_wire_bound(value, *, tuple_depth=9):
    """Bound a hashable rank identity's JSON before building sets or wire objects."""
    kind = type(value)
    if kind is str:
        return 2 + 12*len(value)  # quotes and two escaped UTF-16 units per code point
    if value is None or kind is bool:
        return 5
    if kind is int and -(1 << 63) <= value < 1 << 64:
        return 24
    if kind is float and isfinite(value):
        return 32
    if kind is tuple and tuple_depth:
        return 2 + len(value) + sum(rank_id_wire_bound(part, tuple_depth=tuple_depth-1) for part in value)
    raise ValueError("rank ID is not a bounded hashable JSON identity")


def _cpu_set(values):
    cpus = {_integer(cpu) for cpu in values}
    if len(cpus) != len(values):
        raise ValueError("duplicate identity or CPU")
    return cpus


def _layout(shape, tile, grid):
    if (not isinstance(shape, (tuple, list, range)) or len(shape) != 2 or
            not isinstance(grid, (tuple, list, range)) or len(grid) != 2):
        raise ValueError("invalid matrix or process grid")
    for value in (*shape, tile, *grid):
        _integer(value, 1, LP64_MAX)
    for product in (tile*grid[0], tile*grid[1], grid[0]*grid[1]):
        _integer(product, 1, LP64_MAX)


def _rank_order(order, size):
    if len(order) != size or len({_integer(rank, 0, size-1) for rank in order}) != size:
        raise ValueError("invalid BLACS rank order")


def matrix_bytes(shape, tile, grid, rank_order, rank, *, factor=False):
    """Predict the production tensor LLD, including padding on zero-row owners."""
    _layout(shape, tile, grid)
    _rank_order(rank_order, grid[0]*grid[1])
    return _slot_matrix_bytes(shape, tile, grid, rank_order.index(rank), factor)


def _slot_matrix_bytes(shape, tile, grid, slot, factor=False):
    counts = []
    for extent, processes, coord in zip(shape, grid, divmod(slot, grid[1])):
        blocks, tail = divmod(extent, tile)
        cycles, extra = divmod(blocks, processes)
        counts.append((cycles + (coord < extra)) * tile + (tail if coord == extra else 0))
    return _integer(16 * max(int(factor), max(1, counts[0]) * counts[1]))


def _path(path):
    if not isinstance(path, str) or not path.startswith("/") or path.startswith("//"):
        raise ValueError("invalid cgroup path")
    parsed = PurePosixPath(path)
    if str(parsed) != path or ".." in parsed.parts:
        raise ValueError("noncanonical cgroup path")
    return parsed


def _domain(record, ranks, label):
    _evidence(record)
    if record.get("limit_source") not in ("scheduler", "cgroup"):
        raise ValueError("missing enforced physical allocation limit for " + label)
    limit = _integer(record["limit_bytes"], 1)
    margin = _integer(record["reserve_bytes"]) + _integer(record["controller_bytes"])
    charged = margin + sum(r["total"] + r["process_margin"] for r in ranks)
    if charged > limit:
        raise ValueError("%s exceeds entitlement by %d bytes" % (label, charged - limit))
    return dict(charged=charged, limit=limit, headroom=limit-charged, margin=margin,
                controller_bytes=record["controller_bytes"],
                evidence=record["evidence"], measured_peak=record.get("measured_peak", "unknown"))


def admit_placement(allocation, team_specs, task_descriptors):
    hosts = allocation["hosts"]
    if not hosts or any(type(host) is not str or not host for host in hosts):
        raise ValueError("invalid host or rank inventory")
    ranks = {}
    for rank in allocation["ranks"]:
        rank_id = rank["id"]
        rank_id_wire_bound(rank_id)
        if rank_id in ranks:
            raise ValueError("invalid host or rank inventory")
        ranks[rank_id] = rank
    allowed = {host: _cpu_set(spec["cpus"]) for host, spec in hosts.items()}
    usage = {h: set() for h in hosts}
    groups = {}
    for group in allocation["groups"]:
        host = group["host"]
        if type(host) is not str or host not in hosts:
            raise ValueError("duplicate or unknown physical cgroup")
        key = host, _path(group["path"])
        if key in groups:
            raise ValueError("duplicate or unknown physical cgroup")
        groups[key] = group
    for rank in ranks.values():
        host = rank["host"]
        if type(host) is not str or host not in hosts:
            raise ValueError("unknown physical rank host")
        _evidence(rank)
        mask = _cpu_set(rank["cpus"])
        threads = _integer(rank["threads"], 1)
        if (not mask <= allowed[host] or mask & usage[host] or threads > len(mask)
                or _integer(rank["library_threads"], 1) != threads):
            raise ValueError("rank CPU binding or actual library threads differ")
        usage[host].update(mask)
        path = rank["cgroup"]
        if path is not None and (host, _path(path)) not in groups:
            raise ValueError("unaccounted cgroup")
        if path is None:
            if any(h == host for h, _ in groups):
                raise ValueError("ambiguous cgroup membership")
            if hosts[host].get("limit_source") != "scheduler":
                raise ValueError("missing conservative scheduler limit for unobserved cgroup")
        _integer(rank["process_margin"], 1)
        for key in ("resident", "workspace", "total"):
            _integer(rank[key], 1)
        if rank["total"] > rank["resident"] + rank["workspace"]:
            raise ValueError("unreachable combined quota")

    host_plans = {h: _domain(spec, [r for r in ranks.values() if r["host"] == h], "host "+h[:128])
                  for h, spec in hosts.items()}
    group_plans = []
    children = {}
    for (host, path), spec in groups.items():
        member = [r for r in ranks.values() if r["host"] == host and r["cgroup"] is not None
                  and (path == _path(r["cgroup"]) or path in _path(r["cgroup"]).parents)]
        path_text = str(path)
        group_plans.append(dict(_domain(spec, member, path_text[:128]), host=host, path=path_text))
        parent = next((p for p in path.parents if (host, p) in groups), None)
        children.setdefault((host, parent), []).append(spec)
    for (host, path), specs in children.items():
        outer = hosts[host] if path is None else groups[host, path]
        for key in ("reserve_bytes", "controller_bytes"):
            if sum(s[key] for s in specs) > outer[key]:
                raise ValueError("inclusive host/cgroup margin smaller than concurrent child margins")

    tasks = []
    _ids([t["id"] for t in task_descriptors])
    for t in task_descriptors:
        sites = _integer(t["sites"], 1)
        for key in ("gates", "support", "routing_cuts"):
            _integer(t[key])
        if t["support"] > sites:
            raise ValueError("support exceeds seed chain")
        prior = t.get("prior_bond")
        if prior is not None:
            _integer(prior["observed_max"], 1)
            _evidence(prior)
        tasks.append(dict(t, future_bond="unknown"))
    tasks.sort(key=lambda t: (-(t.get("prior_bond") or {}).get("observed_max", 0),
                              -t["routing_cuts"], -t["gates"], -t["support"], t["id"]))
    _ids([t["id"] for t in team_specs])
    assigned = set()
    teams = []
    for t in team_specs:
        for rank_id in t["ranks"]:
            rank_id_wire_bound(rank_id)
        members = _ids(t["ranks"])
        if not members or not members <= ranks.keys() or members & assigned:
            raise ValueError("team membership overlaps or exceeds actual allocation")
        assigned.update(members)
        n = len(members)
        shape = t.get("planning_shape", (1, 4))
        grid = t.get("grid")
        _rank_order(t["rank_order"], n)
        if grid is None:
            # Slot zero owns the longest block-cyclic share along both axes.
            # Evaluate factor pairs using that owner once per candidate.
            grid = min(((i, n//i) for i in range(1, n+1) if not n % i),
                       key=lambda g: matrix_bytes(shape, t["tile"], g, t["rank_order"], t["rank_order"][0]))
        _layout(shape, t["tile"], grid)
        if grid[0]*grid[1] != n:
            raise ValueError("team grid or rank order does not match communicator")
        budgets = []
        for member in t["ranks"]:
            r = ranks[member]
            budgets.append(dict(max_tensor_bytes=r["resident"], max_workspace_bytes=r["workspace"],
                                max_total_bytes=r["total"], host=r["host"], cgroup=r["cgroup"],
                                rank=member, cpus=list(r["cpus"]), threads=r["threads"]))
        teams.append(dict(t, grid=list(grid), budgets=budgets))
    return dict(hosts=host_plans, groups=group_plans, teams=teams, tasks=tasks)


def project_phase(team, evidence):
    """Replay declared simultaneous allocation sets on an admitted team.

    IDs are backing allocations, never logical views. Shape entries use the
    candidate's real tile/map; non-matrix entries carry explicit candidate-local
    byte bounds in communicator order. Current allocations survive every moment.
    For a released allocation put it only in the moments where it is alive.
    The worker supplies complete stage evidence including provider/opaque caps.
    """
    if not evidence.get("key") or not evidence["moments"]:
        raise ValueError("missing phase evidence")
    ranks = len(team["budgets"])
    result = []
    for rank, budget in enumerate(team["budgets"]):
        peaks = dict(resident=0, workspace=0, total=0)
        for moment in evidence["moments"]:
            live = {}
            for item in [*evidence["current"], *moment]:
                kind = item["kind"]
                if kind not in ("resident", "workspace") or not item["id"]:
                    raise ValueError("invalid allocation identity or kind")
                if ("shape" in item) == ("bytes" in item):
                    raise ValueError("missing or ambiguous " + kind + " evidence")
                if "shape" in item:
                    size = matrix_bytes(item["shape"], item.get("tile", team["tile"]),
                                        team["grid"], team["rank_order"], rank,
                                        factor=item.get("factor", False))
                else:
                    if len(item["bytes"]) != ranks:
                        raise ValueError("byte evidence omits a rank")
                    size = _integer(item["bytes"][rank])
                charge = kind, size
                if live.setdefault(item["id"], charge) != charge:
                    raise ValueError("alias evidence disagrees")
            resident = sum(n for k, n in live.values() if k == "resident")
            workspace = sum(n for k, n in live.values() if k == "workspace")
            peaks["resident"] = max(resident, peaks["resident"])
            peaks["workspace"] = max(workspace, peaks["workspace"])
            peaks["total"] = max(_integer(resident+workspace), peaks["total"])
        peaks["missing"] = max(0, peaks["resident"]-budget["max_tensor_bytes"],
                               peaks["workspace"]-budget["max_workspace_bytes"],
                               peaks["total"]-budget["max_total_bytes"])
        result.append(peaks)
    return result


def _tag(words):
    state = sha256()
    for word in words:
        state.update(word.to_bytes(8, "big"))
    digest = state.digest()
    return tuple(int.from_bytes(digest[i:i+8], "big") for i in range(0, 32, 8))


def _native_proof(failure):
    """The trusted worker sends the elected native proof and its dispatch/phase binding separately.

    binding = (attempt token, occurrence, stage, step, gate, cut, m, n, D,
               four owner SHA words, four actual layout SHA words).
    A transport checksum detects incomplete/corrupt records; it is not authentication.
    """
    words = failure["proof"]
    if (len(words) != 45 or any(type(x) is not int or not 0 <= x < 2**64 for x in words)
            or words[0] != 1 or tuple(words[41:]) != _tag(words[:41])
            or tuple(words[1:18]) != tuple(failure["binding"])
            or not all(words[i] for i in (1, 2, 7, 8, 18, 19, 20, 21, 22, 27, 28))
            or not any(words[10:14]) or not any(words[14:18]) or words[3] > 11
            or not words[32] or words[27] > max(words[28]+words[29]+words[32], *words[33:36])
            or words[32] < max(words[30:32]) or words[32] > sum(words[30:32])):
        raise ValueError("incomplete, stale or corrupt native refusal evidence")
    if words[3] == 1 and (tuple(words[36:38]) != (1, 4) or words[38] or words[39] != words[24]):
        raise ValueError("incomplete native seed evidence")
    if words[3] == 11 and (not all(words[36:40]) or tuple(words[38:40]) != tuple(words[25:27])
                           or words[30] < words[38] or words[31] < words[39]):
        raise ValueError("incomplete native writer evidence")
    source = failure["source"]
    grid, order, tile = source["grid"], source["rank_order"], source["tile"]
    _layout((1, 1), tile, grid)
    if (source["id"] != failure["attempt"] or tuple(grid) != tuple(words[18:20])
            or tile != words[20] or len(order) != grid[0]*grid[1] or sorted(order) != list(range(len(order)))
            or _tag(chain(grid, (tile,), order)) != tuple(words[14:18])):
        raise ValueError("native source placement differs")
    return words


def _project_native(w, candidate):
    grid, order, tile = candidate["grid"], candidate["rank_order"], candidate["tile"]
    n = w[18]*w[19]
    _layout((1, 1), tile, grid)
    if (len(candidate["budgets"]) != n or len(candidate["headroom"]) != n or len(order) != n or tile != w[20]
            or grid[0]*grid[1] != n or sorted(order) != list(range(n))):
        return "source cardinality/tile or candidate map differs"
    same_layout = _tag(chain(grid, (tile,), order)) == tuple(w[14:18])
    stage = w[3]
    if not same_layout and stage not in (0, 1, 11):
        return "candidate-specific phase geometry or provider query unavailable"
    options = candidate["options"]
    if (options["frame"] != w[21] or options["safety"] != w[24]
            or (stage == 11 and (options["writer_metadata"] != w[25] or options["writer_workspace"] != w[26]))):
        return "candidate runtime options differ"
    factor, route = _integer(options["factor"], 1), _integer(options["route"], 1)
    if stage != 0 and (route != w[23] or
            (factor != w[22] and (stage not in (3, 4, 10) or w[40] or factor < w[22]))):
        return "changed authority invalidates source workspace proof"
    if route < w[33] or factor < w[35]:
        return "explicit route/factor authority"
    # An arbitrary destination shard (including LLD padding/factor minimum)
    # fits within the sum over source ranks of that backing's live charges.
    # Replicated and unclassified live allocations are retained conservatively.
    # Equal team cardinality keeps fixed session, rank-map and command overhead bounded.
    multiplier = 1 if same_layout else n
    current_r, current_w = multiplier*w[28], multiplier*w[29]
    rectangle = w[36:38]
    # Publication applies the maximum writer permissions on every candidate
    # rank. The source maxima for G and writer storage may come from different ranks.
    project_tensor = stage == 11 or (stage == 1 and not same_layout)
    if project_tensor:
        _layout(rectangle, tile, grid)
    for slot, rank in enumerate(order):
        budget, room = candidate["budgets"][rank], candidate["headroom"][rank]
        if _integer(room["metadata_limit"], 1) < w[34]:
            return "explicit metadata authority"
        limits = [(_integer(room[k]), _integer(budget[b], 1)) for k, b in (
            ("resident", "max_tensor_bytes"), ("workspace", "max_workspace_bytes"), ("total", "max_total_bytes"))]
        if any(available > quota for available, quota in limits):
            return "candidate headroom exceeds admitted hard quota"
        nr, nw, total = w[30:33]
        if project_tensor:
            tensor = _slot_matrix_bytes(rectangle, tile, grid, slot)
            nr, nw = tensor + w[38], w[39]
            total = nr + nw
        need = current_r+nr, current_w+nw, current_r+current_w+total
        if any(_integer(value) > available for value, (available, _) in zip(need, limits)):
            return "rank %d exceeds resident/workspace/combined headroom" % rank
    return None


def retry_projection_reason(failure, candidate):
    """Return None only for a complete supported projection of the actual denied stage."""
    try:
        if failure.get("code") != "RESOURCE_DENIED" or failure.get("provider", True):
            return "unquantified provider refusal or terminal failure"
        return _project_native(_native_proof(failure), candidate)
    except (KeyError, ValueError, TypeError, IndexError, OverflowError):
        return "incomplete, stale or invalid projection evidence"


def retry_placement(failure, candidates, attempted, deadline, now):
    """Select a free, untried, already admitted placement for a quantified native denial."""
    if not isfinite(deadline) or not isfinite(now) or now >= deadline:
        return None
    for candidate in candidates:
        if (candidate["free"] and candidate["id"] not in attempted and candidate["id"] != failure.get("attempt")
                and retry_projection_reason(failure, candidate) is None):
            return candidate["id"]
    return None

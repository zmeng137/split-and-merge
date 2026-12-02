"""Opt-in, one-shot node-local shared CPU avoidance; no MPI or process mutation."""
import hashlib
import json
import os
from pathlib import Path
import re
import time

if __package__:
    from .swap_cpu_allowance import cpu_list
else:
    from swap_cpu_allowance import cpu_list

POLICY = 'startup-v1'
MAX_RECEIPT = 1 << 20


def require(ok, message):
    if not ok:
        raise ValueError(message)


def scan_foreign(root, eligible, job):
    """Read public per-thread cgroup/affinity, never UID, cmdline or utilization.

    Other batch jobs always count. Unassigned root-cgroup tasks count only
    when constrained away from the broad system mask; housekeeping masks
    outside eligible compute CPUs have no effect. Missing live evidence fails.
    """
    occupied = set()
    records = []
    deadline = time.monotonic()+45
    scanned = 0
    for process in sorted(Path(root).iterdir()):
        if not process.name.isdigit():
            continue
        try:
            tasks = list((process/'task').iterdir())
        except FileNotFoundError:
            continue
        for task in tasks:
            scanned += 1
            require(scanned <= 100000 and time.monotonic() < deadline, 'foreign CPU scan bound exceeded')
            try:
                membership = (task/'cgroup').read_text()
                status = (task/'status').read_text()
            except FileNotFoundError:
                if not task.exists():
                    continue
                raise
            kernel = re.findall(r'^Kthread:\s*([01])$', status, re.M)
            if kernel:
                is_kernel = kernel == ['1']
            else:
                try:
                    stat = (task/'stat').read_text()
                except FileNotFoundError:
                    if not task.exists():continue
                    raise
                # comm may contain spaces and parentheses; flags is field 9.
                tail = stat[stat.rfind(')')+2:].split()
                require(len(tail) >= 7, 'invalid thread scheduling metadata')
                is_kernel = bool(int(tail[6]) & 0x00200000)
            if is_kernel:
                continue
            fields = [line.split(':', 2) for line in membership.splitlines()]
            require(fields and all(len(row) == 3 for row in fields), 'missing thread cgroup evidence')
            jobs = set(re.findall(r'/batch/container_([0-9]+)_rg[0-9]+_[0-9a-f]{8}_e[0-9]+(?:/|$)', membership, re.M))
            if str(job) in jobs:
                require(jobs == {str(job)}, 'ambiguous current-job cgroup identity')
                continue
            masks = re.findall(r'^Cpus_allowed_list:\s*([^\n]+)$', status, re.M)
            require(len(masks) == 1, 'missing thread affinity evidence')
            allowed = cpu_list(masks[0])
            require(allowed, 'empty thread affinity evidence')
            overlap = allowed & eligible
            names = re.findall(r'^Name:\s*([^\n]+)$', status, re.M)
            broad_launcher = names and names[0] in ('orted', 'mpirun', 'drun') and eligible <= allowed
            if overlap and not broad_launcher and (jobs or not eligible <= allowed):
                occupied.update(overlap)
                require(len(records) < 20000, 'foreign CPU evidence exceeds receipt bound')
                records.append(dict(pid=int(process.name), tid=int(task.name),
                                    job_ids=sorted(jobs), cpu_ids=sorted(overlap)))
    require(len(records) <= 20000, 'foreign CPU evidence exceeds receipt bound')
    return occupied, records


def sockets_for(domains, root=Path('/sys/devices/system')):
    sockets = {}
    for _, members in domains:
        for cpu in members:
            text = (Path(root)/('cpu/cpu%d/topology/physical_package_id' % cpu)).read_text().strip()
            require(re.fullmatch('[0-9]+', text) is not None, 'missing physical socket topology')
            sockets[cpu] = int(text)
    return sockets


def allocate(domains, sockets, ranks, threads, auxiliary):
    if __package__:
        from .swap_placement import assignments
    else:
        from swap_placement import assignments
    # Reuse established validation and the existing single-NUMA spread.
    baseline = assignments(domains, ranks, threads, auxiliary, allow_fragmented=True)
    width = threads + auxiliary
    available = set().union(*(members for _, members in domains))
    require(set(sockets) == available, 'incomplete physical socket topology')
    result = []
    for row in baseline:
        if len(row['numa_ids']) != 1:
            break
        result.append(dict(row))
        available.difference_update(row['cpu_ids'])
    while len(result) < ranks:
        groups = {}
        for cpu in available:
            groups.setdefault(sockets[cpu], set()).add(cpu)
        feasible = [(s, cs) for s, cs in groups.items() if len(cs) >= width]
        pool = min(feasible, key=lambda item: (-len(item[1]), item[0]))[1] if feasible else available
        chosen = []
        for numa, members in sorted(domains, key=lambda item: (-len(item[1] & pool), item[0])):
            chosen.extend(sorted(members & pool)[:width-len(chosen)])
            if len(chosen) == width:
                break
        require(len(chosen) == width, 'insufficient unoccupied physical CPUs')
        counts = [(n, len(cs & set(chosen))) for n, cs in sorted(domains) if cs & set(chosen)]
        result.append(dict(cpu_ids=sorted(chosen), numa_id=min(counts,key=lambda x:(-x[1],x[0]))[0],
                           numa_ids=[n for n,_ in counts], numa_cpu_counts=[c for _,c in counts]))
        available.difference_update(chosen)
    for row in result:
        counts = [(s, sum(sockets[c] == s for c in row['cpu_ids'])) for s in sorted(set(sockets.values()))]
        row['socket_ids'] = [s for s,c in counts if c]
        row['socket_cpu_counts'] = [c for s,c in counts if c]
    return result


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def receipt(identity, plan, exclusions, elapsed):
    value = dict(schema='sam.swap.cpu-avoidance.v1', policy=POLICY, identity=identity,
                 plan=plan, exclusions=exclusions, scan_seconds=elapsed)
    value['sha256'] = digest(value)
    return value


def validate(value, identity):
    require(isinstance(value, dict) and value.get('identity') == identity and
            value.get('schema') == 'sam.swap.cpu-avoidance.v1' and value.get('policy') == POLICY,
            'stale or mismatched CPU avoidance receipt')
    require(value.get('sha256') == digest({k:v for k,v in value.items() if k != 'sha256'}),
            'CPU avoidance receipt integrity failure')
    require('error' not in value, 'CPU avoidance leader failed: '+str(value.get('error','')))
    plan = value['plan']
    require(len(plan) == identity['ranks'], 'CPU avoidance rank count mismatch')
    seen = set()
    excluded = {c for row in value['exclusions'] for c in row['cpu_ids']}
    for row in plan:
        ids = row['cpu_ids']; cpus = set(ids)
        require(len(ids) == len(cpus) == identity['threads'] + identity['auxiliary'] and
                cpus <= set(identity['incoming']) and not cpus & (seen | excluded),
                'invalid or overlapping CPU avoidance plan')
        seen.update(cpus)
    return plan


def frozen_plan(directory, identity, local, build, timeout=60):
    """Leader publishes once using exclusive hard-link; followers only read."""
    path = Path(directory)/('avoidance-'+hashlib.sha256(identity['host'].encode()).hexdigest()[:24]+'.json')
    if local == 0:
        require(not path.exists(), 'CPU avoidance receipt already exists')
        started = time.monotonic()
        try:
            plan, exclusions = build()
            value = receipt(identity, plan, exclusions, time.monotonic()-started)
            validate(value, identity)
        except Exception as error:
            value = receipt(identity, [], [], time.monotonic()-started)
            value['error'] = str(error)
            value['sha256'] = digest({k:v for k,v in value.items() if k != 'sha256'})
        raw = json.dumps(value, separators=(',', ':')).encode()
        if len(raw) > MAX_RECEIPT:
            value = receipt(identity, [], [], time.monotonic()-started)
            value['error'] = 'CPU avoidance receipt too large'
            value['sha256'] = digest({k:v for k,v in value.items() if k != 'sha256'})
            raw = json.dumps(value, separators=(',', ':')).encode()
        require(len(raw) <= MAX_RECEIPT, 'CPU avoidance identity exceeds receipt bound')
        temporary = path.with_name(path.name+'.%d.tmp' % os.getpid())
        try:
            with temporary.open('xb') as stream:
                stream.write(raw); stream.flush(); os.fsync(stream.fileno())
            os.link(str(temporary), str(path))
        finally:
            if temporary.exists():temporary.unlink()
    deadline = time.monotonic()+timeout
    while not path.exists():
        require(time.monotonic() < deadline, 'CPU avoidance leader receipt timeout')
        time.sleep(0.1)
    require(not path.is_symlink() and path.stat().st_size <= MAX_RECEIPT, 'invalid CPU avoidance receipt file')
    value = json.loads(path.read_text(encoding='utf-8'))
    return validate(value, identity), value


def startup(domains, permitted, directory, identity, local, root=Path('/sys/devices/system'), proc=Path('/proc')):
    def build():
        eligible = set().union(*(cs for _,cs in domains))
        # Expand foreign occupied siblings before subtracting representatives.
        sibling_sets = {}
        for cpu in eligible:
            siblings = cpu_list((Path(root)/('cpu/cpu%d/topology/thread_siblings_list' % cpu)).read_text())
            require(cpu in siblings, 'invalid physical sibling evidence')
            sibling_sets[cpu] = siblings
        scan_scope = permitted | set().union(*sibling_sets.values())
        occupied, records = scan_foreign(proc, scan_scope, identity['job'])
        free = {cpu for cpu, siblings in sibling_sets.items() if not siblings & occupied}
        filtered = [(n, cs & free) for n,cs in domains]
        plan = allocate(filtered, sockets_for(filtered, root), identity['ranks'], identity['threads'], identity['auxiliary'])
        return plan, records
    return frozen_plan(directory, identity, local, build)

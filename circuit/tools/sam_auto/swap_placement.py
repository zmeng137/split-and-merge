"""Production rank entry: node-local NUMA placement, then exec SAM.

Only topology and the process's effective kernel cpuset are read. There is
no node inventory campaign, MPI import, scientific check or added collective.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sys
if __package__:
    from .swap_cpu_allowance import cpu_list, read, effective_cpu_allowance
else:  # HMPI executes this file directly from the frozen production package.
    from swap_cpu_allowance import cpu_list, read, effective_cpu_allowance

CONFLICTING_BINDINGS = ('GOMP_CPU_AFFINITY', 'KMP_AFFINITY', 'KMP_HW_SUBSET',
                        'KMP_PLACE_THREADS', 'KMP_CPUINFO_FILE')
HBM_ENVIRONMENT = ('KML_BLAS_USE_HBM', 'KML_BLAS_NOT_USE_HBM')
POLICY = 'numa-eligible-spread-v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def topology(root=Path('/sys/devices/system'), *, permitted):
    """Return eligible physical-core representatives grouped by NUMA domain."""
    root = Path(root)
    online = cpu_list(read(root/'cpu/online'))
    isolated = cpu_list(read(root/'cpu/isolated'))
    require(permitted and permitted <= online, 'permitted affinity includes offline CPUs')
    eligible = permitted & (isolated if isolated else online)
    require(eligible, 'no eligible CPUs inside permitted affinity')
    # SMT siblings are one physical core; a sibling outside permission never
    # grants access to it. Non-SMT systems simply retain every eligible CPU.
    physical = set()
    visited = set()
    for cpu in sorted(eligible):
        if cpu in visited:
            continue
        siblings = cpu_list(read(root/('cpu/cpu%d/topology/thread_siblings_list' % cpu)))
        require(cpu in siblings, 'invalid physical-core topology')
        physical.add(min(siblings & eligible))
        visited.update(siblings)
    domains = []
    covered = set()
    for path in sorted((root/'node').glob('node[0-9]*')):
        require(re.fullmatch(r'node[0-9]+', path.name) is not None, 'invalid NUMA domain')
        members = cpu_list(read(path/'cpulist'))
        require(not covered & members, 'overlapping NUMA topology')
        covered.update(members)
        domains.append((int(path.name[4:]), members & physical))
    require(eligible <= covered, 'eligible CPUs missing from NUMA topology')
    return domains


def assignments(domains, ranks_per_node, threads, auxiliary, *, allow_fragmented=False):
    """Use the established site_launch NUMA spread and round-robin policy.

    This pure production adaptation omits validation inventory, memory tests,
    SSH collection and rankfile generation. It preserves the accepted sparse
    domain selection and dense round-robin. Shared allocations may consume
    remaining permitted fragments only after exhausting single-domain slots.
    """
    require(all(type(value) is int and value > 0 for value in (ranks_per_node, threads))
            and type(auxiliary) is int and auxiliary >= 0, 'invalid rank CPU geometry')
    cpus = threads + auxiliary
    seen = set()
    ids = set()
    validated_domains = []
    available_domains = []
    for numa, members in sorted(domains):
        require(type(numa) is int and numa >= 0 and numa not in ids and
                all(type(cpu) is int and cpu >= 0 for cpu in members) and not seen & members,
                'invalid or overlapping NUMA topology')
        ids.add(numa)
        seen.update(members)
        validated_domains.append((numa, set(members)))
        if len(members) >= cpus:
            available_domains.append((numa, set(members)))
    single_slots = sum(len(members)//cpus for _, members in available_domains)
    if allow_fragmented:
        require(len(seen) >= ranks_per_node*cpus, 'insufficient disjoint permitted physical CPUs')
    else:
        require(single_slots >= ranks_per_node, 'insufficient disjoint CPUs in a single NUMA domain')
    result = []
    used = set()
    cursor = 0
    for local in range(min(ranks_per_node, single_slots)):
        first = (local * len(available_domains) // ranks_per_node
                 if ranks_per_node <= len(available_domains) else cursor)
        selected = None
        for delta in range(len(available_domains)):
            position = (first + delta) % len(available_domains)
            numa, members = available_domains[position]
            free = sorted(members - used)
            if len(free) >= cpus:
                selected = free[:cpus]
                cursor = (position + 1) % len(available_domains)
                break
        require(selected is not None, 'insufficient disjoint CPUs in a single NUMA domain')
        used.update(selected)
        result.append(dict(numa_id=numa, cpu_ids=selected))
    # Descending free capacity uses the fewest domains for each remaining
    # slot. Stable NUMA-ID ties make the whole plan identical on every rank.
    # These CPUs were already validated and never extend inherited permission.
    while len(result) < ranks_per_node:
        selected = []
        free_domains = [(numa, sorted(members-used)) for numa, members in validated_domains]
        for numa, free in sorted(free_domains, key=lambda item: (-len(item[1]), item[0])):
            selected.extend(free[:cpus-len(selected)])
            if len(selected) == cpus:
                break
        require(len(selected) == cpus, 'insufficient disjoint permitted physical CPUs')
        used.update(selected)
        result.append(dict(cpu_ids=sorted(selected)))
    if allow_fragmented:
        for row in result:
            counts = [(numa, len(members & set(row['cpu_ids'])))
                      for numa, members in validated_domains if members & set(row['cpu_ids'])]
            row.update(numa_id=min(counts, key=lambda item: (-item[1], item[0]))[0],
                       numa_ids=[numa for numa, _ in counts],
                       numa_cpu_counts=[count for _, count in counts])
    return result


def integer(env, name, *, zero=False):
    text = env.get(name, '')
    require(re.fullmatch('[0-9]+', text) is not None and len(text) <= 10,
            'missing or invalid rank geometry: ' + name)
    value = int(text)
    require(value >= (0 if zero else 1), 'invalid rank geometry: ' + name)
    return value


def shared_cpu_allowance(incoming, reserved, needed, job_id, membership):
    """Trust only inherited kernel affinity in the exact Donau job cpuset.

    Do not read cpuset files: the site denies them for shared allocations.
    Unknown membership shapes fail closed instead of falling back to root.
    """
    require(re.fullmatch(r'[0-9]+', job_id or '') is not None, 'invalid shared Donau job ID')
    paths=[]
    for line in membership.splitlines():
        fields=line.split(':',2)
        require(len(fields)==3, 'invalid cgroup membership')
        if 'cpuset' in fields[1].split(','):
            paths.append(fields[2])
    require(len(paths)==1 and re.fullmatch(
            r'/batch/container_'+re.escape(job_id)+r'_rg[0-9]+_[0-9a-f]{8}_e[0-9]+', paths[0]) is not None,
            'shared affinity requires exact job-specific cpuset membership')
    require(type(reserved) is int and type(needed) is int and 0<needed<=reserved and
            needed<=len(incoming)<=reserved, 'shared inherited affinity outside reserved CPU bounds')
    return set(incoming), '/proc/self/cgroup:'+paths[0]


def run(command):
    require(command, 'native command missing')
    env = dict(os.environ)
    mode=env.get('SAM_SWAP_ALLOCATION_MODE','exclusive')
    require(mode in ('exclusive','shared-affinity'),'unknown allocation mode')
    require(env.get('CCS_JOB_ID') and (mode=='shared-affinity' or env.get('SAM_SWAP_EXCLUSIVE_NODE')=='1'),
            'production placement requires frozen whole-node-exclusive Donau authority')
    world = integer(env, 'SAM_LINGSHENG_WORLD_RANKS')
    density = integer(env, 'SAM_LINGSHENG_RANKS_PER_NODE')
    threads = integer(env, 'SAM_LINGSHENG_THREADS_PER_RANK')
    auxiliary = integer(env, 'SAM_LINGSHENG_AUXILIARY_THREADS', zero=True)
    rank = integer(env, 'OMPI_COMM_WORLD_RANK', zero=True)
    local = integer(env, 'OMPI_COMM_WORLD_LOCAL_RANK', zero=True)
    require(rank < world and local < density and world % density == 0 and
            integer(env, 'OMPI_COMM_WORLD_SIZE') == world and
            integer(env, 'OMPI_COMM_WORLD_LOCAL_SIZE') == density,
            'actual MPI rank geometry differs from frozen request')
    incoming = set(os.sched_getaffinity(0))
    # Shared nodes must stay inside inherited task affinity. Exclusive Donau
    # daemons may start on housekeeping cores; only that path may recover the
    # full effective kernel cpuset. Neither path modifies the cgroup itself.
    if mode=='shared-affinity':
        reserved=integer(env,'SAM_SWAP_RESERVED_CPUS')
        permitted, permission_source=shared_cpu_allowance(incoming,reserved,density*(threads+auxiliary),
                                                         env['CCS_JOB_ID'],read(Path('/proc/self/cgroup')))
    else:
        permitted, permission_source = effective_cpu_allowance()
    avoidance = env.get('SAM_SWAP_CPU_AVOIDANCE')
    require(avoidance is None or (mode == 'shared-affinity' and avoidance == 'startup-v1'),
            'CPU avoidance requires explicit shared startup-v1 policy')
    domains = topology(permitted=permitted)
    avoidance_receipt = None
    if avoidance:
        if __package__:
            from .swap_cpu_avoidance import startup
        else:
            from swap_cpu_avoidance import startup
        identity = dict(job=env['CCS_JOB_ID'], host=socket.gethostname(),
                        attempt=str(Path(env['SAM_SWAP_STARTUP_ROOT']).resolve()),
                        permission_source=permission_source, incoming=sorted(incoming),
                        ranks=density, threads=threads, auxiliary=auxiliary)
        selected, avoidance_receipt = startup(domains, permitted, env['SAM_SWAP_STARTUP_ROOT'], identity, local)
    else:
        selected = assignments(domains, density, threads, auxiliary,
                               allow_fragmented=mode=='shared-affinity')
    own = selected[local]
    os.sched_setaffinity(0, set(own['cpu_ids']))
    actual = sorted(os.sched_getaffinity(0))
    require(actual == own['cpu_ids'], 'actual CPU affinity differs from selected placement')
    for key in CONFLICTING_BINDINGS + HBM_ENVIRONMENT:
        env.pop(key, None)
    env.update(OMP_PROC_BIND='close', OMP_PLACES='cores', OMP_DYNAMIC='FALSE',
               OMP_MAX_ACTIVE_LEVELS='1', OMP_NUM_THREADS=str(threads),
               KML_BLAS_NUM_THREADS=str(threads), KML_BLAS_THREAD_TYPE='OMP')
    # Direct native ranks do not fork after MPI initialization. Avoid UCX's
    # unnecessary fork-registration bookkeeping and per-registration smaps
    # scans. Keep hugepage handling safe if another library enables fork safety.
    env['UCX_IB_FORK_INIT'] = 'no'
    env['RDMAV_HUGEPAGES_SAFE'] = '1'
    env.pop('SAM_LIVE_PROBE_ROOT', None)
    env.pop('SAM_NATIVE_STARTUP_TRACE_STDERR', None)
    # One existing bounded observer per node. All other ranks retain the normal
    # product profiler but do not dump live maps/affinity/stage JSONL streams.
    if local == 0:
        env['SAM_LIVE_PROBE_ROOT'] = env['SAM_SWAP_LIVE_ROOT']
        # Reuse the existing bounded startup observer on the same node leader.
        env['SAM_NATIVE_STARTUP_TRACE_STDERR'] = '1'
    row = dict(schema='sam.swap.rank-placement.v1', policy=POLICY,
               hostname=socket.gethostname(), rank=rank, local_rank=local,
               ranks_per_node=density, compute_threads=threads, auxiliary_cpus=auxiliary,
               numa_id=own['numa_id'], actual_affinity=actual,
               permitted_cpu_count=len(permitted),
               incoming_affinity=sorted(incoming), permission_scope=('inherited-job-affinity' if mode=='shared-affinity' else 'process-effective-cpuset'),
               permission_source=permission_source,
               node_placement_sha256=hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest(),
               omp_proc_bind=env['OMP_PROC_BIND'], omp_places=env['OMP_PLACES'],
               rdmav_hugepages_safe=env['RDMAV_HUGEPAGES_SAFE'],
               ucx_ib_fork_init=env['UCX_IB_FORK_INIT'])
    if mode=='shared-affinity':
        row.update(allocation_mode=mode,reserved_cpu_count=reserved,
                   numa_ids=own['numa_ids'],numa_cpu_counts=own['numa_cpu_counts'])
    if avoidance_receipt is not None:
        row.update(cpu_avoidance_policy=avoidance, cpu_avoidance_sha256=avoidance_receipt['sha256'],
                   socket_ids=own['socket_ids'], socket_cpu_counts=own['socket_cpu_counts'])
    # One small record per rank is needed for exact actual-mask evidence. No
    # repeated topology dump, process maps or node-wide per-rank inventory.
    path = Path(env['SAM_SWAP_STARTUP_ROOT'])/('rank-%05d.json' % rank)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(row, stream, separators=(',', ':'))
        stream.write('\n')
    os.execvpe(command[0], command, env)


if __name__ == '__main__':
    try:
        require(len(sys.argv) > 2 and sys.argv[1] == '--', 'rank entry requires -- native command')
        run(sys.argv[2:])
    except Exception as error:
        print('SAM production placement failed: ' + str(error), file=sys.stderr)
        sys.exit(78)

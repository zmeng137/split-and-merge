"""Benchmark-only MPI entry and resource qualification; never submits jobs.

run --proof P --evidence DIR --nodes 28 --ranks-per-node 16 --threads 16 -- EXEC...
The same 448-slot allocation also permits a 224-rank, R8 T32 experiment.
Memory peaks are cumulative job-cgroup peaks, not isolated trial increments.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import signal
import socket
import subprocess
import sys
import time


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cpu_list(text):
    if isinstance(text, list):
        result = {int(v) for v in text}
    else:
        result = set()
        for part in str(text).strip().split(','):
            if part:
                bounds = part.split('-')
                require(len(bounds) in (1, 2), 'invalid CPU range')
                first, last = int(bounds[0]), int(bounds[-1])
                require(0 <= first <= last <= 1000000, 'invalid CPU range bounds')
                result.update(range(first, last + 1))
    require(all(v >= 0 for v in result), 'negative CPU identifier')
    return result


def allocation_rows(text):
    result = {}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields = line.split()
        require(len(fields) >= 3, 'allocation needs host CPU-count MPI-slots')
        host, cpus, slots = fields[0], int(fields[1]), int(fields[2])
        require(host not in result and cpus > 0 and slots > 0, 'duplicate or invalid allocation host')
        result[host] = dict(cpus=cpus, slots=slots)
    return result


def validate_allocation(proof, text, job, host, nodes, allocation_rpn, cpus, memory_mib):
    require(str(proof['job']) == str(job) and proof['exclusive'] is True, 'scheduler job/exclusivity mismatch')
    detail = proof['scheduler_detail']
    expected = dict(exclusive='true', nnodes=str(nodes), replica=str(nodes * allocation_rpn),
                    ntasksPerNode=str(allocation_rpn), reqCPU=str(cpus // allocation_rpn),
                    reqMem=str(memory_mib // allocation_rpn))
    require(cpus % allocation_rpn == 0 and memory_mib % allocation_rpn == 0, 'allocation resources must divide by slots')
    for key, value in expected.items():
        found = re.findall(r'^\s*' + re.escape(key) + r'\s+([^\r\n]+?)\s*$', detail, re.M)
        require(found == [value], 'raw scheduler field differs or is ambiguous: ' + key)
    rows = allocation_rows(text)
    require(len(rows) == nodes and host in rows, 'actual allocation host count/name differs')
    for name, row in rows.items():
        require(row == dict(cpus=cpus, slots=allocation_rpn), 'actual CPU/slot allocation differs: ' + name)
        node = proof['nodes'][name]
        require(node['allocated_cpus'] == cpus and 'os_reserved_cpu_ids' in node, 'node resource proof incomplete: ' + name)
        cpu_list(node['os_reserved_cpu_ids'])
    return rows


def physical_selection(allowed, reserved, topology, needed, permitted=None):
    eligible = set(allowed) - set(reserved)
    if permitted is not None:
        eligible &= set(permitted)
    selected, seen = [], set()
    for cpu in sorted(eligible):
        key = tuple(topology[cpu])
        if key not in seen:
            selected.append(cpu)
            seen.add(key)
        if len(selected) == needed:
            break
    require(len(selected) == needed, 'insufficient OS-allowed distinct physical cores')
    return selected


def numa_selection(allowed, reserved, topology, numa, ranks, threads, permitted=None):
    """Socket-balanced, strictly single-NUMA rank masks; no spill/fallback."""
    require(ranks > 0 and threads > 0 and ranks * threads <= 256, 'NUMA placement exceeds physical-core budget')
    require(set(reserved) <= set(topology), 'reserved physical-core topology is unavailable')
    require(all(len(topology[c]) == 2 and all(value >= 0 for value in topology[c]) for c in reserved), 'reserved CPU has unverified physical identity')
    reserved_cores = {tuple(topology[c]) for c in reserved}
    eligible = set(allowed) - set(reserved)
    if permitted is not None:
        eligible &= set(permitted)
    domains, seen, domain_sockets, physical_nodes = {}, set(), {}, {}
    for cpu in sorted(eligible):
        require(cpu in topology and cpu in numa, 'eligible CPU lacks physical/NUMA topology')
        socket_id, core = topology[cpu]
        node = numa[cpu]
        require(socket_id >= 0 and core >= 0 and isinstance(node, int) and node >= 0, 'unverified physical/NUMA identity')
        key = (socket_id, core)
        if key in reserved_cores:
            continue
        require(node not in domain_sockets or domain_sockets[node] == socket_id, 'NUMA domain spans sockets; this placement cannot qualify that topology')
        domain_sockets[node] = socket_id
        require(key not in physical_nodes or physical_nodes[key] == node, 'SMT siblings disagree on NUMA identity')
        physical_nodes[key] = node
        if key in seen:
            continue
        seen.add(key)
        domains.setdefault((socket_id, node), []).append(cpu)
    capacity = {key: len(cpus) // threads for key, cpus in domains.items()}
    require(sum(capacity.values()) >= ranks, 'insufficient single-NUMA rank capacity; refusing cross-domain spill')
    sockets = sorted({key[0] for key, count in capacity.items() if count})
    socket_capacity = {socket: sum(count for key, count in capacity.items() if key[0] == socket) for socket in sockets}
    quota = {socket: 0 for socket in sockets}
    for _ in range(ranks):
        available = [socket for socket in sockets if quota[socket] < socket_capacity[socket]]
        chosen = min(available, key=lambda socket: (quota[socket], socket))
        quota[chosen] += 1
    domain_ranks = {key: 0 for key in domains}
    for socket in sockets:
        keys = sorted(key for key, count in capacity.items() if key[0] == socket and count)
        first = min(quota[socket], len(keys))
        # With fewer ranks than domains, spread the chosen domains throughout
        # the ordered domain IDs rather than filling only the first few.
        for i in range(first):
            domain_ranks[keys[i * len(keys) // first]] += 1
        for _ in range(quota[socket] - first):
            available = [key for key in keys if domain_ranks[key] < capacity[key]]
            chosen = min(available, key=lambda key: (domain_ranks[key], key[1]))
            domain_ranks[chosen] += 1
    selected, selected_nodes, rank_domains = [], [], []
    for key in sorted(domains, key=lambda item: (item[1], item[0])):
        for local in range(domain_ranks[key]):
            cpus = domains[key][local * threads:(local + 1) * threads]
            require(len(cpus) == threads, 'NUMA placement capacity accounting failed')
            selected.extend(cpus)
            selected_nodes.extend([key[1]] * threads)
            rank_domains.append(dict(socket=key[0], numa=key[1]))
    require(len(selected) == ranks * threads, 'NUMA placement incomplete')
    plan = dict(mode='numa', policy='single NUMA per rank; balanced socket quotas; spread domains; no spill',
                rank_domains=rank_domains, selected_numa_nodes=selected_nodes,
                socket_rank_counts=[dict(socket=socket, ranks=quota[socket]) for socket in sockets],
                domains=[dict(socket=key[0], numa=key[1], eligible_physical_cores=len(domains[key]),
                              rank_capacity=capacity[key], assigned_ranks=domain_ranks[key]) for key in sorted(domains)],
                one_rank_per_available_domain=all(domain_ranks[key] == 1 for key in domains))
    return selected, plan


def plan_placement(mode, allowed, reserved, topology, numa, ranks, threads, permitted=None):
    if mode == 'current':
        return physical_selection(allowed, reserved, topology, ranks * threads, permitted), dict(mode='current')
    require(mode == 'numa', 'unsupported CPU placement mode')
    return numa_selection(allowed, reserved, topology, numa, ranks, threads, permitted)


def read_numa_membership(cpus, root=Path('/sys/devices/system/cpu')):
    result = {}
    for cpu in cpus:
        found = [int(path.name[4:]) for path in (Path(root) / ('cpu' + str(cpu))).glob('node[0-9]*') if path.name[4:].isdigit()]
        require(len(found) == 1, 'CPU NUMA membership missing or ambiguous: ' + str(cpu))
        result[cpu] = found[0]
    return result


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


def readiness_digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def validate_local_readiness(records):
    require(records, 'no host readiness records')
    reference = records[0]
    count, threads = reference['local_size'], reference['requested_threads']
    require(count > 0 and threads > 0 and count * threads <= 256, 'host preflight core budget exceeded')
    require(len(records) == count and {r['local_rank'] for r in records} == set(range(count)), 'host readiness coverage differs')
    require(len({r['rank'] for r in records}) == count, 'duplicate global rank on host')
    pool = reference['selected_physical_pool']
    require(len(pool) == count * threads and all(len(item) == 3 for item in pool), 'selected physical pool extent differs')
    require(len({item[0] for item in pool}) == len(pool) and len({tuple(item[1:]) for item in pool}) == len(pool), 'selected pool repeats CPU/physical cores')
    placement = reference.get('placement', 'current')
    require(placement in ('current', 'numa'), 'invalid host placement mode')
    placement_plan = reference.get('placement_plan')
    if placement == 'numa':
        require(placement_plan and placement_plan.get('mode') == 'numa', 'NUMA placement plan missing')
        require(len(placement_plan['rank_domains']) == count and len(placement_plan['selected_numa_nodes']) == len(pool), 'NUMA placement extent differs')
    all_cpus, all_cores = [], []
    for r in records:
        require(all(r[k] == reference[k] for k in ['job', 'host', 'size', 'proof_sha256', 'allocation_sha256', 'local_size', 'requested_threads', 'selected_physical_pool']), 'host readiness resource contract/pool differs')
        require(r.get('placement', 'current') == placement and r.get('placement_plan') == placement_plan, 'host placement policy/NUMA plan differs')
        begin = r['local_rank'] * threads
        assigned = pool[begin:begin + threads]
        require(r['actual'] == r['assigned'] == [item[0] for item in assigned], 'rank mask differs from selected pool partition')
        require(r['physical_cores'] == [item[1:] for item in assigned], 'rank physical cores differ from selected pool')
        if placement == 'numa':
            target = placement_plan['rank_domains'][r['local_rank']]
            require(placement_plan['selected_numa_nodes'][begin:begin + threads] == [target['numa']] * threads and
                    all(core[0] == target['socket'] for core in r['physical_cores']), 'rank spans NUMA/socket placement reservation')
        all_cpus += r['actual']
        all_cores += [tuple(item) for item in r['physical_cores']]
    require(len(set(all_cpus)) == len(all_cpus) and len(set(all_cores)) == len(all_cores), 'host preflight overlapping rank cores')
    return dict(schema='sam.performance.host_preflight.v1', status='PASS', host=reference['host'], job=reference['job'],
                proof_sha256=reference['proof_sha256'], allocation_sha256=reference['allocation_sha256'],
                local_size=count, threads=threads, physical_core_count=len(all_cores), placement=placement,
                readiness={str(r['rank']): readiness_digest(r) for r in records})


def host_preflight(evidence, record, timeout=120):
    """Local leader validates all local rank masks before any child is invoked."""
    folder = Path(evidence)
    token = hashlib.sha256((str(record['job']) + '\n' + record['host']).encode()).hexdigest()[:24]
    result_path = folder / ('host-preflight-' + token + '.json')
    paths = [folder / ('host-ready-' + token + '-' + str(i) + '.json') for i in range(record['local_size'])]
    own = paths[record['local_rank']]
    require(not own.exists() and not result_path.exists(), 'stale host preflight evidence')
    atomic_json(own, record)
    deadline = time.monotonic() + timeout
    if record['local_rank'] == 0:
        try:
            while not all(path.is_file() for path in paths):
                require(time.monotonic() < deadline, 'host readiness timed out before all ranks arrived')
                time.sleep(min(0.1, max(0, deadline - time.monotonic())))
            result = validate_local_readiness([json.loads(path.read_text()) for path in paths])
        except Exception as error:
            result = dict(schema='sam.performance.host_preflight.v1', status='FAIL', job=record['job'],
                          host=record['host'], error=str(error))
        atomic_json(result_path, result)
    while not result_path.is_file():
        require(time.monotonic() < deadline, 'host leader preflight result timed out')
        time.sleep(min(0.1, max(0, deadline - time.monotonic())))
    result = json.loads(result_path.read_text())
    require(result.get('status') == 'PASS', 'host preflight rejected: ' + result.get('error', 'unknown failure'))
    require(result['host'] == record['host'] and result['job'] == record['job'] and
            result['readiness'].get(str(record['rank'])) == readiness_digest(record), 'host preflight result does not cover this readiness record')
    return str(result_path)


def launch_after_preflight(evidence, record, command, env, timeout=120):
    record_path = Path(evidence) / ('rank-' + str(record['rank']) + '.json')
    try:
        record['preflight_result'] = host_preflight(evidence, record, timeout)
    except Exception as error:
        record.update(status='PREFLIGHT_FAILED', error=str(error))
        atomic_json(record_path, record)
        raise
    record.update(status='RUNNING', preflight='PASS')
    atomic_json(record_path, record)
    return subprocess.Popen(command, env=env)


def validate_thread_policy(policy, pid, assigned, rank, threads, required_binding=None):
    require(isinstance(policy, dict), 'native child thread policy receipt is not an object')
    for name, expected in [('rank', rank), ('requested', threads), ('applied', threads)]:
        require(type(policy.get(name)) is int and policy[name] == expected,
                'native child actual thread policy receipt differs: ' + name)
    require(type(threads) is int and threads > 0, 'invalid native thread budget')
    mode = policy.get('binding_mode')
    if 'binding_mode' not in policy and required_binding is None:
        return None
    require(mode == 'close' and required_binding in (None, mode),
            'invalid or missing native thread binding mode')
    require(type(pid) is int and pid > 0 and type(policy.get('pid')) is int and policy['pid'] == pid,
            'OpenMP team receipt PID differs from native child')
    team = policy.get('team')
    require(type(policy.get('team_count')) is int and policy['team_count'] == threads and
            isinstance(team, list) and len(team) == threads, 'OpenMP team count differs')
    allowed = set(assigned)
    require(len(allowed) == threads, 'OpenMP team assignment does not match thread budget')
    masks = {}
    for index, row in enumerate(team):
        require(isinstance(row, dict) and type(row.get('index')) is int and row['index'] == index,
                'OpenMP team index differs')
        tid, mask = row.get('tid'), row.get('mask')
        require(type(tid) is int and tid > 0 and tid not in masks,
                'duplicate or invalid OpenMP thread ID')
        require(isinstance(mask, list) and len(mask) == 1 and type(mask[0]) is int,
                'OpenMP thread mask must contain one CPU')
        require(mask[0] in allowed, 'OpenMP thread mask is outside assigned CPUs')
        masks[tid] = set(mask)
    require(team[0]['tid'] == pid, 'OpenMP team primary thread differs from native child PID')
    require(set().union(*masks.values()) == allowed, 'OpenMP team does not cover assigned CPUs')
    return masks


def sample_native_affinity(pid, assigned, proc_root=Path('/proc'), affinity_getter=None,
                           team_masks=None, teardown=False):
    """Check every observed native thread; transient exited threads are skipped."""
    allowed = set(assigned)
    getter = affinity_getter or os.sched_getaffinity
    main = set(getter(pid))
    expected_main = allowed if team_masks is None else team_masks[pid]
    require(bool(main) and main <= allowed,
            'native child main mask outside reservation: ' + str(sorted(main)))
    if not teardown:
        require(main == expected_main,
                'native child main mask differs from verified binding: ' + str(sorted(main)))
    tasks = sorted((Path(proc_root) / str(pid) / 'task').iterdir(), key=lambda p: int(p.name))
    observed = []
    for task in tasks:
        try:
            text = (task / 'status').read_text()
        except FileNotFoundError:
            continue  # thread exit between task enumeration and status read
        field = re.search(r'^Cpus_allowed_list:\s*([^\r\n]*)$', text, re.M)
        if not field:
            raise OSError('native thread status lacks CPU affinity evidence')
        mask = cpu_list(field[1])
        require(bool(mask) and mask <= allowed, 'native thread outside reservation: tid=' + task.name + ' mask=' + str(sorted(mask)))
        tid = int(task.name)
        if not teardown and tid == pid:
            require(mask == expected_main, 'native child main status mask differs from verified binding')
        if not teardown and team_masks is not None and tid in team_masks:
            require(mask == team_masks[tid], 'observed OpenMP thread mask differs from team proof: tid=' + task.name)
        observed.append(dict(tid=tid, mask=sorted(mask)))
    if not observed or not any(item['tid'] == pid for item in observed):
        raise ProcessLookupError('native child exited during thread affinity sample')
    return dict(pid=pid, observed_at=time.time(), main_mask=sorted(main), thread_count=len(observed),
                thread_masks=observed[:64], omitted_thread_details=max(0, len(observed) - 64),
                all_observed_threads_sha256=readiness_digest(observed))


def load_policy(path):
    return json.loads(Path(path).read_text())


def completion_paths(policy_path):
    path = Path(policy_path)
    return path.with_suffix('.complete.json'), path.with_suffix('.complete.ack')


def validate_completion(marker, pid, rank):
    require(isinstance(marker, dict) and marker.get('schema') == 'sam.performance.native_completion.v1' and
            marker.get('phase') == 'before_mpi_finalize', 'invalid native completion phase')
    require(type(marker.get('pid')) is int and marker['pid'] == pid and
            type(marker.get('rank')) is int and marker['rank'] == rank,
            'native completion PID or rank differs')


def acknowledge_completion(path, rank, pid):
    require(not path.exists(), 'native completion acknowledgement already exists')
    pending = path.with_suffix('.pending')
    with pending.open('x', encoding='ascii') as stream:
        stream.write('{} {}\n'.format(rank, pid))
    os.replace(pending, path)


RUNTIME_LIBRARY_SCHEMA = 'sam.zn.runtime-libraries.v1'
RUNTIME_PROOF_SCHEMA = 'sam.zn.runtime-library-proof.v1'
CORE_LIBRARY_PATTERNS = {
    'kblas': r'^libkblas(?:[._-]|$)',
    'klapack': r'^libklapack(?:[._-]|$)',
    'kscalapack': r'^libkscalapack(?:[._-]|$)',
    'kservice': r'^libkservice(?:[._-]|$)',
    'mpi': r'^libmpi\.so(?:\.|$)',
    'omp': r'^libomp\.so(?:\.|$)',
}
FOREIGN_PROVIDER = re.compile(
    r'^lib(?:openblas|blas|lapack|scalapack|mkl|blis|atlas|flame|flexiblas|armpl|nvpl|gomp|iomp[0-9]*)(?:[._-]|$)')
OPTIONAL_PROVIDER = re.compile(
    r'^(?:mca_.*\.so(?:\.|$)|libmpi_|lib(?:km|hmpi|open-pal|open-rte|pmix|pmi[0-9]*|'
    r'ucp|uct|ucs|ucm|ucx|ibverbs|mlx5|rdmacm|fabric|event|hwloc|numa|nl)(?:[._-]|$))')
THREAD_ENVIRONMENT = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'KML_BLAS_NUM_THREADS',
                      'KML_NUM_THREADS', 'BLAS_NUM_THREADS')
FIXED_ENVIRONMENT = dict(KML_BLAS_THREAD_TYPE='OMP', OMP_PROC_BIND='close', OMP_PLACES='cores',
    OMP_DYNAMIC='FALSE', OMP_MAX_ACTIVE_LEVELS='1', OMP_NESTED='FALSE', SAM_ZN_MOMENT_REUSE='1',
    UCX_TLS='self,rc,sm', UCX_RC_VERBS_ROCE_LOCAL_SUBNET='y', UCX_UD_VERBS_ROCE_LOCAL_SUBNET='y')
OPTIONAL_ENVIRONMENT = ('KML_BLAS_NOT_USE_HBM', 'KML_BLAS_USE_HBM',
                        'KMP_AFFINITY', 'GOMP_CPU_AFFINITY', 'LD_PRELOAD', 'LD_AUDIT')
ENVIRONMENT_KEYS = set(THREAD_ENVIRONMENT) | set(FIXED_ENVIRONMENT) | set(OPTIONAL_ENVIRONMENT)


def library_family(path):
    name = PurePosixPath(path).name
    if FOREIGN_PROVIDER.match(name):
        return 'foreign'
    for family, pattern in CORE_LIBRARY_PATTERNS.items():
        if re.match(pattern, name):
            return family
    return 'transport' if OPTIONAL_PROVIDER.match(name) else None


def validate_library_manifest(document, digest, threads):
    require(isinstance(document, dict) and document.get('schema') == RUNTIME_LIBRARY_SCHEMA,
            'invalid runtime library manifest schema')
    rows = document.get('libraries')
    require(isinstance(rows, list) and 0 < len(rows) <= 256, 'invalid runtime library inventory size')
    libraries = {}
    for row in rows:
        require(isinstance(row, dict), 'invalid runtime library manifest entry')
        path, sha = row.get('path'), row.get('sha256')
        required = row.get('required', True)
        require(isinstance(path, str) and path.startswith('/') and len(path) < 4096 and
                str(PurePosixPath(path)) == path and '..' not in PurePosixPath(path).parts and
                '\x00' not in path and '\n' not in path and path not in libraries,
                'invalid or duplicate canonical runtime library path')
        require(isinstance(sha, str) and re.fullmatch(r'[a-f0-9]{64}', sha) and type(required) is bool,
                'invalid runtime library hash or required flag')
        require(library_family(path) != 'foreign', 'manifest includes an alternate math/OpenMP provider')
        libraries[path] = dict(sha256=sha, required=required)
    for family in CORE_LIBRARY_PATTERNS:
        candidates = [row for path, row in libraries.items() if library_family(path) == family]
        require(len(candidates) == 1 and candidates[0]['required'],
                'manifest must require one core runtime library: ' + family)
    env = document.get('environment')
    require(isinstance(env, dict) and set(env) <= ENVIRONMENT_KEYS and
            all(value is None or isinstance(value, str) and len(value) <= 256 for value in env.values()),
            'invalid or unapproved runtime environment field')
    for key, expected in dict(FIXED_ENVIRONMENT, **{k: str(threads) for k in THREAD_ENVIRONMENT}).items():
        require(env.get(key) == expected, 'manifest has wrong runtime environment setting: ' + key)
    require({'KML_BLAS_NOT_USE_HBM', 'KML_BLAS_USE_HBM'} <= set(env) and
            (env['KML_BLAS_NOT_USE_HBM'], env['KML_BLAS_USE_HBM']) in (('1', None), (None, '0')),
            'manifest must explicitly select a disabled HBM policy')
    for key in ('KMP_AFFINITY', 'GOMP_CPU_AFFINITY', 'LD_PRELOAD', 'LD_AUDIT'):
        require(env.get(key) is None, 'manifest includes an affinity or loader override: ' + key)
    env = dict(env, **{key: None for key in OPTIONAL_ENVIRONMENT if key not in env})
    return dict(sha256=digest, libraries=libraries, environment=env)


def load_runtime_library_policy(threads):
    raw_path = os.environ.get('SAM_VALIDATION_LIBRARY_MANIFEST')
    expected = os.environ.get('SAM_VALIDATION_LIBRARY_MANIFEST_SHA256')
    require(raw_path and expected and re.fullmatch(r'[a-f0-9]{64}', expected),
            'pinned runtime library manifest environment is missing')
    with Path(raw_path).open('rb') as stream:
        raw = stream.read((1 << 20) + 1)
    require(len(raw) <= (1 << 20), 'runtime library manifest is too large')
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == expected, 'runtime library manifest hash differs')
    return validate_library_manifest(json.loads(raw), digest, threads)


def relevant_mappings(rows, libraries):
    found = {}
    for row in rows:
        fields = row.rstrip('\n').split(None, 5)
        if len(fields) != 6 or not fields[5].startswith('/'):
            continue
        path = fields[5]
        deleted = path.endswith(' (deleted)')
        if deleted:
            path = path[:-len(' (deleted)')]
        family = library_family(path)
        if family is None and path not in libraries:
            continue
        require(family != 'foreign', 'alternate math/OpenMP provider mapped: ' + path)
        require(not deleted, 'tracked runtime library was deleted: ' + path)
        require(path in libraries, 'unexpected mapped runtime library: ' + path)
        device = tuple(int(word, 16) for word in fields[3].split(':'))
        inode = int(fields[4])
        require(len(device) == 2 and inode > 0, 'invalid mapped runtime library identity: ' + path)
        identity = (*device, inode)
        require(path not in found or found[path] == identity, 'inconsistent mapped identity: ' + path)
        found[path] = identity
    missing = [path for path, row in libraries.items() if row['required'] and path not in found]
    require(not missing, 'missing required mapped runtime library: ' + ', '.join(missing))
    return found


def fingerprint_mapped_file(path, mapped_identity):
    candidate = Path(path)
    require(str(candidate.resolve(strict=True)) == path, 'runtime library path is not canonical: ' + path)
    with candidate.open('rb') as stream:
        before = os.fstat(stream.fileno())
        require((os.major(before.st_dev), os.minor(before.st_dev), before.st_ino) == mapped_identity,
                'file identity differs from process mapping: ' + path)
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
        after = os.fstat(stream.fileno())
        require((before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
                (after.st_size, after.st_mtime_ns, after.st_ctime_ns),
                'mapped runtime library changed during hashing: ' + path)
    return digest.hexdigest()


def actual_runtime_environment(raw, expected):
    encoded = {key.encode('ascii'): key for key in expected}
    actual = {}
    for field in raw.split(b'\0'):
        name, sep, value = field.partition(b'=')
        if name not in encoded:
            continue
        key = encoded[name]
        require(sep and key not in actual and value == (expected[key] or '').encode('utf-8') and
                expected[key] is not None, 'native runtime environment differs: ' + key)
        actual[key] = value.decode('utf-8')
    for key, value in expected.items():
        require(actual.get(key) == value, 'native runtime environment differs: ' + key)
    return {key: actual.get(key) for key in sorted(expected)}


def inspect_runtime_libraries(marker, pid, rank, policy, proc_root=Path('/proc'),
                              fingerprint=fingerprint_mapped_file):
    validate_completion(marker, pid, rank)
    directory = Path(proc_root) / str(pid)
    with (directory / 'maps').open(encoding='utf-8', errors='surrogateescape') as stream:
        mappings = relevant_mappings(stream, policy['libraries'])
    env = actual_runtime_environment((directory / 'environ').read_bytes(), policy['environment'])
    rows = []
    for path, identity in sorted(mappings.items()):
        digest = fingerprint(path, identity)
        require(digest == policy['libraries'][path]['sha256'], 'mapped runtime library hash differs: ' + path)
        rows.append(dict(path=path, sha256=digest, mapped_device=list(identity[:2]), mapped_inode=identity[2]))
    return dict(schema=RUNTIME_PROOF_SCHEMA, phase=marker['phase'], pid=pid, rank=rank,
                manifest_sha256=policy['sha256'], libraries=rows, environment=env)


def supervise_native_child(process, assigned, policy_path, rank, threads, policy_loader=load_policy,
                           required_binding=None, runtime_library_policy=None):
    """Bounded evidence: first/last valid samples and counters, no sample log."""
    observation = dict(status='NOT_OBSERVED', qualified_samples=0, pre_finalize_samples=0, teardown_samples=0,
                       sampling_errors=0, maximum_observed_threads=0,
                       scope='sampled after native policy receipt, strict through the pre-finalize acknowledgement')
    completion = completion_paths(policy_path) if required_binding == 'close' else None
    started = time.monotonic()
    while process.poll() is None:
        try:
            policy = policy_loader(policy_path)
        except (OSError, json.JSONDecodeError) as error:
            observation['sampling_errors'] += 1
            observation['last_observation_error'] = str(error)
        else:
            try:
                team_masks = validate_thread_policy(policy, process.pid, assigned, rank, threads, required_binding)
                teardown = 'completion_boundary' in observation
                marker = None
                if completion and not teardown:
                    try:
                        marker = load_policy(completion[0])
                    except FileNotFoundError:
                        pass
                    else:
                        validate_completion(marker, process.pid, rank)
                sample = sample_native_affinity(process.pid, assigned, team_masks=team_masks, teardown=teardown)
                if marker is not None:
                    # The child waits for this acknowledgement before it enters
                    # MPI_Finalize. The sample above is still in the active phase.
                    boundary = {'marker': marker, 'sample': sample}
                    if runtime_library_policy is not None:
                        try:
                            proof = inspect_runtime_libraries(marker, process.pid, rank, runtime_library_policy)
                            atomic_json(Path(policy_path).parent / ('runtime-libraries-rank' + str(rank) + '.json'), proof)
                        except OSError as error:
                            raise ValueError('could not verify native runtime library evidence: ' + str(error)) from error
                        boundary['runtime_library_proof'] = proof
                    acknowledge_completion(completion[1], rank, process.pid)
                    observation['completion_boundary'] = boundary
            except OSError as error:
                observation['sampling_errors'] += 1
                observation['last_observation_error'] = str(error)
            except ValueError as error:
                observation.update(status='VIOLATION', error=str(error))
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    code = process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    code = process.wait(timeout=10)
                return code, observation
            else:
                if teardown:
                    observation['teardown_samples'] += 1
                    observation['last_teardown_sample'] = sample
                else:
                    observation['status'] = 'OBSERVED'
                    observation['qualified_samples'] += 1
                    if marker is None:
                        observation['pre_finalize_samples'] += 1
                    observation['maximum_observed_threads'] = max(observation['maximum_observed_threads'], sample['thread_count'])
                    observation.setdefault('first_sample', sample)
                    observation['last_sample'] = sample
                    observation['actual_thread_policy'] = policy
        delay = 0.01 if not observation['qualified_samples'] and time.monotonic() - started < 2 else 0.25
        time.sleep(delay)
    code = process.wait()
    if code == 0 and completion and 'completion_boundary' not in observation:
        observation.update(status='VIOLATION', error='native child exited without a verified completion boundary')
    return code, observation


def unescape_mount(text):
    return re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), text)


def cgroups(job):
    """Observe own memory cgroups and job-named ancestors, never all-host totals."""
    result = []
    try:
        membership = Path('/proc/self/cgroup').read_text()
        mounts = Path('/proc/self/mountinfo').read_text()
        for line in membership.splitlines():
            _, controllers, group = line.split(':', 2)
            for mount in mounts.splitlines():
                left, right = mount.split(' - ', 1)
                fs, fields = right.split(), left.split()
                relevant = (fs[0] == 'cgroup2' and not controllers) or (fs[0] == 'cgroup' and 'memory' in controllers.split(',') and 'memory' in fs[2].split(','))
                if not relevant:
                    continue
                root, point = Path(unescape_mount(fields[3])), Path(unescape_mount(fields[4]))
                try:
                    relative = Path(group).relative_to(root)
                except ValueError:
                    continue
                leaf = point / relative
                paths = [leaf]
                paths += [p for p in leaf.parents if p != point and point in p.parents and re.search(r'(^|[-_])' + re.escape(str(job)) + r'($|[-_])', p.name)]
                for path in paths:
                    values, errors = {}, {}
                    for name in ['memory.peak', 'memory.current', 'memory.max', 'memory.events', 'memory.max_usage_in_bytes',
                                 'memory.usage_in_bytes', 'memory.limit_in_bytes', 'memory.failcnt', 'memory.oom_control']:
                        try:
                            values[name] = (path / name).read_text().strip()
                        except OSError as error:
                            errors[name] = str(error)
                    result.append(dict(path=str(path), controllers=controllers or 'v2', values=values, errors=errors,
                                       job_named=any(re.search(r'(^|[-_])' + re.escape(str(job)) + r'($|[-_])', part) for part in path.parts)))
        return dict(records=result)
    except (OSError, ValueError) as error:
        return dict(records=result, error=str(error))


def run(args, policy_loader=load_policy):
    require(args.command, 'missing benchmark command')
    command = args.command[1:] if args.command[0] == '--' else args.command
    require(command, 'missing benchmark executable')
    require(args.nodes > 0 and args.threads > 0 and 0 < args.ranks_per_node <= args.allocation_ranks_per_node, 'invalid run resources')
    require(args.ranks_per_node * args.threads <= args.cpus_per_node <= 256, 'physical core budget exceeded')
    rank, size, local_rank, local_size = [int(os.environ[k]) for k in
        ['OMPI_COMM_WORLD_RANK', 'OMPI_COMM_WORLD_SIZE', 'OMPI_COMM_WORLD_LOCAL_RANK', 'OMPI_COMM_WORLD_LOCAL_SIZE']]
    require(size == args.nodes * args.ranks_per_node and local_size == args.ranks_per_node and 0 <= rank < size and 0 <= local_rank < local_size, 'actual MPI rank distribution differs')
    host, job = socket.gethostname(), os.environ['CCS_JOB_ID']
    proof_bytes = Path(args.proof).read_bytes()
    proof = json.loads(proof_bytes)
    allocation = Path(os.environ['CCS_ALLOC_FILE']).read_text()
    rows = validate_allocation(proof, allocation, job, host, args.nodes, args.allocation_ranks_per_node, args.cpus_per_node, args.memory_mib_per_node)
    node = proof['nodes'][host]
    before = set(os.sched_getaffinity(0))
    # Only after raw exclusivity/allocation proof: expose kernel cpuset limits,
    # then immediately narrow to one rank's distinct physical-core reservation.
    online = cpu_list(Path('/sys/devices/system/cpu/online').read_text())
    os.sched_setaffinity(0, online)
    allowed = set(os.sched_getaffinity(0))
    topology = {}
    reserved = cpu_list(node['os_reserved_cpu_ids'])
    topology_cpus = allowed | reserved if args.placement == 'numa' else allowed
    for cpu in topology_cpus:
        directory = Path('/sys/devices/system/cpu/cpu' + str(cpu) + '/topology')
        topology[cpu] = [int((directory / name).read_text()) for name in ['physical_package_id', 'core_id']]
    permitted = cpu_list(node['allowed_cpu_ids']) if 'allowed_cpu_ids' in node else None
    numa = read_numa_membership(allowed) if args.placement == 'numa' else None
    selected, placement_plan = plan_placement(args.placement, allowed, reserved, topology, numa, args.ranks_per_node, args.threads, permitted)
    assigned = selected[local_rank * args.threads:(local_rank + 1) * args.threads]
    os.sched_setaffinity(0, assigned)
    actual = sorted(os.sched_getaffinity(0))
    require(actual == assigned, 'kernel affinity does not equal assigned mask')
    evidence = Path(args.evidence)
    evidence.mkdir(parents=True, exist_ok=True)
    record_path = evidence / ('rank-' + str(rank) + '.json')
    policy_path = evidence / ('thread-policy-rank' + str(rank) + '.json')
    library_policy = load_runtime_library_policy(args.threads)
    library_proof_path = evidence / ('runtime-libraries-rank' + str(rank) + '.json')
    require(not any(path.exists() for path in (record_path, policy_path, library_proof_path, *completion_paths(policy_path))),
            'evidence directory contains stale rank results')
    record = dict(schema='sam.performance.rank.v1', job=job, rank=rank, size=size, local_rank=local_rank,
                  local_size=local_size, host=host, requested_threads=args.threads, initial_affinity=sorted(before),
                  kernel_allowed=sorted(allowed), assigned=assigned, actual=actual, physical_cores=[topology[c] for c in actual],
                  selected_physical_pool=[[c] + topology[c] for c in selected], placement=args.placement, placement_plan=placement_plan,
                  allocation=rows, allocation_sha256=hashlib.sha256(allocation.encode()).hexdigest(),
                  proof_sha256=hashlib.sha256(proof_bytes).hexdigest(), cgroup_before=cgroups(job), command=command,
                  started_at=time.time(), status='WAITING_PREFLIGHT', require_native_child_affinity=args.require_child_affinity,
                  runtime_library_manifest_sha256=library_policy['sha256'])
    atomic_json(record_path, record)
    env = dict(os.environ, SAM_VALIDATION_CASE_ROOT=str(evidence.resolve()), SAM_VALIDATION_THREADS=str(args.threads),
               OMP_DYNAMIC='FALSE', OMP_PROC_BIND='close', OMP_PLACES='cores')
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'KML_BLAS_NUM_THREADS', 'KML_NUM_THREADS', 'BLAS_NUM_THREADS']:
        env[name] = str(args.threads)
    process = launch_after_preflight(evidence, record, command, env)
    for sig in [signal.SIGTERM, signal.SIGINT, signal.SIGHUP]:
        signal.signal(sig, lambda number, _frame: process.send_signal(number) if process.poll() is None else None)
    code, native_affinity = supervise_native_child(process, assigned, policy_path,
        rank, args.threads, policy_loader, required_binding='close', runtime_library_policy=library_policy)
    record.update(status='EXITED', returncode=code, finished_at=time.time(), cgroup_after=cgroups(job),
                  native_child_affinity=native_affinity, native_child_pid=process.pid,
                  required_binding='close', require_completion_boundary=True)
    atomic_json(record_path, record)
    if native_affinity['status'] == 'VIOLATION' or (
            args.require_child_affinity and native_affinity['pre_finalize_samples'] == 0):
        return 2
    return code if code >= 0 else 128 - code


def qualify(records, policies):
    require(records, 'no rank evidence')
    size = records[0]['size']
    require(len(records) == size and {r['rank'] for r in records} == set(range(size)), 'missing/duplicate rank evidence')
    reference = records[0]
    hosts = {}
    team_binding, completion_boundaries, library_proofs = {}, {}, {}
    for r in records:
        require(all(r[k] == reference[k] for k in ['job', 'size', 'proof_sha256', 'allocation_sha256', 'requested_threads', 'local_size']), 'rank resource contract differs')
        require(r.get('placement', 'current') == reference.get('placement', 'current'), 'rank placement modes differ')
        require(r['status'] == 'EXITED' and r['returncode'] == 0, 'benchmark rank did not exit successfully')
        require(r.get('preflight') == 'PASS', 'benchmark rank lacks successful prelaunch host proof')
        native = r.get('native_child_affinity', {})
        require(native.get('status') != 'VIOLATION', 'native child affinity violation observed')
        if r.get('require_native_child_affinity'):
            sample_key = 'pre_finalize_samples' if r.get('require_completion_boundary') else 'qualified_samples'
            require(native.get('status') == 'OBSERVED' and native.get(sample_key, 0) > 0,
                    'required native child affinity was not observed before the completion marker')
        require(r['actual'] == r['assigned'] and len(set(r['actual'])) == r['requested_threads'], 'rank affinity incomplete')
        require(len(r['physical_cores']) == len(r['actual']) and len({tuple(x) for x in r['physical_cores']}) == len(r['actual']), 'rank has duplicate physical cores')
        policy = policies[r['rank']]
        team = validate_thread_policy(policy, r.get('native_child_pid'), r['assigned'], r['rank'],
                                      r['requested_threads'], r.get('required_binding'))
        if native.get('status') == 'OBSERVED':
            require(native.get('actual_thread_policy') == policy, 'sampled native thread policy changed')
        if team is not None:
            team_binding[str(r['rank'])] = policy
        if r.get('require_completion_boundary'):
            boundary = native.get('completion_boundary')
            require(isinstance(boundary, dict) and team is not None, 'native child lacks completion boundary proof')
            pid = r['native_child_pid']
            validate_completion(boundary.get('marker'), pid, r['rank'])
            sample = boundary.get('sample', {})
            require(sample.get('pid') == pid and sample.get('main_mask') == sorted(team[pid]),
                    'native completion boundary sample lacks the verified primary binding')
            completion_boundaries[str(r['rank'])] = boundary
        digest = r.get('runtime_library_manifest_sha256')
        require(isinstance(digest, str) and re.fullmatch(r'[a-f0-9]{64}', digest) and
                digest == reference.get('runtime_library_manifest_sha256'),
                'runtime library manifest is missing or differs across ranks')
        proof = completion_boundaries.get(str(r['rank']), {}).get('runtime_library_proof')
        require(isinstance(proof, dict) and proof.get('schema') == RUNTIME_PROOF_SCHEMA and
                proof.get('manifest_sha256') == digest and proof.get('pid') == r.get('native_child_pid') and
                proof.get('rank') == r['rank'] and proof.get('phase') == 'before_mpi_finalize' and
                isinstance(proof.get('libraries'), list) and bool(proof['libraries']) and
                isinstance(proof.get('environment'), dict),
                'missing or inconsistent native runtime library proof')
        library_proofs[str(r['rank'])] = proof
        hosts.setdefault(r['host'], []).append(r)
    require(set(hosts) == set(reference['allocation']), 'observed MPI hosts differ from scheduler allocation')
    memory = {}
    for host, ranks in hosts.items():
        validate_local_readiness(ranks)
        require(len(ranks) == reference['local_size'] and {r['local_rank'] for r in ranks} == set(range(len(ranks))), 'invalid local rank coverage')
        cores = [tuple(x) for r in ranks for x in r['physical_cores']]
        require(len(cores) == len(set(cores)) and len(cores) <= 256, 'overlapping physical cores or node oversubscription')
        observed = []
        for r in ranks:
            candidates = {}
            for c in r.get('cgroup_after', {}).get('records', []):
                values = c['values']
                peak = values.get('memory.peak', values.get('memory.max_usage_in_bytes'))
                limit = values.get('memory.max', values.get('memory.limit_in_bytes'))
                if c.get('job_named') and peak is not None and limit is not None and peak.isdigit() and limit.isdigit():
                    candidates[c['path']] = dict(peak=int(peak), limit=int(limit))
            observed.append(candidates)
        shared = set.intersection(*(set(c) for c in observed))
        memory[host] = dict(status='OBSERVED_JOB_CGROUP' if shared else 'NOT_VERIFIED',
                            scope='cumulative job cgroup; may include earlier phases; never sum rank RSS',
                            groups={path: dict(peak_bytes=max(c[path]['peak'] for c in observed), limit_bytes=min(c[path]['limit'] for c in observed)) for path in sorted(shared)})
    return dict(schema='sam.performance.qualification.v1', job=reference['job'], ranks=size, nodes=len(hosts),
                ranks_per_node=reference['local_size'], threads=reference['requested_threads'], placement=reference.get('placement', 'current'),
                node_placement={host: ranks[0].get('placement_plan', dict(mode='current')) for host, ranks in hosts.items()},
                prelaunch_host_affinity='VERIFIED', affinity_and_thread_policy='VERIFIED',
                native_child_affinity='OBSERVED' if all(r.get('native_child_affinity', {}).get('status') == 'OBSERVED' and r.get('native_child_affinity', {}).get('qualified_samples', 0) > 0 for r in records) else 'NOT_OBSERVED',
                native_child_scope='bounded sampled masks; reserved/preflight cores and actual KML getter are separate evidence',
                openmp_team_binding=team_binding, native_completion_boundaries=completion_boundaries,
                runtime_library_manifest_sha256=reference.get('runtime_library_manifest_sha256'),
                runtime_library_proofs=library_proofs,
                openmp_team_scope='one actual OpenMP team observed at guard startup',
                memory=memory,
                memory_status='OBSERVED_JOB_CGROUP' if all(v['status'] != 'NOT_VERIFIED' for v in memory.values()) else 'NOT_VERIFIED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    run_parser = sub.add_parser('run')
    for flag in ['proof', 'evidence']:
        run_parser.add_argument('--' + flag, required=True)
    for flag, default in [('nodes', 28), ('ranks-per-node', 16), ('threads', 16), ('allocation-ranks-per-node', 16), ('cpus-per-node', 256), ('memory-mib-per-node', 327680)]:
        run_parser.add_argument('--' + flag, type=int, default=default)
    run_parser.add_argument('--placement', choices=['current', 'numa'], default='current', help='optional NUMA-local/socket-balanced tuning; current preserves baseline core selection')
    run_parser.add_argument('--require-child-affinity', action='store_true', help='require a qualified post-policy native-child mask sample for primary runs')
    run_parser.add_argument('command', nargs=argparse.REMAINDER)
    summary = sub.add_parser('summarize')
    summary.add_argument('--evidence', required=True)
    summary.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.mode == 'run':
        return run(args)
    folder = Path(args.evidence)
    records = [json.loads(p.read_text()) for p in folder.glob('rank-*.json')]
    policies = {r['rank']: json.loads((folder / ('thread-policy-rank' + str(r['rank']) + '.json')).read_text()) for r in records}
    result = qualify(records, policies)
    atomic_json(args.output, result)
    print(json.dumps(result))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as error:
        print('performance resource qualification failed: ' + str(error), file=sys.stderr)
        sys.exit(2)

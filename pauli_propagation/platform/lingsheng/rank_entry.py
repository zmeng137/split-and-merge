"""Bind actual Donau compiler workers and Huawei MPI ranks to disjoint cores."""

import argparse
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from build_incremental import CPUS, CPUS_PER_SLOT, MIB, NODES, RPN, pinned, read, require, save
from performance_rank_entry_ab import cgroups, cpu_list, validate_allocation
from core_rank_sample import domain_fields


THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'KML_BLAS_NUM_THREADS',
               'KML_NUM_THREADS', 'BLAS_NUM_THREADS')
UD_POLICY = dict(UCX_TLS='self,ud,sm', UCX_UD_VERBS_ROCE_LOCAL_SUBNET='y', UCX_NET_DEVICES='all')
RC_SUBNET = 'UCX_RC_VERBS_ROCE_LOCAL_SUBNET'


def host_identity():
    return socket.gethostname().split('.')[0]


def probe(root, nodes=NODES, rpn=RPN, cpus=CPUS, mib=MIB):
    job, host = os.environ['CCS_JOB_ID'], host_identity()
    proof = read(root / 'exclusive-proof.json')
    validate_allocation(proof, (root / 'allocation-original.txt').read_text(), job, host, nodes, rpn, cpus, mib)
    before = sorted(os.sched_getaffinity(0))
    online = cpu_list(Path('/sys/devices/system/cpu/online').read_text())
    # The kernel intersects this with the exclusive allocation's effective cpuset.
    os.sched_setaffinity(0, online)
    allowed = set(os.sched_getaffinity(0))
    reserved = cpu_list(proof['nodes'][host]['os_reserved_cpu_ids'])
    topology = {}
    for cpu in sorted(allowed | reserved):
        directory = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        topology[cpu] = tuple(int((directory / key).read_text()) for key in ('physical_package_id', 'core_id'))
    excluded = {topology[cpu] for cpu in reserved}
    selected = []
    for cpu in sorted(allowed):
        core = topology[cpu]
        require(min(core) >= 0, 'physical CPU topology unavailable')
        if core not in excluded:
            selected.append(cpu)
            excluded.add(core)
        if len(selected) == cpus:
            break
    require(len(selected) == cpus, 'insufficient nonreserved physical cores')
    bind(selected)
    mem_available = next(int(line.split()[1]) // 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))
    require(mem_available >= mib, 'actual node available memory is below allocation request')
    save(root / 'topology' / (host + '.json'), dict(host=host, job=job, cpus=selected, cpu_budget=cpus,
                  initial_affinity=before,
                  kernel_allowed=sorted(allowed), os_reserved=sorted(reserved),
                  physical=[topology[cpu] for cpu in selected], mem_available_mib=mem_available,
                  cgroup=cgroups(job)))


def placement(path, digest):
    pinned(path, digest)
    host, job = host_identity(), os.environ['CCS_JOB_ID']
    row = read(path)[host]
    budget = row['cpu_budget']
    require(row['host'] == host and str(row['job']) == job and len(row['cpus']) == len(set(row['cpus'])) == budget and
            len(row['physical']) == len({tuple(core) for core in row['physical']}) == budget,
            'invalid checked host placement')
    return host, job, row


def bind(mask):
    previous = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, mask)
    actual = sorted(os.sched_getaffinity(0))
    require(actual == sorted(mask), 'actual CPU affinity differs from assigned mask')
    return previous, actual


def worker(spool, path, digest, broker_script):
    host, job, row = placement(path, digest)
    require(row['cpu_budget'] == CPUS, 'compiler worker CPU reservation differs')
    claims = spool / 'cpu-claims'
    claims.mkdir(exist_ok=True)
    for slot in range(RPN):
        try:
            (claims / str(slot)).mkdir()
        except FileExistsError:
            continue
        break
    else:
        raise ValueError('unexpected extra compiler worker')
    first = slot * CPUS_PER_SLOT
    previous, actual = bind(row['cpus'][first:first + CPUS_PER_SLOT])
    save(claims / str(slot) / 'identity.json', dict(pid=os.getpid(), host=host, job=job, slot=slot, cpus=actual,
         initial_affinity=previous, physical=row['physical'][first:first + CPUS_PER_SLOT],
         scheduler_task=os.environ.get('CCS_TASK_INDEX')))
    sys.path.insert(0, str(Path(broker_script).parent))
    import build_recipe_broker
    require(Path(build_recipe_broker.__file__).resolve() == Path(broker_script), 'wrong recipe broker')
    build_recipe_broker.worker(spool)


def check_bindings(records, hosts, job, ranks_per_node, threads):
    size = len(hosts) * ranks_per_node
    require(len(records) == size and {row['rank'] for row in records} == set(range(size)) and
            {row['host'] for row in records} == set(hosts) and all(row['job'] == job for row in records),
            'rank coverage differs from requested allocation')
    for host in hosts:
        rows = [row for row in records if row['host'] == host]
        require(len(rows) == ranks_per_node and {row['local_rank'] for row in rows} == set(range(ranks_per_node)),
                'local rank coverage differs: ' + host)
        cores = [tuple(core) for row in rows for core in row['physical']]
        require(len(set(cores)) == len(cores) == ranks_per_node * threads and
                all(len(row['cpus']) == threads for row in rows), 'overlapping physical rank cores: ' + host)


def sample_threads(process, mask):
    maximum = samples = 0
    outside = set()
    while process.poll() is None:
        try:
            tasks = list((Path('/proc') / str(process.pid) / 'task').iterdir())
            if tasks:
                samples += 1
                maximum = max(maximum, len(tasks))
            for task in tasks:
                try:
                    outside.update(set(os.sched_getaffinity(int(task.name))) - mask)
                except ProcessLookupError:
                    pass
        except FileNotFoundError:
            pass
        if outside:
            process.terminate()
            break
        time.sleep(.05)
    return dict(samples=samples, max_native_tasks=maximum, off_mask_cpus=sorted(outside),
                scope='sampled OS task affinity; BLAS thread count is checked by the native entry')


def native_environment(inherited, threads):
    # Remote login initialization can reintroduce the RC option after launch.
    require(inherited.get(RC_SUBNET) in (None, 'y') and
            all(inherited.get(name) == value for name, value in UD_POLICY.items()),
            'native MPI environment differs from the pinned UD transport policy')
    env = dict(inherited, OMP_DYNAMIC='FALSE', OMP_PROC_BIND='close', OMP_PLACES='cores',
               OMP_MAX_ACTIVE_LEVELS='1', OMP_NESTED='FALSE', KML_BLAS_THREAD_TYPE='OMP')
    env.pop(RC_SUBNET, None)
    env.update({name: str(threads) for name in THREAD_VARS})
    return env


def rank(path, digest, evidence, ranks_per_node, threads, command):
    import resource

    host, job, row = placement(path, digest)
    hosts = read(evidence / 'hosts.json')
    global_rank, size, local_rank, local_size = [int(os.environ[key]) for key in (
        'OMPI_COMM_WORLD_RANK', 'OMPI_COMM_WORLD_SIZE', 'OMPI_COMM_WORLD_LOCAL_RANK', 'OMPI_COMM_WORLD_LOCAL_SIZE')]
    require(host in hosts and size == len(hosts) * ranks_per_node and local_size == ranks_per_node and
            0 <= global_rank < size and 0 <= local_rank < local_size and 0 < local_size * threads <= row['cpu_budget'],
            'actual MPI layout differs from the bounded request')
    first = local_rank * threads
    initial, mask = bind(row['cpus'][first:first + threads])
    current = dict(rank=global_rank, local_rank=local_rank, cpus=mask, host=host, job=job,
                   physical=row['physical'][first:first + threads], initial_affinity=initial,
                   pid=os.getpid(), cgroup_before=cgroups(job), command=command, **domain_fields())
    save(evidence / f'preflight-{global_rank}.json', current)
    deadline = time.monotonic() + (180 if size > 32 else 60)
    ready = evidence / 'world-ready.json'
    if global_rank == 0:
        while True:
            receipts = list(evidence.glob('preflight-*.json'))
            if len(receipts) == size:
                check_bindings([read(item) for item in receipts], hosts, job, ranks_per_node, threads)
                save(ready, dict(job=job, size=size, allocation_sha256=digest))
                break
            require(time.monotonic() < deadline, 'timed out verifying all MPI ranks')
            time.sleep(.25)
    while not ready.exists():
        require(time.monotonic() < deadline, 'timed out waiting for verified MPI placement')
        time.sleep(.25)
    require(read(ready) == dict(job=job, size=size, allocation_sha256=digest), 'MPI placement receipt mismatch')
    env = native_environment(os.environ, threads)
    save(evidence / f'native-launch-{global_rank}.json', dict(
        rank=global_rank, host=host, command=command, ccs_alloc_file=env['CCS_ALLOC_FILE'],
        transport={name: env[name] for name in UD_POLICY}, removed_remote_rc=RC_SUBNET in os.environ))
    child = subprocess.Popen(command, env=env)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda number, _frame: child.send_signal(number) if child.poll() is None else None)
    observation = sample_threads(child, set(mask))
    code = child.wait(timeout=20)
    current.update(returncode=code, child_pid=child.pid, thread_binding=observation, threads=threads,
                   native_child_maxrss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024,
                   native_child_maxrss_scope='Linux isolated native child process peak for this rank',
                   settings={name: env[name] for name in (*THREAD_VARS, *UD_POLICY, 'OMP_DYNAMIC', 'OMP_PLACES', 'OMP_PROC_BIND')},
                   cgroup_after=cgroups(job))
    save(evidence / f'rank-{global_rank}.json', current)
    require(not observation['off_mask_cpus'], 'native rank used CPU outside its verified mask')
    return code if code >= 0 else 128 - code


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    prober = sub.add_parser('probe')
    prober.add_argument('root', type=Path)
    for flag, value in [('nodes', NODES), ('rpn', RPN), ('cpus', CPUS), ('mib', MIB)]:
        prober.add_argument('--' + flag, type=int, default=value)
    builder = sub.add_parser('worker')
    builder.add_argument('spool', type=Path)
    runner = sub.add_parser('rank')
    for command in (builder, runner):
        command.add_argument('placement', type=Path)
        command.add_argument('sha256')
    builder.add_argument('broker')
    runner.add_argument('evidence', type=Path)
    runner.add_argument('rpn', type=int)
    runner.add_argument('threads', type=int)
    runner.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == 'probe':
        probe(args.root, args.nodes, args.rpn, args.cpus, args.mib)
    elif args.mode == 'worker':
        worker(args.spool, args.placement, args.sha256, args.broker)
    else:
        sys.exit(rank(args.placement, args.sha256, args.evidence, args.rpn, args.threads, args.command))

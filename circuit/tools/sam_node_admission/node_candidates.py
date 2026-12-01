#!/usr/bin/env python3
"""Read-only Donau memory screening. Candidates are NOT a node reservation.

Reuse the selected SAM package's authenticated discovery parser. memFree is
scheduler-reported telemetry, not a replacement for in-allocation MemAvailable
and cgroup admission. No dsub, drun, SSH, memory allocation, or cleanup occurs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

GIB = 1 << 30
MIB = 1 << 20


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate JSON key: ' + key)
            result[key] = value
        return result
    with Path(path).open('rb') as stream:
        data = stream.read((16 << 20) + 1)
    if len(data) > 16 << 20:
        raise ValueError('JSON exceeds 16 MiB')
    return json.loads(data, object_pairs_hook=unique)


def load_discovery(package):
    package = Path(package).resolve(strict=True)
    relative = 'tools/sam_auto/discovery.py'
    manifest = read_json(package / 'package-manifest.json')
    path = package / relative
    facts = manifest['files'][relative]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != facts['sha256'] or len(data) != facts['bytes']:
        raise ValueError('SAM discovery helper differs from package manifest')
    spec = importlib.util.spec_from_file_location('sam_memory_discovery', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(name + ' must be a positive integer')
    return value


def requirements(resources, floor_gib):
    floor = positive(floor_gib, 'minimum available GiB') * GIB
    nodes = positive(resources['required_nodes'], 'nodes')
    ranks = positive(resources['world_ranks'], 'ranks')
    rpn = positive(resources['ranks_per_node'], 'ranks per node')
    threads = positive(resources['threads_per_rank'], 'threads')
    budget = resources['request']['budget']
    aux = budget['auxiliary_threads']
    if type(aux) is not int or aux < 0 or ranks != nodes * rpn:
        raise ValueError('invalid auxiliary threads or nonuniform rank layout')
    rank_bytes = positive(budget['rank_memory_bytes'], 'rank memory')
    node_bytes = ((rank_bytes + GIB - 1) // GIB) * rpn * GIB
    if node_bytes > positive(budget['node_memory_bytes'], 'node memory'):
        raise ValueError('rounded scheduler request exceeds node memory budget')
    cpus = (threads + aux) * rpn
    if cpus > positive(budget['node_cpus'], 'node CPUs'):
        raise ValueError('CPU demand exceeds node budget')
    peaks = resources['node_peak_bytes']
    if len(peaks) != nodes or max(positive(x, 'node peak') for x in peaks) > node_bytes:
        raise ValueError('node peak plan does not fit node count/reservation')
    return dict(nodes=nodes, ranks=ranks, ranks_per_node=rpn, threads=threads,
                cpus_per_node=cpus, scheduler_bytes_per_node=node_bytes,
                minimum_reported_bytes=max(floor, node_bytes, max(positive(x, 'node peak') for x in peaks)),
                requested_floor_gib=floor_gib)


def assess(discovery, text, host, need):
    row = discovery.parse_node(text, host)
    root = lambda key: discovery._unique_field(text, key)
    def uint(key):
        value = root(key)
        if not value.isascii() or not value.isdigit():
            raise ValueError('invalid Donau ' + key)
        return int(value)
    sections = discovery._sections(text)
    load = lambda key: discovery._section_integer(sections, 'loadResources', key)
    row.update(status=root('status'), running_jobs=uint('runningJobsCount'),
               reserved_cpu=uint('reservedCPU'), reserved_mem_mib=uint('reservedMEM'),
               reserving_job_id=root('reservingJobId'),
               reported_free_bytes=load('memFree') * MIB,
               schedulable_bytes=load('memSched') * MIB, cpu_free=load('cpuFree'))
    reasons = []
    if row['status'] != 'OK':
        reasons.append('node_not_okay')
    if row['running_jobs'] or row['reserved_cpu'] or row['reserved_mem_mib'] or row['reserving_job_id'] != '-':
        reasons.append('busy_or_reserved')
    if row['architecture'] != 'aarch64':
        reasons.append('architecture_mismatch')
    if row['cpu_free'] < need['cpus_per_node']:
        reasons.append('scheduler_cpu_insufficient')
    if min(row['memory_capacity_bytes'], row['schedulable_bytes']) < need['scheduler_bytes_per_node']:
        reasons.append('scheduler_memory_insufficient')
    if row['reported_free_bytes'] < need['minimum_reported_bytes']:
        reasons.append('reported_memory_below_floor')
    row.update(candidate=not reasons, reasons=reasons, queried_at=time.time())
    return row


def query(argv, timeout=15):
    completed = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, timeout=timeout, check=False)
    if completed.returncode:
        raise ValueError('query failed: %s: %s' % (argv, completed.stderr[-4000:]))
    if len(completed.stdout) > 8 << 20:
        raise ValueError('query output too large: ' + str(argv))
    return completed.stdout


def scan(discovery, queue, need, runner=query, *, stop_when_enough=False, excluded=()):
    began = time.time()
    raw_queues = runner(['dinfo', '-q'])
    queues = discovery.parse_queues(raw_queues)
    if queue not in queues:
        raise ValueError('queue absent from dinfo: ' + queue)
    raw_queue = runner(['dqueue', '-l', queue])
    info = discovery.parse_queue(raw_queue, queue)
    if not {'OPEN', 'ACTIVE'} <= set(info['state'].split()):
        raise ValueError('queue is not OPEN ACTIVE')
    def inspect(host):
        text = None
        try:
            text = runner(['dnode', '-l', host])
            row = assess(discovery, text, host, need)
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            if stop_when_enough and getattr(error,'retryable',False):raise
            row = dict(host=host, candidate=False, reasons=['query_or_parse_failed'], error=str(error))
        return host, text, row
    complete=True
    if stop_when_enough:
        states=discovery.queue_host_states(raw_queues,queue)
        excluded=set(excluded);results=[];found=0
        for index,host in enumerate(queues[queue]):
            if host in excluded or states[host]!='OK':
                reason='excluded_by_user' if host in excluded else 'node_not_okay'
                results.append((host,None,dict(host=host,candidate=False,reasons=[reason],
                    membership_state=states[host],detail_queried=False)))
                continue
            result=inspect(host);results.append(result)
            found+=bool(result[2]['candidate'])
            if found>=need['nodes']:
                complete=index==len(queues[queue])-1
                break
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(inspect, queues[queue]))
    rows = [item[2] for item in results]
    # Stable preference for more available memory; no claim of atomic availability.
    eligible = sorted((r for r in rows if r['candidate']),
                      key=lambda r: (-r['reported_free_bytes'], r['host']))
    enough = len(eligible) >= need['nodes']
    return dict(schema='sam.node-memory-candidates.v1', queue=queue,
                started_at=began, finished_at=time.time(), requirements=need,
                state='CANDIDATES_FOUND_NOT_RESERVED' if enough else 'WAITING_FOR_CANDIDATES',
                candidates_found=len(eligible), reserved=False, submitted=False,
                scan_complete=complete, candidates_are_lower_bound=not complete,
                queue_member_count=len(queues[queue]),
                details_queried=sum(t is not None for _,t,_ in results),
                candidate_hosts=[r['host'] for r in eligible],
                proposed_hosts=[r['host'] for r in eligible[:need['nodes']]] if enough else [],
                actual_memavailable_verified=False, cgroup_memory_status='NOT_VERIFIED',
                nodes=rows, raw=dict(queues=raw_queues, queue=raw_queue,
                                    nodes={h: t for h, t, _ in results if t is not None}))


def save(path, value):
    with path.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--resources', type=Path, required=True)
    parser.add_argument('--queue', default='q_hpcapp')
    parser.add_argument('--min-available-gib', type=int, default=420)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--wait-seconds', type=int, default=0)
    parser.add_argument('--interval', type=int, default=60)
    parser.add_argument('--collect-help', action='store_true')
    args = parser.parse_args()
    if args.wait_seconds < 0 or not 30 <= args.interval <= 3600:
        raise ValueError('invalid wait duration or interval (minimum 30 seconds)')
    discovery = load_discovery(args.package)
    need = requirements(read_json(args.resources), args.min_available_gib)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / 'request.json', dict(package=str(args.package.resolve()),
         resources=str(args.resources.resolve()), requirements=need,
         resource_sha256=hashlib.sha256(args.resources.read_bytes()).hexdigest(),
         package_manifest_sha256=hashlib.sha256((args.package / 'package-manifest.json').read_bytes()).hexdigest()))
    if args.collect_help:
        for name in ('dsub', 'dnode'):
            try:
                result = subprocess.run([name, '--help'], stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, timeout=15)
                (args.output / (name + '-help.log')).write_text(result.stdout, encoding='utf-8')
            except (OSError, subprocess.SubprocessError) as error:
                (args.output / (name + '-help.log')).write_text(str(error), encoding='utf-8')
    deadline = time.monotonic() + args.wait_seconds
    while True:
        snapshot = scan(discovery, args.queue, need)
        save(args.output / 'candidates.json', snapshot)
        print('%s: %d/%d candidate nodes; NOT RESERVED; report=%s' %
              (snapshot['state'], snapshot['candidates_found'], need['nodes'], args.output), flush=True)
        if snapshot['candidates_found'] >= need['nodes']:
            return 0
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return 2
        time.sleep(min(args.interval, remaining))


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit('Stopped read-only screening; no job was submitted.')
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        sys.exit('NODE_SCREEN_FAILED: ' + str(error))

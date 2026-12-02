"""Prepare exactly two independently recorded jobs; do not resubmit uncertain jobs."""
import argparse
import datetime
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools/sam_measure_bench'))
from tools.sam_auto import controller
from tools.sam_auto.io import command, read_json, require, sha256, write_json
from tools.sam_auto.planning import default_policy, capacity_limit
from tools.sam_auto.discovery import discover
from tools.sam_integrated.postprocess import delete_new_checkpoint
from tools.sam_integrated import admission, resource_request
import campaign as measurement
from suite import make_request
from probe import probe, memory_estimate


def write_script(path, text):
    """Write a fresh UTF-8/LF launcher on the remote Python runtime."""
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def small_request(sites):
    require(sites and sites == sorted(set(sites)), 'invalid ordered sites')
    first = sites[0]
    return dict(schema='sam.saved_mps_benchmark.request.v1', site_ids=sites, shots=10,
        seed=20260916, repeats=1, modes=['parallel'], batch_size=0,
        query_preset='integrated-first-legacy-pair', normalization_entries=1,
        queries=[dict(kind='expectation', operators=[]),
                 dict(kind='expectation', operators=[[first, 'Sz']]),
                 dict(kind='expectation', operators=[[first, 'Sy'], [first, 'Sx']]),
                 dict(kind='amplitude', bitstring='0' * len(sites))])


def create_measurement(state, source, resources, request, index):
    """Bind existing production campaign runtime without another scheduler submission."""
    state, source = Path(state).resolve(), Path(source).resolve()
    checkpoint = measurement.select_checkpoint(source)
    meta = probe(checkpoint)
    require(meta['site_ids'] == request['site_ids'], 'measurement site identity differs')
    index = None if checkpoint.is_dir() else Path(index).resolve()
    if index is not None:
        require(not index.is_relative_to(source) and not index.is_symlink() and not index.is_dir(),
                'legacy integrity index must be a regular external sidecar')
        index.parent.mkdir(parents=True, exist_ok=True)
    estimate = memory_estimate(meta, resources['world_ranks'], request['batch_size'] or 1,
                               resources['threads_per_rank'])
    require(estimate['estimated_rank_peak_bytes'] <= resources['rank_memory_ceiling'],
            'measurement cannot fit approved memory ceiling')
    state.mkdir(parents=True, exist_ok=False)
    for name, value in [('source.json', meta), ('request.json', request),
                        ('resources.json', resources), ('memory-estimate.json', estimate)]:
        write_json(state / name, value)
    manifest = read_json(ROOT / 'package-manifest.json')
    helpers = {name: facts['sha256'] for name, facts in manifest['files'].items()
               if name.endswith(('.py', '.sh'))}
    write_json(state / 'campaign.json', dict(schema='sam.measure_benchmark.campaign.v1',
        state=str(state), legacy_package=str(ROOT), binary_sha256=sha256(ROOT / 'bin/sam-measure-bench.out'),
        helper_sha256=helpers, source_attempt=str(source),
        source_resources_sha256=sha256(source / 'verified-resources.json'),
        integrity_index=str(index) if index else None,
        files={name: sha256(state / name) for name in
               ('source.json', 'request.json', 'resources.json', 'memory-estimate.json')}))
    return state


def shell_launch(state, role):
    return '\n'.join(['#!/bin/bash -l', 'set -euo pipefail',
        ': "${CCS_JOB_ID:?Donau allocation required}"', ': "${CCS_ALLOC_FILE:?allocation required}"',
        'case "$(hostname)" in login*) exit 1;; esac', 'saved_scheduler_path=$PATH',
        'source ' + shlex.quote(str(ROOT / 'tools/lingsheng_probe/lib/site_env.sh')),
        'export PROBE_KML_BLAS_THREAD_TYPE=OMP', 'load_lingsheng_site_env',
        'export PATH="$PATH:$saved_scheduler_path"',
        'exec python3 -B ' + shlex.quote(str(Path(__file__).resolve())) +
        ' run --state ' + shlex.quote(str(state)) + ' --role ' + role, ''])


def positive_nodes(value):
    try:
        nodes = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError('max-nodes-per-job must be a positive integer') from error
    if nodes <= 0:
        raise argparse.ArgumentTypeError('max-nodes-per-job must be a positive integer')
    return nodes


def site_policy(args, package, attempt_root):
    site = dict(schema='sam.auto.site.v1', package=str(package), work_root=str(attempt_root),
                queues=[args.queue], account=args.account, architecture='aarch64',
                node_memory_cap_gib=args.node_memory_cap_gib, deployment=default_policy())
    # Sample names are hardware evidence only, never scheduler constraints.
    # The resource-based policy supersedes inherited named-host exclusions.
    site.update(planning_hardware_sample=2, excluded_hosts=[])
    if args.max_nodes_per_job is not None:
        site['max_nodes_per_job'] = args.max_nodes_per_job
    return site


def prepare(args):
    from sam_lingsheng import submit as scheduler
    from sam_lingsheng.validation.bundle import verify_tree
    require(args.circuit_only, 'v13.4 screening repair requires --circuit-only')
    verify_tree(ROOT)
    build = read_json(ROOT / 'integrated-build.json')
    require(build['manifest_sha256'] == sha256(ROOT / 'package-manifest.json'), 'integrated build manifest differs')
    for name, digest in build['binaries'].items():
        require(sha256(ROOT / name) == digest, 'integrated executable changed: ' + name)
    circuit_only = args.circuit_only
    if circuit_only:
        job = read_json(ROOT / 'cases/circuit.json')
        require(job.get('measurement', {}).get('enabled', True) and
                job.get('measurement', {}).get('request'), 'resident measurement request is required')
        old = index = resources = request = None
    else:
        require(not read_json(ROOT / 'cases/circuit.json').get('measurement', {}).get('enabled', True),
                'legacy overlap mode requires its original circuit case with resident measurement disabled')
        require(args.old_attempt is not None and args.old_index is not None,
                'two-job mode requires --old-attempt and --old-index')
        old = args.old_attempt.resolve(strict=True)
        index = args.old_index.resolve(strict=True)
        require(not index.is_relative_to(old), 'old integrity index must remain external')
        resources = read_json(old / 'verified-resources.json')
        baseline_resources = read_json(ROOT / 'cases/v10-resources.json')
        require(resources == baseline_resources, 'old resource plan differs from v10')
        request = read_json(ROOT / 'cases/v10-request.json')
        meta = probe(measurement.select_checkpoint(old))
        require(meta == read_json(ROOT / 'cases/v10-source.json'), 'old checkpoint identity differs from completed v10')
        require(request == make_request(meta['site_ids']), 'v10 workload changed')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    state = args.work_root.resolve() / (stamp + '-' + uuid.uuid4().hex[:12])
    state.mkdir(parents=True, exist_ok=False)
    admission.save(args.record.parent / 'preparing-state.json',
                   dict(schema='sam.integrated.preparation.v1', state=str(state)))
    print('PREPARING_STATE=' + str(state), flush=True)
    site = site_policy(args, ROOT, state / 'circuit-attempts')
    write_json(state / 'site.json', site)
    write_json(state / 'installation.json', dict(schema='sam.integrated.installation.v1',
        site_sha256=sha256(state / 'site.json'), package_manifest_sha256=sha256(ROOT / 'package-manifest.json'),
        build_receipt_sha256=sha256(ROOT / 'integrated-build.json'),
        controller_files=controller.controller_hashes(), policy_origin='fresh default_policy including svd_core_profiles'))
    attempt = admission.prepare_wait(ROOT / 'cases/circuit.json', site, state, args)
    old_state = None
    if not circuit_only:
        snapshot = discover(args.queue, command)
        require({'OPEN', 'ACTIVE'} <= set(snapshot['state'].split()), 'queue unavailable')
        require(resources['required_nodes'] <= capacity_limit(snapshot, None), 'old measurement plan exceeds queue capacity')
        require(snapshot['nodes'] and all(n['architecture'] == 'aarch64' and
            n['cpu_capacity'] >= resources['ranks_per_node'] *
              (resources['threads_per_rank'] + resources['request']['budget']['auxiliary_threads']) and
            n['memory_capacity_bytes'] >= resources['request']['budget']['node_memory_bytes']
            for n in snapshot['nodes']), 'queue hardware differs from frozen measurement reservation')
        write_json(state / 'old-queue-discovery.json', snapshot)
        old_state = create_measurement(state / 'old-measurement', old, resources, request, index)
    new_resources = read_json(attempt / 'verified-resources.json')
    policy = resource_request.prepare(state, new_resources, args)
    record = dict(schema='sam.integrated.run.v1', package=str(ROOT), state=str(state),
                  attempt=str(attempt), old_attempt=str(old) if old else None,
                  old_checkpoint=str(measurement.select_checkpoint(old)) if old else None,
                  roles=['circuit'] if circuit_only else ['circuit','old-measurement'],
                  resident_measurement=circuit_only,
                  old_index=str(index) if index else None, old_measurement=str(old_state) if old_state else None,
                  package_manifest_sha256=sha256(ROOT / 'package-manifest.json'),
                  installation_sha256=sha256(state / 'installation.json'), files={})
    for name in ('startup-policy.json', 'resource-request.json'):
        record['files'][name] = sha256(state/name)
    for role in record['roles']:
        plan = new_resources if role == 'circuit' else resources
        folder = state / role; folder.mkdir(exist_ok=True)
        launch = folder / 'integrated-launch.sh'
        write_script(launch, shell_launch(state, role))
        launch.chmod(0o700)
        submit = folder / 'integrated-submit.sh'
        rendered = scheduler.render(plan, str(attempt / 'plan.json' if role == 'circuit' else folder / 'resources.json'),
            str(ROOT / 'sam.out'), str(launch), args.queue, args.account, str(submit), [])
        write_script(submit, resource_request.render(rendered, policy))
        for path in (launch, submit):
            command(['bash', '-n', str(path)])
            record['files'][path.relative_to(state).as_posix()] = sha256(path)
    write_json(state / 'integrated.json', record)
    write_json(args.record, dict(state=str(state), receipt_sha256=sha256(state / 'integrated.json')))
    print(json.dumps(dict(state=str(state), circuit_resources={k:new_resources[k] for k in
        ('required_nodes','world_ranks','threads_per_rank')}, measurement_resources=({k:resources[k] for k in
        ('required_nodes','world_ranks','threads_per_rank')} if resources else None))), flush=True)
    return state


def verify(state):
    state = Path(state).resolve(strict=True)
    value = read_json(state / 'integrated.json')
    require(value['package'] == str(ROOT) and value['state'] == str(state), 'integrated state identity changed')
    require(value['package_manifest_sha256'] == sha256(ROOT / 'package-manifest.json'), 'package identity changed')
    require(value['installation_sha256'] == sha256(state / 'installation.json'), 'installation receipt changed')
    install = read_json(state / 'installation.json')
    require(install['site_sha256'] == sha256(state / 'site.json') and
            install['controller_files'] == controller.controller_hashes() and
            install['build_receipt_sha256'] == sha256(ROOT / 'integrated-build.json'), 'fresh installation changed')
    for name, digest in value['files'].items(): require(sha256(state / name) == digest, 'launcher changed: ' + name)
    return value


def submit(state):
    value = verify(state)
    # The caller always prepares a new UUID state. Never inspect old job IDs to block a requested repeat.
    for role in value.get('roles', ('circuit', 'old-measurement')):
        folder = state / role
        write_json(folder / 'submission-started.json', dict(status='submission_started'))
        try:
            output = command(['dsub', '-s', str(folder / 'integrated-submit.sh')])
            ids = set(re.findall(r'\bjob\s*(?:<\s*|(?:id)\s*[:=]?\s*)([0-9]+)\b', output, re.I))
            require(len(ids) == 1, 'dsub returned ambiguous job identity')
            write_json(folder / 'submission.json', dict(status='submitted', job_id=ids.pop(), output=output))
            print(role + ': ' + output.rstrip(), flush=True)
        except Exception as error:
            write_json(folder / 'submission.json', dict(status='submission_failed_or_unknown', error=str(error)))
            raise


def run(state, role):
    value = verify(state)
    require(role in value.get('roles', ('circuit', 'old-measurement')), 'role absent from this run')
    folder = state / role
    started = time.monotonic()
    write_json(folder / 'integrated-started.json', dict(status='running', job_id=os.environ.get('CCS_JOB_ID'),
        started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), time_limit_seconds=None))
    try:
        if role == 'old-measurement':
            measurement.run(Path(value['old_measurement']))
            baseline=read_json(ROOT / 'cases/v10-timing.json')
            actual=read_json(Path(value['old_measurement']) / 'result.json')
            comparisons={}
            for key in ('inspection_seconds','recovery_seconds','index_build_seconds','total_process_seconds'):
                if key in baseline and key in actual:
                    comparisons[key]=dict(v10=baseline[key], v11=actual[key],
                        speedup=baseline[key]/actual[key] if actual[key]>0 else None)
            for mode,metrics in baseline.get('median_rank_max_seconds',{}).items():
                for key,old in metrics.items():
                    new=actual['median_rank_max_seconds'][mode][key]
                    comparisons[mode+'.'+key]=dict(v10=old,v11=new,speedup=old/new if new>0 else None)
            write_json(folder / 'timing-comparison.json', dict(schema='sam.integrated.timing-comparison.v1',
                same_workload_and_resources=True, timing_scope='observed wall time; no performance pass threshold',
                baseline=baseline, comparisons=comparisons, memory_status='NOT_VERIFIED'))
        else:
            attempt = Path(value['attempt'])
            os.environ['SAM_STARTUP_POLICY'] = str(state/'startup-policy.json')
            os.environ['SAM_STARTUP_POLICY_SHA256'] = sha256(state/'startup-policy.json')
            require(controller.run(attempt) == 0, 'circuit failed; checkpoint retained')
            if value.get('resident_measurement'):
                # controller.run checks the native product result, including Stage 7.
                # Preserve this new-chi checkpoint; the older baseline is a different state.
                write_json(folder / 'measurement-mode.json', dict(
                    mode='native_resident_async_checkpoint', recovery_process_started=False,
                    checkpoint_retained=True, overlap='not_requested_different_chi'))
            else:
                checkpoint = measurement.select_checkpoint(attempt)
                resources = read_json(attempt / 'verified-resources.json')
                measured = create_measurement(folder / 'measurements', attempt, resources,
                    small_request(probe(checkpoint)['site_ids']), folder / 'new-FINAL.samidx')
                measurement.run(measured)
                overlap_dir = folder / 'overlap'
                overlap_dir.mkdir()
                _, accepted, native, _ = measurement.bind(ROOT)
                native.validate_allocation(Path(os.environ['CCS_ALLOC_FILE']).read_text(), resources)
                launch, env = accepted.prepare_performance_site(ROOT, overlap_dir, resources, dict(os.environ))
                out = overlap_dir / 'output'
                payload = [str(ROOT / 'bin/sam-checkpoint-overlap.out'), str(checkpoint), value['old_checkpoint'], str(out),
                           str(resources['rank_memory_ceiling']), str(resources['threads_per_rank']),
                           '-' if checkpoint.is_dir() else str(folder / 'new-FINAL.samidx'), value['old_index']]
                with (overlap_dir / 'overlap.log').open('x') as log:
                    result = subprocess.run(accepted.placement_checked_payload(launch, payload), env=env,
                                            stdout=log, stderr=subprocess.STDOUT)
                require(result.returncode == 0, 'overlap failed; new checkpoint retained')
                result = read_json(out / 'result.json')
                delete_new_checkpoint(attempt, checkpoint, value['old_checkpoint'], result)
        write_json(folder / 'integrated-result.json', dict(status='completed', role=role,
            total_process_seconds=time.monotonic()-started, memory_status='NOT_VERIFIED',
            completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    except Exception as error:
        write_json(folder / 'integrated-result.json', dict(status='failed', role=role, error=str(error)))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    a = sub.add_parser('prepare-submit')
    a.add_argument('--old-attempt', type=Path); a.add_argument('--old-index', type=Path)
    a.add_argument('--circuit-only', action='store_true', help='native resident measurement during final checkpoint write')
    a.add_argument('--work-root', type=Path, required=True); a.add_argument('--record', type=Path, required=True)
    a.add_argument('--queue', default='q_shanghanshu'); a.add_argument('--account', default='common')
    a.add_argument('--node-memory-cap-gib', type=int, default=420)
    a.add_argument('--max-nodes-per-job', type=positive_nodes)
    a.add_argument('--min-available-gib', type=int, default=420)
    wait = a.add_mutually_exclusive_group()
    wait.add_argument('--memory-wait-seconds', type=int, default=None)
    wait.add_argument('--memory-wait-forever', action='store_true', help='wait for eligible nodes without a deadline (default)')
    a.add_argument('--memory-poll-seconds', type=int, default=60)
    a.add_argument('--routed-radix', type=int, default=128)
    a.add_argument('--startup-timeout', type=int, default=300)
    a.add_argument('--qualification-timeout', type=int, default=600)
    a.add_argument('--inventory-timeout', type=int, default=30)
    a = sub.add_parser('run'); a.add_argument('--state', type=Path, required=True)
    a.add_argument('--role', choices=('circuit', 'old-measurement'), required=True)
    a = p.parse_args()
    if a.action == 'prepare-submit': submit(prepare(a))
    else: run(a.state.resolve(), a.role)


if __name__ == '__main__': main()

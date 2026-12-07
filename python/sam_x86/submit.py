"""Same scientific JSON, one local R8/T1 MPI job, isolated run records."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from sam_job.io import command, require, read_json, write_json, sha256
from sam_job.problem import normalize_job
from sam_job.scientific import FILES as SCIENTIFIC_FILES, prepare_scientific
from . import identity, resources


def read_params(path):
    # Circuit parsing does not import the standalone measurement overlay.
    from sam_job.io import read_document
    return read_document(path)


def write_status(attempt, status, **extra):
    path = attempt/'status.json'
    temporary = attempt/('status.'+uuid.uuid4().hex+'.tmp')
    write_json(temporary, dict(schema='sam.x86.status.v1', status=status,
        time_utc=datetime.now(timezone.utc).isoformat(), **extra))
    os.replace(temporary, path)


def process_start(pid):
    try:
        # The command in parentheses can itself contain spaces and ')'.
        fields = Path('/proc/'+str(pid)+'/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def status(attempt):
    value = read_json(attempt/'status.json')
    if value['status'] == 'RUNNING' and process_start(value['pid']) != value.get('process_start'):
        return dict(value, status='INTERRUPTED_UNKNOWN',
                    message='worker is no longer present; inspect result receipts and MPI processes before cleanup')
    return value


def inspection(binary, path):
    result = subprocess.run([binary, 'inspect', '--job', str(path)],
        env=resources.environment(), text=True, capture_output=True, timeout=60)
    require(result.returncode == 0, 'invalid calculation input: '+result.stderr[-4000:])
    data = json.loads(result.stdout)
    require(data.get('schema') == 'sam.x86-inspection.v1' and
            type(data.get('num_sites')) is int and 0 < data['num_sites'] <= 27,
            'x86 test profile requires at most 27 sites')
    return data


def prepare(params, installation_path, state_root):
    user, raw = read_params(params)
    schema = user.get('schema')
    require(schema in ('sam.job.v2', 'sam.swap_ising.v1', 'sam.measurement.job.v1'),
            'supported inputs: sam.job.v2, sam.swap_ising.v1, sam.measurement.job.v1')
    installed = read_json(installation_path)
    # File authentication is local and independent of hardware/library capacity.
    paths = identity.verify_artifacts(installed, resources.environment())
    if schema == 'sam.measurement.job.v1':
        from . import measurement
        from sam_measure.request import load_params
        args = load_params(params)
        paths = identity.verify(installed, resources.environment())
        resource = resources.discover()
        args.state = args.state/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:12])
        attempt = measurement.prepare(args, paths['measurement_binary'], resource)
        kind = 'measurement'
        required = ['params.json', 'campaign.json', 'source.json', 'request.json',
                    'resources.json', 'memory-estimate.json']
    else:
        root = Path(state_root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        attempt = root/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:12])
        attempt.mkdir()
        kind = 'swap' if schema == 'sam.swap_ising.v1' else 'circuit'
        try:
            (attempt/'params.json').write_bytes(raw)
            prepare_scientific(paths['circuit_binary'], user, attempt,
                runner=lambda argv, **kw: command(argv, env=resources.environment(), **kw))
            # This fixed x86 adapter owns library qualification and node admission.
            paths = identity.verify(installed, resources.environment())
            resource = resources.discover()
            if kind == 'swap':
                from . import swap
                required = ['params.json', *SCIENTIFIC_FILES, *swap.prepare(user, attempt, paths, resource)]
            else:
                required = prepare_circuit(user, attempt, paths, resource)
        except Exception as error:
            write_status(attempt, 'PREPARE_FAILED', message=str(error))
            raise
    write_json(attempt/'verified-resources.json', resource)
    write_json(attempt/'installation.json', installed)
    required.extend(['verified-resources.json', 'installation.json'])
    receipt = 'prepared.json' if kind == 'circuit' else 'launch.json'
    schema = 'sam.x86.prepared.v1' if kind == 'circuit' else 'sam.x86.launch.v1'
    write_json(attempt/receipt, dict(schema=schema, kind=kind,
        installation_sha256=sha256(attempt/'installation.json'),
        files={name: sha256(attempt/name) for name in required}))
    write_status(attempt, 'PREPARED', kind=kind)
    return attempt


def prepare_circuit(user, attempt, paths, resource):
    job = normalize_job(user, attempt)
    execution = job['execution']
    execution['platform_validation'] = paths['qualification_manifest']
    (attempt/'checkpoints').mkdir()
    if execution.get('performance_profile', {}).get('enabled', False):
        (attempt/'profile').mkdir()
    write_json(attempt/'planning-job.json', job)
    write_json(attempt/'deployment.json', resources.deployment(resource))
    argv = [paths['circuit_binary'], 'plan', '--job', str(attempt/'planning-job.json'),
            '--deployment', str(attempt/'deployment.json'), '--output', str(attempt/'launch.json'),
            '--scientific-plan', str(attempt/'scientific-plan.json')]
    write_json(attempt/'planning-command.json', dict(argv=argv))
    output = command(argv, env=resources.environment(), timeout=None)
    (attempt/'planning.log').write_text(output, encoding='utf-8')
    write_json(attempt/'inspection.json', inspection(paths['circuit_binary'], attempt/'launch.json.job.json'))
    return ['params.json', 'planning-job.json', 'deployment.json', 'planning-command.json',
            'launch.json', 'launch.json.job.json', 'inspection.json', *SCIENTIFIC_FILES]


def verify_prepared(attempt):
    plan = read_json(attempt/'launch.json')
    if plan.get('schema') == 'sam.x86.launch.v2':
        receipt = read_json(attempt/'prepared.json')
        require(plan.get('kind') == 'circuit' and receipt.get('schema') == 'sam.x86.prepared.v1'
                and receipt.get('kind') == 'circuit', 'invalid native preparation receipt')
        require({'launch.json', 'launch.json.job.json', 'verified-resources.json', 'installation.json'}
                <= receipt['files'].keys(), 'incomplete native preparation receipt')
    else:
        require(plan.get('schema') == 'sam.x86.launch.v1', 'invalid launch record')
        receipt = plan
    require(plan.get('kind') in ('circuit', 'swap', 'measurement'), 'unknown prepared job kind')
    if plan['kind'] == 'swap':
        require({'plan.json', 'plan.json.job.json', 'deployment.json', 'scientific-plan.json',
                 'verified-resources.json', 'installation.json'} <= receipt['files'].keys(),
                'incomplete Torus preparation receipt')
    for name, digest in receipt['files'].items():
        require(Path(name).name == name and sha256(attempt/name) == digest,
                'prepared artifact changed: '+name)
    installed = read_json(attempt/'installation.json')
    paths = identity.verify(installed, resources.environment())
    approved = read_json(attempt/'verified-resources.json')
    current = resources.discover()
    require(current['job_memory_ceiling'] >= approved['job_memory_ceiling'],
            'available memory decreased; prepare a new attempt with the current budget')
    return plan, paths


def verify_circuit_result(attempt):
    result = attempt/'result'
    status = read_json(result/'status.json')
    require(status['status'] in ('Complete', 'CompletedWithWarnings'), 'calculation did not complete')
    manifest = read_json(result/'job_manifest.json')
    require(manifest['schema'] == 'sam.job_manifest.v1' and manifest['logical_size'] == 8,
            'result manifest does not describe the eight-rank job')
    require((result/'SUCCESS').read_text().strip() == sha256(result/'job_manifest.json'),
            'result success receipt is absent or detached')
    require(manifest['status'] == status['status'], 'result status and manifest differ')
    for name, key in (('input_job.json', 'job_input_sha256'),
                      ('stage6/bundle_manifest.json', 'stage6_bundle_manifest_sha256')):
        require(sha256(result/name) == manifest[key], 'result manifest digest mismatch: '+name)
    if manifest.get('measurement_manifest_sha256') is not None:
        require(sha256(result/'measurement/measurement_manifest.json') ==
                manifest['measurement_manifest_sha256'], 'inline measurement manifest mismatch')
    return status['status']


def worker(attempt):
    attempt = Path(attempt).resolve(strict=True)
    start = time.monotonic()
    try:
        plan, paths = verify_prepared(attempt)
        write_status(attempt, 'RUNNING', pid=os.getpid(), process_start=process_start(os.getpid()), kind=plan['kind'])
        env = resources.environment()
        launcher = [paths['mpi_launcher'], '--host', 'localhost:8', '--map-by', 'core', '--bind-to', 'core', '-np', '8']
        if plan['kind'] == 'measurement':
            from .measurement import run
            run(attempt, launcher, env)
            outcome = 'Complete'
        elif plan['kind'] == 'swap':
            from .swap import run
            outcome = run(attempt, paths, launcher, env)
        else:
            native = plan['schema'] == 'sam.x86.launch.v2'
            job_path = attempt/('launch.json.job.json' if native else 'job.json')
            command = launcher+[paths['circuit_binary'], 'run', '--plan' if native else '--job',
                                str(attempt/'launch.json' if native else job_path),
                                '--thread-api', 'openblas']
            job = read_json(job_path)
            if job['execution'].get('performance_profile', {}).get('enabled', False):
                command.extend(['--performance-profile-root', str(attempt/'profile')])
                (attempt/'live').mkdir()
                env['SAM_LIVE_PROBE_ROOT'] = str(attempt/'live')
            with (attempt/'calculation.log').open('x') as log:
                result = subprocess.run(command, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            require(result.returncode == 0, 'calculation exited '+str(result.returncode)+'; inspect calculation.log')
            outcome = verify_circuit_result(attempt)
        write_status(attempt, 'COMPLETE', scientific_status=outcome,
                     elapsed_seconds=time.monotonic()-start, memory_peak_status='NOT_VERIFIED')
        return 0
    except Exception as error:
        write_status(attempt, 'FAILED', message=str(error), elapsed_seconds=time.monotonic()-start)
        print(str(error), file=sys.stderr)
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--params', type=Path)
    mode.add_argument('--run-prepared', type=Path)
    mode.add_argument('--status', type=Path)
    mode.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--installation', type=Path,
        default=Path(os.environ.get('SAM_X86_INSTALLATION', Path.home()/'.local/opt/sam-x86/installation.json')))
    parser.add_argument('--state-root', type=Path, default=Path.home()/'sam-x86-runs')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--foreground', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.status:
            print(json.dumps(status(args.status), indent=2)); return 0
        if args.worker:
            return worker(args.worker)
        attempt = prepare(args.params, args.installation, args.state_root) if args.params else args.run_prepared.resolve()
        print('Attempt: '+str(attempt), flush=True)
        if args.prepare_only:
            return 0
        require(read_json(attempt/'status.json')['status'] == 'PREPARED',
                'this attempt has already started; submit the params again for a fresh run')
        verify_prepared(attempt)
        if args.foreground:
            return worker(attempt)
        with (attempt/'worker.log').open('x') as log:
            child = subprocess.Popen([sys.executable, '-B', '-m', 'sam_x86', '--worker', str(attempt)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, env=resources.environment())
        write_json(attempt/'process.json', dict(worker_pid=child.pid))
        print('Submitted locally; status: '+str(attempt/'status.json'))
        return 0
    except Exception as error:
        print('x86 submission failed: '+str(error), file=sys.stderr)
        return 1

"""Immutable Donau entrypoint around the original, hash-verified SAM campaign.

Transport and scheduler resources use the accepted native probe. A separately
verified entry repair preserves canonical qualification bytes; numerical checks remain.
Preparation on login nodes performs file operations only; execution needs dsub.
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import socket
import sys
import uuid

HERE = Path(__file__).resolve().parent
SOURCES = ('driver.py', 'native_site.py', 'run.sh', 'entry_repair.py', 'campaign_overlay.py', 'execution_overlay.py')
PROBE_SHA256 = '93bda39b2d606c7614956bbb78c6c5f90d0916f592c5948b42bf04ab11222c73'
POINTS = ('exact15', 'profile21')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    with Path(path).open('rb') as stream:
        data = stream.read((16 << 20) + 1)
    if len(data) > 16 << 20:
        raise ValueError('JSON exceeds bound: ' + str(path))
    return json.loads(data)


def write(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def dependencies(root, accepted):
    """Recheck the old SAM closure and completed probe without executing either."""
    if sha(accepted.parent / 'probe.py') != PROBE_SHA256:
        raise ValueError('requires the qualified 83cbe9c56a94 probe implementation')
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(accepted.parent))
    campaign = importlib.import_module('sam_lingsheng.validation.campaign')
    probe = importlib.import_module('probe')
    if campaign.ROOT != root or Path(probe.__file__).resolve().parent != accepted.parent:
        raise ValueError('imported package differs from the requested dependency')
    campaign.verify_build(root)
    probe.verify_receipt(root, accepted, source_root=accepted.parent)
    result = read(accepted / 'result.json')
    placement = read(accepted / 'placement.json')
    native = read(accepted / 'native-launch-environment.json')
    if (result.get('status') != 'passed' or result.get('native_component') != 'donau'
            or result.get('world_ranks') != 8 or result.get('threads') != 4
            or len(result.get('nodes', [])) != 4
            or result['nodes'] != placement['hosts']
            or len(placement['assignments']) != 8
            or native.get('OMPI_MCA_plm') != 'donau'
            or native.get('OMPI_MCA_plm_donau_args') != '-N 4'):
        raise ValueError('accepted native probe does not qualify this four-node validation')
    probe.verify_reports(accepted / 'ranks', placement['assignments'], 4,
                         (accepted / 'challenge.txt').read_text().strip())
    import entry_repair
    repair = repair_root()
    repaired = entry_repair.verify_binaries(root, repair)
    paths = [root / 'package-manifest.json', root / 'build-receipt.json']
    paths += [repair / 'repair-receipt.json', *repaired.values()]
    if (HERE / 'repair-root.txt').is_file():
        paths.append(HERE / 'repair-root.txt')
    paths += [accepted / name for name in ('build.json', 'result.json', 'placement.json',
                                            'native-launch-environment.json', 'challenge.txt')]
    paths += [accepted / 'ranks' / ('rank-%d.json' % rank) for rank in range(8)]
    return {str(path): sha(path) for path in paths}


def memory_contract(point):
    """Use the original per-replica request, not host free memory, as the budget."""
    from sam_lingsheng.validation.deployment import deployment
    budget = deployment(point)['budget']
    replica = budget['rank_memory_bytes']
    node = budget['node_memory_bytes']
    if replica <= 0 or replica % (1 << 30) or node != 2 * replica:
        raise ValueError('deployment differs from the two-replica Donau memory contract')
    return replica // (1 << 30), node


def case_job(point, attempt):
    """Pass the declared node allocation into the existing SAM job contract."""
    from sam_lingsheng.validation.deployment import case_job as original
    job = original(point, attempt)
    job['execution']['scheduler_allocation_limit_bytes'] = memory_contract(point)[1]
    return job


def qualified_deployment(point='exact15'):
    """Request empty tiles; the repaired live qualifier must prove this capability."""
    from sam_lingsheng.validation.deployment import deployment
    result = deployment(point)
    result['budget']['empty_tiles_qualified'] = True
    return result


def render(attempt, request):
    from sam_lingsheng.submit import directive
    directory = directive(str(attempt))
    queue, account = directive(request['queue']), directive(request['account'])
    rank_gib, _ = memory_contract(request['point'])
    return '\n'.join([
        '#!/bin/bash', '#DSUB -n sam-donau-' + request['point'], '#DSUB --mpi hmpi',
        '#DSUB -x job', '#DSUB -q ' + queue, '#DSUB -A ' + account,
        '#DSUB -N 8', '#DSUB -nn 4', '#DSUB -rpn 2',
        '#DSUB -R "cpu=5;mem=%dG"' % rank_gib,
        '#DSUB --cwd ' + directory,
        '#DSUB -o ' + directory + '/scheduler.out.%J.log',
        '#DSUB -e ' + directory + '/scheduler.err.%J.log', 'set -euo pipefail',
        'exec bash ' + shlex.join([str(HERE / 'run.sh'), request['sam_root'],
                                  str(attempt), request['submit_path']]), ''])


def prepare(root, accepted, work, point, queue, account, submit_path):
    """Write a fresh submission; no compiler, SAM, planner or MPI invocation."""
    if point not in POINTS:
        raise ValueError('this adapter only prepares exact15 and profile21')
    evidence = dependencies(root, accepted)
    # Check pure Python loading before creating a submission or consuming nodes.
    # No planning, compiler, executable, MPI, or numerical function is invoked.
    install_adapter(root)
    from sam_lingsheng.submit import directive
    directive(queue)
    directive(account)
    _, node_limit = memory_contract(point)
    attempt = (work / point / uuid.uuid4().hex).resolve()
    attempt.mkdir(parents=True)
    request = dict(schema='sam.donau-validation-request.v2', point=point,
                   sam_root=str(root), accepted_probe=str(accepted), queue=queue,
                   account=account, submit_path=submit_path,
                   scheduler_allocation_limit_bytes=node_limit, timeout_seconds=None)
    write(attempt / 'request.json', request)
    with (attempt / 'submit.sh').open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(render(attempt, request))
    write(attempt / 'adapter-receipt.json', dict(schema='sam.donau-validation-adapter.v1',
        adapter_root=str(HERE), dependencies=evidence,
        sources={name: sha(HERE / name) for name in SOURCES},
        inputs={name: sha(attempt / name) for name in ('request.json', 'submit.sh')}))
    return attempt


def verify(attempt):
    receipt = read(attempt / 'adapter-receipt.json')
    if (receipt.get('schema') != 'sam.donau-validation-adapter.v1'
            or receipt.get('adapter_root') != str(HERE)
            or set(receipt['sources']) != set(SOURCES)
            or set(receipt['inputs']) != {'request.json', 'submit.sh'}):
        raise ValueError('incomplete or different adapter identity')
    for base, identities in ((HERE, receipt['sources']), (attempt, receipt['inputs'])):
        for name, digest in identities.items():
            if sha(base / name) != digest:
                raise ValueError('adapter input changed: ' + str(base / name))
    request = read(attempt / 'request.json')
    if request.get('schema') != 'sam.donau-validation-request.v2' or request.get('point') not in POINTS:
        raise ValueError('invalid validation request')
    current = dependencies(Path(request['sam_root']), Path(request['accepted_probe']))
    if current != receipt['dependencies']:
        raise ValueError('accepted dependency evidence changed since preparation')
    if (request.get('scheduler_allocation_limit_bytes') != memory_contract(request['point'])[1]
            or (attempt / 'submit.sh').read_text() != render(attempt, request)):
        raise ValueError('submission differs from the declared memory contract')
    return request


def submit(attempt):
    request = verify(attempt)
    from execution_overlay import run_step
    # Claim before dsub; a lost response must not cause duplicate allocations.
    write(attempt / 'submission-started.json', {})
    result = run_step(attempt, 'submission', ['dsub', '-s', str(attempt / 'submit.sh')],
                      None, cwd=Path(request['sam_root']))
    if result['status'] != 'passed':
        raise RuntimeError('submission failed or uncertain; inspect submission.log and scheduler before any retry')
    print((attempt / 'submission.log').read_text())


def repair_root():
    """Resolve the explicitly accepted build; its pointer is frozen with each job."""
    pointer = HERE / 'repair-root.txt'
    if not pointer.exists():
        return HERE
    root = Path(pointer.read_text().strip())
    if not root.is_absolute():
        raise ValueError('accepted repair root must be an absolute path')
    return root.resolve()


def reuse_repair(root, accepted):
    """Bind an existing identical entry build without recompiling or modifying it."""
    import entry_repair
    if entry_repair.input_hashes(HERE) != entry_repair.input_hashes(accepted):
        raise ValueError('accepted repair sources differ from this delivery')
    binary = entry_repair.verify(root, accepted)
    with (HERE / 'repair-root.txt').open('x', encoding='utf-8') as stream:
        stream.write(str(accepted) + '\n')
    print('Reusing verified entry binary (no compilation): ' + str(binary))


def install_adapter(root):
    import entry_repair
    import native_site
    import execution_overlay
    binaries = entry_repair.verify_binaries(root, repair_root())
    spec = importlib.util.spec_from_file_location(
        'sam_lingsheng.validation.campaign_overlay', HERE / 'campaign_overlay.py')
    campaign = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(campaign)
    campaign.ROOT = root
    campaign.time_limit = lambda seconds: None
    campaign.run_step = execution_overlay.run_step
    campaign.sam_binary = lambda source_root: binaries[entry_repair.BINARY]
    campaign.qualifier_binary = lambda source_root: binaries[entry_repair.QUALIFIER]
    campaign.deployment = qualified_deployment
    # Keep the accepted package immutable; bind the new executable at every use.
    campaign.prepare_site = native_site.prepare
    campaign.case_job = case_job
    campaign.render_script = lambda *args: (
        '#!/bin/bash\nprintf "Prepared inside an existing Donau job; do not resubmit.\\n" >&2\nexit 1\n')
    return campaign


def record_allocation(attempt, request):
    """Bind the declared quota to the current, uniform Donau allocation.

    CCS_ALLOC_FILE contains host/CPU/replica counts, not memory. Keep the memory
    provenance explicit: it is the frozen dsub request, never a cgroup reading.
    """
    from sam_lingsheng.launcher import parse_allocated_hosts, read_bounded
    text = read_bounded(os.environ['CCS_ALLOC_FILE'])
    rows = [line.split() for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith('#')]
    hosts = parse_allocated_hosts(text, 4)
    if len(rows) != 4 or any(len(row) != 3 or row[1:] != ['10', '2'] for row in rows):
        raise ValueError('allocation must contain four nodes, each with 10 CPUs and 2 replicas')
    with (attempt / 'allocation.txt').open('x', encoding='utf-8') as stream:
        stream.write(text)
    write(attempt / 'memory-contract.json', dict(
        schema='sam.donau-memory-contract.v1', ccs_job_id=os.environ['CCS_JOB_ID'],
        source='frozen-dsub-resource-request', hosts=hosts, replicas_per_node=2,
        requested_bytes_per_replica=memory_contract(request['point'])[0] << 30,
        scheduler_allocation_limit_bytes=request['scheduler_allocation_limit_bytes'],
        submit_sha256=sha(attempt / 'submit.sh'), allocation_sha256=sha(attempt / 'allocation.txt')))


def verify_plan_memory(child, request):
    """Reject a lost quota before running the original qualifier or SAM."""
    limit = request['scheduler_allocation_limit_bytes']
    for name in ('job.json', 'plan.json.job.json'):
        if read(child / name)['execution'].get('scheduler_allocation_limit_bytes') != limit:
            raise ValueError('node memory quota missing or changed in ' + name)
    resources = read(child / 'verified-resources.json')
    if (resources['request']['budget']['node_memory_bytes'] != limit
            or resources['ranks_per_node'] != 2
            or not 0 < resources['rank_memory_ceiling'] <= limit // 2):
        raise ValueError('planned resources differ from the submitted memory contract')


def run(attempt):
    write(attempt / 'started.json', dict(ccs_job_id=os.environ.get('CCS_JOB_ID')))
    result = dict(schema='sam.donau-validation-result.v1', status='failed')
    try:
        if (not os.environ.get('CCS_JOB_ID') or not os.environ.get('CCS_ALLOC_FILE')
                or socket.gethostname().split('.')[0].startswith('login')):
            raise ValueError('SAM planning and tests require a compute-node Donau allocation')
        request = verify(attempt)
        result['point'] = request['point']
        record_allocation(attempt, request)
        campaign = install_adapter(Path(request['sam_root']))
        child = campaign.prepare_point(Path(request['sam_root']), attempt / 'campaign',
            request['point'], request['queue'], request['account'])
        with (attempt / 'campaign-attempt.txt').open('x', encoding='utf-8') as stream:
            stream.write(str(child) + '\n')
        verify_plan_memory(child, request)
        # Every SAM rank checks this shared root before MPI initialization.
        # Require a fresh directory so an earlier attempt's evidence is retained.
        (child / 'profile').mkdir()
        (child / 'qualify-progress').mkdir()
        code = campaign.run_attempt(child)
        inner = read(child / 'result.json')
        result.update(inner)
        expected = ('approximation_measured' if campaign.approximation_comparison(request['point'])
                    else 'independent_reference_pass')
        if code != 0 or inner.get('status') != 'passed' or inner.get('numerical_status') != expected:
            raise RuntimeError('campaign failed: ' + str(inner.get('error', 'missing numerical acceptance'))
                               + '; inspect ' + str(child))
        result.update(adapter_schema='sam.donau-validation-result.v1', campaign_attempt=str(child),
                      native_component='donau', ccs_job_id=os.environ['CCS_JOB_ID'],
                      adapter_receipt_sha256=sha(attempt / 'adapter-receipt.json'))
    except Exception as error:
        result['status'] = 'failed'
        result['error'] = str(error)
    write(attempt / 'result.json', result)
    print(json.dumps(result, indent=2))
    return 0 if result['status'] == 'passed' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    reuse = sub.add_parser('reuse-repair')
    reuse.add_argument('--sam-root', type=Path, required=True)
    reuse.add_argument('--repair-root', type=Path, required=True)
    create = sub.add_parser('prepare')
    create.add_argument('--sam-root', type=Path, required=True)
    create.add_argument('--accepted-probe', type=Path, required=True)
    create.add_argument('--work-root', type=Path, required=True)
    create.add_argument('--point', choices=POINTS, required=True)
    create.add_argument('--queue', default='q_shanghanshu')
    create.add_argument('--account', default='common')
    create.add_argument('--submit-path', default=os.environ.get('PATH', ''))
    for name in ('verify', 'submit', 'run'):
        sub.add_parser(name).add_argument('--attempt', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'reuse-repair':
        reuse_repair(args.sam_root.resolve(), args.repair_root.resolve())
    elif args.command == 'prepare':
        print(prepare(args.sam_root.resolve(), args.accepted_probe.resolve(), args.work_root.resolve(),
                      args.point, args.queue, args.account, args.submit_path))
    elif args.command == 'verify':
        verify(args.attempt.resolve())
        print('File verification passed; no SAM or MPI execution.')
    elif args.command == 'submit':
        submit(args.attempt.resolve())
    else:
        return run(args.attempt.resolve())
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as error:
        print('Donau validation: ' + str(error), file=sys.stderr)
        sys.exit(1)

#!/usr/bin/env python3
"""Bind a frozen SAM plan to this Donau allocation and invoke qualified HMPI.

Reuse SAM's thread-plan parser and physical CPU rankfile writer. Runtime platform
qualification remains mandatory; parsing an affinity plan is not qualification.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sam_lingsheng.submit import MAXIMUM_JSON_BYTES, positive
from tools.lingsheng_probe.lib.thread_launch import (
    build_environment, build_rankfile, parse_launch_plan, require_rank_count)

HMPI_PREFIX = '/work_ssd/software/HPCKit/26.0.RC1/hmpi/bisheng/release/hmpi'
HMPI_SHA256 = 'd07534c2f70e87cfbfd114461fb478f5e0aa6caf526af4544ba06a2347610cf9'
EXPORT_NAMES = ('PATH', 'LD_LIBRARY_PATH', 'OPAL_PREFIX', 'HPCKIT_ROOT', 'KML_ROOT',
    'OMP_NUM_THREADS', 'BLAS_NUM_THREADS', 'OMP_DYNAMIC', 'OMP_PROC_BIND',
    'OMP_PLACES', 'OMP_MAX_ACTIVE_LEVELS', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'KML_BLAS_NUM_THREADS', 'KML_BLAS_THREAD_TYPE', 'CCS_JOB_ID',
    'SAM_ZN_SVD_ROW_CACHE', 'SAM_ZN_SPLIT_FROM_GROUP', 'SAM_ZN_SECTOR_GRID',
    'SAM_ZN_SECTOR_GRID_MAX_BYTES', 'SAM_ZN_PARTIAL_SVD', 'SAM_ZN_SECTOR_GROUPS')


def regular_file(value, executable=False):
    path = Path(value)
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise ValueError(f'expected an absolute regular file: {path}')
    if executable and not os.access(path, os.X_OK):
        raise ValueError(f'file is not executable: {path}')
    return path


def read_bounded(path):
    with regular_file(path).open('rb') as stream:
        data = stream.read(MAXIMUM_JSON_BYTES + 1)
    if len(data) > MAXIMUM_JSON_BYTES:
        raise ValueError('launch metadata exceeds size limit')
    return data.decode('utf-8')


def option(argv, name):
    indices = [i for i, value in enumerate(argv) if value == name]
    if len(indices) != 1 or indices[0] + 1 >= len(argv):
        raise ValueError(f'expected exactly one {name}')
    return argv[indices[0] + 1]


def parse_allocated_hosts(document, count):
    """Use CCS first-field host identity in allocation order, as accepted jobs do."""
    hosts = []
    for line in document.splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        host = line.split()[0]
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', host):
            raise ValueError('invalid allocation hostname')
        if host not in hosts:
            hosts.append(host)
    if len(hosts) != count:
        raise ValueError('current allocation node count differs from frozen plan')
    return hosts


def verify_resources(binary, plan):
    result = subprocess.run([str(binary), 'verify-plan', '--plan', str(plan)],
                            check=True, capture_output=True, text=True, timeout=30)
    if len(result.stdout.encode('utf-8')) > MAXIMUM_JSON_BYTES:
        raise ValueError('verified plan output exceeds size limit')
    return json.loads(result.stdout)


def prepare_launch(argv, inherited):
    """Validate inputs, retain a fresh placement receipt, and return an argv vector."""
    if len(argv) < 2 or argv[1] != 'run':
        raise ValueError('launcher requires sam.out run arguments')
    binary = regular_file(argv[0], executable=True)
    plan_path = regular_file(option(argv, '--plan'))
    if str(plan_path) != inherited.get('SAM_LINGSHENG_PLAN'):
        raise ValueError('payload plan differs from submission plan')
    resources = verify_resources(binary, plan_path)
    cpus = resources['threads_per_rank'] + resources['request']['budget']['auxiliary_threads']
    requirements = dict(REQUIRED_NODES=resources['required_nodes'],
        WORLD_RANKS=resources['world_ranks'], RANKS_PER_NODE=resources['ranks_per_node'],
        THREADS_PER_RANK=resources['threads_per_rank'], CPUS_PER_RANK=cpus)
    for key, expected in requirements.items():
        positive(expected, key)
        if inherited.get('SAM_LINGSHENG_' + key) != str(expected):
            raise ValueError(f'submission {key} differs from verified resource plan')
    if resources['world_ranks'] != resources['required_nodes'] * resources['ranks_per_node']:
        raise ValueError('nonuniform verified MPI pool')
    if not inherited.get('CCS_JOB_ID'):
        raise ValueError('launch requires a current Donau job')
    hosts = parse_allocated_hosts(read_bounded(inherited.get('CCS_ALLOC_FILE', '')),
                                  resources['required_nodes'])
    thread = parse_launch_plan(read_bounded(option(argv, '--thread-launch-plan')))
    if thread.schema == 'sam.thread-launch-plan.v2':
        raise ValueError('thread plan v2 is not execution authority')
    require_rank_count(thread, resources['world_ranks'])
    if thread.budget['blas_threads'] != resources['threads_per_rank']:
        raise ValueError('thread plan differs from frozen T')
    for rank, assignment in enumerate(thread.assignments):
        if (assignment.scheduler_node_index != rank // resources['ranks_per_node'] or
                assignment.local_rank != rank % resources['ranks_per_node'] or
                len(assignment.cpu_ids) != cpus):
            raise ValueError('thread placement differs from reserved MPI pool')
    prefix = Path(inherited.get('SAM_HMPI_PREFIX', HMPI_PREFIX)).resolve()
    if inherited.get('OPAL_PREFIX') != str(prefix):
        raise ValueError('loaded HMPI prefix differs from deployment identity')
    mpi = regular_file((prefix / 'bin/mpirun').resolve(), executable=True)
    if mpi.parent != prefix / 'bin':
        raise ValueError('HMPI executable escapes its prefix')
    expected_sha = inherited.get('SAM_HMPI_LAUNCHER_SHA256', HMPI_SHA256)
    if not re.fullmatch(r'[0-9a-f]{64}', expected_sha):
        raise ValueError('invalid configured HMPI executable digest')
    with mpi.open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected_sha:
        raise ValueError('HMPI executable digest differs from verified installation')
    ssh = regular_file(inherited.get('PROBE_SSH_WRAPPER', '/usr/bin/ssh'), executable=True)
    environment = build_environment(inherited, thread)
    # KML observes BLAS_NUM_THREADS ahead of OMP_NUM_THREADS on this platform.
    for name in ('BLAS_NUM_THREADS', 'KML_BLAS_NUM_THREADS'):
        environment[name] = str(resources['threads_per_rank'])
    for name in ('KML_BLAS_USE_HBM', 'KML_BLAS_NOT_USE_HBM'):
        environment.pop(name, None)
    receipt = Path(tempfile.mkdtemp(prefix=plan_path.name + '.launch-', dir=plan_path.parent))
    rankfile = receipt / 'rankfile'
    rankfile.write_text(build_rankfile(thread, hosts), encoding='utf-8')
    exports = []
    for name in EXPORT_NAMES:
        if name in environment:
            exports.extend(['-x', name])
    command = [str(mpi), '--prefix', str(prefix), '--mca', 'plm_rsh_agent', str(ssh),
        *exports, '-x', 'UCX_TLS=self,rc,sm', '-x', 'UCX_RC_VERBS_ROCE_LOCAL_SUBNET=y',
        '-x', 'UCX_UD_VERBS_ROCE_LOCAL_SUBNET=y',
        '--mca', 'rmaps_rank_file_physical', 'true', '--rankfile', str(rankfile),
        '-n', str(resources['world_ranks']), '/usr/bin/env',
        '-u', 'KML_BLAS_USE_HBM', '-u', 'KML_BLAS_NOT_USE_HBM', *argv]
    (receipt / 'launch.json').write_text(json.dumps({
        'schema': 'sam.lingsheng.launch-receipt.v1', 'ccs_job_id': inherited['CCS_JOB_ID'],
        'plan': str(plan_path), 'hosts': hosts, 'hmpi_sha256': expected_sha,
        'affinity_layout_sha256': thread.affinity_layout_sha256,
        'rankfile_sha256': hashlib.sha256(rankfile.read_bytes()).hexdigest(),
        'argv': command}, indent=2) + '\n', encoding='utf-8')
    return command, environment, receipt


def main():
    try:
        command, environment, receipt = prepare_launch(sys.argv[1:], os.environ)
        print(f'LingSheng launch receipt: {receipt}', flush=True)
        os.execve(command[0], command, environment)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f'sam-lingsheng launcher: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())

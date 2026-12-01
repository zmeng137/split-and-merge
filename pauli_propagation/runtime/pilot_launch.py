"""Run each Donau MPI subset from its own verified head node."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sys


SCHEMA = 'sam.mpo.donau_hnp.v1'
DIAGNOSTIC_TAIL_BYTES = 128 << 10


def diagnostic_text(folder):
    """Read bounded diagnostic tails from this case's two launch boundaries."""
    tails = []
    for name in ('native-hnp.log', 'launcher.log'):
        try:
            with (Path(folder) / name).open('rb') as stream:
                end = stream.seek(0, os.SEEK_END)
                stream.seek(max(0, end - DIAGNOSTIC_TAIL_BYTES))
                tails.append(stream.read(DIAGNOSTIC_TAIL_BYTES).decode('utf-8', errors='replace'))
        except FileNotFoundError:
            continue
    return '\n'.join(tails)


def redirect_native_output(folder):
    """Keep the HNP's descriptors in its case even when DRUN forwards output elsewhere."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0)
    fd = os.open(Path(folder) / 'native-hnp.log', flags, 0o600)
    try:
        for target in (1, 2):
            if target == fd:
                os.set_inheritable(fd, True)
            else:
                os.dup2(fd, target, inheritable=True)
    finally:
        if fd not in (1, 2):
            os.close(fd)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, record):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')


def team_snapshot(raw, hosts, rows):
    candidates, comments = {}, []
    for line in raw.splitlines(keepends=True):
        fields = line.split()
        if fields and not fields[0].startswith(b'#'):
            candidates[fields[0].decode('utf-8')] = line
        else:
            comments.append(line)
    selected = b''.join(line if line.endswith(b'\n') else line + b'\n'
                        for line in [*comments, *(candidates[host] for host in hosts)])
    if not selected or set(candidates) != set(rows):
        raise ValueError('private MPI allocation differs from the checked scheduler rows')
    return selected


def prepare_launch(root, folder, binary, args, hosts, rpn, threads, env, placement):
    """Keep whole-allocation HMPI direct and isolate every subset launch.

    Outer DRUN receives the unchanged full-allocation environment. The pinned
    proxy validates its actual leader, then sets the private allocation for MPI.
    """
    from build_incremental import DRUN, RPN
    from performance_rank_entry_ab import allocation_rows
    from qualification_support import host_identity, mpi_command

    root, folder = Path(root).resolve(), Path(folder).resolve()
    hosts = list(hosts)
    head, job = host_identity(), env['CCS_JOB_ID']
    original = root / 'allocation-original.txt'
    if Path(env['CCS_ALLOC_FILE']).resolve() != original or not folder.is_relative_to(root):
        raise ValueError('MPI launch must use this attempt and its original checked allocation')
    raw = original.read_bytes()
    rows = allocation_rows(raw.decode('utf-8'))
    if (not hosts or len(set(hosts)) != len(hosts) or head not in placement or set(rows) != set(placement) or
            any(not re.fullmatch(r'[A-Za-z0-9_.-]+', host) or host not in rows for host in hosts) or
            type(rpn) is not int or type(threads) is not int or rpn < 1 or threads < 1):
        raise ValueError('invalid pilot MPI team or allocation')
    if any(placement[h]['host'] != h or str(placement[h]['job']) != job or rows[h]['slots'] != RPN or
           rows[h]['cpus'] < placement[h]['cpu_budget'] or rpn > rows[h]['slots'] or
           rpn * threads > placement[h]['cpu_budget'] for h in hosts):
        raise ValueError('pilot MPI team exceeds admitted host CPU or scheduler slots')

    subset = set(hosts) != set(rows)
    mpi_env = dict(env)
    if subset:
        private = folder / 'allocation-mpi.txt'
        private_raw = team_snapshot(raw, hosts, rows)
        check = allocation_rows(private_raw.decode('utf-8'))
        if list(check) != hosts or check != {host: rows[host] for host in hosts}:
            raise ValueError('private MPI allocation host order or resource counts differ')
        with private.open('xb') as stream:
            stream.write(private_raw)
        mpi_env['CCS_ALLOC_FILE'] = str(private)
    command, keys = mpi_command(root, folder, root / 'allocation.json', binary,
                                args, hosts, rpn, threads, mpi_env)
    mpi_settings = {name: mpi_env[name] for name in keys}
    receipt = dict(mode='DIRECT' if not subset else 'DRUN_TEAM_HNP', hosts=hosts, ranks_per_node=rpn,
                   threads=threads, executable_sha256=binary['sha256'], environment=mpi_settings,
                   original_allocation_sha256=digest(raw), hnp=head if not subset else hosts[0])
    argv = command
    if subset:
        # Match the private-allocation adapter used in the shape/resource launcher.
        command[1:1] = ['--mca', 'routed', 'direct']
        scope = folder / 'hnp-scope.json'
        private_sha = digest(private_raw)
        write_json(scope, dict(schema=SCHEMA, head=hosts[0], job=job, argv=command,
                               environment=mpi_settings, allocation_sha256=private_sha,
                               original_allocation=str(original), original_allocation_sha256=digest(raw)))
        scope_sha = digest(scope.read_bytes())
        argv = [DRUN, '-N', '1', '-nn', '1', '-rpn', '1', '-nl', hosts[0], sys.executable, '-I', '-B',
                str(root / 'pilot_launch.py'), '--exec', str(scope), scope_sha]
        receipt.update(allocation_sha256=private_sha, hnp_scope_sha256=scope_sha)
    write_json(folder / 'command.json', dict(receipt, command=argv, mpi_command=command))
    return dict(argv=argv, env=env)


def exec_hnp(scope_path, expected_sha256):
    raw = scope_path.read_bytes()
    if digest(raw) != expected_sha256:
        raise ValueError('MPI HNP scope SHA-256 differs')
    scope = json.loads(raw)
    head, job = socket.gethostname().split('.')[0], os.environ.get('CCS_JOB_ID')
    settings = scope['environment']
    if scope['schema'] != SCHEMA or scope['head'] != head or scope['job'] != job or settings['CCS_JOB_ID'] != job:
        raise ValueError('DRUN MPI HNP host/job differs from the prepared launch')
    original, private = Path(scope['original_allocation']), Path(settings['CCS_ALLOC_FILE'])
    if (private != scope_path.parent / 'allocation-mpi.txt' or digest(private.read_bytes()) != scope['allocation_sha256'] or
            digest(original.read_bytes()) != scope['original_allocation_sha256']):
        raise ValueError('MPI HNP allocation snapshot differs')
    command = scope['argv']
    if command[0] != settings['OPAL_PREFIX'] + '/bin/mpirun':
        raise ValueError('MPI HNP launcher differs from the selected provider')
    write_json(scope_path.parent / 'hnp.json', dict(schema=SCHEMA, host=head, job=job, pid=os.getpid(),
               hnp_scope_sha256=expected_sha256, allocation_sha256=scope['allocation_sha256']))
    # Scheduler-created CCS metadata must reach MPI. Remove inherited runtime
    # settings that were screened by clean_environment before the outer launch.
    runtime_prefixes = ('SAM_', 'OMP_', 'KML_', 'MKL_', 'BLAS_', 'OPENBLAS_', 'KMP_', 'GOMP_', 'UCX_', 'OMPI_')
    child_env = {name: value for name, value in os.environ.items() if not name.startswith(runtime_prefixes)
                 and name not in ('LD_PRELOAD', 'LD_AUDIT', 'PYTHONPATH', 'PYTHONHOME', 'PYTHONOPTIMIZE')}
    child_env.update(settings)
    # Replacing this process lets DRUN retain ownership of the actual MPI HNP.
    redirect_native_output(scope_path.parent)
    os.execve(command[0], command, child_env)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exec', nargs=2, required=True, metavar=('SCOPE_JSON', 'SHA256'))
    args = parser.parse_args()
    exec_hnp(Path(args.exec[0]), args.exec[1])

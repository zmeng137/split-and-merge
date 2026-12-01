import hashlib
import json
import os
import pathlib
import subprocess
import time

home = pathlib.Path.home() / 'mzn'
root = home / 'runs/SAM-qr-mpi-20261113'
jobs = home / 'jobs/SAM/SAM-qr-mpi-20261113'
old = home / 'runs/SAM-subspace-20261112/detail-v2'
build = json.loads((root / 'build-commands.json').read_text())
for i, command in enumerate(build['commands']):
    print('BUILD', i, flush=True)
    with (root / ('build-%d.log' % i)).open('w') as log:
        subprocess.run(command, cwd=build['cwd'], stdout=log, stderr=subprocess.STDOUT, check=True)
binary = root / 'sam-profile.out'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
identity = dict(executable_sha256=sha(binary), job=os.environ.get('CCS_JOB_ID'),
                allocation=pathlib.Path(os.environ['CCS_ALLOC_FILE']).read_text())
(root / 'build-identity.json').write_text(json.dumps(identity, indent=2) + '\n')
with (root / 'ldd.txt').open('w') as log:
    subprocess.run(['ldd', str(binary)], stdout=log, check=True)
symbols = subprocess.check_output(['nm', '-D', str(binary)], text=True)
for name in ('__wrap_pzgeqrf_', '__wrap_pzungqr_', '__wrap_pzgemr2d_', 'MPI_Allreduce', 'MPI_Recv'):
    assert any(line.endswith(' ' + name) for line in symbols.splitlines()), name
(root / 'exported-symbols.txt').write_text(symbols)
cases = []
for label, ranks, profile, reference in [
        ('smoke-7x4-r32', 32, True, old / 'smoke-7x4-r32'),
        ('7x6-r32-off', 32, False, old / '7x6-r32-baseline'),
        ('7x6-r32-on', 32, True, root / '7x6-r32-off'),
        ('7x6-r16-on', 16, True, root / '7x6-r32-off')]:
    case = root / label
    case.mkdir()
    config = json.loads((reference / 'config.json').read_text())
    if ranks == 16:
        config = json.loads((old / '7x6-r16-on/config.json').read_text())
    config['output_root'] = str(case / 'result')
    (case / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    env = os.environ.copy()
    env.pop('SAM_SUBSPACE_PROFILE_ROOT', None)
    if profile:
        (case / 'profile').mkdir()
        env['SAM_SUBSPACE_PROFILE_ROOT'] = str(case / 'profile')
    command = ['timeout', '2400', 'mpirun', '-np', str(ranks), '--map-by', 'core', '--bind-to', 'core',
               str(binary), 'zn-swap-run', '--config', str(case / 'config.json')]
    print('START', label, flush=True)
    started = time.monotonic()
    with (case / 'runtime.log').open('w') as log:
        rc = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    (case / 'launch.json').write_text(json.dumps(dict(command=command, exit_code=rc, seconds=time.monotonic()-started)))
    assert rc == 0, (label, rc)
    acceptance = json.loads((case / 'result/acceptance.json').read_text())
    assert acceptance['runtime_completed'] and acceptance['final_state_exported']
    assert acceptance['actual_executable_sha256'] == identity['executable_sha256']
    read_rows = lambda p: [json.loads(line) for line in p.read_text().splitlines()]
    moments = read_rows(case / 'result/moments.jsonl')
    before = read_rows(reference / 'result/moments.jsonl')
    assert len(moments) == len(before)
    delta = max(abs(a[k]-b[k]) for a, b in zip(moments, before) for k in ('norm2', 'mz', 'mz2'))
    assert delta < 1e-8, (label, delta)
    splits = read_rows(case / 'result/rank-000000/splits.jsonl')
    old_splits = read_rows(reference / 'result/rank-000000/splits.jsonl')
    assert [sum(x['retained_by_charge']) for x in splits] == [sum(x['retained_by_charge']) for x in old_splits]
    assert [x['partial_fallback_reason'] for x in splits] == [x['partial_fallback_reason'] for x in old_splits]
    if profile:
        with (case / 'analysis.log').open('w') as log:
            subprocess.run(['python3', str(jobs / 'analyze.py'), str(case), '--output', str(case / 'qr-summary.json')], stdout=log, check=True)
    cases.append(dict(label=label, ranks=ranks, profile=profile, runtime=acceptance['maximum_member_runtime_seconds'],
                      maximum_moment_delta=delta, reference=str(reference),
                      per_charge_ranks_identical=[x['retained_by_charge'] for x in splits] == [x['retained_by_charge'] for x in old_splits]))
    (root / 'progress.json').write_text(json.dumps(cases, indent=2) + '\n')
    print('DONE', cases[-1], flush=True)
print('STUDY_COMPLETE', flush=True)

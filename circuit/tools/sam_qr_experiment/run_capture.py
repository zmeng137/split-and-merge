import hashlib
import json
import os
import pathlib
import subprocess

home = pathlib.Path.home() / 'mzn'
root = home / 'runs/SAM-qr-experiment-20261113'
build = json.loads((root / 'capture-build.json').read_text())
for i, command in enumerate(build['commands']):
    print('BUILD', i, flush=True)
    with (root / ('capture-build-%d.log' % i)).open('w') as log:
        subprocess.run(command, cwd=build['cwd'], stdout=log, stderr=subprocess.STDOUT, check=True)
corpus = root / 'corpus'
corpus.mkdir()
case = root / 'capture-run'
case.mkdir()
reference = home / 'runs/SAM-qr-mpi-20261113/7x6-r32-off'
config = json.loads((reference / 'config.json').read_text())
config['output_root'] = str(case / 'result')
(case / 'config.json').write_text(json.dumps(config, indent=2)+'\n')
env = os.environ.copy()
env.pop('SAM_SUBSPACE_PROFILE_ROOT', None)
env['SAM_QR_CAPTURE_ROOT'] = str(corpus)
binary = root / 'sam-profile.out'
sha = hashlib.sha256(binary.read_bytes()).hexdigest()
with (case / 'runtime.log').open('w') as log:
    subprocess.run(['timeout', '3000', 'mpirun', '-np', '32', '--map-by', 'core', '--bind-to', 'core',
                    str(binary), 'zn-swap-run', '--config', str(case / 'config.json')],
                   env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
read = lambda p: [json.loads(line) for line in p.read_text().splitlines()]
acceptance = json.loads((case / 'result/acceptance.json').read_text())
assert acceptance['runtime_completed'] and acceptance['final_state_exported']
assert acceptance['actual_executable_sha256'] == sha
moments, before = read(case / 'result/moments.jsonl'), read(reference / 'result/moments.jsonl')
assert len(moments) == len(before)
delta = max(abs(a[k]-b[k]) for a,b in zip(moments,before) for k in ('norm2','mz','mz2'))
assert delta < 1e-8
splits, old = read(case / 'result/rank-000000/splits.jsonl'), read(reference / 'result/rank-000000/splits.jsonl')
assert [sum(x['retained_by_charge']) for x in splits] == [sum(x['retained_by_charge']) for x in old]
assert [x['partial_fallback_reason'] for x in splits] == [x['partial_fallback_reason'] for x in old]
matrices = [json.loads(p.read_text()) for p in sorted(corpus.glob('*.json'))]
assert len(matrices) == 168 and len({x['invocation'] for x in matrices}) == 42
for x in matrices:
    p = corpus / x['file']
    assert p.stat().st_size == 16*x['rows']*x['columns']
    assert hashlib.sha256(p.read_bytes()).hexdigest() == x['sha256']
    assert x['power_step'] in (x['first_power'], x['last_power']-1)
manifest = dict(schema='sam.qr_corpus.v1', executable_sha256=sha,
                source_job=os.environ.get('CCS_JOB_ID'), allocation=pathlib.Path(os.environ['CCS_ALLOC_FILE']).read_text(),
                maximum_moment_delta=delta, matrices=matrices)
(corpus / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
print('CAPTURE_VALIDATED', len(matrices), 'observable_delta', delta, flush=True)

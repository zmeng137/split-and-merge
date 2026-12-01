"""Correctness gate, practical-input gate, then repeated same-allocation scaling."""
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
from make_controls import generate

source = pathlib.Path(__file__).resolve().parent
root = pathlib.Path.home() / 'mzn/runs/SAM-qr-experiment-20261113'
study_name = os.environ.get('SAM_QR_STUDY', 'study-v1')
assert study_name.startswith('study-') and '/' not in study_name
study = root / study_name
study.mkdir(exist_ok=False)
subprocess.run([sys.executable, str(source / 'build.py'), str(study)], check=True)
binary = study / 'qr-benchmark'
controls = study / 'controls'
generate(controls)
progress = []


def verify_manifest(path):
    data = json.loads(path.read_text())
    assert data['matrices']
    for item in data['matrices']:
        file = path.parent / item['file']
        assert file.stat().st_size == 16*item['rows']*item['columns']
        assert hashlib.sha256(file.read_bytes()).hexdigest() == item['sha256']
    return data


def run(label, manifest, ranks, repeats, warmups, gate):
    data = verify_manifest(manifest)
    output = study / (label+'.jsonl')
    command = ['timeout', '2400', 'mpirun', '-np', str(ranks), '--map-by', 'core', '--bind-to', 'core',
               str(binary), str(manifest), str(output), str(repeats), str(warmups)]
    print('START', label, flush=True)
    start = time.monotonic()
    with (study / (label+'.log')).open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == len(data['matrices'])*3*(repeats+warmups)
    known = {x['id']: x for x in data['matrices']}
    expected = {(x['id'], method, rep) for x in data['matrices'] for method in ('scalapack','mgs2','tsqr') for rep in range(-warmups,repeats)}
    assert {(x['matrix'],x['method'],x['repeat']) for x in rows} == expected
    failures = []
    for row in rows:
        assert row['ranks'] == ranks and row['input_sha256'] == known[row['matrix']]['sha256']
        assert row['seconds'] >= 0
        phases = [row[k] for k in ('to_row_seconds','core_seconds','from_row_seconds','other_seconds')]
        assert min(phases) >= -1e-8 and abs(sum(phases)-row['seconds']) < 1e-8
        if not row['validation']['passed']:
            failures.append(dict(matrix=row['matrix'], method=row['method'], status=row['status'], validation=row['validation']))
            # Zero/deficient inputs may expose an explicitly recorded MGS limitation.
            allowed = row['method']=='mgs2' and known[row['matrix']].get('expected_rank_deficient',False)
            if gate and not allowed:
                raise RuntimeError('Correctness gate failed: '+json.dumps(failures[-1]))
    progress.append(dict(label=label, ranks=ranks, repeats=repeats, warmups=warmups,
                         matrix_count=len(known), seconds=time.monotonic()-start, failures=failures,
                         manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()))
    (study / 'progress.json').write_text(json.dumps(progress, indent=2)+'\n')
    print('DONE', label, 'failures',len(failures), flush=True)


identity = dict(job=os.environ.get('CCS_JOB_ID'), allocation=pathlib.Path(os.environ['CCS_ALLOC_FILE']).read_text(),
                threads_per_rank=1, rank_order=[1,3,4,8,16,32], timings='maximum rank; same-rank component partition',
                correctness_tolerances=dict(orthogonality_frobenius=1e-10,relative_reconstruction_frobenius=1e-10,relative_spectrum_max_error=1e-10))
(study / 'study-identity.json').write_text(json.dumps(identity, indent=2)+'\n')
for ranks in (1,3,4,8,16,32):
    run('controls-r%d'%ranks, controls/'manifest.json', ranks, 1, 0, True)
corpus = root / 'corpus/manifest.json'
assert (root / 'capture.exit').read_text().strip() == '0', 'capture must validate before practical tests'
data = verify_manifest(corpus)
run('practical-correctness-r32', corpus, 32, 1, 0, False)
# Fix the timing subset by geometry/phase/early-late signature, before timing.
selected = {}
for item in data['matrices']:
    key = (item['rows'],item['columns'],item['phase'],item['power_step']==item['first_power'])
    selected.setdefault(key,item)
subset = dict(data)
subset['matrices'] = list(selected.values())
subset['selection_rule'] = 'First capture for each rows/columns/Z-or-Y/first-or-last-power signature; no selection by timing.'
subset_path = root / 'corpus/scaling-manifest.json'
subset_path.write_text(json.dumps(subset, indent=2)+'\n')
for ranks in (1,2,4,8,16,32):
    run('scaling-r%d'%ranks, subset_path, ranks, 5, 1, False)
print('SUITE_COMPLETE', flush=True)

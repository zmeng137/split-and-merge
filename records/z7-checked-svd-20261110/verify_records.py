"""Verify selected immutable HPC results without rerunning the simulation."""
import csv,datetime,hashlib,json,math,subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

publication=read(ROOT/'publication.json')
for x in publication['copied_files']:
 p=ROOT/x['path'];assert p.stat().st_size==x['bytes'] and sha(p)==x['sha256'],str(p)
# These are immutable PR33 measurements, not tests of later production changes.
# Bind them to their actual tested Git blobs instead of requiring every future
# checkout to retain PR33's no-fallback control policy.
for path,digest in publication['runtime_files'].items():
 data=subprocess.check_output(['git','-c','safe.directory='+REPO.as_posix(),'-C',str(REPO),'show',publication['tested_latest']+':'+path])
 assert hashlib.sha256(data).hexdigest()==digest,path
assert read(ROOT/'pr32-current-tree-audit.json')['status']=='PASS'
summary=read(ROOT/'validation-summary.json')
cost=0
for x in summary['costs']:
 d=ROOT/'jobs'/x['case'];j=read(d/'scheduler.json');req=read(d/'run-request.json');sub=read(d/'submission.json')
 assert str(j['jobId'])==x['job_id'] and j['state']==x['state']
 seconds=(datetime.datetime.fromisoformat(j['endTime'].replace('Z','+00:00'))-datetime.datetime.fromisoformat(j['startTime'].replace('Z','+00:00'))).total_seconds()
 assert seconds==x['wall_seconds'] and req['nodes']==x['nodes']
 assert math.isclose(x['node_hours'],seconds*req['nodes']/3600)
 assert math.isclose(x['reserved_core_hours'],x['node_hours']*sub['cpu_per_node'])
 cost+=x['node_hours']
assert math.isclose(cost,summary['total_node_hours'])

large=ROOT/'jobs/real8192-192n-v3'
x=read(large/'profile-result.json');a,b=x['cases']
assert x['status']=='PASS' and a['policy']=='checked' and b['policy']=='strict'
assert not any(a['complete']) and not a['fallback'] and all(b['complete'])
assert sum(a['kept'])==sum(b['kept'])==8192
assert b['state_distance']<=2e-5 and b['weight_relative_difference']<=1e-9
assert math.isclose(b['checked_speedup'],b['seconds']/a['seconds'])
assert read(large/'profile-launch.time')['returncode']==0

small=ROOT/'jobs/trajectory-7x4-chi512-v5'
ideal={int(x['step']):float(x['mz2']) for x in csv.DictReader((ROOT/'ideal-7x4.csv').open())}
curves={}
for label in ['legacy','relaxed']:
 d=small/('output-'+label);a=read(d/'acceptance.json');m=rows(d/'moments.jsonl');s=rows(d/'rank-000000/splits.jsonl')
 assert a['runtime_completed'] and (a['operations'],a['splits'],a['moments'])==(660,160,21)
 assert read(d/'rank-receipt-audit.json')=={'status':'PASS','ranks':112}
 assert [x['step'] for x in m]==list(range(21))
 assert all(math.isfinite(x['mz2']) and abs(x['norm2']-1)<1e-9 and 0<=x['mz2']<=1 for x in m)
 assert len(s)==160 and all(x['retained_rank']==sum(x['retained_by_charge'])<=512 for x in s)
 assert a['actual_executable_sha256']==read(small/'build-receipt.json')['binary_sha256']
 assert a['config_sha256']==sha(small/('config-'+label+'.json'))
 assert a['final_manifest_sha256']==sha(d/'final-state/manifest.json')
 if label=='relaxed':assert not any(q.get('spectrum_complete') and q.get('partial_svd',{}).get('attempts',0)>1 for x in s for q in x['sectors'])
 curves[label]=m
extra=max(abs(a['mz2']-b['mz2'])/ideal[a['step']] for a,b in zip(curves['legacy'],curves['relaxed']))
assert extra<=.005 and math.isclose(extra,summary['trajectories']['trajectory-7x4-chi512-v5']['relaxed']['maximum_added_mz2_over_exact'])

swap=ROOT/'jobs/pr32-swap8192-192n-v1';x=read(swap/'profile-result.json')
assert x['status']=='PASS' and x['ranks']==3072 and x['maximum_absolute_error']==0
assert math.isclose(x['speedup'],x['baseline_seconds']/x['fused_seconds'])
assert read(swap/'profile-launch.time')['returncode']==0
for d in [large,small,swap]:
 assert read(d/'binding-pass-16.json')['status']=='PASS'
 assert (d/'exit-code.txt').read_text().strip()=='0'
print('PASS: selected evidence hashes, historical tested source identity, historical numerical acceptance and all campaign costs')

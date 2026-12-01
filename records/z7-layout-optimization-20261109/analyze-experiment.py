"""Accept layout transformations separately from numerical solver candidates."""
import collections,csv,hashlib,json,math,pathlib,re
ROOT=pathlib.Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
ideal_path=ROOT.parent/'opt-7x4/opt-7x4-v3-evidence/ideal.csv'
assert sha(ideal_path)=='82be964153e3c1b4f04c09bce5e5cd8d33606988149f4c60312b1ceb9169be1f'
ideal={int(r['step']):float(r['mz2']) for r in csv.DictReader(ideal_path.open())}
report=dict(schema='sam.z7.layout_acceptance.v1',kernels={},trajectories={},ideal_sha256=sha(ideal_path))
for case in ['merge-edge-v2','split-edge-v3','split-large-v1','swap-7n-v1']:
 p=ROOT/case/'evidence';x=read(p/'profile-result.json')
 assert x['status']=='PASS' and (p/'exit-code.txt').read_text().strip()=='0'
 assert read(p/'binding-pass-16.json')['status']=='PASS'
 if case.startswith('split'):
  for side in ['left','right']:
   pair=[c for c in x['cases'] if c['side']==side];assert [c['direct'] for c in pair]==[0,1]
   assert all(pair[1][name]['maximum_absolute']==0 for name in ['left','right'])
   pair[1]['speedup']=pair[0]['seconds']/pair[1]['seconds']
 if case.startswith('swap'):assert x['maximum_absolute_error']==0
 report['kernels'][case]=x
def trajectory(p,label):
 out=p/('output-'+label);a=read(out/'acceptance.json')
 assert a['runtime_completed'] and a['final_state_exported'] and a['operations']==660 and a['splits']==160 and a['moments']==21
 assert sha(p/'program.json')==a['program_sha256'] and sha(p/('config-'+label+'.json'))==a['config_sha256']
 assert a['actual_executable_sha256']==read(p/'build-receipt.json')['binary_sha256']
 assert sha(out/'final-state/manifest.json')==a['final_manifest_sha256']
 assert read(out/'rank-receipt-audit.json')==dict(status='PASS',ranks=112)
 m=rows(out/'moments.jsonl');assert [x['step'] for x in m]==list(range(21))
 for x in m:
  assert all(math.isfinite(x[k]) for k in ['norm2','mz','mz2']) and abs(x['norm2']-1)<1e-9 and -1<=x['mz']<=1 and 0<=x['mz2']<=1
 splits=rows(out/'rank-000000/splits.jsonl');assert len(splits)==160
 assert all(x['retained_rank']==sum(x['retained_by_charge'])<=256 for x in splits)
 ops=rows(out/'rank-000000/operations.jsonl');assert len(ops)==660
 program=read(p/'program.json');timing=collections.defaultdict(float)
 for x in ops:timing[program['operations'][x['operation']]['kind']]+=x['maximum_member_seconds']
 trace=(p/('profile-'+label+'.stderr')).read_text(errors='replace')
 return dict(moments=m,seconds=a['maximum_member_runtime_seconds'],timing=dict(timing),
  refinement_events=len(re.findall(r'\[sam.zn_cutoff_refine\]',trace)),
  fused_permutations=sum(bool(x.get('permutation_fused_with_cut')) for x in ops),
  fallback_splits=sum(bool(x['partial_fallback_reason']) for x in splits),binary_sha256=a['actual_executable_sha256'],
  attempts=sum(q.get('partial_svd',{}).get('attempts',0) for x in splits for q in x['sectors']))
base_dir=ROOT/'trajectory-layout-v1/evidence';base=trajectory(base_dir,'legacy')
for case,label in [('trajectory-layout-v1','layout'),('trajectory-boundary-v1','boundary')]:
 p=ROOT/case/'evidence';assert (p/'exit-code.txt').read_text().strip()=='0'
 candidate=trajectory(p,label);comparison=[]
 assert sha(base_dir/'program.json')==sha(p/'program.json')
 for a,b in zip(base['moments'],candidate['moments']):
  exact=ideal[a['step']];assert a['step']==b['step']
  comparison.append(dict(step=a['step'],exact_mz2=exact,legacy_mz2=a['mz2'],candidate_mz2=b['mz2'],
   difference_relative_to_exact=abs(a['mz2']-b['mz2'])/abs(exact),legacy_relative_error=abs(a['mz2']-exact)/abs(exact),
   candidate_relative_error=abs(b['mz2']-exact)/abs(exact),mz_absolute_difference=abs(a['mz']-b['mz'])))
 worst=max(comparison,key=lambda x:x['difference_relative_to_exact']);passed=worst['difference_relative_to_exact']<.005
 if label=='layout':assert passed and candidate['fused_permutations']>0 and candidate['binary_sha256']==base['binary_sha256']
 report['trajectories'][label]=dict(numerical_status='PASS' if passed else 'FAIL',
  timing_scope='same allocation and binary' if label=='layout' else 'separate allocation; runtime ratio not controlled scaling',
  maximum_extra_mz2_relative_to_exact=worst['difference_relative_to_exact'],worst_step=worst['step'],
  speedup=base['seconds']/candidate['seconds'],legacy=base,candidate=candidate,rows=comparison)
report['campaign_cost']=read(ROOT/'campaign-cost.json')
report['deferred_probe']=read(ROOT/'split-production-frame-v1/evidence/deferred-probe.json')
assert report['deferred_probe']['scientific_run_started'] is False
report['evidence_hashes']={str(f.relative_to(ROOT)):sha(f) for f in ROOT.glob('*/evidence/*.json')}
(ROOT/'accepted-summary.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())
print(json.dumps(dict(kernels={k:{n:v[n] for n in ['status','speedup'] if n in v} for k,v in report['kernels'].items()},
 trajectories={k:{n:v[n] for n in ['numerical_status','speedup','maximum_extra_mz2_relative_to_exact','worst_step']} for k,v in report['trajectories'].items()}),indent=2))

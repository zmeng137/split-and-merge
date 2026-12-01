"""Numerical acceptance, matched-input timing, and bounded claim scopes."""
import collections,csv,hashlib,json,math,pathlib,re
ROOT=pathlib.Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
ideal_path=ROOT.parent/'opt-7x4/opt-7x4-v3-evidence/ideal.csv'
assert sha(ideal_path)=='82be964153e3c1b4f04c09bce5e5cd8d33606988149f4c60312b1ceb9169be1f'
ideal={int(r['step']):float(r['mz2']) for r in csv.DictReader(ideal_path.open())}
report=dict(schema='sam.z7.adaptive_effort_acceptance.v1',kernels={},trajectories={},ideal_sha256=sha(ideal_path))
for p in sorted(ROOT.glob('real*/evidence/profile-result.json')):
 x=read(p);assert x['status']=='PASS'
 assert (p.parent/'exit-code.txt').read_text().strip()=='0'
 assert [c['policy'] for c in x['cases']]==['legacy','early_only','compact_only','combined']
 for c in x['cases']:
  assert c['status']=='PASS' and sum(c['kept'])<=x['chi'] and math.isfinite(c['seconds']) and c['seconds']>0
  if c['policy']!='legacy':assert c['distance']<=2e-5 and c['weight_relative_difference']<=1e-9
 report['kernels'][p.parent.parent.name]=x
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
 powers=collections.Counter(int(x) for x in re.findall(r'\[sam.zn_partial_begin\].*?powers=(\d+) partial=1',trace))
 return dict(moments=m,seconds=a['maximum_member_runtime_seconds'],timing=dict(timing),attempt_powers=dict(powers),
  fallback_splits=sum(bool(x['partial_fallback_reason']) for x in splits),binary_sha256=a['actual_executable_sha256'])
for p in sorted(ROOT.glob('trajectory*/evidence')):
 label='early_only' if (p/'output-early_only/acceptance.json').exists() else 'combined'
 if not (p/('output-'+label)/'acceptance.json').exists():continue
 assert (p/'exit-code.txt').read_text().strip()=='0'
 base_path=p if (p/'output-legacy/acceptance.json').exists() else ROOT/'trajectory-pair-v1/evidence'
 base=trajectory(base_path,'legacy');new=trajectory(p,label);comparison=[]
 assert base['binary_sha256']==new['binary_sha256']
 assert sha(base_path/'program.json')==sha(p/'program.json')
 for a,b in zip(base['moments'],new['moments']):
  exact=ideal[a['step']];assert a['step']==b['step']
  comparison.append(dict(step=a['step'],exact_mz2=exact,legacy_mz2=a['mz2'],combined_mz2=b['mz2'],
   difference_relative_to_exact=abs(a['mz2']-b['mz2'])/abs(exact),legacy_relative_error=abs(a['mz2']-exact)/abs(exact),
   combined_relative_error=abs(b['mz2']-exact)/abs(exact),mz_absolute_difference=abs(a['mz']-b['mz'])))
 worst=max(comparison,key=lambda x:x['difference_relative_to_exact']);assert worst['difference_relative_to_exact']<.005
 scope='Complete7x4 chi25620step. Same allocation and binary, independent fresh state and output for each policy. Legacy then combined, one measurement each.' if base_path==p else 'Complete7x4 chi25620step. Same binary and physical program on separate exclusive7-node allocations. Timing ratio is a single observation across node groups, not controlled same-node scaling. No repeated baseline.'
 report['trajectories'][p.parent.name]=dict(status='PASS',candidate_policy=label,scope=scope,
  threshold=.005,maximum_extra_mz2_relative_to_exact=worst['difference_relative_to_exact'],worst_step=worst['step'],
  speedup=base['seconds']/new['seconds'],legacy=base,candidate=new,rows=comparison)
report['campaign_cost']=read(ROOT/'campaign-cost.json')
report['evidence_hashes']={str(f.relative_to(ROOT)):sha(f) for f in ROOT.glob('*/evidence/*.json')}
(ROOT/'accepted-summary.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())
print(json.dumps(dict(kernels={k:[{n:c[n] for n in ['policy','seconds','speedup','distance'] if n in c} for c in v['cases']] for k,v in report['kernels'].items()},trajectories={k:{n:v[n] for n in ['status','speedup','maximum_extra_mz2_relative_to_exact','worst_step']} for k,v in report['trajectories'].items()}),indent=2))

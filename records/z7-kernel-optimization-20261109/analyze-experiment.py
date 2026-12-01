"""Accept actual completed runs; distinguish kernel and trajectory evidence."""
import collections,csv,hashlib,json,math,pathlib,re
ROOT=pathlib.Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
ideal_path=ROOT.parent/'opt-7x4/opt-7x4-v3-evidence/ideal.csv'
assert sha(ideal_path)=='82be964153e3c1b4f04c09bce5e5cd8d33606988149f4c60312b1ceb9169be1f'
ideal={int(r['step']):{k:float(v) for k,v in r.items()} for r in csv.DictReader(ideal_path.open())}
def trajectory(name):
 p=ROOT/name/'evidence';a=read(p/'output/acceptance.json');program=read(p/'program.json')
 assert (p/'exit-code.txt').read_text().strip()=='0'
 assert a['runtime_completed'] and a['final_state_exported'] and a['operations']==660 and a['splits']==160 and a['moments']==21
 assert sha(p/'program.json')==a['program_sha256'] and sha(p/'config.json')==a['config_sha256']
 assert a['actual_executable_sha256']==read(p/'build-receipt.json')['binary_sha256']
 assert sha(p/'output/final-state/manifest.json')==a['final_manifest_sha256']
 assert read(p/'rank-receipt-audit.json')==dict(status='PASS',ranks=112)
 m=rows(p/'output/moments.jsonl');assert [x['step'] for x in m]==list(range(21))
 for x in m:
  assert all(math.isfinite(x[k]) for k in ['norm2','mz','mz2']) and abs(x['norm2']-1)<1e-9 and -1<=x['mz']<=1 and 0<=x['mz2']<=1
 splits=rows(p/'output/rank-000000/splits.jsonl');assert len(splits)==160
 assert all(x['retained_rank']==sum(x['retained_by_charge'])<=256 for x in splits)
 ops=rows(p/'output/rank-000000/operations.jsonl');assert len(ops)==660
 timing=collections.defaultdict(float);routes=collections.Counter()
 for x in ops:
  timing[program['operations'][x['operation']]['kind']]+=x['maximum_member_seconds']
  if x['merge_route']:routes[x['merge_route']]+=1
 trace=(p/'profile.stderr').read_text(errors='replace')
 reuse=[int(v) for v in re.findall(r'\[sam.zn_partial_reuse\].*?reused=(\d+)',trace)]
 return dict(name=name,moments=m,program=program,seconds=a['maximum_member_runtime_seconds'],timing=dict(timing),merge_routes=dict(routes),
  reused_attempts=sum(v>0 for v in reuse),reused_power_steps=sum(reuse),fallback_splits=sum(bool(x['partial_fallback_reason']) for x in splits),
  binary_sha256=a['actual_executable_sha256'],program_sha256=a['program_sha256'])
baseline=trajectory('trajectory-old-v1');comparisons=[]
for name in ['trajectory-new-v1','trajectory-new-v2']:
 if not (ROOT/name/'evidence/output/acceptance.json').exists():continue
 candidate=trajectory(name);assert candidate['program']==baseline['program']
 comparison=[]
 for a,b in zip(baseline['moments'],candidate['moments']):
  exact=ideal[a['step']]['mz2'];assert a['step']==b['step']
  comparison.append(dict(step=a['step'],exact_mz2=exact,baseline_mz2=a['mz2'],optimized_mz2=b['mz2'],
   difference_relative_to_exact=abs(a['mz2']-b['mz2'])/abs(exact),baseline_relative_error=abs(a['mz2']-exact)/abs(exact),
   optimized_relative_error=abs(b['mz2']-exact)/abs(exact),mz_absolute_difference=abs(a['mz']-b['mz'])))
 worst=max(comparison,key=lambda x:x['difference_relative_to_exact']);assert worst['difference_relative_to_exact']<.005
 assert candidate['merge_routes'].get('replicated_panels',0)>0 and candidate['reused_attempts']>0
 comparisons.append(dict(name=name,status='PASS',maximum_extra_mz2_relative_to_exact=worst['difference_relative_to_exact'],worst_step=worst['step'],
  threshold=.005,baseline_seconds=baseline['seconds'],optimized_seconds=candidate['seconds'],observed_speedup=baseline['seconds']/candidate['seconds'],
  scope='Complete7x4 chi25620-step observable regression. Independent exclusive7-node allocations; runtime ratio is not same-node controlled scaling.',
  baseline_timing=baseline['timing'],optimized_timing=candidate['timing'],baseline_fallback_splits=baseline['fallback_splits'],
  optimized_fallback_splits=candidate['fallback_splits'],reused_attempts=candidate['reused_attempts'],reused_power_steps=candidate['reused_power_steps'],
  optimized_merge_routes=candidate['merge_routes'],rows=comparison))
report=dict(schema='sam.z7.kernel_optimization_acceptance.v1',comparisons=comparisons,kernels={})
for name in ['merge-edge-v1','merge-large-v1','retry-t16-v2','retry-t8-v2','moments-v2']:
 p=ROOT/name/'evidence';x=read(p/'profile-result.json');assert x['status']=='PASS' and x['input_unchanged']
 assert (p/'exit-code.txt').read_text().strip()=='0';report['kernels'][name]=x
report['ideal_sha256']=sha(ideal_path)
thread_path=ROOT/'threads4096-v1/evidence'
thread_results=[read(thread_path/f'profile-result-{n}.json') for n in (8,16)]
assert (thread_path/'exit-code.txt').read_text().strip()=='0'
assert all(x['status']=='PASS' and x['partial']['residual_accepted'] for x in thread_results)
assert thread_results[0]['fingerprint_before']==thread_results[1]['fingerprint_before']
report['thread_comparison']=dict(results=thread_results,
 decision='Keep validated16-thread production layout:8 threads save only1.6percent wall time in this one chi4096-size sample, QR and core SVD are slightly slower; no robust whole-circuit speed benefit established.',
 scope='Same binary,28-node allocation and exact input fingerprint; one8-thread run followed by one16-thread run.')
report['campaign_cost']=read(ROOT/'campaign-cost.json')
report['evidence_hashes']={str(f.relative_to(ROOT)):sha(f) for f in ROOT.glob('*/evidence/*.json')}
(ROOT/'accepted-summary.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())
print(json.dumps([{k:v for k,v in x.items() if k not in ['rows','baseline_timing','optimized_timing']} for x in comparisons],indent=2))

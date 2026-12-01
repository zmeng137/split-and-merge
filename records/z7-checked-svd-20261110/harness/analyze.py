import csv,datetime,hashlib,json,math,pathlib,re
ROOT=pathlib.Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
idealpath=ROOT.parent/'opt-7x4/opt-7x4-v3-evidence/ideal.csv'
assert sha(idealpath)=='82be964153e3c1b4f04c09bce5e5cd8d33606988149f4c60312b1ceb9169be1f'
ideal={int(x['step']):float(x['mz2']) for x in csv.DictReader(idealpath.open())}
report=dict(schema='sam.checked_partial_acceptance.v1',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),trajectories={},large_cases={},layout_cases={},costs=[])
report['source_audit']=read(ROOT/'source-equivalence-audit.json')
report['pr32_current_tree_audit']=read(ROOT/'pr32-current-tree-audit.json')
assert report['pr32_current_tree_audit']['status']=='PASS'
report['scope']={
 'pr32_baseline':report['source_audit']['pr32_head'],
 'full_small_trajectory':'7x4, chi512, 20 steps; additional mz2 change divided by exact mz2; both algorithms retain finite-chi physics error',
 'large_svd':'One actual 7x8 chi8192 split, not a full trajectory; paired input, binary and allocation',
 'layout':'Synthetic data at actual chi8192 sector shapes; elementwise movement correctness, not observable accuracy',
 'no_fallback':'Refuse expensive complete-SVD retry when checks remain unresolved; small/direct and projected-core SVD still used',
 'guarantee':'Local numerical checks and tested differences do not guarantee all 20 target steps finish or meet a physical observable accuracy target'
}
for p in ROOT.glob('trajectory-*/evidence'):
 result={};moments={}
 for label in ['legacy','checked','relaxed']:
  out=p/('output-'+label)
  if not out.exists():continue
  m=rows(out/'moments.jsonl');moments[label]=m
  assert all(all(math.isfinite(x[k]) for k in ['norm2','mz','mz2']) and abs(x['norm2']-1)<1e-9 and 0<=x['mz2']<=1 for x in m)
  splits=rows(out/'rank-000000/splits.jsonl');assert all(x['retained_rank']==sum(x['retained_by_charge'])<=512 for x in splits)
  log=(p/('profile-'+label+'.stderr')).read_text(errors='replace')
  checks=[dict(accepted=int(a),normalized_residual=float(r),distance_bound=float(d),seconds=float(t)) for a,r,d,t in re.findall(r'\[sam.zn_reconstruction_check\] accepted=(\d+) normalized_residual=(\S+) distance_bound=(\S+) limit=1e-5 seconds=(\S+)',log)]
  a=read(out/'acceptance.json') if (out/'acceptance.json').exists() else None
  full_retries=sum(any(q.get('spectrum_complete') and q.get('partial_svd',{}).get('attempts',0)>1 for q in x['sectors']) for x in splits)
  result[label]=dict(completed=bool(a and a['runtime_completed']),steps=[x['step'] for x in m],splits=len(splits),tagged_cutoff_fallback_splits=sum(bool(x['partial_fallback_reason']) for x in splits),full_svd_retry_splits=full_retries,reconstruction_checks=checks,refused_full_fallback='checked no-fallback: error checks unresolved' in log)
  if label!='legacy':assert full_retries==0,'checked mode silently retried a complete SVD'
  if a:
   assert a['operations']==660 and a['splits']==160 and a['moments']==21
   assert a['actual_executable_sha256']==read(p/'build-receipt.json')['binary_sha256']
   assert a['program_sha256']==sha(p/'program.json') and a['config_sha256']==sha(p/('config-'+label+'.json'))
   assert a['final_manifest_sha256']==sha(out/'final-state/manifest.json')
   assert read(out/'rank-receipt-audit.json')==dict(status='PASS',ranks=112)
   assert [x['step'] for x in m]==list(range(21))
   result[label]['seconds']=a['maximum_member_runtime_seconds']
 for label in ['checked','relaxed']:
  if label not in moments or 'legacy' not in moments:continue
  base={x['step']:x for x in moments['legacy']};comparison=[]
  for x in moments[label]:
   s=x['step'];b=base[s];e=ideal[s]
   comparison.append(dict(step=s,exact_mz2=e,legacy_mz2=b['mz2'],candidate_mz2=x['mz2'],added_mz2_over_exact=abs(x['mz2']-b['mz2'])/e,legacy_physical_relative_error=abs(b['mz2']-e)/e,candidate_physical_relative_error=abs(x['mz2']-e)/e,added_mz_absolute=abs(x['mz']-b['mz'])))
  worst=max(comparison,key=lambda x:x['added_mz2_over_exact'])
  r=result[label];r.update(maximum_added_mz2_over_exact=worst['added_mz2_over_exact'],worst_step=worst['step'],maximum_physical_relative_error=max(x['candidate_physical_relative_error'] for x in comparison),rows=comparison)
  r['status']='PASS_TESTED_FULL_TRAJECTORY' if r['completed'] and worst['added_mz2_over_exact']<=.005 else 'INCOMPLETE' if not r['completed'] else 'FAIL_ADDED_ERROR'
  if r['completed']:r['speedup']=result['legacy']['seconds']/r['seconds']
  with (ROOT/(p.parent.name+'-'+label+'.csv')).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(comparison[0]));w.writeheader();w.writerows(comparison)
 report['trajectories'][p.parent.name]=result
for p in ROOT.glob('real8192-*/evidence'):
 f=p/'profile-result.json'
 if f.exists():
  x=read(f);assert x['status']=='PASS' and len(x['cases'])==2
  candidate,reference=x['cases']
  assert candidate['policy']=='checked' and reference['policy']=='strict'
  assert candidate['status']==reference['status']=='PASS'
  assert not candidate['fallback'] and not any(candidate['complete'])
  assert sum(candidate['kept'])==sum(reference['kept'])==8192
  assert math.isfinite(reference['state_distance']) and reference['state_distance']<=2e-5
  assert reference['weight_relative_difference']<=1e-9
  assert math.isclose(reference['checked_speedup'],reference['seconds']/candidate['seconds'],rel_tol=1e-12)
  assert read(p/'profile-launch.time')['returncode']==0
  assert read(p/'binding-pass-16.json')['status']=='PASS'
  report['large_cases'][p.parent.name]=x
for p in ROOT.glob('pr32-swap8192-*/evidence'):
 f=p/'profile-result.json'
 if f.exists():
  x=read(f)
  assert x['schema']=='sam.z7.fused_swap_transfer.v1' and x['status']=='PASS'
  assert x['ranks']==3072 and x['grid']==[48,64] and len(x['sector_shapes'])==7
  assert x['maximum_absolute_error']==0
  assert x['baseline_seconds']>0 and x['fused_seconds']>0
  assert math.isclose(x['speedup'],x['baseline_seconds']/x['fused_seconds'],rel_tol=1e-12)
  assert read(p/'profile-launch.time')['returncode']==0
  assert read(p/'binding-pass-16.json')['status']=='PASS'
  assert (p/'exit-code.txt').read_text().strip()=='0'
  report['layout_cases'][p.parent.name]=x
for p in ROOT.glob('*/evidence/scheduler-latest.json'):
 j=read(p)['data']['successData'][0]
 if not j.get('endTime') or not j.get('startTime') or j['startTime']=='-':continue
 start=datetime.datetime.fromisoformat(j['startTime'].replace('Z','+00:00'));end=datetime.datetime.fromisoformat(j['endTime'].replace('Z','+00:00'))
 seconds=(end-start).total_seconds();req=read(p.parent/'run-request.json');sub=read(p.parent/'submission.json')
 report['costs'].append(dict(case=p.parent.parent.name,job_id=str(j['jobId']),state=j['state'],nodes=req['nodes'],wall_seconds=seconds,node_hours=req['nodes']*seconds/3600,reserved_core_hours=req['nodes']*sub['cpu_per_node']*seconds/3600,configured_active_core_hours=req['nodes']*req['cores_per_node']*seconds/3600))
report['total_node_hours']=sum(x['node_hours'] for x in report['costs'])
(ROOT/'validation-summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(trajectories={name:{label:{k:v for k,v in x.items() if k not in ['rows','reconstruction_checks','steps']} for label,x in case.items()} for name,case in report['trajectories'].items()},large_cases={name:{'status':x['status'],'cases':x['cases']} for name,x in report['large_cases'].items()},layout_cases=report['layout_cases'],total_node_hours=report['total_node_hours']),indent=2))

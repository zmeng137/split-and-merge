"""Collect compact scientific evidence, audit all ranks, account for all jobs."""
import datetime,json,pathlib,subprocess,sys,tarfile
ROOT=pathlib.Path(__file__).resolve().parent
REMOTE='/home/share/zhoujingren/sam-z7-tfim-20261104/layout-opt-20261109'
SSH=['ssh.exe','-p','2222','-i','C:/Users/yuemi/.ssh/codex_lingsheng_ed25519','-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','ConnectTimeout=8','zhoujingren@192.168.124.26']
names=sys.argv[1:] or sorted(p.parent.name for p in ROOT.glob('*/submission-console.txt'))
code='''import pathlib,json,subprocess,hashlib,tarfile
root=pathlib.Path(%r)
for name in %r:
 p=root/name
 r=subprocess.run(['python3',str(p/'control.py'),'status'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,check=True)
 status=json.loads(r.stdout);print(json.dumps(status),flush=True)
 assert status['state'] in ['SUCCEEDED','FAILED','CANCELLED','TERMINATED'], 'still active '+name
 for f in p.glob('output-*/acceptance.json'):
  a=json.loads(f.read_text());assert a['runtime_completed']
  for rec in a['rank_receipts']:
   data=(f.parent/rec['path']).read_bytes();assert hashlib.sha256(data).hexdigest()==rec['sha256']
  (f.parent/'rank-receipt-audit.json').write_text(json.dumps(dict(status='PASS',ranks=len(a['rank_receipts']))))
 paths=[]
 for pattern in ['profile-result.json*','profile*.stdout','profile*.stderr','profile*.time','job-*.out','job-*.err','*.json','*.jsonl','*.txt','*.log','*.dsub','*.sha256','probe-16.stderr','rankfile-16']:
  paths.extend(f for f in p.glob(pattern) if f.is_file())
 for pattern in ['output*/acceptance.json','output*/moments.jsonl','output*/provenance.json','output*/rank-receipt-audit.json','output*/rank-000000/operations.jsonl','output*/rank-000000/splits.jsonl','output*/final-state/manifest.json']:
  paths.extend(p.glob(pattern))
 with tarfile.open(p/'accepted-evidence.tar.gz','w:gz') as tf:
  for f in sorted(set(paths)):tf.add(str(f),arcname=str(f.relative_to(p)))
'''%(REMOTE,names)
r=subprocess.run(SSH+['python3 -'],input=code,capture_output=True,text=True,encoding='utf-8',timeout=120)
print(r.stdout);print(r.stderr[-300:]);r.check_returncode()
for n in names:
 out=ROOT/n/'evidence';out.mkdir(exist_ok=True)
 archive=ROOT/n/'accepted-evidence.tar.gz'
 subprocess.run(['scp.exe','-P','2222',*SSH[3:-1],'zhoujingren@192.168.124.26:'+REMOTE+'/'+n+'/accepted-evidence.tar.gz',str(archive)],check=True)
 with tarfile.open(archive) as tf:tf.extractall(out,filter='data')
cost=[]
for p in sorted(ROOT.glob('*/evidence/scheduler-latest.json')):
 j=json.loads(p.read_bytes())['data']['successData'][0]
 if not j.get('endTime'):continue
 if j.get('startTime') in [None,'','-']:seconds=0
 else:
  start=datetime.datetime.fromisoformat(j['startTime'].replace('Z','+00:00'));end=datetime.datetime.fromisoformat(j['endTime'].replace('Z','+00:00'));seconds=(end-start).total_seconds()
 req=json.loads((p.parent/'run-request.json').read_bytes());nodes=req['nodes']
 allocation=json.loads((p.parent/'submission.json').read_bytes())
 cost.append(dict(name=p.parent.parent.name,job_id=str(j['jobId']),state=j['state'],nodes=nodes,scheduler_wall_seconds=seconds,node_hours=nodes*seconds/3600,
  reserved_core_hours=nodes*allocation['cpu_per_node']*seconds/3600,configured_active_core_hours=nodes*req['cores_per_node']*seconds/3600,
  scope='Allocation includes startup, compilation, checks, numerical comparison and shutdown; configured cores are not measured utilization.'))
(ROOT/'campaign-cost.json').write_bytes((json.dumps(dict(jobs=cost,node_hours=sum(x['node_hours'] for x in cost),reserved_core_hours=sum(x['reserved_core_hours'] for x in cost)),indent=2)+'\n').encode())
print(json.dumps(cost,indent=2))

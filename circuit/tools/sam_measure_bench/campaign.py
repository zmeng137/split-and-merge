"""External measurement campaign; preserves source MPS and previous jobs."""
import argparse,hashlib,json,math,os,re,shlex,subprocess,sys,time
from pathlib import Path
from suite import make_request,check_results,require
from probe import probe,memory_estimate

ROOT=Path(__file__).resolve().parents[2]
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    with Path(path).open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def select_checkpoint(source):
    checkpoint_dir=Path(source)/'checkpoints'
    legacy=checkpoint_dir/'FINAL.samdpc2';native=checkpoint_dir/'FINAL.native'
    found=[path for path in (native,legacy) if path.exists()]
    require(len(found)==1,'ambiguous or missing final checkpoint format')
    require((found[0]==native and found[0].is_dir()) or
            (found[0]==legacy and found[0].is_file()),'final checkpoint type differs')
    return found[0]
def integrity_index_path(source,requested):
    source=Path(source).resolve()
    path=(Path(requested) if requested is not None else
          source.parent/(source.name+'-measurement-integrity')/'FINAL.samidx').resolve()
    require(not path.is_relative_to(source),'integrity index must be outside original source attempt')
    require(not path.is_dir(),'integrity index path is a directory')
    path.parent.mkdir(parents=True,exist_ok=True)
    return path
def verify_package():
    manifest=read(ROOT/'measurement-package.json')
    for name,digest in manifest['files'].items():
        p=ROOT/name
        require(p.resolve().is_relative_to(ROOT) and not p.is_symlink() and sha(p)==digest,'package changed: '+name)
    return manifest
def bind(package):
    sys.path.insert(0,str(package))
    from tools.sam_auto.io import command
    from tools.sam_donau_optimized import driver as accepted
    from tools.sam_donau_heavy import driver as native
    from sam_lingsheng import submit
    return command,accepted,native,submit
def prepare(args):
    verify_package();legacy=args.legacy_package.resolve();source=args.source_attempt.resolve()
    checkpoint=select_checkpoint(source)
    if checkpoint.is_dir():
        require(args.integrity_index is None,'SAMNCP1 does not accept a legacy integrity index sidecar')
        index=None
    else:index=integrity_index_path(source,args.integrity_index)
    binary=ROOT/'bin/sam-measure-bench.out'
    require(binary.is_file() and os.access(binary,os.X_OK),'benchmark must be compiled first')
    meta=probe(checkpoint)
    if args.expected_sites is not None:
        require(len(meta['site_ids'])==args.expected_sites,'source MPS site count differs')
    if args.expected_layers is not None:
        require(meta['completed_layers']==args.expected_layers,'source MPS layer count differs')
    resources=read(source/'verified-resources.json')
    vev=getattr(args,'vev_sites',None);pairs=getattr(args,'correlator_pairs',None)
    request=make_request(meta['site_ids'],args.shots,
        query_preset=getattr(args,'query_preset','legacy-v82'),vev_sites=None if vev is None else [int(x) for x in vev.split(',') if x],
        correlator_pairs=None if pairs is None else [tuple(int(x) for x in pair.split(':')) for pair in pairs.split(',') if pair])
    require(type(args.batch_size) is int and args.batch_size>=0,'invalid fixed query batch size')
    request['batch_size']=args.batch_size
    # Auto mode checks the minimum feasible run here; the live ledger admits
    # the actual batch with current resident and workspace headroom at runtime.
    admitted_batch=args.batch_size or 1
    estimate=memory_estimate(meta,resources['world_ranks'],admitted_batch,resources['threads_per_rank'])
    estimate['fixed_batch_policy']='explicit maximum' if args.batch_size else 'automatic live memory admission'
    estimate['preflight_batch_size']=admitted_batch
    require(estimate['estimated_rank_peak_bytes']<=resources['rank_memory_ceiling'],
            'old resource plan is too small for measurement; estimated per-rank bytes='+str(estimate['estimated_rank_peak_bytes'])+
            ', admitted='+str(resources['rank_memory_ceiling'])+'; do not loosen the memory guard')
    command,_,_,scheduler=bind(legacy)
    from tools.sam_auto.discovery import discover
    from tools.sam_auto.planning import capacity_limit
    snapshot=discover(args.queue,command)
    require({'OPEN','ACTIVE'}<=set(snapshot['state'].split()),'queue unavailable')
    require(resources['required_nodes']<=capacity_limit(snapshot,None),'queue node limit below plan')
    require(snapshot['nodes'] and all(n['architecture']=='aarch64' and
        n['cpu_capacity']>=resources['ranks_per_node']*(resources['threads_per_rank']+resources['request']['budget']['auxiliary_threads']) and
        n['memory_capacity_bytes']>=resources['request']['budget']['node_memory_bytes'] for n in snapshot['nodes']),
        'queue hardware does not satisfy original reservation')
    state=args.state.resolve();require(not state.exists(),'state already exists')
    state.mkdir()
    write(state/'source.json',meta);write(state/'request.json',request);write(state/'resources.json',resources)
    write(state/'memory-estimate.json',estimate);write(state/'discovery.json',snapshot)
    # Freeze the launcher dependencies actually reused, without needing removed Artensor files.
    helpers={}
    for folder in ('tools/sam_auto','tools/sam_donau_optimized','tools/sam_donau_heavy','tools/sam_donau_validation','tools/lingsheng_probe/lib','sam_lingsheng'):
        for p in (legacy/folder).rglob('*.py'):
            if not p.name.startswith('test'):helpers[str(p.relative_to(legacy))]=sha(p)
    for name in ('native_site.py','execution_overlay.py','tools/lingsheng_probe/lib/site_env.sh'):
        helpers[name]=sha(legacy/name)
    launch=state/'launch.sh'
    launch.write_text('\n'.join(['#!/bin/bash -l','set -euo pipefail',
        ': "${CCS_JOB_ID:?Donau allocation required}"',': "${CCS_ALLOC_FILE:?Donau allocation required}"',
        'case "$(hostname)" in login*) exit 1;; esac','saved_scheduler_path=$PATH',
        'source '+shlex.quote(str(legacy/'tools/lingsheng_probe/lib/site_env.sh')),
        'export PROBE_KML_BLAS_THREAD_TYPE=OMP','load_lingsheng_site_env',
        'export PATH="$PATH:$saved_scheduler_path"',
        'exec '+shlex.join([sys.executable,'-B',str(Path(__file__).resolve()),'run','--state',str(state)]),'']))
    launch.chmod(0o700)
    script=state/'submit.sh'
    script.write_text(scheduler.render(resources,str(state/'resources.json'),str(binary),str(launch),
        args.queue,args.account,str(script),[]).replace('#DSUB -n sam-lingsheng','#DSUB -n sam-measure-bench',1))
    for p in (launch,script):command(['bash','-n',str(p)])
    write(state/'campaign.json',dict(schema='sam.measure_benchmark.campaign.v1',state=str(state),
        legacy_package=str(legacy),binary_sha256=sha(binary),helper_sha256=helpers,
        source_attempt=str(source),source_resources_sha256=sha(source/'verified-resources.json'),
        integrity_index=str(index) if index else None,
        files={name:sha(state/name) for name in ('source.json','request.json','resources.json','memory-estimate.json','discovery.json','launch.sh','submit.sh')}))
    print('PREPARED '+str(state),flush=True)
def verify(state):
    verify_package();value=read(state/'campaign.json')
    require(value['state']==str(state),'state path differs')
    require(sha(ROOT/'bin/sam-measure-bench.out')==value['binary_sha256'],'benchmark binary changed')
    legacy=Path(value['legacy_package'])
    for name,digest in value['helper_sha256'].items():require(sha(legacy/name)==digest,'launcher helper changed: '+name)
    for name,digest in value['files'].items():require(sha(state/name)==digest,'campaign file changed: '+name)
    require(sha(Path(value['source_attempt'])/'verified-resources.json')==value['source_resources_sha256'],'source resource evidence changed')
    source=read(state/'source.json');require(probe(source['path'])==source,'source checkpoint changed')
    return value,legacy
def submit(state):
    _,legacy=verify(state);command,_,_,_=bind(legacy)
    write(state/'submission-started.json',dict(status='submission_started'))
    try:output=command(['dsub','-s',str(state/'submit.sh')])
    except Exception as e:
        write(state/'submission.json',dict(status='submission_failed_or_unknown',error=str(e)));raise
    ids=set(re.findall(r'\bjob\s*(?:<\s*|(?:id)\s*[:=]?\s*)([0-9]+)\b',output,re.I))
    if len(ids)!=1:
        write(state/'submission.json',dict(status='submission_failed_or_unknown',output=output,error='no unambiguous job ID; inspect scheduler, do not resubmit'))
        raise ValueError('dsub returned no unambiguous job ID; inspect scheduler, do not resubmit')
    write(state/'submission.json',dict(status='submitted',job_id=ids.pop(),output=output));print(output)
def run(state):
    campaign,legacy=verify(state)
    require(os.environ.get('CCS_JOB_ID') and os.environ.get('CCS_ALLOC_FILE'),'compute allocation required')
    write(state/'run-started.json',dict(status='running',job_id=os.environ['CCS_JOB_ID']))
    resources=read(state/'resources.json');source=read(state/'source.json')
    _,accepted,native,_=bind(legacy)
    native.validate_allocation(Path(os.environ['CCS_ALLOC_FILE']).read_text(),resources)
    launch,env=accepted.prepare_performance_site(legacy,state,resources,dict(os.environ))
    payload=[str(ROOT/'bin/sam-measure-bench.out'),
        source['path'],str(state/'request.json'),str(state/'measurements'),
        str(resources['rank_memory_ceiling']),str(resources['threads_per_rank'])]
    if source.get('checkpoint_format','SAMDPC2')=='SAMDPC2':payload.append(campaign['integrity_index'])
    else:require(campaign['integrity_index'] is None,'SAMNCP1 sidecar is forbidden')
    argv=accepted.placement_checked_payload(launch,payload)
    started=time.monotonic()
    with (state/'measurement.log').open('x') as log:
        result=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,env=env)
    require(result.returncode==0,'measurement exited '+str(result.returncode)+'; inspect measurement.log')
    result=read(state/'measurements/result.json');request=read(state/'request.json')
    require(result['request']==request and result['checkpoint']==source['path'],'measured input differs')
    checkpoint_format=source.get('checkpoint_format','SAMDPC2')
    require(result.get('checkpoint_format',checkpoint_format)==checkpoint_format,'checkpoint format differs')
    if checkpoint_format=='SAMNCP1':
        require(result.get('integrity')=='sha256-per-chunk' and
                result.get('checkpoint_manifest_sha256')==source['manifest_sha256'] and
                not result['index_created'] and result['index_build_seconds']==0 and
                'checkpoint_header_sha256' not in result and
                'checkpoint_payload_sha256' not in result,
                'native manifest/integrity evidence differs')
    else:
        require(bytes(result['checkpoint_header_sha256']).hex()==source['index_sha256'] and
                bytes(result['checkpoint_payload_sha256']).hex()==source['payload_sha256'],'verified digests differ')
    summary=check_results(request,result['variants'])
    execution=[]
    for row in result['variants']:
        ranks=[read(state/'measurements'/('rank-%d-%d-%s.json'%(r,row['repeat'],row['mode'])))
               for r in range(resources['world_ranks'])]
        require(all(x['values']==row['values'] and x['samples']==row['samples'] and
                    all(x.get(k)==row.get(k) for k in ('sample_count','sample_file','sample_fingerprint')) for x in ranks),
                'rank results differ')
        if row.get('sample_file'):
            name=row['sample_file'];require(Path(name).name==name,'invalid sample output path')
            path=state/'measurements'/name
            require(path.is_file() and path.stat().st_size==request['shots']*(len(request['site_ids'])+1),
                    'sample output missing or truncated')
        execution.append(dict(mode=row['mode'],repeat=row['repeat'],
            observed_threads=row['contraction_execution']['observed_threads_per_rank'],
            maximum_batch_size=row['contraction_execution']['maximum_batch_size'],
            physical_slice_fetches_sum=sum(x['contraction_execution']['physical_slice_fetches'] for x in ranks),
            ledger_cumulative_peak_bytes_max=max(x['ledger_cumulative_peak_bytes'] for x in ranks),
            rss_cumulative_peak_kib_max=max(x['rss_cumulative_peak_kib'] for x in ranks)))
    summary.update(total_process_seconds=time.monotonic()-started,inspection_seconds=result['inspection_seconds'],
        memory_status='NOT_VERIFIED',
        recovery_seconds=result['recovery_seconds'],index_build_seconds=result['index_build_seconds'],
        index_created=result['index_created'],read_strategy=result['read_strategy'],
        checkpoint_format=checkpoint_format,integrity_index=campaign['integrity_index'],
        source_checkpoint=source['path'],resources=resources,execution=execution)
    if checkpoint_format=='SAMNCP1':
        summary.update(integrity=result['integrity'],checkpoint_manifest_sha256=result['checkpoint_manifest_sha256'],
            instrumentation_status=result.get('instrumentation_status','native recovery read counters unavailable'))
    else:summary.update(integrity_index_sha256=result['integrity_index_sha256'],
                        indexed_document_sha256=result['indexed_document_sha256'])
    require(probe(source['path'])==source,'source checkpoint changed during measurement')
    write(state/'result.json',summary);print(json.dumps(summary),flush=True)
def scheduler_state(state,job_id):
    require(re.fullmatch(r'[0-9]+',str(job_id)) is not None,'invalid scheduler job ID')
    reply=subprocess.run(['djob','-l',str(job_id)],capture_output=True,text=True,timeout=15)
    require(reply.returncode==0,'djob failed: '+reply.stderr[-1000:])
    fields={}
    for key in ('jobId','state','cmd','endTime'):
        values=re.findall(r'^\s*'+key+r'\s+(.+?)\s*$',reply.stdout,re.M)
        require(len(values)==1,'scheduler field missing or ambiguous: '+key)
        fields[key]=values[0]
    require(fields['jobId']==str(job_id) and fields['cmd']==str(state/'submit.sh'),'scheduler job identity differs')
    return fields

def report(state):
    for name in ('result.json','run-started.json','submission.json','submission-started.json','campaign.json'):
        if (state/name).exists():
            value=read(state/name)
            result={k:value[k] for k in ('status','job_id','output','error','queries','shots',
                    'maximum_normalized_difference','inspection_seconds','recovery_seconds',
                    'median_rank_max_seconds','fixed_speedup') if k in value} or {'status':'prepared'}
            if name=='submission-started.json' and time.time()-(state/name).stat().st_mtime>180:
                return dict(status='needs_attention',error='submission receipt missing after command timeout; inspect scheduler, do not resubmit')
            if result.get('status') in ('running','submitted'):
                try:fields=scheduler_state(state,value['job_id'])
                except (OSError,ValueError,subprocess.TimeoutExpired) as error:
                    return dict(status='needs_attention',job_id=value.get('job_id'),error=str(error)+'; watch stopped, job was not cancelled')
                result['scheduler_state']=fields['state']
                if fields['state'] in ('SUCCEEDED','FAILED','CANCELLED','CANCELED','EXIT','DONE') or fields['endTime']!='-':
                    if (state/'result.json').exists():return report(state)
                    return dict(status='FAILED',job_id=value['job_id'],scheduler_state=fields['state'],
                                error='scheduler job ended without a completed result; inspect submit.sh.*.log and measurement.log')
            return result
    return {'status':'not_prepared'}
def numerical_progress(state):
    paths=list((state/'measurements').glob('numerical-rank-0-*.jsonl'))
    if not paths:return None
    path=max(paths,key=lambda p:p.stat().st_mtime_ns)
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-16384));lines=f.read().splitlines()
    for line in reversed(lines):
        try:value=json.loads(line)
        except (ValueError,UnicodeDecodeError):continue
        return {key:value[key] for key in ('stage','phase','block','query','batch_begin','query_id','panel','panel_count',
                'shape','process_grid','next_grid','numerical') if key in value}
    return None

def watch_line(value,detail):
    text='['+time.strftime('%H:%M:%S')+'] job='+str(value.get('job_id','-'))+' '+str(value.get('scheduler_state',value['status']))
    if detail is not None:
        text+=' | '+str(detail.get('stage',''))+'/'+str(detail.get('phase',''))
        text+=' block='+str(detail.get('block','-'))+' batch='+str(detail.get('batch_begin','-'))
        text+=' query='+str(detail.get('query_id','-'))+' panel='+str(detail.get('panel','-'))+'/'+str(detail.get('panel_count','-'))
        counters=detail.get('numerical',{})
        text+=' | PZGEMM='+str(counters.get('pzgemm_calls',0))
        text+=' kernel=%.1fs route=%.1fs'%(counters.get('kernel_seconds',0),counters.get('communication_seconds',0))
    if 'error' in value:text+=' | '+value['error']
    return text

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','submit','run','watch'])
    p.add_argument('--state',type=Path,required=True);p.add_argument('--legacy-package',type=Path)
    p.add_argument('--source-attempt',type=Path);p.add_argument('--queue',default='q_shanghanshu')
    p.add_argument('--integrity-index',type=Path)
    p.add_argument('--account',default='common');p.add_argument('--shots',type=int,default=10000,
        help='0: fixed observables only; default 10000: additionally run legacy Born sampling')
    p.add_argument('--batch-size',type=int,default=0,help='0: automatic memory-admitted batching; positive: maximum concurrent query slots')
    p.add_argument('--query-preset',choices=('legacy-v82','all-components'),default='legacy-v82')
    p.add_argument('--vev-sites',help='comma-separated site IDs; default: first site')
    p.add_argument('--correlator-pairs',help='comma-separated i:j pairs; default: first:last')
    p.add_argument('--expected-sites',type=int)
    p.add_argument('--expected-layers',type=int)
    p.add_argument('--interval',type=float,default=30);a=p.parse_args();state=a.state.resolve()
    require(math.isfinite(a.interval) and a.interval>0,'watch interval must be finite and positive')
    try:
        if a.action=='prepare':prepare(a)
        elif a.action=='submit':submit(state)
        elif a.action=='run':run(state)
        else:
            while True:
                value=report(state);detail=numerical_progress(state)
                print(watch_line(value,detail),flush=True)
                if value.get('status') in ('PASS','FAILED','submission_failed_or_unknown','needs_attention'):return 0 if value['status']=='PASS' else 1
                time.sleep(a.interval)
        return 0
    except KeyboardInterrupt:
        print('Stopped watching; the compute job is unaffected.',flush=True);return 0
    except Exception as error:
        if a.action=='run' and state.is_dir() and not (state/'result.json').exists():
            write(state/'result.json',dict(status='FAILED',error=str(error)))
        print('measurement benchmark: '+str(error),file=sys.stderr);return 1
if __name__=='__main__':raise SystemExit(main())

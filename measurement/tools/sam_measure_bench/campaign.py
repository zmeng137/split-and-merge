"""External measurement campaign; preserves source MPS and previous jobs."""
import argparse,hashlib,json,math,os,re,shlex,stat,subprocess,sys,time
from pathlib import Path
from suite import make_request,check_results,require,connected_records
from probe import probe,memory_estimate

ROOT=Path(__file__).resolve().parents[2]
MAX_RESOURCE_PLAN_BYTES=1<<20
SCHEDULER_CONTEXT_BYTES=1000
MAX_SCHEDULER_RETRY_SECONDS=120.0
STARTUP_HELPERS=('native_site.py','sam_lingsheng/validation/host_inventory.py',
    'sam_lingsheng/validation/allocated_hardware.py','sam_lingsheng/validation/node_selection.py',
    'tools/sam_node_admission/node_candidates.py','tools/sam_integrated/node_exclusions.py',
    'tools/sam_integrated/query_pacing.py','tools/sam_integrated/scheduler_queries.py')


class SchedulerUnavailable(RuntimeError):
    """A scheduler query failed without establishing computation state."""
    def __init__(self, context):
        self.context=context
        super().__init__('scheduler query unavailable')


def _text_tail(value,limit=SCHEDULER_CONTEXT_BYTES):
    if value is None:return ''
    if isinstance(value,bytes):value=value.decode('utf-8',errors='replace')
    return str(value)[-limit:]


def _scheduler_error(context):
    parts=['scheduler query unavailable']
    if context.get('timed_out'):parts.append('timed_out=true')
    if context.get('return_code') is not None:
        parts.append('return_code='+str(context['return_code']))
    if context.get('stdout_tail'):parts.append('stdout_tail='+context['stdout_tail'])
    if context.get('stderr_tail'):parts.append('stderr_tail='+context['stderr_tail'])
    if context.get('os_error'):parts.append('os_error='+context['os_error'])
    parts.append('computation status is unconfirmed; job was not cancelled')
    return '; '.join(parts)


def scheduler_retry_delay(consecutive_failures,interval):
    require(type(consecutive_failures) is int and consecutive_failures>0,
            'scheduler failure count must be positive')
    require(isinstance(interval,(int,float)) and math.isfinite(interval) and interval>0,
            'watch interval must be finite and positive')
    base=max(1.0,min(float(interval),30.0))
    return min(MAX_SCHEDULER_RETRY_SECONDS,base*(2**min(consecutive_failures-1,6)))
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    with Path(path).open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def capture_resource_plan(requested):
    path=Path(requested).absolute()
    require(not path.is_symlink(),'resource plan must be a regular file')
    entry=path.lstat()
    require(stat.S_ISREG(entry.st_mode),'resource plan must be a regular file')
    require(0<entry.st_size<=MAX_RESOURCE_PLAN_BYTES,'resource plan size is invalid')
    flags=os.O_RDONLY|getattr(os,'O_BINARY',0)|getattr(os,'O_NOFOLLOW',0)
    descriptor=os.open(str(path),flags)
    try:
        before=os.fstat(descriptor)
        require(stat.S_ISREG(before.st_mode),'resource plan must be a regular file')
        require(0<before.st_size<=MAX_RESOURCE_PLAN_BYTES,'resource plan size is invalid')
        identity=('st_dev','st_ino','st_size','st_mtime_ns')
        require(all(getattr(before,name)==getattr(entry,name) for name in identity),
                'resource plan changed before capture')
        remaining=before.st_size;chunks=[]
        while remaining:
            chunk=os.read(descriptor,min(remaining,65536))
            require(chunk,'resource plan changed during capture')
            chunks.append(chunk);remaining-=len(chunk)
        require(not os.read(descriptor,1),'resource plan changed during capture')
        after=os.fstat(descriptor)
    finally:os.close(descriptor)
    require(all(getattr(before,name)==getattr(after,name) for name in identity),
            'resource plan changed during capture')
    data=b''.join(chunks)
    try:value=json.loads(data.decode('utf-8'))
    except (UnicodeDecodeError,ValueError) as error:
        raise ValueError('resource plan is not valid UTF-8 JSON: '+str(error))
    require(type(value) is dict,'resource plan must be a JSON object')
    return dict(path=str(path),sha256=hashlib.sha256(data).hexdigest(),value=value,
                size=len(data),mtime_ns=before.st_mtime_ns)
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

def validate_startup_helpers(package):
    """Do not silently delegate the new hardware contract to older helpers."""
    for name in STARTUP_HELPERS:
        path=Path(package)/name
        require(path.is_file() and not path.is_symlink() and sha(path)==sha(ROOT/name),
                'startup helper differs from current package: '+name+
                '; use this package or an exact copy of its startup helpers')

def prepare(args):
    explicit_request=getattr(args,'request',None)
    if explicit_request is not None:
        from json_params import validate_request
        explicit_request=validate_request(explicit_request)
    job_name=getattr(args,'job_name','sam-measure-bench')
    require(isinstance(job_name,str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',job_name),
            'invalid scheduler job name')
    verify_package();legacy=args.legacy_package.resolve();source=args.source_attempt.resolve()
    validate_startup_helpers(legacy)
    checkpoint=select_checkpoint(source)
    if checkpoint.is_dir():
        require(args.integrity_index is None,'SAMNCP1 does not accept a legacy integrity index sidecar')
        index=None
    else:index=None
    binary=ROOT/'bin/sam-measure-bench.out'
    require(binary.is_file() and os.access(binary,os.X_OK),'benchmark must be compiled first')
    meta=probe(checkpoint)
    if args.expected_sites is not None:
        require(len(meta['site_ids'])==args.expected_sites,'source MPS site count differs')
    if args.expected_layers is not None:
        require(meta['completed_layers']==args.expected_layers,'source MPS layer count differs')
    resource_capture=capture_resource_plan(getattr(args,'resource_plan',None) or source/'verified-resources.json')
    resource_plan=Path(resource_capture['path'])
    resources=resource_capture['value']
    vev=getattr(args,'vev_sites',None);pairs=getattr(args,'correlator_pairs',None)
    vev_components=getattr(args,'vev_components',None)
    correlator_components=getattr(args,'correlator_components',None)
    if explicit_request is not None:
        require(explicit_request['site_ids']==meta['site_ids'],'request site_ids differ from checkpoint')
    request=explicit_request if explicit_request is not None else make_request(meta['site_ids'],args.shots,
        query_preset=getattr(args,'query_preset','legacy-v82'),vev_sites=None if vev is None else [int(x) for x in vev.split(',') if x],
        correlator_pairs=None if pairs is None else [tuple(int(x) for x in pair.split(':')) for pair in pairs.split(',') if pair],
        vev_components=None if vev_components is None else [x for x in vev_components.split(',') if x],
        correlator_components=None if correlator_components is None else [tuple(pair.split(':')) for pair in correlator_components.split(',') if pair],
        include_amplitudes=getattr(args,'include_amplitudes',True))
    require(type(args.batch_size) is int and args.batch_size>=0,'invalid fixed query batch size')
    if explicit_request is None:request['batch_size']=args.batch_size
    else:require(args.batch_size==request['batch_size'],'explicit request batch size differs')
    if explicit_request is not None:
        # Match write() formatting and the C++ request reader's memory bound.
        serialized=json.dumps(request,indent=2,allow_nan=False)+'\n'
        request_bytes=len(serialized.replace('\n',os.linesep).encode('ascii'))
        metadata_limit=max(1<<20,resources['rank_memory_ceiling']//64)
        require(request_bytes<=metadata_limit,
                'request exceeds kernel metadata limit: bytes='+str(request_bytes)+
                ', limit='+str(metadata_limit)+'; reduce the request size')
    if meta.get('checkpoint_format','SAMDPC2')!='SAMNCP1':
        index=integrity_index_path(source,args.integrity_index)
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
    from node_admission import select_nodes,constrain
    from tools.sam_integrated.node_exclusions import parse as excluded_hosts
    state=args.state.resolve();require(not state.exists(),'state already exists')
    state.mkdir()
    write(state/'source.json',meta);write(state/'request.json',request);write(state/'resources.json',resources)
    write(state/'memory-estimate.json',estimate)
    input_files=[]
    if explicit_request is not None:
        # Capture the already-parsed bytes, never reopen a mutable user input.
        with (state/'params.json').open('xb') as stream:
            stream.write(args.params_bytes);stream.flush();os.fsync(stream.fileno())
        input_files.append('params.json')
    selection=select_nodes(legacy,state,resources,args.queue,
        min_available_gib=getattr(args,'min_available_gib',420),
        excluded=excluded_hosts(getattr(args,'exclude_nodes','')),
        wait_seconds=getattr(args,'memory_wait_seconds',None),
        poll_seconds=getattr(args,'memory_poll_seconds',60))
    write(state/'discovery.json',read(state/'memory-selection.latest.json'))
    # Freeze the launcher dependencies actually reused, without needing removed Artensor files.
    helpers={}
    for folder in ('tools/sam_auto','tools/sam_donau_optimized','tools/sam_donau_heavy','tools/sam_donau_validation','tools/lingsheng_probe/lib','sam_lingsheng','tools/sam_node_admission','tools/sam_integrated'):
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
    script.write_text(constrain(scheduler.render(resources,str(state/'resources.json'),str(binary),str(launch),
        args.queue,args.account,str(script),[]).replace('#DSUB -n sam-lingsheng','#DSUB -n '+job_name,1),selection))
    for p in (launch,script):command(['bash','-n',str(p)])
    write(state/'campaign.json',dict(schema='sam.measure_benchmark.campaign.v1',state=str(state),job_name=job_name,
        legacy_package=str(legacy),binary_sha256=sha(binary),helper_sha256=helpers,
        source_attempt=str(source),source_resources_sha256=sha(source/'verified-resources.json'),
        resource_plan=str(resource_plan),resource_plan_sha256=resource_capture['sha256'],
        resource_plan_bytes=resource_capture['size'],resource_plan_mtime_ns=resource_capture['mtime_ns'],
        integrity_index=str(index) if index else None,
        files={name:sha(state/name) for name in ('source.json','request.json','resources.json','memory-estimate.json','discovery.json','node-selection.json','launch.sh','submit.sh',*input_files)}))
    print('PREPARED '+str(state),flush=True)
def verify(state):
    verify_package();value=read(state/'campaign.json')
    require(value['state']==str(state),'state path differs')
    require(sha(ROOT/'bin/sam-measure-bench.out')==value['binary_sha256'],'benchmark binary changed')
    legacy=Path(value['legacy_package'])
    validate_startup_helpers(legacy)
    for name,digest in value['helper_sha256'].items():require(sha(legacy/name)==digest,'launcher helper changed: '+name)
    for name,digest in value['files'].items():require(sha(state/name)==digest,'campaign file changed: '+name)
    # launch.sh executes this script from the state directory in a fresh process.
    # Resolve the already-verified package before importing its pure policy module.
    sys.path.insert(0,str(ROOT))
    from sam_lingsheng.validation.node_selection import load as load_selection
    require('node-selection.json' in value['files'],'campaign has no verified node selection')
    load_selection(state/'node-selection.json',value['files']['node-selection.json'])
    require(sha(Path(value['source_attempt'])/'verified-resources.json')==value['source_resources_sha256'],'source resource evidence changed')
    current_resource=capture_resource_plan(value['resource_plan'])
    require(current_resource['sha256']==value['resource_plan_sha256'],'selected resource plan changed')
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
    inherited=dict(os.environ,SAM_MEASUREMENT_NODE_SELECTION=str(state/'node-selection.json'),
        SAM_MEASUREMENT_NODE_SELECTION_SHA256=campaign['files']['node-selection.json'])
    launch,env=accepted.prepare_performance_site(legacy,state,resources,inherited)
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
        validate_rank_results(ranks,row)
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

def validate_rank_results(ranks,owner):
    """Validate storage layout and rank-local evidence without rereading samples."""
    common=('sample_count','sample_file','sample_fingerprint')
    require(ranks and all(x['samples']==owner['samples'] and
            all(x.get(k)==owner.get(k) for k in common) for x in ranks),
            'rank results differ')
    storage=owner.get('result_storage','per-rank')
    connected=connected_records(owner)
    connected_metadata=('connected_value_count','connected_value_fingerprint')
    require(all(all(row.get(key)==owner.get(key) for key in connected_metadata) for row in ranks),
            'connected rank results differ')
    if storage!='shared-rank0':
        require(storage=='per-rank' and all(x['values']==owner['values'] for x in ranks),
                'rank results differ')
        require(all(connected_records(row)==connected for row in ranks),
                'connected rank results differ')
        return
    expected='rank-0-%d-%s.json'%(owner['repeat'],owner['mode'])
    count=len(owner.get('values',[]));fingerprint=owner.get('value_fingerprint')
    require(count>0 and owner.get('value_count')==count and
            isinstance(owner.get('contracted_query_ids'),list) and
            isinstance(fingerprint,str) and fingerprint,
            'rank results differ')
    for rank,row in enumerate(ranks):
        require(row.get('result_storage')=='shared-rank0' and
                row.get('value_count')==count and row.get('value_fingerprint')==fingerprint,
                'rank results differ')
        if rank==0:
            require(row.get('values')==owner['values'] and
                    row.get('contracted_query_ids')==owner['contracted_query_ids'],
                    'rank results differ')
            require(connected_records(row)==connected, 'connected rank results differ')
        else:
            require('values' not in row and 'contracted_query_ids' not in row and
                    'connected_values' not in row and
                    row.get('result_owner_rank')==0 and row.get('values_file')==expected and
                    row.get('query_mapping_file')==expected,
                    'rank results differ')
def scheduler_state(state,job_id):
    require(re.fullmatch(r'[0-9]+',str(job_id)) is not None,'invalid scheduler job ID')
    try:
        reply=subprocess.run(['djob','-l',str(job_id)],capture_output=True,text=True,timeout=15)
    except subprocess.TimeoutExpired as error:
        raise SchedulerUnavailable(dict(return_code=None,timed_out=True,
            stdout_tail=_text_tail(error.stdout),stderr_tail=_text_tail(error.stderr))) from error
    except OSError as error:
        raise SchedulerUnavailable(dict(return_code=None,timed_out=False,
            stdout_tail='',stderr_tail='',os_error=_text_tail(error))) from error
    if reply.returncode!=0:
        raise SchedulerUnavailable(dict(return_code=reply.returncode,timed_out=False,
            stdout_tail=_text_tail(reply.stdout),stderr_tail=_text_tail(reply.stderr)))
    fields={}
    for key in ('jobId','state','cmd','endTime'):
        values=re.findall(r'^\s*'+key+r'\s+(.+?)\s*$',reply.stdout,re.M)
        require(len(values)==1,'scheduler field missing or ambiguous: '+key)
        fields[key]=values[0]
    require(fields['jobId']==str(job_id) and fields['cmd']==str(state/'submit.sh'),'scheduler job identity differs')
    return fields

def report(state,query_scheduler=True):
    for name in ('result.json','run-started.json','submission.json','submission-started.json','campaign.json'):
        if (state/name).exists():
            value=read(state/name)
            result={k:value[k] for k in ('status','job_id','output','error','queries','shots',
                    'maximum_normalized_difference','inspection_seconds','recovery_seconds',
                    'median_rank_max_seconds','fixed_speedup') if k in value} or {'status':'prepared'}
            if name=='submission-started.json' and time.time()-(state/name).stat().st_mtime>180:
                return dict(status='needs_attention',error='submission receipt missing after command timeout; inspect scheduler, do not resubmit')
            if result.get('status') in ('running','submitted'):
                if not query_scheduler:return result
                try:fields=scheduler_state(state,value['job_id'])
                except SchedulerUnavailable as error:
                    return dict(status='scheduler_unavailable',job_id=value.get('job_id'),
                                scheduler_query=error.context,error=_scheduler_error(error.context))
                except ValueError as error:
                    return dict(status='needs_attention',job_id=value.get('job_id'),error=str(error)+'; watch stopped, job was not cancelled')
                result['scheduler_state']=fields['state']
                if fields['state'] in ('SUCCEEDED','FAILED','CANCELLED','CANCELED','EXIT','DONE') or fields['endTime']!='-':
                    if (state/'result.json').exists():return report(state)
                    return dict(status='FAILED',job_id=value['job_id'],scheduler_state=fields['state'],
                                error='scheduler job ended without a completed result; inspect submit.sh.*.log and measurement.log')
            return result
    return {'status':'not_prepared'}


def watched_report(state,previous,consecutive_failures,retry_at,interval,now=None):
    """Poll local receipts every display cycle and back off only djob queries."""
    now=time.monotonic() if now is None else now
    query_scheduler=now>=retry_at
    current=report(state,query_scheduler=query_scheduler)
    if current.get('status')=='scheduler_unavailable':
        consecutive_failures+=1
        delay=scheduler_retry_delay(consecutive_failures,interval)
        retry_at=now+delay
        current=dict(current,scheduler_query_failures=consecutive_failures,
                     scheduler_query_retry_seconds=delay)
        return current,consecutive_failures,retry_at
    if not query_scheduler and previous and previous.get('status')=='scheduler_unavailable' and \
            current.get('status') in ('running','submitted'):
        current=dict(previous)
        current['scheduler_query_retry_in_seconds']=max(0.0,retry_at-now)
        return current,consecutive_failures,retry_at
    if query_scheduler:
        consecutive_failures,retry_at=0,0.0
    return current,consecutive_failures,retry_at
def _last_complete_json(path,limit=16384):
    """Read one bounded tail and ignore a concurrently written partial record."""
    with path.open('rb') as f:
        size=path.stat().st_size
        f.seek(max(0,size-limit));lines=f.read(limit).splitlines()
    for line in reversed(lines):
        try:return json.loads(line)
        except (ValueError,UnicodeDecodeError):continue
    return None


def _progress_wave(value):
    ready_wave=value.get('ready_wave_id',0)
    if isinstance(ready_wave,int) and ready_wave>0:return ('ready_wave_id',ready_wave)
    if value.get('stage')=='ready_groups' or value.get('group_count',1)>1:
        return ('legacy_group',value.get('stage'),value.get('group_count'),
                value.get('fixed_completed'),value.get('fixed_nodes_completed'))
    return ('parent',value.get('stage'),value.get('block'),value.get('batch_begin'))


def numerical_progress(state):
    measurements=state/'measurements'
    found=[]
    pattern=re.compile(r'^numerical-rank-([0-9]+)-(.+)\.jsonl(?:\.log)?$')
    for path in measurements.glob('numerical-rank-*.jsonl*'):
        match=pattern.fullmatch(path.name)
        if not match:continue
        value=_last_complete_json(path)
        if isinstance(value,dict):
            found.append((path,int(match.group(1)),match.group(2),value))
    if not found:return None
    # A repeat/mode is one stream.  Within it a monotonic ready wave is one
    # coherent snapshot; an early next-wave record must not inherit old ranks.
    suffix=max(found,key=lambda item:item[0].stat().st_mtime_ns)[2]
    stream=[item for item in found if item[2]==suffix]
    newest=max(stream,key=lambda item:(item[3].get('elapsed_seconds',-1),
                                      item[0].stat().st_mtime_ns,item[1]))
    wave=_progress_wave(newest[3])
    cohort=[item for item in stream if _progress_wave(item[3])==wave]
    compute_done={'group_compute_done','group_agreement_done','group_return_begin','group_return_done',
                  'end','complete','completed','done'}
    agreement_done={'group_agreement_done','group_return_begin','group_return_done',
                    'end','complete','completed','done'}
    returned={'group_return_done','end','complete','completed','done'}
    inactive={'group_compute_done','group_agreement_done','group_return_done',
              'end','complete','completed','done'}
    active=[item for item in cohort if str(item[3].get('phase','')).lower() not in inactive]
    path,rank,_,value=max(active or cohort,key=lambda item:(
        item[3].get('elapsed_seconds',-1),item[0].stat().st_mtime_ns,item[1]))
    result={key:value[key] for key in ('stage','phase','block','query','batch_begin','query_id','panel','panel_count',
                'elapsed_seconds','stage_elapsed_seconds','stage_numerical','sampling_shots','sampling_rows',
                'fixed_completed','fixed_requested','fixed_nodes_completed','fixed_nodes_total',
                'group_id','group_count','group_rank','group_size','ready_job_id',
                'ready_wave_id','group_estimated_work','group_queries','group_source_reused',
                'gemm_shape','gemm_grid','gemm_tiles','shape','process_grid','next_grid','numerical') if key in value}
    result.update(source_rank=rank,source_file=str(path),source_mtime=path.stat().st_mtime)
    result['cohort_scope']={
        'ready_wave_id':'explicit_ready_wave',
        'legacy_group':'legacy_group_inferred_not_authoritative',
        'parent':'parent_stage_epoch'}[wave[0]]
    try:world_ranks=read(state/'resources.json').get('world_ranks')
    except (OSError,ValueError):world_ranks=None
    result['rank_coverage']={'observed':len({item[1] for item in cohort}),
                             'total':world_ranks or len({item[1] for item in stream})}
    groups={}
    for item in cohort:
        group=item[3].get('group_id')
        if isinstance(group,int):groups.setdefault(group,[]).append(item[3])
    group_total=max((item[3].get('group_count',0) for item in cohort),default=0)
    computed=sorted(group for group,rows in groups.items() if rows and all(
        str(row.get('phase','')).lower() in compute_done for row in rows))
    agreed=sorted(group for group,rows in groups.items() if rows and all(
        str(row.get('phase','')).lower() in agreement_done for row in rows))
    returned_groups=sorted(group for group,rows in groups.items() if rows and all(
        str(row.get('phase','')).lower() in returned for row in rows))
    returning=sorted(group for group,rows in groups.items() if any(
        str(row.get('phase','')).lower()=='group_return_begin' for row in rows))
    active_groups=sorted(group for group,rows in groups.items() if group not in computed or group in returning)
    result['group_coverage']={'observed':len(groups),'total':group_total or len(groups)}
    result['groups_computed']=len(computed)
    result['groups_agreed']=len(agreed)
    result['groups_returning']=returning
    result['groups_returned']=len(returned_groups)
    result['groups_active']=active_groups
    if groups and len(returned_groups)==result['group_coverage']['total'] and \
            result.get('fixed_completed',0)<result.get('fixed_requested',0):
        result['ready_group_state']='all_returned_publication_pending'
    elif groups and not active_groups and len(computed)==result['group_coverage']['total'] and \
            result.get('fixed_completed',0)<result.get('fixed_requested',0):
        result['ready_group_state']='all_computed_return_sync_unknown'
    # Carry cumulative progress from compatible prior waves in this stream,
    # never from a later wave or a different repeat/mode/denominator.
    cumulative=cohort
    if wave[0]=='ready_wave_id':
        cumulative=[item for item in stream if isinstance(item[3].get('ready_wave_id'),int) and
                    item[3]['ready_wave_id']<=wave[1]]
    for done_key,total_key in (('fixed_completed','fixed_requested'),
                               ('fixed_nodes_completed','fixed_nodes_total')):
        totals=[item[3][total_key] for item in cohort
                if isinstance(item[3].get(total_key),(int,float)) and item[3][total_key]>0]
        if not totals:
            totals=[item[3][total_key] for item in cumulative
                    if isinstance(item[3].get(total_key),(int,float)) and item[3][total_key]>0]
        if not totals:continue
        total=max(totals);result[total_key]=total
        values=[item[3][done_key] for item in cumulative
                if item[3].get(total_key)==total and isinstance(item[3].get(done_key),(int,float))]
        if values:result[done_key]=max(values)
    progress=path.parent/('sampling-progress-'+suffix+'.json')
    if progress.is_file() and progress.stat().st_size<=16384:
        try:result['sampling_progress']=json.loads(progress.read_text(encoding='utf-8'))
        except (OSError,ValueError):pass  # Atomic replacement may race a live viewer.
    return result

def watch_activity(previous, detail):
    """Compare observed records only; lack of a record is not job failure."""
    if detail is None:
        return 'unavailable'
    if previous is None:
        return 'first_record'
    scope = ('stage', 'block', 'batch_begin', 'group_id', 'ready_job_id', 'ready_wave_id')
    if any(detail.get(key) != previous.get(key) for key in scope):
        return 'new_batch'
    if detail.get('fixed_completed', 0) > previous.get('fixed_completed', 0):
        return 'published_results'
    if detail.get('numerical', {}).get('pzgemm_calls', 0) > previous.get('numerical', {}).get('pzgemm_calls', 0):
        return 'gemm_completed'
    return 'record_updated' if detail != previous else 'no_new_record'


def watch_line(value,detail):
    text='['+time.strftime('%H:%M:%S')+'] job='+str(value.get('job_id','-'))+' '+str(value.get('scheduler_state',value['status']))
    if detail is not None:
        total=detail.get('fixed_nodes_total',0)
        if total:
            done=detail.get('fixed_nodes_completed',0)
            text+=' | fixed_work=%s/%s (%.2f%%)'%(done,total,100.0*done/total)
        elif detail.get('fixed_requested',0):
            done=detail.get('fixed_completed',0);total=detail['fixed_requested']
            text+=' | fixed_queries=%s/%s (%.2f%%)'%(done,total,100.0*done/total)
        progress=detail.get('sampling_progress',{})
        if progress and progress.get('requested_shots',0):
            done=progress.get('completed_shots',0);total=progress['requested_shots']
            text+=' | samples=%s/%s (%.2f%%)'%(done,total,100.0*done/total)
        text+=' | '+str(detail.get('stage',''))+'/'+str(detail.get('phase',''))
        text+=' block='+str(detail.get('block','-'))+' batch='+str(detail.get('batch_begin','-'))
        if detail.get('group_count',1)>1:
            text+=' group=%s/%s group_ranks=%s'%(detail.get('group_id',0)+1,
                detail['group_count'],detail.get('group_size','-'))
        if 'source_rank' in detail:
            ranks=detail.get('rank_coverage',{})
            groups=detail.get('group_coverage',{})
            text+=' source_rank=%s ranks=%s/%s'%(detail['source_rank'],ranks.get('observed','-'),ranks.get('total','-'))
            if groups.get('total'):
                text+=' groups=%s_done+%s_active/%s'%(detail.get('groups_computed',0),
                    len(detail.get('groups_active',[])),groups['total'])
            if detail.get('groups_returning'):
                text+=' returning='+str(len(detail['groups_returning']))
            if detail.get('groups_returned'):
                text+=' returned='+str(detail['groups_returned'])
            if detail.get('ready_group_state')=='all_returned_publication_pending':
                text+=' publication interval unknown'
            elif detail.get('ready_group_state')=='all_computed_return_sync_unknown':
                text+=' return/sync interval unknown'
        panel=detail.get('panel');count=detail.get('panel_count',0)
        displayed=min(panel+1,count) if isinstance(panel,int) and count else '-'
        text+=' query='+str(detail.get('query_id','-'))+' panel='+str(displayed)+'/'+str(count)
        if 'stage_elapsed_seconds' in detail:text+=' stage=%.1fs'%detail['stage_elapsed_seconds']
        if detail.get('fixed_requested'):
            text+=' fixed_published=%s/%s'%(detail.get('fixed_completed',0),detail['fixed_requested'])
            text+=' panel_scope=batch'
        if detail.get('sampling_rows'):text+=' rows='+str(detail['sampling_rows'])
        if any(detail.get('gemm_shape',[])):
            text+=' GEMM='+ 'x'.join(map(str,detail['gemm_shape']))
            text+=' grid='+ 'x'.join(map(str,detail.get('gemm_grid',[])))
            text+=' next='+ 'x'.join(map(str,detail.get('next_grid',[])))
        counters=detail.get('stage_numerical',detail.get('numerical',{}))
        text+=' | '+('stage counters' if 'stage_numerical' in detail else 'cumulative counters')
        text+=' | PZGEMM='+str(counters.get('pzgemm_calls',0))
        if 'stage_numerical' in detail:
            text+=' PZGEMM_total='+str(detail.get('numerical',{}).get('pzgemm_calls',0))
        text+=' gemm=%.1fs pack=%.1fs payload=%.1fs agreement=%.1fs'%tuple(counters.get(k,0) for k in
            ('gemm_library_seconds','route_pack_local_seconds','route_payload_seconds','agreement_seconds'))
        if 'peer_panel_exchanges' in counters:
            text+=' peer=%s/%.1fs local_views=%s source_reuses=%s'%(
                counters['peer_panel_exchanges'],counters.get('peer_panel_seconds',0),
                counters.get('local_panel_views',0),counters.get('panel_source_reuses',0))
        if any(name in counters for name in ('spin_prefix_batches','spin_prefix_sites',
                'spin_prefix_products','spin_prefix_source_imports','spin_prefix_source_reuses')):
            text+=' spin_prefix(batches/sites/products/imports/reuses)=%s/%s/%s/%s/%s'%tuple(
                counters.get(name,0) for name in ('spin_prefix_batches','spin_prefix_sites',
                    'spin_prefix_products','spin_prefix_source_imports','spin_prefix_source_reuses'))
        if 'suffix_cache_builds' in counters:
            text+=' suffix(builds/hits/dots)=%s/%s/%s'%tuple(counters.get(name,0) for name in
                ('suffix_cache_builds','suffix_cache_hits','suffix_cache_dots'))
    if 'error' in value:text+=' | '+value['error']
    if 'scheduler_query_retry_seconds' in value:
        text+=' | scheduler retry in %.1fs'%value['scheduler_query_retry_seconds']
    elif 'scheduler_query_retry_in_seconds' in value:
        text+=' | scheduler retry in %.1fs'%value['scheduler_query_retry_in_seconds']
    return text

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','submit','run','watch'])
    p.add_argument('--state',type=Path,required=True);p.add_argument('--legacy-package',type=Path)
    p.add_argument('--source-attempt',type=Path);p.add_argument('--queue',default='q_shanghanshu')
    p.add_argument('--integrity-index',type=Path)
    p.add_argument('--account',default='common');p.add_argument('--shots',type=int,default=10000,
        help='0: fixed observables only; default 10000: additionally run legacy Born sampling')
    p.add_argument('--min-available-gib',type=int,default=420)
    p.add_argument('--memory-wait-seconds',type=int,default=None,help='omitted: wait for eligible nodes; 0: one scan')
    p.add_argument('--memory-poll-seconds',type=int,default=60)
    p.add_argument('--exclude-nodes',default='',help='optional explicit hostnames; default: no exclusions')
    p.add_argument('--batch-size',type=int,default=0,help='0: automatic memory-admitted batching; positive: maximum concurrent query slots')
    p.add_argument('--query-preset',choices=('legacy-v82','all-components','all-sites','sampling-only'),default='legacy-v82')
    p.add_argument('--no-amplitudes',dest='include_amplitudes',action='store_false',
                   help='all-sites: omit the four amplitude probes')
    p.add_argument('--vev-sites',help='comma-separated site IDs; default: first site')
    p.add_argument('--correlator-pairs',help='comma-separated i:j pairs; default: first:last')
    p.add_argument('--vev-components',help='comma-separated Sx/Sy/Sz families for all-sites')
    p.add_argument('--correlator-components',help='comma-separated ordered component pairs such as Sx:Sy for all-sites')
    p.add_argument('--expected-sites',type=int)
    p.add_argument('--expected-layers',type=int)
    p.add_argument('--interval',type=float,default=30);a=p.parse_args();state=a.state.resolve()
    require(math.isfinite(a.interval) and a.interval>0,'watch interval must be finite and positive')
    try:
        if a.action=='prepare':prepare(a)
        elif a.action=='submit':submit(state)
        elif a.action=='run':run(state)
        else:
            value=None;previous_detail=None;scheduler_failures=0;scheduler_retry_at=0.0
            while True:
                value,scheduler_failures,scheduler_retry_at=watched_report(
                    state,value,scheduler_failures,scheduler_retry_at,a.interval)
                detail=numerical_progress(state)
                print(watch_line(value,detail)+' | activity='+watch_activity(previous_detail,detail),flush=True)
                previous_detail=detail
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

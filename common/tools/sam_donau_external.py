#!/usr/bin/env python3
"""Configure and launch Heavy54 or 545454 A/B outside a verified built package.

Only orchestration lives here. Planning, Donau placement, qualification, SAM,
checkpoint validation and the independent overlap test use the package tools.
No command builds source, modifies a package, or retries a submitted attempt.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

SCHEMA = 'sam.external-output-ab.v1'
HEAVY_SCHEMA = 'sam.external-heavy54.v1'
INPUTS = ('config.json','job.json','deployment.json','plan.json',
          'plan.json.job.json','verified-resources.json',
          'circuit-equivalence.json','launch.sh','submit.sh','sam-command.json')


def input_names(heavy):
    return tuple(name for name in INPUTS if not heavy or name!='circuit-equivalence.json')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def outside_package(package, work):
    package,work=package.resolve(),work.resolve()
    require(package!=work and package not in work.parents,
            'work directory must be outside the immutable package')


def deployment(ab, config):
    for key in ('nodes','ranks','ranks_per_node','threads','group_nodes',
                'group_ranks','rank_memory_gib','node_memory_gib'):
        require(type(config[key]) is int and config[key]>0, 'invalid '+key)
    require(config['nodes']*config['ranks_per_node']==config['ranks'],
            'nodes * ranks_per_node must equal ranks')
    require(config['group_nodes']*config['ranks_per_node']==config['group_ranks'],
            'group placement must use the same ranks_per_node')
    require(config['group_ranks']<=config['ranks'], 'group exceeds world')
    require(config['rank_memory_gib']*config['ranks_per_node']==config['node_memory_gib'],
            'node memory request must equal rank memory times ranks_per_node')
    heavy=config.get('case')=='heavy54'
    if heavy:
        from tools.sam_donau_heavy import configuration
        for key in ('small_nodes','small_ranks','small_threshold'):
            require(type(config[key]) is int and config[key]>0, 'invalid '+key)
        require((config['small_ranks']+config['ranks_per_node']-1)//config['ranks_per_node']
                ==config['small_nodes'] and config['small_ranks']<=config['group_ranks'],
                'small group placement exceeds requested nodes or high group')
        require(config['small_threshold']<1000000, 'small threshold exceeds high profile')
        value=configuration.deployment()
    else:
        value=ab.deployment()
    value['profile_id']='external-output-ab-v1'
    value['budget']['rank_memory_bytes']=config['rank_memory_gib']<<30
    value['budget']['node_memory_bytes']=config['node_memory_gib']<<30
    rows=math.isqrt(config['group_ranks'])
    while config['group_ranks']%rows: rows-=1
    for name in ('svd_profiles','gemm_profiles'):
        value[name]=[dict(upper_shape_size=1000000,nodes=config['group_nodes'],
            ranks=config['group_ranks'],threads=config['threads'],
            process_rows=rows,process_cols=config['group_ranks']//rows)]
    if heavy:
        value['profile_id']='external-heavy54-staircase-v1'
        small_rows=math.isqrt(config['small_ranks'])
        while config['small_ranks']%small_rows: small_rows-=1
        for name in ('svd_profiles','gemm_profiles'):
            value[name].insert(0,dict(upper_shape_size=config['small_threshold'],
                nodes=config['small_nodes'],ranks=config['small_ranks'],threads=config['threads'],
                process_rows=small_rows,process_cols=config['small_ranks']//small_rows))
    return value


def check_resources(resources, config):
    for field,key in (('required_nodes','nodes'),('world_ranks','ranks'),
                      ('ranks_per_node','ranks_per_node'),('threads_per_rank','threads')):
        require(resources[field]==config[key],
                'C++ plan requires %s=%s; command requested %s; no job submitted' %
                (key,resources[field],config[key]))


def prepare_profile(attempt):
    profile=attempt/'profile'
    profile.mkdir(exist_ok=True)
    require(not profile.is_symlink() and not any(profile.iterdir()),
            'performance profile root must be a fresh empty directory')


def scripts(ab, attempt, resources, config, submit_path):
    helper=Path(__file__).resolve()
    root=ab.ROOT
    quote=shlex.quote
    launch='\n'.join([
        '#!/bin/bash -l','set -euo pipefail',
        ': "${CCS_JOB_ID:?Donau allocation required}"',
        ': "${CCS_ALLOC_FILE:?Donau allocation required}"',
        '[[ ${HOSTNAME:-} != login* ]] || exit 1',
        'job_path=$PATH',
        'source '+quote(str(root/'tools/lingsheng_probe/lib/site_env.sh')),
        'export PROBE_KML_BLAS_THREAD_TYPE=OMP',
        'load_lingsheng_site_env >'+quote(str(attempt/'environment.log'))+' 2>&1',
        'export PATH="$PATH:$job_path":'+quote(str(submit_path)),
        'exec '+shlex.join(['python3','-B',str(helper),'run','--package',str(root),
                           '--attempt',str(attempt)]),''])
    submit=ab.scheduler.render(resources,str(attempt/'plan.json'),
        str(root/ab.campaign.BINARIES[0]),str(attempt/'launch.sh'),
        config['queue'],config['account'],str(attempt/'submit.sh'),[])
    return {'launch.sh':launch,'submit.sh':submit}


def load(package):
    package=package.resolve(strict=True)
    sys.path.insert(0,str(package))
    from tools.sam_donau_output_ab import driver as ab
    require(ab.ROOT==package, 'imported tools do not belong to selected package')
    return ab


def provenance(ab, heavy=False):
    build=ab.accepted.verify_build(ab.ROOT) if heavy else ab.verify_build()
    binding=ab.scheduler.read_json(ab.ROOT/'probe-baseline.json')
    probe=Path(binding['accepted_probe'])
    return build,probe,ab.accepted.dependencies(ab.ROOT,probe,verified_build=build)


def make_job(ab, attempt, point, config):
    if point=='heavy54':
        from tools.sam_donau_heavy.configuration import job
        value=job(attempt)
    else:
        value=ab.job(attempt,point)
    value['execution']['scheduler_allocation_limit_bytes']=config['node_memory_gib']<<30
    return value


def sam_command(ab, attempt, resources):
    """Use the profile21 CLI; the job already binds the complete context.

    A standalone --platform-context belongs to the separate thread-catalog
    preflight CLI and must not be injected into this planned execution path.
    """
    context=attempt/'context'
    command=[str(ab.ROOT/ab.campaign.BINARIES[0]),'run',
        '--plan',str(attempt/'plan.json'),'--thread-api','kml',
        '--live-qualification',str(context/'live-qualification.json'),
        '--qualification-tool',str(ab.ROOT/ab.campaign.BINARIES[1]),
        '--group-qualification',str(context/'world.json'),
        '--performance-profile-root',str(attempt/'profile')]
    memory_version=resources.get('request',{}).get('native_resident_memory',{}).get('version',1)
    require(type(memory_version) is int and memory_version in (1,2),
            'unsupported native memory plan version for qualification')
    if memory_version==2:
        from tools.sam_donau_heavy.qualification import manifest_names
        for name in manifest_names(resources)[1:]:
            command+=['--group-qualification',str(context/name)]
    else:
        # Immutable legacy packages do not ship the core qualification helper.
        # New core placements must never lose their required manifest binding.
        require(not any(task.get('core_svd',{}).get('ranks')
                        for stage in resources.get('stages',[]) for task in stage['tasks']),
                'core qualification requires native memory plan version 2')
        _,_,scope=ab.accepted._qualification_scope(resources)
        for count,rows,cols in sorted({(len(ranks),*grid) for ranks,grid in scope.items()}):
            if count!=resources['world_ranks']:
                command+=['--group-qualification',str(context/('group-R%d-grid%dx%d.json' % (count,rows,cols)))]
    return command


def prepare(ab, args):
    config={key:getattr(args,key) for key in (
        'nodes','ranks','ranks_per_node','threads','group_nodes','group_ranks',
        'rank_memory_gib','node_memory_gib','queue','account')}
    heavy=args.point=='heavy54'
    if heavy:
        config.update(case='heavy54',**{key:getattr(args,key) for key in
                      ('small_nodes','small_ranks','small_threshold')})
    policy=deployment(ab,config)
    outside_package(ab.ROOT,args.work_root)
    build,probe,dependencies=provenance(ab,True) if heavy else provenance(ab)
    reference=None
    if not heavy:
        reference=Path(ab.REFERENCE).resolve(strict=True)
        require(reference.is_file() and reference.stat().st_size==1611847287,
                'existing remote layer-12 reference is missing or wrong size')
    work=args.work_root.resolve()
    work.mkdir(parents=True,exist_ok=True)
    pointer=work/('prepared-'+args.point+'.txt')
    require(not pointer.exists(), 'point already prepared; use a new work-root for another attempt')
    attempt=work/args.point/uuid.uuid4().hex
    attempt.mkdir(parents=True)
    print('Preparing '+str(attempt),flush=True)
    write=ab.write_new
    write(attempt/'config.json',config)
    write(attempt/'deployment.json',policy)
    document=make_job(ab,attempt,args.point,config)
    write(attempt/'job.json',document)
    ab.native.step(attempt,'planning',[str(ab.ROOT/ab.campaign.BINARIES[0]),'plan',
        '--job',str(attempt/'job.json'),'--deployment',str(attempt/'deployment.json'),
        '--output',str(attempt/'plan.json')])
    resources=ab.native.resources_from_binary(attempt/'plan.json')
    check_resources(resources,config)
    ab.native.validate_memory_contract(document,resources)
    write(attempt/'verified-resources.json',resources)
    write(attempt/'sam-command.json',sam_command(ab,attempt,resources))
    if not heavy:
        write(attempt/'circuit-equivalence.json',ab.circuit_equivalence(attempt,
            [str(ab.COMPARE_DIR/'circuit-check'),str(attempt/'plan.json')]))
    submit_path=os.environ['PATH']
    for name,text in scripts(ab,attempt,resources,config,submit_path).items():
        ab.scheduler.write_exclusive(attempt/name,text)
        subprocess.run(['bash','-n',str(attempt/name)],check=True)
    (attempt/'launch.sh').chmod(0o700)
    prepare_profile(attempt)
    helper=Path(__file__).resolve()
    write(attempt/'attempt.json',dict(schema=HEAVY_SCHEMA if heavy else SCHEMA,root=str(ab.ROOT),
        attempt=str(attempt),point=args.point,layers=20 if heavy else 12,source_commit=build['source_commit'],
        accepted_probe=str(probe),dependencies=dependencies,reference=str(reference) if reference is not None else None,
        comparison_build_sha256=None if heavy else ab.sha256(ab.ROOT/'comparison-build.json'),
        helper=str(helper),helper_sha256=ab.sha256(helper),submit_path=submit_path,
        inputs={name:ab.sha256(attempt/name) for name in input_names(heavy)}))
    ab.scheduler.write_exclusive(pointer,str(attempt)+'\n')
    print('READY N=%d R=%d T=%d ranks/node=%d; no job submitted' %
          (config['nodes'],config['ranks'],config['threads'],config['ranks_per_node']))
    print('Submit: '+shlex.join(['python3','-B',str(helper),'submit','--package',str(ab.ROOT),'--attempt',str(attempt)]))


def verify(ab, attempt):
    outside_package(ab.ROOT,attempt)
    request=ab.scheduler.read_json(attempt/'attempt.json')
    heavy=request.get('point')=='heavy54'
    require(request['schema']==(HEAVY_SCHEMA if heavy else SCHEMA) and request['root']==str(ab.ROOT)
            and request['attempt']==str(attempt) and (heavy or request['point'] in ab.POINTS)
            and request['layers']==(20 if heavy else 12), 'external attempt identity mismatch')
    helper=Path(__file__).resolve()
    require(request['helper']==str(helper) and request['helper_sha256']==ab.sha256(helper),
            'external launch helper changed; retain original or prepare a new attempt')
    require(set(request['inputs'])==set(input_names(heavy)), 'incomplete input evidence')
    for name in input_names(heavy):
        require(ab.sha256(attempt/name)==request['inputs'][name], 'frozen input changed: '+name)
    build,probe,dependencies=provenance(ab,True) if heavy else provenance(ab)
    require(build['source_commit']==request['source_commit'] and
            str(probe)==request['accepted_probe'] and dependencies==request['dependencies'] and
            (heavy or ab.sha256(ab.ROOT/'comparison-build.json')==request['comparison_build_sha256']),
            'compiled package or accepted evidence changed')
    if not heavy:
        require(request['reference']==str(Path(ab.REFERENCE).resolve()), 'reference changed')
    config=ab.scheduler.read_json(attempt/'config.json')
    require((config.get('case')=='heavy54')==heavy, 'case configuration mismatch')
    document=make_job(ab,attempt,request['point'],config)
    require(document==ab.scheduler.read_json(attempt/'job.json'), 'scientific job changed')
    require(deployment(ab,config)==ab.scheduler.read_json(attempt/'deployment.json'),
            'external deployment differs from configuration')
    resources=ab.native.resources_from_binary(attempt/'plan.json')
    require(resources==ab.scheduler.read_json(attempt/'verified-resources.json'), 'plan resources changed')
    check_resources(resources,config)
    ab.native.validate_memory_contract(document,resources)
    require(ab.scheduler.read_json(attempt/'sam-command.json')==sam_command(ab,attempt,resources),
            'SAM launch command differs from verified resources')
    for name,text in scripts(ab,attempt,resources,config,request['submit_path']).items():
        require((attempt/name).read_text()==text, 'scheduler script differs from plan: '+name)
    return request,resources


def run_pipeline(ab, attempt, request, resources):
    """Own launch commands outside the package; retain its validation functions.

    The immutable package's heavy runner injects an invalid partial preflight.
    Use its Donau placement, qualification, measurements and scientific checks
    directly, without patching module globals or rebuilding its binaries.
    """
    native=ab.native
    ab.write_new(attempt/'started.json',dict(ccs_job_id=os.environ['CCS_JOB_ID']))
    heavy=request['point']=='heavy54'
    result=dict(schema='sam.heavy54-result.v1' if heavy else 'sam.output-ab-result.v1',status='failed',
                point=request['point'],time_limit_seconds=None)
    try:
        hosts=native.validate_allocation(Path(os.environ['CCS_ALLOC_FILE']).read_text(),resources)
        replica_gib,node_bytes=ab.scheduler.memory_request(resources)
        replica=replica_gib<<30
        ab.write_new(attempt/'memory-contract.json',dict(source='frozen-dsub-resource-request',
            hosts=hosts,requested_bytes_per_replica=replica,requested_bytes_per_node=node_bytes,
            node_memory_ceiling=resources['node_memory_ceiling'],source_commit=request['source_commit']))
        launch,env=ab.accepted.prepare_performance_site(ab.ROOT,attempt,resources,dict(os.environ))
        context=attempt/'context'
        progress=attempt/'qualify-progress';progress.mkdir()
        env['SAM_QUALIFY_PROGRESS_DIR']=str(progress)
        launch+=['-x','SAM_QUALIFY_PROGRESS_DIR']
        native.step(attempt,'qualify',ab.accepted.placement_checked_payload(launch,
            [str(ab.ROOT/ab.campaign.BINARIES[1]),'--planned-resource-plan',str(attempt/'plan.json'),
             '--planned-sam-binary',str(ab.ROOT/ab.campaign.BINARIES[0]),
             '--planned-output-dir',str(context)]),env)
        prepare_profile(attempt)
        live=attempt/'live';live.mkdir()
        telemetry=attempt/'io-memory';telemetry.mkdir()
        env['SAM_LIVE_PROBE_ROOT']=str(live)
        launch+=['-x','SAM_LIVE_PROBE_ROOT']
        command=sam_command(ab,attempt,resources)
        timed=native.step(attempt,'sam',
            ab.accepted.placement_checked_payload(launch,command,telemetry=telemetry),env)
        result['sam_launch_wall_seconds']=timed['wall_seconds']
        validator=native.validate_final if heavy else ab.validate
        result.update(validator(attempt,request['layers']))
        result['layers']=native.layer_profiles(live,resources['world_ranks'],request['layers'])
        observations=native.collect(attempt,resources,request['source_commit'],
                                    ab.sha256(ab.ROOT/ab.campaign.BINARIES[0]))
        ab.write_new(attempt/'observations.json',observations)
        require(all(peak<=replica for peak in observations['per_rank_process_peak_rss_bytes']),
                'observed process RSS exceeds frozen scheduler memory request')
        result['profiler_status']='passed'
        if heavy:
            result['truncation_survival']=heavy_survival(ab,attempt,final=True)
        else:
            result.update(ab.compare(attempt,request,resources))
        result['status']='completed'
    except Exception as error:
        result['error']=str(error)
    ab.write_new(attempt/'result.json',result)
    print(json.dumps(result,indent=2))
    return 0 if result['status']=='completed' else 1


def run(ab, attempt):
    require(os.environ.get('CCS_JOB_ID') and os.environ.get('CCS_ALLOC_FILE'),
            'run requires a Donau allocation')
    # An exclusive marker also prevents two submitted jobs from sharing output.
    ab.write_new(attempt/'external-started.json',dict(job_id=os.environ['CCS_JOB_ID']))
    try:
        request,resources=verify(ab,attempt)
        prepare_profile(attempt)
        return run_pipeline(ab,attempt,request,resources)
    except Exception as error:
        ab.write_new(attempt/'external-failure.json',dict(error=str(error)))
        raise


def truncation_report(records, layers):
    """Accumulate canonical event epsilon; layer ordinals are zero based."""
    require(type(layers) is int and 0<=layers<=20, 'invalid layer count')
    groups=[[] for _ in range(layers)]
    for record in records:
        layer=record['layer_ordinal'];epsilon=record['relative_discarded_weight']
        require(type(layer) is int and 0<=layer<layers, 'invalid truncation layer')
        require(type(epsilon) in (int,float) and math.isfinite(epsilon) and 0<=epsilon<1,
                'discarded weight must be finite and in [0,1)')
        groups[layer].append(math.log1p(-epsilon))
    def summary(values):
        log=math.fsum(values)
        require(math.isfinite(log), 'nonfinite accumulated log retained weight')
        product=math.exp(log)
        return dict(event_count=len(values),log_retained_weight_product=log,
            log10_retained_weight_product=log/math.log(10),retained_weight_product=product,
            retained_weight_product_underflow=product==0)
    return dict(layer_summaries=[dict(layer_ordinal=i,completed_layer_count=i+1,**summary(values))
                for i,values in enumerate(groups)],
                overall_summary=summary([value for values in groups for value in values]),
                scope='product of (1-epsilon) for gate and regroup truncations; not measured state fidelity')


def latest_progress(directory, ranks, final=False):
    """Expose the last complete milestone on each rank without hiding corruption."""
    result=[]
    for rank in range(ranks):
        latest=dict(rank=rank,event='not_started',layer=None,current_phase='not_started')
        path=directory/('rank-%05d.live.jsonl' % rank)
        if path.exists():
            with path.open('rb') as stream:
                for raw in stream:
                    require(len(raw)<=1<<20, 'profiler record exceeds bound')
                    if not raw.endswith(b'\n'):
                        require(not final, 'incomplete final profiler line')
                        break
                    value=json.loads(raw)
                    require(value.get('rank')==rank, 'profiler rank identity mismatch')
                    require(value.get('diagnostic_errors',0)==0 and value.get('counter_overflow',0)==0,
                            'profiler incomplete or overflowed')
                    phase=latest['current_phase']
                    if value.get('event')!='periodic': phase=value.get('event','unknown')
                    latest={key:value[key] for key in ('rank','event','layer','monotonic_ns') if key in value}
                    latest['current_phase']=phase
        result.append(latest)
    return result


def heavy_survival(ab, attempt, final=False):
    scalars=ab.native.scalar_records(attempt,complete=final)
    count=len(scalars)
    require([row['completed_layer_count'] for row in scalars]==list(range(1,count+1))
            and count<=20 and (not final or count==20), 'scalar layer sequence incomplete')
    events=[]
    for index,row in enumerate(scalars):
        entries=row.get('truncations')
        require(isinstance(entries,list) and len(entries)==row.get('truncation_count'),
                'canonical per-event truncations missing')
        require(all(event.get('layer_ordinal')==index for event in entries),
                'scalar event belongs to another layer')
        events.extend(entries)
    report=truncation_report(events,count)
    report['completed_scalar_layers']=count
    report['final_validated']=False
    if not final:
        return report
    journal=ab.scheduler.read_json(attempt/'result/stage6/truncation_journal.json')
    require(journal.get('schema')=='sam.stage6.truncation_journal.v1', 'unexpected truncation schema')
    def identity(event):
        return tuple(event[key] for key in ('layer_ordinal','full_rank','retained_rank',
                     'relative_discarded_weight','tolerance_satisfied','hit_rank_cap','evidence_fingerprint'))+(
                     event.get('encoded_occurrence_ordinal',event['occurrence_ordinal']),)
    require([identity(event) for event in events]==[identity(event) for event in journal['records']],
            'scalar events differ from canonical Stage6 journal')
    def check_summary(actual, expected):
        require(actual.get('event_count')==expected['event_count'], 'Stage6 event count mismatch')
        for key in ('log_retained_weight_product','log10_retained_weight_product'):
            value=actual.get(key)
            require(type(value) in (int,float) and math.isfinite(value) and
                    math.isclose(value,expected[key],rel_tol=2e-12,abs_tol=0),
                    'Stage6 summary mismatch: '+key)
        product=actual.get('retained_weight_product')
        # Independent exp(log) rounds at double precision here, while C++
        # exponentiates its long-double accumulator before casting. Retain the
        # relative check, allowing four binary64 subnormal ULPs at the zero
        # boundary; log checks above receive no additional absolute tolerance.
        require(type(product) in (int,float) and math.isfinite(product) and 0<=product<=1 and
                math.isclose(product,expected['retained_weight_product'],rel_tol=2e-12,
                             abs_tol=4*math.ldexp(1.0,-1074)),
                'Stage6 summary mismatch: retained_weight_product')
        underflow=actual.get('retained_weight_product_underflow')
        require(type(underflow) is bool and underflow==(product==0),
                'Stage6 underflow mismatch')
        # Once independently validated, the canonical C++ rounding and its
        # underflow flag are authoritative for the final published report.
        expected['retained_weight_product']=product
        expected['retained_weight_product_underflow']=underflow
    check_summary(journal['overall_summary'],report['overall_summary'])
    expected=[row for row in report['layer_summaries'] if row['event_count']]
    require([row['layer_ordinal'] for row in journal['layer_summaries']]==
            [row['layer_ordinal'] for row in expected], 'Stage6 layer summaries incomplete')
    for actual,row in zip(journal['layer_summaries'],expected): check_summary(actual,row)
    report['final_validated']=True
    return report


def report(ab, attempt):
    submission=attempt/'submission.log'
    if submission.exists(): print(submission.read_text().strip())
    for name in ('external-started.json','external-failure.json','result.json'):
        path=attempt/name
        if path.exists():
            value=ab.scheduler.read_json(path)
            fields={key:value[key] for key in ('job_id','point','status','error',
                    'sam_launch_wall_seconds','normalized_overlap_error') if key in value}
            print(name+': '+json.dumps(fields))
    request=ab.scheduler.read_json(attempt/'attempt.json')
    if request.get('point')=='heavy54':
        resources=ab.scheduler.read_json(attempt/'verified-resources.json')
        final=(attempt/'result.json').exists()
        progress=ab.native.layer_profiles(attempt/'live',resources['world_ranks'],20 if final and
            ab.scheduler.read_json(attempt/'result.json').get('status')=='completed' else None)
        progress['phase_scope']='last emitted milestone; periodic snapshots retain the preceding milestone'
        progress['per_rank_current']=latest_progress(attempt/'live',resources['world_ranks'],final=final)
        progress['truncation_survival']=heavy_survival(ab,attempt,final=final and
            ab.scheduler.read_json(attempt/'result.json').get('status')=='completed')
        print(json.dumps(progress,indent=2))
    print('Logs: '+str(attempt))
    for stage in ('comparison-run','sam','qualify','planning'):
        path=attempt/(stage+'.json')
        if path.exists():
            value=ab.scheduler.read_json(path)
            print('%s: %s, exit=%s' % (stage,value.get('status'),value.get('exit_code')))
            if value.get('status')=='failed': print('Inspect '+str(attempt/(stage+'.log')))
            break


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','submit','run','report'))
    parser.add_argument('--package',type=Path,required=True)
    parser.add_argument('--attempt',type=Path)
    parser.add_argument('--work-root',type=Path)
    parser.add_argument('--point',choices=('final','latest','heavy54'))
    parser.add_argument('--small-nodes',type=int,default=1)
    parser.add_argument('--small-ranks',type=int,default=4)
    parser.add_argument('--small-threshold',type=int,default=2048)
    for key in ('nodes','ranks','ranks-per-node','threads','group-nodes','group-ranks',
                'rank-memory-gib','node-memory-gib'):
        parser.add_argument('--'+key,type=int)
    parser.add_argument('--queue');parser.add_argument('--account')
    args=parser.parse_args()
    ab=load(args.package)
    if args.command=='prepare':
        require(args.point and args.work_root and args.queue and args.account,
                'prepare requires point, work-root, queue and account')
        prepare(ab,args)
        return 0
    require(args.attempt is not None, 'attempt required')
    attempt=args.attempt.resolve(strict=True)
    if args.command=='report': report(ab,attempt);return 0
    if args.command=='run': return run(ab,attempt)
    verify(ab,attempt)
    require(not (attempt/'external-started.json').exists(), 'attempt already ran')
    ab.write_new(attempt/'submission-started.json',{})
    print('Requesting Donau allocation...',flush=True)
    ab.native.step(attempt,'submission',['dsub','-s',str(attempt/'submit.sh')])
    print((attempt/'submission.log').read_text(),end='')
    return 0


if __name__=='__main__':
    try: sys.exit(main())
    except Exception as error:
        print('external-launch: '+str(error),file=sys.stderr)
        sys.exit(1)

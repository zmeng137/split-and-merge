"""One immutable, unlimited 54-site Donau performance run with per-layer evidence."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import uuid

from sam_lingsheng import submit as scheduler
from sam_lingsheng.validation import campaign
from sam_lingsheng.validation.bundle import sha256
from sam_lingsheng.validation.execution import run_step, write_new
from sam_lingsheng.validation.observations import collect
from tools.sam_donau_optimized import driver as accepted
from .configuration import deployment, job
from .qualification import manifest_names

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ('job.json', 'deployment.json', 'plan.json', 'plan.json.job.json',
          'verified-resources.json', 'submit.sh')


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def render_script(root, attempt, resources, queue, account):
    return scheduler.render(resources, str(attempt/'plan.json'),
        str(root/campaign.BINARIES[0]), str(root/'heavy-launch.sh'),
        queue, account, str(attempt/'submit.sh'), [])


def validate_memory_contract(document, resources):
    """Check the same declared allocation consumed by the native qualifier."""
    _,node_bytes=scheduler.memory_request(resources)
    checked(document['execution'].get('scheduler_allocation_limit_bytes')==node_bytes,
            'job scheduler memory limit differs from the Donau request')
    reserve=max(2<<30,(node_bytes+19)//20)
    usable=node_bytes-reserve
    checked(usable>0 and resources['node_memory_ceiling']<=usable and
            resources['rank_memory_ceiling']<=usable//resources['ranks_per_node'],
            'planned memory exceeds the granted allocation after the native five-percent reserve')
    return dict(scheduler_node_bytes=node_bytes,reserved_bytes=reserve,
                usable_node_bytes=usable,rank_memory_ceiling=resources['rank_memory_ceiling'])


def validate_allocation(text, resources):
    rows = [line.split() for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith('#')]
    rpn = resources['ranks_per_node']
    cpus = resources['threads_per_rank'] + resources['request']['budget']['auxiliary_threads']
    checked(len(rows) == resources['required_nodes'] and
            all(len(row) == 3 and row[1:] == [str(rpn*cpus),str(rpn)] for row in rows),
            'allocation must match planned node, CPU and replica counts')
    hosts = [row[0] for row in rows]
    checked(len(set(hosts)) == len(hosts), 'duplicate allocation host')
    _,node_bytes = scheduler.memory_request(resources)
    checked(max(resources['node_peak_bytes']) <= node_bytes and
            resources['node_memory_ceiling'] <= node_bytes,
            'planned node peak does not fit the frozen memory request')
    return hosts


def _live_profile_health(value):
    """Accept bounded detail loss only with explicit, consistent producer flags."""
    overflow = value.get('counter_overflow')
    checked(type(overflow) is int and overflow in (0, 1) and
            value.get('diagnostic_errors') == 0, 'profiler incomplete or overflowed')
    detail = value.get('operation_key_detail', {})
    checked(isinstance(detail, dict), 'invalid operation-key detail health')
    if 'non_detail_overflow' not in value:
        checked(overflow == 0 and detail.get('state') != 'frozen',
                'legacy profiler incomplete or overflowed')
        return False
    other = value['non_detail_overflow']
    checked(type(other) is int and other == 0, 'profiler non-detail counters invalid')
    frozen = detail.get('state') == 'frozen'
    checked(type(detail.get('record_capacity')) is int and
            detail['record_capacity'] > 0 and
            ((overflow == 1 and frozen and detail.get('reason') == 'capacity_exhausted') or
             (overflow == 0 and detail.get('state') == 'recording' and detail.get('reason') is None)),
            'inconsistent profiler detail capacity state')
    return frozen


def layer_profiles(directory, ranks, expected_layers=None):
    """Stream complete records; a partial final line is allowed only for progress."""
    completed = []
    frozen_ranks = []
    for rank in range(ranks):
        path = directory/f'rank-{rank:05d}.live.jsonl'
        layers = []
        detail_was_frozen = False
        if path.exists():
            with path.open('rb') as stream:
                for raw in stream:
                    if not raw.endswith(b'\n'):
                        checked(expected_layers is None, 'incomplete final profiler line')
                        break
                    checked(len(raw) <= 1<<20, 'profiler record exceeds bound')
                    value = json.loads(raw)
                    checked(value.get('rank') == rank, 'profiler rank identity mismatch')
                    frozen = _live_profile_health(value)
                    checked(not detail_was_frozen or frozen, 'profiler detail freeze was reset')
                    detail_was_frozen = frozen
                    if value.get('event') != 'layer_end':
                        continue
                    full = value.get('layer_profile', {})
                    layer = value['layer']
                    counters = full.get('counters', {})
                    prefix = full.get('exclusive_prefix', {})
                    checked(full.get('schema') == 'sam.layer_profile.v1' and
                            full.get('scope') == 'cumulative_through_completed_layer' and
                            full.get('completed_layer_count') == layer and
                            counters.get('logical_rank') == rank and counters.get('logical_size') == ranks and
                            counters.get('overflowed') == value['counter_overflow'] and
                            ('non_detail_overflow' not in value or
                             counters.get('non_detail_overflowed') is False) and
                            counters.get('regions',{}).get('layer_execution',{}).get('calls') == layer and
                            'native_mpi_all' in counters and 'semantic_transport' in counters,
                            'complete layer counters or identity missing')
                    categories = prefix.get('category_ns', {})
                    checked(prefix.get('available') is True and prefix.get('valid') is True and
                            categories and all(type(n) is int and n>=0 for n in categories.values()) and
                            sum(categories.values()) == prefix.get('covered_union_ns') ==
                            prefix.get('end_ns',0)-prefix.get('begin_ns',0),
                            'per-layer exclusive time is not conserved')
                    checked(layer == len(layers)+1, 'missing, duplicate or reordered layer profile')
                    layers.append(layer)
        if expected_layers is not None:
            checked(layers == list(range(1,expected_layers+1)), f'rank {rank}: missing completed layer profiles')
        completed.append(len(layers))
        if detail_was_frozen:
            frozen_ranks.append(rank)
    return dict(operation_key_detail_frozen_ranks=frozen_ranks,
                completed_layers_min=min(completed,default=0),
                completed_layers_max=max(completed,default=0), per_rank_completed_layers=completed,
                files=str(directory/'rank-*.live.jsonl'),
                scope='complete cumulative counters at each layer; adjacent differences give layer totals')


def step(attempt, name, argv, env=None):
    result = run_step(attempt, name, argv, None, cwd=ROOT, env=env)
    checked(result['status'] == 'passed', f'{name} failed; inspect {attempt/(name+".log")}')
    return result


def resources_from_binary(plan):
    result = subprocess.run([str(ROOT/campaign.BINARIES[0]),'verify-plan','--plan',str(plan)],
                            check=True,capture_output=True,text=True)
    checked(len(result.stdout) <= 16<<20, 'resource output exceeds bound')
    resources = json.loads(result.stdout)
    # The C++ authority chooses and verifies each task grid. The live runtime
    # binds that exact grid, including rectangular/transposed owner grids;
    # only the world preparation grid is selected by the default policy.
    manifest_names(resources)
    return resources


def prepare(args):
    accepted.bind_probe(args.baseline_root, args.accepted_probe)
    build = accepted.verify_build(ROOT)
    evidence = accepted.dependencies(ROOT,args.accepted_probe.resolve())
    attempt = ROOT/'runs'/'heavy54'/uuid.uuid4().hex
    attempt.mkdir(parents=True)
    write_new(attempt/'job.json',job(attempt,args.layers))
    write_new(attempt/'deployment.json',deployment())
    step(attempt,'planning',[str(ROOT/campaign.BINARIES[0]),'plan','--job',str(attempt/'job.json'),
        '--deployment',str(attempt/'deployment.json'),'--output',str(attempt/'plan.json')])
    resources = resources_from_binary(attempt/'plan.json')
    validate_memory_contract(scheduler.read_json(attempt/'job.json'),resources)
    write_new(attempt/'verified-resources.json',resources)
    scheduler.write_exclusive(attempt/'submit.sh',render_script(ROOT,attempt,resources,args.queue,args.account))
    request = dict(schema='sam.heavy54-attempt.v1',root=str(ROOT),source_commit=build['source_commit'],
        accepted_probe=str(args.accepted_probe.resolve()),dependencies=evidence,
        inputs={name:sha256(attempt/name) for name in FROZEN},layers=args.layers,queue=args.queue,account=args.account,
        time_limit_seconds=None,full_state_reference='not_available_for_54_sites',
        memory_basis='retained measured physical DDR, five percent reserve; current allocation checked at start')
    write_new(attempt/'attempt.json',request)
    print(attempt)


def verify(attempt):
    attempt.resolve().relative_to((ROOT/'runs'/'heavy54').resolve())
    request=scheduler.read_json(attempt/'attempt.json')
    checked(request.get('schema')=='sam.heavy54-attempt.v1' and request['root']==str(ROOT),
            'attempt belongs to another package')
    checked(set(request['inputs'])==set(FROZEN),'incomplete frozen inputs')
    for name,digest in request['inputs'].items():
        checked(sha256(attempt/name)==digest,'frozen input changed: '+name)
    checked(accepted.dependencies(ROOT,Path(request['accepted_probe']))==request['dependencies'],
            'build or accepted native evidence changed')
    build=accepted.verify_build(ROOT)
    checked(request['source_commit']==build['source_commit'], 'attempt source identity differs from build')
    checked(scheduler.read_json(attempt/'job.json')==job(attempt,request['layers']),
            'attempt circuit differs from requested heavy54 configuration')
    resources=scheduler.read_json(attempt/'verified-resources.json')
    validate_memory_contract(scheduler.read_json(attempt/'job.json'),resources)
    checked((attempt/'submit.sh').read_text()==render_script(ROOT,attempt,resources,request['queue'],request['account']),
            'submission differs from planned resources')
    return request,resources


def submit(attempt):
    verify(attempt)
    write_new(attempt/'submission-started.json',{})
    step(attempt,'submission',['dsub','-s',str(attempt/'submit.sh')])
    print((attempt/'submission.log').read_text(),end='')


def scalar_records(attempt, *, complete=False):
    values=[]
    path=attempt/'sam.log'
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if not line.endswith('\n'):
                    checked(not complete, 'incomplete final scalar line')
                    break
                if line.startswith('{"schema":"sam.layer_scalars.v1"'):
                    values.append(json.loads(line))
    return values


def validate_final(attempt,layers):
    output=attempt/'result'
    checked((output/'SUCCESS').is_file(),'SAM success publication missing')
    status=scheduler.read_json(output/'status.json')
    checked(status['status'] in ('Complete','CompletedWithWarnings'),'SAM result not complete')
    checkpoint=attempt/'checkpoints'/'FINAL.samdpc2'
    checked(checkpoint.is_file() and checkpoint.stat().st_size>0,'final MPS missing')
    checked(not list((attempt/'checkpoints').glob('layer-*.samdpc2')),'unexpected intermediate MPS')
    normalization=scheduler.read_json(output/'stage6'/'final_normalization.json')['record']
    before=normalization.get('measured_pre_normalization_norm2',0)
    scale=normalization.get('scale',0)
    checked(normalization.get('kind')=='AppliedNormalizationRecord' and math.isfinite(before) and
            math.isfinite(scale) and before>0 and scale>0 and abs(before*scale*scale-1)<=1e-10,
            'final normalization evidence invalid')
    scalars=scalar_records(attempt,complete=True)
    checked([row['completed_layer_count'] for row in scalars]==list(range(1,layers+1)),
            'per-layer scalar sequence incomplete')
    warnings=[row['completed_layer_count'] for row in scalars
              if row['hit_rank_cap'] and not row['tolerance_satisfied']]
    return dict(final_mps=str(checkpoint),final_mps_bytes=checkpoint.stat().st_size,
        scalar_layers=len(scalars),first_tolerance_warning_layer=min(warnings,default=None),
        maximum_chi=max(row['actual_max_chi'] for row in scalars),
        numerical_scope='SAM in-memory checks and normalized final publication; no independent full-state 54-site comparison',
        stage6_status=status['status'])


def run(attempt, *, verified=None, validate=None, finish=None, point="heavy54"):
    """Run the shared native pipeline, with explicit case validation callbacks.

    The caller may supply an already authenticated attempt; no mutable global
    configuration is replaced. Final comparison happens after SAM timing closes.
    """
    request,resources=verify(attempt) if verified is None else verified
    validate=validate_final if validate is None else validate
    write_new(attempt/'started.json',dict(ccs_job_id=os.environ.get('CCS_JOB_ID')))
    result=dict(schema='sam.heavy54-result.v1' if point=='heavy54' else 'sam.output-ab-result.v1',
                status='failed',point=point,time_limit_seconds=None)
    try:
        checked(os.environ.get('CCS_JOB_ID') and os.environ.get('CCS_ALLOC_FILE'),'requires Donau allocation')
        text=Path(os.environ['CCS_ALLOC_FILE']).read_text()
        hosts=validate_allocation(text,resources)
        replica_gib,node_bytes=scheduler.memory_request(resources)
        replica=replica_gib<<30
        write_new(attempt/'memory-contract.json',dict(source='frozen-dsub-resource-request',hosts=hosts,
            requested_bytes_per_replica=replica,requested_bytes_per_node=node_bytes,
            node_memory_ceiling=resources['node_memory_ceiling'],source_commit=request['source_commit']))
        launch,env=accepted.prepare_performance_site(ROOT,attempt,resources,dict(os.environ))
        context=attempt/'context'
        progress=attempt/'qualify-progress';progress.mkdir()
        env['SAM_QUALIFY_PROGRESS_DIR']=str(progress)
        launch+=['-x','SAM_QUALIFY_PROGRESS_DIR']
        step(attempt,'qualify',accepted.placement_checked_payload(launch,[str(ROOT/campaign.BINARIES[1]),
            '--planned-resource-plan',str(attempt/'plan.json'),'--planned-sam-binary',str(ROOT/campaign.BINARIES[0]),
            '--planned-output-dir',str(context)]),env)
        # All ranks require this shared directory before MPI initialization.
        profile=attempt/'profile';profile.mkdir(exist_ok=True)
        checked(not profile.is_symlink() and not any(profile.iterdir()),
                'performance profile root must be a fresh empty directory')
        live=attempt/'live';live.mkdir()
        telemetry=attempt/'io-memory';telemetry.mkdir()
        env['SAM_LIVE_PROBE_ROOT']=str(live)
        launch+=['-x','SAM_LIVE_PROBE_ROOT']
        command=[str(ROOT/campaign.BINARIES[0]),'run','--plan',str(attempt/'plan.json'),
            '--thread-api','kml','--platform-context',str(context/'context.json'),
            '--live-qualification',str(context/'live-qualification.json'),
            '--qualification-tool',str(ROOT/campaign.BINARIES[1]),
            '--performance-profile-root',str(attempt/'profile')]
        for name in manifest_names(resources):
            command+=['--group-qualification',str(context/name)]
        timed=step(attempt,'sam',accepted.placement_checked_payload(launch,command,telemetry=telemetry),env)
        result['sam_launch_wall_seconds']=timed['wall_seconds']
        result.update(validate(attempt,request['layers']))
        result['layers']=layer_profiles(live,resources['world_ranks'],request['layers'])
        observations=collect(attempt,resources,request['source_commit'],sha256(ROOT/campaign.BINARIES[0]))
        write_new(attempt/'observations.json',observations)
        checked(all(peak<=replica for peak in observations['per_rank_process_peak_rss_bytes']),
                'observed process RSS exceeds frozen scheduler memory request')
        result['profiler_status']='passed'
        if finish is not None:
            result.update(finish(attempt,request,resources))
        result['status']='completed'
    except Exception as error:
        result['error']=str(error)
    write_new(attempt/'result.json',result)
    print(json.dumps(result,indent=2))
    return 0 if result['status']=='completed' else 1


def report(attempt, *, stages=('sam','qualify')):
    resources=scheduler.read_json(attempt/'verified-resources.json')
    result=scheduler.read_json(attempt/'result.json') if (attempt/'result.json').exists() else {}
    state=dict(attempt=str(attempt),status=result.get('status','running_or_queued'))
    if (attempt/'live').exists():
        state.update(layer_profiles(attempt/'live',resources['world_ranks']))
    for name in stages:
        if (attempt/(name+'.json')).exists():
            value=scheduler.read_json(attempt/(name+'.json'))
            state['stage']=name;state['stage_status']=value['status'];break
    records=scalar_records(attempt)
    if records:
        state['latest_scalars']={k:v for k,v in records[-1].items() if k!='truncations'}
    if result: state['result']=result
    print(json.dumps(state,ensure_ascii=False,indent=2))


def main(argv=None):
    campaign.time_limit=lambda seconds: None
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('record-build');sub.add_parser('verify-build')
    create=sub.add_parser('prepare')
    create.add_argument('--baseline-root',type=Path,required=True)
    create.add_argument('--accepted-probe',type=Path,required=True)
    create.add_argument('--layers',type=int,choices=range(1,21),default=20)
    create.add_argument('--queue',default='q_shanghanshu');create.add_argument('--account',default='common')
    for name in ('verify','submit','run','report'):
        sub.add_parser(name).add_argument('--attempt',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.command=='record-build': campaign.record_build(ROOT);accepted.verify_build(ROOT)
    elif args.command=='verify-build': accepted.verify_build(ROOT)
    elif args.command=='prepare': prepare(args)
    elif args.command=='verify': verify(args.attempt.resolve())
    elif args.command=='submit': submit(args.attempt.resolve())
    elif args.command=='report': report(args.attempt.resolve())
    else: return run(args.attempt.resolve())
    return 0

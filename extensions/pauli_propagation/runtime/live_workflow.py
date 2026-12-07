"""Run a fixed-source MPO measurement on one forward allocation and an optional preparation allocation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import secrets
import subprocess
import threading
import time

from control_wire import admit_wire, sequence_fits
from live_measurement import LiveSource, MeasurementQueue, RankNeed, _allocation_bytes
from live_measurement_protocol import SavedSource, envelope_bytes, fields, read_optional
from live_placement import resident_teams
from moment_products import matched_saved_moments, require_ordinary_scope, saved_moments, validate_moment_scope
from operator_artifact_metadata import digest, integer, MAX_FILE, require
from preparation_pool import _pin, _put, _thread_placement, _wire, controller_room, run_preparation
from preparation_resources import admit_placement
from preparation_windows import compile_preparation, load_preparation_timeline, matched_source_step
from timeline_plan import aggregate_targets


def assemble_moments(timeline, ordinary, reverse_records, tolerance):
    require_ordinary_scope(timeline)
    expected = timeline['ordinary_steps']
    require(len(ordinary) == len(expected), 'ordinary moment count differs')
    rows = []
    for step, value in zip(expected, ordinary):
        require(type(value['step']) is int and value['step'] == step and
                all(type(value[k]) in (float, int) and math.isfinite(value[k]) for k in ('norm2','mz','mz2')) and
                value['norm2'] > 0 and abs(value['mz']) <= 1+tolerance and -tolerance <= value['mz2'] <= 1+tolerance,
                'ordinary moment boundary/value differs')
        rows.append(dict(target_step=step, physical_target_step=step, source_step=step, method='ordinary',
                         full_register=True, scope='full-register moments', matched_time=True, norm2=value['norm2'],
                         mz=value['mz'], mz2=value['mz2']))
    tail = aggregate_targets(timeline, reverse_records, ordinary[-1]['norm2'], imaginary_tolerance=tolerance)
    rows.extend(dict(value, physical_target_step=value['target_step'], method='reverse_mpo',
                     scope='full-register moments', matched_time=True) for value in tail)
    return rows


def _publish(folder, stem, value, cap):
    admit_wire(value,cap)
    raw = _wire(value)
    sha = _pin(raw)
    _put(folder/(stem+'.json'),raw)
    _put(folder/(stem+'.pin'),f'{sha}{len(raw):020d}\n'.encode('ascii'))
    return sha


def _wait(root, parts, filename, cap, guard):
    while True:
        value = read_optional(root, parts, filename, cap)
        if value is not None:
            return value
        guard()
        time.sleep(.015)


class _Preview:
    def __init__(self, root, guard):
        self.root = root
        self.guard = guard
        self.sequence = {}
        self.queue = None

    def __call__(self, team, source, tasks, cut):
        queue = self.queue
        attached = queue.teams[team.id]
        count = self.sequence.get(team.id,0)+1
        require(count <= (len(queue.pool.expected)+1)**3,'preview count exceeds expected-set bound')
        identity = dict(attached.identity(), preview=count, sequence=attached.sequence+1)
        body = dict(identity, action='preview', candidate_prefix_sites=cut, tasks=[])
        cap = min(queue.scratch,team.command_bytes)
        def values():
            return (queue.producer.task_wire(task,team.reader_limits,borrow_order=True) for task in tasks)
        if not sequence_fits(body,values(),cap):
            return None
        body['tasks'] = list(values())
        stem = 'preview-'+str(count)
        sha = _publish(self.root/team.id,stem,body,cap)
        self.sequence[team.id] = count
        needs = []
        for rank, member in enumerate(team.budgets):
            record = _wait(self.root,(team.id,),f'{stem}-rank-{rank}.json',queue.scratch,self.guard)
            fields(record,dict(identity,command_sha256=sha,local_rank=rank,rank=member['rank']),
                   'resident preview rank/command differs')
            needs.append(None if record['need'] is None else RankNeed(**record['need']))
        return None if None in needs else tuple(needs)


def _compact_options(options):
    # The native options object contains ASCII keys and integer/boolean settings.
    require(all(type(v) in (int,bool) or (type(v) is list and all(type(i) is int for i in v))
                for v in options.values()),'unsupported measurement option value')
    return _pin(json.dumps(options,sort_keys=True,separators=(',',':')).encode('ascii'))


def execute(spec, output, *, retained_bytes):
    started = time.monotonic()
    output = Path(output).absolute()
    deadline = spec['deadline']
    require(math.isfinite(deadline) and deadline > time.time(),'expired workflow deadline')
    allocation = spec['allocation']
    control = {k:spec[k] for k in ('controller_host','controller_bytes')}
    control['controller_cgroup'] = spec.get('controller_cgroup')
    room = controller_room(dict(control,hosts=allocation['hosts'],groups=allocation['groups'],
                                controller_retained_bytes=retained_bytes))
    timeline_cap = integer(spec['timeline_bytes'],1,MAX_FILE,'timeline cap')
    scratch = integer(spec['workflow_bytes'],1,MAX_FILE,'workflow metadata')
    require(timeline_cap+scratch <= room,'workflow metadata exceeds actual controller room')
    require(type(spec['reverse']) is bool,'reverse must be boolean')
    depth = spec['reverse_depth'] if spec['reverse'] else 0
    saved = spec.get('saved_state')
    selected_step = matched_source_step(spec)
    performance_only = spec.get('performance_only',False)
    sealed = spec.get('sealed_preparation')
    require(sealed is None or saved is not None, 'sealed preparation requires an explicit saved-state workflow')
    prepare_now = depth > 0 and sealed is None
    require(saved is None or depth > 0, 'saved source requires a reverse measurement window')
    timeline, physical_order = load_preparation_timeline(spec['program'],spec['program_sha256'],depth,spec.get('sites'),
        metadata_limit_bytes=timeline_cap,use_translation=spec.get('use_translation',False),with_source_order=True,
        source_step=selected_step)
    coverage = validate_moment_scope(timeline,spec.get('moment_scope','full_register'))
    source_step = timeline['source_step']
    if saved is None:
        require_ordinary_scope(timeline)
    elif not performance_only:
        fields(saved,dict(completed_steps=source_step,completed_operation=timeline['source_operation']),
               'saved state boundary differs from target program')
    parent_spec = spec['forward']
    prep_specs = spec['preparation']['teams'] if prepare_now else []
    require(not prepare_now or prep_specs, 'unprepared reverse operators require admitted preparation teams')
    require(_allocation_bytes(allocation,[parent_spec,*prep_specs]) <= scratch,
            'joint forward and preparation inventory exceeds controller scratch')
    placement = admit_placement(allocation,[parent_spec,*prep_specs],[])
    parent = placement['teams'][0]
    for budget in parent['budgets']:
        budget['cpus'].sort()
    plan = None
    preparation = None
    if depth:
        compiler_cap = integer(spec['compiler_bytes'],1,MAX_FILE,'compiler metadata')
        require(compiler_cap+timeline_cap+scratch <= room,'compile metadata exceeds actual controller room')
        plan = compile_preparation(timeline,physical_order,metadata_limit_bytes=compiler_cap)
        prep_budget = integer(spec['preparation']['controller_bytes'],1,room,'preparation controller share') if prepare_now else 0
        require(prep_budget+timeline_cap+scratch+plan['metadata']['retained_bound_bytes'] < room,
                'simultaneous controller metadata exceeds physical capacity')
        # Both controller activities execute on this host/cgroup. Partition their shared entitlement.
        preparation = dict(placement,teams=placement['teams'][1:],**control)
        # Shared input/placement is retained by the orchestration share; _Pool separately charges the plan.
        preparation.update(controller_bytes=prep_budget,controller_retained_bytes=0)
    output.mkdir(parents=True,exist_ok=False)
    session = secrets.token_hex(32)
    runtime = dict(session=session, program=str(Path(spec['program']).absolute()),program_sha256=spec['program_sha256'],
        depth=depth,source_step=source_step,source_operation=timeline['source_operation'],output=str(output),
        deadline=deadline,forward=parent)
    if depth:
        runtime.update(plan=plan['sha256'],generation_sha256=plan['generation_sha256'])
    if saved is not None:
        if sealed is not None:
            require(plan['sha256'] == sealed['plan_sha256'], 'reused preparation plan differs')
        operator_reference = dict(program_sha256=spec['program_sha256'],source_step=source_step,
                                  source_operation=timeline['source_operation'])
        if not performance_only:
            operator_reference.update(program=runtime['program'],physical_order=list(physical_order))
        runtime.update(saved_state=saved,performance_only=performance_only,operator_reference=operator_reference,
            program=saved['program'],program_sha256=saved['program_sha256'],
            source_step=saved['completed_steps'],source_operation=saved['completed_operation'])
    config_pin = _publish(output,'run',runtime,scratch)
    config = output/'run.json'
    bootstrap = envelope_bytes(config.stat().st_size)
    require(all(bootstrap<=min(b['max_tensor_bytes'],b['max_total_bytes']) for b in parent['budgets']),
            'parent bootstrap exceeds physical rank quota')
    abort = threading.Event()
    pool = ThreadPoolExecutor(max_workers=1) if prepare_now else None
    job = process = None
    terminal = prep = None
    stages = {}
    def guard():
        if time.time()>=deadline:
            raise TimeoutError('live workflow absolute deadline')
        if process is not None and process.poll() not in (None,0):
            raise RuntimeError(f'forward launcher exited {process.returncode}')
        if job is not None and job.done():
            state = job.result()
            require(state['status']=='SEALED' and state['terminal_published'],'preparation failed: '+str(state['reason'])[:384])
    def waiting_for_parent():
        guard()
        require(process.poll() is None,'parent launcher exited before required native receipt')
    try:
        if prepare_now:
            job = pool.submit(run_preparation,plan,preparation,output/'preparation',deadline=deadline,cancelled=abort.is_set)
        argv = parent['launch_argv']
        require(type(argv) is list and argv and all(type(arg) is str and arg for arg in argv),'invalid forward launcher argv')
        with (output/'forward.log').open('xb') as log:
            process = subprocess.Popen([*argv,str(config),config_pin,str(config.stat().st_size),str(bootstrap)],
                                       stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        if depth:
            handoff = _wait(output,(),'source.json',scratch,waiting_for_parent)
            data = dict(handoff['source'])
            fields(data,dict(source_step=runtime['source_step'],source_operation=runtime['source_operation'],
                generation_sha256=plan['generation_sha256'],program_sha256=runtime['program_sha256']),
                'actual live source boundary differs')
            descriptor_wire = handoff['descriptor_wire'].encode('utf-8')
            require(_pin(descriptor_wire)==data['instance_sha256'],'live source descriptor pin differs')
            desc = json.loads(descriptor_wire)
            fields(desc,dict(session=session,config=config_pin,step=runtime['source_step'],operation=runtime['source_operation']),
                   'live source session/config differs')
            for key in ('physical_order','widths','bonds'):
                data[key] = tuple(data[key])
            if saved is not None:
                fields(data,dict(state_manifest_sha256=saved['manifest_sha256'],operator_program_sha256=spec['program_sha256'],
                    operator_source_step=source_step,operator_source_operation=timeline['source_operation']),
                    'saved state/operator provenance differs')
                fields(desc,dict(measurement_scope='saved_state_performance' if performance_only else 'saved_state_matched',
                                 matched_time=not performance_only,state_manifest_sha256=saved['manifest_sha256'],
                                 operator_reference=runtime['operator_reference']), 'saved measurement identity differs')
            source = (LiveSource if saved is None else SavedSource)(**data)
            require(source.physical_order==physical_order,'live spin order differs from preparation')
            rooms = []
            for rank in range(len(parent['ranks'])):
                rec = _wait(output,(),f'room-{rank}.json',scratch,waiting_for_parent)
                fields(rec,dict(instance=source.instance_sha256,local_rank=rank),'source headroom identity differs')
                rooms.append(rec)
            teams = resident_teams(parent,spec['measurement'],desc['shapes'],rooms,len(plan['bindings']))
            _publish(output,'topology',dict(session=session,instance=source.instance_sha256,teams=teams),
                     min(scratch,parent['callback_bytes']))
            for team in teams:
                record = _wait(output,(),f'layout-{team["id"]}.json',scratch,waiting_for_parent)
                fields(record,dict(source_instance_sha256=source.instance_sha256),'resident layout/source differs')
                team['layout_sha256'] = digest(record['layout_sha256'])
                team['options_sha256'] = _compact_options(team['measurement'])
            stages['resident_teams_ready_for_config_seconds'] = time.monotonic()-started
            bridge = _Preview(output/'inbox',waiting_for_parent)
            artifact_root = output/'preparation' if sealed is None else sealed['root']
            seal = None if sealed is None else sealed['authority']
            queue = MeasurementQueue(plan,artifact_root,output/'inbox',allocation,teams,source,
                deadline=deadline,controller_host=control['controller_host'],controller_cgroup=control['controller_cgroup'],
                controller_bytes=control['controller_bytes']-prep_budget,
                controller_retained_bytes=retained_bytes+scratch+timeline_cap,admit_query=bridge,
                expectation_tolerance=spec['tolerance'],observation_limit=spec.get('observation_limit',0),sealed_producer=seal,
                source_descriptor=desc,compiled_cache_bytes=spec['measurement']['measurement'].get('compiled_cache_bytes',64<<20)
                    if spec['measurement']['measurement'].get('compiled_columns',True) else 0)
            bridge.queue = queue
            for team in teams:
                key=team['id']
                info=queue.configs[key]
                _publish(output/'inbox'/key,'attach',dict(instance=source.instance_sha256,team=key,
                    layout=team['layout_sha256'],sha256=info['sha256'],length=info['length'],
                    metadata_bytes=info['metadata_bytes']),min(scratch,team['command_bytes']))
            terminal = queue.run(check_owner=guard)
            require(terminal['status']=='PASS' and terminal['terminal_published'],'resident queue failed: '+str(terminal['reason']))
            prep = job.result() if job is not None else None
        while process.poll() is None:
            guard()
            time.sleep(.025)
        guard()
        rank_rows = []
        peaks = {}
        for rank, rank_id in enumerate(parent['ranks']):
            budget=parent['budgets'][rank]
            final = read_optional(output,(),f'finalize-{rank}.json',scratch)
            fields(final or {},dict(session=session,parent_rank=rank,exit=0),'missing parent finalize receipt')
            rec = read_optional(output,(),f'parent-{rank}.json',scratch)
            fields(rec or {},dict(session=session,parent_rank=rank,allocation_rank=rank_id,source_step=runtime['source_step'],
                                  ordinary_count=source_step+1 if saved is None else 0,host=budget['host'],cgroup=budget['cgroup'],
                                  library_threads=budget['threads']),'parent rank completion or placement differs')
            require(_thread_placement([rec['main_mask']],dict(threads=1,cpus=budget['cpus'])) and
                    _thread_placement(rec['thread_masks'],budget),'parent thread binding exceeds admitted CPUs')
            rank_rows.append(rec)
            key = (rec['host'],rec['cgroup'])
            peak = rec['cgroup_peak']
            if peak is not None:
                peaks[key] = max(peak,peaks.get(key) or 0)
            else:
                peaks.setdefault(key,None)
        ordinary = []
        for i in timeline['ordinary_steps'] if saved is None else []:
            row = read_optional(output,(),f'moment-{i}.json',scratch)
            fields(row or {},dict(session=session,step=i),'ordinary moment missing')
            ordinary.append(row)
        records = []
        if terminal:
            for logical, row in terminal['finished'].items():
                request = plan['bindings'][logical]['request']
                records.append(dict(target_step=row['target_step'],query_id=row['query_id'],value=row['value'],
                                    physical_sha256=request.physical_sha256,status='PASS',seconds=row['suffix_seconds']))
        output_started = time.monotonic()
        if saved is None:
            rows = assemble_moments(timeline,ordinary,records,spec['tolerance'])
        elif performance_only:
            rows = []
        else:
            rows = matched_saved_moments(timeline,records,source,spec['tolerance'])
        stages.update(forward_wall_seconds=max(r['forward_wall_seconds'] for r in rank_rows),
            max_rank_evolution_seconds=max(r['evolution_seconds'] for r in rank_rows),
            max_rank_ordinary_seconds=max(r['ordinary_seconds'] for r in rank_rows),
            max_rank_state_export_seconds=max(r.get('state_export_seconds',0) for r in rank_rows),
            max_rank_profile_publication_seconds=max(r.get('profile_publication_seconds',0) for r in rank_rows),
            max_rank_profile_serialization_seconds=max(r.get('profile_serialization_seconds',0) for r in rank_rows))
        if prep:
            stages.update(preparation_wall_seconds=prep['wall_s'],preparation_node_hours=prep['node_hours'],
                          measurement_queue_wall_seconds=terminal['wall_seconds'])
        if saved is not None:
            stages.update(restore_wall_seconds=stages.pop('forward_wall_seconds'),forward_wall_seconds=0,
                measurement_queue_wall_seconds=terminal['wall_seconds'])
            if prep is None:
                stages['preparation_wall_seconds']=0
            require(all(r['evolution_seconds']==r['ordinary_seconds']==0 for r in rank_rows),
                    'saved measurement unexpectedly executed forward work')
        result = dict(status='PASS',session=session,source_step=source_step,final_target_step=timeline['final_step'],
                      moments=rows,coverage=coverage,reverse_queries=len(records),launcher_exit=process.returncode,finalized_ranks=len(rank_rows),
                      cgroups=[dict(host=h,cgroup=c,peak=b,memory_status='OBSERVED' if b is not None else 'NOT_VERIFIED')
                               for (h,c),b in peaks.items()],stages=stages)
        if saved is not None:
            result.update(measurement_scope=desc['measurement_scope'],matched_time=desc['matched_time'],
                          state_manifest_sha256=saved['manifest_sha256'],source_program_sha256=runtime['program_sha256'],
                          operator_reference=runtime['operator_reference'])
        if saved is not None and performance_only:
            result.update(physical_target_step=None,
                performance_moments=saved_moments(timeline,records,source.norm2,runtime['source_step'],spec['tolerance']),
                source_step=runtime['source_step'],final_target_step=None,queries=[dict(
                    operator_target_step=r['target_step'],query_id=r['query_id'],value=r['value'],
                    physical_sha256=r['physical_sha256'],seconds=r['seconds']) for r in records])
        _put(output/'moments.json',_wire(rows))
        if saved is not None and performance_only:
            _put(output/'performance-moments.json',_wire(result['performance_moments']))
        stages.update(output_seconds=time.monotonic()-output_started,total_wall_seconds=time.monotonic()-started)
        _put(output/'result.json',_wire(result))
        return result
    except BaseException as error:
        abort.set()
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        _put(output/'failure.json',_wire(dict(session=session,status='FAILED',reason=str(error)[:1024],
                                              elapsed_seconds=time.monotonic()-started)))
        raise
    finally:
        if pool:
            pool.shutdown(wait=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    parser.add_argument('sha256')
    parser.add_argument('bootstrap_bytes',type=int)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    size=args.spec.stat().st_size
    require(envelope_bytes(size)<=args.bootstrap_bytes,'workflow input metadata exceeds bootstrap')
    with args.spec.open('rb') as f:
        raw=f.read(size)
        require(len(raw)==size and not f.read(1) and _pin(raw)==digest(args.sha256),'workflow input pin differs')
    print(execute(json.loads(raw),args.output,retained_bytes=envelope_bytes(size))['status'])


if __name__=='__main__':
    main()

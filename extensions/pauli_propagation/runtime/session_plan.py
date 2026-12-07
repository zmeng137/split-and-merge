"""Prepare exact compiled suffixes and bind ready operators to saved forward states."""
import hashlib
import json
from pathlib import Path

from coordinator import publish
from pilot_plan import MANIFEST_INPUT_LIMIT, PROGRAM_INPUT_LIMIT, _operator, _read_restore_input, require
from prepare import circuit_layers, evolve_depths, write_operator
from queries import selected_queries, validate_depths
from scheduling import estimate


def load_program(program_path, program_sha256, target_step):
    raw = _read_restore_input(program_path, PROGRAM_INPUT_LIMIT, 'program')
    return _normalize_program(_decode_pinned_program(raw, program_sha256), target_step)


def _decode_pinned_program(raw, program_sha256):
    """Authenticate caller-admitted program bytes before parsing."""
    require(hashlib.sha256(raw).hexdigest() == program_sha256, 'compiled program SHA differs')
    return json.loads(raw)


def _normalize_program(program, target_step):
    """Build physical layers from a caller-authenticated, allocation-admitted program."""
    last_step = program['spec']['evolution']['steps']
    require(type(target_step) is int and 0 <= target_step <= last_step, 'target step outside program')
    layers = circuit_layers(program)
    boundaries = {}
    for index, op in enumerate(program['operations']):
        if op['kind'] == 'measurement':
            require(op['step'] not in boundaries, 'duplicate program measurement boundary')
            boundaries[op['step']] = index
    require(target_step in boundaries, 'target has no program measurement boundary')
    return program, layers, boundaries


def suffix_windows(program, layers, boundaries, target_step, depths):
    windows = {}
    operations = program['operations']
    for depth in depths:
        start = target_step-depth
        require(start >= 0 and start in boundaries, 'suffix has no source measurement boundary')
        lo, hi = boundaries[start], boundaries[target_step]
        require(lo <= hi, 'invalid suffix boundary order')
        for index in range(lo+1, hi):
            op = operations[index]
            require(op['kind'] in ('rx','zz','merge','split','center','permute','measurement'),
                    'unsupported operation in compiled suffix')
            if op['kind'] in ('rx','zz'):
                require(start <= op['step'] < target_step and op['step'] in boundaries and
                        op['step']+1 in boundaries and boundaries[op['step']] < index < boundaries[op['step']+1],
                        'physical gate outside its measurement interval')
        for index, op in enumerate(operations):
            if op['kind'] in ('rx','zz') and start <= op['step'] < target_step:
                require(lo < index < hi, 'compiled suffix omits physical operations')
        windows[depth] = layers[start:target_step]
    return windows


def require_translation(rows, layers):
    def translate(site):
        return (site//rows)*rows+(site%rows+1)%rows

    for layer in layers:
        shifted = sorted(sorted(map(translate, edge)) for edge in layer['edges'])
        require(shifted == layer['edges'], 'suffix does not preserve row translation')


def prepare_suffixes(destination, program_path, program_sha256, target_step, depths, sites,
                     *, use_translation=False):
    """Publish one prepared bundle using only the frozen program and query selection."""
    depths = validate_depths(depths)
    program, layers, boundaries = load_program(program_path, program_sha256, target_step)
    windows = suffix_windows(program, layers, boundaries, target_step, depths)
    geometry = layers[0]
    rows, columns = geometry['rows'], geometry['columns']
    if use_translation:
        require_translation(rows, windows[max(depths)])
    plan = selected_queries(rows, columns, sites, use_translation=use_translation)
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=False)
    tasks = []
    for query in plan['queries']:
        for arrays, receipt in evolve_depths(geometry, windows[max(depths)], depths,
                                             query['sites'], 1e-13, 4*2**30):
            tasks.append(write_operator(out, query, arrays, receipt))
    manifest = dict(schema='sam.mpo_measurement.suffix_bundle.v1', program_sha256=program_sha256,
                    target_step=target_step, depths=list(depths), plan=plan, tasks=tasks,
                    preparation_timing='cumulative per observable; earlier reverse steps shared across depths')
    # This is the ready marker. A partial directory is never handed to a consumer.
    publish(out/'suffixes.json', manifest)
    return manifest


def bind_suffix(directory, program_path, program_sha256, manifest_path, complete_path, target_step):
    """Bind the reference suffix bundle for a natural single-column checkpoint.

    The native live_workflow entry plans operators in the restored site's order.
    This reference bundle uses natural order and its corresponding cost model.
    """
    program, layers, boundaries = load_program(program_path, program_sha256, target_step)
    raw = _read_restore_input(manifest_path, MANIFEST_INPUT_LIMIT, 'manifest')
    manifest_sha256 = hashlib.sha256(raw).hexdigest()
    checkpoint = json.loads(raw)
    complete = json.loads(_read_restore_input(complete_path, 4096, 'COMPLETE marker'))
    require(checkpoint['schema']=='sam.zn_mps.checkpoint.v2' and checkpoint['complete'] is True and
            checkpoint['measurement_completed'] is True and
            complete==dict(schema='sam.zn_mps.checkpoint.complete.v2', manifest_sha256=manifest_sha256) and
            checkpoint['provenance']['program_sha256']==program_sha256,
            'incomplete or unauthenticated forward checkpoint')
    source = checkpoint['state']
    step = source['completed_steps']
    position = source['completed_operation']
    require(type(step) is int and 0 < step <= target_step and type(position) is int and
            boundaries.get(step)==position and source['completed_evolution_operation']==position-1,
            'checkpoint boundary differs from compiled program')
    rows, columns = layers[0]['rows'], layers[0]['columns']
    order = list(range(1,columns+1))
    boundary = program['operations'][position]['after']
    require(source['physical_column_order']==order and boundary['columns']==[[x] for x in order] and
            type(source['center']) is int and source['center']==boundary['center'] and
            0 <= source['center'] < columns and
            type(source['total_charge']) is int and source['total_charge']==0 and
            'column_groups' not in source and len(checkpoint['bonds'])==columns+1,
            'checkpoint layout differs from native measurement contract')
    directory = Path(directory).resolve()
    ready = directory/'suffixes.json'
    require(ready.is_file(), 'suffix bundle is not ready')
    raw_bundle = _read_restore_input(ready, MANIFEST_INPUT_LIMIT, 'suffix bundle manifest')
    bundle = json.loads(raw_bundle)
    require(bundle['schema']=='sam.mpo_measurement.suffix_bundle.v1' and
            bundle['program_sha256']==program_sha256 and bundle['target_step']==target_step,
            'suffix bundle program or target differs')
    depth = target_step-step
    depths = validate_depths(bundle['depths'])
    require(depth in depths, 'checkpoint step has no prepared suffix')
    windows = suffix_windows(program, layers, boundaries, target_step, (depth,))
    plan = bundle['plan']
    expected_plan = selected_queries(rows, columns, plan['sites'], use_translation=plan['use_translation'])
    require(plan==expected_plan, 'suffix bundle query coverage differs')
    if plan['use_translation']:
        require_translation(rows, windows[depth])
    queries = {query['id']:query for query in plan['queries']}
    expected = {f'depth{d}-{qid}' for d in depths for qid in queries}
    records = bundle['tasks']
    require(len(records)==len(expected) and {task['id'] for task in records}==expected,
            'missing operator or duplicate operator identity')
    tasks = []
    for task in records:
        qid, d = task['query_id'], task['depth']
        require(type(d) is int and d in depths and qid in queries and
                task['id']==f'depth{d}-{qid}' and task['path']==task['id']+'.json',
                'suffix task identity differs')
        if d != depth:
            continue
        path = directory/task['path']
        require(path.is_file(), 'missing operator: '+task['id'])
        ds, _, _ = _operator(path, task, queries[qid], rows*columns)
        cost = estimate(checkpoint['bonds'], ds, rows)
        tasks.append(dict(id=task['id'], query_id=qid, depth=depth, path=str(path), sha256=task['sha256'],
                          work=cost['work'], logical_environment_bytes=cost['environment_bytes'],
                          expectation_contract=dict(kind='hermitian_unit_norm',relative_tolerance=1e-10)))
    return dict(schema='sam.mpo_measurement.suffix_handoff.v1', status='READY_FOR_ADMISSION',
                checkpoint_step=step, target_step=target_step, depth=depth, plan=plan, tasks=tasks,
                manifest_sha256=manifest_sha256, program_sha256=program_sha256,
                bundle_sha256=hashlib.sha256(raw_bundle).hexdigest(),
                memory_scope='logical environments only; native allocation and restore admission still required',
                target_scope='unitary suffix on checkpoint state; MPO compression applies')

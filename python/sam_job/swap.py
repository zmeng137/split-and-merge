"""Canonical open-MPS swap adapter for the authenticated submit workflow.

Scientific planning remains C++ authority. This adapter verifies persisted
completion, provenance and every final shard; it does not validate physics.
"""
import csv
import json
import math
import os
from .io import positive, read_json, require, sha256
from .native_publication import document
from .native_output import _local_extent, _rows

def context_directory(attempt):
    from pathlib import Path
    return Path(str(attempt/'plan.json')+'.context')





def direct_sam_command(binary, attempt):
    return [str(binary), 'run', '--plan', str(attempt/'plan.json'), '--thread-api', 'kml',
            '--performance-profile-root', str(attempt/'profile')]


def recorded_sam_command(binary, attempt):
    """Keep the exact authenticated command of a previously prepared attempt."""
    expected = direct_sam_command(binary, attempt)
    legacy = list(expected)
    legacy[1] = 'swap-run'
    recorded = read_json(attempt/'sam-command.json')['argv']
    require(recorded in (expected, legacy), 'SAM command changed')
    return recorded


KINDS = {name: i for i, name in enumerate(
    ('initialize', 'center', 'merge', 'permute', 'split', 'rx', 'zz', 'measurement'))}
COLUMNS = ('step', 'time', 'norm2', 'mz', 'mz2', 'measurement_seconds', 'direction',
           'panels', 'gemm_calls', 'packing_seconds', 'gemm_seconds', 'reduction_seconds')

ALLOCATION_FILE = 'allocation-summary.json'




def allocation_summary(resources, plan_sha256, scientific_plan_sha256):
    """Presentation of admitted resources, never a second resource calculator."""
    budget = resources['request']['budget']
    return dict(schema='sam.swap.allocation_summary.v1', plan_sha256=plan_sha256,
                scientific_plan_sha256=scientific_plan_sha256,
                **{key: resources[key] for key in ('required_nodes', 'world_ranks',
                   'threads_per_rank', 'ranks_per_node', 'rank_memory_ceiling', 'node_memory_ceiling')},
                allocated_compute_thread_capacity=resources['world_ranks']*resources['threads_per_rank'],
                compute_capacity_scope='allocated-WORLD-RxT-including-storage-only-ranks-excluding-auxiliary-threads',
                planned_rank_peak_bytes=resources['rank_peak_bytes'],
                planned_node_peak_bytes=resources['node_peak_bytes'],
                configured_allocation_bytes_per_node=budget['node_memory_bytes'],
                configured_allocation_bytes_per_rank=budget['rank_memory_bytes'],
                memory_status='PLANNED_NOT_MEASURED', memory_authority='resources-from-generated-plan',
                rank_ceiling_scope='compatibility-node-bound-not-independent-rank-quota',
                resource_status='ESTIMATED_NOT_MEASURED')


def planning_command(binary, attempt):
    capacity = read_json(attempt/'deployment.json')['budget'].get('performance_profile_interval_capacity')
    if capacity is None:
        value = os.environ.get('SAM_PROFILE_INTERVAL_CAPACITY', '2000000')
        require(value.isascii() and value.isdecimal(), 'invalid SAM_PROFILE_INTERVAL_CAPACITY')
        capacity = int(value)
    require(type(capacity) is int and 1 <= capacity <= 8000000,
            'profile interval capacity must be an integer in [1, 8000000]')
    return [str(binary), 'plan', '--job', str(attempt/'job.json'),
            '--deployment', str(attempt/'deployment.json'), '--output', str(attempt/'plan.json'),
            '--result-root', str(attempt/'result'),
            '--scientific-plan', str(attempt/'scientific-plan.json'), '--performance-profile',
            '--performance-profile-capacity', str(capacity)]


def counts(plan):
    program = plan['scientific_plan']
    return dict(job_kind='swap', steps=positive(program['spec']['evolution']['steps'], 'steps'),
                compiled_entries=len(program['operations']))


def validate_plan(attempt, job, plan):
    require(plan.get('schema') in ('sam.lingsheng.swap_job_plan.v1', 'sam.lingsheng.swap_job_plan.v2'), 'unexpected swap plan schema')
    if plan['schema'].endswith('.v2'):
        require(plan.get('resource_diagnostics') == 'mps-slices-omitted-v1' and plan['resources']['mps_slices'] == [], 'invalid compact swap diagnostics')
    execution = plan['execution']
    require(execution['output_root'] == str(attempt/'result') and
            execution['platform_context'] == str(context_directory(attempt)/'context.json'),
            'swap execution paths differ from fresh attempt')
    expected_deployment = read_json(attempt/'deployment.json')
    expected_deployment['budget']['performance_profile_enabled'] = True
    # Keep old prepared attempts valid; new commands freeze the exact capacity.
    argv = read_json(attempt/'planning-command.json')['argv']
    flag = '--performance-profile-capacity'
    if flag in argv:
        require(argv.count(flag) == 1 and argv.index(flag)+1 < len(argv), 'invalid frozen profile capacity')
        value = argv[argv.index(flag)+1]
        require(value.isascii() and value.isdecimal() and 1 <= int(value) <= 8000000,
                'invalid frozen profile capacity')
        expected_deployment['budget']['performance_profile_interval_capacity'] = int(value)
    require(plan['deployment'] == expected_deployment, 'swap deployment binding mismatch')
    companion = read_json(attempt/'plan.json.job.json')
    program = plan['scientific_plan']
    require(program.get('schema') == 'sam.swap_program.v1' and
            companion == program['spec'] == job, 'swap plan differs from exact ordered scientific input')
    count = counts(plan)
    operations = program['operations']
    require(operations and operations[0]['kind'] == 'initialize' and
            operations[-1]['kind'] == 'measurement' and
            [op['step'] for op in operations if op['kind'] == 'measurement'] == list(range(count['steps']+1)),
            'swap compiled measurement cadence incomplete')
    require(all(op['kind'] in KINDS for op in operations), 'unknown swap operation')




def _uint(value, minimum=0):
    require(type(value) is int and minimum <= value < 1 << 64, 'invalid unsigned swap metadata')
    return value


def _number(value, nonnegative=False):
    require(type(value) in (int, float) and math.isfinite(value) and
            (not nonnegative or value >= 0), 'invalid finite swap metadata')
    return value


def _safe_file(path, size=None):
    require(path.is_file() and not path.is_symlink() and
            (size is None or path.stat().st_size == size), 'swap output file missing, unsafe, or wrong length')
    return path


def _rank_records(path):
    _safe_file(path)
    require(path.stat().st_size <= 16 << 20, 'swap rank metadata exceeds bound')
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'duplicate swap rank metadata key')
            result[key] = value
        return result
    def constant(value):
        raise ValueError('nonfinite swap rank metadata')
    def finite_float(value):
        return _number(float(value))
    value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=pairs,
                       parse_constant=constant, parse_float=finite_float)
    require(isinstance(value, list), 'swap rank metadata must be an array')
    return value

def _identity(summary, manifest, plan, receipt, plan_path, binary_path):
    binary_digest = receipt['binary_sha256'] if 'binary_sha256' in receipt else sha256(binary_path)
    expected = dict(program_fingerprint=plan['scientific_plan']['fingerprint'], plan_sha256=sha256(plan_path),
                    source_commit=receipt['source_commit'], executable_sha256=binary_digest)
    require(all(summary.get(k) == manifest.get(k) == v for k, v in expected.items()),
            'swap producer/plan/program identity mismatch')
    require(isinstance(summary.get('provider_identity'), str) and summary['provider_identity'] and
            summary['provider_identity'] == manifest.get('provider_identity'), 'swap provider identity mismatch')


def _storage_grid(owner, shape, tile, *, prefer_owner_grid=False):
    original = [owner['process_rows'], owner['process_cols']]
    row = [1, len(owner['ranks'])]
    def score(grid):
        active = math.prod(min((n+tile-1)//tile, count) for n, count in zip(shape, grid))
        def extent(n, count):
            blocks, tail = divmod(n, tile)
            return (blocks//count)*tile + min(tile, (blocks % count)*tile+tail)
        peak = math.prod(extent(n, count) for n, count in zip(shape, grid))
        return active, -peak
    original_score, row_score = score(original), score(row)
    if prefer_owner_grid and original_score[0] == row_score[0] == len(owner['ranks']):
        return original
    return row if row_score > original_score else original


def _frozen_storage(plan):
    """Index the plan's storage generations once, without replaying NEXT."""
    policy = plan['execution'].get('native_storage_grid_policy', 'owner-or-row-v1')
    require(policy in ('owner-or-row-v1', 'owner-or-row-next-v1'), 'unknown swap storage grid policy')
    request = plan['resources'].get('request', {})
    pool = request.get('resident', {}).get('operation_pool', False)
    require(type(pool) is bool and (policy != 'owner-or-row-next-v1' or pool),
            'swap NEXT storage policy requires operation pool')
    if not pool:
        return None  # Legacy publication keeps its original grid selection.
    memory_policy = request.get('native_resident_memory', {}).get('storage_grid_policy') or 'owner-or-row-v1'
    require(memory_policy == policy, 'swap execution/memory storage policy mismatch')
    records = plan.get('storage_bindings')
    require(isinstance(records, list) and records, 'swap frozen storage bindings missing')
    result = {}
    operations = plan['scientific_plan']['operations']
    rows = plan['scientific_plan']['spec']['grid']['rows']
    for storage in records:
        sid = _uint(storage['storage_id'], 1)
        ordinal = _uint(storage['operation']); block = _uint(storage['block'])
        require(sid not in result and ordinal < len(operations), 'duplicate/invalid swap storage generation')
        columns = operations[ordinal]['after']['columns']
        require(block < len(columns) and storage['columns'] == columns[block],
                'swap storage generation columns/position mismatch')
        bound = storage['bound']
        require(_uint(bound['id'], 1) == sid and _uint(bound['left'], 1) and _uint(bound['right'], 1) and
                _uint(bound['physical'], 1) == 2**(rows*len(storage['columns'])),
                'swap frozen storage bound invalid')
        require(('prefer_owner_grid' in storage) == (policy == 'owner-or-row-next-v1') and
                type(storage.get('prefer_owner_grid', False)) is bool,
                'swap storage grid preference differs from frozen policy')
        axes = storage['row_axes']; other = storage['column_axes']
        require(isinstance(axes, list) and axes and isinstance(other, list) and other and
                all(type(axis) is int for axis in axes+other) and
                sorted(axes+other) == list(range(rows*len(storage['columns'])+2)),
                'swap frozen storage axis permutation invalid')
        _uint(storage['tile'], 1); _uint(storage['owner_id'], 1)
        result[sid] = storage
    return result


def _operation_storage(binding, frozen):
    if frozen is None:
        return None
    ids = binding.get('after_storage')
    require(isinstance(ids, list) and len(ids) == len(binding['after_owners']),
            'swap operation storage bindings incomplete')
    require(all(type(sid) is int and sid in frozen for sid in ids), 'swap operation storage generation missing')
    return [frozen[sid] for sid in ids]


def _blocks(records, expected, spec, resources, owner_ids, *, storage=None, ordinal=None):
    columns = expected['columns']
    require(len(records) == len(columns) and records, 'swap block count mismatch')
    require(sorted(c for block in columns for c in block) == list(range(1, spec['grid']['columns']+1)),
            'swap column coverage mismatch')
    require(len(owner_ids) == len(records), 'swap authenticated owner count mismatch')
    require(storage is None or len(storage) == len(records), 'swap frozen storage count mismatch')
    owner_map = {owner['id']: owner for owner in resources['resident_owners']}
    last = 1
    geometry = []
    for index, (block, group) in enumerate(zip(records, columns)):
        sites = [(c-1)*spec['grid']['rows']+r for c in group for r in range(spec['grid']['rows'])]
        layout = block['layout']; extents = layout['extents']
        rows, cols = layout['row_axes'], layout['column_axes']
        require(block['sites_low_bit_first'] == sites and len(extents) == len(sites)+2 and
                extents[1:-1] == [2]*len(sites) and all(type(v) is int and v > 0 for v in extents) and
                extents[0] == last and (index+1 < len(records) or extents[-1] == 1),
                'swap open-MPS physical/bond geometry mismatch')
        require(extents[0] <= expected['bond_bounds'][index] and
                extents[-1] <= expected['bond_bounds'][index+1], 'swap bond exceeds authenticated bound')
        last = extents[-1]
        require(all(type(v) is int for v in rows+cols) and sorted(rows+cols) == list(range(len(extents))),
                'swap axis permutation invalid')
        owners = block['owners']; grid = block['grid']; tile = _uint(layout['tile'], 1)
        require(isinstance(owners, list) and owners and owners == sorted(set(owners)) and
                all(type(r) is int and 0 <= r < resources['world_ranks'] for r in owners) and
                len(grid) == 2 and all(type(v) is int and v > 0 for v in grid) and
                math.prod(grid) == len(owners),
                'swap block ownership/grid invalid')
        require(owner_ids[index] in owner_map, 'swap owner missing from authenticated resources')
        admitted = owner_map[owner_ids[index]]
        shape = [math.prod(extents[a] for a in rows), math.prod(extents[a] for a in cols)]
        preferred = False
        if storage is not None:
            frozen = storage[index]; bound = frozen['bound']
            require(frozen['owner_id'] == owner_ids[index] and frozen['columns'] == group and
                    _uint(frozen['operation']) <= ordinal and
                    (frozen['operation'] != ordinal or frozen['block'] == index),
                    'swap published storage generation differs from frozen operation binding')
            require(extents[0] <= bound['left'] and extents[-1] <= bound['right'] and
                    2**len(sites) == bound['physical'], 'swap published storage exceeds frozen generation bound')
            require(rows == frozen['row_axes'] and cols == frozen['column_axes'] and tile == frozen['tile'],
                    'swap publication differs from frozen NEXT axes/tile')
            preferred = frozen.get('prefer_owner_grid', False)
        require(owners == admitted['ranks'] and grid == _storage_grid(admitted, shape, tile, prefer_owner_grid=preferred) and
                block['threads'] == admitted['threads'], 'swap block differs from authenticated owner/storage grid')
        for slot, rank in enumerate(owners):
            pr, pc = divmod(slot, grid[1])
            lr = _local_extent(shape[0], tile, pr, grid[0])
            lc = _local_extent(shape[1], tile, pc, grid[1])
            geometry.append(dict(block=index, rank=rank, global_shape=shape, local_rows=lr,
                                 local_columns=lc, process_row=pr, process_column=pc, bytes=16*lr*lc))
    return geometry


def _measurements(output, steps, dt):
    path = _safe_file(output/'measurements.csv')
    require(path.stat().st_size <= (steps+2)*4096, 'swap measurement metadata exceeds bound')
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == list(COLUMNS), 'swap measurement CSV fields changed')
        final = None; count = 0
        for row in reader:
            require(set(row) == set(COLUMNS) and all(v is not None for v in row.values()), 'swap measurement row malformed')
            require(row['step'] == str(count), 'swap measurement step sequence mismatch')
            values = {key: float(row[key]) for key in COLUMNS if key not in ('step', 'direction')}
            require(all(math.isfinite(v) for v in values.values()) and values['norm2'] > 0 and
                    math.isclose(values['time'], count*dt, rel_tol=2e-12, abs_tol=1e-15),
                    'swap measurement norm/time/nonfinite mismatch')
            require(abs(values['mz']) <= 1+1e-10 and -1e-10 <= values['mz2'] <= 1+1e-10,
                    'swap normalized moments outside physical bounds')
            require(row['direction'] in ('left-to-right', 'right-to-left') and
                    all(values[k] >= 0 for k in ('measurement_seconds','packing_seconds','gemm_seconds','reduction_seconds')) and
                    # Exact block-product moments legitimately use no panels or GEMMs.
                    all(row[k].isdigit() and int(row[k]) >= 0 for k in ('panels','gemm_calls')),
                    'swap measurement accounting invalid')
            final = dict(step=count, **values); count += 1
        require(count == steps+1 and final is not None, 'swap initial/per-step measurement rows incomplete')
    return count, final


def validate_publication(binary, attempt, receipt, resources, *, rehash_payloads=False):
    plan = read_json(attempt/'plan.json'); program = plan['scientific_plan']; spec = program['spec']
    output = attempt/'result'; final_root = output/'final-mps'
    require(output.is_dir() and not output.is_symlink() and final_root.is_dir() and not final_root.is_symlink(),
            'swap output directory missing or unsafe')
    summary = document(output/'summary.json'); manifest = document(final_root/'manifest.json')
    require(plan['resources'] == resources, 'swap verified resource identity mismatch')
    steps = _uint(spec['evolution']['steps'], 1)
    require(summary.get('schema') == 'sam.swap.product.v1' and summary.get('status') == 'complete' and
            summary.get('steps') == steps and summary.get('measurement_rows') == steps+1 and
            summary.get('final_mps') == 'final-mps/manifest.json', 'swap producer completion missing')
    require(not (output/'failure.json').exists(), 'swap failed-run marker present')
    require(manifest.get('schema') == 'sam.swap.native_mps.v1' and manifest.get('complete') is True and
            manifest.get('format') == 'complex128-real-imag-pairs-local-column-major' and
            manifest.get('byte_order') in ('little','big'), 'swap native export contract mismatch')
    binary_path = binary if not hasattr(binary, 'ROOT') else binary.ROOT/binary.campaign.BINARIES[0]
    _identity(summary, manifest, plan, receipt, attempt/'plan.json', binary_path)
    for target, source in [('input.json','plan.json.job.json'), ('plan.json','plan.json')]:
        require(sha256(_safe_file(output/target)) == sha256(_safe_file(attempt/source)),
                'swap persisted scientific input/plan bytes differ')
    require(document(output/'program.json') == program, 'swap persisted program changed')
    for key in ('evolution_seconds','measurement_seconds','record_io_seconds','final_export_seconds','method_total_seconds'):
        _number(summary[key], True)
    moment_rows, final = _measurements(output, steps, spec['evolution']['dt'])
    operations = program['operations']; bindings = plan['operation_bindings']; journal_count = 0
    require(len(bindings) == len(operations), 'swap operation ownership bindings incomplete')
    frozen_storage = _frozen_storage(plan)
    for row in _rows(output/'operations.jsonl'):
        require(journal_count < len(operations), 'extra swap operation journal entry')
        _uint(row.get('ordinal')); _uint(row.get('kind')); _uint(row.get('step')); _uint(row.get('center'))
        op = operations[journal_count]
        require(row.get('ordinal') == journal_count and row.get('kind') == KINDS[op['kind']] and
                row.get('step') == op['step'] and row.get('center') == op['after']['center'] and
                row.get('columns') == op['after']['columns'], 'swap operation sequence/layout mismatch')
        require(bindings[journal_count]['ordinal'] == journal_count, 'swap binding ordinal mismatch')
        _blocks(row['blocks'], op['after'], spec, resources, bindings[journal_count]['after_owners'],
                storage=_operation_storage(bindings[journal_count], frozen_storage), ordinal=journal_count)
        for key in ('seconds_max_rank','discarded_weight_sum'):
            _number(row[key], True)
        _number(row['log_amplitude_scale']);_uint(row['splits']);_uint(row['center_moves'])
        journal_count += 1
    require(journal_count == len(operations), 'swap operation journal incomplete')
    require(manifest['blocks'] == row['blocks'] and manifest['log_amplitude_scale'] == row['log_amplitude_scale'],
            'swap final export differs from last operation record')
    expected = operations[-1]['after']
    require(manifest['columns'] == expected['columns'] and manifest['center'] == expected['center'],
            'swap final ordered columns/center mismatch')
    _number(manifest['log_amplitude_scale']); _uint(manifest['center'])
    geometry = _blocks(manifest['blocks'], expected, spec, resources, bindings[-1]['after_owners'],
                       storage=_operation_storage(bindings[-1], frozen_storage), ordinal=len(operations)-1)
    shards = manifest['shards']
    require(isinstance(shards, list) and len(shards) == len(geometry), 'swap shard coverage mismatch')
    expected_shards = {(record['block'],record['rank']):record for record in geometry}
    seen = set(); total = 0; names = {'manifest.json'}
    for record in shards:
        key = (_uint(record['block']), _uint(record['rank']))
        _uint(record['bytes'])
        require(key in expected_shards and key not in seen, 'swap duplicate/unexpected shard')
        seen.add(key); shape = expected_shards[key]
        require(all(record.get(k) == v for k,v in shape.items()), 'swap local shard geometry mismatch')
        name = 'block-%d-rank-%d.bin'%key
        require(record['file'] == name, 'swap shard path changed')
        path = _safe_file(final_root/name, shape['bytes'])
        require(isinstance(record.get('sha256'), str) and len(record['sha256']) == 64 and
                all(c in '0123456789abcdef' for c in record['sha256']), 'invalid producer shard digest')
        if rehash_payloads:
            require(sha256(path) == record['sha256'], 'swap shard digest mismatch')
        names.add(name); total += shape['bytes']
    for rank in range(resources['world_ranks']):
        name = 'rank-%d.json'%rank;names.add(name)
        require(_rank_records(final_root/name) == [record for record in shards if record['rank'] == rank],
                'swap rank shard journal differs from manifest')
    require({p.name for p in final_root.iterdir()} == names, 'swap final export has unexpected files')
    return dict(completed_steps=steps, compiled_entries_consumed=journal_count, moment_rows=moment_rows,
        step_report=final, moments_path=str(output/'measurements.csv'), checkpoint_format='swap-native-open-MPS',
        checkpoint_manifest_sha256=sha256(final_root/'manifest.json'), final_checkpoint=str(final_root),
        checkpoint_payload_bytes=total, payload_rehash='passed' if rehash_payloads else 'not_run_producer_hashes_retained', memory_status='NOT_VERIFIED',
        overlap_status=summary.get('overlap_status'),
        numerical_scope='persisted native swap output; independent numerical reference comparison remains separate',
        publication_verification='producer completion, exact ordered scientific/plan identity, operation/measurement cadence, distributed shard geometry and exact sizes; producer SHA-256 retained; optional offline payload rehash')

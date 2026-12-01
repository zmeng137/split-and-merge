"""Plan fixed-source reverse measurements from one authenticated compiled program."""
import hashlib
import json
from sys import float_info

from pilot_plan import positive, require
from queries import aggregate, selected_queries
from session_plan import load_program, require_translation, suffix_windows


SCHEMA = 'sam.mpo_measurement.timeline.v1'
_EXPONENTS = ('rx_first_exponent', 'rx_last_exponent', 'zz_exponent')


def _canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _physical_sha256(layers):
    return hashlib.sha256(_canonical_json(layers)).hexdigest()


def _finite_real(value):
    return type(value) in (int, float) and -float_info.max <= value <= float_info.max


def _validate_layer(layer, rows, columns):
    require(isinstance(layer, dict) and layer.keys() == {'rows', 'columns', 'n', 'edges', *_EXPONENTS},
            'invalid physical layer fields')
    n = rows*columns
    require(all(type(layer[key]) is int and layer[key] == expected
                for key, expected in (('rows', rows), ('columns', columns), ('n', n))),
            'physical layer geometry differs')
    require(all(_finite_real(layer[key]) for key in _EXPONENTS), 'nonfinite physical gate angle')
    edges = layer['edges']
    require(isinstance(edges, list) and all(
        isinstance(edge, list) and len(edge) == 2 and all(type(s) is int for s in edge) and
        0 <= edge[0] < edge[1] < n for edge in edges), 'invalid physical edge endpoints')
    require(all(left < right for left, right in zip(edges, edges[1:])),
            'physical edges are not unique and ordered')


def plan_timeline(program_path, program_sha256, reverse_depth, sites=None,
                  *, use_translation=False, source_step=None):
    """Plan consecutive targets after source_step, defaulting to the program's tail."""
    require(type(use_translation) is bool, 'use_translation must be boolean')
    try:
        program, layers, boundaries = load_program(program_path, program_sha256, 0)
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError('invalid compiled program structure or gate data') from exc
    return _plan_loaded_timeline(program, layers, boundaries, program_sha256,
                                 reverse_depth, sites, use_translation, source_step=source_step)


def _plan_loaded_timeline(program, layers, boundaries, program_sha256,
                          reverse_depth, sites, use_translation, *, source_step=None):
    """Validate and plan from one authenticated, caller-admitted program."""
    program_steps = len(layers)
    require(positive(program['spec']['evolution']['steps']), 'invalid compiled evolution step count')
    require(type(reverse_depth) is int and 0 <= reverse_depth <= program_steps,
            'reverse depth outside program')
    if source_step is None:
        source_step = program_steps - reverse_depth
    else:
        require(type(source_step) is int and reverse_depth > 0 and
                0 <= source_step <= program_steps - reverse_depth,
                'explicit source and reverse depth must name a nonempty window inside the program')
    final_step = source_step + reverse_depth
    rows, columns = layers[0]['rows'], layers[0]['columns']
    require(positive(rows) and positive(columns), 'positive integer geometry required')
    require(len(boundaries) == program_steps + 1 and
            all(type(step) is int and step == expected for expected, step in enumerate(boundaries)),
            'incomplete or unordered program measurement boundary sequence')
    for op in program['operations']:
        if op['kind'] in ('rx', 'zz'):
            require(type(op.get('step')) is int and 0 <= op['step'] < program_steps,
                    'physical gate step outside program')
            require(_finite_real(op.get('angle')), 'nonfinite physical gate angle')
            if op['kind'] == 'zz':
                require(isinstance(op.get('edges'), list), 'ZZ edges must be a JSON array')
    for layer in layers:
        _validate_layer(layer, rows, columns)
    # Check gate positions and supported operations even in the ordinary prefix and at k=0.
    suffix_windows(program, layers, boundaries, program_steps, (program_steps,))
    query_plan = selected_queries(rows, columns, sites, use_translation=use_translation)
    targets = []
    for target_step in range(source_step + 1, final_step + 1):
        depth = target_step - source_step
        window = suffix_windows(program, layers, boundaries, target_step, (depth,))[depth]
        if use_translation:
            require_translation(rows, window)
        targets.append(dict(source_step=source_step, target_step=target_step, depth=depth,
                            layers=window, physical_sha256=_physical_sha256(window)))
    return dict(schema=SCHEMA, program_sha256=program_sha256, source_step=source_step,
                final_step=final_step, reverse_depth=reverse_depth,
                ordinary_steps=list(range(source_step + 1)), source_operation=boundaries[source_step],
                query_plan=query_plan, targets=targets)


def _validate_plan(plan):
    fields = {'schema', 'program_sha256', 'source_step', 'final_step', 'reverse_depth',
              'ordinary_steps', 'source_operation', 'query_plan', 'targets'}
    require(isinstance(plan, dict) and plan.keys() == fields and plan['schema'] == SCHEMA,
            'invalid timeline plan schema')
    program_sha = plan['program_sha256']
    require(type(program_sha) is str and len(program_sha) == 64 and
            all(c in '0123456789abcdef' for c in program_sha), 'invalid timeline program SHA')
    source, final, depth = (plan[k] for k in ('source_step', 'final_step', 'reverse_depth'))
    require(type(source) is int and positive(final) and type(depth) is int and
            0 <= source <= final and depth == final - source, 'inconsistent timeline step counts')
    # The exact ordinal requires the source file. Each earlier step has at least three
    # physical gates and one measurement in the supported RX/ZZ/RX circuit grammar.
    ordinal = plan['source_operation']
    require(type(ordinal) is int and ordinal >= 4*source, 'invalid source measurement ordinal')
    ordinary = plan['ordinary_steps']
    require(isinstance(ordinary, list) and len(ordinary) == source + 1 and
            all(type(step) is int and step == index for index, step in enumerate(ordinary)),
            'ordinary time coverage differs')

    query_plan = plan['query_plan']
    require(isinstance(query_plan, dict) and isinstance(query_plan.get('sites'), list) and
            type(query_plan.get('use_translation')) is bool, 'invalid timeline query plan')
    rows, columns = query_plan.get('rows'), query_plan.get('columns')
    translation = query_plan['use_translation']
    expected = selected_queries(rows, columns, query_plan['sites'], use_translation=translation)
    require(query_plan == expected and _canonical_json(query_plan) == _canonical_json(expected),
            'query plan coverage or multiplicities changed')

    targets = plan['targets']
    require(isinstance(targets, list) and len(targets) == depth, 'reverse target coverage differs')
    previous_sha = None
    for count, target in enumerate(targets, 1):
        identity = {'source_step': source, 'target_step': source + count, 'depth': count}
        require(isinstance(target, dict) and target.keys() == {*identity, 'layers', 'physical_sha256'} and
                all(type(target[key]) is int and target[key] == value for key, value in identity.items()),
                'reverse target identity differs')
        layers = target['layers']
        require(isinstance(layers, list) and len(layers) == count, 'reverse window length differs')
        _validate_layer(layers[-1], rows, columns)
        if previous_sha is not None:
            require(_physical_sha256(layers[:-1]) == previous_sha, 'fixed-source window prefix differs')
        if translation:
            require_translation(rows, layers[-1:])
        physical_sha = _physical_sha256(layers)
        require(target['physical_sha256'] == physical_sha, 'reverse window physical SHA differs')
        previous_sha = physical_sha
    return query_plan, targets


def aggregate_targets(plan, records, source_norm, *, imaginary_tolerance=1e-10):
    """Validate timeline structure and aggregate complete results on the same source."""
    require(_finite_real(source_norm) and source_norm > 0 and
            _finite_real(imaginary_tolerance) and imaginary_tolerance > 0,
            'invalid normalization or tolerance')
    query_plan, targets = _validate_plan(plan)
    query_ids = {query['id'] for query in query_plan['queries']}
    targets_by_step = {target['target_step']: target for target in targets}
    grouped = {step: {} for step in targets_by_step}
    for record in records:
        require(isinstance(record, dict), 'invalid timeline query record')
        step, qid = record.get('target_step'), record.get('query_id')
        require(type(step) is int and step in targets_by_step and type(qid) is str and qid in query_ids,
                'unexpected timeline target or query')
        require(record.get('physical_sha256') == targets_by_step[step]['physical_sha256'],
                'query record physical SHA differs')
        require(qid not in grouped[step], 'duplicate timeline query result')
        value, seconds, status = record.get('value'), record.get('seconds'), record.get('status')
        require(isinstance(value, list) and len(value) == 2 and all(map(_finite_real, value)) and
                _finite_real(seconds), 'invalid or nonfinite timeline query result')
        grouped[step][qid] = dict(id=qid, status=status, value=value, seconds=seconds)

    moments = []
    for target in targets:
        step = target['target_step']
        result = aggregate(query_plan, list(grouped[step].values()), source_norm,
                           imaginary_tolerance=imaginary_tolerance)
        require(all(map(_finite_real, (result['mz'], result['mz2'], result['sum_query_seconds'],
                                      *result['imaginary_residual']))), 'nonfinite timeline moment')
        result.update(source_step=target['source_step'], target_step=step, depth=target['depth'],
                      physical_sha256=target['physical_sha256'])
        moments.append(result)
    return moments

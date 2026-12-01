"""Execute one authenticated plan inside its fresh Donau allocation.

The caller verifies the immutable receipt and acquires the exclusive run marker.
Native qualification and SAM own distributed numerical execution.
"""
import importlib
import math
import os
from pathlib import Path

from .io import read_json, require, sha256, write_json
def startup_step(*args, **kwargs):
    from tools.sam_donau_validation.startup_control import step
    return step(*args, **kwargs)


def load_external(package):
    """Reject imports from another package, including a cached tools module."""
    module = importlib.import_module('tools.sam_donau_external')
    require(Path(module.__file__).resolve() ==
            (Path(package)/'tools/sam_donau_external.py').resolve(),
            'external runtime helper differs from selected package')
    return module


def _profile_enabled(job):
    profile = job.get('execution', {}).get('performance_profile', {'enabled': True})
    enabled = profile.get('enabled', True) if isinstance(profile, dict) else profile
    require(type(enabled) is bool, 'invalid performance_profile enabled')
    return enabled


def sam_command(ab, attempt, resources):
    """Retain package launch arguments while honoring the job's recorder policy."""
    attempt = Path(attempt)
    from .problem import job_kind
    require(job_kind(read_json(attempt/'job.json')) == 'circuit', 'use the direct swap runtime')
    argv = load_external(ab.ROOT).sam_command(ab, attempt, resources)
    if not _profile_enabled(read_json(attempt/'job.json')):
        flag = '--performance-profile-root'
        require(argv.count(flag) == 1, 'package SAM command profile option changed')
        index = argv.index(flag)
        require(index+1 < len(argv) and argv[index+1] == str(attempt/'profile'),
                'package SAM command profile path changed')
        argv = argv[:index] + argv[index+2:]
    from .representation import arguments
    return argv + arguments(attempt)


def _check_summary(actual, expected):
    require(actual.get('event_count') == expected['event_count'], 'Stage6 event count mismatch')
    for key in ('log_retained_weight_product', 'log10_retained_weight_product'):
        value = actual.get(key)
        require(type(value) in (int, float) and math.isfinite(value) and
                math.isclose(value, expected[key], rel_tol=2e-12, abs_tol=0),
                'Stage6 summary mismatch: ' + key)
    product = actual.get('retained_weight_product')
    # Preserve the existing long-double-to-binary64 boundary allowance.
    require(type(product) in (int, float) and math.isfinite(product) and 0 <= product <= 1 and
            math.isclose(product, expected['retained_weight_product'], rel_tol=2e-12,
                         abs_tol=4*math.ldexp(1.0, -1074)),
            'Stage6 summary mismatch: retained_weight_product')
    underflow = actual.get('retained_weight_product_underflow')
    require(type(underflow) is bool and underflow == (product == 0), 'Stage6 underflow mismatch')
    expected['retained_weight_product'] = product
    expected['retained_weight_product_underflow'] = underflow


def _identity(event):
    keys = ('layer_ordinal', 'full_rank', 'retained_rank', 'relative_discarded_weight',
            'tolerance_satisfied', 'hit_rank_cap', 'evidence_fingerprint')
    occurrence = event.get('encoded_occurrence_ordinal')
    if occurrence is None:
        occurrence = event['occurrence_ordinal']
    return tuple(event[key] for key in keys) + (occurrence,)


def _survival(rows, journal, external):
    events, summaries = [], []
    for index, row in enumerate(rows):
        entries = row.get('truncations')
        require(isinstance(entries, list) and len(entries) == row.get('truncation_count'),
                'canonical per-event truncations missing')
        require(all(event.get('layer_ordinal') == index for event in entries),
                'scalar event belongs to another layer')
        events.extend(entries)
        # The immutable reporter limits its layer count to 20. Relabel copies
        # for arithmetic only; original identities are compared unchanged below.
        summary = external.truncation_report(
            [dict(event, layer_ordinal=0) for event in entries], 1)['overall_summary']
        summaries.append(dict(summary, layer_ordinal=index, completed_layer_count=index+1))
    report = external.truncation_report([dict(event, layer_ordinal=0) for event in events], 1)
    report['layer_summaries'] = summaries
    report['completed_scalar_layers'] = len(rows)
    require(journal.get('schema') == 'sam.stage6.truncation_journal.v1', 'unexpected truncation schema')
    require([_identity(event) for event in events] ==
            [_identity(event) for event in journal['records']],
            'scalar events differ from canonical Stage6 journal')
    _check_summary(journal['overall_summary'], report['overall_summary'])
    expected = [row for row in summaries if row['event_count']]
    require([row['layer_ordinal'] for row in journal['layer_summaries']] ==
            [row['layer_ordinal'] for row in expected], 'Stage6 layer summaries incomplete')
    for actual, summary in zip(journal['layer_summaries'], expected):
        _check_summary(actual, summary)
    report['final_validated'] = True
    return report


def _uint(value, name, minimum=0):
    require(type(value) is int and minimum <= value < 1 << 64, 'invalid scalar ' + name)


def _validate_scalars(rows):
    """Reconcile scalar diagnostics with the writer's canonical event sequence."""
    cumulative = 0.0
    elapsed = 0
    for row in rows:
        require(row.get('schema') == 'sam.layer_scalars.v1', 'invalid scalar schema')
        for key in ('completed_layer_count', 'actual_max_chi', 'peak_retained_chi'):
            _uint(row.get(key), key, 1)
        for key in ('truncation_count', 'layer_compute_nanoseconds', 'elapsed_nanoseconds'):
            _uint(row.get(key), key)
        require(row['elapsed_nanoseconds'] >= elapsed and
                row['layer_compute_nanoseconds'] <= row['elapsed_nanoseconds'], 'invalid scalar timing')
        elapsed = row['elapsed_nanoseconds']
        events = row.get('truncations')
        require(isinstance(events, list) and len(events) == row['truncation_count'],
                'canonical per-event truncations missing from scalar')
        for event in events:
            require(isinstance(event, dict), 'invalid scalar event')
            for key in ('layer_ordinal', 'occurrence_ordinal', 'evidence_fingerprint'):
                _uint(event.get(key), key)
            for key in ('full_rank', 'retained_rank'):
                _uint(event.get(key), key, 1)
            require(event['retained_rank'] <= event['full_rank'], 'invalid scalar retained rank')
            for key in ('hit_rank_cap', 'tolerance_satisfied'):
                require(type(event.get(key)) is bool, 'invalid scalar event ' + key)
            weight = event.get('relative_discarded_weight')
            require(type(weight) in (int, float) and math.isfinite(weight) and 0 <= weight < 1,
                    'invalid scalar discarded weight')
        weights = [event['relative_discarded_weight'] for event in events]
        # Match SummarizeLayer's binary64 per-layer sum and cumulative update.
        layer_sum = 0.0
        for weight in weights:
            layer_sum += weight
        cumulative += layer_sum
        expected = dict(discarded_weight_sum=layer_sum,
                        discarded_weight_max=max(weights, default=0.0),
                        cumulative_discarded_weight_sum=cumulative)
        for key, target in expected.items():
            value = row.get(key)
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0 and
                    math.isclose(value, target, rel_tol=2e-12, abs_tol=0),
                    'scalar summary mismatch: ' + key)
        flags = dict(hit_rank_cap=any(event['hit_rank_cap'] for event in events),
                     tolerance_satisfied=all(event['tolerance_satisfied'] for event in events))
        for key, expected_flag in flags.items():
            require(type(row.get(key)) is bool and row[key] == expected_flag,
                    'scalar summary mismatch: ' + key)
        peak = max([row['actual_max_chi']] + [event['retained_rank'] for event in events])
        require(row['peak_retained_chi'] == peak, 'scalar summary mismatch: peak_retained_chi')


def _validate_checkpoints(attempt, execution, layers, native_final=False):
    policy = execution.get('mps_output', 'final')
    require(policy in ('full', 'latest', 'interval', 'final'), 'invalid checkpoint policy')
    indices = []
    if policy == 'full':
        indices = range(1, layers+1)
    elif policy == 'latest':
        indices = [layers]
    elif policy == 'interval':
        stride = execution.get('mps_every_layers')
        require(type(stride) is int and stride > 0, 'invalid checkpoint interval')
        indices = range(stride, layers, stride)
    expected = (set() if native_final else {'FINAL.samdpc2'}) | {'layer-%08d.samdpc2' % layer for layer in indices}
    files = list((attempt/'checkpoints').glob('*.samdpc2'))
    require({path.name for path in files} == expected,
            'intermediate checkpoint set differs from requested output policy')
    require(all(path.is_file() and not path.is_symlink() and path.stat().st_size > 0 for path in files),
            'checkpoint publication missing or empty')


def validate_publication(ab, attempt, layers, external):
    """Check publication and independent event arithmetic, not full-state fidelity."""
    require(type(layers) is int and layers > 0, 'invalid layer count')
    from .representation import read_selection
    options = read_selection(attempt)
    if options is not None and options['representation'] == 'factor':
        from .factor_publication import validate
        return validate(ab, attempt, layers, options)
    output = attempt/'result'
    require((output/'SUCCESS').is_file(), 'SAM success publication missing')
    status = read_json(output/'status.json')
    require(status['status'] in ('Complete', 'CompletedWithWarnings'), 'SAM result not complete')
    native_final = (output/'stage6/FINAL.native.json').exists()
    if native_final:
        from .native_publication import validate as validate_native
        checkpoint,checkpoint_bytes,checkpoint_evidence=validate_native(attempt,layers)
    else:
        checkpoint = attempt/'checkpoints/FINAL.samdpc2'
        require(checkpoint.is_file() and checkpoint.stat().st_size > 0, 'final MPS missing')
        checkpoint_bytes=checkpoint.stat().st_size
        checkpoint_evidence={'checkpoint_format':'SAMDPC2'}
    job = read_json(attempt/'job.json')
    _validate_checkpoints(attempt, job['execution'], layers, native_final)
    normalization = read_json(output/'stage6/final_normalization.json')['record']
    before, scale = normalization.get('measured_pre_normalization_norm2'), normalization.get('scale')
    require(normalization.get('kind') == 'AppliedNormalizationRecord' and
            type(before) in (int, float) and type(scale) in (int, float) and
            math.isfinite(before) and math.isfinite(scale) and before > 0 and scale > 0 and
            abs(before*scale*scale-1) <= 1e-10, 'final normalization evidence invalid')
    rows = ab.native.scalar_records(attempt, complete=True)
    require([row['completed_layer_count'] for row in rows] == list(range(1, layers+1)),
            'per-layer scalar sequence incomplete')
    _validate_scalars(rows)
    warnings = [row['completed_layer_count'] for row in rows
                if row['hit_rank_cap'] and not row['tolerance_satisfied']]
    return dict(final_mps=str(checkpoint), final_mps_bytes=checkpoint_bytes, **checkpoint_evidence,
        scalar_layers=len(rows), first_tolerance_warning_layer=min(warnings, default=None),
        maximum_chi=max(row['actual_max_chi'] for row in rows), stage6_status=status['status'],
        numerical_scope='SAM in-memory checks, normalized final publication and independent truncation arithmetic; no independent full-state comparison',
        truncation_survival=_survival(rows, read_json(output/'stage6/truncation_journal.json'), external))


def _fresh_directory(path):
    path.mkdir(exist_ok=True)
    require(not path.is_symlink() and not any(path.iterdir()), 'runtime directory must be fresh: ' + str(path))


def run(ab, attempt, receipt, resources):
    """Retain failures and phases; never retry an allocation or numerical run."""
    attempt = Path(attempt)
    result = dict(schema='sam.auto-result.v1', status='failed', phase='allocation')
    try:
        require(os.environ.get('CCS_JOB_ID') and os.environ.get('CCS_ALLOC_FILE'),
                'run requires a Donau allocation')
        from .problem import job_kind
        require(job_kind(read_json(attempt/'job.json')) == 'circuit', 'use the direct swap runtime')
        physical = resources
        external = load_external(receipt['package'])
        hosts = ab.native.validate_allocation(Path(os.environ["CCS_ALLOC_FILE"]).read_text(), physical)
        replica_gib, node_bytes = ab.scheduler.memory_request(physical)
        replica = replica_gib << 30
        write_json(attempt/'memory-contract.json', dict(source='frozen-dsub-resource-request',
            hosts=hosts, requested_bytes_per_replica=replica, requested_bytes_per_node=node_bytes,
            node_memory_ceiling=resources['node_memory_ceiling'], source_commit=receipt['source_commit']))
        result['phase'] = 'placement'
        # The qualifier creates this directory exclusively, including when empty.
        context = attempt/'context'
        require(not context.exists() and not context.is_symlink(),
                'qualification output path must not exist: ' + str(context))
        launch, env = ab.accepted.prepare_performance_site(ab.ROOT, attempt, physical, dict(os.environ))
        _fresh_directory(attempt/'qualify-progress')
        env['SAM_QUALIFY_PROGRESS_DIR'] = str(attempt/'qualify-progress')
        launch += ['-x', 'SAM_QUALIFY_PROGRESS_DIR']
        result['phase'] = 'qualification'
        startup_step(ab, attempt, 'qualify', ab.accepted.placement_checked_payload(launch,
            [str(ab.ROOT/ab.campaign.BINARIES[1]), '--planned-resource-plan', str(attempt/'plan.json'),
             '--planned-sam-binary', str(ab.ROOT/ab.campaign.BINARIES[0]),
             '--planned-output-dir', str(context)]), env, resources)
        job = read_json(attempt/'job.json')
        enabled = _profile_enabled(job)
        _fresh_directory(attempt/'profile')
        telemetry = None
        if enabled:
            _fresh_directory(attempt/'live')
            _fresh_directory(attempt/'io-memory')
            telemetry = attempt/'io-memory'
            env['SAM_LIVE_PROBE_ROOT'] = str(attempt/'live')
            launch += ['-x', 'SAM_LIVE_PROBE_ROOT']
        result['phase'] = 'sam'
        timed = startup_step(ab, attempt, 'sam', ab.accepted.placement_checked_payload(
            launch, sam_command(ab, attempt, resources), telemetry=telemetry), env, resources)
        result['sam_launch_wall_seconds'] = timed['wall_seconds']
        result['phase'] = 'publication'
        result.update(validate_publication(ab, attempt, receipt['layers'], external))
        result['profiler_status'] = 'disabled'
        if enabled:
            result['phase'] = 'profiling'
            result['layers'] = ab.native.layer_profiles(attempt/'live', resources['world_ranks'], receipt['layers'])
            observations = ab.native.collect(attempt, resources, receipt['source_commit'],
                                             sha256(ab.ROOT/ab.campaign.BINARIES[0]))
            write_json(attempt/'observations.json', observations)
            require(all(peak <= replica for peak in observations['per_rank_process_peak_rss_bytes']),
                    'observed process RSS exceeds frozen scheduler memory request')
            result['profiler_status'] = 'passed'
        result.update(status='completed', phase='completed')
    except Exception as error:
        result['error'] = str(error)
    write_json(attempt/'result.json', result)
    return 0 if result['status'] == 'completed' else 1

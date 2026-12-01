"""Check producer publication receipts without rereading final payloads."""
import re
from pathlib import Path

from .io import read_json, require, sha256

REPRESENTATION = 'factor-mps-v1'
COMPLETE = ('Complete', 'CompletedWithWarnings')


def _regular(path):
    require(path.is_file() and not path.is_symlink(), 'publication must be a regular file: ' + str(path))
    return path


def _document(path, schema, receipts=None):
    value = read_json(_regular(path))
    require(value.get('schema') == schema, 'unexpected publication schema: ' + str(path))
    if receipts is not None:
        row = receipts.get(path.name, {})
        require(path.stat().st_size == row.get('size') and sha256(path) == row.get('sha256'),
                'publication metadata differs from manifest receipt: ' + path.name)
    return value


def validate(ab, attempt, layers, options):
    """No dense scalar reconstruction or independent-reference success inference."""
    attempt = Path(attempt)
    output, stage = attempt/'result', attempt/'result/stage6'
    require(not output.is_symlink() and not stage.is_symlink(), 'publication directory is a symlink')
    manifest = _document(output/'job_manifest.json', 'sam.job_manifest.v1')
    status = _document(output/'status.json', 'sam.job_status.v1')
    require(status.get('status') in COMPLETE and manifest.get('status') == status['status'],
            'factor job is not complete')
    require(_regular(output/'SUCCESS').read_bytes() == (sha256(output/'job_manifest.json')+'\n').encode(),
            'SAM success publication digest mismatch')
    source = _document(output/'input_job.json', 'sam.job.v2')
    job = read_json(attempt/'job.json')
    from .representation import validate_job
    validate_job(job, options)
    require(source == read_json(attempt/'plan.json').get('job'), 'factor published input differs from frozen canonical plan')
    require(manifest.get('logical_size') == read_json(attempt/'verified-resources.json').get('world_ranks'),
            'factor published world differs from frozen resources')
    require(manifest.get('job_input_sha256') == sha256(output/'input_job.json') and
            manifest.get('job_id') == status.get('job_id') == source.get('job_id') and
            ('job_id' not in job or job['job_id'] == source.get('job_id')),
            'factor job publication identity mismatch')
    require(manifest.get('measurement_status') == 'not_requested' and
            manifest.get('measurement_manifest_sha256') is None and not (output/'measurement').exists(),
            'factor measurement publication is unsupported')
    bundle = _document(stage/'bundle_manifest.json', 'sam.stage6.bundle_manifest.v1')
    stage_status = _document(stage/'status.json', 'sam.stage6.status.v1')
    digest = sha256(stage/'bundle_manifest.json')
    require(manifest.get('stage6_bundle_manifest_sha256') == digest == stage_status.get('bundle_manifest_sha256'),
            'factor Stage6 manifest is detached from job publication')
    require(bundle.get('status') == stage_status.get('status') == status['status'] and
            bundle.get('representation') == stage_status.get('representation') == REPRESENTATION and
            stage_status.get('stage7_eligible') is False and stage_status.get('resume_supported') is False,
            'factor Stage6 status or representation mismatch')
    require(not (stage/'SUCCESS').exists() and not (stage/'SUCCESS').is_symlink(),
            'factor Stage6 cannot claim dense Stage7 success')

    # The producer has already verified its private publication transaction.
    # This process checks the digest-linked manifest chain and cheap extents;
    # detached semantic verification remains the explicit verify-result CLI.
    files = bundle.get('files')
    require(isinstance(files, list), 'factor bundle file receipts missing')
    receipts = {}
    for row in files:
        require(isinstance(row, dict) and set(row) == {'path', 'size', 'sha256'},
                'invalid factor file receipt')
        name = row['path']
        require(isinstance(name, str) and name not in ('', '.', '..') and
                Path(name).name == name and '/' not in name and '\\' not in name and
                name not in receipts and type(row['size']) is int and row['size'] >= 0 and
                isinstance(row['sha256'], str) and re.fullmatch('[0-9a-f]{64}', row['sha256']),
                'invalid or duplicate factor file receipt')
        receipts[name] = row

    run = _document(stage/'run_manifest.json', 'sam.stage6.run_manifest.v1', receipts)
    product = run.get('product_runtime', {})
    binding = run.get('factor_artifact', {})
    mode = options['factor_diagnostics']
    require(run.get('representation') == REPRESENTATION and run.get('resume_supported') is False and
            run.get('status') == status['status'] and run.get('compiled_layer_receipt_count') == layers and
            product.get('schema') == 'sam.factor-product.run.v1' and
            product.get('representation') == REPRESENTATION and product.get('diagnostics') == mode and
            binding.get('schema') == 'sam.stage6.factor_artifact.v1' and
            binding.get('verify_after_normalization') is (mode == 'strict'),
            'factor runtime differs from frozen launch selection')
    diagnostics = _document(stage/'diagnostics.json', 'sam.factor-product.diagnostics.v1', receipts)
    expected_reference = 'required_external_not_run' if mode == 'strict' else 'not_requested'
    expected_remeasurement = 'completed' if mode == 'strict' else 'not_requested'
    require(diagnostics.get('independent_reference') == expected_reference and
            diagnostics.get('post_normalization_remeasurement') == expected_remeasurement,
            'factor diagnostics status differs from actual mode')
    journal = _document(stage/'truncation_journal.json', 'sam.stage6.truncation_journal.v1', receipts)
    require(journal.get('representation') == REPRESENTATION and journal.get('kind') == 'factor_journal_summary' and
            journal.get('detail_source') == 'FINAL.samfcj1' and journal.get('completed_layers') == layers and
            journal.get('tolerance_miss_count') == diagnostics.get('truncation_tolerance_misses') and
            journal.get('rank_cap_hit_count') == diagnostics.get('rank_cap_hits'),
            'factor journal summary differs from runtime diagnostics')
    # Factor Scalar() uses the shared writer and actual regroup events. Preserve
    # those records while matching only the summary fields Stage6 publishes.
    from .runtime import _validate_scalars
    rows = ab.native.scalar_records(attempt, complete=True)
    require([row.get('completed_layer_count') for row in rows] == list(range(1, layers+1)),
            'factor per-layer scalar sequence incomplete')
    _validate_scalars(rows)
    events = []
    for index, row in enumerate(rows):
        require(all(event['layer_ordinal'] == index for event in row['truncations']),
                'factor scalar event belongs to another layer')
        events.extend(row['truncations'])
    require(len(events) == journal.get('split_count') and
            sum(not event['tolerance_satisfied'] for event in events) == journal['tolerance_miss_count'] and
            sum(event['hit_rank_cap'] for event in events) == journal['rank_cap_hit_count'],
            'factor scalar counts differ from verified journal summary')
    warnings = [row['completed_layer_count'] for row in rows if not row['tolerance_satisfied']]
    timings = _document(stage/'timings.json', 'sam.factor-product.timings.v1', receipts)
    checkpoint_root = attempt/'checkpoints'
    require(not checkpoint_root.is_symlink(), 'factor checkpoint directory is a symlink')
    expected = {'FINAL.samfpc1', 'FINAL.samfcj1'}
    actual = {p.name for p in checkpoint_root.iterdir()
              if p.suffix in ('.samfpc1', '.samfcj1', '.samdpc2')}
    require(actual == expected, 'factor checkpoint set differs from final-only output policy')
    artifacts = {}
    for name in sorted(expected):
        path = _regular(checkpoint_root/name)
        row = receipts.get(name, {})
        published = _regular(stage/name)
        require(path.stat().st_size > 0 and path.stat().st_size == row.get('size') == published.stat().st_size,
                'factor artifact extent differs from publication receipt: ' + name)
        artifacts[name] = dict(path=str(path), bytes=path.stat().st_size, published_sha256=row['sha256'])
    return dict(representation='factor', factor_diagnostics=mode, factor_artifacts=artifacts,
        stage6_status=status['status'], stage7_eligible=False,
        publication_verification=dict(scope='producer_verified_publication_receipts',
            detached_verification='not_run', payload_rehash='not_run',
            checked='small metadata digests, canonical input, file types and extents, scalar arithmetic'),
        completed_layers=layers, scalar_layers=len(rows),
        maximum_chi=max(row['actual_max_chi'] for row in rows),
        first_tolerance_warning_layer=min(warnings, default=None),
        factor_scalar_scope='per-layer event arithmetic checked; split and warning counts match verified journal summary',
        independent_reference=expected_reference, post_normalization_remeasurement=expected_remeasurement,
        factor_truncation_summary=journal, factor_timings=timings,
        factor_counter_scope=diagnostics.get('counter_scope'),
        numerical_scope='producer completion and publication receipts; detached artifact verification and independent full-state reference not run')

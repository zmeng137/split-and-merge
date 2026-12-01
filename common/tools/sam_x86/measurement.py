"""Local MPI deployment adapter for the unchanged saved-MPS measurement kernel.

The assembled common+measurement package supplies sam_measure_bench. Scheduler
fields remain validated by its public JSON parser but are not local policies.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

_BENCH = Path(__file__).resolve().parents[1] / 'sam_measure_bench'
if str(_BENCH) not in sys.path:
    sys.path.insert(0, str(_BENCH))
from campaign import (capture_resource_plan, select_checkpoint, sha, write, read,
                      validate_rank_results)
from json_params import validate_request
from probe import probe, memory_estimate
from suite import require, check_results


def prepare(args, binary, resources):
    """Freeze validated scientific inputs and explicit local resource admission."""
    source = Path(args.source_attempt).resolve(strict=True)
    state = Path(args.state).resolve()
    require(state != source and source not in state.parents,
            'measurement state must be outside source attempt')
    require(not state.exists(), 'state already exists; choose a distinct output directory')
    binary = Path(binary).resolve(strict=True)
    require(binary.is_file() and os.access(binary, os.X_OK), 'measurement binary is not executable')
    for name in ('world_ranks', 'threads_per_rank', 'rank_memory_ceiling'):
        require(type(resources.get(name)) is int and resources[name] > 0,
                'invalid local resource ' + name)
    require(resources['world_ranks'] == 8 and resources['threads_per_rank'] == 1,
            'x86 measurement requires total R8/T1')
    checkpoint = select_checkpoint(source)
    metadata = probe(checkpoint)
    require(len(metadata['site_ids']) <= 27, 'x86 measurement supports at most 27 sites')
    request = validate_request(args.request, metadata['site_ids'])
    for option, actual in (('expected_sites', len(metadata['site_ids'])),
                           ('expected_layers', metadata['completed_layers'])):
        expected = getattr(args, option, None)
        require(expected is None or expected == actual, option + ' differs from checkpoint')
    native = metadata.get('checkpoint_format') == 'SAMNCP1'
    require(not native or args.integrity_index is None,
            'SAMNCP1 does not accept a legacy integrity index sidecar')
    index = None if native or args.integrity_index is None else Path(args.integrity_index).resolve()
    require(index is None or (source != index and source not in index.parents),
            'integrity index must be outside original source attempt')
    require(index is None or not index.is_dir(), 'integrity index path is a directory')
    estimate = memory_estimate(metadata, resources['world_ranks'],
                               request['batch_size'] or 1, resources['threads_per_rank'])
    require(estimate['estimated_rank_peak_bytes'] <= resources['rank_memory_ceiling'],
            'local rank memory ceiling is too small for measurement')
    serialized = json.dumps(request, indent=2, allow_nan=False) + '\n'
    require(len(serialized.encode('ascii')) <= max(1<<20, resources['rank_memory_ceiling']//64),
            'request exceeds kernel metadata memory limit')
    provenance = capture_resource_plan(source/'verified-resources.json')
    state.mkdir(parents=True)
    write(state/'source.json', metadata)
    write(state/'request.json', request)
    write(state/'resources.json', resources)
    write(state/'memory-estimate.json', estimate)
    with (state/'params.json').open('xb') as stream:
        stream.write(args.params_bytes)
    write(state/'campaign.json', dict(schema='sam.x86.measurement.campaign.v1',
        binary=str(binary), binary_sha256=sha(binary), source_attempt=str(source),
        source_resources_sha256=provenance['sha256'], integrity_index=str(index) if index else None,
        platform_unused_deployment_fields=['legacy_package','queue','account','job_name',
            'min_available_gib','memory_wait_seconds','memory_poll_seconds','exclude_nodes','resource_plan'],
        files={name:sha(state/name) for name in ('source.json','request.json',
              'resources.json','memory-estimate.json','params.json')}))
    return state


def _verify(state):
    state = Path(state).resolve()
    campaign = read(state/'campaign.json')
    require(sha(campaign['binary']) == campaign['binary_sha256'], 'measurement binary changed')
    for name, digest in campaign['files'].items():
        require(sha(state/name) == digest, 'measurement input changed: ' + name)
    source = read(state/'source.json')
    require(probe(source['path']) == source, 'source checkpoint changed')
    require(sha(Path(campaign['source_attempt'])/'verified-resources.json') ==
            campaign['source_resources_sha256'], 'source resource evidence changed')
    return campaign, source, read(state/'resources.json')


def payload(state):
    """Return kernel arguments after checking captured input identities."""
    state = Path(state).resolve()
    campaign, source, resources = _verify(state)
    args = [campaign['binary'], source['path'], str(state/'request.json'),
            str(state/'measurements'), str(resources['rank_memory_ceiling']),
            str(resources['threads_per_rank'])]
    if campaign['integrity_index']:
        args.append(campaign['integrity_index'])
    return args


def run(state, launcher, env):
    """Run one local MPI measurement and reuse all existing scientific checks."""
    state = Path(state).resolve()
    campaign, source, resources = _verify(state)
    request = read(state/'request.json')
    started = time.monotonic()
    with (state/'measurement.log').open('x') as log:
        process = subprocess.run(list(launcher)+payload(state), env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT)
    require(process.returncode == 0,
            'measurement exited '+str(process.returncode)+'; inspect measurement.log')
    result = read(state/'measurements/result.json')
    require(result['request'] == request and result['checkpoint'] == source['path'],
            'measured input differs')
    require(type(result.get('world_ranks')) is int and
            result['world_ranks'] == resources['world_ranks'] and
            type(result.get('requested_threads')) is int and
            result['requested_threads'] == resources['threads_per_rank'],
            'measurement rank/thread resource contract differs')
    checkpoint_format = source.get('checkpoint_format', 'SAMDPC2')
    require(result.get('checkpoint_format', checkpoint_format) == checkpoint_format,
            'checkpoint format differs')
    if checkpoint_format == 'SAMNCP1':
        require(result.get('integrity') == 'sha256-per-chunk' and
                result.get('checkpoint_manifest_sha256') == source['manifest_sha256'] and
                not result['index_created'] and result['index_build_seconds'] == 0 and
                'checkpoint_header_sha256' not in result and
                'checkpoint_payload_sha256' not in result,
                'native manifest/integrity evidence differs')
    else:
        require(bytes(result['checkpoint_header_sha256']).hex() == source['index_sha256'] and
                bytes(result['checkpoint_payload_sha256']).hex() == source['payload_sha256'],
                'verified digests differ')
    summary = check_results(request, result['variants'])
    execution = []
    for row in result['variants']:
        ranks = [read(state/'measurements'/('rank-%d-%d-%s.json' % (rank,row['repeat'],row['mode'])))
                 for rank in range(resources['world_ranks'])]
        validate_rank_results(ranks, row)
        execution.append(dict(mode=row['mode'], repeat=row['repeat'],
            observed_threads=row['contraction_execution']['observed_threads_per_rank'],
            maximum_batch_size=row['contraction_execution']['maximum_batch_size'],
            physical_slice_fetches_sum=sum(x['contraction_execution']['physical_slice_fetches'] for x in ranks),
            ledger_cumulative_peak_bytes_max=max(x['ledger_cumulative_peak_bytes'] for x in ranks),
            rss_cumulative_peak_kib_max=max(x['rss_cumulative_peak_kib'] for x in ranks)))
        if row.get('sample_file'):
            name = row['sample_file']
            require(Path(name).name == name, 'invalid sample output path')
            sample = state/'measurements'/name
            require(sample.is_file() and sample.stat().st_size ==
                    request['shots']*(len(request['site_ids'])+1), 'sample output missing or truncated')
    _verify(state)
    summary.update(schema='sam.x86.measurement.result.v1',
        total_process_seconds=time.monotonic()-started, resources=resources,
        memory_status='NOT_VERIFIED', source_checkpoint=source['path'],
        checkpoint_format=checkpoint_format, integrity_index=campaign['integrity_index'],
        inspection_seconds=result['inspection_seconds'], recovery_seconds=result['recovery_seconds'],
        index_build_seconds=result['index_build_seconds'], index_created=result['index_created'],
        read_strategy=result['read_strategy'], execution=execution)
    if checkpoint_format == 'SAMNCP1':
        summary.update(integrity=result['integrity'],
                       checkpoint_manifest_sha256=result['checkpoint_manifest_sha256'])
    else:
        summary.update(integrity_index_sha256=result['integrity_index_sha256'],
                       indexed_document_sha256=result['indexed_document_sha256'])
    write(state/'result.json', summary)
    return summary

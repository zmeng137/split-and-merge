"""Summarize rank-local progress logs without reading tensors or contacting MPI."""
import argparse
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import statistics

try:
    from .profile_stream import records as stream_records, compact_boundary, FINAL_PHASES, FinalRecords
except ImportError:
    from profile_stream import records as stream_records, compact_boundary, FINAL_PHASES, FinalRecords


def distribution(values):
    pairs = sorted(values.items())
    slow = max(pairs, key=lambda item: item[1])
    return dict(min=min(values.values()), median=statistics.median(values.values()),
                max=slow[1], max_rank=slow[0], ranks=len(values))


def _optional_int(row, name):
    value = row.get(name)
    return None if value is None else int(value)


def _consume(stream, remaining, rank, variant, groups, max_groups=None,
             boundary_sink=None, final_records=None):
    active, occurrences, facts = {}, {}, {}
    omitted = 0
    for row in stream_records(stream, remaining, facts):
        try:
            stage = str(row['stage'])
            phase = str(row.get('phase', ''))
            elapsed = float(row['elapsed_seconds'])
            if not math.isfinite(elapsed):
                raise ValueError('nonfinite elapsed')
            counters = row.get('stage_numerical', row.get('numerical', {}))
            if not isinstance(counters, dict) or not isinstance(row.get('numerical', {}), dict):
                raise ValueError('non-object counters')
            group_rank = _optional_int(row, 'group_rank')
            original_phase = phase
            # Independent source/compute/agreement/return lifecycles are not
            # the numerical stage lifecycle, even when sharing its stage name.
            if phase.endswith(('_begin', '_end')) and phase not in FINAL_PHASES and not phase.startswith('group_'):
                stage += ':' + phase.rsplit('_', 1)[0]
                phase = phase.rsplit('_', 1)[1]
            key = (variant, stage, int(row['block']), int(row.get('batch_begin', 0)),
                   _optional_int(row, 'group_id'), _optional_int(row, 'group_count'),
                   _optional_int(row, 'group_size'), _optional_int(row, 'ready_job_id'),
                   _optional_int(row, 'ready_wave_id'))
        except (ValueError, KeyError, TypeError, OverflowError):
            facts['invalid_records'] += 1
            continue
        boundary = compact_boundary(row, rank, variant)
        if boundary is not None and boundary_sink is not None:
            boundary_sink(boundary)
        if (original_phase in FINAL_PHASES or row['stage'] in FINAL_PHASES) and final_records is not None:
            final_kind = original_phase if original_phase in FINAL_PHASES else str(row['stage'])
            final_records[(rank, variant, final_kind)] = boundary
        if phase == 'begin':
            ordinal = occurrences.get(key, 0)
            group_key = key + (ordinal,)
            if group_key not in groups and max_groups is not None and len(groups) >= max_groups:
                omitted += 1
                active.pop(key, None)
                continue
            occurrences[key] = ordinal + 1
            active[key] = (ordinal, elapsed, row.get('numerical', {}))
        if key not in active:
            continue
        ordinal, started, baseline = active[key]
        group = groups.setdefault(key + (ordinal,), {})
        previous = group.get(rank, {})
        counters = row.get('stage_numerical')
        if counters is None:
            counters = {name: value - baseline.get(name, 0)
                        for name, value in row.get('numerical', {}).items()
                        if isinstance(value, (int, float)) and
                        isinstance(baseline.get(name, 0), (int, float)) and
                        name not in ('peak_weight_panel_values', 'cdf_threads_max', 'ready_group_maximum')}
        counters = {name: value for name, value in counters.items()
                    if isinstance(value, (int, float)) and math.isfinite(value)}
        record = dict(seconds=elapsed-started, counters=counters,
                      complete=phase == 'end', compute_done=phase in ('group_compute_done', 'end'),
                      compute_seconds=previous.get('compute_seconds'),
                      group_counters=previous.get('group_counters', {}),
                      group_times=previous.get('group_times', {}).copy(),
                      group_rank=group_rank if group_rank is not None else previous.get('group_rank'))
        if previous.get('complete'):
            # Group completion can follow the numerical stage end. Preserve
            # its stage duration/counters, storing group measurements separately.
            record.update(seconds=previous['seconds'], counters=previous['counters'], complete=True)
        record['compute_done'] |= previous.get('compute_done', False)
        if phase == 'group_compute_done':
            record.update(compute_seconds=elapsed-started, group_counters=counters)
            record['group_times']['compute_done'] = elapsed
        elif phase == 'group_agreement_done' and 'compute_done' in record['group_times']:
            record['group_times']['agreement_seconds'] = elapsed-record['group_times']['compute_done']
        elif phase == 'group_return_begin':
            record['group_times']['return_begin'] = elapsed
        elif phase == 'group_return_done' and 'return_begin' in record['group_times']:
            record['group_times']['return_seconds'] = elapsed-record['group_times']['return_begin']
        group[rank] = record
    facts['omitted_rank_occurrences'] = omitted
    return facts


def _result(groups,skipped,**extra):
    stages = []
    order=lambda item:tuple((value is not None,value) for value in item[0])
    for key, ranks in sorted(groups.items(),key=order):
        metrics = set().union(*(r['counters'] for r in ranks.values()))
        group_compute={rank:r['compute_seconds'] for rank,r in ranks.items()
                       if r['compute_seconds'] is not None}
        group_ranks=sorted({r['group_rank'] for r in ranks.values()
                            if r['group_rank'] is not None})
        stage=dict(variant=key[0], stage=key[1], block=key[2], batch_begin=key[3],
            group_id=key[4],group_count=key[5],group_size=key[6],ready_job_id=key[7],
            ready_wave_id=key[8],occurrence=key[9],ranks_observed=len(ranks),
            completed_ranks=sum(r['complete'] for r in ranks.values()),
            compute_done_ranks=sum(r['compute_done'] for r in ranks.values()),
            group_ranks_observed=group_ranks,
            completion_scope='observed subgroup ranks only; not world-rank completion',
            wall_seconds=distribution({rank: r['seconds'] for rank, r in ranks.items()}),
            numerical={name: distribution({rank: r['counters'][name] for rank, r in ranks.items()
                                          if name in r['counters']}) for name in sorted(metrics)})
        if group_compute:
            stage['group_compute_seconds']=distribution(group_compute)
            group_metrics = set().union(*(r.get('group_counters', {}) for r in ranks.values()))
            stage['group_numerical'] = {name: distribution({rank: r['group_counters'][name]
                for rank, r in ranks.items() if name in r.get('group_counters', {})})
                for name in sorted(group_metrics)}
        for name in ('agreement_seconds', 'return_seconds'):
            values = {rank: r['group_times'][name] for rank, r in ranks.items()
                      if name in r['group_times']}
            if values:
                stage['group_' + name] = distribution(values)
        if key[1] == 'ready_source':
            stage['completion_scope'] = 'observed parent-communicator ranks for source routing; not target subgroup execution'
        stages.append(stage)
    result=dict(schema='sam.measurement.rank_profile.v1',stages=stages,skipped=skipped,
                timing_note='Rank-local and group-local timelines may overlap. Completed ranks are only the observed subgroup ranks, not world-rank completion. Do not sum across groups or sum parent and child timers. MPI call time includes waiting; GEMM includes unobserved library communication. Incomplete ranks are observed-to-last-record lower bounds.')
    result.update(extra)
    return result


def summarize_records(records):
    groups,skipped,final_records={},[],FinalRecords(len(records))
    for name,data in sorted(records.items()):
        match=re.fullmatch(r'numerical-rank-(\d+)-(.+)\.jsonl',name)
        if not match:continue
        with io.BytesIO(data) as stream:
            _consume(stream,len(data),int(match[1]),match[2],groups,final_records=final_records)
    return _result(groups,skipped,final_records=list(final_records.values()),
                   final_records_omitted=final_records.omitted_records)


def summarize_paths(paths,max_groups=4096,max_source_bytes=None,boundary_sink=None):
    """Stream complete open-time prefixes with a bounded detailed stage table."""
    if type(max_groups) is not int or max_groups<=0:
        raise ValueError('max_groups must be positive')
    if max_source_bytes is not None and (type(max_source_bytes) is not int or max_source_bytes<=0):
        raise ValueError('max_source_bytes must be positive')
    paths = sorted(map(Path, paths))
    requested_groups = max_groups
    # Bound the cross-product of detailed groups and ranks, while compact
    # boundary capture continues for every source independently of this cap.
    max_groups = min(max_groups, max(1, 16384 // max(1, len(paths))))
    groups,skipped,sources,final_records={},[],[],FinalRecords(len(paths))
    omitted_occurrences=0
    for path in paths:
        match=re.fullmatch(r'numerical-rank-(\d+)-(.+)\.jsonl',path.name)
        if not match:continue
        try:
            entry=path.lstat()
            if path.is_symlink() or not stat.S_ISREG(entry.st_mode):
                raise ValueError('linked or non-regular profile')
            with path.open('rb') as stream:
                before=os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode):
                    raise ValueError('profile changed to a non-regular file')
                allowance=before.st_size if max_source_bytes is None else min(
                    before.st_size,max_source_bytes)
                facts=_consume(stream,allowance,int(match[1]),match[2],
                    groups,max_groups=max_groups,boundary_sink=boundary_sink,final_records=final_records)
                scanned=facts['scanned_bytes']
                after=os.fstat(stream.fileno())
            sources.append(dict(file=path.name,observed_bytes=before.st_size,
                truncated=scanned!=before.st_size,
                changed_during_scan=after.st_size!=before.st_size or
                    after.st_mtime_ns!=before.st_mtime_ns,
                **facts))
            omitted_occurrences+=facts['omitted_rank_occurrences']
        except (OSError,ValueError) as error:
            skipped.append(dict(file=path.name,reason=str(error)))
    complete=not skipped and all(not source['truncated'] for source in sources)
    return _result(groups,skipped,source_scope=(
        'complete_observed_prefixes' if complete else
        'bounded_initial_prefixes' if not skipped else 'available_initial_prefixes'),
        sources=sources,sources_discovered=len(sources)+len(skipped),
        final_records=list(final_records.values()),
        final_records_omitted=final_records.omitted_records,
        groups_limit=max_groups,groups_limit_requested=requested_groups,
        omitted_rank_occurrences=omitted_occurrences,
        stages_truncated=bool(omitted_occurrences))


def summarize(directory):
    return summarize_paths(Path(directory).glob('numerical-rank-*.jsonl'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measurements', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    data = json.dumps(summarize(args.measurements), indent=2, allow_nan=False) + '\n'
    if args.output:
        with args.output.open('w', encoding='utf-8', newline='\n') as stream:
            stream.write(data)
    else:
        print(data, end='')


if __name__ == '__main__':
    main()

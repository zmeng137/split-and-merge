"""Validate diagnostic completeness without treating missing data as zero."""
from sam_lingsheng.submit import read_json
from .bundle import checked_member, sha256


def collect(attempt, resources, source_commit, executable_sha256):
    rss, profiles, io = [], [], []
    for rank in range(resources['world_ranks']):
        record=read_json(attempt/'io-memory'/f'rank-{rank}.json')
        if (record.get('schema')!='sam.lingsheng-io-memory-observation.v1' or
                record.get('world_rank')!=rank or record.get('overflow') is not False):
            raise ValueError('invalid or overflowed IO observation')
        peak=record.get('process_peak_rss_bytes')
        if type(peak) is not int or peak<=0:raise ValueError('process RSS observation unavailable')
        if peak>resources['request']['budget']['rank_memory_bytes']:
            raise ValueError('observed process RSS exceeds requested rank memory')
        rss.append(peak);io.append(record)
        profile=read_json(attempt/'profile'/f'rank-{rank:05d}.profile.json')
        identity=profile.get('identity',{})
        if profile.get('schema')!='sam.performance_rank_receipt.v1':
            raise ValueError(f'rank {rank} profile schema unsupported')
        if profile.get('logical_rank')!=rank:
            raise ValueError(f'rank {rank} profile rank identity mismatch')
        if identity.get('source_commit')!=source_commit:
            raise ValueError(f'rank {rank} profile source identity mismatch')
        if identity.get('executable_sha256')!=executable_sha256:
            raise ValueError(f'rank {rank} profile executable identity mismatch')
        trace=profile['exclusive_interval_trace_receipt']
        if trace.get('overflowed') is True:
            raise ValueError(f'rank {rank} profile capacity exhausted: '
                f'capacity={trace.get("record_capacity")}, used={trace.get("record_count")}, '
                f'policy={profile.get("capture_policy", "full-intervals-v1")}')
        if profile.get('profile_valid') is not True:
            raise ValueError(f'rank {rank} profile structure invalid: '
                f'{profile.get("exclusive_interval_structure", {}).get("error")}; '
                f'{profile.get("invalid_reason")}')
        path=attempt/'profile'/checked_member(trace['relative_path'])
        if trace.get('overflowed') is not False or path.stat().st_size!=trace['bytes'] or sha256(path)!=trace['sha256']:
            raise ValueError('profile trace incomplete or changed')
        trace_format=trace.get('format','sam.exclusive-interval-trace.v1')
        if trace_format=='sam.exclusive-sums.v1':
            _validate_online_summary(read_json(path),profile,rank)
        elif trace_format!='sam.exclusive-interval-trace.v1':
            raise ValueError(f'rank {rank} profile trace format unsupported: {trace_format}')
        profiles.append(profile)
    return dict(per_rank_process_peak_rss_bytes=rss,
        planned_rank_peak_bytes=resources['rank_peak_bytes'],
        rss_above_planned_peak=[peak>planned for peak,planned in zip(rss,resources['rank_peak_bytes'])],
        memory_scope='per-process lifetime high-water; simultaneous node peak unavailable',
        per_rank_timings=[profile['timings'] for profile in profiles],
        io_observations=io,
        profiler_details='profile/rank-*.profile.json and interval traces; unavailable counters remain unavailable')


def _uint64(value, minimum=0, maximum=(1 << 64) - 1):
    """Match the producer's unsigned integer fields, excluding JSON booleans."""
    return type(value) is int and minimum <= value <= maximum


def _validate_online_summary(summary, profile, rank):
    """Check compact accounting against its window and published receipt."""
    error=f'rank {rank} compact profile structure invalid or category conservation failed'
    categories=summary.get('exclusive_category_ns')
    receipt_categories=profile.get('exclusive_category_ns')
    trace=profile.get('exclusive_interval_trace_receipt',{})
    structure=profile.get('exclusive_interval_structure',{})
    timings=profile.get('timings',{})
    if not all(isinstance(value,dict) for value in
               (categories,receipt_categories,trace,structure,timings)):
        raise ValueError(error)
    wall=timings.get('rank_process_wall_ns',{})
    if not isinstance(wall,dict):
        raise ValueError(error)
    # Each duplicated field is checked independently: None==None and True==1
    # are not proof that either side contains valid producer data.
    summary_integers=('begin_ns','end_ns','control_thread_token',
        'covered_union_ns','raw_nested_overlap_ns','observed_scope_count',
        'stack_capacity','peak_stack_depth')
    structure_integers=('covered_union_ns','raw_nested_overlap_ns',
        'maximum_nesting_depth','exclusive_overlap_ns','gap_ns','out_of_window_ns')
    if not (all(_uint64(summary.get(key)) for key in summary_integers) and
            all(_uint64(structure.get(key)) for key in structure_integers) and
            _uint64(summary.get('logical_rank'),maximum=(1 << 32)-1) and
            _uint64(trace.get('record_capacity'),minimum=1,maximum=8000000) and
            _uint64(trace.get('record_count'),minimum=1) and
            _uint64(profile.get('observed_scope_count'),minimum=1) and
            _uint64(wall.get('total_ns'),minimum=1) and
            categories and
            all(_uint64(value) for value in categories.values()) and
            all(_uint64(value) for value in receipt_categories.values())):
        raise ValueError(error)
    begin,end=summary['begin_ns'],summary['end_ns']
    depth,capacity=summary['peak_stack_depth'],summary['stack_capacity']
    overlap=summary['raw_nested_overlap_ns']
    valid=(summary.get('schema')=='sam.exclusive-sums.v1' and
        summary['logical_rank']==rank and summary.get('valid') is True and
        summary.get('overflowed') is False and summary.get('error')=='NONE' and
        profile.get('capture_policy')=='online-exclusive-sums-v1' and
        begin<end and 1<=depth<=capacity<=8000000 and
        summary['observed_scope_count']>=depth and
        overlap<=(end-begin)*(depth-1) and
        categories==receipt_categories and sum(categories.values())==end-begin and
        summary['covered_union_ns']==end-begin and
        capacity==trace['record_capacity'] and depth==trace['record_count'] and
        summary['observed_scope_count']==profile['observed_scope_count'] and
        structure.get('error')=='NONE' and
        structure['covered_union_ns']==summary['covered_union_ns'] and
        structure['raw_nested_overlap_ns']==overlap and
        structure['maximum_nesting_depth']==depth and
        structure['exclusive_overlap_ns']==structure['gap_ns']==structure['out_of_window_ns']==0 and
        wall.get('status')=='OBSERVED' and wall['total_ns']==end-begin)
    if not valid:
        raise ValueError(error)

#!/usr/bin/env python3
"""Read existing profiler files only; never contact or change the running job."""
import argparse
import collections
import json
import math
from pathlib import Path
import re
import time


def records(path):
    with path.open('rb') as stream:
        while True:
            raw = stream.readline(8 << 20)
            if not raw:
                return
            if len(raw) >= 8 << 20:
                raise ValueError('profiler record exceeds bound: ' + str(path))
            if not raw.endswith(b'\n'):
                return  # Concurrent append: a partial final record is not evidence.
            value = json.loads(raw)
            if isinstance(value, dict) and 'monotonic_ns' in value:
                yield value


def counter_delta(before, after, field):
    result = {}
    for name, value in after.get(field, {}).items():
        old = before.get(field, {}).get(name, {})
        row = {}
        for key in ('calls', 'ns', 'failures', 'outbound_bytes'):
            if key == 'outbound_bytes' and (key not in value or value[key] is None):
                row[key] = None
                continue
            prior = old.get(key, 0)
            if prior is None:
                row[key] = None
                continue
            delta = value.get(key, 0) - prior
            if delta < 0:
                raise ValueError('counter reset within run: ' + field + '/' + name)
            row[key] = delta
        if row['calls'] or row['ns'] or row['failures']:
            result[name] = row
    return result


def aggregate(rows):
    result = {}
    for name in sorted({key for row in rows for key in row}):
        values = [row.get(name, {}) for row in rows]
        seconds = [v.get('ns', 0)/1e9 for v in values]
        byte_values = [v.get('outbound_bytes', 0) for v in values]
        result[name] = dict(calls_sum=sum(v.get('calls', 0) for v in values),
                            seconds_min=min(seconds), seconds_max=max(seconds),
                            failures_sum=sum(v.get('failures', 0) for v in values),
                            outbound_bytes_sum=None if None in byte_values else sum(byte_values))
    return result


ROUTE_DETAIL_TIMERS = ('route_setup_seconds', 'route_send_pack_seconds',
                       'route_receive_apply_seconds', 'route_agreement_seconds')


def nonnegative_number(value):
    return (isinstance(value,(int,float)) and not isinstance(value,bool)
            and math.isfinite(value) and value>=0)


def operation_summary(values):
    """One logical operation: time/calls use rank maxima; wire bytes sum senders."""
    first=values[0][1]
    result={key:first.get(key) for key in ('kind','layer','ordinal','block','source_block',
        'owner_first_rank','owner_ranks','grid','tile','input_shape','output_shape',
        'core_ranks','core_grid','core_nodes','core_threads','core_tile','owner_nodes','threads',
        'input_layout_hash','output_layout_hash','full_rank','retained_rank','gemm_first_mnk','gemm_last_mnk')}
    result['rank_count']=len({rank for rank,_ in values})
    result['participants']=first.get('participants',first.get('owner_ranks'))
    result['complete']=result['participants']==result['rank_count']
    result['failures']=sum(bool(v.get('failed')) for _,v in values)
    durations=[max(0,v['end_ns']-v['begin_ns'])/1e9 for _,v in values]
    result.update(seconds_min=min(durations),seconds_max=max(durations))
    result['gemm_group_calls']=max(v.get('gemm_calls',0) for _,v in values)
    core_complete=result['complete'] and all(v.get('core_statistics_available') and
        not v.get('core_statistics_overflow') for _,v in values)
    result['core_statistics_available']=core_complete
    tensor_complete=result['complete'] and all(v.get('tensor_path_statistics_available') for _,v in values)
    result['tensor_path_statistics_available']=tensor_complete
    for field in ('numeric_sent_bytes','wire_sent_bytes','wire_received_bytes',
                  'core_numeric_sent_bytes','core_numeric_received_bytes','core_wire_sent_bytes','core_wire_received_bytes',
                  'input_redistribution_wire_bytes','output_redistribution_wire_bytes'):
        amounts=[v.get(field) for _,v in values]
        result['reported_'+field]=None if None in amounts else sum(amounts)
        complete=core_complete if field.startswith('core_') else tensor_complete if field.endswith('_redistribution_wire_bytes') else result['complete']
        result[field]=result['reported_'+field] if complete else None
    for field in ('gemm_preparation_seconds','gemm_protocol_seconds','gemm_finite_seconds',
                  'gemm_library_seconds','redistribution_seconds','mapping_seconds',
                  'packing_seconds','communication_seconds','gemm_preparations',
                  'gemm_protocol_collectives','gemm_finite_collectives','route_frames',
                  'ledger_peak_total_bytes','planned_peak_bytes','redistribution_passes',
                  'core_route_seconds','core_svd_seconds','core_qr_lq_seconds','core_backtransform_seconds',
                  'core_route_calls','core_route_frames'):
        result[field+'_max']=max(v.get(field,0) for _,v in values)
    for field in ('merge_direct_outputs','retained_gate_outputs','input_redistribution_passes','output_redistribution_passes'):
        result[field+'_max']=max(v.get(field,0) for _,v in values) if tensor_complete else None
    packed_fields=('packed_gate_outputs','packed_gate_frames','packed_threads','packed_dimension',
                   'packed_pack_seconds','packed_unpack_seconds','packed_local_values','packed_padded_values',
                   'packed_pack_bytes','packed_unpack_bytes','packed_complex_multiply_adds')
    packed_complete=result['complete'] and all(v.get(field) is not None for _,v in values for field in packed_fields)
    result['packed_statistics_available']=packed_complete
    for field in ('packed_local_values','packed_padded_values','packed_pack_bytes',
                  'packed_unpack_bytes','packed_complex_multiply_adds'):
        amounts=[v.get(field) for _,v in values]
        result[field+'_sum']=sum(amounts) if packed_complete and None not in amounts else None
    for field in ('packed_gate_outputs','packed_gate_frames','packed_threads','packed_dimension',
                  'packed_pack_seconds','packed_unpack_seconds'):
        result[field+'_max']=max(v.get(field,0) for _,v in values) if packed_complete else None
    route_complete=result['complete'] and all(v.get('route_detail_available') is True for _,v in values)
    result['route_detail_available']=route_complete
    for field in ROUTE_DETAIL_TIMERS+('route_agreement_calls',):
        amounts=[v.get(field) for _,v in values]
        result[field+'_max']=max(amounts) if route_complete and all(nonnegative_number(v) for v in amounts) else None
    for field in ('exchanged_gate_outputs','partner_gate_outputs'):
        amounts=[v.get(field) for _,v in values]
        result[field+'_max']=max(amounts) if result['complete'] and all(nonnegative_number(v) for v in amounts) else None
    return result


TRADEOFF_TIMERS = ('gemm_library_seconds', 'gemm_preparation_seconds',
    'gemm_protocol_seconds', 'gemm_finite_seconds', 'packed_pack_seconds',
    'packed_unpack_seconds', 'redistribution_seconds', 'mapping_seconds',
    'packing_seconds', 'communication_seconds', 'core_route_seconds',
    'core_svd_seconds', 'core_qr_lq_seconds', 'core_backtransform_seconds') + ROUTE_DETAIL_TIMERS


def owner_tradeoffs(operations):
    """Observed serial work only; never fit a performance model or choose a path.

    Components all come from one rank per bucket. Independent owners and kinds
    are separate; cross-rank clocks are never compared. Missing/overlapping
    records cannot establish a full total. Library/route child timers overlap.
    """
    identity=('layer','kind','block','owner_first_rank','owner_ranks')
    buckets=collections.defaultdict(list)
    for values in operations.values():
        if values:
            buckets[tuple(values[0][1].get(k) for k in identity)].append(values)

    valid=nonnegative_number

    def measured_sum(values):
        return sum(values) if all(valid(v) for v in values) else None

    rows=[]
    for key, groups in buckets.items():
        by_rank=collections.defaultdict(list)
        complete=True
        members=None
        cases=[]
        for values in groups:
            ranks={rank for rank,_ in values}
            first=values[0][1]
            expected=first.get('participants',first.get('owner_ranks'))
            complete=complete and bool(expected) and len(values)==len(ranks)==expected
            complete=complete and (members is None or members==ranks)
            members=ranks
            case={k:first.get(k) for k in ('ordinal','source_block','input_shape','output_shape',
                'grid','tile','threads','owner_nodes','core_ranks','core_grid','core_threads','core_tile',
                'input_layout_hash','output_layout_hash','full_rank','retained_rank')}
            case['packed_gate_outputs']=first.get('packed_gate_outputs')
            case['retained_gate_outputs']=first.get('retained_gate_outputs')
            cases.append(case)
            for rank,value in values:
                complete=complete and tuple(value.get(k) for k in identity)==key
                complete=complete and isinstance(rank,int) and rank>=0
                complete=complete and value.get('participants',value.get('owner_ranks'))==expected
                complete=complete and not value.get('failed') and not value.get('active')
                begin,end=value.get('begin_ns'),value.get('end_ns')
                if not valid(begin) or not valid(end) or end<begin:
                    complete=False
                    continue
                by_rank[rank].append(value)
        nonoverlapping=True
        for values in by_rank.values():
            ordered=sorted(values,key=lambda v:v['begin_ns'])
            if any(a['end_ns']>b['begin_ns'] for a,b in zip(ordered,ordered[1:])):
                nonoverlapping=False
        usable=bool(complete and nonoverlapping and by_rank)
        duration=lambda values:sum((v['end_ns']-v['begin_ns'])/1e9 for v in values)
        selected=max(by_rank,key=lambda rank:(duration(by_rank[rank]),-rank)) if usable else None
        selected_values=by_rank[selected] if usable else []
        all_values=[v for group in groups for _,v in group]
        row=dict(zip(identity,key))
        row.update(complete=bool(complete),nonoverlapping=nonoverlapping,
            operations=len(groups),recorded_ranks=sorted(r for r in by_rank if isinstance(r,int)),selected_rank=selected,
            observed_work_seconds=duration(selected_values) if usable else None,
            timings={field:measured_sum([v.get(field) for v in selected_values]) if usable else None
                     for field in TRADEOFF_TIMERS},cases=cases)
        route_complete=usable and all(v.get('route_detail_available') is True for v in all_values)
        row['route_detail_available']=bool(route_complete)
        if not route_complete:
            for field in ROUTE_DETAIL_TIMERS:
                row['timings'][field]=None
        row['route_agreement_calls']=measured_sum([v.get('route_agreement_calls') for v in selected_values]) if route_complete else None
        for field in ('exchanged_gate_outputs','partner_gate_outputs'):
            outputs=[max(v[field] for _,v in group) if all(valid(v.get(field)) for _,v in group) else None for group in groups]
            row[field]=measured_sum(outputs) if complete else None
        calls=[max(v['gemm_calls'] for _,v in group) if all(valid(v.get('gemm_calls'))
               for _,v in group) else None for group in groups]
        row['gemm_group_calls']=measured_sum(calls) if complete else None
        for field in ('numeric_sent_bytes','wire_sent_bytes'):
            row[field]=measured_sum([v.get(field) for v in all_values]) if complete else None
        row['local_pack_and_unpack_bytes']=measured_sum([v.get(field) for v in all_values
            for field in ('packed_pack_bytes','packed_unpack_bytes')]) if complete else None
        row['nic_sent_bytes']=None  # Off-rank traffic also includes intra-node transfers.
        rows.append(row)
    return sorted(rows,key=lambda r:(r['layer'] or 0,r['owner_first_rank'] or 0,
        str(r['kind']),r['block'] or 0))


def display_tradeoffs(result):
    """Display actual records; category totals are not additive time estimates."""
    def amount(value,scale=1):
        return 'unknown' if value is None else '%.6f'%(value/scale)
    print('Recorded owner work; timings use ONE selected rank per row.')
    print('Completed operations only; active calls and gaps outside scopes are excluded.')
    for row in result.get('owner_tradeoffs',[]):
        t=row['timings']
        print('layer=%s kind=%s block=%s owner=%s+%s ops=%d rank=%s '
              'work_s=%s calls=%s complete=%s nonoverlap=%s'%(row['layer'],row['kind'],
            row['block'],row['owner_first_rank'],row['owner_ranks'],row['operations'],
            row['selected_rank'],amount(row['observed_work_seconds']),row['gemm_group_calls'],
            row['complete'],row['nonoverlapping']))
        print('  GEMM_s=%s prepare_s=%s protocol_s=%s finite_s=%s local_pack_s=%s local_unpack_s=%s'%
            tuple(amount(t[k]) for k in TRADEOFF_TIMERS[:6]))
        print('  route_inclusive_s=%s mapping_s=%s route_pack_s=%s route_MPI_s=%s'%
            tuple(amount(t[k]) for k in TRADEOFF_TIMERS[6:10]))
        print('  core_route_s=%s SVD_s=%s QR_LQ_s=%s backtransform_s=%s'%
            tuple(amount(t[k]) for k in TRADEOFF_TIMERS[10:14]))
        print('  route_setup_s=%s route_send_pack_s=%s route_receive_apply_s=%s route_agreement_s=%s'%
            tuple(amount(t.get(k)) for k in ROUTE_DETAIL_TIMERS))
        print('  route_agreements=%s exchanged_gates=%s partner_gates=%s'%(
            amount(row.get('route_agreement_calls')),amount(row.get('exchanged_gate_outputs')),
            amount(row.get('partner_gate_outputs'))))
        print('  off_rank_numeric_GiB=%s routed_entry_GiB=%s local_pack_payload_GiB=%s NIC_bytes=unknown'%(
            amount(row['numeric_sent_bytes'],1<<30),amount(row['wire_sent_bytes'],1<<30),
            amount(row['local_pack_and_unpack_bytes'],1<<30)))
    print('Do not sum rows across parallel owners or sum parent and child timers.')
    print('PZGEMM time includes library MPI; route_MPI time includes waiting, not just link transfer.')
    print('Route detail covers instrumented tensor/owner routes; excludes core bridge/library MPI. Child timers can overlap one another and inclusive routes.')
    print('Legacy route_MPI includes remote-any agreement: do not add the children or subtract both from the parent.')
    print('Off-rank bytes include same-node ranks; entry bytes exclude MPI/network headers and library MPI.')
    print('This reader does not benchmark, predict an unexecuted path, or modify planner settings.')
    print('Use --json for actual shapes/layouts/grids/threads; match those before comparing runs.')


def analyze(attempt, layers=None):
    attempt = Path(attempt)
    requested = None if layers is None else set(layers)
    groups = collections.defaultdict(list)
    latest, warnings = [], []
    operations=collections.defaultdict(list)
    operations_available=False
    operation_detail_complete=True
    for path in sorted((attempt/'live').glob('rank-*.live.jsonl')):
        previous = None
        last = None
        for record in records(path):
            last = record
            event, layer = record.get('event'), record.get('layer')
            if record.get('progress_policy', {}).get('native_operation_detail') == 'periodic_samples_and_failures':
                operation_detail_complete=False
            operation=record.get('native_operation')
            if operation is not None:
                operations_available=True
                if event in ('native_operation_end','native_operation_failed') and not operation.get('active') and (
                        requested is None or operation.get('layer') in requested):
                    key=tuple(operation.get(field) for field in ('layer','kind','ordinal','block',
                        'source_block','owner_first_rank','owner_ranks'))
                    operations[key].append((record.get('rank'),operation))
            if event == 'startup':
                previous = record
            if event != 'layer_end':
                continue
            if requested is None or layer in requested:
                if previous is None or previous.get('layer') != layer-1:
                    warnings.append('%s layer %s missing adjacent baseline' % (path.name, layer))
                else:
                    groups[layer].append((previous, record))
            previous = record
        if last is not None:
            active = {k:dict(active=v['active'], elapsed_at_record_seconds=max(0,
                      (last['monotonic_ns']-v.get('active_begin_ns',last['monotonic_ns']))/1e9))
                      for k,v in last.get('factor_stages',{}).items() if v.get('active')}
            latest.append(dict(rank=last.get('rank'),layer=last.get('layer'),event=last.get('event'),
                age_seconds=max(0,time.time()-path.stat().st_mtime),active=active))
            operation=last.get('native_operation')
            latest[-1]['native_operation']=None if operation is None else dict(operation,
                elapsed_at_record_seconds=max(0,(operation.get('end_ns') or last['monotonic_ns'])-
                    operation.get('begin_ns',last['monotonic_ns']))/1e9)
            if last.get('non_detail_overflow') or last.get('diagnostic_errors'):
                warnings.append(path.name + ': incomplete diagnostic counters')
    if not operation_detail_complete:
        warnings.append('Native operation detail is rate-limited: native_operations and owner_tradeoffs '
                        'describe emitted samples only; factor/region/MPI counters remain cumulative.')
    result = dict(schema='sam.profile-report.v1', attempt=str(attempt),latest=latest,
                  layers={},native_flow=[],warnings=warnings,
                  native_operations_available=operations_available,
                  native_operation_detail_complete=operation_detail_complete,
                  native_operations=[operation_summary(v) for v in operations.values()],
                  owner_tradeoffs=owner_tradeoffs(operations),
                  scope='rank-local inclusive stage times; nested rows overlap; MPI coverage is partial')
    for layer, pairs in sorted(groups.items()):
        elapsed = [(b['monotonic_ns']-a['monotonic_ns'])/1e9 for a,b in pairs]
        summary = dict(ranks=len(pairs), layer_interval_seconds_min=min(elapsed),
                       layer_interval_seconds_max=max(elapsed))
        for field in ('factor_stages','native_mpi','regions'):
            summary[field] = aggregate([counter_delta(a,b,field) for a,b in pairs])
        result['layers'][str(layer)] = summary
    log = attempt/'sam.log'
    if log.is_file():
        with log.open(errors='replace') as stream:
            for line in stream:
                match=re.search(r'\[native-resident-(layer|regroup)\]\s+(.*)',line)
                if match:
                    row=dict(kind=match[1])
                    for key,value in re.findall(r'(\w+)=([0-9.]+)',match[2]):
                        row[key] = float(value) if '.' in value else int(value)
                    if requested is None or row.get('layer') in requested:
                        result['native_flow'].append(row)
    return result


def display(result):
    latest=result['latest']
    print('ranks:',len(latest),'last layer/event:',dict(collections.Counter(
        (r['layer'],r['event']) for r in latest)))
    print('active stages:',dict(collections.Counter(tuple(sorted(r['active'])) for r in latest)))
    if latest:
        print('oldest file age: %.1f seconds' % max(r['age_seconds'] for r in latest))
    current=collections.Counter()
    packed_current=collections.defaultdict(list)
    for rank in latest:
        op=rank.get('native_operation')
        if op and op.get('active'):
            current[(op.get('layer'),op.get('kind'),op.get('block'),op.get('owner_first_rank'),
                op.get('owner_ranks'),tuple(op.get('grid',[])),op.get('core_ranks'))]+=1
            if op.get('packed_dimension'):
                packed_current[(op.get('layer'),op.get('block'),op.get('owner_first_rank'),
                    op.get('owner_ranks'),op['packed_dimension'])].append(op)
    if current:
        print('active operations (layer,kind,block,first_rank,owner_ranks,grid,core_ranks):',dict(current))
    for key,values in packed_current.items():
        print('active packed gate layer=%s block=%s first_rank=%s auxiliary_grid=1x%s dimension=%s '
              'reported_ranks=%d frames=%d..%d local_threads_max=%d'%(
            *key,len(values),min(v.get('packed_gate_frames',0) for v in values),
            max(v.get('packed_gate_frames',0) for v in values),max(v.get('packed_threads',0) for v in values)))
    for layer, summary in result['layers'].items():
        print('\nLAYER %s ranks=%d interval=%.3f..%.3f s' % (layer,summary['ranks'],
            summary['layer_interval_seconds_min'],summary['layer_interval_seconds_max']))
        for field in ('factor_stages','native_mpi','regions'):
            print(field + ': calls=sum across ranks, seconds=min..max across ranks')
            for name,row in sorted(summary[field].items(),key=lambda x:x[1]['seconds_max'],reverse=True):
                amount=row['outbound_bytes_sum']
                print('  %-29s %10d %11.3f..%11.3f failures=%d send_MiB=%s' %
                      (name,row['calls_sum'],row['seconds_min'],row['seconds_max'],row['failures_sum'],
                       'unavailable' if amount is None else '%.3f'%(amount/(1<<20))))
    for row in result['native_flow']:
        print('NATIVE_FLOW',json.dumps(row,sort_keys=True))
    if result.get('native_operations_available'):
        print('\nCompleted native operations (12 slowest; --json contains every operation):')
        for op in sorted(result['native_operations'],key=lambda v:v['seconds_max'],reverse=True)[:12]:
            amount=op['numeric_sent_bytes']
            print('  layer=%s %-18s block=%s owner=%s+%s grid=%s core=%s seconds=%.3f '
                  'GEMM=%d route_GiB=%s prep=%.3f protocol=%.3f finite=%.3f library=%.3f'%(
                op['layer'],op['kind'],op['block'],op['owner_first_rank'],op['owner_ranks'],
                op['grid'],op['core_ranks'],op['seconds_max'],op['gemm_group_calls'],
                'unknown' if amount is None else '%.6f'%(amount/(1<<30)),
                op['gemm_preparation_seconds_max'],op['gemm_protocol_seconds_max'],
                op['gemm_finite_seconds_max'],op['gemm_library_seconds_max']))
            if op.get('tensor_path_statistics_available'):
                wire=lambda key: 'unknown' if op[key] is None else '%.6f'%(op[key]/(1<<30))
                print('    direct_merge=%s retained_gate=%s input_routes=%s output_routes=%s '
                      'input_wire_GiB=%s output_wire_GiB=%s'%(
                    op['merge_direct_outputs_max'],op['retained_gate_outputs_max'],
                    op['input_redistribution_passes_max'],op['output_redistribution_passes_max'],
                    wire('input_redistribution_wire_bytes'),wire('output_redistribution_wire_bytes')))
            if op.get('packed_statistics_available') and op['packed_gate_outputs_max']:
                print('    packed dimension=%d grid=1x%s frames=%d local_threads=%d '
                      'pack=%.3fs unpack=%.3fs local_payload_MiB=%.3f padded_values=%s'%(
                    op['packed_dimension_max'],op['owner_ranks'],op['packed_gate_frames_max'],
                    op['packed_threads_max'],op['packed_pack_seconds_max'],op['packed_unpack_seconds_max'],
                    (op['packed_pack_bytes_sum']+op['packed_unpack_bytes_sum'])/(1<<20),op['packed_padded_values_sum']))
        peak=max((op['ledger_peak_total_bytes_max'] for op in result['native_operations']),default=0)
        print('Maximum observed ledger charge: %.3f MiB (cumulative allocation peak, not OS RSS)'%(peak/(1<<20)))
    else:
        print('Operation-level geometry/route telemetry unavailable in this package.')
    for warning in result['warnings']:
        print('WARNING:',warning)
    print('\nStage times include waits and overlap; do not add nested rows.')
    print('route_numeric_bytes counts remote matrix values once at sender, excluding indices and library MPI.')
    print('MPI counters have partial coverage; missing bytes are unknown, not zero.')
    print('An active PZGESVD publishes its end only on return; a stale file does not prove deadlock.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',required=True,type=Path)
    parser.add_argument('--layer',type=int,action='append',help='repeat to select layers; default all complete layers')
    parser.add_argument('--json',action='store_true')
    parser.add_argument('--tradeoff',action='store_true',help='compare recorded per-owner work using same-rank timings; no benchmark')
    args=parser.parse_args()
    result=analyze(args.attempt,args.layer)
    if args.json: print(json.dumps(result,indent=2))
    elif args.tradeoff: display_tradeoffs(result)
    else: display(result)
    return 0 if result['latest'] else 1


if __name__=='__main__':
    raise SystemExit(main())

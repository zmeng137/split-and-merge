"""Bounded frontend observations; never infer a global phase from host clocks."""
import json
import hashlib
import math
from pathlib import Path
import re
import time

from sam_auto.io import read_json, require

SCHEMA = 'sam.frontend_progress.v1'
MODES = ('parallel', 'serial_incremental_qr')
TAIL_BYTES = 256 << 10
MAX_RANKS = 256
MAX_EVENTS = 64


def capabilities():
    return dict(schema='sam.frontend_capabilities.v1', input_schema='sam.job.v2',
        mode_field='execution.regroup_mode', default_mode='parallel', modes=[
            dict(value='parallel', label='并行版'),
            dict(value='serial_incremental_qr', label='串行版',
                 retention_kind='bond-dimension', initial_state='product')],
        progress_schema=SCHEMA, event_schema='sam.frontend_event.v1',
        animation=dict(scope='block_operations', gate_list_required=False),
        torus_mode_selection=False, phase_percent_available=False)


def _path(root, relative):
    path = root / relative
    require(not path.is_symlink() and (path == root or root in path.resolve().parents),
            'progress path escapes the selected attempt')
    return path


def _json(root, name):
    path = _path(root, name)
    if not path.is_file():
        return None
    try:
        return read_json(path)
    except json.JSONDecodeError:
        return None  # Ignore an in-flight metadata write.


def _lines(path):
    """Read only complete records from a bounded tail, even during a write."""
    with path.open('rb') as stream:
        stream.seek(0, 2)
        size = stream.tell()
        start = max(0, size - TAIL_BYTES)
        stream.seek(start)
        raw = stream.read(TAIL_BYTES)
    if start:
        boundary = raw.find(b'\n')
        raw = raw[boundary + 1:] if boundary >= 0 else b''
    rows = []
    def reject(value):
        raise ValueError('nonfinite progress value: ' + value)
    def floating(value):
        result = float(value)
        require(math.isfinite(result), 'nonfinite progress number')
        return result
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'duplicate progress key')
            result[key] = value
        return result
    for line in raw.split(b'\n')[:-1]:
        try:
            row = json.loads(line, parse_constant=reject, parse_float=floating, object_pairs_hook=pairs)
            if isinstance(row, dict):
                rows.append(row)
        except (ValueError, UnicodeDecodeError):
            continue
    return rows, bool(start)


def _legacy(row):
    operation = row.get('native_operation')
    if row.get('schema') != 'sam.live_probe.v1' or not isinstance(operation, dict):
        return None
    if type(row.get('rank')) is not int or not re.fullmatch(r'\d+', str(row.get('monotonic_ns', ''))):
        return None
    counters = row.get('factor_stages', {})
    if not isinstance(counters, dict):
        return None
    phase = 'operation'
    for name, kind in [('pzgesvd', 'svd'), ('local_svd', 'svd'),
                       ('orthogonal_apply_q', 'back_transform'),
                       ('orthogonal_factor', 'qr'), ('orthogonal_generate_q', 'qr'),
                       ('qr_lq', 'qr'), ('back_transform', 'back_transform')]:
        counter = counters.get(name, {})
        if isinstance(counter, dict) and counter.get('active'):
            phase = kind
            break
    status = 'failed' if operation.get('failed') else 'running' if operation.get('active') else 'completed'
    return dict(schema='sam.frontend_event.v1', rank=row['rank'],
        sequence=str(row['monotonic_ns']), monotonic_ns=str(row['monotonic_ns']),
        event=row.get('event'), scope='rank_local_sample', global_completion=False,
        operation={key: operation.get(key) for key in (
            'kind', 'layer', 'layer_ordinal', 'ordinal', 'block', 'source_block', 'input_shape',
            'output_shape', 'owner_ranks', 'owner_nodes', 'threads', 'grid')},
        phase=dict(kind=phase, status=status, percent=None), sampled=True)


def _event(row, rank):
    if row.get('schema') != 'sam.frontend_event.v1' or type(row.get('rank')) is not int or row.get('rank') != rank:
        return None
    if not all(isinstance(row.get(key), (str, int)) and not isinstance(row[key], bool)
               and re.fullmatch(r'\d+', str(row[key])) for key in ('sequence', 'monotonic_ns')):
        return None
    if not isinstance(row.get('operation'), dict) or not isinstance(row.get('phase'), dict):
        return None
    ordinal = row['operation'].get('layer_ordinal')
    if ordinal is not None and (type(ordinal) is not int or ordinal < 0):
        return None
    if row['phase'].get('status') not in ('running', 'completed', 'failed'):
        return None
    if row['phase'].get('kind') not in ('qr', 'svd', 'back_transform', 'operation') or row.get('global_completion') is not False:
        return None
    # Strings avoid JavaScript's 53-bit integer timestamp limit.
    row = dict(row, sequence=str(row['sequence']), monotonic_ns=str(row['monotonic_ns']))
    # Older/raw layer numbers have backend-dependent meanings. Do not guess.
    row['operation'] = dict(row['operation'], layer_ordinal=ordinal)
    row['phase'] = dict(row['phase'], percent=None)
    for key in ('begin_ns', 'end_ns', 'elapsed_ns'):
        if row['phase'].get(key) is not None:
            row['phase'][key] = str(row['phase'][key])
    return row


def _current(row):
    if row['phase']['status'] == 'failed':
        return row
    active = row.get('active_factor_stages')
    if isinstance(active, dict):
        for detail, kind in [('pzgesvd', 'svd'), ('orthogonal_factor', 'qr'),
                             ('orthogonal_generate_q', 'qr'), ('qr_lq', 'qr'),
                             ('back_transform', 'back_transform')]:
            counter = active.get(detail, {})
            if isinstance(counter, dict) and counter.get('active'):
                begin = str(counter.get('begin_ns', '0'))
                if not re.fullmatch(r'\d+', begin):
                    return None
                phase = dict(kind=kind, detail=detail, status='running', percent=None,
                             begin_ns=begin, end_ns=None,
                             elapsed_ns=str(max(0, int(row['monotonic_ns'])-int(begin))))
                observed = row['phase']
                observed_detail = 'svd' if detail == 'pzgesvd' else detail
                if (observed.get('kind') == kind and observed.get('detail') == observed_detail
                        and str(observed.get('begin_ns')) == begin
                        and isinstance(observed.get('execution'), dict)):
                    phase['execution'] = observed['execution']
                return dict(row, phase=phase)
        return row if row['phase']['kind'] == 'operation' and row['phase']['status'] == 'running' else None
    return row if row['phase']['status'] == 'running' else None


def _rank_current(values):
    last = values[-1]
    current = _current(last)
    if current is not None:
        return current
    # A nested phase can finish while a split or dispatched worker is still
    # active. Replay only starts present in this bounded rank-local history;
    # never infer a missing parent from an ordinal or another rank's clock.
    pending = {}
    for row in values:
        if row['phase']['kind'] != 'operation':
            continue
        instance = row['operation'].get('instance')
        if not isinstance(instance, str) or not re.fullmatch(r'[1-9]\d*', instance):
            continue
        if row['phase']['status'] == 'running':
            pending[instance] = row
        else:
            pending.pop(instance, None)
    if not pending:
        return None
    parent = next(reversed(pending.values()))
    phase = dict(parent['phase'])
    begin = str(phase.get('begin_ns', ''))
    if re.fullmatch(r'\d+', begin):
        phase['elapsed_ns'] = str(max(0, int(last['monotonic_ns']) - int(begin)))
    return dict(parent, monotonic_ns=last['monotonic_ns'], phase=phase)


def snapshot(attempt, cursor=None, rank_offset=0):
    root = Path(attempt).resolve(strict=True)
    require(root.is_dir(), 'attempt must be a directory')
    require(type(rank_offset) is int and rank_offset >= 0, 'rank_offset must be a nonnegative integer')
    launch = _json(root, 'run-started.json') or {}
    job_id = launch.get('job_id')
    identity = dict(attempt_id=root.name, attempt_binding=hashlib.sha256(str(root).encode()).hexdigest(),
                    job_id=None if job_id is None else str(job_id))
    # The caller's trusted cluster binding selects the attempt. Never accept a
    # browser-provided job ID as authorization to read a different directory.
    cursor = cursor or dict(identity=identity, ranks={})
    old_identity = cursor.get('identity', {})
    require(isinstance(old_identity, dict) and old_identity.get('attempt_id') == identity['attempt_id']
            and old_identity.get('attempt_binding') == identity['attempt_binding']
            and old_identity.get('job_id') in (None, identity['job_id']) and isinstance(cursor.get('ranks'), dict),
            'progress cursor belongs to another attempt or job')
    modes = None
    for name in ('params.json', 'user.json', 'job.json', 'planning-job.json'):
        job = _json(root, name)
        if job and job.get('schema') == 'sam.job.v2':
            modes = job.get('execution', {}).get('regroup_mode', 'parallel')
            break
    files = {}
    live = _path(root, 'live')
    if live.is_dir():
        for path in live.iterdir():
            match = re.fullmatch(r'rank-(\d+)\.(progress|live)\.jsonl', path.name)
            if not match:
                continue
            rank = int(match[1])
            _path(root, 'live/' + path.name)
            if rank not in files or match[2] == 'progress':
                files[rank] = path
    ranks, events, next_ranks = [], [], dict(cursor['ranks'])
    truncated = len(files) > MAX_RANKS
    for rank in sorted(files)[rank_offset:rank_offset+MAX_RANKS]:
        path = files[rank]
        rows, tail_cut = _lines(path)
        legacy = path.name.endswith('.live.jsonl')
        values = [value for row in rows
                  if (value := _event(_legacy(row) or {}, rank) if legacy else _event(row, rank))]
        if not values:
            continue
        # Ordering is rank-local only. No comparisons between host clocks.
        values = sorted({value['sequence']: value for value in values}.values(),
                        key=lambda value: int(value['sequence']))
        last = values[-1]
        age = max(0.0, time.time() - path.stat().st_mtime)
        ranks.append(dict(rank=rank, last=last, current=_rank_current(values), file_age_seconds=age, sampled=legacy))
        previous = cursor['ranks'].get(str(rank), {})
        require(isinstance(previous, dict), 'invalid rank cursor')
        require(not previous or previous.get('source') == ('legacy' if legacy else 'boundary'),
                'progress source changed; reset cursor')
        after = previous.get('sequence', '0')
        require(isinstance(after, str) and re.fullmatch(r'\d+', after), 'invalid cursor sequence')
        require(int(after) <= int(last['sequence']), 'progress sequence reset; use a fresh attempt')
        unseen = [value for value in values if int(value['sequence']) > int(after)]
        # Return the earliest bounded batch and advance only through returned
        # records; fast polling cannot silently skip unreturned stage boundaries.
        batch = unseen[:MAX_EVENTS]
        events.extend(batch)
        sequence = batch[-1]['sequence'] if batch else after
        next_ranks[str(rank)] = dict(source='legacy' if legacy else 'boundary', sequence=sequence)
        truncated = truncated or (tail_cut and int(after) < int(values[0]['sequence']) - (1 if not legacy else 0))
    observed_status = _json(root, 'status.json')
    result = _json(root, 'result.json')
    # Process end is reported only by the backend's terminal receipt, never by
    # one rank finishing its phase. Do not derive scheduler liveness from age.
    terminal = bool(observed_status and observed_status.get('status') in (
        'COMPLETE', 'FAILED', 'PREPARE_FAILED', 'INTERRUPTED_UNKNOWN'))
    if result and result.get('schema') == 'sam.auto-result.v1' and result.get('phase') != 'dispatch':
        terminal = result.get('status') in ('completed', 'failed')
    active = [row['current'] for row in ranks if row['current'] is not None]
    current = min(active, key=lambda row: (row['phase']['status'] != 'failed', row['phase']['kind'] not in ('qr', 'svd'), row['rank'])) if active and not terminal else None
    scalar = None
    for name in ('sam.log', 'calculation.log'):
        path = _path(root, name)
        if path.is_file():
            rows, _ = _lines(path)
            scalar = next((row for row in reversed(rows) if row.get('schema') == 'sam.layer_scalars.v1'), None)
            if scalar:
                scalar = {key: str(value) if key.endswith(('_ns', '_nanoseconds')) else value
                          for key, value in scalar.items()}
                break
    return dict(schema=SCHEMA, identity=identity, regroup_mode=modes,
        observed_status=observed_status, result_receipt=result,
        state='terminal_receipt' if terminal else 'observed' if current else 'waiting_for_observation',
        current=current, current_scope='representative_rank_observation_in_page', ranks=ranks,
        events=events, cursor=dict(identity=identity, ranks=next_ranks),
        rank_page=dict(offset=rank_offset, limit=MAX_RANKS, total=len(files),
                       next_offset=rank_offset+MAX_RANKS if rank_offset+MAX_RANKS < len(files) else None),
        completed_layer=scalar, incomplete_history=truncated,
        phase_percent=None, liveness='not_inferred_from_logs')

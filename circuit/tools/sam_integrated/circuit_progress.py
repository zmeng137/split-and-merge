"""Read bounded log tails; progress is observation, never a scheduler decision."""
import json
import time


def complete_lines(path, limit):
    if not path.is_file(): return []
    with path.open('rb') as stream:
        stream.seek(0, 2)
        start = max(0, stream.tell()-limit)
        stream.seek(start)
        raw = stream.read(limit)
    if start:
        boundary = raw.find(b'\n')
        raw = raw[boundary+1:] if boundary >= 0 else b''
    # Ignore an in-flight final write, retaining the previous complete record.
    return raw.split(b'\n')[:-1]


def last_record(path, schema, limit):
    for raw in reversed(complete_lines(path, limit)):
        try: row = json.loads(raw)
        except (ValueError, UnicodeDecodeError): continue
        if isinstance(row, dict) and row.get('schema') == schema: return row
    return None


def progress_lines(attempt):
    lines = []
    live = attempt/'live/rank-00000.live.jsonl'
    row = last_record(live, 'sam.live_probe.v1', 1 << 20)
    if row:
        operation = row.get('native_operation') or {}
        lines.append('rank0 observed_layer=%s event=%s operation=%s live_file_age=%.0fs; no new record alone does not prove a stall' %
            (row.get('layer'), row.get('event'), operation.get('kind'), max(0, time.time()-live.stat().st_mtime)))
    else:
        progress = complete_lines(attempt/'qualify-progress/rank-0.log', 8192)
        if progress: lines.append('qualification rank0: '+progress[-1].decode('utf-8', errors='replace'))
    scalar = last_record(attempt/'sam.log', 'sam.layer_scalars.v1', 4 << 20)
    if scalar:
        lines.append('last scalar in log tail: completed_layers=%s discarded_weight_sum=%s cumulative_discarded_weight_sum=%s tolerance_satisfied=%s' %
            (scalar.get('completed_layer_count'), scalar.get('discarded_weight_sum'),
             scalar.get('cumulative_discarded_weight_sum'), scalar.get('tolerance_satisfied')))
    elif row:
        lines.append('No complete layer scalar in the inspected log tail; truncation error is unavailable.')
    return lines

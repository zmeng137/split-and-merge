#!/usr/bin/env python3
"""Read completed live-profile records without contacting or changing the job."""
import argparse
import collections
import json
from pathlib import Path
import time


def latest(path):
    with path.open('rb') as stream:
        stream.seek(0, 2)
        size = stream.tell()
        stream.seek(max(0, size - (8 << 20)))
        lines = stream.read().splitlines()
    for line in reversed(lines):
        try:
            value = json.loads(line)
        except (ValueError, UnicodeError):
            continue  # A running writer may not have finished its last line.
        if isinstance(value, dict) and 'monotonic_ns' in value:
            return value
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', required=True, type=Path)
    args = parser.parse_args()
    records = []
    for path in sorted(args.attempt.glob('live/rank-*.live.jsonl')):
        record = latest(path)
        if record is not None:
            records.append((record, max(0, time.time() - path.stat().st_mtime)))
    if not records:
        parser.error('no complete live records found under attempt/live')
    print('ranks:', len(records))
    print('last layer/event:', dict(collections.Counter(
        (r.get('layer'), r.get('event')) for r, _ in records)))
    active = collections.Counter()
    totals = {}
    for record, age in records:
        stages = record.get('factor_stages', {})
        active[tuple(k for k, v in stages.items() if v.get('active', 0))] += 1
        for name, value in stages.items():
            total = totals.setdefault(name, [0, 0.0, 0])
            total[0] += value.get('calls', 0)
            total[1] = max(total[1], value.get('ns', 0) / 1e9)
            total[2] += value.get('failures', 0)
    print('active stages by rank count:', dict(active))
    print('oldest live file age: %.1f seconds' % max(age for _, age in records))
    print('stage                       total_calls   max_rank_seconds   failed_calls')
    for name, (calls, seconds, failures) in sorted(totals.items()):
        print('%-27s %11d %18.6f %14d' % (name, calls, seconds, failures))
    if not totals:
        print('This executable predates factor-stage counters; no stage times are available.')
    print('Times include waits; nested stages overlap and must not be added.')
    print('A stale file alone does not prove a deadlock or identify its cause.')


if __name__ == '__main__':
    main()

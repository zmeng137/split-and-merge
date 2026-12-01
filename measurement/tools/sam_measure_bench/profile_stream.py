"""Bounded, non-executing JSONL input and compact diagnostic boundaries."""
import hashlib
import json
import math

MAX_LINE_BYTES = 64 << 10
FINAL_PHASES = {'fixed_complete', 'fixed_numerical_end', 'complete', 'parallel_complete'}


def finite(value):
    if isinstance(value, int):
        return abs(value) <= 1e308
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, list):
        return all(finite(item) for item in value)
    return True


def records(stream, remaining, facts):
    """Read an open-time prefix, never interpreting a fragment as a fresh line."""
    digest = hashlib.sha256()
    facts.update(scanned_bytes=0, invalid_records=0, oversized_records=0,
                 incomplete_records=0)
    while remaining:
        raw = stream.readline(min(remaining, MAX_LINE_BYTES + 1))
        if not raw:
            break
        remaining -= len(raw); digest.update(raw); facts['scanned_bytes'] += len(raw)
        oversized = len(raw) > MAX_LINE_BYTES
        ended = raw.endswith(b'\n')
        while not ended and remaining and oversized:
            chunk = stream.readline(min(remaining, MAX_LINE_BYTES))
            if not chunk:
                break
            remaining -= len(chunk); digest.update(chunk); facts['scanned_bytes'] += len(chunk)
            ended = chunk.endswith(b'\n')
        if oversized or not ended:
            facts['invalid_records'] += 1
            facts['oversized_records'] += int(oversized)
            facts['incomplete_records'] += int(not ended)
            continue
        try:
            row = json.loads(raw)
            if not isinstance(row, dict) or not finite(row):
                raise ValueError('non-object or nonfinite record')
        except (ValueError, UnicodeDecodeError, RecursionError):
            facts['invalid_records'] += 1
            continue
        yield row
    facts['scanned_sha256'] = digest.hexdigest()


def compact_boundary(row, rank, variant):
    phase = str(row.get('phase', ''))
    if not (str(row.get('stage', '')) in FINAL_PHASES or
            phase in {'begin', 'end', 'group_compute_done', 'group_agreement_done',
                     'group_return_begin', 'group_return_done'} | FINAL_PHASES or
            phase.endswith(('_begin', '_end', '_complete'))):
        return None
    # Preserve producer scalars (identities, shapes, progress and timings), but
    # never arbitrary payload arrays or long strings embedded in input logs.
    result = {name: value for name, value in row.items()
              if name != 'schema' and len(name) <= 128 and isinstance(value, (int, float, bool, str))
              and (not isinstance(value, str) or len(value) <= 256)}
    final = phase in FINAL_PHASES or str(row.get('stage', '')) in FINAL_PHASES
    for name in (('stage_numerical', 'numerical') if final else ('stage_numerical',)):
        values = row.get(name)
        if isinstance(values, dict):
            result[name] = {key: value for key, value in values.items()
                            if len(key) <= 128 and isinstance(value, (int, float)) and value != 0}
    for name in ('gemm_shape', 'gemm_tiles', 'gemm_grid', 'shape', 'process_grid', 'next_grid'):
        values = row.get(name)
        if isinstance(values, list) and len(values) <= 8 and all(isinstance(v, (int, float)) for v in values):
            result[name] = values
    result['zero_counters_omitted'] = True
    result.update(rank=rank, variant=variant)
    return result


class FinalRecords(dict):
    """Bound retained final rows in memory before any output serialization."""
    def __init__(self, source_count, limit=2 << 20):
        super().__init__()
        self.per_source_limit = limit // max(1, source_count)
        self.sizes = {}
        self.used = {}
        self.omitted_records = 0

    def __setitem__(self, key, row):
        size = len(json.dumps(row, separators=(',', ':'), allow_nan=False).encode())
        source = key[:2]
        used = self.used.get(source, 0) - self.sizes.get(key, 0)
        if size > self.per_source_limit - used:
            self.omitted_records += 1
            return
        super().__setitem__(key, row)
        self.sizes[key] = size
        self.used[source] = used + size


class BoundaryCapture:
    """Equal per-source quotas; summary limits never suppress this stream."""
    def __init__(self, source_count, limit):
        self.limit = max(0, limit)
        self.per_source_limit = self.limit // max(1, source_count)
        self.data = bytearray()
        self.sources = {}

    def __call__(self, row):
        identity = (row['rank'], row['variant'])
        facts = self.sources.setdefault(identity, dict(rank=identity[0], variant=identity[1],
                          captured_bytes=0, retained_records=0, omitted_records=0))
        data = (json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n').encode()
        if len(data) > self.per_source_limit - facts['captured_bytes']:
            facts['omitted_records'] += 1
            return
        self.data.extend(data)
        facts['captured_bytes'] += len(data); facts['retained_records'] += 1

    def coverage(self):
        sources = list(self.sources.values())
        omitted = sum(item['omitted_records'] for item in sources)
        return dict(sources=sources, omitted_records=omitted, truncated=bool(omitted),
                    per_source_limit=self.per_source_limit,
                    retained_records=sum(item['retained_records'] for item in sources))

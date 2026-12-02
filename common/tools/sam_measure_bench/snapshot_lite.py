"""Bounded live SAM diagnostic snapshot; never loads tensors or contacts MPI.

Recent tails are deliberately incomplete history. Summary and compact boundaries
stream complete open-time numerical prefixes with bounded output. Frozen
measurement packages and running jobs are untouched.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tarfile
import time

VERSION = '2.0'
try:
    from .profile_stream import BoundaryCapture
except ImportError:
    from profile_stream import BoundaryCapture
MIB = 1 << 20


class ProfileSummaryCapacity(ValueError):
    """The generated summary cannot fit its reserved snapshot allowance."""


def find_run(base, job_id):
    matches = []
    for path in Path(base).glob('sam-measurement-v*-run-*/state/submission.json'):
        try:
            with path.open('rb') as stream:
                raw = stream.read((64 << 10) + 1)
            if len(raw) > 64 << 10:
                raise ValueError('submission metadata exceeds limit')
            if str(json.loads(raw)['job_id']) == str(job_id):
                matches.append(path.parent.parent.resolve())
        except (OSError, ValueError, KeyError):
            continue
    if len(set(matches)) != 1:
        raise ValueError('Expected exactly one measurement run for job ' + str(job_id))
    return matches[0]


def bounded_read(path, root, limit, tail):
    """Return at most limit bytes from the size observed at open time."""
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError('linked or external path')
    with path.open('rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError('not a regular file')
        if not tail and info.st_size > limit:
            raise ValueError('complete metadata exceeds remaining byte allowance')
        start = max(0, info.st_size - limit) if tail else 0
        stream.seek(start)
        data = stream.read(min(info.st_size, limit))
        if start:  # Drop a possible partial first line.
            cut = data.find(b'\n') + 1
            if not cut:
                raise ValueError('no complete line in bounded tail')
            data = data[cut:]
            start += cut
        if tail and data and not data.endswith(b'\n'):
            data = data[:data.rfind(b'\n') + 1]
        after = os.fstat(stream.fileno())
    return data, dict(observed_bytes=info.st_size, source_mtime_ns=info.st_mtime_ns,
                      byte_offset=start, captured_bytes=len(data),
                      truncated=start != 0 or len(data) != info.st_size,
                      changed_during_read=after.st_size != info.st_size or
                          after.st_mtime_ns != info.st_mtime_ns,
                      sha256=hashlib.sha256(data).hexdigest())


def add_bytes(archive, name, data):
    entry = tarfile.TarInfo(name)
    entry.size, entry.mode, entry.mtime = len(data), 0o600, int(time.time())
    archive.addfile(entry, io.BytesIO(data))


def bounded_profile_summary(paths, limit, source_budget, boundary_sink=None, scan_receipt=None):
    try:
        from .profile_summary import summarize_paths
    except ImportError:
        from profile_summary import summarize_paths
    summary = summarize_paths(paths, boundary_sink=boundary_sink)
    if scan_receipt is not None:
        scan_receipt.update(sources=summary['sources'], skipped=summary['skipped'],
                            source_scope=summary['source_scope'], final_records=summary['final_records'],
                            final_records_omitted=summary['final_records_omitted'])
    if limit < 1024:
        raise ProfileSummaryCapacity('profile summary exceeds reserved byte allowance')
    summary['output_byte_budget'] = limit
    summary['source_byte_budget'] = None
    summary['source_cap_per_file'] = None
    stages = summary['stages']
    summary['stage_groups_retained_before_output_limit'] = len(stages)
    summary['stages_retained'] = len(stages)

    def encode(value):
        return (json.dumps(value, ensure_ascii=True, separators=(',', ':'),
                           allow_nan=False) + '\n').encode()

    data = encode(summary)
    if len(data) <= limit:
        return data
    # Per-file scan facts can dominate at very large rank counts. Keep aggregate
    # coverage facts before reducing the completed-stage prefix.
    summary['sources'] = []
    summary['sources_truncated'] = True
    data = encode(summary)
    if len(data) <= limit:
        return data
    low, high = 0, len(stages)
    while low < high:
        keep = (low + high + 1) // 2
        summary['stages'] = stages[:keep]
        summary['stages_retained'] = keep
        summary['stages_truncated'] = True
        if len(encode(summary)) <= limit:
            low = keep
        else:
            high = keep - 1
    summary['stages'] = stages[:low]
    summary['stages_retained'] = low
    summary['stages_truncated'] = True
    summary['omitted_stages_due_to_output_limit'] = len(stages) - low
    data = encode(summary)
    if not low or len(data) > limit:
        raise ProfileSummaryCapacity('profile summary exceeds reserved byte allowance')
    return data


def bounded_finals(rows, limit):
    """Reserve output bytes per source; final rows never bypass payload limits."""
    if limit < 512:
        return None, dict(retained_records=0, omitted_records=len(rows), truncated=bool(rows))
    def encode(value):
        return (json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n').encode()
    sources = {(row['rank'], row['variant']) for row in rows}
    per_source = (limit - 256) // max(1, len(sources))
    retained, used = [], {}
    for row in rows:
        identity = (row['rank'], row['variant'])
        size = len(encode(row)) + 1
        if size <= per_source - used.get(identity, 0):
            retained.append(row); used[identity] = used.get(identity, 0) + size
    coverage = dict(retained_records=len(retained), omitted_records=len(rows)-len(retained),
                    truncated=len(retained) != len(rows))
    data = encode(dict(schema='sam.measurement.final_progress.v1', records=retained, **coverage))
    if len(data) > limit:
        raise ProfileSummaryCapacity('final progress exceeds reserved allowance')
    return data, coverage


def collect(root, destination, job_id, profile_budget=32*MIB, other_budget=16*MIB):
    root, destination = Path(root).resolve(), Path(destination)
    if profile_budget <= 0 or other_budget <= 0:
        raise ValueError('snapshot budgets must be positive')
    paths = [p for p in root.iterdir() if p.suffix in ('.json', '.log') and
             p.name != 'rank-profile-summary.json']
    for directory, dirs, names in os.walk(root / 'state', followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(directory) / d).is_symlink()]
        paths.extend(Path(directory) / name for name in names
                     if Path(name).suffix in ('.json', '.jsonl', '.log', '.sh'))
        if len(paths) > 20000:
            raise ValueError('unexpected diagnostic file count; inspect run directory')
    paths = sorted(set(paths))
    if len(paths) > 20000:
        raise ValueError('unexpected diagnostic file count; inspect run directory')
    profiles = [p for p in paths if p.suffix == '.jsonl']
    metadata = [p for p in paths if p.suffix != '.jsonl']
    metadata.sort(key=lambda p: (0 if p.name.startswith('final-summary-rank-') else
        1 if p.name in ('submission.json', 'run.json', 'resources.json') else 2, str(p)))
    minimum_tails = 128 * len(profiles)
    summary_budget = min(4 << 20, max(2 << 10, profile_budget // 4),
                         profile_budget - minimum_tails)
    numerical = [p for p in profiles if p.name.startswith('numerical-rank-')]
    final_budget = max(0, min(2 << 20, (profile_budget - max(0, summary_budget) - minimum_tails) // 4))
    boundary_budget = max(0, (profile_budget - max(0, summary_budget) - final_budget - minimum_tails) * 7 // 8)
    boundaries = BoundaryCapture(len(numerical), boundary_budget)
    scan_receipt = {}
    summary = None
    summary_reason = None
    if profiles:
        try:
            summary = bounded_profile_summary(numerical, summary_budget, profile_budget,
                                              boundaries, scan_receipt)
        except ProfileSummaryCapacity as error:
            summary_reason = str(error)
    final_data, final_coverage = bounded_finals(scan_receipt.pop('final_records', []), final_budget)
    final_coverage['omitted_during_scan'] = scan_receipt.pop('final_records_omitted', 0)
    final_coverage['truncated'] |= bool(final_coverage['omitted_during_scan'])
    tail_budget = profile_budget - (len(summary) if summary is not None else 0) - len(boundaries.data) - (len(final_data) if final_data else 0)
    cap = min(256 << 10, tail_budget // max(1, len(profiles)))
    if profiles and cap < 128:
        raise ValueError('too many profiler files to retain useful tails within budget')
    manifest = dict(schema='sam.profile_lite.v1', collector_version=VERSION,
                    job_id=str(job_id), run=str(root), collected_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                    scope='Complete open-time numerical prefix scan; bounded stage summary and compact boundaries; independently timed recent tails and metadata.',
                    snapshot_atomic=False, boundary_coverage=boundaries.coverage(),
                    numerical_scan=scan_receipt,
                    final_progress_coverage=final_coverage,
                    receipt_allowance_bytes=min(16 << 20, max(16 << 10, (profile_budget + other_budget) // 2)),
                    payload_budget_bytes=profile_budget + other_budget,
                    captured_bytes=0, profiler_files_discovered=len(profiles),
                    profile_summary_status=('included' if summary is not None else
                        'omitted_budget' if profiles else 'not_applicable'),
                    files=[], skipped=[], excluded_suffixes=['.bits', '.bin', 'MPS payloads'])
    if summary_reason is not None:
        manifest['profile_summary_reason'] = summary_reason
        manifest['skipped'].append(dict(file='rank-profile-summary.json',
                                        reason=summary_reason,
                                        kind='generated_summary'))
    with tarfile.open(destination, 'x:gz') as archive:
        if summary is not None:
            name = 'rank-profile-summary.json'
            add_bytes(archive, name, summary)
            manifest['files'].append(dict(file=name, observed_bytes=len(summary),
                source_mtime_ns=None, byte_offset=0, captured_bytes=len(summary),
                truncated=False, changed_during_read=False,
                sha256=hashlib.sha256(summary).hexdigest(),
                generated_from_complete_observed_prefixes=True))
            manifest['captured_bytes'] += len(summary)
        if boundaries.data:
            data = bytes(boundaries.data)
            add_bytes(archive, 'compact-boundaries.jsonl', data)
            manifest['files'].append(dict(file='compact-boundaries.jsonl', observed_bytes=len(data),
                source_mtime_ns=None, byte_offset=0, captured_bytes=len(data),
                truncated=manifest['boundary_coverage']['truncated'], changed_during_read=False,
                sha256=hashlib.sha256(data).hexdigest(), generated_from_complete_observed_prefixes=True))
            manifest['captured_bytes'] += len(data)
        if final_data is not None:
            add_bytes(archive, 'final-progress-summary.json', final_data)
            manifest['files'].append(dict(file='final-progress-summary.json',
                observed_bytes=len(final_data), source_mtime_ns=None, byte_offset=0,
                captured_bytes=len(final_data), truncated=final_coverage['truncated'],
                changed_during_read=False, sha256=hashlib.sha256(final_data).hexdigest()))
            manifest['captured_bytes'] += len(final_data)
        for path in profiles + metadata:
            name = path.relative_to(root).as_posix()
            is_profile = path.suffix == '.jsonl'
            limit = cap if is_profile else min(other_budget, 256 << 10)
            try:
                if limit <= 0:
                    raise ValueError('metadata byte allowance exhausted')
                data, entry = bounded_read(path, root, limit, is_profile or path.suffix == '.log')
            except (OSError, ValueError) as error:
                manifest['skipped'].append(dict(file=name, reason=str(error)))
                continue
            add_bytes(archive, name, data)
            manifest['files'].append(dict(file=name, **entry))
            manifest['captured_bytes'] += len(data)
            if not is_profile:
                other_budget -= len(data)
        manifest['total_bytes'] = manifest['captured_bytes']
        data = (json.dumps(manifest, ensure_ascii=True, indent=2) + '\n').encode()
        if len(data) > manifest['receipt_allowance_bytes']:
            raise ProfileSummaryCapacity('snapshot receipt exceeds explicit byte allowance')
        add_bytes(archive, 'snapshot-manifest.json', data)
    digest = hashlib.sha256()
    with destination.open('rb') as stream:
        for chunk in iter(lambda: stream.read(MIB), b''):
            digest.update(chunk)
    checksum = destination.with_name(destination.name + '.sha256')
    with checksum.open('x', encoding='ascii', newline='\n') as stream:
        stream.write(digest.hexdigest() + '  ' + destination.name + '\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    parser.add_argument('--base', type=Path, default=Path('/home/share/fangtianyao'))
    args = parser.parse_args()
    if not args.job.isdecimal():
        parser.error('--job must contain only decimal digits')
    root = find_run(args.base, args.job)
    output = args.base / ('sam-profile-lite-' + args.job + '-' +
                          time.strftime('%Y%m%dT%H%M%S') + '-' + str(os.getpid()) + '.tar.gz')
    print('RUN=' + str(root), flush=True)
    manifest = collect(root, output, args.job)
    print('RESULT_ARCHIVE=' + str(output))
    print('archive_bytes=%d captured_bytes=%d profiler_files=%d skipped=%d' % (
        output.stat().st_size, manifest['captured_bytes'],
        manifest['profiler_files_discovered'], len(manifest['skipped'])))
    print('PowerShell download command:')
    print('scp -o PubkeyAuthentication=no "fangtianyao@10.39.0.1:%s" '
          '"fangtianyao@10.39.0.1:%s.sha256" '
          '"C:/Users/蜗牛狗狗/OneDrive/Desktop/熵函数项目/dist"' % (output, output))


if __name__ == '__main__':
    main()

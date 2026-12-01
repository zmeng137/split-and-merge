"""Watch one authenticated Heavy54 JSON attempt without changing or submitting it."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

JSON_LIMIT = 16 << 20
LINE_LIMIT = 1 << 20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_bytes(path):
    require(path.is_file() and not path.is_symlink(), 'expected a regular file: ' + str(path))
    with path.open('rb') as stream:
        raw = stream.read(JSON_LIMIT + 1)
    require(len(raw) <= JSON_LIMIT, 'JSON record exceeds 16 MiB: ' + str(path))
    return raw


def parse_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'duplicate JSON key: ' + key)
            result[key] = value
        return result

    def constant(value):
        raise ValueError('nonfinite JSON constant: ' + value)

    value = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=pairs, parse_constant=constant)
    require(isinstance(value, dict), 'JSON record must be an object')
    return value


def recorded_attempt(package, record):
    value = parse_json(read_bytes(record))
    require(value.get('schema') == 'sam.auto.prepare.v1' and value.get('status') == 'ready',
            'preparation record is not ready; run test.sh prepare first')
    name = value.get('attempt')
    require(isinstance(name, str) and Path(name).is_absolute(), 'recorded attempt must be absolute')
    attempt = Path(name)
    require(attempt.is_dir() and not attempt.is_symlink(), 'recorded attempt must be a regular directory')
    raw = read_bytes(attempt/'attempt.json')
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == value.get('receipt_sha256'), 'recorded attempt receipt changed')
    receipt = parse_json(raw)
    require(receipt.get('schema') == 'sam.auto.attempt.v1' and receipt.get('attempt') == str(attempt),
            'recorded attempt identity differs from its receipt')
    require(receipt.get('package') == str(package), 'recorded attempt belongs to another package')
    return attempt, digest


def optional_json(attempt, name):
    path = attempt/(name + '.json')
    return parse_json(read_bytes(path)) if path.exists() else {}


def scheduler_job(submission, started):
    run_id = started.get('job_id')
    if run_id is not None:
        require(type(run_id) in (str, int) and re.fullmatch(r'[1-9][0-9]{0,19}', str(run_id)) is not None,
                'invalid recorded scheduler job ID')
        run_id = str(run_id)
    output = submission.get('output', '')
    require(isinstance(output, str), 'invalid scheduler submission output')
    ids = set(re.findall(r'\bJob\s*<([1-9][0-9]{0,19})>', output, flags=re.IGNORECASE))
    require(len(ids) <= 1, 'submission contains ambiguous scheduler job IDs')
    submitted_id = next(iter(ids), None)
    require(not run_id or not submitted_id or run_id == submitted_id,
            'submitted and running scheduler job IDs differ')
    return run_id or submitted_id


class ScalarTail:
    """Cache twenty completed layers and one separate uncommitted SVD record."""
    fields = ('completed_layer_count', 'actual_max_chi', 'discarded_weight_sum',
              'discarded_weight_max', 'cumulative_discarded_weight_sum',
              'tolerance_satisfied', 'layer_compute_nanoseconds', 'elapsed_nanoseconds')
    svd_integers = ('schedule', 'source_generation', 'process_group', 'source_tensor',
                    'first_site', 'last_site', 'site_count', 'event_index',
                    'matrix_rows', 'matrix_columns', 'full_rank', 'retained_rank',
                    'chi_max', 'evidence_fingerprint')

    @classmethod
    def svd_record(cls, line):
        # Diagnostic lines are best effort; a malformed record cannot replace
        # the latest complete diagnostic or alter completed-layer reporting.
        if not line.startswith(b'[sam] event=regroup_svd state=uncommitted '):
            return None
        try:
            pairs = [part.split('=', 1) for part in line.decode('ascii').split()[1:]]
            if any(len(pair) != 2 for pair in pairs):
                return None
            fields = dict(pairs)
            if len(fields) != len(pairs):
                return None
            result = {'state': 'uncommitted'}
            for key in cls.svd_integers:
                value = fields[key]
                if not re.fullmatch(r'[0-9]{1,20}', value):
                    return None
                result[key] = value
            for key in ('relative_discarded_weight', 'tolerance'):
                value = fields[key]
                if len(value) > 64 or not math.isfinite(float(value)) or float(value) < 0:
                    return None
                result[key] = value
            for key in ('tolerance_satisfied', 'hit_rank_cap'):
                if fields[key] not in ('0', '1'):
                    return None
                result[key] = fields[key]
            return result
        except (UnicodeDecodeError, KeyError, ValueError):
            return None

    def __init__(self):
        self.identity = None
        self.offset = 0
        self.pending = b''
        self.rows = []
        self.latest_svd = None

    def update(self, path):
        if not path.exists():
            require(self.identity is None, 'SAM log disappeared after viewing started')
            return self.rows
        require(path.is_file() and not path.is_symlink(), 'SAM log must be a regular file')
        facts = path.stat()
        identity = (facts.st_dev, facts.st_ino)
        require(self.identity in (None, identity), 'SAM log was replaced while viewing')
        require(facts.st_size >= self.offset, 'SAM log was truncated while viewing')
        self.identity = identity
        if facts.st_size == self.offset:
            return self.rows
        with path.open('rb') as stream:
            opened = os.fstat(stream.fileno())
            require((opened.st_dev, opened.st_ino) == identity, 'SAM log was replaced before reading')
            stream.seek(self.offset)
            while self.offset < facts.st_size:
                raw = stream.read(min(65536, facts.st_size - self.offset))
                require(bool(raw), 'SAM log was truncated during reading')
                self.offset += len(raw)
                self.pending += raw
                while b'\n' in self.pending:
                    line, self.pending = self.pending.split(b'\n', 1)
                    require(len(line) <= LINE_LIMIT, 'SAM log line exceeds 1 MiB')
                    if line.startswith(b'{"schema":"sam.layer_scalars.v1"'):
                        require(len(self.rows) < 20, 'Heavy54 scalar log contains more than 20 layer records')
                        try:
                            value = parse_json(line)
                        except (json.JSONDecodeError, UnicodeDecodeError) as error:
                            raise ValueError('invalid completed scalar record: ' + str(error)) from error
                        self.rows.append({key: value[key] for key in self.fields if key in value})
                    elif line.startswith(b'[sam] event=regroup_svd '):
                        diagnostic = self.svd_record(line)
                        if diagnostic is not None:
                            self.latest_svd = diagnostic
                require(len(self.pending) <= LINE_LIMIT, 'partial SAM log line exceeds 1 MiB')
        return self.rows


def preparation(package, record):
    if not record.exists():
        require(not record.is_symlink(), 'preparation record must be a regular file')
        return None
    try:
        value = parse_json(read_bytes(record))
    except (json.JSONDecodeError, UnicodeDecodeError):
        # The controller reserves an exclusive pointer before writing its result.
        return None
    require(value.get('schema') == 'sam.auto.prepare.v1', 'invalid preparation record schema')
    if value.get('status') == 'failed':
        raise ValueError('Preparation failed: ' + str(value.get('error', 'inspect the preparation log')))
    return recorded_attempt(package, record)


def render(attempt, tail):
    submission = optional_json(attempt, 'submission')
    started = optional_json(attempt, 'run-started')
    job_id = scheduler_job(submission, started)
    print(time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
    print('ATTEMPT:', attempt)
    if job_id:
        print('JOB:', job_id)
        try:
            result = subprocess.run(['djob', job_id], capture_output=True, text=True, timeout=8)
            print((result.stdout or result.stderr).strip()[:16384])
        except (OSError, subprocess.TimeoutExpired) as error:
            print('Scheduler query unavailable:', error)
    else:
        print('Scheduler job ID is not yet recorded; no job was guessed or submitted.')
    result = optional_json(attempt, 'result')
    for name in ('qualify', 'sam', 'result'):
        value = result if name == 'result' else optional_json(attempt, name)
        print('%s: %s  phase=%s  seconds=%s' % (name, value.get('status', 'not yet recorded'),
              value.get('phase', '-'), value.get('wall_seconds', '-')))
        if value.get('error'):
            print('ERROR:', value['error'])
    print('profiler:', result.get('profiler_status', 'not yet reported'))
    rows = tail.update(attempt/'sam.log')
    print('\nlayer    chi    trunc_sum    trunc_max   cumulative  tol_ok    layer_s   elapsed_s')
    for row in rows:
        print('%5d %6d %12.5e %12.5e %12.5e %7s %10.3f %11.3f' % (
            row['completed_layer_count'], row['actual_max_chi'], row['discarded_weight_sum'],
            row['discarded_weight_max'], row['cumulative_discarded_weight_sum'],
            row['tolerance_satisfied'], row['layer_compute_nanoseconds']/1e9, row['elapsed_nanoseconds']/1e9))
    if not rows:
        print('No completed layers yet; see the current stage above.')
    if tail.latest_svd is not None:
        svd = tail.latest_svd
        print('\nLatest regroup SVD (uncommitted; not a completed layer):')
        print('  source=%s generation=%s group=%s event=%s sites=%s..%s (%s)' % (
            svd['source_tensor'], svd['source_generation'], svd['process_group'],
            svd['event_index'], svd['first_site'], svd['last_site'], svd['site_count']))
        print('  matrix=%sx%s full_rank=%s retained_rank=%s discarded=%s' % (
            svd['matrix_rows'], svd['matrix_columns'], svd['full_rank'],
            svd['retained_rank'], svd['relative_discarded_weight']))
        print('  tolerance=%s tolerance_satisfied=%s chi_max=%s hit_rank_cap=%s' % (
            svd['tolerance'], 'yes' if svd['tolerance_satisfied'] == '1' else 'no',
            svd['chi_max'] if int(svd['chi_max']) else 'none',
            'yes' if svd['hit_rank_cap'] == '1' else 'no'))
    return result.get('status') in ('completed', 'failed')


def default_package():
    source = Path(__file__).resolve()
    if source.name == 'watch_json.py' and source.parent.name == 'sam_donau_heavy':
        return source.parents[2]
    return source.parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, default=default_package())
    parser.add_argument('--record', type=Path, help='verified preparation pointer; defaults to <package>-attempt.json')
    parser.add_argument('--interval', type=float, default=20, help='refresh seconds (default: 20)')
    parser.add_argument('--once', action='store_true', help='print one snapshot and exit')
    args = parser.parse_args(argv)
    try:
        require(math.isfinite(args.interval) and args.interval > 0, 'refresh interval must be positive and finite')
        package = args.package.resolve(strict=True)
        record = args.record if args.record is not None else Path(str(package) + '-attempt.json')
        selected = None
        tail = ScalarTail()
        while True:
            tick = time.monotonic()
            if selected is None:
                selected = preparation(package, record)
            else:
                require(recorded_attempt(package, record) == selected, 'recorded attempt changed while watching')
            if sys.stdout.isatty():
                print('\033[2J\033[H', end='')
            if selected is None:
                print(time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
                print('Build/prepare not ready; check the workflow/build log.')
                complete = False
            else:
                try:
                    complete = render(selected[0], tail)
                except (json.JSONDecodeError, UnicodeDecodeError, KeyError) as error:
                    print('Progress record is incomplete; the next refresh will retry:', error)
                    complete = False
            if args.once or complete:
                return 0
            print('\nRefresh every %g seconds; Ctrl+C stops only this viewer.' % args.interval, flush=True)
            time.sleep(max(0, args.interval - (time.monotonic() - tick)))
    except KeyboardInterrupt:
        print('\nViewer stopped; the compute job is unchanged.')
        return 0
    except (ValueError, OSError, TypeError) as error:
        print('watch: ' + str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

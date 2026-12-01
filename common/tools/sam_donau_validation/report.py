"""Read compact per-point results; --details includes retained log tails."""
import argparse
from collections import deque
import json
from pathlib import Path
import re


def read(path):
    if not path.is_file():
        return {}
    with path.open('rb') as stream:
        data = stream.read((16 << 20) + 1)
    if len(data) > 16 << 20:
        raise ValueError('report JSON exceeds bound: ' + str(path))
    return json.loads(data)


def brief(value):
    return str(value).split('; inspect', 1)[0].replace('\n', ' ')[:200]


def regroup_detail(value):
    marker = 'persistent regroup transaction protocol failure:'
    if marker not in value:
        return None
    detail = value
    while marker in detail:
        detail = detail.split(marker, 1)[1]
    if ': ' in detail:
        detail = detail.split(': ', 1)[1]
    detail = detail.strip().replace('\n', ' ')
    if detail == 'independent regroup phase failed':
        return None
    if (detail.startswith('logical_rank=') and ' event=' in detail and
            ' phase=' in detail and ': ' not in detail):
        return None
    return detail[-200:] if detail else None


def record_progress(progress, rank, text):
    """A stale per-rank file must not replace later stderr after a write failure."""
    elapsed = re.search(r'\belapsed=(\d+(?:\.\d+)?)\b', text)
    if elapsed is None:
        return
    stamp = float(elapsed[1])
    if rank not in progress or stamp >= progress[rank][0]:
        progress[rank] = (stamp, brief('rank=' + str(rank) + ' ' + text))


def failure(roots):
    for root in roots:
        for path in sorted(root.glob('*.json')):
            stage = read(path)
            if not isinstance(stage, dict) or not stage.get('argv'):
                continue
            if stage.get('status') in ('passed', 'expected_refusal'):
                continue
            print('Stage:', path.stem, 'status=' + str(stage.get('status')),
                  'exit=' + str(stage.get('exit_code')),
                  'limit=' + str(stage.get('timeout_seconds') or 'none'))
            log = path.with_suffix('.log')
            if log.is_file():
                markers = ('Stage 7 publication failed:', 'job failure:', 'sam_job_failed', 'deployment preparation:',
                           'sam-lingsheng:', 'pre-init failure:', 'no finite cgroup', 'Error:', 'error:',
                           'Exception:', 'not exact', 'missing ', 'differs', 'refused')
                # The first actionable error may precede hundreds of MPI cleanup lines.
                cause = None
                publication_cause = None
                detail = None
                progress = {}
                failed_progress_files = set()
                with log.open(errors='replace') as stream:
                    for line in stream:
                        stripped = line.strip()
                        failed_file = re.search(r'qualification progress file write failed rank=(\d+)', line)
                        if failed_file:
                            failed_progress_files.add(int(failed_file[1]))
                        match = re.search(r'SAM_QUALIFY_PROGRESS rank=(\d+) (.*)', stripped)
                        if match and int(match[1]) < 8:
                            record_progress(progress, int(match[1]), match[2])
                        if publication_cause is None and 'Stage 7 publication failed:' in line:
                            publication_cause = brief(stripped)
                        if cause is None and any(marker in line for marker in markers):
                            cause = brief(stripped)
                        candidate = regroup_detail(stripped)
                        if candidate and detail is None:
                            detail = candidate
                cause = publication_cause or cause
                if cause is not None:
                    print('Cause:', cause)
                if detail is not None and detail not in (cause or ''):
                    print('Detail:', detail)
                # Prefer separate rank logs; the MPI launcher may interleave stderr.
                for rank in range(8):
                    rank_log = root/'qualify-progress'/('rank-%d.log' % rank)
                    if path.stem == 'qualify' and rank not in failed_progress_files and rank_log.is_file():
                        with rank_log.open(errors='replace') as stream:
                            for line in stream:
                                match = re.fullmatch(r'SAM_QUALIFY_PROGRESS rank=(\d+) (.*)\n', line)
                                if match and int(match[1]) == rank:
                                    record_progress(progress, rank, match[2])
                for rank in sorted(progress):
                    print('Progress:', progress[rank][1])
                print('Log:', log)
            return


def report(here, details=False):
    for point in ('exact15', 'profile21'):
        pointer = here / ('prepared-' + point + '.txt')
        if not pointer.is_file():
            print(point + ': not prepared')
            continue
        attempt = Path(pointer.read_text().strip())
        result = read(attempt / 'result.json')
        started = read(attempt / 'started.json')
        print('\n' + point, 'job=' + str(started.get('ccs_job_id', '?')),
              'status=' + str(result.get('status', 'no-result-yet')))
        if result.get('error'):
            print('Error:', brief(result['error']))
        if result.get('numerical_status'):
            print('Numerical:', result['numerical_status'])
        if result.get('profile_status'):
            print('Profiler:', result['profile_status'])
        if result.get('profile_error'):
            print('Profile error:', brief(result['profile_error']))
        roots = [attempt]
        child = attempt / 'campaign-attempt.txt'
        if child.is_file():
            roots.append(Path(child.read_text().strip()))
        if result.get('status') != 'passed':
            failure(roots)
        print('Attempt:', attempt)
        if details:
            for root in roots:
                for path in sorted(root.glob('*.log')):
                    print('\n' + str(path) + ':')
                    with path.open(errors='replace') as stream:
                        print(''.join(deque(stream, maxlen=35)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--details', action='store_true')
    args = parser.parse_args()
    report(Path(__file__).resolve().parent, args.details)

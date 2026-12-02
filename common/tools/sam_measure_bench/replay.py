"""Run the frozen measurement workload against the retained MPS."""
import argparse
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import stat
import sys
import tarfile
import time

try:
    from .workload_cases import workload_request, request_arguments
except ImportError:
    from workload_cases import workload_request, request_arguments

ROOT = Path(__file__).resolve().parents[2]

MAX_FILE = 64 << 20
MAX_TOTAL = 512 << 20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_files(root, files):
    root = root.resolve()
    for name, facts in files.items():
        path = root / name
        require(not path.is_symlink() and path.resolve().is_relative_to(root), 'unsafe package path: ' + name)
        require(path.is_file() and path.stat().st_size == facts['bytes'] and sha(path) == facts['sha256'],
                'package file changed: ' + name)


def bind(base):
    base = Path(base).resolve()
    require(base == ROOT, 'runtime must use this frozen measurement package')
    verify_files(base, read(base / 'package-manifest.json')['files'])
    receipt = read(base / 'measurement-build.json')
    require(receipt['manifest_sha256'] == sha(base / 'package-manifest.json'), 'measurement build receipt differs')
    binary = base / 'bin/sam-measure-bench.out'
    require(not binary.is_symlink() and binary.is_file() and os.access(binary, os.X_OK), 'compiled measurement executable missing')
    require(sha(binary) == receipt['binaries']['bin/sam-measure-bench.out'], 'measurement executable changed')
    sys.path.insert(0, str(base))
    sys.path.insert(0, str(base / 'tools/sam_measure_bench'))
    campaign = importlib.import_module('campaign')
    require(campaign.ROOT == base, 'measurement runtime imported from another package')
    return campaign


def check_contract(base, source):
    expected = read(base / 'cases/v10-source.json')
    # mtime can change when preserved bytes are copied. C++ still verifies the full payload.
    require({k: v for k, v in source.items() if k != 'mtime_ns'} ==
            {k: v for k, v in expected.items() if k != 'mtime_ns'}, 'source MPS differs from the v10/v11.1 baseline')


def check_prepared(base, state, resources, case=None):
    _, request = workload_request(base,case)
    require(read(state / 'request.json') == request,
            'prepared request differs from the frozen workload')
    require(read(state / 'resources.json') == resources,
            'prepared resources differ from the selected resource plan')


def make_run_receipt(base, state, queue, args, resource_identity, resources):
    request = read(state / 'request.json')
    return dict(schema='sam.measurement_replay.v1', base=str(base), state=str(state),
        base_manifest_sha256=sha(base / 'package-manifest.json'),
        binary_sha256=sha(base / 'bin/sam-measure-bench.out'),
        request_sha256=sha(state / 'request.json'), resources_sha256=sha(state / 'resources.json'),
        queue=queue, queries=len(request['queries']),
        query_preset=args.query_preset, shots=request['shots'],
        workload_case=getattr(args,'workload_case','default'),
        job_name=getattr(args,'job_name','sam-measure-bench'),
        resource_plan=resource_identity['resource_plan'],
        resource_plan_sha256=resource_identity['resource_plan_sha256'],
        world_ranks=resources['world_ranks'], threads_per_rank=resources['threads_per_rank'],
        required_nodes=resources['required_nodes'], ranks_per_node=resources['ranks_per_node'])


def prepare_submit(base, queue, resource_plan=None, case=None):
    verify_files(ROOT, read(ROOT / 'package-manifest.json')['files'])
    config = read(ROOT / 'cases/measurement-replay.json')
    base = base.resolve()
    campaign = bind(base)
    source = Path(config['source_attempt'])
    index = Path(config['integrity_index'])
    require(index.is_file() and index.stat().st_size > 0, 'existing FINAL.samidx missing; restore the index before benchmarking')
    meta = campaign.probe(source / 'checkpoints/FINAL.samdpc2')
    check_contract(base, meta)
    case_name, request = workload_request(base,case)
    resource_plan = Path(resource_plan or source / 'verified-resources.json')
    state = ROOT / 'state'
    admission = config.get('node_admission', {})
    args = argparse.Namespace(state=state, legacy_package=base, source_attempt=source,
        integrity_index=index, resource_plan=resource_plan, queue=queue, account=config['account'],
        workload_case=case_name,job_name='sam-'+config['version'].replace('.','-')+'-'+case_name,
        min_available_gib=admission.get('min_available_gib',420),
        memory_wait_seconds=admission.get('wait_seconds'),
        memory_poll_seconds=admission.get('poll_seconds',60),
        exclude_nodes=','.join(admission.get('excluded_hosts',[])),
        expected_sites=len(meta['site_ids']),expected_layers=meta['completed_layers'],
        **request_arguments(request))
    campaign.prepare(args)
    campaign_receipt = read(state / 'campaign.json')
    resources = read(state / 'resources.json')
    check_prepared(base, state, resources,case)
    write(ROOT / 'run.json', make_run_receipt(base,state,queue,args,campaign_receipt,resources))
    campaign.submit(state)


def recovery_progress(state):
    path = state / 'measurements/progress-rank-0.jsonl'
    if not path.exists():
        return None
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size - 32768))
        lines = stream.read().splitlines()
    for line in reversed(lines):
        try:
            return json.loads(line)
        except (ValueError, UnicodeDecodeError):
            continue
    return None


def selected_record_age(state,detail,now=None):
    """Return age for the record actually selected by the all-rank monitor."""
    now=time.time() if now is None else now
    selected=Path(detail['source_file']) if detail and detail.get('source_file') else None
    if selected is not None and selected.is_file():
        return max(0,now-selected.stat().st_mtime)
    paths=list((state/'measurements').glob('*rank-0*.jsonl'))
    return None if not paths else max(0,now-max(path.stat().st_mtime for path in paths))


def watch(interval):
    require(math.isfinite(interval) and interval > 0, 'invalid watch interval')
    campaign = None
    value = None
    scheduler_failures = 0
    scheduler_retry_at = 0.0
    previous_detail = None
    print('Ctrl+C stops this viewer only; the submitted job continues.', flush=True)
    print('fixed_published counts committed scalar results after a ready wave; '
          'panel and stage counters restart for each batch. '
          'Activity selects a fresh rank from one coherent wave; missing rank records are unknown, not proof of a stall.', flush=True)
    print('fixed_work is cumulative completed shared block contractions / total graph nodes; '
          'nodes have unequal costs, so this percentage is not elapsed time. '
          'Samples have their own cumulative progress.', flush=True)
    while True:
        if not (ROOT / 'run.json').exists():
            message = 'preparing; inspect controller.log'
            log = ROOT / 'controller.log'
            if log.exists():
                with log.open('rb') as stream:
                    stream.seek(max(0, log.stat().st_size - 4096))
                    lines = stream.read().decode('utf-8', errors='replace').splitlines()
                if lines:
                    message += ' | ' + lines[-1][:500]
            print(time.strftime('[%H:%M:%S] ') + message, flush=True)
            if (ROOT / 'controller-exit-code').exists():
                print('Controller exited before preparing the job; inspect controller.log.', flush=True)
                return 1
        else:
            receipt = read(ROOT / 'run.json')
            state = Path(receipt['state'])
            if campaign is None:
                campaign = bind(Path(receipt['base']))
            value, scheduler_failures, scheduler_retry_at = campaign.watched_report(
                state, value, scheduler_failures, scheduler_retry_at, interval)
            detail = campaign.numerical_progress(state)
            if detail is None:
                detail = recovery_progress(state)
            text = campaign.watch_line(value, detail)
            if hasattr(campaign, 'watch_activity'):
                text += ' | activity=' + campaign.watch_activity(previous_detail, detail)
            previous_detail = detail
            if detail and 'completed_bytes' in detail:
                text += ' completed_bytes=' + str(detail['completed_bytes'])
            if detail and 'elapsed_seconds' in detail:
                text += ' elapsed=%.1fs' % detail['elapsed_seconds']
            if detail and 'terminal_cache_hits' in detail.get('numerical', {}):
                counters = detail['numerical']
                text += ' terminal_cache(imports/hits)=%s/%s' % (
                    counters.get('terminal_cache_imports', 0), counters['terminal_cache_hits'])
            age=selected_record_age(state,detail)
            if age is not None:
                text += ' last_record_age=%.0fs (library calls may not emit progress)' % age
            print(text, flush=True)
            if value['status'] in ('PASS', 'FAILED', 'submission_failed_or_unknown', 'needs_attention'):
                return 0 if value['status'] == 'PASS' else 1
            if value['status'] in ('prepared', 'not_prepared', 'submission_started') and (ROOT / 'controller-exit-code').exists():
                print('Controller stopped without a confirmed submission; inspect controller.log and submission receipts.', flush=True)
                return 1
        time.sleep(interval)


def collect_records(root, state, destination):
    """Full capture when bounded; full streaming diagnostics for large runs."""
    try:
        return _collect_full_records(root, state, destination)
    except SnapshotCapacity:
        try:
            from .snapshot_lite import collect
        except ImportError:
            from snapshot_lite import collect
        try:
            with (state / 'submission.json').open('rb') as stream:
                raw = stream.read((64 << 10) + 1)
            if len(raw) > 64 << 10:
                raise ValueError('submission metadata exceeds limit')
            job_id = json.loads(raw)['job_id']
        except (OSError, ValueError, KeyError):
            job_id = 'unknown'
        manifest = collect(root, destination, job_id,
                           profile_budget=min(32 << 20, MAX_TOTAL // 2),
                           other_budget=min(16 << 20, MAX_TOTAL // 4))
        manifest['total_bytes'] = manifest['captured_bytes']
        return manifest


class SnapshotCapacity(ValueError):
    pass


def _collect_full_records(root, state, destination):
    """Capture bounded diagnostic bytes; keep results/samples ahead of verbose history."""
    candidates = []
    for path in root.iterdir():
        if (path.suffix in ('.json', '.log', '.md') or path.name in ('controller-exit-code', 'controller.pid')) and \
                path.name != 'rank-profile-summary.json':
            candidates.append(('controller/' + path.name, path))
    if state.exists():
        for path in state.rglob('*'):
            if path.suffix in ('.json', '.jsonl', '.log', '.bits', '.md', '.sh'):
                candidates.append(('run/' + path.relative_to(state).as_posix(), path))
    def priority(item):
        name = item[0]
        return (-1 if Path(name).name.startswith('final-summary-rank-') else
                0 if name.endswith('/result.json') else
                1 if name.endswith('.bits') else 2 if name.endswith('.json') else 3, name)
    # Decide before reading large files or generating the stage table. Reserve
    # at least half the payload budget for generated diagnostics. A large run
    # takes the fair per-rank tail path; no rank is starved by filename order.
    expected = 0
    for _, path in candidates:
        try:
            size = path.lstat().st_size
        except OSError:
            continue
        if size > MAX_FILE or size > MAX_TOTAL // 2 - expected:
            raise SnapshotCapacity('full history exceeds reserved capture budget')
        expected += size
    manifest = dict(schema='sam.measurement_replay.snapshot.v1',
                    collected_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), files=[], skipped=[], total_bytes=0)
    captured = []
    for name, path in sorted(candidates, key=priority):
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError('not a regular local file')
            if info.st_size > MAX_FILE or manifest['total_bytes'] + info.st_size > MAX_TOTAL:
                raise ValueError('snapshot byte limit')
            started = time.time_ns()
            with path.open('rb') as stream:
                data = stream.read(info.st_size)
            finished = time.time_ns()
            after = path.stat().st_size
            metadata = dict(file=name, observed_bytes=info.st_size, bytes=len(data),
                            sha256=hashlib.sha256(data).hexdigest(), source_mtime_ns=info.st_mtime_ns,
                            capture_started_ns=started, capture_finished_ns=finished,
                            changed_size_during_capture=after != info.st_size,
                            partial_tail=name.endswith('.jsonl') and bool(data) and not data.endswith(b'\n'))
            captured.append((name, data, info, metadata))
            manifest['files'].append(metadata)
            manifest['total_bytes'] += len(data)
        except (OSError, ValueError) as error:
            manifest['skipped'].append(dict(file=name, reason=str(error)))
    try:
        from .profile_summary import summarize_records
    except ImportError:
        from profile_summary import summarize_records
    numerical = {Path(name).name: data for name, data, _, _ in captured
                 if name.startswith('run/measurements/numerical-rank-') and name.endswith('.jsonl')}
    summary = (json.dumps(summarize_records(numerical), indent=2, allow_nan=False) + '\n').encode()
    summary_name = 'controller/rank-profile-summary.json'
    summary_info = dict(file=summary_name, observed_bytes=len(summary), bytes=len(summary),
                        sha256=hashlib.sha256(summary).hexdigest(), source_mtime_ns=None,
                        capture_started_ns=None, capture_finished_ns=None,
                        changed_size_during_capture=False, partial_tail=False,
                        generated_from_captured_bytes=True)
    if manifest['total_bytes'] + len(summary) > MAX_TOTAL:
        raise SnapshotCapacity('generated summary exceeds reserved snapshot byte limit')
    captured.append((summary_name, summary, None, summary_info))
    manifest['files'].append(summary_info)
    manifest['total_bytes'] += len(summary)
    with tarfile.open(destination, 'x:gz') as archive:
        for name, data, info, _ in captured:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            member.mtime = int(info.st_mtime) if info is not None else int(time.time())
            member.mode = 0o600
            archive.addfile(member, io.BytesIO(data))
        data = (json.dumps(manifest, indent=2) + '\n').encode()
        member = tarfile.TarInfo('snapshot-manifest.json')
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))
    destination.with_name(destination.name + '.sha256').write_text(sha(destination) + '  ' + destination.name + '\n', encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare-submit', 'watch', 'collect'))
    parser.add_argument('--base', type=Path, default=ROOT)
    parser.add_argument('--queue', default='q_shanghanshu')
    parser.add_argument('--resource-plan', type=Path,
                        help='validated resource JSON; defaults to the retained source attempt plan')
    parser.add_argument('--interval', type=float, default=20)
    parser.add_argument('--case', help='named frozen workload; defaults to package default')
    args = parser.parse_args()
    try:
        if args.action == 'prepare-submit':
            require(args.base is not None, '--base is required')
            prepare_submit(args.base, args.queue, args.resource_plan,args.case)
        elif args.action == 'watch':
            require(args.case is None, 'watch uses the case bound to this run directory')
            return watch(args.interval)
        else:
            require(args.case is None, 'collect uses the case bound to this run directory')
            state = ROOT / 'state'
            output = ROOT.parent / (ROOT.name + '-profile-' + time.strftime('%Y%m%dT%H%M%S') + '-' + str(os.getpid()) + '.tar.gz')
            manifest = collect_records(ROOT, state, output)
            print('RESULT_ARCHIVE=' + str(output))
            print('files=%d bytes=%d skipped=%d' % (len(manifest['files']), manifest['total_bytes'], len(manifest['skipped'])))
        return 0
    except KeyboardInterrupt:
        print('Viewer stopped; job was not cancelled.')
        return 0
    except Exception as error:
        print('measurement replay: ' + str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

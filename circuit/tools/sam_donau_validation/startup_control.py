"""Immutable startup policy; no numerical work or additional MPI collectives."""
import hashlib
import json
import os
from pathlib import Path
import re
import time


def node_directive(hosts):
    if (not hosts or len(hosts) != len(set(hosts)) or
            any(not isinstance(h, str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', h) is None
                for h in hosts)):
        raise ValueError('invalid or duplicate selected hosts')
    # Local dsub --help: node-list is a space-separated expression.
    return '#DSUB -nl "' + ' '.join(hosts) + '"'


def make_policy(hosts, floor_gib, radix, startup_seconds, qualification_seconds, inventory_seconds):
    node_directive(hosts)
    values = (floor_gib, radix, startup_seconds, qualification_seconds, inventory_seconds)
    if any(type(v) is not int or v <= 0 for v in values) or radix < 2:
        raise ValueError('startup policy requires positive integer limits and radix >= 2')
    return dict(schema='sam.donau-startup-policy.v1', selected_hosts=list(hosts),
                min_available_gib=floor_gib, routed_radix=radix,
                startup_timeout_seconds=startup_seconds,
                qualification_timeout_seconds=qualification_seconds,
                inventory_timeout_seconds=inventory_seconds)


def load_policy(env):
    name = env.get('SAM_STARTUP_POLICY')
    digest = env.get('SAM_STARTUP_POLICY_SHA256')
    if not name and not digest:
        return None
    if not name or not digest:
        raise ValueError('incomplete startup policy identity')
    path = Path(name)
    if not path.is_absolute() or path.is_symlink():
        raise ValueError('startup policy must be an absolute regular file')
    with path.open('rb') as stream:
        raw = stream.read((1 << 20) + 1)
    if len(raw) > 1 << 20 or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('startup policy hash differs')
    value = json.loads(raw)
    from tools.sam_donau_validation import resource_policy
    if value.get('schema')==resource_policy.SCHEMA:
        return resource_policy.validate(value)
    checked = make_policy(value['selected_hosts'], value['min_available_gib'],
                          value['routed_radix'], value['startup_timeout_seconds'],
                          value['qualification_timeout_seconds'], value['inventory_timeout_seconds'])
    if checked != value:
        raise ValueError('invalid startup policy schema or fields')
    return checked


def validate_hosts(policy, hosts):
    from tools.sam_donau_validation import resource_policy
    if policy.get('schema')==resource_policy.SCHEMA:
        return resource_policy.validate_hosts(policy,hosts)
    if len(hosts) != len(policy['selected_hosts']) or set(hosts) != set(policy['selected_hosts']):
        raise ValueError('ALLOCATION_MISMATCH: actual hosts differ from selected node list')


def memory_rows(policy, hosts, resources, observations):
    if len(resources['node_peak_bytes']) != len(hosts):
        raise ValueError('node peak count differs from allocation')
    from tools.sam_donau_validation import resource_policy
    floor = policy['min_available_gib'] << 30
    if policy.get('schema') == resource_policy.SCHEMA:
        resource_policy.validate_resources(policy, resources)
        floor = max(floor, policy['requirements']['minimum_reported_bytes'])
    rows = []
    for index, host in enumerate(hosts):
        available = observations[host]['mem_available_bytes']
        planned = resources['node_peak_bytes'][index]
        if any(type(v) is not int or v < 0 for v in (available, planned)):
            raise ValueError('invalid memory evidence')
        required = max(floor, planned)
        rows.append(dict(host=host, mem_available_bytes=available,
                         planned_peak_bytes=planned, required_bytes=required, passed=available >= required))
    return rows


class EntryTracker:
    """Observe existing per-rank guard receipts, not MPI_Init completion."""
    def __init__(self, attempt, stage, ranks, job_id):
        if re.fullmatch(r'[A-Za-z0-9_.-]+', stage) is None or ranks <= 0 or not job_id:
            raise ValueError('invalid rank-entry monitor identity')
        self.directory = Path(attempt) / 'rank-entry' / stage
        self.stage, self.ranks, self.job_id = stage, ranks, str(job_id)
        self.seen = set()
        self.last_report = 0

    def __call__(self):
        for rank in range(self.ranks):
            if rank in self.seen:
                continue
            path = self.directory / ('rank-%d.json' % rank)
            try:
                value = json.loads(path.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                continue  # The original writer closes its small file once complete.
            if (value.get('rank') != rank or str(value.get('job_id')) != self.job_id or
                    value.get('stage') != self.stage or value.get('status') != 'passed'):
                raise ValueError('rank-entry failed or identity mismatch: ' + str(path))
            self.seen.add(rank)
        complete = len(self.seen) == self.ranks
        now = time.monotonic()
        if complete or now - self.last_report >= 10:
            self.last_report = now
            value = dict(stage=self.stage, passed=len(self.seen), expected=self.ranks,
                         job_id=self.job_id, updated_at=time.time(), all_rank_guards_passed=complete,
                         mpi_initialized='not_proven_by_rank_entry')
            self.directory.mkdir(parents=True, exist_ok=True)
            tmp = self.directory/'startup-progress.json.tmp'
            tmp.write_text(json.dumps(value) + '\n', encoding='utf-8')
            os.replace(str(tmp), str(self.directory/'startup-progress.json'))
            print('STARTUP %s: rank-entry %d/%d' % (self.stage, len(self.seen), self.ranks), flush=True)
        return complete


def step(ab, attempt, name, argv, env, resources):
    policy = load_policy(env)
    if policy is None:
        return ab.native.step(attempt, name, argv, env)
    from tools.sam_donau_validation.execution_overlay import run_step
    stage = argv[argv.index('--stage') + 1]
    tracker = EntryTracker(attempt, stage, resources['world_ranks'], env.get('CCS_JOB_ID'))
    timeout = policy['qualification_timeout_seconds'] if name == 'qualify' else None
    result = run_step(attempt, name, argv, timeout, cwd=ab.ROOT, env=env,
                      startup_timeout=policy['startup_timeout_seconds'], startup_probe=tracker)
    if result['status'] != 'passed':
        raise RuntimeError('%s: %s; inspect %s' % (name, result['status'], Path(attempt)/(name+'.json')))
    return result

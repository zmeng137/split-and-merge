"""Attach one expected-set queue to already resident measurement teams."""
from collections import deque
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
import secrets
import json
import time
from types import MappingProxyType
from typing import Optional

from control_wire import WireCapacity, admit_wire, sequence_fits
from live_measurement_protocol import (LiveSource, Producer, RankNeed, TeamRuntime, common_sites,
                                       envelope_bytes, fields, name, number, read_optional)
from operator_artifact_files import directory
from operator_artifact_metadata import MAX_FILE, MAX_LP64, MetadataLimits, digest, integer, require
from preparation_pool import _pin, _put, _thread_placement, _wire, controller_room
from preparation_resources import admit_placement, rank_id_wire_bound
from scheduling import ExpectedWorkPool
from live_measurement_protocol import shared_batch_work
from measurement_team_cost import QueryTeamCost


def _allocation_bytes(allocation, team_specs):
    """Bound Task7B's inventories, temporary CPU sets, path objects and derived specs."""
    hosts, groups, ranks = (allocation[key] for key in ('hosts', 'groups', 'ranks'))
    records = len(hosts)+len(groups)+len(ranks)+len(team_specs)
    cpus = sum(len(host['cpus']) for host in hosts.values()) + sum(len(rank['cpus']) for rank in ranks)
    # Pathlib may build components and an ancestor copy; rank records may
    # refer to the same original string while validation builds new paths.
    path_chars = (sum(len(host) for host in hosts) + sum(len(group['path']) for group in groups) +
                  sum(len(rank['cgroup'] or '') for rank in ranks))
    team_entries = sum(len(t)+len(t['ranks'])+len(t['rank_order']) for t in team_specs)
    identity_wire = (sum(rank_id_wire_bound(r['id']) for r in ranks) +
                     sum(rank_id_wire_bound(rank) for t in team_specs for rank in t['ranks']))
    # Cover identity comparisons in READY and retaining the terminal rendering.
    return 2**16 + 4096*records + 512*(cpus+path_chars+team_entries) + 8*identity_wire


def _config_wire_bound(config):
    source = config['source']
    arrays = len(config['rank_order']) + sum(len(source[key]) for key in ('physical_order', 'widths', 'bonds'))
    # Numeric geometry is bounded by Task7B/LiveSource. Each non-ASCII
    # string character can occupy two escaped UTF-16 words in JSON.
    ranks = sum(512 + 24*len(b['cpus']) + 12*(len(b['host'])+len(b['cgroup'] or ''))
                + rank_id_wire_bound(b['rank'])
                for b in config['budgets'])
    return 2048 + 24*arrays + ranks


@dataclass
class _Attached:
    config: dict
    config_pin: str
    rank_rooms: dict = field(default_factory=dict)
    runtime: Optional[TeamRuntime] = None
    sequence: int = 0
    active: Optional[dict] = None
    stop: Optional[dict] = None
    stopped: bool = False
    process_exit_required: bool = False
    process_exit: Optional[int] = None
    ready_at: Optional[float] = None
    stop_at: Optional[float] = None
    stop_dispatch_started_at: Optional[float] = None
    dispatch_seconds: float = 0.
    active_seconds: float = 0.
    artifact_wait_seconds: float = 0.
    artifact_wait_started: Optional[float] = None
    completed_commands: int = 0
    completed_queries: int = 0
    rank_forks: dict = field(default_factory=dict)
    fork_group: Optional[int] = None
    last_publication: dict = field(default_factory=dict)

    @property
    def id(self):
        return self.config['team']

    def identity(self):
        return dict(run=self.config['run'], team=self.id, layout_sha256=self.config['layout_sha256'],
                    config=self.config_pin)


class MeasurementQueue:
    """The allocation owner starts and reaps teams, and supplies the native live-state authority.

    admit_query(team, source, tasks, candidate_prefix_sites) returns one RankNeed per
    communicator-local rank, in order, or None to decline. Peaks are additional to
    persistent source, cache and command reservations. A native reader/contraction
    must enforce its actual ledger and may still fail with a typed refusal.
    """

    def __init__(self, plan, artifact_root, inbox_root, allocation, team_specs, source, *,
                 deadline, controller_host, controller_bytes, admit_query, expectation_tolerance,
                 controller_cgroup=None, controller_retained_bytes=0, observation_limit=0,
                 poll_seconds=.025, sealed_producer=None, source_descriptor=None,
                 compiled_cache_bytes=64<<20):
        require(isinstance(source, LiveSource) and callable(admit_query),
                'trusted live source and rank admission callback required')
        self.started = time.monotonic()
        self.deadline = number(deadline, 'absolute Unix deadline')
        self.monotonic_deadline = self.started + (deadline-time.time())
        self.check_deadline()
        self.poll_seconds = number(poll_seconds, 'poll interval')
        self.tolerance = number(expectation_tolerance, 'expectation tolerance')
        require(self.poll_seconds > 0 and self.tolerance > 0, 'positive interval and expectation tolerance required')
        self.run_id = secrets.token_hex(32)
        self.source = source
        self.project = admit_query
        self.inbox = Path(inbox_root).absolute()
        self.plan = digest(plan['sha256'])
        self.used = False

        controller = dict(controller_host=controller_host, controller_cgroup=controller_cgroup,
                          controller_bytes=controller_bytes, controller_retained_bytes=controller_retained_bytes)
        room = controller_room(dict(hosts=allocation['hosts'], groups=allocation['groups'], **controller))
        retained_plan = plan['metadata']['retained_bound_bytes']
        allocation_bytes = _allocation_bytes(allocation, team_specs)
        require(retained_plan + allocation_bytes <= room, 'joint allocation metadata exceeds controller admission')
        self.check_deadline()
        placement = admit_placement(allocation, team_specs, [])
        placement.update(controller)
        require(controller_room(placement) == room, 'validated controller allocation entitlement differs')
        count = len(plan['bindings'])
        teams = placement['teams']
        require(not count or teams, 'nonempty expected set requires resident teams')
        max_observations = integer(observation_limit, 0, MAX_LP64, 'observation limit')
        ranks = sum(len(team['budgets']) for team in teams)
        max_team_ranks = max((len(team['budgets']) for team in teams), default=0)
        cpu_count = sum(len(b['cpus']) for t in teams for b in t['budgets'])
        spins = len(source.physical_order)
        require(source_descriptor is None or type(source_descriptor) is dict,'invalid source cost descriptor')
        shape_workspace=((2<<20)+32768*spins) if source_descriptor and source_descriptor.get('charge_bonds') else 0
        # The compiled index, compact factor/shape records, command/result
        # ledger, rank attestations, observations, and outgoing report can
        # coexist. Decode only one incoming file/binding in the remaining room.
        fixed = (retained_plan + allocation_bytes + 2**18 + 2048*spins +
                 count*(24576 + 768*spins + 1024*max_team_ranks) + 16384*ranks + 256*cpu_count +
                 16384*len(teams) + min(count, max_observations)*(4096 + 256*spins + 128*ranks)+
                 shape_workspace+4096*count*len(teams))
        self.scratch = room - fixed
        require(self.scratch > envelope_bytes(1024), 'controller live queue metadata exceeds physical admission')
        limits = MetadataLimits(min(self.scratch//256, plan['metadata']['limit_bytes']), self.scratch)
        self.producer = Producer(plan, artifact_root, source, deadline, self.scratch, limits,
                                 sealed_authority=sealed_producer)
        self.pool = ExpectedWorkPool(self.producer.expected)
        self.observations = deque(maxlen=min(count, max_observations))
        self.teams = {}
        self.commands = []
        self.next_attempt = 1
        self.errors = []
        self.task_model=QueryTeamCost(source,source_descriptor,compiled_cache_bytes)
        self.task_costs={}
        self.outer_planning_seconds=0.

        configs = {}
        source_wire = self.source.wire()
        self.inbox.mkdir(parents=True, exist_ok=False)
        for spec in teams:
            self.check_deadline()
            cfg = self._config(spec, source_wire)
            team = cfg['team']
            require(envelope_bytes(_config_wire_bound(cfg)) <= min(self.scratch, cfg['command_bytes']),
                    'resident team configuration shape exceeds admitted command envelope')
            raw = _wire(cfg)
            require(envelope_bytes(len(raw)) <= min(self.scratch, cfg['command_bytes']),
                    'resident team configuration exceeds admitted command envelope')
            folder = self.inbox/team
            folder.mkdir()
            pin = _pin(raw)
            _put(folder/'config.json', raw)
            _put(folder/'config.pin', self._pin_wire(pin, len(raw)))
            self.teams[team] = _Attached(cfg, pin)
            configs[team] = MappingProxyType(dict(path=str(folder/'config.json'), sha256=pin, length=len(raw),
                                                  metadata_bytes=cfg['command_bytes']))
        self.configs = MappingProxyType(configs)

    def _config(self, spec, source_wire):
        cfg = {k: spec[k] for k in ('grid', 'rank_order', 'tile', 'budgets')}
        for key in ('layout_sha256', 'options_sha256'):
            cfg[key] = digest(spec[key])
        reader = spec['reader_limits']
        require(reader.keys() == {'wire_bytes', 'metadata_bytes', 'workspace_bytes'}, 'live reader limit fields differ')
        cfg['reader_limits'] = {key: integer(value, 1, MAX_FILE, 'native reader limit')
                                for key, value in reader.items()}
        cfg['max_batch'] = integer(spec['max_batch'], 1, MAX_LP64, 'batch capacity')
        cfg['command_bytes'] = integer(spec['command_bytes'], envelope_bytes(1024), MAX_FILE, 'command quota')
        cfg['cache_bytes'] = integer(spec['cache_bytes'], 0, MAX_FILE, 'persistent cache quota')
        for budget in cfg['budgets']:
            require(cfg['command_bytes'] + cfg['cache_bytes'] <
                    min(budget['max_tensor_bytes'], budget['max_total_bytes']),
                    'rank cannot hold reserved command and cache')
            budget['cpus'] = sorted(budget['cpus'])
        cfg.update(schema='sam.mpo.live_measurement_team.v1', team=name(spec['id']), plan=self.plan,
                   run=self.run_id, deadline=self.deadline, backend=name(spec['backend']),
                   source=source_wire, tolerance=self.tolerance)
        return cfg

    def check_deadline(self):
        if time.monotonic() >= self.monotonic_deadline or time.time() >= self.deadline:
            raise TimeoutError('live measurement absolute deadline')

    def _now(self):
        return time.monotonic()-self.started

    def _read(self, team, member):
        return read_optional(self.inbox, (team.id,), member, self.scratch)

    @staticmethod
    def _pin_wire(pin, length):
        return f'{pin}{length:020d}\n'.encode('ascii')

    def _commit(self, folder, member, content, *, after_commit=None):
        with directory(self.inbox, (folder,)) as target:
            target.publish(member, content, before_commit=self.check_deadline, after_commit=after_commit)

    def _handshake(self, team):
        cfg = team.config
        for i, budget in enumerate(cfg['budgets']):
            if i in team.rank_rooms:
                continue
            record = self._read(team, f'ready-{i}.json')
            if record is None:
                continue
            expected = dict(team.identity(), **budget, local_rank=i, size=len(cfg['budgets']),
                            grid=cfg['grid'], rank_order=cfg['rank_order'], tile=cfg['tile'],
                            backend=cfg['backend'], options_sha256=cfg['options_sha256'],
                            library_threads=budget['threads'], source_instance_sha256=self.source.instance_sha256,
                            generation_sha256=self.source.generation_sha256)
            fields(record, expected, 'ready rank does not match admitted live placement')
            require(_thread_placement([record['main_mask']], dict(threads=1, cpus=budget['cpus'])) and
                    _thread_placement(record['thread_masks'], budget), 'ready rank thread binding exceeds admitted CPUs')
            room = RankNeed(**record['headroom'])
            reserved = cfg['command_bytes']+cfg['cache_bytes']
            require(room.resident+reserved <= budget['max_tensor_bytes'] and
                    room.workspace <= budget['max_workspace_bytes'] and
                    room.total+reserved <= budget['max_total_bytes'], 'ready rank headroom exceeds hard quota')
            team.rank_rooms[i] = room
            group=record.get('suffix_fork_group')
            if group is not None:integer(group,0,len(self.teams)-1,'native suffix group')
            team.rank_forks[i]=group
        if len(team.rank_rooms) == len(cfg['budgets']):
            budgets = tuple(MappingProxyType(dict(b, cpus=tuple(b['cpus']))) for b in cfg['budgets'])
            headroom = tuple(team.rank_rooms[i] for i in range(len(budgets)))
            team.runtime = TeamRuntime(team.id, cfg['layout_sha256'], cfg['backend'], cfg['options_sha256'],
                                       tuple(cfg['grid']), tuple(cfg['rank_order']), cfg['tile'], budgets,
                                       headroom, MappingProxyType(cfg['reader_limits']), cfg['cache_bytes'],
                                       cfg['command_bytes'])
            team.ready_at = self._now()
            groups=set(team.rank_forks.values())
            require(len(groups)==1,'inconsistent native suffix capability')
            team.fork_group=next(iter(groups))

    def _producer_updates(self):
        if not self.producer.declared and not self.producer.declare():
            return
        for logical in sorted(self.pool.not_ready):
            self.check_deadline()
            marker = self.producer.marker(logical)
            if marker is not None:
                task = self.producer.authenticate(logical, marker, self._now())
                self.check_deadline()
                self.pool.publish(task)
        if not self.producer.sealed:
            self.producer.terminal(self.check_deadline)

    def _command(self, team, action, **body):
        return dict(team.identity(), sequence=team.sequence+1, attempt=self.next_attempt, action=action, **body)

    def _proposal(self, team, tasks, cut, fork=None):
        runtime = team.runtime
        assert runtime is not None
        self.check_deadline()
        # Before constructing a variable-length command, reserve a bound for
        # its parsed inputs, wire and escaped path/order serialization.
        task_bound = 2048 + 12*len(str(self.producer.root)) + 32*len(self.source.physical_order)
        if envelope_bytes(2048+task_bound*(len(tasks)+(1 if fork else 0))) > self.scratch:
            return None
        def wire_items():
            return (self.producer.task_wire(task,runtime.reader_limits,borrow_order=True) for task in tasks)
        cap = min(self.scratch,runtime.command_bytes)
        if len(tasks)==1:
            cmd = self._command(team,'query',candidate_prefix_sites=cut,task=next(wire_items()))
            try:
                admit_wire(cmd,cap)
            except WireCapacity:
                return None
        else:
            cmd = self._command(team,'query_batch',candidate_prefix_sites=cut,tasks=[])
            if not sequence_fits(cmd,wire_items(),cap):
                return None
        if fork:
            require(len(tasks)==1,'suffix fork is a single logical query')
            peer=fork['peer']
            cmd['suffix_fork']={k:v for k,v in fork.items() if k!='peer'}
            cmd['suffix_fork']['peer_task']=self.producer.task_wire(peer,runtime.reader_limits,borrow_order=True)
            try:admit_wire(cmd,cap)
            except WireCapacity:return None
        peaks = self.project(runtime, self.source, (*tasks,fork['peer']) if fork else tasks,
                             fork['cut'] if fork else cut)
        self.check_deadline()
        if peaks is None:
            return None
        require(type(peaks) in (list, tuple) and len(peaks) == len(runtime.headroom) and
                all(isinstance(peak, RankNeed) for peak in peaks), 'rank projector returned invalid peaks')
        if not all(peak.fits(room) for peak, room in zip(peaks, runtime.headroom)):
            return None
        if len(tasks)>1:
            cmd['tasks']=list(wire_items())
        return _wire(cmd), tuple(peaks)

    def _task_cost(self,task,team):
        runtime=team.runtime
        key=(tuple(task.mpo_bonds),runtime.grid,runtime.tile,
             tuple(b['threads'] for b in runtime.budgets))
        if key not in self.task_costs:
            start=time.monotonic()
            self.task_costs[key]=self.task_model.evaluate(task,runtime)
            self.outer_planning_seconds+=time.monotonic()-start
            self.check_deadline()
        return self.task_costs[key]

    def _select(self, team, first=None):
        ordered = self.pool.ordered()
        for candidate in ([first] if first is not None else ordered):
            tasks = (candidate,)
            proposal = self._proposal(team, tasks, 0)
            if proposal is not None:
                first=candidate
                break
        else:
            return None
        maximum = team.config['max_batch']
        if maximum == 1:
            return tasks, 0, proposal
        shares = team.config['cache_bytes'] > 0
        remaining_work = sum(t.work for t in ordered)+sum(
            sum(t.work for t in active) for active in self.pool.active.values())
        horizon = max(first.work, remaining_work/len(self.teams))
        peers = [(common_sites(first, task) if shares else 0, task)
                 for task in ordered if task.id != first.id]
        cut = len(first.group_content)
        for shared, task in sorted(peers, key=lambda entry: -entry[0]):
            if len(tasks) > 1 and cut > 0 and shared == 0:
                break
            # Keep independent leaves globally claimable even when every
            # peer is currently busy: a peer may finish before this command.
            # Only a single-team allocation benefits from unrelated batching.
            if min(cut, shared) == 0 and len(self.teams) > 1:
                continue
            enlarged = (*tasks, task)
            test_cut = min(cut, shared)
            if len(self.teams)>1 and shared_batch_work(self.source,enlarged,test_cut)>horizon:
                continue
            test = self._proposal(team, enlarged, test_cut)
            if test is not None:
                tasks, proposal, cut = enlarged, test, test_cut
            if len(tasks) == maximum:
                break
        return tasks, cut if len(tasks) > 1 else 0, proposal

    def _publish(self, team, raw):
        team.sequence += 1
        attempt = self.next_attempt
        self.next_attempt += 1
        stem = f'seq-{team.sequence}'
        pin = _pin(raw)
        json_start=self._now()
        self._commit(team.id, stem+'.json', raw)
        json_seconds=self._now()-json_start
        visible_at = None

        def pin_visible():
            nonlocal visible_at
            visible_at = self._now()

        pin_start=self._now()
        self._commit(team.id, stem+'.pin', self._pin_wire(pin, len(raw)), after_commit=pin_visible)
        team.last_publication=dict(command_json_publication_seconds=json_seconds,
                                   command_pin_publication_seconds=self._now()-pin_start)
        identity = dict(team.identity(), sequence=team.sequence, attempt=attempt, command_sha256=pin)
        return identity, visible_at, self._now()-visible_at

    def _launch(self,team,tasks,cut,proposal,start,*,fork=None):
        raw,peaks=proposal
        # Two paired previews finish before either command is made visible.
        # Bind the actual current attempt only at dispatch, preserving exactly-once identities.
        body=json.loads(raw);body.update(sequence=team.sequence+1,attempt=self.next_attempt)
        raw=_wire(body);admit_wire(body,min(self.scratch,team.runtime.command_bytes))
        ids=[task.id for task in tasks]
        self.pool.claim(team.id,ids)
        cmd=dict(team=team.id,logical=ids,candidate_prefix_sites=cut,status='PUBLISHING',
                 batch_geometric_work=shared_batch_work(self.source,tasks,cut),
                 sequence=team.sequence+1,attempt=self.next_attempt,
                 rank_query_peaks=[asdict(peak) for peak in peaks])
        if hasattr(self,'task_model'):
            cmd['outer_team_cost']=dict(self._task_cost(tasks[0],team))
        if fork:cmd['suffix_fork']={k:v for k,v in fork.items() if k!='peer'}
        self.commands.append(cmd);team.active=cmd
        identity,published,publish_tail=self._publish(team,raw)
        cmd.update(status='ACTIVE',command_sha256=identity['command_sha256'],
                   dispatch_started_at_seconds=start,published_at_seconds=published,
                   dispatch_seconds=published-start,publish_tail_seconds=publish_tail,**team.last_publication)
        team.dispatch_seconds+=published-start

    def _try_fork(self,team,first=None):
        if team.fork_group is None or team.config['max_batch']<2:return False
        idle=[t for t in self.teams.values() if t.id!=team.id and t.active is None and t.stop is None
              and t.runtime is not None and t.fork_group is not None and t.config['max_batch']>=2]
        if not idle:return False
        ordered=self.pool.ordered()
        if len(ordered)<2:return False
        first=first or ordered[0]
        peers=sorted(((common_sites(first,t),t) for t in ordered if t.id!=first.id),key=lambda pair:(-pair[0],-pair[1].work,pair[1].id))
        for cut,peer in peers:
            if not 0<cut<len(self.source.widths):continue
            helpers=sorted(idle,key=lambda t:(self._task_cost(peer,t)['score'],t.id)) if hasattr(self,'task_model') else idle
            for helper in helpers:
                require(helper.fork_group!=team.fork_group,'duplicate native suffix group')
                start=self._now()
                identity=_pin(_wire([self.source.instance_sha256,first.id,peer.id,cut,team.fork_group,helper.fork_group]))
                core=dict(id=identity,source=team.fork_group,target=helper.fork_group,cut=cut)
                left=dict(core,peer=peer);right=dict(core,peer=first)
                a=self._proposal(team,(first,),0,fork=left)
                if a is None:continue
                b=self._proposal(helper,(peer,),0,fork=right)
                if b is None:continue
                self._launch(team,(first,),0,a,start,fork=left)
                self._launch(helper,(peer,),0,b,self._now(),fork=right)
                return True
        return False

    def _dispatch(self):
        if not all(team.runtime is not None for team in self.teams.values()):
            return
        for first in self.pool.ordered():
            if first.id not in self.pool.ready:continue
            idle=[team for team in self.teams.values() if team.active is None and team.stop is None]
            if not idle:break
            for team in sorted(idle,key=lambda t:(self._task_cost(first,t)['score'],t.id)):
                if self._try_fork(team,first=first):break
                start = self._now()
                selected = self._select(team,first=first)
                if selected is None:continue
                tasks, cut, proposal = selected
                self._launch(team,tasks,cut,proposal,start)
                break
        if self.pool.ready and not self.pool.active:
            raise ValueError('READY logical query exceeds all admitted rank-local measurement capacities')

    def _result(self, team):
        command = team.active
        stem = f'seq-{team.sequence}'
        record = self._read(team, stem+'-result.json')
        if record is None:
            return
        identity = dict(team.identity(), sequence=team.sequence, attempt=command['attempt'],
                        command_sha256=command['command_sha256'])
        fields(record, identity, 'stale measurement result sequence/attempt/configuration')
        if record.get('status') == 'FAILED':
            why = record.get('reason')
            require(type(why) is str and why, 'measurement worker failure without reason')
            raise ValueError('measurement worker failed: ' + why[:512])
        tasks = self.pool.active[team.id]
        fork_record=None
        if 'suffix_fork' in command:
            expected_fork=command['suffix_fork']
            fork_record=record.get('suffix_fork')
            require(type(fork_record) is dict,'missing native suffix receipt')
            fields(fork_record,expected_fork,'native suffix identity differs')
            transferred=fork_record.get('transferred')
            receiver=team.fork_group==expected_fork['target']
            require(type(transferred) is bool and
                    fork_record.get('role')==('receiver' if receiver else 'donor') and
                    fork_record.get('resumed_sites')==(expected_fork['cut'] if receiver and transferred else 0),
                    'invalid native suffix completion')
        status = 'PASS' if len(tasks) == 1 else 'BATCH_PASS'
        items = record.get('items')
        require(record.get('status') == status and type(items) is list and len(items) == len(tasks),
                'measurement command result/coverage differs')
        seconds = number(record['seconds'], 'command seconds')
        shared = number(record['shared_seconds'], 'shared seconds')
        site_count = integer(record['shared_sites'], 0, len(tasks)*len(self.source.widths), 'shared site count')
        require(shared <= seconds and (site_count > 0 or shared == 0) and
                ((team.config['cache_bytes'] > 0 and len(tasks) > 1) or site_count == 0),
                'invalid shared work timing/count')
        idle = number(record['command_idle_seconds'], 'worker command wait seconds')
        outstanding = {task.id: task for task in tasks}
        completed = {}
        observed = self._now()
        for item in items:
            logical = item['id']
            require(logical in outstanding, 'duplicate or wrong logical result coverage')
            task = outstanding.pop(logical)
            marker = self.producer.markers[logical]
            fields(item, dict(status='PASS', sha256=marker['binding_sha256']),
                   'logical result binding/status differs')
            value = item['value']
            require(type(value) is list and len(value) == 2, 'invalid measurement expectation')
            real, imag = [number(v, 'measurement component', minimum=float('-inf')) for v in value]
            norm2 = self.source.norm2
            require(abs(imag)/norm2 <= self.tolerance and abs(real)/norm2 <= 1+self.tolerance,
                    'measurement violates live Hermitian unit-norm contract')
            suffix = number(item['suffix_seconds'], 'item exclusive seconds')
            require(suffix <= seconds, 'item exclusive seconds exceeds batch seconds')
            completed[logical] = dict(id=logical, sha256=item['sha256'], value=value, team=team.id,
                                      target_step=task.target_step, query_id=task.query_id,
                                      multiplicity=self.producer.expected[logical].multiplicity,
                                      sequence=team.sequence, suffix_seconds=suffix,
                                      artifact_ready_at_seconds=task.ready_at,
                                      queue_wait_seconds=command['dispatch_started_at_seconds']-task.ready_at,
                                      geometric_work=task.work, predicted_seconds=None)
        accepted = dict(identity, status=status, seconds=seconds, shared_seconds=shared,
                        shared_sites=site_count, command_idle_seconds=idle, receipt_observed_at_seconds=observed)
        if fork_record is not None:accepted['suffix_fork']=fork_record
        timing = {key: command[key] for key in ('dispatch_started_at_seconds', 'published_at_seconds',
                                               'dispatch_seconds', 'publish_tail_seconds')}
        self._commit(team.id, stem+'-observed.json', _wire(dict(accepted, **timing, items=list(completed.values()))))
        self.pool.finish(team.id, completed)
        command.update(accepted)
        runtime = team.runtime
        for task in tasks:
            self.observations.append(dict(completed[task.id], backend=runtime.backend,
                                          grid=list(runtime.grid), rank_order=list(runtime.rank_order),
                                          tile=runtime.tile, threads=[b['threads'] for b in runtime.budgets],
                                          layout_sha256=runtime.layout_sha256, options_sha256=runtime.options_sha256,
                                          depth=task.depth, mpo_bonds=list(task.mpo_bonds), batch_size=len(tasks)))
        team.active_seconds += observed-command['published_at_seconds']
        team.completed_commands += 1
        team.completed_queries += len(tasks)
        team.active = None

    def _stop(self, team):
        if team.stop is not None:
            return
        team.stop_dispatch_started_at = self._now()
        cmd = self._command(team, 'stop', completed_commands=team.completed_commands,
                            completed_queries=team.completed_queries)
        team.stop, team.stop_at, _ = self._publish(team, _wire(cmd))

    def _observe_team(self, team, status):
        fatal = self._read(team, 'fatal.json')
        if fatal is not None:
            fields(fatal, team.identity(), 'stale team fatal message')
            why = fatal.get('reason')
            require(type(why) is str and why, 'team failure without reason')
            raise ValueError('measurement team failure: ' + why[:512])
        if team.runtime is None:
            self._handshake(team)
        if team.active is not None:
            self._result(team)
        if status is not None and team.process_exit is None:
            code = status()
            if code is not None:
                team.process_exit = integer(code, -MAX_FILE, MAX_FILE, 'attached process exit')
                require(code == 0 and team.stop is not None,
                        f'attached worker lost or abnormal process exit {code}: {team.id}')
        if team.stop is None or team.stopped:
            return
        all_local_exits = True
        for i in range(len(team.config['budgets'])):
            stem = f'seq-{team.sequence}'
            stop = self._read(team, stem+f'-stop-{i}.json')
            exit_record = self._read(team, stem+f'-exit-{i}.json')
            if stop is None or exit_record is None:
                require(team.process_exit is None, 'attached worker exited with missing stop/local-exit evidence')
                all_local_exits = False
                continue
            fields(stop, dict(team.stop, local_rank=i, completed_commands=team.completed_commands,
                              completed_queries=team.completed_queries), 'collective stop coverage/identity differs')
            fields(exit_record, dict(team.stop, local_rank=i, exit=0), 'local worker exit identity/status differs')
        team.stopped = all_local_exits and (status is None or team.process_exit == 0)

    def _snapshot(self, reason, *, publish=True):
        record = dict(status='FAILED' if reason else 'PASS', run=self.run_id, plan=self.plan, reason=reason,
                      source_instance_sha256=self.source.instance_sha256,
                      mpo_generation_sha256=self.source.generation_sha256, source_norm2=self.source.norm2,
                      expected=sorted(self.pool.expected), binding_ready=sorted(self.producer.markers),
                      producer_sealed=self.producer.sealed, producer_terminal_sha256=self.producer.terminal_pin,
                      finished=self.pool.finished, failed=self.pool.failed, commands=self.commands,
                      missing=sorted(self.pool.expected.keys()-self.pool.finished.keys()),
                      observations=list(self.observations), terminal_errors=list(self.errors),
                      terminal_published=publish, wall_seconds=self._now(), teams={})
        record['outer_planning_seconds']=self.outer_planning_seconds
        for team in self.teams.values():
            idle = None if team.stop_at is None else max(
                0., team.stop_dispatch_started_at-team.ready_at-team.dispatch_seconds-team.active_seconds)
            headroom = [dict(asdict(room), local_rank=i, rank=team.config['budgets'][i]['rank'])
                        for i, room in sorted(team.rank_rooms.items())]
            record['teams'][team.id] = dict(ready=team.runtime is not None, stopped=team.stopped,
                                           ready_at_seconds=team.ready_at, stop_at_seconds=team.stop_at,
                                           stop_dispatch_started_at_seconds=team.stop_dispatch_started_at,
                                           dispatch_seconds=team.dispatch_seconds,
                                           command_active_seconds=team.active_seconds, queue_idle_seconds=idle,
                                           observed_artifact_wait_seconds=team.artifact_wait_seconds,
                                           rank_headroom=headroom,
                                           completed_commands=team.completed_commands,
                                           completed_queries=team.completed_queries, process_exit=team.process_exit,
                                           process_exit_required=team.process_exit_required)
        if publish:
            _put(self.inbox/'terminal.json', _wire(record), replace=True,
                 before_replace=self.check_deadline if not reason else None)
        return record

    def run(self, *, process_status=None, check_owner=None):
        """Poll only files and optional nonblocking, owner-supplied process status callbacks."""
        require(not self.used, 'resident queue can only execute once')
        require(check_owner is None or callable(check_owner),'invalid parent health callback')
        require(process_status is None or (isinstance(process_status, Mapping)
                                           and len(process_status) <= len(self.teams)),
                'invalid attached process status mapping')
        status = dict(process_status) if process_status is not None else {}
        require(status.keys() <= self.teams.keys() and all(callable(v) for v in status.values()),
                'invalid attached process status mapping')
        self.used = True
        for team in self.teams.values():
            team.process_exit_required = team.id in status
        try:
            while True:
                if check_owner is not None:
                    check_owner()
                self.check_deadline()
                for team in self.teams.values():
                    self.check_deadline()
                    self._observe_team(team, status.get(team.id))
                self._producer_updates()
                boundary=self._now()
                for team in self.teams.values():
                    waiting=(team.runtime is not None and team.active is None and team.stop is None and
                             bool(self.pool.not_ready) and not self.pool.ready)
                    if waiting and team.artifact_wait_started is None:
                        team.artifact_wait_started=boundary
                    elif not waiting and team.artifact_wait_started is not None:
                        team.artifact_wait_seconds+=boundary-team.artifact_wait_started
                        team.artifact_wait_started=None
                self._dispatch()
                if self.pool.complete and self.producer.sealed:
                    for team in self.teams.values():
                        if team.runtime is not None:
                            self._stop(team)
                    if all(team.stopped for team in self.teams.values()):
                        self.producer.verify_sealed(self.check_deadline)
                        self.check_deadline()
                        return self._snapshot(None)
                time.sleep(max(0., min(self.poll_seconds, self.monotonic_deadline-time.monotonic(),
                                       self.deadline-time.time())))
        except (Exception, KeyboardInterrupt) as error:
            reason = f'{type(error).__name__}: {str(error)[:1024]}'
        self.pool.fail('FAILED')
        for team in self.teams.values():
            if team.active is not None:
                team.active['status'] = 'ABORT_REQUESTED'
            if not team.stopped:
                try:
                    _put(self.inbox/team.id/'abort.json', _wire(dict(team.identity(), reason=reason)))
                except OSError as error:
                    self.errors.append(f'{team.id}: {str(error)[:512]}')
        for _ in range(2):
            try:
                return self._snapshot(reason)
            except OSError as error:
                self.errors.append(f'terminal write: {str(error)[:512]}')
        return self._snapshot(reason, publish=False)

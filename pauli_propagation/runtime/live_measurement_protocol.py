"""Bounded file protocol and independently pinned live measurement identities."""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
from types import MappingProxyType

from operator_artifact import BINDING_SCHEMA, validate_binding
from operator_artifact_files import directory, relative_parts
from operator_artifact_metadata import (FIXED_BYTES, JSON_BYTES_PER_WIRE_BYTE, MAX_FILE, MAX_LP64,
                                        _pairs, _structure, bounded_read, digest, integer, permutation, require)
from preparation_pool import _pin, _wire


def name(value):
    require(type(value) is str and re.fullmatch(r'[A-Za-z0-9_-]{1,128}', value),
            'invalid control identity')
    relative_parts(value)
    return value


def number(value, label, *, minimum=0):
    require((type(value) is float or (type(value) is int and value.bit_length() <= 1023)) and math.isfinite(value)
            and value >= minimum, 'invalid ' + label)
    return value


def same(left, right):
    # Unlike equality, this distinguishes an integer, a boolean and a float.
    return _wire(left) == _wire(right)


def fields(doc, expected, why):
    require(all(k in doc and same(doc[k], v) for k, v in expected.items()), why)


def envelope_bytes(wire_length):
    return FIXED_BYTES + JSON_BYTES_PER_WIRE_BYTE * wire_length


def _control_int(text):
    require(len(text) <= 20, 'invalid control integer')
    return int(text)


def _control_float(text):
    require(len(text) <= 64, 'invalid control float')
    value = float(text)
    require(math.isfinite(value), 'nonfinite control float')
    return value


def read_optional(base, parts, member, limit):
    try:
        with directory(base, parts) as folder:
            raw = bounded_read(folder, member, max(0, (limit-FIXED_BYTES)//JSON_BYTES_PER_WIRE_BYTE))
    except FileNotFoundError:
        return None
    _structure(raw, max_depth=12)
    data = json.loads(raw, object_pairs_hook=_pairs, parse_int=_control_int,
                      parse_float=_control_float, parse_constant=_control_float)
    require(type(data) is dict, 'control object required')
    return data


@dataclass(frozen=True)
class LiveSource:
    instance_sha256: str
    program_sha256: str
    generation_sha256: str
    source_operation: int
    source_step: int
    physical_order: tuple
    widths: tuple
    bonds: tuple
    norm2: float

    def __post_init__(self):
        for value in (self.instance_sha256, self.program_sha256, self.generation_sha256):
            require(digest(value) != '0'*64, 'empty live source identity')
        require(self.instance_sha256 != self.generation_sha256, 'live instance must have independent identity')
        integer(self.source_step, 0, MAX_FILE//4, 'live source step')
        integer(self.source_operation, 4*self.source_step, MAX_FILE, 'live source operation')
        require(all(type(v) is tuple for v in (self.physical_order, self.widths, self.bonds)),
                'immutable live source geometry required')
        require(self.widths and len(self.bonds) == len(self.widths)+1, 'live site map differs')
        for value in (*self.widths, *self.bonds):
            integer(value, 1, MAX_LP64, 'live MPS geometry')
        require(sum(self.widths) == len(self.physical_order) and self.bonds[0] == self.bonds[-1] == 1,
                'live site dimensions differ')
        permutation(self.physical_order, len(self.physical_order), 'live spin order')
        require(number(self.norm2, 'live norm2') > 0, 'live norm2 must be positive')

    def wire(self):
        return asdict(self)


@dataclass(frozen=True)
class SavedSource(LiveSource):
    """Restored MPS boundary and separately authenticated operator window."""
    state_manifest_sha256: str
    operator_program_sha256: str
    operator_source_step: int
    operator_source_operation: int

    def __post_init__(self):
        super().__post_init__()
        for pin in (self.state_manifest_sha256, self.operator_program_sha256):
            require(digest(pin) != '0'*64, 'empty saved/operator authority')
        integer(self.operator_source_step, 0, MAX_FILE//4, 'operator source step')
        integer(self.operator_source_operation, 4*self.operator_source_step, MAX_FILE, 'operator source operation')


@dataclass(frozen=True)
class RankNeed:
    """Additional simultaneous query peaks at one rank, in bytes."""
    resident: int
    workspace: int
    total: int

    def __post_init__(self):
        for value in (self.resident, self.workspace, self.total):
            integer(value, 0, MAX_FILE, 'rank resident/workspace/total bytes')
        require(max(self.resident, self.workspace) <= self.total <= self.resident+self.workspace,
                'inconsistent rank peak')

    def fits(self, room):
        return self.resident <= room.resident and self.workspace <= room.workspace and self.total <= room.total


@dataclass(frozen=True)
class TeamRuntime:
    """Caller-authorized rank layout with independently verified fixed READY headroom."""
    id: str
    layout_sha256: str
    backend: str
    options_sha256: str
    grid: tuple
    rank_order: tuple
    tile: int
    budgets: tuple
    headroom: tuple
    reader_limits: object
    cache_bytes: int
    command_bytes: int


@dataclass(frozen=True)
class TaskGeometry:
    id: str
    target_step: int
    depth: int
    query_id: str
    mpo_bonds: tuple
    producer_tiles: tuple
    producer_grid: tuple
    producer_chunk_elements: int
    group_content: tuple
    work: int
    ready_at: float


def common_sites(left, right):
    for i, (a, b) in enumerate(zip(left.group_content, right.group_content)):
        if a != b:
            return i
    return len(left.group_content)


def query_column_work(source, bonds):
    """Shape proxy in a common unit; never presented as seconds."""
    result=[]
    at=0
    for width,left,right in zip(source.widths,source.bonds,source.bonds[1:]):
        end=at+width
        result.append(left*right*(left*bonds[at]+right*bonds[end]+
                                 4*sum(bonds[i]*bonds[i+1] for i in range(at,end))))
        at=end
    return tuple(result)


def shared_batch_work(source, tasks, cut):
    columns=[query_column_work(source,t.mpo_bonds) for t in tasks]
    return sum(columns[0])+sum(sum(values[cut:]) for values in columns[1:])


@dataclass(frozen=True)
class _Expected:
    owner: str
    depth: int
    request: object
    multiplicity: int

    def wire(self):
        req = self.request
        return dict(owner=self.owner, depth=self.depth, target=req.target_step,
                    physical=req.physical_sha256, query=req.query_id)


class Producer:
    """Consume Task7C metadata, keeping per-query Task4 authorities independent."""

    def __init__(self, plan, root, source, deadline, scratch, limits, *, sealed_authority=None):
        reference = source
        if isinstance(source, SavedSource):
            reference = LiveSource(source.instance_sha256, source.operator_program_sha256,
                source.generation_sha256, source.operator_source_operation, source.operator_source_step,
                source.physical_order, source.widths, source.bonds, source.norm2)
        require(plan['schema'] == 'sam.mpo.preparation.v1' and
                plan['program_sha256'] == reference.program_sha256 and
                plan['generation_sha256'] == source.generation_sha256, 'compiled plan differs from live source')
        self.root = Path(root).absolute()
        self.source = source
        self.plan = digest(plan['sha256'])
        self.scratch = scratch
        self.limits = limits
        self.owners = frozenset(name(o['id']) for o in plan['work_units'])
        require(len(self.owners) == len(plan['work_units']), 'duplicate expected preparation owner')
        expected = {}
        for (owner, depth, prefix), logicals in plan['publication_index'].items():
            for logical in logicals:
                binding = plan['bindings'][logical]
                req = binding['request']
                require(name(logical) not in expected and owner in self.owners and
                        owner == binding['owner_work_id'] and depth == binding['completed_reverse_count'] and
                        depth == req.target_step-reference.source_step and req.prefix_sha256 == prefix and
                        req.compression_sha256 == plan['compression_sha256'] and
                        req.program_sha256 == reference.program_sha256 and
                        req.source_operation == reference.source_operation and req.source_step == reference.source_step and
                        req.generation_sha256 == source.generation_sha256 and
                        req.physical_order == source.physical_order, 'expected logical binding differs from live source')
                expected[logical] = _Expected(owner, depth, req, binding['multiplicity'])
        self.expected = MappingProxyType(expected)
        require(self.expected.keys() == plan['bindings'].keys() and
                {item.owner for item in self.expected.values()} == self.owners,
                'incomplete immutable expected set')
        self.declaration = dict(plan=self.plan, deadline=deadline,
                                expected={k: v.wire() for k, v in self.expected.items()})
        self.sealed_authority = sealed_authority
        if sealed_authority is not None:
            require(sealed_authority.keys() == {'expected_sha256', 'terminal_sha256'}, 'invalid sealed authority')
            for pin in sealed_authority.values(): digest(pin)
            prior = read_optional(self.root, (), 'EXPECTED.json', self.scratch)
            require(prior is not None and _pin(_wire(prior)) == sealed_authority['expected_sha256'],
                    'reused producer declaration pin differs')
            number(prior['deadline'], 'original producer deadline')
            self.declaration['deadline'] = prior['deadline']
        self.declared = False
        self.markers = {}
        self.terminal_pin = None
        self.sealed = False

    def declare(self):
        data = read_optional(self.root, (), 'EXPECTED.json', self.scratch)
        if data is None:
            return False
        require(same(data, self.declaration), 'producer EXPECTED differs from independently compiled set/deadline')
        if self.sealed_authority is not None:
            require(_pin(_wire(data)) == self.sealed_authority['expected_sha256'], 'reused declaration changed')
        self.declared = True
        return True

    def marker(self, logical):
        data = read_optional(self.root, ('ready',), logical+'.json', self.scratch)
        if data is None:
            return None
        item = self.expected[logical]
        fields(data, dict(logical=logical, plan=self.plan, owner=item.owner, depth=item.depth,
                          binding=f'bindings/{logical}.json'), 'producer READY identity/target differs')
        require(data.keys() == {'logical', 'plan', 'owner', 'depth', 'binding', 'attempt',
                                'payload', 'root', 'binding_sha256'}, 'producer READY fields differ')
        attempt = integer(data['attempt'], 1, MAX_FILE, 'producer attempt')
        parts = relative_parts(data['payload'])
        require(len(parts) == 3 and name(parts[0]) and
                parts[1:] == [f'attempt-{attempt}', f'layer-{item.depth}'], 'producer READY payload path differs')
        digest(data['root'])
        digest(data['binding_sha256'])
        return data

    def authenticate(self, logical, data, ready_at):
        expected = self.expected[logical]
        receipt = validate_binding(self.root, data['binding'], data['binding_sha256'], expected.request,
                                   limits=self.limits)
        require(receipt.payload_dir == data['payload'] and receipt.payload.root_sha256 == data['root'],
                'producer READY differs from authenticated binding payload')
        payload = receipt.payload
        bonds = (1, *(spin.right_dim for spin in payload.spins))
        groups = []
        at = 0
        for width, left, right in zip(self.source.widths, self.source.bonds, self.source.bonds[1:]):
            end = at + width
            groups.append(tuple(payload.factor_content(i) for i in range(at, end)))
            at = end
        self.markers[logical] = data
        return TaskGeometry(logical, expected.request.target_step, expected.depth, expected.request.query_id,
                            bonds, tuple(spin.tile for spin in payload.spins), payload.grid,
                            payload.chunk_elements, tuple(groups), sum(query_column_work(self.source,bonds)), ready_at)

    def task_wire(self, task, limits, *, borrow_order=False):
        data = self.markers[task.id]
        expected = self.expected[task.id]
        return dict(id=task.id, format=BINDING_SCHEMA, path=data['binding'], sha256=data['binding_sha256'],
                    artifact_base=str(self.root), expected=expected.request.wire(borrow_order=borrow_order), limits=dict(limits),
                    multiplicity=expected.multiplicity)

    def terminal(self, check_deadline):
        check_deadline()
        data = read_optional(self.root, (), 'terminal.json', self.scratch)
        if data is None:
            return
        require(data.get('plan') == self.plan, 'producer terminal plan differs')
        if data.get('status') == 'FAILED':
            reason = data.get('reason')
            require(type(reason) is str and reason, 'producer FAILED terminal has no reason')
            raise ValueError('producer FAILED: ' + reason[:512])
        settled = data['settled']
        require(data.get('status') == 'SEALED' and data.get('terminal_published') is True
                and data.get('reason') is None and data.get('missing') == [] and
                same(data['expected_owners'], sorted(self.owners)) and
                type(settled) is list and len(settled) == len(self.owners) and set(settled) == self.owners and
                same(data['owner_status'], dict.fromkeys(self.owners, 'DONE')) and
                type(data['ready']) is dict and data['ready'].keys() == self.expected.keys(),
                'producer seal is incomplete or invalid')
        codes = data['exit_codes']
        require(type(codes) is dict and codes and codes.keys() == data['team_times'].keys() and
                all(type(v) is int and v == 0 for v in codes.values()), 'producer seal lacks successful exits')
        for logical, marker in self.markers.items():
            require(same(data['ready'][logical], marker), 'producer seal changed an authenticated READY')
        attempts = {}
        last = {}
        next_sequence = dict.fromkeys(codes, 1)
        tried = set()
        for i, record in enumerate(data['attempts'], 1):
            check_deadline()
            owner, team = record['owner'], record['team']
            sequence = integer(record['sequence'], 1, MAX_FILE, 'producer command sequence')
            require(type(record['token']) is int and record['token'] == i and owner in self.owners and
                    sequence == next_sequence.get(team) and (owner, team) not in tried and
                    record['status'] in ('DONE', 'RESOURCE_DENIED') and last.get(owner) != 'DONE',
                    'producer seal attempt coverage differs')
            next_sequence[team] += 1
            tried.add((owner, team))
            attempts[i] = (owner, team)
            last[owner] = record['status']
        require(last == dict.fromkeys(self.owners, 'DONE'), 'producer seal lacks settled owner attempts')
        for marker in self.markers.values():
            require(attempts.get(marker['attempt']) == (marker['owner'], marker['payload'].split('/')[0]),
                    'producer seal does not own authenticated READY attempt')
        pin = _pin(_wire(data))
        if self.sealed_authority is not None:
            require(pin == self.sealed_authority['terminal_sha256'], 'reused producer terminal pin differs')
        require(self.terminal_pin in (None, pin), 'producer SEALED terminal changed')
        self.terminal_pin = pin
        self.sealed = self.markers.keys() == self.expected.keys()

    def verify_sealed(self, check_deadline):
        check_deadline()
        require(self.declare(), 'producer EXPECTED disappeared before completion')
        for logical, marker in self.markers.items():
            check_deadline()
            require(same(self.marker(logical), marker), 'authenticated READY changed before completion')
        require(self.sealed, 'producer has not sealed the expected measurement set')
        self.sealed = False
        self.terminal(check_deadline)
        require(self.sealed, 'producer seal disappeared before completion')

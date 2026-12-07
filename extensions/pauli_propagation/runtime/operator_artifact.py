"""Logical fixed-source timeline bindings to authenticated physical MPO metadata."""
from dataclasses import dataclass
import hashlib
import json
import struct
from types import MappingProxyType

from operator_artifact_files import directory, relative_parts
from operator_artifact_metadata import (FIXED_BYTES, IDENTITIES, MAX_FILE, MAX_LP64,
                                        MetadataLimits, PayloadMetadata, decode_json, digest,
                                        inspect_payload, integer, json_wire_cap, permutation,
                                        read_json, require)
from timeline_plan import _validate_plan


BINDING_SCHEMA = 'sam.mpo.physical_binding.v1'


def seed_digest(site_count, z_sites):
    """Z/ZZ seed in logical coordinates. Physical order and policies are separate pins."""
    integer(site_count, 1, MAX_LP64, 'seed site count')
    require(len(z_sites) in (1, 2), 'expected one Z or two distinct Z sites')
    previous = -1
    state = hashlib.sha256(b'sam.mpo.seed.v1\0')
    state.update(struct.pack('<QQ', site_count, len(z_sites)))
    for site in z_sites:
        integer(site, 0, site_count-1, 'seed site')
        require(site > previous, 'seed sites must be sorted and unique')
        state.update(struct.pack('<Q', site))
        previous = site
    return state.hexdigest()


@dataclass(frozen=True)
class LogicalRequest:
    authority: 'BindingAuthority'
    target_step: int
    query_id: str
    prefix_sha256: str
    compression_sha256: str
    generation_sha256: str
    physical_order: tuple

    @property
    def program_sha256(self):
        return self.authority._program

    @property
    def source_operation(self):
        return self.authority._ordinal

    @property
    def source_step(self):
        return self.authority._source

    @property
    def physical_sha256(self):
        return self.authority._targets[self.target_step]

    @property
    def seed_sha256(self):
        return self.authority._seeds[self.query_id]

    def wire(self, *, borrow_order=False):
        return dict(program_sha256=self.program_sha256, source_operation=self.source_operation,
                    source_step=self.source_step, target_step=self.target_step, query_id=self.query_id,
                    physical_sha256=self.physical_sha256, prefix_sha256=self.prefix_sha256,
                    seed_sha256=self.seed_sha256, compression_sha256=self.compression_sha256,
                    generation_sha256=self.generation_sha256,
                    physical_order=self.physical_order if borrow_order else list(self.physical_order))


class BindingAuthority:
    """Snapshot relevant fields once from a plan produced for a pinned compiled program."""
    def __init__(self, plan, *, limits):
        # The original authenticated plan and preparation compiler's typed
        # reverse-prefix proof are caller-owned. No input window is regenerated per binding.
        source = integer(plan['source_step'], 0, MAX_FILE, 'source step')
        ordinal = integer(plan['source_operation'], 4*source, MAX_FILE, 'source measurement ordinal')
        integer(plan['final_step'], source, MAX_FILE, 'final step')
        qp = plan['query_plan']
        sites = qp['sites']
        rows = integer(qp['rows'], 1, MAX_LP64, 'timeline rows')
        columns = integer(qp['columns'], 1, MAX_LP64, 'timeline columns')
        n = integer(rows*columns, 1, MAX_LP64, 'timeline spin count')
        require(type(sites) is list and len(sites) <= n, 'invalid timeline selected sites')
        pair_count = len(sites)*(len(sites)+1)//2
        # The timeline validator reconstructs representative query counts and
        # canonical JSON for its query/layer checks. Bound these working sets
        # before invoking the existing authority on the caller-supplied plan.
        layers = max((len(t['layers']) for t in plan['targets']), default=0)
        layer_edges = sum(len(layer['edges']) for t in plan['targets'] for layer in t['layers'])
        limits.admit(FIXED_BYTES + 4096*pair_count + 2048*layers + 1024*layer_edges +
                     512*len(plan['targets']) + 128*n)
        query_plan, targets = _validate_plan(plan)
        self.retained_bytes = 4096 + 256*len(targets) + 512*len(query_plan['queries'])
        limits.admit(FIXED_BYTES + self.retained_bytes)
        self._program = digest(plan['program_sha256'])
        self._source = source
        self._ordinal = ordinal
        self._size = n
        self._targets = MappingProxyType({t['target_step']: digest(t['physical_sha256']) for t in targets})
        self._seeds = MappingProxyType({q['id']: seed_digest(n, q['sites']) for q in query_plan['queries']})
        self._limits = limits

    def request(self, target_step, query_id, *, prefix_sha256, compression_sha256,
                generation_sha256, physical_order):
        """The compilation caller supplies the authenticated *executed* prefix independently."""
        integer(target_step, self._source+1, MAX_FILE, 'timeline target step')
        require(target_step in self._targets and type(query_id) is str and query_id in self._seeds,
                'target or seed query is absent from timeline')
        require(type(physical_order) in (tuple, list), 'physical order must be a sequence')
        self._limits.admit(FIXED_BYTES + self.retained_bytes + 128*self._size)
        permutation(physical_order, self._size, 'request physical order')
        generation = digest(generation_sha256)
        require(generation != '0'*64, 'empty physical source generation')
        return LogicalRequest(self, target_step, query_id, digest(prefix_sha256), digest(compression_sha256),
                              generation, tuple(physical_order))


@dataclass(frozen=True)
class BindingReceipt:
    binding_sha256: str
    payload: PayloadMetadata
    request: LogicalRequest
    payload_dir: str = ''


def _matches_payload(payload, request):
    require(payload.identities == tuple(getattr(request, name) for name in IDENTITIES),
            'physical payload identity differs from trusted request')
    require(len(payload.spins) == len(request.physical_order) and
            all(s.logical_site == site for s, site in zip(payload.spins, request.physical_order)),
            'physical payload logical order differs from trusted request')


def _check_request(doc, request):
    expected = request.wire()
    require(doc.keys() == {*expected, 'schema', 'payload_dir', 'root_sha256'} and doc['schema'] == BINDING_SCHEMA,
            'logical binding fields/schema differ')
    source = integer(doc['source_step'], 0, MAX_FILE, 'source step')
    integer(doc['source_operation'], 4*source, MAX_FILE, 'source measurement ordinal')
    integer(doc['target_step'], source+1, MAX_FILE, 'target step')
    for name, value in expected.items():
        actual = doc[name]
        require(type(actual) is type(value) and actual == value, 'logical binding differs for ' + name)
    require(all(type(x) is int for x in doc['physical_order']), 'invalid logical site binding')
    relative_parts(doc['payload_dir'])
    return doc['payload_dir'], digest(doc['root_sha256'])


def validate_binding(base, binding_path, binding_sha256, request, *, limits):
    # Charge the independent, live request and temporary expected order copy
    # before parsing either metadata object or constructing another copy.
    require(type(binding_path) is str, 'binding path must be artifact-relative text')
    live = request.authority.retained_bytes + 4096 + 128*(len(request.physical_order)+len(binding_path))
    limits.admit(FIXED_BYTES + live)
    parts = relative_parts(binding_path)
    with directory(base, parts[:-1]) as parent:
        doc, _ = read_json(parent, parts[-1], binding_sha256, limits, live_bytes=live)
        payload_dir, root_pin = _check_request(doc, request)
    del doc
    live += 132*len(payload_dir)
    limits.admit(FIXED_BYTES + live)
    with directory(base, relative_parts(payload_dir)) as folder:
        payload = inspect_payload(folder, root_pin, limits=limits, live_bytes=live)
    _matches_payload(payload, request)
    return BindingReceipt(binding_sha256, payload, request, payload_dir)


def publish_binding(base, binding_path, payload_dir, root_sha256, request, *, limits):
    require(type(binding_path) is str and type(payload_dir) is str, 'artifact-relative paths required')
    live = (request.authority.retained_bytes + 4096 + 128*(len(request.physical_order)+len(binding_path)) +
            132*len(payload_dir))
    limits.admit(FIXED_BYTES + live)
    parts = relative_parts(binding_path)
    payload_parts = relative_parts(payload_dir)
    with directory(base, payload_parts) as folder:
        with directory(base, parts[:-1], outside=folder.info()) as parent:
            payload = inspect_payload(folder, root_sha256, limits=limits, live_bytes=live)
            _matches_payload(payload, request)
            # Charge the live typed payload through encoding and reader-equivalent validation.
            live += payload.retained_bytes
            wire_bound = (2048 + 12*len(payload_dir) + 12*len(request.query_id) + 12*len(request.physical_order))
            limits.admit(FIXED_BYTES + live + 8*wire_bound)
            item = dict(schema=BINDING_SCHEMA, payload_dir=payload_dir, root_sha256=root_sha256, **request.wire())
            raw = (json.dumps(item, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode('ascii')
            del item
            _check_request(decode_json(raw, json_wire_cap(limits, live)), request)
            parent.publish(parts[-1], raw)
    return BindingReceipt(hashlib.sha256(raw).hexdigest(), payload, request, payload_dir)

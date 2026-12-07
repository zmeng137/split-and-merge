"""Compile authenticated fixed-source windows into bounded native commands."""
import hashlib
from itertools import islice
import math
from os import fstat
from pathlib import Path
import struct

from operator_artifact import BindingAuthority, seed_digest
from operator_artifact_metadata import (FIXED_BYTES, MAX_FILE, MAX_LP64, MetadataLimits,
                                        integer, permutation, require)
from pilot_plan import PROGRAM_INPUT_LIMIT
from session_plan import _decode_pinned_program, _normalize_program
from timeline_plan import _plan_loaded_timeline, _validate_layer

import preparation_window_wire as wire
from preparation_window_wire import admit_preparation_window, decode_preparation_window


SCHEMA = 'sam.mpo.preparation.v1'


def matched_source_step(spec):
    """Select the declared source boundary only for a time-matched saved-state run."""
    performance_only = spec.get('performance_only', False)
    require(type(performance_only) is bool, 'performance_only must be boolean')
    saved = spec.get('saved_state')
    if saved is None or performance_only:
        return None
    require(isinstance(saved, dict) and type(saved.get('completed_steps')) is int and
            saved['completed_steps'] >= 0, 'saved state requires an explicit nonnegative completed step')
    return saved['completed_steps']


def _same_json(left, right):
    """Compare fixed-source physical values, preserving scalar type and signed zero."""
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(_same_json(value, right[key])
                                                   for key, value in left.items())
    if type(left) is list:
        return len(left) == len(right) and all(_same_json(a, b) for a, b in zip(left, right))
    if type(left) is float:
        return struct.pack('<d', left) == struct.pack('<d', right)
    return left == right


def load_preparation_timeline(program_path, program_sha256, reverse_depth, sites=None,
                              *, metadata_limit_bytes, use_translation=False, restored_timeline=None,
                              with_source_order=False, source_step=None):
    """Regenerate the authoritative timeline at the pinned-program input boundary.

    The loader budget covers the program read/parse, timeline construction and
    overlap with the typed comparison. A supplied restored_timeline is a stable,
    caller-owned plain JSON tree. Its storage and prior deserialization belong
    to the caller. An explicit source selects an interior measurement boundary
    in the same full program. Only the authenticated regeneration is returned.
    """
    budget = _MetadataBudget(metadata_limit_bytes)
    require(type(use_translation) is bool, 'use_translation must be boolean')
    try:
        program, parse_bound = _read_preparation_program(program_path, program_sha256, budget)
        sites = _admit_timeline_derivation(program, reverse_depth, sites, budget,
                                          parse_bound, restored_timeline is not None)
        program, layers, boundaries = _normalize_program(program, 0)
    except (AttributeError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError('invalid compiled program structure or gate data') from exc
    fresh = _plan_loaded_timeline(program, layers, boundaries, program_sha256,
                                  reverse_depth, sites, use_translation, source_step=source_step)
    require(restored_timeline is None or _same_json(fresh, restored_timeline),
            'restored timeline differs from pinned program regeneration')
    if with_source_order:
        rows, columns = (program['spec']['grid'][k] for k in ('rows','columns'))
        require(3 <= rows <= 10 and columns >= 3 and
                program['spec']['initial_state']['kind']=='uniform_ry','unsupported native forward geometry/initial state')
        groups = program['operations'][fresh['source_operation']]['after']['columns']
        require(groups and all(type(group) is list and len(group) in (1,2) for group in groups) and
                sum(map(len,groups))==columns,'invalid compiled source grouping')
        flat = [c for group in groups for c in group]
        require(sorted(flat)==list(range(1,columns+1)),'invalid compiled source column order')
        return fresh,tuple((column-1)*rows+row for column in flat for row in range(rows))
    return fresh


def _read_preparation_program(path, pin, budget):
    # Check the open file's actual size rather than asking read() to reserve the
    # entire program cap. The extra byte detects growth on the same descriptor.
    with Path(path).open('rb', buffering=0) as stream:
        size = fstat(stream.fileno()).st_size
        require(0 < size <= PROGRAM_INPUT_LIMIT, 'saved program exceeds native input limit or is empty')
        budget.admit(FIXED_BYTES + 2*(size+1), 'program read')
        raw = stream.read(size+1)
    require(len(raw) == size, 'compiled program size changed during read')
    # Reserve byte/text buffers and count conservative JSON object/entry sites.
    # Punctuation inside strings only increases the bound.
    token_sites = sum(raw.count(marker) for marker in (b'{', b'[', b',', b':')) + 1
    parse_bound = FIXED_BYTES + 8*(size+1) + 512*token_sites
    budget.admit(parse_bound, 'program parse')
    return _decode_pinned_program(raw, pin), parse_bound


def _admit_timeline_derivation(program, depth, sites, budget, parse_bound, compare):
    grid = program['spec']['grid']
    rows = integer(grid['rows'], 1, MAX_LP64, 'program rows')
    columns = integer(grid['columns'], 1, MAX_LP64, 'program columns')
    n = integer(rows*columns, 1, MAX_LP64, 'preparation spin count')
    steps = integer(program['spec']['evolution']['steps'], 1, MAX_LP64, 'program step count')
    require(type(depth) is int and 0 <= depth <= steps, 'reverse depth outside program')
    operations = program['operations']
    require(type(operations) is list, 'compiled operations must be a JSON array')
    edge_count = 0
    for operation in operations:
        if operation['kind'] == 'zz':
            edges = operation['edges']
            require(type(edges) is list and all(type(edge) is list and len(edge) == 2 for edge in edges),
                    'invalid compiled ZZ edge shape')
            edge_count += len(edges)

    # Normalized layers, boundaries, ordinary steps, translation/sort scratch,
    # largest window JSON plus hash input, targets and cumulative layer refs.
    window_refs = depth*(depth+1)//2
    base = (parse_bound + 256*len(operations) + 2048*(steps+1) + 1024*edge_count +
            1024*depth + 32*window_refs + (FIXED_BYTES if compare else 0))
    query_cost = 4096
    if sites is not None:
        budget.admit(base + query_cost, 'derived timeline')
        # Cap the iterable snapshot before materializing it. One lookahead
        # detects overflow and fits in the fixed scratch allowance.
        available_terms = (budget.limit - base)//query_cost
        max_sites = (math.isqrt(1 + 8*available_terms) - 1)//2
        sites = tuple(islice(sites, min(n, max_sites) + 1))
        require(1 <= len(sites) <= n, 'selected sites must be unique in-range integers')
    count = n if sites is None else len(sites)
    terms = count*(count+1)//2
    # All unreduced terms bound the Counter, its sorted items, query results
    # and site copies, including when translation merges many representatives.
    budget.admit(base + query_cost*terms, 'derived timeline')
    return sites


class _MetadataBudget:
    def __init__(self, limit):
        self.limit = integer(limit, 1, MAX_FILE, 'preparation metadata byte limit')
        self.peak = 0

    def admit(self, required, stage):
        require(required <= self.limit,
                f'{stage} metadata requires {required} bytes; limit {self.limit}')
        self.peak = max(self.peak, required)


def _input_shape(timeline, budget):
    """Admit Task4's snapshot and Task1's validator before either allocates."""
    require(type(timeline) is dict and
            {'query_plan', 'targets', 'source_step', 'source_operation', 'final_step',
             'reverse_depth'} <= timeline.keys(), 'invalid preparation timeline')
    query_plan = timeline['query_plan']
    require(type(query_plan) is dict and {'rows', 'columns', 'sites', 'queries'} <= query_plan.keys(),
            'invalid preparation query plan')
    rows = integer(query_plan['rows'], 1, MAX_LP64, 'timeline rows')
    columns = integer(query_plan['columns'], 1, MAX_LP64, 'timeline columns')
    n = integer(rows*columns, 1, MAX_LP64, 'preparation spin count')
    depth = integer(timeline['reverse_depth'], 0, MAX_LP64, 'preparation depth')
    targets, selected, queries = timeline['targets'], query_plan['sites'], query_plan['queries']
    require(type(targets) is list and len(targets) == depth and
            type(selected) is list and 1 <= len(selected) <= n and type(queries) is list,
            'invalid preparation target or query count')
    pairs = len(selected)*(len(selected)+1)//2
    require(1 <= len(queries) <= pairs, 'invalid preparation representative count')
    # The validation routines read borrowed layers and serialize one window at
    # a time. Include the dense representative-count scratch and cumulative
    # input edge bound used by BindingAuthority.
    base = FIXED_BYTES + 4096*pairs + 2560*depth + 128*n
    budget.admit(base, 'timeline validation')
    total_edges = max_edges = 0
    for count, target in enumerate(targets, 1):
        layers = target.get('layers') if type(target) is dict else None
        require(type(layers) is list and len(layers) == count, 'invalid preparation layer count')
        for layer in layers:
            edges = layer.get('edges') if type(layer) is dict else None
            require(type(edges) is list and len(edges) <= n*(n-1)//2,
                    'invalid preparation physical edge count')
            total_edges += len(edges)
            max_edges = max(len(edges), max_edges)
        budget.admit(base + 1024*total_edges, 'timeline validation')
        # The timeline hashes each earlier slice as part of its validator.
        # Prove that those borrowed or copied slices contain only the bounded
        # physical fields before allowing any JSON encoding of their contents.
        _validate_layer(layers[-1], rows, columns)
        for index in range(count-1):
            canonical = targets[index]['layers'][-1]
            require(layers[index] is canonical or _same_json(canonical, layers[index]),
                    'earlier physical layer differs from fixed-source prefix')
    return n, depth, max_edges


def _layer_schedule(target, seed_sites):
    support = set(seed_sites)
    for layer in reversed(target['layers']):
        entering = support
        support = set(entering)
        selected = []
        for edge in layer['edges']:
            a, b = edge
            if a in entering or b in entering:
                selected.append(edge)
                support.update(edge)
        yield layer, sorted(entering), selected, sorted(support)


def _page_shape(target, seed_sites, n, query_size):
    count = 0
    size = wire.PAGE_HEADER.size + query_size + n*5
    for _, entering, edges, leaving in _layer_schedule(target, seed_sites):
        rx = len(entering) + len(leaving)
        zz = len(edges)
        count += integer(rx+zz, 2, wire.MAX_U32, 'gates per reverse layer')
        size += wire.LAYER_HEADER.size + 9*rx + 13*zz
    return (integer(size, 1, MAX_FILE, 'preparation page wire length'),
            integer(count, 1, MAX_FILE, 'preparation gate count'))


class _GateTable:
    """Cache original-forward matrices by arity and exact exponent bits."""
    def __init__(self):
        self.entries = []
        self.indices = {}

    def get(self, arity, angle):
        key = arity, struct.pack('<d', angle)
        found = self.indices.get(key)
        if found is not None:
            return found, self.entries[found][1]
        index = integer(len(self.entries), 0, wire.MAX_U32-1, 'gate table entry index')
        cosine, minus_sine = math.cos(angle), -math.sin(angle)
        if arity == 1:
            values = ((cosine, 0.0), (0.0, minus_sine), (0.0, minus_sine), (cosine, 0.0))
        else:
            # In column-major basis 00,01,10,11, the first endpoint has the
            # high bit. The compiled ZZ is symmetric but sites stay explicit.
            values = ((cosine, minus_sine if row in (0, 3) else -minus_sine)
                      if row == col else (0.0, 0.0)
                      for col in range(4) for row in range(4))
        raw = bytearray(wire.matrix_size(arity))
        for element, parts in enumerate(values):
            wire.COMPLEX.pack_into(raw, element*wire.COMPLEX.size, *parts)
        encoded = bytes(raw)
        self.entries.append((arity, encoded))
        self.indices[key] = index
        return index, encoded

    def freeze(self):
        count = len(self.entries)
        length = wire.TABLE_HEADER.size + sum(1+len(raw) for _, raw in self.entries)
        table = bytearray(length)
        wire.TABLE_HEADER.pack_into(table, 0, wire.TABLE_MAGIC, count)
        at = wire.TABLE_HEADER.size
        for arity, raw in self.entries:
            table[at] = arity
            table[at+1:at+1+len(raw)] = raw
            at += 1+len(raw)
        return dict(entry_count=count, **_envelope(bytes(table)))


def _envelope(data):
    return dict(byte_length=len(data), sha256=hashlib.sha256(data).hexdigest(), data=data)


def _write_gates(page, at, table, state, arity, angle, locations):
    if not locations:
        return at
    index, matrix = table.get(arity, angle)
    site_layout = struct.Struct('<I' if arity == 1 else '<II')
    for sites in locations:
        wire.GATE_HEADER.pack_into(page, at, arity, index)
        at += wire.GATE_HEADER.size
        site_layout.pack_into(page, at, *sites)
        frame_sites = memoryview(page)[at:at+site_layout.size]
        wire.frame(state, frame_sites)
        wire.frame(state, matrix)
        at += site_layout.size
    return at


def _compile_page(timeline, target, query, order_bytes, table, page_size):
    n = len(order_bytes)//wire.U32.size
    qid = query['id'].encode('ascii')
    program = bytes.fromhex(timeline['program_sha256'])
    physical = bytes.fromhex(target['physical_sha256'])
    page = bytearray(page_size)
    wire.PAGE_HEADER.pack_into(page, 0, wire.PAGE_MAGIC, timeline['source_operation'],
                               target['source_step'], target['target_step'], n, target['depth'],
                               program, physical, len(qid))
    at = wire.PAGE_HEADER.size
    page[at:at+len(qid)] = qid
    at += len(qid)
    page[at:at+len(order_bytes)] = order_bytes
    at += len(order_bytes)
    for seed in query['sites']:
        page[at+seed] = 3
    at += n
    state = wire.execution_digest()
    spans = []
    for offset, (layer, entering, edges, leaving) in enumerate(_layer_schedule(target, query['sites'])):
        start = at
        at += wire.LAYER_HEADER.size
        count = len(entering) + len(edges) + len(leaving)
        wire.frame(state, wire.U64.pack(count))
        at = _write_gates(page, at, table, state, 1, layer['rx_last_exponent'],
                          [(site,) for site in entering])
        at = _write_gates(page, at, table, state, 2, layer['zz_exponent'], edges)
        at = _write_gates(page, at, table, state, 1, layer['rx_first_exponent'],
                          [(site,) for site in leaving])
        prefix = state.digest()
        wire.LAYER_HEADER.pack_into(page, start, target['target_step']-1-offset, prefix, count)
        # Exclude only the owner's original step ordinal in the exact execution
        # comparison. The common table makes equal gate bytes equal matrices.
        spans.append((start+wire.U64.size, at, prefix))
    require(at == page_size, 'compiled window byte count differs')
    return bytes(page), spans


def _matches_prefix(target, page, spans, candidate, owner, owner_spans):
    depth = target['depth']
    if spans[-1][2] != owner_spans[depth-1][2]:
        return False
    short, long = memoryview(page), memoryview(owner['page']['data'])
    for (start, end, _), (other_start, other_end, _), first, second in zip(
            spans, owner_spans, reversed(target['layers']), reversed(candidate['layers'])):
        if not _same_json(first, second) or short[start:end] != long[other_start:other_end]:
            return False
    return True


def _logical_id(timeline, target, query):
    boundary = struct.pack('<4Q', timeline['source_operation'], target['source_step'],
                           target['target_step'], query['multiplicity'])
    return wire.identity(b'sam.mpo.preparation.logical.v1', bytes.fromhex(timeline['program_sha256']),
                         boundary, query['id'].encode('ascii'), bytes.fromhex(target['physical_sha256']))


def _owner(timeline, target, query, logical_id, seed, compression, generation, n, gates, page, prefix):
    return dict(id=wire.work_id(logical_id, prefix, compression, generation), logical_id=logical_id,
                program_sha256=timeline['program_sha256'], source_operation=timeline['source_operation'],
                source_step=target['source_step'], target_step=target['target_step'], depth=target['depth'],
                physical_sha256=target['physical_sha256'], query_id=query['id'], seed_sha256=seed,
                compression_sha256=compression, generation_sha256=generation, physical_prefix_sha256=prefix,
                site_count=n, gate_count=gates, page=_envelope(page))


def _index_sha256(program, generation, gate_table, owners, publications):
    state = hashlib.sha256()
    wire.frame(state, SCHEMA.encode('ascii'))
    for pin in (program, generation, gate_table['sha256']):
        wire.frame(state, bytes.fromhex(pin))
    wire.frame(state, wire.U64.pack(len(owners)))
    for owner in owners:
        for pin in (owner['id'], owner['page']['sha256']):
            wire.frame(state, bytes.fromhex(pin))
    wire.frame(state, wire.U64.pack(len(publications)))
    for (owner, count, prefix), logical_ids in publications.items():
        wire.frame(state, bytes.fromhex(owner))
        wire.frame(state, wire.U64.pack(count))
        wire.frame(state, bytes.fromhex(prefix))
        wire.frame(state, wire.U64.pack(len(logical_ids)))
        for logical_id in logical_ids:
            wire.frame(state, bytes.fromhex(logical_id))
    return state.hexdigest()


def compile_preparation(timeline, physical_order, *, metadata_limit_bytes):
    """Compile an in-process Task1 timeline obtained from the pinned program.

    The caller owns its authentication. For restored input use
    load_preparation_timeline first with its own metadata admission. The Task4 authority validates the
    structure and snapshots logical identities, then supplies each request.
    """
    budget = _MetadataBudget(metadata_limit_bytes)
    n, depth, max_edges = _input_shape(timeline, budget)
    # BindingAuthority supplies the sole Task1 validation and Task4 snapshot.
    # Validate before retaining any other compiled metadata.
    authority = BindingAuthority(timeline, limits=MetadataLimits(budget.limit, budget.limit))
    queries = timeline['query_plan']['queries']
    logical_count = len(queries)*depth
    table_entries = integer(3*depth, 0, wire.MAX_U32, 'gate table entry bound')
    table_bytes = wire.TABLE_HEADER.size + 257*table_entries
    # Reserve retained Python index objects and the shared table cache, its
    # wire buffers, plus Authority and order. Caller-owned timeline excluded.
    retained = (FIXED_BYTES + 4096*logical_count + 512*len(queries) + 256*depth +
                128*n + 1536*table_entries + 2*table_bytes)
    # entering/leaving sets and ordered site lists, edge references and sort
    # workspace can overlap during the transition to the next layer.
    scratch = 2048 + 768*n + 64*max_edges
    budget.admit(retained + scratch, 'preparation index')
    require(type(physical_order) in (tuple, list), 'physical order must be a sequence')
    permutation(physical_order, n, 'preparation physical order')
    order = tuple(physical_order)
    order_buffer = bytearray(4*n)
    for position, site in enumerate(order):
        wire.U32.pack_into(order_buffer, position*wire.U32.size, site)
    order_bytes = bytes(order_buffer)
    del order_buffer
    windows = timeline['targets']
    program = timeline['program_sha256']
    compression = wire.representation(order_bytes)
    generation = wire.generation(program, timeline['source_operation'], timeline['source_step'], compression)
    table = _GateTable()
    owners, bindings, publication_index = [], {}, {}
    for query in queries:
        seed = seed_digest(n, query['sites'])
        candidates = []
        # Task1 has exactly one window per depth for this fixed source.
        # Thus this unique order also resolves every possible owner tie.
        prefix_scratch = 0
        for target in reversed(windows):
            size, gate_count = _page_shape(target, query['sites'], n, len(query['id']))
            spans_bytes = 256*target['depth']
            budget.admit(retained + scratch + prefix_scratch + 2*size + spans_bytes,
                         'preparation page construction')
            # Shared table may still grow. Admission counts the full native
            # decoded window even though each wire page is handled separately.
            worker = wire.window_footprint(size, table_bytes, table_entries, n, target['depth'], gate_count)
            require(worker['decode_peak_bytes'] <= budget.limit,
                    f"window metadata requires {worker['decode_peak_bytes']} bytes; limit {budget.limit}")
            page, spans = _compile_page(timeline, target, query, order_bytes, table, size)
            prefix = spans[-1][2].hex()
            logical_id = _logical_id(timeline, target, query)
            owner = next((candidate_owner for candidate, candidate_owner, candidate_spans in candidates
                          if _matches_prefix(target, page, spans, candidate, candidate_owner,
                                             candidate_spans)), None)
            if owner is None:
                owner = _owner(timeline, target, query, logical_id, seed, compression, generation,
                               n, gate_count, page, prefix)
                owners.append(owner)
                candidates.append((target, owner, spans))
                retained += size
                prefix_scratch += spans_bytes
            request = authority.request(target['target_step'], query['id'], prefix_sha256=prefix,
                                        compression_sha256=compression, generation_sha256=generation,
                                        physical_order=order)
            count = target['depth']
            pub_key = (owner['id'], count, prefix)
            require(logical_id not in bindings and pub_key not in publication_index,
                    'duplicate preparation logical publication')
            bindings[logical_id] = dict(request=request, multiplicity=query['multiplicity'],
                                        owner_work_id=owner['id'], completed_reverse_count=count)
            publication_index[pub_key] = (logical_id,)
            del page, spans
        del candidates
    require(len(bindings) == logical_count, 'incomplete preparation publication coverage')
    gate_table = table.freeze()
    decode_peak = max((admit_preparation_window(owner, gate_table, metadata_limit_bytes=budget.limit)
                       ['decode_peak_bytes'] for owner in owners), default=0)
    return dict(schema=SCHEMA, sha256=_index_sha256(program, generation, gate_table, owners,
                                                   publication_index),
                program_sha256=program, compression_sha256=compression, generation_sha256=generation,
                gate_table=gate_table, work_units=owners, bindings=bindings, publication_index=publication_index,
                metadata=dict(limit_bytes=budget.limit, compiler_peak_bound_bytes=budget.peak,
                              retained_bound_bytes=retained, max_window_decode_bound_bytes=decode_peak))

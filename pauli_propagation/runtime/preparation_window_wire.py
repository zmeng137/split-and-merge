"""Bounded v1 binary gate table and single-owner command page.

All integers and C128 components are little endian. Matrices use
column-major order. Sites are logical IDs, with the first gate site
the most significant bit of the local ket index.
"""
import hashlib
import math
import struct

from operator_artifact import seed_digest
from operator_artifact_metadata import (FIXED_BYTES, MAX_FILE, MAX_LP64, digest,
                                        integer, permutation, require)


TABLE_MAGIC = b'SMPGATE1'
PAGE_MAGIC = b'SMPWIND1'
TABLE_HEADER = struct.Struct('<8sI')  # magic, matrix count
# magic, source operation, source, target, sites, layers, program, physical, query length
PAGE_HEADER = struct.Struct('<8sQQQII32s32sH')
LAYER_HEADER = struct.Struct('<Q32sI')  # owner step, executed prefix, gate count
GATE_HEADER = struct.Struct('<BI')  # arity, matrix index, followed by arity u32 sites
U32 = struct.Struct('<I')
U64 = struct.Struct('<Q')
COMPLEX = struct.Struct('<dd')
QUERY_BYTES_MAX = 24  # zz-<10 decimal digits>-<10 decimal digits>
MAX_U32 = (1 << 32) - 1

POLICY = (
    b'sam.mpo.preparation.representation.v1',
    b'logical-site-order:u32le;seed:normalized-pauli-per-spin;publication:physical-unnormalized',
    b'cut:absolute-s>1e-13;bond-cap:none;provider:native-pzgesvd',
    b'center:start-0;pair:move-to-left;qr-lq-canonical;cut-center:right',
    b'route:adjacent-swaps-lower-position-to-hi-1-and-restore;preserve-gate-endpoint-bit-order',
    b'gates:reverse-rx-last,commuting-zz-frozen-entering-support,rx-first;ascending-logical-ids',
    b'forward-matrix:c128le,column-major,first-site-most-significant',
)


def frame(state, value):
    """Append an unsigned little-endian length and the bytes it describes."""
    state.update(U64.pack(len(value)))
    state.update(value)


def identity(domain, *fields):
    state = hashlib.sha256()
    frame(state, domain)
    for field in fields:
        frame(state, field)
    return state.hexdigest()


def execution_digest():
    state = hashlib.sha256()
    frame(state, b'sam.mpo.preparation.executed-prefix.v1')
    return state


def representation(order_bytes):
    return identity(*POLICY, order_bytes)


def generation(program, source_operation, source_step, compression):
    return identity(b'sam.mpo.preparation.source-generation.v1', bytes.fromhex(program),
                    struct.pack('<QQ', source_operation, source_step), bytes.fromhex(compression))


def work_id(logical_id, prefix, compression, source_generation):
    return identity(b'sam.mpo.preparation.owner.v1', bytes.fromhex(logical_id), bytes.fromhex(prefix),
                    bytes.fromhex(compression), bytes.fromhex(source_generation))


def matrix_size(arity):
    return COMPLEX.size * (1 << (2 * arity))


def window_footprint(page_bytes, table_bytes, entries, sites, layers, gates):
    """Accounting upper bounds for one fully resident decoded command.

    Includes small-object/vector capacity and allocator overhead. The raw
    buffers and one staging copy can coexist. Native engine chain/cuts,
    numeric storage, and the controller's retained plan use separate budgets.
    """
    native = 4096 + 128*sites + 256*layers + 512*gates
    python = 256*sites + 1024*layers + 1024*gates + 1536*entries
    wire = page_bytes + table_bytes
    return dict(page_wire_bytes=page_bytes, gate_table_wire_bytes=table_bytes,
                wire_copy_bytes=wire, native_window_bytes=native, decoded_python_bytes=python,
                decode_peak_bytes=FIXED_BYTES + 2*wire + native + python)


def admit_preparation_window(owner, table, *, metadata_limit_bytes):
    """Check independently pinned index lengths before reading the raw buffers."""
    integer(metadata_limit_bytes, 1, MAX_FILE, 'preparation metadata byte limit')
    n = integer(owner['site_count'], 1, MAX_LP64, 'window site count')
    depth = integer(owner['depth'], 1, MAX_LP64, 'window layer count')
    source = integer(owner['source_step'], 0, MAX_FILE, 'window source step')
    target = integer(owner['target_step'], source+1, MAX_FILE, 'window target step')
    require(target-source == depth, 'window source/target depth differs')
    integer(owner['source_operation'], 4*source, MAX_FILE, 'window source operation')
    query = owner['query_id']
    require(type(query) is str and 3 <= len(query) <= QUERY_BYTES_MAX and query.isascii(),
            'invalid window query id')
    gates = integer(owner['gate_count'], 2*depth, MAX_FILE, 'window gate count')
    entries = integer(table['entry_count'], 1, MAX_U32, 'gate table entry count')
    fixed_page_bytes = PAGE_HEADER.size + len(query) + 5*n + LAYER_HEADER.size*depth
    page_bytes = integer(owner['page']['byte_length'], fixed_page_bytes + 9*gates,
                         min(MAX_FILE, fixed_page_bytes + 13*gates), 'window page wire length')
    table_bytes = integer(table['byte_length'], TABLE_HEADER.size + 65*entries,
                          min(MAX_FILE, TABLE_HEADER.size + 257*entries), 'gate table wire length')
    bound = window_footprint(page_bytes, table_bytes, entries, n, depth, gates)
    require(bound['decode_peak_bytes'] <= metadata_limit_bytes,
            f"window metadata requires {bound['decode_peak_bytes']} bytes; limit {metadata_limit_bytes}")
    for label in ('id', 'logical_id', 'program_sha256', 'physical_sha256', 'physical_prefix_sha256',
                  'seed_sha256', 'compression_sha256', 'generation_sha256'):
        digest(owner[label])
    digest(owner['page']['sha256'])
    digest(table['sha256'])
    require(owner['id'] == work_id(owner['logical_id'], owner['physical_prefix_sha256'],
                                   owner['compression_sha256'], owner['generation_sha256']),
            'window owner identity differs')
    return bound


class _Cursor:
    def __init__(self, envelope, label):
        data = envelope['data']
        require(type(data) is bytes and len(data) == envelope['byte_length'],
                f'{label} byte length differs')
        require(hashlib.sha256(data).hexdigest() == envelope['sha256'], f'{label} SHA differs')
        self.data = data
        self.at = 0

    def _take(self, size):
        begin = self.at
        self.at += size
        require(self.at <= len(self.data), 'truncated preparation wire buffer')
        return begin

    def unpack(self, schema):
        return schema.unpack_from(self.data, self._take(schema.size))

    def read(self, size):
        begin = self._take(size)
        return self.data[begin:self.at]

    def end(self):
        require(self.at == len(self.data), 'trailing preparation wire bytes')


def _read_matrices(cursor, count):
    magic, wire_count = cursor.unpack(TABLE_HEADER)
    require(magic == TABLE_MAGIC and wire_count == count, 'invalid gate table header')
    matrices = []
    for _ in range(count):
        arity = cursor.read(1)[0]
        require(arity in (1, 2), 'unsupported gate matrix arity')
        raw = cursor.read(matrix_size(arity))
        forward = tuple(complex(real, imag) for real, imag in COMPLEX.iter_unpack(raw))
        require(all(math.isfinite(x.real) and math.isfinite(x.imag) for x in forward),
                'nonfinite forward gate matrix')
        matrices.append((arity, raw, forward))
    cursor.end()
    return matrices


def _read_layers(cursor, owner, matrices):
    state = execution_digest()
    layers = []
    remaining = owner['gate_count']
    n = owner['site_count']
    for completed in range(1, owner['depth']+1):
        step, prefix, count = cursor.unpack(LAYER_HEADER)
        require(step == owner['target_step']-completed and 2 <= count <= remaining,
                'window reverse step or layer gate count differs')
        remaining -= count
        frame(state, U64.pack(count))
        gates = []
        for _ in range(count):
            arity, matrix_id = cursor.unpack(GATE_HEADER)
            require(arity in (1, 2) and matrix_id < len(matrices), 'invalid window gate reference')
            matrix_arity, raw, forward = matrices[matrix_id]
            require(arity == matrix_arity, 'window gate arity differs from matrix')
            sites_bytes = cursor.read(arity*U32.size)
            sites = tuple(item[0] for item in U32.iter_unpack(sites_bytes))
            require(sites[-1] < n and (arity == 1 or sites[0] < sites[1]), 'invalid window gate sites')
            frame(state, sites_bytes)
            frame(state, raw)
            gates.append(dict(sites=sites, forward=forward))
        require(prefix == state.digest(), 'window executed prefix SHA differs')
        layers.append(dict(step=step, physical_prefix_sha256=prefix.hex(), gates=tuple(gates)))
    require(remaining == 0 and layers[-1]['physical_prefix_sha256'] == owner['physical_prefix_sha256'],
            'window total gates or final executed prefix differs')
    cursor.end()
    return tuple(layers)


def decode_preparation_window(owner, table, *, metadata_limit_bytes):
    """Reference decoder for one admitted v1 owner page and the shared table.

    The caller obtains table and owner pins from its trusted compiled index.
    For disk input call admission with those pins before each bounded read.
    The return fields match the existing native OperatorWindow data model.
    """
    admit_preparation_window(owner, table, metadata_limit_bytes=metadata_limit_bytes)
    cursor = _Cursor(owner['page'], 'window page')
    matrix_cursor = _Cursor(table, 'gate table')
    magic, ordinal, source, target, n, depth, program, physical, query_size = cursor.unpack(PAGE_HEADER)
    require(magic == PAGE_MAGIC and (ordinal, source, target, n, depth) == (
        owner['source_operation'], owner['source_step'], owner['target_step'], owner['site_count'], owner['depth']
    ) and program.hex() == owner['program_sha256'] and physical.hex() == owner['physical_sha256'],
            'window page physical provenance differs')
    query = owner['query_id']
    require(query_size == len(query) and cursor.read(query_size) == query.encode('ascii'),
            'window query pin differs')
    order_bytes = cursor.read(n*U32.size)
    order = tuple(item[0] for item in U32.iter_unpack(order_bytes))
    permutation(order, n, 'window physical order')
    compression = representation(order_bytes)
    require(compression == owner['compression_sha256'] and
            generation(program.hex(), ordinal, source, compression) == owner['generation_sha256'],
            'window source generation or representation pin differs')
    pauli = cursor.read(n)
    require(all(label in (0, 3) for label in pauli) and pauli.count(3) in (1, 2),
            'invalid window product Z/ZZ seed')
    z_sites = tuple(site for site, label in enumerate(pauli) if label == 3)
    expected_query = ('z-' if len(z_sites) == 1 else 'zz-') + '-'.join(map(str, z_sites))
    require(query == expected_query and seed_digest(n, z_sites) == owner['seed_sha256'],
            'window seed identity differs')
    matrices = _read_matrices(matrix_cursor, table['entry_count'])
    layers = _read_layers(cursor, owner, matrices)
    return dict(program_sha256=program.hex(), window_sha256=physical.hex(), query_id=query,
                source_step=source, target_step=target, physical_order=order, logical_pauli=tuple(pauli),
                reverse_layers=layers)

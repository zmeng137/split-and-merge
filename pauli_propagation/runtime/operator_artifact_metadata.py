"""Validate physical MPO descriptors, index hashes and file lengths without reading G."""
from array import array
from dataclasses import dataclass, field
import hashlib
import json
import re
import struct

MAX_FILE = (1 << 63) - 1
MAX_LP64 = (1 << 31) - 1
MAX_COUNTER = (1 << 64) - 1
PAGE_ENTRIES = 128
PAGE_BYTES = (PAGE_ENTRIES + 1) * 32
# Covers two live hash pages, streams/paths, hash/string temporaries and parser
# call state. The wire-dependent allowance below includes the transient input,
# duplicate-key pairs, decoded scalar/string objects and the Python JSON tree.
FIXED_BYTES = 64 * 1024
JSON_BYTES_PER_WIRE_BYTE = 256
RANK_METADATA_BYTES = 256
# Spin metadata plus one retained hex digest and its tuple/list slots.
SPIN_METADATA_BYTES = 1024 + 160
IDENTITIES = ('program_sha256', 'prefix_sha256', 'seed_sha256', 'compression_sha256', 'generation_sha256')
ROOT_CONSTANTS = dict(schema='sam.mpo.physical.v1', scalar='complex128', endian='little',
                      matrix='G[2*r+out,2*l+in]', normalization='physical_unnormalized')


def require(valid, why):
    if not valid:
        raise ValueError(why)


def integer(n, low, high, name):
    require(type(n) is int and low <= n <= high, 'invalid ' + name)
    return n


def digest(value):
    require(type(value) is str and re.fullmatch('[0-9a-f]{64}', value), 'invalid artifact SHA-256')
    return value


@dataclass(frozen=True)
class MetadataLimits:
    wire_bytes: int
    metadata_bytes: int

    def __post_init__(self):
        integer(self.wire_bytes, 1, MAX_FILE, 'metadata wire limit')
        integer(self.metadata_bytes, 1, MAX_FILE, 'parsed metadata limit')

    def admit(self, amount):
        require(amount <= self.metadata_bytes, 'artifact metadata exceeds admitted byte limit')


def bounded_read(folder, name, limit):
    with folder.reader(name) as (stream, size):
        require(size <= limit, 'artifact metadata wire length exceeds limit')
        raw = stream.read(size)
        require(len(raw) == size and not stream.read(1), 'artifact metadata length changed')
    return raw


def _pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, 'duplicate artifact JSON field')
        result[key] = value
    return result


def _number(text):
    require(len(text) <= 19 and text.isascii() and text.isdecimal(), 'invalid artifact JSON integer')
    return integer(int(text), 0, MAX_FILE, 'artifact JSON integer')


def _unsupported_number(_):
    raise ValueError('physical artifact metadata requires unsigned integers')


def _structure(raw, max_depth=3):
    # The deepest v1 collection is an object within the root spins array.
    # The stdlib parser handles actual syntax and escaped property names.
    depth = 0
    string = escaped = False
    for byte in raw:
        if string:
            if escaped:
                escaped = False
            elif byte == 92:
                escaped = True
            elif byte == 34:
                string = False
        elif byte == 34:
            string = True
        elif byte in (91, 123):
            depth += 1
            require(depth <= max_depth, 'artifact JSON nesting exceeds schema')
        elif byte in (93, 125):
            depth -= 1
            require(depth >= 0, 'invalid artifact JSON structure')
    require(depth == 0 and not string, 'incomplete artifact JSON structure')


def json_wire_cap(limits, live_bytes):
    available = limits.metadata_bytes - FIXED_BYTES - live_bytes
    require(available >= 0, 'artifact JSON parse budget insufficient')
    return min(limits.wire_bytes, available // JSON_BYTES_PER_WIRE_BYTE)


def decode_json(raw, cap):
    """Decode v1 JSON within the admitted wire cap."""
    require(len(raw) <= cap, 'artifact JSON exceeds wire or parse limit')
    _structure(raw)
    doc = json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs,
                     parse_int=_number, parse_float=_unsupported_number, parse_constant=_unsupported_number)
    require(type(doc) is dict, 'artifact JSON object required')
    return doc


def read_json(folder, name, pin, limits, *, live_bytes=0):
    digest(pin)
    # Enforce the smaller bound against descriptor length before reading.
    cap = json_wire_cap(limits, live_bytes)
    raw = bounded_read(folder, name, cap)
    require(hashlib.sha256(raw).hexdigest() == pin, 'pinned artifact JSON digest differs')
    return decode_json(raw, cap), len(raw)


@dataclass(frozen=True)
class Spin:
    logical_site: int
    left_dim: int
    right_dim: int
    tile: int
    ranks_sha256: str


@dataclass(frozen=True)
class PayloadMetadata:
    root_sha256: str
    grid: tuple
    rank_order: tuple
    chunk_elements: int
    spins: tuple
    identities: tuple
    payload_bytes_expected: int
    index_bytes_verified: int
    _factor_digests: tuple = field(init=False, repr=False)
    verification_scope = 'metadata_and_file_lengths'

    def __post_init__(self):
        digests = []
        for spin in self.spins:
            state = hashlib.sha256(b'sam.mpo.factor-content.v1\0')
            state.update(struct.pack('<6Q', spin.left_dim, spin.right_dim, spin.tile,
                                     self.chunk_elements, *self.grid))
            for rank in self.rank_order:
                state.update(struct.pack('<Q', rank))
            state.update(bytes.fromhex(spin.ranks_sha256))
            digests.append(state.hexdigest())
        object.__setattr__(self, '_factor_digests', tuple(digests))

    def factor_content(self, position):
        integer(position, 0, len(self.spins)-1, 'spin position')
        return self._factor_digests[position]

    @property
    def retained_bytes(self):
        return SPIN_METADATA_BYTES * len(self.spins) + RANK_METADATA_BYTES * len(self.rank_order)


def permutation(values, size, name):
    require(len(values) == size, 'wrong length of ' + name)
    seen = bytearray(size)
    for item in values:
        integer(item, 0, size-1, name)
        require(not seen[item], 'duplicate in ' + name)
        seen[item] = 1


def _layout(doc, limits, wire_size, live):
    require(doc.keys() == {*ROOT_CONSTANTS, *IDENTITIES, 'grid', 'rank_order', 'chunk_elements', 'spins'},
            'invalid physical root fields')
    require(all(doc[k] == v for k, v in ROOT_CONSTANTS.items()), 'physical root convention differs')
    identities = tuple(digest(doc[k]) for k in IDENTITIES)
    require(doc['generation_sha256'] != '0'*64, 'empty physical source generation')
    grid, order, raw_spins = doc['grid'], doc['rank_order'], doc['spins']
    require(type(grid) is list and len(grid) == 2, 'invalid producer grid')
    rows, cols = [integer(n, 1, MAX_LP64, 'grid axis') for n in grid]
    ranks = integer(rows * cols, 1, MAX_LP64, 'producer rank count')
    require(type(order) is list and len(order) == ranks, 'invalid producer rank order')
    require(type(raw_spins) is list and 0 < len(raw_spins) <= MAX_LP64, 'invalid physical spin count')
    # Includes live typed output, source-rank inverse, compact offset arrays,
    # physical permutation and paired root/index readers. Charge this overlap
    # with the conservatively sized parsed document before constructing it.
    limits.admit(live + FIXED_BYTES + JSON_BYTES_PER_WIRE_BYTE * wire_size +
                 RANK_METADATA_BYTES * ranks + SPIN_METADATA_BYTES * len(raw_spins))
    permutation(order, ranks, 'producer rank order')
    chunk = integer(doc['chunk_elements'], 1, MAX_FILE//16, 'chunk elements')
    spins = []
    previous = 1
    for obj in raw_spins:
        require(type(obj) is dict and obj.keys() == {'logical_site', 'left_dim', 'right_dim', 'tile', 'ranks_sha256'},
                'invalid physical spin fields')
        left = integer(obj['left_dim'], 1, MAX_LP64//2, 'left bond')
        right = integer(obj['right_dim'], 1, MAX_LP64//2, 'right bond')
        require(left == previous and left * right * 64 <= MAX_FILE, 'invalid physical spin shape/continuity')
        previous = right
        spins.append(Spin(integer(obj['logical_site'], 0, len(raw_spins)-1, 'physical site'), left, right,
                          integer(obj['tile'], 1, MAX_LP64, 'spin tile'), digest(obj['ranks_sha256'])))
    require(previous == 1, 'invalid right boundary')
    permutation(tuple(s.logical_site for s in spins), len(spins), 'physical order')
    return (rows, cols), tuple(order), chunk, tuple(spins), identities


def _index_bytes(count):
    return integer((count + (count + 127)//128)*32, 0, MAX_FILE, 'index span')


def _verified_pages(stream, offset, count, head):
    require(count or head == bytes(32), 'empty index has nonzero head')
    while count:
        page, last = divmod(count-1, PAGE_ENTRIES)
        take = last+1
        stream.seek(offset + page*PAGE_BYTES)
        size = 32 * (1 + take)
        raw = stream.read(size)
        require(len(raw) == size and hashlib.sha256(raw).digest() == head, 'artifact index page digest/length differs')
        head = raw[:32]
        require(page or head == bytes(32), 'invalid first index link')
        yield raw, take
        count -= take


def _heads(stream, offset, count, head):
    for raw, take in _verified_pages(stream, offset, count, head):
        for entry in range(take, 0, -1):
            yield raw[32*entry:32*(entry+1)]


def _owned(extent, tile, parts, coordinate):
    blocks, tail = divmod(extent, tile)
    cycles, extra = divmod(blocks, parts)
    return (cycles + (coordinate < extra)) * tile + (tail if coordinate == extra else 0)


def _verify_files(folder, grid, order, chunk, spins):
    ranks = len(order)
    slots = array('Q', [0]) * ranks
    for slot, rank in enumerate(order):
        slots[rank] = slot
    data_at = array('Q', [0]) * ranks
    index_at = array('Q', [0]) * ranks
    head_span = _index_bytes(ranks)
    top_size = integer(head_span * len(spins), 0, MAX_FILE, 'rank index length')
    with folder.reader('ranks.idx') as (top, length):
        require(length == top_size, 'rank index length differs')
        for i, spin in enumerate(spins):
            heads = _heads(top, i*head_span, ranks, bytes.fromhex(spin.ranks_sha256))
            for rank, head in zip(range(ranks-1, -1, -1), heads):
                pr, pc = divmod(slots[rank], grid[1])
                count = (_owned(spin.right_dim*2, spin.tile, grid[0], pr) *
                         _owned(spin.left_dim*2, spin.tile, grid[1], pc))
                chunks = (count + chunk - 1)//chunk
                next_index = integer(index_at[rank]+_index_bytes(chunks), 0, MAX_FILE, 'shard index length')
                data_at[rank] = integer(data_at[rank]+count*16, 0, MAX_FILE, 'shard payload length')
                final = i+1 == len(spins)
                with folder.reader(f'rank-{rank}.idx') as (index, size):
                    require(next_index == size if final else next_index <= size, 'shard index length differs')
                    # Each chunk digest is authenticated in the page hash.
                    # Scientific payload verification is the native loader's responsibility.
                    for _ in _verified_pages(index, index_at[rank], chunks, head):
                        pass
                index_at[rank] = next_index
                if final:
                    require(folder.length(f'rank-{rank}.bin') == data_at[rank], 'shard payload length differs')
    return (integer(sum(data_at), 0, MAX_COUNTER, 'total payload bytes'),
            integer(sum(index_at)+top_size, 0, MAX_COUNTER, 'total index bytes'))


def inspect_payload(folder, root_sha256, *, limits, live_bytes=0):
    digest(root_sha256)
    integer(live_bytes, 0, MAX_FILE, 'metadata already live')
    limits.admit(FIXED_BYTES + live_bytes)
    require(bounded_read(folder, 'READY', 65) == (root_sha256+'\n').encode(), 'invalid physical READY')
    doc, wire_size = read_json(folder, 'root.json', root_sha256, limits, live_bytes=live_bytes)
    grid, order, chunk, spins, identities = _layout(doc, limits, wire_size, live_bytes)
    del doc
    data, index = _verify_files(folder, grid, order, chunk, spins)
    return PayloadMetadata(root_sha256, grid, order, chunk, spins, identities, data, index)

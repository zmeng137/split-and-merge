"""Frozen scientific input and exact commuting-layer causal cones."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'reports/sam-route-20step-20261113/single1024-science-plan.json'
CASES = {'z': [24], 'zz_vertical': [24, 25], 'zz_horizontal': [24, 31]}


def circuit():
    raw = SOURCE.read_bytes()
    doc = json.loads(raw)['compiled_schedule']
    ops = [o for o in doc['operations'] if o['step'] == 0 and o['kind'] in ('rx', 'zz')]
    if ops[0]['kind'] != 'rx' or ops[-1]['kind'] != 'rx':
        raise ValueError('expected symmetric RX/ZZ/RX step')
    angles = {o['angle'] for o in ops if o['kind'] == 'zz'}
    if len(angles) != 1:
        raise ValueError('expected one ZZ angle')
    edges = [tuple(e) for o in ops if o['kind'] == 'zz' for e in o['edges']]
    if len(edges) != 112 or len(set(tuple(sorted(e)) for e in edges)) != 112:
        raise ValueError('expected 112 distinct torus edges')
    return {'rows': 7, 'columns': 8, 'n': 56, 'rx_first_exponent': ops[0]['angle']/2,
            'rx_last_exponent': ops[-1]['angle']/2, 'zz_exponent': next(iter(angles)),
            'edges': edges, 'source_sha256': hashlib.sha256(raw).hexdigest()}


def reverse_step(mpo, support, config, rx_first, rx_last, zz, on_gate=None):
    # All ZZ commute. Gates with both endpoints outside support before this
    # ZZ layer commute with the current operator, including freshly created Zs.
    for site in sorted(support):
        mpo.one_site(site, rx_last)
    active_edges = [e for e in reversed(config['edges']) if set(e) & support]
    # Reordering commuting ZZ gates is exact. Short/local gates first reduces
    # canonical-centre travel without changing the physical unitary.
    active_edges.sort(key=lambda e: (min(e), max(e)))
    expanded = support | {s for edge in active_edges for s in edge}
    for index, edge in enumerate(active_edges):
        if on_gate:
            on_gate(index, len(active_edges), edge)
        mpo.two_site(*edge, zz)
    for site in sorted(expanded):
        mpo.one_site(site, rx_first)
    if mpo.order != list(range(config['n'])):
        raise ValueError('gate routing failed to restore site order')
    return expanded, len(active_edges)

#!/usr/bin/env python3
"""Render build/study/results.json (scripts/study.py) as markdown tables."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def mib(b):
    return f'{b / 2**20:,.0f}'


def sci(x):
    return '—' if x is None else ('0' if x == 0 else f'{x:.1e}')


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]
    return '\n'.join(out)


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'build/study/results.json'
    results = json.loads(path.read_text())
    by = lambda s: [r for r in results if r['section'] == s]
    parts = []
    torus = by('torus')
    if torus:
        parts.append('### Torus TFIM, dense split-and-merge (8 ranks, 8 steps, dt 0.1)\n\n' + table(
            ['lattice', 'spins', 'h', 'chi', 'max |err| vs exact', 'time s', 'peak RSS MiB (all ranks)',
             'peak RSS MiB / rank', 'exact sv time s'],
            [[f"{r['rows']}x{r['columns']}", r['spins'], r['h'], r['chi'],
              r.get('failure', sci(r.get('error'))), f"{r['seconds']:.1f}", mib(r['peak_rss_bytes']),
              mib(r['peak_rank_rss_bytes']), f"{r['exact_seconds']:.1f}"] for r in torus]))
    zn = by('zn')
    if zn:
        parts.append('### Torus TFIM, Z_n row-symmetric backend (8 ranks, 4 steps, dt 0.2)\n\n' + table(
            ['lattice', 'spins', 'chi', 'max |err| vs exact', 'partial-SVD splits', 'time s',
             'peak RSS MiB (all ranks)', 'peak RSS MiB / rank'],
            [[f"{r['rows']}x{r['columns']}", r['spins'], r['chi'], sci(r.get('error')),
              int(r['partial_svd_splits']), f"{r['seconds']:.1f}", mib(r['peak_rss_bytes']),
              mib(r['peak_rank_rss_bytes'])] for r in zn]))
    circuit = by('circuit')
    if circuit:
        key = next((k for k in circuit[0] if k.startswith('sz_error_vs_chi')), None)
        parts.append('### Random circuits (Sycamore-style RCS, fSim, 8 ranks)\n\n' + table(
            ['qubits', 'cycles', 'chi', 'estimated fidelity', f'max |<Sz> err| vs {key[13:] if key else "max chi"}',
             'truncations', 'time s', 'peak RSS MiB (all ranks)', 'peak RSS MiB / rank'],
            [[r['qubits'], r['cycles'], r['chi'], f"{r['estimated_fidelity']:.4f}", sci(r.get(key)),
              int(r['truncation_events']), f"{r['seconds']:.1f}", mib(r['peak_rss_bytes']),
              mib(r['peak_rank_rss_bytes'])] for r in circuit]))
    measure = by('measure')
    if measure:
        parts.append('### Born sampling from a saved MPS\n\n' + table(
            ['qubits', 'shots', 'time s', 'shots / s', 'peak RSS MiB (all ranks)'],
            [[r['qubits'], r['shots'], f"{r['seconds']:.1f}", f"{r['shots'] / r['seconds']:,.0f}",
              mib(r['peak_rss_bytes'])] for r in measure]))
    print('\n\n'.join(parts))


if __name__ == '__main__':
    main()

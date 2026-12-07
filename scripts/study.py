#!/usr/bin/env python3
"""Accuracy / performance / memory study over problem settings and sizes.

Runs the installed x86 product (build/x86-install, built by tests/check.py)
and the LingSheng-view sam.out for the Z_n backend. For every run it records
wall time and the peak resident memory summed over all SAM ranks (sampled
from /proc every 50 ms), and an accuracy measure:

  torus / zn   max |observable - exact| over steps (exact state vector,
               tests/reference/torus_exact.py) when the lattice fits in memory
  circuit      estimated truncation fidelity, and max |<Sz_i>| deviation
               from the highest-chi run of the same circuit
  measure      sampling throughput

Usage: python3 scripts/study.py [--section torus|zn|circuit|measure ...] [--out DIR]
Writes DIR/results.json (one record per run).
"""
import argparse
import copy
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
import e2e  # noqa: E402  (shared submit/ZN helpers)

TORUS = json.loads((e2e.CASES / 'torus-3x3.json').read_text())
CIRCUIT = json.loads((e2e.CASES / 'bench-circuit-21.json').read_text())
MEASURE = json.loads((e2e.CASES / 'measure-circuit-9site.json').read_text())


class PeakMemory:
    """Peak of the summed RSS of all processes running a SAM binary."""
    NAMES = (b'sam.out', b'sam-measure-bench', b'sam-qualify')  # basename prefixes

    def __init__(self):
        self.peak_total = self.peak_rank = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self):
        total = largest = 0
        for pid in os.listdir('/proc'):
            if not pid.isdigit():
                continue
            try:
                cmd = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')[0]
                if not cmd.rsplit(b'/', 1)[-1].startswith(self.NAMES):
                    continue
                for line in Path(f'/proc/{pid}/status').read_text().splitlines():
                    if line.startswith('VmRSS:'):
                        rss = int(line.split()[1]) * 1024
                        total += rss
                        largest = max(largest, rss)
            except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError):
                continue
        self.peak_total = max(self.peak_total, total)
        self.peak_rank = max(self.peak_rank, largest)

    def _run(self):
        while not self._stop.wait(0.05):
            self._sample()

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def timed(fn):
    with PeakMemory() as mem:
        start = time.monotonic()
        value = fn()
        seconds = time.monotonic() - start
    return value, seconds, mem.peak_total, mem.peak_rank


def exact_torus(spec, path):
    path.write_text(json.dumps(spec))
    start = time.monotonic()
    out = subprocess.run([sys.executable, str(ROOT / 'tests/reference/torus_exact.py'), str(path)],
                         capture_output=True, text=True, check=True, env=e2e.env()).stdout
    rows = {int(r['step']): {k: float(r[k]) for k in ('norm2', 'mz', 'mz2')}
            for r in csv.DictReader(io.StringIO(out))}
    return rows, time.monotonic() - start


def torus_spec(rows, columns, chi, h=-2.0, steps=8, dt=0.1, single=False):
    spec = copy.deepcopy(TORUS)
    spec['grid'] = {'rows': rows, 'columns': columns}
    spec['hamiltonian'] = {'J': -1.0, 'h': h}
    spec['evolution'] = {'dt': dt, 'steps': steps}
    spec['initial_state'] = {'kind': 'uniform_ry', 'theta': 0.6}
    spec['numerics'] = {'chi_max': chi, 'trunc_tol': 0.0}
    spec.pop('partitions', None)
    if single:
        spec['partitions'] = [{'name': n, 'columns': [[c + 1] for c in range(columns)]} for n in 'AB']
    else:
        spec['routing'] = {'mode': 'auto_pairs'}
    return spec


def error_vs(values, exact, prefix=''):
    return max(abs(values[f'{prefix}step{s}/{k}'] - exact[s][k])
               for s in exact for k in ('mz', 'mz2'))


def run_torus(out, results):
    exact_cache = {}
    cases = [(3, 3, chi, -2.0) for chi in (4, 16, 64)]
    cases += [(4, 4, chi, h) for chi in (4, 16, 64, 256) for h in (-2.0, -0.5)]
    cases += [(4, 5, chi, -2.0) for chi in (16, 64, 256)]
    cases += [(5, 5, chi, -2.0) for chi in (16, 64, 256)]
    for rows, columns, chi, h in cases:
        name = f'torus-{rows}x{columns}-chi{chi}-h{h}'
        spec = torus_spec(rows, columns, chi, h)
        params = out / 'inputs' / (name + '.json')
        params.parent.mkdir(parents=True, exist_ok=True)
        params.write_text(json.dumps(spec))
        key = (rows, columns, h)
        if key not in exact_cache:
            exact_cache[key] = exact_torus(dict(spec, numerics={'chi_max': 1, 'trunc_tol': 0.0}),
                                           out / 'inputs' / f'exact-{rows}x{columns}-h{h}.json')
        exact, exact_seconds = exact_cache[key]
        try:
            (attempt, _), seconds, mem, rank_mem = timed(lambda: e2e.submit(params, out / 'runs' / name))
            values = e2e.torus_science(attempt)
            record = dict(error=error_vs(values, exact), final_mz=values[f'step{max(exact)}/mz'],
                          norm2=values[f'step{max(exact)}/norm2'])
        except Exception as error:  # record failures (e.g. admission) instead of aborting
            seconds, mem, rank_mem, record = 0.0, 0, 0, dict(failure=str(error).splitlines()[-1][:200])
        results.append(dict(section='torus', name=name, spins=rows * columns, rows=rows, columns=columns,
                            chi=chi, h=h, steps=spec['evolution']['steps'], ranks=8, seconds=seconds,
                            peak_rss_bytes=mem, peak_rank_rss_bytes=rank_mem,
                            exact_seconds=exact_seconds, exact_final_mz=exact[max(exact)]['mz'], **record))
        print(json.dumps(results[-1]), flush=True)


def run_zn(out, results):
    cases = [(3, 4, chi) for chi in (4, 16, 64)]
    cases += [(5, 4, chi) for chi in (16, 64, 256)]
    cases += [(4, 6, chi) for chi in (16, 64, 256)]  # single-column Z_n programs need even columns
    cases += [(5, 6, chi) for chi in (64, 256)]
    exact_cache = {}
    for rows, columns, chi in cases:
        name = f'zn-{rows}x{columns}-chi{chi}'
        spec = torus_spec(rows, columns, chi, single=True, steps=4, dt=0.2)
        params = out / 'inputs' / (name + '.json')
        params.parent.mkdir(parents=True, exist_ok=True)
        params.write_text(json.dumps(spec))
        attempt = e2e.compiled_program(params, out / 'runs' / name)
        values, seconds, mem, rank_mem = timed(lambda: e2e.zn_science(
            attempt, out / 'runs' / (name + '-zn'), ranks=8, grid=(2, 4), tile=32))
        record = dict(partial_svd_splits=values['zn/partial_svd_splits'],
                      final_mz=values['zn/step4/mz'], norm2=values['zn/step4/norm2'])
        if rows * columns <= 25:
            key = (rows, columns)
            if key not in exact_cache:
                exact_cache[key] = exact_torus(spec, out / 'inputs' / f'exact-zn-{rows}x{columns}.json')
            exact, exact_seconds = exact_cache[key]
            record.update(error=error_vs(values, exact, 'zn/'), exact_seconds=exact_seconds)
        results.append(dict(section='zn', name=name, spins=rows * columns, rows=rows, columns=columns,
                            chi=chi, steps=4, ranks=8, seconds=seconds, peak_rss_bytes=mem,
                            peak_rank_rss_bytes=rank_mem, **record))
        print(json.dumps(results[-1]), flush=True)


def circuit_job(height, width, cycles, chi, measure_sites):
    job = copy.deepcopy(CIRCUIT)
    job['job_id'] = f'study-{height}x{width}-c{cycles}-chi{chi}'
    job['experiment']['geometry'] = {'tall_column_height': height, 'width': width}
    job['experiment']['cycles'] = cycles
    job['experiment']['pattern_sequence'] = ('ABCD' * 8)[:cycles]
    job['experiment']['numerics'] = {'chi_max': chi, 'trunc_tol': 1e-12}
    job['execution'] = {'regroup_mode': 'parallel'}
    return job


def measure_request(attempt, state, sites, shots, observables=True):
    request = copy.deepcopy(MEASURE)
    request['source_attempt'] = str(attempt)
    request['deployment']['state'] = str(state)
    request['request']['site_ids'] = list(range(sites))
    request['request']['shots'] = shots
    request['request']['queries'] = ([{'kind': 'expectation', 'operators': [], 'label': 'NORM'}] +
        [{'kind': 'expectation', 'operators': [[i, 'Sz']], 'label': f'Sz({i})'} for i in range(sites)]
        if observables else [{'kind': 'expectation', 'operators': [], 'label': 'NORM'}])
    return request


def measure(attempt, root, sites, shots, observables=True):
    file = root.with_suffix('.json')
    file.write_text(json.dumps(measure_request(attempt, root, sites, shots, observables)))
    m_attempt, _ = e2e.submit(file, root)
    values, samples = e2e.measurement_science(m_attempt)
    return values, samples


def qubit_count(attempt):
    return json.loads((attempt / 'result/stage6/circuit_ir_v2.json').read_text())['num_sites']


def run_circuit(out, results):
    shapes = [(2, 6, 8), (3, 6, 10), (4, 6, 12)]  # (tall column height, width, cycles)
    chis = (4, 16, 64, 256)
    for height, width, cycles in shapes:
        sz = {}
        for chi in chis:
            job = circuit_job(height, width, cycles, chi, None)
            name = job['job_id']
            params = out / 'inputs' / (name + '.json')
            params.parent.mkdir(parents=True, exist_ok=True)
            params.write_text(json.dumps(job))
            (attempt, _), seconds, mem, rank_mem = timed(lambda: e2e.submit(params, out / 'runs' / name))
            science = e2e.circuit_science(attempt)
            qubits = qubit_count(attempt)
            values, _ = measure(attempt, out / 'runs' / (name + '-measure'), qubits, 0)
            sz[chi] = {k: v for k, v in values.items() if k.startswith('measure/Sz(') and k.endswith('value[0]')}
            results.append(dict(section='circuit', name=name, qubits=qubits, height=height, width=width,
                                cycles=cycles, chi=chi, ranks=8, seconds=seconds, peak_rss_bytes=mem,
                                peak_rank_rss_bytes=rank_mem,
                                estimated_fidelity=science['truncation//estimated_truncation_fidelity'],
                                truncation_events=science['truncation//event_count']))
            print(json.dumps(results[-1]), flush=True)
        best = sz[max(chis)]
        for record in results[-len(chis):]:
            record['sz_error_vs_chi%d' % max(chis)] = max(abs(sz[record['chi']][k] - best[k]) for k in best)


def run_measure(out, results):
    job = circuit_job(4, 6, 12, 64, None)
    name = 'measure-source'
    params = out / 'inputs' / (name + '.json')
    params.parent.mkdir(parents=True, exist_ok=True)
    params.write_text(json.dumps(job))
    attempt, _ = e2e.submit(params, out / 'runs' / name)
    qubits = qubit_count(attempt)
    for shots in (100, 1000, 10000, 100000):
        root = out / 'runs' / f'measure-shots{shots}'
        (values, samples), seconds, mem, rank_mem = timed(lambda: measure(attempt, root, qubits, shots, False))
        results.append(dict(section='measure', name=f'sample-{qubits}q-chi64-shots{shots}', qubits=qubits,
                            shots=shots, samples=len(samples), seconds=seconds, peak_rss_bytes=mem,
                            peak_rank_rss_bytes=rank_mem, norm=values.get('measure/NORM/value[0]')))
        print(json.dumps(results[-1]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--section', action='append', choices=('torus', 'zn', 'circuit', 'measure'))
    parser.add_argument('--out', type=Path, default=ROOT / 'build/study')
    args = parser.parse_args()
    sections = args.section or ['torus', 'zn', 'circuit', 'measure']
    args.out.mkdir(parents=True, exist_ok=True)
    store = args.out / 'results.json'
    results = json.loads(store.read_text()) if store.exists() else []
    for section in sections:
        results = [r for r in results if r['section'] != section]
        shutil.rmtree(args.out / 'runs', ignore_errors=True)
        {'torus': run_torus, 'zn': run_zn, 'circuit': run_circuit, 'measure': run_measure}[section](
            args.out, results)
        store.write_text(json.dumps(results, indent=1) + '\n')


if __name__ == '__main__':
    main()

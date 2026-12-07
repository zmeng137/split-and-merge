#!/usr/bin/env python3
"""End-to-end correctness and benchmark runs on the x86 backend (8 MPI ranks).

Every case runs the installed `sam-submit --cluster local` exactly as a user
would. Three kinds of evidence are produced:

  reference   Independent truth. Torus results (dense path and the Z_n
              row-symmetric zn-swap-run backend) are compared with an exact
              state-vector simulation (tests/reference/torus_exact.py); the
              parallel and serial circuit implementations must agree on an
              untruncated state. These checks never use stored outputs.
  golden      Regression. All scientific numbers (observables, norms,
              truncation weights, measurement values, Born samples) must match
              tests/golden/e2e/expected.json within ATOL + RTOL*|expected|.
  benchmark   Wall-clock seconds per case, compared with
              tests/golden/e2e/benchmark-baseline.json; reported, not gating.

Usage: python3 tests/e2e.py [--update-golden] [--update-benchmark] [--only NAME]
"""
import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / 'examples'           # inputs: examples/<workload>/*.json
GOLDEN = ROOT / 'tests' / 'golden' / 'e2e'
EXPECTED = GOLDEN / 'expected.json'
BASELINE = GOLDEN / 'benchmark-baseline.json'
BUILD = ROOT / 'build'
INSTALL = BUILD / 'x86-install'
RUNS = BUILD / 'e2e-runs'
ATOL, RTOL = 1e-10, 1e-9
REFERENCE_ATOL = 1e-11
MEASURE = CASES / 'measurement/measure-circuit-9site.json'

# name -> (input file, kind, also measure the saved MPS)
SCIENCE = {
    'circuit-parallel-chi4': ('circuit/circuit-parallel-chi4.json', 'circuit', True),
    'circuit-serial-chi4': ('circuit/circuit-serial-chi4.json', 'circuit', True),
    'circuit-parallel-exact': ('circuit/circuit-parallel-exact.json', 'circuit', True),
    'circuit-serial-exact': ('circuit/circuit-serial-exact.json', 'circuit', True),
    'qasm-8': ('circuit/qasm.json', 'circuit', False),
    'torus-3x3': ('torus/torus-3x3.json', 'torus', False),
    'torus-4x3-auto': ('torus/torus-4x3-auto.json', 'torus', False),
    'torus-3x4-zn': ('torus/torus-3x4-zn.json', 'torus-zn', False),
    'torus-3x4-zn-chi4': ('torus/torus-3x4-zn-chi4.json', 'torus-zn', False),
    # Sector ranks >= 512: exercises the default adaptive partial SVD. The dense
    # path refuses this size at preflight, after it has written program.json.
    # Golden values come from the complete backend (SAM_ZN_PARTIAL_SVD=0).
    'zn-5x6-partial': ('torus/zn-5x6-partial.json', 'zn-only', False),
}
ZN_BINARY = BUILD / 'product/sam.out'  # generic MPI product build (zn-swap-run)
ZN_RANKS = 4
BENCHMARK = {
    'bench-torus-5x5': ('benchmark/bench-torus-5x5.json', 'torus', False),
    'bench-circuit-21': ('benchmark/bench-circuit-21.json', 'circuit', False),
}


def env():
    memory = os.environ.get('SAM_X86_MEMORY_BYTES', str(32 << 30))
    return dict(os.environ, SAM_X86_MEMORY_BYTES=memory)


def sh(*command, env_extra=None, **kwargs):
    result = subprocess.run([str(c) for c in command], capture_output=True, text=True,
                            env=dict(env(), **(env_extra or {})), **kwargs)
    if result.returncode:
        raise RuntimeError(f'{" ".join(map(str, command))} exited {result.returncode}\n'
                           f'{result.stdout[-2000:]}{result.stderr[-2000:]}')
    return result.stdout


def install():
    if INSTALL.exists():  # qualification refuses an already-qualified prefix
        shutil.rmtree(INSTALL)
    e = dict(env(), PYTHONPATH=str(ROOT / 'python'))
    result = subprocess.run([sys.executable, '-B', '-m', 'sam_x86.install',
                             '--circuit', str(BUILD / 'x86/sam.out'),
                             '--measurement', str(BUILD / 'x86/sam-measure-bench.out'),
                             '--qualifier', str(BUILD / 'x86/sam-qualify.out'),
                             '--build-receipt', str(BUILD / 'x86/build-receipt.json'),
                             '--prefix', str(INSTALL)], cwd=ROOT, env=e,
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError('x86 install qualification failed\n' + result.stdout[-2000:]
                           + result.stderr[-2000:])


def submit(params, root):
    root.mkdir(parents=True, exist_ok=True)
    out = sh(INSTALL / 'bin/sam-submit', '--cluster', 'local', '--params', params,
             '--state-root', root, '--foreground')
    attempt = Path([l for l in out.splitlines() if l.startswith('Attempt: ')][-1][9:])
    status = json.loads((attempt / 'status.json').read_text())
    if status['status'] != 'COMPLETE':
        raise RuntimeError(f'{params}: {status}')
    return attempt, status['elapsed_seconds']


def numbers(value, prefix=''):
    """Flatten every numeric leaf of a JSON value into {path: float}."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            out.update(numbers(item, f'{prefix}/{key}'))
        return out
    if isinstance(value, list):
        out = {}
        for index, item in enumerate(value):
            out.update(numbers(item, f'{prefix}[{index}]'))
        return out
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {prefix: float(value)}
    return {}


def circuit_science(attempt):
    stage6 = attempt / 'result/stage6'
    norm = json.loads((stage6 / 'norm_evidence.json').read_text())['evidence']
    journal = json.loads((stage6 / 'truncation_journal.json').read_text())
    return {'norm2_before_normalization': norm['measured_pre_normalization_norm2'],
            'normalization_scale': norm['scale'],
            **{'truncation/' + k: v for k, v in numbers(journal['overall_summary']).items()}}


def measurement_science(attempt):
    result = json.loads((attempt / 'result.json').read_text())
    values = {}
    for entry in result['measurements']:
        label = entry['query'].get('label') or json.dumps(entry['query'], sort_keys=True)
        for key, number in numbers({k: v for k, v in entry.items() if k != 'query'}).items():
            values[f'measure/{label}{key}'] = number
    samples = []
    for output in result['sample_outputs']:
        samples += (attempt / 'measurements' / output['sample_file']).read_text().split()
    return values, samples


def torus_science(attempt):
    rows = list(csv.DictReader((attempt / 'result/measurements.csv').open()))
    return {f'step{r["step"]}/{k}': float(r[k]) for r in rows for k in ('norm2', 'mz', 'mz2')}


def zn_science(attempt, root, ranks=ZN_RANKS, grid=(2, 2), tile=4, environment=None):
    """Run the Z_n backend on the program the dense Torus run compiled."""
    program = attempt / 'result/program.json'
    budget = (4 << 30) if ranks > ZN_RANKS else (1 << 30)
    config = dict(schema='sam.zn_swap_run.v1', program_path=str(program),
                  program_sha256=hashlib.sha256(program.read_bytes()).hexdigest(),
                  output_root=str(root / 'output'), grid=list(grid), rank_order=list(range(ranks)),
                  tile=tile, threads=1, thread_api='openblas', tensor_budget_bytes=budget,
                  workspace_budget_bytes=budget, total_budget_bytes=2 * budget,
                  factor_workspace_limit_bytes=budget, frame_elements=4096,
                  reflection_partners=False, measurement_max_team_ranks=1,
                  input_metadata_budget_bytes=1 << 26, callback_budget_bytes=1 << 24,
                  source_commit='0' * 40, source_sha256='0' * 64)
    root.mkdir(parents=True)
    (root / 'config.json').write_text(json.dumps(config))
    extra = [a for k, v in (environment or {}).items() for a in ('-x', f'{k}={v}')]
    sh('mpirun', '--oversubscribe', '-np', ranks, *extra, ZN_BINARY, 'zn-swap-run',
       '--config', root / 'config.json', env_extra=environment)
    values = {}
    for line in (root / 'output/moments.jsonl').read_text().splitlines():
        row = json.loads(line)
        values.update({f'zn/step{row["step"]}/{k}': float(row[k]) for k in ('norm2', 'mz', 'mz2')})
    splits = [json.loads(line) for line in (root / 'output/rank-000000/splits.jsonl').read_text().splitlines()]
    values['zn/partial_svd_splits'] = float(sum(s['partial_svd_used'] for s in splits))
    return values


def compiled_program(params, root):
    """Attempt whose result/program.json holds the compiled swap program, even
    when the dense path refuses the size after writing it."""
    root.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([str(INSTALL / 'bin/sam-submit'), '--cluster', 'local', '--params', str(params),
                             '--state-root', str(root), '--foreground'], capture_output=True, text=True, env=env())
    attempt = Path([l for l in result.stdout.splitlines() if l.startswith('Attempt: ')][-1][9:])
    if not (attempt / 'result/program.json').is_file():
        raise RuntimeError(f'{params}: no compiled program\n{result.stdout[-2000:]}{result.stderr[-2000:]}')
    return attempt


def run_case(name, spec):
    source, kind, measure = spec
    params = Path(source) if Path(source).is_absolute() else CASES / source
    if kind == 'zn-only':
        import time
        attempt = compiled_program(params, RUNS / name)
        start = time.monotonic()
        values = zn_science(attempt, RUNS / (name + '-zn'), ranks=8, grid=(2, 4), tile=32)
        return {'seconds': time.monotonic() - start, 'attempt': str(attempt), 'samples': [],
                'values': values}
    attempt, seconds = submit(params, RUNS / name)
    result = {'seconds': seconds, 'attempt': str(attempt), 'samples': []}
    if kind.startswith('torus'):
        result['values'] = torus_science(attempt)
        if kind == 'torus-zn':
            result['values'].update(zn_science(attempt, RUNS / (name + '-zn')))
    else:
        result['values'] = circuit_science(attempt)
        if measure:
            request = json.loads(MEASURE.read_text())
            request['source_attempt'] = str(attempt)
            request['deployment']['state'] = str(RUNS / (name + '-measure'))
            file = RUNS / (name + '-measure.json')
            file.write_text(json.dumps(request))
            m_attempt, m_seconds = submit(file, RUNS / (name + '-measure'))
            values, samples = measurement_science(m_attempt)
            result['values'].update(values)
            result['samples'] = samples
            result['measure_seconds'] = m_seconds
    return result


def close(a, b, atol, rtol=0.0):
    return abs(a - b) <= atol + rtol * abs(b)


def reference_checks(results):
    failures = []
    for name in ('torus-3x3', 'torus-4x3-auto', 'torus-3x4-zn'):
        if name not in results:
            continue
        exact = subprocess.run([sys.executable, str(ROOT / 'tests/reference/torus_exact.py'),
                                str(CASES / SCIENCE[name][0])], capture_output=True, text=True,
                               check=True, env=env()).stdout
        for row in csv.DictReader(io.StringIO(exact)):
            for prefix in ('', 'zn/'):
                for key in ('norm2', 'mz', 'mz2'):
                    got = results[name]['values'].get(f'{prefix}step{row["step"]}/{key}')
                    if got is None and prefix:
                        continue
                    if not close(got, float(row[key]), REFERENCE_ATOL):
                        failures.append(f'{name} {prefix}step {row["step"]} {key}: '
                                        f'sam={got!r} exact={row[key]}')
    a, b = results.get('circuit-parallel-exact'), results.get('circuit-serial-exact')
    if a and b:
        for key, value in a['values'].items():
            if key.startswith('measure/') and not close(value, b['values'][key], REFERENCE_ATOL):
                failures.append(f'parallel/serial disagree on {key}: {value!r} vs {b["values"][key]!r}')
        for key, value in a['values'].items():
            if key.startswith('measure/NORM/value[0]') and not close(value, 1.0, REFERENCE_ATOL):
                failures.append(f'{key} = {value}')
    return failures


def golden_checks(results, expected):
    failures = []
    for name, result in results.items():
        if name not in expected:
            failures.append(f'{name}: no golden output (run --update-golden)')
            continue
        want = expected[name]
        if set(want['values']) != set(result['values']):
            failures.append(f'{name}: output keys changed: '
                            f'{sorted(set(want["values"]) ^ set(result["values"]))[:6]}')
        for key in set(want['values']) & set(result['values']):
            if not close(result['values'][key], want['values'][key], ATOL, RTOL):
                failures.append(f'{name} {key}: {result["values"][key]!r} != {want["values"][key]!r}')
        if want.get('samples', []) != result['samples']:
            diff = sum(x != y for x, y in zip(want.get('samples', []), result['samples']))
            failures.append(f'{name}: Born samples differ ({diff} of {len(result["samples"])})')
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--update-golden', action='store_true')
    parser.add_argument('--update-benchmark', action='store_true')
    parser.add_argument('--no-benchmark', action='store_true')
    parser.add_argument('--only')
    args = parser.parse_args()
    if not shutil.which('mpirun'):
        print('SKIP e2e: mpirun not found')
        return 0
    install()
    if RUNS.exists():
        shutil.rmtree(RUNS)
    cases = dict(SCIENCE)
    if not args.no_benchmark:
        cases.update(BENCHMARK)
    if args.only:
        cases = {k: v for k, v in cases.items() if k == args.only}
    results = {}
    for name, spec in cases.items():
        results[name] = run_case(name, spec)
        print(f'ran {name} in {results[name]["seconds"]:.2f}s', flush=True)
    failures = reference_checks(results)
    science = {k: v for k, v in results.items() if k in SCIENCE}
    if args.update_golden:
        stored = json.loads(EXPECTED.read_text()) if EXPECTED.exists() else {}
        stored.update({k: {'values': v['values'], 'samples': v['samples']} for k, v in science.items()})
        EXPECTED.write_text(json.dumps(stored, indent=1, sort_keys=True) + '\n')
    else:
        failures += golden_checks(science, json.loads(EXPECTED.read_text()) if EXPECTED.exists() else {})
    timings = {k: v['seconds'] + v.get('measure_seconds', 0.0) for k, v in results.items()}
    baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    for name, seconds in timings.items():
        if name in baseline:
            ratio = seconds / baseline[name]
            flag = '  SLOWER' if ratio > 1.25 else ''
            print(f'benchmark {name}: {seconds:.2f}s (baseline {baseline[name]:.2f}s, x{ratio:.2f}){flag}')
    if args.update_benchmark:
        baseline.update(timings)
        BASELINE.write_text(json.dumps(baseline, indent=1, sort_keys=True) + '\n')
    for failure in failures[:40]:
        print('FAIL ' + failure)
    checked = sum(len(v['values']) + len(v['samples']) for v in science.values())
    print(f'{"FAIL" if failures else "PASS"}: {len(results)} cases, {checked} checked outputs, '
          f'{len(failures)} failures')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())

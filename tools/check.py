#!/usr/bin/env python3
"""Single entry point for SAM correctness checks.

Tiers
  portable  No MPI/ScaLAPACK needed: manifest, Python unit tests, standalone
            C++ controls and golden outputs of the deterministic planners.
  native    Needs mpicxx, ScaLAPACK and OpenBLAS: the CI production builds, the
            x86 install qualification (dense-reference numerical checks) and
            tools/e2e.py (end-to-end runs vs exact references, golden scientific
            outputs and benchmark timings).

Golden outputs pin planner results so that refactoring cannot silently change
them. Regenerate only for an intended behaviour change:
    python3 tools/check.py --update-golden
"""
import argparse
import difflib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / 'tools' / 'golden'
PY = [sys.executable, '-B']
STRICT = ['-std=c++17', '-O2', '-Wall', '-Wextra', '-Wpedantic', '-Werror']
CIRCUIT = 'build/circuit-source'

# (golden file, command) pairs; every command must be deterministic.
GOLDEN_CASES = [
    ('zn-resource-plan.example.json',
     ['common/build/zn-resource/zn-resource-plan'], 'common/tools/zn_resource_request.example.json'),
    *[(f'sam-resources.chi{chi}.json',
       [*PY, 'circuit/tools/sam_resources.py', '--chi', str(chi)], None)
      for chi in (64, 128, 256, 300, 512, 1024, 2048, 4096)],
    *[(f'sam-resources.core{core}.json',
       [*PY, 'circuit/tools/sam_resources.py', '--core-dimension', str(core)], None)
      for core in (4096, 8192, 16384)],
]


def sh(*command, cwd=ROOT, env=None, stdin=None):
    full = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', **(env or {}))
    with open(ROOT / stdin) if stdin else open(os.devnull) as source:
        return subprocess.run(command, cwd=cwd, env=full, stdin=source,
                              capture_output=True, text=True)


def run(*command, **kwargs):
    result = sh(*command, **kwargs)
    if result.returncode:
        raise RuntimeError(f'{" ".join(map(str, command))} exited {result.returncode}\n'
                           f'{result.stdout[-3000:]}{result.stderr[-3000:]}')
    return result.stdout


def unittest(start, pattern, env=None):
    return run(*PY, '-m', 'unittest', 'discover', '-s', start, '-p', pattern, env=env)


def compile_and_run(name, sources, flags=()):
    with tempfile.TemporaryDirectory(prefix='sam-check-') as tmp:
        exe = Path(tmp) / name
        run('g++', *STRICT, *flags, *sources, '-o', str(exe))
        return run(str(exe))


def check_manifest():
    return run(*PY, 'tools/update_source_manifest.py')


def check_assembly():
    run(*PY, 'source_tree.py', 'circuit')
    run(*PY, 'source_tree.py', 'measurement')
    return 'assembled circuit and measurement views'


def check_cxx_ci_tests():
    out = [compile_and_run('frontend-factor-stage', [
        'circuit/tools/frontend_factor_stage_test.cc'],
        [f'-I{CIRCUIT}', f'-I{CIRCUIT}/sam', '-isystem', f'{CIRCUIT}/third_party'])]
    out.append(compile_and_run('sha256', ['common/tests/sha256_test.cc',
                                          'common/sam/contracts/sha256.cc'], ['-Icommon/sam']))
    for test in ('circuit/tools/sam_z7_kernel_bench/effort_policy_test.cc',
                 'circuit/tools/sam_z7_kernel_bench/reconstruction_check_test.cc',
                 'circuit/tools/sam_z7_kernel_bench/tolerance_policy_test.cc'):
        out.append(compile_and_run(Path(test).stem, [test], [f'-I{CIRCUIT}/sam']))
    return ''.join(out)


def check_zn_symmetry():
    with tempfile.TemporaryDirectory(prefix='sam-check-zn-') as tmp:
        return run(*PY, 'common/tests/zn/run_portable.py', '--build-dir', str(Path(tmp) / 'b'))


def golden_outputs(update):
    run('make', '-s', '-C', 'common', 'zn-resource-plan')
    GOLDEN.mkdir(exist_ok=True)
    failures = []
    for name, command, stdin in GOLDEN_CASES:
        actual = run(*command, stdin=stdin)
        path = GOLDEN / name
        if update or not path.exists():
            path.write_text(actual)
        elif path.read_text() != actual:
            diff = difflib.unified_diff(path.read_text().splitlines(), actual.splitlines(),
                                        'golden/' + name, 'actual', lineterm='', n=2)
            failures.append('\n'.join(list(diff)[:40]))
    if failures:
        raise RuntimeError('golden output changed:\n' + '\n\n'.join(failures))
    return f'{len(GOLDEN_CASES)} golden planner outputs match'


PORTABLE = [
    ('source manifest and hashes', check_manifest),
    ('source assembly', check_assembly),
    ('serial/large-chi resource policy tests',
     lambda: unittest('circuit/tools', 'test_sam*resources.py')),
    ('Pauli propagation step tests',
     lambda: unittest('pauli_propagation/tests', 'test_matched_steps.py')),
    ('frontend progress tests',
     lambda: run(*PY, f'{CIRCUIT}/tools/test_frontend_progress.py',
                 env={'PYTHONPATH': f'{CIRCUIT}/tools'})),
    ('portable ZN numerical controls',
     lambda: run(*PY, 'circuit/tools/sam_zn_validation/portable.py',
                 '--jobs', str(min(16, os.cpu_count() or 1)))),
    ('Z7 basis/layout/truncation checks', check_zn_symmetry),
    ('standalone C++ CI tests', check_cxx_ci_tests),
    ('resource launch contract',
     lambda: (run('make', '-s', '-C', 'common', 'zn-resource-plan'),
              unittest('circuit/tools/sam_zn_validation', 'test_resource_launch.py'))[1]),
    ('sam_auto CLI loads',
     lambda: run(*PY, '-m', 'sam_auto', '--help', env={'PYTHONPATH': f'{CIRCUIT}/tools'})),
    ('shell script syntax', lambda: [run('bash', '-n', str(s)) for view in
                                     ('build/circuit-source', 'build/measurement-source')
                                     for s in sorted((ROOT / view).rglob('*.sh'))] and 'ok'),
]

CI_PRODUCT_FLAGS = (
    '-std=c++17 -O0 -fno-fast-math -ffp-contract=off -I. -Isam -isystem third_party '
    '-DSAM_LOCAL_MATH_BACKEND_SYSTEM=1 -DOMPI_SKIP_MPICXX=1 -DSAM_JOB_ENTRY_NO_MAIN=1 '
    ' '
    '-DSAM_CHECKPOINT_OPENSSL=1 -DSAM_MEASUREMENT_SCALAPACK_ENABLED=1 '
    '-Wall -Wextra -Wpedantic -Werror -fopenmp')


def head():
    return run('git', 'rev-parse', 'HEAD').strip()


def native_circuit_build():
    jobs = str(os.cpu_count() or 2)
    run('make', '-C', CIRCUIT, '-f', 'Makefile', '-f', 'sam_lingsheng/validation/site.mk',
        '-f', 'sam_lingsheng/validation/telemetry.mk', '-j' + jobs,
        'sam-lingsheng-validation-binaries', f'SAM_LINGSHENG_SOURCE_COMMIT={head()}',
        f'SAM_LINGSHENG_PRODUCT_FLAGS={CI_PRODUCT_FLAGS}',
        'SAM_PRODUCT_LOCAL_MATH_LDLIBS=-llapacke -lopenblas',
        'SAM_GENERIC_MPI_PRODUCT_LDLIBS=-lscalapack-openmpi -lopenblas')
    return run(f'{CIRCUIT}/sam.out', 'build-identity')


def native_measurement_build():
    return run('make', '-C', 'build/measurement-source', '-f', 'tools/sam_measure_bench/build.mk',
               '-j' + str(os.cpu_count() or 2), 'all')


def native_pauli_propagation_build():
    """Opt-in Pauli/MPO programs: assemble their source view and build all targets."""
    shutil.rmtree(ROOT / 'build/pauli-propagation', ignore_errors=True)  # assembly is append-only
    run(*PY, 'pauli_propagation/assemble.py')
    return run(*PY, 'pauli_propagation/build.py', 'build/pauli-propagation',
               '--workers', str(min(32, len(os.sched_getaffinity(0)))))


def native_x86_build_and_qualify():
    run('sh', 'build_x86.sh', env={'SAM_X86_BUILD_JOBS': str(os.cpu_count() or 2),
                                   'SAM_X86_SOURCE_COMMIT': head()})
    with tempfile.TemporaryDirectory(prefix='sam-x86-install-') as prefix:
        return run(*PY, '-m', 'sam_x86.install',
                   '--circuit', 'build/x86-circuit-source/sam.out',
                   '--measurement', 'build/x86-measurement-bin/sam-measure-bench.out',
                   '--qualifier', 'build/x86-circuit-source/sam-qualify.out',
                   '--build-receipt', 'build/x86-build-receipt.json', '--prefix', prefix,
                   env={'PYTHONPATH': 'build/x86-measurement-source/tools'})


LINGSHENG_MACROS = (
    '-DSAM_LOCAL_MATH_BACKEND_KML=1 -DSAM_LINGSHENG_SCALAPACK_ENABLED=1 -DSAM_PRODUCT_LINGSHENG_PROFILE=1 '
    '-DOMPI_SKIP_MPICXX=1 -DSAM_JOB_ENTRY_NO_MAIN=1 '
    ' -DSAM_CHECKPOINT_OPENSSL=1 -DSAM_MEASUREMENT_SCALAPACK_ENABLED=1')
ARCH_GUARD = 'requires an AArch64 compiler target'


def lingsheng_configuration_syntax():
    """Compile every Lingsheng product source under the real KML/Lingsheng macros.

    That configuration targets AArch64 + Huawei KML and cannot link here, but
    every translation unit must still parse; only the explicit AArch64 #error
    guard is tolerated. Catches code that is only live under those macros.
    """
    plan = run('make', '-n', '-C', CIRCUIT, '-f', 'Makefile', '-f', 'sam_lingsheng/validation/site.mk',
               '-f', 'sam_lingsheng/validation/telemetry.mk', 'sam-lingsheng-validation-binaries',
               f'SAM_LINGSHENG_SOURCE_COMMIT={head()}')
    sources = sorted(set(re.findall(r' -c (\S+\.cc)', plan)))
    flags = ['-std=c++17', '-fsyntax-only', '-fopenmp', '-I.', '-Isam', '-isystem', 'third_party',
             *LINGSHENG_MACROS.split(), f'-DSAM_SOURCE_COMMIT="{head()}"',
             '-Wall', '-Wextra', '-Werror']
    with ThreadPoolExecutor(os.cpu_count() or 2) as pool:
        results = list(pool.map(lambda src: (src, sh('mpicxx', *flags, src, cwd=ROOT / CIRCUIT)), sources))
    errors = [f'{src}: {r.stderr[-600:]}' for src, r in results
              if r.returncode and ARCH_GUARD not in r.stderr]
    if errors:
        raise RuntimeError('\n'.join(errors[:10]))
    return f'{len(sources)} sources parse under the Lingsheng/KML configuration'


NATIVE_TESTS = ('optimization-compatibility', 'sector-completion', 'local-threading',
                'layout-handoff', 'projected-core')


def native_test_programs():
    """Build the MPI-native test programs; run the ones that fit one host.

    Three need two physical nodes and local-threading needs the KML BLAS thread
    API, so here they are compile/link checks; projected-core runs on 4 ranks.
    """
    product = CI_PRODUCT_FLAGS.replace(' -Wall -Wextra -Wpedantic -Werror', '')
    for test in NATIVE_TESTS:
        run('make', '-C', CIRCUIT, '-f', 'Makefile', '-f', f'tools/sam_zn_validation/native-{test}.mk',
            '-j' + str(os.cpu_count() or 2), f'native-{test}', f'SAM_LINGSHENG_SOURCE_COMMIT={head()}',
            f'SAM_LINGSHENG_PRODUCT_FLAGS={product}',
            'SAM_PRODUCT_LOCAL_MATH_LDLIBS=-llapacke -lopenblas',
            'SAM_GENERIC_MPI_PRODUCT_LDLIBS=-lscalapack-openmpi -lopenblas')
    return run('mpirun', '--oversubscribe', '-np', '4',
               f'{CIRCUIT}/tmp/sam-lingsheng-product/sam-native-projected-core.out')


NATIVE = [
    ('Lingsheng/KML configuration syntax check', lingsheng_configuration_syntax),
    ('native MPI test programs', native_test_programs),
    ('production circuit build (CI flags)', native_circuit_build),
    ('standalone measurement build', native_measurement_build),
    ('Pauli propagation native build', native_pauli_propagation_build),
    ('x86 build + install qualification', native_x86_build_and_qualify),
    ('end-to-end correctness, golden outputs and benchmarks',
     lambda: run(*PY, 'tools/e2e.py')),
]


def use_dependency_prefix():
    """Expose a user-space MPI/OpenBLAS/ScaLAPACK prefix when none is installed."""
    prefix = Path(os.environ.get('SAM_DEPS', Path.home() / '.cache' / 'sam-deps'))
    if shutil.which('mpicxx') or not (prefix / 'bin' / 'mpicxx').exists():
        return
    def prepend(name, value):
        os.environ[name] = value + (os.pathsep + os.environ[name] if os.environ.get(name) else '')
    prepend('PATH', str(prefix / 'bin'))
    for name in ('LD_LIBRARY_PATH', 'LIBRARY_PATH'):
        prepend(name, str(prefix / 'lib'))
    prepend('CPATH', str(prefix / 'include'))
    if (prefix / 'python').is_dir():
        prepend('PYTHONPATH', str(prefix / 'python'))


def main():
    use_dependency_prefix()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tier', choices=('portable', 'native', 'all'), default='all')
    parser.add_argument('--update-golden', action='store_true')
    parser.add_argument('-v', '--verbose', action='store_true')
    args = parser.parse_args()
    checks = []
    if args.tier in ('portable', 'all'):
        checks += PORTABLE + [('golden planner outputs', lambda: golden_outputs(args.update_golden))]
    if args.tier in ('native', 'all'):
        if shutil.which('mpicxx'):
            checks += NATIVE
        else:
            print('SKIP native tier: mpicxx not found (install the CI toolchain)')
    failed = 0
    for name, check in checks:
        start = time.monotonic()
        try:
            output = check()
            status = 'PASS'
        except Exception as error:  # report every failure, keep going
            output, status = str(error), 'FAIL'
            failed += 1
        print(f'{status} {name} ({time.monotonic() - start:.1f}s)')
        if args.verbose or status == 'FAIL':
            print('    ' + str(output).strip().replace('\n', '\n    '))
    print(f'{len(checks) - failed}/{len(checks)} checks passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""Build the opt-in native propagation programs from an authenticated source view.

Adapted from the qualified Linux x86 incremental builder. No scheduler, science
run, control executable, credential lookup or remote command is executed here.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

FLAGS = ['-std=c++17', '-O3', '-fno-fast-math', '-ffp-contract=off',
         '-Wall', '-Wextra', '-Wpedantic', '-Werror', '-fopenmp',
         '-ffunction-sections', '-fdata-sections', '-DOMPI_SKIP_MPICXX=1',
         '-DSAM_LOCAL_MATH_BACKEND_SYSTEM=1', '-DSAM_LINGSHENG_SCALAPACK_ENABLED=1',
         '-DSAM_MEASUREMENT_SCALAPACK_ENABLED=1', '-DSAM_MPO_LIVE_PRODUCT=1',
         '-DSAM_JOB_ENTRY_NO_MAIN=1', '-DSAM_PRODUCT_RUNTIME_DISABLE_DENSE_VALIDATION=1',
         '-DSAM_PRODUCT_DISABLE_FACTOR_ARTIFACTS=1', '-DSAM_CHECKPOINT_OPENSSL=1']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')


def checked(root, files):
    for name, pin in files.items():
        path = root/name
        if root not in path.resolve().parents or not path.is_file() or sha(path) != pin:
            raise ValueError('source identity/path mismatch: '+name)


def plan(root, backend, libraries):
    authority = json.loads((root/'source-manifest.json').read_bytes())
    checked(root, authority['files'])
    manifest = json.loads((root/'core/canonical-source.json').read_bytes())
    checked(root/'core', manifest['files'])
    spec = json.loads((root/'build-spec.json').read_bytes())
    units = ['core/'+n for n in spec['core_units'] if n != 'sam/platform/scalapack_native_gemm.cc']
    units += ['overlay/'+u+'.cc' for u in dict.fromkeys(u for v in spec['targets'].values() for u in v)]
    if any(u not in authority['files'] for u in units):
        raise ValueError('unmanifested build unit')
    revision = authority['source_commit']
    if not re.fullmatch('[0-9a-f]{40}', revision):
        raise ValueError('invalid source commit')
    if backend == 'kml' and not libraries:
        raise ValueError('KML requires explicit qualified --library arguments')
    libs = libraries or ['-lscalapack-openmpi', '-lopenblas']
    flags = FLAGS+['-DSAM_SOURCE_COMMIT="'+revision+'"']
    if backend == 'openblas':
        flags += ['-DSAM_MPO_BLAS_OPENBLAS=1']
    return dict(units=units, targets=spec['targets'], flags=flags, libraries=libs,
                source_manifest_sha256=sha(root/'source-manifest.json'))


def build(args):
    root = args.root.resolve()
    recipe = plan(root, args.backend, args.library)
    if args.dry_run:
        print(json.dumps(dict(status='SOURCE_PLAN_VERIFIED', units=len(recipe['units']),
                             targets=list(recipe['targets']), backend=args.backend,
                             native_compile_performed=False), indent=2))
        return
    if os.name != 'posix':
        raise ValueError('native build requires the qualified Linux toolchain')
    allowed = sorted(os.sched_getaffinity(0))
    if not 1 <= args.workers <= len(allowed):
        raise ValueError('build parallelism exceeds the actual CPU affinity')
    compiler = shutil.which(args.compiler)
    if not compiler:
        raise ValueError('MPI compiler unavailable: '+args.compiler)
    out = root/'build'
    out.mkdir(exist_ok=True)
    started = time.monotonic()
    identity = dict(compiler_sha256=sha(compiler),
                    compiler_version=subprocess.check_output([compiler, '--version'], text=True))
    include = ['-I'+str(p) for p in (root/'overlay', root/'core', root/'core/sam', root/'core/third_party')]

    def compile_unit(name):
        obj = out/(name.replace('/', '__')+'.o')
        dep = obj.with_suffix('.d')
        receipt = obj.with_suffix('.json')
        argv = [compiler, *recipe['flags'], *include, '-MMD', '-MF', str(dep),
                '-c', str(root/name), '-o', str(obj)]
        current = dict(identity, argv=argv)
        if obj.exists() and receipt.exists():
            old = json.loads(receipt.read_bytes())
            if (old['identity'] == current and sha(obj) == old['sha256'] and
                    all(Path(p).is_file() and sha(p) == pin for p, pin in old['dependencies'].items())):
                return name, old
        begin = time.monotonic()
        with obj.with_suffix('.log').open('wb') as log:
            subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)
        # Same compiler depfile format as the qualified x86 build. GNU make
        # escapes spaces; preserve them instead of silently splitting a path.
        raw = dep.read_text().replace('\\\n', ' ').split(':', 1)[1]
        names = [v.replace('\\ ', ' ') for v in re.findall(r'(?:\\ |\S)+', raw)]
        result = dict(identity=current, sha256=sha(obj), path=str(obj),
                      dependencies={str(Path(p).resolve()): sha(p) for p in names},
                      seconds=time.monotonic()-begin)
        save(receipt, result)
        return name, result

    receipts = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(compile_unit, n) for n in recipe['units']]):
            name, value = future.result()
            receipts[name] = value
            save(out/'progress.json', dict(phase='compile', completed=len(receipts),
                 total=len(recipe['units']), last=name, seconds=time.monotonic()-started))
    archive = out/'libsam.a'
    temporary = out/'libsam.pending.a'
    if temporary.exists():
        raise ValueError('incomplete prior archive exists; inspect it before rebuilding')
    subprocess.run(['ar', 'rcs', str(temporary),
                    *[receipts[n]['path'] for n in recipe['units'] if n.startswith('core/')]], check=True)
    temporary.replace(archive)
    products = {}
    for target, units in recipe['targets'].items():
        binary = out/(target+'.out')
        argv = [compiler, '-fopenmp', '-Wl,--gc-sections', '-o', str(binary),
                *[receipts['overlay/'+u+'.cc']['path'] for u in units], str(archive),
                '-Wl,--no-as-needed', *recipe['libraries'], '-Wl,--as-needed', '-lcrypto', '-ldl', '-lpthread']
        with (out/(target+'.link.log')).open('wb') as log:
            subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)
        linkage = subprocess.check_output(['ldd', str(binary)], text=True)
        if 'not found' in linkage:
            raise ValueError('unresolved runtime library: '+target)
        products[target] = dict(path=str(binary), sha256=sha(binary), link=argv,
            libraries={str(Path(p).resolve()): sha(p) for p in re.findall(r'(/[^\s()]+)', linkage)})
    result = dict(status='BUILT_NOT_SCIENTIFIC_ACCEPTANCE', seconds=time.monotonic()-started,
                  binaries=products, backend=args.backend, allowed_cpus=allowed,
                  workers=args.workers, recipe=recipe, compiler=identity)
    save(out/'result.json', result)
    print(json.dumps(dict(status=result['status'], targets=list(products), seconds=result['seconds'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--compiler', default='mpicxx')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--backend', choices=('openblas', 'kml'), default='openblas')
    parser.add_argument('--library', action='append', help='repeat as --library=-lNAME for qualified math libraries')
    parser.add_argument('--dry-run', action='store_true')
    build(parser.parse_args())

"""Verify native9's complete linked closure and build only invalidated units."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import shlex
import shutil
import socket
import subprocess
import sys


HOME = '/home/share/fangtianyao'
NATIVE = Path(HOME + '/sam-measurement-fallback-1024-20261115/native9')
ORIGINAL = Path(HOME + '/sam-cutoff-repair-20261115-v25/attempts/build8-gap')
ORIGINAL_INSTALL = ORIGINAL / 'build/installation'
KIT = '/work_ssd/software/HPCKit/26.0.RC1'
MPI = KIT + '/hmpi/bisheng/release/hmpi'
MPICXX = MPI + '/bin/mpicxx'
COMPILER = KIT + '/compiler/bisheng/bin/clang++'
DRUN = '/opt/batch/agent/tools/drun'
BUILD_DIR = 'tmp/source-version-o3/'
MOMENTS = 'sam/platform/scalapack_zn_moments.cc'
MAIN = BUILD_DIR + 'sam_lingsheng/main.o'
PRODUCT_SHA = 'c68966ddde9f79e0cf0819a427f20fe9654ced4d7e3d4f8c870bafa52478e07b'
SCHEMA = 'sam.mpo-measurement.task9a.v1'
CAMPAIGN = HOME + '/sam-mpo-measurement-20261117'
NODES, RPN, CPUS_PER_SLOT, GIB_PER_SLOT, SECONDS = 2, 8, 4, 12, 3600
CPUS = RPN * CPUS_PER_SLOT
MIB = RPN * GIB_PER_SLOT * 1024
STRICT = {'-std=c++17', '-O3', '-fno-fast-math', '-ffp-contract=off', '-Werror', '-fopenmp'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
        return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, row):
    path = Path(path)
    temporary = path.with_name(path.name + '.pending')
    with temporary.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(row, stream, indent=2, allow_nan=False)
        stream.write('\n')
    temporary.replace(path)


def safe_relative(value):
    require(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.+/-]+', value) and
            all(part not in ('', '.', '..') for part in value.split('/')), 'unsafe path: ' + repr(value))
    return value


def pinned(path, expected):
    require(re.fullmatch(r'[0-9a-f]{64}', expected) and sha(path) == expected,
            'file identity differs: ' + str(path))


def payload(root, expected=None):
    manifest = root / 'authority.json'
    if expected is not None:
        pinned(manifest, expected)
    data = read(manifest)
    require(data['schema'] == SCHEMA and re.fullmatch(re.escape(CAMPAIGN) + r'/[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}',
                                                      data['remote']), 'wrong development identity')
    for name, digest in data['files'].items():
        path = root / safe_relative(name)
        require(path.resolve() == path and path.is_file(), 'payload member is missing or redirected: ' + name)
        pinned(path, digest)
    return data


def source_dependencies(raw, source_root, object_path, source, external):
    logical = raw.replace('\\\n', ' ').splitlines()
    target, sep, values = logical[0].partition(':') if logical else ('', '', '')
    root = PurePosixPath(source_root.as_posix())
    target_path = PurePosixPath(posixpath.normpath((root / target.strip()).as_posix()))
    names = values.split()
    require(sep and target_path == PurePosixPath(object_path.as_posix()) and names and
            all(line.strip() in {name + ':' for name in names} for line in logical[1:] if line.strip()),
            'invalid make dependency target or continuation: ' + str(object_path))
    dependencies = set()
    for name in names:
        path = PurePosixPath(posixpath.normpath((root / name).as_posix()))
        if path.is_relative_to(root):
            dependencies.add(safe_relative(path.relative_to(root).as_posix()))
        else:
            require(path.as_posix() in external, 'unverified external compiler dependency: ' + str(path))
    require(source in dependencies, 'compiled source missing from dependency file: ' + source)
    return dependencies


def install_overlay(root, donor, baseline, candidate):
    require(set(baseline) <= set(candidate), 'source deletion requires a new full build')
    install = root / 'installation'
    install.mkdir()
    for name, digest in sorted(candidate.items()):
        destination = install / safe_relative(name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if baseline.get(name) == digest:
            pinned(donor / name, digest)
            destination.symlink_to(donor / name)
        else:
            pinned(root / 'overlay' / name, digest)
            shutil.copyfile(root / 'overlay' / name, destination)
        pinned(destination, digest)
    return install


def recipes(text):
    compiles, links = {}, []
    for line in text.splitlines():
        if not line.startswith(MPICXX + ' '):
            continue
        argv = shlex.split(line)
        if '-c' not in argv:
            links.append(argv)
            continue
        at = argv.index('-c')
        name = safe_relative(argv[at + 1])
        flags = argv[1:at]
        require(name.endswith('.cc') and name not in compiles and
                argv[at + 2:] == ['-o', BUILD_DIR + name[:-3] + '.o'] and STRICT <= set(flags) and
                [flag for flag in flags if flag.startswith('-O')] == ['-O3'], 'unrecognized recipe: ' + name)
        compiles[name] = argv
    require(len(links) == 1 and len(compiles) == 245, 'missing or ambiguous native9 compile/link recipe')
    return compiles, links[0]


def verify_donor(auth):
    for path, digest in auth['donor_pins'].items():
        pinned(path, digest)
    baseline = read(NATIVE / 'candidate-source-manifest.json')['files']
    require(len(baseline) == 710 and baseline == auth['baseline'], 'native9 source manifest differs')
    for name, digest in baseline.items():
        pinned(NATIVE / 'installation' / safe_relative(name), digest)
    native_build = read(NATIVE / 'build.json')
    require(native_build['status'] == 'BUILT' and read(NATIVE / 'result.json')['status'] == 'PASS' and
            native_build['source_manifest_sha256'] == sha(NATIVE / 'candidate-source-manifest.json'),
            'native9 lacks completed build, source and qualification evidence')
    product = native_build['binaries']['product']
    require(product['path'] == str(NATIVE / 'product.out') and product['sha256'] == PRODUCT_SHA,
            'wrong frozen selected product')
    pinned(product['path'], PRODUCT_SHA)
    baseline_plan = read(NATIVE / 'build-plan.json')
    require(baseline_plan['donor_objects'] == native_build['donor_objects'], 'native9 object receipts disagree')
    compiles, donor_recipe = recipes((ORIGINAL / 'build-dry.log').read_text(encoding='utf-8'))
    command = list(donor_recipe)
    command[command.index('-o') + 1] = product['path']
    external = auth['external_headers']
    for name, digest in external.items():
        pinned(name, digest)
    qualified = native_build['reused_qualified_objects']
    require(set(qualified) <= set(compiles) and set(baseline_plan['affected']) == set(qualified),
            'unaccounted native9 production replacements')
    objects, examined = {}, set()
    for unit, recipe in compiles.items():
        relative = recipe[-1]
        item = qualified.get(unit)
        if item is None:
            obj = ORIGINAL_INSTALL / relative
            source_root = ORIGINAL_INSTALL
            digest = native_build['donor_objects'][relative]
            dep_hash = baseline_plan['dependency_sha256'][str(obj.with_suffix('.d'))]
        else:
            obj = Path(item['path'])
            source_root = Path(item['source_root'])
            digest, dep_hash = item['sha256'], item['dependency_sha256']
        dep = obj.with_suffix('.d')
        pinned(obj, digest)
        pinned(dep, dep_hash)
        names = source_dependencies(dep.read_text(encoding='utf-8'), source_root, obj, unit, set(external))
        for name in sorted(names):
            key = (source_root, name)
            require(name in baseline, 'donor dependency absent from selected source: ' + name)
            if key not in examined:
                pinned(source_root / name, baseline[name])
                examined.add(key)
        require(command.count(relative) == 1, 'object missing or duplicated in original link: ' + relative)
        command[command.index(relative)] = obj.as_posix()
        objects[unit] = dict(path=str(obj), sha256=digest, source_root=str(source_root),
                             dependency_path=str(dep), dependency_sha256=dep_hash, dependencies=sorted(names))
    require(command == product['link'], 'computed closure differs from exact native9 link')
    return compiles, command, objects


def verify_toolchain(auth, env):
    for path, digest in read(ORIGINAL / 'ab-toolchain-manifest.json')['files'].items():
        pinned(path, digest)
    library_manifest = read(ORIGINAL / 'runtime-libraries.json')['libraries']
    for row in library_manifest.values():
        pinned(row['path'], row['sha256'])
    wrapper = shlex.split(subprocess.check_output([MPICXX, '--showme:command'], env=env, text=True))
    require(len(wrapper) == 1 and shutil.which(wrapper[0], path=env['PATH']) is not None and
            Path(shutil.which(wrapper[0], path=env['PATH'])).resolve() == Path(COMPILER).resolve(),
            'MPI compiler wrapper did not select the pinned BiSheng executable')
    return library_manifest


def compile_command(recipe, source, target, include=(), defines=()):
    flags = [flag for flag in recipe[:recipe.index('-c')] if flag not in ('-MMD', '-MP')]
    return flags + list(include) + list(defines) + ['-MMD', '-MP', '-c', source, '-o', str(target)]


def run_recipes(root, tasks, env, placement):
    # The established Make recipe broker forwards all compiler/link commands;
    # only worker entry is overridden to enforce each verified four-core slot.
    sys.path.insert(0, str(root / 'broker-support'))
    import build_workers as scheduler
    job = os.environ['CCS_JOB_ID']
    node = scheduler.select_worker_node(placement, socket.gethostname().split('.')[0])
    directory = root / 'build-work'
    directory.mkdir()
    spool = directory / 'broker'
    placement_path = root / 'allocation.json'
    scheduler.worker_command = lambda host, script, work: [
        DRUN, '-N', str(RPN), '-nn', '1', '-rpn', str(RPN), '-nl', host,
        sys.executable, '-B', str(root / 'rank_entry.py'), 'worker', str(work),
        str(placement_path), sha(placement_path), str(script)]
    require(all(task['cwd'] == tasks[0]['cwd'] for task in tasks), 'mixed make recipe working directories')
    # A separate strict binary batch is later linked in the same broker lifetime.
    for task in tasks:
        require(scheduler.broker.compiler_recipe(['-c', shlex.join(task['argv'])], {MPICXX, COMPILER}),
                'compiled command cannot be delegated: ' + task['name'])
    makefile = directory / 'Makefile'
    targets = ['recipe-' + str(index) for index in range(len(tasks))]
    makefile.write_text('.PHONY: all ' + ' '.join(targets) + '\nall: ' + ' '.join(targets) + '\n' + ''.join(
        target + ':\n\t' + shlex.join(task['argv']).replace('$', '$$') + '\n'
        for target, task in zip(targets, tasks)), encoding='utf-8')
    os.environ.update(env)
    with scheduler.workers(spool, node, job, (MPICXX, COMPILER)) as (broker_env, shell):
        claims = [read(path) for path in sorted((spool / 'cpu-claims').glob('*/identity.json'))]
        admitted = [read(path) for path in (spool / 'workers').glob('*.json')]
        require(len(claims) == RPN and {row['pid'] for row in claims} == {row['pid'] for row in admitted} and
                [row['cpus'] for row in claims] == [sorted(placement[node]['cpus'][j:j + CPUS_PER_SLOT])
                  for j in range(0, CPUS, CPUS_PER_SLOT)], 'build workers missing or sharing cores')
        save(directory / 'affinity.json', claims)
        command = ['make', '-f', str(makefile), '-j8', 'SHELL=' + str(shell), 'all']
        save(directory / 'command.json', dict(command=command, tasks=tasks))
        with (directory / 'make.log').open('xb') as log:
            subprocess.run(command, cwd=tasks[0]['cwd'], env=broker_env, stdout=log, stderr=subprocess.STDOUT,
                           timeout=2250, check=True)
    expected_commands = {hashlib.sha256(json.dumps(['/bin/sh', '-c', shlex.join(task['argv'])],
                                              separators=(',', ':')).encode()).hexdigest() for task in tasks}
    receipts = [read(path) for path in sorted((spool / 'tasks').glob('*/result.json'))]
    require(len(receipts) == len(tasks) and all(row['code'] == 0 for row in receipts) and
            expected_commands == {row['command_sha256'] for row in receipts}, 'missing or different worker recipe results')
    require(all(not read(path)['signaled'] for path in (spool / 'workers-exited').glob('*.json')),
            'worker received a termination signal')
    return dict(command=command, worker_affinity_sha256=sha(directory / 'affinity.json'),
                exit_sha256=sha(spool / 'exit.json'), recipes=receipts, worker_host=node)


def link_products(root, installation, donor_link, objects, replacements, tests, env, libraries):
    binaries = {}
    for name, test_object in [('product', None), *tests.items()]:
        binary = root / (name + '.out')
        selected = {} if name.startswith('baseline-') else replacements
        main = next(row['path'] for unit, row in objects.items() if BUILD_DIR + unit[:-3] + '.o' == MAIN)
        argv = [selected.get(argument, argument) for argument in donor_link if argument != main or test_object is None]
        argv[argv.index('-o') + 1] = str(binary)
        if test_object is not None:
            argv.insert(1, str(test_object))
        with (root / (name + '.link.log')).open('xb') as log:
            subprocess.run(argv, cwd=installation, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180,
                           check=True)
        ldd = subprocess.check_output(['ldd', str(binary)], env=env, text=True)
        (root / (name + '.ldd.log')).write_text(ldd, encoding='utf-8')
        actual = {Path(path).resolve() for path in re.findall(r'(/[^\s()]+)', ldd)}
        require('not found' not in ldd and all(Path(row['path']).resolve() in actual for row in libraries.values()),
                'linked library provider differs: ' + name)
        binaries[name] = dict(path=str(binary), sha256=sha(binary), link=argv)
    return binaries


def build(root, auth, env, placement):
    compiles, donor_link, donor_objects = verify_donor(auth)
    libraries = verify_toolchain(auth, env)
    baseline, candidate = auth['baseline'], auth['candidate']
    changed = {name for name, digest in candidate.items() if baseline.get(name) != digest}
    require(changed and not any(name.endswith('.cc') and name not in compiles for name in changed),
            'this incremental target needs an explicit recipe for a new compilation unit')
    installation = install_overlay(root, NATIVE / 'installation', baseline, candidate)
    source_receipt = root / 'candidate-source-manifest.json'
    save(source_receipt, dict(files=candidate, baseline_sha256=sha(NATIVE / 'candidate-source-manifest.json'),
                              source_tree=auth['source_tree'], source_parent_commit=auth['source_parent_commit']))
    tasks, replacements, test_objects = [], {}, {}
    for unit, proof in donor_objects.items():
        if not changed.intersection(proof['dependencies']):
            continue
        target = root / 'objects' / (unit[:-3] + '.o')
        target.parent.mkdir(parents=True, exist_ok=True)
        replacements[proof['path']] = str(target)
        tasks.append(dict(name=unit, target=str(target), source=unit, cwd=str(installation),
                          argv=compile_command(compiles[unit], unit, target)))
    require(MOMENTS in {row['name'] for row in tasks}, 'measurement object did not invalidate')
    for name, item in auth['test_targets'].items():
        require(re.fullmatch(r'[a-z0-9-]+', name), 'invalid target name')
        target = root / (name + '.o')
        test_objects[name] = target
        source = root / safe_relative(item['source'])
        baseline_arm = name.startswith('baseline-')
        # Use absolute baseline include roots before relative candidate roots.
        includes = [f'-I{root}']
        argv = compile_command(compiles[MOMENTS], str(source), target, includes, item['defines'])
        if baseline_arm:
            original = NATIVE / 'installation'
            argv = [f'-I{original / arg[2:]}' if arg in ('-I.', '-Isam', '-Ithird_party') else arg for arg in argv]
        tasks.append(dict(name=name, target=str(target), source=str(source), cwd=str(installation), argv=argv))
    save(root / 'build-plan.json', dict(changed=sorted(changed), tasks=tasks, donor=donor_objects,
                                       source_manifest_sha256=sha(source_receipt)))
    worker_receipt = run_recipes(root, tasks, env, placement)
    compiled = {}
    observed_changes = set()
    for task in tasks:
        target = Path(task['target'])
        dep = target.with_suffix('.d')
        is_product = task['source'] in compiles
        dependencies = []
        if is_product:
            dependencies = sorted(source_dependencies(dep.read_text(encoding='utf-8'), installation, target,
                                                       task['source'], set(auth['external_headers'])))
            for name in dependencies:
                pinned(installation / name, candidate[name])
            observed_changes.update(changed.intersection(dependencies))
        compiled[task['name']] = dict(task, sha256=sha(target), dependency_sha256=sha(dep), dependencies=dependencies)
    require(observed_changes == changed, 'overlay includes unused source: ' + repr(sorted(changed - observed_changes)))
    binaries = link_products(root, installation, donor_link, donor_objects, replacements, test_objects, env, libraries)
    for row in donor_objects.values():
        pinned(row['path'], row['sha256'])
        pinned(row['dependency_path'], row['dependency_sha256'])
    for name, digest in candidate.items():
        pinned(installation / name, digest)
    result = dict(status='BUILT', binaries=binaries, compiled=compiled, donor_product_sha256=PRODUCT_SHA,
                  source_manifest_sha256=sha(source_receipt), worker_evidence=worker_receipt,
                  reused_count=len(donor_objects) - len(replacements), build_plan_sha256=sha(root / 'build-plan.json'))
    save(root / 'build.json', result)
    return result

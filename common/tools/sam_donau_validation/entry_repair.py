"""Selectively repair SAM and its qualifier without modifying accepted objects."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import uuid

BASE_COMMIT = '1978623d04445b5beb64cd565500df50360d0096'
# These filenames belong to the accepted historical BASE_COMMIT receipt.
# Current builds use sam.out / sam-context.out; do not rewrite old repair identity.
BINARY = 'sam-lingsheng-profiled.out'
QUALIFIER = 'sam-lingsheng-validation-context.out'
BINARY_SOURCES = {
    BINARY: ('sam_lingsheng/main.cc', 'sam_lingsheng/live_qualification.cc',
             'sam/distributed/persistent_regroup_transaction.cc',
             'sam/measurement/measurement_result_bundle.cc'),
    QUALIFIER: ('sam_lingsheng/live_qualification.cc',
                'sam/distributed/persistent_regroup_transaction.cc',
                'sam_lingsheng/validation/numerics.cc',
                'sam_lingsheng/validation/context_main.cc'),
}
PATCHES = tuple(dict.fromkeys(path for paths in BINARY_SOURCES.values() for path in paths))
INPUTS = ('campaign_overlay.py', 'entry-repair.mk', 'entry_repair.py', 'build-repair.sh') + tuple(
    'patches/'+path for path in PATCHES)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    with Path(path).open() as stream:
        return json.load(stream)


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def baseline(root):
    sys.path.insert(0, str(root))
    campaign = importlib.import_module('sam_lingsheng.validation.campaign')
    if campaign.ROOT != root:
        raise ValueError('baseline campaign import points to a different package')
    receipt = campaign.verify_build(root)
    if receipt['source_commit'] != BASE_COMMIT or receipt['product_identity']['kind'] != 'lingsheng':
        raise ValueError('repair requires the accepted LingSheng 1978623 build')
    return campaign, receipt


def commands(root, here, out, *, site=True):
    """Render recipes only; the fragment has no mutable prerequisite targets."""
    argv = ['make', '--no-print-directory', '-n', '-f', 'Makefile']
    if site:
        argv += ['-f', 'config/lingsheng.mk']
    argv += ['-f', 'sam_lingsheng/validation/site.mk', '-f', 'sam_lingsheng/validation/telemetry.mk',
             '-f', str(here/'entry-repair.mk'), 'SAM_LINGSHENG_OPT_LEVEL=3',
             'SAM_LINGSHENG_SOURCE_COMMIT='+BASE_COMMIT,
             'REPAIR_SOURCE='+str(here/'patches'/PATCHES[0]), 'REPAIR_OUT='+str(out), 'donau-entry-repair']
    done = subprocess.run(argv, cwd=root, capture_output=True, text=True, check=True)
    lines = [shlex.split(line) for line in done.stdout.splitlines() if line.strip()]
    if len(lines) != 4:
        raise ValueError('repair must render two baseline links and two compiler templates')
    outputs = [out/'baseline-check.out', out/'baseline-context-check.out',
               out/'product-template.o', out/'qualifier-template.o']
    for command, expected in zip(lines, outputs):
        if command.count('-o') != 1 or command[command.index('-o')+1] != str(expected):
            raise ValueError('repair output is outside its fresh directory')
    compiled, links = [], []
    groups = ((BINARY, 'tmp/sam-lingsheng-product'),
              (QUALIFIER, 'tmp/sam-lingsheng-validation-site'))
    for index, (name, prefix) in enumerate(groups):
        template, link = lines[2+index], list(lines[index])
        if template.count('-c') != 1 or str(here/'patches'/PATCHES[0]) not in template:
            raise ValueError('invalid packaged compilation template')
        for source in BINARY_SOURCES[name]:
            old = prefix+'/'+str(Path(source).with_suffix('.o'))
            if link.count(old) != 1:
                raise ValueError('missing or repeated accepted repair object: '+old)
            target = str(out/('unit-%d-%s.o' % (index, Path(source).stem)))
            command = list(template)
            command[command.index('-c')+1] = str(here/'patches'/source)
            command[command.index('-o')+1] = target
            compiled.append(command)
            link[link.index(old)] = target
        link[link.index('-o')+1] = str(out/name)
        links.append(link)
    return lines[:2]+compiled+links


def apply_entry_build(root, here, out, expected_hashes, *, site=True):
    """Check cached objects by reproducing the old binary before compiling."""
    recipes = commands(root, here, out, site=site)
    objects = {str(root/arg): sha(root/arg) for recipe in recipes[:2]
               for arg in recipe if arg.endswith('.o')}
    if not objects:
        raise ValueError('no accepted cached objects')
    write(out/'commands.json', recipes)
    for command, name in zip(recipes[:2], (BINARY, QUALIFIER)):
        subprocess.run(command, cwd=root, check=True)
        if sha(Path(command[command.index('-o')+1])) != expected_hashes[name]:
            raise ValueError('cached objects do not reproduce the accepted binary: '+name+'; no source was compiled')
    for command in recipes[2:]:
        subprocess.run(command, cwd=root, check=True)
    if objects != {path: sha(path) for path in objects}:
        raise ValueError('baseline objects changed during the repair')
    write(out/'objects.json', objects)
    return {name:out/name for name in (BINARY,QUALIFIER)}


def verify_previous(root, here, previous):
    """Verify a prior v2 build and all unchanged compiled sources without loading it."""
    receipt = read(previous/'repair-receipt.json')
    original = read(root/'build-receipt.json')
    if (receipt.get('schema') != 'sam.donau-entry-repair.v2'
            or receipt.get('base_root') != str(root)
            or receipt.get('base_commit') != BASE_COMMIT
            or receipt.get('base_identity') != identities(root)
            or receipt.get('product_identity') != original['product_identity']):
        raise ValueError('previous repair baseline identity changed')
    for name, digest in receipt['sources'].items():
        path = (previous/name).resolve()
        if previous not in path.parents or sha(path) != digest:
            raise ValueError('previous repair source changed: '+name)
    for source in PATCHES:
        if source == 'sam_lingsheng/validation/context_main.cc':
            continue
        name = 'patches/'+source
        if receipt['sources'].get(name) != sha(here/name):
            raise ValueError('unchanged compiled source differs: '+name)
    if set(receipt['binaries']) != {BINARY, QUALIFIER}:
        raise ValueError('previous repair must bind both binaries')
    for name, record in receipt['binaries'].items():
        path = Path(record['path']).resolve()
        if (path.parent.parent != previous or not path.parent.name.startswith('build.')
                or path.name != name or sha(path) != record['sha256']
                or record['baseline_relinked_sha256'] != original['binaries'][name]):
            raise ValueError('previous repair binary identity changed: '+name)
    return receipt


def apply_incremental_build(root, here, out, previous, accepted, *, site=True):
    """Copy identical SAM; reproduce the previous qualifier, then replace its entry."""
    recipes = commands(root, here, out, site=site)
    parent_out = Path(accepted['binaries'][QUALIFIER]['path']).parent
    link = list(recipes[-1])
    entry_object = str(out/'unit-1-context_main.o')
    if link.count(entry_object) != 1:
        raise ValueError('new qualifier entry object missing')
    for source in BINARY_SOURCES[QUALIFIER]:
        if source == 'sam_lingsheng/validation/context_main.cc':
            continue
        name = 'unit-1-'+Path(source).stem+'.o'
        link[link.index(str(out/name))] = str(parent_out/name)
    check = list(link)
    check[check.index(entry_object)] = 'tmp/sam-lingsheng-validation-site/sam_lingsheng/validation/context_main.o'
    check[check.index('-o')+1] = str(out/'previous-qualifier-check.out')
    compile_entry = [recipe for recipe in recipes if '-c' in recipe and
                     recipe[recipe.index('-o')+1] == entry_object]
    if len(compile_entry) != 1:
        raise ValueError('incremental repair must compile exactly one qualifier entry')
    objects = {str((root/arg).resolve()):sha(root/arg) for arg in check if arg.endswith('.o')}
    write(out/'commands.json', [check, compile_entry[0], link])
    subprocess.run(check, cwd=root, check=True)
    if sha(out/'previous-qualifier-check.out') != accepted['binaries'][QUALIFIER]['sha256']:
        raise ValueError('cached objects do not reproduce the previous qualifier; no source was compiled')
    sam = out/BINARY
    shutil.copyfile(accepted['binaries'][BINARY]['path'], sam)
    sam.chmod(0o755)
    if sha(sam) != accepted['binaries'][BINARY]['sha256']:
        raise ValueError('copied SAM differs from verified previous binary')
    subprocess.run(compile_entry[0], cwd=root, check=True)
    subprocess.run(link, cwd=root, check=True)
    if objects != {path:sha(path) for path in objects}:
        raise ValueError('accepted cached objects changed during incremental build')
    write(out/'objects.json', objects)
    write(out/'incremental.json', dict(previous_root=str(previous),
        previous_binaries=accepted['binaries'], compiled_sources=['sam_lingsheng/validation/context_main.cc'],
        sam_reused_sha256=sha(sam), qualifier_reproduced_sha256=sha(out/'previous-qualifier-check.out')))
    return {BINARY:sam, QUALIFIER:out/QUALIFIER}


def identities(root):
    return {name: sha(root/name) for name in ('package-manifest.json', 'build-receipt.json')}


def input_hashes(here):
    return {name: sha(here/name) for name in INPUTS}


def verify_binaries(root, here):
    """File-only verification; usable during login-node preparation and submission."""
    receipt = read(here/'repair-receipt.json')
    if (receipt.get('schema') != 'sam.donau-entry-repair.v2'
            or receipt.get('base_root') != str(root)
            or receipt.get('base_commit') != BASE_COMMIT
            or receipt.get('base_identity') != identities(root)
            or receipt.get('sources') != input_hashes(here)):
        raise ValueError('repair or accepted baseline identity changed')
    original = read(root/'build-receipt.json')
    if (receipt['product_identity'] != original['product_identity']
            or receipt['product_identity']['source_commit'] != BASE_COMMIT):
        raise ValueError('repair executable identity changed')
    if set(receipt['binaries']) != {BINARY, QUALIFIER}:
        raise ValueError('repair must bind both SAM and qualification binaries')
    result = {}
    for name, record in receipt['binaries'].items():
        binary = Path(record['path']).resolve()
        if binary.parent.parent != here or not binary.parent.name.startswith('build.'):
            raise ValueError('repair binary is outside its fresh build directory')
        if (binary.name != name or sha(binary) != record['sha256']
                or record['baseline_relinked_sha256'] != original['binaries'][name]):
            raise ValueError('repair executable identity changed: '+name)
        result[name] = binary
    return result


def verify(root, here):
    return verify_binaries(root, here)[BINARY]


def build(root, here, previous=None):
    if (here/'repair-receipt.json').exists():
        raise ValueError('repair already built; verify it or extract a fresh package')
    campaign, original = baseline(root)
    before, sources = identities(root), input_hashes(here)
    subprocess.run(['make', '--no-print-directory', '-f', 'Makefile', '-f', 'config/lingsheng.mk',
                    'sam-lingsheng-verify-installed'], cwd=root, check=True)
    out = here/('build.'+uuid.uuid4().hex)
    out.mkdir()
    if previous is None:
        binaries = apply_entry_build(root, here, out, original['binaries'])
    else:
        accepted = verify_previous(root, here, previous)
        binaries = apply_incremental_build(root, here, out, previous, accepted)
        if verify_previous(root, here, previous) != accepted:
            raise ValueError('previous repair changed during incremental build')
    identity = json.loads(subprocess.run([str(binaries[BINARY]), 'build-identity'],
        check=True, capture_output=True, text=True).stdout)
    if identity != original['product_identity']:
        raise ValueError('repaired build metadata differs from the accepted provider identity')
    campaign.verify_build(root)
    if identities(root) != before or input_hashes(here) != sources:
        raise ValueError('baseline or repair source changed during the build')
    write(here/'repair-receipt.json', dict(schema='sam.donau-entry-repair.v2',
        base_root=str(root), base_commit=BASE_COMMIT, base_identity=before,
        sources=sources, binaries={name:dict(path=str(path), sha256=sha(path),
            baseline_relinked_sha256=original['binaries'][name]) for name,path in binaries.items()},
        product_identity=identity, remote_numerical_execution='not_run'))
    verify(root, here)
    print('ENTRY_REPAIR_VERIFIED '+str(binaries[BINARY])+' qualifier='+str(binaries[QUALIFIER]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('build', 'verify'))
    parser.add_argument('root', type=Path)
    parser.add_argument('--previous', type=Path)
    args = parser.parse_args()
    here, root = Path(__file__).resolve().parent, args.root.resolve()
    if args.command == 'build':
        build(root, here, args.previous.resolve() if args.previous else None)
    else:
        print(verify(root, here))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print('Entry repair failed: '+str(error), file=sys.stderr)
        sys.exit(1)

"""Create and verify portable source/reference archives, without site dependencies."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tarfile

SCHEMA = 'sam.lingsheng-validation-package.v1'
MANIFEST = 'package-manifest.json'
MAX_MANIFEST_BYTES = 8 << 20
SOURCE_DIRECTORIES = {'sam', 'sam_lingsheng', 'third_party', 'config', 'mk', 'tools'}


def checked_member(name):
    if (not isinstance(name, str) or '\\' in name or not name or
            re.match(r'^[A-Za-z]:', name) is not None or
            PurePosixPath(name).is_absolute() or
            any(part in ('', '.', '..') for part in name.split('/'))):
        raise ValueError('invalid package member path')
    return name


LOCAL_VALIDATION_SOURCE_FILES = frozenset({
    'sam_lingsheng/resident_flow_test_hooks.h',
    'sam/platform/native_factor_norm_canary.cc',
    'sam/platform/native_factor_norm_canary.h',
    'sam_lingsheng/validation/numerics.cc',
    'sam_lingsheng/validation/numerics.h',
    'sam_lingsheng/validation/numerics_main.cc',
    'sam_lingsheng/validation/numerics_sources.mk',
    'sam_lingsheng/validation/occurrence.cc',
    'sam_lingsheng/validation/occurrence.h',
    'sam_lingsheng/validation/kernel.mk',
    'sam_lingsheng/validation/kernel_main.cc',
    'sam_lingsheng/validation/kernel_core.h',
    'sam_lingsheng/validation/kernel_output.h',
    'sam_lingsheng/validation/kernel_restore.h',
    'sam_lingsheng/validation/controlled_state.inc',
    'sam_lingsheng/validation/controlled_reference.h',
    'sam_lingsheng/validation/controlled_lapack_reference.h',
    'sam_lingsheng/validation/controlled_oracle_main.cc',
    'sam_lingsheng/validation/diagnostics.mk',
    'sam_lingsheng/validation/compare_main.cc',
    'sam_lingsheng/validation/reference.mk',
    'sam_lingsheng/validation/reference_main.cc',
    'sam_lingsheng/validation/reference.py',
    'sam_lingsheng/validation/artensor_reference.py',
    'sam_lingsheng/validation/filesystem.mk',
    'sam_lingsheng/validation/authority.mk',
    'sam_lingsheng/validation/build.sh',
    'tools/lingsheng_545454/compare.mk',
    'tools/sam_donau_output_ab/compare.mk',
})


def production_source_member(name):
    """Select runtime/build source; local references are added explicitly later."""
    parts = PurePosixPath(checked_member(name)).parts
    if (parts[:2] in (('tools', 'primme'), ('third_party', 'primme'), ('sam', 'reference')) or
            name == 'mk/sam_factor_runtime.mk' or
            (parts[0] == 'sam_lingsheng' and PurePosixPath(name).name.startswith('factor_'))):
        return False
    if name in LOCAL_VALIDATION_SOURCE_FILES:
        return False
    if any(part in ('sam_test', 'tests', '__pycache__') for part in parts):
        return False
    if name != 'Makefile' and parts[0] not in SOURCE_DIRECTORIES:
        return False
    # Historical name of the production JSON prepare/submit/report launcher.
    if name == 'tools/sam_donau_heavy/json_test.sh':
        return True
    path = PurePosixPath(name)
    if path.suffix in ('.pyc', '.pyo'):
        return False
    # Match test naming conventions, never the substring "test" in algorithms
    # or case configuration names such as latest_owner.cc and test_case.json.
    if path.suffix in ('.py', '.c', '.cc', '.cpp', '.cxx', '.h', '.hh', '.hpp', '.mk', '.sh', '.ps1'):
        stem = path.stem
        if stem in ('test', 'tests') or stem.startswith(('test_', 'tests_')) or stem.endswith(('_test', '_tests')):
            return False
    return True


def source_file(root, name):
    path = root / checked_member(name)
    for parent in [path, *path.parents]:
        if parent == root:
            break
        if parent.is_symlink():
            raise ValueError('package source must not contain a symlink')
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError('package source must be a regular file')
    return path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_bytes(manifest):
    return (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def parse_manifest(raw):
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ValueError('package manifest exceeds bound')
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError('duplicate package manifest key')
            value[key] = item
        return value
    manifest = json.loads(raw, object_pairs_hook=unique)
    if (manifest.get('schema') != SCHEMA or
            re.fullmatch('[0-9a-f]{40}', manifest.get('source_commit', '')) is None or
            not isinstance(manifest.get('files'), dict) or not manifest['files']):
        raise ValueError('invalid package identity')
    for name, facts in manifest['files'].items():
        checked_member(name)
        if (name == MANIFEST or type(facts.get('bytes')) is not int or facts['bytes'] < 0 or
                re.fullmatch('[0-9a-f]{64}', facts.get('sha256', '')) is None):
            raise ValueError('invalid package file identity')
    return manifest


def write_committed_archive(source, commit, sink, entries):
    """Write committed bytes without platform checkout EOL conversion."""
    subprocess.run(['git', '-c', 'core.autocrlf=false', 'archive', '--format=tar',
                    commit, *entries], cwd=source, stdout=sink, check=True)


def verify_tree(root):
    root = Path(root).resolve()
    with source_file(root, MANIFEST).open('rb') as stream:
        manifest = parse_manifest(stream.read(MAX_MANIFEST_BYTES + 1))
    for name, facts in manifest['files'].items():
        path = source_file(root, name)
        if path.stat().st_size != facts['bytes'] or sha256(path) != facts['sha256']:
            raise ValueError('package file checksum/length mismatch: ' + name)
    return manifest


def create_bundle(source, output, entries, source_commit):
    source, output = Path(source).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if re.fullmatch('[0-9a-f]{40}', source_commit) is None or source_commit == '0' * 40:
        raise ValueError('invalid source commit')
    entries = sorted(entries)
    if not entries or len(set(entries)) != len(entries) or MANIFEST in entries:
        raise ValueError('empty or duplicate package membership')
    files = {name: {'bytes': source_file(source, name).stat().st_size,
                    'sha256': sha256(source_file(source, name))} for name in entries}
    manifest = {'schema': SCHEMA, 'source_commit': source_commit, 'files': files,
                'evidence': 'source-and-local-references; no LingSheng execution'}
    raw = manifest_bytes(manifest)
    parse_manifest(raw)
    # An interrupted archive is retained as incomplete and never overwritten.
    with output.open('xb') as sink, tarfile.open(fileobj=sink, mode='w:gz') as archive:
        for name in entries:
            path = source_file(source, name)
            info = tarfile.TarInfo(name)
            info.size = files[name]['bytes']
            info.mode = 0o755 if name.endswith('.sh') else 0o644
            with path.open('rb') as stream:
                archive.addfile(info, stream)
        info = tarfile.TarInfo(MANIFEST); info.size = len(raw); info.mode = 0o644
        archive.addfile(info, io.BytesIO(raw))
    # Verify the bytes actually copied, detecting changes during archive creation.
    with tarfile.open(output) as archive:
        if archive.getnames() != entries + [MANIFEST]:
            raise ValueError('archive membership changed')
        for name, facts in files.items():
            digest = hashlib.sha256()
            with archive.extractfile(name) as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b''):
                    digest.update(chunk)
            if digest.hexdigest() != facts['sha256']:
                raise ValueError('source changed during archive creation: ' + name)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    verify = sub.add_parser('verify'); verify.add_argument('root', type=Path)
    create = sub.add_parser('create')
    create.add_argument('--source', type=Path, required=True)
    create.add_argument('--output', type=Path, required=True)
    create.add_argument('--references', type=Path, required=True)
    create.add_argument('--controlled-oracle', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'verify':
        manifest = verify_tree(args.root)
        print(json.dumps({'status': 'PASS', 'source_commit': manifest['source_commit'],
                          'verified_files': len(manifest['files'])}))
        return 0
    source = args.source.resolve()
    repository = subprocess.check_output(['git','rev-parse','--show-toplevel'],cwd=source,encoding='utf-8').strip()
    if Path(repository).resolve()!=source:
        raise ValueError('source must be the intended repository root')
    # Only committed source enters the package; references are verified separately.
    dirty = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=source)
    if dirty:
        raise ValueError('commit the reviewed source before creating the package')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, encoding='utf-8').strip()
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=source).decode().split('\0')
    entries = [p for p in tracked if p and production_source_member(p)]
    from .reference import verify_reference
    import shutil
    import tempfile
    with tempfile.TemporaryDirectory(prefix='sam-validation-package-') as temp:
        stage = Path(temp)
        # Git objects preserve committed LF bytes on Windows autocrlf checkouts.
        with tempfile.TemporaryFile() as committed:
            write_committed_archive(source, commit, committed,
                                    ['Makefile', *sorted(SOURCE_DIRECTORIES)])
            committed.seek(0)
            with tarfile.open(fileobj=committed) as archive:
                for name in entries:
                    member=archive.getmember(name)
                    if not member.isfile():raise ValueError('committed source is not a regular file')
                    target=stage/checked_member(name);target.parent.mkdir(parents=True,exist_ok=True)
                    with archive.extractfile(member) as incoming,target.open('xb') as outgoing:
                        shutil.copyfileobj(incoming,outgoing,length=1<<20)
        for case in ('exact15', 'profile21'):
            verify_reference(args.references / case)
            for path in (args.references / case).iterdir():
                name = 'references/' + case + '/' + path.name
                target = stage / name; target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target); entries.append(name)
        oracle_name='references/controlled-oracle.json'
        if args.controlled_oracle.is_symlink() or not 0<args.controlled_oracle.stat().st_size<=1<<20:
            raise ValueError('controlled oracle is not a bounded regular file')
        shutil.copyfile(args.controlled_oracle,stage/oracle_name)
        entries.append(oracle_name)
        create_bundle(stage, args.output, entries, commit)
    digest = sha256(args.output)
    with Path(str(args.output) + '.sha256').open('x', encoding='ascii') as stream:
        stream.write(digest + '  ' + args.output.name + '\n')
    print(json.dumps({'archive': str(args.output.resolve()), 'sha256': digest}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

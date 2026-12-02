#!/usr/bin/env python3
"""Compose a build source view from shared and component-specific sources.

Generated copies live under build/. This is source assembly, not deployment
packaging: installation manifests and target-platform validation are separate.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import tempfile

RECEIPT = '.sam-source-tree.json'
LOCK = '.sam-source-tree.lock'
SCHEMA = 'sam.source-tree.v1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def within(path, parent):
    return path == parent or parent in path.parents


def safe_path(root, name):
    parts = PurePosixPath(name).parts
    if (not parts or '\\' in name or ':' in name
            or PurePosixPath(name).is_absolute()
            or any(part in ('..', '.') for part in name.split('/'))
            or name in (RECEIPT, LOCK)):
        raise ValueError('invalid source path: ' + name)
    result = root.joinpath(*parts)
    for path in (result, *result.parents):
        if path.is_symlink():
            raise ValueError('symlinks are not supported: ' + str(path))
        if path == root:
            break
    if not within(result.resolve(), root.resolve()):
        raise ValueError('path escapes source tree: ' + name)
    return result


def inventory(root, component):
    files = {}
    for tree in ('common', component):
        base = root / tree
        if tree == component and not base.exists():
            continue  # component without specific sources: common only
        if not base.is_dir() or base.is_symlink():
            raise ValueError('missing or invalid source directory: ' + str(base))
        for path in sorted(base.rglob('*')):
            if path.is_symlink():
                raise ValueError('source symlink: ' + str(path))
            if path.is_dir():
                continue
            if not path.is_file():
                raise ValueError('nonregular source: ' + str(path))
            name = path.relative_to(base).as_posix()
            safe_path(base, name)
            if name in files:
                raise ValueError('shared/component source collision: ' + name)
            files[name] = path
    return files


def atomic_write(path, content, mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.sam-write-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(content)
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def assemble(root, component, output=None):
    root = Path(root).resolve()
    if component not in ('circuit', 'measurement'):
        raise ValueError('component must be circuit or measurement')
    output = Path(output or root / 'build' / (component + '-source')).absolute()
    # Constrain every mutation to an ignored build directory, including symlink
    # ancestors. Canonical sources and arbitrary user directories are never used.
    build_root = root / 'build'
    if output == build_root or not within(output, build_root):
        raise ValueError('output must be a subdirectory of ' + str(build_root))
    for path in (output, *output.parents):
        if path.is_symlink():
            raise ValueError('output symlink: ' + str(path))
        if path == root:
            break
    output = output.resolve()
    if output == build_root or not within(output, build_root):
        raise ValueError('output escapes build directory')
    sources = inventory(root, component)
    new = {name: {'sha256': digest(path), 'mode': stat.S_IMODE(path.stat().st_mode)}
           for name, path in sources.items()}
    if output.exists() and not output.is_dir():
        raise ValueError('output is not a directory')
    output.mkdir(parents=True, exist_ok=True)
    lock = output / LOCK
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise ValueError('source tree is locked: ' + str(lock)) from exc
    os.close(fd)
    try:
        receipt = output / RECEIPT
        if receipt.is_symlink():
            raise ValueError('receipt must not be a symlink')
        if receipt.exists():
            old_receipt = json.loads(receipt.read_text(encoding='utf-8'))
            if (old_receipt.get('schema') != SCHEMA
                    or old_receipt.get('component') != component):
                raise ValueError('source receipt schema/component mismatch')
            old = old_receipt['files']
            pending = old_receipt.get('pending_files', {})
        else:
            if any(p.name != LOCK for p in output.iterdir()):
                raise ValueError('nonempty output has no ownership receipt')
            old, pending = {}, {}
        # Check every destination before making any source change. An already
        # updated file is accepted so interrupted updates with a receipt resume.
        owned = old.keys() | pending.keys()
        for name in sorted(owned | new.keys()):
            target = safe_path(output, name)
            if target.exists():
                if not target.is_file():
                    raise ValueError('destination is not a regular file: ' + name)
                actual = digest(target)
                allowed = {data['sha256'] for data in (old.get(name), pending.get(name), new.get(name)) if data}
                if actual not in allowed or name not in owned:
                    raise ValueError('unowned or locally modified generated file: ' + name)
            ancestor = target.parent
            while ancestor != output:
                if ancestor.exists() and not ancestor.is_dir():
                    raise ValueError('destination parent is not a directory: ' + name)
                ancestor = ancestor.parent
        # Journal both old and intended ownership before any source mutation.
        # This also identifies newly added files after an interrupted update.
        data = {'schema': SCHEMA, 'component': component, 'files': new}
        encoded = (json.dumps(data, indent=2, sort_keys=True) + '\n').encode('utf-8')
        previous = {}
        for name in owned:
            target = safe_path(output, name)
            entry = dict(pending.get(name, old.get(name)))
            if target.exists():
                entry['sha256'] = digest(target)
            previous[name] = entry
        journal = dict(data, files=previous, pending_files=new)
        atomic_write(receipt, (json.dumps(journal, indent=2, sort_keys=True) + '\n').encode('utf-8'))
        for name, source in sources.items():
            target = safe_path(output, name)
            content = source.read_bytes()
            if hashlib.sha256(content).hexdigest() != new[name]['sha256']:
                raise ValueError('source changed during assembly: ' + name)
            if not target.exists() or digest(target) != new[name]['sha256']:
                atomic_write(target, content, new[name]['mode'])
            elif stat.S_IMODE(target.stat().st_mode) != new[name]['mode']:
                os.chmod(target, new[name]['mode'])
        for name in owned - new.keys():
            target = safe_path(output, name)
            if target.exists():
                target.unlink()
        atomic_write(receipt, encoded)
        return output
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('component', choices=('circuit', 'measurement'))
    parser.add_argument('--output', type=Path, help='subdirectory under this checkout/build')
    args = parser.parse_args()
    try:
        print(assemble(Path(__file__).resolve().parent, args.component, args.output))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, 'source assembly failed: ' + str(exc) + '\n')


if __name__ == '__main__':
    main()

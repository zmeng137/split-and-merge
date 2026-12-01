#!/usr/bin/env python3
"""Assemble the opt-in Pauli propagation source view from this repository."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source_files():
    spec = importlib.util.spec_from_file_location('sam_source_tree', ROOT/'source_tree.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    core = dict(module.inventory(ROOT, 'circuit'))
    for path in sorted((HERE/'core').rglob('*')):
        if path.is_file():
            core[path.relative_to(HERE/'core').as_posix()] = path
    result = {'core/'+name: path for name, path in core.items()}
    for directory, prefix in [('runtime', 'overlay/'), ('platform/lingsheng', 'overlay/'),
                              ('platform/x86', 'overlay/x86/'), ('mpo_backward', 'mpo_backward/')]:
        for path in sorted((HERE/directory).rglob('*')):
            if path.suffix in ('.py', '.cc', '.h', '.inc'):
                key = prefix+path.relative_to(HERE/directory).as_posix()
                if key in result:
                    raise ValueError('source destination collision: '+key)
                result[key] = path
    return result


def assemble(output):
    output = Path(output).absolute()
    build = ROOT/'build'
    if output == build or build not in output.parents:
        raise ValueError('output must be a directory below the repository build/')
    for path in (output, *output.parents):
        if path.is_symlink():
            raise ValueError('output ancestor is a symlink')
        if path == ROOT:
            break
    output = output.resolve()
    if output == build.resolve() or build.resolve() not in output.parents:
        raise ValueError('resolved output escapes the repository build/')
    sources = source_files()
    content = {}
    for name, path in sources.items():
        if path.is_symlink():
            raise ValueError('source symlink: '+str(path))
        content[name] = path.read_bytes().replace(b'\r\n', b'\n')
    build_spec = json.loads((HERE/'build-spec.json').read_bytes())
    if not all('core/'+name in content for name in build_spec['core_units']):
        raise ValueError('a selected native core translation unit is missing')
    core_manifest = dict(schema='sam.mpo.canonical_sources.v1', units=build_spec['core_units'],
                         files={k[5:]: sha(v) for k, v in content.items() if k.startswith('core/')})
    content['core/canonical-source.json'] = (json.dumps(core_manifest, indent=2)+'\n').encode()
    content['build-spec.json'] = (json.dumps(build_spec, indent=2)+'\n').encode()
    revision = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    authority = dict(schema='sam.mpo.x86_sources.v1', source_commit=revision,
                     status='EXPERIMENTAL_NOT_FULL_THREE_LAYER_ACCEPTANCE',
                     files={k: sha(v) for k, v in sorted(content.items())})
    receipt = output/'source-manifest.json'
    old = json.loads(receipt.read_bytes())['files'] if receipt.exists() else {}
    if output.exists() and not receipt.exists() and any(output.iterdir()):
        raise ValueError('refusing to adopt a nonempty output directory without its manifest')
    # Keep build products and inputs. Refuse edits to owned sources rather than
    # silently replacing them. No existing source checkout is modified.
    if set(old)-content.keys():
        raise ValueError('source inventory removed files; choose a fresh build view')
    for name, data in content.items():
        path = output/name
        for parent in (path, *path.parents):
            if parent.is_symlink():
                raise ValueError('generated source path is a symlink')
            if parent == output:
                break
        if path.exists() and (name not in old or sha(path.read_bytes()) not in (old[name], sha(data))):
            raise ValueError('locally edited or unowned generated source: '+name)
    output.mkdir(parents=True, exist_ok=True)
    for name, data in content.items():
        path = output/name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_bytes() != data:
            temporary = path.with_name(path.name+'.pauli-pending')
            with temporary.open('xb') as stream:
                stream.write(data)
            temporary.replace(path)
    receipt.write_text(json.dumps(authority, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='ASSEMBLED_SOURCE_ONLY', output=str(output),
                         files=len(content), source_commit=revision)))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'build/pauli-propagation')
    assemble(parser.parse_args().output)

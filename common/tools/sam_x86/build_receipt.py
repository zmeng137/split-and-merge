"""Record the jointly linked products, shared numerical objects and source inputs."""
from pathlib import Path
import os
import sys

from sam_auto.io import read_json, write_json, sha256, require


def record(root):
    root = Path(root).resolve()
    binaries = dict(circuit_binary=root/'build/x86-circuit-source/sam.out',
        qualifier_binary=root/'build/x86-circuit-source/sam-qualify.out',
        measurement_binary=root/'build/x86-measurement-bin/sam-measure-bench.out')
    objects, sources = {}, {}
    for objects_path, source_path in (
        (root/'build/x86-circuit-source/objects', root/'build/x86-circuit-source/source'),
        (root/'build/x86-measurement-objects', root/'build/x86-measurement-source')):
        composition = source_path/'.sam-source-tree.json'
        sources[str(composition)] = sha256(composition)
        dependencies = list(objects_path.rglob('*.d'))
        require(dependencies, 'missing build dependencies')
        for dep in dependencies:
            obj = dep.with_suffix('.o')
            objects[str(obj)] = sha256(obj)
            text = dep.read_text().replace('\\\n', ' ')
            for name in text.split(':', 1)[1].split('\n', 1)[0].split():
                if not name.startswith('/'):
                    source = (source_path/name).resolve(strict=True)
                    sources[str(source)] = sha256(source)
        for context in objects_path.glob('*context*'):
            if context.is_file() and not context.name.endswith('.new'):
                sources[str(context)] = sha256(context)
    result = dict(schema='sam.x86.build-receipt.v1',
        binaries={key:dict(path=str(path),sha256=sha256(path)) for key,path in binaries.items()},
        common_numerical_objects=objects, source_and_configuration=sources)
    path = root/'build/x86-build-receipt.json'
    temporary = path.with_suffix('.tmp')
    if temporary.exists():
        temporary.unlink()
    write_json(temporary, result)
    os.replace(temporary, path)
    print(path)


def verify(path, binaries):
    receipt = read_json(path)
    require(receipt.get('schema') == 'sam.x86.build-receipt.v1', 'invalid build receipt')
    for key, binary in binaries.items():
        require(sha256(binary) == receipt['binaries'][key]['sha256'],
                'binary does not belong to the jointly qualified build: '+key)
    for field in ('common_numerical_objects', 'source_and_configuration'):
        require(receipt.get(field), 'missing numerical build identity')
        for name, digest in receipt[field].items():
            require(sha256(name) == digest, 'build input changed before qualification: '+name)


if __name__ == '__main__':
    record(sys.argv[1])

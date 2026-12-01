"""Bind application qualification to installed binaries and resolved libraries."""
from pathlib import Path
import os
import re
import subprocess

from sam_auto.io import require, sha256


def libraries(binary, env):
    process = subprocess.run(['ldd', str(binary)], env=env, text=True,
                             capture_output=True, timeout=30, check=True)
    require('not found' not in process.stdout, 'installed shared library is missing')
    result = {}
    for line in process.stdout.splitlines():
        match = re.search(r'(?:=>\s+)?(/\S+)\s+\(', line)
        if match:
            path = Path(match[1]).resolve(strict=True)
            result[str(path)] = sha256(path)
    require(result, 'no dynamic library identity could be established')
    return result


def code_files():
    tools = Path(__file__).resolve().parents[1]
    return sorted(path for name in ('sam_x86', 'sam_auto', 'sam_measure_bench', 'sam_submit')
                  for path in (tools/name).glob('*.py'))


def capture(paths, env):
    require(not env.get('LD_PRELOAD'), 'LD_PRELOAD is incompatible with qualified installation')
    artifacts = {str(Path(path).resolve(strict=True)): sha256(path)
                 for path in (*paths.values(), *code_files())}
    dynamic = {str(Path(paths[key]).resolve()): libraries(paths[key], env)
               for key in ('circuit_binary', 'measurement_binary', 'qualifier_binary', 'mpi_launcher')}
    return dict(schema='sam.x86.installation.v1', paths={key: str(Path(value).resolve())
        for key, value in paths.items()}, artifacts=artifacts, dynamic_libraries=dynamic)


def verify_artifacts(installation, env):
    """Authenticate executable/controller files without querying runtime libraries."""
    require(installation.get('schema') == 'sam.x86.installation.v1', 'invalid x86 installation')
    require(not env.get('LD_PRELOAD'), 'LD_PRELOAD is incompatible with qualified installation')
    for path, digest in installation['artifacts'].items():
        require(sha256(path) == digest, 'installed artifact changed; qualify again: ' + path)
    return installation['paths']


def verify(installation, env):
    verify_artifacts(installation, env)
    for binary, expected in installation['dynamic_libraries'].items():
        require(libraries(binary, env) == expected, 'resolved libraries changed; qualify again: ' + binary)
    return installation['paths']

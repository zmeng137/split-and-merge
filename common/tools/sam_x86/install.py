"""Explicit one-time qualification and user-prefix launcher installation."""
import argparse
from pathlib import Path
import shutil
import shlex
import os
import signal
import subprocess
import sys

from sam_auto.io import read_json, write_json, require, sha256
from . import identity, resources, build_receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('circuit', 'measurement', 'qualifier'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--prefix', required=True, type=Path)
    parser.add_argument('--build-receipt', required=True, type=Path)
    parser.add_argument('--mpi-launcher', default='mpirun')
    args = parser.parse_args()
    try:
        resources.discover()
        prefix = args.prefix.resolve()
        require(not (prefix/'installation.json').exists(),
                'installation already qualified; use a new explicit prefix for rebuilding')
        (prefix/'bin').mkdir(parents=True, exist_ok=True)
        build_receipt.verify(args.build_receipt, {key+'_binary':getattr(args, key)
            for key in ('circuit','measurement','qualifier')})
        paths = {}
        for key, filename in (('circuit', 'sam.out'),
                              ('measurement', 'sam-measure-bench.out'),
                              ('qualifier', 'sam-qualify.out')):
            destination = prefix/'bin'/filename
            require(not destination.exists() or sha256(destination) == sha256(getattr(args, key)),
                    'unfinished installation contains a different binary: '+str(destination))
            shutil.copy2(getattr(args, key), destination)
            destination.chmod(0o755)
            paths[key+'_binary'] = destination
        launcher = shutil.which(args.mpi_launcher)
        require(launcher is not None, 'MPI launcher not found')
        paths.update(mpi_launcher=Path(launcher).resolve(),
                     qualification_manifest=prefix/'qualification.json',
                     qualification_proof=prefix/'qualification-proof.json',
                     build_receipt=args.build_receipt.resolve())
        env = resources.environment()
        before = {key: identity.libraries(paths[key], env)
                  for key in ('circuit_binary', 'measurement_binary', 'qualifier_binary')}
        def numerical(libraries):
            return {path:digest for path,digest in libraries.items() if
                    Path(path).name.startswith(('libmpi.', 'libscalapack', 'libopenblas', 'libblas.', 'liblapack.'))}
        expected = numerical(before['qualifier_binary'])
        require(expected and all(numerical(value) == expected for value in before.values()),
                'products and qualifier resolve different numerical or MPI libraries')
        command = [str(paths['mpi_launcher']), '--host', 'localhost:8', '--map-by', 'core', '--bind-to', 'core', '-np', '8',
                   str(paths['qualifier_binary']), '--proof', str(paths['qualification_proof']),
                   '--manifest', str(paths['qualification_manifest'])]
        with (prefix/'qualification.log').open('w') as log:
            process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                process.wait(timeout=300)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                raise ValueError('qualification timed out; its process group was terminated')
        require(process.returncode == 0, 'qualification failed; inspect '+str(prefix/'qualification.log'))
        proof = read_json(paths['qualification_proof'])
        require(proof.get('schema') == 'sam.x86-qualification-proof.v1' and
                proof.get('failures') == 0 and proof.get('rank_count') == 8 and
                proof.get('threads') == 1 and len(proof.get('runs', [])) == 4 and
                proof.get('qualifier_sha256') == sha256(paths['qualifier_binary']),
                'qualification proof is incomplete or detached from executable')
        for key, libraries in before.items():
            require(identity.libraries(paths[key], env) == libraries,
                    'libraries changed during qualification')
        tools = Path(__file__).resolve().parents[1]
        wrapper = '#!/bin/sh\nset -eu\nexport PYTHONPATH='+shlex.quote(str(tools))+'\n'
        wrapper += 'export SAM_X86_INSTALLATION='+shlex.quote(str(prefix/'installation.json'))+'\n'
        wrapper += 'exec '+shlex.quote(sys.executable)+' -B -m sam_x86 "$@"\n'
        backend = prefix/'bin/sam-submit-backend'
        with backend.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(wrapper)
        backend.chmod(0o755)
        registry = prefix/'clusters.json'
        write_json(registry, dict(schema='sam.clusters.v1', default_cluster='local',
            clusters=dict(local=dict(backend='x86', command=[str(backend)]))))
        from sam_submit.install import install
        front = install(prefix, registry)
        paths.update(backend_launcher=backend, cluster_registry=registry, submit_launcher=front)
        write_json(prefix/'installation.json', identity.capture(paths, env))
        print('Qualified launcher: '+str(front)+' --cluster local --params FILE')
        return 0
    except Exception as error:
        print('x86 installation failed: '+str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

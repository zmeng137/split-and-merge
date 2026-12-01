"""Standalone build using the same HPC2 compiler/libraries as the SAM baseline."""
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys

source = pathlib.Path(__file__).resolve().parent
output = pathlib.Path(sys.argv[1])
output.mkdir(exist_ok=True)
base = pathlib.Path.home() / 'mzn/runs/SAM-qr-mpi-20261113'
old = json.loads((base / 'build-commands.json').read_text())
staging = output / 'source'
staging.mkdir(exist_ok=False)
for component in ('common', 'circuit'):
    shutil.copytree(base / 'source' / component, staging / component)
shutil.copy2(base / 'source/source_tree.py', staging / 'source_tree.py')
suite = staging / 'circuit/tools/sam_qr_experiment'
suite.mkdir(exist_ok=True)
for path in source.iterdir():
    if path.suffix in ('.h', '.cc'):
        shutil.copy2(path, suite / path.name)
subprocess.run([sys.executable, 'source_tree.py', 'circuit'], cwd=staging, check=True)
assembled = staging / 'build/circuit-source'
link = old['commands'][-1]
libraries = [arg for arg in link if (arg.startswith('/') and '.so' in arg) or arg.startswith('-Wl,-rpath,')]
command = [old['commands'][0][0], '-std=c++17', '-O3', '-fno-fast-math', '-ffp-contract=off',
           '-Wall', '-Wextra', '-Wpedantic', '-Werror', '-fopenmp',
           '-I'+str(assembled / 'third_party'), '-I'+str(assembled / 'tools/sam_qr_experiment'),
           str(assembled / 'tools/sam_qr_experiment/benchmark.cc'), '-o', str(output / 'qr-benchmark')] + libraries
with (output / 'build.log').open('w') as log:
    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
hash_file = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
identity = dict(command=command, executable_sha256=hash_file(output / 'qr-benchmark'),
                source_sha256={p.name: hash_file(p) for p in source.iterdir() if p.suffix in ('.h', '.cc', '.py', '.sh')},
                libraries={arg: hash_file(pathlib.Path(arg)) for arg in libraries if arg.startswith('/')})
(output / 'build-identity.json').write_text(json.dumps(identity, indent=2)+'\n')
with (output / 'ldd.txt').open('w') as log:
    subprocess.run(['ldd', str(output / 'qr-benchmark')], stdout=log, check=True)
print('BUILD_PASSED', identity['executable_sha256'], flush=True)

"""Use yesterday's frozen assembled-source inputs and original object files."""
import hashlib
import json
import pathlib
import shutil
import subprocess

home = pathlib.Path.home() / 'mzn'
base = home / 'runs/SAM-subspace-20261112'
root = home / 'runs/SAM-qr-mpi-20261113'
jobs = home / 'jobs/SAM/SAM-qr-mpi-20261113'
root.mkdir(exist_ok=False)
source = root / 'source'
source.mkdir()
for name in ('common', 'circuit'):
    shutil.copytree(base / 'source' / name, source / name)
shutil.copy2(base / 'source/source_tree.py', source / 'source_tree.py')
for name in ('subspace_profile.h', 'subspace_profile.cc'):
    shutil.copy2(jobs / name, source / 'circuit/tools/sam_z7_kernel_bench' / name)
subprocess.run(['python3', 'source_tree.py', 'circuit'], cwd=source, check=True)
build = json.loads((base / 'build-commands.json').read_text())
build['cwd'] = str(source / 'build/circuit-source')
for command in build['commands']:
    for i, arg in enumerate(command):
        if arg in [str(base / x) for x in ('profile-partial.o', 'profile-mpi.o', 'sam-profile.out')]:
            command[i] = str(root / pathlib.Path(arg).name)
build['commands'][-1].insert(1, '-Wl,--wrap=pzgeqrf_,--wrap=pzungqr_,--wrap=pzgemr2d_')
(root / 'build-commands.json').write_text(json.dumps(build, indent=2) + '\n')
paths = [source / 'common/sam/platform/zn_randomized_svd.h']
paths += list((source / 'circuit/tools/sam_z7_kernel_bench').glob('subspace_profile.*'))
(root / 'source-hashes.json').write_text(json.dumps({str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, indent=2) + '\n')
print(root)

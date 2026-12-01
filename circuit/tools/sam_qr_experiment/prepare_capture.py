"""Prepare extraction from the validated, frozen November 13 profile source."""
import hashlib
import json
import pathlib
import shutil
import subprocess

home = pathlib.Path.home() / 'mzn'
base = home / 'runs/SAM-qr-mpi-20261113'
root = home / 'runs/SAM-qr-experiment-20261113'
jobs = home / 'jobs/SAM/SAM-qr-experiment-20261113'
root.mkdir(exist_ok=False)
source = root / 'capture-source'
source.mkdir()
for name in ('common', 'circuit'):
    shutil.copytree(base / 'source' / name, source / name)
shutil.copy2(base / 'source/source_tree.py', source / 'source_tree.py')
suite = source / 'circuit/tools/sam_qr_experiment'
suite.mkdir(exist_ok=True)
shutil.copy2(jobs / 'capture.h', suite / 'capture.h')
header = source / 'common/sam/platform/zn_randomized_svd.h'
text = header.read_text()
assert text.count('sam_subspace_profile::Run profile(s,a,width,first_power,power_steps);') == 1
text = text.replace('sam_subspace_profile::Run profile(s,a,width,first_power,power_steps);',
                    'sam_subspace_profile::Run profile(s,a,width,first_power,power_steps);\n'
                    '    static thread_local Size capture_sequence=0; const Size capture_id=capture_sequence++;')
for phase, matrix in [('QrZ', 'z'), ('QrY', 'y')]:
    token = '      profile.Measure('+phase+',[&]{'
    assert text.count(token) == 1
    text = text.replace(token, '      sam_qr_capture::Capture(s,'+matrix+',capture_id,step,first_power,power_steps,"'+matrix+'");\n'+token)
header.write_text('#include "tools/sam_qr_experiment/capture.h"\n'+text)
subprocess.run(['python3', 'source_tree.py', 'circuit'], cwd=source, check=True)
build = json.loads((base / 'build-commands.json').read_text())
build['cwd'] = str(source / 'build/circuit-source')
for command in build['commands']:
    for i, arg in enumerate(command):
        if arg in [str(base / x) for x in ('profile-partial.o', 'profile-mpi.o', 'sam-profile.out')]:
            command[i] = str(root / pathlib.Path(arg).name)
(root / 'capture-build.json').write_text(json.dumps(build, indent=2)+'\n')
(root / 'capture-source-sha256.json').write_text(json.dumps({str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in (header, suite / 'capture.h')}, indent=2)+'\n')
print(root)

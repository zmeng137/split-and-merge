"""Incrementally build only measurement using the shared, externally locked cache."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.sam_integrated.build import sync
from sam_lingsheng.validation.bundle import verify_tree, sha256
from tools.sam_auto.io import require, write_json


def build(cache, jobs):
    require(jobs > 0, 'invalid build concurrency')
    manifest = verify_tree(ROOT)
    receipt = ROOT / 'measurement-build.json'
    name = 'bin/sam-measure-bench.out'
    if receipt.exists():
        value = json.loads(receipt.read_text())
        require(value['manifest_sha256'] == sha256(ROOT / 'package-manifest.json'), 'build manifest differs')
        require(value['binaries'] == {name: sha256(ROOT / name)}, 'compiled measurement executable differs')
        print('Existing measurement build verified', flush=True)
        return
    source, changed = sync(cache.resolve(), manifest)
    command = ['make', '-f', 'tools/sam_measure_bench/build.mk',
               '-f', 'tools/sam_integrated/measurement-lingsheng.mk',
               'BUILD=build/measurement', 'EXE=' + name, '-j' + str(jobs), 'all']
    log = ROOT / 'build-measurement.log'
    with log.open('a') as stream:
        stream.write(json.dumps(command) + '\n'); stream.flush()
        subprocess.run(command, cwd=source, stdout=stream, stderr=subprocess.STDOUT, check=True)
    binary = ROOT / name
    require(not binary.exists(), 'unexpected executable without matching build receipt')
    binary.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / name, binary); binary.chmod(0o555)
    shutil.copyfile(source / 'provider-receipt.json', ROOT / 'provider-receipt.json')
    write_json(receipt, dict(schema='sam.measurement.build.v1',
        manifest_sha256=sha256(ROOT / 'package-manifest.json'), build_cache=str(cache.resolve()),
        changed_source_files=changed, commands=[command], logs=[str(log)], binaries={name: sha256(binary)},
        dependency_policy='persistent source timestamps, compiler/flags context, make MMD dependencies; measurement only'))
    print('Measurement executable built; circuit and overlap targets were not invoked', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    build(args.cache, args.jobs)

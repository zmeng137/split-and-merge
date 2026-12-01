"""Hash-synchronize a stable build tree; preserve unchanged source/object timestamps."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sam_lingsheng.validation.bundle import verify_tree, sha256
from tools.sam_auto.io import require, write_json


def sync(cache, manifest):
    cache.mkdir(parents=True, exist_ok=True)
    require(not cache.is_symlink(), 'build cache cannot be linked')
    source = cache / 'source'; source.mkdir(exist_ok=True)
    receipt = cache / 'source-files.json'
    previous = json.loads(receipt.read_text()) if receipt.exists() else {}
    changed = []
    for name, facts in manifest['files'].items():
        if name.startswith('cases/') or name == 'SOURCE_SNAPSHOT.json': continue
        path = source / name
        require(not path.is_symlink() and path.resolve().is_relative_to(source.resolve()), 'linked build source')
        if not path.is_file() or sha256(path) != facts['sha256']:
            path.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT / name, path); changed.append(name)
    for name in sorted(set(previous) - set(manifest['files'])):
        path = source / name
        require(path.resolve().is_relative_to(source.resolve()) and not path.is_symlink(), 'unsafe stale source path')
        if path.is_file(): path.unlink()
    receipt.write_text(json.dumps(manifest['files'], indent=2)+'\n')
    return source, changed


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=4);a=p.parse_args()
    require(a.jobs>0,'invalid build concurrency'); manifest=verify_tree(ROOT)
    from sam_lingsheng.validation import campaign
    require(tuple(campaign.BINARIES[:2]) == ('sam.out', 'sam-context.out'),
            'deployment campaign must register sam.out and sam-context.out; rebuild the deployment adapter')
    existing=ROOT/'integrated-build.json'
    if existing.exists():
        value=json.loads(existing.read_text())
        require(value['manifest_sha256']==sha256(ROOT/'package-manifest.json'),'existing build manifest differs')
        for name,h in value['binaries'].items():require(sha256(ROOT/name)==h,'existing executable differs')
        print('Verified existing integrated build; no recompilation');return
    source, changed=sync(a.cache.resolve(),manifest)
    binaries=('sam.out','sam-context.out',
              'bin/sam-measure-bench.out','bin/sam-checkpoint-overlap.out')
    commands=[['make','-f','Makefile','-f','config/lingsheng.mk','-f','sam_lingsheng/validation/site.mk',
       '-f','sam_lingsheng/validation/telemetry.mk','SAM_LINGSHENG_OPT_LEVEL=3',
       'SAM_LINGSHENG_SOURCE_COMMIT='+manifest['source_commit'],'-j'+str(a.jobs),'sam-lingsheng-validation-binaries'],
      ['make','-f','tools/sam_measure_bench/build.mk','-f','tools/sam_integrated/measurement-lingsheng.mk',
       'BUILD=build/measurement','EXE=bin/sam-measure-bench.out','-j'+str(a.jobs),'all'],
      ['make','-f','tools/sam_checkpoint_overlap/build.mk','-f','tools/sam_integrated/overlap-lingsheng.mk',
       'BUILD=build/overlap','EXE=bin/sam-checkpoint-overlap.out','-j'+str(a.jobs),'all']]
    logs=[]
    for module,command in zip(('circuit','measurement','overlap'),commands):
        log=ROOT/('build-'+module+'.log');logs.append(str(log))
        with log.open('a') as stream:
            stream.write(json.dumps(command)+'\n');stream.flush()
            subprocess.run(command,cwd=source,stdout=stream,stderr=subprocess.STDOUT,check=True)
    for name in binaries:
        target=ROOT/name;target.parent.mkdir(parents=True,exist_ok=True)
        require(not target.exists(),'unexpected existing executable: '+name)
        shutil.copyfile(source/name,target);target.chmod(0o555)
    shutil.copyfile(source/'provider-receipt.json',ROOT/'provider-receipt.json')
    campaign.record_build(ROOT)
    write_json(existing,dict(schema='sam.integrated.build.v1',manifest_sha256=sha256(ROOT/'package-manifest.json'),
        build_cache=str(a.cache.resolve()), changed_source_files=changed, commands=commands,logs=logs,
        binaries={n:sha256(ROOT/n) for n in binaries},
        dependency_policy='persistent source timestamps, compiler/flags context, make MMD dependencies; no forced rebuild'))
    print('Integrated production binaries built and receipts verified')


if __name__=='__main__':main()

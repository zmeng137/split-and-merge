#!/usr/bin/env python3
"""Snapshot existing diagnostic bytes, excluding MPS/checkpoints and node access."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
import time

ROOT_NAMES = {'user.json','job.json','plan.json','plan.json.job.json','deployment.json',
    'verified-resources.json','attempt.json','discovery.json','site.json',
    'launch-options.json','planning-command.json','sam-command.json',
    'planning.log','sam.log','sam.json','qualify.log','qualify.json','result.json',
    'observations.json','memory-contract.json','submission.json','submission-started.json',
    'run-started.json','submit.sh','launch.sh','environment.log'}
DIAGNOSTIC_DIRS = {'live','profile','io-memory','qualify-progress'}


class SnapshotReader:
    def __init__(self, stream):
        self.stream=stream
        self.digest=hashlib.sha256()
    def read(self,n):
        data=self.stream.read(n)
        self.digest.update(data)
        return data


def collect(attempt,output):
    attempt,output=Path(attempt).resolve(strict=True),Path(output).absolute()
    if output.resolve().is_relative_to(attempt):
        raise ValueError('diagnostic archive must be outside the attempt')
    candidates=[]
    for path in sorted(attempt.rglob('*')):
        relative=path.relative_to(attempt)
        if not (relative.as_posix() in ROOT_NAMES or relative.parts[0] in DIAGNOSTIC_DIRS):
            continue
        if path.is_symlink() or any(p.is_symlink() for p in path.parents if p!=attempt and attempt in p.parents):
            continue
        if path.is_file():
            size=path.stat().st_size
            if size>512<<20:
                raise ValueError('diagnostic file exceeds 512 MiB: '+str(relative))
            candidates.append((path,relative.as_posix(),size))
    if sum(size for _,_,size in candidates)>2<<30:
        raise ValueError('diagnostic snapshot exceeds 2 GiB; select evidence manually')
    manifest=dict(schema='sam.diagnostics-snapshot.v1',attempt=str(attempt),
        created_unix_seconds=time.time(),files={},
        scope='per-file length frozen before copy; live files may advance; not a synchronized checkpoint')
    with output.open('xb') as sink,tarfile.open(fileobj=sink,mode='w:gz') as archive:
        for path,name,size in candidates:
            info=tarfile.TarInfo(name);info.size=size;info.mode=0o600
            with path.open('rb') as source:
                reader=SnapshotReader(source);archive.addfile(info,reader)
            manifest['files'][name]=dict(bytes=size,sha256=reader.digest.hexdigest())
        raw=(json.dumps(manifest,indent=2)+'\n').encode()
        info=tarfile.TarInfo('DIAGNOSTICS_MANIFEST.json');info.size=len(raw);info.mode=0o600
        archive.addfile(info,io.BytesIO(raw))
    digest=hashlib.sha256()
    with output.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):digest.update(block)
    return dict(archive=str(output),bytes=output.stat().st_size,sha256=digest.hexdigest(),files=len(candidates))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(collect(args.attempt,args.output),indent=2))


if __name__=='__main__': main()

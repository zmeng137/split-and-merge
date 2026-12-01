"""Archive replay evidence without matrix binaries, executables or build trees."""
import hashlib
import json
import pathlib
import sys
import tarfile

root=pathlib.Path(sys.argv[1]).resolve()
for name in ('capture.exit','suite.exit','build-qualification.exit'):
    assert (root/name).read_text().strip()=='0',name
study=root/'study-v1'
files=[p for p in study.iterdir() if p.is_file() and p.suffix in ('.json','.jsonl','.md','.csv','.txt')]
files+=list((study/'source-snapshot').iterdir())
files+=[root/'corpus/manifest.json',root/'corpus/scaling-manifest.json',study/'controls/manifest.json',
        root/'capture-source-sha256.json',root/'capture-run/config.json',root/'capture-run/result/acceptance.json',
        root/'capture-run/result/moments.jsonl',root/'capture-run/result/rank-000000/splits.jsonl',
        root/'assembled-build/build-identity.json',root/'assembled-build/controls-r32.jsonl',root/'analyzer-tests.log']
files+=list(root.glob('*scheduler.json'))
warnings={}
for path in study.glob('*.log'):
    counts={}
    for line in path.read_text().splitlines():
        if line.startswith('KML INFORM:'):counts[line]=counts.get(line,0)+1
    if counts:warnings[path.name]=counts
(study/'vendor-notices.json').write_text(json.dumps(warnings,indent=2)+'\n')
files.append(study/'vendor-notices.json')
files=sorted(set(files))
manifest={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
(root/'evidence-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
with tarfile.open(root/'evidence.tar.gz','w:gz') as archive:
    for path in files+[root/'evidence-manifest.json']:
        archive.add(path,arcname=str(path.relative_to(root)))
digest=hashlib.sha256((root/'evidence.tar.gz').read_bytes()).hexdigest()
(root/'evidence.sha256').write_text(digest+'  evidence.tar.gz\n')
print('EVIDENCE_SHA256',digest)

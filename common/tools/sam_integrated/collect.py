"""Collect bounded scalar results/profiler records, without checkpoint payloads."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import stat
import tarfile


def collect(controller, destination):
    controller = controller.resolve(strict=True)
    pointer = json.loads((controller / 'run.json').read_text())
    state = Path(pointer['state']).resolve(strict=True)
    receipt = state / 'integrated.json'
    if hashlib.sha256(receipt.read_bytes()).hexdigest() != pointer['receipt_sha256']:
        raise ValueError('run pointer differs from receipt')
    run = json.loads(receipt.read_text())
    package = Path(run['package']).resolve(strict=True)
    candidates = [('controller/' + p.name, p) for p in controller.iterdir() if p.is_file()]
    candidates += [('run/' + p.relative_to(state).as_posix(), p)
                   for p in state.rglob('*') if p.suffix in ('.json', '.jsonl', '.log', '.md', '.bits')
                   or p.name in ('samples.txt', 'SUCCESS', 'COMPLETE')]
    candidates += [('package/' + p.name, p) for p in package.iterdir()
                   if p.suffix in ('.json', '.log')]
    manifest = dict(collected=[], skipped=[], total_bytes=0)
    with destination.open('xb') as stream, tarfile.open(fileobj=stream, mode='w:gz') as archive:
        for name, path in candidates:
            try:
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or path.is_symlink():
                    raise ValueError('not a regular file')
                if info.st_size > 64 << 20 or manifest['total_bytes'] + info.st_size > 512 << 20:
                    raise ValueError('diagnostic size limit')
                with path.open('rb') as source:
                    data = source.read(info.st_size)
                item = tarfile.TarInfo(name); item.size = len(data); item.mode = 0o600
                archive.addfile(item, io.BytesIO(data))
                manifest['collected'].append(dict(file=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
                manifest['total_bytes'] += len(data)
            except (OSError, ValueError) as error:
                manifest['skipped'].append(dict(file=name, reason=str(error)))
        data = (json.dumps(manifest, indent=2) + '\n').encode()
        item = tarfile.TarInfo('snapshot-manifest.json'); item.size = len(data)
        archive.addfile(item, io.BytesIO(data))
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    with Path(str(destination) + '.sha256').open('x', encoding='ascii') as stream:
        stream.write(digest + '  ' + destination.name + '\n')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    a = p.parse_args()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = a.controller.resolve().parent / ('sam-v13.1-result-' + stamp + '.tar.gz')
    result = collect(a.controller, destination)
    print('RESULT_ARCHIVE=' + str(destination))
    print('files=%d bytes=%d skipped=%d' % (len(result['collected']), result['total_bytes'], len(result['skipped'])))


if __name__ == '__main__':
    main()

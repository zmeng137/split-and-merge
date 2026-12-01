"""Read-only bounded snapshot of measurement diagnostics; never reads MPS data."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import stat
import tarfile

MAX_FILE = 32 << 20
MAX_TOTAL = 512 << 20


def collect(package, destination):
    package = package.resolve(strict=True)
    state = Path(str(package) + '-runs')
    candidates = [('package/' + name, package / name) for name in
                  ('measurement-package.json', 'build-receipt.json', 'provider-receipt.json', 'build.log')]
    candidates += [('controller.log', Path(str(package) + '-controller.log'))]
    candidates += [(name, Path(str(package) + '-' + name)) for name in
                   ('controller.json', 'controller-status.json')]
    candidates += [('run/' + path.relative_to(state).as_posix(), path)
                   for path in sorted(state.rglob('*'))
                   if path.suffix in {'.md', '.json', '.jsonl', '.log'}]
    manifest = {'schema': 'sam.measurement.diagnostic_snapshot.v1',
                'collected': [], 'skipped': [], 'total_bytes': 0}
    with destination.open('xb') as output, tarfile.open(fileobj=output, mode='w:gz') as archive:
        for name, path in candidates:
            try:
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError('not a regular file')
                if info.st_size > MAX_FILE or manifest['total_bytes'] + info.st_size > MAX_TOTAL:
                    raise ValueError('diagnostic size limit')
                # Bounded read captures only the length observed at entry.
                with path.open('rb') as source:
                    data = source.read(info.st_size)
                item = tarfile.TarInfo(name)
                item.size = len(data)
                item.mode = 0o600
                archive.addfile(item, io.BytesIO(data))
                manifest['collected'].append({'file': name, 'bytes': len(data),
                                               'sha256': hashlib.sha256(data).hexdigest()})
                manifest['total_bytes'] += len(data)
            except (OSError, ValueError) as error:
                manifest['skipped'].append({'file': name, 'reason': str(error)})
        data = (json.dumps(manifest, indent=2) + '\n').encode()
        item = tarfile.TarInfo('snapshot-manifest.json')
        item.size = len(data)
        archive.addfile(item, io.BytesIO(data))
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    with Path(str(destination) + '.sha256').open('x', encoding='ascii') as output:
        output.write(digest + '  ' + destination.name + '\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    args = parser.parse_args()
    package = args.package.resolve(strict=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = package.parent / (package.name + '-profile-' + stamp + '.tar.gz')
    manifest = collect(package, destination)
    print('RESULT_ARCHIVE=' + str(destination))
    print('files=%d bytes=%d skipped=%d' %
          (len(manifest['collected']), manifest['total_bytes'], len(manifest['skipped'])))


if __name__ == '__main__':
    main()

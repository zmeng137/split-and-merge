#!/usr/bin/env python3
"""Update or verify the source manifest against staged Git blobs.

Stage intended source changes first. Reading the index, rather than worktree
bytes, makes hashes independent of checkout line-ending conversion.
"""
import argparse
import ast
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'SOURCE-MANIFEST.json'


def git(*args, **kwargs):
    return subprocess.check_output(
        ['git', '-c', 'safe.directory=' + ROOT.as_posix(), '-C', str(ROOT), *args],
        **kwargs)


def inventory():
    entries = []
    for item in git('ls-files', '--stage', '-z').split(b'\0'):
        if not item:
            continue
        metadata, name = item.split(b'\t', 1)
        mode, oid, stage = metadata.decode().split()
        if stage != '0' or mode not in ('100644', '100755'):
            raise ValueError('unmerged or nonregular tracked file: ' + name.decode())
        path = name.decode('utf-8')
        if path != MANIFEST:
            entries.append((path, oid))
    entries.sort()
    payload = git('cat-file', '--batch', input=(''.join(oid + '\n' for _, oid in entries)).encode())
    cursor = 0
    files = []
    for path, oid in entries:
        end = payload.index(b'\n', cursor)
        actual, kind, size = payload[cursor:end].decode().split()
        if actual != oid or kind != 'blob':
            raise ValueError('unexpected Git object: ' + path)
        cursor = end + 1
        data = payload[cursor:cursor + int(size)]
        cursor += int(size) + 1
        if path.endswith('.py'):
            ast.parse(data.decode('utf-8-sig'), filename=path)
        elif path.endswith('.json'):
            json.loads(data)
        files.append({'path': path, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
    if cursor != len(payload):
        raise ValueError('unexpected trailing Git blob output')
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--revision', help='Required with --write; names this source version.')
    args = parser.parse_args()
    target = ROOT / MANIFEST
    manifest = json.loads(target.read_bytes())
    files = inventory()
    evidence_root = manifest['external_evidence_root'].rstrip('/') + '/'
    evidence = [{**entry, 'path': entry['path'][len(evidence_root):]}
                for entry in files if entry['path'].startswith(evidence_root)]
    if args.write:
        if not args.revision:
            parser.error('--write requires --revision')
        manifest.update(
            revision=args.revision, date=datetime.date.today().isoformat(),
            parent_commit=git('rev-parse', 'HEAD').decode().strip(),
            validation_basis='Inventory matches staged Git blobs. Numerical evidence is retained under records; complete CI must pass on the current PR head.',
            files=files, external_evidence=evidence,
            publication={'scope': args.revision,
                         'merge_gate': 'Successful complete Gitea CI for the exact current PR head',
                         'scientific_validation': 'See retained records; build CI is not an HPC trajectory validation'})
        target.write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))
    else:
        if manifest['files'] != files or manifest['external_evidence'] != evidence:
            raise SystemExit('Manifest differs from staged tree; stage changes, regenerate, then stage SOURCE-MANIFEST.json.')
    print('PASS: {} tracked files, {} retained evidence files, Python AST and JSON'.format(len(files), len(evidence)))


if __name__ == '__main__':
    main()

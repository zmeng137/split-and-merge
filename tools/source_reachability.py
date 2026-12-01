#!/usr/bin/env python3
"""Report C/C++ sources that no build, test or script can reach.

Roots are translation units named in any build file, script or JSON, or pulled
in by a Makefile wildcard. Reachability follows the preprocessor include graph
(``g++ -MM -MG``, which tolerates absent MPI/ScaLAPACK headers) inside each
assembled source view, so the result is valid without the native toolchain.
The analysis over-approximates roots, so it can only under-report dead files.
"""
import argparse
import fnmatch
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ('.cc', '.h', '.hpp', '.inc')
TEXT = ('.mk', '.py', '.sh', '.json', '.ps1', 'Makefile', '.yml')
VIEWS = ('circuit', 'measurement')
INVENTORIES = {'SOURCE-MANIFEST.json', 'CURRENT.json'}
MACROS = ['-DSAM_LOCAL_MATH_BACKEND_SYSTEM=1', '-DSAM_CHECKPOINT_OPENSSL=1',
          '-DSAM_MEASUREMENT_SCALAPACK_ENABLED=1', '-DOMPI_SKIP_MPICXX=1']


def tracked():
    out = subprocess.check_output(['git', '-C', str(ROOT), 'ls-files', '-z'])
    return [p for p in out.decode().split('\0') if p]


def view_path(path):
    """Return (view, path inside the assembled view) for a tracked path."""
    top, _, rest = path.partition('/')
    if top == 'common':
        return [(v, rest) for v in VIEWS]
    if top in VIEWS:
        return [(top, rest)]
    return []


def referenced_names(files):
    """Return path-qualified names, (directory, bare name) pairs and globs."""
    qualified, local, globs = set(), set(), set()
    for path in files:
        if not (path.endswith(TEXT) or Path(path).name == 'Makefile'):
            continue
        if path in INVENTORIES or path.startswith('records/') or 'source-manifest' in path:
            continue  # hash inventories list every file; they consume nothing
        text = (ROOT / path).read_text(encoding='utf-8', errors='replace')
        for name in re.findall(r'[\w./-]+\.(?:cc|cpp)\b', text):
            name = name.lstrip('./')
            if '/' in name:
                qualified.add(name)
            else:
                local.add((str(Path(path).parent), name))
        globs |= set(re.findall(r'wildcard\s+([^\s)]+\.cc)', text))
    return qualified, local, globs


def includes(view_root, unit):
    cmd = ['g++', '-std=c++17', '-MM', '-MG', '-I.', '-Isam', '-Ithird_party',
           *MACROS, unit]
    try:
        out = subprocess.run(cmd, cwd=view_root, capture_output=True, text=True,
                             timeout=120).stdout
    except subprocess.TimeoutExpired:
        return set()
    deps = out.replace('\\\n', ' ').split(':', 1)[-1].split()
    return {d[2:] if d.startswith('./') else d for d in deps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', help='write the full report here')
    args = parser.parse_args()
    files = tracked()
    for view in VIEWS:
        subprocess.check_call(['python3', '-B', str(ROOT / 'source_tree.py'), view],
                              cwd=ROOT, stdout=subprocess.DEVNULL)
    qualified, local, globs = referenced_names(files)
    code = [p for p in files if p.endswith(CODE)]
    roots = {v: set() for v in VIEWS}
    for path in code:
        if not path.endswith('.cc'):
            continue
        hit = (any(('/' + path).endswith('/' + n) for n in qualified)
               or (str(Path(path).parent), Path(path).name) in local)
        for view, inner in view_path(path):
            if hit or any(fnmatch.fnmatch(inner, g) for g in globs):
                roots[view].add(inner)
    reached = {v: set(r) for v, r in roots.items()}
    with ThreadPoolExecutor(max_workers=32) as pool:
        for view in VIEWS:
            base = ROOT / 'build' / f'{view}-source'
            for deps in pool.map(lambda u: includes(base, u), sorted(roots[view])):
                reached[view] |= deps
    dead = []
    for path in code:
        homes = view_path(path)
        if homes and not any(inner in reached[v] for v, inner in homes):
            dead.append(path)
    lines = {p: sum(1 for _ in open(ROOT / p, 'rb')) for p in dead}
    print(f'{len(code)} code files in common/circuit/measurement and others; '
          f'{len(dead)} unreachable, {sum(lines.values())} lines')
    for path in sorted(dead):
        print(f'{lines[path]:7d} {path}')
    if args.json:
        Path(args.json).write_text(json.dumps({'dead': sorted(dead),
                                               'roots': {v: sorted(r) for v, r in roots.items()}},
                                              indent=1))


if __name__ == '__main__':
    main()

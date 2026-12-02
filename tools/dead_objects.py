#!/usr/bin/env python3
"""List translation units that no binary needs.

Reads the gc_cxx.sh logs (objects linked per binary). For each binary, starts
from the object defining main and follows undefined-symbol references between
the linked objects (nm). An object never reached contributes nothing but its
static initializers; such objects are reported separately because a global
constructor could have a side effect. A source is unneeded when every binary
that links it does not reach it. Verify by removing it and rebuilding.
"""
import argparse
import collections
import subprocess
from pathlib import Path

from dead_functions import source


def symbols(obj):
    out = subprocess.run(['nm', '-g', '--defined-only', obj], capture_output=True, text=True).stdout
    defined = {l.split()[-1] for l in out.splitlines() if l.split() and l.split()[-2] not in ('U', 'w', 'v')}
    out = subprocess.run(['nm', '-u', obj], capture_output=True, text=True).stdout
    undefined = {l.split()[-1] for l in out.splitlines() if l.strip()}
    sections = subprocess.run(['readelf', '-SW', obj], capture_output=True, text=True).stdout
    return defined, undefined, '.init_array' in sections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', type=Path, nargs='+')
    args = parser.parse_args()
    cache, linked, needed = {}, collections.defaultdict(int), collections.defaultdict(int)
    init = set()
    for objects in sorted(o for d in args.logs for o in d.glob('*.objects')):
        objs = objects.read_text().split()
        for o in objs:
            if o not in cache:
                cache[o] = symbols(o)
        providers = {}
        for o in objs:
            for s in cache[o][0]:
                providers.setdefault(s, o)
        roots = [o for o in objs if 'main' in cache[o][0]]
        seen, stack = set(roots), list(roots)
        while stack:
            o = stack.pop()
            for s in cache[o][1]:
                p = providers.get(s)
                if p and p not in seen:
                    seen.add(p)
                    stack.append(p)
        for o in objs:  # the same source is compiled separately per build
            linked[source(o)] += 1
            needed[source(o)] += o in seen
            if cache[o][2]:
                init.add(source(o))
    dead = sorted(s for s in linked if needed[s] == 0)
    for s in dead:
        print(('init ' if s in init else '     ') + s)
    print(f'{len(dead)} of {len(linked)} linked sources are never needed '
          f'({sum(s in init for s in dead)} have static initializers)')


if __name__ == '__main__':
    main()

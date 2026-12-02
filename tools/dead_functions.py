#!/usr/bin/env python3
"""List functions that no production binary keeps after linker garbage collection.

Reads the logs written by tools/gc_cxx.sh: for each linked binary, the object
files it used and the sections the linker removed. A function section is dead
only if every binary that links an object containing it removed it; inline and
template functions (one COMDAT section per object) are matched by symbol name.
Output groups dead functions by the source file that defines them.
"""
import argparse
import collections
import json
import re
import subprocess
from pathlib import Path

BUILD_DIRS = re.compile(r'^.*/(?:tmp/sam-lingsheng-product|objects|mobj|[^/]*-objects|\.measurement-bench-build)/')
REMOVED = re.compile(r"removing unused section '(\.text\.[^']+)' in file '([^']+)'")


def function_sections(obj):
    out = subprocess.run(['readelf', '-SW', obj], capture_output=True, text=True).stdout
    return {m.group(1) for m in re.finditer(r'\]\s+(\.text\.\S+)\s+PROGBITS', out)}


def source(obj):
    """Map an object file to the source path it was compiled from."""
    return BUILD_DIRS.sub('', obj)[:-2] + '.cc'


def demangle(names):
    out = subprocess.run(['c++filt'], input='\n'.join(names), capture_output=True, text=True).stdout
    return out.splitlines()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', type=Path, nargs='+', help='log directories from gc_cxx.sh')
    parser.add_argument('--show', type=int, default=0, help='print N dead functions per file')
    parser.add_argument('--json', type=Path, help='write [{symbol, name, sources}] here')
    args = parser.parse_args()
    kept, linked, home = set(), set(), {}
    for objects in sorted(o for d in args.logs for o in d.glob('*.objects')):
        removed = collections.defaultdict(set)
        cwd = Path(objects.with_suffix('.cwd').read_text().strip())
        for line in (objects.with_suffix('.gc')).read_text().splitlines():
            m = REMOVED.search(line)
            if m:
                removed[str((cwd / m.group(2)).resolve())].add(m.group(1))
        for obj in objects.read_text().split():
            sections = function_sections(obj)
            for section in sections:
                home.setdefault(section, set()).add(obj)
            linked |= sections
            kept |= sections - removed[obj]
    dead = sorted(linked - kept)
    names = dict(zip(dead, demangle([s[len('.text.'):] for s in dead])))
    by_file = collections.defaultdict(list)
    for section in dead:
        sources = {source(obj) for obj in home[section]}
        # defined in several translation units => an inline/template header function
        by_file[sources.pop() if len(sources) == 1 else 'header (inline/template)'].append(names[section])
    if args.json:
        args.json.write_text(json.dumps([
            {'symbol': section[len('.text.'):], 'name': names[section],
             'sources': sorted({source(obj) for obj in home[section]})} for section in dead], indent=1))
    print(f'{len(linked)} function sections linked; {len(kept)} kept; {len(dead)} dead')
    for file, functions in sorted(by_file.items(), key=lambda kv: -len(kv[1])):
        print(f'{len(functions):5d}  {file}')
        for name in functions[:args.show]:
            print('         ' + name[:160])


if __name__ == '__main__':
    main()

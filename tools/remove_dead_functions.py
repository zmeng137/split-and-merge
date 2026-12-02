#!/usr/bin/env python3
"""Delete functions listed by tools/dead_functions.py --json from the sources.

Each translation unit is parsed with libclang inside an assembled source view
(build/gc/<component>) so includes resolve; definitions and declarations whose
mangled name is dead are removed from the canonical file under common/,
circuit/ or measurement/, together with an immediately preceding comment block.
Only files tracked in this repository are edited. Run the full test suite
afterwards; this tool proves nothing about correctness by itself.
"""
import argparse
import multiprocessing
import collections
import json
import re
import subprocess
from pathlib import Path

import clang.cindex as ci

ROOT = Path(__file__).resolve().parents[1]
VIEWS = {'circuit': ROOT / 'build/gc/circuit', 'measurement': ROOT / 'build/gc/measurement'}
ARGS = ['-x', 'c++', '-std=c++17', '-fopenmp', '-DSAM_LOCAL_MATH_BACKEND_SYSTEM=1',
        '-DOMPI_SKIP_MPICXX=1', '-DSAM_CHECKPOINT_OPENSSL=1', '-DSAM_MEASUREMENT_SCALAPACK_ENABLED=1',
        '-DSAM_JOB_ENTRY_NO_MAIN=1']
# Constructors, destructors and operators are never removed: deleting a special
# member's declaration changes which members the compiler generates implicitly.
KINDS = {ci.CursorKind.FUNCTION_DECL, ci.CursorKind.CXX_METHOD}
CODE_DIRS = ('common', 'circuit', 'measurement', 'pauli_propagation')


def normalize(symbol):
    """GCC emits C1/C2 (D0/D1/D2) variants; libclang reports one of them."""
    return re.sub(r'(C[123]|D[012])E', 'CE', symbol)


def system_includes():
    out = subprocess.run(['mpicxx', '--showme:incdirs'], capture_output=True, text=True).stdout.split()
    gcc = subprocess.run(['g++', '-E', '-x', 'c++', '-', '-v'], input='', capture_output=True,
                         text=True).stderr
    block = gcc.split('#include <...> search starts here:')[1].split('End of search list.')[0]
    return [f'-I{d}' for d in out] + [f'-isystem{d.strip()}' for d in block.splitlines() if d.strip()]


def canonical(view, path):
    """Map an assembled-view file back to the tracked file it was copied from."""
    try:
        rel = Path(path).resolve().relative_to(VIEWS[view].resolve())
    except ValueError:
        return None
    for top in (view, 'common'):
        candidate = ROOT / top / rel
        if candidate.is_file():
            return candidate
    return None


def comment_start(text, begin):
    """Extend `begin` back over attributes, whitespace and a // comment block above."""
    attribute = re.search(r'(\[\[[^\[\]]*\]\]\s*)+$', text[:begin])
    if attribute:  # libclang's extent starts after a leading [[...]] attribute
        begin = attribute.start()
    line_start = text.rfind('\n', 0, begin) + 1
    if text[line_start:begin].strip():
        return begin  # other code precedes the function on its line
    block = re.search(r'\n([ \t]*/\*(?:[^*]|\*(?!/))*\*/[ \t]*\n)$', text[:line_start])
    if block:  # a /* ... */ or /** ... */ block directly above
        line_start = block.start(1)
    while line_start > 0:
        previous = text.rfind('\n', 0, line_start - 1) + 1
        if not text[previous:line_start].lstrip().startswith('//'):
            break
        line_start = previous
    return line_start


def statement_end(text, finish):
    """Include a declaration's ';' and the rest of the line if nothing else is on it."""
    rest = text[finish:]
    stripped = rest.lstrip(' \t')
    if stripped.startswith(';'):
        finish += len(rest) - len(stripped) + 1
        rest = text[finish:]
    line_end = text.find('\n', finish)
    line_end = len(text) if line_end < 0 else line_end
    if not text[finish:line_end].strip():
        return min(line_end + 1, len(text))
    return finish


def merge(ranges):
    merged = []
    for begin, finish in sorted(ranges):
        if merged and begin <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], finish)
        else:
            merged.append([begin, finish])
    return merged


def scan(job):
    view, source, symbols, unused_lines = job
    symbols, unused_lines, root = set(symbols), set(unused_lines), VIEWS[view]
    main_file = str((root / source).resolve())
    tu = ci.Index.create().parse(str(root / source), args=ARGS + EXTRA + [
        f'-I{root}', f'-I{root / "sam"}', f'-isystem{root / "third_party"}'])
    spans, found = set(), set()
    for cursor in tu.cursor.walk_preorder():
        if cursor.kind not in KINDS or not cursor.location.file:
            continue
        try:
            symbol = normalize(cursor.mangled_name)
        except Exception:
            continue
        unused = (cursor.location.line in unused_lines
                  and str(Path(cursor.location.file.name).resolve()) == main_file)
        if unused:
            symbols.add(symbol)  # also drop this function's forward declarations
        if symbol not in symbols or cursor.spelling.startswith('operator'):
            continue
        target = canonical(view, cursor.extent.start.file.name)
        if target is None:
            continue
        spans.add((str(target), (cursor.extent.start.offset, cursor.extent.end.offset),
                   cursor.spelling, unused))
        if cursor.is_definition():
            found.add(symbol)
    return spans, found


UNUSED = re.compile(r"^([\w./-]+\.(?:cc|h|inc)):(\d+):\d+: (?:error|warning): .*(?:defined but not used|declared .static. but never defined)",
                    re.M)


def name_counts(blank=None):
    """Identifier occurrences across tracked C/C++ sources, ignoring comments
    and the byte ranges in blank ({path: [(begin, end)]}, i.e. dead code)."""
    blank = blank or {}
    files = subprocess.run(['git', '-C', str(ROOT), 'ls-files', *CODE_DIRS],
                           capture_output=True, text=True).stdout.split()
    counts = collections.Counter()
    for name in files:
        if name.endswith(('.cc', '.h', '.hpp', '.inc')):
            path = ROOT / name
            text = path.read_text(encoding='latin-1')
            for begin, end in sorted(blank.get(str(path), ()), reverse=True):
                text = text[:begin] + ' ' + text[end:]
            text = re.sub(r'//[^\n]*|/\*.*?\*/', ' ', text, flags=re.S)  # comments call nothing
            counts.update(re.findall(r'[A-Za-z_]\w*', text))
    return counts


EXTRA = []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dead', type=Path, nargs='?', help='JSON from dead_functions.py --json')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--unused-log', type=Path, nargs='*', default=[],
                        help="build logs (made in build/gc/<view>) whose \"defined but not used\" "
                             "diagnostics name functions to remove too (cascade after a pass)")
    args = parser.parse_args()
    dead = json.loads(args.dead.read_text()) if args.dead else []
    EXTRA.extend(system_includes())
    wanted = {normalize(d['symbol']) for d in dead}
    units = collections.defaultdict(set)
    for item in dead:
        for source in item['sources']:
            for view in VIEWS:
                if (VIEWS[view] / source).is_file():
                    units[(view, source)].add(normalize(item['symbol']))
    lines = collections.defaultdict(set)
    for log in args.unused_log:
        for m in UNUSED.finditer(log.read_text(errors='replace')):
            for view in VIEWS:
                if (VIEWS[view] / m.group(1)).is_file():
                    lines[(view, m.group(1))].add(int(m.group(2)))
                    break
    jobs = [(view, source, sorted(units.get((view, source), ())), sorted(lines.get((view, source), ())))
            for view, source in sorted(set(units) | set(lines))]
    with multiprocessing.Pool(min(48, len(jobs))) as pool:
        results = pool.map(scan, jobs)
    candidates = collections.defaultdict(set)  # name -> {(file, span)}
    local = set()  # (file, name) reported unused by the compiler: internal linkage
    found = set()
    for unit_spans, unit_found in results:
        for path, span, name, unused in unit_spans:
            candidates[name].add((path, span))
            if unused:
                local.add((path, name))
        found |= unit_found
    # Keep a function if its name occurs anywhere beyond its own definition and
    # declarations: a caller may sit in an unused inline function, a disabled
    # #if branch (KML, test hooks) or a live overload sharing the name.
    # Fixed point: a dead function stays only if its name occurs outside the
    # code being removed. References from other dead functions do not count,
    # so whole dead call chains go together; live overloads, templates and
    # disabled #if branches still keep a name alive.
    removable = set(candidates)
    while True:
        blank = collections.defaultdict(list)
        for name in removable:
            for path, span in candidates[name]:
                blank[str(Path(path).resolve())].append(span)
        counts = name_counts(blank)

        def referenced(name):
            files = {path for path, _ in candidates[name]}
            if len(files) == 1 and (next(iter(files)), name) in local:
                # internal linkage: only this file can refer to it
                path = next(iter(files))
                text = Path(path).read_text(encoding='latin-1')
                for begin, end in sorted(blank.get(str(Path(path).resolve()), ()), reverse=True):
                    text = text[:begin] + ' ' + text[end:]
                text = re.sub(r'//[^\n]*|/\*.*?\*/', ' ', text, flags=re.S)
                return re.search(r'\b%s\b' % re.escape(name), text) is not None
            return counts[name] > 0
        kept = {name for name in removable if referenced(name)}
        if not kept:
            break
        removable -= kept
    spans = collections.defaultdict(set)
    skipped = len(candidates) - len(removable)
    for name in removable:
        for path, span in candidates[name]:
            spans[Path(path)].add(span)
    print(f'{skipped} dead functions kept because their name is referenced elsewhere')
    removed = 0
    for path, ranges in sorted(spans.items()):
        text = path.read_text(encoding='latin-1')  # 1 char per byte: libclang offsets are bytes
        out, cursor = [], 0
        for begin, finish in merge(ranges):
            begin = comment_start(text, begin)
            finish = statement_end(text, finish)
            out.append(text[cursor:begin])
            cursor = finish
            removed += finish - begin
        out.append(text[cursor:])
        new = re.sub(r'\n[ \t]*\n([ \t]*\n)+', '\n\n', ''.join(out))  # collapse blank runs
        if not args.dry_run:
            path.write_text(new, encoding='latin-1')
        print(f'{len(text) - len(new):7d} bytes  {path.relative_to(ROOT)}')
    missing = wanted - found
    print(f'definitions found for {len(found)}/{len(wanted)} dead symbols; '
          f'{removed} bytes in {len(spans)} files'
          + (' (dry run)' if args.dry_run else ''))
    if missing:
        Path(ROOT / 'build/gc/not-found.json').write_text(json.dumps(sorted(missing), indent=0))


if __name__ == '__main__':
    main()

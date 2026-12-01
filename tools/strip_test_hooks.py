#!/usr/bin/env python3
"""Remove preprocessor branches guarded by *_TEST_HOOKS macros.

No build in this repository defines any *_TEST_HOOKS macro (the development
tests that did were never committed), so every branch they enable is dead.
Each #if/#ifdef/#elif that mentions such a macro is evaluated with the macro
undefined. Conditions that become constant are resolved and their branches
dropped or unwrapped; the one non-constant form, `X || defined(H)`, is
simplified to `X`. Any other form is reported and left untouched.
"""
import argparse
import itertools
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOOK = r'\w*TEST_HOOKS\w*'
DIRECTIVE = re.compile(r'^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$')


def evaluate(expression):
    """Return True/False if the condition is constant with hooks undefined, else None."""
    e = re.sub(r'defined\s*\(\s*%s\s*\)|defined\s+%s' % (HOOK, HOOK), ' 0 ', expression)
    e = re.sub(HOOK, ' 0 ', e)
    atoms = sorted(set(re.findall(r'defined\s*\(\s*\w+\s*\)|defined\s+\w+|\b[A-Za-z_]\w*\b(?:\s*[=!]=\s*\w+)?',
                                  e)) - {'and', 'or', 'not'})
    py = e.replace('&&', ' and ').replace('||', ' or ')
    py = re.sub(r'!(?!=)', ' not ', py)
    results = set()
    for values in itertools.product((False, True), repeat=len(atoms)):
        text = py
        for atom, value in sorted(zip(atoms, values), key=lambda av: -len(av[0])):
            text = text.replace(atom, f' {value} ')
        try:
            results.add(bool(eval(text, {'__builtins__': {}})))
        except Exception:
            return 'error'
    return results.pop() if len(results) == 1 else None


def simplify(expression):
    """`X || defined(HOOK)` -> `X` (the only non-constant form in the tree)."""
    out = re.sub(r'\s*\|\|\s*defined\s*\(\s*%s\s*\)' % HOOK, '', expression)
    return out if 'TEST_HOOKS' not in out else None


def logical_lines(text):
    """Yield (directive_or_None, raw_lines) joining backslash continuations."""
    lines = text.split('\n')
    i = 0
    while i < len(lines):
        raw = [lines[i]]
        if DIRECTIVE.match(lines[i]):
            while raw[-1].rstrip().endswith('\\') and i + 1 < len(lines):
                i += 1
                raw.append(lines[i])
            joined = ' '.join(line.rstrip().rstrip('\\') for line in raw)
            yield DIRECTIVE.match(joined), raw
        else:
            yield None, raw
        i += 1


def strip(text, path, problems):
    out = []
    # stack frames: dict(mode) where mode is 'keep' (unrelated group, copy as-is),
    # 'drop' (inside a false hook branch), 'unwrap' (hook group whose live branch is
    # emitted without directives), plus whether a live branch was already taken.
    stack = []

    def emitting():
        return all(frame['emit'] for frame in stack)

    for match, raw in logical_lines(text):
        if match is None:
            if emitting():
                out.extend(raw)
            continue
        kind, rest = match.group(1), match.group(2)
        if kind in ('if', 'ifdef', 'ifndef'):
            condition = {'if': rest, 'ifdef': f'defined({rest.strip()})',
                         'ifndef': f'!defined({rest.strip()})'}[kind]
            if not emitting() or 'TEST_HOOKS' not in condition:
                stack.append({'hook': False, 'emit': emitting() and True, 'outer': emitting(),
                              'taken': True, 'opened': True})
                if stack[-1]['outer']:
                    out.extend(raw)
                continue
            value = evaluate(condition)
            if value is None:
                simpler = simplify(rest)
                if simpler is None:
                    problems.append(f'{path}: unsupported condition: {condition.strip()}')
                    stack.append({'hook': False, 'emit': True, 'outer': True, 'taken': True,
                                  'opened': True})
                    out.extend(raw)
                    continue
                out.append(re.sub(r'#\s*if.*', '#if' + simpler, raw[0]) if len(raw) == 1 else
                           '#if' + simpler)
                stack.append({'hook': False, 'emit': True, 'outer': True, 'taken': True,
                              'opened': True})
                continue
            if value == 'error':
                problems.append(f'{path}: cannot evaluate: {condition.strip()}')
                stack.append({'hook': False, 'emit': True, 'outer': True, 'taken': True, 'opened': True})
                out.extend(raw)
                continue
            # hook group resolved: no directive emitted unless a later #elif must open one
            stack.append({'hook': True, 'emit': value, 'outer': True, 'taken': value, 'opened': False})
        elif kind == 'elif':
            frame = stack[-1]
            if not frame['hook']:
                if frame['outer']:
                    out.extend(raw)
                continue
            if frame['taken']:
                frame['emit'] = False
                continue
            condition = rest
            value = evaluate(condition) if 'TEST_HOOKS' in condition else None
            if value is True:
                frame.update(emit=True, taken=True)
            elif value is False:
                frame['emit'] = False
            else:  # unrelated #elif after a dropped hook branch becomes the group's #if
                out.append('#if' + condition)
                frame.update(hook=False, emit=True, taken=True, opened=True)
        elif kind == 'else':
            frame = stack[-1]
            if not frame['hook']:
                if frame['outer']:
                    out.extend(raw)
                frame['emit'] = frame['outer']
                continue
            frame['emit'] = not frame['taken']
            frame['taken'] = True
        else:  # endif
            frame = stack.pop()
            if not frame['hook'] and frame['outer'] and frame['opened']:
                out.extend(raw)
    if stack:
        problems.append(f'{path}: unbalanced conditionals')
    return '\n'.join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='report only')
    args = parser.parse_args()
    files = subprocess.run(['git', '-C', str(ROOT), 'ls-files', 'common', 'circuit', 'measurement',
                            'pauli_propagation'], capture_output=True, text=True).stdout.split()
    problems, changed, removed = [], 0, 0
    for name in files:
        path = ROOT / name
        if not name.endswith(('.cc', '.h', '.inc', '.hpp')):
            continue
        text = path.read_text(encoding='latin-1')
        if 'TEST_HOOKS' not in text:
            continue
        new = strip(text, name, problems)
        new = re.sub(r'\n[ \t]*\n([ \t]*\n)+', '\n\n', new)
        changed += 1
        removed += text.count('\n') - new.count('\n')
        if not args.check:
            path.write_text(new, encoding='latin-1')
    for problem in problems:
        print('WARN ' + problem)
    print(f'{changed} files, {removed} lines removed' + (' (check only)' if args.check else ''))
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())

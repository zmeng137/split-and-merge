"""Read this process's effective kernel cpuset; never change cgroup state.

Production subset of the established validation/cpu_allowance resolution:
v1 cpuset takes precedence on hybrid hosts; v2 may inherit a disabled
controller only with explicit subtree_control evidence at each parent.
"""
from pathlib import Path, PurePosixPath
import re

MAX_BYTES = 1 << 20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with Path(path).open(encoding='ascii') as stream:
        text = stream.read(MAX_BYTES + 1)
    require(len(text) <= MAX_BYTES, 'CPU permission source exceeds bound')
    return text.strip()


def cpu_list(text):
    require(isinstance(text, str) and len(text) <= MAX_BYTES, 'invalid CPU list')
    if not text.strip():
        return set()
    result = set()
    for item in text.strip().split(','):
        require(re.fullmatch(r'[0-9]+(?:-[0-9]+)?', item) is not None, 'invalid CPU list')
        ends = list(map(int, item.split('-')))
        first, last = ends[0], ends[-1]
        require(0 <= first <= last < MAX_BYTES, 'invalid CPU list range')
        result.update(range(first, last + 1))
    return result


def absolute(value):
    require(value.startswith('/') and not any(p in ('.', '..') for p in value.split('/'))
            and not any(ord(c) < 32 for c in value) and '\\' not in value,
            'unsafe cgroup permission path')
    return PurePosixPath(value)


def unescape(value):
    return re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), value)


def resolve(membership, mounts):
    candidates = {1: [], 2: []}
    for line in membership.splitlines():
        fields = line.split(':', 2)
        require(len(fields) == 3 and fields[0].isdigit(), 'invalid cgroup membership')
        if 'cpuset' in fields[1].split(','):
            candidates[1].append(fields[2])
        elif fields[:2] == ['0', '']:
            candidates[2].append(fields[2])
    version = 1 if candidates[1] else 2
    require(len(candidates[version]) == 1, 'missing or ambiguous cpuset membership')
    member = absolute(candidates[version][0])
    resolved = []
    for line in mounts.splitlines():
        before, separator, after = line.partition(' - ')
        left, right = before.split(), after.split()
        require(separator and len(left) >= 6 and len(right) >= 3, 'invalid cgroup mountinfo')
        matching = (right[0] == 'cgroup2' if version == 2 else
                    right[0] == 'cgroup' and 'cpuset' in right[2].split(','))
        if not matching:
            continue
        mount_root, point = absolute(unescape(left[3])), absolute(unescape(left[4]))
        try:
            relative = member.relative_to(mount_root)
        except ValueError:
            continue
        filename = 'cpuset.cpus.effective' if version == 2 else 'cpuset.effective_cpus'
        resolved.append((version, point, point/relative/filename))
    require(len(resolved) == 1, 'missing or ambiguous cpuset mount resolution')
    return resolved[0]


def effective_cpu_allowance(*, reader=read):
    membership = reader('/proc/self/cgroup')
    mounts = reader('/proc/self/mountinfo')
    require(max(len(membership), len(mounts)) <= MAX_BYTES, 'CPU permission source exceeds bound')
    version, boundary, source = resolve(membership, mounts)
    for _ in range(256):
        try:
            text = reader(str(source))
            break
        except FileNotFoundError:
            require(version == 2 and source.parent != boundary,
                    'effective cpuset unavailable at controller boundary')
            control = reader(str(source.parent.parent/'cgroup.subtree_control'))
            require(all(re.fullmatch('[a-z][a-z_]*', token) for token in control.split()) and
                    'cpuset' not in control.split(),
                    'effective cpuset absent despite enabled/invalid controller')
            source = source.parent.parent/'cpuset.cpus.effective'
    else:
        raise ValueError('cpuset hierarchy exceeds depth bound')
    cpus = cpu_list(text)
    require(cpus, 'empty effective cpuset')
    require(reader('/proc/self/cgroup') == membership and reader('/proc/self/mountinfo') == mounts
            and reader(str(source)) == text, 'effective cpuset changed during startup')
    return cpus, str(source)

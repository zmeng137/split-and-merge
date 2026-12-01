"""Read effective cpuset permission for this collector, never its affinity mask.

Only kernel effective files for unambiguously resolved cgroup v1/v2 membership
are supported. This observation does not establish later MPI ranks' cgroups.
"""
from pathlib import Path, PurePosixPath
import re

from tools.lingsheng_probe.lib.host_inventory import parse_cpu_list

SCHEMA = 'sam.validation-cpu-allowance.v1'
MEMBERSHIP = '/proc/self/cgroup'
MOUNTS = '/proc/self/mountinfo'
MAX_BYTES = 1 << 20


def _read_text(path):
    with Path(path).open(encoding='utf-8') as stream:
        text = stream.read(MAX_BYTES + 1)
    if len(text) > MAX_BYTES:
        raise ValueError('CPU allowance source exceeds bound')
    return text


def _path(value):
    if (not isinstance(value, str) or not value.startswith('/') or
            any(part in ('.', '..') for part in value.split('/')) or
            any(ord(char) < 32 for char in value) or '\\' in value):
        raise ValueError('unsafe CPU allowance path')
    return PurePosixPath(value)


def _unescape(value):
    # mountinfo escapes space, tab, newline and backslash as octal sequences.
    return re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), value)


def _resolve(membership, mounts):
    candidates = {1: [], 2: []}
    for line in membership.splitlines():
        fields = line.split(':', 2)
        if len(fields) != 3 or not fields[0].isdigit():
            raise ValueError('invalid CPU allowance cgroup membership')
        if 'cpuset' in fields[1].split(','):
            candidates[1].append((fields[2], line))
        elif fields[:2] == ['0', '']:
            candidates[2].append((fields[2], line))
    # On hybrid systems an explicit v1 cpuset controller owns this resource.
    version = 1 if candidates[1] else 2
    if len(candidates[version]) != 1:
        raise ValueError('missing or ambiguous CPU allowance membership')
    member, membership_record = candidates[version][0]
    member_path = _path(member)
    resolved = []
    for line in mounts.splitlines():
        before, separator, after = line.partition(' - ')
        left, right = before.split(), after.split()
        if not separator or len(left) < 6 or len(right) < 3:
            raise ValueError('invalid CPU allowance mountinfo')
        matching = (right[0] == 'cgroup2' if version == 2 else
                    right[0] == 'cgroup' and 'cpuset' in right[2].split(','))
        if not matching:
            continue
        mount_root, mount_point = _path(_unescape(left[3])), _path(_unescape(left[4]))
        try:
            relative = member_path.relative_to(mount_root)
        except ValueError:
            continue
        filename = 'cpuset.cpus.effective' if version == 2 else 'cpuset.effective_cpus'
        resolved.append(dict(cgroup_version=version, membership=member,
                             mount_root=str(mount_root), mount_point=str(mount_point),
                             source=str(mount_point / relative / filename),
                             membership_record=membership_record, mount_record=line))
    if len(resolved) != 1:
        raise ValueError('missing or ambiguous CPU allowance mount resolution')
    return resolved[0]


def _cpus(text):
    # Bound expansion before calling the shared Linux cpulist parser.
    if (not isinstance(text, str) or len(text) > MAX_BYTES or
            re.fullmatch(r'[0-9,\-\s]+', text) is None or
            any(len(item) > 7 or int(item) >= MAX_BYTES for item in re.findall(r'\d+', text))):
        raise ValueError('invalid CPU allowance CPU list')
    cpus = parse_cpu_list(text)
    if not cpus:
        raise ValueError('empty CPU allowance')
    return cpus


def _parent_permission(source, mount_point, control_value):
    directory = _path(source).parent
    if directory == _path(mount_point) or not directory.is_relative_to(_path(mount_point)):
        raise ValueError('CPU allowance cannot ascend beyond resolved mount')
    if (not isinstance(control_value, str) or len(control_value) > MAX_BYTES or
            any(re.fullmatch('[a-z][a-z_]*', item) is None for item in control_value.split()) or
            'cpuset' in control_value.split()):
        raise ValueError('CPU allowance child interface absent despite enabled/invalid controller')
    return str(directory.parent / 'cpuset.cpus.effective')


def _read_permission(resolved, read_text):
    source = resolved['source']
    inheritance = []
    for _ in range(256):
        try:
            return source, read_text(source), inheritance
        except FileNotFoundError:
            if resolved['cgroup_version'] != 2:
                raise
        directory = _path(source).parent
        if directory == _path(resolved['mount_point']):
            raise ValueError('CPU allowance effective file absent at mount boundary')
        control_source = str(directory.parent / 'cgroup.subtree_control')
        control_value = read_text(control_source)
        next_source = _parent_permission(source, resolved['mount_point'], control_value)
        # Disabled controllers create no child interface; retain proof at each hop.
        inheritance.append(dict(missing_source=source, control_source=control_source,
                                control_value=control_value))
        source = next_source
    raise ValueError('CPU allowance hierarchy exceeds depth bound')


def collect_effective_cpu_allowance(*, read_text=_read_text):
    """Observe this process's cpuset, retaining membership and mount evidence."""
    try:
        membership, mounts = read_text(MEMBERSHIP), read_text(MOUNTS)
        if max(len(membership), len(mounts)) > MAX_BYTES:
            raise ValueError('CPU allowance source exceeds bound')
        resolved = _resolve(membership, mounts)
        source, cpu_list, inheritance = _read_permission(resolved, read_text)
        cpus = _cpus(cpu_list)
        if (read_text(MEMBERSHIP) != membership or read_text(MOUNTS) != mounts or
                _read_permission(resolved, read_text) != (source, cpu_list, inheritance)):
            raise ValueError('CPU allowance changed during observation')
        resolved['source'] = source
        return dict(schema=SCHEMA, scope='collector_cgroup_only', status='observed',
                    cpus=cpus, cpu_list=cpu_list, membership_source=MEMBERSHIP,
                    mount_source=MOUNTS, inheritance=inheritance, **resolved)
    except (OSError, ValueError) as error:
        raise ValueError(f'effective CPU allowance unavailable: {error}') from error


def validated_allowance(document):
    """Validate the retained source contract before using its CPU permission."""
    evidence = document.get('effective_cpu_allowance')
    try:
        if (not isinstance(evidence, dict) or evidence.get('schema') != SCHEMA or
                evidence.get('scope') != 'collector_cgroup_only' or
                evidence.get('status') != 'observed' or
                evidence.get('membership_source') != MEMBERSHIP or
                evidence.get('mount_source') != MOUNTS):
            raise ValueError('missing or unsupported CPU allowance evidence')
        resolved = _resolve(evidence['membership_record'], evidence['mount_record'])
        source = resolved['source']
        inheritance = evidence.get('inheritance', [])
        if not isinstance(inheritance, list) or len(inheritance) >= 256:
            raise ValueError('invalid CPU allowance inheritance')
        for step in inheritance:
            if (resolved['cgroup_version'] != 2 or not isinstance(step, dict) or
                    step.get('missing_source') != source or
                    step.get('control_source') != str(_path(source).parent.parent / 'cgroup.subtree_control')):
                raise ValueError('invalid CPU allowance inheritance evidence')
            source = _parent_permission(source, resolved['mount_point'], step['control_value'])
        resolved['source'] = source
        if any(evidence.get(key) != value for key, value in resolved.items()):
            raise ValueError('inconsistent CPU allowance source evidence')
        cpus = _cpus(evidence['cpu_list'])
        if (not isinstance(evidence.get('cpus'), list) or
                any(type(cpu) is not int for cpu in evidence['cpus']) or
                evidence['cpus'] != cpus):
            raise ValueError('inconsistent CPU allowance CPU list')
        return set(cpus)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f'invalid effective CPU allowance: {error}') from error

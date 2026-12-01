"""Observe the cgroup paths used by the Task7C worker on one verified host."""

from pathlib import Path, PurePosixPath

from performance_rank_entry_ab import unescape_mount


def sample():
    """Use membership paths for worker config and mounted paths for counters."""
    try:
        membership = Path('/proc/self/cgroup').read_text().splitlines()
        mounts = Path('/proc/self/mountinfo').read_text().splitlines()
    except OSError as error:
        return dict(membership=None, domains=[], error=str(error))
    matches = []
    for stanza in membership:
        version, controllers, path = stanza.split(':', 2)
        if 'memory' in controllers.split(','):
            matches.insert(0, ('cgroup', path))
        elif version == '0' and not controllers:
            matches.append(('cgroup2', path))
    if not matches:
        return dict(membership=None, domains=[])
    version, raw = matches[0]
    path = PurePosixPath(raw)
    for mount in mounts:
        left, right = mount.split(' - ', 1)
        fields, fs = left.split(), right.split()
        if fs[0] != version or (version == 'cgroup' and 'memory' not in fs[2].split(',')):
            continue
        base = PurePosixPath(unescape_mount(fields[3]))
        if not path.is_relative_to(base):
            continue
        root = Path(unescape_mount(fields[4]))
        domains = []
        names = (('memory.max', 'memory.current', 'memory.peak', 'memory.events') if version == 'cgroup2' else
                 ('memory.limit_in_bytes', 'memory.usage_in_bytes', 'memory.max_usage_in_bytes',
                  'memory.failcnt', 'memory.oom_control'))
        for group in (path, *path.parents):
            if not group.is_relative_to(base):
                break
            folder = root / group.relative_to(base).as_posix()
            values, errors = {}, {}
            for name in names:
                try:
                    values[name] = (folder / name).read_text().strip()
                except OSError as error:
                    errors[name] = str(error)
            domains.append(dict(path=group.as_posix(), version=version, values=values, errors=errors,
                                limit=values.get(names[0])))
        return dict(membership=raw, domains=domains)
    return dict(membership=raw, domains=[], error='no mounted memory controller for active membership')

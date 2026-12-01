"""Conservative single-host admission; no LingSheng N/R/T table is used."""
import os
from pathlib import Path
import platform
import re

from sam_auto.io import require

GIB = 1 << 30


def cgroup_remaining(leaf, mount, version):
    leaf, mount = Path(leaf).resolve(), Path(mount).resolve()
    require(leaf == mount or mount in leaf.parents, 'cgroup path escapes mount')
    names = ('memory.max', 'memory.current') if version == '2' else (
        'memory.limit_in_bytes', 'memory.usage_in_bytes')
    limits = []
    for path in (leaf, *leaf.parents):
        maximum, used = path/names[0], path/names[1]
        if maximum.exists():
            text = maximum.read_text().strip()
            if text != 'max':
                limit = int(text)
                # Linux cgroup v1 represents unlimited by a near-LONG_MAX value.
                if limit < (1 << 60):
                    limits.append(max(0, limit-int(used.read_text().strip())))
        if path == mount:
            break
    return limits


def _unescape(text):
    return re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), text)


def host_cgroup_remaining():
    mounts = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        before, after = line.split(' - ', 1)
        fields, types = before.split(), after.split()
        if types[0] == 'cgroup2' or (types[0] == 'cgroup' and 'memory' in types[2].split(',')):
            mounts.append((types[0], Path(_unescape(fields[3])), Path(_unescape(fields[4]))))
    limits = []
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        _, controllers, member = line.split(':', 2)
        version = '2' if not controllers else '1'
        if version == '1' and 'memory' not in controllers.split(','):
            continue
        for kind, root, mount in mounts:
            if kind != ('cgroup2' if version == '2' else 'cgroup'):
                continue
            member_path = Path(member)
            if member_path == root or root in member_path.parents:
                leaf = mount/member_path.relative_to(root)
            elif member == '/':  # a cgroup namespace exposes its root as '/'
                leaf = mount
            else:
                continue
            if leaf.is_dir():
                limits.extend(cgroup_remaining(leaf, mount, version))
    return limits


def admit(total, available, cgroups, cpu_count):
    require(cpu_count >= 8, 'x86 R8T1 requires at least eight allowed CPUs')
    require(total > 0 and 0 <= available <= total, 'invalid host memory information')
    available = min(total, available, 384*GIB, *cgroups)
    reserve = max(4*GIB, available//10)
    budget = max(0, available-reserve)//8*8
    require(budget >= GIB, 'insufficient available memory after host reserve')
    return dict(schema='sam.x86.resources.v1', world_ranks=8, threads_per_rank=1,
                node_count=1, available_bytes_at_admission=available,
                reserve_bytes=reserve, job_memory_ceiling=budget,
                rank_memory_ceiling=budget//8, allowed_cpu_count=cpu_count,
                host_memory_bytes=total, memory_status='NOT_VERIFIED',
                admission_kind='host-and-cgroup-snapshot-not-a-reservation')


def discover():
    require(platform.system() == 'Linux' and platform.machine() in ('x86_64', 'AMD64'),
            'this profile requires Linux x86_64')
    fields = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        name, value = line.split(':', 1)
        if name in ('MemTotal', 'MemAvailable'):
            fields[name] = int(value.split()[0])*1024
    result = admit(fields['MemTotal'], fields['MemAvailable'], host_cgroup_remaining(),
                   len(os.sched_getaffinity(0)))
    # Optional administrator ceiling keeps small jobs below a fluctuating host
    # snapshot. The cap can only reduce the independently admitted host budget.
    configured = os.environ.get('SAM_X86_MEMORY_BYTES')
    if configured is not None:
        require(configured.isdecimal() and int(configured) >= GIB,
                'SAM_X86_MEMORY_BYTES must be an integer of at least 1 GiB')
        ceiling = min(result['job_memory_ceiling'], int(configured))//8*8
        result.update(job_memory_ceiling=ceiling, rank_memory_ceiling=ceiling//8,
                      configured_memory_ceiling_bytes=int(configured))
    return result


def deployment(resource):
    """Use the shared deployment document contract with admitted local limits."""
    profile = dict(upper_shape_size=2147483647, nodes=1, ranks=8, threads=1,
                   process_rows=2, process_cols=4)
    return dict(platform_id='x86-openmpi-openblas-lp64', profile_id='fixed-1N-8R-1T',
        requires_site_configuration=False,
        budget=dict(node_cpus=resource['allowed_cpu_count'],
            node_memory_bytes=resource['job_memory_ceiling'],
            rank_memory_bytes=resource['rank_memory_ceiling'],
            runtime_guard_bytes=0, communication_guard_bytes=0, workspace_guard_bytes=0,
            auxiliary_threads=0, headroom_fraction=0.0, max_tile=128,
            max_matrix_dimension=2147483647, max_aspect_ratio=1024.0,
            empty_tiles_qualified=False),
        svd_profiles=[profile], gemm_profiles=[dict(profile)],
        stages=[], old_blocks=[], candidate_blocks=[], retained_chi_max=0)


def environment():
    env = dict(os.environ)
    env.update({name: '1' for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
        'GOTO_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')})
    env.update(OMP_DYNAMIC='FALSE', MKL_DYNAMIC='FALSE')
    return env

"""Prepare one joint workflow allocation from the earlier two-node R4 receipts."""

from pathlib import PurePosixPath


MIB = 1 << 20
T = 4
CONTROLLER_BYTES = 768 * MIB


def domains(kernel, samples, controller, host_limit):
    observed = {}
    for rec in samples:
        leaf = rec['membership']
        if leaf is not None:
            observed.setdefault(leaf, (None, None))
        for row in rec['domains']:
            path, limit = row['path'], row['limit']
            finite = limit is not None and limit.isdigit()
            if not finite and path not in observed:
                continue
            before_limit, before_used = observed.get(path, (None, None))
            if before_limit is not None and limit != before_limit:
                raise ValueError('NOT_VERIFIED: changing memory limit on ' + kernel + ':' + path)
            current = None
            if finite:
                values = row['values']
                value = values.get('memory.current', values.get('memory.usage_in_bytes'))
                if value is None or not value.isdigit():
                    raise ValueError('NOT_VERIFIED: finite cgroup usage unreadable on ' + kernel + ':' + path)
                current = max(int(value), before_used or 0)
            observed[path] = limit, current
    rows = []
    for path, (limit, used) in sorted(observed.items()):
        rooted = (controller is not None and
                  (path == controller or PurePosixPath(path) in PurePosixPath(controller).parents))
        available = host_limit
        evidence = None
        if used is not None:
            remaining = int(limit) - used
            if remaining <= 0:
                raise ValueError('finite cgroup has no observed headroom on ' + kernel + ':' + path)
            available = min(host_limit, remaining)
            evidence = dict(limit=int(limit), current=used, observed_remaining=remaining)
        rows.append(dict(host=kernel, path=path, reserve_bytes=0,
                         controller_bytes=CONTROLLER_BYTES if rooted else 0,
                         limit_source='cgroup' if evidence else 'scheduler',
                         limit_bytes=available, cgroup_observation=evidence,
                         evidence=('observed remaining cgroup headroom' if evidence else
                                   'scheduler cap; finite cgroup headroom not observed')))
    return rows


def joint_allocation(placement, coordinator, kernel, peer_records, controller, host_limit):
    hosts, gp, ranks, slots = {}, [], [], {}
    ordered = [coordinator, *sorted(set(placement) - {coordinator})]
    if len(ordered) != 2 or coordinator not in placement:
        raise ValueError('two verified scheduler hosts are required')
    for host in ordered:
        local = sorted((row for row in peer_records if row['host'] == host), key=lambda row: row['local_rank'])
        if len(local) != 2 or [row['local_rank'] for row in local] != [0, 1]:
            raise ValueError('expected the same two actual local slots as the across-node R4 check')
        kernels = {row['kernel_hostname'] for row in local}
        if len(kernels) != 1 or (host == coordinator and kernels != {kernel}):
            raise ValueError('kernel and rank host identities differ')
        actual = kernels.pop()
        if actual in hosts:
            raise ValueError('scheduler names do not identify two physical hosts')
        ctl = CONTROLLER_BYTES if host == coordinator else 0
        hosts[actual] = dict(cpus=placement[host]['cpus'], limit_source='scheduler',
            limit_bytes=host_limit, reserve_bytes=4096*MIB, controller_bytes=ctl,
            evidence='exclusive verified two-node scheduler placement')
        samples = [row['memory_domains'] for row in local]
        ctl_path = None
        if ctl:
            samples.append(controller)
            ctl_path = controller['membership']
        memberships = {record['membership'] for record in samples}
        if None in memberships and len(memberships) != 1:
            raise ValueError('mixed observed and absent cgroup membership on ' + host)
        gp.extend(domains(actual, samples, ctl_path, host_limit))
        slots[host] = []
        for row in local:
            index = len(ranks)
            slots[host].append(index)
            ranks.append(dict(id=index, host=actual, cgroup=row['memory_domains']['membership'],
                cpus=row['cpus'], threads=T, library_threads=T, process_margin=256*MIB,
                resident=1024*MIB, workspace=1024*MIB, total=1536*MIB,
                evidence='small native role quotas on observed rank host and CPU mask'))
    return dict(hosts=hosts, groups=gp, ranks=ranks), slots


def specification(program, digest, allocation, forward, prepare, controller, deadline):
    return dict(program=str(program), program_sha256=digest, reverse=True, reverse_depth=3, use_translation=True,
        workflow_bytes=64*MIB, timeline_bytes=64*MIB, compiler_bytes=128*MIB, tolerance=2e-10,
        controller_host=controller['host'], controller_cgroup=controller['cgroup'],
        controller_bytes=CONTROLLER_BYTES, deadline=deadline, allocation=allocation,
        forward=dict(id='forward', ranks=forward['ranks'], grid=[1, 2], rank_order=[1, 0],
            launch_argv=forward['argv'], tile=2, frame=64, safety=MIB, factor_workspace_bytes=32*MIB,
            program_metadata_bytes=64*MIB, callback_bytes=32*MIB, distribution_workspace_bytes=32*MIB),
        preparation=dict(controller_bytes=256*MIB, teams=[dict(id='prepare', ranks=prepare['ranks'],
            grid=[1, 2], rank_order=[1, 0], tile=2, launch_argv=prepare['argv'],
            options=dict(safety=MIB, frame=64, factor=16*MIB, route=16*MIB, metadata_limit=32*MIB,
                writer_metadata=16*MIB, writer_workspace=16*MIB, wire=65536, chunk=16,
                command_metadata=32*MIB))]),
        measurement=dict(backend='native-scalapack', max_teams=1, reader_limits=dict(wire_bytes=65536,
            metadata_bytes=16*MIB, workspace_bytes=16*MIB), cache_bytes=8*MIB,
            command_bytes=16*MIB, max_batch=2, measurement=dict(frame=64, right_panel=4,
                workspace=32*MIB, batch_metadata_bytes=16*MIB, operator_cache_bytes=8*MIB)))

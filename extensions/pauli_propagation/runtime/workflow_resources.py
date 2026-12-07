"""Partition an exclusive Donau allocation using observed MPI rank placement."""
from pathlib import PurePosixPath


def require(test, message):
    if not test:
        raise ValueError(message)


def select_roles(ordered, coordinator, requests):
    require(coordinator in ordered and len(set(ordered)) == len(ordered),
            'invalid scheduler host inventory')
    # Donau's allocation row order can vary; HMPI orders peer hosts by name.
    available = [coordinator, *sorted(host for host in ordered if host != coordinator)]
    roles = {}
    for role, count in requests:
        require(role not in roles and type(count) is int and 0 < count <= len(available),
                'role node count exceeds allocation')
        roles[role], available = available[:count], available[count:]
    require(not available, 'unassigned scheduler hosts')
    return roles


def check_slots(row, physical_budget, rpn, threads):
    slots = row['slots']
    require(all(type(x) is int and x > 0 for x in (slots, rpn, threads, physical_budget))
            and rpn * threads <= physical_budget <= row['cpus']
            and (rpn <= slots or slots == 1), 'role exceeds scheduler slots or physical-core budget')
    return slots


def fit_saved_policy(policy, nodes, placement, host_limit, reserve, controller):
    """Lower optional ledger ceilings to observed room; never lower fixed reserves.

    A ceiling inherited from forward SVD is not a measurement memory requirement.
    The saved reader and every native query still admit their actual peaks before
    allocating. Failure to fit remains a resource refusal, never a numeric change.
    """
    require(nodes and all(type(v) is int and v > 0 for v in
        (host_limit, policy['rpn'], policy['total'], policy['resident'], policy['workspace'])) and
        all(type(v) is int and v >= 0 for v in (reserve,controller,policy['process_margin'])),
        'invalid saved measurement memory ceiling')
    width=policy['rpn'];ceiling=policy['total']
    for index,host in enumerate(nodes):
        available=placement[host]['mem_available_bytes']
        require(type(available) is int and available > 0, 'missing physical memory observation')
        fixed=reserve+width*policy['process_margin']+(controller if index==0 else 0)
        room=min(host_limit,available)-fixed
        require(room>=width,'physical headroom cannot hold fixed measurement reserves')
        ceiling=min(ceiling,room//width)
    return dict(policy,total=ceiling,resident=min(policy['resident'],ceiling),workspace=min(policy['workspace'],ceiling))


def inventory(roles, policies, placement, probes, controller, host_limit, reserve, control_bytes):
    from workflow_layout import domains

    hosts, groups, ranks, slots = {}, [], [], {}
    controller_cpu = None
    for role, nodes in roles.items():
        policy = policies[role]
        width, threads = policy['rpn'], policy['threads']
        observed = sorted(probes[role], key=lambda row: row['rank'])
        expected = [(h, i) for h in nodes for i in range(width)]
        require([(r['host'], r['local_rank']) for r in observed] == expected and
                [r['rank'] for r in observed] == list(range(len(expected))),
                'rank order differs from admitted host/slot order')
        slots[role] = []
        for index, host in enumerate(nodes):
            local = observed[index * width:(index + 1) * width]
            place = placement[host]
            kernel = local[0]['kernel_hostname']
            require(kernel not in hosts and all(r['kernel_hostname'] == kernel for r in local),
                    'ambiguous physical hostname')
            is_controller = kernel == controller['host']
            mask = place['cpus']
            physical = [tuple(x) for x in place['physical']]
            require(len(mask) == len(set(mask)) == len(physical) == len(set(physical))
                    and width * threads <= len(mask), 'insufficient verified physical cores')
            if is_controller:
                require(width * threads < len(mask), 'no spare physical controller core')
                controller_cpu = mask[width * threads]
            ctl = control_bytes if is_controller else 0
            hosts[kernel] = dict(cpus=mask, limit_source='scheduler', limit_bytes=host_limit,
                controller_bytes=ctl, reserve_bytes=reserve, evidence='exclusive Donau reservation and physical topology')
            samples = [row['memory_domains'] for row in local]
            ctl_path = None
            if is_controller:
                samples.append(controller['memory'])
                ctl_path = controller['memory']['membership']
            memberships = {s['membership'] for s in samples}
            require(None not in memberships or len(memberships) == 1, 'ambiguous cgroup membership')
            for group in domains(kernel, samples, ctl_path, host_limit):
                parent = PurePosixPath(group['path'])
                group['controller_bytes'] = ctl if ctl_path and PurePosixPath(ctl_path).is_relative_to(parent) else 0
                groups.append(group)
            for row in local:
                first = row['local_rank'] * threads
                require(row['cpus'] == sorted(mask[first:first+threads]) and
                        row['physical'] == place['physical'][first:first+threads],
                        'observed rank did not use its physical slice')
                member = len(ranks)
                slots[role].append(member)
                limits = {key:policy[key] for key in ('resident','workspace','total','process_margin')}
                ranks.append(dict(id=member, host=kernel, cpus=row['cpus'], threads=threads,
                    library_threads=threads, cgroup=row['memory_domains']['membership'],
                    evidence='same-role current rank probe and per-rank ledger ceilings', **limits))
    require(controller_cpu is not None, 'controller not located in current allocation')
    return dict(hosts=hosts, groups=groups, ranks=ranks), slots, controller_cpu

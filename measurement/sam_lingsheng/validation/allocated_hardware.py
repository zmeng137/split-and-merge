"""Validate local inventories for the actual allocation, independent of queue names."""
from sam_lingsheng.submit import memory_request, positive
from tools.lingsheng_probe.lib.cpu_roles import _cpu_list

# The frozen LingSheng HPCKit build targets ARM; this is a build contract, not a queue rule.
BUILD_ARCHITECTURE = 'aarch64'


def validate_allocated_hardware(resources, hosts, observations, *, architecture=BUILD_ARCHITECTURE):
    count = positive(resources['required_nodes'], 'required nodes')
    if (len(hosts) != count or len(set(hosts)) != count or set(observations) != set(hosts)
            or len({host.split('.')[0] for host in hosts}) != count):
        raise ValueError('local hardware inventory does not match allocation hosts')
    budget = resources['request']['budget']
    rpn = positive(resources['ranks_per_node'], 'ranks per node')
    threads = positive(resources['threads_per_rank'], 'threads per rank')
    auxiliary = budget['auxiliary_threads']
    if type(auxiliary) is not int or auxiliary < 0:
        raise ValueError('invalid auxiliary thread count')
    if resources['world_ranks'] != count * rpn:
        raise ValueError('allocation rank geometry differs')
    node_memory = positive(budget['node_memory_bytes'], 'node memory capacity')
    _, reserved_memory = memory_request(resources)
    needed_cpus = rpn * (threads + auxiliary)
    rows = []
    for host in hosts:
        doc = observations[host]
        if not isinstance(doc, dict) or doc.get('host') != host.split('.')[0] or doc.get('schema_version') != 2:
            raise ValueError('node %s inventory identity mismatch' % host)
        if not isinstance(doc.get('architecture'), str) or doc['architecture'] != architecture:
            raise ValueError('node %s architecture %r does not match build %s' %
                             (host, doc.get('architecture'), architecture))
        total = doc.get('mem_total_bytes')
        if type(total) is not int or total <= 0:
            raise ValueError('node %s missing or invalid total memory' % host)
        if total < node_memory or total < reserved_memory:
            raise ValueError('node %s physical memory is below planned capacity/reservation' % host)
        cpus = _cpu_list(doc.get('online_cpus'), 'online CPUs')
        if len(cpus) < needed_cpus:
            raise ValueError('node %s online CPU count is below reservation' % host)
        rows.append(dict(host=host, architecture=doc['architecture'],
            online_cpu_count=len(cpus), required_cpu_count=needed_cpus,
            physical_memory_bytes=total, planned_node_memory_bytes=node_memory,
            reserved_memory_bytes=reserved_memory))
    return dict(schema='sam.measurement.allocated-hardware.v2',
                source='allocated_local_inventory', build_architecture=architecture, nodes=rows)

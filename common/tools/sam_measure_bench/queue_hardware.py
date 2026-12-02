"""Validate login-node discovery capacity; native startup checks local inventories."""


def validate_hardware(nodes, resources):
    if not nodes:
        raise ValueError('no verified node hardware')
    budget = resources['request']['budget']
    cpu = resources['ranks_per_node'] * (resources['threads_per_rank'] + budget['auxiliary_threads'])
    memory = budget['node_memory_bytes']
    for node in nodes:
        host = node['host']
        if node['architecture'] != 'aarch64':
            raise ValueError('node %s architecture does not satisfy reservation: %s' %
                             (host, node['architecture']))
        if node['cpu_capacity'] < cpu:
            raise ValueError('node %s CPU capacity is below reservation' % host)
        if node['memory_capacity_bytes'] < memory:
            raise ValueError('node %s memory capacity is below reservation' % host)

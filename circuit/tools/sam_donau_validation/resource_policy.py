"""Immutable, host-independent startup contract for a scheduler allocation."""
import re
from tools.sam_node_admission.node_candidates import requirements

SCHEMA='sam.donau-resource-startup-policy.v1'
KEYS={'nodes','ranks','ranks_per_node','threads','cpus_per_node',
      'scheduler_bytes_per_node','minimum_reported_bytes','requested_floor_gib'}


def make(need,floor_gib,radix,startup_seconds,qualification_seconds,inventory_seconds,*,candidate_hosts=None):
    values=(floor_gib,radix,startup_seconds,qualification_seconds,inventory_seconds)
    if any(type(v) is not int or v<=0 for v in values) or radix<2:
        raise ValueError('invalid resource startup limits')
    if (not isinstance(need,dict) or set(need)!=KEYS or
            any(type(v) is not int or v<=0 for v in need.values()) or
            need['ranks']!=need['nodes']*need['ranks_per_node'] or
            need['cpus_per_node']<need['threads']*need['ranks_per_node'] or
            need['cpus_per_node']%need['ranks_per_node'] or
            need['requested_floor_gib']!=floor_gib or
            need['minimum_reported_bytes']<floor_gib*(1<<30) or
            need['minimum_reported_bytes']<need['scheduler_bytes_per_node'] or
            need['scheduler_bytes_per_node']%(need['ranks_per_node']*(1<<30))):
        raise ValueError('invalid resource startup requirements')
    policy = dict(schema=SCHEMA,selection_mode='scheduler_resources',requirements=dict(need),
        architecture='aarch64',min_available_gib=floor_gib,routed_radix=radix,
        startup_timeout_seconds=startup_seconds,qualification_timeout_seconds=qualification_seconds,
        inventory_timeout_seconds=inventory_seconds)
    if candidate_hosts is not None:
        if (not valid_host_list(candidate_hosts) or len(candidate_hosts)<need['nodes']):
            raise ValueError('invalid or insufficient candidate host pool')
        policy.update(selection_mode='scheduler_candidate_pool',candidate_hosts=list(candidate_hosts))
    return policy


def valid_host_list(hosts):
    return (isinstance(hosts,list) and bool(hosts) and
        all(isinstance(h,str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',h)
            and '..' not in h and h.lower()!='others' for h in hosts) and
        len({h.split('.')[0].lower() for h in hosts})==len(hosts))


def validate(policy):
    checked=make(policy['requirements'],policy['min_available_gib'],policy['routed_radix'],
        policy['startup_timeout_seconds'],policy['qualification_timeout_seconds'],policy['inventory_timeout_seconds'],
        candidate_hosts=policy.get('candidate_hosts'))
    if checked!=policy:raise ValueError('resource policy schema/fields differ')
    return checked


def validate_hosts(policy,hosts):
    validate(policy)
    if (not valid_host_list(hosts) or len(hosts)!=policy['requirements']['nodes'] or
            ('candidate_hosts' in policy and not set(hosts)<=set(policy['candidate_hosts']))):
        raise ValueError('ALLOCATION_MISMATCH: invalid allocated node count or identities')


def validate_resources(policy,resources):
    validate(policy)
    if requirements(resources,policy['min_available_gib'])!=policy['requirements']:
        raise ValueError('allocated resource policy differs from verified plan')


def hardware_rows(policy,hosts,resources,observations):
    validate_hosts(policy,hosts);validate_resources(policy,resources)
    if set(observations)!=set(hosts):raise ValueError('allocated inventory set differs')
    rows=[]
    for host in hosts:
        doc=observations[host]
        rows.append(dict(host=host,architecture=doc.get('architecture'),
            passed=doc.get('architecture')==policy['architecture'] and
                   doc.get('host')==host.split('.')[0] and doc.get('schema_version')==2))
    return rows

"""Frozen dynamic node selection and local memory admission; no scheduler calls."""
import hashlib
import json
from pathlib import Path
import re

SCHEMA='sam.measurement.node-selection.v1'


def host_list(hosts):
    if (type(hosts) is not list or not hosts or len(hosts)!=len(set(hosts)) or
            any(not isinstance(h,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',h) for h in hosts)):
        raise ValueError('invalid selected host list')
    return hosts


def make_policy(queue, hosts, floor_gib, excluded):
    host_list(hosts)
    if not isinstance(queue,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',queue):
        raise ValueError('invalid queue name')
    if type(floor_gib) is not int or floor_gib<=0:
        raise ValueError('invalid minimum available GiB')
    if type(excluded) is not list:raise ValueError('invalid excluded hosts')
    if excluded:host_list(excluded)
    if set(hosts)&set(excluded):raise ValueError('selected node is excluded')
    return dict(schema=SCHEMA,queue=queue,selected_hosts=list(hosts),
                min_available_gib=floor_gib,excluded_hosts=sorted(excluded))


def load(path, digest):
    path=Path(path)
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise ValueError('node selection must be an absolute regular file')
    with path.open('rb') as stream:raw=stream.read((1<<20)+1)
    if len(raw)>1<<20 or hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError('node selection hash differs')
    value=json.loads(raw)
    checked=make_policy(value['queue'],value['selected_hosts'],value['min_available_gib'],value['excluded_hosts'])
    if checked!=value:raise ValueError('invalid node selection schema or fields')
    return checked


def from_environment(env):
    path=env.get('SAM_MEASUREMENT_NODE_SELECTION');digest=env.get('SAM_MEASUREMENT_NODE_SELECTION_SHA256')
    if not path and not digest:return None
    if not path or not digest:raise ValueError('incomplete node selection identity')
    return load(path,digest)


def validate_hosts(policy, hosts):
    if len(hosts)!=len(policy['selected_hosts']) or set(hosts)!=set(policy['selected_hosts']):
        raise ValueError('ALLOCATION_MISMATCH: actual hosts differ from selected nodes')


def validate_memory(policy, hosts, resources, observations):
    validate_hosts(policy,hosts)
    peaks=resources['node_peak_bytes']
    if len(peaks)!=len(hosts):raise ValueError('node peak count differs from allocation')
    rows=[]
    for index,host in enumerate(hosts):
        available=observations[host].get('mem_available_bytes');peak=peaks[index]
        if any(type(value) is not int or value<0 for value in (available,peak)):
            raise ValueError('MEMORY_ADMISSION: invalid available memory or peak')
        required=max(policy['min_available_gib']<<30,peak)
        if available<required:
            raise ValueError('MEMORY_ADMISSION: %s available=%d required=%d bytes'%(host,available,required))
        rows.append(dict(host=host,mem_available_bytes=available,required_bytes=required))
    return dict(schema='sam.measurement.memory-admission.v1',nodes=rows,
                scope='node MemAvailable at startup; cgroup peak not verified')

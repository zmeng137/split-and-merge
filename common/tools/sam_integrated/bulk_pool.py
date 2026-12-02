"""Evaluate the entire queue from one complete set of node detail records.

Pure evaluation only: no scheduler invocation or submission. The transport
adapter must supply observed membership and details from confirmed CLI syntax.
"""
import time
from tools.sam_auto import discovery
from tools.sam_integrated import bulk_nodes
from tools.sam_integrated.candidate_pool import assess


def evaluate(queue,need,raw_queues,raw_queue,raw_details,*,excluded=(),started_at=None):
    began=time.time() if started_at is None else started_at
    queues=discovery.parse_queues(raw_queues)
    if queue not in queues:raise ValueError('queue absent from current membership')
    info=discovery.parse_queue(raw_queue,queue)
    if not {'OPEN','ACTIVE'}<=set(info['state'].split()):raise ValueError('queue is not OPEN ACTIVE')
    states=discovery.queue_host_states(raw_queues,queue)
    excluded=set(excluded)
    inspected=[h for h in queues[queue] if h not in excluded and states[h] in ('OK','CLOSE_FULL')]
    records=bulk_nodes.parse_details(raw_details,inspected) if inspected else {}
    rows=[]
    for host in queues[queue]:
        if host in excluded or states[host] not in ('OK','CLOSE_FULL'):
            row=dict(host=host,candidate=False,reasons=[
                'excluded_by_user' if host in excluded else 'membership_unavailable'])
        else:
            try:row=assess(records[host],host,need)
            except ValueError as error:
                row=dict(host=host,candidate=False,reasons=['unconfirmed'],error=str(error))
        rows.append(row)
    hosts=sorted(r['host'] for r in rows if r['candidate'])
    return dict(schema='sam.resource-candidate-pool.v1',queue=queue,
        requirements=need,candidate_hosts=hosts,candidates_found=len(hosts),nodes=rows,
        scan_complete=True,started_at=began,finished_at=time.time(),
        reserved=False,submitted=False,actual_memavailable_verified=False,
        cgroup_memory_status='NOT_VERIFIED',telemetry='scheduler loadResources.memFree',
        query_mode='bulk-details',raw=dict(queues=raw_queues,queue=raw_queue,nodes=records))

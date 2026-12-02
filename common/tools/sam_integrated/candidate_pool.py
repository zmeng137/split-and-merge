"""Resource-qualified full candidate pool; read-only queries, never a reservation.

Scheduler memFree is conservative admission telemetry, not measured MemAvailable.
Busy hosts may remain candidates if memory already meets the full requirement;
CPU availability and exclusivity remain the scheduler's allocation responsibility.
"""
from collections import Counter
import os
import time
from tools.sam_auto import discovery
from tools.sam_node_admission import node_candidates
from tools.sam_integrated import admission, node_exclusions, query_pacing
from tools.sam_integrated.scheduler_queries import TemporaryQueryError, QueryFailed


def assess(text,host,need):
    row=node_candidates.assess(discovery,text,host,need)
    # Occupancy is not a permanent hardware restriction. Do not reserve an idle
    # exact-N set: allow the scheduler to wait for CPUs on memory-qualified hosts.
    reasons=[r for r in row['reasons'] if r not in
             ('busy_or_reserved','scheduler_cpu_insufficient','node_not_okay')]
    if row['status'] not in ('OK','CLOSE_FULL'): reasons.append('node_unavailable')
    if row['cpu_capacity']<need['cpus_per_node']: reasons.append('cpu_capacity_insufficient')
    row.update(candidate=not reasons,reasons=reasons)
    return row


def scan(queue,need,runner,excluded,progress):
    from tools.sam_integrated import bulk_pool
    began=time.time()
    raw_queues=runner(['dinfo','-q'])
    queues=discovery.parse_queues(raw_queues)
    if queue not in queues: raise ValueError('queue absent from current membership')
    raw_queue=runner(['dqueue','-l',queue])
    info=discovery.parse_queue(raw_queue,queue)
    if not {'OPEN','ACTIVE'}<=set(info['state'].split()): raise ValueError('queue is not OPEN ACTIVE')
    progress(0,len(queues[queue]),0)
    raw_details=runner(['dnode','--all','--long'])
    try:
        snapshot=bulk_pool.evaluate(queue,need,raw_queues,raw_queue,raw_details,
                                    excluded=excluded,started_at=began)
    except ValueError as error:
        raise QueryFailed('BULK_NODE_DETAILS_INVALID: '+str(error)+
                          '; raw reply saved in screen-queries; no job submitted') from error
    progress(len(snapshot['nodes']),len(snapshot['nodes']),snapshot['candidates_found'])
    return snapshot


def select(state,need,args,*,query=None,clock=time.monotonic,sleep=time.sleep):
    seconds=admission.waiting_seconds(args)
    deadline=None if seconds is None else clock()+seconds
    excluded=node_exclusions.parse(os.environ.get('SAM_EXCLUDE_NODES',''))
    query=query or query_pacing.PacedQuery(state,admission.save,clock=clock,sleep=sleep)
    def runner(argv):
        if seconds and clock()>=deadline:
            raise RuntimeError('MEMORY_WAIT_EXPIRED: scan deadline reached; no job submitted')
        return admission.recorded_query(state,argv,query,args.queue)
    def progress(done,total,count):
        admission.save(state/'memory-screen-status.json',dict(status='SCANNING_FULL_POOL',
            scanned=done,total=total,candidates=count,required=need['nodes'],
            updated_at=time.time(),reserved=False,submitted=False))
        if done%10==0 or done==total:
            print('MEMORY_POOL scanned=%d/%d candidates=%d required=%d; no nodes reserved' %
                  (done,total,count,need['nodes']),flush=True)
    try:
        while True:
            try:
                snapshot=scan(args.queue,need,runner,excluded,progress)
            except TemporaryQueryError as error:
                snapshot=None
                admission.save(state/'memory-screen-status.json',dict(status='WAITING_FOR_QUERY',
                    error=str(error),reserved=False,submitted=False,updated_at=time.time()))
            if snapshot is not None:
                admission.save(state/'node-candidates.json',snapshot)
                enough=len(snapshot['candidate_hosts'])>=need['nodes']
                counts=dict(Counter(r for row in snapshot['nodes'] for r in row['reasons']))
                admission.save(state/'memory-screen-status.json',dict(
                    status='CANDIDATE_POOL_READY' if enough else 'WAITING_FOR_CANDIDATES',
                    candidates=len(snapshot['candidate_hosts']),required=need['nodes'],
                    rejection_counts=counts,reserved=False,submitted=False,updated_at=time.time()))
                print('MEMORY_POOL eligible=%d required=%d rejected=%s; no nodes reserved' %
                      (len(snapshot['candidate_hosts']),need['nodes'],counts),flush=True)
                if enough:
                    if seconds and clock()>=deadline: raise ValueError('MEMORY_WAIT_EXPIRED: scan overran deadline')
                    return snapshot
            remaining=None if deadline is None else deadline-clock()
            if remaining is not None and remaining<=0:
                raise ValueError('MEMORY_WAIT_EXPIRED: insufficient confirmed candidates; no job submitted')
            sleep(args.memory_poll_seconds if remaining is None else min(args.memory_poll_seconds,remaining))
    except Exception as error:
        admission.save(state/'memory-screen-status.json',dict(status='CONTROLLER_FAILED',
            error=str(error),reserved=False,submitted=False,updated_at=time.time()))
        raise

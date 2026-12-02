"""Measurement adapter for the proven chi2500 read-only node admission modules."""
import json
import os
from pathlib import Path
import time
from tools.sam_node_admission import node_candidates as screening
from tools.sam_integrated import node_exclusions, query_pacing, scheduler_queries
from sam_lingsheng.validation.node_selection import make_policy, host_list


def save(path, value):
    path=Path(path);temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)


def constrain(script, policy):
    hosts=host_list(policy['selected_hosts'])
    if any(line.startswith(('#DSUB -nl ','#DSUB --node-list ')) for line in script.splitlines()):
        raise ValueError('script already has a node constraint')
    marker='#DSUB -nn %d'%len(hosts)
    if script.splitlines().count(marker)!=1 or script.splitlines().count('#DSUB -x job')!=1:
        raise ValueError('exclusive node demand differs from selected nodes')
    return script.replace(marker+'\n',marker+'\n#DSUB -nl "'+' '.join(hosts)+'"\n',1)


def select_nodes(root, state, resources, queue, *, min_available_gib=420, excluded=(),
                 wait_seconds=None, poll_seconds=60, query=None, clock=time.monotonic, sleep=time.sleep):
    """Wait before a single submission; query retries never include dsub."""
    if ((wait_seconds is not None and (type(wait_seconds) is not int or wait_seconds<0)) or
            type(poll_seconds) is not int or not 30<=poll_seconds<=3600):
        raise ValueError('invalid memory waiting policy')
    excluded=node_exclusions.parse(','.join(excluded))
    make_policy(queue,['validation-only'],min_available_gib,list(excluded))
    need=screening.requirements(resources,min_available_gib)
    # Preserve the complete planned capacity requirement as well as the granted reservation.
    need['scheduler_bytes_per_node']=max(need['scheduler_bytes_per_node'],resources['request']['budget']['node_memory_bytes'])
    discovery=screening.load_discovery(root)
    query=query or query_pacing.PacedQuery(state,save)
    deadline=None if wait_seconds is None else clock()+wait_seconds
    def run(argv):
        text=scheduler_queries.recorded_query(state,argv,query,save,expected_queue=queue)
        if argv==['dinfo','-q']:
            if len(discovery.parse_queues(text)[queue])<need['nodes']:
                raise ValueError('queue capacity below requested node count')
        return text
    def status(name, count=None, error=None):
        save(state/'memory-screen-status.json',dict(status=name,candidates=count,required=need['nodes'],
            queue=queue,excluded_hosts=list(excluded),min_available_gib=min_available_gib,
            updated_at=time.time(),reserved=False,submitted=False,error=error))
        print('MEMORY_SCREEN %s candidates=%s required=%d; no nodes reserved or submitted'%
              (name,'UNKNOWN' if count is None else count,need['nodes']),flush=True)
    try:
        while True:
            try:
                snapshot=screening.scan(discovery,queue,need,runner=run)
                snapshot=node_exclusions.apply(snapshot,excluded,need['nodes'])
                save(state/'memory-selection.latest.json',snapshot)
                status(snapshot['state'],snapshot['candidates_found'])
                if snapshot['candidates_found']>=need['nodes']:
                    hosts=snapshot['proposed_hosts'];fresh=[];raw={}
                    for host in hosts:
                        text=run(['dnode','-l',host]);raw[host]=text
                        try:row=screening.assess(discovery,text,host,need)
                        except ValueError as error:row=dict(host=host,candidate=False,error=str(error))
                        fresh.append(row)
                    save(state/'selected-recheck.json',dict(nodes=fresh,raw=raw))
                    if all(row['candidate'] for row in fresh):
                        if wait_seconds and clock()>=deadline:
                            raise ValueError('MEMORY_WAIT_EXPIRED: screening exceeded waiting budget')
                        policy=make_policy(queue,hosts,min_available_gib,list(excluded))
                        # Write once: the exact bytes become part of the campaign contract.
                        with (state/'node-selection.json').open('x',encoding='utf-8') as stream:
                            json.dump(policy,stream,indent=2,allow_nan=False);stream.write('\n')
                        status('SELECTED_NOT_RESERVED',len(hosts))
                        return policy
                    status('SELECTION_CHANGED_WAITING')
            except scheduler_queries.TemporaryQueryError as error:
                status('QUERY_TEMPORARY_RETRY',error=str(error))
            remaining=None if deadline is None else deadline-clock()
            if remaining is not None and remaining<=0:
                raise ValueError('MEMORY_WAIT_EXPIRED: insufficient eligible nodes; no job submitted')
            sleep(poll_seconds if remaining is None else min(poll_seconds,remaining))
    except Exception as error:
        status('CONTROLLER_FAILED',error=str(error));raise

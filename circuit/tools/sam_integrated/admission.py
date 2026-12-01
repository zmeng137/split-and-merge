"""Select current Donau candidates before one submission; waiting may be unbounded."""
from collections import Counter
import json
import os
from pathlib import Path
import time
from tools.sam_node_admission import node_candidates as screening
from tools.sam_donau_validation.startup_control import make_policy, node_directive
from tools.sam_integrated import scheduler_queries, node_exclusions, query_pacing
from tools.sam_integrated.scheduler_queries import EmptyQueueReply, TemporaryQueryError


def constrain(script, hosts):
    directive = node_directive(hosts)
    if any(line.startswith(('#DSUB -nl ', '#DSUB --node-list ')) for line in script.splitlines()):
        raise ValueError('script already has a node constraint')
    expected = '#DSUB -nn %d' % len(hosts)
    if script.splitlines().count(expected) != 1:
        raise ValueError('selected host count differs from scheduler node demand')
    return script.replace(expected+'\n', expected+'\n'+directive+'\n', 1)


def save(path, value):
    tmp = Path(str(path)+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(str(tmp), str(path))


def recorded_query(state, argv, invoke, expected_queue=None):
    return scheduler_queries.recorded_query(state, argv, invoke, save, expected_queue=expected_queue)


def waiting_seconds(args):
    seconds=args.memory_wait_seconds
    forever=getattr(args,'memory_wait_forever',False)
    if forever and seconds is not None:
        raise ValueError('conflicting memory wait arguments')
    if (seconds is not None and (type(seconds) is not int or seconds < 0)) or args.memory_poll_seconds < 30:
        raise ValueError('invalid memory waiting policy')
    return seconds


def prepare_wait(user_path, site, state, args, *, prepare=None, query=None,
                 clock=time.monotonic, sleep=time.sleep):
    """Retry only explicitly transient discovery; never wrap a scheduler submission."""
    from tools.sam_auto import controller
    seconds = waiting_seconds(args)
    deadline = None if seconds is None else clock() + seconds
    prepare = prepare or controller.prepare
    query = query or query_pacing.PacedQuery(state,save,clock=clock,sleep=sleep)
    retries = 0
    try:
        while True:
            if retries and deadline is not None and clock() >= deadline:
                raise ValueError('DISCOVERY_WAIT_EXPIRED: no job submitted')
            try:
                attempt = prepare(user_path, site,
                    runner=lambda argv: recorded_query(state, argv, query, args.queue))
            except ValueError as error:
                if not getattr(error, 'retryable', False): raise
                retries += 1
                remaining = None if deadline is None else deadline - clock()
                save(state/'discovery-status.json', dict(status='WAITING_FOR_DISCOVERY',
                    error=str(error), retry_count=retries, updated_at=time.time(),
                    wait_forever=deadline is None, submitted=False))
                print('DISCOVERY_WAIT retry=%d; capacity unknown; no job submitted; %s' %
                    (retries, error), flush=True)
                if remaining is not None and remaining <= 0:
                    raise ValueError('DISCOVERY_WAIT_EXPIRED: no job submitted') from error
                sleep(args.memory_poll_seconds if remaining is None else min(args.memory_poll_seconds, remaining))
                continue
            if seconds and clock() >= deadline:
                raise ValueError('DISCOVERY_WAIT_EXPIRED: preparation completed after deadline; no job submitted')
            save(state/'discovery-status.json', dict(status='PREPARED_NOT_SUBMITTED',
                attempt=str(attempt), retry_count=retries, updated_at=time.time(), submitted=False))
            return attempt
    except Exception as error:
        save(state/'discovery-status.json', dict(status='CONTROLLER_FAILED',
            error=str(error), updated_at=time.time(), submitted=False))
        raise


def select(root, state, resources, args, *, scan=None, clock=time.monotonic, sleep=time.sleep, query=None):
    seconds = waiting_seconds(args)
    make_policy(['validation-only'], args.min_available_gib, args.routed_radix,
                args.startup_timeout, args.qualification_timeout, args.inventory_timeout)
    excluded = node_exclusions.parse(os.environ.get('SAM_EXCLUDE_NODES', ''))
    if excluded:
        print('NODE_EXCLUSIONS hosts=' + ','.join(excluded), flush=True)
    helper=screening.load_discovery(root)
    need=screening.requirements(resources,args.min_available_gib)
    deadline=None if seconds is None else clock()+seconds
    query=query or query_pacing.PacedQuery(state,save,clock=clock,sleep=sleep)
    scanner=scan or (lambda d,q,n: screening.scan(d,q,n,
        runner=lambda argv:recorded_query(state,argv,query,q),
        stop_when_enough=True,excluded=excluded))
    first=True
    try:
        while True:
            if not first and deadline is not None and clock() >= deadline:
                raise ValueError('MEMORY_WAIT_EXPIRED: insufficient eligible nodes; no job submitted')
            first=False
            try:
                snapshot=scanner(helper,args.queue,need)
                snapshot=node_exclusions.apply(snapshot,excluded,need['nodes'])
            except TemporaryQueryError as error:
                status = 'QUERY_RESPONSE_EMPTY_RETRY' if isinstance(error, EmptyQueueReply) else 'QUERY_TEMPORARY_RETRY'
                save(state/'memory-screen-status.json',dict(status=status,
                    candidates=None, required=need['nodes'], updated_at=time.time(), error=str(error),
                    wait_forever=deadline is None, submitted=False))
                print('MEMORY_SCREEN candidates=UNKNOWN required=%d; %s; no nodes reserved yet' % (need['nodes'],status),flush=True)
            else:
                save(state/'memory-selection.latest.json',snapshot)
                reasons=dict(Counter(reason for row in snapshot.get('nodes',[]) for reason in row.get('reasons',[])))
                unconfirmed=sum('query_or_parse_failed' in row.get('reasons',[]) for row in snapshot.get('nodes',[]))
                status='CANDIDATES_FOUND_NOT_RESERVED' if snapshot['candidates_found'] >= need['nodes'] else 'WAITING_FOR_CANDIDATES'
                save(state/'memory-screen-status.json',dict(status=status,candidates=snapshot['candidates_found'],
                    required=need['nodes'],updated_at=time.time(),rejection_counts=reasons,unconfirmed_nodes=unconfirmed,
                    wait_forever=deadline is None,submitted=False))
                print('MEMORY_SCREEN candidates=%d required=%d unconfirmed=%d; no nodes reserved yet; wait=%s; rejected=%s' %
                    (snapshot['candidates_found'],need['nodes'],unconfirmed,'forever' if deadline is None else 'bounded',
                     json.dumps(reasons,sort_keys=True)),flush=True)
                if snapshot['candidates_found'] >= need['nodes']:
                    # A scan that overran a positive finite deadline cannot submit.
                    if seconds and clock() >= deadline:
                        raise ValueError('MEMORY_WAIT_EXPIRED: scan completed after deadline; no job submitted')
                    hosts=snapshot['proposed_hosts']
                    if len(hosts)!=need['nodes']:
                        raise ValueError('candidate selector returned incomplete host set')
                    policy=make_policy(hosts,args.min_available_gib,args.routed_radix,
                        args.startup_timeout,args.qualification_timeout,args.inventory_timeout)
                    save(state/'node-selection.json',snapshot)
                    save(state/'startup-policy.json',policy)
                    return policy
            remaining=None if deadline is None else deadline-clock()
            if remaining is not None and remaining <= 0:
                raise ValueError('MEMORY_WAIT_EXPIRED: insufficient eligible nodes; no job submitted')
            sleep(args.memory_poll_seconds if remaining is None else min(args.memory_poll_seconds,remaining))
    except Exception as error:
        save(state/'memory-screen-status.json',dict(status='CONTROLLER_FAILED',updated_at=time.time(),
            error=str(error),wait_forever=deadline is None,submitted=False))
        raise

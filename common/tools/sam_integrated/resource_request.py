"""Let the scheduler select the required allocation from a full qualified pool."""
import re
import time
from tools.sam_node_admission.node_candidates import requirements
from tools.sam_integrated.admission import save
from tools.sam_donau_validation import resource_policy
from tools.sam_donau_validation.startup_control import node_directive
from tools.sam_integrated import candidate_pool


def prepare(state,resources,args,*,query=None,clock=time.monotonic,sleep=time.sleep):
    need=requirements(resources,args.min_available_gib)
    snapshot=candidate_pool.select(state,need,args,query=query,clock=clock,sleep=sleep)
    policy=resource_policy.make(need,args.min_available_gib,args.routed_radix,
        args.startup_timeout,args.qualification_timeout,args.inventory_timeout,
        candidate_hosts=snapshot['candidate_hosts'])
    save(state/'startup-policy.json',policy)
    save(state/'resource-request.json',dict(selection_mode='scheduler_candidate_pool',requirements=need,
        candidate_hosts=snapshot['candidate_hosts'],exact_allocation_fixed=False,
        candidate_snapshot_started_at=snapshot['started_at'],candidate_snapshot_finished_at=snapshot['finished_at'],
        allocation_verified=False,submitted=False,
        actual_memavailable_verified=False,memory_status='NOT_VERIFIED'))
    print('RESOURCE_REQUEST nodes=%d ranks=%d ranks/node=%d threads=%d; scheduler selects from full candidate pool; '
          'runtime MemAvailable floor=%d GiB; ready for submission' %
          (need['nodes'],need['ranks'],need['ranks_per_node'],need['threads'],args.min_available_gib),flush=True)
    return policy


def render(script,policy):
    resource_policy.validate(policy);n=policy['requirements'];lines=script.splitlines()
    if any(re.match(r'^#DSUB\s+(?:-nl|--node-list)(?:\s|=|$)',line) for line in lines):
        raise ValueError('request already contains a node-name constraint')
    memory=n['scheduler_bytes_per_node']//(n['ranks_per_node']*(1<<30))
    expected=['#DSUB -nn %d'%n['nodes'],'#DSUB -N %d'%n['ranks'],
        '#DSUB -rpn %d'%n['ranks_per_node'],'#DSUB -x job',
        '#DSUB -R "cpu=%d;mem=%dG"'%(n['cpus_per_node']//n['ranks_per_node'],memory)]
    if any(lines.count(line)!=1 for line in expected):
        raise ValueError('scheduler request differs from resource startup policy')
    if 'candidate_hosts' not in policy:
        raise ValueError('submission requires a screened candidate pool')
    anchor='#DSUB -nn %d\n'%n['nodes']
    if anchor not in script: raise ValueError('missing node directive newline')
    return script.replace(anchor,anchor+node_directive(policy['candidate_hosts'])+'\n',1)

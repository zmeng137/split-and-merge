"""Production swap package identity and whole-node Donau boundary.

Installed hardware is planning input. Scheduler state is never admission input.
"""
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shlex
import shutil
from .io import positive, read_json, require, sha256, write_json

LAUNCH_MODE = 'swap-direct-node-total-v1'
GIB = 1 << 30


@dataclass(frozen=True)
class SwapPackage:
    root: Path
    binary: Path
    site_env: Path
    source_commit: str
    binary_sha256: str
    package_manifest_sha256: str


def _file(root, name):
    require(isinstance(name, str) and not Path(name).is_absolute() and '..' not in Path(name).parts,
            'unsafe package member')
    path = root / name
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root),
            'package member missing or unsafe: '+name)
    return path


def load_swap_package(root):
    root = Path(root).resolve(strict=True)
    manifest = _file(root, 'swap-installation.json')
    require(manifest.stat().st_size <= 16 << 10, 'installation identity exceeds bound')
    value = read_json(manifest)
    require(value.get('schema') == 'sam.swap.installation.v1', 'unsupported swap installation')
    require(re.fullmatch('[0-9a-f]{40}', value.get('source_commit', '')) is not None,
            'invalid source commit')
    binary = _file(root, value['binary'])
    require(os.access(binary, os.X_OK), 'SAM binary is not executable')
    require(sha256(binary) == value['binary_sha256'], 'selected SAM executable changed')
    return SwapPackage(root, binary, _file(root, value['site_env']), value['source_commit'],
                       value['binary_sha256'], sha256(manifest))


def is_direct_attempt(attempt):
    receipt = read_json(Path(attempt)/'attempt.json')
    mode = receipt.get('launch_mode')
    require(mode is None or mode == LAUNCH_MODE, 'unknown attempt launch_mode')
    return mode == LAUNCH_MODE


DIRECT_FILES = ('user.json','site.json','discovery.json','job.json','deployment.json',
                'plan.json','plan.json.job.json','verified-resources.json','planning-command.json',
                'sam-command.json','launch.sh','submit.sh','scientific-job.json','scientific-plan.json',
                'scientific-command.json','allocation-summary.json','scheduler-request.json')


def prepare_direct(user_path, site, runner):
    import datetime
    import uuid
    from .scientific import prepare_scientific
    from .planning import plan_for_queue
    from .swap import allocation_summary, direct_sam_command
    from .controller import validate_site, validate_site_paths
    validate_site_paths(site)
    package=load_swap_package(site['package']);user=read_json(user_path)
    work=Path(site['work_root']).resolve()
    require(not work.is_relative_to(package.root),'attempts must be outside immutable package')
    work.mkdir(parents=True,exist_ok=True)
    root=work/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:12])
    root.mkdir()
    write_json(root/'user.json',user);write_json(root/'site.json',site)
    try:
        prepare_scientific(package.binary,user,root,runner=runner)
        validate_site(site)
        queue=site['queues'][0]
        snapshot=installed_capacity(site,queue)
        planned=plan_for_queue(package.binary,user,site,snapshot,root/queue,scientific_root=root,runner=runner)
        attempt=Path(planned['attempt']);resources=planned['resources']
        request=scheduler_request(read_json(attempt/'plan.json'),site)
        for name,value in (('user.json',user),('site.json',site),('discovery.json',snapshot),
                           ('scheduler-request.json',request)):
            write_json(attempt/name,value)
        write_json(attempt/'sam-command.json',dict(argv=direct_sam_command(package.binary,attempt)))
        launch,script=render_swap_scripts(package,attempt,request,site,queue)
        for name,value in (('launch.sh',launch),('submit.sh',script)):
            with (attempt/name).open('x',encoding='utf-8',newline='\n') as stream:stream.write(value)
        (attempt/'launch.sh').chmod(0o700)
        receipt=dict(schema='sam.auto.attempt.v1',launch_mode=LAUNCH_MODE,job_kind='swap',
                     source_commit=package.source_commit,binary_sha256=package.binary_sha256,
                     package_manifest_sha256=package.package_manifest_sha256,
                     package=str(package.root),attempt=str(attempt),queue=queue,
                     steps=planned['steps'],compiled_entries=planned['compiled_entries'],
                     files={name:sha256(attempt/name) for name in DIRECT_FILES})
        write_json(attempt/'attempt.json',receipt)
        write_json(root/'selected.json',dict(attempt=str(attempt)))
        print('READY estimated nodes=%d MPI ranks=%d threads/rank=%d cores=%d memory/node=%d GiB'%
              (request['nodes'],request['mpi_world_ranks'],request['threads_per_rank'],
               request['mpi_world_ranks']*request['threads_per_rank'],request['memory_gib_per_node']))
        return attempt
    except Exception as error:
        write_json(root/'preparation-failed.json',dict(status='failed',error=str(error)))
        raise ValueError(str(error)+'; preparation evidence: '+str(root)) from error


def verify_direct_attempt(attempt):
    from .problem import job_kind
    from .swap import validate_plan, counts, recorded_sam_command, allocation_summary
    attempt=Path(attempt).resolve(strict=True);receipt=read_json(attempt/'attempt.json')
    require(receipt.get('schema')=='sam.auto.attempt.v1' and receipt.get('launch_mode')==LAUNCH_MODE and
            receipt.get('job_kind')=='swap' and receipt.get('attempt')==str(attempt),'invalid direct attempt identity')
    require(set(receipt['files'])==set(DIRECT_FILES),'direct frozen file set changed')
    for name in DIRECT_FILES:
        path=attempt/name
        require(path.is_file() and not path.is_symlink() and sha256(path)==receipt['files'][name],
                'frozen file changed: '+name)
    job=read_json(attempt/'job.json');site=read_json(attempt/'site.json')
    require(job_kind(job)=='swap' and read_json(attempt/'user.json')==job,'direct scientific input changed')
    package=load_swap_package(receipt['package'])
    require(str(package.root)==str(Path(site['package']).resolve()) and
            all(getattr(package,key)==receipt[key] for key in ('source_commit','binary_sha256','package_manifest_sha256')),
            'direct installation identity changed')
    plan=read_json(attempt/'plan.json');validate_plan(attempt,job,plan)
    resources=plan['resources']
    require(read_json(attempt/'verified-resources.json')==resources,'generated resource identity changed')
    require(all(receipt[k]==v for k,v in counts(plan).items()),'direct operation counts changed')
    request=scheduler_request(plan,site)
    require(read_json(attempt/'scheduler-request.json')==request,'scheduler request changed')
    require(read_json(attempt/'allocation-summary.json')==allocation_summary(resources,sha256(attempt/'plan.json'),
            sha256(attempt/'scientific-plan.json')),'allocation summary changed')
    recorded_sam_command(package.binary,attempt)
    launch,script=render_swap_scripts(package,attempt,request,site,receipt['queue'])
    require((attempt/'launch.sh').read_text(encoding='utf-8')==launch and
            (attempt/'submit.sh').read_text(encoding='utf-8')==script,'direct launch script changed')
    return package,receipt,resources


def installed_capacity(site, queue):
    value = site.get('installed_capacity', {})
    require(value.get('schema') == 'sam.swap.installed_capacity.v1' and
            isinstance(value.get('provenance'), str) and value['provenance'],
            'swap requires explicit installed_capacity with provenance')
    require(value.get('architecture') == site.get('architecture', 'aarch64'),
            'installed architecture differs from site')
    cpus = positive(value.get('node_cpus'), 'installed node CPUs')
    physical = positive(value.get('node_memory_bytes'), 'installed node memory')
    # Round capacity DOWN before planning; the whole-node request stays exact.
    memory = min(physical, positive(site.get('node_memory_cap_gib'), 'node cap')*GIB)//GIB*GIB
    require(memory > 0, 'installed node memory below one GiB')
    count = positive(value.get('installed_nodes'), 'installed node count')
    limit = positive(value.get('per_job_node_limit'), 'installed per-job limit')
    return dict(schema='sam.swap.installed_snapshot.v1', queue=queue,
                capacity_nodes=count, per_job_node_limit=min(count, limit),
                nodes=[dict(architecture=value['architecture'],cpu_capacity=cpus,
                            memory_capacity_bytes=memory)],
                provenance=value['provenance'], physical_node_memory_bytes=physical,
                planning_node_memory_bytes=memory, availability='NOT_QUERIED_SCHEDULER_OWNS_WAITING')


def scheduler_request(plan, site):
    """Default exclusive; opt in with allocation_mode='shared-affinity' and
    scheduler_cpu_per_node to reserve an explicit bounded kernel affinity.
    """
    r = plan['resources']; budget = plan['deployment']['budget']
    require(r['request']['native_resident_memory'].get('memory_admission_policy') == 'node-total-v1',
            'direct swap requires native node-total-v1 memory policy')
    n=positive(r['required_nodes'],'nodes'); d=positive(r['ranks_per_node'],'density')
    t=positive(r['threads_per_rank'],'threads'); world=positive(r['world_ranks'],'MPI world')
    aux=budget['auxiliary_threads']
    require(type(aux) is int and aux>=0, 'invalid auxiliary thread count')
    cap=installed_capacity(site, site['queues'][0])
    require(n<=min(cap['capacity_nodes'],cap['per_job_node_limit'],site.get('max_nodes_per_job',n)),
            'plan exceeds installed/per-job node capacity')
    memory=positive(budget['node_memory_bytes'],'node memory')
    require(world==n*d and d*(t+aux)<=cap['nodes'][0]['cpu_capacity'], 'invalid uniform MPI/CPU geometry')
    require(memory%GIB==0 and memory<=cap['planning_node_memory_bytes'], 'node request exceeds integral installed cap')
    reserve=max(2*GIB,(memory+19)//20)
    require(0<r['node_memory_ceiling']<=memory-reserve and
            r['rank_memory_ceiling']==r['node_memory_ceiling'], 'node memory compatibility ceiling mismatch')
    mode=site.get('allocation_mode','exclusive')
    require(mode in ('exclusive','shared-affinity'),'unknown allocation mode')
    avoidance=site.get('shared_cpu_avoidance')
    require(avoidance is None or (mode=='shared-affinity' and avoidance=='startup-v1'),
            'CPU avoidance requires explicit shared startup-v1 policy')
    cpus=d*(t+aux)
    if mode=='shared-affinity':
        cpus=positive(site.get('scheduler_cpu_per_node'),'shared scheduler CPU reservation')
        require(d*(t+aux)<=cpus<=cap['nodes'][0]['cpu_capacity'],
                'shared CPU reservation outside compute/installed bounds')
    else:
        require('scheduler_cpu_per_node' not in site,'CPU reservation requires shared-affinity mode')
    request=dict(schema='sam.swap.scheduler_request.v1', scheduler_replicas=n,
                scheduler_ranks_per_node=1, nodes=n,cpu_per_node=cpus,
                memory_gib_per_node=memory//GIB,mpi_world_ranks=world,
                mpi_ranks_per_node=d,threads_per_rank=t,cpus_per_rank=t+aux,
                capacity_status='ESTIMATED_REQUEST_NOT_MEASURED')
    if mode=='shared-affinity':request['allocation_mode']=mode
    if avoidance is not None:request['shared_cpu_avoidance']=avoidance
    return request


def _directive_path(attempt):
    require(re.fullmatch(r'[A-Za-z0-9_./:-]+',str(attempt)) is not None,
            'Donau attempt path must use simple ASCII path characters')


def render_swap_scripts(package, attempt, request, site, queue):
    from . import __main__
    q=shlex.quote
    for value in (queue,site['account']):
        require(re.fullmatch('[A-Za-z0-9_.-]+',value) is not None, 'unsafe scheduler identifier')
    # Donau directives cannot quote arbitrary paths.
    _directive_path(attempt)
    launch=['#!/bin/bash -l','set -euo pipefail',
            'export SAM_HPCKIT_SETVARS='+q(site['hpckit_setvars']),
            'export SAM_HPCKIT_ROOT='+q(site['hpckit_root']),
            'if ! source '+q(str(package.site_env))+'; then',
            '  export SAM_SWAP_ENVIRONMENT_ERROR="site loader could not be sourced"',
            'elif ! load_lingsheng_site_env >'+q(str(attempt/'environment.log'))+' 2>&1; then',
            '  export SAM_SWAP_ENVIRONMENT_ERROR="HPCKit environment setup failed; see environment.log"',
            'fi',
            'exec python3 -B '+q(str(Path(__main__.__file__).resolve()))+' --run '+q(str(attempt)),'']
    mode=request.get('allocation_mode','exclusive')
    require(mode in ('exclusive','shared-affinity'),'unknown allocation mode')
    allocation=('#DSUB -a core[count=%d]'%request['cpu_per_node']
                if mode=='shared-affinity' else '#DSUB -x job')
    script=['#!/bin/bash','#DSUB -n sam-swap','#DSUB --mpi hmpi',allocation,
            '#DSUB -q '+queue,'#DSUB -A '+site['account'],
            '#DSUB -N '+str(request['nodes']),'#DSUB -rpn 1','#DSUB -nn '+str(request['nodes']),
            '#DSUB -R "cpu=%d;mem=%dG"'%(request['cpu_per_node'],request['memory_gib_per_node']),
            '#DSUB --cwd '+str(attempt),'#DSUB -o '+str(attempt/'scheduler.out.%A.log'),
            '#DSUB -e '+str(attempt/'scheduler.err.%A.log'),'set -euo pipefail',
            'exec '+q(str(attempt/'launch.sh')),'']
    return '\n'.join(launch),'\n'.join(script)


def _drun():
    found=shutil.which('drun')
    if found:return str(Path(found).resolve())
    candidates=set()
    for name in ('dsub','dattach'):
        found=shutil.which(name)
        if found:
            for folder in (Path(found).parent,Path(found).resolve().parent):
                path=folder/'drun'
                if path.is_file() and os.access(path,os.X_OK):candidates.add(str(path.resolve()))
    require(len(candidates)==1,'drun unavailable or ambiguous; no SSH fallback')
    return candidates.pop()


def build_swap_mpi_launch(package, attempt, request, inherited):
    require(inherited.get('CCS_JOB_ID') and inherited.get('CCS_ALLOC_FILE'),'run requires a Donau allocation')
    require(request.get('scheduler_replicas')==request['nodes'] and
            request.get('scheduler_ranks_per_node')==1, 'placement requires whole-node direct allocation')
    mode=request.get('allocation_mode','exclusive')
    require(mode in ('exclusive','shared-affinity'),'unknown allocation mode')
    avoidance=request.get('shared_cpu_avoidance')
    require(avoidance is None or (mode=='shared-affinity' and avoidance=='startup-v1'),
            'CPU avoidance requires explicit shared startup-v1 policy')
    if mode=='shared-affinity':
        require(positive(request.get('cpu_per_node'),'shared CPU reservation')>=
                request['mpi_ranks_per_node']*request['cpus_per_rank'],
                'shared CPU reservation below compute geometry')
    path=Path(inherited['CCS_ALLOC_FILE'])
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=1<<20,'invalid allocation file')
    raw=path.read_bytes(); rows={}
    for line in raw.decode('utf-8').splitlines():
        if not line.strip() or line.lstrip().startswith('#'):continue
        fields=line.split()
        require(len(fields)>=3 and re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]*',fields[0]) and
                fields[0] not in rows and all(v.isascii() and v.isdigit() and int(v)>0 for v in fields[1:3]),
                'invalid or duplicate Donau allocation row')
        if mode=='shared-affinity':
            require(int(fields[1])==request['cpu_per_node'],'allocation CPU count differs from shared reservation')
        require(int(fields[2])==1,'allocation must have one scheduler replica per node')
        rows[fields[0]]=line.strip()
    require(len(rows)==request['nodes'],'allocation host count differs from request')
    # Retain original bytes. Only HMPI sees a private ordered copy.
    (attempt/'allocation.original').write_bytes(raw)
    ordered=attempt/'allocation.hmpi'
    with ordered.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(''.join(rows[h]+'\n' for h in sorted(rows)))
    site=read_json(attempt/'site.json');prefix=Path(site['hmpi_prefix'])
    require(prefix.is_absolute() and (prefix/'bin/mpirun').is_file(),'configured HMPI mpirun missing')
    drun=_drun()
    env={key:value for key,value in inherited.items() if not key.startswith('OMPI_MCA_plm_rsh')}
    env.update(CCS_ALLOC_FILE=str(ordered),OMPI_MCA_plm='donau',OMPI_MCA_ras='donau',
               OMPI_MCA_plm_rsh_agent=drun,OMPI_MCA_plm_donau_args='-N '+str(request['nodes']))
    env['PATH']=str(Path(drun).parent)+':'+env.get('PATH','')
    env.update(OMP_NUM_THREADS=str(request['threads_per_rank']),KML_BLAS_NUM_THREADS=str(request['threads_per_rank']),
               KML_BLAS_THREAD_TYPE='OMP',OMP_DYNAMIC='FALSE',OMP_MAX_ACTIVE_LEVELS='1',
               OMP_PROC_BIND='close',OMP_PLACES='cores',
               UCX_TLS='self,rc,sm',UCX_RC_VERBS_ROCE_LOCAL_SUBNET='y',UCX_UD_VERBS_ROCE_LOCAL_SUBNET='y',
               SAM_LINGSHENG_WORLD_RANKS=str(request['mpi_world_ranks']),
               SAM_LINGSHENG_RANKS_PER_NODE=str(request['mpi_ranks_per_node']),
               SAM_LINGSHENG_REQUIRED_NODES=str(request['nodes']),
               SAM_LINGSHENG_THREADS_PER_RANK=str(request['threads_per_rank']),
               SAM_LINGSHENG_AUXILIARY_THREADS=str(request['cpus_per_rank']-request['threads_per_rank']),
               SAM_SWAP_EXCLUSIVE_NODE='1',
               SAM_SWAP_STARTUP_ROOT=str(attempt/'placement'),SAM_SWAP_LIVE_ROOT=str(attempt/'live'))
    # Never let inherited scope claim exclusive authority for shared nodes.
    env.pop('SAM_SWAP_ALLOCATION_MODE',None)
    env.pop('SAM_SWAP_RESERVED_CPUS',None)
    env.pop('SAM_SWAP_CPU_AVOIDANCE',None)
    if avoidance is not None:env['SAM_SWAP_CPU_AVOIDANCE']=avoidance
    if mode=='shared-affinity':
        # Donau's core-affinity MPI hint describes scheduler replicas, not
        # our independent MPI rank geometry. Keep the kernel/task boundary;
        # let the explicit ppr mapping and rank entry place the MPI ranks.
        env.pop('CCS_COSCHED_MPI_AFFINITY_FILE',None)
        env.pop('SAM_SWAP_EXCLUSIVE_NODE',None)
        env.update(SAM_SWAP_ALLOCATION_MODE=mode,SAM_SWAP_RESERVED_CPUS=str(request['cpu_per_node']))
    from .swap_placement import CONFLICTING_BINDINGS, HBM_ENVIRONMENT
    for key in CONFLICTING_BINDINGS+HBM_ENVIRONMENT:env.pop(key,None)
    argv=[str(prefix/'bin/mpirun'),'--prefix',str(prefix),'--mca','plm','donau','--mca','ras','donau',
          '--mca','plm_rsh_agent',drun,'--mca','plm_donau_args','-N '+str(request['nodes']),
          '--oversubscribe','--map-by','ppr:%d:node'%request['mpi_ranks_per_node'],
          '--rank-by','slot','--bind-to','none']
    exports=('PATH','LD_LIBRARY_PATH','OMP_NUM_THREADS','KML_BLAS_NUM_THREADS','KML_BLAS_THREAD_TYPE',
             'OMP_DYNAMIC','OMP_MAX_ACTIVE_LEVELS','OMP_PROC_BIND','OMP_PLACES',
             'UCX_TLS','UCX_RC_VERBS_ROCE_LOCAL_SUBNET','UCX_UD_VERBS_ROCE_LOCAL_SUBNET',
             'SAM_LINGSHENG_WORLD_RANKS','SAM_LINGSHENG_RANKS_PER_NODE',
             'SAM_LINGSHENG_REQUIRED_NODES','SAM_LINGSHENG_THREADS_PER_RANK',
             'SAM_LINGSHENG_AUXILIARY_THREADS','SAM_SWAP_STARTUP_ROOT','SAM_SWAP_LIVE_ROOT',
             'SAM_SWAP_EXCLUSIVE_NODE','SAM_SWAP_ALLOCATION_MODE','SAM_SWAP_RESERVED_CPUS','SAM_SWAP_CPU_AVOIDANCE','CCS_JOB_ID',
             'SAM_ZN_SVD_ROW_CACHE', 'SAM_ZN_SPLIT_FROM_GROUP', 'SAM_ZN_SECTOR_GRID',
             'SAM_ZN_SECTOR_GRID_MAX_BYTES', 'SAM_ZN_PARTIAL_SVD', 'SAM_ZN_SECTOR_GROUPS')
    for key in exports:
        if key in env:argv+=['-x',key]
    extra=site.get('mpi_environment',{})
    require(isinstance(extra,dict) and all(re.fullmatch(r'(?:UCX_[A-Z0-9_]+|OMPI_MCA_routed_radix)',k) and
            isinstance(v,str) and '\0' not in v for k,v in extra.items()),'invalid configured MPI environment')
    for key,value in extra.items():env[key]=value;argv+=['-x',key]
    # Donau launches every daemon with the HNP as its parent. Keep all daemons
    # in the HNP's radix group: the default 64 can stall startup above 64 nodes.
    # Set the MCA argument as well as the environment so drun's orted inherits it.
    radix=max(64,1 << (request['nodes']-1).bit_length())
    configured=extra.get('OMPI_MCA_routed_radix')
    if configured is not None:
        require(re.fullmatch(r'[0-9]+',configured) is not None and
                0<int(configured)<=2147483647,'invalid configured routed radix')
        radix=max(radix,int(configured))
    require(radix<=2147483647,'required routed radix exceeds MCA integer range')
    env['OMPI_MCA_routed_radix']=str(radix)
    argv+=['--mca','routed_radix',str(radix)]
    from .swap import recorded_sam_command
    argv+=['-n',str(request['mpi_world_ranks']),'python3','-B',
           str(Path(__file__).with_name('swap_placement.py')),'--']+recorded_sam_command(package.binary,attempt)
    return argv,env

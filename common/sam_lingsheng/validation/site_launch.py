"""Actual-allocation manual T4 launch, using the accepted HMPI environment."""
import json
import os
from pathlib import Path
import shlex
import subprocess
from .bundle import sha256
from .execution import write_new
from .cpu_allowance import validated_allowance
from tools.lingsheng_probe.lib.cpu_roles import _cpu_list
from sam_lingsheng.launcher import (HMPI_PREFIX, HMPI_SHA256, EXPORT_NAMES,
    parse_allocated_hosts, regular_file, read_bounded)

PLACEMENT_POLICY = 'numa_eligible_spread_v1'


def assignments(resources, hosts, inventories):
    """Select disjoint physical CPUs inside one NUMA domain for each rank."""
    rpn=resources['ranks_per_node'];threads=resources['threads_per_rank'];auxiliary=resources['request']['budget']['auxiliary_threads']
    if (type(rpn) is not int or rpn<=0 or type(threads) is not int or threads<=0 or
            type(auxiliary) is not int or auxiliary<0):
        raise ValueError('invalid rank CPU geometry')
    cpus=threads+auxiliary
    if len(hosts)!=resources['required_nodes'] or resources['world_ranks']!=len(hosts)*rpn:
        raise ValueError('allocation geometry mismatch')
    result=[]
    for index,host in enumerate(hosts):
        doc=inventories[host]
        if doc['host']!=host.split('.')[0] or doc['schema_version']!=2:
            raise ValueError('host inventory identity mismatch')
        online=set(_cpu_list(doc.get('online_cpus'), 'online CPUs'))
        isolated=set(_cpu_list(doc.get('isolated_cpus'), 'isolated CPUs'))
        parent=set(_cpu_list(doc.get('affinity_cpus'), 'diagnostic parent affinity'))
        allowance=validated_allowance(doc)
        if not (isolated|parent|allowance)<=online:
            raise ValueError('CPU inventory contains offline CPUs')
        # The SSH parent's housekeeping affinity is diagnostic, not permission.
        eligible=online&isolated&allowance
        if not eligible:raise ValueError('no allocated isolated online CPUs')
        if doc['mem_available_bytes']<resources['node_peak_bytes'][index]:
            raise ValueError('observed available node memory below planned peak')
        used=set()
        domains=[]
        covered=set();numa_ids=set()
        for domain in doc['numa_nodes']:
            members=set(_cpu_list(domain.get('cpus'), 'NUMA CPUs', allow_empty=True))
            if (type(domain['id']) is not int or domain['id']<0 or domain['id'] in numa_ids or
                    covered&members):
                raise ValueError('invalid or overlapping NUMA CPU inventory')
            covered.update(members);numa_ids.add(domain['id'])
            available=eligible&members
            if len(available)>=cpus:
                domains.append((domain['id'],available))
        if not online<=covered:
            raise ValueError('online CPUs missing from NUMA inventory')
        domains.sort(key=lambda x:x[0])
        if not domains:raise ValueError('insufficient disjoint CPUs in a single NUMA domain')
        cursor=0
        for local in range(rpn):
            selected=None
            # Spread sparse ranks over all eligible domains; denser placements
            # make round-robin passes and skip only exhausted single domains.
            first=local*len(domains)//rpn if rpn<=len(domains) else cursor
            for delta in range(len(domains)):
                position=(first+delta)%len(domains)
                numa,members=domains[position]
                available=sorted(members-used)
                if len(available)>=cpus:
                    selected=available[:cpus];cursor=(position+1)%len(domains);break
            if selected is None:raise ValueError('insufficient disjoint CPUs in a single NUMA domain')
            used.update(selected)
            result.append(dict(world_rank=index*rpn+local,host=host,numa_id=numa,cpu_ids=selected))
    return result


def prepare(root, attempt, resources, inherited):
    """Collect four live inventories once; retain exact rankfile and identities."""
    if not inherited.get('CCS_JOB_ID'):raise ValueError('requires a current Donau allocation')
    hosts=parse_allocated_hosts(read_bounded(inherited.get('CCS_ALLOC_FILE','')),resources['required_nodes'])
    inventory=attempt/'inventory';inventory.mkdir()
    collector=root/'sam_lingsheng/validation/host_inventory.py'
    ssh=regular_file(inherited.get('PROBE_SSH_WRAPPER','/usr/bin/ssh'),executable=True)
    observations={}
    for host in hosts:
        command=['python3',str(collector),'--expected-host',host,'--output-dir',str(inventory)]
        subprocess.run([str(ssh),'-o','BatchMode=yes','-o','ConnectTimeout=15',host,
                        shlex.join(command)],check=True,timeout=45)
        observations[host]=json.loads(read_bounded(str(inventory/(host.split('.')[0]+'.json'))))
    selected=assignments(resources,hosts,observations)
    rankfile=attempt/'rankfile'
    with rankfile.open('x',encoding='utf-8') as stream:
        for item in selected:
            stream.write(f"rank {item['world_rank']}={item['host']} slot="+','.join(map(str,item['cpu_ids']))+'\n')
    prefix=Path(inherited.get('SAM_HMPI_PREFIX',HMPI_PREFIX)).resolve()
    if inherited.get('OPAL_PREFIX')!=str(prefix):raise ValueError('HMPI prefix differs from loaded environment')
    mpi=regular_file((prefix/'bin/mpirun').resolve(),executable=True)
    if mpi.parent!=prefix/'bin':raise ValueError('HMPI executable escapes verified prefix')
    digest=inherited.get('SAM_HMPI_LAUNCHER_SHA256',HMPI_SHA256)
    if sha256(mpi)!=digest:raise ValueError('HMPI executable hash mismatch')
    receipt={'schema':'sam.lingsheng-validation-placement.v1','ccs_job_id':inherited['CCS_JOB_ID'],
        'hosts':hosts,'assignments':selected,'rankfile_sha256':sha256(rankfile),'hmpi_sha256':digest,
        'cpu_allowance_scope':'collector_cgroup_only',
        'placement_policy':PLACEMENT_POLICY,
        'inventory_sha256':{host:sha256(inventory/(host.split('.')[0]+'.json')) for host in hosts}}
    write_new(attempt/'placement.json',receipt)
    env=dict(inherited)
    for name in ('OMP_NUM_THREADS','BLAS_NUM_THREADS','KML_BLAS_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        env[name]=str(resources['threads_per_rank'])
    env.update(OMP_DYNAMIC='FALSE',OMP_PROC_BIND='close',OMP_PLACES='cores',OMP_MAX_ACTIVE_LEVELS='1')
    for name in ('KML_BLAS_USE_HBM','KML_BLAS_NOT_USE_HBM'):env.pop(name,None)
    exports=[]
    for name in EXPORT_NAMES:
        if name in env:exports+=['-x',name]
    command=[str(mpi),'--prefix',str(prefix),'--mca','plm_rsh_agent',str(ssh),*exports,
        '-x','UCX_TLS=self,rc,sm','-x','UCX_RC_VERBS_ROCE_LOCAL_SUBNET=y',
        '-x','UCX_UD_VERBS_ROCE_LOCAL_SUBNET=y','--mca','rmaps_rank_file_physical','true',
        '--rankfile',str(rankfile),'-n',str(resources['world_ranks'])]
    return command,env


def payload(command, argv, *, telemetry=None):
    result=list(command)
    if telemetry is not None:result+=['-x','SAM_VALIDATION_TELEMETRY_DIR='+str(telemetry)]
    return result+['/usr/bin/env','-u','KML_BLAS_USE_HBM','-u','KML_BLAS_NOT_USE_HBM',*map(str,argv)]

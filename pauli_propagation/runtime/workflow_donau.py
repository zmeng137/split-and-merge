"""Current-allocation topology and qualified two-level MPI launch for resident roles."""
import os
from pathlib import Path
import socket
import sys

from build_incremental import DRUN, pinned, read, require, save, sha
from performance_rank_entry_ab import (allocation_rows, cpu_list, numa_selection, read_numa_membership,
                                      validate_allocation)
from pilot_launch import SCHEMA, digest, team_snapshot
from qualification_support import mpi_command, memory_summary
from rank_entry import check_bindings, host_identity
from workflow_resources import check_slots


def probe(root, config, hosts):
    scheduler = config['scheduler']
    job, host = os.environ['CCS_JOB_ID'], host_identity()
    proof = read(root/'exclusive-proof.json')
    validate_allocation(proof, (root/'allocation-original.txt').read_text(), job, host,
                        sum(v['nodes'] for v in config['roles'].values()), scheduler['slots'],
                        scheduler['cpus'], scheduler['memory_mib'])
    role, = [name for name, members in hosts.items() if host in members]
    policy = config['roles'][role]
    online = cpu_list(Path('/sys/devices/system/cpu/online').read_text())
    os.sched_setaffinity(0, online)
    allowed = set(os.sched_getaffinity(0))
    reserved = cpu_list(proof['nodes'][host]['os_reserved_cpu_ids'])
    topology = {}
    for cpu in allowed | reserved:
        path = Path('/sys/devices/system/cpu/cpu%d/topology' % cpu)
        topology[cpu] = [int((path/key).read_text()) for key in ('physical_package_id','core_id')]
    numa = read_numa_membership(allowed)
    mask, plan = numa_selection(allowed, reserved, topology, numa, policy['rpn'], policy['threads'])
    used = {tuple(topology[c]) for c in [*mask, *reserved]}
    if host == hosts['forward'][0]:
        spare = next((c for c in sorted(allowed) if tuple(topology[c]) not in used), None)
        require(spare is not None, 'no independent physical controller core')
        mask.append(spare)
    available = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    charge = policy['rpn']*(policy['total'] + policy['process_margin']) + config['reserve_bytes']
    if host == hosts['forward'][0]:
        charge += config['controller_bytes']
    save(root/'topology'/(host+'.json'), dict(job=job,host=host,kernel_hostname=socket.gethostname(),
        cpus=mask,physical=[topology[c] for c in mask],cpu_budget=len(mask),numa_plan=plan,
        mem_available_bytes=available,charge_bytes=charge,os_reserved=sorted(reserved)))
    if config.get('saved_state') is None:
        require(available >= charge, 'observed physical host headroom below role requirement: host=%s available=%d required=%d' %
                (host,available,charge))
    else:
        # The allocation owner fits inherited SVD ceilings to all observed hosts
        # before launching measurement. Only those ceilings may shrink; all
        # process, system and controller reserves and native peak checks remain.
        fixed=policy['rpn']*policy['process_margin']+config['reserve_bytes']
        if host==hosts['forward'][0]:fixed+=config['controller_bytes']
        require(available>fixed,'saved measurement cannot hold fixed host reserves')


def launch(root, donor, folder, binary, args, hosts, policy, env, place, runtime_argc):
    folder.mkdir(parents=True)
    original = root/'allocation-original.txt'
    require(Path(env['CCS_ALLOC_FILE']).resolve()==original and runtime_argc in (0,4,5),
            'incorrect outer allocation or dynamic argument count')
    raw = original.read_bytes()
    rows = allocation_rows(raw.decode('utf-8'))
    require(set(rows)==set(place) and hosts and set(hosts)<=set(rows) and len(hosts)==len(set(hosts)),
            'role must cover distinct allocated hosts')
    rpn, threads = policy['rpn'], policy['threads']
    slots = {check_slots(rows[h], place[h]['cpu_budget'], rpn, threads) for h in hosts}
    require(len(slots)==1 and all(place[h]['host']==h and place[h]['job']==env['CCS_JOB_ID'] for h in hosts),
            'mixed or stale scheduler geometry')
    private = folder/'allocation-mpi.txt'
    data = team_snapshot(raw,hosts,rows)
    actual_rows = allocation_rows(data.decode('utf-8'))
    require(list(actual_rows)==hosts and actual_rows=={h:rows[h] for h in hosts}, 'changed role allocation')
    with private.open('xb') as stream:
        stream.write(data)
    mpi_env = dict(env,CCS_ALLOC_FILE=str(private))
    cmd, keys = mpi_command(donor,folder,root/'allocation.json',binary,args,hosts,rpn,threads,mpi_env,
                            allocation_rpn=slots.pop())
    cmd[1:1] = ['--mca','routed','direct']
    if runtime_argc == 0:
        cmd[4:4] = ['--mca','plm_base_verbose','10','--mca','ras_base_verbose','10']
    scope = folder/'hnp-scope.json'
    settings = {k:mpi_env[k] for k in keys}
    save(scope,dict(schema=SCHEMA,head=hosts[0],job=env['CCS_JOB_ID'],argv=cmd,runtime_argc=runtime_argc,
         environment=settings,allocation_sha256=digest(data),original_allocation=str(original),
         original_allocation_sha256=digest(raw)))
    argv = [sys.executable,'-I','-B',str(donor/'pilot_launch.py'),'--exec',str(scope),sha(scope)]
    local_head = host_identity() == hosts[0]
    if not local_head:
        argv = [DRUN,'-N','1','-nn','1','-rpn','1','-nl',hosts[0],*argv]
    if runtime_argc:
        argv.append('--')
    save(folder/'command.json',dict(mode='LOCAL_TEAM_HNP' if local_head else 'DRUN_TEAM_HNP', hosts=hosts, rpn=rpn, threads=threads,
        command=argv, mpi_command=cmd, executable=binary, hnp_scope_sha256=sha(scope)))
    return argv


def observe(folder, placement, job):
    record = read(folder/'command.json')
    hosts, rpn, threads = record['hosts'], record['rpn'], record['threads']
    scope = folder/'hnp-scope.json'
    pinned(scope,record['hnp_scope_sha256'])
    config, hnp = read(scope), read(folder/'hnp.json')
    pinned(config['original_allocation'],config['original_allocation_sha256'])
    private = config['environment']['CCS_ALLOC_FILE']
    pinned(private,config['allocation_sha256'])
    require(hnp['job']==job and hnp['host']==hosts[0] and hnp['hnp_scope_sha256']==sha(scope)
            and hnp['allocation_sha256']==sha(private) and len(hnp['runtime_argv'])==config['runtime_argc'],
            'role HNP identity or dynamic command differs')
    expected = config['argv'][config['argv'].index(record['executable']['path'],config['argv'].index('rank')+1):]
    expected += hnp['runtime_argv']
    for kind in ('preflight','rank'):
        records = [read(path) for path in folder.glob(kind+'-*.json')]
        check_bindings(records,hosts,job,rpn,threads)
        for row in records:
            rank = row['rank']
            pos = row['local_rank']*threads
            place = placement[row['host']]
            require(row['host']==hosts[rank//rpn] and row['local_rank']==rank%rpn
                    and row['cpus']==sorted(place['cpus'][pos:pos+threads])
                    and row['physical']==place['physical'][pos:pos+threads] and row['command']==expected,
                    'observed rank mapping or binary invocation differs')
            if kind=='rank':
                launch_row = read(folder/('native-launch-%d.json' % rank))
                require(launch_row['ccs_alloc_file']==private and launch_row['command']==expected
                        and launch_row['rank']==rank and launch_row['host']==row['host']
                        and row['returncode']==0 and row['thread_binding']['samples']>0
                        and not row['thread_binding']['off_mask_cpus'], 'native binding, allocation or exit differs')
    save(folder/'exit-evidence.json',dict(status='PASS',ranks=len(records),threads=threads,hosts=hosts,
        hnp_sha256=sha(folder/'hnp.json'),memory=memory_summary(records,job)))
    return records

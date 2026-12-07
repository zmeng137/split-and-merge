"""Bind each local MPI rank before importing a math runtime; capture actual exits."""
import ctypes
import json
import os
from pathlib import Path
import resource
import socket
import subprocess
import sys
import time
from platform_support import save, sha


def membership():
    fallback=None
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        version,controllers,path=line.split(':',2)
        if 'memory' in controllers.split(','):return path,'/sys/fs/cgroup/memory','memory.limit_in_bytes'
        if version=='0' and not controllers:fallback=(path,'/sys/fs/cgroup','memory.max')
    return fallback or (None,None,None)


def limits():
    path,mount,filename=membership();rows=[]
    if path is not None:
        current=Path(mount)/path.lstrip('/')
        while True:
            file=current/filename
            if file.is_file():
                raw=file.read_text().strip()
                if raw.isdigit():rows.append(dict(path='/'+str(current.relative_to(mount)).strip('.'),limit=int(raw)))
            if current==Path(mount):break
            current=current.parent
    return path,rows


def execute(plan_path,mode,args):
    plan=json.loads(Path(plan_path).read_bytes());rank=int(os.environ['OMPI_COMM_WORLD_RANK'])
    if int(os.environ['OMPI_COMM_WORLD_SIZE'])!=len(plan['masks']):raise ValueError('MPI size differs from admitted launch')
    cpus=plan['masks'][rank]
    if not set(cpus)<=set(plan['allocation_cpus']) or len(cpus)!=plan['threads']:raise ValueError('rank CPU mask exceeds allocation')
    os.sched_setaffinity(0,cpus)
    resource.setrlimit(resource.RLIMIT_AS,(plan['address_limit'],plan['address_limit']))
    os.environ.update(OMP_NUM_THREADS=str(plan['threads']),OPENBLAS_NUM_THREADS=str(plan['threads']),
                      OMP_DYNAMIC='FALSE',OMP_PROC_BIND='TRUE',OMP_PLACES=','.join('{'+str(i)+'}' for i in cpus))
    cgroup,ancestors=limits();folder=Path(plan['evidence']);folder.mkdir(parents=True,exist_ok=True)
    record=dict(rank=rank,host=socket.gethostname(),cpus=sorted(os.sched_getaffinity(0)),cgroup=cgroup,
                ancestors=ancestors,threads=plan['threads'],address_limit=plan['address_limit'],plan_sha256=sha(plan_path))
    if mode=='probe':
        library=ctypes.CDLL('libopenblas.so.0');library.openblas_set_num_threads(plan['threads'])
        library.openblas_get_config.restype=ctypes.c_char_p
        config=library.openblas_get_config().decode('ascii')
        library.openblas_get_corename.restype=ctypes.c_char_p
        core=library.openblas_get_corename().decode('ascii')
        if plan.get('blas_core') and core.lower()!=plan['blas_core'].lower():raise ValueError('BLAS core override not applied')
        actual=library.openblas_get_num_threads()
        if actual!=plan['threads'] or 'USE64BITINT' in config:raise ValueError('BLAS thread/integer ABI differs')
        record.update(library_threads=actual,blas_config=config,blas_core=core)
        save(folder/('probe-'+str(rank)+'.json'),record);return 0
    if mode!='run' or not args or sha(args[0])!=plan['binary_sha256']:raise ValueError('binary authority differs')
    save(folder/('start-'+str(rank)+'.json'),record)
    start=time.monotonic();child=subprocess.Popen(args);last=0
    while True:
        pid,status,usage=os.wait4(child.pid,os.WNOHANG)
        if pid:break
        now=time.monotonic()
        if now-last>=15:
            try:
                stat=Path('/proc',str(child.pid),'stat').read_text().rsplit(')',1)[1].split()
                proc_status=Path('/proc',str(child.pid),'status').read_text()
                save(folder/('running-'+str(rank)+'.json'),dict(rank=rank,pid=child.pid,seconds=now-start,
                    user_seconds=int(stat[11])/os.sysconf('SC_CLK_TCK'),
                    system_seconds=int(stat[12])/os.sysconf('SC_CLK_TCK'),
                    status='\n'.join(line for line in proc_status.splitlines() if line.startswith(
                        ('VmRSS:','VmHWM:','VmSize:','Threads:','voluntary_ctxt_switches:','nonvoluntary_ctxt_switches:')))))
            except FileNotFoundError:pass
            last=now
        time.sleep(.1)
    code=os.waitstatus_to_exitcode(status);child.returncode=code
    record.update(exit=code,wall_seconds=time.monotonic()-start,cpu_user_seconds=usage.ru_utime,
                  cpu_system_seconds=usage.ru_stime,max_rss_bytes=usage.ru_maxrss*1024,
                  voluntary_switches=usage.ru_nvcsw,involuntary_switches=usage.ru_nivcsw,
                  block_inputs=usage.ru_inblock,block_outputs=usage.ru_oublock,
                  max_rss_scope='native child, not simultaneous job total')
    save(folder/('exit-'+str(rank)+'.json'),record);return code


if __name__=='__main__':sys.exit(execute(sys.argv[1],sys.argv[2],sys.argv[3:]))

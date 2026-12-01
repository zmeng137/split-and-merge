"""Read only a launched process tree and aggregate host memory pressure (Linux)."""
import os
from pathlib import Path
import re
import time


def read(path):
    try:return Path(path).read_text()
    except OSError:return None


def counters(text):
    result={}
    for line in (text or '').splitlines():
        fields=line.replace(':',' ').split()
        if len(fields)>=2 and fields[1].isdigit():
            result[fields[0]]=int(fields[1])*(1024 if len(fields)>2 and fields[2]=='kB' else 1)
    return result


class ProcessTree:
    def __init__(self,root_pid,uid,proc=Path('/proc')):
        self.root_pid=root_pid;self.uid=uid;self.proc=Path(proc)
        self.known={};self.identities={};self.errors=[]

    def row(self,pid):
        p=self.proc/str(pid);raw=read(p/'stat');status=read(p/'status')
        if raw is None or status is None:return None
        fields=raw.rsplit(')',1)[1].split();values=counters(status)
        if values.get('Uid')!=self.uid:return None
        return dict(pid=pid,parent_pid=int(fields[1]),start_ticks=int(fields[19]),state=fields[0],
            rss_bytes=values.get('VmRSS',0),hwm_bytes=values.get('VmHWM',0),
            virtual_bytes=values.get('VmSize',0),swap_bytes=values.get('VmSwap',0),
            anonymous_bytes=values.get('RssAnon'),file_bytes=values.get('RssFile'),
            shared_bytes=values.get('RssShmem'),threads=values.get('Threads'),
            minor_faults=int(fields[7]),major_faults=int(fields[9]),
            user_ticks=int(fields[11]),system_ticks=int(fields[12]),
            voluntary_switches=values.get('voluntary_ctxt_switches'),
            involuntary_switches=values.get('nonvoluntary_ctxt_switches'),
            oom_score=read(p/'oom_score'),oom_score_adj=read(p/'oom_score_adj'),
            wait_channel=read(p/'wchan'),command_name=(read(p/'comm') or '').strip(),
            cgroup=read(p/'cgroup'))

    def sample(self):
        queue=[(self.root_pid,None),*((p,None) for p in self.known if p!=self.root_pid)]
        seen=set();rows=[]
        while queue:
            pid,parent=queue.pop()
            if pid in seen:continue
            seen.add(pid)
            if len(seen)>4096:raise ValueError('task process tree exceeds bounded sampler capacity')
            row=self.row(pid)
            if row is None:continue
            start=row['start_ticks']
            if pid in self.known and self.known[pid]!=start:continue
            if pid not in self.known and pid!=self.root_pid and row['parent_pid']!=parent:continue
            self.known[pid]=start
            identity=(pid,start)
            if identity not in self.identities:
                self.identities[identity]=dict(pid=pid,start_ticks=start,first_observed_unix=time.time())
            rows.append(row)
            # Only enumerate threads of this already-owned PID, never the global /proc directory.
            try:tasks=list((self.proc/str(pid)/'task').iterdir())
            except OSError:tasks=[]
            for task in tasks:
                for child in (read(task/'children') or '').split():
                    queue.append((int(child),pid))
        return rows


def host_memory():
    wanted={'MemTotal','MemAvailable','MemFree','Cached','SwapTotal','SwapFree',
            'AnonPages','PageTables','Slab','Dirty','Writeback'}
    vm=counters(read('/proc/vmstat'))
    return dict(memory={k:v for k,v in counters(read('/proc/meminfo')).items() if k in wanted},
                vm={k:v for k,v in vm.items() if k in ('oom_kill','pswpin','pswpout','pgmajfault')},
                pressure=read('/proc/pressure/memory'))


def cgroups(rows):
    paths=set()
    for row in rows:
        for line in (row.get('cgroup') or '').splitlines():
            if line.startswith('0::'):paths.add(line[3:])
    result={}
    mount=Path('/sys/fs/cgroup').resolve()
    for path in sorted(paths):
        p=(mount/path.lstrip('/')).resolve()
        if p!=mount and mount not in p.parents:continue
        result[path]={name:read(p/name) for name in ('memory.current','memory.peak','memory.max',
            'memory.events','memory.events.local','memory.swap.current','memory.swap.max','memory.pressure')}
    return result


def task_oom_lines(lines,pids):
    result=[]
    for line in lines:
        match=re.search(r'Killed process (\d+)\b',line)
        if match and int(match.group(1)) in pids:result.append(dict(pid=int(match.group(1)),line=line))
    return result


def oom_verdict(exit_code,event_delta,confirmed_pids):
    if confirmed_pids:return 'OOM_CONFIRMED_TASK_PID'
    if exit_code in (-9,137,247) and event_delta>0:return 'OOM_CORRELATED_NOT_PID_CONFIRMED'
    if exit_code in (-9,137,247):return 'SIGKILL_CAUSE_UNKNOWN'
    if event_delta>0:return 'SHARED_OOM_EVENT_ONLY'
    return 'NO_OOM_EVIDENCE_OBSERVED'

"""Single coordinator for one externally allocated set of persistent MPI preparation teams."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from operator_artifact import MetadataLimits, publish_binding, validate_binding
from operator_artifact_files import VisibleBindingError, directory
from operator_artifact_metadata import digest, require, integer, MAX_FILE
from preparation_resources import admit_placement, retry_placement, retry_projection_reason
from preparation_window_wire import admit_preparation_window
from preparation_windows import compile_preparation, load_preparation_timeline, matched_source_step
from control_wire import admit_wire


def _wire(value):
    return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('ascii')


def _pin(raw):
    return hashlib.sha256(raw).hexdigest()


def _native_owner(owner, byteorder):
    # Task7B CommandHash's three length-prefixed ASCII fields, then two native u64s.
    h=hashlib.sha256()
    for name in ('program_sha256','physical_sha256','query_id'):
        raw=owner[name].encode('ascii')
        h.update(len(raw).to_bytes(8,byteorder))
        h.update(raw)
    for name in ('source_step','target_step'):
        h.update(owner[name].to_bytes(8,byteorder))
    raw=h.digest()
    return tuple(int.from_bytes(raw[i:i+8],'big') for i in range(0,32,8))


def _thread_placement(masks,budget):
    """Can the actual OpenMP thread masks run simultaneously on distinct admitted CPUs?"""
    allowed=set(budget['cpus'])
    if (type(masks) is not list or len(masks)!=budget['threads'] or
        any(type(mask) is not list or not mask or any(type(cpu) is not int for cpu in mask) or
            not set(mask)<=allowed or len(set(mask))!=len(mask) for mask in masks)):
        return False
    # Augment one matching path per thread. Iteration also supports large teams.
    owner={}
    for thread in range(len(masks)):
        queue=[thread]
        via={thread:None}
        for current in queue:
            for cpu in masks[current]:
                peer=owner.get(cpu)
                if peer is None:
                    while current!=thread:
                        owner[cpu]=current
                        current,cpu=via[current]
                    owner[cpu]=thread
                    break
                if peer not in via:
                    via[peer]=(current,cpu)
                    queue.append(peer)
            else:
                continue
            break
        else:
            return False
    return True


def _put(path, raw, *, replace=False, before_replace=None):
    """One writer per destination. Immutable objects are linked into place without replacement."""
    if not replace:
        with directory(path.parent,()) as parent:
            parent.publish(path.name,raw)
        return
    tmp=path.with_name(path.name+'.writing')
    # If exclusive open fails, the path belongs to a different write.
    out=tmp.open('xb')
    try:
        if out.write(raw)!=len(raw):
            raise OSError('incomplete terminal snapshot write')
        out.flush()
        os.fsync(out.fileno())
        out.close()
        if before_replace:
            before_replace()
        os.replace(tmp,path)
    except BaseException as primary:
        cleanup=[]
        if not out.closed:
            try:
                out.close()
            except OSError as error:
                cleanup.append(str(error))
        try:
            tmp.unlink(missing_ok=True)
        except OSError as error:
            cleanup.append(str(error))
        if cleanup and isinstance(primary,Exception):
            raise OSError(f'{type(primary).__name__}: {primary}; staging cleanup: {cleanup}') from primary
        raise


def _read(path,limit):
    with path.open('rb') as f:
        size=os.fstat(f.fileno()).st_size
        require(65536+256*size<=limit,'control message exceeds admitted bytes')
        data=f.read(size)
        require(len(data)==size and not f.read(1),'control message size changed')
    return json.loads(data)


@dataclass
class _Team:
    spec:dict
    path:Path
    process:subprocess.Popen
    config_pin:str
    launched:float
    sequence:int=0
    available:bool=False
    active:dict|None=None
    stop:bool=False
    exited:bool=False
    headroom:list=field(default_factory=list)
    busy_s:float=0.
    stopped_at:float|None=None
    word_order:str|None=None
    evidence_bytes:int=0

    @property
    def name(self):
        return self.spec['id']

    def event(self,name):
        return self.path/f'seq-{self.sequence}-{name}.json'

    def reap(self,grace):
        try:
            return self.process.wait(timeout=max(0,grace-time.time()))
        except subprocess.TimeoutExpired:
            self.process.terminate()
        try:
            return self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.process.kill()
            return self.process.wait()


def controller_room(placement):
    """Apply every controller entitlement without copying the cgroup inventory."""
    host=placement['controller_host']
    upper=placement['hosts'][host]['controller_bytes']
    group=placement.get('controller_cgroup')
    grouped=matched=False
    for domain in placement['groups']:
        if domain['host']!=host:
            continue
        grouped=True
        path=domain['path']
        if group==path:
            matched=True
            upper=min(upper,domain['controller_bytes'])
        elif group is not None and (path=='/' or (group.startswith(path) and group.startswith('/',len(path)))):
            upper=min(upper,domain['controller_bytes'])
    require(not grouped or matched,'unknown preparation controller cgroup')
    total=integer(placement['controller_bytes'],1,upper,'controller total domain quota')
    return total-integer(placement.get('controller_retained_bytes',0),0,total,'retained controller metadata')


def controller_placement(spec,retained_bytes):
    p=admit_placement(spec['allocation'],spec['teams'],spec.get('task_descriptors',[]))
    p.update(controller_host=spec['controller_host'],controller_cgroup=spec.get('controller_cgroup'),
             controller_bytes=spec['controller_bytes'],controller_retained_bytes=retained_bytes)
    controller_room(p)
    return p


def compile_controller_plan(p,spec):
    timeline_cap=integer(spec['timeline_bytes'],1,MAX_FILE,'timeline metadata')
    compiler_cap=integer(spec['compiler_bytes'],1,MAX_FILE,'compiler metadata')
    require(timeline_cap+compiler_cap<=controller_room(p),
            'retained launch, timeline and compiler exceed controller domain admission')
    timeline=load_preparation_timeline(spec['program'],spec['program_sha256'],spec['depth'],spec.get('sites'),
                                       metadata_limit_bytes=timeline_cap,use_translation=spec.get('use_translation',False),
                                       source_step=matched_source_step(spec))
    return compile_preparation(timeline,spec['physical_order'],metadata_limit_bytes=compiler_cap)


class _Pool:
    def __init__(self,plan,placement,root,deadline,cancelled=None):
        require(math.isfinite(deadline) and deadline>time.time(),'expired preparation deadline')
        self.plan=plan
        self.root=Path(root).absolute()
        self.deadline=deadline
        self.cancelled=cancelled
        self.started=time.monotonic()
        self.placement=placement
        self.cap=controller_room(placement)
        specs=placement['teams']
        owners=plan['work_units']
        self.bindings=plan['bindings']
        self.count=len(self.bindings)
        ranks=sum(len(t['budgets']) for t in specs)
        # Controller holds the compiled index plus all state snapshots and at most one decoded
        # worker message / Task4 binding at a time. Finite attempt count is owners x distinct teams.
        self.fixed=(plan['metadata']['retained_bound_bytes']+2**17+4096*self.count+
                    4096*len(owners)*(len(specs)+1)+16384*ranks)
        require(self.fixed<self.cap and specs,'controller metadata or preparation teams unavailable')
        self.scratch=self.cap-self.fixed
        self.limits=MetadataLimits(min(self.scratch//256,plan['metadata']['limit_bytes']),self.scratch)
        self.units={o['id']:o for o in owners}
        self.decode_sizes={}
        require(len(self.units)==len(owners),'duplicate preparation owner')
        self.layers={key:[] for key in self.units}
        expected=set()
        for (key,depth,prefix),ids in plan['publication_index'].items():
            for logical in ids:
                binding=self.bindings[logical]
                req=binding['request']
                require(logical not in expected and key==binding['owner_work_id'] and
                        depth==binding['completed_reverse_count'] and req.prefix_sha256==prefix and
                        req.program_sha256==plan['program_sha256'],'compiled publication authority differs')
                expected.add(logical)
            self.layers[key].append(dict(depth=depth,prefix=prefix,ids=list(ids)))
        require(expected==set(self.bindings),'incomplete expected logical identities')
        self.pending=set(self.units)
        self.finished=set()
        self.tried={k:set() for k in self.units}
        self.failures={}
        self.teams=[]
        self.ready={}
        self.attempts=[]
        self.reason=None
        self.terminal_errors=[]
        self.exit_codes={}
        self.peaks={(b['host'],b['cgroup']):None for spec in specs for b in spec['budgets']}
        self.root.mkdir(parents=True,exist_ok=False)
        for sub in ('inputs','bindings','ready'):
            (self.root/sub).mkdir()
        self.index={k:dict(owner=v['owner_work_id'],depth=v['completed_reverse_count'],
                           target=v['request'].target_step,physical=v['request'].physical_sha256,
                           query=v['request'].query_id) for k,v in self.bindings.items()}
        _put(self.root/'EXPECTED.json',_wire(dict(plan=plan['sha256'],deadline=deadline,expected=self.index)))

    def start(self):
        table=self.plan['gate_table']
        _put(self.root/'inputs'/'table.bin',table['data'])
        for owner in self.units.values():
            bound=admit_preparation_window(owner,table,metadata_limit_bytes=self.plan['metadata']['limit_bytes'])
            self.decode_sizes[owner['id']]=bound['decode_peak_bytes']
            _put(self.root/'inputs'/(owner['id']+'.bin'),owner['page']['data'])
        for spec in self.placement['teams']:
            name=spec['id']
            require(isinstance(name,str) and re.fullmatch('[A-Za-z0-9_-]{1,64}',name),'invalid team directory')
            path=self.root/name
            path.mkdir()
            argv=spec['launch_argv']
            require(type(argv) is list and argv and all(type(arg) is str and arg for arg in argv),
                    'expected admitted team launcher argv')
            cfg={k:spec[k] for k in ('grid','rank_order','tile','options','budgets')}
            cfg.update(team=name,plan=self.plan['sha256'],deadline=self.deadline)
            cap=spec['options']['command_metadata']
            admit_wire(cfg,min(cap,self.scratch))
            raw=_wire(cfg)
            require(65536+256*len(raw)<=min(cap,self.scratch),'team config exceeds admission')
            bootstrap=65536+256*len(raw)
            require(all(bootstrap<=min(b['max_tensor_bytes'],b['max_total_bytes']) for b in spec['budgets']),
                    'team bootstrap exceeds actual rank budget')
            _put(path/'config.json',raw)
            with (path/'launch.log').open('xb') as log:
                proc=subprocess.Popen([*argv,str(self.root),name,_pin(raw),str(len(raw)),str(bootstrap)],
                                      stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            self.teams.append(_Team(spec,path,proc,_pin(raw),time.monotonic()))

    def handshake(self,t):
        paths=[t.path/f'ready-{i}.json' for i in range(len(t.spec['budgets']))]
        if not all(p.exists() for p in paths):
            return
        rooms=[]
        for i,(budget,path) in enumerate(zip(t.spec['budgets'],paths)):
            rec=_read(path,self.scratch)
            expected=dict(config=t.config_pin,team=t.name,size=len(paths),local_rank=i,rank=budget['rank'],
                          host=budget['host'],cpus=sorted(budget['cpus']),cgroup=budget['cgroup'],threads=budget['threads'],
                          library_threads=budget['threads'],grid=t.spec['grid'],rank_order=t.spec['rank_order'])
            for key in ('max_tensor_bytes','max_workspace_bytes','max_total_bytes'):
                expected[key]=budget[key]
            require(all(_wire(rec[k])==_wire(v) for k,v in expected.items()),'actual ready rank or resource differs')
            require(_thread_placement([rec['main_mask']],dict(threads=1,cpus=budget['cpus'])),
                    'main thread exceeds allocated rank CPU set')
            require(_thread_placement(rec['thread_masks'],budget),'actual OpenMP thread masks cannot run on admitted CPUs')
            require(rec['word_order'] in ('little','big') and t.word_order in (None,rec['word_order']),
                    'incompatible native command endianness')
            t.word_order=rec['word_order']
            size=integer(rec['evidence_bytes'],1,MAX_FILE,'native refusal evidence bytes')
            require(t.evidence_bytes in (0,size),'team evidence ABI differs')
            t.evidence_bytes=size
            room=rec['headroom']
            for key,limit in [('resident','max_tensor_bytes'),('workspace','max_workspace_bytes'),('total','max_total_bytes')]:
                integer(room[key],0,budget[limit],'actual rank headroom')
            require(room['metadata_limit']==t.spec['options']['metadata_limit'],'metadata authority differs')
            rooms.append(room)
        t.headroom=rooms
        t.available=True

    def send(self,t,op,**fields):
        if op=='WORK':
            self.check_deadline()
        t.sequence+=1
        item=dict(op=op,sequence=t.sequence,team=t.name,plan=self.plan['sha256'],**fields)
        admit_wire(item,min(self.scratch,t.spec['options']['command_metadata']))
        raw=_wire(item)
        require(65536+256*len(raw)<=min(self.scratch,t.spec['options']['command_metadata']),
                'owner command envelope exceeds admission')
        _put(t.path/f'seq-{t.sequence}.json',raw)
        if op=='WORK':
            self.check_deadline()
        _put(t.path/f'seq-{t.sequence}.pin',f'{_pin(raw)}{len(raw):020d}\n'.encode())
        return item

    def verify_ready(self,logical):
        bound=self.ready[logical]
        validate_binding(self.root,bound['binding'],bound['binding_sha256'],self.bindings[logical]['request'],
                         limits=self.limits)

    def claim(self,t,key):
        self.check_deadline()
        self.pending.remove(key)
        self.tried[key].add(t.name)
        token=len(self.attempts)+1
        output=t.name+'/attempt-'+str(token)
        (self.root/output).mkdir()
        owner=self.units[key]
        page={k:v for k,v in owner['page'].items() if k!='data'}
        table={k:v for k,v in self.plan['gate_table'].items() if k!='data'}
        layers=[]
        for layer in self.layers[key]:
            already=[k in self.ready for k in layer['ids']]
            for logical in layer['ids']:
                if logical in self.ready:
                    self.verify_ready(logical)
            layers.append(dict(layer,skip=all(already)))
        cmd=self.send(t,'WORK',owner={**owner,'page':page},table=table,layers=layers,
                      output=output,attempt=token,tile=t.spec['tile'])
        t.active=dict(key=key,cmd=cmd,seen=set(),start=time.monotonic())
        self.attempts.append(dict(owner=key,team=t.name,token=token,sequence=t.sequence,status='CLAIMED'))

    def guard(self,t,rec):
        cmd=t.active['cmd']
        expected=dict(plan=self.plan['sha256'],team=t.name,sequence=t.sequence,owner=t.active['key'],
                      attempt=cmd['attempt'])
        require(all(_wire(rec[k])==_wire(v) for k,v in expected.items()),'stale owner/attempt message')

    def staged(self,t):
        active=t.active
        for layer in active['cmd']['layers']:
            depth=layer['depth']
            if layer['skip'] or depth in active['seen']:
                continue
            path=t.event('layer-'+str(depth))
            if not path.exists():
                continue
            stage=_read(path,self.scratch)
            self.guard(t,stage)
            payload=active['cmd']['output']+'/layer-'+str(depth)
            require(stage['depth']==depth and stage['prefix']==layer['prefix'] and
                    stage['ids']==layer['ids'] and stage['payload']==payload,'wrong staged logical target or payload')
            pin=digest(stage['root'])
            for logical in layer['ids']:
                if logical in self.ready:
                    self.verify_ready(logical)
                    continue
                binding='bindings/'+logical+'.json'
                require(time.time()<self.deadline,'preparation deadline before logical publication')
                receipt=publish_binding(self.root,binding,payload,pin,self.bindings[logical]['request'],limits=self.limits)
                item=dict(logical=logical,owner=active['key'],attempt=active['cmd']['attempt'],depth=depth,
                          binding=binding,binding_sha256=receipt.binding_sha256,payload=payload,root=pin,
                          plan=self.plan['sha256'])
                require(time.time()<self.deadline,'preparation deadline before READY')
                raw=_wire(item)
                try:
                    _put(self.root/'ready'/(logical+'.json'),raw)
                except VisibleBindingError as original:
                    try:
                        with directory(self.root,('ready',)) as parent, parent.reader(logical+'.json') as (src,size):
                            require(size==len(raw) and src.read(size)==raw and not src.read(1),
                                    'visible READY marker differs from current publication')
                        validate_binding(self.root,binding,item['binding_sha256'],self.bindings[logical]['request'],
                                         limits=self.limits)
                    except Exception as verify_error:
                        raise ValueError(f'{original}; visible READY verification failed: {verify_error}') from original
                    self.ready[logical]=item
                    raise
                self.ready[logical]=item
            active['seen'].add(depth)

    def fits_command(self,t,key):
        opts=t.spec['options']
        decode=self.decode_sizes[key]
        holding=decode+opts['command_metadata']+t.evidence_bytes
        return decode<=opts['metadata_limit'] and all(holding<=min(r['resident'],r['total']) for r in t.headroom)

    def candidate(self,t):
        return dict(t.spec,headroom=t.headroom,evidence_bytes=t.evidence_bytes,
                    free=t.available and t.active is None and not t.stop)

    def result(self,t):
        path=t.event('result')
        if not path.exists():
            return
        self.staged(t)
        rec=_read(path,self.scratch)
        self.guard(t,rec)
        active=t.active
        key=active['key']
        token=active['cmd']['attempt']
        elapsed=time.monotonic()-active['start']
        t.busy_s+=elapsed
        ledger=self.attempts[token-1]
        ledger.update(status=rec['status'],wall_s=elapsed,result=str(path.relative_to(self.root)))
        t.active=None
        if rec['status']=='DONE':
            require(all(k in self.ready for layer in self.layers[key] for k in layer['ids']),
                    'owner completed with missing logical targets')
            self.finished.add(key)
            return
        if rec['status']=='RESOURCE_DENIED':
            evidence=dict(rec,code=rec['status'],attempt=t.name,source=t.spec,source_evidence_bytes=t.evidence_bytes)
            words=_native_owner(self.units[key],t.word_order)
            binding=rec['binding']
            require(len(binding)==17 and (rec['provider'] is True or
                    (binding[0]==token and tuple(binding[9:13])==words)),'refusal activity differs from dispatch')
            self.failures[key]=evidence
            self.pending.add(key)
            return
        raise ValueError('preparation worker failure: '+str(rec.get('reason',rec['status'])))

    def dispatch(self):
        # Never claim while the allocation handshake is still being verified.
        if not all(t.available for t in self.teams):
            return
        priority={r['id']:i for i,r in enumerate(self.placement['tasks'])}
        # Feed the earliest still missing target first. Within it prefer a
        # lighter actual window, so a long pair does not monopolize a small
        # preparation pool before single-point work can reach idle consumers.
        # Gate count is a cold structural estimate, not measured runtime.
        for key in sorted(self.pending,key=lambda k:(min(
                (self.index[i]['target'] for layer in self.layers[k] for i in layer['ids']
                 if i not in self.ready), default=math.inf),
                self.units[k]['gate_count'],priority.get(k,len(priority)),k)):
            candidates=[self.candidate(t) for t in self.teams if self.fits_command(t,key)]
            require(candidates,'preparation command, decode and evidence exceed every admitted team')
            if key in self.failures:
                failure=self.failures[key]
                # Identical owner decode bytes cancel. The source proof already
                # includes its simultaneous command and evidence leases.
                holding=failure['source']['options']['command_metadata']+failure['source_evidence_bytes']
                candidates=[c for c in candidates if c['options']['command_metadata']+c['evidence_bytes']<=holding]
                name=retry_placement(failure,candidates,self.tried[key],self.deadline,time.time())
                if name is None:
                    possible=[c for c in candidates if c['id'] not in self.tried[key] and
                              retry_projection_reason(failure,c) is None]
                    if not possible:
                        reasons={c['id']:retry_projection_reason(failure,c) for c in candidates
                                 if c['id'] not in self.tried[key]}
                        raise ValueError('RESOURCE_DENIED: no improving untried admitted placement; '
                                         f"rank={failure.get('rank')} stage={failure.get('stage')} "
                                         f"shape={failure.get('shape')} missing={failure.get('missing')} "
                                         f"projections={reasons}")
                    continue
            else:
                name=next((c['id'] for c in candidates if c['free']),None)
                if name is None:
                    continue
            self.claim(next(t for t in self.teams if t.name==name),key)

    def stop(self,t):
        if not t.stop and t.active is None and t.process.poll() is None:
            self.send(t,'STOP')
            t.stop=True

    def observe_exit(self,t):
        code=t.process.poll()
        if code is None or t.exited:
            return
        self.exit_codes[t.name]=code
        t.stopped_at=time.monotonic()
        t.exited=True
        if t.active:
            self.staged(t)
        failures=sorted(t.path.glob(f'seq-{t.sequence}-fatal-*.json'))
        if failures:
            raise ValueError('worker failure: '+' | '.join(str(_read(p,self.scratch)['reason']) for p in failures))
        require(code==0 and t.stop and t.active is None,'worker lost or launcher exit '+str(code))
        for i,b in enumerate(t.spec['budgets']):
            stop=_read(t.event('stop-'+str(i)),self.scratch)
            out=_read(t.event('exit-'+str(i)),self.scratch)
            require(out==dict(local_rank=i,sequence=t.sequence,exit=0) and stop['sequence']==t.sequence and
                    stop['local_rank']==i and stop['config']==t.config_pin and
                    (stop['host'],stop['cgroup'])==(b['host'],b['cgroup']),'collective stop/rank exit differs')
            identifier=(b['host'],b['cgroup'])
            peak=stop['measured_peak']
            if peak is not None:
                integer(peak,0,MAX_FILE,'observed cgroup peak')
                self.peaks[identifier]=max(self.peaks.get(identifier) or 0,peak)
            else:
                self.peaks.setdefault(identifier,None)

    def check_deadline(self):
        require(self.cancelled is None or not self.cancelled(),'workflow cancelled its preparation pool')
        require(time.time()<self.deadline,'preparation pool absolute deadline')

    def poll(self):
        while True:
            self.check_deadline()
            for t in self.teams:
                if not t.available:
                    self.handshake(t)
                if t.active:
                    self.staged(t)
                    self.result(t)
                self.observe_exit(t)
            self.dispatch()
            if len(self.finished)==len(self.units):
                require(set(self.ready)==set(self.bindings),'incomplete expected preparation set')
                for t in self.teams:
                    if t.available:
                        self.stop(t)
                if all(t.exited for t in self.teams):
                    for logical in self.ready:
                        self.verify_ready(logical)
                    self.check_deadline()
                    return
            time.sleep(.025)

    def finish(self):
        try:
            self.start()
            self.poll()
            return self.snapshot()
        except Exception as e:
            self.reason=f'{type(e).__name__}: {e}'
            if isinstance(e,VisibleBindingError) and e.__cause__ is not None:
                self.reason+=f' ({type(e.__cause__).__name__}: {e.__cause__})'
        try:
            # STOP is queued after any in-flight command. Each launcher belongs exclusively to this run.
            for t in self.teams:
                if t.active:
                    token=t.active['cmd']['attempt']
                    active_wall=time.monotonic()-t.active['start']
                    t.busy_s+=active_wall
                    self.attempts[token-1].update(status='FAILED',wall_s=active_wall)
                    t.active=None
                try:
                    self.stop(t)
                except Exception as error:
                    self.terminal_errors.append(f'{t.name} STOP: {type(error).__name__}: {error}')
            for logical in list(self.ready):
                try:
                    self.verify_ready(logical)
                except Exception as invalid:
                    del self.ready[logical]
                    self.reason+='; invalid binding '+logical+': '+str(invalid)
            self.snapshot()  # consumers see the terminal cause immediately
        except Exception as error:
            self.terminal_errors.append(f'initial FAILED snapshot: {type(error).__name__}: {error}')
        finally:
            grace=min(self.deadline,time.time()+2)
            for t in self.teams:
                try:
                    self.exit_codes[t.name]=t.reap(grace)
                except OSError as error:
                    self.terminal_errors.append(f'{t.name} launcher cleanup: {type(error).__name__}: {error}')
                    self.exit_codes[t.name]=t.process.poll()
                if t.stopped_at is None and self.exit_codes[t.name] is not None:
                    t.stopped_at=time.monotonic()
        # A transient final update can also fail after an earlier FAILED marker succeeded.
        for attempt in (1,2):
            try:
                return self.snapshot()
            except OSError as error:
                self.terminal_errors.append(f'final FAILED snapshot {attempt}: {type(error).__name__}: {error}')
        return self.snapshot(publish=False)

    def snapshot(self,*,publish=True):
        host_intervals={}
        for t in self.teams:
            end=t.stopped_at or time.monotonic()
            for host in {b['host'] for b in t.spec['budgets']}:
                host_intervals.setdefault(host,[]).append((t.launched,end))
        host_seconds={}
        for host,intervals in host_intervals.items():
            start,end=sorted(intervals)[0]
            total=0.
            for a,b in sorted(intervals)[1:]:
                if a>end:
                    total+=end-start
                    start=a
                end=max(end,b)
            host_seconds[host]=total+end-start
        timing={t.name:dict(busy_s=t.busy_s,idle_and_start_stop_s=max(0,(t.stopped_at or time.monotonic())-
                         t.launched-t.busy_s)) for t in self.teams}
        tried=set()
        retry_wall=0.
        for attempt in self.attempts:
            if attempt['owner'] in tried:
                retry_wall+=attempt.get('wall_s',0.)
            tried.add(attempt['owner'])
        state=dict(status='FAILED' if self.reason else 'SEALED',plan=self.plan['sha256'],reason=self.reason,
                   ready=self.ready,missing=sorted(set(self.bindings)-self.ready.keys()),attempts=self.attempts,
                   settled=sorted(self.finished),expected_owners=sorted(self.units),exit_codes=self.exit_codes,
                   team_times=timing,retry_attempt_team_seconds=retry_wall,host_seconds=host_seconds,
                   node_hours=sum(host_seconds.values())/3600,wall_s=time.monotonic()-self.started,
                   cgroup_peaks=[dict(host=h,cgroup=g,peak=p,status='NOT_VERIFIED' if p is None else 'OBSERVED')
                                 for (h,g),p in self.peaks.items()])
        state['owner_status']={k:('DONE' if k in self.finished else 'FAILED' if self.tried[k] else 'UNCLAIMED')
                               for k in self.units}
        state.update(terminal_errors=list(self.terminal_errors),terminal_published=publish)
        if publish:
            _put(self.root/'terminal.json',_wire(state),replace=True,
                 before_replace=self.check_deadline if state['status']=='SEALED' else None)
        return state


def run_preparation(plan,placement,artifact_root,*,deadline,cancelled=None):
    """Run an in-process authenticated Task7A plan on a caller-owned admitted allocation.

    deadline is absolute Unix time. artifact_root must be new. launch_argv is an
    argv vector for each previously admitted team, including its actual MPI worker binary.
    """
    return _Pool(plan,placement,artifact_root,deadline,cancelled).finish()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    parser.add_argument('spec_sha256')
    parser.add_argument('bootstrap_bytes',type=int)
    args=parser.parse_args()
    size=args.spec.stat().st_size
    require(65536+256*size<=args.bootstrap_bytes,'launch specification metadata exceeds admission')
    with args.spec.open('rb') as f:
        raw=f.read(size)
        require(len(raw)==size and not f.read(1) and _pin(raw)==digest(args.spec_sha256),'launch specification SHA differs')
    spec=json.loads(raw)
    p=controller_placement(spec,65536+256*size)
    plan=compile_controller_plan(p,spec)
    state=run_preparation(plan,p,spec['artifact_root'],deadline=spec['deadline'])
    if not state['terminal_published']:
        print(json.dumps(state,separators=(',',':')),file=sys.stderr,flush=True)
    print(state['status'],flush=True)
    return int(state['status']!='SEALED')


if __name__=='__main__':
    raise SystemExit(main())

"""One read-only scheduler query gate per user and login host (Linux flock).

Only raw, identity-checked responses are briefly reused. Each caller must still
apply its own admission requirements. This module cannot reserve/submit jobs.
"""
import contextlib
import fcntl
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import time
from tools.sam_auto import discovery
from tools.sam_integrated import scheduler_queries as queries


class SharedQueries:
    def __init__(self, folder=None, *, invoke=None, clock=time.monotonic,
                 sleep=time.sleep, interval=2.0):
        self.folder=Path(folder or ('/tmp/sam-queries-%d-%s-v1' % (os.getuid(),socket.gethostname())))
        self.folder.mkdir(mode=0o700,parents=True,exist_ok=True)
        s=self.folder.lstat()
        if not stat.S_ISDIR(s.st_mode) or s.st_uid!=os.getuid() or s.st_mode & 0o077:
            raise ValueError('shared query directory must be private and owned by this user')
        self.invoke=invoke or queries.query
        self.clock,self.sleep,self.minimum=clock,sleep,interval
        self.boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()

    @contextlib.contextmanager
    def locked(self):
        fd=os.open(str(self.folder/'gate.lock'),os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            try:yield
            finally:fcntl.flock(lock,fcntl.LOCK_UN)

    def read(self):
        p=self.folder/'state.json'
        if p.exists():
            if p.is_symlink():raise ValueError('linked query state')
            with p.open('rb') as f:raw=f.read((32<<20)+1)
            if len(raw)>32<<20:raise ValueError('oversized query state')
            state=json.loads(raw)
            if state['boot']==self.boot:return state
        return dict(boot=self.boot,next_allowed=0.,interval=self.minimum,cooldown=30.,
                    completed=0,errors=0,success_streak=0,cache={})

    def write(self,state):
        target=self.folder/('state.%d.tmp' % os.getpid())
        fd=os.open(str(target),os.O_WRONLY|os.O_CREAT|os.O_TRUNC|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'w') as f:json.dump(state,f,allow_nan=False)
        os.replace(str(target),str(self.folder/'state.json'))

    @staticmethod
    def cacheable(argv,reply):
        # A global bulk reply cannot be certified complete without this caller's
        # queue membership. Keep it fresh and out of the single-node raw cache.
        if list(argv)==['dnode','--all','--long']:return False
        try:
            raw=reply['stdout']
            if argv[0]=='dinfo':discovery.parse_queues(raw)
            elif argv[0]=='dqueue':discovery.parse_queue(raw,argv[-1])
            else:discovery.parse_node(raw,argv[-1])
        except ValueError:return False
        return True

    def __call__(self,argv,notice=None):
        name=queries.query_name(argv)
        notice=notice or (lambda *args:None)
        attempts=0
        while True:
            with self.locked():
                state=self.read();now=self.clock()
                # Prune stale data, including timestamps from a future clock.
                state['cache']={k:v for k,v in state['cache'].items()
                    if 0 <= now-v['at'] <= v['ttl']}
                cached=state['cache'].get(name)
                # A valid hostname "all-long" shares the legacy cache label.
                # Bulk always goes through the gate, even if an older process
                # populated that label. Other reads also verify exact argv.
                if (list(argv)==['dnode','--all','--long'] or
                        (cached and cached['reply'].get('argv')!=list(argv))):
                    cached=None
                if cached:
                    reply=dict(cached['reply'],shared_cache_hit=True,
                               shared_cache_age_seconds=now-cached['at'])
                    notice('CACHE_HIT',state,reply)
                    return reply
                delay=state['next_allowed']-now
                if delay<=0:
                    attempts+=1
                    record=dict(argv=list(argv),stdout='',stderr='',returncode=None,
                                observed_at=time.time(),attempt=attempts,shared_cache_hit=False)
                    try:
                        reply=self.invoke(argv)
                        if isinstance(reply,str):reply=dict(stdout=reply,stderr='',returncode=0)
                        record.update(reply);record['argv']=list(argv)
                        queries.check_reply(record)
                    except (TimeoutError,subprocess.TimeoutExpired) as error:
                        for key in ('stdout','stderr'):
                            v=getattr(error,key,'') or ''
                            record[key]=v.decode('utf-8','replace') if isinstance(v,bytes) else v
                        error=queries.TemporaryQueryError('read-only query timed out: '+str(error))
                        record['error']=str(error)
                    except Exception as error:
                        record['error']=str(error)
                        if not isinstance(error,queries.TemporaryQueryError):
                            state['next_allowed']=self.clock()+state['interval']
                            self.write(state);notice('FAILED',state,record)
                            raise
                    else:
                        state['completed']+=1;state['success_streak']+=1
                        if state['success_streak']>=120:
                            state['interval']=max(self.minimum,state['interval']*.8)
                            state['cooldown']=30.;state['success_streak']=0
                        state['next_allowed']=self.clock()+state['interval']
                        # Bounded raw cache: nodes 15 s; membership/queue 5 s.
                        if self.cacheable(argv,record) and len(record['stdout'])+len(record['stderr'])<=256<<10:
                            state['cache'][name]=dict(at=self.clock(),ttl=15. if argv[0]=='dnode' else 5.,reply=record)
                        self.write(state);notice('SUCCEEDED',state,record)
                        return record
                    state['errors']+=1;state['success_streak']=0
                    # The previous 5 s cap can repeatedly hit the same server
                    # limit after a long cooldown. Keep the learned slower rate
                    # across controllers, and recover only after sustained success.
                    state['interval']=min(60.,max(self.minimum,state['interval']*2))
                    cooldown=state['cooldown'];state['cooldown']=min(120.,cooldown*2)
                    state['next_allowed']=self.clock()+cooldown
                    record['cooldown_seconds']=cooldown
                    self.write(state);notice('COOLDOWN',state,record)
                    if attempts==2:raise queries.TemporaryQueryError(record['error'])
                    delay=cooldown
                else:notice('SHARED_WAIT',state,None)
            # Never sleep holding the process lock. Other readers can use fresh
            # raw data; no process can bypass the shared next_allowed timestamp.
            self.sleep(min(delay,5.))

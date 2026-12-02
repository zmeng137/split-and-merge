"""Serialize and retry only read-only scheduler queries; never cache eligibility."""
from pathlib import Path
import subprocess
import threading
import time
from tools.sam_integrated import scheduler_queries as queries


class PacedQuery:
    def __init__(self, state, save, *, invoke=None, clock=time.monotonic, sleep=time.sleep, coordinator=None):
        self.folder = Path(state)/'query-pacing'
        self.folder.mkdir(exist_ok=True)
        self.save = save
        self.invoke = invoke or queries.query
        self.clock, self.sleep = clock, sleep
        self.lock = threading.Lock()
        self.interval, self.cooldown = 1.0, 30.0
        self.next_allowed, self.last_notice = 0.0, clock()
        self.completed, self.transient_errors = 0, 0
        self.cache_hits = 0
        # Explicit invoke injection retains the standalone legacy testing API.
        # All production callers (invoke=None) share the process-wide broker.
        self.shared = coordinator
        if self.shared is None and invoke is None:
            from tools.sam_integrated.shared_queries import SharedQueries
            self.shared = SharedQueries(clock=clock,sleep=sleep)

    def shared_notice(self, state_name, shared, record):
        self.interval=shared['interval'];self.next_allowed=shared['next_allowed']
        name=queries.query_name(record['argv']) if record else self.active_name
        if state_name=='SUCCEEDED':
            self.completed+=1
            if record.get('attempt',1)>1:
                self.save(self.folder/(name+'-recovered-latest.json'),record)
        if state_name=='CACHE_HIT':self.cache_hits+=1
        if state_name in ('FAILED','COOLDOWN'):
            if state_name=='COOLDOWN':self.transient_errors+=1
            kind='retry' if state_name=='COOLDOWN' else 'failed'
            for suffix in ('first','latest'):
                p=self.folder/(name+'-'+kind+'-'+suffix+'.json')
                if suffix!='first' or not p.exists():self.save(p,record)
            if state_name=='COOLDOWN':
                print('QUERY_BACKOFF shared=yes query=%s attempt=%d/2 cooldown=%.0fs; %s' %
                      (name,record['attempt'],record['cooldown_seconds'],record['error']),flush=True)
        self.shared_totals=dict(completed=shared['completed'],transient_errors=shared['errors'])
        if record:
            self.last_response=dict(observed_at=record.get('observed_at'),
                raw_cache_hit=record.get('shared_cache_hit',False),
                raw_cache_age_seconds=record.get('shared_cache_age_seconds',0.))
        self.status(name,state_name)

    def status(self, name, state):
        self.save(self.folder/'status.json', dict(last_query=name, status=state,
            completed_queries=self.completed, transient_errors=self.transient_errors,
            shared_gate=self.shared is not None, raw_cache_hits=self.cache_hits,
            shared_totals=getattr(self,'shared_totals',None),
            last_response=getattr(self,'last_response',None),
            interval_seconds=self.interval,
            cooldown_remaining_seconds=max(0.0,self.next_allowed-self.clock()),
            updated_at=time.time(), reserved=False, submitted=False))
        if self.clock()-self.last_notice >= 30:
            print('QUERY_PROGRESS completed=%d last=%s interval=%.1fs; no nodes reserved' %
                  (self.completed,name,self.interval),flush=True)
            self.last_notice=self.clock()

    def __call__(self, argv):
        name = queries.query_name(argv)  # Reject dsub and every non-query operation.
        with self.lock:
            if self.shared is not None:
                self.active_name=name
                return self.shared(argv,self.shared_notice)
            for attempt in range(1,3):
                delay = self.next_allowed-self.clock()
                if delay > 0:
                    self.sleep(delay)
                record = dict(argv=list(argv), stdout='', stderr='', returncode=None,
                              observed_at=time.time(), attempt=attempt)
                transient = None
                try:
                    reply = self.invoke(argv)
                    if isinstance(reply,str):
                        reply = dict(stdout=reply,stderr='',returncode=0)
                    record.update(reply)
                    record['argv'] = list(argv)
                    queries.check_reply(record)
                except (TimeoutError,subprocess.TimeoutExpired) as error:
                    for field in ('stdout','stderr'):
                        value=getattr(error,field,'') or ''
                        record[field]=value.decode('utf-8','replace') if isinstance(value,bytes) else value
                    transient=queries.TemporaryQueryError('read-only query timed out: '+str(error))
                except queries.TemporaryQueryError as error:
                    transient=error
                except Exception as error:
                    record['error']=str(error)
                    self.next_allowed=self.clock()+self.interval
                    self.save(self.folder/(name+'-failed-latest.json'),record)
                    self.status(name,'FAILED')
                    raise
                if transient is None:
                    self.completed+=1
                    self.next_allowed=self.clock()+self.interval
                    if attempt>1:
                        self.save(self.folder/(name+'-recovered-latest.json'),record)
                    self.status(name,'SUCCEEDED')
                    return record
                self.transient_errors+=1
                self.interval=min(5.0,self.interval*2)
                cooldown=self.cooldown
                self.cooldown=min(120.0,self.cooldown*2)
                self.next_allowed=self.clock()+cooldown
                record.update(error=str(transient),cooldown_seconds=cooldown)
                for suffix in ('retry-first','retry-latest'):
                    path=self.folder/(name+'-'+suffix+'.json')
                    if suffix!='retry-first' or not path.exists():self.save(path,record)
                self.status(name,'COOLDOWN')
                print('QUERY_BACKOFF query=%s attempt=%d/2 cooldown=%.0fs; %s' %
                      (name,attempt,cooldown,transient),flush=True)
                if attempt==2:
                    raise transient

"""Portable cost/admission model and exactly-once dynamic team work queue.

Memory estimates are aggregate mathematical payloads, not actual per-rank
ScaLAPACK allocations or measured peaks; the native ledger remains authoritative.
"""
import math
from types import MappingProxyType


def _order_key(priority, work, task_id):
    return -priority, -work, task_id


def estimate(bonds, spin_bonds, rows):
    if type(rows) is not int or rows<1 or len(bonds)<2 or len(spin_bonds)!=(len(bonds)-1)*rows+1:
        raise ValueError('MPS/MPO geometry differs')
    if any(len(b)!=rows or any(type(x) is not int or x<0 for x in b) or not sum(b) for b in bonds):
        raise ValueError('invalid charge dimensions')
    if any(type(x) is not int or x<1 for x in spin_bonds) or spin_bonds[0]!=1 or spin_bonds[-1]!=1:
        raise ValueError('invalid open MPO bonds')
    physical=1<<rows; work=0; peak=0; columns=[]
    # All physical charge sizes are conservatively bounded by ceil(2^rows/rows)+rows.
    # The geometric work proxy orders tasks; it does not predict wall seconds.
    for col,(left,right) in enumerate(zip(bonds,bonds[1:])):
        rs=spin_bonds[col*rows:(col+1)*rows+1]; dl,dr=rs[0],rs[-1]
        sl,sr=sum(left),sum(right)
        env=16*(dl*sl*sl+dr*sr*sr)
        # Charge blocks reduce ket/bra products, but a generic operator retains
        # all charge-pair environments. Factor action is quadratic in spin bonds.
        ket_bra=physical*(dl*sl*sum(x*x for x in left)*sr + dr*sl*sr*sum(x*x for x in right))/rows
        operator=4*physical*sl*sr*sum(a*b for a,b in zip(rs,rs[1:]))
        value=ket_bra+operator;work+=value;peak=max(peak,env)
        columns.append(dict(column=col,work=value,environment_bytes=env,mpo_left=dl,mpo_right=dr))
    return dict(work=work,environment_bytes=peak,columns=columns,
                memory_scope='old plus new logical environments; input, panels, padding and runtime are additional')


class WorkPool:
    """Coordinator-side state machine. Claim/finish are serialized by its caller.

    A team executes one collective query at a time. Finished teams immediately
    claim the largest eligible pending query; there is no all-team batch barrier.
    """
    def __init__(self,tasks,team_memory):
        if not team_memory or any(not isinstance(k,str) or type(v) is not int or v<=0 for k,v in team_memory.items()):
            raise ValueError('positive team capacity required')
        tasks=[dict(t) for t in tasks]
        if len({t['id'] for t in tasks})!=len(tasks):raise ValueError('duplicate task id')
        for t in tasks:
            if not isinstance(t['id'],str) or not t['id'] or not math.isfinite(t['work']) or t['work']<=0 or type(t['memory_bytes']) is not int or t['memory_bytes']<0:
                raise ValueError('invalid task cost or memory')
            if t['memory_bytes']>max(team_memory.values()):raise ValueError('task exceeds every team capacity')
            if type(t.get('priority',0)) is not int or t.get('priority',0)<0:
                raise ValueError('invalid task priority')
        self.pending=sorted(tasks,key=lambda t:_order_key(t.get('priority',0),t['work'],t['id']))
        self.capacities=dict(team_memory);self.active={};self.finished={};self.history=[]

    def claim(self,team):
        if team not in self.capacities or team in self.active:raise ValueError('unknown or busy team')
        for i,task in enumerate(self.pending):
            if task['memory_bytes']<=self.capacities[team]:
                self.active[team]=self.pending.pop(i)
                self.history.append(dict(event='claimed',team=team,id=task['id'],work=task['work']))
                return dict(task)
        return None

    def finish(self,team,task_id,seconds):
        if team not in self.active or self.active[team]['id']!=task_id or not math.isfinite(seconds) or seconds<0:
            raise ValueError('unowned completion or invalid elapsed time')
        task=self.active.pop(team)
        self.finished[task_id]=dict(team=team,seconds=seconds,planned_work=task['work'])
        self.history.append(dict(event='finished',team=team,id=task_id,seconds=seconds))

    @property
    def complete(self):
        return not self.pending and not self.active

    def summary(self):
        work={team:sum(x['seconds'] for x in self.finished.values() if x['team']==team) for team in self.capacities}
        return dict(complete=self.complete,completed=len(self.finished),pending=len(self.pending),
                    active={k:v['id'] for k,v in self.active.items()},team_compute_seconds=work,
                    imbalance_max_over_mean=max(work.values())/(sum(work.values())/len(work)) if sum(work.values()) else None,
                    observation='measured team compute time; queue idle and coordinator time recorded by launcher')


class ExpectedWorkPool:
    """Single-writer logical lifecycle shared by all resident query teams."""

    def __init__(self, expected):
        self.expected = MappingProxyType(dict(expected))
        self.not_ready = set(self.expected)
        self.ready = {}
        self.active = {}
        self.finished = {}
        self.failed = {}

    def publish(self, task):
        if task.id not in self.not_ready or task.work <= 0:
            raise ValueError('unexpected or duplicate logical publication')
        self.not_ready.remove(task.id)
        self.ready[task.id] = task

    def ordered(self):
        return sorted(self.ready.values(), key=lambda task: _order_key(0, task.work, task.id))

    def claim(self, team, ids):
        if team in self.active or not ids or len(set(ids)) != len(ids) or not set(ids) <= self.ready.keys():
            raise ValueError('unowned or duplicate logical dispatch')
        self.active[team] = tuple(self.ready.pop(logical) for logical in ids)

    def finish(self, team, results):
        tasks = self.active.get(team)
        if tasks is None or results.keys() != {task.id for task in tasks}:
            raise ValueError('unowned or incomplete logical completion')
        del self.active[team]
        self.finished.update(results)

    def fail(self, reason):
        for logical in self.expected.keys() - self.finished.keys():
            self.failed[logical] = reason
        self.not_ready.clear()
        self.ready.clear()
        self.active.clear()

    @property
    def complete(self):
        return self.finished.keys() == self.expected.keys()

"""Finite coordinator for persistent, disjoint MPI query teams.

Workers restore once, publish ready.json, and collectively process atomic inbox
commands. The coordinator runs on reserved allocation CPUs. This module never
submits/cancels scheduler jobs and only owns the child processes it starts.
"""
import json
import math
from pathlib import Path
import subprocess
import time

from scheduling import WorkPool


def publish(path,value):
    path=Path(path); temporary=path.with_suffix(path.suffix+'.pending')
    if path.exists():raise FileExistsError(path)
    with temporary.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,allow_nan=False);stream.write('\n')
    temporary.replace(path)


def finite_number(value):
    return type(value) in (int,float) and math.isfinite(value)


def read_ready(path,team):
    data=json.loads(path.read_text(encoding='utf-8'))
    baseline=data.get('baseline',{})
    if (data.get('status')!='READY' or data.get('team_id')!=team['id'] or
            baseline.get('status')!='PASS' or
            not all(finite_number(baseline.get(k)) for k in ('norm2','mz','mz2','seconds')) or
            baseline['norm2']<=0 or baseline['seconds']<0):
        raise ValueError('invalid native ready receipt: '+team['id'])
    for key,expected in team.get('expected_ready',{}).items():
        if key=='baseline':
            for name,value in expected.items():
                if (name not in ('norm2','mz','mz2') or not finite_number(value) or
                        abs(baseline[name]-value)>1e-10):
                    raise ValueError('native ready baseline differs: '+team['id']+'/'+name)
        elif data.get(key)!=expected:
            raise ValueError('native ready identity/layout differs: '+team['id']+'/'+key)
    return data


def expectation_tolerance(task):
    if 'expectation_contract' not in task:return None
    contract=task['expectation_contract']
    if (not isinstance(contract,dict) or contract.get('kind')!='hermitian_unit_norm' or
            not finite_number(contract.get('relative_tolerance')) or contract['relative_tolerance']<=0):
        raise ValueError('invalid expectation contract: '+task['id'])
    return contract['relative_tolerance']


def run(teams,tasks,*,timeout_seconds,poll_seconds=.1,require_all_ready=False):
    if any(not finite_number(seconds) or seconds<=0 for seconds in (timeout_seconds,poll_seconds)):
        raise ValueError('positive finite timing required')
    teams=list(teams)
    if len({t['id'] for t in teams})!=len(teams):raise ValueError('duplicate team')
    # The launcher supplies disjoint host/rank/CPU authority; reject known overlap.
    assigned=[h for t in teams for h in t['hosts']]
    if len(set(assigned))!=len(assigned):raise ValueError('MPI teams overlap allocated nodes')
    tasks=list(tasks)
    pool=WorkPool(tasks,{t['id']:t['memory_bytes'] for t in teams})
    tolerances={task['id']:expectation_tolerance(task) for task in tasks}
    children={};logs=[];seq={t['id']:0 for t in teams};waiting={};records=[];ready={};finished={}
    start=time.monotonic()
    metrics={}
    def now():
        return time.monotonic()-start

    try:
        for t in teams:
            out=Path(t['output']);commands=Path(t['commands'])
            out.mkdir(parents=True,exist_ok=False);commands.mkdir(parents=True,exist_ok=False)
            log=(out/'launcher.log').open('xb');logs.append(log)
            name=t['id']
            metrics[name]=dict(launch_at_seconds=now(),command_active_seconds=0.)
            children[name]=subprocess.Popen(t['argv'],stdout=log,stderr=subprocess.STDOUT,env=t.get('env'))
        while len(finished)!=len(teams):
            if now()>=timeout_seconds:raise TimeoutError('finite native query pool deadline')
            can_dispatch=not require_all_ready or len(ready)==len(teams)
            for team in teams:
                name=team['id'];out=Path(team['output']);commands=Path(team['commands'])
                if name in finished:continue
                wall=metrics[name]
                code=children[name].poll()
                if 'stop_at_seconds' in wall:
                    if code is None:continue
                    stopped=now()
                    if code!=0:raise RuntimeError(f'native team failed on exit: {name} (exit {code})')
                    marker=out/'complete.json'
                    if not marker.exists():raise ValueError('missing native stop receipt: '+name)
                    receipt=json.loads(marker.read_text(encoding='utf-8'))
                    if (receipt.get('status')!='COMPLETE' or receipt.get('team_id')!=name or
                            type(receipt.get('queries')) is not int or receipt['queries']!=seq[name]):
                        raise ValueError('wrong native stop receipt: '+name)
                    finished[name]=receipt
                    wall['launcher_wall_seconds']=stopped-wall['launch_at_seconds']
                    continue
                if code is not None:raise RuntimeError(f'native team exited before completion: {name} (exit {code})')
                if name not in ready:
                    marker=out/'ready.json'
                    if not marker.exists():continue
                    wall['ready_at_seconds']=now()
                    ready[name]=read_ready(marker,team)
                if name in waiting:
                    receipt=out/f'done-{seq[name]}.json'
                    if not receipt.exists():continue
                    observed=now();task,published=waiting[name]
                    data=json.loads(receipt.read_text(encoding='utf-8'))
                    value=data.get('value')
                    if (data.get('status')!='PASS' or data.get('id')!=task['id'] or
                            ('sha256' in task and data.get('sha256')!=task['sha256']) or
                            data.get('team_id')!=name or type(data.get('sequence')) is not int or data['sequence']!=seq[name] or
                            not isinstance(value,list) or len(value)!=2 or not all(map(finite_number,value)) or
                            not finite_number(data.get('seconds')) or data['seconds']<0):
                        raise ValueError('wrong/failed task receipt: '+name+'/'+task['id'])
                    tolerance=tolerances[data['id']]
                    norm=ready[name]['baseline']['norm2']
                    if tolerance is not None and (abs(value[1])/norm>tolerance or abs(value[0])/norm>1+tolerance):
                        raise ValueError('native task violates expectation contract: '+name+'/'+task['id'])
                    pool.finish(name,data['id'],data['seconds'])
                    records.append(dict(data,command_published_at_seconds=published,receipt_observed_at_seconds=observed))
                    wall['command_active_seconds']+=observed-published
                    del waiting[name];seq[name]+=1
                if not can_dispatch:continue
                task=pool.claim(name)
                if task is not None:
                    publish(commands/f'{seq[name]}.json',dict(action='query',task=task))
                    waiting[name]=(task,now())
                else:
                    # Pending work can only shrink, and team capacity is fixed.
                    publish(commands/f'{seq[name]}.json',dict(action='stop'))
                    wall['stop_at_seconds']=now()
                    wall['queue_idle_seconds']=wall['stop_at_seconds']-wall['ready_at_seconds']-wall['command_active_seconds']
            if len(finished)!=len(teams):time.sleep(max(0.,min(poll_seconds,timeout_seconds-now())))
        if not pool.complete:raise RuntimeError('native teams exited with unprocessed tasks')
        return dict(status='PASS',records=records,scheduling=pool.summary(),history=pool.history,
                    ready=ready,complete=finished,team_wall=metrics,wall_seconds_including_restore=now())
    finally:
        alive=[child for child in children.values() if child.poll() is None]
        for child in alive:child.terminate()
        for child in alive:
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:child.kill();child.wait(timeout=20)
        for log in logs:log.close()

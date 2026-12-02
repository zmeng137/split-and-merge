"""Watch preparation and both jobs without resubmitting or reading MPS payloads."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.sam_integrated.circuit_progress import progress_lines
sys.path.insert(0,str(ROOT/'tools/sam_measure_bench'))
from campaign import numerical_progress, watch_line


def read(p): return json.loads(p.read_text())


def report(folder):
    result=folder/'integrated-result.json'
    if result.exists():return read(result)
    submission=folder/'submission.json'
    if not submission.exists():return dict(status='preparing')
    value=read(submission)
    if value['status']!='submitted':return value
    job=value['job_id']
    if not re.fullmatch(r'[0-9]+',str(job)):raise ValueError('invalid recorded job ID')
    result=subprocess.run(['djob','-l',str(job)],capture_output=True,text=True,timeout=15)
    if result.returncode:return dict(status='needs_attention',job_id=job,error=result.stderr[-1000:])
    fields={}
    for name in ('jobId','state','cmd','endTime'):
        matches=re.findall(r'^\s*'+name+r'\s+(.+?)\s*$',result.stdout,re.M)
        if len(matches)!=1:raise ValueError('ambiguous scheduler field '+name)
        fields[name]=matches[0]
    if fields['jobId']!=str(job) or fields['cmd']!=str(folder/'integrated-submit.sh'):
        raise ValueError('scheduler job identity differs')
    if fields['endTime']!='-' or fields['state'] in ('SUCCEEDED','FAILED','CANCELLED','CANCELED','EXIT','DONE'):
        if (folder/'integrated-result.json').exists():return read(folder/'integrated-result.json')
        return dict(status='failed',job_id=job,scheduler_state=fields['state'],error='Job ended without complete integrated result; inspect logs')
    state=fields['state']
    status='running' if state=='RUNNING' else ('pending' if state in ('PENDING','WAITING') else 'scheduler_wait')
    return dict(status=status,job_id=job,scheduler_state=state)


def tail(path):
    if not path.is_file():return ''
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-2048));lines=f.read().decode('utf-8',errors='replace').splitlines()
    return lines[-1] if lines else ''


def startup_line(attempt):
    admission=attempt/'memory-admission.json'
    if admission.exists() and read(admission)['status']=='MEMORY_REJECTED':
        return 'MEMORY_REJECTED: '+', '.join(read(admission)['failed_hosts'])
    for name,stage in (('sam','sam'),('qualify','sam-context')):
        step=attempt/(name+'.json')
        if not step.exists():continue
        value=read(step)
        if value['status'] not in ('running','passed'):
            return name+': '+value['status']+'; inspect '+str(step)
        progress=attempt/'rank-entry'/stage/'startup-progress.json'
        if progress.exists():
            p=read(progress)
            if not p['all_rank_guards_passed']:
                return '%s: rank-entry %d/%d; age=%.0fs' % (name,p['passed'],p['expected'],time.time()-p['updated_at'])
            if name=='qualify' and value['status']=='running':
                return 'All ranks entered; qualification running (bounded by startup policy)'
        elif value['status']=='running':
            return name+': waiting for first rank entry (bounded by startup policy)'
        if name=='sam':return ''
    inventories=list((attempt/'inventory').glob('*.json'))
    if inventories and not (attempt/'qualify.json').exists():
        return 'Node inventory/admission: %d node records' % len(inventories)
    return ''


def overlap_progress(folder):
    logs=list((folder/'output').glob('*-rank-0.log'))
    logs=[p for p in logs if p.stat().st_size]
    if not logs:return dict(stage='overlap',phase=tail(folder/'overlap.log') or 'starting/recovery')
    latest=max(logs,key=lambda p:p.stat().st_mtime_ns)
    with latest.open('rb') as f:
        f.seek(max(0,latest.stat().st_size-16384));lines=f.read().splitlines()
    for line in reversed(lines):
        try:row=json.loads(line)
        except (ValueError,UnicodeDecodeError):continue
        row['stage']='overlap/'+latest.name.removesuffix('-rank-0.log')+'/'+row.get('stage','')
        return row
    return dict(stage='overlap',phase=tail(folder/'overlap.log') or 'in progress')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--controller',type=Path,required=True)
    p.add_argument('--interval',type=float,default=20);a=p.parse_args()
    if not math.isfinite(a.interval) or a.interval<=0:raise ValueError('invalid watch interval')
    try:
        while True:
            pointer=a.controller/'run.json'
            if not pointer.exists():
                status=tail(a.controller/'controller.log')
                print(time.strftime('[%H:%M:%S]')+' prepare/resource-wait | '+status,flush=True)
                if (a.controller/'exit-code').exists():
                    print('Controller exited before preparation completed; inspect controller.log',flush=True);return 1
            else:
                state=Path(read(pointer)['state']);values=[]
                for role in read(state/'integrated.json').get('roles', ('circuit','old-measurement')):
                    folder=state/role;value=report(folder);values.append(value)
                    detail=(overlap_progress(folder/'overlap') if role=='circuit' and (folder/'overlap').exists()
                            else numerical_progress(folder/'measurements' if role=='circuit' else folder))
                    if role=='circuit' and read(state/'integrated.json').get('resident_measurement'):
                        attempt=Path(read(state/'integrated.json')['attempt'])
                        job=read(attempt/'job.json');output=Path(job['output']['root'])
                        path=output/'measurement-numerical-rank-0.jsonl'
                        if path.is_file():
                            try:detail=json.loads(tail(path))
                            except ValueError:pass
                    print(role+' '+watch_line(value,detail),flush=True)
                    if role=='circuit' and detail is None:
                        attempt=Path(read(state/'integrated.json')['attempt'])
                        observations=progress_lines(attempt)
                        line=startup_line(attempt) or ('' if observations else tail(attempt/'sam.log'))
                        if line:print('  '+line,flush=True)
                        for observation in observations:print('  '+observation,flush=True)
                terminal={'completed','failed','submission_failed_or_unknown','needs_attention'}
                if all(v['status'] in terminal for v in values):return 0 if all(v['status']=='completed' for v in values) else 1
                if (a.controller/'exit-code').exists() and any(v['status']=='preparing' for v in values):
                    print('Controller stopped before all submissions; submitted job remains unaffected.',flush=True);return 1
            time.sleep(a.interval)
    except KeyboardInterrupt:
        print('Stopped monitoring; the background controller and compute job are unaffected.',flush=True);return 0


if __name__=='__main__':raise SystemExit(main())

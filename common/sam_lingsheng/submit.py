#!/usr/bin/env python3
"""Plan and render an exclusive Donau job; submit only with explicit --submit.

A required site launcher consumes the frozen geometry environment and launches
its remaining argv with verified site placement, rankfile, and library closure.
It must fail if those facts cannot be established; this tool does not invent
host allocation or qualification evidence.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

MAXIMUM_JSON_BYTES = 16 << 20

def positive(value, label):
    if type(value) is not int or value <= 0:
        raise ValueError(f'{label} must be a positive integer')
    return value

def absolute(value):
    return str(Path(value).resolve())

def directive(value):
    if not re.fullmatch(r'[A-Za-z0-9_./%:-]+', value):
        raise ValueError('scheduler directive requires a simple identifier or absolute Linux path')
    return value

def read_json(path):
    with Path(path).open('rb') as stream:
        data=stream.read(MAXIMUM_JSON_BYTES+1)
    if len(data)>MAXIMUM_JSON_BYTES:
        raise ValueError('JSON exceeds size limit')
    def unique(pairs):
        result={}
        for key,value in pairs:
            if key in result: raise ValueError(f'duplicate key: {key}')
            result[key]=value
        return result
    return json.loads(data, object_pairs_hook=unique)

def validate_capacity(resources, allowed_nodes, per_job_limit, idle_nodes):
    """Compare full planned demand against allowed capacity; idle is advisory."""
    nodes=positive(resources['required_nodes'],'required_nodes')
    for value,label in [(allowed_nodes,'allowed_nodes'),(per_job_limit,'per_job_limit')]:
        positive(value,label)
    if type(idle_nodes) is not int or idle_nodes<0:
        raise ValueError('idle_nodes must be nonnegative')
    if nodes>allowed_nodes or nodes>per_job_limit:
        raise ValueError(f'plan needs {nodes} nodes, exceeding queue permission or per-job limit')
    return nodes

def memory_request(resources):
    """Return integral GiB per replica and the granted bytes per node.

    Request the allocation before its safety reserve, not the usable ceiling.
    A non-integral physical inventory must be bounded before resource planning.
    """
    budget=resources['request']['budget']
    rpn=positive(resources['ranks_per_node'],'ranks_per_node')
    physical_rank_share=positive(budget['rank_memory_bytes'],'rank memory')
    admitted=positive(resources.get('rank_memory_ceiling',physical_rank_share),'admitted rank memory')
    if admitted>physical_rank_share: raise ValueError('admitted rank memory exceeds physical share')
    memory=(physical_rank_share+(1<<30)-1)//(1<<30)
    node_bytes=memory*rpn*(1<<30)
    if node_bytes>budget['node_memory_bytes']:
        raise ValueError('Donau GiB-rounded memory request exceeds node capacity; bound deployment before planning')
    return memory,node_bytes


def render(resources, plan, binary, launcher, queue, account, script, runtime_args):
    nodes=positive(resources['required_nodes'],'required_nodes')
    ranks=positive(resources['world_ranks'],'world_ranks')
    rpn=positive(resources['ranks_per_node'],'ranks_per_node')
    threads=positive(resources['threads_per_rank'],'threads_per_rank')
    if ranks!=nodes*rpn: raise ValueError('nonuniform world rank layout')
    budget=resources['request']['budget']
    auxiliary=budget['auxiliary_threads']
    if type(auxiliary) is not int or auxiliary<0: raise ValueError('invalid auxiliary thread count')
    cpus=threads+auxiliary
    memory,_=memory_request(resources)
    if cpus*rpn>budget['node_cpus']:
        raise ValueError('Donau CPU or GiB-rounded memory request exceeds node capacity')
    for path in [plan,binary,launcher,script]:
        if not Path(path).is_absolute(): raise ValueError('launch paths must be absolute')
    queue,account=directive(queue),directive(account)
    directory=directive(str(Path(script).parent))
    output=directive(script)
    lines=['#!/bin/bash','#DSUB -n sam-lingsheng','#DSUB --mpi hmpi',
           '#DSUB -x job',f'#DSUB -q {queue}',f'#DSUB -A {account}',
           f'#DSUB -N {ranks}',f'#DSUB -rpn {rpn}',f'#DSUB -nn {nodes}',
           f'#DSUB -R "cpu={cpus};mem={memory}G"',f'#DSUB --cwd {directory}',
           f'#DSUB -o {output}.out.%A.log',f'#DSUB -e {output}.err.%A.log',
           'set -euo pipefail']
    environment=dict(SAM_LINGSHENG_REQUIRED_NODES=nodes,SAM_LINGSHENG_WORLD_RANKS=ranks,
                     SAM_LINGSHENG_RANKS_PER_NODE=rpn,SAM_LINGSHENG_THREADS_PER_RANK=threads,
                     SAM_LINGSHENG_CPUS_PER_RANK=cpus,OMP_NUM_THREADS=threads,
                     OPENBLAS_NUM_THREADS=threads,MKL_NUM_THREADS=threads,
                     OMP_DYNAMIC='FALSE',OMP_MAX_ACTIVE_LEVELS=1)
    for key,value in environment.items(): lines.append(f'export {key}={shlex.quote(str(value))}')
    lines.append('export SAM_LINGSHENG_PLAN='+shlex.quote(plan))
    lines.append('exec '+shlex.join([launcher,binary,'run','--plan',plan,*runtime_args]))
    return '\n'.join(lines)+'\n'

def write_exclusive(path, text):
    with Path(path).open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())

def submit_script(scheduler, script):
    completed=subprocess.run([scheduler,'-s',script],capture_output=True,text=True,check=False)
    if completed.returncode:
        raise RuntimeError(f'scheduler rejected job (exit {completed.returncode}): {completed.stdout}{completed.stderr}')
    return completed.stdout

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['job','deployment','plan-output','script','binary','site-launcher','queue','account']:
        parser.add_argument('--'+key,required=True)
    for key in ['allowed-nodes','per-job-node-limit','idle-nodes']:
        parser.add_argument('--'+key,type=int,required=True)
    parser.add_argument('--thread-api',choices=['kml','openblas'],required=True)
    parser.add_argument('--group-qualification',action='append',required=True)
    parser.add_argument('--resume')
    parser.add_argument('--diagnostic-retention',action='store_true')
    for key in ['platform-context','environment-profile','thread-context','thread-catalog',
                'thread-launch-plan','performance-profile-root','layer-gate-root']:
        parser.add_argument('--'+key)
    parser.add_argument('--scheduler',default='dsub')
    parser.add_argument('--submit',action='store_true')
    args=parser.parse_args(argv)
    binary,plan,script,launcher=map(absolute,[args.binary,args.plan_output,args.script,args.site_launcher])
    if Path(script).exists(): raise ValueError('choose a fresh script name')
    if not os.access(launcher,os.X_OK): raise ValueError('site launcher must be an executable file')
    command=[binary,'plan','--job',absolute(args.job),'--deployment',absolute(args.deployment),'--output',plan]
    if args.resume: command+=['--resume',absolute(args.resume)]
    if args.diagnostic_retention: command+=['--diagnostic-retention']
    if args.performance_profile_root:
        command+=['--performance-profile']
    subprocess.run(command,check=True)
    # Verify with the C++ authority; never trust edited derived resource fields.
    verified=subprocess.run([binary,'verify-plan','--plan',plan],capture_output=True,text=True,check=True)
    if len(verified.stdout)>MAXIMUM_JSON_BYTES: raise ValueError('planner output exceeds size limit')
    resources=json.loads(verified.stdout)
    nodes=validate_capacity(resources,args.allowed_nodes,args.per_job_node_limit,args.idle_nodes)
    runtime=['--thread-api',args.thread_api]
    for path in args.group_qualification: runtime+=['--group-qualification',absolute(path)]
    for key in ['platform_context','environment_profile','thread_context','thread_catalog',
                'thread_launch_plan','performance_profile_root','layer_gate_root']:
        value=getattr(args,key)
        if value: runtime+=['--'+key.replace('_','-'),absolute(value)]
    write_exclusive(script,render(resources,plan,binary,launcher,args.queue,args.account,script,runtime))
    print(json.dumps(dict(script=script,plan=plan,required_nodes=nodes,idle_nodes=args.idle_nodes,
                         queue_wait_expected=args.idle_nodes<nodes,submission_requested=args.submit,submitted=False)))
    if args.submit:
        receipt=submit_script(args.scheduler,script)
        print(json.dumps(dict(submitted=True,scheduler_receipt=receipt)))
    return 0

if __name__=='__main__':
    try: sys.exit(main())
    except (ValueError,OSError,RuntimeError,subprocess.CalledProcessError) as error:
        print(f'sam-lingsheng-submit: {error}',file=sys.stderr)
        sys.exit(1)

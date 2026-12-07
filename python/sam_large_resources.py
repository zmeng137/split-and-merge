"""Metadata-only serial large-chi search; never launches MPI or science."""
import copy
import json
import math
from pathlib import Path
import shutil
import subprocess

HISTORY=Path(__file__).with_name('sam_large_history.json')
MEMORY_KEYS=('node_cpus','node_memory_bytes','rank_memory_bytes','runtime_guard_bytes',
             'communication_guard_bytes','workspace_guard_bytes','auxiliary_threads','headroom_fraction')

def require_serial(mode):
    if mode!='serial_incremental_qr':raise ValueError('large resource search supports serial_incremental_qr only')

def grid(ranks):
    rows=1
    while (rows*2)**2<=ranks:rows*=2
    return [rows,ranks//rows]

def power_up(value):
    return 1<<max(0,(max(1,math.ceil(value))-1).bit_length())

def candidates(catalog,history,mode,chi,bound,deployment=None):
    """At most 12 candidates, with actual feasibility deferred to native plan."""
    require_serial(mode)
    if bound<1:raise ValueError('large search requires a positive core dimension')
    resident=(deployment or {}).get('resident',{})
    budget=(deployment or {}).get('budget',{})
    maximum_nodes=resident.get('maximum_nodes')
    densities=[8,16,32]
    threads=16  # Historic large-chi anchor; no assumed speedup beyond 16 threads.
    if budget:
        if budget['node_cpus']<608:raise ValueError('large search requires the normal LingSheng CPU capacity')
        densities=[d for d in densities if d*(threads+budget['auxiliary_threads'])<=budget['node_cpus']]
    if not densities:raise ValueError('no density fits the CPU budget')
    # Preserve the measured core payload per rank as one seed, not a memory
    # admission claim. History adds alternative starting points, not timings.
    target=power_up(32*(bound/16384.)**2)
    hints={max(32,target//2),max(32,target),max(32,target*2)}
    anchors=history.get('anchors',[])
    for anchor in anchors:
        ratio=(chi/anchor['chi'])**2 if chi else 1
        for r in anchor['core_ranks']:hints.add(max(32,power_up(r*ratio)))
    cap=maximum_nodes*max(densities)if maximum_nodes else max(hints)
    if cap<32:return []
    top=1<<(cap.bit_length()-1)
    hints={min(r,top)for r in hints}
    hints.update(max(32,top//d)for d in (1,2,4,8))
    powers=sorted(hints,key=lambda r:(abs(math.log2(r/max(32,target))),r))[:4]
    result=[]
    for ranks in sorted(powers):
        for density in densities:
            nodes=max(1,ranks//density)
            if maximum_nodes and nodes>maximum_nodes:continue
            result.append(dict(core_ranks=ranks,core_threads=threads,core_grid=grid(ranks),ranks_per_node=density,
                core_nodes=nodes,core_dimension_bound=bound,name=f'r{ranks}-t{threads}-ppn{density}',
                historical_seed=True if any(ranks in a['core_ranks']for a in anchors)else False))
    return result

def deployment_for(deployment,candidate):
    dep=copy.deepcopy(deployment);budget=dep['budget'];density=candidate['ranks_per_node'];threads=candidate['core_threads']
    if density*(threads+budget['auxiliary_threads'])>budget['node_cpus']:
        raise ValueError('rank density and threads exceed the CPU budget')
    # Re-express parent tiers at the candidate density. Keep their shape bands,
    # node counts, and every memory/workspace ceiling. Old kernel measurements
    # do not describe the adapted placement and are therefore removed.
    for key in ('svd_profiles','gemm_profiles'):
        for p in dep[key]:
            p.update(ranks=p['nodes']*density,threads=threads)
            p['process_rows'],p['process_cols']=grid(p['ranks'])
            for k in ('measured_seconds','measured_m','measured_n','measured_k'):p.pop(k,None)
    dep['resident'].update(ranks_per_node=density,threads_per_rank=threads)
    p=copy.deepcopy(dep['svd_core_profiles'][0])
    for k in ('measured_seconds','measured_m','measured_n','measured_k'):p.pop(k,None)
    profiles=[];bound=candidate['core_dimension_bound'];dimension=4096
    while True:
        ranks=1 if dimension<=4096 else 16 if dimension<=8192 else 32 if dimension<=16384 else min(candidate['core_ranks'],max(32,power_up(candidate['core_ranks']*(dimension/bound)**2)))
        q=copy.deepcopy(p);q.update(upper_shape_size=min(dimension,budget['max_matrix_dimension']),nodes=max(1,ranks//density),ranks=ranks,
            threads=threads,process_rows=grid(ranks)[0],process_cols=grid(ranks)[1],tile=128,
            provenance='estimated-large-resource-v2:'+candidate['name'])
        profiles.append(q)
        if dimension>=bound:break
        dimension*=2
    # The parent's QR/LQ footprint may exceed its reduced SVD core dimension.
    # Leave that footprint to native rank/node admission instead of forcing every
    # small task onto the largest candidate child communicator.
    if profiles[-1]['upper_shape_size']<budget['max_matrix_dimension']:
        q=copy.deepcopy(profiles[-1]);q['upper_shape_size']=budget['max_matrix_dimension'];profiles.append(q)
    dep['svd_core_profiles']=profiles;dep['svd_core_profile_metric']='area-equivalent-v1';dep['svd_factor_policy']='rectangular-area-v1'
    assert all(dep['budget'][k]==deployment['budget'][k]for k in MEMORY_KEYS)
    assert dep['resident']['maximum_nodes']==deployment['resident']['maximum_nodes']
    return dep

def model_for(catalog,mode):
    require_serial(mode)
    reference=next(r for r in catalog['recommendations']if r['mode']==mode and r['reference_chi']==512)
    points=[]
    for p in reference['candidates']:
        ranks,threads=map(int,p['core'].split('x'))
        if threads==16 and p['largest_core_shape']==[16384,16384]:
            points.append((ranks,p['largest_core_svd_seconds']))
    points.sort();(r1,t1),(r2,t2)=points[:2]
    x1,x2=1/r1,1/r2;y1,y2=math.log2(r1),math.log2(r2);det=x1*y2-x2*y1
    compute=(t1*y2-t2*y1)/det;communication=(x1*t2-x2*t1)/det
    if compute<=0 or communication<0:raise ValueError('invalid two-point SVD cost model')
    small=next(r for r in catalog['recommendations']if r['mode']==mode and r['reference_chi']==128)
    local=next(p for p in small['candidates']if p['core']=='1x16')['largest_core_svd_seconds']
    return dict(reference_dimension=16384,reference_threads=16,compute_coefficient=compute,communication_coefficient=communication,
        local_reference_dimension=4096,local_reference_svd_seconds=local,
        formula='a*(k/16384)^3/R + b*(k/16384)^2*log2(R)',
        scope='SVD-stage ranking score only; not whole-layer or whole-job predicted time',
        excluded=['parent QR/LQ','GEMM','tensor routing and redistribution','initialization','normalization and output'],
        calibration=[dict(ranks=r,svd_seconds=t)for r,t in points],evidence='historical chi512 largest-core SVD breakdown')

def score(science,candidate,model,mode,profiles=None):
    require_serial(mode)
    chains={}
    for op in science['operations']:
        if op['operation']!='svd':continue
        k=min(op['m'],op['n']);ratio=k/model['reference_dimension']
        ranks=next(p['ranks']for p in profiles if k<=p['upper_shape_size'])if profiles else candidate['core_ranks']
        r=min(ranks,k)
        value=model['local_reference_svd_seconds']*(k/model['local_reference_dimension'])**3 if r==1 else model['compute_coefficient']*ratio**3/r+model['communication_coefficient']*ratio**2*math.log2(max(1,r))
        key=(op.get('transition',0),op.get('block',0));chains[key]=chains.get(key,0)+value
    return sum(chains.values())

def check_resources(resources,dep,candidate):
    if resources['required_nodes']>dep['resident']['maximum_nodes']:raise ValueError('native plan exceeds node budget')
    if resources['ranks_per_node']!=candidate['ranks_per_node']or resources['threads_per_rank']!=candidate['core_threads']:
        raise ValueError('native planner changed rank density or threads')
    if max(resources['rank_peak_bytes'])>resources['rank_memory_ceiling']:raise ValueError('native rank memory admission failed')
    if max(resources['node_peak_bytes'])>resources['node_memory_ceiling']:raise ValueError('native node memory admission failed')
    cores=[t['core_svd']for s in resources['stages']for t in s['tasks']if t.get('core_svd',{}).get('ranks')]
    if not cores or any(c['threads']!=candidate['core_threads']for c in cores):raise ValueError('native planner changed SVD core threads')
    if dep.get('svd_core_profile_metric')!='area-equivalent-v1'and any(len(c['ranks'])!=candidate['core_ranks']for c in cores):
        raise ValueError('native planner changed the fixed SVD core')

def runtime_admission_bound(resources,dep,job):
    # Match the existing launcher: reserve max(16 GiB, 5%), use one allowance
    # from the weakest node, and retain another 2 GiB per-rank peak margin.
    # MemAvailable is not known in a metadata-only plan. The supplied physical
    # memory budget is the conservative admission target, not a live observation.
    limit=min(dep['budget']['node_memory_bytes'],job.get('execution',{}).get('scheduler_allocation_limit_bytes',dep['budget']['node_memory_bytes']))
    reserve=max(16<<30,(limit+19)//20)
    cap=min((limit-reserve)//resources['ranks_per_node'],resources['rank_memory_ceiling'])
    if max(resources['rank_peak_bytes'])+(2<<30)>cap:
        raise ValueError('shared runtime rank allowance would fail: peak plus 2 GiB exceeds reserved node memory / ranks_per_node')
    return dict(node_memory_target_bytes=limit,node_reserve_bytes=reserve,rank_allowance_bytes=cap,additional_rank_margin_bytes=2<<30,
        live_mem_available='not observed; must recheck actual allocation')

def select(feasible):
    if not feasible:raise ValueError('NO_FEASIBLE_CONFIGURATION among enumerated candidates: see large-search.json; preserve memory limits and review maximum_nodes, partition or backend dimension limits')
    cheap=min(feasible,key=lambda x:(x['nodes'],x['world_ranks']*x['candidate']['core_threads'],x['candidate']['core_ranks']))
    fast=min(feasible,key=lambda x:(x['svd_stage_score'],x['nodes'],x['world_ranks']))
    gain=1-fast['svd_stage_score']/cheap['svd_stage_score']if cheap['svd_stage_score']else 0
    return fast if gain>=.10 else cheap

def search(catalog,history,mode,chi,bound,deployment,science,binary,out,env,command,save,load):
    model=model_for(catalog,mode);attempts=[];feasible=[];root=out/'candidates';root.mkdir()
    report=dict(schema='sam.large-resource-search.v1',status='SEARCHING',performance_status='ESTIMATED_NOT_BENCHMARKED',
        science_runs=0,model=model,historical_anchors=history['anchors'],attempts=attempts,
        limits=dict(maximum_nodes=deployment['resident']['maximum_nodes'],budget=deployment['budget']))
    for c in candidates(catalog,history,mode,chi,bound,deployment):
        p=root/c['name'];p.mkdir();dep=deployment_for(deployment,c);save(p/'deployment.json',dep)
        attempt=dict(candidate=c,status='REJECTED');attempts.append(attempt)
        try:
            command([binary,'plan','--job',out/'job.json','--deployment',p/'deployment.json','--output',p/'plan.json'],p/'plan.log',env)
            command([binary,'verify-plan','--plan',p/'plan.json'],p/'verify-plan.log',env)
            resources=load(p/'plan.json')['resources'];check_resources(resources,dep,c)
            admission=runtime_admission_bound(resources,dep,load(out/'job.json')if(out/'job.json').exists()else{})
            cores=[t['core_svd']for s in resources['stages']for t in s['tasks']if t.get('core_svd',{}).get('ranks')]
            largest=max(cores,key=lambda x:len(x['ranks']));actual=copy.deepcopy(c)
            actual.update(core_ranks=len(largest['ranks']),core_grid=[largest['process_rows'],largest['process_cols']])
            attempt.update(status='FEASIBLE_METADATA_ONLY',nodes=resources['required_nodes'],world_ranks=resources['world_ranks'],
                maximum_rank_peak_bytes=max(resources['rank_peak_bytes']),maximum_node_peak_bytes=max(resources['node_peak_bytes']),
                rank_memory_ceiling=resources['rank_memory_ceiling'],node_memory_ceiling=resources['node_memory_ceiling'],
                realized_core_ranks=sorted({len(x['ranks'])for x in cores}),realized_largest_core=actual,
                runtime_admission_target=admission,svd_stage_score=score(science,c,model,mode,dep['svd_core_profiles']));feasible.append(attempt)
        except subprocess.CalledProcessError as error:
            attempt.update(returncode=error.returncode,error=str(error))
            log=p/('verify-plan.log'if(p/'verify-plan.log').exists()else'plan.log')
            attempt['native_diagnostic']=log.read_text(errors='replace')[-5000:]
            if error.returncode in (126,127):
                report.update(status='NATIVE_ENVIRONMENT_ERROR');save(out/'large-search.json',report);raise
        except ValueError as error:attempt['error']=str(error)
        save(out/'large-search.json',report)
    if not feasible:
        report.update(status='NO_FEASIBLE_CONFIGURATION');save(out/'large-search.json',report);select(feasible)
    chosen=select(feasible);p=root/chosen['candidate']['name']
    for name in ('deployment.json','plan.json'):shutil.copyfile(p/name,out/name)
    report.update(status='SELECTED_ESTIMATE',selected=chosen['candidate']['name'],feasible_count=len(feasible),
        selection_rule='native memory feasibility first; use SVD-stage score for ranking, require >=10% model gain over cheapest feasible plan',
        runtime_memory_and_numa_qualification='STILL_REQUIRED')
    save(out/'large-search.json',report)
    return chosen,report

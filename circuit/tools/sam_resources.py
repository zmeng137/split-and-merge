#!/usr/bin/env python3
"""Choose serial incremental-QR SAM resources and generate a memory-checked plan.

Examples:
  python3 circuit/tools/sam_resources.py --chi 128
  python3 circuit/tools/sam_resources.py --job input.json --deployment site.json \
      --sam-bin /path/to/sam.out --output new-run

No jobs are submitted. Actual allocation, NUMA binding, communication and live
memory admission remain required before using the generated plan to run SAM.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sam_large_resources as large

CATALOG=Path(__file__).with_name('sam_resources_catalog.json')
MODES={'serial':'serial_incremental_qr','serial_incremental_qr':'serial_incremental_qr'}

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def save(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def choose(catalog,mode,chi=None,core_dimension=None,allow_unmeasured=False):
    if mode not in MODES:raise ValueError('resource planning supports serial_incremental_qr only')
    mode=MODES[mode]
    if chi is not None and chi<1 or core_dimension is not None and core_dimension<1:
        raise ValueError('chi and core dimension must be positive')
    if chi is None and core_dimension is None:
        raise ValueError('provide --chi, --core-dimension, or a job with bond-dimension retention')
    rows=[r for r in catalog['recommendations']if r['mode']==mode]
    rows.sort(key=lambda r:r['reference_chi'])
    fits=[r for r in rows if (chi is None or chi<=r['reference_chi'])and
          (core_dimension is None or core_dimension<=r['reference_core_dimension'])]
    extension=not fits
    if extension and not allow_unmeasured:
        raise ValueError('outside calibrated chi<=512/core<=16384; use --allow-unmeasured for an explicit unmeasured fallback')
    row=copy.deepcopy(fits[0]if fits else rows[-1])
    if row['status']!='ACCEPTED':raise ValueError('this mode/scale has not passed acceptance')
    row['requested_chi']=chi;row['requested_core_dimension']=core_dimension
    row['selection_scope']='unmeasured-extension'if extension else 'measured-reference'if chi==row['reference_chi']and core_dimension in (None,row['reference_core_dimension'])else 'conservative-neighbour'
    return row

def deployment_for(deployment,row):
    dep=copy.deepcopy(deployment)
    if dep['budget']['node_cpus']<608:
        raise ValueError('this calibration requires the normal 608-CPU LingSheng node type')
    resident=dep.get('resident',{})
    if resident.get('ranks_per_node')!=8:
        raise ValueError('calibration uses 8 MPI ranks per node; other densities require separate qualification')
    resident['threads_per_rank']=row['core_threads'];dep['resident']=resident
    # Preserve the supplied maximum_nodes, all memory ceilings and headroom.
    profile=copy.deepcopy(dep['svd_core_profiles'][0])
    for k in ('measured_seconds','measured_m','measured_n','measured_k'):profile.pop(k,None)
    # Full-layer timing cannot be substituted for a measured SVD-kernel time.
    profile.update(upper_shape_size=dep['budget']['max_matrix_dimension'],
        nodes=max(1,row['core_ranks']//8),ranks=row['core_ranks'],threads=row['core_threads'],
        process_rows=row['core_grid'][0],process_cols=row['core_grid'][1],tile=128,
        provenance='sam-layer-candidate-v1:'+row['selected_case'])
    dep['svd_core_profiles']=[profile];dep['svd_core_profile_metric']='fixed-core-v1'
    return dep

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def planned_core_dimension(science):
    # QR/LQ reduces a rectangular factorization to min(m,n), not its long axis.
    return max((min(op['m'],op['n'])for op in science['operations']if op['operation']=='svd'),default=0)

def brief(result):
    r=result['recommendation']
    if result['status']=='CANDIDATES_REQUIRE_INPUT':
        return dict(status=result['status'],mode=r['mode'],requested_chi=r['requested_chi'],
            core_dimension_assumption=result['core_dimension_assumption'],candidates=result['large_candidates'],
            performance_status='UNMEASURED; native job/deployment needed for memory admission')
    out=dict(status=result['status'],mode=r['mode'],reference_chi=r['reference_chi'],
        selection_scope=r['selection_scope'],core_mpi=r['core_ranks'],core_threads=r['core_threads'],
        reference=dict(nodes=r['reference_nodes'],total_mpi=r['reference_total_mpi'],layer_seconds=r['target_layer_seconds'],evidence=r['evidence_kind']))
    if 'allocation'in result:
        a=result['allocation'];out['allocation']={k:a[k]for k in ('required_nodes','world_ranks','ranks_per_node','threads_per_rank')}
        out['allocation']['maximum_rank_peak_bytes']=max(a['rank_peak_bytes'])
    if result.get('performance_status')=='ESTIMATED_NOT_BENCHMARKED':
        out.pop('reference',None);out.pop('reference_chi',None)
        out['largest_planned_core_mpi']=out.pop('core_mpi');out['svd_core_mpi_tiers']=r['realized_core_ranks']
        out.update(requested_chi=r['requested_chi'],performance_status=result['performance_status'],
            svd_stage_score=result['large_search']['selected_svd_stage_score'])
    return out

def outside_calibration(catalog,chi,bound):
    return (chi is not None and chi>max(r['reference_chi']for r in catalog['recommendations']))or(bound is not None and bound>max(r['reference_core_dimension']for r in catalog['recommendations']))

def estimated_row(catalog,mode,chi,bound,candidate=None):
    r=choose(catalog,mode,chi,bound,True)
    r.update(status='ESTIMATED_NOT_BENCHMARKED',target_layer_seconds=None,evidence_kind='model_and_historical_candidate_seeds',
        selection_scope='estimated-large-search',requested_chi=chi,requested_core_dimension=bound)
    r.pop('candidates',None)
    if candidate:
        r.update(core_ranks=candidate['core_ranks'],core_threads=candidate['core_threads'],core_grid=candidate['core_grid'],
            ranks_per_node=candidate['ranks_per_node'],selected_case='estimated-'+candidate['name'])
    else:r.update(core_ranks=None,core_threads=16,core_grid=None,selected_case=None)
    return r

def command(argv,path,env):
    with path.open('x',encoding='utf-8')as f:
        p=subprocess.run(list(map(str,argv)),stdout=f,stderr=subprocess.STDOUT,env=env)
    save(path.with_suffix('.command.json'),dict(argv=list(map(str,argv)),returncode=p.returncode))
    p.check_returncode()

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode',choices=MODES)
    parser.add_argument('--chi',type=int)
    parser.add_argument('--core-dimension',type=int)
    parser.add_argument('--job',type=Path)
    parser.add_argument('--deployment',type=Path)
    parser.add_argument('--sam-bin',type=Path,default=os.environ.get('SAM_BIN'))
    parser.add_argument('--output',type=Path)
    parser.add_argument('--catalog',type=Path,default=CATALOG)
    parser.add_argument('--allow-unmeasured',action='store_true',help='compatibility flag; large jobs now search feasible estimated configurations automatically')
    parser.add_argument('--max-nodes',type=int,help='explicitly override the supplied deployment node limit; never changes memory limits')
    parser.add_argument('--history',type=Path,default=large.HISTORY)
    parser.add_argument('--verbose',action='store_true',help='print full evidence details; always saved in configuration.json')
    args=parser.parse_args(argv);catalog=load(args.catalog)
    job=load(args.job)if args.job else None
    if bool(args.job)!=bool(args.deployment):parser.error('--job and --deployment are required together')
    job_mode=(job or {}).get('execution',{}).get('regroup_mode')
    if job is not None and job_mode!='serial_incremental_qr':
        parser.error('the input job must explicitly use serial_incremental_qr; parallel jobs are not converted')
    mode=args.mode or job_mode or 'serial'
    if mode not in MODES:parser.error('resource planning supports serial_incremental_qr only')
    mode=MODES[mode]
    if args.max_nodes is not None and args.max_nodes<1:parser.error('--max-nodes must be positive')
    retention=(job or {}).get('execution',{}).get('retention',{})
    if job and retention.get('kind')!='bond-dimension':parser.error('this calibration requires bond-dimension retention')
    chi=args.chi if args.chi is not None else retention.get('maximum_bond_dimension')
    is_large=outside_calibration(catalog,chi,args.core_dimension)
    row=estimated_row(catalog,mode,chi,args.core_dimension)if is_large else choose(catalog,mode,chi,args.core_dimension)
    result=dict(schema='sam.calibrated-resources.v1',recommendation=row,
        criterion=catalog['criterion'],calibration_scope=catalog['scope'],
        timing_scope='full physical layer 5; prefix and closing record excluded',
        parent_resources='computed by native planner; core ranks are not total MPI ranks',
        status='RECOMMENDATION_ONLY',required_runtime_checks=['whole-node exclusive normal capacity','actual allocated CPU/NUMA binding and communication','weakest-node MemAvailable and scheduler/cgroup limits, repeated after qualification'])
    if is_large and not job:
        history=load(args.history);bound=args.core_dimension or chi*32
        prototype={'resident':{'maximum_nodes':args.max_nodes,'ranks_per_node':8}}if args.max_nodes else None
        result.update(status='CANDIDATES_REQUIRE_INPUT',large_candidates=large.candidates(catalog,history,mode,chi,bound,prototype),
            core_dimension_assumption=dict(value=bound,basis='explicit --core-dimension'if args.core_dimension else'32*chi reference-circuit guess, not the actual job shape'))
        if args.output:
            out=args.output.resolve();out.mkdir(parents=True,exist_ok=False);save(out/'configuration.json',result)
        print(json.dumps(result if args.verbose else brief(result),indent=2,ensure_ascii=False));return 0
    if not args.output:
        if job:parser.error('--output and --sam-bin are required to produce a native job plan')
        print(json.dumps(result if args.verbose else brief(result),indent=2,ensure_ascii=False));return 0
    if job and (args.sam_bin is None or not args.sam_bin.is_file()):parser.error('--sam-bin must name a binary built with the serial resource-planning support')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ);env.pop('SAM_SCREEN_LOCAL_SVD',None)
    env['SAM_LOCAL_CORE_SVD']='1'if row['core_ranks']==1 else '0'
    threads=row['core_threads']
    if job:
        job=copy.deepcopy(job);job['execution']['regroup_mode']=MODES[mode]
        job['execution']['retention']['maximum_bond_dimension']=chi
        job['execution'].update(checkpoint_root=str(out/'checkpoints'),platform_validation=str(out/'context/context.json'))
        job['output']['root']=str(out/'result')
        signature=hashlib.sha256(json.dumps(dict(qsim=job.get('qsim'),partition_program=job.get('partition_program')),sort_keys=True,separators=(',',':')).encode()).hexdigest()
        result['calibration_input_match']=signature==catalog['reference_input_signature']
        save(out/'job.json',job)
        binary=args.sam_bin.resolve()
        try:
            command([binary,'science-plan','--job',out/'job.json','--output',out/'science-plan.json'],out/'science-plan.log',env)
            science=load(out/'science-plan.json');bound=planned_core_dimension(science)
            if not bound:raise ValueError('the supplied job has no SVD workload to calibrate')
            bound=max(bound,args.core_dimension or 0)
            dep_input=load(args.deployment)
            if args.max_nodes is not None:dep_input['resident']['maximum_nodes']=args.max_nodes
            is_large=outside_calibration(catalog,chi,bound)
            if is_large:
                chosen,report=large.search(catalog,load(args.history),mode,chi,bound,dep_input,science,binary,out,env,command,save,load)
                row=estimated_row(catalog,mode,chi,bound,chosen['realized_largest_core'])
                row.update(core_policy='native-dimension-tiers',realized_core_ranks=chosen['realized_core_ranks'],candidate_seed=chosen['candidate'])
                result.update(performance_status='ESTIMATED_NOT_BENCHMARKED',timing_scope='historical SVD-stage model only; current job not timed',
                    large_search=dict(attempts=len(report['attempts']),feasible=report['feasible_count'],selected=report['selected'],
                        selected_svd_stage_score=chosen['svd_stage_score'],report=str(out/'large-search.json')))
            else:row=choose(catalog,mode,chi,bound)
            if not result['calibration_input_match']:
                row['selection_scope']='unmeasured-input:'+row['selection_scope']
            result.update(recommendation=row,planned_core_dimension_bound=bound)
            env['SAM_LOCAL_CORE_SVD']='1'if is_large or row['core_ranks']==1 else'0'
            if not is_large:
                dep=deployment_for(dep_input,row);save(out/'deployment.json',dep)
                command([binary,'plan','--job',out/'job.json','--deployment',out/'deployment.json','--output',out/'plan.json'],out/'plan.log',env)
                command([binary,'verify-plan','--plan',out/'plan.json'],out/'verify-plan.log',env)
            resources=load(out/'plan.json')['resources'];save(out/'resources.json',resources)
            cores=[t['core_svd']for s in resources['stages']for t in s['tasks']if t.get('core_svd',{}).get('ranks')]
            if not cores or any(c['threads']!=row['core_threads']for c in cores)or(not is_large and any(len(c['ranks'])!=row['core_ranks']for c in cores)):
                raise ValueError('native planner changed the selected SVD core configuration')
            threads=resources['threads_per_rank']
            result.update(status='PLANNED_ESTIMATE_AWAITING_ALLOCATION_ADMISSION'if is_large else'PLANNED_AWAITING_ALLOCATION_ADMISSION',binary_sha256=sha(binary),
                allocation={k:resources[k]for k in ('required_nodes','world_ranks','ranks_per_node','threads_per_rank','rank_peak_bytes','rank_memory_ceiling')},
                scientific_fingerprint=load(out/'science-plan.json')['scientific_fingerprint'])
        except Exception as error:
            report=load(out/'large-search.json')if(out/'large-search.json').exists()else{}
            result.update(status='NO_FEASIBLE_CONFIGURATION'if report.get('status')=='NO_FEASIBLE_CONFIGURATION'else'REJECTED_BEFORE_EXECUTION',error=str(error));save(out/'configuration.json',result);raise
    exports=dict(SAM_LOCAL_CORE_SVD=env['SAM_LOCAL_CORE_SVD'],OMP_NUM_THREADS=str(threads),
        OMP_DYNAMIC='FALSE',OMP_PROC_BIND='close',OMP_PLACES='cores',OMP_MAX_ACTIVE_LEVELS='1',OMP_NESTED='FALSE',
        KML_BLAS_NUM_THREADS=str(threads),BLAS_NUM_THREADS=str(threads),KML_BLAS_NOT_USE_HBM='1')
    (out/'environment.sh').write_text('# Source after the site MPI/KML environment.\nunset KML_BLAS_USE_HBM\n'+''.join('export '+k+'='+shlex.quote(v)+'\n'for k,v in exports.items()),encoding='utf-8')
    result['environment']=exports;save(out/'configuration.json',result)
    print(json.dumps(result if args.verbose else brief(result),indent=2,ensure_ascii=False));return 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,KeyError,FileExistsError,subprocess.CalledProcessError)as error:raise SystemExit(str(error))

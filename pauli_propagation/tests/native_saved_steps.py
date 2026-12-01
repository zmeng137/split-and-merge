"""Linux integration test: 4x3 interacting TFIM, authentic step-1 checkpoint, targets 2 and 3.

Pass the assembled and built view, a new output directory and three allocated
physical CPU IDs (one controller, one forward reader, one preparation worker).
Run in a cgroup v2 allocation with at least 6 GiB available. Requires mpicxx,
the OpenBLAS build of this view, and the Python packages used by live_workflow.
"""
import argparse
import cmath
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


MIB = 1 << 20
J, H, DT, THETA = -0.73, 0.81, 0.21, 0.38
TOL = 2e-9


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_moments(rows, columns, j, h):
    # Independent bit-vector Schrödinger circuit; no SAM parser, tensor or routing.
    n = rows * columns
    edges = [(rows*c+r, rows*c+(r+1)%rows) for c in range(columns) for r in range(rows)]
    edges += [(rows*c+r, rows*((c+1)%columns)+r) for c in range(columns) for r in range(rows)]
    states = list(range(1 << n))
    psi = [math.cos(THETA/2)**(n-x.bit_count()) * math.sin(THETA/2)**x.bit_count() for x in states]
    zz = [cmath.exp(-1j * DT * j * sum(1-2*(((x >> i) ^ (x >> k)) & 1) for i,k in edges))
          for x in states]
    def half_rx():
        a, b = math.cos(h*DT/2), -1j*math.sin(h*DT/2)
        for i in range(n):
            mask = 1 << i
            for x in states:
                if x & mask:
                    continue
                y = x | mask
                psi[x], psi[y] = a*psi[x]+b*psi[y], b*psi[x]+a*psi[y]
    moments = {}
    for step in range(1,5):
        half_rx()
        for x in states:
            psi[x] *= zz[x]
        half_rx()
        norm=math.fsum(abs(value)**2 for value in psi)
        moments[step] = {
            key:math.fsum(abs(psi[x])**2*(1-2*x.bit_count()/n)**order for x in states)/norm
            for key,order in (('mz',1),('mz2',2))
        }
    return moments


def build_fixture_cli(view, out):
    src = Path(__file__).with_name('checkpoint_fixture.cc')
    binary = out/'checkpoint-fixture.out'
    # The standalone Zn CLI fixes its BLAS thread API to KML. Use the host
    # OpenBLAS thread setter for fixture generation; the exported state writer
    # and all propagation/measurement objects come from the unmodified build.
    cli_text = (view/'core/sam_lingsheng/zn_swap_run.cc').read_text()
    old = 'ApplyThreadPolicy(BlasThreadApi::kKml,config.threads)'
    assert cli_text.count(old)==1
    cli = out/'zn_fixture_run.cc'
    cli.write_text(cli_text.replace(old,'ApplyThreadPolicy(BlasThreadApi::kOpenBlas,config.threads)'))
    flags = read(view/'build/result.json')['recipe']['flags']
    subprocess.run(['mpicxx',*flags,*['-I'+str(p) for p in (view/'overlay',view/'core',view/'core/sam',view/'core/third_party')],
                    src,cli,view/'build/overlay__native_gemm_runtime.cc.o',view/'build/libsam.a','-Wl,--gc-sections',
                    '-lscalapack-openmpi','-lopenblas','-lcrypto','-ldl','-lpthread','-o',binary],check=True)
    return binary


def make_fixture(view, out, cpu, grid, j, h, binary):
    spec = dict(schema='sam.swap_ising.v1',grid=dict(rows=grid[0],columns=grid[1]),
                hamiltonian=dict(J=j,h=h),evolution=dict(dt=DT,steps=4),
                initial_state=dict(kind='uniform_ry',theta=THETA),numerics=dict(chi_max=16,trunc_tol=0.0),
                partitions=[dict(name=name,columns=[[i+1] for i in range(grid[1])]) for name in ('a','b')])
    if grid==(3,3):
        spec.pop('partitions')
        spec['routing']=dict(mode='auto_pairs')
    source, program = out/'scientific-input.json', out/'program.json'
    write(source,spec)
    with program.open('xb') as f:
        subprocess.run([binary,'--compile-input',source],stdout=f,check=True)
    authority = view/'source-manifest.json'
    config = dict(schema='sam.zn_swap_run.v1',program_path=str(program),program_sha256=digest(program),
                  output_root=str(out/'ordinary'),grid=[1,1],rank_order=[0],tile=2,threads=1,
                  tensor_budget_bytes=512*MIB,workspace_budget_bytes=512*MIB,total_budget_bytes=768*MIB,
                  factor_workspace_limit_bytes=128*MIB,frame_elements=64,reflection_partners=False,
                  measurement_max_team_ranks=1,
                  input_metadata_budget_bytes=64*MIB,callback_budget_bytes=32*MIB,
                  source_commit=read(authority)['source_commit'],source_sha256=digest(authority),
                  checkpoint=dict(every_steps=1,root=str(out/'checkpoints'),async_io=True,keep_last=4))
    write(out/'config.json',config)
    with (out/'fixture.log').open('xb') as log:
        subprocess.run(['taskset','-c',str(cpu),binary,'--config',out/'config.json'],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    assert read(out/'ordinary/acceptance.json')['runtime_completed']
    generation = out/'checkpoints/step-000001'
    manifest = read(generation/'manifest.json')
    pin = digest(generation/'manifest.json')
    assert read(generation/'COMPLETE.json')['manifest_sha256'] == pin
    assert manifest['schema'] == 'sam.zn_mps.checkpoint.v2' and manifest['measurement_completed']
    state = manifest['state']
    assert state['completed_steps'] == 1
    return dict(program=str(program),program_sha256=digest(program),checkpoint=str(generation),
                manifest_sha256=pin,completed_steps=1,completed_operation=state['completed_operation'],
                source_sha256=manifest['provenance']['source_sha256'],
                executable_sha256=manifest['provenance']['executable_sha256'],
                metadata_budget_bytes=64*MIB,io_frame_elements=64)


def allocation(cpus):
    host = socket.gethostname()
    membership = next(line[3:] for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::'))
    cgroup_root = Path('/sys/fs/cgroup')
    leaf = cgroup_root/membership.lstrip('/')
    groups = []
    for path in (leaf,*leaf.parents):
        if path != cgroup_root and cgroup_root not in path.parents:
            break
        if not (path/'memory.max').exists():
            continue
        limit = (path/'memory.max').read_text().strip()
        if limit.isdigit():
            remaining = int(limit)-int((path/'memory.current').read_text())
            groups.append(dict(host=host,path='/' + str(path.relative_to(cgroup_root)).strip('.'),
                               limit_source='cgroup',limit_bytes=remaining,controller_bytes=1024*MIB,
                               reserve_bytes=0,evidence=f'memory.max minus memory.current at {path}'))
    if not groups or groups[0]['path'] != membership or min(x['limit_bytes'] for x in groups)<6*1024*MIB:
        raise ValueError('run this check in a finite cgroup v2 allocation with 6 GiB available')
    groups.sort(key=lambda g:len(g['path']))
    hosts = {host:dict(cpus=cpus,controller_bytes=1024*MIB,reserve_bytes=0,limit_source='cgroup',
                       limit_bytes=min(g['limit_bytes'] for g in groups),evidence='test allocation affinity and cgroup')}
    ranks = [dict(id=i,host=host,cpus=[c],cgroup=membership,threads=1,library_threads=1,
                  resident=1536*MIB,workspace=1536*MIB,total=2048*MIB,process_margin=256*MIB,
                  evidence='one allocated physical CPU and native quota per test role')
             for i,c in enumerate(cpus[1:])]
    return dict(hosts=hosts,groups=groups,ranks=ranks), membership


def workflow(view, out, saved, cpus, *, performance=False, live=False):
    from live_workflow import execute
    from workflow_layout import specification
    resources, membership = allocation(cpus)
    roles = [dict(ranks=[i],argv=['taskset','-c',str(cpus[i+1]),str(view/'build'/exe)])
             for i,exe in enumerate(('native-live.out','prepare-workflow.out'))]
    spec = specification(Path(saved['program']),saved['program_sha256'],resources,*roles,
                         dict(host=socket.gethostname(),cgroup=membership),time.time()+1200)
    spec.update(reverse_depth=2,moment_scope='full_register')
    spec['preparation']['teams'][0]['options'].update(factor=384*MIB,route=128*MIB)
    spec['measurement']['measurement']['workspace']=128*MIB
    if not live:
        spec['saved_state']=saved
    if performance:
        spec['performance_only']=True
    for team in (spec['forward'],spec['preparation']['teams'][0]):
        team.update(grid=[1,1],rank_order=[0])
    name='live' if live else ('benchmark' if performance else 'matched')
    write(out/(name+'-spec.json'),spec)
    return execute(spec,out/name,retained_bytes=65536+256*len(json.dumps(spec)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('view',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--cpus',required=True,nargs=3,type=int)
    parser.add_argument('--also-performance-control',action='store_true')
    parser.add_argument('--also-live-control',action='store_true')
    parser.add_argument('--reuse-fixture',type=Path,help='read a previous output made by this test')
    parser.add_argument('--fixture-cli',type=Path,help='reuse the fixture writer compiled from the same source view')
    parser.add_argument('--non-clifford',action='store_true',help='test generic gate angles with a costlier operator evolution')
    parser.add_argument('--grouped',action='store_true',help='use 3x3 auto-pairs and non-Clifford angles to test a reordered, grouped checkpoint')
    args = parser.parse_args()
    view, out = args.view.resolve(), args.output.resolve()
    if not set(args.cpus)<=os.sched_getaffinity(0):
        raise ValueError('test CPU IDs must be inside the allocation')
    physical = lambda c: tuple((Path(f'/sys/devices/system/cpu/cpu{c}/topology')/k).read_text().strip()
                               for k in ('physical_package_id','core_id'))
    if len({physical(c) for c in args.cpus})!=3:
        raise ValueError('pass three distinct physical CPUs')
    os.sched_setaffinity(0,{args.cpus[0]})
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_DYNAMIC='FALSE',OMP_PROC_BIND='FALSE')
    out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(view/'overlay'))
    sys.path.insert(0,str(view/'mpo_backward'))
    fixture=args.reuse_fixture.resolve() if args.reuse_fixture else out
    grid=(3,3) if args.grouped else (4,3)
    j,h=(J,H) if args.non_clifford or args.grouped else (-math.pi/(4*DT),math.pi/(2*DT))
    saved = (read(fixture/'source.json') if args.reuse_fixture else make_fixture(view,out,args.cpus[1],grid,j,h,
        args.fixture_cli.resolve() if args.fixture_cli else build_fixture_cli(view,out)))
    write(out/'source.json',saved)
    expected = exact_moments(*grid,j,h)
    rows = [json.loads(line) for line in (fixture/'ordinary/moments.jsonl').read_bytes().splitlines()]
    assert [r['step'] for r in rows]==list(range(5))
    for r in rows[1:]:
        for key in ('mz','mz2'):
            assert abs(r[key]-expected[r['step']][key])<TOL, (r['step'],key,r[key],expected[r['step']][key])
    result = workflow(view,out,saved,args.cpus)
    assert result['matched_time'] and result['source_step']==1 and result['stages']['forward_wall_seconds']==0
    coverage=result['coverage']
    n=grid[0]*grid[1]
    assert coverage['full_register'] and coverage['covered_singles_per_depth']==n
    assert coverage['covered_pairs_per_depth']==n*(n-1)//2 and coverage['depths']==[1,2]
    assert result['reverse_queries']==coverage['logical_queries']
    measured = result['moments']
    assert [r['target_step'] for r in measured]==[2,3]
    for r in measured:
        assert r['matched_time'] and r['physical_target_step']==r['target_step']
        assert r['source_step']==1
        for key in ('mz','mz2'):
            assert abs(r[key]-expected[r['target_step']][key])<TOL, (r['target_step'],key,r[key],expected[r['target_step']][key])
    if args.also_performance_control:
        perf = workflow(view,out,saved,args.cpus,performance=True)
        assert perf['matched_time'] is False and perf['moments']==[] and perf['physical_target_step'] is None
        assert all(r['physical_target_step'] is None for r in perf['performance_moments'])
    if args.also_live_control:
        live = workflow(view,out,saved,args.cpus,live=True)
        assert live['source_step']==2 and [r['target_step'] for r in live['moments']]==list(range(5))
        for row in live['moments']:
            assert row['matched_time'] and row['physical_target_step']==row['target_step']
            for key in ('mz','mz2'):
                assert abs(row[key]-rows[row['target_step']][key])<TOL
    summary=dict(status='PASS',source_step=1,checkpoint_sha256=saved['manifest_sha256'],
                 geometry=grid,bond=16,J=j,h=h,dt=DT,theta=THETA,full_register=True,reverse_queries=result['reverse_queries'],
                 ordinary=[{k:r[k] for k in ('step','mz','mz2')} for r in rows],exact=expected,
                 pp={r['target_step']:{k:r[k] for k in ('mz','mz2')} for r in measured},
                 live_control=args.also_live_control,performance_control=args.also_performance_control)
    write(out/'comparison.json',summary)
    print(json.dumps(summary))


if __name__=='__main__':
    main()

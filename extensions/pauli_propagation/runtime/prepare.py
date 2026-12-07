"""Prepare authenticated backward spin-factor MPOs; never read MPS payloads."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'mpo_backward'))
from queries import DEFAULT_DEPTHS, selected_queries, validate_depths
from scheduling import estimate


def write(path,value):
    path=Path(path)
    with path.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,separators=(',',':'),allow_nan=False)
        stream.write('\n')


def circuit_from_program(program):
    layers = circuit_layers(program)
    if any(layer!=layers[-1] for layer in layers):
        raise ValueError('nonstationary schedule requires explicit suffix execution')
    return layers[-1]


def circuit_layers(program):
    spec=program['spec']; rows=spec['grid']['rows']; columns=spec['grid']['columns']
    steps=spec['evolution']['steps']; layers=[]
    for step in range(steps):
        ops=[o for o in program['operations'] if o.get('step')==step and o['kind'] in ('rx','zz')]
        if not ops or ops[0]['kind']!='rx' or ops[-1]['kind']!='rx' or any(o['kind']!='zz' for o in ops[1:-1]):
            raise ValueError('expected one RX/commuting-ZZ/RX physical step')
        angles={o['angle'] for o in ops[1:-1]}
        edges=sorted(sorted(e) for o in ops[1:-1] for e in o['edges'])
        if len(angles)!=1 or len({tuple(sorted(e)) for e in edges})!=len(edges):
            raise ValueError('ambiguous ZZ layer')
        layers.append(dict(rows=rows,columns=columns,n=rows*columns,edges=edges,
                           rx_first_exponent=ops[0]['angle']/2,rx_last_exponent=ops[-1]['angle']/2,
                           zz_exponent=angles.pop()))
    if not layers:
        raise ValueError('program has no physical layers')
    return layers


def evolve_query(config, sites, depth, cutoff, workspace_bytes):
    if type(depth) is not int or depth<0:
        raise ValueError('invalid backward depth')
    return next(evolve_depths(config, [config]*depth, (depth,), sites, cutoff, workspace_bytes))


def evolve_depths(config, layers, depths, sites, cutoff, workspace_bytes):
    """Yield arrays borrowed until the next iteration, with cumulative evolution seconds."""
    from engine import MPO, pauli_rotation
    from model import reverse_step
    depths = validate_depths(depths)
    if max(depths) != len(layers):
        raise ValueError('physical suffix does not match maximum depth')
    if not math.isfinite(cutoff) or cutoff<=0:
        raise ValueError('invalid backward cutoff')
    if not sites or len(set(sites))!=len(sites) or any(type(s) is not int or not 0<=s<config['n'] for s in sites):
        raise ValueError('invalid Pauli support')
    labels=[0]*config['n']
    for s in sites:labels[s]=3
    op=MPO.product(labels,workspace_bytes=workspace_bytes,cutoff=cutoff)
    support = set(sites)
    reversed_layers = tuple(reversed(layers))
    previous = 0
    seconds = 0.
    for depth in depths:
        begin = time.perf_counter()
        for layer in reversed_layers[previous:depth]:
            first=pauli_rotation([1],layer['rx_first_exponent'])
            last=pauli_rotation([1],layer['rx_last_exponent'])
            zz=pauli_rotation([3,3],layer['zz_exponent'])
            support,_=reverse_step(op,support,layer,first,last,zz)
        seconds += time.perf_counter()-begin
        previous = depth
        record=dict(depth=depth,cutoff=cutoff,no_bond_cap=True,seconds=seconds,sites=list(sites),
                    spin_bonds=[1]+op.bonds()+[1],tensor_bytes=op.nbytes(),pauli_norm2=op.norm2(),stats=dict(op.stats))
        if not math.isfinite(record['pauli_norm2']) or abs(record['pauli_norm2']-1)>1e-10:
            raise ValueError('evolved Pauli norm outside diagnostic tolerance')
        yield op.a, record


def write_operator(directory, query, arrays, receipt):
    depth = receipt['depth']
    task_id = f"depth{depth}-{query['id']}"
    path = directory/(task_id+'.json')
    doc=dict(schema='sam.spin_pauli_mpo.v1',spins=[dict(left_dim=a.shape[0],right_dim=a.shape[2],
             coefficients=a.reshape(-1).tolist()) for a in arrays])
    write(path,doc)
    return dict(id=task_id,query_id=query['id'],depth=depth,path=path.name,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),preparation=receipt)


def reuse_prepared(destination, manifest_path, program_path, reference_directory,
                   reference_program_path, sites, *, depths=DEFAULT_DEPTHS):
    """Rebind immutable operators only after proving identical physical layers.

    State bond dimensions and the program's truncation policy may change; neither
    enters the Heisenberg operator. Keep the original preparation timings as
    historical provenance, never report them as new evolution work.
    """
    depths = validate_depths(depths)
    digest = lambda data: hashlib.sha256(data).hexdigest()
    state_raw = Path(manifest_path).read_bytes()
    state = json.loads(state_raw)
    program_raw = Path(program_path).read_bytes()
    reference = Path(reference_directory)
    pool_raw = (reference/'operators.json').read_bytes()
    pool = json.loads(pool_raw)
    prior_program_raw = Path(reference_program_path).read_bytes()
    if (not state['complete'] or type(state['state']['total_charge']) is not int or
            digest(program_raw) != state['provenance']['program_sha256'] or
            pool['schema'] != 'sam.mpo_measurement.operators.v1' or
            digest(prior_program_raw) != pool['program_sha256']):
        raise ValueError('operator reuse input provenance differs')
    circuit = circuit_from_program(json.loads(program_raw))
    if circuit != circuit_from_program(json.loads(prior_program_raw)):
        raise ValueError('operator reuse physical circuit differs')
    plan = selected_queries(circuit['rows'],circuit['columns'],sites,use_translation=True)
    by_id = {task['id']:task for task in pool['tasks']}
    if len(by_id) != len(pool['tasks']):
        raise ValueError('duplicate source operator task')
    source_depths = validate_depths(pool.get('depths', DEFAULT_DEPTHS))
    if not set(depths).issubset(source_depths):
        raise ValueError('requested depth absent from source operator manifest')
    tasks, blobs = [], {}
    for depth in depths:
        for query in plan['queries']:
            task_id = f"depth{depth}-{query['id']}"
            if task_id not in by_id:
                raise ValueError('requested source operator missing: '+task_id)
            original = by_id[task_id]
            name = task_id+'.json'
            if (original['path'] != name or original['depth'] != depth or
                    original['query_id'] != query['id'] or
                    original['preparation']['sites'] != query['sites'] or
                    original['preparation']['depth'] != depth):
                raise ValueError('source operator identity differs')
            raw = (reference/name).read_bytes()
            if digest(raw) != original['sha256']:
                raise ValueError('source operator SHA differs')
            task = dict(original)
            task['cost'] = estimate(state['bonds'],task['preparation']['spin_bonds'],circuit['rows'])
            tasks.append(task)
            blobs[name] = raw
    result = dict(schema='sam.mpo_measurement.operators.v1',plan=plan,circuit=circuit,
                  manifest_sha256=digest(state_raw),program_sha256=digest(program_raw),tasks=tasks,
                  reuse=dict(source_operator_manifest_sha256=digest(pool_raw),
                             source_manifest_sha256=pool['manifest_sha256'],
                             source_program_sha256=pool['program_sha256'],
                             physical_layers_identical=True,preparation_timings='historical source timings'))
    out = Path(destination)
    out.mkdir(parents=True,exist_ok=False)
    for name,raw in blobs.items():
        with (out/name).open('xb') as stream:stream.write(raw)
    if depths != DEFAULT_DEPTHS:
        result['depths'] = list(depths)
    write(out/'operators.json',result)
    return result


def prepare(destination,manifest_path,program_path,sites,*,depths=DEFAULT_DEPTHS):
    depths = validate_depths(depths)
    raw=Path(manifest_path).read_bytes();state=json.loads(raw)
    program_raw=Path(program_path).read_bytes();program=json.loads(program_raw)
    digest=lambda data:hashlib.sha256(data).hexdigest()
    if digest(program_raw)!=state['provenance']['program_sha256'] or not state['complete']:
        raise ValueError('saved state/program provenance mismatch')
    if type(state['state']['total_charge']) is not int:
        raise ValueError('translation orbit reuse requires definite state charge')
    cfg=circuit_from_program(program)
    plan=selected_queries(cfg['rows'],cfg['columns'],sites,use_translation=True)
    out=Path(destination);out.mkdir(parents=True,exist_ok=False)
    tasks=[]
    for depth in depths:
        for query in plan['queries']:
            arrays,receipt=evolve_query(cfg,query['sites'],depth,1e-13,4*2**30)
            task = write_operator(out,query,arrays,receipt)
            task['cost'] = estimate(state['bonds'],receipt['spin_bonds'],cfg['rows'])
            tasks.append(task)
    result=dict(schema='sam.mpo_measurement.operators.v1',plan=plan,circuit=cfg,
                manifest_sha256=digest(raw),program_sha256=digest(program_raw),tasks=tasks)
    if depths != DEFAULT_DEPTHS:
        result['depths'] = list(depths)
    write(out/'operators.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path);parser.add_argument('--manifest',required=True,type=Path)
    parser.add_argument('--program',required=True,type=Path)
    site_group=parser.add_mutually_exclusive_group()
    site_group.add_argument('--sites',type=int,nargs='+',default=[24,25,31])
    site_group.add_argument('--all-sites',action='store_true')
    parser.add_argument('--depths',type=int,nargs='+',default=DEFAULT_DEPTHS)
    args=parser.parse_args()
    doc=prepare(args.destination,args.manifest,args.program,None if args.all_sites else args.sites,depths=args.depths)
    print(json.dumps(dict(path=str(args.destination),tasks=len(doc['tasks']),sites=doc['plan']['sites'],
                         max_environment_gib=max(t['cost']['environment_bytes'] for t in doc['tasks'])/2**30)))

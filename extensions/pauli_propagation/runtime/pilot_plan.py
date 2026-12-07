"""Plan one fixed MPI team's memory and validate authenticated measurement evidence."""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

from queries import DEFAULT_DEPTHS, aggregate, selected_queries, validate_depths

MIB = 1 << 20
GIB = 1 << 30
INT_MAX = (1 << 31) - 1
MOMENTS = ('norm2', 'mz', 'mz2')
MANIFEST_INPUT_LIMIT = 8*MIB
PROGRAM_INPUT_LIMIT = 16*MIB


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(x):
    return type(x) is int and x > 0


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def max_matrix_bytes(rows, columns, tile, grid):
    """Largest actual block-cyclic local allocation, including empty-row LLD=1."""
    require(0 < rows <= INT_MAX and 0 < columns <= INT_MAX, 'matrix outside native LP64 range')

    def longest(n, p):
        cycles, tail = divmod(n, p*tile)
        return cycles*tile + min(tail, tile)

    return 16 * max(1, longest(rows, grid[0])) * longest(columns, grid[1])


def _state_geometry(state, matrix):
    rows, columns = (state['geometry'][k] for k in ('rows', 'columns'))
    phys = state['basis']['charge_sizes']
    bonds = state['bonds']
    require(len(phys) == rows and sum(phys) == 1 << rows and
            len(bonds) == columns+1 and len(state['sites']) == columns, 'invalid state geometry')
    require(all(len(b)==rows and all(type(x) is int and x>=0 for x in b) and sum(b)>0
                for b in bonds), 'invalid state charges')
    native, logical = 0, 0
    for column, site in enumerate(state['sites']):
        left, right = bonds[column:column+2]
        expected = {(a,k,(a+k)%rows) for a,l in enumerate(left) for k,p in enumerate(phys)
                    if l and p and right[(a+k)%rows]}
        require(len(site['blocks']) == len(expected), 'state block count differs')
        for block in site['blocks']:
            charges = tuple(block['charges'])
            require(charges in expected, 'duplicate/invalid state charge block')
            expected.remove(charges)
            a,k,b = charges
            l,p,r = block['dimensions']
            require([l,p,r] == [left[a],phys[k],right[b]] and block['global_shape']==[l*p,r],
                    'state block dimensions differ')
            native += matrix(l*p,r)
            logical += 16*l*p*r
    require(logical == state['payload_bytes'] == sum(s['payload_bytes'] for s in state['shards']),
            'state payload differs from block dimensions or shards')
    return rows, columns, phys, bonds, native


def _column_memory(matrix, left, right, physical, ds, panel):
    # The monotone maximum over each index can come from different charges.
    # This saves enumerating every simultaneous bra and ket and only increases the bound.
    l, r, p = max(left), max(right), max(physical)
    n, dl, dr = sum(physical), ds[0], ds[-1]
    w = min(panel, r)
    env = sum(matrix(a*d,b) for charges,d in ((left,dl),(right,dr))
              for a in charges for b in charges if a and b)
    baseline = 3*sum(matrix(a,a) for charges in (left,right) for a in charges if a)
    ket = matrix(l,p*r)
    x = matrix(l*dl,p*w)
    x_route = matrix(p,l*dl*w)
    y = matrix(n,l*dl*w)
    phases = [('ket_panel_route',x+x_route), ('forward_fourier',x_route+matrix(n,p)+y)]
    for a,b in zip(ds, ds[1:]):
        use = matrix(2*a,n//2*l*w)
        out = matrix(2*b,n//2*l*w)
        phases.append(('spin_route',y+use))
        phases.append(('spin_gemm',use+matrix(2*b,2*a)+out))
        y = out
    y_word = matrix(n,l*dr*w)
    projected = matrix(p,l*dr*w)
    projected_route = matrix(p*l,dr*w)
    bra = matrix(p*l,r)
    contribution = matrix(r,dr*w)
    contribution_route = matrix(r*dr,w)
    phases.extend([('word_route',y+y_word),
                   ('backward_fourier',y_word+matrix(p,n)+projected),
                   ('projected_route',y_word+projected+projected_route),
                   ('bra_gemm',y_word+projected_route+bra+contribution),
                   ('accumulate_route',y_word+bra+contribution+contribution_route)])
    name, peak = max(phases,key=lambda t:t[1])
    return dict(environment_bytes=env, baseline_bytes=baseline, ket_bytes=ket,
                panel_bytes=peak, peak_phase=name,
                logical_environment_bytes=16*(dl*sum(left)**2+dr*sum(right)**2))


def _work(state, ds, rows, panel, column_right_panels=None):
    """Eight real flops per complex MAC, using each actual charged GEMM shape."""
    n = 1 << rows
    flops = calls = total_panels = 0
    for c, site in enumerate(state['sites']):
        width = column_right_panels[c] if column_right_panels else panel
        bonds = ds[c*rows:(c+1)*rows+1]
        dl, dr = bonds[0], bonds[-1]
        spin_macs = 2*n*sum(a*b for a,b in zip(bonds,bonds[1:]))
        for qb,l in enumerate(state['bonds'][c]):
            if not l:
                continue
            bras = [b['dimensions'] for b in site['blocks'] if b['charges'][0]==qb]
            bra_macs = sum(p*l*dr*(n+r) for _,p,r in bras)
            for kb in site['blocks']:
                k,p,r = kb['dimensions']
                panels = (r+width-1)//width
                # Ket (one GEMM per physical coordinate), Fourier, spin factors, then
                # Fourier projection and conjugate bra for each admissible bra block.
                macs = l*dl*p*(k+n) + l*spin_macs + bra_macs
                flops += 8*r*macs
                calls += panels*(p+1+rows+2*len(bras))
                total_panels += panels
    return flops,calls,total_panels


def _operator(path, task, query, count):
    data = _read_restore_input(path, 64*MIB, 'operator')
    require(hashlib.sha256(data).hexdigest()==task['sha256'],
            'operator size or SHA-256 differs')
    doc = json.loads(data)
    prep = task['preparation']
    ds = prep['spin_bonds']
    require(doc['schema']=='sam.spin_pauli_mpo.v1' and len(doc['spins'])==count and
            len(ds)==count+1 and all(positive(d) for d in ds) and ds[0]==ds[-1]==1,
            'operator bond geometry differs')
    require(type(prep['depth']) is int and prep['depth']==task['depth'] and prep['sites']==query['sites'] and
            prep['cutoff']==1e-13 and prep['no_bond_cap'] is True and
            finite(prep['seconds']) and prep['seconds']>=0, 'operator preparation identity differs')
    doubles = 0
    for spin,a,b in zip(doc['spins'],ds,ds[1:]):
        values = spin['coefficients']
        require(spin['left_dim']==a and spin['right_dim']==b and len(values)==4*a*b and
                all(finite(x) for x in values), 'operator coefficients/bonds differ')
        doubles += len(values)
    return ds, len(data), 8*doubles


def _read_restore_input(path, maximum, label):
    with Path(path).open('rb') as stream:
        data = stream.read(maximum + 1)
    require(0 < len(data) <= maximum, f'saved {label} exceeds native input limit or is empty')
    return data


def _restore_metadata_budget(state, manifest_bytes, program_bytes, ranks):
    # Match the pinned ReadZnMatchedState budget: reserve parsed manifest and
    # program together, and separately admit the largest shard descriptor.
    shards = state['shards']
    require(shards and len(shards) == state['distribution']['communicator_size'] and
            all(positive(shard['bytes']) for shard in shards), 'saved shard metadata size differs')
    geometry = (256*max(len(shards), ranks) + 512*sum(len(site['blocks']) for site in state['sites']) +
                4096*(1 << state['geometry']['rows']))
    documents = 32*manifest_bytes + 128*program_bytes
    shard = geometry + 32*max(entry['bytes'] for entry in shards)
    return max(256*MIB, 2*MIB + max(documents, shard))


def recommend_column_panels(state, operator, base, grid, tile):
    """Suggest widths for underfilled left environments; caller must admit memory."""
    require(positive(base) and positive(tile) and len(grid)==2 and all(positive(x) for x in grid),
            'invalid column panel geometry')
    rows, columns, _, bonds, _ = _state_geometry(state, lambda m,n:16*m*n)
    require(len(operator['spins']) == rows*columns, 'column panel operator geometry differs')
    result=[]
    for c,site in enumerate(state['sites']):
        left=max(bonds[c])*operator['spins'][c*rows]['left_dim']
        owners=max(1,(left+tile-1)//tile)
        factor=max(1,(grid[0]+owners-1)//owners)
        largest=max(b['dimensions'][2] for b in site['blocks'])
        result.append(max(base,min(base*factor,((largest+tile-1)//tile)*tile)))
    return result


def plan_pilot(manifest_path, operator_manifest_path, *, program_path, nodes=4, ranks_per_node=8, threads=8,
               grid=(4,8), tile=32, right_panel=128, frame_elements=4096, io_frame_elements=65536,
               workspace_limit_bytes=256*MIB, node_memory_bytes=192*GIB, operator_root=None,
               quick_first=True, column_right_panels=None):
    """Return a JSON-serializable plan for frozen inputs and a uniform, disjoint query team."""
    require(all(positive(x) for x in (nodes,ranks_per_node,threads,tile,right_panel,frame_elements,
                                      workspace_limit_bytes,node_memory_bytes,io_frame_elements)),'invalid resource count')
    world = nodes*ranks_per_node
    require(threads*ranks_per_node<=128 and node_memory_bytes<=192*GIB,
            'pilot exceeds per-node CPU/memory budget')
    require(len(grid)==2 and all(positive(g) for g in grid) and math.prod(grid)==world,
            'grid differs from team size')
    route_bytes = frame_elements*(56+24*world)+28*world
    io_route_bytes = io_frame_elements*(56+24*world)+28*world
    require(route_bytes<=workspace_limit_bytes and 24*max(frame_elements,io_frame_elements)*world<=INT_MAX,
            'native route frame exceeds workspace/MPI limit')
    matrix = lambda r,c: max_matrix_bytes(r,c,tile,grid)
    state_data = _read_restore_input(manifest_path, MANIFEST_INPUT_LIMIT, 'manifest')
    state = json.loads(state_data)
    op_path = Path(operator_manifest_path)
    op_data = op_path.read_bytes()
    operators = json.loads(op_data)
    digest = hashlib.sha256(state_data).hexdigest()
    require(state['schema']=='sam.zn_mps.final_state.v1' and state['complete'] is True and
            operators['schema']=='sam.mpo_measurement.operators.v1' and
            operators['manifest_sha256']==digest and
            operators['program_sha256']==state['provenance']['program_sha256'], 'state/operator provenance differs')
    program_data = _read_restore_input(program_path, PROGRAM_INPUT_LIMIT, 'program')
    require(hashlib.sha256(program_data).hexdigest() == state['provenance']['program_sha256'],
            'saved program SHA-256 differs')
    rows, columns, phys, bonds, mps = _state_geometry(state,matrix)
    require(column_right_panels is None or isinstance(column_right_panels,(list,tuple)),
            'per-column right panels must be a sequence')
    widths = list(column_right_panels) if column_right_panels is not None else []
    require(not widths or (len(widths)==columns and all(positive(x) for x in widths)),
            'invalid per-column right panels')
    plan = operators['plan']
    require(plan==selected_queries(rows,columns,plan['sites'],use_translation=plan['use_translation']) and
            (not plan['use_translation'] or type(state['state']['total_charge']) is int),
            'operator query coverage or translation precondition differs')
    order = state['state']['physical_column_order']
    require(order==list(range(1,columns+1)), 'operator assumes natural physical column order')
    queries = {q['id']:q for q in plan['queries']}
    depths = validate_depths(operators.get('depths', DEFAULT_DEPTHS))
    expected = {f'depth{d}-{q}' for d in depths for q in queries}
    require(len(operators['tasks'])==len(expected) and {t['id'] for t in operators['tasks']}==expected,
            'missing, extra or duplicate operator')
    ready = {k:state['provenance'][k] for k in ('program_sha256','source_sha256','executable_sha256')}
    ready.update(manifest_sha256=digest, grid=list(grid), rank_count=world,
                 rank_order=list(reversed(range(world))), threads=threads,
                 tile=tile,right_panel=right_panel,frame_elements=frame_elements,rows=rows,columns=columns,
                 physical_column_order=order)
    if widths:
        ready['column_right_panels']=widths
    reference = {k:state['runtime_moments'][k] for k in MOMENTS}
    require(all(finite(x) for x in reference.values()) and reference['norm2']>0, 'invalid reference baseline')
    # Streamed baseline sizes against remaining ledger headroom. Reserve its entire workspace
    # ceiling even when estimating the MPO, whose route and GEMM do not overlap.
    metadata_budget = _restore_metadata_budget(state, len(state_data), len(program_data), world)
    workspace = max(2*GIB,workspace_limit_bytes+16*MIB,metadata_budget+16*io_frame_elements+io_route_bytes+16*MIB)
    tensor_metadata = 64*MIB
    host_reserve = 12*GIB
    tasks = []
    for t in operators['tasks']:
        d,q = t['depth'],t['query_id']
        require(type(d) is int and d in depths and q in queries and t['id']==f'depth{d}-{q}' and
                t['path']==t['id']+'.json', 'operator identity differs')
        local_path = op_path.parent/t['path']
        ds, json_bytes, coeff_bytes = _operator(local_path,t,queries[q],rows*columns)
        cols = [_column_memory(matrix,l,r,phys,ds[c*rows:(c+1)*rows+1],widths[c] if widths else right_panel)
                for c,(l,r) in enumerate(zip(bonds,bonds[1:]))]
        worst = max(range(columns),key=lambda c:sum(cols[c][k] for k in ('environment_bytes','ket_bytes','panel_bytes')))
        peak = cols[worst]
        scientific = sum(peak[k] for k in ('environment_bytes','ket_bytes','panel_bytes'))
        resident = mps+tensor_metadata+max(scientific,max(c['baseline_bytes'] for c in cols))
        # Vendor and C++ allocator reserves are physical budgeting allowances, not vendor RSS guarantees.
        math_buffers = 3*min(256*MIB,workspace_limit_bytes//3)
        external = (2*GIB+32*MIB*threads+math_buffers+metadata_budget+32*json_bytes+coeff_bytes)
        per_rank = resident+workspace+external
        per_node = ranks_per_node*per_rank+host_reserve
        require(per_node<=node_memory_bytes,
                f"{t['id']} exceeds node budget: {per_node/GIB:.3f} > {node_memory_bytes/GIB:.3f} GiB")
        work,calls,panels = _work(state,ds,rows,right_panel,widths)
        path = str(local_path.resolve())
        if operator_root is not None:
            dest = PurePosixPath(operator_root)
            require(dest.is_absolute(), 'remote operator root must be an absolute POSIX path')
            path = str(dest/t['path'])
        admission = dict(peak_column=worst, peak_phase=peak['peak_phase'],mps_bytes_rank_bound=mps,
                         environment_bytes_rank_bound=peak['environment_bytes'],ket_bytes_rank_bound=peak['ket_bytes'],
                         panel_bytes_rank_bound=peak['panel_bytes'],logical_environment_bytes=max(
                             c['logical_environment_bytes'] for c in cols),resident_bytes_rank_bound=resident,
                         workspace_ledger_bytes=workspace, external_reserve_bytes_rank=external,
                         node_allowance_bytes=per_node, node_headroom_bytes=node_memory_bytes-per_node,
                         max_spin_bond=max(ds),max_column_bond=max(ds[::rows]))
        tasks.append(dict(id=t['id'],query_id=q,depth=d,path=path,sha256=t['sha256'],work=work,
                          memory_bytes=nodes*per_node,contraction_panels=panels,gemm_requests=calls,
                          expectation_contract=dict(kind='hermitian_unit_norm',relative_tolerance=1e-10),
                          preparation_seconds=t['preparation']['seconds'],admission=admission))
    if quick_first and 2 in depths:
        # Select a cheaply matched single without changing its contraction work used for scheduling.
        quick = min((t for t in tasks if t['depth']==2 and queries[t['query_id']]['kind']=='Z'),
                    key=lambda t:(t['work'],t['id']))['query_id']
        for task in tasks:
            task['priority'] = {0:2,2:1}.get(task['depth'],0) if task['query_id']==quick else 0
    resident_cap = max(t['admission']['resident_bytes_rank_bound'] for t in tasks)
    # A shared config is valid even if maximum external reserve and maximum resident
    # prediction occur in different tasks, including allocator high-water retention.
    max_external = max(t['admission']['external_reserve_bytes_rank'] for t in tasks)
    frozen_node = ranks_per_node*(resident_cap+workspace+max_external)+host_reserve
    require(frozen_node<=node_memory_bytes, 'shared ledger exceeds node budget')
    result = dict(schema='sam.mpo_measurement.pilot_plan.v1',tasks=tasks,query_plan=plan,expected_ready=ready,
                operator_manifest_sha256=hashlib.sha256(op_data).hexdigest(),reference_moments=reference,
                payload_bytes=state['payload_bytes'],shards=len(state['shards']),nodes=nodes,
                ranks_per_node=ranks_per_node,team_memory_bytes=nodes*node_memory_bytes,
                ledger_bytes=[resident_cap,workspace,resident_cap+workspace],
                node_memory_bytes=node_memory_bytes,node_allowance_bytes=frozen_node,
                node_headroom_bytes=node_memory_bytes-frozen_node,host_reserve_bytes=host_reserve,
                metadata_budget_bytes=metadata_budget,workspace_limit_bytes=workspace_limit_bytes,
                io_frame_elements=io_frame_elements,io_route_workspace_bytes=io_route_bytes,
                query_route_minimum_bytes=route_bytes,cgroup_peak='NOT_VERIFIED')
    if depths != DEFAULT_DEPTHS:
        result['depths'] = list(depths)
    return result


def aggregate_pilot(plan, queue_result, team_evidence, *, expected_team_ids=None):
    """Combine terminal records after checking frozen task identities, ownership and every baseline."""
    scheduling = queue_result['scheduling']
    tasks = {t['id']:t for t in plan['tasks']}
    require(len(tasks)==len(plan['tasks']) and queue_result['status'] in ('PASS','QUEUE_COMPLETE') and
            scheduling['complete'] is True and scheduling['completed']==len(tasks) and
            scheduling['pending']==0 and not scheduling['active'], 'incomplete query queue')
    teams = set(scheduling['team_compute_seconds'])
    require(teams and teams==set(team_evidence) and
            (expected_team_ids is None or teams==set(expected_team_ids)), 'team evidence coverage differs')
    expected = plan['expected_ready']
    reference = plan['reference_moments']
    baselines = {}
    for name, e in team_evidence.items():
        ready, restore, baseline, complete = (e[k] for k in ('ready','restore','baseline','complete'))
        require(ready['status']=='READY' and ready['team_id']==name and
                all(ready.get(k)==v for k,v in expected.items()), 'ready identity differs')
        restore_keys = ('manifest_sha256','program_sha256','source_sha256','executable_sha256','rank_count')
        require(restore.get('team_id')==name and all(restore.get(k)==expected[k] for k in restore_keys) and
                finite(restore['seconds']) and restore['seconds']>=0, 'restore evidence differs')
        require(ready['baseline']==baseline and baseline['status']=='PASS' and
                finite(baseline['seconds']) and baseline['seconds']>=0 and
                all(finite(baseline[k]) and abs(baseline[k]-reference[k])<1e-10 for k in MOMENTS) and
                baseline['norm2']>0, 'baseline differs from saved moments')
        require(complete['status']=='COMPLETE' and complete['team_id']==name and
                type(complete['queries']) is int, 'native team incomplete')
        baselines[name] = baseline
    for k in MOMENTS:
        values = [b[k] for b in baselines.values()]
        require(max(values)-min(values)<1e-10, 'team baselines disagree')
    # The common contemporaneous baseline normalizes all depths on this state.
    norm = baselines[min(teams)]['norm2']
    sequence = {team:0 for team in teams}
    owned, active, done = {}, {}, {}
    for event in queue_result['history']:
        name, i = event['team'], event['id']
        require(name in teams and i in tasks, 'unknown task or team in scheduler history')
        if event['event']=='claimed':
            require(i not in owned and name not in active and event['work']==tasks[i]['work'],
                    'duplicate or mismatched task claim')
            owned[i] = (name,sequence[name])
            active[name] = i
            sequence[name] += 1
        else:
            require(event['event']=='finished' and active.get(name)==i and i not in done and
                    finite(event['seconds']) and event['seconds']>=0, 'invalid scheduler completion')
            done[i] = event['seconds']
            del active[name]
    require(not active and set(done)==set(tasks), 'scheduler completion coverage differs')
    for name in teams:
        require(team_evidence[name]['complete']['queries']==sequence[name], 'team completion count differs')
        total = sum(done[i] for i in done if owned[i][0]==name)
        recorded = scheduling['team_compute_seconds'][name]
        require(finite(recorded) and math.isclose(total,recorded,rel_tol=1e-12,abs_tol=1e-10),
                'team compute seconds differ from its completions')
    groups = {d:[] for d in validate_depths(plan.get('depths',DEFAULT_DEPTHS))}
    seen = set()
    for row in queue_result['records']:
        i = row['id']
        require(i in tasks and i not in seen, 'missing, extra or duplicate query result')
        t = tasks[i]
        name, seq = owned[i]
        require(row['team_id']==name and type(row['sequence']) is int and row['sequence']==seq and
                row['sha256']==t['sha256'] and row['seconds']==done[i] and row['status']=='PASS',
                'query result differs from frozen operator or assignment')
        value = row['value']
        require(len(value)==2 and all(finite(v) for v in value) and
                abs(value[0])<=norm*(1+1e-10), 'invalid/over-bound Pauli expectation')
        seen.add(i)
        groups[t['depth']].append(dict(id=t['query_id'],value=value,seconds=row['seconds'],status=row['status']))
    require(seen==set(tasks), 'incomplete measurement record coverage')
    depths = {str(d):aggregate(plan['query_plan'],rows,norm) for d,rows in groups.items()}
    if plan['query_plan']['full_register'] and '0' in depths:
        require(all(abs(depths['0'][k]-reference[k])<1e-10 for k in ('mz','mz2')),
                'full-register depth-zero moments differ from baseline')
    return dict(status='PASS',scope='scientific selected-site moment aggregation',depths=depths,
                reference_moments=reference,baselines=baselines,normalization_team=min(teams),
                manifest_sha256=expected['manifest_sha256'],operator_manifest_sha256=plan['operator_manifest_sha256'])

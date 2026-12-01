#!/usr/bin/env python3
"""Apply an offline ZN plan to an existing native configuration; never submit jobs."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integer(value):
    require(type(value) is int and 0 < value <= 2147483647, 'invalid positive launch integer')
    return value


def strict_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'duplicate JSON key: ' + key)
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('nonfinite JSON value: ' + value)
    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)


def prepare(plan, config, environment, program_bytes):
    require(plan['schema'] == 'sam.zn-resource-plan.v1', 'unsupported plan')
    require(config['schema'] == 'sam.zn_swap_run.v1', 'unsupported native config')
    require(all(isinstance(k, str) and isinstance(v, str) for k, v in environment.items()),
            'environment must map strings to strings')
    require(hashlib.sha256(program_bytes).hexdigest() == config['program_sha256'], 'program SHA differs')
    program = strict_json(program_bytes)
    require(program['schema'] == 'sam.swap_program.v1', 'unsupported program')
    lattice, spec, hw = plan['lattice'], program['spec'], plan['hardware']
    require(lattice['height'] == spec['grid']['rows'] == lattice['order'] and
            lattice['columns'] == spec['grid']['columns'], 'lattice/electric charge order differs')
    require(plan['chi'] == lattice['chi'] == spec['numerics']['chi_max'] and
            plan['physical_tolerance'] == spec['numerics']['trunc_tol'], 'chi or physical tolerance differs')
    require('routing' not in spec and all(len(b) == 1 for b in program['initial_layout']['columns']) and
            all(len(b) == 1 for p in spec.get('partitions', []) for b in p['columns']),
            'only the single-column route is modeled')
    n, r, t = (integer(plan[k]) for k in ('nodes', 'ranks_per_node', 'threads'))
    world = integer(n*r)
    require(n <= hw['max_nodes'] and r*t <= hw['cores_per_node'], 'launch exceeds resource budget')
    require(not hw.get('fixed_nodes') or n == hw['fixed_nodes'], 'fixed node count differs')
    grid = [integer(x) for x in plan['parent_grid']]
    require(len(grid) == 2 and math.prod(grid) == world, 'parent grid differs from world')
    sizes = [integer(x) for x in plan['group_sizes']]
    require(sum(sizes) == world and len(sizes) == min(lattice['order'], n) and
            all(s % r == 0 for s in sizes), 'whole-node group plan differs')
    require(len(plan['group_grids']) == len(sizes) and all(len(g) == 2 and
            math.prod(integer(x) for x in g) == s for g, s in zip(plan['group_grids'], sizes)),
            'group grids differ from rank budgets')
    require(config['rank_order'] == list(range(math.prod(config['grid']))),
            'noncanonical rank placement requires a separate layout-aware plan')
    # Preserve existing ledger ceilings. Reject a change in R if these ceilings
    # would overcommit the new node budget; never silently shrink runtime limits.
    total = config['total_budget_bytes']
    overhead = sum(config.get(k, d) for k, d in (
        ('provider_safety_bytes', 1 << 20), ('callback_budget_bytes', 64 << 20),
        ('input_metadata_budget_bytes', 2 << 30), ('export_io_buffer_bytes', 1 << 20),
        ('export_metadata_budget_bytes', (16 << 20) + (world*4096 if config.get('checkpoint') else 0))))
    require(type(total) is int and total > 0 and overhead >= 0 and
            r*(total+overhead) <= hw['memory_per_node_bytes']-hw['reserve_per_node_bytes'],
            'existing per-rank limits do not fit planned node memory; prepare an admitted config')
    require(environment.get('SAM_ZN_PARTIAL_SVD') == '1', 'existing job must enable randomized SVD')
    distance = float(environment.get('SAM_ZN_SVD_STATE_DISTANCE_TOL',
        '0.001' if environment.get('SAM_ZN_SVD_CUTOFF_MILLI') == '1' else '0.00001'))
    require(math.isfinite(distance) and distance == plan['state_distance_tolerance'], 'state distance differs')
    defaults = dict(early_exit=plan['chi'] >= 4096, compact_width=False, thin_direct=True, retry_prefix=False)
    for key, suffix in (('early_exit','EARLY_EXIT'), ('compact_width','COMPACT_WIDTH'),
                        ('thin_direct','THIN_DIRECT'), ('retry_prefix','RETRY_PREFIX')):
        setting = environment.get('SAM_ZN_SVD_'+suffix, str(int(defaults[key])))
        require(setting in ('0','1') and (setting == '1') == plan['effort'][key], 'initial effort differs: '+key)
    if plan['effort']['retry_prefix']:
        require(environment.get('SAM_ZN_SVD_BOUNDED_RETRY') == '1', 'prefix retry needs bounded retry')
    for key in ('SAM_ZN_PROJECTED_CORE_RANKS','SAM_ZN_PROJECTED_CORE_ROWS','SAM_ZN_PROJECTED_CORE_COLUMNS',
                'SAM_ZN_SVD_INITIAL_PREFIX','SAM_ZN_SVD_INITIAL_WIDTH','SAM_ZN_SVD_INITIAL_POWERS'):
        require(key not in environment, 'unmodeled explicit override: '+key)
    require(environment.get('SAM_ZN_SECTOR_BALANCE', 'legacy') == 'legacy' and
            'SAM_ZN_SECTOR_NODE_MAX_BYTES' not in environment,
            'completion overrides whole-node groups')
    cfg, env = copy.deepcopy(config), dict(environment)
    cfg.update(grid=grid, rank_order=list(range(world)), tile=integer(plan['tile']), threads=t)
    require(hw['profile'] in ('analytic','lingsheng-202611'), 'unknown hardware profile')
    env.update(SAM_ZN_RESOURCE_MODEL=hw['profile'], SAM_ZN_RESOURCE_THREADS=str(t),
        SAM_ZN_RESOURCE_RANKS_PER_NODE=str(r), SAM_ZN_SECTOR_GRID='auto',
        SAM_ZN_SECTOR_GROUPS=str(len(sizes)), SAM_ZN_SECTOR_NODE_RANKS=str(r),
        SAM_ZN_PROJECTED_CORE='auto' if hw.get('automatic_core', True) else 'owner',
        OMP_NUM_THREADS=str(t), OPENBLAS_NUM_THREADS=str(t), MKL_NUM_THREADS=str(t))
    return dict(schema='sam.zn-planned-launch.v1', config=cfg, environment=env,
        allocation=dict(nodes=n, ranks_per_node=r, ranks=world, threads=t, cpus_per_node=r*t),
        requirements=['node-contiguous MPI ranks', 'bind each rank to its distinct T-core mask',
            'verify actual provider threads and allocation before execution',
            'native program authentication and live memory admission remain mandatory'],
        output_contract='original parent grid/rank order or existing placement-direct split; no new factor interface')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan','config','environment','program','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    result = prepare(*(strict_json(getattr(args, name).read_bytes()) for name in ('plan','config','environment')),
                     args.program.read_bytes())
    # Exclusive creation prevents an accidental overwrite of a prepared run.
    with args.output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


if __name__ == '__main__':
    main()

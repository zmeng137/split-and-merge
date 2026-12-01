"""Fixed local resource adapter for the shared Torus planner and publication."""
import os

from sam_auto.io import command, read_json, require, sha256, write_json
from sam_auto import swap as shared
from . import resources


def deployment(resource):
    result = resources.deployment(resource)
    configured = os.environ.get('SAM_X86_WORKSPACE_BYTES', str(64 << 20))
    require(len(configured) <= 20 and configured.isascii() and configured.isdecimal(),
            'SAM_X86_WORKSPACE_BYTES must be positive uint64 decimal bytes')
    workspace = int(configured)
    require(0 < workspace < (1 << 64),
            'SAM_X86_WORKSPACE_BYTES must be positive uint64 decimal bytes')
    # Necessary bound only: the shared planner also admits tensors/factors and
    # redistribution buffers; runtime library workspace queries remain checked.
    require(workspace <= resource['job_memory_ceiling']//8,
            'SAM_X86_WORKSPACE_BYTES across eight ranks exceeds admitted node memory')
    # Qualified installation is checked before this function is reached.
    result['budget'].update(empty_tiles_qualified=True, workspace_guard_bytes=workspace)
    result['resident'] = dict(version=1, maximum_nodes=1, ranks_per_node=8, threads_per_rank=1,
        owner_ids=[], task_bindings=[], storage_bindings=[], stage_retentions=[],
        operation_reuse=True, shared_world=True)
    return result


def prepare(user, attempt, paths, resource):
    write_json(attempt/'job.json', user)
    write_json(attempt/'deployment.json', deployment(resource))
    argv = shared.planning_command(paths['circuit_binary'], attempt)
    write_json(attempt/'planning-command.json', dict(argv=argv))
    output = command(argv, env=resources.environment(), timeout=None)
    (attempt/'planning.log').write_text(output, encoding='utf-8')
    plan = read_json(attempt/'plan.json')
    shared.validate_plan(attempt, user, plan)
    resolved = plan['resources']
    require([resolved[k] for k in ('required_nodes', 'world_ranks', 'ranks_per_node', 'threads_per_rank')]
            == [1, 8, 8, 1], 'local Torus planner did not produce 1N/8R/1T')
    write_json(attempt/'allocation-summary.json', shared.allocation_summary(resolved,
        sha256(attempt/'plan.json'), sha256(attempt/'scientific-plan.json')))
    (attempt/'profile').mkdir()
    return ['job.json', 'deployment.json', 'planning-command.json', 'plan.json',
            'plan.json.job.json', 'allocation-summary.json']


def run(attempt, paths, launcher, env):
    import subprocess
    argv = launcher+[paths['circuit_binary'], 'run', '--plan', str(attempt/'plan.json'),
                    '--thread-api', 'openblas', '--performance-profile-root', str(attempt/'profile')]
    write_json(attempt/'runtime-command.json', dict(argv=argv))
    with (attempt/'calculation.log').open('x') as log:
        result = subprocess.run(argv, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    require(result.returncode == 0, 'calculation exited '+str(result.returncode)+'; inspect calculation.log')
    proof = read_json(paths['qualification_proof'])
    receipt = dict(source_commit=proof['source_commit'], binary_sha256=sha256(paths['circuit_binary']))
    completion = shared.validate_publication(paths['circuit_binary'], attempt, receipt,
                                             read_json(attempt/'plan.json')['resources'])
    write_json(attempt/'completion.json', completion)
    return 'Complete'

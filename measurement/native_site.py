"""Donau transport adapter; reuse the original SAM placement and payload checks."""
import json
import os
from pathlib import Path
import shutil
import sys

from sam_lingsheng.launcher import (EXPORT_NAMES, HMPI_PREFIX, HMPI_SHA256,
                                    parse_allocated_hosts, read_bounded, regular_file)
from sam_lingsheng.validation.bundle import sha256
from execution_overlay import run_step, write_new
from sam_lingsheng.validation.site_launch import assignments, PLACEMENT_POLICY
from sam_lingsheng.validation.allocated_hardware import validate_allocated_hardware
from sam_lingsheng.validation import node_selection


def find_drun():
    """Use PATH or a sibling of an actually installed scheduler command."""
    found = shutil.which('drun')
    if found:
        return str(Path(found).resolve())
    candidates = set()
    for command in ('dsub', 'dattach'):
        found = shutil.which(command)
        if not found:
            continue
        for folder in (Path(found).parent, Path(found).resolve().parent):
            candidate = folder / 'drun'
            if candidate.is_file() and os.access(candidate, os.X_OK):
                candidates.add(str(candidate.resolve()))
    if len(candidates) != 1:
        raise ValueError('drun unavailable or ambiguous inside allocation; no SSH fallback')
    return candidates.pop()


def require_step(attempt, name, argv, env):
    result = run_step(attempt, name, argv, None, env=env, cwd=attempt)
    if result['status'] != 'passed':
        raise RuntimeError(name + ' failed; inspect ' + str(attempt / (name + '.log')))


def ordered_allocation(document, count):
    """Use one Donau node order while retaining every CPU/replica field.

    The scheduler file is evidence, not an editable hostfile. HMPI receives a
    private sorted copy, matching its native daemon order and the rankfile.
    """
    hosts = sorted(parse_allocated_hosts(document, count))
    rows = {}
    for line in document.splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields = line.split()
        if (len(fields) < 3 or fields[0] in rows or
                not fields[1].isascii() or not fields[1].isdigit() or int(fields[1]) <= 0 or
                not fields[2].isascii() or not fields[2].isdigit() or int(fields[2]) <= 0):
            raise ValueError('invalid or duplicate Donau allocation row')
        rows[fields[0]] = line.strip()
    if set(rows) != set(hosts):
        raise ValueError('allocation rows differ from node set')
    return hosts, ''.join(rows[host] + '\n' for host in hosts)


def prepare(root, attempt, resources, inherited):
    """Collect current cgroup inventories and launch one qualified MPI world."""
    if not inherited.get('CCS_JOB_ID') or not inherited.get('CCS_ALLOC_FILE'):
        raise ValueError('requires a current Donau allocation')
    allocation = read_bounded(inherited['CCS_ALLOC_FILE'])
    hosts, ordered = ordered_allocation(allocation, resources['required_nodes'])
    selection = node_selection.from_environment(inherited)
    if selection is not None:
        node_selection.validate_hosts(selection, hosts)
    prefix = Path(HMPI_PREFIX).resolve()
    mpi = regular_file((prefix / 'bin/mpirun').resolve(), executable=True)
    if (inherited.get('OPAL_PREFIX') != str(prefix) or mpi.parent != prefix / 'bin'
            or sha256(mpi) != HMPI_SHA256):
        raise ValueError('HMPI differs from the pinned runtime installation')
    drun = find_drun()
    env = dict(inherited)
    for name in list(env):
        if name.startswith('OMPI_MCA_plm_rsh') or name.startswith('PROBE_SSH_'):
            del env[name]
    env['OMPI_MCA_plm'] = 'donau'
    env['OMPI_MCA_ras'] = 'donau'
    # Native HMPI also reads this historical variable for its drun executable.
    env['OMPI_MCA_plm_rsh_agent'] = drun
    env['OMPI_MCA_plm_donau_args'] = '-N %d' % len(hosts)
    env['PATH'] = str(Path(drun).parent) + ':' + env['PATH']
    for name in ('OMP_NUM_THREADS', 'BLAS_NUM_THREADS', 'KML_BLAS_NUM_THREADS',
                 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        env[name] = str(resources['threads_per_rank'])
    env.update(OMP_DYNAMIC='FALSE', OMP_PROC_BIND='close', OMP_PLACES='cores',
               OMP_MAX_ACTIVE_LEVELS='1', UCX_TLS='self,rc,sm',
               UCX_RC_VERBS_ROCE_LOCAL_SUBNET='y', UCX_UD_VERBS_ROCE_LOCAL_SUBNET='y')
    for name in ('KML_BLAS_USE_HBM', 'KML_BLAS_NOT_USE_HBM'):
        env.pop(name, None)
    (attempt / 'allocation.txt').write_text(allocation, encoding='utf-8')
    require_step(attempt, 'native-components', [str(prefix / 'bin/ompi_info'),
                 '--parsable', '--param', 'plm', 'donau', '--level', '9'], env)
    if 'mca:plm:donau:version:' not in (attempt / 'native-components.log').read_text():
        raise ValueError('native Donau component unavailable; no SSH fallback')
    require_step(attempt, 'native-ras-components', [str(prefix / 'bin/ompi_info'),
                 '--parsable', '--param', 'ras', 'donau', '--level', '9'], env)
    if 'mca:ras:donau:version:' not in (attempt / 'native-ras-components.log').read_text():
        raise ValueError('native Donau RAS component unavailable')
    inventory = attempt / 'inventory'
    inventory.mkdir()
    observations = {}
    for index, host in enumerate(hosts):
        require_step(attempt, 'inventory-%d' % index, [drun, '-nl', host, '-N', '1',
                     '-rpn', '1', sys.executable, '-B',
                     str(root / 'sam_lingsheng/validation/host_inventory.py'),
                     '--expected-host', host, '--output-dir', str(inventory)], env)
        observations[host] = json.loads(read_bounded(str(inventory / (host.split('.')[0] + '.json'))))
    hardware = validate_allocated_hardware(resources, hosts, observations)
    selected = assignments(resources, hosts, observations)
    if selection is not None:
        memory = node_selection.validate_memory(selection, hosts, resources, observations)
        write_new(attempt / 'memory-admission.json', memory)
    # Publish only after existing cgroup CPU, NUMA and live available-memory checks pass.
    write_new(attempt / 'allocated-hardware.json', hardware)
    lines = []
    for item in selected:
        cpus = item['cpu_ids']
        if cpus != list(range(cpus[0], cpus[-1] + 1)):
            raise ValueError('noncontiguous CPUs cannot use the qualified physical rankfile syntax')
        lines.append('rank %d=%s slot=%d-%d\n' % (item['world_rank'], item['host'], cpus[0], cpus[-1]))
    rankfile = attempt / 'rankfile'
    with rankfile.open('x', encoding='utf-8') as stream:
        stream.write(''.join(lines))
    hmpi_allocation = attempt / 'hmpi-allocation.txt'
    with hmpi_allocation.open('x', encoding='utf-8') as stream:
        stream.write(ordered)
    env['CCS_ALLOC_FILE'] = str(hmpi_allocation)
    write_new(attempt / 'native-launch-environment.json', {name: env[name] for name in (
        'OMPI_MCA_plm', 'OMPI_MCA_ras', 'OMPI_MCA_plm_rsh_agent',
        'OMPI_MCA_plm_donau_args', 'CCS_ALLOC_FILE')})
    write_new(attempt / 'placement.json', dict(schema='sam.lingsheng-validation-placement.v1',
        ccs_job_id=inherited['CCS_JOB_ID'], hosts=hosts, assignments=selected,
        rankfile_sha256=sha256(rankfile), hmpi_sha256=HMPI_SHA256,
        cpu_allowance_scope='collector_cgroup_only', native_component='donau',
        placement_policy=PLACEMENT_POLICY,
        drun=drun, drun_sha256=sha256(drun),
        ras_component='donau', allocation_path=inherited['CCS_ALLOC_FILE'],
        allocation_sha256=sha256(attempt / 'allocation.txt'),
        hmpi_allocation_path=str(hmpi_allocation), hmpi_allocation_sha256=sha256(hmpi_allocation),
        inventory_sha256={h: sha256(inventory / (h.split('.')[0] + '.json')) for h in hosts}))
    command = [str(mpi), '--prefix', str(prefix), '--mca', 'plm', 'donau',
               '--mca', 'ras', 'donau', '--mca', 'plm_rsh_agent', drun,
               '--mca', 'plm_base_verbose', '100', '--mca', 'plm_donau_args',
               env['OMPI_MCA_plm_donau_args'], '--mca', 'rmaps_rank_file_physical',
               'true', '--rankfile', str(rankfile)]
    for name in (*EXPORT_NAMES, 'UCX_TLS', 'UCX_RC_VERBS_ROCE_LOCAL_SUBNET',
                 'UCX_UD_VERBS_ROCE_LOCAL_SUBNET'):
        if name in env:
            command += ['-x', name]
    command += ['-n', str(resources['world_ranks'])]
    return command, env

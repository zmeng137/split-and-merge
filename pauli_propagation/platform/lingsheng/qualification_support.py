"""Run the bounded incremental build, MPI controls and independent small-state gates."""

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

# The independent numerical gate runs this entry with Python -I.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from build_incremental import (COMPILER, CPUS, DRUN, MIB, MPI, MPICXX, NATIVE, NODES, PRODUCT_SHA, RPN,
                               build, payload, pinned, read, require, save, sha, verify_toolchain)
from performance_rank_entry_ab import validate_allocation
from rank_entry import RC_SUBNET, UD_POLICY, check_bindings, host_identity


GIB = 1 << 30
TOL = 1e-10


def clean_environment():
    blocked = ('SAM_', 'OMP_', 'KML_', 'MKL_', 'BLAS_', 'OPENBLAS_', 'KMP_', 'GOMP_', 'UCX_', 'OMPI_')
    env = {k: v for k, v in os.environ.items() if not k.startswith(blocked) and
           k not in ('LD_PRELOAD', 'LD_AUDIT', 'PYTHONPATH', 'PYTHONHOME', 'PYTHONOPTIMIZE',
                     'MAKEFLAGS', 'MFLAGS', 'MAKEOVERRIDES', 'PHONY_TARGET')}
    require(env['OPAL_PREFIX'] == MPI, 'site initialization did not select the verified Huawei MPI')
    require(os.environ.get(RC_SUBNET) in (None, 'y'), 'unexpected inherited RoCE subnet policy')
    env.update(KML_BLAS_NOT_USE_HBM='1', KML_BLAS_THREAD_TYPE='OMP', **UD_POLICY)
    return env


def allocation(env):
    raw = Path(env['CCS_ALLOC_FILE']).read_bytes()
    shared = ROOT / 'allocation-original.txt'
    with shared.open('xb') as stream:
        stream.write(raw)
    proof = ROOT / 'exclusive-proof.json'
    deadline = time.monotonic() + 120
    while not proof.exists():
        require(time.monotonic() < deadline, 'login-side scheduler resource proof did not arrive')
        time.sleep(.25)
    rows = validate_allocation(read(proof), raw.decode('utf-8'), env['CCS_JOB_ID'], host_identity(), NODES, RPN, CPUS, MIB)
    folder = ROOT / 'topology'
    folder.mkdir()
    for host in rows:
        require(re.fullmatch(r'[A-Za-z0-9_.-]+', host), 'unexpected scheduler hostname')
        argv = [DRUN, '-N', '1', '-nn', '1', '-rpn', '1', '-nl', host,
                sys.executable, '-B', str(ROOT / 'rank_entry.py'), 'probe', str(ROOT)]
        save(folder / (host + '.command.json'), dict(command=argv))
        with (folder / (host + '.log')).open('xb') as log:
            subprocess.run(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=60, check=True)
    placement = {host: read(folder / (host + '.json')) for host in rows}
    save(ROOT / 'allocation.json', placement)
    require(shared.read_bytes() == raw, 'shared allocation snapshot changed')
    env['CCS_ALLOC_FILE'] = str(shared)
    return placement


def memory_summary(records, job):
    evidence = {}
    for host in sorted({r['host'] for r in records}):
        host_records = [r for r in records if r['host'] == host]
        observed = []
        for row in host_records:
            selected = {}
            for cgroup in row['cgroup_after']['records']:
                path, values = cgroup['path'], cgroup['values']
                basename = Path(path).name
                peak = values.get('memory.peak', values.get('memory.max_usage_in_bytes', ''))
                limit = values.get('memory.max', values.get('memory.limit_in_bytes', ''))
                if cgroup['job_named'] and re.search(r'(^|[-_])' + re.escape(job) + r'($|[-_.])', basename) and peak.isdigit() and limit.isdigit():
                    selected[path] = dict(peak=int(peak), limit=int(limit), values=values)
            observed.append(selected)
        shared_paths = set.intersection(*(set(row) for row in observed))
        groups = {}
        for path in sorted(shared_paths):
            groups[path] = dict(peak_bytes=max(row[path]['peak'] for row in observed),
                                limit_bytes=min(row[path]['limit'] for row in observed),
                                observations=[row[path]['values'] for row in observed])
        evidence[host] = dict(memory_status='OBSERVED_JOB_CGROUP' if groups else 'NOT_VERIFIED', groups=groups)
    status = 'OBSERVED_JOB_CGROUP' if evidence and all(data['groups'] for data in evidence.values()) else 'NOT_VERIFIED'
    return dict(memory_status=status, hosts=evidence, scope='cumulative job cgroup peak for each hostname and path')


def science_environment(helpers):
    qualified = read(Path(helpers) / 'science-base.json')
    values = {k: v for k, v in qualified.items() if k.startswith('SAM_')}
    values.update(SAM_ZN_SVD_STATE_DISTANCE_TOL='0.005', SAM_ZN_SVD_CLUSTER_GAP_MULTIPLIER='2',
                  SAM_ZN_SVD_BOUNDED_RETRY='1', SAM_ZN_SVD_THIN_DIRECT='1', SAM_ZN_PARTIAL_TRACE='1',
                  SAM_ZN_SVD_ORIENTATION='auto', SAM_ZN_SVD_EARLY_EXIT='0', SAM_ZN_SECTOR_GROUPS='3',
                  SAM_ZN_SECTOR_BALANCE='completion', SAM_ZN_SECTOR_GRID='cols:1',
                  SAM_ZN_SECTOR_NODE_MAX_BYTES=str(16 * GIB), SAM_ZN_MOMENT_REUSE='1')
    values.pop('SAM_ZN_SECTOR_NODE_RANKS', None)
    return values


def mpi_command(root, folder, allocation_path, binary, args, hosts, rpn, threads, env, *, allocation_rpn=RPN):
    require(hosts and len(hosts) == len(set(hosts)) and all(re.fullmatch(r'[A-Za-z0-9_.-]+', host) for host in hosts)
            and rpn > 0 and threads > 0 and allocation_rpn > 0, 'invalid MPI launch shape')
    oversubscribe = rpn > allocation_rpn
    if oversubscribe:
        place = read(allocation_path)
        require(all(h in place and place[h]['cpu_budget'] >= rpn * threads for h in hosts) and allocation_rpn == 1,
                'MPI ranks beyond scheduler slots require a single-slot allocation and verified CPU budget')
    save(folder / 'hosts.json', hosts)
    hosts_file = folder / 'hostfile'
    hosts_file.write_text(''.join(f'{host} slots={rpn} max_slots={rpn}\n' for host in hosts), encoding='ascii')
    argv = [MPI + '/bin/mpirun', '--prefix', MPI, '--mca', 'plm', 'donau', '--mca', 'ras', 'donau',
            '--mca', 'plm_donau_args', '-N ' + str(len(hosts)), '--mca', 'plm_rsh_agent', DRUN,
            '--hostfile', str(hosts_file), '--oversubscribe' if oversubscribe else '--nooversubscribe',
            '--map-by', f'ppr:{rpn}:node', '--rank-by', 'slot', '--bind-to', 'none',
            '-np', str(len(hosts) * rpn)]
    keys = {k for k in env if k.startswith(('SAM_', 'OMP_', 'KML_', 'UCX_'))}
    keys |= {'CCS_JOB_ID', 'CCS_ALLOC_FILE', 'PATH', 'LD_LIBRARY_PATH', 'OPAL_PREFIX'}
    require(keys <= env.keys(), 'MPI launch environment incomplete')
    argv.extend(item for key in sorted(keys) for item in ('-x', key))
    pinned(binary['path'], binary['sha256'])
    argv += [sys.executable, '-B', str(root / 'rank_entry.py'), 'rank', str(allocation_path), sha(allocation_path),
             str(folder), str(rpn), str(threads), binary['path'], *map(str, args)]
    return argv, sorted(keys)


def build_startup_control(auth, env):
    source = ROOT / 'mpi_startup_control.cc'
    pinned(source, auth['files'][source.name])
    libraries = verify_toolchain(auth, env)
    binary = ROOT / 'mpi-startup-control.out'
    argv = [MPICXX, '-std=c++17', '-O3', '-fno-fast-math', '-ffp-contract=off', '-Wall', '-Wextra',
            '-Wpedantic', '-Werror', '-fopenmp', str(source), '-o', str(binary)]
    identity = dict(source_sha256=sha(source), compiler_sha256=sha(COMPILER), wrapper_sha256=sha(MPICXX), command=argv)
    save(ROOT / 'mpi-startup-command.json', identity)
    with (ROOT / 'mpi-startup-build.log').open('xb') as log:
        subprocess.run(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=90, check=True)
    ldd = subprocess.check_output(['ldd', str(binary)], env=env, text=True)
    (ROOT / 'mpi-startup-ldd.log').write_text(ldd, encoding='utf-8')
    paths = {Path(path).resolve() for path in re.findall(r'(/[^\s()]+)', ldd)}
    libmpi = libraries['libmpi.so.40']
    require('not found' not in ldd and Path(libmpi['path']).resolve() in paths, 'startup diagnostic MPI runtime differs')
    result = dict(identity, path=str(binary), sha256=sha(binary), libmpi=libmpi, ldd_sha256=sha(ROOT / 'mpi-startup-ldd.log'))
    save(ROOT / 'mpi-startup-build.json', result)
    return result


class Qualification:
    def __init__(self, auth, env, placement, products):
        self.auth, self.env, self.placement, self.products = auth, env, placement, products
        self.bin = dict(products['binaries'])
        self.rows = []
        self.science = science_environment(auth['helpers'])

    def run(self, name, target, args, nodes, rpn, threads, marker=None, negative=False, extra=None, timeout=300):
        folder = ROOT / 'runs' / name
        folder.mkdir(parents=True)
        hosts = [host_identity()] if nodes == 1 else list(self.placement)
        actual = dict(self.env, **(extra or {}))
        binary = self.bin[target]
        argv, keys = mpi_command(ROOT, folder, ROOT / 'allocation.json', binary, args, hosts, rpn, threads, actual)
        receipt = dict(name=name, command=argv, nodes=hosts, rpn=rpn, threads=threads, executable_sha256=binary['sha256'],
                       environment={key: actual[key] for key in sorted(keys)}, expected_failure=negative)
        save(folder / 'command.json', receipt)
        save(ROOT / 'progress.json', dict(status='RUNNING', phase=name, completed=[row['name'] for row in self.rows]))
        start = time.monotonic()
        try:
            with (folder / 'native.log').open('xb') as log:
                completed = subprocess.run(argv, cwd=ROOT, env=actual, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired:
            save(folder / 'exit.json', dict(receipt, returncode=None, timed_out=True, seconds=time.monotonic() - start,
                                          log_sha256=sha(folder / 'native.log')))
            raise
        code = completed.returncode
        receipt.update(returncode=code, seconds=time.monotonic() - start, log_sha256=sha(folder / 'native.log'))
        save(folder / 'exit.json', receipt)
        job = actual['CCS_JOB_ID']
        preflight = [read(path) for path in folder.glob('preflight-*.json')]
        check_bindings(preflight, hosts, job, rpn, threads)
        native = [read(path) for path in folder.glob('rank-*.json')]
        if not negative:
            require(code == 0, 'native MPI launch failed: ' + name)
            check_bindings(native, hosts, job, rpn, threads)
            require(all(row['returncode'] == 0 and row['thread_binding']['samples'] > 0 and
                        not row['thread_binding']['off_mask_cpus'] and row['threads'] == threads for row in native),
                    'native rank exit or actual CPU evidence incomplete: ' + name)
        else:
            require(code != 0 and marker, 'negative control unexpectedly succeeded: ' + name)
        if marker:
            require(marker in (folder / 'native.log').read_text(encoding='utf-8', errors='replace'),
                    'missing native success/failure marker: ' + name)
        memory = memory_summary(native, job) if len(native) == nodes * rpn else dict(memory_status='NOT_VERIFIED', hosts={})
        receipt.update(memory=memory, status='EXPECTED_REJECTION' if negative else 'PASS')
        self.rows.append(receipt)
        save(ROOT / 'runs.json', self.rows)
        return receipt

    def startup_control(self):
        name = 'mpi-startup-r8t4'
        self.bin['mpi-startup-control'] = build_startup_control(self.auth, self.env)
        self.run(name, 'mpi-startup-control', [], 2, 4, 4, marker='MPI_STARTUP stage=after-finalize', timeout=90)
        log = (ROOT / 'runs' / name / 'native.log').read_text(encoding='utf-8', errors='replace')
        expected = {(stage, str(rank)) for label in ('init', 'allreduce', 'finalize')
                    for stage in ('before-' + label, 'after-' + label) for rank in range(8)}
        observed = re.findall(r'^MPI_STARTUP stage=([a-z-]+) rank=(\d+)$', log, re.M)
        require(len(observed) == len(expected) and set(observed) == expected,
                'MPI startup and collective boundary coverage incomplete')

    def native_controls(self):
        shapes = [(1, 3, 1, 3, 1), (1, 6, 1, 3, 2), (2, 4, 4, 4, 2), (2, 8, 4, 4, 4)]
        for arm in ('baseline', 'candidate'):
            for nodes, rpn, threads, rows, cols in shapes:
                target = arm + '-controls'
                name = f'{target}-r{nodes * rpn}t{threads}'
                self.run(name, target, [rows, cols, threads], nodes, rpn, threads,
                         marker='NATIVE_CANONICAL_CONTROLS_PASS', timeout=180)
                if arm == 'candidate' and nodes * rpn == 16 and threads == 4:
                    log = (ROOT / 'runs' / name / 'native.log').read_text(encoding='utf-8', errors='replace')
                    require('NATIVE_STREAMED_ROUTE_MAPPING_PASS' in log, 'large streamed mapping/NaN control missing')
        self.run('regression-controls-r6t2', 'regression-controls', [3, 2, 2], 1, 6, 2,
                 marker='NATIVE_CONTROLS PASS', timeout=180)

    def fresh_trajectories(self):
        for name in ('auto', 'single'):
            folder = ROOT / ('small-' + name)
            folder.mkdir()
            program = ROOT / (name + '.program.json')
            config = dict(schema='sam.zn_swap_run.v1', program_path=str(program), program_sha256=sha(program),
                          output_root=str(folder / 'output'), grid=[3, 2], rank_order=list(range(6)), threads=2, tile=32,
                          tensor_budget_bytes=GIB, workspace_budget_bytes=GIB, total_budget_bytes=2 * GIB,
                          factor_workspace_limit_bytes=GIB, frame_elements=65536, reflection_partners=False,
                          input_metadata_budget_bytes=32 << 20, callback_budget_bytes=64 << 20,
                          source_commit=candidate_commit(self.auth), source_sha256=self.products['source_manifest_sha256'],
                          measurement_max_team_ranks=4)
            save(folder / 'config.json', config)
            self.run('small-' + name, 'product', ['zn-swap-run', '--config', folder / 'config.json'],
                     1, 6, 2, extra=self.science)


def candidate_commit(auth):
    return auth['source_parent_commit'] + '+overlay-' + auth['source_tree'][:12]


def journal(file):
    return [json.loads(line) for line in file.read_text(encoding='utf-8').splitlines()]


def saved_config(auth, name, folder, rpn=4):
    saved = auth['saved_states'][name]
    state = Path(saved['remote_state_root'])
    manifest = state / 'manifest.json'
    pinned(manifest, saved['saved_manifest_sha256'])
    prov = read(manifest)['provenance']
    program = ROOT / (name + '.program.json')
    require(prov['program_sha256'] == sha(program) and prov['executable_sha256'] == PRODUCT_SHA and
            prov['source_sha256'] == auth['donor_pins'][str(NATIVE / 'candidate-source-manifest.json')],
            'saved small fixture failed its native9 identity')
    return dict(checkpoint=str(state), program=str(program), manifest_sha256=saved['saved_manifest_sha256'],
                program_sha256=sha(program), source_sha256=prov['source_sha256'], executable_sha256=PRODUCT_SHA,
                result_directory=str(folder), grid=[4, rpn // 2], threads=4, tile=32, ledger_bytes=[GIB, GIB, 2 * GIB],
                frame_elements=65536, factor_workspace_limit_bytes=GIB, metadata_budget_bytes=32 << 20,
                io_frame_elements=4096)


def verify_bench(folder, ranks, expected_center):
    results = []
    for rank in range(ranks):
        rows = journal(folder / f'measurement-rank-{rank}.jsonl')
        require(sum(row['stage'] == 'recovered' for row in rows) == 1, 'ABBA did not recover exactly once')
        arms = [row for row in rows if row['stage'] == 'result']
        require([row['arm'] for row in arms] == ['1-general', '2-canonical', '3-canonical', '4-general'] and
                all(row['status'] == 'PASS' and row['saved_center'] == expected_center and all(
                    0 <= error <= TOL for error in row['relative_norm2_absolute_mz_absolute_mz2_errors']) for row in arms),
                'same-state A/B measurement did not pass: ' + str(rank))
        results.append(arms)
    return dict(ranks=ranks, canonical_center=expected_center, results_rank0=results[0])


def verify_route_mapping_bench(folder, ranks, center, manifest_sha256, *, all_streamed=False):
    require(ranks > 0, 'empty mapping ABBA')
    flags = (False, True, True, False)
    names = ['1-ordered', '2-parallel', '3-parallel', '4-ordered']
    counts = ('path', 'physical_terms', 'batches', 'last_batch_terms', 'worker_ranks', 'local_gemm_calls',
              'distributed_gemm_calls', 'member_gemm_calls', 'route_counts_calls', 'route_payload_calls',
              'route_agreement_calls', 'route_wire_sent_bytes', 'route_wire_received_bytes', 'environment_reductions',
              'result_reductions', 'environment_reused', 'environment_route_passes',
              'environment_route_wire_sent_bytes', 'environment_route_wire_received_bytes', 'reduction_payload_bytes')
    timings = ('local_gemm_seconds', 'route_seconds', 'pack_seconds', 'reduction_seconds',
               'environment_transfer_seconds', 'route_communication_seconds', 'route_pack_seconds',
               'route_mapping_seconds', 'route_send_pack_seconds', 'route_receive_apply_seconds')
    moments = ('norm2', 'mz', 'mz2')
    max_authority = max_recovery = 0.
    wall, local_compute = [0.] * 4, [0.] * 4
    per_site, rank0_arms, stream_sites = [], [], []

    for rank in range(ranks):
        rows = journal(folder / f'measurement-rank-{rank}.jsonl')
        restored = [row for row in rows if row['stage'] == 'recovered']
        require(len(restored) == 1 and restored[0]['identity']['manifest_sha256'] == manifest_sha256,
                'mapping ABBA does not use the same single authenticated restore')
        authority, recovery = (restored[0][key] for key in ('authority_seconds', 'recovery_seconds'))
        require(all(math.isfinite(t) and t > 0 for t in (authority, recovery)), 'invalid mapping restore timing')
        max_authority, max_recovery = max(max_authority, authority), max(max_recovery, recovery)
        arms = [row for row in rows if row['stage'] == 'result']
        require([row['arm'] for row in rows if row['stage'] == 'arm_begin'] == names == [row['arm'] for row in arms],
                'mapping ABBA arm sequence differs')
        for arm, flag, index in zip(arms, flags, range(len(flags))):
            require(arm['status'] == 'PASS' and arm['compare'] == 'route_mapping' and arm['canonical_prefix'] is True and
                    arm['parallel_route_mapping'] is flag and arm['saved_center'] == center,
                    'mapping ABBA must hold canonical prefix and switch only mapping policy')
            reference = arm['reference']
            require(reference['norm2'] > 0 and reference == arms[0]['reference'] and
                    all(math.isfinite(arm[key]) and math.isfinite(reference[key]) and
                        abs(arm[key] - reference[key]) <= TOL * (reference['norm2'] if key == 'norm2' else 1)
                        for key in moments) and len(arm['relative_norm2_absolute_mz_absolute_mz2_errors']) == 3 and
                    all(0 <= error <= TOL for error in arm['relative_norm2_absolute_mz_absolute_mz2_errors']),
                    'mapping ABBA differs from authenticated NORM/Mz/Mz²')
            require(all(math.isfinite(arm[key]) and arm[key] > 0 for key in ('measurement_compute_seconds',
                    'maximum_measurement_compute_seconds', 'wall_seconds_includes_journal')), 'invalid mapping measurement timing')
            wall[index] = max(wall[index], arm['wall_seconds_includes_journal'])
            local_compute[index] = max(local_compute[index], arm['measurement_compute_seconds'])
        if rank == 0:
            rank0_arms = arms
        else:
            require(all(arm['maximum_measurement_compute_seconds'] == rank0['maximum_measurement_compute_seconds']
                        for arm, rank0 in zip(arms, rank0_arms)), 'mapping ABBA maximum compute timing differs across ranks')
        sites = [row for row in rows if row['stage'] == 'column_end']
        width = len(sites) // len(flags)
        require(0 <= center < width and [row['column'] for row in sites] == list(range(width)) * 4,
                'incomplete mapping ABBA per-column coverage')
        local_streamed = [index for index in range(width) if sites[index]['statistics']['path'] == 'streamed']
        require(local_streamed and (not all_streamed or len(local_streamed) == width),
                'mapping ABBA did not exercise the streamed route')
        if rank == 0:
            stream_sites = local_streamed
            per_site = [[{} for index in range(width)] for flag in flags]
        require(local_streamed == stream_sites and len(per_site[0]) == width, 'mapping route differs across ranks')
        for index, row in enumerate(sites):
            arm, site = divmod(index, width)
            stats, baseline = row['statistics'], sites[site]['statistics']
            streamed = site in stream_sites
            requested = site < center
            used = requested and stats['path'] in ('compact', 'streamed')
            require(stats['canonical_prefix_requested'] is requested and stats['canonical_prefix_used'] is used and
                    (not streamed or stats['parallel_route_mapping'] is flags[arm]), 'mapping policy or canonical route differs')
            require(all(stats[key] == baseline[key] for key in counts), 'mapping ABBA traffic or call counts changed')
            require(stats['path'] not in ('compact', 'streamed') or
                    stats['local_gemm_calls'] == stats['physical_terms'] * (4 if used else 6), 'mapping ABBA GEMM counts differ')
            aggregate = per_site[arm][site]
            common = {key: stats[key] for key in ('path', 'physical_terms', 'worker_ranks', 'local_gemm_calls',
                                                 'distributed_gemm_calls')}
            require(rank == 0 or all(aggregate[key] == value for key, value in common.items()),
                    'mapping ABBA route and GEMM counters disagree across ranks')
            aggregate.update(common, canonical_requested=requested, canonical_used=used,
                             parallel_route_mapping=stats['parallel_route_mapping'])
            for key in timings:
                value = stats[key]
                require(math.isfinite(value) and value >= 0, 'invalid mapping timing: ' + key)
                aggregate[key] = max(aggregate.get(key, 0.), value)
    compute = [row['maximum_measurement_compute_seconds'] for row in rank0_arms]
    require(compute == local_compute, 'mapping ABBA maximum compute differs from measured member times')
    return dict(status='PASS', compare='route_mapping', ranks=ranks, canonical_center=center, arm_names=names,
                parallel_flags=list(flags), streamed_columns=stream_sites, all_rank_calls_and_traffic_equal=True,
                saved_manifest_sha256=manifest_sha256, authority_max_seconds=max_authority, restore_max_seconds=max_recovery,
                compute_max_seconds_by_arm=compute, wall_max_seconds_by_arm=wall,
                maximum_member_stage_seconds_by_arm_and_site=per_site,
                abba_compute_speedup=(compute[0] + compute[3]) / (compute[1] + compute[2]),
                results_rank0=rank0_arms, export_performed=False)


def small_route_mapping(qualification):
    name = 'saved-single-route-mapping'
    folder = ROOT / name
    output = folder / 'output'
    output.mkdir(parents=True)
    cfg = saved_config(qualification.auth, 'single', output)
    cfg.update(compare='route_mapping', compact_limit_bytes=0, streamed_limit_bytes=64 << 20)
    config = folder / 'config.json'
    save(config, cfg)
    stage = qualification.run(name, 'candidate-bench', [config], 2, 4, 4, extra=qualification.science)
    center = qualification.auth['saved_states']['single']['saved_state']['center']
    result = verify_route_mapping_bench(output, 8, center, cfg['manifest_sha256'], all_streamed=True)
    save(ROOT / 'route-mapping-independent.json', dict(result, executable_sha256=stage['executable_sha256'],
                                                       source_manifest_sha256=qualification.products['source_manifest_sha256']))


def output_team_benchmarks(qualification):
    from team_bench_validation import verify_team_bench
    results = {}
    for kind, bound in [('single', 4), ('auto', 4), ('synthetic', 3), ('synthetic', 4)]:
        name = f'output-teams-{kind}-{bound}'
        folder = ROOT / name
        output = folder / 'output'
        output.mkdir(parents=True)
        synthetic = kind == 'synthetic'
        if synthetic:
            cfg = dict(result_directory=str(output), grid=[4, 2], threads=4, tile=32,
                       ledger_bytes=[GIB, GIB, 2 * GIB],
                       synthetic=dict(rows=1, dense_product=True,
                                      bonds_by_charge=[[1], [1175], [1168], [1163], [1]]))
            center = 0
        else:
            cfg = saved_config(qualification.auth, kind, output)
            center = qualification.auth['saved_states'][kind]['saved_state']['center']
        cfg.update(compare='output_teams', arms=[1, bound, bound, 1], canonical_prefix=not synthetic,
                   parallel_route_mapping=True, compact_limit_bytes=0, streamed_limit_bytes=512 << 20,
                   reuse_environment=True)
        config = folder / 'config.json'
        save(config, cfg)
        stage = qualification.run(name, 'candidate-bench', [config], 2, 4, 4,
                                  extra=qualification.science, timeout=300)
        checked = verify_team_bench(output, 8, bound, synthetic=synthetic,
                                   manifest_sha256=cfg.get('manifest_sha256'), center=center,
                                   require_teams=synthetic)
        results[name] = dict(checked, executable_sha256=stage['executable_sha256'])
    save(ROOT / 'output-teams-independent.json', dict(status='PASS', cases=results,
         source_manifest_sha256=qualification.products['source_manifest_sha256'],
         scope='Matched small saved states and representative-sector dense product sweeps; not full chi8192 performance'))


def verify_probe(folder, ranks, saved):
    first, stop = saved['first_operation'], saved['second_split_stop_operation']
    results = []
    for rank in range(ranks):
        rows = journal(folder / f'probe-rank-{rank}.jsonl')
        operations = [row['operation'] for row in rows if row['stage'] == 'operation']
        cuts = [row['operation'] for row in rows if row['stage'] == 'split']
        end = rows[-1]
        require(operations == list(range(first, stop + 1)) and cuts == saved['new_split_operations'][:2] and
                end['stage'] == 'result' and end['status'] == 'PROBE_COMPLETED' and end['complete_second_step'] is False and
                end['first_operation'] == first and end['last_operation'] == stop and
                len(end['splits']) == 2, 'bounded probe coverage differs at rank ' + str(rank))
        require(all(math.isfinite(end[key]) and end[key] >= 0 for key in (
            'restore_seconds', 'evolution_seconds_includes_cleanup', 'sum_operation_max_seconds')) and
            end['peak_rank_ledger_bytes'] > 0, 'bounded probe timing or memory evidence invalid')
        for index, cut in enumerate(end['splits']):
            near_split(cut, results[0]['splits'][index] if results else cut)
        results.append(end)
    return dict(ranks=ranks, begin=first, stop=stop, split_rows=results[0]['splits'])


def saved_trajectories(qualification):
    rows = {}
    for name in ('auto', 'single'):
        saved = qualification.auth['saved_states'][name]
        rows[name] = {}
        for arm, target, rpn in [('abba', 'candidate-bench', 4), ('probe', 'resume-rank-probe', 4),
                                 ('restored', 'resume-state-control', 4)]:
            folder = ROOT / f'saved-{name}-{arm}'
            folder.mkdir()
            output = folder / 'output'
            output.mkdir()
            cfg = saved_config(qualification.auth, name, output, rpn)
            marker = None
            if arm == 'probe':
                cfg.update(probe_splits=2, expected_stop_operation=saved['second_split_stop_operation'])
            if arm == 'restored':
                cfg.update(expected_final_step=saved['target_steps'], candidate=dict(
                    source_commit=candidate_commit(qualification.auth),
                    source_sha256=qualification.products['source_manifest_sha256'],
                    executable_sha256=qualification.bin[target]['sha256']))
                marker = 'NATIVE_RESUME_STATE_CONTROL_PASS'
            config = folder / 'config.json'
            save(config, cfg)
            qualification.run(f'saved-{name}-{arm}', target, [config], 2, rpn, 4,
                              marker=marker, extra=qualification.science, timeout=300)
            if arm == 'abba':
                rows[name][arm] = verify_bench(output, 2 * rpn, saved['saved_state']['center'])
            elif arm == 'probe':
                rows[name][arm] = verify_probe(output, 2 * rpn, saved)
            else:
                rows[name][arm] = dict(acceptance_sha256=sha(output / 'acceptance.json'))
    save(ROOT / 'saved-results.json', rows)
    negatives = [('wrong-manifest-sha', 'manifest_sha256', 'development input SHA-256 differs'),
                 ('wrong-program-sha', 'program_sha256', 'development input SHA-256 differs'),
                 ('wrong-source-sha', 'source_sha256', 'saved artifact differs from pinned source provenance'),
                 ('rank-output-conflict', None, 'probe output directory absent or already used')]
    for negative, pin, marker in negatives:
        folder = ROOT / negative
        output = folder / 'output'
        output.mkdir(parents=True)
        cfg = saved_config(qualification.auth, 'auto', output)
        cfg.update(grid=[3, 1], threads=1, probe_splits=2,
                   expected_stop_operation=qualification.auth['saved_states']['auto']['second_split_stop_operation'])
        if pin is not None:
            cfg[pin] = '0' * 64
        else:
            (output / 'probe-rank-1.jsonl').touch(exist_ok=False)
        config = folder / 'config.json'
        save(config, cfg)
        qualification.run(negative, 'resume-rank-probe', [config], 1, 3, 1, marker=marker, negative=True,
                          extra=qualification.science, timeout=90)
        require(not any(row.get('status') == 'PROBE_COMPLETED' for p in output.glob('probe-rank-*.jsonl')
                        for row in journal(p)), 'rejected probe published a false result')


def near_split(left, right):
    require(left['operation'] == right['operation'] and
            left['retained_by_charge'] == right['retained_by_charge'] and
            left['retained_rank'] == right['retained_rank'] and
            left['tolerance_satisfied'] and right['tolerance_satisfied'], 'retained charge split differs')
    for key in ('total_weight', 'kept_weight', 'relative_discarded_weight'):
        a, b = float(left[key]), float(right[key])
        require(math.isfinite(a) and math.isfinite(b) and abs(a - b) <= TOL * max(1, abs(b)), 'split weights differ: ' + key)


def independent_restored(auth):
    sys.path.insert(0, auth['helpers'])
    import numpy as np
    from read_native_zn_state import NativeZnState, exact_trotter
    from verify_states import vector_error

    recorded, verified = read(ROOT / 'saved-results.json'), {}
    for name in ('auto', 'single'):
        saved = auth['saved_states'][name]
        path = ROOT / f'saved-{name}-restored' / 'output'
        pinned(path / 'acceptance.json', recorded[name]['restored']['acceptance_sha256'])
        receipt = read(path / 'acceptance.json')
        program = path / 'program.json'
        pinned(program, receipt['program_sha256'])
        spec = read(program)['spec']
        steps = spec['evolution']['steps']
        require(receipt['status'] == 'PASS' and steps == receipt['completed_steps'] == saved['target_steps'] and
                receipt['first_operation'] == saved['first_operation'] and
                receipt['last_operation'] == saved['target_operation_count'] - 1 and
                [row['operation'] for row in receipt['splits']] == saved['new_split_operations'] and
                [row['operation'] for row in receipt['direct_splits']] == saved['new_split_operations'],
                'restored complete run does not match the reviewed next-step schedule')
        for a, b in zip(receipt['splits'], receipt['direct_splits']):
            near_split(a, b)
        for a, b in zip(recorded[name]['probe']['split_rows'], receipt['splits']):
            near_split(a, b)
        ref = exact_trotter(spec, steps, max_qubits=15)
        qubits = spec['grid']['rows'] * spec['grid']['columns']
        z = np.array([(qubits - 2 * bin(i).count('1')) / qubits for i in range(1 << qubits)])
        probability = np.abs(ref) ** 2
        norm = float(probability.sum())
        expected = dict(norm2=norm, mz=float(probability @ z / norm), mz2=float(probability @ (z * z) / norm))
        comparisons = []
        for arm, manifest_key, moment_key in [('final-state', 'final_manifest_sha256', 'runtime_moments'),
                ('direct-final-state', 'direct_final_manifest_sha256', 'direct_runtime_moments')]:
            manifest = path / arm / 'manifest.json'
            pinned(manifest, receipt[manifest_key])
            _, actual = NativeZnState(manifest).contract(reconstruct=True, max_qubits=15)
            distance = vector_error(actual, ref)
            require(math.isfinite(distance) and 0 <= distance <= TOL, 'external dense state differs: ' + name)
            errors = {key: abs(float(receipt[moment_key][key]) - value) for key, value in expected.items()}
            require(all(0 <= value <= TOL for value in errors.values()), 'external dense moments differ: ' + name)
            comparisons.append(dict(arm=arm, state_distance=distance, moment_errors=errors))
        verified[name] = dict(status='PASS', completed_steps=steps, comparisons=comparisons)
    save(ROOT / 'restored-independent.json', dict(status='PASS', cases=verified))


def run_oracles(auth, env):
    oasis = read(ROOT / 'oracle-runtime.json')
    for name, digest in oasis['files'].items():
        pinned(name, digest)
    settings = dict(env, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', OMP_DYNAMIC='FALSE')
    for case, script, args in [('small-independent', 'verify_combined_small.py', [str(ROOT)]),
                               ('restored-independent', 'qualification_run.py', ['--verify-restored'])]:
        command = [oasis['python'], '-I', '-B', str(ROOT / script), *args]
        save(ROOT / (case + '-command.json'), dict(command=command, python_sha256=sha(oasis['python'])))
        with (ROOT / (case + '.log')).open('xb') as log:
            subprocess.run(command, env=settings, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=300, check=True)
        require(read(ROOT / (case + '.json'))['status'] == 'PASS', 'independent oracle receipt missing: ' + case)


def main(digest):
    auth = payload(ROOT, digest)
    require(str(ROOT) == auth['remote'], 'running outside staged attempt')
    job = os.environ['CCS_JOB_ID']
    with (ROOT / 'qualification-started.json').open('x', encoding='utf-8') as stream:
        json.dump(dict(job=job, authority_sha256=digest, started=time.time()), stream)
    env = clean_environment()
    save(ROOT / 'progress.json', dict(status='RUNNING', phase='allocation', job=job))
    place = allocation(env)
    save(ROOT / 'progress.json', dict(status='RUNNING', phase='build', job=job))
    os.environ.clear()
    os.environ.update(env)
    if 'reuse_build' in auth:
        reuse = auth['reuse_build']
        prior = Path(reuse['root'])
        require(prior.parent == ROOT.parent and prior != ROOT, 'invalid prior build attempt')
        previous = payload(prior, reuse['authority_sha256'])
        pinned(prior / 'build.json', reuse['build_sha256'])
        products = read(prior / 'build.json')
        require(products['status'] == 'BUILT' and previous['candidate'] == auth['candidate'] and
                previous['test_targets'] == auth['test_targets'] and
                previous['source_tree'] == auth['source_tree'], 'prior build source or target differs')
        for target in auth['test_targets'].values():
            require(previous['files'][target['source']] == auth['files'][target['source']],
                    'development target source changed since compiled build')
        for name in ('native_fixture.h', 'saved_state_authority.h', 'native_team_controls.inc'):
            require(previous['files'][name] == auth['files'][name], 'compiled development header changed')
        pinned(prior / 'candidate-source-manifest.json', products['source_manifest_sha256'])
        for name, pin in auth['candidate'].items():
            pinned(prior / 'installation' / name, pin)
        for binary in products['binaries'].values():
            pinned(binary['path'], binary['sha256'])
        save(ROOT / 'build.json', products)
        save(ROOT / 'build-reuse.json', dict(status='VERIFIED_REUSE', **reuse,
             source_manifest_sha256=products['source_manifest_sha256']))
    else:
        products = build(ROOT, auth, env, place)
    qualification = Qualification(auth, env, place, products)
    if 'recut-controls' in auth['test_targets']:
        qualification.science['SAM_ZN_MERGE_CUT_STREAMING'] = '1'
        qualification.science['SAM_ZN_MERGE_CUT_HANDOFF'] = '1'
    save(ROOT / 'progress.json', dict(status='RUNNING', phase='MPI startup diagnostic build', job=job))
    qualification.startup_control()
    if 'recut-controls' in auth['test_targets']:
        from recut_qualification import native_controls as recut_native_controls
        recut_native_controls(qualification)
    qualification.native_controls()
    qualification.fresh_trajectories()
    saved_trajectories(qualification)
    small_route_mapping(qualification)
    output_team_benchmarks(qualification)
    save(ROOT / 'progress.json', dict(status='RUNNING', phase='independent numerical checks', job=job))
    run_oracles(auth, env)
    recut_evidence = {}
    if 'recut-controls' in auth['test_targets']:
        from recut_qualification import paired_trajectories
        paired_trajectories(qualification)
        recut_evidence['recut_independent_sha256'] = sha(ROOT / 'recut-independent.json')
    memory = {row['name']: row['memory'] for row in qualification.rows if not row['expected_failure']}
    save(ROOT / 'result.json', dict(status='PASS', job=job, authority_sha256=digest, product=products['binaries']['product'],
         build_sha256=sha(ROOT / 'build.json'), runs_sha256=sha(ROOT / 'runs.json'),
         small_oracle_sha256=sha(ROOT / 'small-independent.json'), restored_oracle_sha256=sha(ROOT / 'restored-independent.json'),
         route_mapping_sha256=sha(ROOT / 'route-mapping-independent.json'),
         output_teams_sha256=sha(ROOT / 'output-teams-independent.json'),
         memory_status='OBSERVED_JOB_CGROUP' if all(row['memory_status'] == 'OBSERVED_JOB_CGROUP' for row in memory.values())
                       else 'NOT_VERIFIED', memory=memory, **recut_evidence))
    save(ROOT / 'progress.json', dict(status='PASS', phase='complete', job=job))


if __name__ == '__main__':
    if sys.argv[1:] == ['--verify-restored']:
        independent_restored(payload(ROOT))
    else:
        require(len(sys.argv) == 2, 'expected frozen authority SHA-256')
        try:
            main(sys.argv[1])
        except BaseException as err:
            save(ROOT / ('qualification-failure-' + str(time.time_ns()) + '.json'),
                 dict(status='FAILED', job=os.environ.get('CCS_JOB_ID'), error=repr(err)))
            raise

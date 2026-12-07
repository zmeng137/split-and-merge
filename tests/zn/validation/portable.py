#!/usr/bin/env python3
"""Run the independent portable ZN controls against this checkout in parallel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

CONTROLS = (
    'validation/resource_plan_test.cc',
    'validation/resource_core_policy_test.cc',
    'validation/projected_width_limits_test.cc',
    'validation/resource_evidence_test.cc',
    'validation/physical_certificate_route_test.cc',
    'validation/residual_probe_math_test.cc',
    'validation/core_route_workspace_test.cc',

    'validation/input_route_budget_test.cc',
    'validation/local_threaded_scan_test.cc',
    'validation/local_route_threading_coordinates_test.cc',
    'validation/layout_handoff_eligibility_test.cc',
    'validation/layout_handoff_coordinates_test.cc',
    'kernel/bounded_retry_policy_test.cc',
    'sector/row_cache_layout_test.cc',
    'sector/sector_grid_plan_test.cc',
    'sector/sector_completion_plan_test.cc',
    'sector/sector_completion_policy_test.cc',
    'sector/svd_orientation_policy_test.cc',
    'sector/wide_completion_plan_test.cc',
    'sector/sector_session_plan_test.cc',
    'sector/truncation_tolerance_test.cc',
    'boundary/certificate_policy_test.cc',
    'center/coordinates_test.cc',
    'center/oracle_test.cc',
    'cutoff/distance_policy_test.cc',
    'cutoff/certificate_controls.cc',
    'cutoff/cluster_gap_test.cc',
    'cutoff/retry_double_test.cc',
    'measurement/thin_policy_test.cc',
    'measurement/empty_sector_test.cc',
    'chi_pilot/prefix_roundoff_test.cc',
    'chi_pilot/boundary_accumulation_test.cc',
    'validation/moment_kernel_test.cc',
    'validation/moment_team_plan_test.cc',
)
CONTROL_FLAGS = {
    'cutoff/distance_policy_test.cc': ('-DSAM_TEST_DISTANCE_POLICY',),
    'cutoff/certificate_controls.cc': ('-DSAM_TEST_CLUSTER_CERTIFICATE',),
    'cutoff/cluster_gap_test.cc': ('-DSAM_TEST_CLUSTER_GAP',),
    'measurement/thin_policy_test.cc': ('-DSAM_THIN_POLICY_CANDIDATE',),
    'chi_pilot/boundary_accumulation_test.cc': ('-fopenmp',),
}
DEPENDENCIES = {
    'validation/core_route_workspace_test.cc': ('linalg/memory_budget.cc',),
    'validation/local_route_threading_coordinates_test.cc': (
        'symmetry/zn_tensor_layout.cc', 'symmetry/zn_column_basis.cc'),
    'validation/layout_handoff_coordinates_test.cc': (
        'symmetry/zn_tensor_layout.cc', 'symmetry/zn_column_basis.cc'),
    'center/coordinates_test.cc': (
        'symmetry/zn_tensor_layout.cc', 'symmetry/zn_column_basis.cc'),
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cxx', default=os.environ.get('CXX', 'c++'))
    parser.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    root = Path(__file__).resolve().parents[3]
    include = root / 'src/sam'
    tools = Path(__file__).resolve().parents[1]  # tests/zn
    flags = ['-std=c++17', '-O2', '-UNDEBUG', '-fno-fast-math', '-ffp-contract=off',
             '-Wall', '-Wextra', '-Wpedantic', '-Werror', '-ffunction-sections',
             '-fdata-sections', '-I' + str(include),
             '-isystem', str(include.parent / 'third_party')]
    with tempfile.TemporaryDirectory(prefix='sam-zn-controls-') as directory:
        def one(name):
            target = Path(directory) / Path(name).stem
            sources = [str(tools / name),
                       *[str(include / path) for path in DEPENDENCIES.get(name, ())]]
            subprocess.run([*shlex.split(args.cxx), *flags, *CONTROL_FLAGS.get(name, ()), *sources,
                            '-Wl,--gc-sections', '-o', str(target)], check=True)
            result = subprocess.run([str(target)], check=True, text=True, capture_output=True)
            return name, result.stdout
        with ThreadPoolExecutor(max_workers=min(args.jobs, len(CONTROLS))) as workers:
            for name, output in workers.map(one, CONTROLS):
                print(name + ': ' + output.strip(), flush=True)
    print(f'PASS: {len(CONTROLS)} portable ZN controls; temporary executables removed')

if __name__ == '__main__':
    main()

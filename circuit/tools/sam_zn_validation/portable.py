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
    'sam_zn_validation/resource_plan_test.cc',
    'sam_zn_validation/resource_core_policy_test.cc',
    'sam_zn_validation/projected_width_limits_test.cc',
    'sam_zn_validation/resource_evidence_test.cc',
    'sam_zn_validation/physical_certificate_route_test.cc',
    'sam_zn_validation/residual_probe_math_test.cc',
    'sam_zn_validation/core_route_workspace_test.cc',

    'sam_zn_validation/input_route_budget_test.cc',
    'sam_zn_validation/local_threaded_scan_test.cc',
    'sam_zn_validation/local_route_threading_coordinates_test.cc',
    'sam_zn_validation/layout_handoff_eligibility_test.cc',
    'sam_zn_validation/layout_handoff_coordinates_test.cc',
    'sam_z7_kernel_bench/bounded_retry_policy_test.cc',
    'sam_z7_sector_bench/row_cache_layout_test.cc',
    'sam_z7_sector_bench/sector_grid_plan_test.cc',
    'sam_z7_sector_bench/sector_completion_plan_test.cc',
    'sam_z7_sector_bench/sector_completion_policy_test.cc',
    'sam_z7_sector_bench/svd_orientation_policy_test.cc',
    'sam_z7_sector_bench/wide_completion_plan_test.cc',
    'sam_z7_sector_bench/sector_session_plan_test.cc',
    'sam_z7_sector_bench/truncation_tolerance_test.cc',
    'sam_zn_boundary_bench/certificate_policy_test.cc',
    'sam_zn_center_bench/coordinates_test.cc',
    'sam_zn_center_bench/oracle_test.cc',
    'sam_cutoff_repair/distance_policy_test.cc',
    'sam_cutoff_repair/certificate_controls.cc',
    'sam_cutoff_repair/cluster_gap_test.cc',
    'sam_cutoff_repair/retry_double_test.cc',
    'sam_measurement_adaptive/thin_policy_test.cc',
    'sam_measurement_adaptive/empty_sector_test.cc',
    'sam_chi_pilot/prefix_roundoff_test.cc',
    'sam_chi_pilot/boundary_accumulation_test.cc',
    'sam_zn_validation/moment_kernel_test.cc',
    'sam_zn_validation/moment_team_plan_test.cc',
)
CONTROL_FLAGS = {
    'sam_cutoff_repair/distance_policy_test.cc': ('-DSAM_TEST_DISTANCE_POLICY',),
    'sam_cutoff_repair/certificate_controls.cc': ('-DSAM_TEST_CLUSTER_CERTIFICATE',),
    'sam_cutoff_repair/cluster_gap_test.cc': ('-DSAM_TEST_CLUSTER_GAP',),
    'sam_measurement_adaptive/thin_policy_test.cc': ('-DSAM_THIN_POLICY_CANDIDATE',),
    'sam_chi_pilot/boundary_accumulation_test.cc': ('-fopenmp',),
}
DEPENDENCIES = {
    'sam_zn_validation/core_route_workspace_test.cc': ('local/memory_budget.cc',),
    'sam_zn_validation/local_route_threading_coordinates_test.cc': (
        'symmetry/zn_tensor_layout.cc', 'symmetry/zn_column_basis.cc'),
    'sam_zn_validation/layout_handoff_coordinates_test.cc': (
        'symmetry/zn_tensor_layout.cc', 'symmetry/zn_column_basis.cc'),
    'sam_zn_center_bench/coordinates_test.cc': (
        'symmetry/zn_tensor_layout.cc', 'symmetry/zn_column_basis.cc'),
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cxx', default=os.environ.get('CXX', 'c++'))
    parser.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    root = Path(__file__).resolve().parents[2]
    # circuit/sam is a partial overlay; shared headers live in common/sam.
    # An assembled source_tree.py view instead has its complete tree in sam/.
    common = root.parent / 'common/sam'
    include = common if common.is_dir() else root / 'sam'
    tools = Path(__file__).resolve().parents[1]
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

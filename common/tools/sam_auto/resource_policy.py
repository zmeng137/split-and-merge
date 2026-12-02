"""Provisional resource choices shared by execution and native memory planning.

Update these choices together with planner validation after new measurements.
The 128-node evidence boundary is not an allocation limit.
"""
import copy

SELECTED_120K_CORE = dict(
    upper_shape_size=126993, nodes=32, ranks=128, threads=32,
    process_rows=8, process_cols=16, tile=128,
    provenance='candidate:svd128-from-job1705896-120000;SAM-121600-performance-unverified')


def selected_binary_core_profiles(profiles):
    """Apply the approved v19.1 choice after binary-grid normalization."""
    result = copy.deepcopy(profiles)
    targets = [p for p in result if p['upper_shape_size'] == SELECTED_120K_CORE['upper_shape_size']]
    if len(targets) != 1:
        raise ValueError('selected 120k SVD profile is absent or ambiguous')
    targets[0].update(SELECTED_120K_CORE)
    return result


def qualification_record(policy):
    """Describe evidence separately from the policy consumed by the planner."""
    return dict(
        schema='sam.resource-policy-qualification.v1', revision='v19.2',
        status='PROVISIONAL', sam_chi3800_performance='NOT_VERIFIED',
        runtime_memory='NOT_VERIFIED', configurations_above_128_nodes='NOT_TESTED',
        validated_for_all_configurations_up_to_128_nodes=False,
        evidence_boundary_is_allocation_limit=False,
        benchmark=dict(job='1705896', matrix_rows=120000, matrix_cols=120000,
                       svd_seconds=4037.36, nodes=32, ranks=128, threads=32,
                       source='retained benchmark evidence; not a SAM timing'),
        configured_target_core=copy.deepcopy([p for p in policy.get('svd_core_profiles', [])
            if p['upper_shape_size'] == SELECTED_120K_CORE['upper_shape_size']]),
        memory_planning='same deployment policy passed to native C++ planner; retain admission guards')

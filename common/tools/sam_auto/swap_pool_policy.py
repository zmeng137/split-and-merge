"""Historical SVD references for the opt-in torus operation pool.

Source: reports/svd-performance-summary-20261010/summary-data.json.
Times describe their recorded matrices only; rectangular QR/LQ and other
shapes use these configurations as unmeasured references.
"""
import copy


def measured_svd_references():
    rows = [
        (8192, 4096, 8192, 4, 8, 16, 2, 4, 19.822553402, 'job1487121:4096x8192:PASS'),
        (40000, 40000, 40000, 4, 32, 16, 4, 8, 731.811995705, '40000:N4R32T16:PASS'),
        (40000, 40000, 40000, 4, 16, 32, 4, 4, 854.097244905, '40000-original-1605-2.png:N4R16T32:PASS'),
        (80000, 80000, 80000, 16, 128, 16, 8, 16, 1799.898447473, 'job1630819:PASS:SUCCEEDED'),
        # User-approved reference band; the recorded time still describes only
        # the 120000-square SVD. QR/LQ/other shapes through 150000 are unmeasured.
        (150000, 120000, 120000, 32, 128, 32, 8, 16, 4037.355650618, 'job1705896:scientific-PASS:scheduler-FAILED:unmeasured-extension-through150000'),
        (160000, 160000, 160000, 64, 256, 32, 16, 16, 5213.028830271, 'job1630820:PASS:SUCCEEDED'),
    ]
    return [dict(upper_shape_size=upper, measured_m=m, measured_n=n, measured_k=0,
                 nodes=nodes, ranks=ranks, threads=threads, process_rows=pr,
                 process_cols=pc, measured_seconds=seconds, tile=128,
                 provenance='saved-svd-20261010:'+source)
            for upper,m,n,nodes,ranks,threads,pr,pc,seconds,source in rows]


def apply_swap_operation_pool(policy):
    """Keep site capacity/science controls, select recorded reference geometry."""
    result = copy.deepcopy(policy)
    result['profile_id'] += ':swap-operation-pool-v1'
    result['resident'].update(operation_reuse=True, independent_residency=True,
                              operation_pool=True)
    # The tiny existing deployment floor remains explicitly unmeasured.
    tiny = dict(upper_shape_size=2048, nodes=1, ranks=4, threads=16,
                process_rows=2, process_cols=2,
                provenance='unmeasured-tiny-deployment-floor')
    result['svd_profiles'] = [tiny, *measured_svd_references()]
    result['gemm_profiles'] = [copy.deepcopy(tiny), dict(upper_shape_size=1000000,
        nodes=4, ranks=16, threads=32, process_rows=4, process_cols=4,
        provenance='unmeasured-gemm-deployment:40000-svd-N4R16T32-reference')]
    result.pop('svd_core_profiles', None)
    # C++ defaults to square-only-v1 and omits that default on serialization.
    # Keep exact deployment equality by emitting the same canonical form.
    result.pop('svd_core_profile_metric', None)
    result['svd_factor_policy'] = 'rectangular-area-v1'
    return result

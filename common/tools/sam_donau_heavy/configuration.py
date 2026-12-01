"""The requested 54-active-site, twenty-cycle Donau performance run."""

HEADROOM = 0.05
NODE_DDR_BYTES = 537945309184  # Minimum CPU-bearing NUMA DDR in retained inventory.


def job(attempt, layers=20):
    """Paths are bound to one new attempt before the C++ planner freezes input."""
    if type(layers) is not int or not 1 <= layers <= 20:
        raise ValueError("heavy54 layers must be an integer from 1 through 20")
    return {
        "schema": "sam.job.v2",
        "job_id": "heavy54-chi1500-layer" + str(layers),
        "experiment": {
            "schema": "sam.experiment.v1",
            "mode": "alternating_grid_rcs",
            "geometry": {"tall_column_height": 5, "width": 12},
            "cycles": layers,
            "pattern_sequence": ("ABCD" * 5)[:layers],
            "random": {"master_seed": 1234, "circuit_instance": 0,
                       "generator_version": "splitmix64-counter-v1"},
            "one_site_gate_set": "google_sqrt_xyw_v1",
            "two_site_gate": {"kind": "fsim", "theta": 1.2, "phi": 0.4},
            "numerics": {"chi_max": 1500, "trunc_tol": 1e-13},
            "resources": {"mode": "auto"},
        },
        "partition_program": {
            "schema": "sam.partition_program.v1", "unit": "columns",
            "candidate_layouts": [
                {"layout_id": "P", "group_sizes": [5, 2, 5]},
                {"layout_id": "Q", "group_sizes": [4, 2, 2, 4]},
            ],
            "selection": "min-regroup-count",
        },
        "execution": {
            "checkpoint_root": str(attempt / "checkpoints"),
            "platform_validation": str(attempt / "context" / "context.json"),
            "performance_profile": {"enabled": True},
            "mps_output": "final",
            "scheduler_allocation_limit_bytes": deployment()["budget"]["node_memory_bytes"],
            "retention": {"kind": "tolerance-with-cap",
                          "maximum_bond_dimension": 1500,
                          "truncation_tolerance": 1e-13},
        },
        "measurement": {"enabled": False},
        "output": {"root": str(attempt / "result")},
    }


def deployment(node_ddr_bytes=NODE_DDR_BYTES):
    """Conservative admission profile; current allocation and workspace are checked.

    N4/R32/T16 is a bounded first heavy-run policy, not a measured optimum.
    SVD and GEMM groups retain concurrency. MPS owners and any extra storage
    nodes are derived by the production planner from actual paired shapes.
    """
    if type(node_ddr_bytes) is not int or node_ddr_bytes <= 0:
        raise ValueError("node DDR capacity must be positive integral bytes")
    # Donau requests integral GiB per replica. Plan only the allocation that
    # can actually be requested for eight ranks, then reserve five percent.
    rank_allocation = (node_ddr_bytes // (8 << 30)) << 30
    if rank_allocation == 0:
        raise ValueError("node DDR cannot provide one GiB per planned rank")
    profiles = [
        {"upper_shape_size": 2048, "nodes": 1, "ranks": 4, "threads": 16,
         "process_rows": 2, "process_cols": 2},
        {"upper_shape_size": 1000000, "nodes": 4, "ranks": 32, "threads": 16,
         "process_rows": 4, "process_cols": 8},
    ]
    return {
        "platform_id": "lingsheng-hpckit-kml-complex128-lp64",
        "profile_id": "heavy54-N4-R32-T16-ddr-5percent-v1",
        "requires_site_configuration": False,
        "budget": {
            "node_cpus": 592, "node_memory_bytes": rank_allocation * 8,
            "rank_memory_bytes": rank_allocation,
            "runtime_guard_bytes": 64 << 20,
            "communication_guard_bytes": 128 << 20,
            "workspace_guard_bytes": 8 << 30,
            "auxiliary_threads": 1, "headroom_fraction": HEADROOM,
            "max_tile": 128, "max_matrix_dimension": 2147483647,
            "max_aspect_ratio": 1024.0, "empty_tiles_qualified": True,
        },
        "svd_profiles": profiles,
        "gemm_profiles": [dict(row) for row in profiles],
        "stages": [], "old_blocks": [], "candidate_blocks": [],
        "retained_chi_max": 0,
    }

"""Bind runtime paths without changing the user's scientific problem."""
import copy
from pathlib import Path
from .io import positive, require


def normalize_job(user, attempt):
    require(user.get("schema") == "sam.job.v2", "input must use sam.job.v2")
    result = copy.deepcopy(user)
    execution = result.setdefault("execution", {})
    require(isinstance(execution, dict), "execution must be an object")
    mode = execution.setdefault('regroup_mode', 'parallel')
    require(mode in ('parallel', 'serial_incremental_qr'),
            'execution.regroup_mode must be parallel or serial_incremental_qr')
    for key in ("expected_mpi_ranks", "memory_bytes_per_rank", "scheduler_allocation_limit_bytes"):
        require(key not in execution, key + " is generated; remove the old resource setting")
    experiment = result.get("experiment")
    if experiment is not None:
        numerics = experiment["numerics"]
        retention = dict(kind="tolerance-with-cap",
                         maximum_bond_dimension=numerics["chi_max"],
                         truncation_tolerance=numerics["trunc_tol"])
        if mode == 'serial_incremental_qr':
            require(numerics.get('trunc_tol') == 0,
                    'serial_incremental_qr uses fixed bond dimension; set experiment.numerics.trunc_tol=0')
            retention = dict(kind='bond-dimension', maximum_bond_dimension=numerics['chi_max'])
        require("retention" not in execution or execution["retention"] == retention,
                "execution retention differs from experiment numerics")
        execution.setdefault("retention", retention)
    require("retention" in execution, "explicit circuits require execution.retention")
    if mode == 'serial_incremental_qr':
        require(isinstance(execution['retention'], dict) and execution['retention'].get('kind') == 'bond-dimension',
                'serial_incremental_qr requires bond-dimension retention')
    execution["checkpoint_root"] = str(attempt / "checkpoints")
    execution["platform_validation"] = str(attempt / "context/context.json")
    execution.setdefault("mps_output", "final")
    execution.setdefault("performance_profile", {"enabled": True})
    result.setdefault("measurement", {"enabled": False})
    output = result.setdefault("output", {})
    require(isinstance(output, dict) and set(output) <= {"root"}, "unsupported output fields")
    output["root"] = str(attempt / "result")
    return result


def layer_count(canonical_job, circuit_summary=None):
    if any(key in canonical_job for key in ('qsim', 'qsim_package', 'qasm')):
        require(isinstance(circuit_summary, dict), 'imported circuit needs verified backend circuit_summary')
        return positive(circuit_summary.get('layer_count'), 'compiled circuit layer count')
    if "experiment" in canonical_job:
        return positive(canonical_job["experiment"]["cycles"], "cycles")
    circuit = canonical_job["circuit_ir_v2"]
    layers = circuit.get("layers")
    require(isinstance(layers, list) and layers, "canonical circuit layers are absent")
    return len(layers)



def job_kind(user):
    """Dispatch by the scientific schema before any site discovery or work."""
    require(isinstance(user, dict), 'scientific input must be an object')
    schema = user.get('schema')
    require(schema != 'sam.torus_ising.v1', 'retired ring implementation; prepare a sam.swap_ising.v1 input explicitly')
    require(schema in ('sam.job.v2', 'sam.swap_ising.v1'), 'unsupported scientific input schema')
    if schema == 'sam.swap_ising.v1':
        geometry = 'routing' if 'routing' in user else 'partitions'
        require(set(user) == {'schema', 'grid', 'hamiltonian', 'evolution',
                             'initial_state', geometry, 'numerics'},
                'torus input requires its scientific fields only; legacy launch/measurement fields are unsupported')
        return 'swap'
    require(not any(key in user for key in ('grid', 'hamiltonian', 'evolution', 'partitions', 'routing')),
            'legacy circuit input cannot contain torus scientific fields')
    return 'circuit'

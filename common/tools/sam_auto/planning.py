"""Derive all requested resources from the real C++ authority."""
import copy
import json
import time
from pathlib import Path
from .io import command, positive, read_json, require, write_json, sha256
from .problem import job_kind, layer_count, normalize_job
from .grid_policy import binary_core_profiles
from .resource_policy import selected_binary_core_profiles, qualification_record
from .scientific import freeze_scientific, read_scientific

GIB = 1 << 30


def default_svd_core_profiles(*, binary_grids=True):
    """Provisional 40k--160k candidates; SAM performance remains unverified."""
    rows = (
        (40000, 4, 32, 16, 4, 8), (44899, 6, 48, 16, 6, 8),
        (50397, 8, 64, 16, 8, 8), (56569, 8, 64, 16, 8, 8),
        (63497, 12, 96, 16, 8, 12), (71272, 16, 128, 16, 8, 16),
        (80000, 16, 128, 16, 8, 16), (89797, 24, 192, 16, 12, 16),
        (100794, 32, 256, 16, 16, 16), (113138, 32, 256, 16, 16, 16),
        (126993, 48, 192, 32, 12, 16), (142544, 64, 256, 32, 16, 16),
        (160000, 64, 256, 32, 16, 16),
    )
    profiles = [dict(upper_shape_size=d, nodes=n, ranks=r, threads=t,
                 process_rows=p, process_cols=q, tile=128,
                 provenance="candidate:area-equivalent-core-40k-160k-128cpu-v1")
            for d, n, r, t, p, q in rows]
    return selected_binary_core_profiles(binary_core_profiles(profiles)) if binary_grids else profiles


def default_policy(*, binary_grids=True):
    # This is a bounded deployment heuristic, not a runtime performance claim.
    profiles = [
        dict(upper_shape_size=2048, nodes=1, ranks=4, threads=16, process_rows=2, process_cols=2),
        dict(upper_shape_size=1000000, nodes=4, ranks=32, threads=16, process_rows=4, process_cols=8),
    ]
    policy = dict(platform_id="lingsheng-hpckit-kml-complex128-lp64",
                profile_id="automatic-ddr-work-and-operands-v2", requires_site_configuration=False,
                gemm_profile_metric="work-and-operands-v1",
                budget=dict(node_cpus=1, node_memory_bytes=GIB, rank_memory_bytes=GIB,
                            runtime_guard_bytes=64 << 20, communication_guard_bytes=128 << 20,
                            workspace_guard_bytes=8 << 30, auxiliary_threads=1,
                            headroom_fraction=.05, max_tile=128,
                            max_matrix_dimension=2147483647, max_aspect_ratio=1024.,
                            empty_tiles_qualified=True),
                svd_profiles=profiles, gemm_profiles=copy.deepcopy(profiles),
                svd_core_profiles=default_svd_core_profiles(binary_grids=binary_grids),
                svd_core_profile_metric="area-equivalent-v1",
                stages=[], old_blocks=[], candidate_blocks=[], retained_chi_max=0)
    if binary_grids:
        policy['resident']=dict(power_of_two_grids=True)
    return policy


def make_policy(site, snapshot, density, *, derive_density=False):
    positive(density, "rank density")
    nodes = snapshot["nodes"]
    require(nodes and all(node["architecture"] == site.get("architecture", "aarch64") for node in nodes),
            "queue architecture does not match the verified installation")
    policy = copy.deepcopy(site["deployment"])
    binary_grids = policy.get('resident', {}).get('power_of_two_grids', False)
    require(type(binary_grids) is bool, 'resident binary grid flag must be boolean')
    operation_reuse = policy.get('resident', {}).get('operation_reuse', False)
    require(type(operation_reuse) is bool, 'resident operation reuse flag must be boolean')
    independent_residency = policy.get('resident', {}).get('independent_residency', False)
    require(type(independent_residency) is bool, 'resident independent residency flag must be boolean')
    require(not independent_residency or operation_reuse, 'independent residency requires operation reuse')
    require(policy.get("requires_site_configuration") is False, "site policy is not configured")
    budget = policy["budget"]
    budget["node_cpus"] = min(positive(node["cpu_capacity"], "node CPUs") for node in nodes)
    for profile in policy["svd_profiles"] + policy["gemm_profiles"] + policy.get("svd_core_profiles", []):
        ranks = positive(profile["ranks"], "profile ranks")
        nodes_count = positive(profile["nodes"], "profile nodes")
        require(ranks % nodes_count == 0, "nonuniform profile")
        cpus_per_rank = positive(profile["threads"], "profile threads") + budget["auxiliary_threads"]
        limit = min(ranks // nodes_count, budget["node_cpus"] // cpus_per_rank)
        require(limit > 0, "node cannot fit one rank and its threads")
        packing = max(value for value in range(1, limit + 1) if ranks % value == 0)
        profile["nodes"] = ranks // packing
    cap = min(positive(site["node_memory_cap_gib"], "node cap") * GIB,
              min(positive(node["memory_capacity_bytes"], "node memory") for node in nodes))
    rank_bytes = cap // (density * GIB) * GIB
    require(rank_bytes > 0, "node cannot provide one GiB per rank")
    budget["rank_memory_bytes"] = rank_bytes
    budget["node_memory_bytes"] = rank_bytes * density
    require(budget["headroom_fraction"] >= .05, "site policy must retain at least five percent")
    # New attempts freeze compute and storage ownership together. The queue's
    # total/per-job capacity bounds growth; currently idle nodes are irrelevant.
    policy["resident"] = dict(version=1, maximum_nodes=capacity_limit(snapshot, site.get("max_nodes_per_job")),
                              ranks_per_node=0 if derive_density else density, threads_per_rank=0, owner_ids=[],
                              task_bindings=[], storage_bindings=[], stage_retentions=[])
    if binary_grids:
        policy['resident']['power_of_two_grids']=True
    if operation_reuse:
        policy['resident']['operation_reuse']=True
    if independent_residency:
        policy['resident']['independent_residency']=True
    return policy


def capacity_limit(snapshot, installed_limit=None):
    limit = positive(snapshot["capacity_nodes"], "queue capacity")
    for value in (snapshot.get("per_job_node_limit"), installed_limit):
        if value is not None:
            limit = min(limit, positive(value, "per-job node limit"))
    return limit


def check_capacity(resources, snapshot, installed_limit=None):
    needed = positive(resources["required_nodes"], "required nodes")
    limit = capacity_limit(snapshot, installed_limit)
    require(needed <= limit, "plan requires %d nodes; queue/per-job capacity is %d" % (needed, limit))


def match_resources(binary, user, site, queue, scientific_root, *, runner=command):
    """LingSheng adapter: discover hardware, match N/R/T, then admit capacity."""
    from .discovery import discover
    scientific_root = Path(scientific_root)
    read_scientific(scientific_root, job_kind(user))
    options = {}
    if site.get('planning_hardware_sample'):
        options = dict(planning_sample=site['planning_hardware_sample'],
                       excluded_hosts=site.get('excluded_hosts', []))
    snapshot = discover(queue, runner, **options)
    write_json(scientific_root/(queue+'-discovery.json'), snapshot)
    require({'OPEN', 'ACTIVE'} <= set(snapshot['state'].split()), 'queue is not OPEN ACTIVE')
    return snapshot, plan_for_queue(binary, user, site, snapshot,
                                     scientific_root/queue, scientific_root=scientific_root)


def plan_for_queue(binary, user, site, snapshot, attempt, *, scientific_root, qualification_tool=None, runner=command):
    kind = job_kind(user)
    if kind == 'swap':
        return plan_direct_swap(binary, user, site, snapshot, attempt,
                                scientific_root=scientific_root, runner=runner)
    read_scientific(scientific_root, kind)
    attempt = Path(attempt).resolve()
    attempt.mkdir(parents=True, exist_ok=False)
    write_json(attempt / 'resource-policy-status.json', qualification_record(site['deployment']))
    # First admit against the full node cap; only the C++ authority knows
    # which shape profiles this job actually selects. Reconcile the per-rank
    # equal memory share after it returns a legal common density and T.
    density = 1
    seen = set()
    for iteration in range(4):
        require(density not in seen, "rank density reconciliation did not converge")
        seen.add(density)
        directory = attempt / ("density-%d" % density)
        directory.mkdir()
        freeze_scientific(scientific_root, directory)
        policy = make_policy(site, snapshot, density, derive_density=True)
        document = normalize_job(user, directory)
        if kind == "circuit":
            document["execution"]["scheduler_allocation_limit_bytes"] = policy["budget"]["node_memory_bytes"]
        write_json(directory / "job.json", document)
        write_json(directory / "deployment.json", policy)
        argv = [str(binary), "plan", "--job", str(directory / "job.json"),
                "--deployment", str(directory / "deployment.json"), "--output", str(directory / "plan.json")]
        if kind == 'circuit':
            argv += ['--scientific-plan', str(directory/'scientific-plan.json')]
        write_json(directory / "planning-command.json", {"argv": argv})
        output = command(argv, timeout=None)
        (directory / "planning.log").write_text(output, encoding="utf-8")
        verify_argv = [str(binary), "verify-plan", "--plan", str(directory / "plan.json")]
        authentication_started = time.monotonic()
        verified = command(verify_argv, timeout=None)
        write_json(directory/'plan-authentication-timing.json',
                   dict(schema='sam.plan-authentication-timing.v1', command=verify_argv,
                        full_validations=1, receipt_hits=0,
                        wall_seconds=time.monotonic()-authentication_started,
                        scope='verification subprocess including startup and receipt publication'))
        resources = json.loads(verified)
        actual_density = positive(resources["ranks_per_node"], "planned rank density")
        if actual_density != density:
            density = actual_density
            continue
        require(resources["world_ranks"] == resources["required_nodes"] * density, "nonuniform plan")
        check_capacity(resources, snapshot, site.get("max_nodes_per_job"))
        frozen = read_json(directory / "plan.json")
        budget = resources["request"]["budget"]
        request_bytes = budget["rank_memory_bytes"] * density
        require(request_bytes == budget["node_memory_bytes"] ==
                document["execution"]["scheduler_allocation_limit_bytes"], "memory request differs from plan")
        reserve = max(2 << 30, (request_bytes + 19) // 20)
        require(resources["node_memory_ceiling"] <= request_bytes - reserve and
                resources["rank_memory_ceiling"] <= (request_bytes - reserve) // density,
                "plan exceeds the native memory reserve")
        write_json(directory / "verified-resources.json", resources)
        return dict(attempt=str(directory), plan=str(directory / "plan.json"), resources=resources,
                    job=document, layers=layer_count(frozen["job"], frozen.get("circuit_summary")))
    raise ValueError("rank density reconciliation exceeded bound")


def plan_direct_swap(binary, user, site, snapshot, attempt, *, scientific_root, runner=command):
    """One prepared native planning transaction; no attestation or replan."""
    from . import swap
    from .swap_backend import scheduler_request
    read_scientific(scientific_root, 'swap')
    attempt=Path(attempt).resolve();attempt.mkdir(parents=True,exist_ok=False)
    freeze_scientific(scientific_root,attempt)
    from .swap_pool_policy import apply_swap_operation_pool
    policy=apply_swap_operation_pool(make_policy(site,snapshot,1,derive_density=True))
    write_json(attempt/'job.json',user);write_json(attempt/'deployment.json',policy)
    argv=swap.planning_command(binary,attempt)
    write_json(attempt/'planning-command.json',dict(argv=argv))
    output=runner(argv,timeout=None)
    (attempt/'planning.log').write_text(output,encoding='utf-8')
    plan=read_json(attempt/'plan.json')
    require(plan.get('schema')=='sam.lingsheng.swap_job_plan.v2','direct planning requires compact v2')
    swap.validate_plan(attempt,user,plan)
    resources=plan['resources']
    check_capacity(resources,snapshot,site.get('max_nodes_per_job'))
    scheduler_request(plan,site)
    write_json(attempt/'verified-resources.json',resources)
    write_json(attempt/swap.ALLOCATION_FILE,swap.allocation_summary(resources,
               sha256(attempt/'plan.json'),sha256(attempt/'scientific-plan.json')))
    return dict(attempt=str(attempt),plan=str(attempt/'plan.json'),resources=resources,
                job=user,**swap.counts(plan))

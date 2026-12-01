"""Derive all requested resources from the real C++ authority."""
import copy
import json
from pathlib import Path
from .io import command, positive, read_json, require, write_json
from .problem import layer_count, normalize_job

GIB = 1 << 30


def default_svd_core_profiles():
    """Approved 40k--160k area-equivalent core candidates; no timing claim."""
    rows = (
        (40000, 4, 32, 16, 4, 8), (44899, 6, 48, 16, 6, 8),
        (50397, 8, 64, 16, 8, 8), (56569, 8, 64, 16, 8, 8),
        (63497, 12, 96, 16, 8, 12), (71272, 16, 128, 16, 8, 16),
        (80000, 16, 128, 16, 8, 16), (89797, 24, 192, 16, 12, 16),
        (100794, 32, 256, 16, 16, 16), (113138, 32, 256, 16, 16, 16),
        (126993, 48, 192, 32, 12, 16), (142544, 64, 256, 32, 16, 16),
        (160000, 64, 256, 32, 16, 16),
    )
    return [dict(upper_shape_size=d, nodes=n, ranks=r, threads=t,
                 process_rows=p, process_cols=q, tile=128,
                 provenance="candidate:area-equivalent-core-40k-160k-128cpu-v1")
            for d, n, r, t, p, q in rows]


def default_policy():
    # This is a bounded deployment heuristic, not a runtime performance claim.
    profiles = [
        dict(upper_shape_size=2048, nodes=1, ranks=4, threads=16, process_rows=2, process_cols=2),
        dict(upper_shape_size=1000000, nodes=4, ranks=32, threads=16, process_rows=4, process_cols=8),
    ]
    return dict(platform_id="lingsheng-hpckit-kml-complex128-lp64",
                profile_id="automatic-ddr-work-and-operands-v2", requires_site_configuration=False,
                gemm_profile_metric="work-and-operands-v1",
                budget=dict(node_cpus=1, node_memory_bytes=GIB, rank_memory_bytes=GIB,
                            runtime_guard_bytes=64 << 20, communication_guard_bytes=128 << 20,
                            workspace_guard_bytes=8 << 30, auxiliary_threads=1,
                            headroom_fraction=.05, max_tile=128,
                            max_matrix_dimension=2147483647, max_aspect_ratio=1024.,
                            empty_tiles_qualified=True),
                svd_profiles=profiles, gemm_profiles=copy.deepcopy(profiles),
                svd_core_profiles=default_svd_core_profiles(),
                svd_core_profile_metric="area-equivalent-v1",
                stages=[], old_blocks=[], candidate_blocks=[], retained_chi_max=0)


def make_policy(site, snapshot, density, *, derive_density=False):
    positive(density, "rank density")
    nodes = snapshot["nodes"]
    require(nodes and all(node["architecture"] == site.get("architecture", "aarch64") for node in nodes),
            "queue architecture does not match the verified installation")
    policy = copy.deepcopy(site["deployment"])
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


def plan_for_queue(binary, user, site, snapshot, attempt):
    attempt = Path(attempt).resolve()
    attempt.mkdir(parents=True, exist_ok=False)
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
        policy = make_policy(site, snapshot, density, derive_density=True)
        document = normalize_job(user, directory)
        document["execution"]["scheduler_allocation_limit_bytes"] = policy["budget"]["node_memory_bytes"]
        write_json(directory / "job.json", document)
        write_json(directory / "deployment.json", policy)
        argv = [str(binary), "plan", "--job", str(directory / "job.json"),
                "--deployment", str(directory / "deployment.json"), "--output", str(directory / "plan.json")]
        write_json(directory / "planning-command.json", {"argv": argv})
        output = command(argv, timeout=None)
        (directory / "planning.log").write_text(output, encoding="utf-8")
        verified = command([str(binary), "verify-plan", "--plan", str(directory / "plan.json")], timeout=None)
        resources = json.loads(verified)
        actual_density = positive(resources["ranks_per_node"], "planned rank density")
        if actual_density != density:
            density = actual_density
            continue
        require(resources["world_ranks"] == resources["required_nodes"] * density, "nonuniform plan")
        check_capacity(resources, snapshot, site.get("max_nodes_per_job"))
        budget = resources["request"]["budget"]
        request_bytes = budget["rank_memory_bytes"] * density
        require(request_bytes == budget["node_memory_bytes"] ==
                document["execution"]["scheduler_allocation_limit_bytes"], "memory request differs from plan")
        reserve = max(2 << 30, (request_bytes + 19) // 20)
        require(resources["node_memory_ceiling"] <= request_bytes - reserve and
                resources["rank_memory_ceiling"] <= (request_bytes - reserve) // density,
                "plan exceeds the native memory reserve")
        write_json(directory / "verified-resources.json", resources)
        frozen = read_json(directory / "plan.json")
        return dict(attempt=str(directory), plan=str(directory / "plan.json"), resources=resources,
                    layers=layer_count(frozen["job"], frozen.get("circuit_summary")), job=document)
    raise ValueError("rank density reconciliation exceeded bound")

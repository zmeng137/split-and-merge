#ifndef SAM_LINGSHENG_RESIDENT_RESOURCE_PLANNER_H_
#define SAM_LINGSHENG_RESIDENT_RESOURCE_PLANNER_H_

#include "platforms/lingsheng/tensor_lifetime_budget.h"
#include "platforms/lingsheng/resident_storage_tile.h"
#include "platforms/lingsheng/native_resident_memory.h"
#include "platforms/lingsheng/operation_reuse_admission.h"
#include <map>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <tuple>

namespace sam::lingsheng::detail {
struct ResidentTaskSeed {
  const MatrixTask* task;
  const NrtProfile* profile;
  std::uint64_t profile_index, stage_id;
  bool preserve_core_occupancy = false;
  const NrtProfile* core_profile = nullptr;
  std::uint64_t core_profile_index = 0;
  bool preserve_measured_core = false;
};

inline void ResidentRequire(bool valid, const char* message) {
  if (!valid) throw local::LocalInputError(message);
}
inline bool ResidentPowerOfTwo(std::uint64_t value) {
  return value && !(value & (value - 1));
}
inline std::uint64_t ResidentCoreGrowthNodes(std::uint64_t floor_nodes,
    std::uint64_t owner_nodes, std::uint64_t growth, bool binary_grids) {
  auto nodes = std::min(owner_nodes, resource::CheckedAddU64({floor_nodes, growth}));
  if (binary_grids) while (!ResidentPowerOfTwo(nodes)) nodes &= nodes - 1;
  return nodes;
}
inline void ValidateResidentPolicyTemplate(const ResidentResourcePolicy& r) {
  ResidentRequire(!r.shared_world||(r.version==1&&r.maximum_nodes==1&&r.ranks_per_node>0&&r.threads_per_rank>0&&r.operation_reuse&&!r.independent_residency&&!r.operation_pool),
      "shared WORLD requires a single-node explicit geometry and operation reuse");
  if (!r.version) {
    ResidentRequire(!r.maximum_nodes && !r.ranks_per_node && !r.threads_per_rank &&
        r.owner_ids.empty() && r.task_bindings.empty() && r.storage_bindings.empty() &&
        r.stage_retentions.empty() && !r.power_of_two_grids && !r.operation_reuse && !r.independent_residency && !r.operation_pool && r.storage_conflicts.empty(),
        "legacy mode contains resident assignments");
    return;
  }
  ResidentRequire(r.version == 1 && r.maximum_nodes > 0 && r.maximum_nodes <= 2147483647,
      "resident policy requires version 1 and a finite positive node limit");
}

struct ResidentLaunchGeometry { std::uint64_t density=0,threads=0; };
inline ResidentLaunchGeometry ResolveResidentLaunchGeometry(const ResourcePlanRequest& request,
    const std::vector<ResidentTaskSeed>& seeds) {
  using U64=std::uint64_t;const auto& policy=request.resident;const auto& budget=request.budget;
  U64 density=0,threads=0;
  for (const auto& seed : seeds) {
    density = std::max(density, seed.profile->ranks / seed.profile->nodes);
    threads = std::max(threads, seed.profile->threads);
    if(seed.core_profile){density=std::max(density,seed.core_profile->ranks/seed.core_profile->nodes);
      threads=std::max(threads,seed.core_profile->threads);}
  }
  ResidentRequire(!seeds.empty(), "resident plan has no kernel floor");
  if (policy.threads_per_rank) {
    ResidentRequire(policy.threads_per_rank >= threads, "resident threads reduce selected profile T");
    threads = policy.threads_per_rank;
  }
  const auto cpus_per_rank = resource::CheckedAddU64({threads, budget.auxiliary_threads});
  const auto cpu_density_limit = budget.node_cpus / cpus_per_rank;
  ResidentRequire(cpu_density_limit > 0, "resident numerical threads do not fit one node");
  if (policy.ranks_per_node) {
    // Lower per-node density never reduces selected R: each owner keeps at
    // least ceil(profile.ranks/density) nodes below and is replanned in full.
    density = policy.ranks_per_node;
  } else if (density > cpu_density_limit) {
    // Prefer a density already represented by the selected profiles. Extra
    // nodes preserve R and T; unrelated, unselected profiles have no vote.
    density = 0;
    for (const auto &seed : seeds) {
      const auto candidate = seed.profile->ranks / seed.profile->nodes;
      if (candidate <= cpu_density_limit) density = std::max(density, candidate);
      if(request.svd_factor_policy=="rectangular-area-v1"&&seed.core_profile){const auto child=seed.core_profile->ranks/seed.core_profile->nodes;
        if(child<=cpu_density_limit)density=std::max(density,child);}
    }
    if (density == 0) density = cpu_density_limit;
  }
  ResidentRequire(density <= cpu_density_limit,
      "resident uniform rank and thread roles exceed node CPU capacity");
  return {density,threads};
}

struct ResidentCandidate {
  PlannedResidentOwner owner;
  std::map<std::uint64_t, PlannedTask> tasks;
  std::vector<MpsSlicePlacement> slices;
  std::vector<std::uint64_t> rank_peak, node_peak;
  std::vector<NativeRankMemoryPeak> native_peaks;
  std::vector<NativeRankMemoryPeak> phase_peaks;
  NativeRankMemoryPeak common_peak;
};

#define SAM_NATIVE_CANDIDATE_BUDGET_SCAN 1
// All byte terms are nonnegative. A prefix above an existing ceiling cannot
// become an admitted complete candidate; retain the original checked sums.
struct NativeCandidateBudgetScan {
  std::uint64_t density,rank_ceiling,node_ceiling;
  std::vector<std::uint64_t> node_peak;
  std::map<std::pair<std::uint64_t,std::uint64_t>,std::uint64_t> phase_nodes;
  NativeCandidateBudgetScan(std::uint64_t nodes,std::uint64_t ranks_per_node,
      std::uint64_t rank_limit,std::uint64_t node_limit):density(ranks_per_node),
      rank_ceiling(rank_limit),node_ceiling(node_limit),node_peak(nodes,0) {}
  bool Add(std::uint64_t rank,std::uint64_t peak) {
    return Add(0,rank,peak);
  }
  bool Add(std::uint64_t phase,std::uint64_t rank,std::uint64_t peak) {
    if(peak>rank_ceiling)return false;
    auto& node=phase_nodes[{phase,rank/density}];
    node=resource::CheckedAddU64({node,peak});
    node_peak.at(rank/density)=std::max(node_peak.at(rank/density),node);
    return node<=node_ceiling;
  }
};

/** Each owner is independent after common launch density/T are frozen. The
 * conservative interval-union reserve includes both formal generations; stage
 * lifetimes add producer fragments and all simultaneous kernel objects. Search
 * every whole-node size and legal factor-pair grid inside the external cap.
 * Kernel sizing is the same authority used by legacy placement.
 */
template <class KernelPlanner>
ResourcePlan BuildResidentResourcePlan(const ResourcePlanRequest& request,
    const std::vector<ResidentTaskSeed>& seeds, std::uint64_t rank_ceiling,
    std::uint64_t node_ceiling, KernelPlanner plan_kernel,bool geometry_only=false) {
  NativeGeometryCache geometry_cache;
  NativeGeometryCacheScope geometry_scope(native_geometry_cache?*native_geometry_cache:geometry_cache);
  // A caller may re-enter with a new request at the same stack address.
  native_geometry_cache->Index(request,true);
  using U64 = std::uint64_t;
  const auto& policy = request.resident;
  const auto& budget = request.budget;
  const bool explicit_native=request.native_resident_memory.version==2;
  ResidentRequire(!policy.independent_residency||policy.operation_reuse,"independent residency requires operation reuse");
  ResidentRequire(!policy.operation_pool||policy.independent_residency,"operation pool requires independent residency");
  ResidentRequire(!policy.operation_reuse||explicit_native,"operation reuse requires explicit native lifetimes");
  ValidateResidentPolicyTemplate(policy);
  ResidentRequire(!policy.owner_ids.empty(), "resident plan has no owners");
  std::set<U64> owner_ids(policy.owner_ids.begin(), policy.owner_ids.end());
  ResidentRequire(owner_ids.size() == policy.owner_ids.size() && *owner_ids.begin() != 0 &&
      std::is_sorted(policy.owner_ids.begin(), policy.owner_ids.end()),
      "resident owners must be unique positive IDs in canonical order");
  std::map<U64, const ResidentTaskSeed*> task_seeds;
  std::map<U64, std::size_t> stage_order;
  for (std::size_t i = 0; i < request.stages.size(); ++i) {
    const auto& stage = request.stages[i];
    ResidentRequire(stage.inherited_resident.empty(),
        "resident plan cannot mix absolute legacy retained ranks");
    stage_order.emplace(stage.id, i);
  }
  for(const auto& seed:seeds)task_seeds.emplace(seed.task->id,&seed);
  const auto launch=ResolveResidentLaunchGeometry(request,seeds);
  const U64 density=launch.density,threads=launch.threads;
  ResidentRequire(resource::CheckedMultiplyU64({density, policy.maximum_nodes}) <= 2147483647,
      "resident allocation cap exceeds MPI integer range");
  if (policy.power_of_two_grids) {
    ResidentRequire(ResidentPowerOfTwo(density),
        "power-of-two resident grids require a power-of-two rank density");
    if (explicit_native) for (const auto& seed : seeds)
      if (seed.task->operation == MatrixOperation::kSvd)
        ResidentRequire(ResidentPowerOfTwo(seed.profile->process_rows) &&
            ResidentPowerOfTwo(seed.profile->process_cols) && (!seed.core_profile||
            (ResidentPowerOfTwo(seed.core_profile->process_rows)&&ResidentPowerOfTwo(seed.core_profile->process_cols))),
            "power-of-two resident grids require binary selected core profiles");
  }
  const U64 overhead = resource::CheckedAddU64({budget.runtime_guard_bytes, budget.communication_guard_bytes});
  const U64 baseline = resource::CheckedAddU64({overhead, request.world_temporary_bytes_per_rank});
  if (baseline > rank_ceiling || resource::CheckedMultiplyU64({baseline, density}) > node_ceiling)
    throw local::ResourceLimit("resident runtime and replicated world floor exceed memory capacity");

  std::map<U64, const ResidentTaskBinding*> bindings;
  std::map<U64, U64> storage_owners, minimum_nodes;
  std::map<U64, const NrtProfile*> preferred_grid,exact_profile;
  std::map<U64, std::set<U64>> stage_owners;
  for (const auto& entry : policy.task_bindings) {
    ResidentRequire(owner_ids.count(entry.owner_id) && task_seeds.count(entry.task_id) &&
        bindings.emplace(entry.task_id, &entry).second, "invalid resident task owner binding");
    const auto& seed = *task_seeds.at(entry.task_id);
    ResidentRequire(stage_owners[seed.stage_id].insert(entry.owner_id).second || policy.shared_world,
        "concurrent tasks cannot share a resident owner");
    auto& minimum = minimum_nodes[entry.owner_id];
    minimum = std::max({minimum, seed.profile->nodes,
                       LifetimeDivideUp(seed.profile->ranks, density)});
    if(seed.core_profile)minimum=std::max({minimum,seed.core_profile->nodes,
        LifetimeDivideUp(seed.core_profile->ranks,std::min(density,seed.core_profile->ranks/seed.core_profile->nodes))});
    if(policy.operation_pool) {
      ResidentRequire(seed.profile->ranks/seed.profile->nodes<=density,"WORLD density cannot preserve selected parent occupancy");
      auto& exact=exact_profile[entry.owner_id];
      ResidentRequire(!exact||std::tie(exact->nodes,exact->ranks,exact->threads,exact->process_rows,exact->process_cols)==
          std::tie(seed.profile->nodes,seed.profile->ranks,seed.profile->threads,seed.profile->process_rows,seed.profile->process_cols),"one operation contract requires incompatible measured parent geometries");
      exact=seed.profile;
    }
    auto& preferred = preferred_grid[entry.owner_id];
    if (!preferred || std::tie(seed.profile->ranks, seed.profile->nodes) >
                      std::tie(preferred->ranks, preferred->nodes)) preferred = seed.profile;
  }
  ResidentRequire(bindings.size() == task_seeds.size(), "resident task ownership is incomplete");
  std::set<U64> storage_ids;
  for (const auto* blocks : {&request.old_blocks, &request.candidate_blocks})
    for (const auto& block : *blocks) storage_ids.insert(block.id);
  for (const auto& entry : policy.storage_bindings)
    ResidentRequire(owner_ids.count(entry.owner_id) && storage_ids.count(entry.block_id) &&
        storage_owners.emplace(entry.block_id, entry.owner_id).second,
        "invalid resident storage owner binding");
  ResidentRequire(storage_owners.size() == storage_ids.size(), "resident storage ownership is incomplete");
  std::map<U64, std::vector<U64>> retentions;
  for (const auto& retained : policy.stage_retentions) {
    ResidentRequire(stage_order.count(retained.stage_id) &&
        retentions.emplace(retained.stage_id, retained.producer_task_ids).second,
        "invalid resident retention stage");
    std::set<U64> producers;
    for (const auto id : retained.producer_task_ids) {
      ResidentRequire(task_seeds.count(id) && producers.insert(id).second,
          "invalid retained producer identity");
      const auto& seed = *task_seeds.at(id);
      ResidentRequire(seed.task->operation == MatrixOperation::kSvd &&
          stage_order.at(seed.stage_id) < stage_order.at(retained.stage_id) &&
          !bindings.at(id)->memory.final_fragments.empty(),
          "retained producer must be an earlier split with complete factor bounds");
    }
  }
  U64 minimum_total = 0;
  for (const auto owner : policy.owner_ids) {
    minimum_nodes[owner] = std::max(minimum_nodes[owner], LifetimeDivideUp(4, density));
    minimum_total = resource::CheckedAddU64({minimum_total, minimum_nodes[owner]});
  }
  if (!policy.operation_reuse && minimum_total > policy.maximum_nodes)
    throw local::ResourceLimit("resident owner profile minima exceed the allocation cap");

  const bool rectangular_policy=request.svd_factor_policy=="rectangular-area-v1";
  const bool grow_core_memory = explicit_native && (request.svd_core_profile_metric == "area-equivalent-v1"||rectangular_policy);
  const auto evaluate = [&](U64 owner, U64 nodes, U64 rows, U64 cols, bool native, U64 core_growth) {
    ResidentCandidate candidate;
    const auto exact=exact_profile.find(owner);
    const U64 active_density=exact==exact_profile.end()?density:exact->second->ranks/exact->second->nodes;
    const U64 ranks=resource::CheckedMultiplyU64({nodes,active_density});
    const U64 active_threads=exact==exact_profile.end()?threads:exact->second->threads;
    candidate.owner = {owner, 0, nodes, active_threads, rows, cols, {}};
    for(U64 node=0;node<nodes;++node)for(U64 slot=0;slot<active_density;++slot)candidate.owner.ranks.push_back(node*density+slot);
    for (const auto& entry : policy.task_bindings) {
      if (entry.owner_id != owner) continue;
      const auto& seed = *task_seeds.at(entry.task_id);
      auto profile = *seed.profile;
      profile.nodes = nodes; profile.ranks = ranks; profile.threads = active_threads;
      profile.process_rows = rows; profile.process_cols = cols;
      auto task = plan_kernel(*seed.task, profile, seed.profile_index);
      task.ranks = candidate.owner.ranks;
      if(explicit_native&&seed.task->operation==MatrixOperation::kSvd) {
        const auto core_shapes=NativeSvdCoreBounds(*seed.task,entry.memory);
        auto core_task=*seed.task;
        core_task.m=core_shapes.front().m;core_task.n=core_shapes.front().n;
        core_task.subsequent_shapes.assign(core_shapes.begin()+1,core_shapes.end());
        const auto& selected_core=seed.core_profile?*seed.core_profile:*seed.profile;
        const auto core_index=seed.core_profile?seed.core_profile_index:seed.profile_index;
        auto core_profile=selected_core;
        const auto core_density = policy.operation_pool?selected_core.ranks/selected_core.nodes:seed.preserve_core_occupancy || grow_core_memory ?
            std::min(active_density, selected_core.ranks / selected_core.nodes) : density;
        if(policy.operation_pool&&(core_density>active_density||selected_core.nodes>nodes||selected_core.threads>active_threads))
          throw local::ResourceLimit("selected core N/R/T cannot form an occupancy-preserving parent subset");
        const U64 floor_nodes=LifetimeDivideUp(selected_core.ranks,core_density);
        const U64 core_nodes=policy.operation_pool||seed.preserve_measured_core?floor_nodes:ResidentCoreGrowthNodes(floor_nodes,nodes,core_growth,
            policy.power_of_two_grids);
        if(core_nodes>floor_nodes) {
          core_profile.nodes=core_nodes;
          core_profile.ranks=resource::CheckedMultiplyU64({core_nodes,core_density});
          // Whole-node growth keeps occupancy and T, and chooses the nearest
          // factor-pair grid without changing the selected performance floor.
          U64 grid_rows=1;
          for(U64 row=1;row<=core_profile.ranks/row;++row)
            if(core_profile.ranks%row==0)grid_rows=row;
          core_profile.process_rows=grid_rows;
          core_profile.process_cols=core_profile.ranks/grid_rows;
        }
        const auto compute=plan_kernel(core_task,core_profile,core_index);
        auto& core=task.core_svd;
        core.profile_index=core_index;core.nodes=core_nodes;
        core.threads=selected_core.threads;
        core.process_rows=core_profile.process_rows;
        core.process_cols=core_profile.process_cols;core.tile=compute.tile;
        core.ranks.reserve(core_profile.ranks);
        for (U64 node=0; core.ranks.size()<core_profile.ranks; ++node)
          for (U64 slot=0; slot<core_density && core.ranks.size()<core_profile.ranks; ++slot)
            core.ranks.push_back(candidate.owner.ranks.at(node*active_density+slot));
        core.workspace_bytes_per_rank=compute.workspace_bytes_per_rank;
        for(const auto& shape:core_shapes)for(U64 rank=0;rank<core.ranks.size();++rank) {
          const auto matrix=[&](U64 m,U64 n){return NativeMatrix(m,n,core.tile,core.process_rows,core.process_cols,rank);};
          const auto k=std::min(shape.m,shape.n),keep=std::min(k,request.retained_chi_max?request.retained_chi_max:k);
          const auto a=matrix(shape.m,shape.n),u=matrix(shape.m,k),v=matrix(k,shape.n);
          const auto full=resource::CheckedAddU64({a,u,v,k*8});
          const auto compact=keep<k?resource::CheckedAddU64({a,k*8,
              std::max(resource::CheckedAddU64({u,v,matrix(shape.m,keep)}),
                       resource::CheckedAddU64({matrix(shape.m,keep),v,matrix(keep,shape.n)}))}):full;
          core.matrix_factor_bytes_per_rank=std::max(core.matrix_factor_bytes_per_rank,full);
          // Core routing belongs to the parent lifetime envelope. Inside the
          // child solver, queried workspace and sequential compaction are
          // exclusive. Preserve the provider's independent safety reservation.
          core.temporary_bytes_per_rank=std::max(core.temporary_bytes_per_rank,
              resource::CheckedAddU64({4096,std::max(resource::CheckedAddU64({full,core.workspace_bytes_per_rank}),compact)}));
          if(rectangular_policy&&core.ranks.size()>1){const auto small=NativeSmallCoreBytes(shape.m,shape.n,keep,core,rank,core.workspace_bytes_per_rank);
            core.matrix_factor_bytes_per_rank=std::max(core.matrix_factor_bytes_per_rank,small.tensors);
            core.temporary_bytes_per_rank=std::max(core.temporary_bytes_per_rank,resource::CheckedAddU64({4096,small.Total()}));}
        }
        core.provenance=selected_core.provenance.empty()?"unmeasured-deployment-heuristic:"+request.profile_id:selected_core.provenance;
        if(seed.core_profile&&!seed.preserve_measured_core&&selected_core.measured_seconds)core.provenance="unmeasured-profile-fallback:"+core.provenance;
        const bool exact_shape=std::all_of(core_shapes.begin(),core_shapes.end(),[&](const auto& shape){return shape.m==selected_core.measured_m&&shape.n==selected_core.measured_n&&shape.k==selected_core.measured_k;});
        if(request.resident.operation_pool&&selected_core.measured_seconds&&!exact_shape)core.provenance="unmeasured-shape-reference:"+core.provenance;
        if(core_nodes>floor_nodes)core.provenance="memory-grown-unmeasured:"+core.provenance;
        else if(core.nodes!=selected_core.nodes)core.provenance="placement-adjusted-unmeasured:"+core.provenance;
      }
      // Freeze every reachable rectangular descriptor in addition to the
      // measured fallback. Provider scratch holds a second A+B+C; staging
      // holds three copies. Bounds remain valid as actual right bond shrinks.
      if(!explicit_native&&native && seed.task->operation==MatrixOperation::kGemm && entry.memory.inputs.size()==2) {
        const auto& a=entry.memory.inputs[0]; const auto& b=entry.memory.inputs[1];
        for(const auto& binding:policy.storage_bindings) {
          if(binding.owner_id!=owner || binding.physical_alignment!=a.physical) continue;
          const auto physical=resource::CheckedMultiplyU64({a.physical,b.physical});
          const auto block=std::find_if(request.candidate_blocks.begin(),request.candidate_blocks.end(),
              [&](const auto& v){return v.id==binding.block_id && v.physical==physical;});
          if(block==request.candidate_blocks.end()) continue;
          const auto geometry=BalancedResidentOutput(binding,physical,ranks);
          if(!geometry || (geometry->rows==1 && geometry->physical_tile%a.physical)) continue;
          const auto local_rows=resource::CheckedMultiplyU64({a.left,
              geometry->rows==1?a.physical:geometry->physical_tile});
          const auto column_physical=geometry->rows==1?geometry->physical_tile/a.physical:U64{1};
          const auto local_cols=resource::CheckedMultiplyU64({std::min(b.physical,
              resource::CheckedMultiplyU64({LifetimeDivideUp(LifetimeDivideUp(b.physical,column_physical),geometry->cols),column_physical})),b.right});
          for(const auto& shape:MatrixTaskShapes(*seed.task)) {
            const auto k=shape.k;
            const auto tile=geometry->physical_tile;
            const auto cycles=k/tile/geometry->rows;
            const auto remaining=k-resource::CheckedMultiplyU64({cycles,tile,geometry->rows});
            const auto local_k=resource::CheckedAddU64({cycles*tile,std::min(tile,remaining)});
            const auto factors=resource::CheckedMultiplyU64({16,resource::CheckedAddU64({
                resource::CheckedMultiplyU64({local_rows,k}),
                resource::CheckedMultiplyU64({local_k,local_cols}),
                resource::CheckedMultiplyU64({local_rows,local_cols})})});
            task.matrix_factor_bytes_per_rank=std::max(task.matrix_factor_bytes_per_rank,factors);
            task.redistribution_bytes_per_rank=std::max(task.redistribution_bytes_per_rank,resource::CheckedMultiplyU64({2,factors}));
            task.temporary_bytes_per_rank=std::max(task.temporary_bytes_per_rank,
                resource::CheckedAddU64({resource::CheckedMultiplyU64({4,factors}),task.workspace_bytes_per_rank}));
          }
        }
      }
      const auto lifetime = explicit_native?TaskLifetimeBudget{}:EvaluateTaskTensorLifetime(*seed.task, entry.memory, task);
      task.workspace_bytes_per_rank = resource::CheckedAddU64({task.workspace_bytes_per_rank, lifetime.balancing_workspace});
      task.temporary_bytes_per_rank = resource::CheckedAddU64({task.temporary_bytes_per_rank, lifetime.balancing_workspace});
      task.resident_guard_bytes = resource::CheckedAddU64({task.resident_guard_bytes, lifetime.resident});
      candidate.tasks.emplace(task.id, std::move(task));
    }
    std::vector<U64> storage(ranks, 0);
    for (const bool is_candidate : {false, true}) {
      const auto& blocks = is_candidate ? request.candidate_blocks : request.old_blocks;
      for (const auto& block : blocks) {
        if (storage_owners.at(block.id) != owner) continue;
        const auto binding=std::find_if(policy.storage_bindings.begin(),policy.storage_bindings.end(),
            [&](const auto& value){return value.block_id==block.id;});
        auto storage_binding=*binding;
        if(policy.balanced_outputs && !native) storage_binding.physical_alignment=1;
        ResidentOutputGeometry geometry{1,ranks,ResidentStorageTile(storage_binding,block.physical,ranks)};
        if(native) {
          const auto fine=BalancedResidentOutput(*binding,block.physical,ranks);
          if(!fine) throw local::ResourceLimit("resident physical piece limit exceeded");
          geometry=*fine;
        }
        const U64 tile = geometry.physical_tile;
        const U64 unit = resource::CheckedMultiplyU64({block.left, block.right, U64{16}});
        U64 begin = 0;
        for (U64 piece = 0; begin < block.physical; ++piece) {
          const U64 rank=geometry.Owner(piece);
          const U64 count = std::min(tile, block.physical - begin);
          const U64 bytes = resource::CheckedMultiplyU64({unit, count});
          if(!explicit_native)storage.at(rank) = resource::CheckedAddU64({storage.at(rank), bytes,
              resource::CheckedMultiplyU64({unit, tile})});
          candidate.slices.push_back({is_candidate, block.id, begin, count, rank, bytes});
          begin += count;
        }
      }
    }
    // Reserve each owner's share of the global formal-manifest limit. This
    // conservative union includes every planned partition for a generation.
    if(policy.balanced_outputs&&!explicit_native) for(const bool generation:{false,true}) {
      const auto pieces=std::count_if(candidate.slices.begin(),candidate.slices.end(),
          [&](const auto& slice){return slice.candidate==generation;});
      if(static_cast<U64>(pieces)>4096/policy.owner_ids.size())
        throw local::ResourceLimit("resident formal manifest piece budget exceeded");
    }
    candidate.rank_peak.resize(ranks);
    for (U64 rank = 0; rank < ranks; ++rank)
      candidate.rank_peak[rank] = resource::CheckedAddU64({baseline, storage[rank]});
    if(!explicit_native)for (const auto& stage : request.stages) {
      std::vector<U64> peak(ranks);
      for (U64 rank = 0; rank < ranks; ++rank) peak[rank] = resource::CheckedAddU64({overhead, storage[rank]});
      const auto retained = retentions.find(stage.id);
      if (retained != retentions.end()) for (const auto id : retained->second) {
        if (bindings.at(id)->owner_id != owner) continue;
        const auto& producer = candidate.tasks.at(id);
        const auto& memory = bindings.at(id)->memory;
        const U64 active = SplitFactorOwners(memory, producer);
        for (const auto& fragment : memory.final_fragments) {
          const U64 tile = LifetimeDivideUp(fragment.physical, active);
          U64 begin = 0;
          for (U64 rank = 0; begin < fragment.physical; ++rank) {
            const U64 count = std::min(tile, fragment.physical - begin);
            peak.at(rank) = resource::CheckedAddU64({peak.at(rank),
                resource::CheckedMultiplyU64({fragment.left, fragment.right, count, U64{16}})});
            begin += count;
          }
        }
      }
      for (const auto& input : stage.tasks) {
        const auto found = candidate.tasks.find(input.id);
        if (found == candidate.tasks.end()) continue;
        const auto& task = found->second;
        for (auto& value : peak) value = resource::CheckedAddU64(
            {value, task.temporary_bytes_per_rank, task.resident_guard_bytes});
      }
      for (U64 rank = 0; rank < ranks; ++rank)
        candidate.rank_peak[rank] = std::max(candidate.rank_peak[rank], peak[rank]);
    }
    if(request.native_resident_memory.version==1) {
      const U64 tile=std::min<U64>(64,budget.max_tile);
      const U64 world_bound=request.native_resident_memory.world_ranks?request.native_resident_memory.world_ranks:resource::CheckedMultiplyU64({policy.maximum_nodes,density});
      for(U64 rank=0;rank<ranks;++rank) {
        NativeMemoryEnvelope memory;
        for(const auto* blocks:{&request.old_blocks,&request.candidate_blocks})
          for(const auto& block:*blocks)if(storage_owners.at(block.id)==owner)
            memory.Block(block,tile,rows,cols,rank);
        for(const auto& stage:request.stages)for(const auto& task:stage.tasks)
          if(bindings.at(task.id)->owner_id==owner)
            memory.Operation(task,tile,rows,cols,rank);
        candidate.rank_peak[rank]=std::max(candidate.rank_peak[rank],
            resource::CheckedAddU64({overhead,storage[rank],
              memory.Peak(request,world_bound,tile,rows,cols,rank)}));
      }
    }
    // NEXT bootstrap has no storage axes yet. Its internal geometry proposal
    // preserves profiles/shape arithmetic but cannot admit a lifetime envelope.
    if(explicit_native&&!geometry_only) {
      const U64 world_bound=request.native_resident_memory.world_ranks?request.native_resident_memory.world_ranks:resource::CheckedMultiplyU64({policy.maximum_nodes,density});
      NativeCandidateBudgetScan memory_scan(nodes,density,rank_ceiling,node_ceiling);
      for(U64 rank=0;rank<ranks;++rank) {
        const auto& tiles=request.native_resident_memory.admission_tiles;
        const auto begin=candidate.phase_peaks.size();
        auto peak=EvaluateNativeLifetime(request,owner,candidate.tasks,world_bound,rows,cols,rank,&candidate.slices,tiles.empty()?nullptr:&tiles,
            policy.operation_reuse?&candidate.phase_peaks:nullptr,policy.operation_reuse?&candidate.common_peak:nullptr);
        peak.peak_bytes=std::max(peak.peak_bytes,baseline);
        candidate.rank_peak[rank]=peak.peak_bytes;
        candidate.native_peaks.push_back(peak);
        if(policy.operation_pool)for(auto i=begin;i<candidate.phase_peaks.size();++i)candidate.phase_peaks[i].rank=candidate.owner.ranks.at(rank);
        bool fits=true;
        if(policy.operation_pool)for(auto i=begin;i<candidate.phase_peaks.size();++i) {
          const auto& value=candidate.phase_peaks[i];
          if(!memory_scan.Add(value.phase_id,value.rank,value.peak_bytes)){fits=false;break;}
        }
        else fits=memory_scan.Add(rank,peak.peak_bytes);
        if(!fits)
          throw local::ResourceLimit("native candidate exceeds rank/node memory ceiling");
      }
      if(policy.operation_pool) {
        candidate.node_peak=memory_scan.node_peak;
        const auto padding=resource::CheckedMultiplyU64({density-active_density,candidate.common_peak.peak_bytes});
        for(auto& value:candidate.node_peak)value=resource::CheckedAddU64({value,padding});
      }
    }
    if(!policy.operation_pool) {
    candidate.node_peak.assign(nodes, 0);
    for (U64 rank = 0; rank < ranks; ++rank)
      candidate.node_peak[rank / density] = resource::CheckedAddU64(
          {candidate.node_peak[rank / density], candidate.rank_peak[rank]});
    }
    return candidate;
  };

  std::map<U64, ResidentCandidate> chosen;
  U64 total_nodes = 0;
  for (const auto owner : policy.owner_ids) {
    std::optional<ResidentCandidate> selected;
    const auto exact=exact_profile.find(owner);
    const U64 maximum=exact!=exact_profile.end()?std::min(policy.maximum_nodes,exact->second->nodes):
        policy.operation_reuse?policy.maximum_nodes:policy.maximum_nodes-(minimum_total-minimum_nodes.at(owner));
    for (U64 nodes = minimum_nodes.at(owner); nodes <= maximum && !selected; ++nodes) {
      const U64 ranks=exact==exact_profile.end()?resource::CheckedMultiplyU64({nodes,density}):exact->second->ranks;
      if (policy.power_of_two_grids && !ResidentPowerOfTwo(ranks)) continue;
      std::vector<std::pair<U64, U64>> grids;
      for (U64 rows = 1; rows <= ranks / rows; ++rows) if (ranks % rows == 0) {
        const U64 cols = ranks / rows;
        if (!policy.power_of_two_grids ||
            (ResidentPowerOfTwo(rows) && ResidentPowerOfTwo(cols))) {
          grids.emplace_back(rows, cols);
          if (rows != cols) grids.emplace_back(cols, rows);
        }
      }
      const bool rectangular_parent=policy.operation_pool&&std::any_of(policy.task_bindings.begin(),policy.task_bindings.end(),[&](const auto& binding){
        if(binding.owner_id!=owner)return false;
        const auto& seed=*task_seeds.at(binding.task_id);
        if(seed.task->operation!=MatrixOperation::kSvd)return false;
        const auto shapes=MatrixTaskShapes(*seed.task);return std::any_of(shapes.begin(),shapes.end(),[](const auto& s){return IndependentRectangularFactorShape(s.m,s.n);});});
      if(exact!=exact_profile.end()&&!rectangular_parent)grids={{exact->second->process_rows,exact->second->process_cols}};
      // Preserve a measured baseline grid when its communicator size matches.
      // For grown, unmeasured grids use balanced factor pairs deterministically.
      const auto preferred = preferred_grid.find(owner);
      // Shared-world operations stay on the qualified profile grid.
      if(policy.shared_world && preferred!=preferred_grid.end())
        grids={{preferred->second->process_rows,preferred->second->process_cols}};
      const bool independent=rectangular_policy&&std::any_of(policy.task_bindings.begin(),policy.task_bindings.end(),[&](const auto& binding){return binding.owner_id==owner&&task_seeds.at(binding.task_id)->core_profile;});
      const auto key = [&](const auto& grid) {
        const bool baseline_grid = preferred != preferred_grid.end() &&
            grid.first == preferred->second->process_rows && grid.second == preferred->second->process_cols;
        long double load=0,empty=0,orientation=0,transfer=0;
        if(independent||policy.operation_reuse)for(const auto& binding:policy.task_bindings)if(binding.owner_id==owner){
          const auto& seed=*task_seeds.at(binding.task_id);auto profile=*seed.profile;
          profile.nodes=nodes;profile.ranks=ranks;profile.process_rows=grid.first;profile.process_cols=grid.second;
          auto tile=profile.tile?profile.tile:budget.max_tile;
          for(const auto& shape:MatrixTaskShapes(*seed.task)){
            const auto inner=seed.task->operation==MatrixOperation::kSvd?std::min(shape.m,shape.n):shape.k;
            tile=std::min({tile,shape.m/grid.first,shape.n/grid.second,inner/grid.first,inner/grid.second});
          }
          tile=std::max<U64>(1,tile);
          for(const auto& shape:MatrixTaskShapes(*seed.task)){
            const auto mr=NativeAxis(shape.m,tile,grid.first,0),nc=NativeAxis(shape.n,tile,grid.second,0);
            const auto active=resource::CheckedMultiplyU64({std::min(grid.first,LifetimeDivideUp(shape.m,tile)),std::min(grid.second,LifetimeDivideUp(shape.n,tile))});
            const auto inner=seed.task->operation==MatrixOperation::kSvd?std::min(shape.m,shape.n):shape.k;
            if(rectangular_parent)load=std::max(load,static_cast<long double>(mr)*nc*16);
            else load+=static_cast<long double>(mr)*nc*inner;
            empty+=static_cast<long double>(ranks-active)/ranks;
            if(rectangular_parent&&seed.task->operation==MatrixOperation::kSvd&&IndependentRectangularFactorShape(shape.m,shape.n)) {
              // QR favors a flat grid; LQ favors a tall grid. This orders
              // legal candidates only; admission still checks the full peak.
              orientation+=shape.m>shape.n?grid.first>=grid.second:grid.first<=grid.second;
              const auto& core=seed.core_profile?*seed.core_profile:*seed.profile;
              if(core.ranks!=ranks||core.process_rows!=grid.first||core.process_cols!=grid.second)
                transfer+=static_cast<long double>(inner)*inner*16;
            }
          }
        }
        return std::make_tuple(rectangular_parent?empty:0,orientation,load,transfer,empty,!baseline_grid,
            std::max(grid.first, grid.second) - std::min(grid.first, grid.second), grid.first);
      };
      std::sort(grids.begin(), grids.end(), [&](const auto& a, const auto& b) { return key(a) < key(b); });
      U64 growth_limit=0;
      if(grow_core_memory&&!policy.operation_pool)for(const auto& binding:policy.task_bindings) {
        if(binding.owner_id!=owner)continue;
        const auto& seed=*task_seeds.at(binding.task_id);
        if(seed.task->operation!=MatrixOperation::kSvd)continue;
        if(seed.preserve_measured_core)continue;
        const auto& core=seed.core_profile?*seed.core_profile:*seed.profile;
        const U64 occupancy=std::min(density,core.ranks/core.nodes);
        growth_limit=std::max(growth_limit,nodes-LifetimeDivideUp(core.ranks,occupancy));
      }
      // First try every parent grid with unchanged core groups. Memory growth
      // is considered only after those fail; no numerical probes are run.
      for(U64 growth=0;growth<=growth_limit&&!selected;++growth) {
      if(policy.power_of_two_grids && growth) {
        bool changed_core=false;
        for(const auto& binding:policy.task_bindings) {
          if(binding.owner_id!=owner)continue;
          const auto& seed=*task_seeds.at(binding.task_id);
          if(seed.task->operation!=MatrixOperation::kSvd)continue;
          if(seed.preserve_measured_core)continue;
          const auto& core=seed.core_profile?*seed.core_profile:*seed.profile;
          const U64 occupancy=std::min(density,core.ranks/core.nodes);
          const U64 floor_nodes=LifetimeDivideUp(core.ranks,occupancy);
          changed_core=changed_core ||
              ResidentCoreGrowthNodes(floor_nodes,nodes,growth,true)!=
              ResidentCoreGrowthNodes(floor_nodes,nodes,growth-1,true);
        }
        if(!changed_core)continue;
      }
      for (const bool native : (policy.balanced_outputs ? std::vector<bool>{true,false} : std::vector<bool>{false})) {
      for (const auto& grid : grids) {
        bool legal = true;
        if (!budget.empty_tiles_qualified) for (const auto& entry : policy.task_bindings) {
          if (entry.owner_id != owner) continue;
          const auto& matrix = *task_seeds.at(entry.task_id)->task;
          for (const auto& shape : MatrixTaskShapes(matrix)) {
            const U64 inner = matrix.operation == MatrixOperation::kSvd ? std::min(shape.m, shape.n) : shape.k;
            legal = legal && std::min(shape.m, inner) >= grid.first && std::min(shape.n, inner) >= grid.second;
          }
        }
        if (!legal) continue;
        try {
          auto candidate = evaluate(owner, nodes, grid.first, grid.second,native,growth);
          if (geometry_only||(*std::max_element(candidate.rank_peak.begin(), candidate.rank_peak.end()) <= rank_ceiling &&
              *std::max_element(candidate.node_peak.begin(), candidate.node_peak.end()) <= node_ceiling)) {
            selected = std::move(candidate); break;
          }
        } catch (const local::ResourceLimit&) {
          // A local byte bound can overflow in a small group yet fit after
          // growth. Invalid input/geometry errors retain their distinct type.
        }
      }
      if(selected) break;
      }
      }
    }
    if (!selected) throw local::ResourceLimit("resident owner " + std::to_string(owner) +
        (policy.power_of_two_grids ?
            " cannot fit full rank/node memory on power-of-two grids within the configured node cap" :
            " cannot fit full rank/node memory in any legal group within the configured node cap"));
    total_nodes = resource::CheckedAddU64({total_nodes, selected->owner.nodes});
    chosen.emplace(owner, std::move(*selected));
  }
  std::map<U64,U64> offsets;
  std::optional<SharedNativeAdmission> shared;
  if(policy.operation_reuse) {
    if(!geometry_only)shared.emplace(request,density,rank_ceiling,node_ceiling,chosen.begin()->second.common_peak);
    std::map<U64,std::set<U64>> conflicts;
    const auto conflict=[&](const std::vector<U64>& active) {
      for(auto a:active)for(auto b:active)if(a!=b)conflicts[a].insert(b);
    };
    for(const auto& stage:request.stages) {std::vector<U64> active;for(const auto& task:stage.tasks)active.push_back(bindings.at(task.id)->owner_id);conflict(active);}
    for(const auto& phase:request.native_resident_memory.phases) {auto active=phase.gate_owner_ids;for(auto task:phase.task_ids)active.push_back(bindings.at(task)->owner_id);
      if(policy.independent_residency&&!policy.operation_pool)for(const auto& tensor:phase.tensors)active.push_back(tensor.owner_id);
      conflict(active);}
    for(const auto& pair:policy.storage_conflicts){ResidentRequire(owner_ids.count(pair[0])&&owner_ids.count(pair[1])&&pair[0]!=pair[1],"invalid independent storage conflict");conflict({pair[0],pair[1]});}
    auto order=policy.owner_ids;
    std::sort(order.begin(),order.end(),[&](auto a,auto b) {
      return std::make_tuple(chosen.at(a).owner.nodes,conflicts[a].size(),std::numeric_limits<U64>::max()-a)>
             std::make_tuple(chosen.at(b).owner.nodes,conflicts[b].size(),std::numeric_limits<U64>::max()-b);
    });
    total_nodes=0;
    for(auto owner:order) {
      const auto& group=chosen.at(owner);bool placed=false;
      for(U64 offset=0;offset+group.owner.nodes<=policy.maximum_nodes;++offset) {
        bool legal=true;for(auto other:conflicts[owner]) {const auto at=offsets.find(other);if(at!=offsets.end())legal=legal&&(offset+group.owner.nodes<=at->second||at->second+chosen.at(other).owner.nodes<=offset);}
        if(!legal||(shared&&!shared->Add(group.phase_peaks,offset,false)))continue;
        ResidentRequire(!shared||shared->Add(group.phase_peaks,offset,true),"shared lifetime placement changed during commit");
        offsets.emplace(owner,offset);total_nodes=std::max(total_nodes,offset+group.owner.nodes);placed=true;break;
      }
      if(!placed)throw local::ResourceLimit("operation reuse cannot place concurrent work and live leases within rank/node caps");
    }
  }
  if (total_nodes > policy.maximum_nodes)
    throw local::ResourceLimit("joint resident owner memory minima exceed the allocation cap");
  ResourcePlan result;
  result.request = request;
  result.required_nodes = result.compute_nodes = total_nodes;
  result.ranks_per_node = density; result.threads_per_rank = threads;
  result.world_ranks = resource::CheckedMultiplyU64({total_nodes, density});
  result.rank_memory_ceiling = rank_ceiling; result.node_memory_ceiling = node_ceiling;
  U64 first_node = 0;
  for (const auto owner : policy.owner_ids) {
    auto& group = chosen.at(owner);
    if(policy.operation_reuse)first_node=offsets.at(owner);
    const U64 first_rank = resource::CheckedMultiplyU64({first_node, density});
    group.owner.first_node = first_node;
    for (auto& rank : group.owner.ranks) rank += first_rank;
    for (auto& task : group.tasks) {
      task.second.first_node = first_node;
      for (auto& rank : task.second.ranks) rank += first_rank;
      if(!task.second.core_svd.ranks.empty()) {
        task.second.core_svd.first_node=first_node;
        for(auto& rank:task.second.core_svd.ranks)rank+=first_rank;
      }
    }
    for (auto slice : group.slices) { if(policy.operation_pool)slice.rank=group.owner.ranks.at(slice.rank);else slice.rank += first_rank; result.mps_slices.push_back(slice); }
    result.resident_owners.push_back(group.owner);
    if(!policy.operation_reuse) {
      result.rank_peak_bytes.insert(result.rank_peak_bytes.end(), group.rank_peak.begin(), group.rank_peak.end());
      result.node_peak_bytes.insert(result.node_peak_bytes.end(), group.node_peak.begin(), group.node_peak.end());
      for(auto peak:group.native_peaks){peak.rank+=first_rank;result.native_memory_peaks.push_back(peak);}
    }
    first_node += group.owner.nodes;
  }
  if(shared)shared->Publish(result,baseline);
  // Canonical block-major storage order is consumed by source/candidate import.
  std::sort(result.mps_slices.begin(), result.mps_slices.end(), [](const auto& a, const auto& b) {
    return std::tie(a.candidate, a.block_id, a.physical_begin) < std::tie(b.candidate, b.block_id, b.physical_begin);
  });
  for (const auto& stage : request.stages) {
    PlannedStage planned{stage.id, total_nodes, {}};
    for (const auto& task : stage.tasks)
      planned.tasks.push_back(chosen.at(bindings.at(task.id)->owner_id).tasks.at(task.id));
    result.stages.push_back(std::move(planned));
  }
  return result;
}
}  // namespace sam::lingsheng::detail
#endif

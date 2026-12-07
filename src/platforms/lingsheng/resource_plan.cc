#include "platforms/lingsheng/resource_plan.h"
#include "platforms/lingsheng/resident_resource_planner.h"
#include "platforms/lingsheng/detail/resident_geometry_proposal.h"

#include "core/checked_arithmetic.h"
#include "profiling/profile_capacity.h"
#include "core/local_errors.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

namespace sam::lingsheng {
namespace {
using U64 = std::uint64_t;
using sam::resource::CheckedAddU64;
using sam::local::LocalInputError;
using sam::local::ResourceLimit;
constexpr U64 kScalarBytes = 16;
constexpr U64 kMpiIntMax = 2147483647;

U64 Mul(U64 a, U64 b) {
  if (b && a > std::numeric_limits<U64>::max() / b) {
    throw ResourceLimit("resource byte/count multiplication overflow");
  }
  return a * b;
}

U64 DivUp(U64 a, U64 b) { return a / b + (a % b != 0); }

void Require(bool condition, const char* message) {
  if (!condition) throw LocalInputError(message);
}

void CheckId(U64 id, std::set<U64>* seen) {
  Require(id != 0 && seen->insert(id).second, "zero or duplicate stable ID");
}

void ValidateProfiles(const std::vector<NrtProfile>& profiles,
                      const PlatformBudget& budget, U64 minimum_ranks=4) {
  Require(!profiles.empty(), "profile table is empty");
  U64 previous = 0;
  for (const auto& p : profiles) {
    Require(p.upper_shape_size && p.upper_shape_size >= previous, "profile bounds must not decrease");
    Require(p.upper_shape_size <= budget.max_matrix_dimension,
            "profile shape exceeds backend dimension range");
    Require(p.nodes && p.ranks >= minimum_ranks && p.threads && p.process_rows && p.process_cols,
            "invalid N/R/T or grid (below qualified minimum)");
    Require(p.ranks <= kMpiIntMax && p.ranks % p.nodes == 0,
            "profile requires integral whole-node rank density");
    Require(Mul(p.process_rows, p.process_cols) == p.ranks, "invalid process grid");
    Require(Mul(p.ranks / p.nodes, CheckedAddU64({p.threads, budget.auxiliary_threads}))
                <= budget.node_cpus, "profile exceeds node CPU capacity");
    Require(std::isfinite(p.measured_seconds)&&p.measured_seconds>=0,"invalid profile measurement time");
    Require(!p.measured_seconds || (!p.provenance.empty()&&p.measured_m&&p.measured_n),
        "measured profile requires provenance and exact reference axes");
    Require(p.measured_m<=budget.max_matrix_dimension&&p.measured_n<=budget.max_matrix_dimension&&
        p.measured_k<=budget.max_matrix_dimension,"profile reference axes exceed backend limits");
    Require(p.measured_seconds || (!p.measured_m&&!p.measured_n&&!p.measured_k),
        "profile reference axes require a measured time");
    Require(!p.tile||p.tile<=budget.max_tile,"profile tile exceeds platform maximum");
    previous = p.upper_shape_size;
  }
}

void ValidateRequest(const ResourcePlanRequest& r, bool allow_empty_stages = false) {
  detail::ValidateNativeMemoryPolicy(r);
  detail::ValidateResidentPolicyTemplate(r.resident);
  Require(!r.platform_id.empty() && !r.profile_id.empty(), "missing deployment identity");
  Require(r.svd_factor_policy=="legacy-v1"||r.svd_factor_policy=="rectangular-area-v1",
      "unknown rectangular factor resource policy");
  Require(r.svd_wide_route=="native-lq-v1"||r.svd_wide_route=="adjoint-qr-v1",
      "unknown wide SVD provider route");
  Require(r.svd_wide_route=="native-lq-v1"||r.svd_factor_policy=="rectangular-area-v1",
      "wide adjoint QR requires rectangular native lifetime authority");
  Require(r.resident_tensor_route=="legacy-frame-v1"||r.resident_tensor_route=="admitted-batch-v1",
      "unknown resident tensor route");
  Require(r.resident_tensor_route=="legacy-frame-v1"||(r.resident.version==1&&
      (allow_empty_stages||r.native_resident_memory.version==2)),
      "admitted tensor route requires resident-v2 lifetime authority");
  Require(r.center_contract_route=="natural-v1"||r.center_contract_route=="right-bond-panels-v1",
      "unknown center contraction route");
  Require(r.center_contract_route=="natural-v1"||(r.resident.version==1&&
      (allow_empty_stages||r.native_resident_memory.version==2)),
      "center panels require resident-v2 lifetime authority");
  Require(r.center_lq_route=="native-lq-v1"||r.center_lq_route=="adjoint-qr-v1",
      "unknown center LQ provider route");
  Require(r.center_lq_route=="native-lq-v1"||(r.resident.version==1&&
      (allow_empty_stages||r.native_resident_memory.version==2)),
      "center adjoint QR requires resident-v2 lifetime authority");
  Require(r.svd_factor_policy=="legacy-v1"||(r.resident.version==1&&
      (allow_empty_stages||r.native_resident_memory.version==2)),
      "rectangular factor planning requires resident-v2 lifetime authority");
  Require(r.gemm_profile_metric == "max-dimension-v1" ||
              r.gemm_profile_metric == "work-and-operands-v1",
          "unknown GEMM profile metric");
  Require(r.svd_core_profile_metric == "square-only-v1" ||
              r.svd_core_profile_metric == "area-equivalent-v1" ||
              r.svd_core_profile_metric == "fixed-core-v1",
          "unknown SVD core profile metric");
  Require(r.svd_core_profile_metric != "area-equivalent-v1" || !r.svd_core_profiles.empty(),
          "area-equivalent SVD selection requires a configured core profile table");
  const auto& b = r.budget;
  if (b.performance_profile_interval_capacity) {
    (void)benchmark::ValidateProfileIntervalCapacity(b.performance_profile_interval_capacity);
    Require(b.performance_profile_enabled || allow_empty_stages,
            "profile interval capacity requires enabled profiling");
  }
  Require(b.node_cpus && b.node_memory_bytes && b.rank_memory_bytes && b.max_tile &&
              b.max_matrix_dimension && b.max_matrix_dimension <= kMpiIntMax,
          "zero or unsupported platform limit");
  Require(std::isfinite(b.headroom_fraction) && b.headroom_fraction >= 0 &&
              b.headroom_fraction < 1, "invalid headroom fraction");
  ValidateProfiles(r.svd_profiles, b);
  ValidateProfiles(r.gemm_profiles, b);
  if (!r.svd_core_profiles.empty()) {
    ValidateProfiles(r.svd_core_profiles, b, 1);
    U64 previous = 0;
    for (const auto& profile : r.svd_core_profiles) {
      Require(profile.upper_shape_size > previous || (r.svd_factor_policy=="rectangular-area-v1"&&profile.upper_shape_size==previous), "core profile bounds must strictly increase outside rectangular policy");
      previous = profile.upper_shape_size;
    }
  }
  Require(r.svd_core_profile_metric!="fixed-core-v1" || (r.resident.version && r.svd_core_profiles.size()==1),
      "fixed-core-v1 requires resident execution and exactly one core profile");
  Require(allow_empty_stages || !r.stages.empty(), "no task stages");
  std::set<U64> stages, tasks;
  for (const auto& stage : r.stages) {
    CheckId(stage.id, &stages);
    Require(!stage.tasks.empty(), "empty task assignment");
    for (const auto& task : stage.tasks) {
      CheckId(task.id, &tasks);
      Require(task.operation == MatrixOperation::kSvd || task.operation == MatrixOperation::kGemm,
              "unknown matrix operation");
      Require(b.workspace_guard_bytes || task.workspace_guard_bytes,
              "task requires an explicit positive backend workspace ceiling");
      for (const auto& shape : MatrixTaskShapes(task)) {
        Require(shape.m && shape.n && shape.m <= b.max_matrix_dimension &&
                    shape.n <= b.max_matrix_dimension, "invalid matrix dimensions");
        if (task.operation == MatrixOperation::kSvd) {
          Require(shape.k == 0, "SVD k must be zero");
        } else {
          Require(shape.k && shape.k <= b.max_matrix_dimension, "invalid GEMM k");
        }
        // Aspect ratio is not a backend dimension or memory limit. Admit the
        // actual paired axes here; checked storage/workspace budgets below
        // remain authoritative for rectangular SVD and GEMM alike.
      }
    }
  }
  for (const auto* blocks : {&r.old_blocks, &r.candidate_blocks}) {
    std::set<U64> ids;
    for (const auto& block : *blocks) {
      CheckId(block.id, &ids);
      Require(block.left && block.physical && block.right, "zero MPS block dimension");
      Mul(Mul(Mul(block.left, block.right), kScalarBytes), block.physical);
    }
  }
}

U64 ProfileIndex(const MatrixTask& task, const std::vector<NrtProfile>& profiles,
                 const std::string& gemm_metric,U64 required_density=0,bool require_density_match=false,
                 bool operation_pool=false) {
  U64 index = 0;
  for (const auto& shape : MatrixTaskShapes(task)) {
    // Comparing cubes avoids rounding cbrt at inclusive profile boundaries.
    const long double m = shape.m, n = shape.n, k = shape.k;
    const long double work = m * n *
        (task.operation == MatrixOperation::kSvd ? std::min(m, n) : k);
    while (index < profiles.size()) {
      const long double s = profiles[index].upper_shape_size;
      // A thin GEMM need not use the large square-matrix communicator. Check
      // both arithmetic and operand traffic so a large low-k output cannot
      // masquerade as a tiny matrix. Exact padded bytes/workspaces are still
      // checked by PlanTask and resident admission before any allocation.
      const bool fits = task.operation == MatrixOperation::kSvd
          ? work <= s * s * s
          : gemm_metric == "work-and-operands-v1"
              ? work <= s * s * s && m*n + m*k + n*k <= 3*s*s
              : std::max({shape.m, shape.n, shape.k}) <= profiles[index].upper_shape_size;
      // A measured rectangle is an exact-shape record, not a square tier.
      const auto& reference=profiles[index];
      const bool eligible=!operation_pool||task.operation!=MatrixOperation::kSvd||
          !reference.measured_seconds||reference.measured_m==reference.measured_n||
          (reference.measured_m==shape.m&&reference.measured_n==shape.n&&reference.measured_k==shape.k);
      if (fits&&eligible) break;
      ++index;
    }
    if (index == profiles.size()) {
      throw ResourceLimit("shape exceeds configured profile range");
    }
  }
  // Same-tier candidates can be compared by timing only for the exact
  // measured operation. Other shapes keep deterministic deployment order.
  const auto shapes=MatrixTaskShapes(task);
  if(shapes.size()==1) {
    auto shape=shapes.front();
    if(task.operation==MatrixOperation::kSvd){const auto core=platform::ScalapackSvdCoreShape({shape.m,shape.n});shape.m=core[0];shape.n=core[1];}
    U64 chosen=index;
    double best=std::numeric_limits<double>::infinity();
    for(U64 i=index;i<profiles.size()&&profiles[i].upper_shape_size==profiles[index].upper_shape_size;++i) {
      const auto& p=profiles[i];
      // A prefix subgroup inherits world rank density. A timing measured
      // with different node occupancy cannot rank that adapted placement.
      if(require_density_match&&(!required_density||p.ranks/p.nodes!=required_density))continue;
      if(p.measured_seconds&&p.measured_m==shape.m&&p.measured_n==shape.n&&p.measured_k==shape.k&&p.measured_seconds<best) {
        best=p.measured_seconds;chosen=i;
      }
    }
    index=chosen;
  }
  return index;
}

// Old plans retain square-only selection. Area selection compares mn with D^2
// exactly, and never substitutes square tensor sizes in the memory authority.
std::optional<U64> CoreBandIndex(const ResourcePlanRequest& request, const MatrixTask& task) {
  if (task.operation != MatrixOperation::kSvd || request.svd_core_profiles.empty()) return std::nullopt;
  std::vector<MatrixShape> cores;
  if (request.native_resident_memory.version == 2) {
    const auto binding = std::find_if(request.resident.task_bindings.begin(), request.resident.task_bindings.end(),
        [&](const auto& value) { return value.task_id == task.id; });
    Require(binding != request.resident.task_bindings.end(), "core profile task has no tensor bounds");
    cores = detail::NativeSvdCoreBounds(task, binding->memory);
  } else {
    // Only square direct tasks are eligible without native balanced-route evidence.
    cores = MatrixTaskShapes(task);
  }
  const auto& band = request.svd_core_profiles;
  if (request.svd_core_profile_metric == "area-equivalent-v1") {
    U64 area = 0;
    for (const auto& shape : cores) area = std::max(area, Mul(shape.m, shape.n));
    if (area > Mul(band.back().upper_shape_size, band.back().upper_shape_size))
      throw ResourceLimit("area-equivalent SVD core exceeds configured profile range; extend the tested resource table");
    if (area < Mul(band.front().upper_shape_size, band.front().upper_shape_size)) return std::nullopt;
    for (U64 i = 0; i < band.size(); ++i)
      if (area <= Mul(band[i].upper_shape_size, band[i].upper_shape_size)) return i;
    throw local::InternalFault("area core profile selection failed");
  }
  MatrixShape largest{};
  long double maximum = -1;
  for (const auto& shape : cores) {
    const long double work = static_cast<long double>(shape.m) * shape.n * std::min(shape.m, shape.n);
    if (work > maximum) { maximum = work; largest = shape; }
  }
  if (largest.m != largest.n || largest.m < band.front().upper_shape_size ||
      largest.m > band.back().upper_shape_size) return std::nullopt;
  for (U64 i = 0; i < band.size(); ++i) if (largest.m <= band[i].upper_shape_size) return i;
  throw local::InternalFault("core profile range selection failed");
}

// Use the existing square tier tables, preserving their indices/provenance.
// The optional large-core band has a lower as well as an upper boundary: a
// tiny core must keep the small SVD tier instead of inheriting the band's N/R.
std::pair<const NrtProfile*,U64> SquareResource(const ResourcePlanRequest& r,U64 dimension,bool compare_parent_measurements=true) {
  if(!r.svd_core_profiles.empty()&&dimension>=r.svd_core_profiles.front().upper_shape_size) {
    for(U64 i=0;i<r.svd_core_profiles.size();++i)
      if(dimension<=r.svd_core_profiles[i].upper_shape_size)
        return {&r.svd_core_profiles[i],r.svd_profiles.size()+i};
    throw ResourceLimit("square factor tier exceeds configured core profile range");
  }
  if(!compare_parent_measurements){for(U64 i=0;i<r.svd_profiles.size();++i)if(dimension<=r.svd_profiles[i].upper_shape_size&&
      (!r.resident.operation_pool||!r.svd_profiles[i].measured_seconds||r.svd_profiles[i].measured_m==r.svd_profiles[i].measured_n))return {&r.svd_profiles[i],i};
    throw ResourceLimit("square core exceeds configured profile range");}
  MatrixTask square{1,MatrixOperation::kSvd,dimension,dimension,0,0};
  const auto index=ProfileIndex(square,r.svd_profiles,r.gemm_profile_metric,
      r.resident.ranks_per_node,true,r.resident.operation_pool);
  return {&r.svd_profiles[index],index};
}

// A ceiling for the most loaded rank, including edge-tile padding.
U64 LocalBytes(U64 rows, U64 cols, const PlannedTask& p) {
  const U64 local_rows = Mul(DivUp(DivUp(rows, p.tile), p.process_rows), p.tile);
  const U64 local_cols = Mul(DivUp(DivUp(cols, p.tile), p.process_cols), p.tile);
  return Mul(Mul(local_rows, local_cols), kScalarBytes);
}

PlannedTask PlanTask(const MatrixTask& task, const NrtProfile& profile,
                     U64 index, U64 first_node, const PlatformBudget& budget) {
  PlannedTask p;
  p.id = task.id; p.profile_index = index; p.first_node = first_node;
  p.nodes = profile.nodes; p.threads = profile.threads;
  p.resident_guard_bytes = task.resident_guard_bytes;
  p.process_rows = profile.process_rows; p.process_cols = profile.process_cols;
  const auto shapes = MatrixTaskShapes(task);
  U64 legal_tile = profile.tile?profile.tile:budget.max_tile;
  for (const auto& shape : shapes) {
    const U64 inner = task.operation == MatrixOperation::kSvd
                          ? std::min(shape.m, shape.n) : shape.k;
    legal_tile = std::min({legal_tile, shape.m / p.process_rows,
        shape.n / p.process_cols, inner / p.process_rows, inner / p.process_cols});
  }
  p.empty_tiles = legal_tile == 0;
  Require(!p.empty_tiles || budget.empty_tiles_qualified, "empty-tile backend path is unqualified");
  p.tile = std::max<U64>(1, legal_tile);
  p.workspace_bytes_per_rank = CheckedAddU64({budget.workspace_guard_bytes, task.workspace_guard_bytes});
  for (const auto& shape : shapes) {
    const U64 inner = task.operation == MatrixOperation::kSvd
                          ? std::min(shape.m, shape.n) : shape.k;
    const U64 a = LocalBytes(shape.m, shape.n, p);
    const U64 u = LocalBytes(shape.m, inner, p);
    const U64 v = LocalBytes(inner, shape.n, p);
    U64 factors = CheckedAddU64({a, u, v});
    if (task.operation == MatrixOperation::kSvd) {
      // Full economy factors and replicated singular values are independent of chi.
      factors = CheckedAddU64({factors, Mul(inner, 8)});
    }
    const U64 redistribution = Mul(task.operation == MatrixOperation::kSvd ? a : factors, 2);
    p.matrix_factor_bytes_per_rank = std::max(p.matrix_factor_bytes_per_rank, factors);
    p.redistribution_bytes_per_rank = std::max(p.redistribution_bytes_per_rank, redistribution);
    // Components can peak at different steps; only coexisting buffers are added.
    p.temporary_bytes_per_rank = std::max(p.temporary_bytes_per_rank,
        CheckedAddU64({factors, redistribution, p.workspace_bytes_per_rank}));
  }
  return p;
}

U64 Ceiling(U64 memory, double headroom) {
  if (headroom == 0) return memory;
  const long double bytes = static_cast<long double>(memory) * (1.0L - headroom);
  // UINT64_MAX may round up to 2^64 when long double has only 53 value bits.
  // Reject that ambiguous boundary before conversion; 2^64 is exactly representable.
  if (!std::isfinite(bytes) || bytes < 0 || bytes >= 0x1p64L) {
    throw ResourceLimit("headroom-adjusted memory ceiling is not representable");
  }
  // Conversion truncates nonnegative values, without a platform-specific floorl ABI.
  return std::min(memory, static_cast<U64>(bytes));
}

// Timing is applicable only to an unchanged realizable child configuration.
// The launch may have more ranks per node; unused slots do not change the
// child's measured occupancy. Share the actual launch-density authority with
// the resident planner instead of filtering by equality to the parent density.
bool MeasuredCoreRealizable(const ResourcePlanRequest& request,
    const std::vector<detail::ResidentTaskSeed>& seeds,U64 selected,
    const NrtProfile& profile) {
  auto trial=seeds;trial[selected].core_profile=&profile;trial[selected].preserve_measured_core=true;
  detail::ResidentLaunchGeometry launch;
  try{launch=detail::ResolveResidentLaunchGeometry(request,trial);}
  catch(const LocalInputError&){return false;}catch(const ResourceLimit&){return false;}
  if(request.resident.power_of_two_grids&&!detail::ResidentPowerOfTwo(launch.density))return false;
  std::map<U64,U64> minimum;
  for(auto owner:request.resident.owner_ids)minimum[owner]=DivUp(4,launch.density);
  for(const auto& seed:trial){
    const auto binding=std::find_if(request.resident.task_bindings.begin(),request.resident.task_bindings.end(),[&](const auto& value){return value.task_id==seed.task->id;});
    Require(binding!=request.resident.task_bindings.end(),"measured core task has no owner binding");
    auto& nodes=minimum[binding->owner_id];nodes=std::max({nodes,seed.profile->nodes,DivUp(seed.profile->ranks,launch.density)});
    if(!seed.core_profile)continue;
    const auto& core=*seed.core_profile;const auto occupancy=core.ranks/core.nodes;
    nodes=std::max({nodes,core.nodes,DivUp(core.ranks,std::min(launch.density,occupancy))});
    if(!seed.preserve_measured_core)continue;
    if(request.resident.operation_pool&&(occupancy>seed.profile->ranks/seed.profile->nodes||core.nodes>seed.profile->nodes||core.threads>seed.profile->threads))return false;
    if(occupancy>launch.density||!core.tile||core.tile>request.budget.max_tile)return false;
    if(request.resident.power_of_two_grids&&(!detail::ResidentPowerOfTwo(core.process_rows)||!detail::ResidentPowerOfTwo(core.process_cols)))return false;
    for(const auto& shape:detail::NativeSvdCoreBounds(*seed.task,binding->memory)){
      const auto k=std::min(shape.m,shape.n);
      if(!request.resident.operation_pool&&core.tile>std::min({shape.m/core.process_rows,shape.n/core.process_cols,k/core.process_rows,k/core.process_cols}))return false;
    }
  }
  U64 total=0;
  if(request.resident.operation_reuse) {
    // This selector checks necessary profile/concurrency floors only. The
    // shared physical placer remains the authority for rank/node live peaks;
    // a selected measured child is never silently grown to evade admission.
    std::map<U64,U64> owners;for(const auto& binding:request.resident.task_bindings)owners.emplace(binding.task_id,binding.owner_id);
    for(const auto& entry:minimum)total=std::max(total,entry.second);
    const auto concurrent=[&](std::set<U64> active) {U64 nodes=0;for(auto owner:active)nodes=CheckedAddU64({nodes,minimum.at(owner)});total=std::max(total,nodes);};
    for(const auto& stage:request.stages) {std::set<U64> active;for(const auto& task:stage.tasks)active.insert(owners.at(task.id));concurrent(std::move(active));}
    for(const auto& phase:request.native_resident_memory.phases) {std::set<U64> active(phase.gate_owner_ids.begin(),phase.gate_owner_ids.end());for(auto task:phase.task_ids)active.insert(owners.at(task));concurrent(std::move(active));}
  } else for(const auto& entry:minimum)total=CheckedAddU64({total,entry.second});
  return total<=request.resident.maximum_nodes;
}

void SelectMeasuredRectangularCores(const ResourcePlanRequest& request,
    std::vector<detail::ResidentTaskSeed>* seeds) {
  if(request.svd_core_profile_metric=="fixed-core-v1")return;
  if(request.svd_factor_policy!="rectangular-area-v1")return;
  for(U64 j=0;j<seeds->size();++j){auto& seed=seeds->at(j);if(!seed.core_profile)continue;
    U64 dimension=0;for(const auto& shape:MatrixTaskShapes(*seed.task))dimension=std::max(dimension,std::min(shape.m,shape.n));
    const bool band=seed.core_profile_index>=request.svd_profiles.size();
    const auto& profiles=band?request.svd_core_profiles:request.svd_profiles;
    const U64 offset=band?request.svd_profiles.size():0,start=seed.core_profile_index-offset;
    const auto upper=profiles[start].upper_shape_size;U64 chosen=start;double best=std::numeric_limits<double>::infinity();bool best_exact=false;
    const auto binding=std::find_if(request.resident.task_bindings.begin(),request.resident.task_bindings.end(),[&](const auto& b){return b.task_id==seed.task->id;});
    Require(binding!=request.resident.task_bindings.end(),"core reference has no task binding");
    const auto core_shapes=detail::NativeSvdCoreBounds(*seed.task,binding->memory);
    U64 begin=start;
    // An exact square may originally select the faster D8 record. Its bank
    // can require the earlier D4 alternative from the same measured tier.
    if(request.resident.operation_pool)while(begin&&profiles[begin-1].upper_shape_size==upper)--begin;
    for(U64 i=begin;i<profiles.size()&&profiles[i].upper_shape_size==upper;++i){const auto& p=profiles[i];
      const bool exact=std::all_of(core_shapes.begin(),core_shapes.end(),[&](const auto& s){return s.m==p.measured_m&&s.n==p.measured_n&&s.k==p.measured_k;});
      const auto parent_shapes=MatrixTaskShapes(*seed.task);
      const bool exact_parent=std::all_of(parent_shapes.begin(),parent_shapes.end(),[&](const auto& s){return s.m==p.measured_m&&s.n==p.measured_n&&s.k==p.measured_k;});
      if(request.resident.operation_pool&&p.measured_m!=p.measured_n&&!exact_parent)continue;
      const double score=request.resident.operation_pool&&!exact?static_cast<double>(i-begin):p.measured_seconds;
      const bool better=request.resident.operation_pool?
          (!std::isfinite(best)||(exact&&!best_exact)||(exact==best_exact&&score<best)):score<best;
      if(p.measured_seconds>0&&(request.resident.operation_pool||(p.measured_m==dimension&&p.measured_n==dimension))&&p.measured_k==0&&better&&
          MeasuredCoreRealizable(request,*seeds,j,p)){chosen=i;best=score;best_exact=exact;}
    }
    if(request.resident.operation_pool&&profiles[start].measured_seconds>0&&!std::isfinite(best))
      throw ResourceLimit("no compatible recorded core N/R/T/grid fits active parent occupancy");
    seed.core_profile=&profiles[chosen];seed.core_profile_index=offset+chosen;
    seed.preserve_measured_core=std::isfinite(best);
    if(request.resident.operation_pool) {
      const auto& core=*seed.core_profile;const auto& parent=*seed.profile;
      if(core.ranks/core.nodes>parent.ranks/parent.nodes||core.nodes>parent.nodes||core.threads>parent.threads)
        throw ResourceLimit("selected core N/R/T has no occupancy-preserving parent subset; configure a compatible recorded alternative");
    }
  }
}

void AddStorageNode(ResourcePlan* p, U64 baseline) {
  if (Mul(CheckedAddU64({p->required_nodes, 1}), p->ranks_per_node) > kMpiIntMax) {
    throw ResourceLimit("MPI world exceeds backend integer range");
  }
  ++p->required_nodes;
  p->world_ranks = Mul(p->required_nodes, p->ranks_per_node);
  p->rank_peak_bytes.insert(p->rank_peak_bytes.end(), p->ranks_per_node, baseline);
  p->node_peak_bytes.push_back(Mul(baseline, p->ranks_per_node));
}

void PlaceBlocks(const std::vector<MpsBlockBound>& blocks, bool candidate,
                 U64 baseline, ResourcePlan* p) {
  for (const auto& block : blocks) {
    const U64 unit = Mul(Mul(block.left, block.right), kScalarBytes);
    const U64 live_unit = Mul(2, unit);
    if (live_unit > p->rank_memory_ceiling - baseline ||
        live_unit > p->node_memory_ceiling - Mul(baseline, p->ranks_per_node)) {
      throw ResourceLimit("one physical-axis slice cannot fit on a storage node");
    }
    // The persistent MPS bridge requires equal non-final physical-axis tiles.
    // Select one tile that fits a fresh node, then retain it across all owners.
    const U64 tile = std::min({block.physical,
        (p->rank_memory_ceiling - baseline) / live_unit,
        (p->node_memory_ceiling - Mul(baseline, p->ranks_per_node)) / live_unit});
    U64 begin = 0, rank = 0;
    while (begin < block.physical) {
      if (rank == p->world_ranks) AddStorageNode(p, baseline);
      const U64 node = rank / p->ranks_per_node;
      const U64 count = std::min(tile, block.physical - begin);
      const U64 bytes = Mul(unit, count);
      // The source is accounted separately. The target and its padded physical
      // matrix bridge coexist, including a possibly shorter final tensor tile.
      const U64 charge = CheckedAddU64({bytes, Mul(unit, tile)});
      if (charge <= p->rank_memory_ceiling - p->rank_peak_bytes[rank] &&
          charge <= p->node_memory_ceiling - p->node_peak_bytes[node]) {
        p->mps_slices.push_back({candidate, block.id, begin, count, rank, bytes});
        p->rank_peak_bytes[rank] = CheckedAddU64({p->rank_peak_bytes[rank], charge});
        p->node_peak_bytes[node] = CheckedAddU64({p->node_peak_bytes[node], charge});
        begin += count;
      }
      ++rank;
    }
  }
}
}  // namespace

std::uint64_t CeilSqrtMatrixArea(U64 m,U64 n) {
  Require(m&&n,"area lookup requires positive dimensions");
  const auto area=Mul(m,n);U64 low=1,high=std::min<U64>(area,U64{1}<<32);
  while(low<high){const auto middle=low+(high-low)/2;
    // middle^2 >= area, without squaring the 2^32 endpoint.
    if(middle>=DivUp(area,middle))high=middle;else low=middle+1;
  }
  return low;
}
bool IndependentRectangularFactorShape(U64 m,U64 n) {
  Require(m&&n,"rectangular policy requires positive dimensions");
  const auto lo=std::min(m,n),hi=std::max(m,n);
  return hi/lo>8||(hi/lo==8&&hi%lo!=0);
}

std::vector<MatrixShape> MatrixTaskShapes(const MatrixTask& task) {
  std::vector<MatrixShape> shapes = {{task.m, task.n, task.k}};
  shapes.insert(shapes.end(), task.subsequent_shapes.begin(), task.subsequent_shapes.end());
  return shapes;
}

bool MatrixTaskAdmitsShape(const MatrixTask& task, std::uint64_t m,
                           std::uint64_t n, std::uint64_t k) {
  for (const auto& shape : MatrixTaskShapes(task)) {
    if (m <= shape.m && n <= shape.n && k <= shape.k) return true;
  }
  return false;
}

namespace detail {
// Shared by the deployment-template parser; complete execution still uses Build.
void ValidateResourcePlanRequestTemplate(const ResourcePlanRequest& request) {
  ValidateRequest(request, true);
}
}  // namespace detail

std::uint64_t DeploymentMemoryCeiling(std::uint64_t memory, double headroom) {
  Require(std::isfinite(headroom) && headroom >= 0 && headroom < 1,
          "invalid headroom fraction");
  return Ceiling(memory, headroom);
}

namespace {
ResourcePlan BuildResourcePlanImpl(const ResourcePlanRequest& request,bool geometry_only) {
  Require(!request.requires_site_configuration, "deployment requires verified site configuration");
  ValidateRequest(request);
  ResourcePlan p;
  const auto& b = request.budget;
  p.node_memory_ceiling = Ceiling(b.node_memory_bytes, b.headroom_fraction);
  p.rank_memory_ceiling = request.native_resident_memory.memory_admission_policy=="node-total-v1"
      ? p.node_memory_ceiling : Ceiling(b.rank_memory_bytes, b.headroom_fraction);
  if (request.resident.version) {
    std::vector<detail::ResidentTaskSeed> seeds;
    for (const auto& stage : request.stages) for (const auto& task : stage.tasks) {
      const auto& profiles = task.operation == MatrixOperation::kSvd ? request.svd_profiles : request.gemm_profiles;
      const auto shapes=MatrixTaskShapes(task);
      // Keep an explicit calibrated child independent of parent placement.
      // Owner expansion and all native memory/NUMA admission remain authoritative.
      if(task.operation==MatrixOperation::kSvd&&request.svd_core_profile_metric=="fixed-core-v1") {
        const auto index=ProfileIndex(task,profiles,request.gemm_profile_metric,
            request.resident.ranks_per_node,true,request.resident.operation_pool);
        seeds.push_back({&task,&profiles[index],index,stage.id,true,
            &request.svd_core_profiles.front(),profiles.size(),true});
        continue;
      }
      if(request.svd_factor_policy=="rectangular-area-v1"&&task.operation==MatrixOperation::kSvd&&
          std::any_of(shapes.begin(),shapes.end(),[](const auto& s){return IndependentRectangularFactorShape(s.m,s.n);})) {
        U64 parent_dimension=0,core_dimension=0;
        for(const auto& shape:shapes){parent_dimension=std::max(parent_dimension,CeilSqrtMatrixArea(shape.m,shape.n));
          core_dimension=std::max(core_dimension,std::min(shape.m,shape.n));}
        const auto parent=SquareResource(request,parent_dimension),core=SquareResource(request,core_dimension,false);
        seeds.push_back({&task,parent.first,parent.second,stage.id,true,core.first,core.second});
        continue;
      }
      const auto band = request.native_resident_memory.version == 2 ? CoreBandIndex(request, task) : std::nullopt;
      if (band) seeds.push_back({&task, &request.svd_core_profiles[*band], profiles.size() + *band, stage.id, true});
      else {
        const auto index = ProfileIndex(task, profiles, request.gemm_profile_metric,
            request.resident.ranks_per_node, request.native_resident_memory.version==2,request.resident.operation_pool);
        seeds.push_back({&task, &profiles[index], index, stage.id});
      }
    }
    if(request.resident.operation_pool) {
      // Save each task's shape-selected solver reference before promoting
      // its persistent bank. Square/direct SVDs need this just as QR/LQ do.
      for(auto& seed:seeds)if(seed.task->operation==MatrixOperation::kSvd&&!seed.core_profile) {
        seed.core_profile=seed.profile;seed.core_profile_index=seed.profile_index;
        seed.preserve_core_occupancy=true;
      }
      std::map<U64,std::pair<const NrtProfile*,U64>> parents;
      const auto owner=[&](U64 task){for(const auto& binding:request.resident.task_bindings)if(binding.task_id==task)return binding.owner_id;throw LocalInputError("operation pool task has no binding");};
      for(const auto& seed:seeds)if(seed.task->operation==MatrixOperation::kSvd) {
        auto& parent=parents[owner(seed.task->id)];
        if(!parent.first||std::tie(seed.profile->nodes,seed.profile->ranks,seed.profile->upper_shape_size)>
            std::tie(parent.first->nodes,parent.first->ranks,parent.first->upper_shape_size))parent={seed.profile,seed.profile_index};
      }
      for(auto& seed:seeds) {
        const auto parent=parents.find(owner(seed.task->id));if(parent==parents.end())continue;
        seed.profile=parent->second.first;
        if(seed.task->operation==MatrixOperation::kSvd)seed.profile_index=parent->second.second;
      }
    }
    SelectMeasuredRectangularCores(request,&seeds);
    return detail::BuildResidentResourcePlan(request, seeds,
        p.rank_memory_ceiling, p.node_memory_ceiling,
        [&](const auto& task, const auto& profile, U64 index) {
          return PlanTask(task, profile, index, 0, b);
        },geometry_only);
  }
  p.request = request;
  for (const auto& stage : request.stages) {
    PlannedStage planned;
    planned.id = stage.id;
    for (const auto& task : stage.tasks) {
      const auto& profiles = task.operation == MatrixOperation::kSvd ? request.svd_profiles : request.gemm_profiles;
      const auto index = ProfileIndex(task, profiles, request.gemm_profile_metric);
      const auto& profile = profiles[index];
      planned.tasks.push_back(PlanTask(task, profile, index, planned.compute_nodes, b));
      planned.compute_nodes = CheckedAddU64({planned.compute_nodes, profile.nodes});
      p.ranks_per_node = std::max(p.ranks_per_node, profile.ranks / profile.nodes);
      p.threads_per_rank = std::max(p.threads_per_rank, profile.threads);
    }
    p.compute_nodes = std::max(p.compute_nodes, planned.compute_nodes);
    p.stages.push_back(std::move(planned));
  }
  Require(Mul(p.ranks_per_node, CheckedAddU64({p.threads_per_rank, b.auxiliary_threads})) <= b.node_cpus,
          "uniform MPI pool exceeds node CPU capacity");
  p.required_nodes = p.compute_nodes;
  p.world_ranks = Mul(p.required_nodes, p.ranks_per_node);
  Require(p.world_ranks <= kMpiIntMax, "MPI world exceeds backend integer range");
  const U64 overhead = CheckedAddU64({b.runtime_guard_bytes, b.communication_guard_bytes});
  const U64 baseline = CheckedAddU64({overhead, request.world_temporary_bytes_per_rank});
  if (baseline > p.rank_memory_ceiling || Mul(baseline, p.ranks_per_node) > p.node_memory_ceiling) {
    throw ResourceLimit("runtime and world temporary memory exceed memory ceiling");
  }
  p.rank_peak_bytes.assign(p.world_ranks, baseline);
  for (auto& stage : p.stages) {
    const auto& input_stage = *std::find_if(request.stages.begin(),request.stages.end(),
        [&](const TaskStage& value){return value.id==stage.id;});
    std::vector<U64> stage_peak(p.world_ranks, overhead);
    std::set<U64> inherited_ranks;
    for (const auto& retained : input_stage.inherited_resident) {
      Require(retained.rank < p.world_ranks &&
              inherited_ranks.insert(retained.rank).second,
              "invalid or repeated inherited resident owner");
      stage_peak[retained.rank] = CheckedAddU64({overhead,retained.bytes});
    }
    for (auto& task : stage.tasks) {
      const U64 density = Mul(task.process_rows, task.process_cols) / task.nodes;
      for (U64 n = 0; n < task.nodes; ++n) {
        for (U64 slot = 0; slot < density; ++slot) {
          const U64 rank = Mul(task.first_node + n, p.ranks_per_node) + slot;
          task.ranks.push_back(rank);
          stage_peak[rank] = CheckedAddU64({stage_peak[rank],
              task.temporary_bytes_per_rank, task.resident_guard_bytes});
        }
      }
    }
    for (U64 rank=0;rank<p.world_ranks;++rank)
      p.rank_peak_bytes[rank]=std::max(p.rank_peak_bytes[rank],stage_peak[rank]);
  }
  p.node_peak_bytes.assign(p.required_nodes, 0);
  for (U64 rank = 0; rank < p.world_ranks; ++rank) {
    if (p.rank_peak_bytes[rank] > p.rank_memory_ceiling) throw ResourceLimit("task exceeds per-rank memory ceiling");
    auto& node = p.node_peak_bytes[rank / p.ranks_per_node];
    node = CheckedAddU64({node, p.rank_peak_bytes[rank]});
    if (node > p.node_memory_ceiling) throw ResourceLimit("concurrent ranks exceed node memory ceiling");
  }
  PlaceBlocks(request.old_blocks, false, baseline, &p);
  PlaceBlocks(request.candidate_blocks, true, baseline, &p);
  if(request.native_resident_memory.version) {
    const U64 tile=std::min<U64>(64,b.max_tile);
    std::map<U64,std::set<U64>> owner_sets;
    for(const auto& slice:p.mps_slices)if(!slice.candidate)
      owner_sets[slice.block_id].insert(slice.rank);
    std::vector<detail::NativeMemoryEnvelope> envelopes(p.world_ranks);
    std::set<std::vector<U64>> pools;
    for(const auto& entry:owner_sets) {
      const std::vector<U64> owners(entry.second.begin(),entry.second.end());
      pools.insert(owners);
      for(const auto* blocks:{&request.old_blocks,&request.candidate_blocks})
        for(const auto& block:*blocks)if(block.id==entry.first)
          for(U64 slot=0;slot<owners.size();++slot)
            envelopes[owners[slot]].Block(block,tile,1,owners.size(),slot);
    }
    for(const auto& block:request.candidate_blocks)
      if(!owner_sets.count(block.id))
        throw ResourceLimit("native candidate has no frozen source owner pool");
    // Legacy operation-to-storage ownership is not explicit. Admit every
    // listed operation on each reachable pool rather than infer a task owner.
    for(const auto& owners:pools)for(U64 slot=0;slot<owners.size();++slot)
      for(const auto& stage:request.stages)for(const auto& task:stage.tasks)
        envelopes[owners[slot]].Operation(task,tile,1,owners.size(),slot);
    p.node_peak_bytes.assign(p.required_nodes,0);
    for(U64 rank=0;rank<p.world_ranks;++rank) {
      p.rank_peak_bytes[rank]=CheckedAddU64({p.rank_peak_bytes[rank],
          envelopes[rank].Peak(request,p.world_ranks,tile,1,1,0)});
      if(p.rank_peak_bytes[rank]>p.rank_memory_ceiling)
        throw ResourceLimit("native resident flow exceeds legacy rank memory ceiling");
      auto& node=p.node_peak_bytes[rank/p.ranks_per_node];
      node=CheckedAddU64({node,p.rank_peak_bytes[rank]});
      if(node>p.node_memory_ceiling)
        throw ResourceLimit("native resident flow exceeds legacy node memory ceiling");
    }
  }
  return p;
}
}  // namespace
ResourcePlan BuildResourcePlan(const ResourcePlanRequest& request) {
  return BuildResourcePlanImpl(request,false);
}
namespace detail {
ResidentGeometryProposal ProposeOperationPoolGeometry(const ResourcePlanRequest& request) {
  Require(request.resident.operation_pool&&request.resident.independent_residency&&
      request.resident.operation_reuse&&request.native_resident_memory.version==2,
      "geometry proposal requires explicit operation-pool lifetimes");
  auto geometry=BuildResourcePlanImpl(request,true);
  return {geometry.required_nodes,geometry.world_ranks,geometry.ranks_per_node,
      geometry.threads_per_rank,std::move(geometry.resident_owners),std::move(geometry.stages)};
}
}  // namespace detail
}  // namespace sam::lingsheng

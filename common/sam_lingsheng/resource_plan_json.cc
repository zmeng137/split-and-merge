#include "sam_lingsheng/resource_plan_json.h"
#include "sam_lingsheng/detail/resource_plan_decode.h"
#include "benchmark/profile_capacity.h"

#include <stdexcept>
#include <type_traits>

namespace sam::lingsheng {
namespace detail {
void ValidateResourcePlanRequestTemplate(const ResourcePlanRequest& request);
}

using Json = nlohmann::ordered_json;

namespace {
// nlohmann's numeric conversion permits truncation/wraparound; deployment input
// needs exact unsigned integers before any conversion to resource dimensions.
template <typename T>
void ReadField(const Json& document, T& value) {
  if constexpr (std::is_same_v<T, std::vector<std::uint64_t>>) {
    if (!document.is_array()) throw std::invalid_argument("resource integer list must be an array");
    value.clear();
    for (const auto& item : document) {
      std::uint64_t number;
      ReadField(item, number);
      value.push_back(number);
    }
    return;
  }
  if constexpr (std::is_same_v<T, std::uint64_t>) {
    if (!document.is_number_integer() ||
        (!document.is_number_unsigned() && document.get<std::int64_t>() < 0)) {
      throw std::invalid_argument("resource integer must be nonnegative and exact");
    }
  }
  document.get_to(value);
}

void CheckKeys(const Json& document, const Json& canonical) {
  if (!document.is_object() || document.size() != canonical.size()) {
    throw std::invalid_argument("missing or unknown resource plan fields");
  }
  for (const auto& item : document.items()) {
    if (!canonical.contains(item.key())) throw std::invalid_argument("unknown resource plan field");
  }
}
}  // namespace

void to_json(Json& document, const MatrixOperation& operation) {
  if (operation == MatrixOperation::kSvd) document = "svd";
  else if (operation == MatrixOperation::kGemm) document = "gemm";
  else throw std::invalid_argument("unknown matrix operation");
}
void from_json(const Json& document, MatrixOperation& operation) {
  const auto name = document.get<std::string>();
  if (name == "svd") operation = MatrixOperation::kSvd;
  else if (name == "gemm") operation = MatrixOperation::kGemm;
  else throw std::invalid_argument("unknown matrix operation");
}

// Keep each value type's field list in one place for canonical serialization
// and exact parsing. These helpers deliberately remain private to this file.
#define SAM_PLAN_READ(field) ReadField(nlohmann_json_j.at(#field), nlohmann_json_t.field);
#define SAM_PLAN_JSON(Type, ...) \
  void to_json(Json& nlohmann_json_j, const Type& nlohmann_json_t) { \
    NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(NLOHMANN_JSON_TO, __VA_ARGS__)) \
  } \
  void from_json(const Json& nlohmann_json_j, Type& nlohmann_json_t) { \
    NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(SAM_PLAN_READ, __VA_ARGS__)) \
    Json canonical; to_json(canonical, nlohmann_json_t); \
    CheckKeys(nlohmann_json_j, canonical); \
  }

// Optional extensions keep legacy single-shape plans byte-for-byte canonical.
// Explicit default values are accepted on input and omitted on canonical output.
#define SAM_PLAN_JSON_OPTIONAL(Type, optional, write_optional, ...) \
  void to_json(Json& nlohmann_json_j, const Type& nlohmann_json_t) { \
    NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(NLOHMANN_JSON_TO, __VA_ARGS__)) \
    if (write_optional) nlohmann_json_j[#optional] = nlohmann_json_t.optional; \
  } \
  void from_json(const Json& nlohmann_json_j, Type& nlohmann_json_t) { \
    NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(SAM_PLAN_READ, __VA_ARGS__)) \
    nlohmann_json_t.optional = Type{}.optional; \
    if (nlohmann_json_j.contains(#optional)) { \
      ReadField(nlohmann_json_j.at(#optional), nlohmann_json_t.optional); \
    } \
    Json canonical; to_json(canonical, nlohmann_json_t); \
    if (nlohmann_json_j.contains(#optional) && !canonical.contains(#optional)) { \
      canonical[#optional] = nlohmann_json_j.at(#optional); \
    } \
    CheckKeys(nlohmann_json_j, canonical); \
  }
#define SAM_PROFILE_REQUIRED upper_shape_size, nodes, ranks, threads, process_rows, process_cols
void to_json(Json& nlohmann_json_j, const NrtProfile& nlohmann_json_t) {
  NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(NLOHMANN_JSON_TO,SAM_PROFILE_REQUIRED))
  if(!nlohmann_json_t.provenance.empty())nlohmann_json_j["provenance"]=nlohmann_json_t.provenance;
  if(nlohmann_json_t.measured_seconds>0){
    nlohmann_json_j["measured_m"]=nlohmann_json_t.measured_m;
    nlohmann_json_j["measured_n"]=nlohmann_json_t.measured_n;
    nlohmann_json_j["measured_k"]=nlohmann_json_t.measured_k;
    nlohmann_json_j["measured_seconds"]=nlohmann_json_t.measured_seconds;
  }
  if(nlohmann_json_t.tile)nlohmann_json_j["tile"]=nlohmann_json_t.tile;
}
void from_json(const Json& nlohmann_json_j,NrtProfile& nlohmann_json_t) {
  nlohmann_json_t={};
  NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(SAM_PLAN_READ,SAM_PROFILE_REQUIRED))
  if(nlohmann_json_j.contains("provenance"))ReadField(nlohmann_json_j.at("provenance"),nlohmann_json_t.provenance);
  if(nlohmann_json_j.contains("measured_seconds")) {
    ReadField(nlohmann_json_j.at("measured_m"),nlohmann_json_t.measured_m);
    ReadField(nlohmann_json_j.at("measured_n"),nlohmann_json_t.measured_n);
    ReadField(nlohmann_json_j.at("measured_k"),nlohmann_json_t.measured_k);
    ReadField(nlohmann_json_j.at("measured_seconds"),nlohmann_json_t.measured_seconds);
  }
  if(nlohmann_json_j.contains("tile"))ReadField(nlohmann_json_j.at("tile"),nlohmann_json_t.tile);
  Json canonical;to_json(canonical,nlohmann_json_t);CheckKeys(nlohmann_json_j,canonical);
}
#undef SAM_PROFILE_REQUIRED
#define SAM_BUDGET_REQUIRED node_cpus, node_memory_bytes, rank_memory_bytes, runtime_guard_bytes, communication_guard_bytes, workspace_guard_bytes, auxiliary_threads, headroom_fraction, max_tile, max_matrix_dimension, max_aspect_ratio, empty_tiles_qualified
void to_json(Json& nlohmann_json_j, const PlatformBudget& nlohmann_json_t) {
  NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(NLOHMANN_JSON_TO,SAM_BUDGET_REQUIRED))
  if(nlohmann_json_t.performance_profile_enabled)
    nlohmann_json_j["performance_profile_enabled"]=true;
  if(nlohmann_json_t.performance_profile_interval_capacity)
    nlohmann_json_j["performance_profile_interval_capacity"]=nlohmann_json_t.performance_profile_interval_capacity;
}
void from_json(const Json& nlohmann_json_j, PlatformBudget& nlohmann_json_t) {
  nlohmann_json_t={};
  NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(SAM_PLAN_READ,SAM_BUDGET_REQUIRED))
  if(nlohmann_json_j.contains("performance_profile_enabled"))
    ReadField(nlohmann_json_j.at("performance_profile_enabled"),nlohmann_json_t.performance_profile_enabled);
  if(nlohmann_json_j.contains("performance_profile_interval_capacity")) {
    ReadField(nlohmann_json_j.at("performance_profile_interval_capacity"),nlohmann_json_t.performance_profile_interval_capacity);
    (void)benchmark::ValidateProfileIntervalCapacity(nlohmann_json_t.performance_profile_interval_capacity);
  }
  Json canonical;to_json(canonical,nlohmann_json_t);
  if(nlohmann_json_j.contains("performance_profile_enabled")&&!canonical.contains("performance_profile_enabled"))
    canonical["performance_profile_enabled"]=nlohmann_json_j.at("performance_profile_enabled");
  CheckKeys(nlohmann_json_j,canonical);
}
#undef SAM_BUDGET_REQUIRED
SAM_PLAN_JSON(MatrixShape, m, n, k)
// Matrix tasks have two independent optional extensions.
#define SAM_MATRIX_REQUIRED id, operation, m, n, k, workspace_guard_bytes
void to_json(Json& nlohmann_json_j, const MatrixTask& nlohmann_json_t) {
  NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(NLOHMANN_JSON_TO,SAM_MATRIX_REQUIRED))
  if (!nlohmann_json_t.subsequent_shapes.empty())
    nlohmann_json_j["subsequent_shapes"]=nlohmann_json_t.subsequent_shapes;
  if (nlohmann_json_t.resident_guard_bytes)
    nlohmann_json_j["resident_guard_bytes"]=nlohmann_json_t.resident_guard_bytes;
}
void from_json(const Json& nlohmann_json_j, MatrixTask& nlohmann_json_t) {
  NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(SAM_PLAN_READ,SAM_MATRIX_REQUIRED))
  nlohmann_json_t.subsequent_shapes={};
  nlohmann_json_t.resident_guard_bytes=0;
  if (nlohmann_json_j.contains("subsequent_shapes"))
    ReadField(nlohmann_json_j.at("subsequent_shapes"),nlohmann_json_t.subsequent_shapes);
  if (nlohmann_json_j.contains("resident_guard_bytes"))
    ReadField(nlohmann_json_j.at("resident_guard_bytes"),nlohmann_json_t.resident_guard_bytes);
  Json canonical;to_json(canonical,nlohmann_json_t);
  for(const char* field:{"subsequent_shapes","resident_guard_bytes"})
    if(nlohmann_json_j.contains(field)&&!canonical.contains(field))
      canonical[field]=nlohmann_json_j.at(field);
  CheckKeys(nlohmann_json_j,canonical);
}
#undef SAM_MATRIX_REQUIRED
SAM_PLAN_JSON(RankResidentBound, rank, bytes)
SAM_PLAN_JSON_OPTIONAL(TaskStage, inherited_resident, !nlohmann_json_t.inherited_resident.empty(), id, tasks)
SAM_PLAN_JSON(MpsBlockBound, id, left, physical, right)
SAM_PLAN_JSON(TensorStepBounds, earlier, outputs, retained_rank)
SAM_PLAN_JSON(TaskTensorBounds, inputs, final_fragments, steps)
SAM_PLAN_JSON(ResidentTaskBinding, task_id, owner_id, memory)
SAM_PLAN_JSON_OPTIONAL(ResidentStorageBinding, physical_alignment, nlohmann_json_t.physical_alignment != 1, block_id, owner_id)
SAM_PLAN_JSON(ResidentStageRetention, stage_id, producer_task_ids)
void to_json(Json& document, const ResidentResourcePolicy& value) {
  document={{"version",value.version},{"maximum_nodes",value.maximum_nodes},
      {"ranks_per_node",value.ranks_per_node},{"threads_per_rank",value.threads_per_rank},
      {"owner_ids",value.owner_ids},{"task_bindings",value.task_bindings},
      {"storage_bindings",value.storage_bindings},{"stage_retentions",value.stage_retentions}};
  if(value.balanced_outputs)document["balanced_outputs"]=true;
  if(value.power_of_two_grids)document["power_of_two_grids"]=true;
  if(value.operation_reuse)document["operation_reuse"]=true;
  if(value.independent_residency)document["independent_residency"]=true;
  if(value.operation_pool)document["operation_pool"]=true;
  if(value.shared_world)document["shared_world"]=true;
  if(!value.storage_conflicts.empty())document["storage_conflicts"]=value.storage_conflicts;
}
void from_json(const Json& document, ResidentResourcePolicy& value) {
  value={};
  ReadField(document.at("version"),value.version);
  ReadField(document.at("maximum_nodes"),value.maximum_nodes);
  ReadField(document.at("ranks_per_node"),value.ranks_per_node);
  ReadField(document.at("threads_per_rank"),value.threads_per_rank);
  ReadField(document.at("owner_ids"),value.owner_ids);
  ReadField(document.at("task_bindings"),value.task_bindings);
  ReadField(document.at("storage_bindings"),value.storage_bindings);
  ReadField(document.at("stage_retentions"),value.stage_retentions);
  if(document.contains("balanced_outputs"))ReadField(document.at("balanced_outputs"),value.balanced_outputs);
  if(document.contains("power_of_two_grids"))ReadField(document.at("power_of_two_grids"),value.power_of_two_grids);
  if(document.contains("operation_reuse"))ReadField(document.at("operation_reuse"),value.operation_reuse);
  if(document.contains("independent_residency"))ReadField(document.at("independent_residency"),value.independent_residency);
  if(document.contains("operation_pool"))ReadField(document.at("operation_pool"),value.operation_pool);
  if(document.contains("shared_world"))ReadField(document.at("shared_world"),value.shared_world);
  if(document.contains("storage_conflicts"))ReadField(document.at("storage_conflicts"),value.storage_conflicts);
  Json canonical;to_json(canonical,value);
  for(const char* field:{"balanced_outputs","power_of_two_grids","operation_reuse","independent_residency","operation_pool","shared_world"})
    if(document.contains(field)&&!canonical.contains(field))canonical[field]=document.at(field);
  CheckKeys(document,canonical);
}
  void to_json(Json& j,const NativeLifetimeTensor& v) {
    j={{"lease_id",v.lease_id},{"owner_id",v.owner_id},{"tensor",v.tensor},{"canonical",v.canonical}};
    if(!v.stored_shapes.empty())j["stored_shapes"]=v.stored_shapes;
    if(v.stored_tile)j["stored_tile"]=v.stored_tile;
  }
  void from_json(const Json& j,NativeLifetimeTensor& v) {
    v={};ReadField(j.at("lease_id"),v.lease_id);ReadField(j.at("owner_id"),v.owner_id);
    ReadField(j.at("tensor"),v.tensor);ReadField(j.at("canonical"),v.canonical);
    if(j.contains("stored_shapes"))ReadField(j.at("stored_shapes"),v.stored_shapes);
    if(j.contains("stored_tile"))ReadField(j.at("stored_tile"),v.stored_tile);
    Json canonical;to_json(canonical,v);CheckKeys(j,canonical);
  }
SAM_PLAN_JSON_OPTIONAL(NativeLifetimePhase, split_publication, nlohmann_json_t.split_publication != 0, id, label, tensors, task_ids, gate_owner_ids)
void to_json(Json& document,const NativeResidentMemoryPolicy& value) {
  document={{"version",value.version},{"frame_elements",value.frame_elements}};
  if(!value.phases.empty())document["phases"]=value.phases;
  if(value.version==2)document["packed_frame_elements"]=value.packed_frame_elements;
  if(!value.storage_grid_policy.empty())document["storage_grid_policy"]=value.storage_grid_policy;
  if(!value.admission_tiles.empty())document["admission_tiles"]=value.admission_tiles;
  if(!value.memory_admission_policy.empty())document["memory_admission_policy"]=value.memory_admission_policy;
  if(value.world_ranks)document["world_ranks"]=value.world_ranks;
  if(value.moment_workspace_bytes)document["moment_workspace_bytes"]=value.moment_workspace_bytes;
}
void from_json(const Json& document,NativeResidentMemoryPolicy& value) {
  value={};ReadField(document.at("version"),value.version);ReadField(document.at("frame_elements"),value.frame_elements);
  if(document.contains("phases"))ReadField(document.at("phases"),value.phases);
  if(value.version==2)ReadField(document.at("packed_frame_elements"),value.packed_frame_elements);
  if(document.contains("storage_grid_policy")) {
    ReadField(document.at("storage_grid_policy"),value.storage_grid_policy);
    if(value.version!=2||(value.storage_grid_policy!="owner-or-row-v1"&&value.storage_grid_policy!="owner-or-row-next-v1"))
      throw std::invalid_argument("invalid native storage grid policy");
  }
  if(document.contains("world_ranks"))ReadField(document.at("world_ranks"),value.world_ranks);
  if(document.contains("moment_workspace_bytes"))ReadField(document.at("moment_workspace_bytes"),value.moment_workspace_bytes);
  if(document.contains("memory_admission_policy")) {
    ReadField(document.at("memory_admission_policy"),value.memory_admission_policy);
    if(value.memory_admission_policy!="node-total-v1"||value.version!=2||(value.storage_grid_policy!="owner-or-row-v1"&&value.storage_grid_policy!="owner-or-row-next-v1"))
      throw std::invalid_argument("invalid native memory admission policy");
  }
  if(document.contains("admission_tiles")) {
    ReadField(document.at("admission_tiles"),value.admission_tiles);
    if(!value.admission_tiles.empty()) {
      if(value.version!=2||(value.storage_grid_policy!="owner-or-row-v1"&&value.storage_grid_policy!="owner-or-row-next-v1"))
        throw std::invalid_argument("native admission tiles require explicit v2 storage policy");
      std::uint64_t previous=0;
      for(auto tile:value.admission_tiles) {
        if(tile<=previous)throw std::invalid_argument("native admission tiles must be positive, sorted and unique");
        previous=tile;
      }
    }
  }
  Json canonical;to_json(canonical,value);
  if(document.contains("phases")&&!canonical.contains("phases"))canonical["phases"]=document.at("phases");
  if(document.contains("admission_tiles")&&!canonical.contains("admission_tiles"))canonical["admission_tiles"]=document.at("admission_tiles");
  CheckKeys(document,canonical);
}
#define SAM_REQUEST_REQUIRED platform_id, profile_id, requires_site_configuration, budget, \
              svd_profiles, gemm_profiles, stages, old_blocks, candidate_blocks, retained_chi_max
void to_json(Json& nlohmann_json_j, const ResourcePlanRequest& nlohmann_json_t) {
  NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(NLOHMANN_JSON_TO, SAM_REQUEST_REQUIRED))
  if (nlohmann_json_t.world_temporary_bytes_per_rank)
    nlohmann_json_j["world_temporary_bytes_per_rank"] = nlohmann_json_t.world_temporary_bytes_per_rank;
  if (nlohmann_json_t.resident.version) nlohmann_json_j["resident"] = nlohmann_json_t.resident;
  if (nlohmann_json_t.native_resident_memory.version)
    nlohmann_json_j["native_resident_memory"] = nlohmann_json_t.native_resident_memory;
  if (!nlohmann_json_t.svd_core_profiles.empty())
    nlohmann_json_j["svd_core_profiles"] = nlohmann_json_t.svd_core_profiles;
  if (nlohmann_json_t.svd_core_profile_metric != "square-only-v1")
    nlohmann_json_j["svd_core_profile_metric"] = nlohmann_json_t.svd_core_profile_metric;
  if (nlohmann_json_t.svd_factor_policy != "legacy-v1")
    nlohmann_json_j["svd_factor_policy"] = nlohmann_json_t.svd_factor_policy;
  if (nlohmann_json_t.svd_wide_route != "native-lq-v1")
    nlohmann_json_j["svd_wide_route"] = nlohmann_json_t.svd_wide_route;
  if (nlohmann_json_t.resident_tensor_route != "legacy-frame-v1")
    nlohmann_json_j["resident_tensor_route"] = nlohmann_json_t.resident_tensor_route;
  if (nlohmann_json_t.center_contract_route != "natural-v1")
    nlohmann_json_j["center_contract_route"] = nlohmann_json_t.center_contract_route;
  if (nlohmann_json_t.center_lq_route != "native-lq-v1")
    nlohmann_json_j["center_lq_route"] = nlohmann_json_t.center_lq_route;
  if (nlohmann_json_t.gemm_profile_metric != "max-dimension-v1")
    nlohmann_json_j["gemm_profile_metric"] = nlohmann_json_t.gemm_profile_metric;
}
void from_json(const Json& nlohmann_json_j, ResourcePlanRequest& nlohmann_json_t) {
  NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(SAM_PLAN_READ, SAM_REQUEST_REQUIRED))
  nlohmann_json_t.world_temporary_bytes_per_rank = 0;
  nlohmann_json_t.resident = {};
  nlohmann_json_t.native_resident_memory = {};
  if(nlohmann_json_j.contains("native_resident_memory"))
    ReadField(nlohmann_json_j.at("native_resident_memory"),nlohmann_json_t.native_resident_memory);
  nlohmann_json_t.svd_core_profiles = {};
  if(nlohmann_json_j.contains("svd_core_profiles"))
    ReadField(nlohmann_json_j.at("svd_core_profiles"), nlohmann_json_t.svd_core_profiles);
  nlohmann_json_t.svd_core_profile_metric = "square-only-v1";
  nlohmann_json_t.svd_factor_policy = "legacy-v1";
  nlohmann_json_t.svd_wide_route = "native-lq-v1";
  nlohmann_json_t.resident_tensor_route = "legacy-frame-v1";
  if(nlohmann_json_j.contains("resident_tensor_route"))
    ReadField(nlohmann_json_j.at("resident_tensor_route"), nlohmann_json_t.resident_tensor_route);
  nlohmann_json_t.center_contract_route = "natural-v1";
  if(nlohmann_json_j.contains("center_contract_route"))
    ReadField(nlohmann_json_j.at("center_contract_route"), nlohmann_json_t.center_contract_route);
  nlohmann_json_t.center_lq_route = "native-lq-v1";
  if(nlohmann_json_j.contains("center_lq_route"))
    ReadField(nlohmann_json_j.at("center_lq_route"), nlohmann_json_t.center_lq_route);
  if(nlohmann_json_j.contains("svd_wide_route"))
    ReadField(nlohmann_json_j.at("svd_wide_route"), nlohmann_json_t.svd_wide_route);
  if(nlohmann_json_j.contains("svd_factor_policy"))
    ReadField(nlohmann_json_j.at("svd_factor_policy"), nlohmann_json_t.svd_factor_policy);
  if(nlohmann_json_j.contains("svd_core_profile_metric"))
    ReadField(nlohmann_json_j.at("svd_core_profile_metric"), nlohmann_json_t.svd_core_profile_metric);
  nlohmann_json_t.gemm_profile_metric = "max-dimension-v1";
  if (nlohmann_json_j.contains("world_temporary_bytes_per_rank"))
    ReadField(nlohmann_json_j.at("world_temporary_bytes_per_rank"), nlohmann_json_t.world_temporary_bytes_per_rank);
  if (nlohmann_json_j.contains("resident")) ReadField(nlohmann_json_j.at("resident"), nlohmann_json_t.resident);
  if (nlohmann_json_j.contains("gemm_profile_metric"))
    ReadField(nlohmann_json_j.at("gemm_profile_metric"), nlohmann_json_t.gemm_profile_metric);
  Json canonical; to_json(canonical, nlohmann_json_t);
  for (const char* field : {"world_temporary_bytes_per_rank", "resident", "gemm_profile_metric", "native_resident_memory", "svd_core_profiles", "svd_core_profile_metric", "svd_factor_policy", "svd_wide_route", "center_lq_route", "center_contract_route", "resident_tensor_route"})
    if (nlohmann_json_j.contains(field) && !canonical.contains(field)) canonical[field] = nlohmann_json_j.at(field);
  CheckKeys(nlohmann_json_j, canonical);
}
#undef SAM_REQUEST_REQUIRED
SAM_PLAN_JSON(NativeCoreSvdPlan, profile_index, first_node, nodes, threads, process_rows, process_cols,
              tile, ranks, matrix_factor_bytes_per_rank, workspace_bytes_per_rank, temporary_bytes_per_rank, provenance)
#define SAM_PLANNED_TASK_REQUIRED id, profile_index, first_node, nodes, threads, process_rows, process_cols, tile, ranks, matrix_factor_bytes_per_rank, redistribution_bytes_per_rank, workspace_bytes_per_rank, temporary_bytes_per_rank, empty_tiles
void to_json(Json& nlohmann_json_j,const PlannedTask& nlohmann_json_t) {
  NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(NLOHMANN_JSON_TO,SAM_PLANNED_TASK_REQUIRED))
  if(nlohmann_json_t.resident_guard_bytes)nlohmann_json_j["resident_guard_bytes"]=nlohmann_json_t.resident_guard_bytes;
  if(!nlohmann_json_t.core_svd.ranks.empty())nlohmann_json_j["core_svd"]=nlohmann_json_t.core_svd;
}
void from_json(const Json& nlohmann_json_j,PlannedTask& nlohmann_json_t) {
  nlohmann_json_t={};
  NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(SAM_PLAN_READ,SAM_PLANNED_TASK_REQUIRED))
  if(nlohmann_json_j.contains("resident_guard_bytes"))ReadField(nlohmann_json_j.at("resident_guard_bytes"),nlohmann_json_t.resident_guard_bytes);
  if(nlohmann_json_j.contains("core_svd"))ReadField(nlohmann_json_j.at("core_svd"),nlohmann_json_t.core_svd);
  Json canonical;to_json(canonical,nlohmann_json_t);
  if(nlohmann_json_j.contains("resident_guard_bytes")&&!canonical.contains("resident_guard_bytes"))canonical["resident_guard_bytes"]=nlohmann_json_j.at("resident_guard_bytes");
  CheckKeys(nlohmann_json_j,canonical);
}
#undef SAM_PLANNED_TASK_REQUIRED
SAM_PLAN_JSON(PlannedStage, id, compute_nodes, tasks)
SAM_PLAN_JSON(MpsSlicePlacement, candidate, block_id, physical_begin, physical_count, rank, bytes)
SAM_PLAN_JSON(PlannedResidentOwner, id, first_node, nodes, threads, process_rows, process_cols, ranks)
SAM_PLAN_JSON(NativeRankMemoryPeak, rank, phase_id, formal_tensor_bytes, operation_bytes,
              route_bytes, metadata_bytes, workspace_bytes, peak_bytes)
#define SAM_RESOURCE_REQUIRED schema_version, request, required_nodes, compute_nodes, ranks_per_node, world_ranks, threads_per_rank, rank_memory_ceiling, node_memory_ceiling, runtime_workspace_validation_required, stages, mps_slices, rank_peak_bytes, node_peak_bytes
void WriteResourceFields(Json& nlohmann_json_j,const ResourcePlan& nlohmann_json_t,bool slices) {
#define SAM_RESOURCE_WITHOUT_SLICES schema_version, request, required_nodes, compute_nodes, ranks_per_node, world_ranks, threads_per_rank, rank_memory_ceiling, node_memory_ceiling, runtime_workspace_validation_required, stages
  NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(NLOHMANN_JSON_TO,SAM_RESOURCE_WITHOUT_SLICES))
#undef SAM_RESOURCE_WITHOUT_SLICES
  nlohmann_json_j["mps_slices"]=slices?Json(nlohmann_json_t.mps_slices):Json::array();
  nlohmann_json_j["rank_peak_bytes"]=nlohmann_json_t.rank_peak_bytes;
  nlohmann_json_j["node_peak_bytes"]=nlohmann_json_t.node_peak_bytes;
  if(!nlohmann_json_t.resident_owners.empty())nlohmann_json_j["resident_owners"]=nlohmann_json_t.resident_owners;
  if(!nlohmann_json_t.native_memory_peaks.empty())nlohmann_json_j["native_memory_peaks"]=nlohmann_json_t.native_memory_peaks;
}
void to_json(Json& j,const ResourcePlan& p){WriteResourceFields(j,p,true);}
void from_json(const Json& nlohmann_json_j,ResourcePlan& nlohmann_json_t) {
  nlohmann_json_t={};
  NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(SAM_PLAN_READ,SAM_RESOURCE_REQUIRED))
  if(nlohmann_json_j.contains("resident_owners"))ReadField(nlohmann_json_j.at("resident_owners"),nlohmann_json_t.resident_owners);
  if(nlohmann_json_j.contains("native_memory_peaks"))ReadField(nlohmann_json_j.at("native_memory_peaks"),nlohmann_json_t.native_memory_peaks);
  Json canonical;to_json(canonical,nlohmann_json_t);
  if(nlohmann_json_j.contains("resident_owners")&&!canonical.contains("resident_owners"))canonical["resident_owners"]=nlohmann_json_j.at("resident_owners");
  CheckKeys(nlohmann_json_j,canonical);
}
#undef SAM_RESOURCE_REQUIRED
#undef SAM_PLAN_JSON_OPTIONAL
#undef SAM_PLAN_JSON
#undef SAM_PLAN_READ

Json ResourcePlanRequestToJson(const ResourcePlanRequest& request) {
  return Json(request);
}

ResourcePlanRequest ResourcePlanRequestFromJson(const Json& document) {
  auto request = document.get<ResourcePlanRequest>();
  detail::ValidateResourcePlanRequestTemplate(request);
  return request;
}

Json ResourcePlanToJson(const ResourcePlan& plan) { return Json(plan); }
Json ResourcePlanWithoutSliceDiagnosticsToJson(const ResourcePlan& plan) {Json j;WriteResourceFields(j,plan,false);return j;}

void ValidateResourcePlan(const ResourcePlan& plan) {
  const auto expected = BuildResourcePlan(plan.request);
  if (ResourcePlanToJson(plan) != ResourcePlanToJson(expected)) {
    throw std::invalid_argument("resource plan differs from validated complete allocation");
  }
}

ResourcePlan ResourcePlanFromJson(const Json& document) {
  auto plan = detail::DecodeResourcePlanStructure(document);
  ValidateResourcePlan(plan);
  return plan;
}
ResourcePlan detail::DecodeResourcePlanStructure(const Json& document) {
  return document.get<ResourcePlan>();
}
}  // namespace sam::lingsheng

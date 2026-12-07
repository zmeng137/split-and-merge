#include "platforms/x86/circuit_adapter.h"
#include "io/sam_collective_file_io.h"
#include "app/sam_product_stage.h"
#include "core/strict_json.h"
#include "platforms/lingsheng/job_plan_json.h"
#include "platforms/lingsheng/runtime.h"
#include <stdexcept>

namespace sam::x86 {
namespace {
void Require(bool ok, const char* message) {
  if (!ok) throw std::invalid_argument(message);
}
void Validate(const lingsheng::PlannedSamJob& plan) {
  const auto& r = plan.resources;
  Require(plan.job.stage6.regroup_mode == "serial_incremental_qr" &&
      plan.job.stage6.retention.kind == "bond-dimension" &&
      plan.resume_blocks.empty() && !plan.resume_checkpoint && !plan.diagnostic_retention,
      "x86 native circuit requires fixed-bond serial mode and a product initial state");
  Require(r.required_nodes == 1 && r.world_ranks == 8 && r.ranks_per_node == 8 &&
      r.threads_per_rank == 1 && r.request.resident.shared_world &&
      r.request.native_resident_memory.version == 2 &&
      r.request.native_resident_memory.packed_frame_elements == 0,
      "x86 serial circuit requires the qualified single-host R8/T1 native plan");
  for (const auto& owner : r.resident_owners)
    Require(owner.ranks == std::vector<std::uint64_t>({0,1,2,3,4,5,6,7}) &&
        owner.threads == 1 && owner.process_rows == 2 && owner.process_cols == 4,
        "x86 serial owner must use the qualified complete 2x4 group");
  for (const auto& stage : r.stages) for (const auto& task : stage.tasks) {
    Require(task.ranks == std::vector<std::uint64_t>({0,1,2,3,4,5,6,7}) &&
        task.threads == 1 && task.process_rows == 2 && task.process_cols == 4,
        "x86 serial operation escaped its qualified group");
    const auto& core = task.core_svd;
    Require(core.ranks.empty() || (core.ranks == task.ranks && core.threads == 1 &&
        core.process_rows == 2 && core.process_cols == 4),
        "x86 serial SVD escaped its qualified group");
  }
}
}

void ConfigureSerialCircuitDeployment(lingsheng::ResourcePlanRequest& request) {
  Require(!request.requires_site_configuration && request.budget.node_cpus >= 8,
      "x86 serial requires a verified deployment with at least eight allowed CPUs");
  // One qualified shared pool; the shared lifecycle planner charges every
  // coexisting block and center connector to this same host/rank allocation.
  auto& r = request.resident;
  Require(r.owner_ids.empty() && r.task_bindings.empty() && r.storage_bindings.empty() &&
      r.stage_retentions.empty() && r.storage_conflicts.empty(),
      "x86 serial deployment must not supply resident assignments");
  // A reusable deployment may include resident-v1 policy (e.g. for Torus).
  // Discard policy preferences, never silently discard derived assignments.
  r = {};
  r.version=1; r.maximum_nodes=1; r.ranks_per_node=8; r.threads_per_rank=1;
  r.operation_reuse=true; r.shared_world=true;
  request.svd_profiles={{2147483647,1,8,1,2,4}};
  request.gemm_profiles=request.svd_profiles; request.svd_core_profiles.clear();
  Require(request.svd_factor_policy=="legacy-v1" && request.svd_wide_route=="native-lq-v1" &&
      request.center_lq_route=="native-lq-v1" && request.center_contract_route=="natural-v1" &&
      request.resident_tensor_route=="legacy-frame-v1",
      "x86 serial deployment requests an unqualified optional route");
  request.budget.empty_tiles_qualified=true;
  if (!request.budget.workspace_guard_bytes) request.budget.workspace_guard_bytes=64U << 20;
  request.platform_id="x86-openmpi-openblas-lp64";
  request.profile_id="fixed-1N-8R-1T-serial";
}

lingsheng::PlannedSamJob ReadSerialCircuitPlan(const std::string& bytes,
    const std::filesystem::path& path, const app::SamJobRequest& job) {
  ParseStrictJson(bytes);
  const auto wrapper=nlohmann::ordered_json::parse(bytes);
  auto plan=lingsheng::JobPlanFromJson(wrapper.at("native_circuit_plan"),path);
  Validate(plan);
  Require(plan.job.canonical_document == job.canonical_document,
      "x86 serial companion differs from its frozen native plan");
  return plan;
}

std::unique_ptr<app::SamDistributedExecutionExtension> SerialCircuitAdapter::BuildExtension(
    const app::SamJobRequest& job, MPI_Comm world,
    benchmark::PerformanceProfileRecorder*) const {
  const auto bytes=app::ReadAgreedProductTextFile(world,path_.string(),nullptr,16U << 20);
  std::optional<lingsheng::PlannedSamJob> plan;
  app::AgreeProductStage(world,[&]{plan.emplace(ReadSerialCircuitPlan(bytes,path_,job));});
  const auto proof=app::ReadAgreedProductTextFile(
      world,job.stage6.platform_validation->string(),nullptr,1U << 20);
  std::unique_ptr<app::SamDistributedExecutionExtension> extension;
  app::AgreeProductStage(world,[&]{
    lingsheng::LingShengRuntimeConfiguration configuration;
    configuration.thread_api=lingsheng::BlasThreadApi::kOpenBlas;
    configuration.qualified_generic_mpi=true;
    configuration.group_qualification_manifests.push_back(proof);
    extension=std::make_unique<lingsheng::LingShengExecutionExtension>(
        std::move(*plan),std::move(configuration));
  });
  return extension;
}
}  // namespace sam::x86

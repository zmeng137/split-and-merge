#include "platforms/lingsheng/runtime.h"
#include "mps/native/native_tensor_route_budget.h"
#include <cstdio>
#include "platforms/lingsheng/native_group_requests.h"
#include "platforms/lingsheng/swap_group_policy.h"

#include "platforms/lingsheng/allocation.h"
#include "platforms/lingsheng/job_input.h"
#include "platforms/lingsheng/source_placement.h"
#include "app/sam_product_recovery_placement.h"
#include "platforms/lingsheng/resource_plan_json.h"
#include "platforms/lingsheng/additional_gemm_qualification.h"
#include "parallel/generic_fixed_partition_backend_factory.h"
#include "runtime/generic_mpi_runtime_evidence.h"
#include "runtime/lingsheng_platform_context_loader.h"
#include "parallel/scalapack_distributed_svd_provider.h"
#include "parallel/scalapack_distributed_gemm_provider.h"
#include "mps/native/mpi_native_contained_layer.h"
#include "mps/native/mpi_native_resident_flow.h"
#include "mps/native/native_resident_flow.h"
#include "core/local_errors.h"
#include "runtime/thread_runtime_preflight.h"

#include <map>
#include <algorithm>
#include <limits>
#include <optional>
#include <set>
#include <tuple>
#include <utility>

namespace sam::lingsheng {
namespace {
using Key = std::tuple<std::size_t, std::size_t, std::size_t>;
// Keep callback construction allocation-free; std::function conversion can
// throw before the ordinary group helper has entered its exception guard.
template<class F>
void NativePhase(distributed::CollectiveTransport& transport,std::uint64_t scope,
    std::size_t phase,F&& body) {
  std::exception_ptr error;
  try{body();}catch(...){error=std::current_exception();}
  AgreeGroupPreparation(transport,scope,phase,error);
}

class QualifiedGroupBuilder final : public GroupBackendBuilder {
 public:
  QualifiedGroupBuilder(const ResourcePlan& plan,
                        const LingShengRuntimeConfiguration& configuration,
                        platform::GenericMpiQualificationInput world_evidence)
      : configuration_(configuration), world_evidence_(std::move(world_evidence)) {
    for (const auto& stage : plan.request.stages) {
      for (const auto& task : stage.tasks) operations_.emplace(task.id, task.operation);
    }
    for (const auto& manifest : configuration_.group_qualification_manifests) {
      const auto proof = platform::ParseGenericMpiQualificationManifest(manifest);
      if (configuration_.live_qualification_receipt &&
          (proof.qualification_test_digest != world_evidence_.qualification_test_digest ||
           proof.scope != world_evidence_.scope)) {
        throw local::LocalInputError("subgroup proof differs from verified live receipt");
      }
      if (!manifests_.emplace(Key{proof.rank_count, proof.process_grid[0],
                                  proof.process_grid[1]}, manifest).second) {
        throw local::LocalInputError("duplicate subgroup qualification geometry");
      }
    }
  }

  GroupBackends Build(
      const PlannedTask& task, platform::MpiCollectiveTransport& transport,
      const distributed::ProcessGroupPlacement& placement,
      const std::shared_ptr<local::MemoryLedger>&,
      benchmark::PerformanceProfileRecorder* recorder) override {
    MatrixOperation operation=MatrixOperation::kGemm;
    NativePhase(transport,task.id,0,[&]{operation=operations_.at(task.id);});
    return BuildOperation(task,transport,placement,recorder,operation);
  }
  std::array<std::size_t,2> NativeProofGrid(std::size_t ranks,std::array<std::size_t,2> requested) const {
    if(manifests_.count(Key{ranks,requested[0],requested[1]}))return requested;
    throw local::LocalInputError("native owner group has no exact rank/grid qualification manifest");
  }
  GroupBackends BuildNativeGemm(const PlannedTask& task,
      platform::MpiCollectiveTransport& transport,
      const distributed::ProcessGroupPlacement& placement) {
    return BuildOperation(task,transport,placement,nullptr,MatrixOperation::kGemm);
  }
 private:
  GroupBackends BuildOperation(const PlannedTask& task,
      platform::MpiCollectiveTransport& transport,
      const distributed::ProcessGroupPlacement& placement,
      benchmark::PerformanceProfileRecorder* recorder,MatrixOperation operation) {
    GroupBackends result;
    std::string manifest;
    std::optional<platform::GenericMpiQualificationExpectation> expectation;
    std::optional<platform::ScalapackDistributedSvdOptions> svd_options;
    std::optional<platform::ScalapackDistributedGemmOptions> gemm_options;
    NativePhase(transport, task.id, 1, [&] {
      if (placement.ranks().size() != task.ranks.size()) {
        throw local::LocalInputError("subgroup placement size differs from plan");
      }
      const auto found = manifests_.find(Key{task.ranks.size(), task.process_rows, task.process_cols});
      if (found == manifests_.end()) {
        throw local::LocalInputError("no qualification for requested subgroup rank/grid");
      }
      manifest = found->second;
      const auto proof = platform::ParseGenericMpiQualificationManifest(manifest);
      expectation.emplace(platform::GenericMpiQualificationExpectation{
          world_evidence_.provider_version, world_evidence_.build_manifest,
          world_evidence_.compiler_id, world_evidence_.mpi_library,
          world_evidence_.blas_lapack, world_evidence_.scalapack_abi,
          world_evidence_.complex128_bytes, world_evidence_.complex128_alignment,
          task.ranks.size(), {task.process_rows, task.process_cols},
          proof.qualification_test_digest, world_evidence_.scope});
      result.thread_policy = ApplyThreadPolicy(configuration_.thread_api, task.threads);
      if (operation == MatrixOperation::kSvd) {
        svd_options.emplace(platform::ScalapackDistributedSvdOptions{
            world_evidence_.provider_version, world_evidence_.build_manifest,
            manifest, 4096, recorder});
      } else {
        gemm_options.emplace(platform::ScalapackDistributedGemmOptions{
            world_evidence_.provider_version, world_evidence_.build_manifest,
            manifest, 4096, recorder});
      }
    });
    // This loader verifies the canonical proof collectively; provider strings
    // below are drawn only from the verified complete context and that proof.
    (void)platform::LoadGenericMpiProductQualification(transport, manifest, *expectation);
    if (svd_options) {
      result.svd.emplace(platform::BuildNetlibScalapackDistributedSvdBackend(
          transport, std::move(*svd_options)));
    } else {
      result.gemm.emplace(platform::BuildNetlibScalapackDistributedGemmBackend(
          transport, std::move(*gemm_options)));
    }
    return result;
  }

 private:
  const LingShengRuntimeConfiguration configuration_;
  const platform::GenericMpiQualificationInput world_evidence_;
  std::map<std::uint64_t, MatrixOperation> operations_;
  std::map<Key, std::string> manifests_;
};

struct NativeGroupAuthority final : platform::NativeContainedGroupActivation {
  std::unique_ptr<ScopedThreadPolicy> threads;
  std::optional<AdditionalGemmRuntimeBinding> binding;
};

class QualifiedNativeGroup final : public platform::NativeContainedGroupContext {
 public:
  // Declaration order keeps providers alive until their binding/activation ends,
  // and destroys them before the communicator and placement.
  std::shared_ptr<const distributed::ProcessGroupPlacement> placement;
  std::unique_ptr<platform::MpiCollectiveTransport> transport;
  std::optional<GroupBackends> backends;
  std::shared_ptr<local::MemoryLedger> ledger;
  BlasThreadApi api=BlasThreadApi::kKml;
  std::size_t threads=0,tile=0,ceiling=0;
  std::array<std::size_t,2> grid{};
  std::uint64_t scope=0;

  std::unique_ptr<platform::NativeContainedGroupActivation> Activate() override {
    std::unique_ptr<NativeGroupAuthority> authority;
    NativePhase(*transport,scope,20,[&]{
      authority=std::make_unique<NativeGroupAuthority>();
      authority->threads=ApplyThreadPolicy(api,threads);
      if(authority->threads->applied_threads()!=threads || !backends || !backends->gemm)
        throw local::LocalInputError("native gate thread/provider authority is absent");
    });
    authority->binding=BindAdditionalGemmRuntimeGrid(*backends->gemm,*placement,
        *transport,grid,{tile,tile},authority->threads->applied_threads(),scope,ledger,ceiling);
    NativePhase(*transport,scope,21,[&]{
      if(!authority->binding || !authority->binding->Matches(*backends->gemm,
          *placement,*transport,grid,{tile,tile},authority->threads->applied_threads(),scope))
        throw local::ResourceLimit("native gate current geometry binding unavailable");
    });
    return authority;
  }
};

class QualifiedNativePolicy : public platform::NativeContainedGroupPolicy {
 public:
  QualifiedNativePolicy(const ResourcePlan& resources,const LingShengRuntimeConfiguration& configuration,
      platform::GenericMpiQualificationInput evidence,const resource::ResourceInventory& inventory,
      const resource::ExclusiveRankQuota& quota,const distributed::ProcessGroupPlacement& placement,
      std::size_t moment_tile=0,const SwapJobPlan* swap_plan=nullptr)
      : builder_(std::make_shared<QualifiedGroupBuilder>(resources,configuration,std::move(evidence))),
        inventory_(inventory),quota_(quota),world_placement_(placement),api_(configuration.thread_api),
        threads_(resources.threads_per_rank),ceiling_(resources.rank_memory_ceiling) {
    if (!moment_tile) return;  // Old OBC owner resolver retains its exact behavior.
    allowed_=FrozenNativeGroupRequests(resources,moment_tile,swap_plan);
    RequireFrozenNativeGroupProofs(allowed_,[&](std::size_t ranks,std::array<std::size_t,2> grid){(void)builder_->NativeProofGrid(ranks,grid);});
    if(allowed_.empty()) throw local::LocalInputError("ring qualified owner policies are absent");
  }

  std::shared_ptr<platform::NativeContainedGroupContext> Prepare(MPI_Comm world,
      const std::vector<std::size_t>& owners,std::array<std::size_t,2> grid,
      std::size_t tile,std::uint64_t scope,distributed::CollectiveTransport& world_transport,
      const std::shared_ptr<local::MemoryLedger>& ledger,std::size_t requested_threads) override {
    std::shared_ptr<const distributed::ProcessGroupPlacement> placement;
    std::shared_ptr<QualifiedNativeGroup> result;
    PlannedTask task;
    const auto actual_threads=requested_threads?requested_threads:threads_;
    NativePhase(world_transport,scope,30,[&]{
      if(!allowed_.empty())RequireFrozenNativeGroupRequest(allowed_,owners,grid,tile,actual_threads);
      if(!actual_threads || actual_threads>threads_ || !ceiling_ || owners.empty() || !scope || !tile ||
          world_placement_.fingerprint()!=world_transport.process_group_fingerprint())
        throw local::LocalInputError("native gate production world policy is stale");
      for(auto owner:owners) {
        const auto& rank=world_placement_.ranks().at(owner);
        if(rank.world_rank()!=owner || rank.exclusive_cpu_ids().size()<actual_threads)
          throw local::LocalInputError("native gate owner/thread allocation differs");
      }
      const auto proof_grid=builder_->NativeProofGrid(owners.size(),grid);
      const auto value=distributed::BuildProcessGroupPlacement(inventory_,quota_,
          {"native-contained-"+std::to_string(scope),owners});
      placement=std::make_shared<const distributed::ProcessGroupPlacement>(value);
      task.id=scope;task.threads=actual_threads;task.process_rows=proof_grid[0];
      task.process_cols=proof_grid[1];task.tile=tile;
      task.ranks.assign(owners.begin(),owners.end());
      if(std::find(owners.begin(),owners.end(),world_transport.logical_rank())!=owners.end()) {
        result=std::make_shared<QualifiedNativeGroup>();result->placement=placement;
        result->ledger=ledger;result->api=api_;result->threads=actual_threads;result->tile=tile;
        result->ceiling=ceiling_;result->grid=grid;result->scope=scope;
      }
    });
    std::unique_ptr<platform::MpiCollectiveTransport> transport;
    NativePhase(world_transport,scope,31,[&]{
      transport=platform::BuildMpiCollectiveTransport(world,*placement,
          static_cast<std::size_t>(std::numeric_limits<int>::max()));
    });
    NativePhase(world_transport,scope,32,[&]{
      if(!result) return;
      result->transport=std::move(transport);
      result->backends.emplace(builder_->BuildNativeGemm(task,*result->transport,*placement));
      // Do not leave overlapping groups' thread scopes simultaneously active.
      // Activate reinstalls and binds the exact policy around each operation.
      result->backends->thread_policy.reset();
      auto current=result->Activate();
    });
    return result;
  }
 private:
  std::shared_ptr<QualifiedGroupBuilder> builder_;
  const resource::ResourceInventory inventory_;
  const resource::ExclusiveRankQuota quota_;
  const distributed::ProcessGroupPlacement world_placement_;
  const BlasThreadApi api_;
  const std::size_t threads_,ceiling_;
  NativeGroupRequests allowed_;
};
class ObcQualifiedNativePolicy final : public QualifiedNativePolicy {
 public:
  ObcQualifiedNativePolicy(const PlannedSamJob& job,const LingShengRuntimeConfiguration& configuration,
      platform::GenericMpiQualificationInput evidence,const resource::ResourceInventory& inventory,
      const resource::ExclusiveRankQuota& quota,const distributed::ProcessGroupPlacement& placement)
      : QualifiedNativePolicy(job.resources,configuration,std::move(evidence),inventory,quota,placement),
        job_(job),threads_(job.resources.threads_per_rank) {}
  std::vector<std::size_t> SelectOwners(const distributed::DistributedBlockMps& state,
      std::size_t block_id,const std::vector<std::size_t>&) override {
    const auto& blocks=state.partition_identity()->ordered_blocks();
    std::vector<std::size_t> widths;
    for(const auto& block:blocks) widths.push_back(block.physical_site_ids.size());
    const auto block=std::find_if(blocks.begin(),blocks.end(),
        [&](const auto& b){return b.block_id==block_id;});
    if(block==blocks.end()) throw local::LocalInputError("native block is absent from partition");
    const BlockStorageBinding* binding=nullptr;
    for(const auto& candidate:job_.storage_bindings) {
      if(candidate.physical_site_ids!=block->physical_site_ids ||
          (job_.resources.request.resident.version ? candidate.partition_widths!=widths :
                                                   !candidate.partition_widths.empty())) continue;
      if(binding) throw local::LocalInputError("native storage binding is ambiguous");
      binding=&candidate;
    }
    if(!binding) throw local::LocalInputError("native partition has no frozen storage binding");
    std::vector<std::size_t> owners;
    if(job_.resources.request.resident.version) {
      const auto& bindings=job_.resources.request.resident.storage_bindings;
      const auto storage=std::find_if(bindings.begin(),bindings.end(),
          [&](const auto& b){return b.block_id==binding->storage_id;});
      if(storage==bindings.end()) throw local::LocalInputError("native resident storage owner is absent");
      const auto& pools=job_.resources.resident_owners;
      const auto pool=std::find_if(pools.begin(),pools.end(),
          [&](const auto& p){return p.id==storage->owner_id;});
      if(pool==pools.end() || pool->threads!=threads_)
        throw local::LocalInputError("native frozen owner pool/thread policy is absent");
      owners.assign(pool->ranks.begin(),pool->ranks.end());
    } else {
      for(const auto& slice:job_.resources.mps_slices)
        if(!slice.candidate&&slice.block_id==binding->storage_id) owners.push_back(slice.rank);
    }
    std::sort(owners.begin(),owners.end());
    owners.erase(std::unique(owners.begin(),owners.end()),owners.end());
    return owners;
  }

 private:
  const PlannedSamJob job_;
  const std::size_t threads_;
};
}  // namespace

std::shared_ptr<GroupBackendBuilder> BuildQualifiedGroupBackendBuilder(
    const ResourcePlan& plan, const LingShengRuntimeConfiguration& configuration,
    platform::GenericMpiQualificationInput world_evidence) {
  return std::make_shared<QualifiedGroupBuilder>(plan, configuration,
                                                std::move(world_evidence));
}

namespace {
std::shared_ptr<platform::NativeContainedGroupPolicy> BuildNativePolicyForAllocation(
    const ResourcePlan& plan,const LingShengRuntimeConfiguration& configuration,
    const platform::PreparedProductPlatformValidation& validation,
    const resource::ResourceInventory& inventory,const resource::ExclusiveRankQuota& quota,
    const distributed::ProcessGroupPlacement& placement,std::size_t moment_tile,
    const platform::VerifiedThreadRuntimePreflight* preflight,const SwapJobPlan* swap_plan) {
  if(!moment_tile || moment_tile>plan.request.budget.max_tile ||
      !validation.formal_product_execution_authorized() ||
      validation.kind()!=platform::PreparedProductPlatformValidationKind::kCompleteProductPlatformContext)
    throw local::LocalInputError("ring native policy requires complete qualified authority");
  const auto& context=validation.complete_context();
  if(placement.fingerprint()!=context.placement().fingerprint() ||
      inventory.fingerprint()!=context.inventory().fingerprint() ||
      quota.inventory_fingerprint()!=context.quota().inventory_fingerprint() ||
      quota.allocation_version()!=context.quota().allocation_version() ||
      quota.rank_count()!=context.quota().rank_count() ||
      placement.ranks().size()!=plan.world_ranks ||
      validation.thread_selection().budget.blas_threads!=plan.threads_per_rank)
    throw local::LocalInputError("ring native allocation/thread authority differs from plan");
  for(std::size_t rank=0;rank<quota.rank_count();++rank) {
    const auto& actual=quota.allocations().at(rank);
    const auto& verified=context.quota().allocations().at(rank);
    if(actual.world_rank!=verified.world_rank || actual.node_id!=verified.node_id ||
        actual.numa_id!=verified.numa_id || actual.exclusive_cpu_ids!=verified.exclusive_cpu_ids ||
        actual.hbm_quota_bytes!=verified.hbm_quota_bytes || actual.ddr_quota_bytes!=verified.ddr_quota_bytes)
      throw local::LocalInputError("ring quota differs from verified COMPLETE allocation");
  }
  if(preflight) preflight->RequireBackendIdentities(context.provider().fingerprint(),
      context.build().fingerprint(),validation.validation_identity());
  return std::make_shared<QualifiedNativePolicy>(plan,configuration,
      context.qualification().evidence(),inventory,quota,placement,moment_tile,swap_plan);
}
}  // namespace
std::shared_ptr<platform::NativeContainedGroupPolicy> BuildQualifiedNativeGroupPolicy(
    const ResourcePlan& plan,const LingShengRuntimeConfiguration& configuration,
    const platform::PreparedProductPlatformValidation& validation,
    const resource::ResourceInventory& inventory,const resource::ExclusiveRankQuota& quota,
    const distributed::ProcessGroupPlacement& placement,std::size_t moment_tile,
    const platform::VerifiedThreadRuntimePreflight* preflight,const SwapJobPlan* swap_plan) {
  ValidateResourcePlan(plan);
  return BuildNativePolicyForAllocation(plan,configuration,validation,inventory,quota,placement,moment_tile,preflight,swap_plan);
}
std::shared_ptr<platform::NativeContainedGroupPolicy> BuildQualifiedNativeGroupPolicy(
    const AuthenticatedSwapResources& plan,const LingShengRuntimeConfiguration& configuration,
    const platform::PreparedProductPlatformValidation& validation,
    const resource::ResourceInventory& inventory,const resource::ExclusiveRankQuota& quota,
    const distributed::ProcessGroupPlacement& placement,std::size_t moment_tile,
    const platform::VerifiedThreadRuntimePreflight* preflight) {
  return BuildNativePolicyForAllocation(plan.resources(),configuration,validation,inventory,quota,placement,moment_tile,preflight,&plan.swap_plan());
}

ResourcePlanLiveQualificationVerifier::ResourcePlanLiveQualificationVerifier(
    const ResourcePlan& resources,const LingShengRuntimeConfiguration& configuration)
    : resources_(resources),configuration_(configuration) {
  ValidateResourcePlan(resources_);
  InitializeIdentity();
}
ResourcePlanLiveQualificationVerifier::ResourcePlanLiveQualificationVerifier(
    const AuthenticatedSwapResources& resources,const LingShengRuntimeConfiguration& configuration)
    :resources_(resources.resources()),configuration_(configuration),authenticated_(resources) {
  InitializeIdentity();
}
void ResourcePlanLiveQualificationVerifier::InitializeIdentity() {
  auto identity=ResourcePlanToJson(resources_);
  identity["live_receipt"]=configuration_.live_qualification_receipt.value_or("");
  identity["plan_sha256"]=configuration_.live_binding.plan_sha256;
  identity["companion_sha256"]=configuration_.live_binding.job_sha256;
  identity["sam_binary_sha256"]=configuration_.live_binding.sam_binary_sha256;
  identity["qualifier_binary_sha256"]=configuration_.live_binding.qualifier_binary_sha256;
  identity["ccs_job_id"]=configuration_.live_binding.ccs_job_id;
  fingerprint_=platform::DigestGenericQualificationBytes(identity.dump());
  if(!fingerprint_) throw local::LocalInputError("zero resource verifier identity");
}
platform::VerifiedGenericMpiQualification ResourcePlanLiveQualificationVerifier::Verify(
    const platform::CompiledProductPlatformDescriptor& compiled,
    const std::vector<platform::DonauRankResourceFacts>& facts) const {
  if(!configuration_.live_qualification_receipt)
    throw local::LocalInputError("live qualification receipt is absent");
  if(authenticated_)return VerifyLiveQualificationReceipt(*configuration_.live_qualification_receipt,
      configuration_.live_binding,compiled,facts,*authenticated_);
  return VerifyLiveQualificationReceipt(*configuration_.live_qualification_receipt,
      configuration_.live_binding,compiled,facts,resources_);
}

LingShengExecutionExtension::LingShengExecutionExtension(
    PlannedSamJob job, LingShengRuntimeConfiguration configuration)
    : job_(std::move(job)), configuration_(std::move(configuration)) {
  ValidateResourcePlan(job_.resources);
  if (configuration_.resume_checkpoint_path.has_value() != !job_.resume_blocks.empty() ||
      (configuration_.resume_checkpoint_path && configuration_.resume_checkpoint_path->empty())) {
    throw local::LocalInputError("resume source and planned checkpoint geometry must be supplied together");
  }
  if (job_.resume_checkpoint.has_value() != configuration_.resume_checkpoint_path.has_value() ||
      (job_.resume_checkpoint && job_.resume_checkpoint->lexically_normal() !=
           std::filesystem::path(*configuration_.resume_checkpoint_path).lexically_normal())) {
    throw local::LocalInputError("runtime resume source differs from frozen launch plan");
  }
  nlohmann::ordered_json identity{
      {"schema", "sam.lingsheng.execution.v1"}, {"job", job_.job.fingerprint},
      {"resources", ResourcePlanToJson(job_.resources)},
      {"thread_api", configuration_.thread_api == BlasThreadApi::kKml ? "kml" : "openblas"},
      {"qualification_manifests", configuration_.group_qualification_manifests}};
  identity["representation"] = "materialized-scalapack-mps-v1";
  if(configuration_.qualified_generic_mpi) identity["qualified_generic_mpi"]=true;
  identity["layer_execution"] = "native-contained-pzgemm-v1";
  identity["split_execution"] = "pzgesvd-distributed-qr-lq-v1";
  auto transitions = nlohmann::ordered_json::array();
  for (const auto& t : job_.transitions) {
    transitions.push_back({{"source", t.source_partition}, {"target", t.target_partition},
                           {"split_stage", t.split_stage_id}, {"merge_stage", t.merge_stage_id},
                           {"source_tasks", t.source_task_ids}, {"target_tasks", t.target_task_ids},
                           {"target_storage", t.target_storage_ids}});
  }
  identity["transitions"] = std::move(transitions);
  identity["resume_checkpoint"] = configuration_.resume_checkpoint_path
      ? nlohmann::ordered_json(*configuration_.resume_checkpoint_path)
      : nlohmann::ordered_json(nullptr);
  identity["storage_bindings"] = nlohmann::ordered_json::array();
  if (configuration_.live_qualification_receipt) {
    const auto& b = configuration_.live_binding;
    identity["live_qualification"] = *configuration_.live_qualification_receipt;
    identity["live_binding"] = {b.plan_sha256, b.job_sha256, b.sam_binary_sha256,
                                b.qualifier_binary_sha256, b.ccs_job_id};
  }
  for (const auto& binding : job_.storage_bindings) {
    identity["storage_bindings"].push_back(
        {{"sites", binding.physical_site_ids}, {"storage_id", binding.storage_id}});
    if (!binding.partition_widths.empty())
      identity["storage_bindings"].back()["partition_widths"] = binding.partition_widths;
  }
  fingerprint_ = platform::DigestGenericQualificationBytes(identity.dump());
  if (fingerprint_ == 0) throw local::InternalFault("zero deployment fingerprint");
}

std::uint64_t LingShengExecutionExtension::fingerprint() const noexcept { return fingerprint_; }

std::shared_ptr<distributed::NativeContainedLayerExecutor>
LingShengExecutionExtension::BuildNativeContainedLayerExecutor(
    MPI_Comm world,const platform::PreparedProductPlatformValidation& validation,
    platform::MpiCollectiveTransport& transport,const resource::ResourceInventory& inventory,
    const resource::ExclusiveRankQuota& quota,const distributed::ProcessGroupPlacement& placement,
    const std::shared_ptr<local::MemoryLedger>& ledger) const {
  std::shared_ptr<ObcQualifiedNativePolicy> policy;
  NativePhase(transport,fingerprint_,50,[&]{
    if(!validation.formal_product_execution_authorized())
      throw local::LocalInputError("native flow requires finalized platform qualification");
    const auto evidence=[&]{
      if(validation.kind()==platform::PreparedProductPlatformValidationKind::kCompleteProductPlatformContext)
        return validation.complete_context().qualification().evidence();
      if(configuration_.qualified_generic_mpi &&
          validation.kind()==platform::PreparedProductPlatformValidationKind::kLegacyGenericMpiQualification)
        return platform::ParseGenericMpiQualificationManifest(validation.validation_identity());
      throw local::LocalInputError("native flow cannot use this platform qualification");
    }();
    policy=std::make_shared<ObcQualifiedNativePolicy>(job_,configuration_,
        evidence,inventory,quota,placement);
  });
  platform::NativeResidentFlowOptions native;
  NativePhase(transport,fingerprint_,51,[&]{
    native.circuit=job_.job.circuit;
    native.incremental_qr=job_.job.stage6.regroup_mode=="serial_incremental_qr";
    native.center_right_bond_panels=job_.resources.request.center_contract_route=="right-bond-panels-v1";
    native.center_lq_route=job_.resources.request.center_lq_route=="adjoint-qr-v1"?
        platform::NativeCenterLqRoute::kAdjointQr:platform::NativeCenterLqRoute::kNativeLq;
    native.wide_svd_route=job_.resources.request.svd_wide_route=="adjoint-qr-v1"?
        platform::NativeWideSvdRoute::kAdjointQr:platform::NativeWideSvdRoute::kNativeLq;
    native.schedule=job_.job.dynamic_partition_schedule;
    if(job_.resources.request.native_resident_memory.version!=2)
      throw local::LocalInputError("native flow frozen memory policy missing");
    native.frame_elements=job_.resources.request.native_resident_memory.frame_elements;
    if(job_.resources.request.resident_tensor_route=="admitted-batch-v1"){
      if(!native.incremental_qr)throw local::LocalInputError("admitted tensor route requires serial incremental regrouping");
      // EvaluateNativeLifetime already charges at least this exact tensor-route
      // component in every phase. The existing runtime ledger, provider reserve,
      // node admission and group-specific bounded planner remain authoritative.
      native.admitted_route_workspace_bytes=platform::NativeTensorRouteWorkspaceBytes(
          native.frame_elements,job_.resources.world_ranks);
    }
    if(transport.logical_rank()==0)std::fprintf(stdout,"[sam.resident_tensor_route] route=%s world=%zu frame=%zu admitted_workspace_bytes=%zu\n",job_.resources.request.resident_tensor_route.c_str(),std::size_t(job_.resources.world_ranks),native.frame_elements,native.admitted_route_workspace_bytes);
    native.packed_frame_elements=job_.resources.request.native_resident_memory.packed_frame_elements;
    native.workspace_limit_bytes=job_.resources.request.budget.workspace_guard_bytes;
    native.planned_peak_bytes=job_.resources.rank_peak_bytes.at(transport.logical_rank());
    for(const auto& binding:job_.storage_bindings){
      platform::NativeResidentBlockPlacement p;
      p.partition_widths=binding.partition_widths;p.physical_site_ids=binding.physical_site_ids;
      p.threads=job_.resources.threads_per_rank;
      p.tile=std::min<std::size_t>(64,job_.resources.request.budget.max_tile);
      for(const auto* blocks:{&job_.resources.request.old_blocks,&job_.resources.request.candidate_blocks})
        for(const auto& b:*blocks)if(b.id==binding.storage_id){p.left_bound=std::max(p.left_bound,std::size_t(b.left));p.right_bound=std::max(p.right_bound,std::size_t(b.right));}
      if(job_.resources.request.resident.version){
        const auto& assignments=job_.resources.request.resident.storage_bindings;
        const auto a=std::find_if(assignments.begin(),assignments.end(),[&](const auto& x){return x.block_id==binding.storage_id;});
        if(a==assignments.end())throw local::LocalInputError("native resident storage binding absent");
        const auto& owners=job_.resources.resident_owners;
        const auto owner=std::find_if(owners.begin(),owners.end(),[&](const auto& x){return x.id==a->owner_id;});
        if(owner==owners.end())throw local::LocalInputError("native resident owner absent");
        p.nodes=owner->nodes;p.owners.assign(owner->ranks.begin(),owner->ranks.end());p.grid={owner->process_rows,owner->process_cols};
      }else{
        for(const auto& slice:job_.resources.mps_slices)if(!slice.candidate&&slice.block_id==binding.storage_id)p.owners.push_back(slice.rank);
        std::sort(p.owners.begin(),p.owners.end());p.owners.erase(std::unique(p.owners.begin(),p.owners.end()),p.owners.end());p.grid={1,p.owners.size()};
      }
      if(p.owners.empty()||!p.tile)throw local::LocalInputError("native frozen owner/tile missing");
      native.placements.push_back(std::move(p));
    }
    for(const auto& transition:job_.transitions){
      const auto stage=std::find_if(job_.resources.stages.begin(),job_.resources.stages.end(),
          [&](const auto& value){return value.id==transition.split_stage_id;});
      for(std::size_t i=0;i<transition.source_task_ids.size();++i){const auto id=transition.source_task_ids[i];if(!id)continue;
        if(stage==job_.resources.stages.end())throw local::LocalInputError("native split stage missing");
        const auto task=std::find_if(stage->tasks.begin(),stage->tasks.end(),[&](const auto& value){return value.id==id;});
        if(task==stage->tasks.end()||task->core_svd.ranks.empty())throw local::LocalInputError("native core SVD plan missing");
        const auto& core=task->core_svd;
        if(!core.threads||core.threads>job_.resources.threads_per_rank||core.ranks.size()>task->ranks.size()||
            !std::is_sorted(core.ranks.begin(),core.ranks.end())||
            std::adjacent_find(core.ranks.begin(),core.ranks.end())!=core.ranks.end()||
            !std::includes(task->ranks.begin(),task->ranks.end(),core.ranks.begin(),core.ranks.end()))
          throw local::LocalInputError("native core SVD is not a frozen source subset within allocated threads");
        platform::NativeResidentSplitPlacement p;p.source_partition=transition.source_partition;
        p.target_partition=transition.target_partition;p.source_block_index=i;
        p.core_threads=core.threads;p.core_nodes=core.nodes;
        p.core={core.ranks.size(),{core.process_rows,core.process_cols},core.tile};
        if(!std::equal(core.ranks.begin(),core.ranks.end(),task->ranks.begin()))
          for(const auto rank:core.ranks)p.core.parent_ranks.push_back(
              std::lower_bound(task->ranks.begin(),task->ranks.end(),rank)-task->ranks.begin());
        native.split_placements.push_back(std::move(p));
      }
    }
  });
  return platform::BuildMpiNativeResidentFlow(world,ledger,std::move(native),std::move(policy));
}

const platform::ProductPlatformLiveQualificationVerifier*
LingShengExecutionExtension::LiveQualificationVerifier() const noexcept {
  return configuration_.live_qualification_receipt ? this : nullptr;
}

platform::VerifiedGenericMpiQualification LingShengExecutionExtension::Verify(
    const platform::CompiledProductPlatformDescriptor& compiled,
    const std::vector<platform::DonauRankResourceFacts>& facts) const {
  if (!configuration_.live_qualification_receipt)
    throw local::LocalInputError("live qualification receipt is absent");
  return VerifyLiveQualificationReceipt(*configuration_.live_qualification_receipt,
      configuration_.live_binding, compiled, facts, job_.resources);
}

void LingShengExecutionExtension::ConfigureCommand(app::SamDistributedCliCommand* command) const {
  if (command == nullptr) throw local::LocalInputError("missing deployment command");
  if (configuration_.resume_checkpoint_path) {
    command->kind = app::SamDistributedCliCommandKind::kResume;
    command->checkpoint_path = *configuration_.resume_checkpoint_path;
  }
}

void LingShengExecutionExtension::ConfigureBackendFactory(
    distributed::FixedPartitionBackendFactory& factory,
    platform::MpiCollectiveTransport& transport) const {
  AgreeGroupPhase(transport, fingerprint_, 40, [&] {
    const auto& task = job_.resources.stages.front().tasks.front();
    const auto limit = job_.resources.request.resident.version
        ? job_.resources.request.world_temporary_bytes_per_rank : task.temporary_bytes_per_rank;
    factory.SetPlanningGuard(limit, [&transport, identity = fingerprint_](
        std::exception_ptr failure) {
      AgreeGroupPreparation(transport, identity, 41, failure);
    });
  });
}

void LingShengExecutionExtension::ValidateRunInput(
    const app::SamDistributedCliCommand& command, const CircuitIR& circuit,
    const std::vector<distributed::DistributedPartitionBlockInput>& blocks,
    const distributed::DynamicPartitionSchedule* schedule,
    const distributed::CanonicalDistributedCheckpointV2Header* resume) const {
  ValidatePlannedJobInput(job_, command, circuit, blocks, schedule, resume);
}

std::vector<distributed::DistributedProductShardAssignment>
LingShengExecutionExtension::BuildBootstrapPlacement(
    const std::vector<distributed::DistributedPartitionBlockInput>& blocks) const {
  return BuildPlannedBootstrapPlacement(job_, blocks);
}

distributed::RecoveryPlacementPlan LingShengExecutionExtension::BuildRecoveryPlacement(
    const distributed::CanonicalDistributedCheckpointV2Header& header,
    std::size_t io_tile_bytes) const {
  auto shards = BuildPlannedSourceSlices(job_, header.logical_blocks);
  std::vector<distributed::DistributedPartitionBlockInput> blocks;
  for (const auto& block : header.logical_blocks) {
    blocks.push_back({block.block_id, block.physical_site_ids});
  }
  return distributed::BuildRecoveryPlacementPlan({
      job_.resources.world_ranks, app::kSamProductProcessGroupId,
      header.provenance.partition_fingerprint, header.partition_generation,
      header.generation, header.identity.source_circuit_fingerprint, std::move(blocks),
      io_tile_bytes,
      std::vector<std::size_t>(job_.resources.world_ranks, job_.resources.rank_memory_ceiling),
      std::move(shards)});
}

void LingShengExecutionExtension::ConfigureResourceCaps(
    const resource::ResourceInventory& inventory,
    const resource::ExclusiveRankQuota& quota, resource::ResourceCaps* caps) const {
  ApplyPlannedAllocation(job_.resources, inventory, quota, caps);
}

std::unique_ptr<distributed::PersistentRegroupTaskExecutor>
LingShengExecutionExtension::BuildRegroupExecutor(
    MPI_Comm world, const app::SamDistributedCliCommand& command,
    const platform::PreparedProductPlatformValidation& validation,
    platform::MpiCollectiveTransport& transport,
    const resource::ResourceInventory& inventory, const resource::ExclusiveRankQuota& quota,
    const distributed::ProcessGroupPlacement& placement,
    const std::shared_ptr<local::MemoryLedger>&,
    benchmark::PerformanceProfileRecorder*) const {
  std::shared_ptr<GroupBackendBuilder> builder;
  std::unique_ptr<distributed::PersistentRegroupTaskExecutor> executor;
  AgreeGroupPhase(transport, fingerprint_, 1, [&] {
    if (command.retention_kind != job_.job.stage6.retention.kind ||
        command.maximum_bond_dimension != job_.job.stage6.retention.maximum_bond_dimension ||
        command.truncation_tolerance != job_.job.stage6.retention.truncation_tolerance) {
      throw local::LocalInputError("regroup command differs from planned retention");
    }
    if (!validation.formal_product_execution_authorized() ||
        validation.kind() != platform::PreparedProductPlatformValidationKind::kCompleteProductPlatformContext) {
      throw local::LocalInputError("LingSheng execution requires verified complete context");
    }
    if (transport.logical_size() != job_.resources.world_ranks ||
        placement.ranks().size() != job_.resources.world_ranks) {
      throw local::LocalInputError("runtime MPI pool differs from planned world");
    }
    for (std::size_t i = 0; i < placement.ranks().size(); ++i) {
      if (placement.ranks()[i].world_rank() != i) {
        throw local::LocalInputError("deployment expects identity world-rank ordering");
      }
    }
    builder = BuildQualifiedGroupBackendBuilder(
        job_.resources, configuration_, validation.complete_context().qualification().evidence());
    executor = std::make_unique<ParallelRegroupExecutor>(
        job_.resources, job_.transitions, world, inventory, quota, builder);
  });
  return executor;
}
}  // namespace sam::lingsheng

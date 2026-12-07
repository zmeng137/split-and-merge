#ifndef SAM_LINGSHENG_RUNTIME_H_
#define SAM_LINGSHENG_RUNTIME_H_

#include "app/sam_distributed_execution_extension.h"
#include "platforms/lingsheng/job_plan.h"
#include "platforms/lingsheng/thread_policy.h"
#include "platforms/lingsheng/live_qualification.h"
#include "runtime/lingsheng_platform_context_loader.h"
#include "mps/native/mpi_native_contained_layer.h"

namespace sam::lingsheng {
struct SwapJobPlan;
struct LingShengRuntimeConfiguration {
  BlasThreadApi thread_api = BlasThreadApi::kKml;
  bool qualified_generic_mpi = false;
  std::optional<std::string> resume_checkpoint_path;
  // Canonical manifests from real group qualification runs, not paths.
  std::vector<std::string> group_qualification_manifests;
  std::optional<std::string> live_qualification_receipt;
  LiveQualificationBinding live_binding;
};

/// Reuse qualified provider/thread construction for a separately bounded kernel.
std::shared_ptr<GroupBackendBuilder> BuildQualifiedGroupBackendBuilder(
    const ResourcePlan&, const LingShengRuntimeConfiguration&,
    platform::GenericMpiQualificationInput world_evidence);

// Resource-only verifier: no synthetic OBC job is needed for ring execution.
class ResourcePlanLiveQualificationVerifier final
    : public platform::ProductPlatformLiveQualificationVerifier {
 public:
  ResourcePlanLiveQualificationVerifier(const ResourcePlan&, const LingShengRuntimeConfiguration&);
  ResourcePlanLiveQualificationVerifier(const AuthenticatedSwapResources&,const LingShengRuntimeConfiguration&);
  std::uint64_t fingerprint() const noexcept override { return fingerprint_; }
  platform::VerifiedGenericMpiQualification Verify(
      const platform::CompiledProductPlatformDescriptor&,
      const std::vector<platform::DonauRankResourceFacts>&) const override;
 private:
  void InitializeIdentity();
  const ResourcePlan resources_;
  const LingShengRuntimeConfiguration configuration_;
  const std::optional<AuthenticatedSwapResources> authenticated_{};
  std::uint64_t fingerprint_=0;
};
// Collective preparation is the caller's responsibility. The returned policy
// owns allocation/configuration evidence; its group contexts own MPI resources.
std::shared_ptr<platform::NativeContainedGroupPolicy> BuildQualifiedNativeGroupPolicy(
    const ResourcePlan&,const LingShengRuntimeConfiguration&,
    const platform::PreparedProductPlatformValidation&,
    const resource::ResourceInventory&,const resource::ExclusiveRankQuota&,
    const distributed::ProcessGroupPlacement&,std::size_t moment_compute_tile,
    const platform::VerifiedThreadRuntimePreflight* = nullptr,
    const SwapJobPlan* authenticated_swap_plan = nullptr);
std::shared_ptr<platform::NativeContainedGroupPolicy> BuildQualifiedNativeGroupPolicy(
    const AuthenticatedSwapResources&,const LingShengRuntimeConfiguration&,
    const platform::PreparedProductPlatformValidation&,
    const resource::ResourceInventory&,const resource::ExclusiveRankQuota&,
    const distributed::ProcessGroupPlacement&,std::size_t moment_compute_tile,
    const platform::VerifiedThreadRuntimePreflight* = nullptr);

/** Installs the deployment policy into SAM's existing product service. */
class LingShengExecutionExtension final
    : public sam::app::SamDistributedExecutionExtension,
      public platform::ProductPlatformLiveQualificationVerifier {
 public:
  LingShengExecutionExtension(PlannedSamJob job,
                              LingShengRuntimeConfiguration configuration);
  std::uint64_t fingerprint() const noexcept override;
  bool AcceptsQualifiedGenericMpi() const noexcept override {
    return configuration_.qualified_generic_mpi;
  }
  platform::RuntimeMemoryReservePolicy MemoryReservePolicy() const noexcept override {
    return platform::RuntimeMemoryReservePolicy::kFivePercent;
  }
  const platform::ProductPlatformLiveQualificationVerifier*
  LiveQualificationVerifier() const noexcept override;
  platform::VerifiedGenericMpiQualification Verify(
      const platform::CompiledProductPlatformDescriptor&,
      const std::vector<platform::DonauRankResourceFacts>&) const override;
  void ConfigureCommand(app::SamDistributedCliCommand*) const override;
  std::shared_ptr<distributed::NativeContainedLayerExecutor>
  BuildNativeContainedLayerExecutor(
      MPI_Comm, const platform::PreparedProductPlatformValidation&,
      platform::MpiCollectiveTransport&,
      const resource::ResourceInventory&, const resource::ExclusiveRankQuota&,
      const distributed::ProcessGroupPlacement&,
      const std::shared_ptr<local::MemoryLedger>&) const override;
  void ConfigureBackendFactory(distributed::FixedPartitionBackendFactory&,
                                platform::MpiCollectiveTransport&) const override;
  void ConfigureResourceCaps(const resource::ResourceInventory&,
                              const resource::ExclusiveRankQuota&,
                              resource::ResourceCaps*) const override;
  void ValidateRunInput(
      const app::SamDistributedCliCommand&, const CircuitIR&,
      const std::vector<distributed::DistributedPartitionBlockInput>&,
      const distributed::DynamicPartitionSchedule*,
      const distributed::CanonicalDistributedCheckpointV2Header*) const override;
  std::vector<distributed::DistributedProductShardAssignment>
  BuildBootstrapPlacement(
      const std::vector<distributed::DistributedPartitionBlockInput>&) const override;
  distributed::RecoveryPlacementPlan BuildRecoveryPlacement(
      const distributed::CanonicalDistributedCheckpointV2Header&,
      std::size_t io_tile_bytes) const override;
  std::unique_ptr<distributed::PersistentRegroupTaskExecutor> BuildRegroupExecutor(
      MPI_Comm, const app::SamDistributedCliCommand&,
      const platform::PreparedProductPlatformValidation&,
      platform::MpiCollectiveTransport&,
      const resource::ResourceInventory&, const resource::ExclusiveRankQuota&,
      const distributed::ProcessGroupPlacement&,
      const std::shared_ptr<local::MemoryLedger>&,
      benchmark::PerformanceProfileRecorder*) const override;
 private:
  const PlannedSamJob job_;
  const LingShengRuntimeConfiguration configuration_;
  std::uint64_t fingerprint_ = 0;
};
}  // namespace sam::lingsheng
#endif  // SAM_LINGSHENG_RUNTIME_H_

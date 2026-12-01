#ifndef SAM_APP_SAM_COMPLETE_PRODUCT_RUNTIME_H_
#define SAM_APP_SAM_COMPLETE_PRODUCT_RUNTIME_H_
#include "platform/lingsheng_platform_context_loader.h"
#include "platform/thread_runtime_preflight.h"
#include "resource/resource_inventory.h"
#include "distributed/process_group_placement.h"
namespace sam::app {
struct CompleteRuntimeResources final {
  CompleteRuntimeResources(sam::resource::ResourceInventory inventory_value,
                   sam::resource::ExclusiveRankQuota quota_value,
                   sam::resource::ResourceEnvelope envelope_value,
                   sam::distributed::ProcessGroupPlacement placement_value)
      : inventory(inventory_value), quota(quota_value),
        envelope(envelope_value), placement(placement_value) {}

  sam::resource::ResourceInventory inventory;
  sam::resource::ExclusiveRankQuota quota;
  sam::resource::ResourceEnvelope envelope;
  sam::distributed::ProcessGroupPlacement placement;
};


// Borrowed for this call only. The caller supplies topology/allocation policy;
// the shared path has no legacy node/rank defaults and never grants authority.
class CompleteRuntimeCapsConfigurer {
 public:
  virtual ~CompleteRuntimeCapsConfigurer() = default;
  virtual void Configure(const resource::ResourceInventory&,
      const resource::ExclusiveRankQuota&, resource::ResourceCaps*) const = 0;
};
struct CompleteProductRuntimePreparation {
  platform::PreparedProductPlatformValidation validation;
  std::optional<platform::GenericMpiRuntimeProfile> profile;
  std::optional<platform::VerifiedThreadRuntimePreflight> thread_preflight;
  platform::RankThreadBudgetSelection thread_selection{};
  std::optional<CompleteRuntimeResources> resources;
};
// Collective. Candidate must already be genuinely verified COMPLETE. Outputs
// own their values; keep them and all dependent MPI objects inside MPI lifetime.
// Backend callers must retain/check thread_preflight.RequireBackendIdentities.
void PrepareCompleteProductRuntime(MPI_Comm,
    const platform::CollectiveProductPlatformValidationCandidate&,
    std::size_t resolved_memory_bytes_per_rank, std::array<std::size_t,2> process_grid,
    const std::optional<platform::ThreadRuntimePreflightPaths>&,
    const std::vector<platform::PrequalifiedThreadBudgetRecord>&,
    const CompleteRuntimeCapsConfigurer&, CompleteProductRuntimePreparation*);
}
#endif

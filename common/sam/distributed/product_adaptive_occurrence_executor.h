#ifndef SAM_DISTRIBUTED_PRODUCT_ADAPTIVE_OCCURRENCE_EXECUTOR_H_
#define SAM_DISTRIBUTED_PRODUCT_ADAPTIVE_OCCURRENCE_EXECUTOR_H_

#include "distributed/adaptive_core_svd_orchestrator.h"
#include "distributed/product_occurrence_planning.h"

#include <memory>

namespace sam::resource {
class ExclusiveRankQuota;
class ResourceEnvelope;
class ResourceInventory;
}

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::distributed {

/// Product adapter that rebuilds one exact Stage 3 plan from each live state.
///
/// Geometry and backend-query results are agreed rank-wide before the adapter
/// delegates any numerical payload to AdaptiveDistributedOccurrenceExecutor.
class ProductAdaptiveOccurrenceExecutor final
    : public DistributedLazyPublishingOccurrenceExecutor {
 public:
  ProductAdaptiveOccurrenceExecutor(
      const sam::resource::ResourceInventory &inventory,
      const sam::resource::ExclusiveRankQuota &quota,
      const sam::resource::ResourceEnvelope &resources,
      const FixedPartitionBackendFactory &backends,
      const ProcessGroupPlacement &placement,
      const sam::resource::AdaptiveCoreSvdPolicyConfig &policy,
      ProductOccurrencePlanningConfig config,
      CollectiveTransport &transport,
      const ProcessPeakMemoryTelemetry &telemetry,
      std::shared_ptr<sam::local::MemoryLedger> ledger,
      sam::benchmark::PerformanceProfileRecorder *performance_profile =
          nullptr);
  ~ProductAdaptiveOccurrenceExecutor() override;

  ProductAdaptiveOccurrenceExecutor(ProductAdaptiveOccurrenceExecutor &&)
      noexcept;
  ProductAdaptiveOccurrenceExecutor &operator=(
      ProductAdaptiveOccurrenceExecutor &&) noexcept;
  ProductAdaptiveOccurrenceExecutor(
      const ProductAdaptiveOccurrenceExecutor &) = delete;
  ProductAdaptiveOccurrenceExecutor &operator=(
      const ProductAdaptiveOccurrenceExecutor &) = delete;

  DistributedOccurrencePublicationReceipt ExecuteAndCommit(
      const sam::local::CrossBlockGateTask &task,
      DistributedBlockMps *state) override;
  bool BindAdaptiveOccurrenceObserver(
      AdaptiveOccurrenceObserver *observer) noexcept override;
  const AdaptiveOccurrenceCommitObservation *
  LastAdaptiveOccurrenceCommitObservation() const noexcept override;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_PRODUCT_ADAPTIVE_OCCURRENCE_EXECUTOR_H_

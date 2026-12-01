#ifndef SAM_DISTRIBUTED_FORWARD_FACTORIZATION_REDISTRIBUTION_H_
#define SAM_DISTRIBUTED_FORWARD_FACTORIZATION_REDISTRIBUTION_H_

#include "distributed/distributed_redistribution_executor.h"
#include "distributed/persistent_matrix_redistribution.h"

#include <cstddef>
#include <memory>
#include <variant>
#include <vector>

namespace sam::distributed {

enum class ForwardRedistributionMode {
  kPreparedPersistent,
  kLegacyCompatibility,
};

/// Rank-local diagnostics from one completed forward redistribution.
struct ForwardRedistributionObservation {
  ForwardRedistributionMode mode =
      ForwardRedistributionMode::kLegacyCompatibility;
  FixedTranscriptBatchStatistics batch{};
  std::size_t destination_elements = 0;
  std::size_t resident_bytes = 0;
  std::size_t workspace_bytes = 0;
};

/// Move-only owner of either the prepared persistent matrix or the exact
/// compatibility result. The exposed payload is compact local row-major data.
class ForwardFactorizationMatrix final {
 public:
  ForwardFactorizationMatrix(ForwardFactorizationMatrix &&) noexcept;
  ForwardFactorizationMatrix &operator=(
      ForwardFactorizationMatrix &&) noexcept;
  ForwardFactorizationMatrix(const ForwardFactorizationMatrix &) = delete;
  ForwardFactorizationMatrix &operator=(
      const ForwardFactorizationMatrix &) = delete;

  const std::vector<sam::Complex> &local_payload() const noexcept;
  ForwardRedistributionMode mode() const noexcept;
  std::size_t resident_bytes() const noexcept;
  std::size_t workspace_bytes() const noexcept;

 private:
  using Storage =
      std::variant<PersistentDistributedMatrix, RankLocalRedistributedMatrix>;

  ForwardFactorizationMatrix(Storage storage, ForwardRedistributionMode mode,
                             std::size_t resident_bytes,
                             std::size_t workspace_bytes) noexcept;
  friend ForwardFactorizationMatrix
  ExecuteForwardFactorizationRedistribution(
      const DistributedBlockMps &, const GateLayout &,
      const FactorizationLayout &, const RedistributionPlan &,
      const CollectiveOperationKey &,
      const std::shared_ptr<sam::local::MemoryLedger> &,
      CollectiveTransport &, ForwardRedistributionObservation *);

  Storage storage_;
  ForwardRedistributionMode mode_;
  std::size_t resident_bytes_;
  std::size_t workspace_bytes_;
};

/// Selects the prepared persistent path collectively. Only structural
/// incompatibility discovered before payload starts may select legacy mode.
ForwardFactorizationMatrix ExecuteForwardFactorizationRedistribution(
    const DistributedBlockMps &source, const GateLayout &source_layout,
    const FactorizationLayout &destination,
    const RedistributionPlan &legacy_plan,
    const CollectiveOperationKey &operation,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport,
    ForwardRedistributionObservation *observation = nullptr);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_FORWARD_FACTORIZATION_REDISTRIBUTION_H_

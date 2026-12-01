#ifndef SAM_DISTRIBUTED_DISTRIBUTED_REDISTRIBUTION_EXECUTOR_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_REDISTRIBUTION_EXECUTOR_H_

#include "distributed/collective_transport.h"
#include "distributed/distributed_block_mps.h"
#include "distributed/execution_layout.h"
#include "distributed/redistribution_plan.h"
#include "local/memory_budget.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sam::distributed {

/// Move-only detached workspace candidate for one rank's factorization matrix.
///
/// The payload and its workspace reservation are owned by this object.  The payload is
/// immutable through this public interface and remains valid until this object
/// is destroyed or moved from.  It is bound to exactly one destination layout.
class RankLocalRedistributedMatrix final {
 public:
  /// Moves the owned workspace reservation and payload without copying data.
  RankLocalRedistributedMatrix(RankLocalRedistributedMatrix &&) noexcept;
  /// Releases this object's previous workspace reservation, then takes `other`.
  RankLocalRedistributedMatrix &operator=(
      RankLocalRedistributedMatrix &&) noexcept;
  RankLocalRedistributedMatrix(const RankLocalRedistributedMatrix &) = delete;
  RankLocalRedistributedMatrix &operator=(
      const RankLocalRedistributedMatrix &) = delete;

  /// Returns the immutable destination layout fingerprint.
  std::uint64_t layout_fingerprint() const noexcept;
  /// Returns the global matrix dimensions represented by this local payload.
  std::array<std::size_t, 2> global_shape() const noexcept;
  /// Returns the immutable logical rank that owns this payload.
  std::size_t logical_rank() const noexcept;
  /// Returns the owned row-major local block-cyclic payload.
  const std::vector<sam::Complex> &local_payload() const noexcept;

 private:
  RankLocalRedistributedMatrix(
      std::uint64_t layout_fingerprint,
      std::array<std::size_t, 2> global_shape, std::size_t logical_rank,
      std::vector<sam::Complex> local_payload,
      sam::local::MemoryReservation reservation) noexcept;

  friend RankLocalRedistributedMatrix ExecuteDistributedRedistribution(
      const DistributedBlockMps &, const GateLayout &,
      const FactorizationLayout &, const RedistributionPlan &,
      const CollectiveOperationKey &,
      const std::shared_ptr<sam::local::MemoryLedger> &, CollectiveTransport &);

  std::uint64_t layout_fingerprint_;
  std::array<std::size_t, 2> global_shape_;
  std::size_t logical_rank_;
  std::vector<sam::Complex> local_payload_;
  sam::local::MemoryReservation reservation_;
};

/// Executes one frozen redistribution plan through a synchronous transport.
///
/// `source`, layouts, plan and operation are borrowed immutable inputs.  The
/// non-null `ledger` owns all reservation accounting.  `transport` is borrowed
/// only for this synchronous call and must already be established on every
/// logical rank in the process group.  On any rejected input or transfer
/// failure no source shard or source reservation is modified.
RankLocalRedistributedMatrix ExecuteDistributedRedistribution(
    const DistributedBlockMps &source, const GateLayout &source_layout,
    const FactorizationLayout &destination, const RedistributionPlan &plan,
    const CollectiveOperationKey &operation,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_REDISTRIBUTION_EXECUTOR_H_

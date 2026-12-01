#ifndef SAM_DISTRIBUTED_FACTORIZATION_TO_GATE_EXECUTOR_H_
#define SAM_DISTRIBUTED_FACTORIZATION_TO_GATE_EXECUTOR_H_

#include "distributed/collective_transport.h"
#include "distributed/factorization_to_gate_redistribution.h"
#include "local/memory_budget.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sam::distributed {

class DistributedMpsSuccessorCandidate;
class RankLocalGateReplacement;

/// One detached replacement shard and its exact resident-memory lease.
class RankLocalGateReplacementShard final {
 public:
  RankLocalGateReplacementShard(RankLocalGateReplacementShard &&) noexcept =
      default;
  RankLocalGateReplacementShard &operator=(
      RankLocalGateReplacementShard &&) noexcept = default;
  RankLocalGateReplacementShard(const RankLocalGateReplacementShard &) =
      delete;
  RankLocalGateReplacementShard &operator=(
      const RankLocalGateReplacementShard &) = delete;

  const LogicalTensorShard &logical() const noexcept;
  const std::vector<sam::Complex> &payload() const noexcept;
  std::uint64_t checksum() const noexcept;

 private:
  RankLocalGateReplacementShard(
      const LogicalTensorShard &logical,
      std::vector<sam::Complex> payload,
      sam::local::MemoryReservation reservation);
  friend RankLocalGateReplacement
  ExecuteFactorizationToGateRedistribution(
      const std::vector<sam::Complex> &,
      const FactorizationToGateRedistributionPlan &, const GateLayout &,
      CollectiveTransport &,
      const std::shared_ptr<sam::local::MemoryLedger> &);
  friend class DistributedMpsSuccessorCandidate;

  std::unique_ptr<LogicalTensorShard> logical_;
  std::vector<sam::Complex> payload_;
  sam::local::MemoryReservation reservation_;
};

/// Move-only set of this rank's detached replacement gate shards.
class RankLocalGateReplacement final {
 public:
  RankLocalGateReplacement(RankLocalGateReplacement &&) noexcept = default;
  RankLocalGateReplacement &operator=(RankLocalGateReplacement &&) noexcept =
      default;
  RankLocalGateReplacement(const RankLocalGateReplacement &) = delete;
  RankLocalGateReplacement &operator=(const RankLocalGateReplacement &) =
      delete;

  FactorizationToGateSide side() const noexcept;
  std::uint64_t plan_fingerprint() const noexcept;
  const std::vector<RankLocalGateReplacementShard> &local_shards()
      const noexcept;
  std::size_t resident_bytes() const noexcept;

 private:
  RankLocalGateReplacement(
      FactorizationToGateSide side, std::uint64_t plan_fingerprint,
      std::vector<RankLocalGateReplacementShard> local_shards,
      std::size_t resident_bytes) noexcept;
  friend RankLocalGateReplacement
  ExecuteFactorizationToGateRedistribution(
      const std::vector<sam::Complex> &,
      const FactorizationToGateRedistributionPlan &, const GateLayout &,
      CollectiveTransport &,
      const std::shared_ptr<sam::local::MemoryLedger> &);
  friend class DistributedMpsSuccessorCandidate;

  FactorizationToGateSide side_;
  std::uint64_t plan_fingerprint_;
  std::vector<RankLocalGateReplacementShard> local_shards_;
  std::size_t resident_bytes_;
};

/// Executes one frozen reverse plan without modifying its source vector.
RankLocalGateReplacement ExecuteFactorizationToGateRedistribution(
    const std::vector<sam::Complex> &source_payload,
    const FactorizationToGateRedistributionPlan &plan,
    const GateLayout &destination_layout, CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_FACTORIZATION_TO_GATE_EXECUTOR_H_

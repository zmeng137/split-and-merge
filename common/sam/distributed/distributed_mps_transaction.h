#ifndef SAM_DISTRIBUTED_DISTRIBUTED_MPS_TRANSACTION_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_MPS_TRANSACTION_H_

#include "distributed/collective_transport.h"
#include "distributed/distributed_block_mps.h"
#include "distributed/distributed_publication_types.h"
#include "distributed/distributed_svd_back_transform.h"
#include "distributed/execution_layout.h"
#include "distributed/factorization_to_gate_executor.h"
#include "distributed/factorization_to_gate_redistribution.h"
#include "distributed/fixed_partition_execution_schedule.h"
#include "local/cross_block_gate_plan.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sam::distributed {

/// Move-only lease preventing two live successor candidates for one state.
class DistributedCommitLease final {
 public:
  DistributedCommitLease(DistributedCommitLease &&other) noexcept;
  DistributedCommitLease &operator=(DistributedCommitLease &&other) noexcept;
  DistributedCommitLease(const DistributedCommitLease &) = delete;
  DistributedCommitLease &operator=(const DistributedCommitLease &) = delete;
  ~DistributedCommitLease();

 private:
  explicit DistributedCommitLease(
      std::shared_ptr<detail::DistributedCommitControl> control) noexcept;
  static DistributedCommitLease Acquire(
      const std::shared_ptr<detail::DistributedCommitControl> &control);
  bool active() const noexcept;
  bool SameControl(
      const std::shared_ptr<detail::DistributedCommitControl> &control)
      const noexcept;
  void ReleaseAfterCommit() noexcept;
  friend class DistributedMpsSuccessorCandidate;
  friend class DistributedBlockMps;

  std::shared_ptr<detail::DistributedCommitControl> control_;
  bool active_ = false;
};

/// Complete immutable successor state held behind a one-owner commit lease.
class DistributedMpsSuccessorCandidate final {
 public:
  DistributedMpsSuccessorCandidate(
      DistributedMpsSuccessorCandidate &&) noexcept = default;
  DistributedMpsSuccessorCandidate &operator=(
      DistributedMpsSuccessorCandidate &&) noexcept = default;
  DistributedMpsSuccessorCandidate(
      const DistributedMpsSuccessorCandidate &) = delete;
  DistributedMpsSuccessorCandidate &operator=(
      const DistributedMpsSuccessorCandidate &) = delete;

  std::uint64_t source_generation() const noexcept;
  std::uint64_t successor_generation() const noexcept;
  std::uint64_t manifest_fingerprint() const noexcept;
  std::size_t local_new_resident_bytes() const noexcept;

 private:
  static DistributedCommitLease AcquireLease(
      const DistributedBlockMps &current,
      const std::shared_ptr<sam::local::MemoryLedger> &ledger);
  static DistributedMpsSuccessorCandidate Assemble(
      const DistributedBlockMps &current,
      DistributedSvdBackTransformCandidate &&back_transform,
      RankLocalGateReplacement &&left_replacement,
      RankLocalGateReplacement &&right_replacement,
      const FixedPartitionExecutionSchedule &schedule,
      const GateLayout &left_successor_layout,
      const GateLayout &right_successor_layout,
      const FactorizationToGateRedistributionPlan &left_plan,
      const FactorizationToGateRedistributionPlan &right_plan,
      const std::vector<std::uint64_t> &manifest_checksums,
      std::uint64_t manifest_fingerprint,
      DistributedCommitLease lease);
  DistributedMpsSuccessorCandidate(
      DistributedBlockMps successor, DistributedCommitLease lease,
      std::uint64_t source_generation, std::uint64_t successor_generation,
      std::uint64_t manifest_fingerprint,
      std::uint64_t schedule_fingerprint,
      std::uint64_t process_group_fingerprint,
      std::size_t layer_ordinal, std::size_t gate_ordinal,
      sam::local::TruncationDecision decision,
      std::size_t local_new_resident_bytes) noexcept;
  bool active() const noexcept;
  bool MatchesState(const DistributedBlockMps &state) const noexcept;
  void CommitInto(DistributedBlockMps *state) noexcept;
  void CommitAfterFinalAgreement(
      DistributedBlockMps *state,
      const FixedPartitionExecutionSchedule &schedule,
      CollectiveTransport &transport);
  friend DistributedMpsSuccessorCandidate
  BuildDistributedMpsSuccessorCandidate(
      const DistributedBlockMps &, DistributedSvdBackTransformCandidate &&,
      const FixedPartitionExecutionSchedule &, const GateLayout &,
      const GateLayout &, const FactorizationToGateRedistributionPlan &,
      const FactorizationToGateRedistributionPlan &, CollectiveTransport &,
      const std::shared_ptr<sam::local::MemoryLedger> &);
  friend void CommitDistributedMpsSuccessor(
      DistributedBlockMps *, DistributedMpsSuccessorCandidate &&,
      const FixedPartitionExecutionSchedule &, CollectiveTransport &);
  friend DistributedOccurrencePublicationReceipt
  CommitDistributedMpsSuccessorForPublication(
      DistributedBlockMps *, DistributedMpsSuccessorCandidate &&,
      const sam::local::CrossBlockGateTask &,
      const FixedPartitionExecutionSchedule &, CollectiveTransport &, double,
      DistributedPublicationClass);

  DistributedBlockMps successor_;
  DistributedCommitLease lease_;
  std::uint64_t source_generation_;
  std::uint64_t successor_generation_;
  std::uint64_t manifest_fingerprint_;
  std::uint64_t schedule_fingerprint_;
  std::uint64_t process_group_fingerprint_;
  std::size_t layer_ordinal_;
  std::size_t gate_ordinal_;
  sam::local::TruncationDecision decision_;
  std::size_t local_new_resident_bytes_;
};

/// Builds a complete successor without mutating `current`.
DistributedMpsSuccessorCandidate BuildDistributedMpsSuccessorCandidate(
    const DistributedBlockMps &current,
    DistributedSvdBackTransformCandidate &&back_transform,
    const FixedPartitionExecutionSchedule &schedule,
    const GateLayout &left_successor_layout,
    const GateLayout &right_successor_layout,
    const FactorizationToGateRedistributionPlan &left_plan,
    const FactorizationToGateRedistributionPlan &right_plan,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger);

/// Commits only after a final uniform readiness agreement.
void CommitDistributedMpsSuccessor(
    DistributedBlockMps *state,
    DistributedMpsSuccessorCandidate &&candidate,
    const FixedPartitionExecutionSchedule &schedule,
    CollectiveTransport &transport);

/// Additive publication bridge; the legacy void commit remains unchanged.
DistributedOccurrencePublicationReceipt
CommitDistributedMpsSuccessorForPublication(
    DistributedBlockMps *state,
    DistributedMpsSuccessorCandidate &&candidate,
    const sam::local::CrossBlockGateTask &task,
    const FixedPartitionExecutionSchedule &schedule,
    CollectiveTransport &transport, double reconstruction_residual,
    DistributedPublicationClass publication_class);

/// Canonical placement-independent identity of one authenticated cross task.
std::uint64_t CanonicalCrossBlockTaskFingerprint(
    const sam::local::CrossBlockGateTask &task) noexcept;

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_MPS_TRANSACTION_H_

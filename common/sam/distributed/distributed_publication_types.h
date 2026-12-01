#ifndef SAM_DISTRIBUTED_DISTRIBUTED_PUBLICATION_TYPES_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_PUBLICATION_TYPES_H_

#include "distributed/collective_transport.h"
#include "distributed/distributed_block_mps.h"
#include "local/truncation_policy.h"

#include <cstddef>
#include <cstdint>
#include <array>
#include <memory>
#include <vector>

namespace sam::local {
class CrossBlockGateTask;
}

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::distributed {

class DistributedMpsSuccessorCandidate;
class FixedPartitionExecutionSchedule;

/// Stable scientific qualification written into a distributed checkpoint.
enum class DistributedPublicationClass : std::uint8_t {
  kExactPublishable = 0,
  kCertifiedTruncatedPublishable = 1,
  kDiagnosticOnly = 2,
};

/// Scientific fields captured from one real committed occurrence.
struct CanonicalOccurrenceRecordInput {
  std::size_t layer_ordinal;
  std::size_t gate_ordinal;
  std::size_t occurrence_ordinal;
  std::uint64_t source_generation;
  std::uint64_t successor_generation;
  std::uint64_t logical_task_fingerprint;
  sam::local::RetentionDecisionKind decision_kind;
  sam::local::TruncationDecision decision;
  double reconstruction_residual;
  DistributedPublicationClass publication_class;
};

class CanonicalDistributedCheckpointDecoder;
class DistributedPublicationSession;
class DistributedNormPlan;
class CanonicalDistributedCheckpointPlan;
class DistributedCheckpointIo;
class RecoveryPlacementPlan;
struct RecoveredDistributedCheckpoint;

namespace detail {
#if defined(SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS) && \
    SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS == 1
class PublicationTypesTestPeer;
#endif
}  // namespace detail

/// Immutable backend- and placement-independent journal row.
class CanonicalOccurrenceRecord final {
 public:
  CanonicalOccurrenceRecord(const CanonicalOccurrenceRecord &) = default;
  CanonicalOccurrenceRecord &operator=(const CanonicalOccurrenceRecord &) =
      default;
  CanonicalOccurrenceRecord(CanonicalOccurrenceRecord &&) noexcept = default;
  CanonicalOccurrenceRecord &operator=(CanonicalOccurrenceRecord &&) noexcept =
      default;

  std::size_t layer_ordinal() const noexcept;
  std::size_t gate_ordinal() const noexcept;
  std::size_t occurrence_ordinal() const noexcept;
  std::uint64_t source_generation() const noexcept;
  std::uint64_t successor_generation() const noexcept;
  std::uint64_t logical_task_fingerprint() const noexcept;
  sam::local::RetentionDecisionKind decision_kind() const noexcept;
  const sam::local::TruncationDecision &decision() const noexcept;
  double reconstruction_residual() const noexcept;
  DistributedPublicationClass publication_class() const noexcept;
  std::uint64_t canonical_fingerprint() const noexcept;

 private:
  explicit CanonicalOccurrenceRecord(CanonicalOccurrenceRecordInput input,
                                     std::uint64_t fingerprint);
  static CanonicalOccurrenceRecord ValidateAndCreate(
      const CanonicalOccurrenceRecordInput &input);
  friend class DistributedOccurrencePublicationReceipt;
  friend class CanonicalDistributedCheckpointDecoder;
#if defined(SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS) && \
    SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS == 1
  friend class detail::PublicationTypesTestPeer;
#endif

  CanonicalOccurrenceRecordInput input_;
  std::uint64_t fingerprint_;
};

/// Move-only proof that one real Stage 3B candidate reached CommitTail.
class DistributedOccurrencePublicationReceipt final {
 public:
  DistributedOccurrencePublicationReceipt(
      DistributedOccurrencePublicationReceipt &&other) noexcept;
  DistributedOccurrencePublicationReceipt &operator=(
      DistributedOccurrencePublicationReceipt &&other) noexcept;
  DistributedOccurrencePublicationReceipt(
      const DistributedOccurrencePublicationReceipt &) = delete;
  DistributedOccurrencePublicationReceipt &operator=(
      const DistributedOccurrencePublicationReceipt &) = delete;

  const CanonicalOccurrenceRecord &canonical_record() const noexcept;
  bool valid() const noexcept;

 private:
  explicit DistributedOccurrencePublicationReceipt(
      CanonicalOccurrenceRecord record) noexcept;
  static DistributedOccurrencePublicationReceipt Prepare(
      const CanonicalOccurrenceRecordInput &input);
  friend DistributedOccurrencePublicationReceipt
  CommitDistributedMpsSuccessorForPublication(
      DistributedBlockMps *, DistributedMpsSuccessorCandidate &&,
      const sam::local::CrossBlockGateTask &,
      const FixedPartitionExecutionSchedule &, CollectiveTransport &, double,
      DistributedPublicationClass);

  CanonicalOccurrenceRecord record_;
  bool valid_ = true;
};

/// Immutable contiguous scientific journal; construction is authority-bound.
class CanonicalOccurrenceJournal final {
 public:
  CanonicalOccurrenceJournal(CanonicalOccurrenceJournal &&) noexcept = default;
  CanonicalOccurrenceJournal &operator=(CanonicalOccurrenceJournal &&) noexcept =
      default;
  CanonicalOccurrenceJournal(const CanonicalOccurrenceJournal &) = delete;
  CanonicalOccurrenceJournal &operator=(const CanonicalOccurrenceJournal &) =
      delete;

  const std::vector<CanonicalOccurrenceRecord> &records() const noexcept;
  std::uint64_t first_generation() const noexcept;
  std::uint64_t final_generation() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  CanonicalOccurrenceJournal(std::vector<CanonicalOccurrenceRecord> records,
                             std::uint64_t first_generation,
                             std::uint64_t final_generation,
                             std::uint64_t fingerprint);
  static CanonicalOccurrenceJournal ValidateAndCreate(
      std::vector<CanonicalOccurrenceRecord> records);
  static CanonicalOccurrenceJournal Bootstrap(std::uint64_t generation);
  friend class DistributedPublicationSession;
  friend class CanonicalDistributedCheckpointDecoder;
#if defined(SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS) && \
    SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS == 1
  friend class detail::PublicationTypesTestPeer;
#endif

  std::vector<CanonicalOccurrenceRecord> records_;
  std::uint64_t first_generation_;
  std::uint64_t final_generation_;
  std::uint64_t fingerprint_;
};

/// Move-only lease that freezes one formal Stage 3B generation for publication.
class CommittedGenerationSnapshot final {
 public:
  CommittedGenerationSnapshot(CommittedGenerationSnapshot &&other) noexcept;
  CommittedGenerationSnapshot &operator=(
      CommittedGenerationSnapshot &&other) noexcept;
  CommittedGenerationSnapshot(const CommittedGenerationSnapshot &) = delete;
  CommittedGenerationSnapshot &operator=(const CommittedGenerationSnapshot &) =
      delete;
  ~CommittedGenerationSnapshot() noexcept;

  const DistributedBlockMps &state() const noexcept;
  std::uint64_t generation() const noexcept;
  std::uint64_t canonical_identity_fingerprint() const noexcept;

 private:
  CommittedGenerationSnapshot(
      const DistributedBlockMps *state,
      std::shared_ptr<detail::DistributedCommitControl> control,
      std::uint64_t canonical_identity_fingerprint) noexcept;
  friend CommittedGenerationSnapshot BindCommittedGenerationSnapshot(
      const DistributedBlockMps &, CollectiveTransport &);
  friend class FinalNormalizationCandidate;

  void Release() noexcept;

  const DistributedBlockMps *state_ = nullptr;
  std::shared_ptr<detail::DistributedCommitControl> control_;
  std::uint64_t canonical_identity_fingerprint_ = 0;
};

/// Acquires the Stage 3B commit control and agrees on one canonical snapshot.
CommittedGenerationSnapshot BindCommittedGenerationSnapshot(
    const DistributedBlockMps &state, CollectiveTransport &transport);

/// Linear proof produced only by the Stage 3C norm executor.
class VerifiedDistributedNorm final {
 public:
  VerifiedDistributedNorm(VerifiedDistributedNorm &&other) noexcept;
  VerifiedDistributedNorm &operator=(VerifiedDistributedNorm &&other) noexcept;
  VerifiedDistributedNorm(const VerifiedDistributedNorm &) = delete;
  VerifiedDistributedNorm &operator=(const VerifiedDistributedNorm &) = delete;

  std::uint64_t generation() const noexcept;
  std::uint64_t snapshot_fingerprint() const noexcept;
  std::uint64_t arithmetic_fingerprint() const noexcept;
  double norm2() const noexcept;
  double imaginary_residual() const noexcept;
  std::uint64_t algorithm_identity() const noexcept;
  bool valid() const noexcept;

 private:
  VerifiedDistributedNorm(std::uint64_t generation,
                          std::uint64_t snapshot_fingerprint,
                          std::uint64_t arithmetic_fingerprint, double norm2,
                          double imaginary_residual) noexcept;
  friend VerifiedDistributedNorm ComputeDistributedNorm(
      const CommittedGenerationSnapshot &, const DistributedNormPlan &,
      CollectiveTransport &,
      const std::shared_ptr<sam::local::MemoryLedger> &,
      sam::benchmark::PerformanceProfileRecorder *);
  friend class CanonicalDistributedCheckpointDecoder;

  std::uint64_t generation_;
  std::uint64_t snapshot_fingerprint_;
  std::uint64_t arithmetic_fingerprint_;
  double norm2_;
  double imaginary_residual_;
  bool valid_ = true;
#if defined(SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS) && \
    SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS == 1
  friend class detail::PublicationTypesTestPeer;
#endif
};

/// Linear proof produced only after canonical checkpoint durability succeeds.
class VerifiedDistributedCheckpoint final {
 public:
  VerifiedDistributedCheckpoint(
      VerifiedDistributedCheckpoint &&other) noexcept;
  VerifiedDistributedCheckpoint &operator=(
      VerifiedDistributedCheckpoint &&other) noexcept;
  VerifiedDistributedCheckpoint(const VerifiedDistributedCheckpoint &) = delete;
  VerifiedDistributedCheckpoint &operator=(
      const VerifiedDistributedCheckpoint &) = delete;

  std::uint64_t generation() const noexcept;
  std::uint64_t snapshot_fingerprint() const noexcept;
  std::uint64_t norm_arithmetic_fingerprint() const noexcept;
  std::uint64_t plan_fingerprint() const noexcept;
  std::uint64_t request_identity() const noexcept;
  std::uint64_t total_bytes() const noexcept;
  const std::array<std::uint8_t, 32> &sha256() const noexcept;
  DistributedPublicationClass publication_class() const noexcept;
  bool valid() const noexcept;

 private:
  VerifiedDistributedCheckpoint(
      std::uint64_t generation, std::uint64_t snapshot_fingerprint,
      std::uint64_t norm_arithmetic_fingerprint,
      std::uint64_t plan_fingerprint, std::uint64_t request_identity,
      std::uint64_t total_bytes, std::array<std::uint8_t, 32> sha256,
      DistributedPublicationClass publication_class) noexcept;
  friend VerifiedDistributedCheckpoint PublishDistributedCheckpoint(
      const CommittedGenerationSnapshot &, const VerifiedDistributedNorm &,
      const CanonicalDistributedCheckpointPlan &,
      const CanonicalOccurrenceJournal &, DistributedPublicationClass,
      CollectiveTransport &, DistributedCheckpointIo &, std::size_t);

  std::uint64_t generation_;
  std::uint64_t snapshot_fingerprint_;
  std::uint64_t norm_arithmetic_fingerprint_;
  std::uint64_t plan_fingerprint_;
  std::uint64_t request_identity_;
  std::uint64_t total_bytes_;
  std::array<std::uint8_t, 32> sha256_;
  DistributedPublicationClass publication_class_;
  bool valid_ = true;
};

/// Formal continuation authority for exactly one durable generation.
class DurableGenerationAnchor final {
 public:
  DurableGenerationAnchor(DurableGenerationAnchor &&other) noexcept;
  DurableGenerationAnchor &operator=(DurableGenerationAnchor &&other) noexcept;
  DurableGenerationAnchor(const DurableGenerationAnchor &) = delete;
  DurableGenerationAnchor &operator=(const DurableGenerationAnchor &) = delete;

  std::uint64_t generation() const noexcept;
  std::uint64_t snapshot_fingerprint() const noexcept;
  const std::array<std::uint8_t, 32> &checkpoint_sha256() const noexcept;
  bool valid() const noexcept;

 private:
  DurableGenerationAnchor(
      std::uint64_t generation, std::uint64_t snapshot_fingerprint,
      std::array<std::uint8_t, 32> checkpoint_sha256) noexcept;
  friend RecoveredDistributedCheckpoint RecoverDistributedCheckpoint(
      DistributedCheckpointIo &, const RecoveryPlacementPlan &,
      CollectiveTransport &,
      const std::shared_ptr<sam::local::MemoryLedger> &, bool);
  friend class DistributedPublicationSession;
#if defined(SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS) && \
    SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS == 1
  friend class detail::PublicationTypesTestPeer;
#endif

  std::uint64_t generation_;
  std::uint64_t snapshot_fingerprint_;
  std::array<std::uint8_t, 32> checkpoint_sha256_;
  bool valid_ = true;
};

/// Durable output that is intentionally unusable as formal continuation input.
class DurableDiagnosticArtifact final {
 public:
  DurableDiagnosticArtifact(DurableDiagnosticArtifact &&other) noexcept;
  DurableDiagnosticArtifact &operator=(
      DurableDiagnosticArtifact &&other) noexcept;
  DurableDiagnosticArtifact(const DurableDiagnosticArtifact &) = delete;
  DurableDiagnosticArtifact &operator=(const DurableDiagnosticArtifact &) =
      delete;

  std::uint64_t generation() const noexcept;
  const std::array<std::uint8_t, 32> &checkpoint_sha256() const noexcept;
  bool valid() const noexcept;

 private:
  DurableDiagnosticArtifact(
      std::uint64_t generation,
      std::array<std::uint8_t, 32> checkpoint_sha256) noexcept;
  friend RecoveredDistributedCheckpoint RecoverDistributedCheckpoint(
      DistributedCheckpointIo &, const RecoveryPlacementPlan &,
      CollectiveTransport &,
      const std::shared_ptr<sam::local::MemoryLedger> &, bool);
  friend class DistributedPublicationSession;

  std::uint64_t generation_;
  std::array<std::uint8_t, 32> checkpoint_sha256_;
  bool valid_ = true;
};

#if defined(SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS) && \
    SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS == 1
/// Test-only access to private record validation; absent from production builds.
class detail::PublicationTypesTestPeer final {
 public:
  static CanonicalOccurrenceRecord MakeRecord(
      const CanonicalOccurrenceRecordInput &input);
  static CanonicalOccurrenceJournal MakeJournal(
      std::vector<CanonicalOccurrenceRecord> records);
  static CanonicalOccurrenceJournal MakeBootstrapJournal(
      std::uint64_t generation);
  static VerifiedDistributedNorm MakeVerifiedNorm(
      std::uint64_t generation, std::uint64_t snapshot_fingerprint,
      std::uint64_t arithmetic_fingerprint, double norm2,
      double imaginary_residual);
  static DurableGenerationAnchor MakeAnchor(
      std::uint64_t generation, std::uint64_t snapshot_fingerprint,
      std::array<std::uint8_t, 32> checkpoint_sha256);
  /// Fails snapshot metadata preparation after this many successful calls on
  /// the current test thread.
  static void FailSnapshotMetadataAllocationAfter(
      std::size_t successful_calls) noexcept;
};
#endif

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_PUBLICATION_TYPES_H_

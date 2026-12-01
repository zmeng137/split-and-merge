#ifndef SAM_DISTRIBUTED_DISTRIBUTED_PUBLICATION_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_PUBLICATION_H_

#include "distributed/distributed_checkpoint.h"
#include "distributed/distributed_mps_transaction.h"
#include "distributed/distributed_norm.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace sam::distributed {

enum class PublicationSessionStatus : std::uint8_t {
  kReady = 0,
  kPublicationRetryRequired = 1,
  kRecoveryRequired = 2,
  kScientificFailure = 3,
  kDurabilityUncertain = 4,
};

struct DistributedPublicationOptions {
  DistributedNormOptions norm;
  DistributedPublicationClass publication_class;
  std::uint64_t native_offset_max;
  std::size_t readback_tile_bytes;
  std::shared_ptr<sam::local::MemoryLedger> ledger;
};

struct DistributedPublicationRuntimeProvenance {
  std::uint64_t process_group_fingerprint;
  std::uint64_t norm_runtime_fingerprint;
  std::size_t logical_rank;
  std::size_t logical_size;
};

struct DistributedRangePublicationResult {
  std::size_t completed_occurrences;
  std::uint64_t generation;
  double norm2;
  double imaginary_residual;
  std::uint64_t final_request_identity;
  std::array<std::uint8_t, 32> checkpoint_sha256;
  std::uint64_t journal_fingerprint;
  DistributedPublicationClass publication_class;
  std::optional<DurableGenerationAnchor> anchor;
  std::optional<DurableDiagnosticArtifact> diagnostic_artifact;
  DistributedPublicationRuntimeProvenance runtime;
};

struct DistributedBootstrapPublicationResult;
class AdaptiveOccurrenceObserver;
struct AdaptiveOccurrenceCommitObservation;

class DistributedPublishingOccurrenceExecutor {
 public:
  virtual ~DistributedPublishingOccurrenceExecutor() = default;
  virtual DistributedOccurrencePublicationReceipt ExecuteAndCommit(
      const sam::local::CrossBlockGateTask &task,
      const FixedPartitionExecutionSchedule &schedule,
      DistributedBlockMps *state) = 0;
};

/// Builds and commits one occurrence from the current live state generation.
class DistributedLazyPublishingOccurrenceExecutor {
 public:
  virtual ~DistributedLazyPublishingOccurrenceExecutor() = default;
  /// Binds a synchronous observer for one layer-runner call. Existing
  /// implementations reject non-null observers without changing behavior.
  virtual bool BindAdaptiveOccurrenceObserver(
      AdaptiveOccurrenceObserver *observer) noexcept {
    return observer == nullptr;
  }
  virtual const AdaptiveOccurrenceCommitObservation *
  LastAdaptiveOccurrenceCommitObservation() const noexcept {
    return nullptr;
  }
  virtual DistributedOccurrencePublicationReceipt ExecuteAndCommit(
      const sam::local::CrossBlockGateTask &task,
      DistributedBlockMps *state) = 0;
};

/// Stateful formal-publication boundary; it never owns mutable tensor data.
class DistributedPublicationSession final {
 public:
  DistributedPublicationSession(DistributedPublicationSession &&) noexcept =
      default;
  DistributedPublicationSession &operator=(
      DistributedPublicationSession &&) noexcept = default;
  DistributedPublicationSession(const DistributedPublicationSession &) =
      delete;
  DistributedPublicationSession &operator=(
      const DistributedPublicationSession &) = delete;

  std::uint64_t durable_generation() const noexcept;
  bool mutation_allowed() const noexcept;
  PublicationSessionStatus status() const noexcept;

 private:
  class OccurrenceDispatcher;
  class StaticOccurrenceDispatcher;
  class LazyOccurrenceDispatcher;

  DistributedPublicationSession(std::uint64_t durable_generation,
                                std::uint64_t durable_snapshot_fingerprint);
  static DistributedRangePublicationResult ExecuteAndPublishRange(
      const std::vector<sam::local::CrossBlockGateTask> &tasks,
      DistributedBlockMps *state, DurableGenerationAnchor &&input_anchor,
      OccurrenceDispatcher &dispatcher, CollectiveTransport &transport,
      DistributedCheckpointIo &io,
      const DistributedPublicationOptions &options,
      DistributedPublicationSession *session);
  static CanonicalOccurrenceJournal BuildJournal(
      const std::vector<CanonicalOccurrenceRecord> &records,
      std::uint64_t generation);
  static DurableGenerationAnchor MakeAnchor(
      const VerifiedDistributedCheckpoint &checkpoint);
  static DurableDiagnosticArtifact MakeDiagnostic(
      const VerifiedDistributedCheckpoint &checkpoint);
  friend DistributedPublicationSession BeginDistributedPublicationSession(
      const DistributedBlockMps &, const DurableGenerationAnchor &,
      CollectiveTransport &);
  friend DistributedBootstrapPublicationResult
  BootstrapAndPublishDistributedState(
      const DistributedBlockMps &, CollectiveTransport &,
      DistributedCheckpointIo &, const DistributedPublicationOptions &);
  friend DistributedRangePublicationResult ExecuteAndPublishDistributedRange(
      const std::vector<sam::local::CrossBlockGateTask> &,
      const std::vector<const FixedPartitionExecutionSchedule *> &,
      DistributedBlockMps *, DurableGenerationAnchor &&,
      DistributedPublishingOccurrenceExecutor &, CollectiveTransport &,
      DistributedCheckpointIo &, const DistributedPublicationOptions &,
      DistributedPublicationSession *);
  friend DistributedRangePublicationResult
  ExecuteAndPublishLazyDistributedRange(
      const std::vector<sam::local::CrossBlockGateTask> &,
      DistributedBlockMps *, DurableGenerationAnchor &&,
      DistributedLazyPublishingOccurrenceExecutor &, CollectiveTransport &,
      DistributedCheckpointIo &, const DistributedPublicationOptions &,
      DistributedPublicationSession *);

  std::uint64_t durable_generation_;
  std::uint64_t durable_snapshot_fingerprint_;
  bool mutation_allowed_ = true;
  PublicationSessionStatus status_ = PublicationSessionStatus::kReady;
  std::vector<CanonicalOccurrenceRecord> pending_records_;
  std::uint64_t pending_generation_ = 0;
  std::uint64_t pending_snapshot_fingerprint_ = 0;
  std::uint64_t pending_request_identity_ = 0;
  DistributedPublicationClass pending_publication_class_ =
      DistributedPublicationClass::kExactPublishable;
};

struct DistributedBootstrapPublicationResult {
  DistributedRangePublicationResult publication;
  DistributedPublicationSession session;
};

/// Publishes a deterministic initial state and creates its first authority.
DistributedBootstrapPublicationResult BootstrapAndPublishDistributedState(
    const DistributedBlockMps &state, CollectiveTransport &transport,
    DistributedCheckpointIo &io,
    const DistributedPublicationOptions &options);

DistributedPublicationSession BeginDistributedPublicationSession(
    const DistributedBlockMps &state,
    const DurableGenerationAnchor &anchor,
    CollectiveTransport &transport);

DistributedRangePublicationResult ExecuteAndPublishDistributedRange(
    const std::vector<sam::local::CrossBlockGateTask> &tasks,
    const std::vector<const FixedPartitionExecutionSchedule *> &schedules,
    DistributedBlockMps *state, DurableGenerationAnchor &&input_anchor,
    DistributedPublishingOccurrenceExecutor &executor,
    CollectiveTransport &transport, DistributedCheckpointIo &io,
    const DistributedPublicationOptions &options,
    DistributedPublicationSession *session);

DistributedRangePublicationResult ExecuteAndPublishLazyDistributedRange(
    const std::vector<sam::local::CrossBlockGateTask> &tasks,
    DistributedBlockMps *state, DurableGenerationAnchor &&input_anchor,
    DistributedLazyPublishingOccurrenceExecutor &executor,
    CollectiveTransport &transport, DistributedCheckpointIo &io,
    const DistributedPublicationOptions &options,
    DistributedPublicationSession *session);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_PUBLICATION_H_

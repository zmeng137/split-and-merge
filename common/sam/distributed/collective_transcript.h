#ifndef SAM_DISTRIBUTED_COLLECTIVE_TRANSCRIPT_H_
#define SAM_DISTRIBUTED_COLLECTIVE_TRANSCRIPT_H_

#include "distributed/collective_transport.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace sam::distributed {

/// Immutable construction fields for the fixed-transcript protocol.
struct CollectiveTranscriptIntentV1Input {
  std::uint64_t process_group_fingerprint;
  std::size_t logical_size;
  std::uint64_t schedule_fingerprint;
  std::uint64_t provider_contract_fingerprint;
  std::uint64_t event_id;
  std::uint64_t state_generation;
  std::uint64_t base_phase_ordinal;
  std::size_t symmetric_phase_count;
  std::size_t maximum_frame_elements;
  std::size_t maximum_rounds;
  /// Maximum number of finalized frames whose metadata/payload requests may
  /// be owned by one bounded main-thread MPI window.
  std::size_t maximum_inflight_frames = 1;
};

/// Authenticated immutable identity and limits for one prepared batch.
class CollectiveTranscriptIntentV1 final {
 public:
  std::uint64_t process_group_fingerprint() const noexcept {
    return input_.process_group_fingerprint;
  }
  std::size_t logical_size() const noexcept { return input_.logical_size; }
  std::uint64_t schedule_fingerprint() const noexcept {
    return input_.schedule_fingerprint;
  }
  std::uint64_t provider_contract_fingerprint() const noexcept {
    return input_.provider_contract_fingerprint;
  }
  std::uint64_t event_id() const noexcept { return input_.event_id; }
  std::uint64_t state_generation() const noexcept {
    return input_.state_generation;
  }
  std::uint64_t base_phase_ordinal() const noexcept {
    return input_.base_phase_ordinal;
  }
  std::size_t symmetric_phase_count() const noexcept {
    return input_.symmetric_phase_count;
  }
  std::size_t maximum_frame_elements() const noexcept {
    return input_.maximum_frame_elements;
  }
  std::size_t maximum_rounds() const noexcept {
    return input_.maximum_rounds;
  }
  std::size_t maximum_inflight_frames() const noexcept {
    return input_.maximum_inflight_frames;
  }
  /// Full rank-local identity, including the locally affordable window cap.
  std::uint64_t fingerprint() const noexcept { return fingerprint_; }
  /// Rank-wide wire identity. Local resource-policy fields are excluded.
  std::uint64_t protocol_fingerprint() const noexcept {
    return protocol_fingerprint_;
  }

 private:
  CollectiveTranscriptIntentV1(CollectiveTranscriptIntentV1Input input,
                               std::uint64_t fingerprint,
                               std::uint64_t protocol_fingerprint) noexcept
      : input_(input), fingerprint_(fingerprint),
        protocol_fingerprint_(protocol_fingerprint) {}
  friend CollectiveTranscriptIntentV1 BuildCollectiveTranscriptIntentV1(
      CollectiveTranscriptIntentV1Input input);

  CollectiveTranscriptIntentV1Input input_;
  std::uint64_t fingerprint_;
  std::uint64_t protocol_fingerprint_;
};

/// Validates and freezes one fixed-transcript intent.
CollectiveTranscriptIntentV1 BuildCollectiveTranscriptIntentV1(
    CollectiveTranscriptIntentV1Input input);

/// Dynamic array storage retained by a prepared batch, including pair-count
/// certification. Excludes object/control storage and wave aggregate scratch.
std::size_t FixedTranscriptBatchDynamicStorageBytes(std::size_t logical_size);

/// Additional preparation scratch alive alongside every batch: two count
/// arrays and panel word offsets. Excludes already charged session objects.
std::size_t FixedTranscriptWaveAggregateStorageBytes(
    std::size_t logical_size, std::size_t panel_count);

/// One idempotent, allocation-free provider result for a frozen pair round.
struct FixedTranscriptRoundFrameView {
  std::optional<OutboundTransferFrameView> outbound;
  std::optional<InboundTransferFrameView> inbound;
};

/// Rank-local immutable views prepared completely before readiness agreement.
class FixedTranscriptFrameProvider {
 public:
  virtual ~FixedTranscriptFrameProvider() = default;
  virtual std::uint64_t provider_contract_fingerprint() const noexcept = 0;
  virtual std::size_t phase_count() const noexcept = 0;
  virtual bool valid_for(const CollectiveTranscriptIntentV1 &intent,
                         std::size_t logical_rank) const noexcept = 0;
  /// Frozen pair count (including present zero-element frames). Both endpoints
  /// must declare the same count; MPI certifies this before sparse scheduling.
  virtual std::size_t local_phase_repeat_count(
      std::size_t phase) const noexcept = 0;
  virtual FixedTranscriptRoundFrameView frame(
      std::size_t phase, std::size_t repeat,
      std::size_t peer_logical_rank) const noexcept = 0;
  /// Consumes one fully received and wire-validated inbound logical frame.
  ///
  /// V2 MPI transports call this exactly once after every receive chunk for
  /// the frame has completed. Implementations must not call MPI, allocate, or
  /// throw; a non-success code is latched while the transport drains all
  /// already scheduled requests.
  virtual DistributedFailureCode OnInboundFrameComplete(
      std::size_t, std::size_t, std::size_t) const noexcept {
    return DistributedFailureCode::kNone;
  }
};

namespace detail {
class FixedTranscriptBatchWorkspaceAccess;
}

/// Pre-readiness move-only storage for all O(P) batch summaries.
class FixedTranscriptBatchWorkspace final {
 public:
  FixedTranscriptBatchWorkspace(FixedTranscriptBatchWorkspace &&other) noexcept;
  FixedTranscriptBatchWorkspace &operator=(
      FixedTranscriptBatchWorkspace &&other) noexcept;
  FixedTranscriptBatchWorkspace(const FixedTranscriptBatchWorkspace &) = delete;
  FixedTranscriptBatchWorkspace &operator=(
      const FixedTranscriptBatchWorkspace &) = delete;
  ~FixedTranscriptBatchWorkspace() = default;

  std::uint64_t bound_intent_fingerprint() const noexcept {
    return bound_intent_fingerprint_;
  }
  std::size_t phase_capacity() const noexcept { return phase_count_; }
  /// Number of uint64 words carried by the single rank-wide reduction.
  std::size_t wire_word_capacity() const noexcept { return wire_word_count_; }
  bool bound_to(const CollectiveTranscriptIntentV1 &intent) const noexcept;

 private:
  explicit FixedTranscriptBatchWorkspace(
      const CollectiveTranscriptIntentV1 &intent);
  friend FixedTranscriptBatchWorkspace PrepareFixedTranscriptBatchWorkspace(
      const CollectiveTranscriptIntentV1 &intent);
  friend class detail::FixedTranscriptBatchWorkspaceAccess;

  std::uint64_t bound_intent_fingerprint_ = 0;
  std::size_t phase_count_ = 0;
  std::size_t wire_word_count_ = 0;
  bool consumed_ = true;
  bool local_counts_bound_ = false;
  std::vector<std::uint64_t> local_phase_counts_;
  std::vector<std::uint64_t> reduced_phase_counts_;
  std::vector<std::size_t> nonempty_phase_ordinals_;
  std::vector<std::size_t> phase_repeats_;
  std::vector<std::size_t> round_prefixes_;
};

/// Allocates every O(P) workspace array before collective readiness.
FixedTranscriptBatchWorkspace PrepareFixedTranscriptBatchWorkspace(
    const CollectiveTranscriptIntentV1 &intent);

/// Allocates, validates, and binds one batch before a wider wave readiness
/// agreement.  No allocation or structural provider validation is then needed
/// between that agreement and the prepared transport call.
FixedTranscriptBatchWorkspace PrepareFixedTranscriptBatchWorkspace(
    const CollectiveTranscriptIntentV1 &intent,
    const FixedTranscriptFrameProvider &provider,
    std::size_t logical_rank);

/// Immutable exact transcript derived from the single phase-count reduction.
class FinalizedCollectiveTranscriptV1 final {
 public:
  FinalizedCollectiveTranscriptV1(
      FinalizedCollectiveTranscriptV1 &&) noexcept = default;
  FinalizedCollectiveTranscriptV1 &operator=(
      FinalizedCollectiveTranscriptV1 &&) noexcept = default;
  FinalizedCollectiveTranscriptV1(
      const FinalizedCollectiveTranscriptV1 &) = delete;
  FinalizedCollectiveTranscriptV1 &operator=(
      const FinalizedCollectiveTranscriptV1 &) = delete;
  ~FinalizedCollectiveTranscriptV1() = default;

  std::uint64_t intent_fingerprint() const noexcept {
    return intent_fingerprint_;
  }
  std::size_t nonempty_phase_count() const noexcept {
    return phase_repeats_.size();
  }
  std::size_t phase_ordinal(std::size_t index) const noexcept {
    return nonempty_phase_ordinals_[index];
  }
  std::size_t phase_repeat_count(std::size_t index) const noexcept {
    return phase_repeats_[index];
  }
  std::size_t round_prefix(std::size_t index) const noexcept {
    return round_prefixes_[index];
  }
  std::size_t total_rounds() const noexcept { return total_rounds_; }
  /// Rank-local certified count, indexed by the original symmetric phase.
  std::size_t local_phase_repeat_count(std::size_t phase) const noexcept {
    return static_cast<std::size_t>(local_phase_counts_[phase]);
  }

 private:
  FinalizedCollectiveTranscriptV1(
      std::uint64_t intent_fingerprint,
      std::vector<std::size_t> nonempty_phase_ordinals,
      std::vector<std::size_t> phase_repeats,
      std::vector<std::size_t> round_prefixes,
      std::vector<std::uint64_t> local_phase_counts,
      std::size_t total_rounds) noexcept
      : intent_fingerprint_(intent_fingerprint),
        nonempty_phase_ordinals_(std::move(nonempty_phase_ordinals)),
        phase_repeats_(std::move(phase_repeats)),
        round_prefixes_(std::move(round_prefixes)),
        local_phase_counts_(std::move(local_phase_counts)),
        total_rounds_(total_rounds) {}
  friend class detail::FixedTranscriptBatchWorkspaceAccess;

  std::uint64_t intent_fingerprint_;
  std::vector<std::size_t> nonempty_phase_ordinals_;
  std::vector<std::size_t> phase_repeats_;
  std::vector<std::size_t> round_prefixes_;
  std::vector<std::uint64_t> local_phase_counts_;
  std::size_t total_rounds_;
};

enum class FixedTranscriptBatchCapability : std::uint8_t {
  kUnsupported = 0,
  kPreparedPointToPointV1 = 1,
  kPreparedPointToPointProgressV2 = 2,
};

constexpr bool SupportsPreparedFixedTranscript(
    const FixedTranscriptBatchCapability capability) noexcept {
  return capability == FixedTranscriptBatchCapability::kPreparedPointToPointV1 ||
         capability ==
             FixedTranscriptBatchCapability::kPreparedPointToPointProgressV2;
}

struct FixedTranscriptBatchStatistics {
  std::size_t scheduled_pair_rounds = 0;
  std::size_t header_exchanges = 0;
  std::size_t decision_exchanges = 0;
  std::size_t peer_metadata_bundles = 0;
  std::size_t bundled_header_entries = 0;
  std::size_t bundled_header_bytes = 0;
  std::size_t bundled_decision_bytes = 0;
  std::size_t control_isend_calls = 0;
  std::size_t control_irecv_calls = 0;
  std::size_t outbound_payload_frames = 0;
  std::size_t inbound_payload_frames = 0;
  std::size_t outbound_payload_elements = 0;
  std::size_t inbound_payload_elements = 0;
  std::size_t outbound_payload_bytes = 0;
  std::size_t inbound_payload_bytes = 0;
  std::size_t local_inflight_frame_cap = 0;
  std::size_t effective_inflight_frames = 0;
  std::size_t waitsome_calls = 0;
  std::size_t progressively_completed_inbound_frames = 0;
};

struct PreparedFixedTranscriptBatchResult {
  DistributedFailureRecord local_status;
  std::optional<FinalizedCollectiveTranscriptV1> transcript;
  FixedTranscriptBatchStatistics statistics;
};

struct FixedTranscriptBatchResult {
  DistributedFailureRecord agreed_status;
  std::optional<FinalizedCollectiveTranscriptV1> transcript;
  FixedTranscriptBatchStatistics statistics;
};

namespace detail {

/// Narrow internal seam shared by qualified transport implementations.
class FixedTranscriptBatchWorkspaceAccess final {
 public:
  static bool BindLocalCounts(
      FixedTranscriptBatchWorkspace *workspace,
      const CollectiveTranscriptIntentV1 &intent,
      const FixedTranscriptFrameProvider &provider) noexcept {
    if (workspace == nullptr || !workspace->bound_to(intent) ||
        provider.phase_count() != workspace->phase_count_) {
      return false;
    }
    for (std::size_t phase = 0; phase < workspace->phase_count_; ++phase) {
      const std::size_t count = provider.local_phase_repeat_count(phase);
      if (count > intent.maximum_rounds() ||
          count > static_cast<std::size_t>(
                      std::numeric_limits<std::uint64_t>::max())) {
        return false;
      }
      workspace->local_phase_counts_[phase] =
          static_cast<std::uint64_t>(count);
    }
    if (intent.logical_size() > 1) {
      const std::uint64_t local_cap =
          static_cast<std::uint64_t>(intent.maximum_inflight_frames());
      workspace->local_phase_counts_[workspace->phase_count_] =
          std::numeric_limits<std::uint64_t>::max() - local_cap;
      workspace->local_phase_counts_[workspace->phase_count_ + 1] = 0;
    }
    workspace->local_counts_bound_ = true;
    return true;
  }
  static std::uint64_t *local_counts(
      FixedTranscriptBatchWorkspace *workspace) noexcept {
    return workspace->local_phase_counts_.data();
  }
  static bool local_counts_bound(
      const FixedTranscriptBatchWorkspace &workspace) noexcept {
    return workspace.local_counts_bound_;
  }
  static std::uint64_t *reduced_counts(
      FixedTranscriptBatchWorkspace *workspace) noexcept {
    return workspace->reduced_phase_counts_.data();
  }
  static void SetPairCountMismatch(FixedTranscriptBatchWorkspace *workspace,
                                   bool mismatch) noexcept {
    workspace->local_phase_counts_[workspace->phase_count_ + 1] = mismatch ? 1 : 0;
  }
  static bool PairCountsCertified(const FixedTranscriptBatchWorkspace &workspace,
                                  const CollectiveTranscriptIntentV1 &intent) noexcept {
    return intent.logical_size() == 1 ||
           workspace.reduced_phase_counts_[workspace.phase_count_ + 1] == 0;
  }
  static bool DeriveEffectiveWindow(
      const FixedTranscriptBatchWorkspace &workspace,
      const CollectiveTranscriptIntentV1 &intent,
      std::size_t *effective_window) noexcept {
    if (effective_window == nullptr || !workspace.bound_to(intent) ||
        !workspace.local_counts_bound_) {
      return false;
    }
    if (intent.logical_size() == 1) {
      *effective_window = intent.maximum_inflight_frames();
      return true;
    }
    const std::uint64_t encoded =
        workspace.reduced_phase_counts_[workspace.phase_count_];
    const std::uint64_t decoded =
        std::numeric_limits<std::uint64_t>::max() - encoded;
    if (decoded == 0 ||
        decoded > static_cast<std::uint64_t>(
                      intent.maximum_inflight_frames()) ||
        decoded > static_cast<std::uint64_t>(
                      std::numeric_limits<std::size_t>::max())) {
      return false;
    }
    *effective_window = static_cast<std::size_t>(decoded);
    return true;
  }
  static bool DeriveFinalizedCounts(
      FixedTranscriptBatchWorkspace *workspace,
      const CollectiveTranscriptIntentV1 &intent,
      std::size_t *total_rounds) noexcept {
    if (workspace == nullptr || total_rounds == nullptr ||
        !workspace->bound_to(intent)) {
      return false;
    }
    std::size_t nonempty = 0;
    std::size_t total = 0;
    workspace->round_prefixes_[0] = 0;
    for (std::size_t phase = 0; phase < workspace->phase_count_; ++phase) {
      const std::uint64_t wire_repeat = workspace->reduced_phase_counts_[phase];
      if (wire_repeat > static_cast<std::uint64_t>(
                            std::numeric_limits<std::size_t>::max())) {
        return false;
      }
      const std::size_t repeat = static_cast<std::size_t>(wire_repeat);
      if (repeat == 0) continue;
      if (repeat > intent.maximum_rounds() - total) return false;
      workspace->nonempty_phase_ordinals_[nonempty] = phase;
      workspace->phase_repeats_[nonempty] = repeat;
      total += repeat;
      workspace->round_prefixes_[nonempty + 1] = total;
      ++nonempty;
    }
    workspace->nonempty_phase_ordinals_.resize(nonempty);
    workspace->phase_repeats_.resize(nonempty);
    workspace->round_prefixes_.resize(nonempty + 1);
    *total_rounds = total;
    return true;
  }
  static FinalizedCollectiveTranscriptV1 Finalize(
      const CollectiveTranscriptIntentV1 &intent,
      FixedTranscriptBatchWorkspace workspace,
      std::size_t total_rounds) noexcept {
    workspace.consumed_ = true;
    return FinalizedCollectiveTranscriptV1(
        intent.protocol_fingerprint(),
        std::move(workspace.nonempty_phase_ordinals_),
        std::move(workspace.phase_repeats_),
        std::move(workspace.round_prefixes_),
        std::move(workspace.local_phase_counts_), total_rounds);
  }
};

/// Test/fake-transport seam; production MPI uses the access class directly.
FinalizedCollectiveTranscriptV1 FinalizeFixedTranscriptForTransport(
    const CollectiveTranscriptIntentV1 &intent,
    FixedTranscriptBatchWorkspace workspace,
    std::size_t total_rounds) noexcept;

}  // namespace detail

/// Executes readiness, exactly one prepared call, and final status agreement.
FixedTranscriptBatchResult RunFixedTranscriptBatch(
    CollectiveTransport &transport,
    const CollectiveTranscriptIntentV1 &intent,
    const FixedTranscriptFrameProvider *provider,
    std::optional<FixedTranscriptBatchWorkspace> workspace,
    const DistributedFailureRecord &local_preflight_status);

}  // namespace sam::distributed

inline sam::distributed::FixedTranscriptBatchWorkspace::
    FixedTranscriptBatchWorkspace(
        FixedTranscriptBatchWorkspace &&other) noexcept
    : bound_intent_fingerprint_(other.bound_intent_fingerprint_),
      phase_count_(other.phase_count_),
      wire_word_count_(other.wire_word_count_), consumed_(other.consumed_),
      local_counts_bound_(other.local_counts_bound_),
      local_phase_counts_(std::move(other.local_phase_counts_)),
      reduced_phase_counts_(std::move(other.reduced_phase_counts_)),
      nonempty_phase_ordinals_(std::move(other.nonempty_phase_ordinals_)),
      phase_repeats_(std::move(other.phase_repeats_)),
      round_prefixes_(std::move(other.round_prefixes_)) {
  other.bound_intent_fingerprint_ = 0;
  other.phase_count_ = 0;
  other.wire_word_count_ = 0;
  other.consumed_ = true;
  other.local_counts_bound_ = false;
}

inline sam::distributed::FixedTranscriptBatchWorkspace &
sam::distributed::FixedTranscriptBatchWorkspace::operator=(
    FixedTranscriptBatchWorkspace &&other) noexcept {
  if (this == &other) return *this;
  bound_intent_fingerprint_ = other.bound_intent_fingerprint_;
  phase_count_ = other.phase_count_;
  wire_word_count_ = other.wire_word_count_;
  consumed_ = other.consumed_;
  local_counts_bound_ = other.local_counts_bound_;
  local_phase_counts_ = std::move(other.local_phase_counts_);
  reduced_phase_counts_ = std::move(other.reduced_phase_counts_);
  nonempty_phase_ordinals_ = std::move(other.nonempty_phase_ordinals_);
  phase_repeats_ = std::move(other.phase_repeats_);
  round_prefixes_ = std::move(other.round_prefixes_);
  other.bound_intent_fingerprint_ = 0;
  other.phase_count_ = 0;
  other.wire_word_count_ = 0;
  other.consumed_ = true;
  other.local_counts_bound_ = false;
  return *this;
}

inline bool sam::distributed::FixedTranscriptBatchWorkspace::bound_to(
    const CollectiveTranscriptIntentV1 &intent) const noexcept {
  return !consumed_ && bound_intent_fingerprint_ == intent.fingerprint() &&
         phase_count_ == intent.symmetric_phase_count() &&
         wire_word_count_ ==
             phase_count_ + (intent.logical_size() > 1 ? 2 : 0) &&
         local_phase_counts_.size() == wire_word_count_ &&
         reduced_phase_counts_.size() == wire_word_count_ &&
         nonempty_phase_ordinals_.size() == phase_count_ &&
         phase_repeats_.size() == phase_count_ &&
         round_prefixes_.size() == phase_count_ + 1;
}

inline sam::distributed::FinalizedCollectiveTranscriptV1
sam::distributed::detail::FinalizeFixedTranscriptForTransport(
    const CollectiveTranscriptIntentV1 &intent,
    FixedTranscriptBatchWorkspace workspace,
    const std::size_t total_rounds) noexcept {
  return FixedTranscriptBatchWorkspaceAccess::Finalize(
      intent, std::move(workspace), total_rounds);
}

#endif  // SAM_DISTRIBUTED_COLLECTIVE_TRANSCRIPT_H_

#ifndef SAM_DISTRIBUTED_DISTRIBUTED_RUNNER_CONTRACTS_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_RUNNER_CONTRACTS_H_

#include "distributed/canonical_distributed_checkpoint_v2.h"
#include "local/local_errors.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <variant>
#include <vector>

namespace sam::distributed::runner {

/// Retain every singular value returned by the factorization backend.
struct FullRankRetention final {};

/// Select the smallest retained rank satisfying the user tolerance.
struct ToleranceOnlyRetention final {
  double trunc_tol;
};

/// Apply the user tolerance subject to an explicit hard rank cap.
struct ToleranceWithCapRetention final {
  double trunc_tol;
  std::size_t chi_max;
  bool fixed_rank = false;
};

using RetentionPolicy =
    std::variant<FullRankRetention, ToleranceOnlyRetention,
                 ToleranceWithCapRetention>;

/// Validates a retention policy without translating it to sentinel values.
RetentionPolicy ValidateRetentionPolicy(RetentionPolicy policy);

/// Returns the concrete mathematical cap for the current spectrum size.
std::size_t ResolveMaximumRetainedRank(const RetentionPolicy &policy,
                                       std::size_t spectrum_size);

/// Products derived from the truncation events of one completed layer.
struct LayerTruncationProductSummary final {
  std::size_t layer_ordinal;
  std::size_t event_count;
  double survival_amplitude_product;
  double estimated_truncation_fidelity;
  /// Product of retained squared singular-value weights f_n = 1 - epsilon_n.
  /// New fields default to the empty-product identity for legacy aggregates;
  /// use SummarizeTruncationJournal for populated scientific summaries.
  double retained_weight_product = 1.0;
  /// Finite sum of log1p(-epsilon_n), preserved even when product rounds to zero.
  double log_retained_weight_product = 0.0;
  double log10_retained_weight_product = 0.0;
  /// True exactly when the positive mathematical product rounds to double zero.
  bool retained_weight_product_underflow = false;
};

/// Layer-resolved and global products derived from the canonical journal.
struct TruncationProductSummary final {
  std::vector<LayerTruncationProductSummary> layers;
  std::size_t event_count;
  double survival_amplitude_product;
  double estimated_truncation_fidelity;
  /// Product of retained squared singular-value weights f_n = 1 - epsilon_n.
  /// New fields default to the empty-product identity for legacy aggregates;
  /// use SummarizeTruncationJournal for populated scientific summaries.
  double retained_weight_product = 1.0;
  /// Finite sum of log1p(-epsilon_n), preserved even when product rounds to zero.
  double log_retained_weight_product = 0.0;
  double log10_retained_weight_product = 0.0;
  /// True exactly when the positive mathematical product rounds to double zero.
  bool retained_weight_product_underflow = false;
};

/// Derives truncation bookkeeping from every gate and regroup journal event.
/// The retained weight product is not an independently measured state fidelity.
TruncationProductSummary SummarizeTruncationJournal(
    const std::vector<TruncationJournalRecord> &journal);

/// Observe only the mandatory final norm.
struct FinalOnly final {};

/// Add observations after the listed zero-based layer ordinals.
struct SelectedLayers final {
  std::vector<std::size_t> layer_ordinals;
};

/// Add an observation after every k completed layers.
struct EveryKLayers final {
  std::size_t k;
};

/// Observe after every layer.
struct EveryLayer final {};

using NormSchedule =
    std::variant<FinalOnly, SelectedLayers, EveryKLayers, EveryLayer>;

/// Canonicalizes selected ordinals and validates the schedule.
NormSchedule CanonicalizeNormSchedule(NormSchedule schedule,
                                      std::size_t layer_count);

/// Reports whether a completed zero-based layer is an observation point.
bool IsNormObservationLayer(const NormSchedule &schedule,
                            std::size_t layer_ordinal,
                            std::size_t layer_count);

/// Durable state-machine values for one top-level layer transaction.
enum class DistributedLayerSessionStatus : std::uint8_t {
  kPlanning = 0,
  kReady = 1,
  kExecutingWave = 2,
  kLayerComplete = 3,
  kPublishing = 4,
  kPublished = 5,
  kReplanRequired = 6,
  kRecoveryRequired = 7,
  kFailed = 8,
};

/// Collective-safe request to rebuild a layer plan before numerical payload.
class ReplanRequired final : public sam::local::ResourceLimit {
 public:
  ReplanRequired(const char *message, std::size_t layer_ordinal,
                 std::size_t wave_ordinal, std::uint64_t failure_phase,
                 std::uint64_t plan_fingerprint,
                 std::uint64_t feedback_fingerprint);

  std::size_t layer_ordinal() const noexcept;
  std::size_t wave_ordinal() const noexcept;
  std::uint64_t failure_phase() const noexcept;
  std::uint64_t plan_fingerprint() const noexcept;
  std::uint64_t feedback_fingerprint() const noexcept;

 private:
  std::size_t layer_ordinal_;
  std::size_t wave_ordinal_;
  std::uint64_t failure_phase_;
  std::uint64_t plan_fingerprint_;
  std::uint64_t feedback_fingerprint_;
};

/// Requires abandoning live state and reloading a prior durable checkpoint.
class RecoveryRequired final : public std::runtime_error {
 public:
  RecoveryRequired(const char *message, std::size_t source_layer_ordinal,
                   std::uint64_t source_generation,
                   std::uint64_t source_checkpoint_fingerprint);

  std::size_t source_layer_ordinal() const noexcept;
  std::uint64_t source_generation() const noexcept;
  std::uint64_t source_checkpoint_fingerprint() const noexcept;

 private:
  std::size_t source_layer_ordinal_;
  std::uint64_t source_generation_;
  std::uint64_t source_checkpoint_fingerprint_;
};

}  // namespace sam::distributed::runner

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_RUNNER_CONTRACTS_H_

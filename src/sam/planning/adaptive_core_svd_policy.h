#ifndef SAM_RESOURCE_ADAPTIVE_CORE_SVD_POLICY_H_
#define SAM_RESOURCE_ADAPTIVE_CORE_SVD_POLICY_H_

#include "linalg/exact_factorization.h"
#include "planning/core_svd_backend_registry.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sam::resource {

/// Fixed integer scale used to represent conservative calibration ratios.
inline constexpr std::size_t kAdaptiveCalibrationScale = 1'000'000;

/// Provenance class of one normalized peak-memory observation.
enum class AdaptiveMemoryTelemetryScope {
  kUnavailable,
  kProcessPeak,
  kJobOrCgroupPeak,
  kProviderAllocatorPeak,
};

/// Runtime outcome associated with one memory observation.
enum class AdaptiveMemoryObservationOutcome {
  kSuccess,
  kResourceRejected,
  kAllocatorFailure,
};

/// Stable explanation for one adaptive placement decision.
enum class AdaptiveCoreSvdSelectionReason {
  kLocalCurrentPrediction,
  kLocalHysteresisReentry,
  kDistributedCurrentPrediction,
  kDistributedFeedbackHold,
  kDistributedLocalUnavailable,
};

/// Exact nonnegative rational represented in caller-owned integer units.
struct AdaptiveMemoryFraction {
  std::size_t numerator;
  std::size_t denominator;
};

/// Raw, platform-profile policy values.
struct AdaptiveCoreSvdPolicyConfigInput {
  std::string version;
  AdaptiveMemoryFraction local_exit_watermark;
  AdaptiveMemoryFraction local_reentry_watermark;
  std::size_t required_low_water_decisions;
  std::size_t forced_distributed_decisions;
  std::size_t absolute_safety_reserve_bytes;
  AdaptiveMemoryFraction fractional_safety_reserve;
  std::vector<AdaptiveMemoryTelemetryScope> accepted_telemetry_scopes;
  std::size_t maximum_family_entries;
  AdaptiveMemoryFraction serious_underprediction_ratio;
};

/// Immutable validated route-policy configuration.
class AdaptiveCoreSvdPolicyConfig {
 public:
  const std::string &version() const noexcept;
  AdaptiveMemoryFraction local_exit_watermark() const noexcept;
  AdaptiveMemoryFraction local_reentry_watermark() const noexcept;
  std::size_t required_low_water_decisions() const noexcept;
  std::size_t forced_distributed_decisions() const noexcept;
  std::size_t absolute_safety_reserve_bytes() const noexcept;
  AdaptiveMemoryFraction fractional_safety_reserve() const noexcept;
  std::size_t maximum_family_entries() const noexcept;
  AdaptiveMemoryFraction serious_underprediction_ratio() const noexcept;
  bool Accepts(AdaptiveMemoryTelemetryScope scope) const noexcept;

 private:
  AdaptiveCoreSvdPolicyConfig(
      std::string version, AdaptiveMemoryFraction local_exit_watermark,
      AdaptiveMemoryFraction local_reentry_watermark,
      std::size_t required_low_water_decisions,
      std::size_t forced_distributed_decisions,
      std::size_t absolute_safety_reserve_bytes,
      AdaptiveMemoryFraction fractional_safety_reserve,
      std::vector<AdaptiveMemoryTelemetryScope> accepted_telemetry_scopes,
      std::size_t maximum_family_entries,
      AdaptiveMemoryFraction serious_underprediction_ratio);
  friend AdaptiveCoreSvdPolicyConfig BuildAdaptiveCoreSvdPolicyConfig(
      AdaptiveCoreSvdPolicyConfigInput);

  std::string version_;
  AdaptiveMemoryFraction local_exit_watermark_;
  AdaptiveMemoryFraction local_reentry_watermark_;
  std::size_t required_low_water_decisions_;
  std::size_t forced_distributed_decisions_;
  std::size_t absolute_safety_reserve_bytes_;
  AdaptiveMemoryFraction fractional_safety_reserve_;
  std::vector<AdaptiveMemoryTelemetryScope> accepted_telemetry_scopes_;
  std::size_t maximum_family_entries_;
  AdaptiveMemoryFraction serious_underprediction_ratio_;
};

/// Validates caller-owned policy values without consulting the environment.
///
/// Fractions are compared exactly. Byte reserves and all decision counts remain
/// owned by the returned value. Throws LocalInputError for an invalid fraction,
/// watermark order, telemetry list, count or version.
AdaptiveCoreSvdPolicyConfig BuildAdaptiveCoreSvdPolicyConfig(
    AdaptiveCoreSvdPolicyConfigInput input);

/// Raw operation identity supplied by a provider/planner adapter.
struct AdaptiveCoreSvdOperationIdentityInput {
  std::string backend_id;
  std::uint64_t backend_build_fingerprint;
  std::uint64_t validation_manifest_fingerprint;
  CoreSvdPlacement placement;
  sam::local::ExactFactorizationMethod method;
  std::string scalar_abi;
  std::string integer_abi;
  std::string workspace_query_version;
  std::array<std::size_t, 2> process_grid;
  std::string layout_version;
  std::size_t rows;
  std::size_t columns;
  std::uint64_t plan_fingerprint;
};

/// Immutable identity and compatibility family for one planned operation.
class AdaptiveCoreSvdOperationIdentity {
 public:
  const std::string &backend_id() const noexcept;
  std::uint64_t backend_build_fingerprint() const noexcept;
  std::uint64_t validation_manifest_fingerprint() const noexcept;
  CoreSvdPlacement placement() const noexcept;
  sam::local::ExactFactorizationMethod method() const noexcept;
  const std::string &scalar_abi() const noexcept;
  const std::string &integer_abi() const noexcept;
  const std::string &workspace_query_version() const noexcept;
  std::array<std::size_t, 2> process_grid() const noexcept;
  const std::string &layout_version() const noexcept;
  std::size_t rows() const noexcept;
  std::size_t columns() const noexcept;
  std::size_t rows_bucket() const noexcept;
  std::size_t columns_bucket() const noexcept;
  std::uint64_t plan_fingerprint() const noexcept;

 private:
  AdaptiveCoreSvdOperationIdentity(
      std::string backend_id, std::uint64_t backend_build_fingerprint,
      std::uint64_t validation_manifest_fingerprint,
      CoreSvdPlacement placement, sam::local::ExactFactorizationMethod method,
      std::string scalar_abi, std::string integer_abi,
      std::string workspace_query_version,
      std::array<std::size_t, 2> process_grid, std::string layout_version,
      std::size_t rows, std::size_t columns, std::size_t rows_bucket,
      std::size_t columns_bucket, std::uint64_t plan_fingerprint);
  friend AdaptiveCoreSvdOperationIdentity
  BuildAdaptiveCoreSvdOperationIdentity(
      AdaptiveCoreSvdOperationIdentityInput);

  std::string backend_id_;
  std::uint64_t backend_build_fingerprint_;
  std::uint64_t validation_manifest_fingerprint_;
  CoreSvdPlacement placement_;
  sam::local::ExactFactorizationMethod method_;
  std::string scalar_abi_;
  std::string integer_abi_;
  std::string workspace_query_version_;
  std::array<std::size_t, 2> process_grid_;
  std::string layout_version_;
  std::size_t rows_;
  std::size_t columns_;
  std::size_t rows_bucket_;
  std::size_t columns_bucket_;
  std::uint64_t plan_fingerprint_;
};

/// Builds a provider-neutral identity and logarithmic shape-family buckets.
///
/// The returned value owns all strings. Throws LocalInputError for unknown
/// placement/method values, empty ABI provenance, zero dimensions, or an
/// invalid process grid.
AdaptiveCoreSvdOperationIdentity BuildAdaptiveCoreSvdOperationIdentity(
    AdaptiveCoreSvdOperationIdentityInput input);

/// Returns true only for evidence reusable by the same provider/method family.
bool SameAdaptiveCoreSvdFamily(
    const AdaptiveCoreSvdOperationIdentity &left,
    const AdaptiveCoreSvdOperationIdentity &right) noexcept;

/// Raw simultaneous-live memory components, all in bytes.
struct AdaptiveCoreSvdMemoryBreakdownInput {
  std::size_t current_resident_shards_bytes;
  std::size_t candidate_rollback_bytes;
  std::size_t orthogonalization_bytes;
  std::size_t core_input_bytes;
  std::size_t backend_workspace_bytes;
  std::size_t output_factors_bytes;
  std::size_t redistribution_staging_bytes;
  std::size_t communication_staging_bytes;
  std::size_t publication_reserve_bytes;
};

/// Immutable complete peak, including explicit policy safety reserve.
class AdaptiveCoreSvdMemoryBreakdown {
 public:
  std::size_t current_resident_shards_bytes() const noexcept;
  std::size_t candidate_rollback_bytes() const noexcept;
  std::size_t orthogonalization_bytes() const noexcept;
  std::size_t core_input_bytes() const noexcept;
  std::size_t backend_workspace_bytes() const noexcept;
  std::size_t output_factors_bytes() const noexcept;
  std::size_t redistribution_staging_bytes() const noexcept;
  std::size_t communication_staging_bytes() const noexcept;
  std::size_t publication_reserve_bytes() const noexcept;
  std::size_t nonsafety_peak_bytes() const noexcept;
  std::size_t policy_safety_reserve_bytes() const noexcept;
  std::size_t complete_peak_bytes() const noexcept;

 private:
  AdaptiveCoreSvdMemoryBreakdown(
      AdaptiveCoreSvdMemoryBreakdownInput input,
      std::size_t nonsafety_peak_bytes,
      std::size_t policy_safety_reserve_bytes,
      std::size_t complete_peak_bytes);
  friend AdaptiveCoreSvdMemoryBreakdown
  BuildAdaptiveCoreSvdMemoryBreakdown(
      AdaptiveCoreSvdMemoryBreakdownInput,
      const AdaptiveCoreSvdPolicyConfig &);

  AdaptiveCoreSvdMemoryBreakdownInput input_;
  std::size_t nonsafety_peak_bytes_;
  std::size_t policy_safety_reserve_bytes_;
  std::size_t complete_peak_bytes_;
};

/// Computes the complete simultaneous-live peak in bytes.
///
/// Every input component is counted exactly once. Safety is the larger of the
/// absolute and fractional reserves. Throws ResourceLimit on size_t overflow.
AdaptiveCoreSvdMemoryBreakdown BuildAdaptiveCoreSvdMemoryBreakdown(
    AdaptiveCoreSvdMemoryBreakdownInput input,
    const AdaptiveCoreSvdPolicyConfig &config);

/// Immutable normalized candidate produced by an existing planner adapter.
class AdaptiveCoreSvdCandidate {
 public:
  const AdaptiveCoreSvdOperationIdentity &identity() const noexcept;
  const AdaptiveCoreSvdMemoryBreakdown &memory() const noexcept;
  std::size_t effective_budget_bytes() const noexcept;
  bool provider_verified() const noexcept;
  bool workspace_query_available() const noexcept;
  bool model_feasible() const noexcept;
  const std::string &rejection_detail() const noexcept;

 private:
  AdaptiveCoreSvdCandidate(
      AdaptiveCoreSvdOperationIdentity identity,
      AdaptiveCoreSvdMemoryBreakdown memory,
      std::size_t effective_budget_bytes, bool provider_verified,
      bool workspace_query_available, bool model_feasible,
      std::string rejection_detail);
  friend AdaptiveCoreSvdCandidate BuildAdaptiveCoreSvdCandidate(
      const AdaptiveCoreSvdOperationIdentity &,
      const AdaptiveCoreSvdMemoryBreakdown &, std::size_t, bool, bool, bool,
      std::string);

  AdaptiveCoreSvdOperationIdentity identity_;
  AdaptiveCoreSvdMemoryBreakdown memory_;
  std::size_t effective_budget_bytes_;
  bool provider_verified_;
  bool workspace_query_available_;
  bool model_feasible_;
  std::string rejection_detail_;
};

/// Binds one fresh planner estimate and readiness proof to an effective budget.
///
/// The returned candidate owns its identity, memory snapshot and diagnostic.
/// Throws LocalInputError when readiness flags, diagnostic text, budget, or
/// complete peak are inconsistent.
AdaptiveCoreSvdCandidate BuildAdaptiveCoreSvdCandidate(
    const AdaptiveCoreSvdOperationIdentity &identity,
    const AdaptiveCoreSvdMemoryBreakdown &memory,
    std::size_t effective_budget_bytes, bool provider_verified,
    bool workspace_query_available, bool model_feasible,
    std::string rejection_detail);

/// Raw normalized high-water evidence supplied after an operation.
struct AdaptiveCoreSvdObservationInput {
  AdaptiveCoreSvdOperationIdentity identity;
  std::size_t predicted_peak_bytes;
  std::size_t effective_budget_bytes;
  std::optional<std::size_t> observed_per_rank_peak_bytes;
  std::optional<std::size_t> observed_per_node_peak_bytes;
  AdaptiveMemoryTelemetryScope scope;
  bool complete;
  AdaptiveMemoryObservationOutcome outcome;
  std::uint64_t operation_ordinal;
};

/// Immutable normalized observation with no runtime/provider handles.
class AdaptiveCoreSvdHighWaterObservation {
 public:
  const AdaptiveCoreSvdOperationIdentity &identity() const noexcept;
  std::size_t predicted_peak_bytes() const noexcept;
  std::size_t effective_budget_bytes() const noexcept;
  std::optional<std::size_t> observed_per_rank_peak_bytes() const noexcept;
  std::optional<std::size_t> observed_per_node_peak_bytes() const noexcept;
  std::optional<std::size_t> conservative_observed_peak_bytes() const noexcept;
  AdaptiveMemoryTelemetryScope scope() const noexcept;
  bool complete() const noexcept;
  AdaptiveMemoryObservationOutcome outcome() const noexcept;
  std::uint64_t operation_ordinal() const noexcept;

 private:
  AdaptiveCoreSvdHighWaterObservation(AdaptiveCoreSvdObservationInput input,
      std::optional<std::size_t> conservative_observed_peak_bytes);
  friend AdaptiveCoreSvdHighWaterObservation
  BuildAdaptiveCoreSvdHighWaterObservation(
      AdaptiveCoreSvdObservationInput);

  AdaptiveCoreSvdObservationInput input_;
  std::optional<std::size_t> conservative_observed_peak_bytes_;
};

/// Normalizes one post-operation memory observation in bytes.
///
/// The conservative peak is the maximum accepted rank/node value; no runtime
/// telemetry handle is retained. Throws LocalInputError for unknown enums,
/// zero required values, or an inconsistent completeness/provenance tuple.
AdaptiveCoreSvdHighWaterObservation BuildAdaptiveCoreSvdHighWaterObservation(
    AdaptiveCoreSvdObservationInput input);

class AdaptiveCoreSvdSelection;

/// Immutable bounded feedback state, owned and replaced by the caller.
///
/// Entries contain only value provenance, conservative calibration and
/// hysteresis counters; they never own backend, allocator or transport handles.
class AdaptiveCoreSvdFeedbackState {
 public:
  std::size_t family_entry_count() const noexcept;
  std::optional<std::size_t> calibration_ppm_for(
      const AdaptiveCoreSvdOperationIdentity &) const noexcept;
  std::optional<std::size_t> forced_distributed_remaining_for(
      const AdaptiveCoreSvdOperationIdentity &) const noexcept;
  std::optional<std::size_t> low_water_count_for(
      const AdaptiveCoreSvdOperationIdentity &) const noexcept;
  std::optional<std::uint64_t> last_observation_ordinal_for(
      const AdaptiveCoreSvdOperationIdentity &) const noexcept;
  std::optional<CoreSvdPlacement> last_selected_placement_for(
      const AdaptiveCoreSvdOperationIdentity &) const noexcept;

 private:
  struct FamilyEntry {
    AdaptiveCoreSvdOperationIdentity family_identity;
    std::size_t calibration_ppm;
    std::size_t conservative_max_observed_peak_bytes;
    bool previous_local_crossed_exit;
    bool resource_fault_active;
    std::size_t forced_distributed_remaining;
    std::size_t low_water_count;
    std::uint64_t last_observation_ordinal;
    std::optional<CoreSvdPlacement> last_selected_placement;
  };

  explicit AdaptiveCoreSvdFeedbackState(std::vector<FamilyEntry> entries);
  friend AdaptiveCoreSvdFeedbackState
  EmptyAdaptiveCoreSvdFeedbackState();
  friend AdaptiveCoreSvdFeedbackState UpdateAdaptiveCoreSvdFeedback(
      const AdaptiveCoreSvdFeedbackState &,
      const AdaptiveCoreSvdHighWaterObservation &,
      const AdaptiveCoreSvdPolicyConfig &);
  friend class AdaptiveCoreSvdSelection;
  friend AdaptiveCoreSvdSelection SelectAdaptiveCoreSvdRoute(
      const AdaptiveCoreSvdCandidate &, const AdaptiveCoreSvdCandidate *,
      const AdaptiveCoreSvdFeedbackState &,
      const AdaptiveCoreSvdPolicyConfig &);

  std::vector<FamilyEntry> entries_;
};

/// Returns an empty caller-owned feedback state.
AdaptiveCoreSvdFeedbackState EmptyAdaptiveCoreSvdFeedbackState();

/// Returns a new bounded state after one compatible high-water observation.
///
/// Foreign families remain isolated and accepted calibration never decreases.
/// Throws LocalInputError for a duplicate/decreasing family ordinal and
/// ResourceLimit if checked calibration arithmetic overflows.
AdaptiveCoreSvdFeedbackState UpdateAdaptiveCoreSvdFeedback(
    const AdaptiveCoreSvdFeedbackState &state,
    const AdaptiveCoreSvdHighWaterObservation &observation,
    const AdaptiveCoreSvdPolicyConfig &config);

/// Immutable placement decision plus the next caller-owned feedback state.
class AdaptiveCoreSvdSelection {
 public:
  CoreSvdPlacement placement() const noexcept;
  AdaptiveCoreSvdSelectionReason reason() const noexcept;
  std::uint64_t selected_plan_fingerprint() const noexcept;
  std::size_t raw_local_peak_bytes() const noexcept;
  std::size_t adjusted_local_peak_bytes() const noexcept;
  std::size_t exit_watermark_bytes() const noexcept;
  std::size_t reentry_watermark_bytes() const noexcept;
  const AdaptiveCoreSvdFeedbackState &next_state() const noexcept;

 private:
  AdaptiveCoreSvdSelection(
      CoreSvdPlacement placement, AdaptiveCoreSvdSelectionReason reason,
      std::uint64_t selected_plan_fingerprint,
      std::size_t raw_local_peak_bytes,
      std::size_t adjusted_local_peak_bytes,
      std::size_t exit_watermark_bytes,
      std::size_t reentry_watermark_bytes,
      AdaptiveCoreSvdFeedbackState next_state);
  friend AdaptiveCoreSvdSelection SelectAdaptiveCoreSvdRoute(
      const AdaptiveCoreSvdCandidate &, const AdaptiveCoreSvdCandidate *,
      const AdaptiveCoreSvdFeedbackState &,
      const AdaptiveCoreSvdPolicyConfig &);

  CoreSvdPlacement placement_;
  AdaptiveCoreSvdSelectionReason reason_;
  std::uint64_t selected_plan_fingerprint_;
  std::size_t raw_local_peak_bytes_;
  std::size_t adjusted_local_peak_bytes_;
  std::size_t exit_watermark_bytes_;
  std::size_t reentry_watermark_bytes_;
  AdaptiveCoreSvdFeedbackState next_state_;
};

/// Selects a fresh local or distributed plan without executing or allocating it.
///
/// The current complete local peak is primary; compatible feedback can only
/// increase it. The returned decision owns the next bounded state. Throws
/// LocalInputError for placement mismatch, ResourceLimit for arithmetic
/// overflow or when a required verified distributed route is unavailable, and
/// InternalFault if conservative calibration would lower the current peak.
AdaptiveCoreSvdSelection SelectAdaptiveCoreSvdRoute(
    const AdaptiveCoreSvdCandidate &local_candidate,
    const AdaptiveCoreSvdCandidate *distributed_candidate,
    const AdaptiveCoreSvdFeedbackState &state,
    const AdaptiveCoreSvdPolicyConfig &config);

}  // namespace sam::resource

#endif  // SAM_RESOURCE_ADAPTIVE_CORE_SVD_POLICY_H_

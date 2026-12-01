#include "resource/adaptive_core_svd_policy.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <tuple>
#include <utility>

namespace sam::resource {
namespace {

struct DivisionResult {
  std::size_t quotient;
  std::size_t remainder;
};

DivisionResult AddDivisionResults(const DivisionResult left,
                                  const DivisionResult right,
                                  const std::size_t denominator) {
  const bool carry = left.remainder >= denominator - right.remainder;
  const std::size_t remainder = carry
                                    ? left.remainder -
                                          (denominator - right.remainder)
                                    : left.remainder + right.remainder;
  const std::size_t quotient = sam::local::CheckedAdd(
      {left.quotient, right.quotient, carry ? std::size_t{1}
                                           : std::size_t{0}});
  return {quotient, remainder};
}

DivisionResult MultiplyDivide(const std::size_t left,
                              std::size_t right,
                              const std::size_t denominator) {
  DivisionResult result{0, 0};
  DivisionResult term{left / denominator, left % denominator};
  while (right != 0) {
    if ((right & std::size_t{1}) != 0) {
      result = AddDivisionResults(result, term, denominator);
    }
    right >>= 1;
    if (right != 0) {
      term = AddDivisionResults(term, term, denominator);
    }
  }
  return result;
}

std::size_t CeilFractionOf(const std::size_t value,
                           const AdaptiveMemoryFraction fraction) {
  const DivisionResult result =
      MultiplyDivide(value, fraction.numerator, fraction.denominator);
  return result.remainder == 0
             ? result.quotient
             : sam::local::CheckedAdd({result.quotient, std::size_t{1}});
}

std::size_t FloorFractionOf(const std::size_t value,
                            const AdaptiveMemoryFraction fraction) {
  return MultiplyDivide(value, fraction.numerator, fraction.denominator)
      .quotient;
}

int CompareFractions(AdaptiveMemoryFraction left,
                     AdaptiveMemoryFraction right) {
  bool reversed = false;
  for (;;) {
    const std::size_t left_quotient = left.numerator / left.denominator;
    const std::size_t right_quotient = right.numerator / right.denominator;
    if (left_quotient != right_quotient) {
      const int comparison = left_quotient < right_quotient ? -1 : 1;
      return reversed ? -comparison : comparison;
    }

    const std::size_t left_remainder = left.numerator % left.denominator;
    const std::size_t right_remainder = right.numerator % right.denominator;
    if (left_remainder == 0 || right_remainder == 0) {
      const int comparison = left_remainder == right_remainder
                                 ? 0
                                 : (left_remainder == 0 ? -1 : 1);
      return reversed ? -comparison : comparison;
    }

    left = {left.denominator, left_remainder};
    right = {right.denominator, right_remainder};
    reversed = !reversed;
  }
}

bool FractionLess(const AdaptiveMemoryFraction left,
                  const AdaptiveMemoryFraction right) {
  return CompareFractions(left, right) < 0;
}

void ValidateUnitFraction(const AdaptiveMemoryFraction fraction,
                          const char *label, const bool allow_zero) {
  if (fraction.denominator == 0 ||
      (!allow_zero && fraction.numerator == 0) ||
      fraction.numerator > fraction.denominator) {
    throw sam::local::LocalInputError(std::string(label) +
                                      " is not a valid unit fraction");
  }
}

void ValidateAcceptedTelemetryScope(
    const AdaptiveMemoryTelemetryScope scope) {
  switch (scope) {
    case AdaptiveMemoryTelemetryScope::kProcessPeak:
    case AdaptiveMemoryTelemetryScope::kJobOrCgroupPeak:
    case AdaptiveMemoryTelemetryScope::kProviderAllocatorPeak:
      return;
    case AdaptiveMemoryTelemetryScope::kUnavailable:
      break;
  }
  throw sam::local::LocalInputError(
      "accepted telemetry scope is unavailable or unknown");
}

bool IdentityLess(const AdaptiveCoreSvdOperationIdentity &left,
                  const AdaptiveCoreSvdOperationIdentity &right) {
  return std::make_tuple(
             left.backend_id(), left.backend_build_fingerprint(),
             left.validation_manifest_fingerprint(),
             static_cast<int>(left.placement()),
             static_cast<int>(left.method()), left.scalar_abi(),
             left.integer_abi(), left.workspace_query_version(),
             left.process_grid()[0], left.process_grid()[1],
             left.layout_version(), left.rows_bucket(),
             left.columns_bucket()) <
         std::make_tuple(
             right.backend_id(), right.backend_build_fingerprint(),
             right.validation_manifest_fingerprint(),
             static_cast<int>(right.placement()),
             static_cast<int>(right.method()), right.scalar_abi(),
             right.integer_abi(), right.workspace_query_version(),
             right.process_grid()[0], right.process_grid()[1],
             right.layout_version(), right.rows_bucket(),
             right.columns_bucket());
}

}  // namespace

AdaptiveCoreSvdPolicyConfig::AdaptiveCoreSvdPolicyConfig(
    std::string version, AdaptiveMemoryFraction local_exit_watermark,
    AdaptiveMemoryFraction local_reentry_watermark,
    const std::size_t required_low_water_decisions,
    const std::size_t forced_distributed_decisions,
    const std::size_t absolute_safety_reserve_bytes,
    AdaptiveMemoryFraction fractional_safety_reserve,
    std::vector<AdaptiveMemoryTelemetryScope> accepted_telemetry_scopes,
    const std::size_t maximum_family_entries,
    AdaptiveMemoryFraction serious_underprediction_ratio)
    : version_(std::move(version)),
      local_exit_watermark_(local_exit_watermark),
      local_reentry_watermark_(local_reentry_watermark),
      required_low_water_decisions_(required_low_water_decisions),
      forced_distributed_decisions_(forced_distributed_decisions),
      absolute_safety_reserve_bytes_(absolute_safety_reserve_bytes),
      fractional_safety_reserve_(fractional_safety_reserve),
      accepted_telemetry_scopes_(std::move(accepted_telemetry_scopes)),
      maximum_family_entries_(maximum_family_entries),
      serious_underprediction_ratio_(serious_underprediction_ratio) {}

const std::string &AdaptiveCoreSvdPolicyConfig::version() const noexcept {
  return version_;
}

AdaptiveMemoryFraction
AdaptiveCoreSvdPolicyConfig::local_exit_watermark() const noexcept {
  return local_exit_watermark_;
}

AdaptiveMemoryFraction
AdaptiveCoreSvdPolicyConfig::local_reentry_watermark() const noexcept {
  return local_reentry_watermark_;
}

std::size_t
AdaptiveCoreSvdPolicyConfig::required_low_water_decisions() const noexcept {
  return required_low_water_decisions_;
}

std::size_t
AdaptiveCoreSvdPolicyConfig::forced_distributed_decisions() const noexcept {
  return forced_distributed_decisions_;
}

std::size_t
AdaptiveCoreSvdPolicyConfig::absolute_safety_reserve_bytes() const noexcept {
  return absolute_safety_reserve_bytes_;
}

AdaptiveMemoryFraction
AdaptiveCoreSvdPolicyConfig::fractional_safety_reserve() const noexcept {
  return fractional_safety_reserve_;
}

std::size_t
AdaptiveCoreSvdPolicyConfig::maximum_family_entries() const noexcept {
  return maximum_family_entries_;
}

AdaptiveMemoryFraction
AdaptiveCoreSvdPolicyConfig::serious_underprediction_ratio() const noexcept {
  return serious_underprediction_ratio_;
}

bool AdaptiveCoreSvdPolicyConfig::Accepts(
    const AdaptiveMemoryTelemetryScope scope) const noexcept {
  return std::find(accepted_telemetry_scopes_.begin(),
                   accepted_telemetry_scopes_.end(),
                   scope) != accepted_telemetry_scopes_.end();
}

AdaptiveCoreSvdPolicyConfig BuildAdaptiveCoreSvdPolicyConfig(
    AdaptiveCoreSvdPolicyConfigInput input) {
  if (input.version.empty()) {
    throw sam::local::LocalInputError("adaptive policy version is empty");
  }
  ValidateUnitFraction(input.local_exit_watermark,
                       "local exit watermark", false);
  ValidateUnitFraction(input.local_reentry_watermark,
                       "local reentry watermark", false);
  if (!FractionLess(input.local_reentry_watermark,
                    input.local_exit_watermark)) {
    throw sam::local::LocalInputError(
        "local reentry watermark must be below exit watermark");
  }
  ValidateUnitFraction(input.fractional_safety_reserve,
                       "fractional safety reserve", true);
  if (input.serious_underprediction_ratio.denominator == 0 ||
      input.serious_underprediction_ratio.numerator <=
          input.serious_underprediction_ratio.denominator) {
    throw sam::local::LocalInputError(
        "serious underprediction ratio must exceed one");
  }
  if (input.required_low_water_decisions == 0 ||
      input.forced_distributed_decisions == 0 ||
      input.maximum_family_entries == 0) {
    throw sam::local::LocalInputError(
        "adaptive policy counts must be positive");
  }
  for (std::size_t index = 0;
       index < input.accepted_telemetry_scopes.size(); ++index) {
    ValidateAcceptedTelemetryScope(input.accepted_telemetry_scopes[index]);
    for (std::size_t other = 0; other < index; ++other) {
      if (input.accepted_telemetry_scopes[index] ==
          input.accepted_telemetry_scopes[other]) {
        throw sam::local::LocalInputError(
            "accepted telemetry scope is duplicated");
      }
    }
  }
  return AdaptiveCoreSvdPolicyConfig(
      std::move(input.version), input.local_exit_watermark,
      input.local_reentry_watermark, input.required_low_water_decisions,
      input.forced_distributed_decisions,
      input.absolute_safety_reserve_bytes,
      input.fractional_safety_reserve,
      std::move(input.accepted_telemetry_scopes),
      input.maximum_family_entries,
      input.serious_underprediction_ratio);
}

AdaptiveCoreSvdOperationIdentity::AdaptiveCoreSvdOperationIdentity(
    std::string backend_id,
    const std::uint64_t backend_build_fingerprint,
    const std::uint64_t validation_manifest_fingerprint,
    const CoreSvdPlacement placement,
    const sam::local::ExactFactorizationMethod method,
    std::string scalar_abi, std::string integer_abi,
    std::string workspace_query_version,
    const std::array<std::size_t, 2> process_grid,
    std::string layout_version, const std::size_t rows,
    const std::size_t columns, const std::size_t rows_bucket,
    const std::size_t columns_bucket,
    const std::uint64_t plan_fingerprint)
    : backend_id_(std::move(backend_id)),
      backend_build_fingerprint_(backend_build_fingerprint),
      validation_manifest_fingerprint_(validation_manifest_fingerprint),
      placement_(placement),
      method_(method),
      scalar_abi_(std::move(scalar_abi)),
      integer_abi_(std::move(integer_abi)),
      workspace_query_version_(std::move(workspace_query_version)),
      process_grid_(process_grid),
      layout_version_(std::move(layout_version)),
      rows_(rows),
      columns_(columns),
      rows_bucket_(rows_bucket),
      columns_bucket_(columns_bucket),
      plan_fingerprint_(plan_fingerprint) {}

const std::string &AdaptiveCoreSvdOperationIdentity::backend_id()
    const noexcept {
  return backend_id_;
}

std::uint64_t
AdaptiveCoreSvdOperationIdentity::backend_build_fingerprint() const noexcept {
  return backend_build_fingerprint_;
}

std::uint64_t AdaptiveCoreSvdOperationIdentity::
    validation_manifest_fingerprint() const noexcept {
  return validation_manifest_fingerprint_;
}

CoreSvdPlacement AdaptiveCoreSvdOperationIdentity::placement() const noexcept {
  return placement_;
}

sam::local::ExactFactorizationMethod
AdaptiveCoreSvdOperationIdentity::method() const noexcept {
  return method_;
}

const std::string &AdaptiveCoreSvdOperationIdentity::scalar_abi()
    const noexcept {
  return scalar_abi_;
}

const std::string &AdaptiveCoreSvdOperationIdentity::integer_abi()
    const noexcept {
  return integer_abi_;
}

const std::string &AdaptiveCoreSvdOperationIdentity::workspace_query_version()
    const noexcept {
  return workspace_query_version_;
}

std::array<std::size_t, 2>
AdaptiveCoreSvdOperationIdentity::process_grid() const noexcept {
  return process_grid_;
}

const std::string &AdaptiveCoreSvdOperationIdentity::layout_version()
    const noexcept {
  return layout_version_;
}

std::size_t AdaptiveCoreSvdOperationIdentity::rows() const noexcept {
  return rows_;
}

std::size_t AdaptiveCoreSvdOperationIdentity::columns() const noexcept {
  return columns_;
}

std::size_t AdaptiveCoreSvdOperationIdentity::rows_bucket() const noexcept {
  return rows_bucket_;
}

std::size_t AdaptiveCoreSvdOperationIdentity::columns_bucket() const noexcept {
  return columns_bucket_;
}

std::uint64_t
AdaptiveCoreSvdOperationIdentity::plan_fingerprint() const noexcept {
  return plan_fingerprint_;
}

AdaptiveCoreSvdOperationIdentity BuildAdaptiveCoreSvdOperationIdentity(
    AdaptiveCoreSvdOperationIdentityInput input) {
  auto known_placement = false;
  switch (input.placement) {
    case CoreSvdPlacement::kLocalNode:
    case CoreSvdPlacement::kDistributed:
      known_placement = true;
      break;
  }
  auto known_method = false;
  switch (input.method) {
    case sam::local::ExactFactorizationMethod::kDirectSvd:
    case sam::local::ExactFactorizationMethod::kQrCoreSvd:
    case sam::local::ExactFactorizationMethod::kLqCoreSvd:
      known_method = true;
      break;
  }
  if (!known_placement || !known_method || input.backend_id.empty() ||
      input.scalar_abi.empty() || input.integer_abi.empty() ||
      input.workspace_query_version.empty() || input.layout_version.empty() ||
      input.backend_build_fingerprint == 0 ||
      input.validation_manifest_fingerprint == 0 ||
      input.plan_fingerprint == 0 || input.rows == 0 || input.columns == 0 ||
      input.process_grid[0] == 0 || input.process_grid[1] == 0) {
    throw sam::local::LocalInputError(
        "adaptive core SVD operation identity is invalid");
  }
  if (input.placement == CoreSvdPlacement::kLocalNode &&
      input.process_grid != std::array<std::size_t, 2>{1, 1}) {
    throw sam::local::LocalInputError(
        "local adaptive identity requires a one-by-one process grid");
  }
  (void)sam::local::CheckedMultiply(
      {input.process_grid[0], input.process_grid[1]});

  const auto bucket = [](const std::size_t value) {
    std::size_t result = 0;
    std::size_t remaining = value - 1;
    while (remaining != 0) {
      ++result;
      remaining >>= 1;
    }
    return result;
  };
  const std::size_t rows_bucket = bucket(input.rows);
  const std::size_t columns_bucket = bucket(input.columns);
  return AdaptiveCoreSvdOperationIdentity(
      std::move(input.backend_id), input.backend_build_fingerprint,
      input.validation_manifest_fingerprint, input.placement, input.method,
      std::move(input.scalar_abi), std::move(input.integer_abi),
      std::move(input.workspace_query_version), input.process_grid,
      std::move(input.layout_version), input.rows, input.columns, rows_bucket,
      columns_bucket, input.plan_fingerprint);
}

bool SameAdaptiveCoreSvdFamily(
    const AdaptiveCoreSvdOperationIdentity &left,
    const AdaptiveCoreSvdOperationIdentity &right) noexcept {
  return left.backend_id() == right.backend_id() &&
         left.backend_build_fingerprint() ==
             right.backend_build_fingerprint() &&
         left.validation_manifest_fingerprint() ==
             right.validation_manifest_fingerprint() &&
         left.placement() == right.placement() &&
         left.method() == right.method() &&
         left.scalar_abi() == right.scalar_abi() &&
         left.integer_abi() == right.integer_abi() &&
         left.workspace_query_version() == right.workspace_query_version() &&
         left.process_grid() == right.process_grid() &&
         left.layout_version() == right.layout_version() &&
         left.rows_bucket() == right.rows_bucket() &&
         left.columns_bucket() == right.columns_bucket();
}

AdaptiveCoreSvdMemoryBreakdown::AdaptiveCoreSvdMemoryBreakdown(
    AdaptiveCoreSvdMemoryBreakdownInput input,
    const std::size_t nonsafety_peak_bytes,
    const std::size_t policy_safety_reserve_bytes,
    const std::size_t complete_peak_bytes)
    : input_(input),
      nonsafety_peak_bytes_(nonsafety_peak_bytes),
      policy_safety_reserve_bytes_(policy_safety_reserve_bytes),
      complete_peak_bytes_(complete_peak_bytes) {}

std::size_t
AdaptiveCoreSvdMemoryBreakdown::current_resident_shards_bytes() const noexcept {
  return input_.current_resident_shards_bytes;
}

std::size_t
AdaptiveCoreSvdMemoryBreakdown::candidate_rollback_bytes() const noexcept {
  return input_.candidate_rollback_bytes;
}

std::size_t
AdaptiveCoreSvdMemoryBreakdown::orthogonalization_bytes() const noexcept {
  return input_.orthogonalization_bytes;
}

std::size_t
AdaptiveCoreSvdMemoryBreakdown::core_input_bytes() const noexcept {
  return input_.core_input_bytes;
}

std::size_t
AdaptiveCoreSvdMemoryBreakdown::backend_workspace_bytes() const noexcept {
  return input_.backend_workspace_bytes;
}

std::size_t
AdaptiveCoreSvdMemoryBreakdown::output_factors_bytes() const noexcept {
  return input_.output_factors_bytes;
}

std::size_t
AdaptiveCoreSvdMemoryBreakdown::redistribution_staging_bytes() const noexcept {
  return input_.redistribution_staging_bytes;
}

std::size_t
AdaptiveCoreSvdMemoryBreakdown::communication_staging_bytes() const noexcept {
  return input_.communication_staging_bytes;
}

std::size_t
AdaptiveCoreSvdMemoryBreakdown::publication_reserve_bytes() const noexcept {
  return input_.publication_reserve_bytes;
}

std::size_t
AdaptiveCoreSvdMemoryBreakdown::nonsafety_peak_bytes() const noexcept {
  return nonsafety_peak_bytes_;
}

std::size_t
AdaptiveCoreSvdMemoryBreakdown::policy_safety_reserve_bytes() const noexcept {
  return policy_safety_reserve_bytes_;
}

std::size_t
AdaptiveCoreSvdMemoryBreakdown::complete_peak_bytes() const noexcept {
  return complete_peak_bytes_;
}

AdaptiveCoreSvdMemoryBreakdown BuildAdaptiveCoreSvdMemoryBreakdown(
    const AdaptiveCoreSvdMemoryBreakdownInput input,
    const AdaptiveCoreSvdPolicyConfig &config) {
  const std::size_t nonsafety = sam::local::CheckedAdd(
      {input.current_resident_shards_bytes,
       input.candidate_rollback_bytes,
       input.orthogonalization_bytes,
       input.core_input_bytes,
       input.backend_workspace_bytes,
       input.output_factors_bytes,
       input.redistribution_staging_bytes,
       input.communication_staging_bytes,
       input.publication_reserve_bytes});
  const std::size_t fractional =
      CeilFractionOf(nonsafety, config.fractional_safety_reserve());
  const std::size_t safety =
      std::max(config.absolute_safety_reserve_bytes(), fractional);
  const std::size_t complete = sam::local::CheckedAdd({nonsafety, safety});
  return AdaptiveCoreSvdMemoryBreakdown(input, nonsafety, safety, complete);
}

AdaptiveCoreSvdCandidate::AdaptiveCoreSvdCandidate(
    AdaptiveCoreSvdOperationIdentity identity,
    AdaptiveCoreSvdMemoryBreakdown memory,
    const std::size_t effective_budget_bytes,
    const bool provider_verified,
    const bool workspace_query_available,
    const bool model_feasible, std::string rejection_detail)
    : identity_(std::move(identity)),
      memory_(std::move(memory)),
      effective_budget_bytes_(effective_budget_bytes),
      provider_verified_(provider_verified),
      workspace_query_available_(workspace_query_available),
      model_feasible_(model_feasible),
      rejection_detail_(std::move(rejection_detail)) {}

const AdaptiveCoreSvdOperationIdentity &AdaptiveCoreSvdCandidate::identity()
    const noexcept {
  return identity_;
}

const AdaptiveCoreSvdMemoryBreakdown &AdaptiveCoreSvdCandidate::memory()
    const noexcept {
  return memory_;
}

std::size_t AdaptiveCoreSvdCandidate::effective_budget_bytes() const noexcept {
  return effective_budget_bytes_;
}

bool AdaptiveCoreSvdCandidate::provider_verified() const noexcept {
  return provider_verified_;
}

bool AdaptiveCoreSvdCandidate::workspace_query_available() const noexcept {
  return workspace_query_available_;
}

bool AdaptiveCoreSvdCandidate::model_feasible() const noexcept {
  return model_feasible_;
}

const std::string &AdaptiveCoreSvdCandidate::rejection_detail()
    const noexcept {
  return rejection_detail_;
}

AdaptiveCoreSvdCandidate BuildAdaptiveCoreSvdCandidate(
    const AdaptiveCoreSvdOperationIdentity &identity,
    const AdaptiveCoreSvdMemoryBreakdown &memory,
    const std::size_t effective_budget_bytes,
    const bool provider_verified,
    const bool workspace_query_available,
    const bool model_feasible, std::string rejection_detail) {
  const bool ready =
      provider_verified && workspace_query_available && model_feasible;
  if (effective_budget_bytes == 0 || memory.complete_peak_bytes() == 0 ||
      (model_feasible &&
       memory.complete_peak_bytes() > effective_budget_bytes) ||
      (ready && !rejection_detail.empty()) ||
      (!ready && rejection_detail.empty())) {
    throw sam::local::LocalInputError(
        "adaptive core SVD candidate readiness is inconsistent");
  }
  return AdaptiveCoreSvdCandidate(
      identity, memory, effective_budget_bytes, provider_verified,
      workspace_query_available, model_feasible,
      std::move(rejection_detail));
}

AdaptiveCoreSvdHighWaterObservation::AdaptiveCoreSvdHighWaterObservation(
    AdaptiveCoreSvdObservationInput input,
    std::optional<std::size_t> conservative_observed_peak_bytes)
    : input_(std::move(input)),
      conservative_observed_peak_bytes_(
          conservative_observed_peak_bytes) {}

const AdaptiveCoreSvdOperationIdentity &
AdaptiveCoreSvdHighWaterObservation::identity() const noexcept {
  return input_.identity;
}

std::size_t AdaptiveCoreSvdHighWaterObservation::predicted_peak_bytes()
    const noexcept {
  return input_.predicted_peak_bytes;
}

std::size_t AdaptiveCoreSvdHighWaterObservation::effective_budget_bytes()
    const noexcept {
  return input_.effective_budget_bytes;
}

std::optional<std::size_t>
AdaptiveCoreSvdHighWaterObservation::observed_per_rank_peak_bytes()
    const noexcept {
  return input_.observed_per_rank_peak_bytes;
}

std::optional<std::size_t>
AdaptiveCoreSvdHighWaterObservation::observed_per_node_peak_bytes()
    const noexcept {
  return input_.observed_per_node_peak_bytes;
}

std::optional<std::size_t>
AdaptiveCoreSvdHighWaterObservation::conservative_observed_peak_bytes()
    const noexcept {
  return conservative_observed_peak_bytes_;
}

AdaptiveMemoryTelemetryScope AdaptiveCoreSvdHighWaterObservation::scope()
    const noexcept {
  return input_.scope;
}

bool AdaptiveCoreSvdHighWaterObservation::complete() const noexcept {
  return input_.complete;
}

AdaptiveMemoryObservationOutcome
AdaptiveCoreSvdHighWaterObservation::outcome() const noexcept {
  return input_.outcome;
}

std::uint64_t AdaptiveCoreSvdHighWaterObservation::operation_ordinal()
    const noexcept {
  return input_.operation_ordinal;
}

AdaptiveCoreSvdHighWaterObservation BuildAdaptiveCoreSvdHighWaterObservation(
    AdaptiveCoreSvdObservationInput input) {
  if (input.predicted_peak_bytes == 0 ||
      input.effective_budget_bytes == 0 || input.operation_ordinal == 0 ||
      (input.observed_per_rank_peak_bytes &&
       *input.observed_per_rank_peak_bytes == 0) ||
      (input.observed_per_node_peak_bytes &&
       *input.observed_per_node_peak_bytes == 0)) {
    throw sam::local::LocalInputError(
        "adaptive memory observation contains a zero required value");
  }
  switch (input.outcome) {
    case AdaptiveMemoryObservationOutcome::kSuccess:
    case AdaptiveMemoryObservationOutcome::kResourceRejected:
    case AdaptiveMemoryObservationOutcome::kAllocatorFailure:
      break;
    default:
      throw sam::local::LocalInputError(
          "adaptive memory observation has an unknown outcome");
  }
  switch (input.scope) {
    case AdaptiveMemoryTelemetryScope::kUnavailable:
      if (input.observed_per_rank_peak_bytes ||
          input.observed_per_node_peak_bytes) {
        throw sam::local::LocalInputError(
            "unavailable telemetry cannot contain an observed peak");
      }
      break;
    case AdaptiveMemoryTelemetryScope::kProcessPeak:
    case AdaptiveMemoryTelemetryScope::kJobOrCgroupPeak:
    case AdaptiveMemoryTelemetryScope::kProviderAllocatorPeak:
      if (input.complete &&
          input.outcome == AdaptiveMemoryObservationOutcome::kSuccess &&
          !input.observed_per_rank_peak_bytes &&
          !input.observed_per_node_peak_bytes) {
        throw sam::local::LocalInputError(
            "complete successful telemetry requires an observed peak");
      }
      break;
    default:
      throw sam::local::LocalInputError(
          "adaptive memory observation has an unknown scope");
  }
  std::optional<std::size_t> observed = input.observed_per_rank_peak_bytes;
  if (input.observed_per_node_peak_bytes &&
      (!observed || *input.observed_per_node_peak_bytes > *observed)) {
    observed = input.observed_per_node_peak_bytes;
  }
  return AdaptiveCoreSvdHighWaterObservation(std::move(input), observed);
}

AdaptiveCoreSvdFeedbackState::AdaptiveCoreSvdFeedbackState(
    std::vector<FamilyEntry> entries)
    : entries_(std::move(entries)) {}

std::size_t AdaptiveCoreSvdFeedbackState::family_entry_count() const noexcept {
  return entries_.size();
}

std::optional<std::size_t>
AdaptiveCoreSvdFeedbackState::calibration_ppm_for(
    const AdaptiveCoreSvdOperationIdentity &identity) const noexcept {
  for (const auto &entry : entries_) {
    if (SameAdaptiveCoreSvdFamily(entry.family_identity, identity)) {
      return entry.calibration_ppm;
    }
  }
  return std::nullopt;
}

std::optional<std::size_t>
AdaptiveCoreSvdFeedbackState::forced_distributed_remaining_for(
    const AdaptiveCoreSvdOperationIdentity &identity) const noexcept {
  for (const auto &entry : entries_) {
    if (SameAdaptiveCoreSvdFamily(entry.family_identity, identity)) {
      return entry.forced_distributed_remaining;
    }
  }
  return std::nullopt;
}

std::optional<std::size_t>
AdaptiveCoreSvdFeedbackState::low_water_count_for(
    const AdaptiveCoreSvdOperationIdentity &identity) const noexcept {
  for (const auto &entry : entries_) {
    if (SameAdaptiveCoreSvdFamily(entry.family_identity, identity)) {
      return entry.low_water_count;
    }
  }
  return std::nullopt;
}

std::optional<std::uint64_t>
AdaptiveCoreSvdFeedbackState::last_observation_ordinal_for(
    const AdaptiveCoreSvdOperationIdentity &identity) const noexcept {
  for (const auto &entry : entries_) {
    if (SameAdaptiveCoreSvdFamily(entry.family_identity, identity)) {
      return entry.last_observation_ordinal;
    }
  }
  return std::nullopt;
}

std::optional<CoreSvdPlacement>
AdaptiveCoreSvdFeedbackState::last_selected_placement_for(
    const AdaptiveCoreSvdOperationIdentity &identity) const noexcept {
  for (const auto &entry : entries_) {
    if (SameAdaptiveCoreSvdFamily(entry.family_identity, identity)) {
      return entry.last_selected_placement;
    }
  }
  return std::nullopt;
}

AdaptiveCoreSvdFeedbackState EmptyAdaptiveCoreSvdFeedbackState() {
  return AdaptiveCoreSvdFeedbackState({});
}

AdaptiveCoreSvdFeedbackState UpdateAdaptiveCoreSvdFeedback(
    const AdaptiveCoreSvdFeedbackState &state,
    const AdaptiveCoreSvdHighWaterObservation &observation,
    const AdaptiveCoreSvdPolicyConfig &config) {
  AdaptiveCoreSvdFeedbackState next = state;
  const auto &identity = observation.identity();
  auto found = next.entries_.end();
  for (auto entry = next.entries_.begin(); entry != next.entries_.end();
       ++entry) {
    if (SameAdaptiveCoreSvdFamily(entry->family_identity, identity)) {
      found = entry;
      break;
    }
  }
  if (found == next.entries_.end()) {
    if (next.entries_.size() == config.maximum_family_entries()) {
      const auto oldest = std::min_element(
          next.entries_.begin(), next.entries_.end(),
          [](const AdaptiveCoreSvdFeedbackState::FamilyEntry &left,
             const AdaptiveCoreSvdFeedbackState::FamilyEntry &right) {
            if (left.last_observation_ordinal !=
                right.last_observation_ordinal) {
              return left.last_observation_ordinal <
                     right.last_observation_ordinal;
            }
            return IdentityLess(left.family_identity,
                                right.family_identity);
          });
      next.entries_.erase(oldest);
    }
    next.entries_.push_back({identity,
                             kAdaptiveCalibrationScale,
                             0,
                             false,
                             false,
                             0,
                             0,
                             0,
                             std::nullopt});
    found = next.entries_.end() - 1;
  } else if (observation.operation_ordinal() <=
             found->last_observation_ordinal) {
    throw sam::local::LocalInputError(
        "adaptive memory observation ordinal is not increasing");
  }

  const bool accepted = config.Accepts(observation.scope());
  const auto observed = observation.conservative_observed_peak_bytes();
  if (accepted && observed) {
    const DivisionResult calibration = MultiplyDivide(
        *observed, kAdaptiveCalibrationScale,
        observation.predicted_peak_bytes());
    const std::size_t calibration_ppm =
        calibration.remainder == 0
            ? calibration.quotient
            : sam::local::CheckedAdd(
                  {calibration.quotient, std::size_t{1}});
    found->calibration_ppm =
        std::max({found->calibration_ppm, kAdaptiveCalibrationScale,
                  calibration_ppm});
    found->conservative_max_observed_peak_bytes =
        std::max(found->conservative_max_observed_peak_bytes, *observed);

    const bool serious =
        CompareFractions({*observed, observation.predicted_peak_bytes()},
                         config.serious_underprediction_ratio()) >= 0;
    const std::size_t exit_watermark = FloorFractionOf(
        observation.effective_budget_bytes(),
        config.local_exit_watermark());
    const bool crossed_exit =
        identity.placement() == CoreSvdPlacement::kLocalNode &&
        *observed > exit_watermark;
    if (serious) {
      found->resource_fault_active = true;
    }
    if (crossed_exit) {
      found->previous_local_crossed_exit = true;
    }
    if (serious || crossed_exit) {
      found->forced_distributed_remaining = std::max(
          found->forced_distributed_remaining,
          config.forced_distributed_decisions());
      found->low_water_count = 0;
    }
  }
  if (observation.outcome() !=
      AdaptiveMemoryObservationOutcome::kSuccess) {
    found->resource_fault_active = true;
    found->forced_distributed_remaining = std::max(
        found->forced_distributed_remaining,
        config.forced_distributed_decisions());
    found->low_water_count = 0;
  }
  found->last_observation_ordinal = observation.operation_ordinal();
  return next;
}

AdaptiveCoreSvdSelection::AdaptiveCoreSvdSelection(
    const CoreSvdPlacement placement,
    const AdaptiveCoreSvdSelectionReason reason,
    const std::uint64_t selected_plan_fingerprint,
    const std::size_t raw_local_peak_bytes,
    const std::size_t adjusted_local_peak_bytes,
    const std::size_t exit_watermark_bytes,
    const std::size_t reentry_watermark_bytes,
    AdaptiveCoreSvdFeedbackState next_state)
    : placement_(placement),
      reason_(reason),
      selected_plan_fingerprint_(selected_plan_fingerprint),
      raw_local_peak_bytes_(raw_local_peak_bytes),
      adjusted_local_peak_bytes_(adjusted_local_peak_bytes),
      exit_watermark_bytes_(exit_watermark_bytes),
      reentry_watermark_bytes_(reentry_watermark_bytes),
      next_state_(std::move(next_state)) {}

CoreSvdPlacement AdaptiveCoreSvdSelection::placement() const noexcept {
  return placement_;
}

AdaptiveCoreSvdSelectionReason AdaptiveCoreSvdSelection::reason()
    const noexcept {
  return reason_;
}

std::uint64_t AdaptiveCoreSvdSelection::selected_plan_fingerprint()
    const noexcept {
  return selected_plan_fingerprint_;
}

std::size_t AdaptiveCoreSvdSelection::raw_local_peak_bytes() const noexcept {
  return raw_local_peak_bytes_;
}

std::size_t AdaptiveCoreSvdSelection::adjusted_local_peak_bytes()
    const noexcept {
  return adjusted_local_peak_bytes_;
}

std::size_t AdaptiveCoreSvdSelection::exit_watermark_bytes() const noexcept {
  return exit_watermark_bytes_;
}

std::size_t AdaptiveCoreSvdSelection::reentry_watermark_bytes()
    const noexcept {
  return reentry_watermark_bytes_;
}

const AdaptiveCoreSvdFeedbackState &AdaptiveCoreSvdSelection::next_state()
    const noexcept {
  return next_state_;
}

AdaptiveCoreSvdSelection SelectAdaptiveCoreSvdRoute(
    const AdaptiveCoreSvdCandidate &local_candidate,
    const AdaptiveCoreSvdCandidate *distributed_candidate,
    const AdaptiveCoreSvdFeedbackState &state,
    const AdaptiveCoreSvdPolicyConfig &config) {
  if (local_candidate.identity().placement() !=
      CoreSvdPlacement::kLocalNode) {
    throw sam::local::LocalInputError(
        "adaptive local candidate has nonlocal placement");
  }
  if (distributed_candidate != nullptr &&
      distributed_candidate->identity().placement() !=
          CoreSvdPlacement::kDistributed) {
    throw sam::local::LocalInputError(
        "adaptive distributed candidate has nondistributed placement");
  }

  AdaptiveCoreSvdFeedbackState next = state;
  const auto &identity = local_candidate.identity();
  auto entry = next.entries_.end();
  for (auto current = next.entries_.begin(); current != next.entries_.end();
       ++current) {
    if (SameAdaptiveCoreSvdFamily(current->family_identity, identity)) {
      entry = current;
      break;
    }
  }
  if (entry == next.entries_.end()) {
    if (next.entries_.size() == config.maximum_family_entries()) {
      const auto oldest = std::min_element(
          next.entries_.begin(), next.entries_.end(),
          [](const AdaptiveCoreSvdFeedbackState::FamilyEntry &left,
             const AdaptiveCoreSvdFeedbackState::FamilyEntry &right) {
            if (left.last_observation_ordinal !=
                right.last_observation_ordinal) {
              return left.last_observation_ordinal <
                     right.last_observation_ordinal;
            }
            return IdentityLess(left.family_identity,
                                right.family_identity);
          });
      next.entries_.erase(oldest);
    }
    next.entries_.push_back({identity,
                             kAdaptiveCalibrationScale,
                             0,
                             false,
                             false,
                             0,
                             0,
                             0,
                             std::nullopt});
    entry = next.entries_.end() - 1;
  }

  const std::size_t raw_local_peak_bytes =
      local_candidate.memory().complete_peak_bytes();
  const DivisionResult adjusted_result = MultiplyDivide(
      raw_local_peak_bytes, entry->calibration_ppm,
      kAdaptiveCalibrationScale);
  const std::size_t adjusted_local_peak_bytes =
      adjusted_result.remainder == 0
          ? adjusted_result.quotient
          : sam::local::CheckedAdd(
                {adjusted_result.quotient, std::size_t{1}});
  if (adjusted_local_peak_bytes < raw_local_peak_bytes) {
    throw sam::local::InternalFault(
        "adaptive calibration lowered the current peak");
  }
  const std::size_t exit_watermark_bytes = FloorFractionOf(
      local_candidate.effective_budget_bytes(),
      config.local_exit_watermark());
  const std::size_t reentry_watermark_bytes = FloorFractionOf(
      local_candidate.effective_budget_bytes(),
      config.local_reentry_watermark());

  const auto distributed_ready = [&]() {
    return distributed_candidate != nullptr &&
           distributed_candidate->provider_verified() &&
           distributed_candidate->workspace_query_available() &&
           distributed_candidate->model_feasible();
  };
  const auto select_distributed =
      [&](const AdaptiveCoreSvdSelectionReason reason) {
        if (!distributed_ready()) {
          throw sam::local::ResourceLimit(
              "adaptive policy requires an unavailable distributed route");
        }
        entry->last_selected_placement = CoreSvdPlacement::kDistributed;
        return AdaptiveCoreSvdSelection(
            CoreSvdPlacement::kDistributed, reason,
            distributed_candidate->identity().plan_fingerprint(),
            raw_local_peak_bytes, adjusted_local_peak_bytes,
            exit_watermark_bytes, reentry_watermark_bytes, next);
      };
  const auto select_local =
      [&](const AdaptiveCoreSvdSelectionReason reason) {
        entry->last_selected_placement = CoreSvdPlacement::kLocalNode;
        return AdaptiveCoreSvdSelection(
            CoreSvdPlacement::kLocalNode, reason,
            local_candidate.identity().plan_fingerprint(),
            raw_local_peak_bytes, adjusted_local_peak_bytes,
            exit_watermark_bytes, reentry_watermark_bytes, next);
      };

  const bool local_ready = local_candidate.provider_verified() &&
                           local_candidate.workspace_query_available() &&
                           local_candidate.model_feasible();
  if (!local_ready) {
    entry->low_water_count = 0;
    return select_distributed(
        AdaptiveCoreSvdSelectionReason::kDistributedLocalUnavailable);
  }
  if (adjusted_local_peak_bytes > exit_watermark_bytes) {
    entry->low_water_count = 0;
    return select_distributed(
        AdaptiveCoreSvdSelectionReason::kDistributedCurrentPrediction);
  }

  const bool hold_active = entry->forced_distributed_remaining != 0 ||
                           entry->resource_fault_active ||
                           entry->previous_local_crossed_exit;
  const bool was_distributed =
      entry->last_selected_placement == CoreSvdPlacement::kDistributed;
  if (hold_active) {
    const bool consumed_forced_decision =
        entry->forced_distributed_remaining != 0;
    if (consumed_forced_decision) {
      --entry->forced_distributed_remaining;
      entry->low_water_count = 0;
    } else if (adjusted_local_peak_bytes <= reentry_watermark_bytes) {
      entry->low_water_count = std::min(
          config.required_low_water_decisions(),
          sam::local::CheckedAdd(
              {entry->low_water_count, std::size_t{1}}));
    } else {
      entry->low_water_count = 0;
    }
    if (!consumed_forced_decision &&
        entry->forced_distributed_remaining == 0 &&
        entry->low_water_count >= config.required_low_water_decisions()) {
      entry->resource_fault_active = false;
      entry->previous_local_crossed_exit = false;
      entry->low_water_count = 0;
      return select_local(
          AdaptiveCoreSvdSelectionReason::kLocalHysteresisReentry);
    }
    return select_distributed(
        AdaptiveCoreSvdSelectionReason::kDistributedFeedbackHold);
  }

  if (was_distributed) {
    if (adjusted_local_peak_bytes > reentry_watermark_bytes) {
      entry->low_water_count = 0;
      return select_distributed(
          AdaptiveCoreSvdSelectionReason::kDistributedFeedbackHold);
    }
    entry->low_water_count = std::min(
        config.required_low_water_decisions(),
        sam::local::CheckedAdd(
            {entry->low_water_count, std::size_t{1}}));
    if (entry->low_water_count <
        config.required_low_water_decisions()) {
      return select_distributed(
          AdaptiveCoreSvdSelectionReason::kDistributedFeedbackHold);
    }
    entry->low_water_count = 0;
    return select_local(
        AdaptiveCoreSvdSelectionReason::kLocalHysteresisReentry);
  }
  entry->low_water_count = 0;
  return select_local(
      AdaptiveCoreSvdSelectionReason::kLocalCurrentPrediction);
}

}  // namespace sam::resource

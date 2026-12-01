#include "local/truncation_policy.h"

#include "local/local_errors.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace sam::local {
namespace {

class ScaledSquares {
 public:
  void Add(const double value) {
    const long double magnitude =
        std::fabs(static_cast<long double>(value));
    if (magnitude == 0.0L) {
      return;
    }
    if (scale_ < magnitude) {
      const long double ratio = scale_ / magnitude;
      scaled_sum_ = 1.0L + scaled_sum_ * ratio * ratio;
      scale_ = magnitude;
      return;
    }
    const long double ratio = magnitude / scale_;
    scaled_sum_ += ratio * ratio;
  }

  long double Value() const {
    return scale_ == 0.0L ? 0.0L : scale_ * scale_ * scaled_sum_;
  }

 private:
  long double scale_ = 0.0L;
  long double scaled_sum_ = 0.0L;
};

void ValidateConfig(const TruncationConfig &config) {
  if (config.dmax == 0) {
    throw LocalInputError("SVD truncation requires dmax greater than zero");
  }
  if (!std::isfinite(config.trunc_tol) || config.trunc_tol < 0.0 ||
      config.trunc_tol >= 1.0) {
    throw LocalInputError("SVD truncation tolerance must be in [0,1)");
  }
}

void ValidateSpectrum(const std::vector<double> &singular_values) {
  if (singular_values.empty()) {
    throw NumericalFailure("SVD truncation received an empty spectrum");
  }
  for (std::size_t index = 0; index < singular_values.size(); ++index) {
    const double value = singular_values[index];
    if (!std::isfinite(value) || value < 0.0) {
      throw NumericalFailure(
          "SVD truncation received an invalid singular value");
    }
    if (index == 0) {
      continue;
    }
    const double previous = singular_values[index - 1];
    const double scale = std::max(std::fabs(previous), std::fabs(value));
    const double tolerance =
        64.0 * std::numeric_limits<double>::epsilon() * scale;
    if (value > previous + tolerance) {
      throw NumericalFailure(
          "SVD truncation singular values are not descending");
    }
  }
}

long double StablePrefixWeight(const std::vector<double> &singular_values,
                               const std::size_t count) {
  ScaledSquares sum;
  for (std::size_t index = 0; index < count; ++index) {
    sum.Add(singular_values[index]);
  }
  return sum.Value();
}

bool WeightExcessExceedsRoundoff(const long double measured,
                                 const long double authenticated) {
  if (measured <= authenticated) {
    return false;
  }
  const long double excess = measured - authenticated;
  const long double scale = std::max(std::fabs(measured),
                                     std::fabs(authenticated));
  if (scale == 0.0L) {
    return excess != 0.0L;
  }
  const long double relative_bound =
      64.0L * std::numeric_limits<long double>::epsilon() * scale;
  const long double next = std::nextafter(
      scale, std::numeric_limits<long double>::infinity());
  const long double ulp_bound = std::isfinite(next) ? 4.0L * (next - scale)
                                                     : 0.0L;
  return excess > std::max(relative_bound, ulp_bound);
}

std::vector<std::uint64_t> SpectrumBits(
    const std::vector<double> &singular_values) {
  std::vector<std::uint64_t> bits;
  bits.reserve(singular_values.size());
  for (double value : singular_values) {
    if (value == 0.0) {
      value = 0.0;
    }
    std::uint64_t pattern = 0;
    static_assert(sizeof(pattern) == sizeof(value),
                  "double spectrum snapshot requires 64-bit doubles");
    std::memcpy(&pattern, &value, sizeof(pattern));
    bits.push_back(pattern);
  }
  return bits;
}

}  // namespace

TruncationDecision::TruncationDecision(
    const RetentionDecisionKind kind, const std::size_t full_rank,
    const std::size_t retained_rank,
    const long double total_weight, const long double kept_weight,
    const long double discarded_weight,
    const double relative_discarded_weight,
    const long double renormalization_factor,
    const double minimum_retained_singular_value,
    const bool tolerance_satisfied, const bool hit_dmax,
    std::vector<std::uint64_t> source_spectrum_bits)
    : TruncationDecision(kind, SpectrumEvidenceKind::kComplete, full_rank,
                         full_rank, retained_rank, total_weight, kept_weight,
                         discarded_weight, relative_discarded_weight,
                         renormalization_factor,
                          minimum_retained_singular_value,
                          tolerance_satisfied, hit_dmax,
                         std::move(source_spectrum_bits), std::nullopt) {}

TruncationDecision::TruncationDecision(
    const RetentionDecisionKind kind,
    const SpectrumEvidenceKind evidence_kind, const std::size_t full_rank,
    const std::size_t evaluated_rank, const std::size_t retained_rank,
    const long double total_weight, const long double kept_weight,
    const long double discarded_weight, const double relative_discarded_weight,
    const long double renormalization_factor,
    const double minimum_retained_singular_value,
    const bool tolerance_satisfied, const bool hit_dmax,
    std::vector<std::uint64_t> source_spectrum_bits,
    std::optional<TruncationConfig> recorded_config)
    : kind_(kind),
      evidence_kind_(evidence_kind),
      full_rank_(full_rank),
      evaluated_rank_(evaluated_rank),
      retained_rank_(retained_rank),
      total_weight_(total_weight),
      kept_weight_(kept_weight),
      discarded_weight_(discarded_weight),
      relative_discarded_weight_(relative_discarded_weight),
      renormalization_factor_(renormalization_factor),
      minimum_retained_singular_value_(minimum_retained_singular_value),
      tolerance_satisfied_(tolerance_satisfied),
      hit_dmax_(hit_dmax),
      source_spectrum_bits_(std::move(source_spectrum_bits)),
      recorded_config_(recorded_config) {
  if (full_rank_ == 0 || evaluated_rank_ == 0 ||
      evaluated_rank_ > full_rank_ || retained_rank_ == 0 ||
      retained_rank_ > evaluated_rank_ ||
      source_spectrum_bits_.size() != evaluated_rank_ ||
      !std::isfinite(total_weight_) || total_weight_ <= 0.0L ||
      !std::isfinite(kept_weight_) || kept_weight_ <= 0.0L ||
      !std::isfinite(discarded_weight_) || discarded_weight_ < 0.0L ||
      !std::isfinite(relative_discarded_weight_) ||
      relative_discarded_weight_ < 0.0 ||
      relative_discarded_weight_ > 1.0 ||
      !std::isfinite(renormalization_factor_) ||
      renormalization_factor_ <= 0.0L ||
      !std::isfinite(minimum_retained_singular_value_) ||
      minimum_retained_singular_value_ < 0.0) {
    throw InternalFault("truncation decision is internally inconsistent");
  }
  if ((evidence_kind_ != SpectrumEvidenceKind::kComplete &&
       evidence_kind_ != SpectrumEvidenceKind::kLeadingPartial) ||
      (evidence_kind_ == SpectrumEvidenceKind::kComplete &&
       evaluated_rank_ != full_rank_)) {
    throw InternalFault("truncation decision evidence is inconsistent");
  }
  if (kind_ == RetentionDecisionKind::kExactFullRank &&
      (evidence_kind_ != SpectrumEvidenceKind::kComplete ||
       retained_rank_ != full_rank_ || discarded_weight_ != 0.0L ||
       relative_discarded_weight_ != 0.0 ||
       renormalization_factor_ != 1.0L || !tolerance_satisfied_ ||
       hit_dmax_)) {
    throw InternalFault("exact retention decision is internally inconsistent");
  }
  if (evidence_kind_ == SpectrumEvidenceKind::kLeadingPartial &&
      !recorded_config_.has_value()) {
    throw InternalFault("partial truncation decision lacks its config binding");
  }
}

std::size_t TruncationDecision::full_rank() const { return full_rank_; }

SpectrumEvidenceKind TruncationDecision::evidence_kind() const noexcept {
  return evidence_kind_;
}

std::size_t TruncationDecision::evaluated_rank() const noexcept {
  return evaluated_rank_;
}

std::size_t TruncationDecision::retained_rank() const {
  return retained_rank_;
}

long double TruncationDecision::total_weight() const {
  return total_weight_;
}

long double TruncationDecision::kept_weight() const { return kept_weight_; }

long double TruncationDecision::discarded_weight() const {
  return discarded_weight_;
}

double TruncationDecision::relative_discarded_weight() const {
  return relative_discarded_weight_;
}

long double TruncationDecision::renormalization_factor() const {
  return renormalization_factor_;
}

double TruncationDecision::minimum_retained_singular_value() const {
  return minimum_retained_singular_value_;
}

bool TruncationDecision::tolerance_satisfied() const {
  return tolerance_satisfied_;
}

bool TruncationDecision::hit_dmax() const { return hit_dmax_; }

RetentionDecisionKind TruncationDecision::kind() const noexcept {
  return kind_;
}

const std::optional<TruncationConfig> &TruncationDecision::recorded_config()
    const noexcept {
  return recorded_config_;
}

const std::vector<std::uint64_t> &
TruncationDecision::source_spectrum_bits() const noexcept {
  return source_spectrum_bits_;
}

TruncationDecision SelectTruncation(
    const std::vector<double> &singular_values,
    const TruncationConfig &config) {
  ValidateConfig(config);
  ValidateSpectrum(singular_values);

  const std::size_t full_rank = singular_values.size();
  std::vector<long double> tail_weights(full_rank + 1, 0.0L);
  ScaledSquares tail;
  for (std::size_t index = full_rank; index > 0; --index) {
    tail.Add(singular_values[index - 1]);
    tail_weights[index - 1] = tail.Value();
  }
  const long double total_weight = tail_weights.front();
  if (!std::isfinite(total_weight) || total_weight <= 0.0L) {
    throw NumericalFailure(
        "SVD truncation spectrum has no positive finite weight");
  }

  const std::size_t maximum_rank = std::min(config.dmax, full_rank);
  std::size_t retained_rank = maximum_rank;
  bool tolerance_satisfied = false;
  for (std::size_t rank = 1; !config.fixed_rank && rank <= maximum_rank; ++rank) {
    const long double relative = tail_weights[rank] / total_weight;
    if (relative <= static_cast<long double>(config.trunc_tol)) {
      retained_rank = rank;
      tolerance_satisfied = true;
      break;
    }
  }

  if (config.fixed_rank) tolerance_satisfied = true;  // No tolerance requested.
  const long double kept_weight =
      StablePrefixWeight(singular_values, retained_rank);
  const long double discarded_weight = tail_weights[retained_rank];
  if (!std::isfinite(kept_weight) || kept_weight <= 0.0L ||
      !std::isfinite(discarded_weight) || discarded_weight < 0.0L) {
    throw NumericalFailure("SVD truncation weights are invalid");
  }
  const long double renormalization_factor =
      1.0L / std::sqrt(kept_weight);
  if (!std::isfinite(renormalization_factor) ||
      renormalization_factor <= 0.0L) {
    throw NumericalFailure(
        "SVD truncation normalization factor is invalid");
  }
  const long double relative = discarded_weight / total_weight;
  if (!std::isfinite(relative) || relative < 0.0L || relative > 1.0L) {
    throw NumericalFailure("SVD truncation relative error is invalid");
  }

  return TruncationDecision(
      RetentionDecisionKind::kTruncatedNormalized,
      SpectrumEvidenceKind::kComplete, full_rank, full_rank, retained_rank,
      total_weight, kept_weight,
      discarded_weight, static_cast<double>(relative),
      renormalization_factor, singular_values[retained_rank - 1],
      tolerance_satisfied, (config.fixed_rank || !tolerance_satisfied) && maximum_rank < full_rank,
      SpectrumBits(singular_values), config);
}

TruncationDecision SelectPartialTruncation(
    const std::vector<double> &leading_singular_values,
    const std::size_t full_rank, const long double total_weight,
    const TruncationConfig &config) {
  ValidateConfig(config);
  ValidateSpectrum(leading_singular_values);
  if (full_rank == 0 || leading_singular_values.size() >= full_rank) {
    throw LocalInputError(
        "partial SVD truncation rank does not match leading spectrum");
  }
  if (!std::isfinite(total_weight) || total_weight <= 0.0L) {
    throw NumericalFailure(
        "partial SVD truncation total weight is not finite and positive");
  }

  const std::size_t evaluated_rank = leading_singular_values.size();
  std::vector<long double> prefix_weights(evaluated_rank + 1, 0.0L);
  ScaledSquares prefix;
  for (std::size_t index = 0; index < evaluated_rank; ++index) {
    prefix.Add(leading_singular_values[index]);
    prefix_weights[index + 1] = prefix.Value();
  }
  const long double evaluated_weight = prefix_weights.back();
  if (!std::isfinite(evaluated_weight) || evaluated_weight <= 0.0L ||
      WeightExcessExceedsRoundoff(evaluated_weight, total_weight)) {
    throw NumericalFailure(
        "partial SVD truncation leading weight exceeds authenticated total");
  }

  const std::size_t maximum_rank = std::min(config.dmax, evaluated_rank);
  std::size_t retained_rank = maximum_rank;
  bool tolerance_satisfied = false;
  long double discarded_weight = 0.0L;
  for (std::size_t rank = 1; !config.fixed_rank && rank <= maximum_rank; ++rank) {
    const long double kept = prefix_weights[rank];
    const long double difference = total_weight - kept;
    const long double discarded = difference >= 0.0L ? difference : 0.0L;
    const long double relative = discarded / total_weight;
    if (!std::isfinite(relative) || relative < 0.0L || relative > 1.0L) {
      throw NumericalFailure("partial SVD truncation relative error is invalid");
    }
    if (relative <= static_cast<long double>(config.trunc_tol)) {
      retained_rank = rank;
      discarded_weight = discarded;
      tolerance_satisfied = true;
      break;
    }
  }
  if (!tolerance_satisfied) {
    const long double difference = total_weight - prefix_weights[retained_rank];
    discarded_weight = difference >= 0.0L ? difference : 0.0L;
  }

  if (config.fixed_rank) {
    if (evaluated_rank < std::min(config.dmax,full_rank))
      throw LocalInputError("fixed-rank partial SVD did not evaluate enough vectors");
    tolerance_satisfied = true;  // No tolerance requested.
  }
  const long double kept_weight = prefix_weights[retained_rank];
  const long double renormalization_factor = 1.0L / std::sqrt(kept_weight);
  const long double relative = discarded_weight / total_weight;
  if (!std::isfinite(kept_weight) || kept_weight <= 0.0L ||
      !std::isfinite(discarded_weight) || discarded_weight < 0.0L ||
      !std::isfinite(renormalization_factor) ||
      renormalization_factor <= 0.0L || !std::isfinite(relative) ||
      relative < 0.0L || relative > 1.0L) {
    throw NumericalFailure("partial SVD truncation weights are invalid");
  }

  return TruncationDecision(
      RetentionDecisionKind::kTruncatedNormalized,
      SpectrumEvidenceKind::kLeadingPartial, full_rank, evaluated_rank,
      retained_rank, total_weight, kept_weight, discarded_weight,
      static_cast<double>(relative), renormalization_factor,
      leading_singular_values[retained_rank - 1], tolerance_satisfied,
      (config.fixed_rank || !tolerance_satisfied) && maximum_rank == config.dmax &&
          config.dmax < full_rank,
      SpectrumBits(leading_singular_values), config);
}

TruncationDecision MakeExactRetentionDecision(
    const std::vector<double> &singular_values) {
  ValidateSpectrum(singular_values);
  const long double total_weight =
      StablePrefixWeight(singular_values, singular_values.size());
  if (!std::isfinite(total_weight) || total_weight <= 0.0L) {
    throw NumericalFailure(
        "SVD truncation spectrum has no positive finite weight");
  }
  return TruncationDecision(
      RetentionDecisionKind::kExactFullRank, singular_values.size(),
      singular_values.size(), total_weight, total_weight, 0.0L, 0.0, 1.0L,
      singular_values.back(), true, false, SpectrumBits(singular_values));
}

}  // namespace sam::local

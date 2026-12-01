#include "local/truncated_factorization.h"

#include "local/factorization_memory.h"
#include "local/local_errors.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace sam::local {
namespace detail {

ExactSvdResult ExecuteExactFactorizationObserved(
    const DenseMatrix &matrix, ExactFactorizationMethod method,
    ExactFactorizationBackend &backend, ActualSvdCallObserver &observer);

}  // namespace detail

namespace {

DenseMatrix PrefixColumns(const DenseMatrix &matrix,
                          const std::size_t count) {
  if (count == 0 || count > matrix.columns()) {
    throw InternalFault("invalid retained column count");
  }
  DenseMatrix result = DenseMatrix::Zeros(matrix.rows(), count);
  for (std::size_t row = 0; row < matrix.rows(); ++row) {
    for (std::size_t column = 0; column < count; ++column) {
      result(row, column) = matrix(row, column);
    }
  }
  return result;
}

DenseMatrix PrefixRows(const DenseMatrix &matrix, const std::size_t count) {
  if (count == 0 || count > matrix.rows()) {
    throw InternalFault("invalid retained row count");
  }
  DenseMatrix result = DenseMatrix::Zeros(count, matrix.columns());
  for (std::size_t row = 0; row < count; ++row) {
    for (std::size_t column = 0; column < matrix.columns(); ++column) {
      result(row, column) = matrix(row, column);
    }
  }
  return result;
}

std::vector<double> PrefixSingularValues(
    const std::vector<double> &values, const std::size_t count,
    const long double scale) {
  if (count == 0 || count > values.size()) {
    throw InternalFault("invalid retained singular-value count");
  }
  std::vector<double> result;
  result.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    const long double normalized =
        static_cast<long double>(values[index]) * scale;
    const double value = static_cast<double>(normalized);
    if (!std::isfinite(value) || value < 0.0) {
      throw NumericalFailure(
          "normalized retained singular value is invalid");
    }
    result.push_back(value);
  }
  return result;
}

double LeftOrthogonalityResidual(const DenseMatrix &u) {
  return RelativeResidual(IdentityMatrix(u.columns()),
                          Multiply(Adjoint(u), u));
}

double RightOrthogonalityResidual(const DenseMatrix &vh) {
  return RelativeResidual(IdentityMatrix(vh.rows()),
                          Multiply(vh, Adjoint(vh)));
}

void RequireFiniteResidual(const double value, const char *description) {
  if (!std::isfinite(value) || value < 0.0) {
    throw NumericalFailure(description);
  }
}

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

bool SpectrumMatches(const std::vector<std::uint64_t> &expected,
                     const std::vector<double> &singular_values) {
  if (expected.size() != singular_values.size()) {
    return false;
  }
  for (std::size_t index = 0; index < singular_values.size(); ++index) {
    double value = singular_values[index];
    if (value == 0.0) {
      value = 0.0;
    }
    std::uint64_t pattern = 0;
    static_assert(sizeof(pattern) == sizeof(value),
                  "double spectrum snapshot requires 64-bit doubles");
    std::memcpy(&pattern, &value, sizeof(pattern));
    if (pattern != expected[index]) {
      return false;
    }
  }
  return true;
}

long double SpectrumWeight(const std::vector<double> &values,
                           const std::size_t begin,
                           const std::size_t end) {
  ScaledSquares sum;
  for (std::size_t index = begin; index < end; ++index) {
    sum.Add(values[index]);
  }
  return sum.Value();
}

std::size_t PartialFactorBytes(const std::size_t rows,
                               const std::size_t columns,
                               const std::size_t rank) {
  return CheckedAdd(
      {CheckedMultiply({rows, rank, sizeof(Complex)}),
       CheckedMultiply({rank, sizeof(double)}),
       CheckedMultiply({rank, columns, sizeof(Complex)})});
}

long double ReverseSpectrumWeight(const std::vector<double> &values,
                                  const std::size_t begin,
                                  const std::size_t end) {
  ScaledSquares sum;
  for (std::size_t index = end; index > begin; --index) {
    sum.Add(values[index - 1]);
  }
  return sum.Value();
}

long double ValidateDecisionForRaw(
    const TruncationDecision &decision,
    const std::vector<double> &singular_values,
    const std::size_t full_svd_rank,
    const std::size_t retained_rank_upper_bound,
    const SingularValueScalePolicy scale_policy) {
  if (singular_values.size() != full_svd_rank ||
      decision.full_rank() != full_svd_rank ||
      decision.retained_rank() > retained_rank_upper_bound) {
    throw LocalInputError("retention decision does not match the SVD plan rank");
  }
  long double scale = 0.0L;
  switch (scale_policy) {
    case SingularValueScalePolicy::kNormalizeRetainedSpectrum:
      if (decision.kind() !=
          RetentionDecisionKind::kTruncatedNormalized) {
        throw LocalInputError(
            "retention decision kind does not match scale policy");
      }
      scale = decision.renormalization_factor();
      break;
    case SingularValueScalePolicy::kPreserveBackendScale:
      if (decision.kind() != RetentionDecisionKind::kExactFullRank) {
        throw LocalInputError(
            "retention decision kind does not match scale policy");
      }
      scale = 1.0L;
      break;
    default:
      throw LocalInputError("unknown singular-value scale policy");
  }
  if (decision.evidence_kind() != SpectrumEvidenceKind::kComplete ||
      !SpectrumMatches(decision.source_spectrum_bits(), singular_values)) {
    throw LocalInputError("retention decision belongs to another SVD spectrum");
  }
  const bool exact =
      decision.kind() == RetentionDecisionKind::kExactFullRank;
  const long double total =
      exact ? SpectrumWeight(singular_values, 0, singular_values.size())
            : ReverseSpectrumWeight(singular_values, 0,
                                    singular_values.size());
  const long double kept = SpectrumWeight(
      singular_values, 0, decision.retained_rank());
  const long double discarded = exact
      ? 0.0L
      : ReverseSpectrumWeight(singular_values, decision.retained_rank(),
                              singular_values.size());
  const long double relative = discarded / total;
  const long double normalization = exact ? 1.0L : 1.0L / std::sqrt(kept);
  if (decision.total_weight() != total || decision.kept_weight() != kept ||
      decision.discarded_weight() != discarded ||
      decision.relative_discarded_weight() != static_cast<double>(relative) ||
      decision.renormalization_factor() != normalization ||
      decision.minimum_retained_singular_value() !=
          singular_values[decision.retained_rank() - 1]) {
    throw LocalInputError("retention decision metrics do not match the spectrum");
  }
  return scale;
}

long double ValidateDecisionForPartialRaw(
    const TruncationDecision &decision, const ExactSvdResult &factors,
    const std::size_t full_rank, const long double total_weight,
    const std::size_t retained_rank_upper_bound,
    const SingularValueScalePolicy scale_policy) {
  const auto &leading = factors.singular_values();
  if (decision.evidence_kind() != SpectrumEvidenceKind::kLeadingPartial ||
      decision.kind() != RetentionDecisionKind::kTruncatedNormalized ||
      scale_policy != SingularValueScalePolicy::kNormalizeRetainedSpectrum ||
      decision.full_rank() != full_rank ||
      decision.evaluated_rank() != leading.size() ||
      decision.retained_rank() > retained_rank_upper_bound ||
      !SpectrumMatches(decision.source_spectrum_bits(), leading) ||
      decision.total_weight() != total_weight) {
    throw LocalInputError(
        "partial retention decision does not match typed provider evidence");
  }
  const long double kept =
      SpectrumWeight(leading, 0, decision.retained_rank());
  const long double discarded = std::max(0.0L, total_weight - kept);
  const long double relative = discarded / total_weight;
  const long double normalization = 1.0L / std::sqrt(kept);
  if (decision.kept_weight() != kept ||
      decision.discarded_weight() != discarded ||
      decision.relative_discarded_weight() != static_cast<double>(relative) ||
      decision.renormalization_factor() != normalization ||
      decision.minimum_retained_singular_value() !=
          leading[decision.retained_rank() - 1]) {
    throw LocalInputError(
        "partial retention metrics do not match typed provider evidence");
  }
  return normalization;
}

}  // namespace

TruncatedSvdResult::TruncatedSvdResult(
    ExactSvdResult factors, TruncationDecision decision,
    const ExactFactorizationMethod method,
    const double raw_reconstruction_residual,
    const double left_orthogonality_residual,
    const double right_orthogonality_residual)
    : factors_(std::move(factors)),
      decision_(std::move(decision)),
      method_(method),
      raw_reconstruction_residual_(raw_reconstruction_residual),
      left_orthogonality_residual_(left_orthogonality_residual),
      right_orthogonality_residual_(right_orthogonality_residual) {}

const ExactSvdResult &TruncatedSvdResult::factors() const {
  return factors_;
}

const TruncationDecision &TruncatedSvdResult::decision() const {
  return decision_;
}

ExactFactorizationMethod TruncatedSvdResult::method() const {
  return method_;
}

double TruncatedSvdResult::raw_reconstruction_residual() const {
  return raw_reconstruction_residual_;
}

double TruncatedSvdResult::left_orthogonality_residual() const {
  return left_orthogonality_residual_;
}

double TruncatedSvdResult::right_orthogonality_residual() const {
  return right_orthogonality_residual_;
}

RawSvdResourceLease::RawSvdResourceLease(
    std::shared_ptr<MemoryLedger> ledger,
    MemoryReservation raw_resident_reservation) noexcept
    : ledger_(std::move(ledger)),
      raw_resident_reservation_(std::move(raw_resident_reservation)) {}

RawSvdResourceLease::RawSvdResourceLease(
    RawSvdResourceLease &&) noexcept = default;

RawSvdExecution::RawSvdExecution(
    ExactSvdResult full_rank_factors, const ExactFactorizationMethod method,
    const std::size_t full_svd_rank,
    const std::size_t retained_rank_upper_bound,
    const double reconstruction_residual,
    const double left_orthogonality_residual,
    const double right_orthogonality_residual,
    std::shared_ptr<MemoryLedger> ledger,
    MemoryReservation raw_resident_reservation,
    const ActualSvdCallObserver *const observer_identity)
    : resource_lease_(std::move(ledger),
                      std::move(raw_resident_reservation)),
      full_rank_factors_(std::move(full_rank_factors)),
      method_(method),
      full_svd_rank_(full_svd_rank),
      retained_rank_upper_bound_(retained_rank_upper_bound),
      reconstruction_residual_(reconstruction_residual),
      left_orthogonality_residual_(left_orthogonality_residual),
      right_orthogonality_residual_(right_orthogonality_residual),
      observer_identity_(observer_identity) {}

RawSvdExecution::RawSvdExecution(RawSvdExecution &&) noexcept = default;

const ExactSvdResult &RawSvdExecution::full_rank_factors() const {
  return full_rank_factors_;
}

ExactFactorizationMethod RawSvdExecution::method() const { return method_; }

double RawSvdExecution::reconstruction_residual() const {
  return reconstruction_residual_;
}

double RawSvdExecution::left_orthogonality_residual() const {
  return left_orthogonality_residual_;
}

double RawSvdExecution::right_orthogonality_residual() const {
  return right_orthogonality_residual_;
}

PartialRawSvdExecution::PartialRawSvdExecution(
    ExactSvdResult evaluated_factors, const std::size_t full_rank,
    const long double total_weight, const ExactFactorizationMethod method,
    const std::size_t retained_rank_upper_bound,
    const double reconstruction_residual,
    const double left_orthogonality_residual,
    const double right_orthogonality_residual,
    std::shared_ptr<MemoryLedger> ledger,
    MemoryReservation raw_resident_reservation,
    const ActualSvdCallObserver *const observer_identity) noexcept
    : resource_lease_(std::move(ledger), std::move(raw_resident_reservation)),
      evaluated_factors_(std::move(evaluated_factors)),
      full_rank_(full_rank),
      retained_rank_upper_bound_(retained_rank_upper_bound),
      total_weight_(total_weight),
      method_(method),
      reconstruction_residual_(reconstruction_residual),
      left_orthogonality_residual_(left_orthogonality_residual),
      right_orthogonality_residual_(right_orthogonality_residual),
      observer_identity_(observer_identity) {}

PartialRawSvdExecution::PartialRawSvdExecution(
    PartialRawSvdExecution &&) noexcept = default;

const ExactSvdResult &PartialRawSvdExecution::evaluated_factors() const {
  return evaluated_factors_;
}

std::size_t PartialRawSvdExecution::full_rank() const noexcept {
  return full_rank_;
}

long double PartialRawSvdExecution::total_weight() const noexcept {
  return total_weight_;
}

ExactFactorizationMethod PartialRawSvdExecution::method() const {
  return method_;
}

double PartialRawSvdExecution::reconstruction_residual() const {
  return reconstruction_residual_;
}

double PartialRawSvdExecution::left_orthogonality_residual() const {
  return left_orthogonality_residual_;
}

double PartialRawSvdExecution::right_orthogonality_residual() const {
  return right_orthogonality_residual_;
}

RetainedSvdExecution::RetainedSvdExecution(
    TruncatedSvdResult result, MemoryReservation resident_reservation,
    const ActualSvdCallObserver *const observer_identity)
    : resident_reservation_(std::move(resident_reservation)),
      result_(std::move(result)), observer_identity_(observer_identity) {}

RetainedSvdExecution::RetainedSvdExecution(
    RetainedSvdExecution &&) noexcept = default;

const TruncatedSvdResult &RetainedSvdExecution::result() const {
  return result_;
}

bool RetainedSvdExecution::OriginatedFrom(
    const ActualSvdCallObserver &observer) const noexcept {
  return observer_identity_ == &observer;
}

RawSvdExecution ExecutePlannedRawSvd(
    const DenseMatrix &matrix, const SvdFactorizationPlan &plan,
    ExactFactorizationBackend &backend,
    const std::shared_ptr<MemoryLedger> &ledger,
    ActualSvdCallObserver &observer) {
  if (ledger == nullptr) {
    throw LocalInputError("formal SVD execution requires a memory ledger");
  }
  if (matrix.rows() != plan.rows() || matrix.columns() != plan.columns()) {
    throw LocalInputError("SVD factorization plan does not match matrix shape");
  }
  const SvdFactorizationCandidate &candidate = plan.Find(plan.method());
  if (!candidate.feasible()) {
    throw InternalFault("selected SVD factorization candidate is infeasible");
  }
  const SvdPayloadFootprint footprint = ComputeSvdPayloadFootprint(
      plan.rows(), plan.columns(), plan.full_svd_rank(),
      plan.retained_rank_upper_bound());
  MemoryReservation raw_resident =
      ledger->ReserveResident(footprint.raw_resident_bytes);
  MemoryReservation temporary =
      ledger->ReserveWorkspace(candidate.temporary_workspace_bytes());

  ExactSvdResult factors = detail::ExecuteExactFactorizationObserved(
      matrix, plan.method(), backend, observer);
  if (factors.u().rows() != plan.rows() ||
      factors.u().columns() != plan.full_svd_rank() ||
      factors.singular_values().size() != plan.full_svd_rank() ||
      factors.vh().rows() != plan.full_svd_rank() ||
      factors.vh().columns() != plan.columns()) {
    throw NumericalFailure("planned SVD returned inconsistent full-rank factors");
  }
  const double reconstruction_residual =
      RelativeResidual(matrix, Reconstruct(factors));
  const double left_residual = LeftOrthogonalityResidual(factors.u());
  const double right_residual = RightOrthogonalityResidual(factors.vh());
  RequireFiniteResidual(reconstruction_residual,
                        "planned SVD reconstruction residual is invalid");
  RequireFiniteResidual(left_residual,
                        "planned SVD left orthogonality is invalid");
  RequireFiniteResidual(right_residual,
                        "planned SVD right orthogonality is invalid");

  return RawSvdExecution(
      std::move(factors), plan.method(), plan.full_svd_rank(),
      plan.retained_rank_upper_bound(), reconstruction_residual, left_residual,
      right_residual, ledger, std::move(raw_resident), &observer);
}

RetainedSvdExecution RetainRawSvd(
    RawSvdExecution raw, TruncationDecision &&decision,
    const SingularValueScalePolicy scale_policy) {
  const std::vector<double> &singular_values =
      raw.full_rank_factors_.singular_values();
  const long double scale = ValidateDecisionForRaw(
      decision, singular_values, raw.full_svd_rank_,
      raw.retained_rank_upper_bound_, scale_policy);
  if (raw.resource_lease_.ledger_ == nullptr) {
    throw InternalFault("raw SVD execution has no memory ledger");
  }

  const std::size_t rank = decision.retained_rank();
  const SvdPayloadFootprint footprint = ComputeSvdPayloadFootprint(
      raw.full_rank_factors_.u().rows(), raw.full_rank_factors_.vh().columns(),
      raw.full_svd_rank_, rank);
  MemoryReservation final_resident =
      raw.resource_lease_.ledger_->ReserveResident(
          footprint.final_resident_bytes);
  DenseMatrix u = PrefixColumns(raw.full_rank_factors_.u(), rank);
  DenseMatrix vh = PrefixRows(raw.full_rank_factors_.vh(), rank);
  ExactSvdResult retained_factors(
      std::move(u), PrefixSingularValues(singular_values, rank, scale),
      std::move(vh));
  TruncatedSvdResult result(
      std::move(retained_factors), std::move(decision), raw.method_,
      raw.reconstruction_residual_, raw.left_orthogonality_residual_,
      raw.right_orthogonality_residual_);
  return RetainedSvdExecution(std::move(result), std::move(final_resident),
                              raw.observer_identity_);
}

std::size_t PartialSvdProviderResidentBytes(const std::size_t rows,
                                            const std::size_t columns,
                                            const std::size_t evaluated_rank) {
  if (rows == 0U || columns == 0U || evaluated_rank == 0U ||
      evaluated_rank >= std::min(rows, columns)) {
    throw LocalInputError("partial provider authorization has invalid ranks");
  }
  return PartialFactorBytes(rows, columns, evaluated_rank);
}

RetainedSvdExecution RetainPartialRawSvd(
    PartialRawSvdExecution raw, TruncationDecision &&decision,
    const SingularValueScalePolicy scale_policy) {
  const long double scale = ValidateDecisionForPartialRaw(
      decision, raw.evaluated_factors_, raw.full_rank_, raw.total_weight_,
      raw.retained_rank_upper_bound_, scale_policy);
  const std::size_t rank = decision.retained_rank();
  MemoryReservation final_resident =
      raw.resource_lease_.ledger_->ReserveResident(CheckedAdd(
          {PartialFactorBytes(raw.evaluated_factors_.u().rows(),
                              raw.evaluated_factors_.vh().columns(), rank),
           CheckedMultiply({raw.evaluated_factors_.singular_values().size(),
                            sizeof(std::uint64_t)})}));
  DenseMatrix u = PrefixColumns(raw.evaluated_factors_.u(), rank);
  DenseMatrix vh = PrefixRows(raw.evaluated_factors_.vh(), rank);
  ExactSvdResult retained_factors(
      std::move(u), PrefixSingularValues(raw.evaluated_factors_.singular_values(),
                                         rank, scale),
      std::move(vh));
  TruncatedSvdResult result(
      std::move(retained_factors), std::move(decision), raw.method_,
      raw.reconstruction_residual_, raw.left_orthogonality_residual_,
      raw.right_orthogonality_residual_);
  return RetainedSvdExecution(std::move(result), std::move(final_resident),
                              raw.observer_identity_);
}

TruncatedSvdResult ExecuteTruncatedFactorization(
    const DenseMatrix &matrix, const FactorizationPlan &plan,
    const TruncationConfig &config, ExactFactorizationBackend &backend) {
  const ExactSvdResult full =
      ExecuteExactFactorization(matrix, plan, backend);
  const TruncationDecision decision =
      SelectTruncation(full.singular_values(), config);
  const std::size_t rank = decision.retained_rank();

  DenseMatrix u = PrefixColumns(full.u(), rank);
  DenseMatrix vh = PrefixRows(full.vh(), rank);
  const ExactSvdResult raw(
      DenseMatrix(u.rows(), u.columns(), u.values()),
      PrefixSingularValues(full.singular_values(), rank, 1.0L),
      DenseMatrix(vh.rows(), vh.columns(), vh.values()));
  const double raw_residual = RelativeResidual(matrix, Reconstruct(raw));
  const double left_residual = LeftOrthogonalityResidual(u);
  const double right_residual = RightOrthogonalityResidual(vh);
  RequireFiniteResidual(raw_residual,
                        "truncated SVD reconstruction residual is invalid");
  RequireFiniteResidual(left_residual,
                        "truncated SVD left orthogonality is invalid");
  RequireFiniteResidual(right_residual,
                        "truncated SVD right orthogonality is invalid");

  ExactSvdResult normalized(
      std::move(u),
      PrefixSingularValues(full.singular_values(), rank,
                           decision.renormalization_factor()),
      std::move(vh));
  const double normalized_norm = FrobeniusNorm(Reconstruct(normalized));
  if (!std::isfinite(normalized_norm) || !(normalized_norm > 0.0)) {
    throw NumericalFailure("normalized truncated SVD has invalid norm");
  }
  return TruncatedSvdResult(
      std::move(normalized), decision, plan.method(), raw_residual,
      left_residual, right_residual);
}

}  // namespace sam::local

#include "linalg/truncated_factorization.h"

#include "linalg/factorization_memory.h"
#include "core/local_errors.h"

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

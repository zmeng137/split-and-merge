#include "local/exact_factorization.h"

#include "local/local_errors.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>

namespace sam::local {
namespace {

class NoOpSvdCallObserver final : public ActualSvdCallObserver {
 public:
  void BeforeBackendSvd(ExactFactorizationMethod, std::size_t,
                        std::size_t) override {}
  void AfterBackendSvd(ExactFactorizationMethod,
                       std::size_t) noexcept override {}
};

ExactSvdResult ExecuteExactFactorizationPrimitive(
    const DenseMatrix &matrix, const ExactFactorizationMethod method,
    ExactFactorizationBackend &backend, ActualSvdCallObserver &observer) {
  std::optional<ThinQrResult> qr;
  std::optional<ThinLqResult> lq;
  const DenseMatrix *core_matrix = &matrix;
  if (method == ExactFactorizationMethod::kQrCoreSvd) {
    if (matrix.rows() < matrix.columns()) {
      throw LocalInputError("QR-core SVD requires rows not less than columns");
    }
    qr.emplace(backend.Qr(matrix));
    core_matrix = &qr->r();
  } else if (method == ExactFactorizationMethod::kLqCoreSvd) {
    if (matrix.columns() < matrix.rows()) {
      throw LocalInputError("LQ-core SVD requires columns not less than rows");
    }
    lq.emplace(backend.Lq(matrix));
    core_matrix = &lq->l();
  } else if (method != ExactFactorizationMethod::kDirectSvd) {
    throw InternalFault("unknown exact factorization method");
  }

  const DenseMatrix &core = *core_matrix;
  observer.BeforeBackendSvd(method, core.rows(), core.columns());
  ExactSvdResult factors = backend.Svd(core);
  observer.AfterBackendSvd(method, factors.singular_values().size());
  if (qr.has_value()) {
    return ExactSvdResult(Multiply(qr->q(), factors.u()),
                          factors.singular_values(), factors.vh());
  }
  if (lq.has_value()) {
    return ExactSvdResult(factors.u(), factors.singular_values(),
                          Multiply(factors.vh(), lq->q()));
  }
  return factors;
}

}  // namespace

namespace detail {

ExactSvdResult ExecuteExactFactorizationObserved(
    const DenseMatrix &matrix, const ExactFactorizationMethod method,
    ExactFactorizationBackend &backend, ActualSvdCallObserver &observer) {
  return ExecuteExactFactorizationPrimitive(matrix, method, backend, observer);
}

}  // namespace detail

ExactSvdResult::ExactSvdResult(DenseMatrix u,
                               std::vector<double> singular_values,
                               DenseMatrix vh)
    : u_(std::move(u)),
      singular_values_(std::move(singular_values)),
      vh_(std::move(vh)) {
  if (singular_values_.empty() || u_.columns() != singular_values_.size() ||
      vh_.rows() != singular_values_.size()) {
    throw InternalFault("economy SVD result has inconsistent dimensions");
  }
  for (std::size_t index = 0; index < singular_values_.size(); ++index) {
    const double value = singular_values_[index];
    if (!std::isfinite(value) || value < 0.0) {
      throw NumericalFailure("SVD produced an invalid singular value");
    }
    if (index != 0) {
      const double tolerance =
          64.0 * std::numeric_limits<double>::epsilon() *
          std::max(1.0, singular_values_.front());
      if (value > singular_values_[index - 1] + tolerance) {
        throw NumericalFailure("SVD singular values are not descending");
      }
    }
  }
}

const DenseMatrix &ExactSvdResult::u() const { return u_; }

const std::vector<double> &ExactSvdResult::singular_values() const {
  return singular_values_;
}

const DenseMatrix &ExactSvdResult::vh() const { return vh_; }

ThinQrResult::ThinQrResult(DenseMatrix q, DenseMatrix r)
    : q_(std::move(q)), r_(std::move(r)) {
  if (q_.columns() != r_.rows()) {
    throw InternalFault("thin QR factors have inconsistent dimensions");
  }
}

const DenseMatrix &ThinQrResult::q() const { return q_; }

const DenseMatrix &ThinQrResult::r() const { return r_; }

ThinLqResult::ThinLqResult(DenseMatrix l, DenseMatrix q)
    : l_(std::move(l)), q_(std::move(q)) {
  if (l_.columns() != q_.rows()) {
    throw InternalFault("thin LQ factors have inconsistent dimensions");
  }
}

const DenseMatrix &ThinLqResult::l() const { return l_; }

const DenseMatrix &ThinLqResult::q() const { return q_; }

std::size_t ExactFactorizationBackend::TemporaryWorkspaceBytes(
    ExactFactorizationMethod method, std::size_t rows,
    std::size_t columns) const {
  static_cast<void>(method);
  static_cast<void>(rows);
  static_cast<void>(columns);
  throw ResourceLimit("temporary workspace query unavailable");
}

ExactSvdResult ExecuteExactFactorization(
    const DenseMatrix &matrix, ExactFactorizationMethod method,
    ExactFactorizationBackend &backend) {
  NoOpSvdCallObserver observer;
  return detail::ExecuteExactFactorizationObserved(matrix, method, backend,
                                                    observer);
}

DenseMatrix Reconstruct(const ExactSvdResult &result) {
  DenseMatrix scaled_u = DenseMatrix::Zeros(result.u().rows(),
                                             result.u().columns());
  for (std::size_t row = 0; row < result.u().rows(); ++row) {
    for (std::size_t column = 0; column < result.u().columns(); ++column) {
      scaled_u(row, column) =
          result.u()(row, column) * result.singular_values()[column];
    }
  }
  return Multiply(scaled_u, result.vh());
}

}  // namespace sam::local

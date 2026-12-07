#ifndef SAM_LOCAL_EXACT_FACTORIZATION_H_
#define SAM_LOCAL_EXACT_FACTORIZATION_H_

#include "linalg/dense_matrix.h"

#include <cstddef>
#include <vector>

namespace sam::local {

enum class ExactFactorizationMethod { kDirectSvd, kQrCoreSvd, kLqCoreSvd };

/// Observes the single backend SVD call inside an exact factorization path.
class ActualSvdCallObserver {
 public:
  virtual ~ActualSvdCallObserver() = default;
  virtual void BeforeBackendSvd(ExactFactorizationMethod method,
                                std::size_t rows,
                                std::size_t columns) = 0;
  virtual void AfterBackendSvd(ExactFactorizationMethod method,
                               std::size_t full_rank) noexcept = 0;
};

/// Immutable economy-SVD result storing U, singular values, and V^H.
class ExactSvdResult {
 public:
  ExactSvdResult(DenseMatrix u, std::vector<double> singular_values,
                 DenseMatrix vh);

  const DenseMatrix &u() const;
  const std::vector<double> &singular_values() const;
  const DenseMatrix &vh() const;

 private:
  DenseMatrix u_;
  std::vector<double> singular_values_;
  DenseMatrix vh_;
};

/// Immutable thin-QR result A=QR.
class ThinQrResult {
 public:
  ThinQrResult(DenseMatrix q, DenseMatrix r);
  const DenseMatrix &q() const;
  const DenseMatrix &r() const;

 private:
  DenseMatrix q_;
  DenseMatrix r_;
};

/// Immutable thin-LQ result A=LQ.
class ThinLqResult {
 public:
  ThinLqResult(DenseMatrix l, DenseMatrix q);
  const DenseMatrix &l() const;
  const DenseMatrix &q() const;

 private:
  DenseMatrix l_;
  DenseMatrix q_;
};

/// Replaceable exact-factorization backend boundary.
class ExactFactorizationBackend {
 public:
  virtual ~ExactFactorizationBackend() = default;
  virtual ExactSvdResult Svd(const DenseMatrix &matrix) = 0;
  virtual ThinQrResult Qr(const DenseMatrix &matrix) = 0;
  virtual ThinLqResult Lq(const DenseMatrix &matrix) = 0;
  /// Conservative peak bytes for ExecuteExactFactorization on this backend.
  virtual std::size_t PeakWorkspaceBytes(
      ExactFactorizationMethod method, std::size_t rows,
      std::size_t columns) const = 0;
  virtual std::size_t TemporaryWorkspaceBytes(
      ExactFactorizationMethod method, std::size_t rows,
      std::size_t columns) const;
};

/// Executes one internal exact path. Normal user input never selects this enum.
ExactSvdResult ExecuteExactFactorization(
    const DenseMatrix &matrix, ExactFactorizationMethod method,
    ExactFactorizationBackend &backend);

/// Reconstructs U diag(s) V^H for scientific validation.
DenseMatrix Reconstruct(const ExactSvdResult &result);

}  // namespace sam::local

#endif  // SAM_LOCAL_EXACT_FACTORIZATION_H_

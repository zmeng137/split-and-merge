#ifndef SAM_LOCAL_LAPACK_FACTORIZATION_BACKEND_H_
#define SAM_LOCAL_LAPACK_FACTORIZATION_BACKEND_H_

#include "local/exact_factorization.h"
#include "local/local_math_backend.h"

namespace sam::local {

/// Reference CPU backend using the standard LAPACK Fortran ABI.
class LapackExactFactorizationBackend final
    : public ExactFactorizationBackend {
 public:
  LapackExactFactorizationBackend();
  explicit LapackExactFactorizationBackend(LocalMathBackend backend);

  const LocalMathBackendDescriptor &backend_descriptor() const noexcept;
  ExactSvdResult Svd(const DenseMatrix &matrix) override;
  ThinQrResult Qr(const DenseMatrix &matrix) override;
  ThinLqResult Lq(const DenseMatrix &matrix) override;
  std::size_t PeakWorkspaceBytes(ExactFactorizationMethod method,
                                 std::size_t rows,
                                 std::size_t columns) const override;
  std::size_t TemporaryWorkspaceBytes(
      ExactFactorizationMethod method, std::size_t rows,
      std::size_t columns) const override;

 private:
  LocalMathBackend backend_;
};

}  // namespace sam::local

#endif  // SAM_LOCAL_LAPACK_FACTORIZATION_BACKEND_H_

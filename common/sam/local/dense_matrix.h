#ifndef SAM_LOCAL_DENSE_MATRIX_H_
#define SAM_LOCAL_DENSE_MATRIX_H_

#include "contracts/sam_types.h"

#include <cstddef>
#include <vector>

namespace sam::local {

/// Checked row-major dense complex matrix used by local factorizations.
class DenseMatrix {
 public:
  DenseMatrix(std::size_t rows, std::size_t columns,
              std::vector<Complex> values);

  static DenseMatrix Zeros(std::size_t rows, std::size_t columns);

  std::size_t rows() const;
  std::size_t columns() const;
  std::size_t elements() const;
  Complex &operator()(std::size_t row, std::size_t column);
  const Complex &operator()(std::size_t row, std::size_t column) const;
  const std::vector<Complex> &values() const;

 private:
  std::size_t Offset(std::size_t row, std::size_t column) const;

  std::size_t rows_;
  std::size_t columns_;
  std::vector<Complex> values_;
};

/// Returns the conjugate transpose of matrix.
DenseMatrix Adjoint(const DenseMatrix &matrix);

/// Multiplies two row-major matrices after checked shape validation.
DenseMatrix Multiply(const DenseMatrix &left, const DenseMatrix &right);

/// Returns a square identity matrix.
DenseMatrix IdentityMatrix(std::size_t dimension);

/// Computes a scaled Frobenius norm without squaring large values directly.
double FrobeniusNorm(const DenseMatrix &matrix);

/// Computes ||expected-actual||_F / ||expected||_F.
double RelativeResidual(const DenseMatrix &expected,
                        const DenseMatrix &actual);

}  // namespace sam::local

#endif  // SAM_LOCAL_DENSE_MATRIX_H_

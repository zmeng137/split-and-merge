#ifndef SAM_LOCAL_COMPLEX_GEMM_BACKEND_H_
#define SAM_LOCAL_COMPLEX_GEMM_BACKEND_H_

#include "contracts/sam_types.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sam::local {

/// Supported operations for one column-major complex matrix operand.
enum class ComplexMatrixOperation : std::uint8_t {
  kNone = 0,
  kConjugateTranspose = 1,
};

/// Computes C = op(A) * op(B) + beta * C in column-major storage.
///
/// All dimensions and payload sizes are validated before entering the linked
/// mathematical library. The leading dimensions are the compact values implied
/// by the supplied matrix shapes.
void MultiplyComplexColumnMajor(
    ComplexMatrixOperation operation_a,
    ComplexMatrixOperation operation_b, std::size_t rows,
    std::size_t columns, std::size_t inner,
    const std::vector<Complex> &matrix_a,
    const std::vector<Complex> &matrix_b, double beta,
    std::vector<Complex> *matrix_c);

}  // namespace sam::local

#endif  // SAM_LOCAL_COMPLEX_GEMM_BACKEND_H_

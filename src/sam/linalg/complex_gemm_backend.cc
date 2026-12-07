#include "linalg/complex_gemm_backend.h"
#include "profiling/performance_profile.h"

#include "core/local_errors.h"
#include "linalg/memory_budget.h"

#include <limits>
#include <string>

extern "C" void zgemm_(const char *transpose_a, const char *transpose_b,
                        const int *rows, const int *columns, const int *inner,
                        const sam::Complex *alpha,
                        const sam::Complex *matrix_a, const int *leading_a,
                        const sam::Complex *matrix_b, const int *leading_b,
                        const sam::Complex *beta, sam::Complex *matrix_c,
                        const int *leading_c);

namespace sam::local {
namespace {

int BlasInt(std::size_t value, const char *name) {
  if (value == 0 ||
      value > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw ResourceLimit(std::string(name) + " exceeds BLAS LP64");
  }
  return static_cast<int>(value);
}

char OperationCharacter(ComplexMatrixOperation operation) {
  switch (operation) {
    case ComplexMatrixOperation::kNone:
      return 'N';
    case ComplexMatrixOperation::kConjugateTranspose:
      return 'C';
  }
  throw LocalInputError("complex GEMM operation is invalid");
}

}  // namespace

void MultiplyComplexColumnMajor(
    ComplexMatrixOperation operation_a,
    ComplexMatrixOperation operation_b, std::size_t rows,
    std::size_t columns, std::size_t inner,
    const std::vector<Complex> &matrix_a,
    const std::vector<Complex> &matrix_b, double beta_value,
    std::vector<Complex> *matrix_c) {
  if (matrix_c == nullptr) {
    throw LocalInputError("complex GEMM output is unavailable");
  }
  const char transpose_a = OperationCharacter(operation_a);
  const char transpose_b = OperationCharacter(operation_b);
  const bool no_a = operation_a == ComplexMatrixOperation::kNone;
  const bool no_b = operation_b == ComplexMatrixOperation::kNone;
  const std::size_t leading_a_size = no_a ? rows : inner;
  const std::size_t columns_a = no_a ? inner : rows;
  const std::size_t leading_b_size = no_b ? inner : columns;
  const std::size_t columns_b = no_b ? columns : inner;
  const std::size_t expected_a =
      CheckedMultiply({leading_a_size, columns_a});
  const std::size_t expected_b =
      CheckedMultiply({leading_b_size, columns_b});
  const std::size_t expected_c = CheckedMultiply({rows, columns});
  if (matrix_a.size() < expected_a || matrix_b.size() < expected_b ||
      matrix_c->size() < expected_c) {
    throw LocalInputError("complex GEMM payload is undersized");
  }

  const int m = BlasInt(rows, "complex GEMM rows");
  const int n = BlasInt(columns, "complex GEMM columns");
  const int k = BlasInt(inner, "complex GEMM inner dimension");
  const int leading_a = BlasInt(leading_a_size, "complex GEMM leading A");
  const int leading_b = BlasInt(leading_b_size, "complex GEMM leading B");
  const int leading_c = m;
  const Complex alpha{1.0, 0.0};
  const Complex beta{beta_value, 0.0};
  sam::benchmark::ScopedExclusiveActivity arithmetic(
      sam::benchmark::ActivePerformanceProfileRecorder(),
      sam::benchmark::ExclusiveActivityCategory::kCoreNumerical,
      sam::benchmark::ProfileSourceSite::kComplexGemmBackend);
  zgemm_(&transpose_a, &transpose_b, &m, &n, &k, &alpha,
         matrix_a.data(), &leading_a, matrix_b.data(), &leading_b, &beta,
         matrix_c->data(), &leading_c);
}

}  // namespace sam::local

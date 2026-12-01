#include "local/lapack_factorization_backend.h"
#include "benchmark/performance_profile.h"

#include "local/dense_matrix.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

extern "C" {
void zgeqrf_(int *m, int *n, sam::Complex *a, int *lda, sam::Complex *tau,
             sam::Complex *work, int *lwork, int *info);
void zungqr_(int *m, int *n, int *k, sam::Complex *a, int *lda,
             sam::Complex *tau, sam::Complex *work, int *lwork, int *info);
void zgesvd_(char *jobu, char *jobvt, int *m, int *n, sam::Complex *a,
             int *lda, double *s, sam::Complex *u, int *ldu,
             sam::Complex *vt, int *ldvt, sam::Complex *work, int *lwork,
             double *rwork, int *info);
}

namespace sam::local {
namespace {

int ToLapackInt(std::size_t value, const char *name) {
  if (value == 0 || value > static_cast<std::size_t>(
                                std::numeric_limits<int>::max())) {
    throw ResourceLimit(std::string(name) + " is outside LAPACK int range");
  }
  return static_cast<int>(value);
}

int WorkspaceLength(const Complex &query, const char *routine) {
  if (!std::isfinite(query.real()) || query.real() < 1.0 ||
      query.real() > static_cast<double>(std::numeric_limits<int>::max())) {
    throw ResourceLimit(std::string(routine) +
                        " returned an invalid workspace query");
  }
  return static_cast<int>(std::ceil(query.real()));
}

void CheckInfo(int info, const char *routine) {
  if (info < 0) {
    throw InternalFault(std::string(routine) + " rejected argument " +
                        std::to_string(-info));
  }
  if (info > 0) {
    throw NumericalFailure(std::string(routine) + " failed with info=" +
                           std::to_string(info));
  }
}

std::vector<Complex> ToColumnMajor(const DenseMatrix &matrix) {
  std::vector<Complex> result(matrix.elements());
  for (std::size_t row = 0; row < matrix.rows(); ++row) {
    for (std::size_t column = 0; column < matrix.columns(); ++column) {
      result[column * matrix.rows() + row] = matrix(row, column);
    }
  }
  return result;
}

DenseMatrix FromColumnMajor(std::size_t rows, std::size_t columns,
                            const std::vector<Complex> &values,
                            std::size_t leading_dimension) {
  if (values.size() < CheckedMultiply({leading_dimension, columns})) {
    throw InternalFault("column-major payload is smaller than its shape");
  }
  std::vector<Complex> result(CheckedMultiply({rows, columns}));
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t column = 0; column < columns; ++column) {
      result[row * columns + column] =
          values[column * leading_dimension + row];
    }
  }
  return DenseMatrix(rows, columns, std::move(result));
}

std::size_t ComplexMatrixBytes(std::size_t rows, std::size_t columns) {
  return CheckedMultiply({rows, columns, sizeof(Complex)});
}

std::size_t ComplexVectorBytes(std::size_t elements) {
  return CheckedMultiply({elements, sizeof(Complex)});
}

std::size_t DoubleVectorBytes(std::size_t elements) {
  return CheckedMultiply({elements, sizeof(double)});
}

int QuerySvdWork(const LocalMathBackend &backend, std::size_t rows,
                 std::size_t columns) {
  int m = ToLapackInt(rows, "SVD rows");
  int n = ToLapackInt(columns, "SVD columns");
  const int rank = std::min(m, n);
  int lda = m;
  int ldu = m;
  int ldvt = rank;
  int lwork = -1;
  int info = 0;
  char jobu = 'S';
  char jobvt = 'S';
  Complex dummy_a{};
  Complex dummy_u{};
  Complex dummy_vh{};
  Complex query{};
  double dummy_s = 0.0;
  double dummy_rwork = 0.0;
  backend.Gesvd(&jobu, &jobvt, &m, &n, &dummy_a, &lda, &dummy_s,
                &dummy_u, &ldu, &dummy_vh, &ldvt, &query, &lwork,
                &dummy_rwork, &info);
  CheckInfo(info, "zgesvd workspace query");
  return WorkspaceLength(query, "zgesvd");
}

struct QrWorkLengths {
  std::size_t factorization;
  std::size_t q_generation;
};

QrWorkLengths QueryQrWorkLengths(const LocalMathBackend &backend,
                                 std::size_t rows,
                                 std::size_t columns) {
  int m = ToLapackInt(rows, "QR rows");
  int n = ToLapackInt(columns, "QR columns");
  int lda = m;
  int rank = std::min(m, n);
  int lwork = -1;
  int info = 0;
  Complex dummy_a{};
  Complex dummy_tau{};
  Complex geqrf_query{};
  backend.Geqrf(&m, &n, &dummy_a, &lda, &dummy_tau, &geqrf_query,
                &lwork, &info);
  CheckInfo(info, "zgeqrf workspace query");
  const int geqrf_work = WorkspaceLength(geqrf_query, "zgeqrf");

  lwork = -1;
  info = 0;
  Complex ungqr_query{};
  backend.Ungqr(&m, &rank, &rank, &dummy_a, &lda, &dummy_tau,
                &ungqr_query, &lwork, &info);
  CheckInfo(info, "zungqr workspace query");
  const int ungqr_work = WorkspaceLength(ungqr_query, "zungqr");
  return {static_cast<std::size_t>(geqrf_work),
          static_cast<std::size_t>(ungqr_work)};
}

struct SvdAllocationBytes {
  std::size_t matrix;
  std::size_t singular_values;
  std::size_t column_major_u;
  std::size_t column_major_vh;
  std::size_t real_work;
  std::size_t complex_work;
  std::size_t result_u;
  std::size_t result_vh;
};

SvdAllocationBytes SvdAllocations(const LocalMathBackend &backend,
                                  std::size_t rows,
                                  std::size_t columns) {
  const std::size_t rank = std::min(rows, columns);
  const std::size_t lwork =
      static_cast<std::size_t>(QuerySvdWork(backend, rows, columns));
  return {ComplexMatrixBytes(rows, columns),
          DoubleVectorBytes(rank),
          ComplexMatrixBytes(rows, rank),
          ComplexMatrixBytes(rank, columns),
          DoubleVectorBytes(CheckedMultiply({std::size_t{5}, rank})),
          ComplexVectorBytes(lwork),
          ComplexMatrixBytes(rows, rank),
          ComplexMatrixBytes(rank, columns)};
}

std::size_t SvdCallPeak(const LocalMathBackend &backend, std::size_t rows,
                        std::size_t columns) {
  const SvdAllocationBytes bytes = SvdAllocations(backend, rows, columns);
  return CheckedAdd(
      {bytes.matrix, bytes.matrix, bytes.matrix, bytes.singular_values,
       bytes.column_major_u, bytes.column_major_vh, bytes.real_work,
       bytes.complex_work, bytes.result_u, bytes.result_vh});
}

std::size_t SvdTemporaryPeak(const LocalMathBackend &backend,
                             std::size_t rows, std::size_t columns,
                             const bool output_is_temporary) {
  const SvdAllocationBytes bytes = SvdAllocations(backend, rows, columns);
  std::size_t replacement_phase = CheckedAdd(
      {bytes.matrix, bytes.matrix, bytes.column_major_u,
       bytes.column_major_vh, bytes.real_work, bytes.complex_work});
  std::size_t return_phase = CheckedAdd(
      {bytes.matrix, bytes.column_major_u, bytes.column_major_vh,
       bytes.real_work, bytes.complex_work});
  if (output_is_temporary) {
    replacement_phase =
        CheckedAdd({replacement_phase, bytes.singular_values});
    return_phase = CheckedAdd(
        {return_phase, bytes.singular_values, bytes.result_u,
         bytes.result_vh});
  }
  return std::max(replacement_phase, return_phase);
}

struct QrAllocationBytes {
  std::size_t matrix;
  std::size_t tau;
  std::size_t factorization_work;
  std::size_t q_generation_work;
  std::size_t result_r;
  std::size_t result_q;
};

QrAllocationBytes QrAllocations(const LocalMathBackend &backend,
                                std::size_t rows,
                                std::size_t columns) {
  const std::size_t rank = std::min(rows, columns);
  const QrWorkLengths work = QueryQrWorkLengths(backend, rows, columns);
  return {ComplexMatrixBytes(rows, columns),
          ComplexVectorBytes(rank),
          ComplexVectorBytes(work.factorization),
          ComplexVectorBytes(work.q_generation),
          ComplexMatrixBytes(rank, columns),
          ComplexMatrixBytes(rows, rank)};
}

std::size_t QrCallPeak(const LocalMathBackend &backend, std::size_t rows,
                       std::size_t columns) {
  const QrAllocationBytes bytes = QrAllocations(backend, rows, columns);
  return CheckedAdd(
      {bytes.matrix, bytes.matrix, bytes.matrix, bytes.tau,
       std::max(bytes.factorization_work, bytes.q_generation_work),
       bytes.result_r, bytes.result_q, bytes.result_q});
}

std::size_t QrResultPayload(const QrAllocationBytes &bytes) {
  return CheckedAdd({bytes.result_q, bytes.result_r});
}

std::size_t QrTemporaryPeak(const QrAllocationBytes &bytes) {
  const std::size_t factorization_phase = CheckedAdd(
      {bytes.matrix, bytes.matrix, bytes.tau,
       bytes.factorization_work});
  const std::size_t reassignment_work =
      bytes.q_generation_work > bytes.factorization_work
          ? CheckedAdd(
                {bytes.factorization_work, bytes.q_generation_work})
          : bytes.factorization_work;
  const std::size_t reassignment_phase = CheckedAdd(
      {bytes.matrix, bytes.tau, bytes.result_r, reassignment_work});
  const std::size_t return_phase = CheckedAdd(
      {bytes.matrix, bytes.tau,
       std::max(bytes.factorization_work, bytes.q_generation_work),
       bytes.result_r, bytes.result_q});
  return std::max(
      {factorization_phase, reassignment_phase, return_phase});
}

}  // namespace

LocalMathBackend::LocalMathBackend(
    LocalMathBackendDescriptor descriptor,
    Complex128LapackFunctions functions)
    : descriptor_(std::move(descriptor)), functions_(functions) {}

const LocalMathBackendDescriptor &LocalMathBackend::descriptor()
    const noexcept {
  return descriptor_;
}

void LocalMathBackend::Gesvd(
    char *jobu, char *jobvt, int *m, int *n, sam::Complex *a, int *lda,
    double *s, sam::Complex *u, int *ldu, sam::Complex *vt, int *ldvt,
    sam::Complex *work, int *lwork, double *rwork, int *info) const {
  sam::benchmark::ScopedExclusiveActivity arithmetic(
      sam::benchmark::ActivePerformanceProfileRecorder(),
      *lwork == -1 ? sam::benchmark::ExclusiveActivityCategory::kOrchestration :
                    sam::benchmark::ExclusiveActivityCategory::kCoreNumerical,
      sam::benchmark::ProfileSourceSite::kLapackFactorizationBackend);
  functions_.zgesvd(jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work,
                    lwork, rwork, info);
}

void LocalMathBackend::Geqrf(
    int *m, int *n, sam::Complex *a, int *lda, sam::Complex *tau,
    sam::Complex *work, int *lwork, int *info) const {
  sam::benchmark::ScopedExclusiveActivity arithmetic(
      sam::benchmark::ActivePerformanceProfileRecorder(),
      *lwork == -1 ? sam::benchmark::ExclusiveActivityCategory::kOrchestration :
                    sam::benchmark::ExclusiveActivityCategory::kCoreNumerical,
      sam::benchmark::ProfileSourceSite::kLapackFactorizationBackend);
  functions_.zgeqrf(m, n, a, lda, tau, work, lwork, info);
}

void LocalMathBackend::Ungqr(
    int *m, int *n, int *k, sam::Complex *a, int *lda, sam::Complex *tau,
    sam::Complex *work, int *lwork, int *info) const {
  sam::benchmark::ScopedExclusiveActivity arithmetic(
      sam::benchmark::ActivePerformanceProfileRecorder(),
      *lwork == -1 ? sam::benchmark::ExclusiveActivityCategory::kOrchestration :
                    sam::benchmark::ExclusiveActivityCategory::kCoreNumerical,
      sam::benchmark::ProfileSourceSite::kLapackFactorizationBackend);
  functions_.zungqr(m, n, k, a, lda, tau, work, lwork, info);
}

LocalMathBackend BuildLocalMathBackend(
    LocalMathBackendDescriptor descriptor,
    Complex128LapackFunctions functions) {
  switch (descriptor.kind) {
    case LocalMathBackendKind::kSystemLapack:
    case LocalMathBackendKind::kOpenBlas:
    case LocalMathBackendKind::kIntelMkl:
    case LocalMathBackendKind::kHuaweiKml:
    case LocalMathBackendKind::kCustom:
      break;
    default:
      throw LocalInputError("unknown local mathematical backend kind");
  }
  if (descriptor.name.empty() ||
      descriptor.integer_abi != LapackIntegerAbi::kLp64 ||
      descriptor.complex128_bytes != sizeof(sam::Complex) ||
      descriptor.complex128_alignment != alignof(sam::Complex) ||
      !descriptor.supports_thin_complex_svd ||
      !descriptor.supports_thin_complex_qr || functions.zgesvd == nullptr ||
      functions.zgeqrf == nullptr || functions.zungqr == nullptr) {
    throw LocalInputError(
        "local mathematical backend is incompatible with Complex128 LP64");
  }
  return LocalMathBackend(std::move(descriptor), functions);
}

LocalMathBackend BuildCompileTimeLocalMathBackend() {
#if (defined(SAM_LOCAL_MATH_BACKEND_SYSTEM) + \
     defined(SAM_LOCAL_MATH_BACKEND_OPENBLAS) + \
     defined(SAM_LOCAL_MATH_BACKEND_MKL) + \
     defined(SAM_LOCAL_MATH_BACKEND_KML) + \
     defined(SAM_LOCAL_MATH_BACKEND_CUSTOM)) > 1
#error "select exactly one SAM local mathematical backend"
#endif

  LocalMathBackendKind kind = LocalMathBackendKind::kSystemLapack;
  std::string name = "system-lapack";
#if defined(SAM_LOCAL_MATH_BACKEND_OPENBLAS)
  kind = LocalMathBackendKind::kOpenBlas;
  name = "openblas-lapack";
#elif defined(SAM_LOCAL_MATH_BACKEND_MKL)
  kind = LocalMathBackendKind::kIntelMkl;
  name = "intel-mkl-lp64";
#elif defined(SAM_LOCAL_MATH_BACKEND_KML)
  kind = LocalMathBackendKind::kHuaweiKml;
  name = "huawei-kml-lp64";
#elif defined(SAM_LOCAL_MATH_BACKEND_CUSTOM)
  kind = LocalMathBackendKind::kCustom;
  name = "custom-fortran-lapack-lp64";
#endif
  return BuildLocalMathBackend(
      {kind, std::move(name), LapackIntegerAbi::kLp64,
       sizeof(sam::Complex), alignof(sam::Complex), true, true},
      {&zgesvd_, &zgeqrf_, &zungqr_});
}

LapackExactFactorizationBackend::LapackExactFactorizationBackend()
    : LapackExactFactorizationBackend(BuildCompileTimeLocalMathBackend()) {}

LapackExactFactorizationBackend::LapackExactFactorizationBackend(
    LocalMathBackend backend)
    : backend_(std::move(backend)) {}

const LocalMathBackendDescriptor &
LapackExactFactorizationBackend::backend_descriptor() const noexcept {
  return backend_.descriptor();
}

ExactSvdResult LapackExactFactorizationBackend::Svd(
    const DenseMatrix &matrix) {
  int m = ToLapackInt(matrix.rows(), "SVD rows");
  int n = ToLapackInt(matrix.columns(), "SVD columns");
  const int rank = std::min(m, n);
  int lda = m;
  int ldu = m;
  int ldvt = rank;
  char jobu = 'S';
  char jobvt = 'S';
  std::vector<Complex> a = ToColumnMajor(matrix);
  std::vector<double> singular_values(static_cast<std::size_t>(rank));
  std::vector<Complex> u(CheckedMultiply(
      {matrix.rows(), static_cast<std::size_t>(rank)}));
  std::vector<Complex> vh(CheckedMultiply(
      {static_cast<std::size_t>(rank), matrix.columns()}));
  std::vector<double> rwork(
      CheckedMultiply({std::size_t{5}, static_cast<std::size_t>(rank)}));

  int info = 0;
  int lwork = -1;
  Complex query{};
  backend_.Gesvd(&jobu, &jobvt, &m, &n, a.data(), &lda,
                 singular_values.data(), u.data(), &ldu, vh.data(), &ldvt,
                 &query, &lwork, rwork.data(), &info);
  CheckInfo(info, "zgesvd workspace query");
  lwork = WorkspaceLength(query, "zgesvd");
  std::vector<Complex> work(static_cast<std::size_t>(lwork));
  a = ToColumnMajor(matrix);
  backend_.Gesvd(&jobu, &jobvt, &m, &n, a.data(), &lda,
                 singular_values.data(), u.data(), &ldu, vh.data(), &ldvt,
                 work.data(), &lwork, rwork.data(), &info);
  CheckInfo(info, "zgesvd");

  return ExactSvdResult(
      FromColumnMajor(matrix.rows(), static_cast<std::size_t>(rank), u,
                      matrix.rows()),
      std::move(singular_values),
      FromColumnMajor(static_cast<std::size_t>(rank), matrix.columns(), vh,
                      static_cast<std::size_t>(rank)));
}

ThinQrResult LapackExactFactorizationBackend::Qr(const DenseMatrix &matrix) {
  int m = ToLapackInt(matrix.rows(), "QR rows");
  int n = ToLapackInt(matrix.columns(), "QR columns");
  int lda = m;
  const int rank = std::min(m, n);
  std::vector<Complex> a = ToColumnMajor(matrix);
  std::vector<Complex> tau(static_cast<std::size_t>(rank));

  int info = 0;
  int lwork = -1;
  Complex query{};
  backend_.Geqrf(&m, &n, a.data(), &lda, tau.data(), &query, &lwork,
                 &info);
  CheckInfo(info, "zgeqrf workspace query");
  lwork = WorkspaceLength(query, "zgeqrf");
  std::vector<Complex> work(static_cast<std::size_t>(lwork));
  a = ToColumnMajor(matrix);
  backend_.Geqrf(&m, &n, a.data(), &lda, tau.data(), work.data(), &lwork,
                 &info);
  CheckInfo(info, "zgeqrf");

  DenseMatrix r = DenseMatrix::Zeros(static_cast<std::size_t>(rank),
                                     matrix.columns());
  for (int row = 0; row < rank; ++row) {
    for (int column = row; column < n; ++column) {
      r(static_cast<std::size_t>(row), static_cast<std::size_t>(column)) =
          a[static_cast<std::size_t>(column) * matrix.rows() +
            static_cast<std::size_t>(row)];
    }
  }

  int q_columns = rank;
  int reflector_count = rank;
  lwork = -1;
  query = Complex{};
  backend_.Ungqr(&m, &q_columns, &reflector_count, a.data(), &lda,
                 tau.data(), &query, &lwork, &info);
  CheckInfo(info, "zungqr workspace query");
  lwork = WorkspaceLength(query, "zungqr");
  work.assign(static_cast<std::size_t>(lwork), Complex{});
  backend_.Ungqr(&m, &q_columns, &reflector_count, a.data(), &lda,
                 tau.data(), work.data(), &lwork, &info);
  CheckInfo(info, "zungqr");

  return ThinQrResult(
      FromColumnMajor(matrix.rows(), static_cast<std::size_t>(rank), a,
                      matrix.rows()),
      std::move(r));
}

ThinLqResult LapackExactFactorizationBackend::Lq(const DenseMatrix &matrix) {
  ThinQrResult qr = Qr(Adjoint(matrix));
  return ThinLqResult(Adjoint(qr.r()), Adjoint(qr.q()));
}

std::size_t LapackExactFactorizationBackend::PeakWorkspaceBytes(
    ExactFactorizationMethod method, std::size_t rows,
    std::size_t columns) const {
  if (rows == 0 || columns == 0) {
    throw LocalInputError("factorization workspace shape must be nonzero");
  }
  const std::size_t rank = std::min(rows, columns);
  if (method == ExactFactorizationMethod::kDirectSvd) {
    return SvdCallPeak(backend_, rows, columns);
  }
  if (method == ExactFactorizationMethod::kQrCoreSvd) {
    if (rows < columns) {
      throw LocalInputError("QR-core workspace requires a tall matrix");
    }
    return CheckedAdd(
        {QrCallPeak(backend_, rows, columns),
         SvdCallPeak(backend_, rank, columns),
         ComplexMatrixBytes(rows, rank),
         ComplexMatrixBytes(rank, columns),
         ComplexMatrixBytes(rows, rank)});
  }
  if (method == ExactFactorizationMethod::kLqCoreSvd) {
    if (columns < rows) {
      throw LocalInputError("LQ-core workspace requires a wide matrix");
    }
    return CheckedAdd(
        {ComplexMatrixBytes(rows, columns),
         QrCallPeak(backend_, columns, rows),
         SvdCallPeak(backend_, rows, rank),
         ComplexMatrixBytes(rows, rank),
         ComplexMatrixBytes(rank, columns),
         ComplexMatrixBytes(rank, columns)});
  }
  throw InternalFault("unknown exact factorization workspace method");
}

std::size_t LapackExactFactorizationBackend::TemporaryWorkspaceBytes(
    const ExactFactorizationMethod method, const std::size_t rows,
    const std::size_t columns) const {
  if (rows == 0 || columns == 0) {
    throw LocalInputError("factorization workspace shape must be nonzero");
  }
  const std::size_t rank = std::min(rows, columns);
  if (method == ExactFactorizationMethod::kDirectSvd) {
    return SvdTemporaryPeak(backend_, rows, columns, false);
  }
  if (method == ExactFactorizationMethod::kQrCoreSvd) {
    if (rows < columns) {
      throw LocalInputError("QR-core workspace requires a tall matrix");
    }
    const QrAllocationBytes qr = QrAllocations(backend_, rows, columns);
    const std::size_t preconditioner = QrTemporaryPeak(qr);
    const std::size_t core_svd = CheckedAdd(
        {QrResultPayload(qr),
         SvdTemporaryPeak(backend_, rank, columns, true)});
    return std::max(preconditioner, core_svd);
  }
  if (method == ExactFactorizationMethod::kLqCoreSvd) {
    if (columns < rows) {
      throw LocalInputError("LQ-core workspace requires a wide matrix");
    }
    const std::size_t lq_payload = CheckedAdd(
        {ComplexMatrixBytes(rows, rank),
         ComplexMatrixBytes(rank, columns)});
    const QrAllocationBytes adjoint_qr =
        QrAllocations(backend_, columns, rows);
    const std::size_t lq_call = std::max(
        CheckedAdd({ComplexMatrixBytes(rows, columns),
                    QrTemporaryPeak(adjoint_qr)}),
        CheckedAdd({QrResultPayload(adjoint_qr), lq_payload}));
    const std::size_t core_svd = CheckedAdd(
        {lq_payload, SvdTemporaryPeak(backend_, rows, rank, true)});
    return std::max(lq_call, core_svd);
  }
  throw InternalFault("unknown exact factorization workspace method");
}

}  // namespace sam::local

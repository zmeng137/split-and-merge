#ifndef SAM_LOCAL_LOCAL_MATH_BACKEND_H_
#define SAM_LOCAL_LOCAL_MATH_BACKEND_H_

#include "contracts/sam_types.h"

#include <cstddef>
#include <string>

namespace sam::local {

/// Local Complex128 provider selected at build time or injected by a caller.
enum class LocalMathBackendKind {
  kSystemLapack,
  kOpenBlas,
  kIntelMkl,
  kHuaweiKml,
  kCustom,
};

/// Integer width used by the provider's Fortran-compatible LAPACK ABI.
enum class LapackIntegerAbi { kLp64, kIlp64 };

/// Immutable compatibility and capability declaration for one local provider.
struct LocalMathBackendDescriptor {
  LocalMathBackendKind kind;
  std::string name;
  LapackIntegerAbi integer_abi;
  std::size_t complex128_bytes;
  std::size_t complex128_alignment;
  bool supports_thin_complex_svd;
  bool supports_thin_complex_qr;
};

using ZgesvdFunction = void (*)(
    char *, char *, int *, int *, sam::Complex *, int *, double *,
    sam::Complex *, int *, sam::Complex *, int *, sam::Complex *, int *,
    double *, int *);
using ZgeqrfFunction = void (*)(int *, int *, sam::Complex *, int *,
                                sam::Complex *, sam::Complex *, int *, int *);
using ZungqrFunction = void (*)(int *, int *, int *, sam::Complex *, int *,
                                sam::Complex *, sam::Complex *, int *, int *);

/// Exact LP64 Fortran entry points required by the local factorization path.
struct Complex128LapackFunctions {
  ZgesvdFunction zgesvd;
  ZgeqrfFunction zgeqrf;
  ZungqrFunction zungqr;
};

/// Validated immutable local Complex128 LAPACK dispatch.
class LocalMathBackend {
 public:
  LocalMathBackend(const LocalMathBackend &) = default;
  LocalMathBackend &operator=(const LocalMathBackend &) = default;
  LocalMathBackend(LocalMathBackend &&) noexcept = default;
  LocalMathBackend &operator=(LocalMathBackend &&) noexcept = default;

  const LocalMathBackendDescriptor &descriptor() const noexcept;

  void Gesvd(char *jobu, char *jobvt, int *m, int *n, sam::Complex *a,
             int *lda, double *s, sam::Complex *u, int *ldu,
             sam::Complex *vt, int *ldvt, sam::Complex *work, int *lwork,
             double *rwork, int *info) const;
  void Geqrf(int *m, int *n, sam::Complex *a, int *lda,
             sam::Complex *tau, sam::Complex *work, int *lwork,
             int *info) const;
  void Ungqr(int *m, int *n, int *k, sam::Complex *a, int *lda,
             sam::Complex *tau, sam::Complex *work, int *lwork,
             int *info) const;

 private:
  LocalMathBackend(LocalMathBackendDescriptor descriptor,
                   Complex128LapackFunctions functions);
  friend LocalMathBackend BuildLocalMathBackend(
      LocalMathBackendDescriptor, Complex128LapackFunctions);

  LocalMathBackendDescriptor descriptor_;
  Complex128LapackFunctions functions_;
};

LocalMathBackend BuildLocalMathBackend(
    LocalMathBackendDescriptor descriptor,
    Complex128LapackFunctions functions);

/// Binds the compile-time selected descriptor to linked Fortran symbols.
LocalMathBackend BuildCompileTimeLocalMathBackend();

}  // namespace sam::local

#endif  // SAM_LOCAL_LOCAL_MATH_BACKEND_H_

#ifndef SAM_PLATFORM_ZN_SELECTIVE_LAPACK_H_
#define SAM_PLATFORM_ZN_SELECTIVE_LAPACK_H_

#include "platform/scalapack_block_cyclic_layout.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace sam::platform::selective_lapack {
using Z = ScalapackComplex128;
extern "C" {
void zgebrd_(const int*, const int*, Z*, const int*, double*, double*, Z*, Z*, Z*, const int*, int*);
void dlasq1_(const int*, double*, double*, double*, int*);
void dbdsvdx_(const char*, const char*, const char*, const int*, double*, double*, const double*,
              const double*, const int*, const int*, int*, double*, double*, const int*, double*, int*, int*);
void zunmbr_(const char*, const char*, const char*, const int*, const int*, const int*, const Z*,
             const int*, const Z*, Z*, const int*, Z*, const int*, int*);
}

// Keep the original <=1024 square policy. Rectangles may have a longer side,
// bounded by the existing singleton ZGESDD provider's independent 8192 limit.
// The short side bounds DBDSVDX's quadratic vectors/work; the caller also admits
// 128 bytes per matrix element before routing and ledgers every real allocation.
inline bool SupportedShape(std::size_t m, std::size_t n) noexcept {
  return m && n && std::min(m,n) <= 1024 && std::max(m,n) <= 8192;
}
static_assert(8192ULL*1024 < static_cast<unsigned long long>(std::numeric_limits<int>::max()),
              "bounded singleton matrix products must fit LAPACK LP64");

// All variable-length storage is supplied by the caller under its memory ledger.
struct WorkspaceSize {
  std::size_t complex_count = 0, real_count = 0, integer_count = 0;
  int lapack_length = 0;
};
inline WorkspaceSize RequiredWorkspace(int m, int n, int length) {
  if (m < 1 || n < 1 || !SupportedShape(m,n) || length < std::max(m,n)) return {};
  const std::size_t k = std::min(m,n);
  // DBDSVDX's internal split/zero paths can use column k+1, even when the
  // final result is narrower. Reserve the entire reference-driver buffer.
  const std::size_t complex_count = static_cast<std::size_t>(m)*n + 2*k + length;
  const std::size_t real_count = 2*k*(k+1) + 19*k + 1;
  const std::size_t integer_count = 12*k;
  if (complex_count > std::numeric_limits<std::size_t>::max()/sizeof(Z) ||
      real_count > std::numeric_limits<std::size_t>::max()/sizeof(double) ||
      integer_count > std::numeric_limits<std::size_t>::max()/sizeof(int)) return {};
  return {complex_count,real_count,integer_count,length};
}
inline WorkspaceSize Query(int m, int n, int keep) {
  if (m < 1 || n < 1 || !SupportedShape(m,n) || keep < 1 || keep > std::min(m,n)) return {};
  const int query = -1;
  int info = 0;
  double d{}, e{};
  Z a{}, tauq{}, taup{}, c{}, results[3]{};
  zgebrd_(&m,&n,&a,&m,&d,&e,&tauq,&taup,&results[0],&query,&info);
  if (info) return {};
  zunmbr_("Q","L","N",&m,&keep,&n,&a,&m,&tauq,&c,&m,&results[1],&query,&info);
  if (info) return {};
  zunmbr_("P","R","C",&keep,&n,&m,&a,&m,&taup,&c,&keep,&results[2],&query,&info);
  if (info) return {};
  int length = 0;
  for (auto result : results) {
    if (!std::isfinite(result.real) || result.real < 1 || std::floor(result.real) != result.real ||
        result.real > std::numeric_limits<int>::max()) return {};
    length = std::max(length,static_cast<int>(result.real));
  }
  return RequiredWorkspace(m,n,length);
}

// Returns a reason to retry ZGESDD on the untouched input, or nullptr on success.
// spectrum[k], U[m,keep], VH[keep,n] use compact column-major storage.
inline const char* Solve(int m, int n, int keep, const Z* input, int lda,
                         double* spectrum, Z* u, Z* vh, const WorkspaceSize& size,
                         Z* scratch, double* real, int* integers) {
  if (m < 1 || n < 1 || !SupportedShape(m,n) || keep < 1 || keep > std::min(m,n) ||
      lda < m || static_cast<std::size_t>(lda) >
          std::numeric_limits<std::size_t>::max()/sizeof(Z)/static_cast<std::size_t>(n) ||
      !input || !spectrum || !u || !vh || !scratch || !real || !integers)
    return "invalid-arguments";
  const auto required = RequiredWorkspace(m,n,size.lapack_length);
  if (!required.lapack_length || size.complex_count < required.complex_count ||
      size.real_count < required.real_count || size.integer_count < required.integer_count)
    return "workspace-size";
  const int k = std::min(m,n), ld = 2*k;
  Z* a = scratch;
  Z* tauq = a + static_cast<std::size_t>(m)*n;
  Z* taup = tauq+k;
  Z* work = taup+k;
  double* d = real;
  double* e = d+k;
  double* dcopy = e+k;
  double* ecopy = dcopy+k;
  double* prefix = ecopy+k;
  double* aux = prefix+k+1;
  double* vectors = aux+14*k;
  double magnitude = 0;
  for (int j=0; j<n; ++j) for (int i=0; i<m; ++i) {
    const auto value = input[i+static_cast<std::size_t>(j)*lda];
    if (!std::isfinite(value.real) || !std::isfinite(value.imag)) return "nonfinite-input";
    magnitude = std::max({magnitude,std::abs(value.real),std::abs(value.imag)});
  }
  if (magnitude == 0) return "zero-input";
  int exponent = 0;
  // Use exact powers of two for extreme scales; leave normal circuit input alone.
  if (magnitude < 1e-100 || magnitude > 1e100) std::frexp(magnitude,&exponent);
  for (int j=0; j<n; ++j) for (int i=0; i<m; ++i) {
    const auto v = input[i+static_cast<std::size_t>(j)*lda];
    if (exponent == 0) { a[i+j*m] = v; continue; }
    const Z scaled{std::scalbn(v.real,-exponent),std::scalbn(v.imag,-exponent)};
    if ((v.real != 0 && std::abs(scaled.real) < std::numeric_limits<double>::min()) ||
        (v.imag != 0 && std::abs(scaled.imag) < std::numeric_limits<double>::min())) return "scale-range";
    a[i+j*m] = scaled;
  }
  const int length = size.lapack_length;
  int info = 0;
  zgebrd_(&m,&n,a,&m,d,e,tauq,taup,work,&length,&info);
  if (info) return "zgebrd";
  e[k-1] = 0;
  std::copy_n(d,k,spectrum); std::copy_n(e,k,ecopy);
  dlasq1_(&k,spectrum,ecopy,aux,&info);
  if (info) return "dlasq1";
  for (int i=0; i<k; ++i)
    if (!std::isfinite(spectrum[i]) || spectrum[i]<0 || (i && spectrum[i]>spectrum[i-1]))
      return "full-spectrum";
  const double eps = std::numeric_limits<double>::epsilon();
  const double tolerance = 32*eps*std::max(m,n);
  if (spectrum[keep-1] <= tolerance*spectrum[0]) return "numerically-null-prefix";
  if (keep < k && spectrum[keep-1]-spectrum[keep] <= tolerance*spectrum[0])
    return "cluster-at-vector-prefix";
  const bool upper = m>=n;
  const char uplo = upper ? 'U' : 'L';
  const double unused = 0;
  const int first = 1;
  int found = 0;
  std::copy_n(d,k,dcopy); std::copy_n(e,k,ecopy);
  dbdsvdx_(&uplo,"V","I",&k,dcopy,ecopy,&unused,&unused,&first,&keep,&found,prefix,
           vectors,&ld,aux,integers,&info);
  if (info || found != keep) return "dbdsvdx";
  // Test both bidiagonal residuals and both Gram matrices before using the
  // independent dqds spectrum with these vectors. Scaling by sigma1 protects
  // the squared residual from underflow/overflow.
  std::fill_n(u,static_cast<std::size_t>(m)*keep,Z{});
  std::fill_n(vh,static_cast<std::size_t>(n)*keep,Z{});
  for (int j=0; j<keep; ++j) {
    const double* left = vectors+j*ld;
    const double* right = left+k;
    if (!(std::abs(prefix[j]-spectrum[j]) <= tolerance*spectrum[0])) return "prefix-spectrum";
    double res_l = 0, res_r = 0;
    for (int i=0; i<k; ++i) {
      const double off_l = upper ? (i+1<k ? e[i]*right[i+1] : 0) : (i ? e[i-1]*right[i-1] : 0);
      const double off_r = upper ? (i ? e[i-1]*left[i-1] : 0) : (i+1<k ? e[i]*left[i+1] : 0);
      const double a_l = (d[i]*right[i]+off_l-spectrum[j]*left[i])/spectrum[0];
      const double a_r = (d[i]*left[i]+off_r-spectrum[j]*right[i])/spectrum[0];
      res_l += a_l*a_l; res_r += a_r*a_r;
      u[i+j*m] = {left[i],0}; vh[j+i*keep] = {right[i],0};
    }
    if (!(res_l<=tolerance*tolerance && res_r<=tolerance*tolerance)) return "bidiagonal-residual";
    for (int prev=0; prev<=j; ++prev) {
      const double* other = vectors+prev*ld;
      double ul = 0, vr = 0;
      for (int i=0; i<k; ++i) { ul+=left[i]*other[i]; vr+=right[i]*other[k+i]; }
      const double expect = prev==j ? 1 : 0;
      if (!(std::abs(ul-expect)<=tolerance && std::abs(vr-expect)<=tolerance)) return "orthogonality";
    }
  }
  zunmbr_("Q","L","N",&m,&keep,&n,a,&m,tauq,u,&m,work,&length,&info);
  if (info) return "zunmbr-left";
  zunmbr_("P","R","C",&keep,&n,&m,a,&m,taup,vh,&keep,work,&length,&info);
  if (info) return "zunmbr-right";
  for (int i=0; i<m*keep; ++i)
    if (!std::isfinite(u[i].real)||!std::isfinite(u[i].imag)) return "left-nonfinite";
  for (int i=0; i<n*keep; ++i)
    if (!std::isfinite(vh[i].real)||!std::isfinite(vh[i].imag)) return "right-nonfinite";
  if (exponent) for (int i=0; i<k; ++i) {
    const double restored = std::scalbn(spectrum[i],exponent);
    if (!std::isfinite(restored) || (spectrum[i]>0 && restored==0)) return "spectrum-scale-range";
    spectrum[i] = restored;
  }
  return nullptr;
}
}  // namespace sam::platform::selective_lapack
#endif

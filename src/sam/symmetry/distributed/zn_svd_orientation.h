#ifndef SAM_PLATFORM_ZN_SVD_ORIENTATION_H_
#define SAM_PLATFORM_ZN_SVD_ORIENTATION_H_
#include "symmetry/distributed/zn_svd_row_cache_layout.h"
#include <limits>
#include <string>
#include <cmath>

namespace sam::platform::detail {
enum class ZnSvdOrientation { kNative, kAuto };
inline ZnSvdOrientation ParseZnSvdOrientation(const char* text) {
  if(!text||std::string(text)=="native")return ZnSvdOrientation::kNative;
  if(std::string(text)=="auto")return ZnSvdOrientation::kAuto;
  throw std::invalid_argument("SAM_ZN_SVD_ORIENTATION must be native or auto");
}
inline bool ZnUseAdjoint(std::size_t m,std::size_t n,ZnSvdOrientation policy) {
  if(policy!=ZnSvdOrientation::kNative&&policy!=ZnSvdOrientation::kAuto)
    throw std::invalid_argument("invalid Zn SVD orientation");
  // Strict n > 1.5*m, without multiplication overflow or floating-point rounding.
  return m&&n>m&&n-m>m/2&&policy==ZnSvdOrientation::kAuto;
}
inline double ZnConservativeTripletResidual(double original,double oriented){
  if(!std::isfinite(original)||!std::isfinite(oriented)||original<0||oriented<0)
    throw std::runtime_error("nonfinite or negative Zn triplet residual");
  return std::max(original,oriented);
}
inline std::size_t ZnMemoryAdd(std::size_t a,std::size_t b) {
  if(b>std::numeric_limits<std::size_t>::max()-a)throw std::overflow_error("Zn memory sum overflow");
  return a+b;
}
inline std::size_t ZnMemoryMul(std::size_t a,std::size_t b) {
  if(b&&a>std::numeric_limits<std::size_t>::max()/b)throw std::overflow_error("Zn memory product overflow");
  return a*b;
}
// Shared charged metadata bound, including the cache owner object. The
// implementation statically checks its object against this allowance.
inline constexpr std::size_t kZnRowCacheObjectBytes=1024;
inline std::size_t ZnRowCacheBytes(std::size_t m,std::size_t n,std::size_t width,
    std::size_t tile,std::array<std::size_t,2> grid,std::size_t slot,std::size_t safety=0) {
  if(!m||!n||!width||!tile||!grid[0]||!grid[1]||slot>=ZnMemoryMul(grid[0],grid[1]))
    throw std::invalid_argument("invalid Zn cache geometry");
  const auto rows=RowCacheLocalCount(m,tile,slot/grid[1],grid[0]);
  const auto cols=RowCacheLocalCount(width,tile,slot%grid[1],grid[1]);
  const auto a=ZnMemoryMul(rows,n),b=ZnMemoryMul(cols,n);
  if(a>std::size_t(INT_MAX)||b>std::size_t(INT_MAX))return std::numeric_limits<std::size_t>::max();
  const auto runs=n/tile+(n%tile!=0);
  const auto metadata=ZnMemoryAdd(kZnRowCacheObjectBytes,ZnMemoryAdd(
      ZnMemoryMul(runs,sizeof(RowCacheCopyRun)),
      ZnMemoryMul(ZnMemoryAdd(grid[0],grid[1]),sizeof(std::size_t)+2*sizeof(int))));
  return ZnMemoryAdd(ZnMemoryMul(ZnMemoryAdd(a,ZnMemoryMul(2,b)),16),ZnMemoryAdd(metadata,safety));
}
// Only the range phase overlaps the immutable row cache. At most two tall
// factors coexist: omega/y, q/z, or v/y. Consuming Q-only QR aliases its input;
// its TAU and provider work are queried and admitted separately. A and any
// reused Q are already charged, so including both factors is conservative.
template<class Local>
std::size_t ZnRangePhaseTemporaryElements(std::size_t m,std::size_t n,std::size_t w,Local local) {
  return ZnMemoryAdd(local(m,w),local(n,w));
}
// Conservative resident envelope for the whole partial attempt. Provider
// workspaces are still queried/admitted separately by the native kernels.
template<class Local>
std::size_t ZnPartialTemporaryElements(std::size_t m,std::size_t n,std::size_t w,Local local) {
  const auto random=ZnMemoryAdd(ZnMemoryMul(4,ZnMemoryAdd(local(m,w),
      ZnMemoryAdd(local(n,w),local(w,n)))),ZnMemoryMul(8,ZnMemoryMul(w,w)));
  const auto probes=ZnMemoryAdd(local(m,w),ZnMemoryAdd(local(n,32),
      ZnMemoryAdd(local(m,32),local(w,32))));
  return std::max(random,probes);
}
} // namespace sam::platform::detail
#endif

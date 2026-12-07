#ifndef SAM_PLATFORM_SCALAPACK_SVD_ROUTE_H_
#define SAM_PLATFORM_SCALAPACK_SVD_ROUTE_H_
#include <array>
#include <cstddef>
#include <limits>
namespace sam::platform {
enum class ScalapackSvdRoute { kDirect, kWideLq, kTallQr };
enum class NativeWideSvdRoute { kNativeLq, kAdjointQr };
// Opt-in only. Integer division keeps the 8:1 boundary overflow-safe.
inline constexpr std::size_t kWideAdjointQrMinimumAspect=8;
inline constexpr bool UseWideAdjointQr(std::size_t rows,std::size_t columns,
    NativeWideSvdRoute route) noexcept {
  return route==NativeWideSvdRoute::kAdjointQr&&rows&&
      columns/rows>=kWideAdjointQrMinimumAspect;
}
struct ScalapackSvdAspectRatio { std::size_t numerator, denominator; };
// One exact setting for BOTH runtime orientations and all memory/core bounds.
// 3/2 means strictly above 1.5; equality stays direct. Rebuild/replan on change.
inline constexpr ScalapackSvdAspectRatio kSvdAspectRatio{3, 2};
static_assert(kSvdAspectRatio.denominator > 0 &&
              kSvdAspectRatio.numerator >= kSvdAspectRatio.denominator,
              "SVD aspect ratio must be at least one");
static_assert(kSvdAspectRatio.denominator != 0 &&
              kSvdAspectRatio.numerator <=
                  std::numeric_limits<std::size_t>::max() / kSvdAspectRatio.denominator,
              "SVD ratio constants exceed exact remainder arithmetic capacity");

// floor(short_axis * ratio), saturated only when every representable long axis
// is direct. Quotient/remainder arithmetic avoids dimension-product overflow.
inline constexpr std::size_t SvdDirectLongAxisBound(std::size_t short_axis) noexcept {
  constexpr auto p=kSvdAspectRatio.numerator, q=kSvdAspectRatio.denominator;
  constexpr auto limit=std::numeric_limits<std::size_t>::max();
  const auto whole=short_axis/q, remainder=(short_axis%q)*p/q;
  if(whole>limit/p)return limit;
  const auto base=whole*p;
  return base>limit-remainder?limit:base+remainder;
}
// Largest short axis with long_axis / short_axis STRICTLY above the ratio:
// floor((long_axis*q - 1)/p), rearranged without forming long_axis*q.
inline constexpr std::size_t SvdOrthogonalShortAxisBound(std::size_t long_axis) noexcept {
  if(!long_axis)return 0;
  constexpr auto p=kSvdAspectRatio.numerator, q=kSvdAspectRatio.denominator;
  return ((long_axis-1)/p)*q+(((long_axis-1)%p)*q+(q-1))/p;
}
/// Dimension balancing only; no singular-value truncation occurs here.
inline ScalapackSvdRoute SelectScalapackSvdRoute(
    std::size_t rows, std::size_t columns) noexcept {
  if(!rows || !columns)return ScalapackSvdRoute::kDirect;
  if(rows>SvdDirectLongAxisBound(columns))return ScalapackSvdRoute::kTallQr;
  if(columns>SvdDirectLongAxisBound(rows))return ScalapackSvdRoute::kWideLq;
  return ScalapackSvdRoute::kDirect;
}
inline std::array<std::size_t, 2> ScalapackSvdCoreShape(
    std::array<std::size_t, 2> shape) noexcept {
  const auto route = SelectScalapackSvdRoute(shape[0], shape[1]);
  if (route == ScalapackSvdRoute::kWideLq) return {shape[0], shape[0]};
  if (route == ScalapackSvdRoute::kTallQr) return {shape[1], shape[1]};
  return shape;
}
}  // namespace sam::platform
#endif

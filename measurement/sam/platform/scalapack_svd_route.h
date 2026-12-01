#ifndef SAM_PLATFORM_SCALAPACK_SVD_ROUTE_H_
#define SAM_PLATFORM_SCALAPACK_SVD_ROUTE_H_
#include <array>
#include <cstddef>
namespace sam::platform {
enum class ScalapackSvdRoute { kDirect, kWideLq, kTallQr };
inline constexpr std::size_t kTallSvdAspectRatio = 4;
/// Dimension balancing only; no singular-value truncation occurs here.
inline ScalapackSvdRoute SelectScalapackSvdRoute(
    std::size_t rows, std::size_t columns) noexcept {
  if (rows < columns) return ScalapackSvdRoute::kWideLq;
  if (columns != 0 && rows != 0 &&
      (rows - 1) / columns >= kTallSvdAspectRatio)
    return ScalapackSvdRoute::kTallQr;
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

#ifndef SAM_PLATFORM_MEASUREMENT_PANEL_XOR_H_
#define SAM_PLATFORM_MEASUREMENT_PANEL_XOR_H_

#include <cstddef>

namespace sam::platform {
// An XOR on a power-of-two block-cyclic axis separates into an owner XOR
// and a local-index XOR. No per-value destinations or count exchange are
// needed. Other layouts retain the general redistribution path.
struct MeasurementPanelXor {
  std::size_t stride=0, tile=0, processes=0;
  static bool PowerOfTwo(std::size_t n) noexcept { return n && !(n & (n-1)); }
  bool enabled() const noexcept {
    return PowerOfTwo(stride) && PowerOfTwo(tile) && PowerOfTwo(processes);
  }
  // Caller supplies a physical flip below the admitted panel extent;
  // flip*stride is bounded by the already checked global matrix extent.
  std::size_t peer_mask(std::size_t flip) const noexcept {
    return (flip*stride/tile) % processes;
  }
  std::size_t local_mask(std::size_t flip) const noexcept {
    const auto mask=flip*stride;
    return (mask/tile/processes)*tile + mask%tile;
  }
};
}  // namespace sam::platform
#endif

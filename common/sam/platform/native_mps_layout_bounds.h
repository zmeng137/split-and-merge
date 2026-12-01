#ifndef SAM_PLATFORM_NATIVE_MPS_LAYOUT_BOUNDS_H_
#define SAM_PLATFORM_NATIVE_MPS_LAYOUT_BOUNDS_H_
#include "local/local_errors.h"
#include <algorithm>
#include <cstdint>

namespace sam::platform {
// Stored MPS layouts keep the left connector among row axes and the right
// connector among column axes. Basic, split factors, natural merges and the
// ring gate-window planner preserve that invariant. Temporary gate/merge
// factors have separate bounds; this is not a bound for arbitrary tensors.
// Axis order cannot change NUMROC. Enumerating physical-axis counts covers
// every stored cut without moving both connectors onto the same matrix axis.
template<class Include>
void ForEachNativeMpsMatrixBound(std::uint64_t left,std::uint64_t physical,
    std::uint64_t right,Include include) {
  if(!left||!right||!physical||(physical&(physical-1)))
    throw local::LocalInputError("invalid native MPS storage geometry");
  constexpr std::uint64_t limit=2147483647;
  for(std::uint64_t row_physical=1;;row_physical*=2) {
    const auto column_physical=physical/row_physical;
    if(row_physical<=limit&&column_physical<=limit) {
      // Actual connectors shrink independently. An illegal upper descriptor
      // must not hide a legal smaller-bond layout. Each product is <= LP64;
      // local block-cyclic extents grow monotonically for this fixed cut.
      include(row_physical*std::min(left,limit/row_physical),
          column_physical*std::min(right,limit/column_physical));
    }
    if(row_physical==physical)break; // Includes physical=1, avoids shift wrap.
  }
}
} // namespace sam::platform
#endif

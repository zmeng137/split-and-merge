#include "symmetry/zn_projected_core_limits.h"
#include <cassert>
#include <cstdio>
#include <limits>

int main() {
  using sam::local::ZnProjectedCoreShapeFits;
  using sam::local::ZnRangeShapeFits;
  constexpr std::size_t max = std::numeric_limits<std::size_t>::max();
  for (bool group : {false, true}) {
    assert(ZnProjectedCoreShapeFits(9831, 64, {8, 16}, group));
    assert(!ZnProjectedCoreShapeFits(max, 64, {8, 16}, group));
    assert(!ZnProjectedCoreShapeFits(0, 64, {8, 16}, group));
  }
  // Square ZGESDD JOBZ=S: 5*k*k + 7*k crosses signed LP64 here.
  assert(ZnProjectedCoreShapeFits(20723, 64, {2, 2}, false));
  assert(!ZnProjectedCoreShapeFits(20724, 64, {2, 2}, false));
  assert(!ZnProjectedCoreShapeFits(46341, 64, {8, 8}, false));
  // Group PZGESVD has distributed buffers and does not gather k*k.
  assert(ZnProjectedCoreShapeFits(46341, 64, {8, 8}, true));
  assert(!ZnProjectedCoreShapeFits(65536, 64, {1, 2}, true));
  assert(!ZnProjectedCoreShapeFits(9831, 65536, {2, 2}, true));
  assert(!ZnProjectedCoreShapeFits(4, 8, {2, 4}, true));
  assert(ZnRangeShapeFits(119808, 119809, 9831, 64, {8, 16}));
  assert(ZnRangeShapeFits(299638, 299664, 9831, 32, {35, 16}));
  assert(!ZnRangeShapeFits(119808, 8192, 9831, 64, {8, 16}));
  assert(!ZnRangeShapeFits(1000000, 1000000, 100000, 1, {1, 1}));
  assert(!ZnRangeShapeFits(119808, 119809, 9831, 65536, {8, 16}));
  assert(!ZnRangeShapeFits(max, 9831, 9831, 64, {1, 1}));
  assert(!ZnRangeShapeFits(9831, 9831, 9831, max, {1, 1}));
  assert(!ZnRangeShapeFits(9831, 9831, 9831, 64, {max, 2}));
  std::puts("SAM_PROJECTED_WIDTH_LIMITS PASS");
}

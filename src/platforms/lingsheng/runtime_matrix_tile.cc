#include "platforms/lingsheng/resource_plan.h"
#include "core/local_errors.h"
#include <algorithm>

namespace sam::lingsheng {
namespace {
using U64 = std::uint64_t;
void Require(bool condition, const char* message) {
  if (!condition) throw local::LocalInputError(message);
}
}  // namespace

std::uint64_t SelectRuntimeMatrixTile(const PlannedTask& task,
    std::uint64_t maximum_tile, std::uint64_t m, std::uint64_t n,
    std::uint64_t k, bool empty_tiles_qualified) {
  Require(m && n && maximum_tile && task.process_rows && task.process_cols,
          "invalid runtime matrix geometry");
  const U64 inner = k ? k : std::min(m, n);
  const U64 tile = std::min({maximum_tile, m / task.process_rows,
      n / task.process_cols, inner / task.process_rows, inner / task.process_cols});
  Require(tile || empty_tiles_qualified,
          "actual matrix or factors require unqualified empty tiles");
  if(tile>=maximum_tile)return maximum_tile;
  U64 selected=1;
  // A divisor of the frozen tile makes its padded block-cyclic extent an upper
  // bound at every smaller actual shape. Arbitrary smaller tiles do not.
  for(U64 divisor=1;divisor<=maximum_tile/divisor;++divisor) {
    if(maximum_tile%divisor)continue;
    const U64 other=maximum_tile/divisor;
    if(divisor<=tile)selected=std::max(selected,divisor);
    if(other<=tile)selected=std::max(selected,other);
  }
  return selected;
}

}  // namespace sam::lingsheng

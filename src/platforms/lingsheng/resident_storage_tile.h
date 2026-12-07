#ifndef SAM_LINGSHENG_RESIDENT_STORAGE_TILE_H_
#define SAM_LINGSHENG_RESIDENT_STORAGE_TILE_H_
#include "platforms/lingsheng/resource_plan.h"
#include "core/local_errors.h"
#include "linalg/memory_budget.h"
#include <algorithm>
#include <array>
#include <optional>
namespace sam::lingsheng {
inline std::uint64_t ResidentStorageTile(const ResidentStorageBinding& binding,
    std::uint64_t physical,std::uint64_t ranks) {
  const auto alignment=binding.physical_alignment;
  if(!physical || !ranks || !alignment || alignment>physical || physical%alignment)
    throw local::LocalInputError("invalid resident physical slab alignment");
  const auto minimum=1+(physical-1)/ranks;
  return local::CheckedMultiply({1+(minimum-1)/alignment,alignment});
}
// Canonical cyclic physical pieces. The permutation makes p=low+Pa*high
// coincide with row=a*Pa+low, column=high*R+b on a row-major GEMM grid.
struct ResidentOutputGeometry {
  std::uint64_t rows=1, cols=1, physical_tile=1;
  std::uint64_t Owner(std::uint64_t piece) const {
    return (piece%rows)*cols+(piece/rows)%cols;
  }
};
inline std::optional<ResidentOutputGeometry> BalancedResidentOutput(
    const ResidentStorageBinding& binding,std::uint64_t physical,std::uint64_t ranks) {
  const auto coarse=ResidentStorageTile(binding,physical,ranks);
  ResidentOutputGeometry best{1,ranks,coarse};
  auto maximum=coarse;
  const auto pa=binding.physical_alignment;
  for(std::uint64_t rows=2;rows<=std::min(pa,ranks);++rows) {
    if(pa%rows || ranks%rows) continue;
    const auto tile=pa/rows;
    if(1+(physical-1)/tile>4096) continue;
    const auto cols=ranks/rows;
    const auto high=physical/pa;
    const auto peak=local::CheckedMultiply({1+(high-1)/cols,tile});
    if(peak<maximum) { maximum=peak;best={rows,cols,tile}; }
  }
  if(1+(physical-1)/best.physical_tile>4096) return std::nullopt;
  return best;
}
inline std::array<std::size_t,2> RuntimeMatrixTiles(const PlannedTask& task) {
  return {task.matrix_row_tile?task.matrix_row_tile:task.tile,
          task.matrix_col_tile?task.matrix_col_tile:task.tile};
}
}  // namespace sam::lingsheng
#endif

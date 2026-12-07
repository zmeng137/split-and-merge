#ifndef SAM_LINGSHENG_FINAL_OWNER_GEMM_H_
#define SAM_LINGSHENG_FINAL_OWNER_GEMM_H_
#include "platforms/lingsheng/resource_plan.h"
#include "platforms/lingsheng/resident_storage_tile.h"
#include "core/local_errors.h"
#include "linalg/memory_budget.h"
#include <algorithm>
#include <array>
#include <optional>

namespace sam::lingsheng {
/** A real alternative GEMM geometry on the same complete compute group.
 * For p=p_low+left_physical*p_high, physical slabs are native column slabs
 * exactly when their width is divisible by left_physical. The final tensor
 * may require a local transpose, but no output value changes physical owner.
 * This candidate grants no backend authority: exact admission and a scoped
 * additional-grid numerical receipt are mandatory before staging operands.
 */
inline std::optional<PlannedTask> PlanFinalOwnerGemm(const ResourcePlan& plan,
    const PlannedTask& frozen,std::uint64_t storage,
    const std::vector<std::size_t>& left,const std::vector<std::size_t>& right,
    const char** reason=nullptr) {
  if(reason) *reason="selected";
  const auto reject=[&](const char* why)->std::optional<PlannedTask> {
    if(reason) *reason=why;
    return std::nullopt;
  };
  if(plan.request.resident.version!=1 || !plan.request.budget.empty_tiles_qualified ||
      left.size()!=3 || right.size()!=3 || frozen.ranks.empty() || left[2]!=right[0] ||
      !left[0] || !left[1] || !left[2] || !right[0] || !right[1] || !right[2])
    return reject("invalid-or-unqualified-input");
  const auto bound=std::find_if(plan.request.candidate_blocks.begin(),plan.request.candidate_blocks.end(),
      [storage](const auto& b){return b.id==storage;});
  const auto physical=local::CheckedMultiply({left[1],right[1]});
  if(bound==plan.request.candidate_blocks.end() || left[0]>bound->left ||
      physical!=bound->physical || right[2]>bound->right) return reject("storage-shape-mismatch");
  const auto binding=std::find_if(plan.request.resident.storage_bindings.begin(),
      plan.request.resident.storage_bindings.end(),[storage](const auto& b){return b.block_id==storage;});
  if(binding==plan.request.resident.storage_bindings.end()) return reject("missing-storage-binding");
  const auto owner=std::find_if(plan.resident_owners.begin(),plan.resident_owners.end(),
      [&](const auto& o){return o.id==binding->owner_id;});
  if(owner==plan.resident_owners.end() || owner->ranks!=frozen.ranks) return reject("owner-group-mismatch");
  ResidentOutputGeometry geometry{1,frozen.ranks.size(),
      ResidentStorageTile(*binding,physical,frozen.ranks.size())};
  if(plan.request.resident.balanced_outputs) {
    const auto balanced=BalancedResidentOutput(*binding,physical,frozen.ranks.size());
    if(!balanced) return reject("formal-piece-limit");
    geometry=*balanced;
  }
  const auto physical_tile=geometry.physical_tile;
  if((geometry.rows==1 && physical_tile%left[1]) ||
      (geometry.rows>1 && local::CheckedMultiply({physical_tile,geometry.rows})!=left[1]))
    return reject("unaligned-physical-slabs");
  const auto col_tile=geometry.rows==1 ?
      local::CheckedMultiply({physical_tile/left[1],right[2]}):right[2];
  const auto row_tile=geometry.rows==1 ? col_tile:physical_tile;
  if(!col_tile || std::max(row_tile,col_tile)>plan.request.budget.max_matrix_dimension)
    return reject("matrix-tile-limit");
  std::size_t begin=0,index=0;
  for(const auto& slice:plan.mps_slices) if(slice.candidate && slice.block_id==storage) {
    if(begin>=physical || slice.rank!=frozen.ranks[geometry.Owner(index)] ||
        slice.physical_begin!=begin || slice.physical_count!=std::min(physical_tile,physical-begin))
      return reject("declared-slices-mismatch");
    begin+=slice.physical_count; ++index;
  }
  if(begin!=physical) return reject("incomplete-declared-slices");
  if(frozen.process_rows==geometry.rows && frozen.process_cols==geometry.cols &&
      RuntimeMatrixTiles(frozen)==std::array<std::size_t,2>{row_tile,col_tile})
    return reject("already-native");
  // Native output placement can otherwise add more input traffic than it
  // removes when retained operands already match the frozen GEMM layout.
  // Count the exact frozen output shuffle from bounded owner intervals, then
  // require it to exceed ALL input elements, a source-layout-independent upper
  // bound on additional operand redistribution. This guards payload bytes,
  // not GEMM's internal collectives or elapsed time.
  const auto frozen_tiles=RuntimeMatrixTiles(frozen);
  if(!frozen_tiles[0] || !frozen_tiles[1] || !frozen.process_rows || !frozen.process_cols ||
      frozen.ranks.size()%frozen.process_rows ||
      frozen.ranks.size()/frozen.process_rows!=frozen.process_cols) return reject("invalid-frozen-grid");
  const auto m=local::CheckedMultiply({left[0],left[1]});
  const auto n=local::CheckedMultiply({right[1],right[2]});
  const auto prefix=[](std::size_t end,std::size_t block,std::size_t parts,std::size_t rank) {
    const auto blocks=end/block,tail=blocks%parts;
    return (blocks/parts)*block + (rank<tail ? block : rank==tail ? end%block : 0);
  };
  std::size_t preserved=0;
  for(std::size_t piece=0,start=0;start<physical;++piece,start+=physical_tile) {
    const auto rank=geometry.Owner(piece);
    const auto row_rank=rank/frozen.process_cols,col_rank=rank%frozen.process_cols;
    std::size_t rows=0;
    if(geometry.rows==1) rows=prefix(m,frozen_tiles[0],frozen.process_rows,row_rank);
    else for(std::size_t bond=0;bond<left[0];++bond) {
      const auto row_begin=bond*left[1]+start%left[1];
      rows+=prefix(row_begin+physical_tile,frozen_tiles[0],frozen.process_rows,row_rank)-
            prefix(row_begin,frozen_tiles[0],frozen.process_rows,row_rank);
    }
    const auto column_begin=(start/left[1])*right[2];
    const auto width=geometry.rows==1 ? std::min(physical_tile,physical-start)/left[1]*right[2]:right[2];
    const auto columns=prefix(column_begin+width,frozen_tiles[1],frozen.process_cols,col_rank)-
        prefix(column_begin,frozen_tiles[1],frozen.process_cols,col_rank);
    preserved=local::CheckedAdd({preserved,local::CheckedMultiply({rows,columns})});
  }
  const auto avoided=local::CheckedMultiply({m,n})-preserved;
  // Division compares k*(m+n) < avoided without overflowing an input product
  // for a candidate that must fall back anyway.
  if(!avoided || left[2]>(avoided-1)/m) return reject("payload-cost-guard");
  const auto left_elements=m*left[2];
  if(left[2]>(avoided-left_elements-1)/n) return reject("payload-cost-guard");
  auto actual=frozen;
  actual.process_rows=geometry.rows;actual.process_cols=geometry.cols;
  actual.tile=col_tile;
  actual.matrix_row_tile=row_tile;actual.matrix_col_tile=col_tile;
  actual.empty_tiles=std::min(m,left[2])<=local::CheckedMultiply({row_tile,geometry.rows-1}) ||
      std::min(n,left[2])<=local::CheckedMultiply({col_tile,geometry.cols-1});
  return actual;
}
}  // namespace sam::lingsheng
#endif

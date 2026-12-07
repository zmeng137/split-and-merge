#ifndef SAM_PLATFORM_ZN_SVD_ROW_CACHE_LAYOUT_H_
#define SAM_PLATFORM_ZN_SVD_ROW_CACHE_LAYOUT_H_
#include <array>
#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>
namespace sam::platform::detail {
inline std::size_t RowCacheLocalCount(std::size_t n,std::size_t tile,std::size_t process,std::size_t processes){
  if(!tile||!processes||process>=processes)throw std::invalid_argument("invalid row cache block-cyclic coordinate");
  const auto blocks=n/tile;
  return blocks/processes*tile+(process<blocks%processes?tile:0)+(process==blocks%processes?n%tile:0);
}
struct RowCacheKSource {std::size_t process_row,local_row;};
inline std::vector<RowCacheKSource> BuildRowCacheKMap(std::size_t k,std::size_t tile,std::array<std::size_t,2> grid){
  if(!k||!tile||!grid[0]||!grid[1]||k>std::size_t(INT_MAX))throw std::invalid_argument("invalid row cache K map");
  std::vector<RowCacheKSource> out;out.reserve(k);
  for(std::size_t pc=0;pc<grid[1];++pc){const auto count=RowCacheLocalCount(k,tile,pc,grid[1]);
    for(std::size_t i=0;i<count;++i){const auto global=(i/tile*grid[1]+pc)*tile+i%tile;
      out.push_back({global/tile%grid[0],global/tile/grid[0]*tile+global%tile});}
  }
  return out;
}
struct RowCacheGatherPlan {std::vector<int> counts,displacements;std::size_t total=0;};
struct RowCacheCopyRun {std::size_t cached_row,process_row,local_row,count;};
struct RowCachePackingPlan {std::size_t inner=0;std::vector<RowCacheCopyRun> runs;};
// Build directly from tiles: no temporary per-element K map. A run only
// contains immutable K coordinates; changing B width recomputes its offsets.
inline RowCachePackingPlan BuildRowCachePackingPlan(std::size_t k,std::size_t tile,
    std::array<std::size_t,2> grid){
  if(!k||!tile||!grid[0]||!grid[1]||k>std::size_t(INT_MAX))throw std::invalid_argument("invalid row cache packing plan");
  RowCachePackingPlan out;out.inner=k;out.runs.reserve(k/tile+(k%tile!=0));
  std::size_t cached=0;
  for(std::size_t pc=0;pc<grid[1];++pc){
    const auto extent=RowCacheLocalCount(k,tile,pc,grid[1]);
    for(std::size_t i=0;i<extent;){
      const auto global=(i/tile*grid[1]+pc)*tile+i%tile;
      const auto length=std::min(tile-i%tile,extent-i);
      RowCacheCopyRun next{cached,global/tile%grid[0],global/tile/grid[0]*tile+global%tile,length};
      if(!out.runs.empty()&&out.runs.back().process_row==next.process_row&&
          out.runs.back().cached_row+out.runs.back().count==next.cached_row&&
          out.runs.back().local_row+out.runs.back().count==next.local_row)out.runs.back().count+=length;
      else out.runs.push_back(next);
      cached+=length;i+=length;
    }
  }
  return out;
}
inline RowCacheGatherPlan BuildRowCacheGatherPlan(const std::vector<std::size_t>& extents,std::size_t multiplier){
  RowCacheGatherPlan out;out.counts.reserve(extents.size());out.displacements.reserve(extents.size());
  for(const auto n:extents){
    if(n&&multiplier>std::size_t(INT_MAX)/n)throw std::overflow_error("row cache MPI complex-element count overflow");
    const auto count=n*multiplier;
    if(count>std::size_t(INT_MAX)-out.total)throw std::overflow_error("row cache MPI complex-element displacement overflow");
    out.displacements.push_back(static_cast<int>(out.total));out.counts.push_back(static_cast<int>(count));out.total+=count;
  }
  return out;
}
// Process column zero has the largest block-cyclic width. Checking it gives
// all ranks the same decision even when only one column would overflow.
inline bool RowCacheAdjointCountFits(std::size_t k,std::size_t width,std::size_t tile,std::size_t process_columns){
  const auto max_columns=RowCacheLocalCount(width,tile,0,process_columns);
  return !max_columns||k<=std::size_t(INT_MAX)/2/max_columns;
}
// Forward gather segments and adjoint reduction segments share the same
// immutable mapping. memcpy preserves values and moves a whole contiguous
// run instead of recomputing a destination for every complex element.
template<class Value>
void PackRowCacheForward(const Value* gathered,Value* packed,const RowCachePackingPlan& packing,
    const std::vector<std::size_t>& rows,const RowCacheGatherPlan& plan,std::size_t columns){
  static_assert(std::is_trivially_copyable_v<Value>);
  for(std::size_t j=0;j<columns;++j)for(const auto& run:packing.runs){
    std::memcpy(packed+j*packing.inner+run.cached_row,
        gathered+std::size_t(plan.displacements[run.process_row])+j*rows[run.process_row]+run.local_row,
        run.count*sizeof(Value));
  }
}
template<class Value>
void PackRowCacheAdjoint(const Value* partial,Value* packed,const RowCachePackingPlan& packing,
    const std::vector<std::size_t>& rows,const RowCacheGatherPlan& plan,std::size_t columns){
  static_assert(std::is_trivially_copyable_v<Value>);
  for(std::size_t j=0;j<columns;++j)for(const auto& run:packing.runs){
    std::memcpy(packed+std::size_t(plan.displacements[run.process_row])+j*rows[run.process_row]+run.local_row,
        partial+j*packing.inner+run.cached_row,run.count*sizeof(Value));
  }
}
} // namespace sam::platform::detail
#endif

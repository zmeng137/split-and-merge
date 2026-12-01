#ifndef SAM_PLATFORM_ZN_SPLIT_COORDINATES_H_
#define SAM_PLATFORM_ZN_SPLIT_COORDINATES_H_
#include "symmetry/zn_tensor_layout.h"
#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace sam::platform::detail {
struct ZnSplitCoordinate {
  std::size_t left_charge,physical_charge,row,column,lambda_index;
};
// Pure structural mapping, independent of source process grid and symmetry N.
inline ZnSplitCoordinate ZnSplitFactorCoordinate(const symmetry::ZnTwoColumnLayout& layout,
    std::size_t q,std::size_t kept,bool right,std::size_t row,std::size_t column){
  const auto& s=layout.sector(q);
  if(!kept||kept>std::min(s.rows,s.columns)||
      row>=(right?kept:s.rows)||column>=(right?s.columns:kept))
    throw std::invalid_argument("split factor coordinate outside retained sector");
  if(!right){
    for(const auto& f:s.row_fusions)if(row>=f.offset&&row-f.offset<f.size)
      return {f.left_charge,f.physical_charge,row-f.offset,column,column};
  }else{
    for(const auto& f:s.column_fusions)if(column>=f.offset&&column-f.offset<f.size){
      const auto physical=(column-f.offset)%f.physical_size;
      if(physical>(std::numeric_limits<std::size_t>::max()-row)/kept)
        throw std::overflow_error("split factor row overflow");
      return {q,f.physical_charge,row+kept*physical,(column-f.offset)/f.physical_size,row};
    }
  }
  throw std::invalid_argument("split factor coordinate outside fusion");
}
struct ZnSplitAddress {std::size_t rank,offset;};
inline std::size_t ZnSplitLocalElements(std::array<std::size_t,2> shape,
    std::size_t tile,std::array<std::size_t,2> grid,std::size_t slot){
  using S=std::size_t;constexpr S maximum=std::numeric_limits<S>::max();
  if(!tile||!grid[0]||!grid[1])throw std::invalid_argument("invalid split load grid");
  if(grid[0]>maximum/grid[1])throw std::overflow_error("split load grid overflow");
  if(slot>=grid[0]*grid[1])throw std::invalid_argument("split load slot outside grid");
  const auto extent=[&](S size,S processes,S process){const S blocks=size/tile;
    return blocks/processes*tile+(process<blocks%processes?tile:0)+(process==blocks%processes?size%tile:0);};
  const S rows=extent(shape[0],grid[0],slot/grid[1]),columns=extent(shape[1],grid[1],slot%grid[1]);
  if(rows&&columns>maximum/rows)throw std::overflow_error("split local elements overflow");
  return rows*columns;
}
inline ZnSplitAddress ZnSplitBlockAddress(std::size_t rows,std::size_t row,
    std::size_t column,std::size_t tile,std::array<std::size_t,2> grid){
  using S=std::size_t;constexpr S maximum=std::numeric_limits<S>::max();
  if(!rows||row>=rows||!tile||!grid[0]||!grid[1])
    throw std::invalid_argument("invalid split block layout");
  if(tile>maximum/grid[0]||tile>maximum/grid[1]||grid[0]>maximum/grid[1])
    throw std::overflow_error("split block stride overflow");
  const S pr=row/tile%grid[0],pc=column/tile%grid[1];
  const S blocks=rows/tile;
  const S local_rows=blocks/grid[0]*tile+(pr<blocks%grid[0]?tile:0)+
      (pr==blocks%grid[0]?rows%tile:0);
  const S lr=row/(tile*grid[0])*tile+row%tile;
  const S lc=column/(tile*grid[1])*tile+column%tile;
  if(lc>(maximum-lr)/local_rows)throw std::overflow_error("split block offset overflow");
  return {pr*grid[1]+pc,lr+local_rows*lc};
}
}  // namespace sam::platform::detail
#endif

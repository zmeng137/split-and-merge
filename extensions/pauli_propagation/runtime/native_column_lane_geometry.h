#ifndef SAM_MPO_MEASUREMENT_NATIVE_COLUMN_LANE_GEOMETRY_H_
#define SAM_MPO_MEASUREMENT_NATIVE_COLUMN_LANE_GEOMETRY_H_
#include "native_panel_geometry.h"
#include <array>

namespace sam::mpo_measurement::lane_geometry {
using S=std::size_t;
inline S ParentOwner(S group,S row,S column,S tile,const std::array<S,2>& grid) {
  if(!tile||!grid[0]||!grid[1])throw std::invalid_argument("lane ownership has an empty grid or tile");
  return panel::Add(panel::Multiply(group,panel::Multiply(grid[0],grid[1])),
                    panel::Add(panel::Multiply(row/tile%grid[0],grid[1]),column/tile%grid[1]));
}
inline S LocalOffset(S row,S column,S tile,const std::array<S,2>& grid,S leading) {
  if(!tile||!grid[0]||!grid[1]||!leading)throw std::invalid_argument("lane local layout has an empty extent");
  const S local_row=panel::Add(panel::Multiply(row/panel::Multiply(tile,grid[0]),tile),row%tile);
  const S local_column=panel::Add(panel::Multiply(column/panel::Multiply(tile,grid[1]),tile),column%tile);
  if(local_row>=leading)throw std::invalid_argument("lane local row exceeds leading dimension");
  return panel::Add(local_row,panel::Multiply(leading,local_column));
}
} // namespace sam::mpo_measurement::lane_geometry
#endif

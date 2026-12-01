#ifndef SAM_DISTRIBUTED_PERSISTENT_MATRIX_COMPATIBILITY_H_
#define SAM_DISTRIBUTED_PERSISTENT_MATRIX_COMPATIBILITY_H_
#include "distributed/matrix_view_plan.h"
#include <limits>
#include <vector>

namespace sam::distributed {
namespace matrix_compatibility_detail {
// Expand each physical range in significance order. Unit bond axes carry no
// data and can be omitted. The token stream describes the global row-major
// sequence independently of where the row/column boundary is placed.
inline std::vector<std::size_t> LinearAxes(const MatrixViewPlanV1& view) {
  std::vector<std::size_t> axes;
  axes.reserve(view.local_site_to_physical_bit().size()+2);
  const auto shape=view.source_tensor_shape().extents();
  auto append=[&](const auto& components) {
    for(const auto& c:components) {
      if(c.kind==MatrixIndexComponentKind::kLeftBond) {
        if(shape[0]!=1) axes.push_back(0);
      } else if(c.kind==MatrixIndexComponentKind::kRightBond) {
        if(shape[2]!=1) axes.push_back(1);
      } else {
        for(std::size_t i=c.physical_bit_count;i>0;--i)
          axes.push_back(2+c.physical_bit_begin+i-1);
      }
    }
  };
  append(view.row_components()); append(view.column_components());
  return axes;
}
}

// Proves identical compact row-major element sequences at corresponding grid
// positions, using O(number of tensor axes) metadata only. Rank labels and
// communicator authority are deliberately not compared: callers MUST separately
// prove the same physical owner for each grid position before moving a lease.
inline bool SamePersistentMatrixLocalPacking(const MatrixViewPlanV1& a,
                                            const MatrixViewPlanV1& b) {
  if(a.source_identity_fingerprint()!=b.source_identity_fingerprint() ||
     a.source_generation()!=b.source_generation() ||
     a.source_tensor_shape().extents()!=b.source_tensor_shape().extents() ||
     a.source_tensor_shape().scalar_type()!=b.source_tensor_shape().scalar_type() ||
     a.local_site_to_physical_bit()!=b.local_site_to_physical_bit() ||
     a.process_grid()!=b.process_grid() ||
     matrix_compatibility_detail::LinearAxes(a)!=matrix_compatibility_detail::LinearAxes(b))
    return false;
  const auto grid=a.process_grid();
  const auto ta=a.matrix_tile_shape(),tb=b.matrix_tile_shape();
  const auto sa=a.global_matrix_shape(),sb=b.global_matrix_shape();
  if(grid[0]==1 && grid[1]==1) return true;
  if(sa==sb && ta==tb) return true;
  if(grid[0]==1 && ta[1]==tb[1]) {
    if(sa[1]==sb[1]) return true;
    if(ta[1]>std::numeric_limits<std::size_t>::max()/grid[1]) return false;
    const auto cycle=ta[1]*grid[1];
    // col-owner(flat) = floor(flat/tile_col) mod process_cols whenever
    // each matrix row contains a whole number of column-owner cycles.
    return sa[1]%cycle==0 && sb[1]%cycle==0;
  }
  if(grid[1]==1) {
    if(sa[1]>std::numeric_limits<std::size_t>::max()/ta[0] ||
       sb[1]>std::numeric_limits<std::size_t>::max()/tb[0]) return false;
    // row-owner(flat) = floor(flat/(columns*tile_rows)) mod process_rows.
    return sa[1]*ta[0]==sb[1]*tb[0];
  }
  return false;
}
}
#endif

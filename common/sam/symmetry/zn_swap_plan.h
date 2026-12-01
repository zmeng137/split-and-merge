#ifndef SAM_SYMMETRY_ZN_SWAP_PLAN_H_
#define SAM_SYMMETRY_ZN_SWAP_PLAN_H_

#include "distributed/swap_program.h"
#include <cstddef>
#include <string>
#include <vector>

namespace sam::symmetry {

// Public column labels are one-based. first_column == second_column denotes
// one full vertical circle; otherwise this is the full horizontal row orbit.
// The operation at which this group is listed is the exact closure/emit point.
struct ZnClosedZZGroup {
  std::size_t first_column{}, second_column{};
  double angle{};
  std::vector<std::size_t> source_operations;
  std::size_t source_edge_count{};
};

struct ZnSwapExecutionPlan {
  std::string program_fingerprint;
  // One entry per ORIGINAL SAM operation. No factorization or routing operation
  // is removed or reordered. Only diagonal ZZ terms may wait for orbit closure.
  std::vector<std::vector<ZnClosedZZGroup>> closed_zz;
  std::size_t closed_zz_group_count{}, vertical_group_count{}, horizontal_group_count{};
  std::size_t original_zz_operation_count{}, original_zz_edge_count{};
  std::size_t max_live_block_columns{};
};

// Fixed singleton schedules can use the specialized two-column merge path.
// Automatic pairs and explicit grouped P/Q use the grouped representation.
inline bool ZnSwapUsesGroupedColumns(const torus::TorusIsingSpec& spec){
  if(spec.automatic_route)return true;
  for(const auto& partition:spec.partitions)
    for(const auto& block:partition.columns)
      if(block.size()>1)return true;
  return false;
}

// Authenticates against the actual SAM compiler, then enforces the bounded
// runtime scope: uniform_ry, 3 <= rows <= 10, explicit P/Q or automatic pairs.
// Grouped routing supports stable widths up to two and live widths up to three.
// Every ZZ edge must be a vertical
// nearest-neighbor edge or same-row horizontal nearest-neighbor edge on the
// physical torus. Pending contributions must be empty at QR/LQ/SVD, RX,
// measurement, initialization and program end. A completed gate group must fit
// inside one current live physical block. Rejects unsupported schedules instead
// of substituting a route or projecting an incomplete gate group.
ZnSwapExecutionPlan BuildZnSwapExecutionPlan(const distributed::SwapProgram&);

}  // namespace sam::symmetry
#endif

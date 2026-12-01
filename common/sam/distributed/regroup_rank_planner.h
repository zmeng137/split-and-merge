#ifndef SAM_DISTRIBUTED_REGROUP_RANK_PLANNER_H_
#define SAM_DISTRIBUTED_REGROUP_RANK_PLANNER_H_

#include "contracts/sam_types.h"

#include <array>
#include <cstddef>
#include <vector>

namespace sam::distributed {

/// Deterministic block-cyclic layout selected for one regroup split SVD.
struct RegroupRankLayout final {
  std::array<std::size_t, 2> process_grid;
  std::array<std::size_t, 2> tile_shape;
  std::vector<std::size_t> work_elements_per_rank;
  std::size_t active_ranks;
  std::size_t maximum_work_elements;
};

/// Selects the lowest-peak ordered factor grid for one matrix shape.
///
/// The score accounts for rank-local input, full U, and full V^H elements.
/// Ties prefer more active ranks, lower load range, and a grid aspect ratio
/// closer to the matrix.
RegroupRankLayout PlanRegroupRankLayout(
    std::array<std::size_t, 2> matrix_shape, std::size_t world_size);

/// Packs a row-major global matrix into compact block-cyclic rank payloads.
/// Every global element is visited exactly once.
std::vector<std::vector<sam::Complex>> PackRegroupMatrixByRank(
    const std::vector<sam::Complex> &row_major_values,
    std::array<std::size_t, 2> matrix_shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order);

/// Assigns complete targets by deterministic longest-processing-time first.
std::vector<std::size_t> PlanBalancedRegroupOwners(
    const std::vector<std::size_t> &target_weights,
    std::size_t world_size);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_REGROUP_RANK_PLANNER_H_

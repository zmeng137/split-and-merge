#include "distributed/regroup_rank_planner.h"

#include "distributed/distributed_svd_backend.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

namespace sam::distributed {
namespace {

std::array<std::size_t, 2> SquareTile(
    const std::array<std::size_t, 2> shape,
    const std::array<std::size_t, 2> grid) {
  const auto axis_tile = [](const std::size_t extent,
                            const std::size_t processes) {
    const std::size_t balanced = 1 + (extent - 1) / processes;
    return std::max<std::size_t>(1, std::min<std::size_t>(32, balanced));
  };
  const std::size_t square =
      std::min(axis_tile(shape[0], grid[0]),
               axis_tile(shape[1], grid[1]));
  return {square, square};
}

struct Candidate final {
  RegroupRankLayout layout;
  std::size_t load_range;
  long double aspect_mismatch;
};

bool Better(const Candidate &left, const Candidate &right) {
  if (left.layout.maximum_work_elements !=
      right.layout.maximum_work_elements) {
    return left.layout.maximum_work_elements <
           right.layout.maximum_work_elements;
  }
  if (left.layout.active_ranks != right.layout.active_ranks) {
    return left.layout.active_ranks > right.layout.active_ranks;
  }
  if (left.load_range != right.load_range) {
    return left.load_range < right.load_range;
  }
  if (left.aspect_mismatch != right.aspect_mismatch) {
    return left.aspect_mismatch < right.aspect_mismatch;
  }
  return left.layout.process_grid < right.layout.process_grid;
}

Candidate BuildCandidate(const std::array<std::size_t, 2> shape,
                         const std::array<std::size_t, 2> grid,
                         const std::size_t world_size) {
  const auto tile = SquareTile(shape, grid);
  std::vector<std::size_t> rank_order(world_size);
  std::iota(rank_order.begin(), rank_order.end(), std::size_t{0});
  const std::size_t full_rank = std::min(shape[0], shape[1]);
  std::vector<std::size_t> work(world_size);
  for (std::size_t rank = 0; rank < world_size; ++rank) {
    work[rank] = sam::local::CheckedAdd(
        {BlockCyclicLocalElementCount(shape, grid, tile, rank_order, rank),
         BlockCyclicLocalElementCount({shape[0], full_rank}, grid, tile,
                                      rank_order, rank),
         BlockCyclicLocalElementCount({full_rank, shape[1]}, grid, tile,
                                      rank_order, rank)});
  }
  const auto bounds = std::minmax_element(work.begin(), work.end());
  const std::size_t active = static_cast<std::size_t>(
      std::count_if(work.begin(), work.end(),
                    [](const std::size_t value) { return value != 0; }));
  const long double matrix_aspect =
      static_cast<long double>(shape[0]) / static_cast<long double>(shape[1]);
  const long double grid_aspect =
      static_cast<long double>(grid[0]) / static_cast<long double>(grid[1]);
  return {{grid, tile, std::move(work), active, *bounds.second},
          *bounds.second - *bounds.first,
          std::abs(std::log(matrix_aspect / grid_aspect))};
}

}  // namespace

RegroupRankLayout PlanRegroupRankLayout(
    const std::array<std::size_t, 2> matrix_shape,
    const std::size_t world_size) {
  if (matrix_shape[0] == 0 || matrix_shape[1] == 0 || world_size == 0) {
    throw sam::local::LocalInputError(
        "regroup rank planning requires positive shape and world size");
  }
  Candidate best = BuildCandidate(matrix_shape, {1, world_size}, world_size);
  for (std::size_t rows = 2; rows <= world_size; ++rows) {
    if (world_size % rows != 0) continue;
    Candidate candidate =
        BuildCandidate(matrix_shape, {rows, world_size / rows}, world_size);
    if (Better(candidate, best)) best = std::move(candidate);
  }
  return std::move(best.layout);
}

std::vector<std::vector<sam::Complex>> PackRegroupMatrixByRank(
    const std::vector<sam::Complex> &row_major_values,
    const std::array<std::size_t, 2> matrix_shape,
    const std::array<std::size_t, 2> process_grid,
    const std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order) {
  const std::size_t expected =
      sam::local::CheckedMultiply({matrix_shape[0], matrix_shape[1]});
  if (matrix_shape[0] == 0 || matrix_shape[1] == 0 ||
      row_major_values.size() != expected) {
    throw sam::local::LocalInputError(
        "regroup matrix payload does not match its shape");
  }
  std::vector<std::vector<sam::Complex>> shards(rank_order.size());
  for (const std::size_t rank : rank_order) {
    shards.at(rank).resize(BlockCyclicLocalElementCount(
        matrix_shape, process_grid, tile_shape, rank_order, rank));
  }
  for (std::size_t row = 0; row < matrix_shape[0]; ++row) {
    for (std::size_t column = 0; column < matrix_shape[1]; ++column) {
      const auto location = LocateBlockCyclicElement(
          matrix_shape, process_grid, tile_shape, rank_order, row, column);
      shards.at(location.logical_rank).at(location.local_element_offset) =
          row_major_values.at(row * matrix_shape[1] + column);
    }
  }
  return shards;
}

std::vector<std::size_t> PlanBalancedRegroupOwners(
    const std::vector<std::size_t> &target_weights,
    const std::size_t world_size) {
  if (target_weights.empty() || world_size == 0 ||
      std::any_of(target_weights.begin(), target_weights.end(),
                  [](const std::size_t value) { return value == 0; })) {
    throw sam::local::LocalInputError(
        "regroup owner planning requires positive weights and world size");
  }
  std::vector<std::size_t> order(target_weights.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(order.begin(), order.end(),
                   [&](const std::size_t left, const std::size_t right) {
                     return target_weights[left] > target_weights[right];
                   });
  std::vector<std::size_t> owners(target_weights.size());
  std::vector<std::size_t> loads(world_size);
  for (const std::size_t target : order) {
    const auto found = std::min_element(loads.begin(), loads.end());
    const std::size_t owner =
        static_cast<std::size_t>(found - loads.begin());
    owners[target] = owner;
    loads[owner] =
        sam::local::CheckedAdd({loads[owner], target_weights[target]});
  }
  return owners;
}

}  // namespace sam::distributed

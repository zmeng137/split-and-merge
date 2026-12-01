#include "distributed/block_cyclic_matrix_layout.h"

#include "distributed/process_group_placement.h"
#include "distributed/execution_layout.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <limits>
#include <string_view>
#include <utility>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kPrime = UINT64_C(1099511628211);

void HashWord(std::uint64_t value, std::uint64_t *hash) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    *hash ^= (value >> shift) & UINT64_C(0xff);
    *hash *= kPrime;
  }
}
void HashText(std::string_view value, std::uint64_t *hash) noexcept {
  HashWord(value.size(), hash);
  for (const unsigned char byte : value) {
    *hash ^= byte;
    *hash *= kPrime;
  }
}
std::uint64_t Nonzero(std::uint64_t value) noexcept {
  return value == 0 ? 1 : value;
}

std::size_t AxisCount(std::size_t extent, std::size_t tile,
                      std::size_t coordinate, std::size_t grid) {
  const std::size_t full_tiles = extent / tile;
  const std::size_t partial = extent % tile;
  const std::size_t assigned =
      full_tiles / grid + (full_tiles % grid > coordinate ? 1 : 0);
  std::size_t result = sam::local::CheckedMultiply({assigned, tile});
  if (partial != 0 && full_tiles % grid == coordinate) {
    result = sam::local::CheckedAdd({result, partial});
  }
  return result;
}

}  // namespace

BlockCyclicMatrixLayoutV1::BlockCyclicMatrixLayoutV1(
    std::uint64_t matrix_view_fingerprint,
    std::array<std::size_t, 2> global_shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape, std::string process_group_id,
    std::size_t process_group_size, std::uint64_t process_group_fingerprint,
    std::vector<std::size_t> rank_order,
    std::vector<std::size_t> rank_to_slot,
    std::vector<BlockCyclicMatrixLocalShapeV1> local_shapes,
    std::uint64_t fingerprint)
    : version_("block-cyclic-matrix-layout-v1"),
      matrix_view_fingerprint_(matrix_view_fingerprint),
      global_shape_(global_shape),
      process_grid_(process_grid),
      tile_shape_(tile_shape),
      process_group_id_(std::move(process_group_id)),
      process_group_size_(process_group_size),
      process_group_fingerprint_(process_group_fingerprint),
      rank_order_(std::move(rank_order)),
      rank_to_slot_(std::move(rank_to_slot)),
      local_shapes_(std::move(local_shapes)),
      fingerprint_(fingerprint) {}

const std::string &BlockCyclicMatrixLayoutV1::version() const noexcept {
  return version_;
}
std::uint64_t BlockCyclicMatrixLayoutV1::matrix_view_fingerprint() const
    noexcept {
  return matrix_view_fingerprint_;
}
std::array<std::size_t, 2> BlockCyclicMatrixLayoutV1::global_shape() const
    noexcept {
  return global_shape_;
}
std::array<std::size_t, 2> BlockCyclicMatrixLayoutV1::process_grid() const
    noexcept {
  return process_grid_;
}
std::array<std::size_t, 2> BlockCyclicMatrixLayoutV1::tile_shape() const
    noexcept {
  return tile_shape_;
}
const std::string &BlockCyclicMatrixLayoutV1::process_group_id() const
    noexcept {
  return process_group_id_;
}
std::size_t BlockCyclicMatrixLayoutV1::process_group_size() const noexcept {
  return process_group_size_;
}
std::uint64_t BlockCyclicMatrixLayoutV1::process_group_fingerprint() const
    noexcept {
  return process_group_fingerprint_;
}
const std::vector<std::size_t> &BlockCyclicMatrixLayoutV1::rank_order() const
    noexcept {
  return rank_order_;
}
PersistentMatrixStorageOrder BlockCyclicMatrixLayoutV1::storage_order() const
    noexcept {
  return PersistentMatrixStorageOrder::kCompactRowMajor;
}
std::size_t BlockCyclicMatrixLayoutV1::process_slot_for_rank(
    std::size_t rank) const noexcept {
  return rank < rank_to_slot_.size() ? rank_to_slot_[rank]
                                     : rank_order_.size();
}
const BlockCyclicMatrixLocalShapeV1 &BlockCyclicMatrixLayoutV1::local_shape(
    std::size_t rank) const {
  if (rank >= local_shapes_.size()) {
    throw sam::local::LocalInputError("matrix rank is outside process group");
  }
  return local_shapes_[rank];
}
std::uint64_t BlockCyclicMatrixLayoutV1::fingerprint() const noexcept {
  return fingerprint_;
}

BlockCyclicMatrixLayoutV1 BuildBlockCyclicMatrixLayoutV1(
    const MatrixViewPlanV1 &view, std::size_t process_group_size) {
  const auto shape = view.global_matrix_shape();
  const auto grid = view.process_grid();
  const auto tile = view.matrix_tile_shape();
  if (process_group_size == 0 || shape[0] == 0 || shape[1] == 0 ||
      grid[0] == 0 || grid[1] == 0 || tile[0] == 0 || tile[1] == 0 ||
      sam::local::CheckedMultiply({grid[0], grid[1]}) !=
          view.rank_order().size()) {
    throw sam::local::LocalInputError("invalid block-cyclic matrix layout");
  }
  std::vector<std::size_t> rank_to_slot(process_group_size,
                                         view.rank_order().size());
  for (std::size_t slot = 0; slot < view.rank_order().size(); ++slot) {
    const std::size_t rank = view.rank_order()[slot];
    if (rank >= process_group_size ||
        rank_to_slot[rank] != view.rank_order().size()) {
      throw sam::local::LocalInputError(
          "matrix rank order is duplicate or outside process group");
    }
    rank_to_slot[rank] = slot;
  }
  std::vector<BlockCyclicMatrixLocalShapeV1> local_shapes(
      process_group_size, {0, 0, 0});
  for (std::size_t rank = 0; rank < process_group_size; ++rank) {
    const std::size_t slot = rank_to_slot[rank];
    if (slot == view.rank_order().size()) continue;
    const std::size_t rows = AxisCount(shape[0], tile[0], slot / grid[1],
                                       grid[0]);
    const std::size_t columns = AxisCount(shape[1], tile[1], slot % grid[1],
                                          grid[1]);
    local_shapes[rank] =
        {rows, columns, sam::local::CheckedMultiply({rows, columns})};
  }
  std::uint64_t hash = kOffset;
  HashText("block-cyclic-matrix-layout-v1", &hash);
  HashWord(view.fingerprint(), &hash);
  HashWord(process_group_size, &hash);
  for (const auto value : shape) HashWord(value, &hash);
  for (const auto value : grid) HashWord(value, &hash);
  for (const auto value : tile) HashWord(value, &hash);
  HashText(view.process_group_id(), &hash);
  for (const auto rank : view.rank_order()) HashWord(rank, &hash);
  return BlockCyclicMatrixLayoutV1(
      view.fingerprint(), shape, grid, tile, view.process_group_id(),
      process_group_size, 0, view.rank_order(), std::move(rank_to_slot),
      std::move(local_shapes), Nonzero(hash));
}

BlockCyclicMatrixLayoutV1 BuildBlockCyclicMatrixLayoutV1(
    const MatrixViewPlanV1 &view, const ProcessGroupPlacement &placement) {
  if (placement.process_group_id() != view.process_group_id() ||
      placement.fingerprint() == 0) {
    throw sam::local::LocalInputError(
        "matrix view and process-group placement do not match");
  }
  auto legacy = BuildBlockCyclicMatrixLayoutV1(view, placement.ranks().size());
  std::uint64_t hash = kOffset;
  HashText("sam.placement-bound-block-cyclic-layout.v1", &hash);
  HashWord(legacy.fingerprint_, &hash);
  HashWord(placement.fingerprint(), &hash);
  return BlockCyclicMatrixLayoutV1(
      legacy.matrix_view_fingerprint_, legacy.global_shape_,
      legacy.process_grid_, legacy.tile_shape_,
      std::move(legacy.process_group_id_), legacy.process_group_size_,
      placement.fingerprint(), std::move(legacy.rank_order_),
      std::move(legacy.rank_to_slot_), std::move(legacy.local_shapes_),
      Nonzero(hash));
}

BlockCyclicMatrixLayoutV1 BuildBlockCyclicMatrixLayoutV1(
    const FactorizationLayout &layout,
    const ProcessGroupPlacement &placement) {
  const auto shape = layout.global_matrix_shape();
  const auto grid = layout.process_grid();
  const auto tile = layout.tile_shape();
  const auto &rank_order = layout.rank_order();
  const auto size = placement.ranks().size();
  if (placement.process_group_id() != layout.process_group_id() ||
      placement.fingerprint() == 0 || size == 0 || shape[0] == 0 ||
      shape[1] == 0 || grid[0] == 0 || grid[1] == 0 || tile[0] == 0 ||
      tile[1] == 0 ||
      sam::local::CheckedMultiply({grid[0], grid[1]}) != rank_order.size()) {
    throw sam::local::LocalInputError(
        "factorization layout and process-group placement do not match");
  }
  std::vector<std::size_t> rank_to_slot(size, rank_order.size());
  for (std::size_t slot = 0; slot < rank_order.size(); ++slot) {
    const auto rank = rank_order[slot];
    if (rank >= size || rank_to_slot[rank] != rank_order.size()) {
      throw sam::local::LocalInputError(
          "factorization layout rank order is invalid");
    }
    rank_to_slot[rank] = slot;
  }
  std::vector<BlockCyclicMatrixLocalShapeV1> locals(size, {0, 0, 0});
  for (std::size_t rank = 0; rank < size; ++rank) {
    const auto slot = rank_to_slot[rank];
    if (slot == rank_order.size()) continue;
    const auto rows = AxisCount(shape[0], tile[0], slot / grid[1], grid[0]);
    const auto columns =
        AxisCount(shape[1], tile[1], slot % grid[1], grid[1]);
    locals[rank] = {rows, columns,
                    sam::local::CheckedMultiply({rows, columns})};
  }
  std::uint64_t hash = kOffset;
  HashText("sam.factorization-block-cyclic-layout.v1", &hash);
  HashWord(layout.fingerprint(), &hash);
  HashWord(placement.fingerprint(), &hash);
  for (const auto value : shape) HashWord(value, &hash);
  for (const auto value : grid) HashWord(value, &hash);
  for (const auto value : tile) HashWord(value, &hash);
  for (const auto rank : rank_order) HashWord(rank, &hash);
  return BlockCyclicMatrixLayoutV1(
      layout.matrix_view_fingerprint(), shape, grid, tile,
      layout.process_group_id(), size, placement.fingerprint(), rank_order,
      std::move(rank_to_slot), std::move(locals), Nonzero(hash));
}

BlockCyclicMatrixLayoutV1 BuildTemporaryBlockCyclicMatrixLayoutV1(
    const BlockCyclicMatrixLayoutV1 &reference,
    std::array<std::size_t, 2> shape) {
  const auto grid = reference.process_grid();
  const auto tile = reference.tile_shape();
  const auto &rank_order = reference.rank_order();
  if (shape[0] == 0 || shape[1] == 0 || grid[0] == 0 || grid[1] == 0 ||
      tile[0] == 0 || tile[1] == 0 || rank_order.empty() ||
      sam::local::CheckedMultiply({grid[0], grid[1]}) != rank_order.size()) {
    throw sam::local::LocalInputError("invalid temporary block-cyclic layout");
  }
  const std::size_t size = reference.process_group_size();
  std::vector<std::size_t> rank_to_slot(size, rank_order.size());
  for (std::size_t slot = 0; slot < rank_order.size(); ++slot) {
    const auto rank = rank_order[slot];
    if (rank >= size || rank_to_slot[rank] != rank_order.size()) {
      throw sam::local::LocalInputError("temporary layout rank order is invalid");
    }
    rank_to_slot[rank] = slot;
  }
  std::vector<BlockCyclicMatrixLocalShapeV1> locals(size, {0, 0, 0});
  for (std::size_t rank = 0; rank < size; ++rank) {
    const auto slot = rank_to_slot[rank];
    if (slot == rank_order.size()) continue;
    const auto rows = AxisCount(shape[0], tile[0], slot / grid[1], grid[0]);
    const auto columns = AxisCount(shape[1], tile[1], slot % grid[1], grid[1]);
    locals[rank] = {rows, columns,
                    sam::local::CheckedMultiply({rows, columns})};
  }
  std::uint64_t hash = kOffset;
  HashText("sam.temporary-block-cyclic-layout.v1", &hash);
  HashWord(reference.fingerprint(), &hash);
  for (const auto value : shape) HashWord(value, &hash);
  return BlockCyclicMatrixLayoutV1(
      Nonzero(hash), shape, grid, tile, reference.process_group_id(), size,
      reference.process_group_fingerprint(), rank_order,
      std::move(rank_to_slot), std::move(locals), Nonzero(hash));
}

bool TryLocateBlockCyclicMatrixElementV1(
    const BlockCyclicMatrixLayoutV1 &layout, std::size_t global_row,
    std::size_t global_column,
    BlockCyclicMatrixElementLocationV1 *location) noexcept {
  if (location == nullptr || global_row >= layout.global_shape()[0] ||
      global_column >= layout.global_shape()[1]) {
    return false;
  }
  try {
    const auto grid = layout.process_grid();
    const auto tile = layout.tile_shape();
    const std::size_t row_tile = global_row / tile[0];
    const std::size_t column_tile = global_column / tile[1];
    const std::size_t process_row = row_tile % grid[0];
    const std::size_t process_column = column_tile % grid[1];
    const std::size_t slot = process_row * grid[1] + process_column;
    const std::size_t owner = layout.rank_order()[slot];
    const std::size_t local_row =
        (row_tile / grid[0]) * tile[0] + global_row % tile[0];
    const std::size_t local_column =
        (column_tile / grid[1]) * tile[1] + global_column % tile[1];
    const auto shape = layout.local_shape(owner);
    BlockCyclicMatrixElementLocationV1 candidate{
        owner, slot, local_row, local_column,
        sam::local::CheckedAdd(
            {sam::local::CheckedMultiply({local_row, shape.columns}),
             local_column})};
    *location = candidate;
    return true;
  } catch (...) {
    return false;
  }
}

BlockCyclicMatrixElementLocationV1 LocateBlockCyclicMatrixElementV1(
    const BlockCyclicMatrixLayoutV1 &layout, std::size_t global_row,
    std::size_t global_column) {
  BlockCyclicMatrixElementLocationV1 result{};
  if (!TryLocateBlockCyclicMatrixElementV1(layout, global_row, global_column,
                                           &result)) {
    throw sam::local::LocalInputError(
        "matrix coordinate is outside block-cyclic layout");
  }
  return result;
}

BlockCyclicMatrixGlobalCoordinateV1
LocateBlockCyclicMatrixLocalElementV1(
    const BlockCyclicMatrixLayoutV1 &layout, std::size_t logical_rank,
    std::size_t local_offset) {
  const auto &local = layout.local_shape(logical_rank);
  const auto slot = layout.process_slot_for_rank(logical_rank);
  if (slot == layout.rank_order().size() ||
      local_offset >= local.element_count || local.columns == 0) {
    throw sam::local::LocalInputError(
        "local matrix offset is outside block-cyclic layout");
  }
  const auto grid = layout.process_grid();
  const auto tile = layout.tile_shape();
  const auto local_row = local_offset / local.columns;
  const auto local_column = local_offset % local.columns;
  const auto process_row = slot / grid[1];
  const auto process_column = slot % grid[1];
  const auto global_row = sam::local::CheckedAdd(
      {sam::local::CheckedMultiply(
           {sam::local::CheckedAdd(
                {sam::local::CheckedMultiply(
                     {local_row / tile[0], grid[0]}),
                 process_row}),
            tile[0]}),
       local_row % tile[0]});
  const auto global_column = sam::local::CheckedAdd(
      {sam::local::CheckedMultiply(
           {sam::local::CheckedAdd(
                {sam::local::CheckedMultiply(
                     {local_column / tile[1], grid[1]}),
                 process_column}),
            tile[1]}),
       local_column % tile[1]});
  if (global_row >= layout.global_shape()[0] ||
      global_column >= layout.global_shape()[1]) {
    throw sam::local::InternalFault(
        "local matrix offset mapped outside its global layout");
  }
  const auto round_trip = LocateBlockCyclicMatrixElementV1(
      layout, global_row, global_column);
  if (round_trip.owner_rank != logical_rank ||
      round_trip.local_offset != local_offset) {
    throw sam::local::InternalFault(
        "local matrix coordinate inverse is inconsistent");
  }
  return {global_row, global_column};
}

}  // namespace sam::distributed

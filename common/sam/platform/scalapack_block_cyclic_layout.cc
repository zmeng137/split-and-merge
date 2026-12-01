#include "platform/scalapack_block_cyclic_layout.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>

namespace sam::platform {
namespace {

std::size_t AxisLocalExtent(std::size_t global_extent, std::size_t tile_extent,
                            std::size_t grid_extent,
                            std::size_t grid_coordinate) {
  const std::size_t complete_blocks = global_extent / tile_extent;
  const std::size_t remainder = global_extent % tile_extent;
  const std::size_t complete_cycles = complete_blocks / grid_extent;
  const std::size_t trailing_complete_blocks = complete_blocks % grid_extent;
  const std::size_t owned_complete_blocks =
      complete_cycles + (grid_coordinate < trailing_complete_blocks ? 1 : 0);
  std::size_t result =
      sam::local::CheckedMultiply({owned_complete_blocks, tile_extent});
  if (remainder != 0 && grid_coordinate == trailing_complete_blocks) {
    result = sam::local::CheckedAdd({result, remainder});
  }
  return result;
}

void RequireRowMajorPayloadSize(std::size_t actual,
                                const ScalapackLocalMatrixLayout &layout) {
  if (actual != layout.local_elements) {
    throw sam::local::LocalInputError(
        "ScaLAPACK local matrix payload size mismatch");
  }
}

void RequireColumnMajorStorageSize(
    std::size_t actual, const ScalapackLocalMatrixLayout &layout) {
  if (actual != layout.storage_elements) {
    throw sam::local::LocalInputError(
        "ScaLAPACK column-major storage size mismatch");
  }
}

ScalapackLocalMatrixLayout LayoutAtSlot(
    std::array<std::size_t, 2> shape, std::array<std::size_t, 2> grid,
    std::array<std::size_t, 2> tile, std::size_t slot) {
  const auto row=slot/grid[1],column=slot%grid[1];
  const auto rows=AxisLocalExtent(shape[0],tile[0],grid[0],row);
  const auto columns=AxisLocalExtent(shape[1],tile[1],grid[1],column);
  const auto leading=std::max<std::size_t>(1,rows);
  return {slot,row,column,rows,columns,leading,
    sam::local::CheckedMultiply({rows,columns}),
    sam::local::CheckedMultiply({leading,columns})};
}

}  // namespace

ScalapackLocalMatrixLayout BuildScalapackLocalMatrixLayout(
    std::array<std::size_t, 2> global_shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order,
    std::size_t logical_rank) {
  if (global_shape[0] == 0 || global_shape[1] == 0 ||
      process_grid[0] == 0 || process_grid[1] == 0 ||
      tile_shape[0] == 0 || tile_shape[1] == 0) {
    throw sam::local::LocalInputError(
        "ScaLAPACK matrix shape, grid, and tile must be positive");
  }
  const std::size_t rank_count =
      sam::local::CheckedMultiply({process_grid[0], process_grid[1]});
  if (rank_order.size() != rank_count || logical_rank >= rank_count) {
    throw sam::local::LocalInputError(
        "ScaLAPACK process grid does not match rank order");
  }
  for (std::size_t expected_rank = 0; expected_rank < rank_count;
       ++expected_rank) {
    if (std::count(rank_order.begin(), rank_order.end(), expected_rank) != 1) {
      throw sam::local::LocalInputError(
          "ScaLAPACK rank order must be a permutation");
    }
  }
  const auto found =
      std::find(rank_order.begin(), rank_order.end(), logical_rank);
  if (found == rank_order.end()) {
    throw sam::local::LocalInputError(
        "ScaLAPACK logical rank is absent from rank order");
  }
  const std::size_t slot =
      static_cast<std::size_t>(found - rank_order.begin());
  return LayoutAtSlot(global_shape,process_grid,tile_shape,slot);
}

ScalapackLocalMatrixLayout BuildScalapackLocalMatrixLayoutAtSlot(
    std::array<std::size_t,2> shape,std::array<std::size_t,2> grid,
    std::array<std::size_t,2> tile,std::size_t slot) {
  if(!shape[0]||!shape[1]||!grid[0]||!grid[1]||!tile[0]||!tile[1]||
     slot>=sam::local::CheckedMultiply({grid[0],grid[1]}))
    throw sam::local::LocalInputError("ScaLAPACK matrix shape, grid slot or tile is invalid");
  return LayoutAtSlot(shape,grid,tile,slot);
}

std::vector<ScalapackLocalMatrixLayout> BuildScalapackLocalMatrixLayouts(
    std::array<std::size_t,2> shape,std::array<std::size_t,2> grid,
    std::array<std::size_t,2> tile,const std::vector<std::size_t>& order) {
  if(!shape[0]||!shape[1]||!grid[0]||!grid[1]||!tile[0]||!tile[1])
    throw sam::local::LocalInputError("ScaLAPACK matrix shape, grid, and tile must be positive");
  const auto count=sam::local::CheckedMultiply({grid[0],grid[1]});
  if(order.size()!=count)
    throw sam::local::LocalInputError("ScaLAPACK process grid does not match rank order");
  // Leading dimension is always >=1, so zero marks an unvisited rank without
  // allocating another count-sized validation buffer.
  std::vector<ScalapackLocalMatrixLayout> result(count);
  for(std::size_t slot=0;slot<count;++slot){
    const auto rank=order[slot];
    if(rank>=count||result[rank].leading_dimension!=0)
      throw sam::local::LocalInputError("ScaLAPACK rank order must be a permutation");
    result[rank]=LayoutAtSlot(shape,grid,tile,slot);
  }
  return result;
}

std::vector<ScalapackComplex128> ToScalapackColumnMajor(
    const std::vector<sam::Complex> &row_major,
    const ScalapackLocalMatrixLayout &layout) {
  RequireRowMajorPayloadSize(row_major.size(), layout);
  std::vector<ScalapackComplex128> column_major(layout.storage_elements);
  for (std::size_t row = 0; row < layout.local_rows; ++row) {
    for (std::size_t column = 0; column < layout.local_columns; ++column) {
      const sam::Complex &value =
          row_major[row * layout.local_columns + column];
      column_major[column * layout.leading_dimension + row] =
          {value.real(), value.imag()};
    }
  }
  return column_major;
}

std::vector<sam::Complex> FromScalapackColumnMajor(
    const std::vector<ScalapackComplex128> &column_major,
    const ScalapackLocalMatrixLayout &layout) {
  RequireColumnMajorStorageSize(column_major.size(), layout);
  std::vector<sam::Complex> row_major(layout.local_elements);
  for (std::size_t row = 0; row < layout.local_rows; ++row) {
    for (std::size_t column = 0; column < layout.local_columns; ++column) {
      const ScalapackComplex128 &value =
          column_major[column * layout.leading_dimension + row];
      row_major[row * layout.local_columns + column] =
          sam::Complex{value.real, value.imag};
    }
  }
  return row_major;
}

}  // namespace sam::platform

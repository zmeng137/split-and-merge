#ifndef SAM_PLATFORM_SCALAPACK_BLOCK_CYCLIC_LAYOUT_H_
#define SAM_PLATFORM_SCALAPACK_BLOCK_CYCLIC_LAYOUT_H_

#include "linalg/dense_matrix.h"

#include <array>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace sam::platform {

/// ABI-neutral storage used for one Fortran COMPLEX*16 value.
///
/// Platform adapters convert explicitly between this type and `sam::Complex`;
/// no `std::complex<double>` binary-layout assumption crosses the ABI boundary.
struct ScalapackComplex128 {
  double real;
  double imag;
};

static_assert(sizeof(ScalapackComplex128) == 2 * sizeof(double));
static_assert(std::is_trivially_copyable_v<ScalapackComplex128>);

/// Rank-local shape and grid coordinate for one two-dimensional block-cyclic
/// matrix. Local storage is dense with no padding beyond the BLACS-required
/// leading dimension of one for a zero-row rank. `local_elements` counts
/// scientific values; `storage_elements` includes that required padding.
struct ScalapackLocalMatrixLayout {
  std::size_t process_grid_slot;
  std::size_t process_row;
  std::size_t process_column;
  std::size_t local_rows;
  std::size_t local_columns;
  std::size_t leading_dimension;
  std::size_t local_elements;
  std::size_t storage_elements;
};

/// Computes one rank's local ScaLAPACK shape from the immutable global layout.
/// All products are checked and `rank_order[slot]` identifies the logical rank
/// placed at that row-major process-grid slot.
ScalapackLocalMatrixLayout BuildScalapackLocalMatrixLayout(
    std::array<std::size_t, 2> global_shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order,
    std::size_t logical_rank);

/// Computes one rank-local layout from an already validated grid slot.
ScalapackLocalMatrixLayout BuildScalapackLocalMatrixLayoutAtSlot(
    std::array<std::size_t,2> global_shape,std::array<std::size_t,2> process_grid,
    std::array<std::size_t,2> tile_shape,std::size_t slot);

/// All layouts indexed by logical rank, validating the common permutation
/// once. Used by bounded owner-directed routing that needs every destination.
std::vector<ScalapackLocalMatrixLayout> BuildScalapackLocalMatrixLayouts(
    std::array<std::size_t, 2> global_shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t>& rank_order);

/// Converts a compact row-major local shard to padded Fortran column-major
/// storage.
std::vector<ScalapackComplex128> ToScalapackColumnMajor(
    const std::vector<sam::Complex> &row_major,
    const ScalapackLocalMatrixLayout &layout);

/// Converts padded Fortran column-major storage to a compact row-major shard.
std::vector<sam::Complex> FromScalapackColumnMajor(
    const std::vector<ScalapackComplex128> &column_major,
    const ScalapackLocalMatrixLayout &layout);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_SCALAPACK_BLOCK_CYCLIC_LAYOUT_H_

#ifndef SAM_RESOURCE_CROSS_BLOCK_FACTORIZATION_SHAPE_H_
#define SAM_RESOURCE_CROSS_BLOCK_FACTORIZATION_SHAPE_H_

#include <cstddef>

namespace sam::resource {

/// Immutable checked dimensions for one cross-block QR/core-SVD/LQ problem.
class CrossBlockFactorizationShape {
 public:
  CrossBlockFactorizationShape(const CrossBlockFactorizationShape &) = default;
  CrossBlockFactorizationShape &operator=(
      const CrossBlockFactorizationShape &) = default;
  CrossBlockFactorizationShape(CrossBlockFactorizationShape &&) = delete;
  CrossBlockFactorizationShape &operator=(
      CrossBlockFactorizationShape &&) = delete;

  /// Returns the number of qubit sites in the left block.
  std::size_t left_site_count() const noexcept;
  /// Returns the number of qubit sites in the right block.
  std::size_t right_site_count() const noexcept;
  /// Returns the left exterior bond dimension.
  std::size_t chi_left() const noexcept;
  /// Returns the shared middle bond dimension before regrouping.
  std::size_t chi_middle() const noexcept;
  /// Returns the right exterior bond dimension.
  std::size_t chi_right() const noexcept;
  /// Returns the byte count of the complete left complex block tensor.
  std::size_t left_block_bytes() const noexcept;
  /// Returns the byte count of the complete right complex block tensor.
  std::size_t right_block_bytes() const noexcept;
  /// Returns the row count of the left QR input matrix.
  std::size_t left_matrix_rows() const noexcept;
  /// Returns the column count of the left QR input matrix.
  std::size_t left_matrix_columns() const noexcept;
  /// Returns the row count of the right LQ input matrix.
  std::size_t right_matrix_rows() const noexcept;
  /// Returns the column count of the right LQ input matrix.
  std::size_t right_matrix_columns() const noexcept;
  /// Returns the thin rank of the left QR input.
  std::size_t left_thin_rank() const noexcept;
  /// Returns the thin rank of the right LQ input.
  std::size_t right_thin_rank() const noexcept;
  /// Returns the row count of the two-site core matrix.
  std::size_t core_rows() const noexcept;
  /// Returns the column count of the two-site core matrix.
  std::size_t core_columns() const noexcept;
  /// Returns the byte count of one dense complex core matrix.
  std::size_t core_matrix_bytes() const noexcept;

 private:
  CrossBlockFactorizationShape(
      std::size_t left_site_count, std::size_t right_site_count,
      std::size_t chi_left, std::size_t chi_middle, std::size_t chi_right,
      std::size_t left_block_bytes, std::size_t right_block_bytes,
      std::size_t left_matrix_rows, std::size_t left_matrix_columns,
      std::size_t right_matrix_rows, std::size_t right_matrix_columns,
      std::size_t left_thin_rank, std::size_t right_thin_rank,
      std::size_t core_rows, std::size_t core_columns,
      std::size_t core_matrix_bytes);

  friend CrossBlockFactorizationShape BuildCrossBlockFactorizationShape(
      std::size_t, std::size_t, std::size_t, std::size_t, std::size_t);

  std::size_t left_site_count_;
  std::size_t right_site_count_;
  std::size_t chi_left_;
  std::size_t chi_middle_;
  std::size_t chi_right_;
  std::size_t left_block_bytes_;
  std::size_t right_block_bytes_;
  std::size_t left_matrix_rows_;
  std::size_t left_matrix_columns_;
  std::size_t right_matrix_rows_;
  std::size_t right_matrix_columns_;
  std::size_t left_thin_rank_;
  std::size_t right_thin_rank_;
  std::size_t core_rows_;
  std::size_t core_columns_;
  std::size_t core_matrix_bytes_;
};

/// Builds checked tensor, matrix, thin-rank and core dimensions.
///
/// @throws sam::local::LocalInputError when a site or bond dimension is zero.
/// @throws sam::local::ResourceLimit when any exact size is unrepresentable.
CrossBlockFactorizationShape BuildCrossBlockFactorizationShape(
    std::size_t left_site_count, std::size_t right_site_count,
    std::size_t chi_left, std::size_t chi_middle, std::size_t chi_right);

}  // namespace sam::resource

#endif  // SAM_RESOURCE_CROSS_BLOCK_FACTORIZATION_SHAPE_H_

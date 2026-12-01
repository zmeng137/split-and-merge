#include "resource/cross_block_factorization_shape.h"

#include "contracts/sam_types.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>

namespace sam::resource {

CrossBlockFactorizationShape::CrossBlockFactorizationShape(
    std::size_t left_site_count, std::size_t right_site_count,
    std::size_t chi_left, std::size_t chi_middle, std::size_t chi_right,
    std::size_t left_block_bytes, std::size_t right_block_bytes,
    std::size_t left_matrix_rows, std::size_t left_matrix_columns,
    std::size_t right_matrix_rows, std::size_t right_matrix_columns,
    std::size_t left_thin_rank, std::size_t right_thin_rank,
    std::size_t core_rows, std::size_t core_columns,
    std::size_t core_matrix_bytes)
    : left_site_count_(left_site_count),
      right_site_count_(right_site_count),
      chi_left_(chi_left),
      chi_middle_(chi_middle),
      chi_right_(chi_right),
      left_block_bytes_(left_block_bytes),
      right_block_bytes_(right_block_bytes),
      left_matrix_rows_(left_matrix_rows),
      left_matrix_columns_(left_matrix_columns),
      right_matrix_rows_(right_matrix_rows),
      right_matrix_columns_(right_matrix_columns),
      left_thin_rank_(left_thin_rank),
      right_thin_rank_(right_thin_rank),
      core_rows_(core_rows),
      core_columns_(core_columns),
      core_matrix_bytes_(core_matrix_bytes) {}

std::size_t CrossBlockFactorizationShape::left_site_count() const noexcept {
  return left_site_count_;
}
std::size_t CrossBlockFactorizationShape::right_site_count() const noexcept {
  return right_site_count_;
}
std::size_t CrossBlockFactorizationShape::chi_left() const noexcept {
  return chi_left_;
}
std::size_t CrossBlockFactorizationShape::chi_middle() const noexcept {
  return chi_middle_;
}
std::size_t CrossBlockFactorizationShape::chi_right() const noexcept {
  return chi_right_;
}
std::size_t CrossBlockFactorizationShape::left_block_bytes() const noexcept {
  return left_block_bytes_;
}
std::size_t CrossBlockFactorizationShape::right_block_bytes() const noexcept {
  return right_block_bytes_;
}
std::size_t CrossBlockFactorizationShape::left_matrix_rows() const noexcept {
  return left_matrix_rows_;
}
std::size_t CrossBlockFactorizationShape::left_matrix_columns() const noexcept {
  return left_matrix_columns_;
}
std::size_t CrossBlockFactorizationShape::right_matrix_rows() const noexcept {
  return right_matrix_rows_;
}
std::size_t CrossBlockFactorizationShape::right_matrix_columns() const noexcept {
  return right_matrix_columns_;
}
std::size_t CrossBlockFactorizationShape::left_thin_rank() const noexcept {
  return left_thin_rank_;
}
std::size_t CrossBlockFactorizationShape::right_thin_rank() const noexcept {
  return right_thin_rank_;
}
std::size_t CrossBlockFactorizationShape::core_rows() const noexcept {
  return core_rows_;
}
std::size_t CrossBlockFactorizationShape::core_columns() const noexcept {
  return core_columns_;
}
std::size_t CrossBlockFactorizationShape::core_matrix_bytes() const noexcept {
  return core_matrix_bytes_;
}

CrossBlockFactorizationShape BuildCrossBlockFactorizationShape(
    std::size_t left_site_count, std::size_t right_site_count,
    std::size_t chi_left, std::size_t chi_middle, std::size_t chi_right) {
  if (left_site_count == 0 || right_site_count == 0 || chi_left == 0 ||
      chi_middle == 0 || chi_right == 0) {
    throw sam::local::LocalInputError(
        "cross-block site counts and bond dimensions must be positive");
  }

  const auto left_physical =
      sam::local::CheckedPowerOfTwo(left_site_count);
  const auto right_physical =
      sam::local::CheckedPowerOfTwo(right_site_count);
  const auto left_spectator =
      sam::local::CheckedPowerOfTwo(left_site_count - 1);
  const auto right_spectator =
      sam::local::CheckedPowerOfTwo(right_site_count - 1);
  const auto left_rows =
      sam::local::CheckedMultiply({chi_left, left_spectator});
  const auto left_columns = sam::local::CheckedMultiply({2, chi_middle});
  const auto right_rows = sam::local::CheckedMultiply({2, chi_middle});
  const auto right_columns =
      sam::local::CheckedMultiply({right_spectator, chi_right});
  const auto left_rank = std::min(left_rows, left_columns);
  const auto right_rank = std::min(right_rows, right_columns);
  const auto core_rows = sam::local::CheckedMultiply({2, left_rank});
  const auto core_columns = sam::local::CheckedMultiply({2, right_rank});

  const auto left_block_bytes = sam::local::CheckedMultiply(
      {sizeof(sam::Complex), chi_left, left_physical, chi_middle});
  const auto right_block_bytes = sam::local::CheckedMultiply(
      {sizeof(sam::Complex), chi_middle, right_physical, chi_right});
  const auto core_matrix_bytes = sam::local::CheckedMultiply(
      {sizeof(sam::Complex), core_rows, core_columns});

  return CrossBlockFactorizationShape(
      left_site_count, right_site_count, chi_left, chi_middle, chi_right,
      left_block_bytes, right_block_bytes, left_rows, left_columns,
      right_rows, right_columns, left_rank, right_rank, core_rows, core_columns,
      core_matrix_bytes);
}

}  // namespace sam::resource

#ifndef SAM_DISTRIBUTED_MATRIX_VIEW_PLAN_H_
#define SAM_DISTRIBUTED_MATRIX_VIEW_PLAN_H_

#include "distributed/execution_layout.h"
#include "distributed/persistent_tensor_layout.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace sam::distributed {

/// One logical component of an explicitly ordered matrix axis.
enum class MatrixIndexComponentKind {
  kLeftBond,
  kPhysicalBitRange,
  kRightBond,
};

/// A bond axis or a contiguous, low-bit-first range of physical-basis bits.
struct MatrixIndexComponent {
  MatrixIndexComponentKind kind;
  std::size_t physical_bit_begin;
  std::size_t physical_bit_count;
};

/// Authenticated input for one tensor-to-matrix view.
struct MatrixViewPlanV1Input {
  std::uint64_t source_layout_fingerprint;
  std::uint64_t source_generation;
  std::uint64_t source_identity_fingerprint;
  std::vector<MatrixIndexComponent> row_components;
  std::vector<MatrixIndexComponent> column_components;
  std::array<std::size_t, 2> process_grid;
  std::array<std::size_t, 2> matrix_tile_shape;
  std::vector<std::size_t> rank_order;
};

/// Immutable, bijective tensor-to-matrix coordinate convention.
class MatrixViewPlanV1 {
 public:
  MatrixViewPlanV1(const MatrixViewPlanV1 &) = default;
  MatrixViewPlanV1 &operator=(const MatrixViewPlanV1 &) = default;
  MatrixViewPlanV1(MatrixViewPlanV1 &&) = delete;
  MatrixViewPlanV1 &operator=(MatrixViewPlanV1 &&) = delete;

  const std::string &version() const noexcept { return version_; }
  std::uint64_t source_layout_fingerprint() const noexcept {
    return source_layout_fingerprint_;
  }
  std::uint64_t source_generation() const noexcept {
    return source_generation_;
  }
  std::uint64_t source_identity_fingerprint() const noexcept {
    return source_identity_fingerprint_;
  }
  std::size_t source_block_id() const noexcept { return source_block_id_; }
  const TensorShape &source_tensor_shape() const noexcept {
    return source_tensor_shape_;
  }
  const std::string &process_group_id() const noexcept {
    return process_group_id_;
  }
  const std::vector<std::size_t> &local_site_to_physical_bit() const noexcept {
    return local_site_to_physical_bit_;
  }
  const std::vector<MatrixIndexComponent> &row_components() const noexcept {
    return row_components_;
  }
  const std::vector<MatrixIndexComponent> &column_components() const noexcept {
    return column_components_;
  }
  std::array<std::size_t, 2> global_matrix_shape() const noexcept {
    return global_matrix_shape_;
  }
  std::array<std::size_t, 2> process_grid() const noexcept {
    return process_grid_;
  }
  std::array<std::size_t, 2> matrix_tile_shape() const noexcept {
    return matrix_tile_shape_;
  }
  const std::vector<std::size_t> &rank_order() const noexcept {
    return rank_order_;
  }
  std::uint64_t forward_mapping_fingerprint() const noexcept {
    return forward_mapping_fingerprint_;
  }
  std::uint64_t inverse_mapping_fingerprint() const noexcept {
    return inverse_mapping_fingerprint_;
  }
  std::uint64_t fingerprint() const noexcept { return fingerprint_; }

 private:
  MatrixViewPlanV1(
      std::uint64_t source_layout_fingerprint,
      std::uint64_t source_generation,
      std::uint64_t source_identity_fingerprint,
      std::size_t source_block_id, const TensorShape &source_tensor_shape,
      std::string process_group_id,
      std::vector<std::size_t> local_site_to_physical_bit,
      std::vector<MatrixIndexComponent> row_components,
      std::vector<MatrixIndexComponent> column_components,
      std::array<std::size_t, 2> global_matrix_shape,
      std::array<std::size_t, 2> process_grid,
      std::array<std::size_t, 2> matrix_tile_shape,
      std::vector<std::size_t> rank_order,
      std::uint64_t forward_mapping_fingerprint,
      std::uint64_t inverse_mapping_fingerprint,
      std::uint64_t fingerprint);
  friend MatrixViewPlanV1 BuildMatrixViewPlanV1(
      const PersistentTensorLayoutV1 &, MatrixViewPlanV1Input);

  std::string version_;
  std::uint64_t source_layout_fingerprint_;
  std::uint64_t source_generation_;
  std::uint64_t source_identity_fingerprint_;
  std::size_t source_block_id_;
  TensorShape source_tensor_shape_;
  std::string process_group_id_;
  std::vector<std::size_t> local_site_to_physical_bit_;
  std::vector<MatrixIndexComponent> row_components_;
  std::vector<MatrixIndexComponent> column_components_;
  std::array<std::size_t, 2> global_matrix_shape_;
  std::array<std::size_t, 2> process_grid_;
  std::array<std::size_t, 2> matrix_tile_shape_;
  std::vector<std::size_t> rank_order_;
  std::uint64_t forward_mapping_fingerprint_;
  std::uint64_t inverse_mapping_fingerprint_;
  std::uint64_t fingerprint_;
};

/// Bounded, allocation-free forward mapper prepared from one immutable view.
/// Construction retains the view's checked component order as fixed strides
/// and masks; each call still validates the complete tensor coordinate.
class PreparedMatrixCoordinateMapperV1 final {
 public:
  explicit PreparedMatrixCoordinateMapperV1(const MatrixViewPlanV1 &plan);

  std::array<std::size_t, 2> Map(
      std::array<std::size_t, 3> tensor_coordinate) const;

  /// An authenticated right-bond suffix advances matrix columns by one,
  /// without changing the row, until that tensor bond's boundary.
  bool right_bond_is_contiguous_column() const noexcept {
    return column_term_count_ != 0 &&
           column_terms_[column_term_count_ - 1].kind ==
               MatrixIndexComponentKind::kRightBond;
  }

 private:
  struct Term {
    MatrixIndexComponentKind kind = MatrixIndexComponentKind::kLeftBond;
    std::size_t physical_bit_begin = 0;
    std::size_t physical_mask = 0;
    std::size_t stride = 0;
  };
  static constexpr std::size_t kMaximumTerms =
      std::numeric_limits<std::size_t>::digits + 2;

  std::array<std::size_t, 3> source_extents_{};
  std::array<Term, kMaximumTerms> row_terms_{};
  std::array<Term, kMaximumTerms> column_terms_{};
  std::size_t row_term_count_ = 0;
  std::size_t column_term_count_ = 0;
};

/// Validates and authenticates one explicit matrix view.
MatrixViewPlanV1 BuildMatrixViewPlanV1(
    const PersistentTensorLayoutV1 &source,
    MatrixViewPlanV1Input input);

/// Builds the canonical tensor-to-matrix view for a left QR or right LQ
/// boundary factorization. Source identity and communicator order must match
/// the factorization contract exactly.
MatrixViewPlanV1 BuildBoundaryMatrixViewPlanV1(
    const PersistentTensorLayoutV1 &source,
    const FactorizationLayout &factorization);

/// Maps an explicit local gate endpoint and permits redistribution between
/// different rank permutations of the same communicator.
MatrixViewPlanV1 BuildGateEndpointMatrixViewPlanV1(
    const PersistentTensorLayoutV1 &source,
    const FactorizationLayout &factorization,
    std::size_t target_local_position);

/// Maps one checked tensor coordinate to `(row, column)`.
std::array<std::size_t, 2> TensorCoordinateToMatrixCoordinate(
    const MatrixViewPlanV1 &plan,
    std::array<std::size_t, 3> tensor_coordinate);

/// Inverts one checked `(row, column)` coordinate.
std::array<std::size_t, 3> MatrixCoordinateToTensorCoordinate(
    const MatrixViewPlanV1 &plan,
    std::array<std::size_t, 2> matrix_coordinate);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_MATRIX_VIEW_PLAN_H_

#ifndef SAM_DISTRIBUTED_EXECUTION_LAYOUT_H_
#define SAM_DISTRIBUTED_EXECUTION_LAYOUT_H_

#include "distributed/tensor_shard.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sam::distributed {

struct MatrixIndexComponent;
class MatrixViewPlanV1;
class FactorizationLayout;
enum class FactorizationSide;

namespace detail {

/// Validates one complete tensor-to-matrix axis convention and returns shape.
std::array<std::size_t, 2> BuildMatrixConventionShape(
    const TensorShape &source_tensor_shape,
    std::size_t authenticated_physical_bit_count,
    const std::vector<MatrixIndexComponent> &row_components,
    const std::vector<MatrixIndexComponent> &column_components);

/// Validates the common 2-D factorization topology contract.
void ValidateFactorizationTopology(
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order);

/// One checked finalizer shared by authenticated and compatibility builders.
FactorizationLayout FinalizeFactorizationLayout(
    std::string version, std::string process_group_id,
    std::size_t source_block_id, const TensorShape &source_tensor_shape,
    FactorizationSide side,
    std::array<std::size_t, 2> global_matrix_shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    std::vector<std::size_t> rank_order,
    std::uint64_t matrix_view_fingerprint,
    bool preserve_legacy_fingerprint);

}  // namespace detail

enum class DistributedLayoutKind { kGate, kFactorization };
enum class FactorizationSide {
  kLeftBoundaryQr,
  kRightBoundaryLq,
  kRegroupSplit,
};

/// Immutable sharding layout used while applying gates to block tensors.
class GateLayout {
 public:
  GateLayout(const GateLayout &) = default;
  GateLayout &operator=(const GateLayout &) = default;
  GateLayout(GateLayout &&) = delete;
  GateLayout &operator=(GateLayout &&) = delete;

  const std::string &version() const noexcept;
  const std::string &process_group_id() const noexcept;
  std::size_t world_size() const noexcept;
  const std::vector<LogicalTensorShard> &shards() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  GateLayout(std::string version, std::string process_group_id,
             std::size_t world_size,
             std::vector<LogicalTensorShard> shards,
             std::uint64_t fingerprint);
  friend GateLayout BuildGateLayout(
      std::string, std::string, std::size_t,
      std::vector<LogicalTensorShard>, bool);

  std::string version_;
  std::string process_group_id_;
  std::size_t world_size_;
  std::vector<LogicalTensorShard> shards_;
  std::uint64_t fingerprint_;
};

/// Physical-axis slicing is opt-in and requires each such slice to own both
/// complete bond axes. Existing callers retain the whole-physical-axis rule.
GateLayout BuildGateLayout(std::string version,
                           std::string process_group_id,
                           std::size_t world_size,
                           std::vector<LogicalTensorShard> shards,
                           bool allow_physical_axis_slices = false);

/// Immutable two-dimensional matrix layout used by QR or LQ factorization.
class FactorizationLayout {
 public:
  FactorizationLayout(const FactorizationLayout &) = default;
  FactorizationLayout &operator=(const FactorizationLayout &) = default;
  FactorizationLayout(FactorizationLayout &&) = delete;
  FactorizationLayout &operator=(FactorizationLayout &&) = delete;

  const std::string &version() const noexcept;
  const std::string &process_group_id() const noexcept;
  std::size_t source_block_id() const noexcept;
  const TensorShape &source_tensor_shape() const noexcept;
  FactorizationSide side() const noexcept;
  std::array<std::size_t, 2> global_matrix_shape() const noexcept;
  std::array<std::size_t, 2> process_grid() const noexcept;
  std::array<std::size_t, 2> tile_shape() const noexcept;
  const std::vector<std::size_t> &rank_order() const noexcept;
  /// Complete tensor-to-matrix convention identity when available.
  std::uint64_t matrix_view_fingerprint() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  FactorizationLayout(
      std::string version, std::string process_group_id,
      std::size_t source_block_id, const TensorShape &source_tensor_shape,
      FactorizationSide side,
      std::array<std::size_t, 2> global_matrix_shape,
      std::array<std::size_t, 2> process_grid,
      std::array<std::size_t, 2> tile_shape,
      std::vector<std::size_t> rank_order,
      std::uint64_t matrix_view_fingerprint,
      std::uint64_t fingerprint);
  friend FactorizationLayout BuildFactorizationLayout(
      std::string, std::string, std::size_t, const TensorShape &,
      FactorizationSide, std::array<std::size_t, 2>,
      std::array<std::size_t, 2>, std::vector<std::size_t>);
  friend FactorizationLayout BuildRegroupSplitFactorizationLayout(
      std::string, std::string, std::size_t, const TensorShape &,
      std::size_t, std::array<std::size_t, 2>,
      std::array<std::size_t, 2>, std::vector<std::size_t>);
  friend FactorizationLayout detail::FinalizeFactorizationLayout(
      std::string, std::string, std::size_t, const TensorShape &,
      FactorizationSide, std::array<std::size_t, 2>,
      std::array<std::size_t, 2>, std::array<std::size_t, 2>,
      std::vector<std::size_t>, std::uint64_t, bool);

  std::string version_;
  std::string process_group_id_;
  std::size_t source_block_id_;
  TensorShape source_tensor_shape_;
  FactorizationSide side_;
  std::array<std::size_t, 2> global_matrix_shape_;
  std::array<std::size_t, 2> process_grid_;
  std::array<std::size_t, 2> tile_shape_;
  std::vector<std::size_t> rank_order_;
  std::uint64_t matrix_view_fingerprint_;
  std::uint64_t fingerprint_;
};

FactorizationLayout BuildFactorizationLayout(
    std::string version, std::string process_group_id,
    std::size_t source_block_id, const TensorShape &source_tensor_shape,
    FactorizationSide side, std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    std::vector<std::size_t> rank_order);

/// Builds the exact arbitrary-cut matrix used by regroup split SVD:
/// `(chi_left * 2^cut, 2^(sites-cut) * chi_right)`.
FactorizationLayout BuildRegroupSplitFactorizationLayout(
    std::string version, std::string process_group_id,
    std::size_t source_block_id, const TensorShape &source_tensor_shape,
    std::size_t cut, std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    std::vector<std::size_t> rank_order);

/// Binds an authenticated matrix view to the existing backend layout type.
FactorizationLayout BuildFactorizationLayout(
    const MatrixViewPlanV1 &plan, std::size_t source_block_id,
    FactorizationSide side);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_EXECUTION_LAYOUT_H_

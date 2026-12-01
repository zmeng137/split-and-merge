#ifndef SAM_DISTRIBUTED_BLOCK_CYCLIC_MATRIX_LAYOUT_H_
#define SAM_DISTRIBUTED_BLOCK_CYCLIC_MATRIX_LAYOUT_H_

#include "distributed/matrix_view_plan.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sam::distributed {

class ProcessGroupPlacement;
class FactorizationLayout;

enum class PersistentMatrixStorageOrder : std::uint8_t {
  kCompactRowMajor = 0,
};

struct BlockCyclicMatrixLocalShapeV1 {
  std::size_t rows;
  std::size_t columns;
  std::size_t element_count;
};

struct BlockCyclicMatrixElementLocationV1 {
  std::size_t owner_rank;
  std::size_t process_slot;
  std::size_t local_row;
  std::size_t local_column;
  std::size_t local_offset;
};

struct BlockCyclicMatrixGlobalCoordinateV1 {
  std::size_t global_row;
  std::size_t global_column;
};

/// Immutable O(P) descriptor for one authenticated block-cyclic matrix.
class BlockCyclicMatrixLayoutV1 final {
 public:
  BlockCyclicMatrixLayoutV1(const BlockCyclicMatrixLayoutV1 &) = default;
  BlockCyclicMatrixLayoutV1 &operator=(const BlockCyclicMatrixLayoutV1 &) =
      default;
  BlockCyclicMatrixLayoutV1(BlockCyclicMatrixLayoutV1 &&) noexcept = default;
  BlockCyclicMatrixLayoutV1 &operator=(BlockCyclicMatrixLayoutV1 &&) noexcept =
      default;

  const std::string &version() const noexcept;
  std::uint64_t matrix_view_fingerprint() const noexcept;
  std::array<std::size_t, 2> global_shape() const noexcept;
  std::array<std::size_t, 2> process_grid() const noexcept;
  std::array<std::size_t, 2> tile_shape() const noexcept;
  const std::string &process_group_id() const noexcept;
  std::size_t process_group_size() const noexcept;
  /// Authenticated scheduler placement identity, or zero for the legacy
  /// size-only builder.
  std::uint64_t process_group_fingerprint() const noexcept;
  const std::vector<std::size_t> &rank_order() const noexcept;
  PersistentMatrixStorageOrder storage_order() const noexcept;
  std::size_t process_slot_for_rank(std::size_t rank) const noexcept;
  const BlockCyclicMatrixLocalShapeV1 &local_shape(std::size_t rank) const;
  std::uint64_t fingerprint() const noexcept;

 private:
  BlockCyclicMatrixLayoutV1(
      std::uint64_t matrix_view_fingerprint,
      std::array<std::size_t, 2> global_shape,
      std::array<std::size_t, 2> process_grid,
      std::array<std::size_t, 2> tile_shape, std::string process_group_id,
      std::size_t process_group_size, std::uint64_t process_group_fingerprint,
      std::vector<std::size_t> rank_order,
      std::vector<std::size_t> rank_to_slot,
      std::vector<BlockCyclicMatrixLocalShapeV1> local_shapes,
      std::uint64_t fingerprint);
  friend BlockCyclicMatrixLayoutV1 BuildBlockCyclicMatrixLayoutV1(
      const MatrixViewPlanV1 &, std::size_t);
  friend BlockCyclicMatrixLayoutV1 BuildBlockCyclicMatrixLayoutV1(
      const MatrixViewPlanV1 &, const ProcessGroupPlacement &);
  friend BlockCyclicMatrixLayoutV1 BuildBlockCyclicMatrixLayoutV1(
      const FactorizationLayout &, const ProcessGroupPlacement &);
  friend BlockCyclicMatrixLayoutV1 BuildTemporaryBlockCyclicMatrixLayoutV1(
      const BlockCyclicMatrixLayoutV1 &, std::array<std::size_t, 2>);

  std::string version_;
  std::uint64_t matrix_view_fingerprint_;
  std::array<std::size_t, 2> global_shape_;
  std::array<std::size_t, 2> process_grid_;
  std::array<std::size_t, 2> tile_shape_;
  std::string process_group_id_;
  std::size_t process_group_size_;
  std::uint64_t process_group_fingerprint_;
  std::vector<std::size_t> rank_order_;
  std::vector<std::size_t> rank_to_slot_;
  std::vector<BlockCyclicMatrixLocalShapeV1> local_shapes_;
  std::uint64_t fingerprint_;
};

BlockCyclicMatrixLayoutV1 BuildBlockCyclicMatrixLayoutV1(
    const MatrixViewPlanV1 &view, std::size_t process_group_size);

/// Builds a layout bound to the scheduler-authenticated process placement.
BlockCyclicMatrixLayoutV1 BuildBlockCyclicMatrixLayoutV1(
    const MatrixViewPlanV1 &view, const ProcessGroupPlacement &placement);

/// Binds a factorization layout directly to an authenticated placement.
BlockCyclicMatrixLayoutV1 BuildBlockCyclicMatrixLayoutV1(
    const FactorizationLayout &layout,
    const ProcessGroupPlacement &placement);

/// Builds a temporary matrix layout that inherits only an already-authenticated
/// placement identity; it cannot introduce a communicator or rank order.
BlockCyclicMatrixLayoutV1 BuildTemporaryBlockCyclicMatrixLayoutV1(
    const BlockCyclicMatrixLayoutV1 &reference,
    std::array<std::size_t, 2> global_shape);

bool TryLocateBlockCyclicMatrixElementV1(
    const BlockCyclicMatrixLayoutV1 &layout, std::size_t global_row,
    std::size_t global_column,
    BlockCyclicMatrixElementLocationV1 *location) noexcept;

BlockCyclicMatrixElementLocationV1 LocateBlockCyclicMatrixElementV1(
    const BlockCyclicMatrixLayoutV1 &layout, std::size_t global_row,
    std::size_t global_column);

/// Inverts one checked compact rank-local offset to its global coordinate.
BlockCyclicMatrixGlobalCoordinateV1
LocateBlockCyclicMatrixLocalElementV1(
    const BlockCyclicMatrixLayoutV1 &layout, std::size_t logical_rank,
    std::size_t local_offset);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_BLOCK_CYCLIC_MATRIX_LAYOUT_H_

#ifndef SAM_DISTRIBUTED_DISTRIBUTED_TENSOR_OWNERSHIP_INDEX_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_TENSOR_OWNERSHIP_INDEX_H_

#include "distributed/tensor_shard.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sam::distributed {

/// Exact owner and row-major local offset of one global tensor element.
struct DistributedTensorElementOwner {
  std::size_t logical_rank;
  std::size_t shard_ordinal;
  std::size_t local_offset;
};

/// Immutable lookup index for a complete rank-three tensor-shard manifest.
///
/// The index stores shard ranges rather than a dense element-owner table.  It
/// therefore supports arbitrary hyperrectangular partitions without making a
/// block-cyclic or physical-axis-locality assumption.
class DistributedTensorOwnershipIndex {
 public:
  DistributedTensorOwnershipIndex(const DistributedTensorOwnershipIndex &) =
      default;
  DistributedTensorOwnershipIndex &operator=(
      const DistributedTensorOwnershipIndex &) = default;
  DistributedTensorOwnershipIndex(DistributedTensorOwnershipIndex &&) =
      delete;
  DistributedTensorOwnershipIndex &operator=(
      DistributedTensorOwnershipIndex &&) = delete;

  std::size_t world_size() const noexcept;
  std::uint64_t state_generation() const noexcept;
  std::uint64_t fingerprint() const noexcept;
  const std::vector<std::size_t> &block_ids() const noexcept;

  /// Checks the complete live manifest without allocating or sorting.
  bool MatchesManifest(const std::vector<LogicalTensorShard> &manifest,
                       std::size_t world_size,
                       std::uint64_t state_generation) const noexcept;

  /// Locates one global rank-three coordinate or rejects an unknown element.
  DistributedTensorElementOwner Locate(
      std::size_t block_id,
      const std::vector<std::size_t> &coordinate) const;

  /// Nonallocating hot-path lookup for the fixed rank-three contract.
  DistributedTensorElementOwner LocateRankThree(
      std::size_t block_id,
      const std::array<std::size_t, 3> &coordinate) const;

 private:
  DistributedTensorOwnershipIndex(
      std::vector<LogicalTensorShard> manifest, std::size_t world_size,
      std::uint64_t state_generation, std::uint64_t fingerprint,
      std::vector<std::size_t> block_ids,
      std::vector<std::vector<std::size_t>> shard_ordinals_by_block);
  friend DistributedTensorOwnershipIndex
  BuildDistributedTensorOwnershipIndex(
      const std::vector<LogicalTensorShard> &, std::size_t, std::uint64_t);

  std::vector<LogicalTensorShard> manifest_;
  std::size_t world_size_;
  std::uint64_t state_generation_;
  std::uint64_t fingerprint_;
  std::vector<std::size_t> block_ids_;
  std::vector<std::vector<std::size_t>> shard_ordinals_by_block_;
};

/// Validates a complete manifest and builds its deterministic ownership index.
DistributedTensorOwnershipIndex BuildDistributedTensorOwnershipIndex(
    const std::vector<LogicalTensorShard> &manifest, std::size_t world_size,
    std::uint64_t state_generation);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_TENSOR_OWNERSHIP_INDEX_H_

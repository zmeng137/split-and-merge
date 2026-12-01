#include "distributed/distributed_tensor_ownership_index.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>

namespace sam::distributed {
namespace {

void HashByte(std::uint64_t *hash, std::uint8_t byte) noexcept {
  *hash ^= byte;
  *hash *= UINT64_C(1099511628211);
}

void HashWord(std::uint64_t *hash, std::uint64_t word) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    HashByte(hash, static_cast<std::uint8_t>(word >> shift));
  }
}

void HashString(std::uint64_t *hash, const std::string &value) noexcept {
  HashWord(hash, value.size());
  for (const unsigned char byte : value) {
    HashByte(hash, byte);
  }
}

std::uint64_t OwnershipFingerprint(
    const std::vector<LogicalTensorShard> &manifest, std::size_t world_size,
    std::uint64_t state_generation,
    const std::vector<std::size_t> &order) noexcept {
  std::uint64_t hash = UINT64_C(14695981039346656037);
  HashString(&hash, "sam.distributed-tensor-ownership-index.v1");
  HashWord(&hash, world_size);
  HashWord(&hash, state_generation);
  HashWord(&hash, order.size());
  for (const auto ordinal : order) {
    const auto &shard = manifest[ordinal];
    HashWord(&hash, ordinal);
    HashWord(&hash, shard.shard_id());
    HashWord(&hash, shard.block_id());
    HashWord(&hash, shard.generation());
    HashString(&hash, shard.process_group_id());
    HashWord(&hash, shard.owner_rank());
    HashWord(&hash, shard.checksum());
    HashWord(&hash, shard.global_shape().rank());
    for (const auto extent : shard.global_shape().extents()) {
      HashWord(&hash, extent);
    }
    for (const auto begin : shard.logical_range().begin()) {
      HashWord(&hash, begin);
    }
    for (const auto extent : shard.logical_range().extent()) {
      HashWord(&hash, extent);
    }
  }
  return hash;
}

bool Contains(const TensorIndexRange &range,
              const std::array<std::size_t, 3> &coordinate) noexcept {
  for (std::size_t axis = 0; axis < coordinate.size(); ++axis) {
    if (coordinate[axis] < range.begin()[axis] ||
        coordinate[axis] - range.begin()[axis] >= range.extent()[axis]) {
      return false;
    }
  }
  return true;
}

std::size_t RowMajorOffset(
    const TensorIndexRange &range,
    const std::array<std::size_t, 3> &coordinate) {
  std::size_t offset = 0;
  for (std::size_t axis = 0; axis < coordinate.size(); ++axis) {
    offset = sam::local::CheckedAdd(
        {sam::local::CheckedMultiply({offset, range.extent()[axis]}),
         coordinate[axis] - range.begin()[axis]});
  }
  return offset;
}

bool SameShard(const LogicalTensorShard &left,
               const LogicalTensorShard &right) noexcept {
  return left.shard_id() == right.shard_id() &&
         left.block_id() == right.block_id() &&
         left.generation() == right.generation() &&
         left.process_group_id() == right.process_group_id() &&
         left.owner_rank() == right.owner_rank() &&
         left.checksum() == right.checksum() &&
         left.scalar_type() == right.scalar_type() &&
         left.global_shape().extents() == right.global_shape().extents() &&
         left.logical_range().begin() == right.logical_range().begin() &&
         left.logical_range().extent() == right.logical_range().extent();
}

}  // namespace

DistributedTensorOwnershipIndex::DistributedTensorOwnershipIndex(
    std::vector<LogicalTensorShard> manifest, std::size_t world_size,
    std::uint64_t state_generation, std::uint64_t fingerprint,
    std::vector<std::size_t> block_ids,
    std::vector<std::vector<std::size_t>> shard_ordinals_by_block)
    : manifest_(std::move(manifest)),
      world_size_(world_size),
      state_generation_(state_generation),
      fingerprint_(fingerprint),
      block_ids_(std::move(block_ids)),
      shard_ordinals_by_block_(std::move(shard_ordinals_by_block)) {}

std::size_t DistributedTensorOwnershipIndex::world_size() const noexcept {
  return world_size_;
}

std::uint64_t
DistributedTensorOwnershipIndex::state_generation() const noexcept {
  return state_generation_;
}

std::uint64_t DistributedTensorOwnershipIndex::fingerprint() const noexcept {
  return fingerprint_;
}

const std::vector<std::size_t> &
DistributedTensorOwnershipIndex::block_ids() const noexcept {
  return block_ids_;
}

bool DistributedTensorOwnershipIndex::MatchesManifest(
    const std::vector<LogicalTensorShard> &manifest, std::size_t world_size,
    std::uint64_t state_generation) const noexcept {
  if (world_size != world_size_ || state_generation != state_generation_ ||
      manifest.size() != manifest_.size()) {
    return false;
  }
  for (std::size_t ordinal = 0; ordinal < manifest.size(); ++ordinal) {
    if (!SameShard(manifest_[ordinal], manifest[ordinal])) return false;
  }
  return true;
}

DistributedTensorElementOwner DistributedTensorOwnershipIndex::Locate(
    std::size_t block_id,
    const std::vector<std::size_t> &coordinate) const {
  if (coordinate.size() != 3) {
    throw sam::local::LocalInputError(
        "distributed tensor coordinates must have rank three");
  }
  return LocateRankThree(
      block_id, {coordinate[0], coordinate[1], coordinate[2]});
}

DistributedTensorElementOwner
DistributedTensorOwnershipIndex::LocateRankThree(
    std::size_t block_id,
    const std::array<std::size_t, 3> &coordinate) const {
  const auto block =
      std::lower_bound(block_ids_.begin(), block_ids_.end(), block_id);
  if (block == block_ids_.end() || *block != block_id) {
    throw sam::local::LocalInputError(
        "distributed tensor coordinate names an unknown block");
  }
  const auto group = static_cast<std::size_t>(block - block_ids_.begin());
  for (const auto ordinal : shard_ordinals_by_block_[group]) {
    const auto &shard = manifest_[ordinal];
    if (Contains(shard.logical_range(), coordinate)) {
      return {shard.owner_rank(), ordinal,
              RowMajorOffset(shard.logical_range(), coordinate)};
    }
  }
  throw sam::local::LocalInputError(
      "distributed tensor coordinate is outside the block shape");
}

DistributedTensorOwnershipIndex BuildDistributedTensorOwnershipIndex(
    const std::vector<LogicalTensorShard> &manifest, std::size_t world_size,
    std::uint64_t state_generation) {
  ValidateLogicalTensorManifest(manifest, world_size, state_generation);
  for (const auto &shard : manifest) {
    if (shard.global_shape().rank() != 3) {
      throw sam::local::LocalInputError(
          "distributed within-block tensors must have rank three");
    }
  }

  std::vector<std::size_t> order(manifest.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::sort(order.begin(), order.end(), [&](std::size_t left,
                                            std::size_t right) {
    if (manifest[left].block_id() != manifest[right].block_id()) {
      return manifest[left].block_id() < manifest[right].block_id();
    }
    return manifest[left].shard_id() < manifest[right].shard_id();
  });

  std::vector<std::size_t> block_ids;
  std::vector<std::vector<std::size_t>> ordinals;
  for (const auto ordinal : order) {
    if (block_ids.empty() || block_ids.back() != manifest[ordinal].block_id()) {
      block_ids.push_back(manifest[ordinal].block_id());
      ordinals.emplace_back();
    }
    ordinals.back().push_back(ordinal);
  }
  const auto fingerprint =
      OwnershipFingerprint(manifest, world_size, state_generation, order);
  return DistributedTensorOwnershipIndex(
      manifest, world_size, state_generation, fingerprint,
      std::move(block_ids), std::move(ordinals));
}

}  // namespace sam::distributed

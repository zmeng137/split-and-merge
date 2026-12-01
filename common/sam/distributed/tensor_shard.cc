#include "distributed/tensor_shard.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <unordered_set>
#include <utility>

namespace sam::distributed {
namespace {

std::size_t ScalarBytes(DistributedScalarType scalar_type) {
  switch (scalar_type) {
    case DistributedScalarType::kComplex128:
      return sizeof(sam::Complex);
  }
  throw sam::local::LocalInputError("unknown distributed scalar type");
}

void ValidateRangeInsideShape(const TensorShape &shape,
                              const TensorIndexRange &range) {
  if (range.begin().size() != shape.rank() ||
      range.extent().size() != shape.rank()) {
    throw sam::local::LocalInputError(
        "tensor range rank must match the global shape");
  }
  for (std::size_t axis = 0; axis < shape.rank(); ++axis) {
    if (range.extent()[axis] == 0 ||
        range.begin()[axis] > shape.extents()[axis] ||
        range.extent()[axis] >
            shape.extents()[axis] - range.begin()[axis]) {
      throw sam::local::LocalInputError(
          "tensor range must be non-empty and inside the global shape");
    }
  }
}

void HashByte(unsigned char byte, std::uint64_t *hash) noexcept {
  *hash ^= static_cast<std::uint64_t>(byte);
  *hash *= UINT64_C(1099511628211);
}

void HashDouble(double value, std::uint64_t *hash) noexcept {
  static_assert(sizeof(double) == sizeof(std::uint64_t),
                "complex128 checksum requires IEEE-754 binary64 storage");
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  for (unsigned shift = 0; shift < 64; shift += 8) {
    HashByte(static_cast<unsigned char>((bits >> shift) & UINT64_C(0xff)),
             hash);
  }
}

bool SameShape(const TensorShape &left, const TensorShape &right) noexcept {
  return left.scalar_type() == right.scalar_type() &&
         left.extents() == right.extents();
}

bool RangesOverlap(const TensorIndexRange &left,
                   const TensorIndexRange &right) noexcept {
  for (std::size_t axis = 0; axis < left.begin().size(); ++axis) {
    const auto left_end = left.begin()[axis] + left.extent()[axis];
    const auto right_end = right.begin()[axis] + right.extent()[axis];
    if (left_end <= right.begin()[axis] || right_end <= left.begin()[axis]) {
      return false;
    }
  }
  return true;
}

}  // namespace

TensorShape::TensorShape(std::vector<std::size_t> extents,
                         std::size_t element_count, std::size_t byte_count,
                         DistributedScalarType scalar_type)
    : extents_(std::move(extents)),
      element_count_(element_count),
      byte_count_(byte_count),
      scalar_type_(scalar_type) {}

const std::vector<std::size_t> &TensorShape::extents() const noexcept {
  return extents_;
}
std::size_t TensorShape::rank() const noexcept { return extents_.size(); }
std::size_t TensorShape::element_count() const noexcept {
  return element_count_;
}
std::size_t TensorShape::byte_count() const noexcept { return byte_count_; }
DistributedScalarType TensorShape::scalar_type() const noexcept {
  return scalar_type_;
}

TensorIndexRange::TensorIndexRange(std::vector<std::size_t> begin,
                                   std::vector<std::size_t> extent,
                                   std::size_t element_count)
    : begin_(std::move(begin)),
      extent_(std::move(extent)),
      element_count_(element_count) {}

const std::vector<std::size_t> &TensorIndexRange::begin() const noexcept {
  return begin_;
}
const std::vector<std::size_t> &TensorIndexRange::extent() const noexcept {
  return extent_;
}
std::size_t TensorIndexRange::element_count() const noexcept {
  return element_count_;
}

LogicalTensorShard::LogicalTensorShard(
    std::size_t shard_id, std::size_t block_id, std::uint64_t generation,
    const TensorShape &global_shape, const TensorIndexRange &logical_range,
    std::string process_group_id, std::size_t owner_rank,
    std::uint64_t checksum)
    : shard_id_(shard_id),
      block_id_(block_id),
      generation_(generation),
      global_shape_(global_shape),
      logical_range_(logical_range),
      process_group_id_(std::move(process_group_id)),
      owner_rank_(owner_rank),
      checksum_(checksum) {}

std::size_t LogicalTensorShard::shard_id() const noexcept { return shard_id_; }
std::size_t LogicalTensorShard::block_id() const noexcept { return block_id_; }
std::uint64_t LogicalTensorShard::generation() const noexcept {
  return generation_;
}
const TensorShape &LogicalTensorShard::global_shape() const noexcept {
  return global_shape_;
}
const TensorIndexRange &LogicalTensorShard::logical_range() const noexcept {
  return logical_range_;
}
DistributedScalarType LogicalTensorShard::scalar_type() const noexcept {
  return global_shape_.scalar_type();
}
const std::string &LogicalTensorShard::process_group_id() const noexcept {
  return process_group_id_;
}
std::size_t LogicalTensorShard::owner_rank() const noexcept {
  return owner_rank_;
}
std::uint64_t LogicalTensorShard::checksum() const noexcept {
  return checksum_;
}

TensorShape BuildTensorShape(std::vector<std::size_t> extents,
                             DistributedScalarType scalar_type) {
  const auto scalar_bytes = ScalarBytes(scalar_type);
  if (extents.empty()) {
    throw sam::local::LocalInputError("tensor shape rank must be positive");
  }
  for (const auto extent : extents) {
    if (extent == 0) {
      throw sam::local::LocalInputError(
          "tensor shape extents must be positive");
    }
  }
  std::size_t element_count = 1;
  for (const auto extent : extents) {
    element_count = sam::local::CheckedMultiply({element_count, extent});
  }
  const auto byte_count =
      sam::local::CheckedMultiply({element_count, scalar_bytes});
  return TensorShape(std::move(extents), element_count, byte_count,
                     scalar_type);
}

TensorIndexRange BuildTensorIndexRange(const TensorShape &shape,
                                       std::vector<std::size_t> begin,
                                       std::vector<std::size_t> extent) {
  if (begin.size() != shape.rank() || extent.size() != shape.rank()) {
    throw sam::local::LocalInputError(
        "tensor range rank must match the global shape");
  }
  std::size_t element_count = 1;
  for (std::size_t axis = 0; axis < shape.rank(); ++axis) {
    if (extent[axis] == 0 || begin[axis] > shape.extents()[axis] ||
        extent[axis] > shape.extents()[axis] - begin[axis]) {
      throw sam::local::LocalInputError(
          "tensor range must be non-empty and inside the global shape");
    }
    element_count =
        sam::local::CheckedMultiply({element_count, extent[axis]});
  }
  return TensorIndexRange(std::move(begin), std::move(extent), element_count);
}

LogicalTensorShard BuildLogicalTensorShard(LogicalTensorShardInput input) {
  ScalarBytes(input.global_shape.scalar_type());
  ValidateRangeInsideShape(input.global_shape, input.logical_range);
  if (input.process_group_id.empty()) {
    throw sam::local::LocalInputError(
        "logical tensor shard process-group identity must be non-empty");
  }
  return LogicalTensorShard(
      input.shard_id, input.block_id, input.generation, input.global_shape,
      input.logical_range, std::move(input.process_group_id), input.owner_rank,
      input.checksum);
}

void ValidateLogicalTensorManifest(
    const std::vector<LogicalTensorShard> &manifest, std::size_t world_size,
    std::uint64_t state_generation) {
  if (world_size == 0 || manifest.empty() ||
      manifest.size() > kMaxLogicalTensorShards) {
    throw sam::local::LocalInputError(
        "logical tensor manifest size and world size must be valid");
  }

  const auto &process_group_id = manifest.front().process_group_id();
  std::unordered_set<std::size_t> shard_ids;
  shard_ids.reserve(manifest.size());
  for (const auto &shard : manifest) {
    if (shard.generation() != state_generation ||
        shard.process_group_id() != process_group_id ||
        shard.owner_rank() >= world_size ||
        !shard_ids.insert(shard.shard_id()).second) {
      throw sam::local::LocalInputError(
          "logical tensor manifest identity is inconsistent");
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

  std::size_t group_begin = 0;
  while (group_begin < order.size()) {
    const auto block_id = manifest[order[group_begin]].block_id();
    const auto &shape = manifest[order[group_begin]].global_shape();
    std::size_t covered_elements = 0;
    std::size_t group_end = group_begin;
    while (group_end < order.size() &&
           manifest[order[group_end]].block_id() == block_id) {
      const auto &current = manifest[order[group_end]];
      if (!SameShape(shape, current.global_shape())) {
        throw sam::local::LocalInputError(
            "all shards of one block must share a global shape");
      }
      for (std::size_t previous = group_begin; previous < group_end;
           ++previous) {
        if (RangesOverlap(current.logical_range(),
                          manifest[order[previous]].logical_range())) {
          throw sam::local::LocalInputError(
              "logical tensor shard ranges must not overlap");
        }
      }
      covered_elements = sam::local::CheckedAdd(
          {covered_elements, current.logical_range().element_count()});
      ++group_end;
    }
    if (covered_elements != shape.element_count()) {
      throw sam::local::LocalInputError(
          "logical tensor shards must cover each block exactly");
    }
    group_begin = group_end;
  }
}

std::uint64_t ComputeComplex128Checksum(
    const std::vector<sam::Complex> &payload) {
#ifdef SAM_REGROUP_INTEGRITY_TEST_HOOKS
  extern std::size_t g_regroup_integrity_checksum_elements;
  g_regroup_integrity_checksum_elements += payload.size();
#endif
  std::uint64_t hash = UINT64_C(14695981039346656037);
  for (const auto &value : payload) {
    HashDouble(value.real(), &hash);
    HashDouble(value.imag(), &hash);
  }
  return hash;
}

bool TryComputeFiniteComplex128Checksum(
    const std::vector<sam::Complex> &payload,
    std::uint64_t *checksum) noexcept {
#ifdef SAM_REGROUP_INTEGRITY_TEST_HOOKS
  extern std::size_t g_regroup_integrity_checksum_elements;
  g_regroup_integrity_checksum_elements += payload.size();
#endif
  if (checksum == nullptr) return false;
  *checksum = 0;
  std::uint64_t hash = UINT64_C(14695981039346656037);
  for (const auto &value : payload) {
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
      return false;
    }
    HashDouble(value.real(), &hash);
    HashDouble(value.imag(), &hash);
  }
  *checksum = hash;
  return true;
}

}  // namespace sam::distributed

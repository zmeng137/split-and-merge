#ifndef SAM_DISTRIBUTED_TENSOR_SHARD_H_
#define SAM_DISTRIBUTED_TENSOR_SHARD_H_

#include "contracts/sam_types.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sam::distributed {

inline constexpr std::size_t kMaxLogicalTensorShards = 4096;

/// Scalar storage type of one distributed logical tensor.
enum class DistributedScalarType { kComplex128 };

/// Immutable global tensor shape with checked element and byte counts.
class TensorShape {
 public:
  TensorShape(const TensorShape &) = default;
  TensorShape &operator=(const TensorShape &) = default;
  TensorShape(TensorShape &&) = delete;
  TensorShape &operator=(TensorShape &&) = delete;

  const std::vector<std::size_t> &extents() const noexcept;
  std::size_t rank() const noexcept;
  std::size_t element_count() const noexcept;
  std::size_t byte_count() const noexcept;
  DistributedScalarType scalar_type() const noexcept;

 private:
  TensorShape(std::vector<std::size_t> extents, std::size_t element_count,
              std::size_t byte_count, DistributedScalarType scalar_type);
  friend TensorShape BuildTensorShape(
      std::vector<std::size_t>, DistributedScalarType);

  std::vector<std::size_t> extents_;
  std::size_t element_count_;
  std::size_t byte_count_;
  DistributedScalarType scalar_type_;
};

/// Builds a positive-rank checked tensor shape.
TensorShape BuildTensorShape(std::vector<std::size_t> extents,
                             DistributedScalarType scalar_type);

/// Immutable half-open multidimensional hyperrectangle within one shape.
class TensorIndexRange {
 public:
  TensorIndexRange(const TensorIndexRange &) = default;
  TensorIndexRange &operator=(const TensorIndexRange &) = default;
  TensorIndexRange(TensorIndexRange &&) = delete;
  TensorIndexRange &operator=(TensorIndexRange &&) = delete;

  const std::vector<std::size_t> &begin() const noexcept;
  const std::vector<std::size_t> &extent() const noexcept;
  std::size_t element_count() const noexcept;

 private:
  TensorIndexRange(std::vector<std::size_t> begin,
                   std::vector<std::size_t> extent,
                   std::size_t element_count);
  friend TensorIndexRange BuildTensorIndexRange(
      const TensorShape &, std::vector<std::size_t>,
      std::vector<std::size_t>);

  std::vector<std::size_t> begin_;
  std::vector<std::size_t> extent_;
  std::size_t element_count_;
};

/// Builds a checked non-empty range inside `shape`.
TensorIndexRange BuildTensorIndexRange(
    const TensorShape &shape, std::vector<std::size_t> begin,
    std::vector<std::size_t> extent);

/// Raw identity for one logical tensor shard.
struct LogicalTensorShardInput {
  std::size_t shard_id;
  std::size_t block_id;
  std::uint64_t generation;
  TensorShape global_shape;
  TensorIndexRange logical_range;
  std::string process_group_id;
  std::size_t owner_rank;
  std::uint64_t checksum;
};

/// Immutable logical shard identity independent of a physical buffer address.
class LogicalTensorShard {
 public:
  LogicalTensorShard(const LogicalTensorShard &) = default;
  LogicalTensorShard &operator=(const LogicalTensorShard &) = default;
  LogicalTensorShard(LogicalTensorShard &&) = delete;
  LogicalTensorShard &operator=(LogicalTensorShard &&) = delete;

  std::size_t shard_id() const noexcept;
  std::size_t block_id() const noexcept;
  std::uint64_t generation() const noexcept;
  const TensorShape &global_shape() const noexcept;
  const TensorIndexRange &logical_range() const noexcept;
  DistributedScalarType scalar_type() const noexcept;
  const std::string &process_group_id() const noexcept;
  std::size_t owner_rank() const noexcept;
  std::uint64_t checksum() const noexcept;

 private:
  LogicalTensorShard(std::size_t shard_id, std::size_t block_id,
                     std::uint64_t generation, const TensorShape &global_shape,
                     const TensorIndexRange &logical_range,
                     std::string process_group_id, std::size_t owner_rank,
                     std::uint64_t checksum);
  friend LogicalTensorShard BuildLogicalTensorShard(
      LogicalTensorShardInput);

  std::size_t shard_id_;
  std::size_t block_id_;
  std::uint64_t generation_;
  TensorShape global_shape_;
  TensorIndexRange logical_range_;
  std::string process_group_id_;
  std::size_t owner_rank_;
  std::uint64_t checksum_;
};

/// Validates the shape/range binding and constructs one logical shard.
LogicalTensorShard BuildLogicalTensorShard(LogicalTensorShardInput input);

/// Validates complete, pairwise-disjoint ownership for every block tensor.
void ValidateLogicalTensorManifest(
    const std::vector<LogicalTensorShard> &manifest,
    std::size_t world_size, std::uint64_t state_generation);

/// Computes the canonical little-endian FNV-1a checksum of complex payload.
std::uint64_t ComputeComplex128Checksum(
    const std::vector<sam::Complex> &payload);

/// Validates finite complex values while computing the canonical checksum.
/// Returns false and stores zero when the output is null or a value is not
/// finite. The checksum is identical to ComputeComplex128Checksum on success.
bool TryComputeFiniteComplex128Checksum(
    const std::vector<sam::Complex> &payload,
    std::uint64_t *checksum) noexcept;

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_TENSOR_SHARD_H_

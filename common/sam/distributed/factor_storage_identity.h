#ifndef SAM_DISTRIBUTED_FACTOR_STORAGE_IDENTITY_H_
#define SAM_DISTRIBUTED_FACTOR_STORAGE_IDENTITY_H_

#include "distributed/distributed_block_mps.h"

namespace sam::distributed {

struct StorageFactorInput final {
  std::size_t factor_id;
  std::vector<std::size_t> physical_site_ids;
};

/// Explicit binding to a logical authority; factors never redefine that authority.
struct FactorStorageIdentityInput final {
  std::uint64_t logical_partition_fingerprint;
  std::uint64_t logical_partition_generation;
  std::string source_circuit_fingerprint;
  std::vector<StorageFactorInput> ordered_factors;
};

struct LogicalBlockFactorRange final {
  std::size_t logical_block_id;
  std::size_t factor_begin;
  std::size_t factor_count;
};

enum class FactorBoundaryKind { kHidden, kLogical };

struct FactorStorageBoundary final {
  std::size_t left_factor_id;
  std::size_t right_factor_id;
  FactorBoundaryKind kind;
};

/// Immutable validated refinement metadata, independent of ranks and retention.
/// The caller supplies a logical authority from an authenticated state. This
/// checks its storage binding and geometry, not the authenticity of a circuit.
/// The fingerprint is a deterministic identity checksum, not a signature.
class FactorStorageIdentity final {
 public:
  static FactorStorageIdentity Create(
      DistributedPartitionIdentityInput logical_authority,
      FactorStorageIdentityInput storage);

  const DistributedPartitionIdentityInput& logical_partition() const noexcept {
    return logical_partition_;
  }
  const std::vector<StorageFactorInput>& ordered_factors() const noexcept {
    return factors_;
  }
  const std::vector<LogicalBlockFactorRange>& logical_block_ranges() const noexcept {
    return ranges_;
  }
  const std::vector<FactorStorageBoundary>& boundaries() const noexcept {
    return boundaries_;
  }
  std::uint64_t fingerprint() const noexcept { return fingerprint_; }

 private:
  FactorStorageIdentity(DistributedPartitionIdentityInput logical,
                        std::vector<StorageFactorInput> factors,
                        std::vector<LogicalBlockFactorRange> ranges,
                        std::vector<FactorStorageBoundary> boundaries,
                        std::uint64_t fingerprint);
  DistributedPartitionIdentityInput logical_partition_;
  std::vector<StorageFactorInput> factors_;
  std::vector<LogicalBlockFactorRange> ranges_;
  std::vector<FactorStorageBoundary> boundaries_;
  std::uint64_t fingerprint_;
};

}  // namespace sam::distributed
#endif

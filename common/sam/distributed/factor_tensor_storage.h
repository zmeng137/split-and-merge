#ifndef SAM_DISTRIBUTED_FACTOR_TENSOR_STORAGE_H_
#define SAM_DISTRIBUTED_FACTOR_TENSOR_STORAGE_H_
#include "distributed/distributed_block_mps.h"
#include <memory>

namespace sam::distributed {
namespace detail { class FactorDenseImportAccess; class FactorResidentChildAccess; }
class FactorSourceLayoutPlan;
class ActiveBitsFactorizationPlan;
class OrthogonalizationPlan;
class FactorRetainedAxisBridge;
class ResidentFactorBackTransformResult;
class ResidentScalarFactorOutput;
class ResidentOwnerFactorBackTransformResult;
class FactorResidentChildResult;
class CollectiveTransport;
using FactorObjectId = std::uint64_t;

// Original physical shard identities, including cyclic pieces, are retained.
// No method packs or expands a logical block. Handles retain the exact lease.
class ImmutableFactorTensor final {
 public:
  struct Input {
    FactorObjectId object_id;
    std::uint64_t object_version;
    std::size_t factor_id;
    std::vector<std::size_t> ordered_physical_sites;
    std::vector<LogicalTensorShard> pieces;
    std::vector<std::size_t> local_site_to_physical_bit;
  };
  static ImmutableFactorTensor Seal(Input, std::size_t logical_rank,
      std::size_t world_size, std::vector<LeasedLocalTensorShardInput>,
      const std::shared_ptr<sam::local::MemoryLedger>&);
  FactorObjectId object_id() const noexcept;
  std::uint64_t object_version() const noexcept;
  std::size_t factor_id() const noexcept;
  const std::vector<std::size_t>& ordered_physical_sites() const noexcept;
  const std::vector<std::size_t>& local_site_to_physical_bit() const noexcept;
  const std::vector<LogicalTensorShard>& pieces() const noexcept;
  std::size_t local_piece_count() const noexcept;
  std::size_t logical_rank() const noexcept;
  std::size_t world_size() const noexcept;
  const std::shared_ptr<sam::local::MemoryLedger>& memory_ledger() const noexcept;
  const LogicalTensorShard& local_piece(std::size_t) const;
  const std::vector<sam::Complex>& local_payload(std::size_t) const;
  std::size_t local_resident_bytes() const noexcept;
  std::uint64_t fingerprint() const noexcept;
  void ValidatePayloads() const;
 private:
  struct Data;
  explicit ImmutableFactorTensor(std::shared_ptr<const Data>);
  std::shared_ptr<const Data> data_;
  friend class detail::FactorDenseImportAccess;
  friend class detail::FactorResidentChildAccess;
};

class ImmutableFactorDiagonal final {
 public:
  static ImmutableFactorDiagonal Seal(FactorObjectId, LeasedBuffer<double>,
      const std::shared_ptr<sam::local::MemoryLedger>&);
  FactorObjectId object_id() const noexcept;
  const std::vector<double>& values() const noexcept;
  const std::shared_ptr<sam::local::MemoryLedger>& memory_ledger() const noexcept;
  std::uint64_t fingerprint() const noexcept;
  void ValidatePayload() const;
 private:
  struct Data;
  explicit ImmutableFactorDiagonal(std::shared_ptr<const Data>);
  std::shared_ptr<const Data> data_;
  friend class detail::FactorDenseImportAccess;
};
// Pure metadata validation/hash for bounded readers; never seals tensor payload.
std::uint64_t ComputeFactorTensorMetadataFingerprint(
    const ImmutableFactorTensor::Input&,std::size_t world_size);
FactorResidentChildResult BuildFactorResidentChild(const FactorSourceLayoutPlan&,
    const ActiveBitsFactorizationPlan&,const OrthogonalizationPlan&,
    const FactorRetainedAxisBridge&,ResidentFactorBackTransformResult&&,CollectiveTransport&);
FactorResidentChildResult BuildFactorResidentChild(const FactorSourceLayoutPlan&,
    const FactorRetainedAxisBridge&,ResidentScalarFactorOutput&&,CollectiveTransport&);
FactorResidentChildResult BuildFactorResidentChild(const FactorSourceLayoutPlan&,
    const ActiveBitsFactorizationPlan&,const FactorRetainedAxisBridge&,
    ResidentOwnerFactorBackTransformResult&&,CollectiveTransport&);
namespace detail {
// Private staging seam. Only the child bridge may temporarily borrow an Apply
// payload while its candidate is hidden, then attach its preallocated owner.
class FactorResidentChildAccess final {
 private:
  friend FactorResidentChildResult sam::distributed::BuildFactorResidentChild(
      const FactorSourceLayoutPlan&,const FactorRetainedAxisBridge&,
      ResidentScalarFactorOutput&&,CollectiveTransport&);
  friend FactorResidentChildResult sam::distributed::BuildFactorResidentChild(
      const FactorSourceLayoutPlan&,const ActiveBitsFactorizationPlan&,
      const FactorRetainedAxisBridge&,ResidentOwnerFactorBackTransformResult&&,CollectiveTransport&);
  static ImmutableFactorTensor Prepare(ImmutableFactorTensor::Input,std::size_t,std::size_t,
      std::shared_ptr<const void>,const std::vector<sam::Complex>&,std::size_t,
      const std::shared_ptr<sam::local::MemoryLedger>&);
  static void Attach(ImmutableFactorTensor&,const std::vector<sam::Complex>&) noexcept;
  static ImmutableFactorTensor Prepare(ImmutableFactorTensor::Input,std::size_t,std::size_t,
      std::shared_ptr<const void>,const std::vector<std::vector<sam::Complex>>&,std::size_t,
      const std::shared_ptr<sam::local::MemoryLedger>&);
  static void Attach(ImmutableFactorTensor&,const std::vector<std::vector<sam::Complex>>&) noexcept;
  friend FactorResidentChildResult sam::distributed::BuildFactorResidentChild(
      const FactorSourceLayoutPlan&,const ActiveBitsFactorizationPlan&,const OrthogonalizationPlan&,
      const FactorRetainedAxisBridge&,ResidentFactorBackTransformResult&&,CollectiveTransport&);
};
// Narrow bridge: retains each existing immutable storage and its reservation.
// Only the final import consumes the dense state, after collective acceptance.
class FactorDenseImportAccess final {
 public:
  static std::shared_ptr<DistributedCommitControl> Control(const DistributedBlockMps&);
  static ImmutableFactorTensor Tensor(const DistributedBlockMps&, std::size_t block_index);
  // Reinterpret only metadata after proving raw_sites[map[pos]] == original_sites[pos].
  // Payloads retain their exact immutable raw storage and original reservations.
  static ImmutableFactorTensor Tensor(const DistributedBlockMps&, std::size_t block_index,
      const std::vector<std::size_t>& original_sites,
      const std::vector<std::size_t>& local_site_to_physical_bit);
  static ImmutableFactorDiagonal Diagonal(const DistributedBlockMps&, std::size_t bond_index);
};
}
}  // namespace sam::distributed
#endif



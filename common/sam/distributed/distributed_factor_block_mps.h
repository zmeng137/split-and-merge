#ifndef SAM_DISTRIBUTED_DISTRIBUTED_FACTOR_BLOCK_MPS_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_FACTOR_BLOCK_MPS_H_
#include "distributed/factor_storage_identity.h"
#include "distributed/factor_tensor_storage.h"
#include <variant>
#include <atomic>

namespace sam::distributed {
namespace detail { struct FactorStateData; struct FactorCommitControl; class FactorCheckpointRecoveryAccess; class FactorProductBootstrapAccess; }
class CollectiveTransport;
class FactorDenseImportPlan;
class FactorGenerationSnapshot;
class FactorSuccessorCandidate;
struct FactorCommitReceipt;
struct FactorProgress final {
  std::size_t layer_ordinal = 0;
  // Count in execution-wave order; canonical ordinals need not be contiguous.
  std::size_t completed_task_prefix = 0;
  std::size_t completed_wave_count = 0;
};
struct FactorStateLimits final {
  std::size_t max_metadata_bytes = 1024 * 1024;
  std::size_t max_factors = 4096;
  std::size_t max_pieces = kMaxLogicalTensorShards;
  std::size_t max_gate_occurrences = 65536;
};
struct FactorGateOccurrence final {
  std::size_t layer_ordinal;
  std::size_t task_ordinal;
  std::vector<std::size_t> ordered_physical_endpoints;
  std::variant<sam::Matrix2, sam::Matrix4> matrix;
};
class DistributedFactorBlockMps final {
 public:
  DistributedFactorBlockMps(DistributedFactorBlockMps&&) noexcept = default;
  DistributedFactorBlockMps& operator=(DistributedFactorBlockMps&&) noexcept = default;
  DistributedFactorBlockMps(const DistributedFactorBlockMps&) = delete;
  DistributedFactorBlockMps& operator=(const DistributedFactorBlockMps&) = delete;
  const FactorStorageIdentity& storage_identity() const noexcept;
  const std::vector<ImmutableFactorTensor>& factors() const noexcept;
  const std::vector<ImmutableFactorDiagonal>& diagonals() const noexcept;
  const std::vector<FactorGateOccurrence>& gate_tape() const noexcept;
  std::uint64_t state_generation() const noexcept;
  std::uint64_t partition_generation() const noexcept;
  std::uint64_t representation_revision() const noexcept;
  std::uint64_t fingerprint() const noexcept;
  std::size_t logical_rank() const noexcept;
  std::size_t world_size() const noexcept;
  const std::string& process_group_id() const noexcept;
  const FactorProgress& progress() const noexcept;
  std::size_t metadata_reserved_bytes() const noexcept;
  const std::shared_ptr<sam::local::MemoryLedger>& memory_ledger() const noexcept;
 private:
  DistributedFactorBlockMps(std::shared_ptr<const detail::FactorStateData>,
      std::shared_ptr<detail::FactorCommitControl>);
  std::shared_ptr<const detail::FactorStateData> data_;
  std::shared_ptr<detail::FactorCommitControl> control_;
  friend class detail::FactorCheckpointRecoveryAccess;
  friend class detail::FactorProductBootstrapAccess;
  friend DistributedFactorBlockMps ImportDenseFactorState(DistributedBlockMps&&,
      const FactorDenseImportPlan&, CollectiveTransport&);
  friend FactorGenerationSnapshot BindFactorGenerationSnapshot(
      const DistributedFactorBlockMps&, CollectiveTransport&);
  friend FactorCommitReceipt CommitFactorSuccessor(DistributedFactorBlockMps*,
      FactorSuccessorCandidate&&, CollectiveTransport&);
};
namespace detail {
struct FactorCommitControl final { std::atomic<bool> leased{false}; };
void FactorRequire(bool,const char*);
void FactorHashWord(std::uint64_t&,std::uint64_t) noexcept;
void FactorHashText(std::uint64_t&,const std::string&) noexcept;
void HashGate(std::uint64_t&,const FactorGateOccurrence&);
struct FactorStateData final {
  std::shared_ptr<sam::local::MemoryLedger> ledger;
  sam::local::MemoryReservation metadata;
  FactorStorageIdentity identity;
  std::vector<ImmutableFactorTensor> factors;
  std::vector<ImmutableFactorDiagonal> diagonals;
  std::vector<FactorGateOccurrence> gates;
  std::uint64_t state_generation,revision,fingerprint=0;
  FactorProgress progress;
  FactorStateLimits limits;
  std::size_t rank,world;
  std::string process_group;
  FactorStateData(const FactorStorageIdentity&,const std::vector<ImmutableFactorTensor>&,
      const std::vector<ImmutableFactorDiagonal>&,const std::vector<FactorGateOccurrence>&,
      std::uint64_t,std::uint64_t,FactorProgress,FactorStateLimits,
      std::size_t,std::size_t,const std::string&,const std::shared_ptr<sam::local::MemoryLedger>&);
  static std::size_t EstimateMetadata(const FactorStorageIdentity&,
      const std::vector<ImmutableFactorTensor>&,const std::vector<FactorGateOccurrence>&);
};
void ValidateFactorData(const FactorStateData&);
}
}  // namespace sam::distributed
#endif




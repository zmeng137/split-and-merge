#ifndef SAM_DISTRIBUTED_DISTRIBUTED_BLOCK_MPS_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_BLOCK_MPS_H_

#include "distributed/leased_buffer.h"
#include "distributed/distributed_native_storage.h"
#include "distributed/tensor_shard.h"
#include "local/memory_budget.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <utility>

namespace sam::distributed {

class DistributedCommitLease;
class DistributedMpsSuccessorCandidate;
class DistributedLayerWaveTransaction;
class DistributedNativeStateTransaction;
class CollectiveTransport;
class CommittedGenerationSnapshot;
CommittedGenerationSnapshot BindCommittedGenerationSnapshot(
    const class DistributedBlockMps &, CollectiveTransport &);

namespace detail {
class FactorDenseImportAccess;
class ExecutorTestPeer;
class PersistentRegroupStateBuilder;
class RegroupIntegrityTestPeer;
class LocalTensorShardStorage;
class DistributedSchmidtBondStorage;
class DistributedCommitControl;
bool TryAcquireDistributedCommitControl(
    const std::shared_ptr<DistributedCommitControl> &control) noexcept;
void ReleaseDistributedCommitControl(
    const std::shared_ptr<DistributedCommitControl> &control) noexcept;
std::shared_ptr<const LocalTensorShardStorage> AdoptLocalTensorShardStorage(
    std::vector<sam::Complex> payload,
    sam::local::MemoryReservation reservation);
std::shared_ptr<const DistributedSchmidtBondStorage>
AdoptDistributedSchmidtBondStorage(
    std::vector<double> singular_values,
    sam::local::MemoryReservation reservation);
}

/// One canonical block and its ordered physical-site membership.
struct DistributedPartitionBlockInput {
  std::size_t block_id;
  std::vector<std::size_t> physical_site_ids;
};

/// Authenticated immutable identity for one fixed partition.
struct DistributedPartitionIdentityInput {
  std::uint64_t partition_fingerprint;
  std::uint64_t partition_generation;
  std::string source_circuit_fingerprint;
  std::vector<DistributedPartitionBlockInput> ordered_blocks;
};

/// Immutable formal partition identity bound to a distributed state.
class DistributedPartitionIdentity {
 public:
  DistributedPartitionIdentity(const DistributedPartitionIdentity &) = delete;
  DistributedPartitionIdentity &operator=(
      const DistributedPartitionIdentity &) = delete;

  std::uint64_t partition_fingerprint() const noexcept;
  std::uint64_t partition_generation() const noexcept;
  const std::string &source_circuit_fingerprint() const noexcept;
  const std::vector<DistributedPartitionBlockInput> &ordered_blocks()
      const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  DistributedPartitionIdentity(
      DistributedPartitionIdentityInput input,
      std::uint64_t fingerprint);
  friend class DistributedBlockMps;
  friend class DistributedMpsSuccessorCandidate;
  friend class DistributedLayerWaveTransaction;
  friend class DistributedNativeStateTransaction;

  std::uint64_t partition_fingerprint_;
  std::uint64_t partition_generation_;
  std::string source_circuit_fingerprint_;
  std::vector<DistributedPartitionBlockInput> ordered_blocks_;
  std::uint64_t fingerprint_;
};

/// Values supplied for one replicated Schmidt bond.
struct DistributedSchmidtBondInput {
  std::size_t left_block_id;
  std::size_t right_block_id;
  std::vector<double> singular_values;
};

/// Immutable replicated Schmidt values and their exact resident lease.
class DistributedSchmidtBond {
 public:
  DistributedSchmidtBond(DistributedSchmidtBond &&) noexcept = default;
  DistributedSchmidtBond &operator=(DistributedSchmidtBond &&) noexcept =
      default;
  DistributedSchmidtBond(const DistributedSchmidtBond &) = delete;
  DistributedSchmidtBond &operator=(const DistributedSchmidtBond &) = delete;

  std::size_t left_block_id() const noexcept;
  std::size_t right_block_id() const noexcept;
  std::uint64_t state_generation() const noexcept;
  const std::vector<double> &singular_values() const noexcept;
  std::uint64_t checksum() const noexcept;

 private:
  DistributedSchmidtBond(
      std::size_t left_block_id,
      std::size_t right_block_id,
      std::uint64_t state_generation,
      std::uint64_t checksum,
      std::shared_ptr<const detail::DistributedSchmidtBondStorage> storage);
  friend class DistributedBlockMps;
  friend class DistributedMpsSuccessorCandidate;
  friend class DistributedLayerWaveTransaction;
  friend class DistributedNativeStateTransaction;

  std::size_t left_block_id_;
  std::size_t right_block_id_;
  std::uint64_t state_generation_;
  std::uint64_t checksum_;
  std::shared_ptr<const detail::DistributedSchmidtBondStorage> storage_;
  friend class detail::FactorDenseImportAccess;
};

/// Payload supplied for one shard owned by the constructing logical rank.
struct LocalTensorShardInput {
  std::size_t shard_id;
  std::vector<sam::Complex> payload;
};

/// Already-accounted rank-local shard payload adopted without copying.
struct LeasedLocalTensorShardInput {
  std::size_t shard_id;
  LeasedBuffer<sam::Complex> payload;
};

/// Already-accounted replicated Schmidt payload adopted without copying.
struct LeasedDistributedSchmidtBondInput {
  std::size_t left_block_id;
  std::size_t right_block_id;
  LeasedBuffer<double> singular_values;
};

/// Rank-local owned payload bound to immutable logical shard metadata.
class LocalTensorShard {
 public:
  LocalTensorShard(LocalTensorShard &&) noexcept = default;
  LocalTensorShard &operator=(LocalTensorShard &&) noexcept = default;
  LocalTensorShard(const LocalTensorShard &) = delete;
  LocalTensorShard &operator=(const LocalTensorShard &) = delete;

  const LogicalTensorShard &logical() const noexcept;
 const std::vector<sam::Complex> &payload() const noexcept;

 private:
  LocalTensorShard(
      const LogicalTensorShard &logical,
      std::shared_ptr<const detail::LocalTensorShardStorage> storage);
  friend class DistributedBlockMps;
  friend class DistributedMpsSuccessorCandidate;
  friend class DistributedLayerWaveTransaction;
  friend class DistributedNativeStateTransaction;

  std::unique_ptr<LogicalTensorShard> logical_;
  std::shared_ptr<const detail::LocalTensorShardStorage> storage_;
  friend class detail::FactorDenseImportAccess;
};

/// One immutable generation of a distributed block MPS on one logical rank.
class DistributedBlockMps {
 public:
  static DistributedBlockMps Create(
      std::string source_circuit_fingerprint,
      std::uint64_t partition_generation,
      std::uint64_t state_generation,
      std::size_t logical_rank,
      std::size_t world_size,
      std::vector<LogicalTensorShard> manifest,
      std::vector<LocalTensorShardInput> local_payloads,
      const std::shared_ptr<sam::local::MemoryLedger> &ledger);

  /// Builds a transaction-capable state with authenticated partition/bonds.
  static DistributedBlockMps CreateFormal(
      DistributedPartitionIdentityInput partition,
      std::uint64_t state_generation,
      std::size_t logical_rank,
      std::size_t world_size,
      std::vector<LogicalTensorShard> manifest,
      std::vector<LocalTensorShardInput> local_payloads,
      std::vector<DistributedSchmidtBondInput> bonds,
      const std::shared_ptr<sam::local::MemoryLedger> &ledger);

  /// Adopts already-reserved local tensors and Schmidt values without copying.
  /// Every lease must be resident, exact-sized, and belong to `ledger`.
  static DistributedBlockMps CreateFormalLeased(
      DistributedPartitionIdentityInput partition,
      std::uint64_t state_generation,
      std::size_t logical_rank,
      std::size_t world_size,
      std::vector<LogicalTensorShard> manifest,
      std::vector<LeasedLocalTensorShardInput> local_payloads,
      std::vector<LeasedDistributedSchmidtBondInput> bonds,
      const std::shared_ptr<sam::local::MemoryLedger> &ledger);

  DistributedBlockMps(DistributedBlockMps &&) noexcept = default;
  DistributedBlockMps &operator=(DistributedBlockMps &&) noexcept = default;
  DistributedBlockMps(const DistributedBlockMps &) = delete;
  DistributedBlockMps &operator=(const DistributedBlockMps &) = delete;

  const std::string &source_circuit_fingerprint() const noexcept;
  std::uint64_t partition_generation() const noexcept;
  std::uint64_t state_generation() const noexcept;
  std::size_t logical_rank() const noexcept;
  std::size_t world_size() const noexcept;
  const std::string &process_group_id() const noexcept;
  const std::vector<LogicalTensorShard> &manifest() const;
  const std::vector<LocalTensorShard> &local_shards() const;
  DistributedMpsStorageKind storage_kind() const noexcept {
    return native_storage_ ? DistributedMpsStorageKind::kNativeBlocks : DistributedMpsStorageKind::kCanonicalShards;
  }
  const std::shared_ptr<const DistributedNativeMpsStorage>& native_storage() const noexcept { return native_storage_; }
  std::uint64_t storage_fingerprint() const noexcept;
  // Bridge allocations use the formal state's ledger and admission limits.
  const std::shared_ptr<sam::local::MemoryLedger>& memory_ledger() const noexcept {
    return ledger_;
  }
  bool formal_bound() const noexcept;
  const DistributedPartitionIdentity *partition_identity() const noexcept;
  const std::vector<DistributedSchmidtBond> &bonds() const noexcept;
  std::size_t local_resident_bytes() const noexcept;

 private:
  // Only the regroup transaction can seal a completed, exclusively owned buffer.
  // The seal never exposes mutable storage; a checksum alone is not a receipt.
  class ValidatedRegroupPayload {
   public:
    ValidatedRegroupPayload(ValidatedRegroupPayload&&) noexcept = default;
    ValidatedRegroupPayload& operator=(ValidatedRegroupPayload&&) noexcept = default;
    ValidatedRegroupPayload(const ValidatedRegroupPayload&) = delete;
    ValidatedRegroupPayload& operator=(const ValidatedRegroupPayload&) = delete;
    std::uint64_t checksum() const noexcept { return checksum_; }
   private:
    friend class DistributedBlockMps;
    ValidatedRegroupPayload(LeasedBuffer<sam::Complex> payload,
                            std::uint64_t checksum, const LogicalTensorShard& identity)
        : payload_(std::move(payload)), checksum_(checksum), identity_(new LogicalTensorShard(identity)) {}
    LeasedBuffer<sam::Complex> payload_;
    std::uint64_t checksum_;
    std::unique_ptr<const LogicalTensorShard> identity_;
  };
  using ValidatedRegroupShardInput =
      std::pair<std::size_t, ValidatedRegroupPayload>;
  static ValidatedRegroupPayload SealRegroupPayload(
      LeasedBuffer<sam::Complex> payload, const LogicalTensorShard& identity,
      const std::shared_ptr<sam::local::MemoryLedger>& ledger);
  static DistributedBlockMps CreateFormalSealed(
      DistributedPartitionIdentityInput partition,
      std::uint64_t state_generation, std::size_t logical_rank,
      std::size_t world_size, std::vector<LogicalTensorShard> manifest,
      std::vector<ValidatedRegroupShardInput> local_payloads,
      std::vector<LeasedDistributedSchmidtBondInput> bonds,
      const std::shared_ptr<sam::local::MemoryLedger>& ledger);
  static DistributedBlockMps CreateFormalLeasedImpl(
      DistributedPartitionIdentityInput partition,
      std::uint64_t state_generation, std::size_t logical_rank,
      std::size_t world_size, std::vector<LogicalTensorShard> manifest,
      std::vector<LeasedLocalTensorShardInput> local_payloads,
      std::vector<LeasedDistributedSchmidtBondInput> bonds,
      const std::shared_ptr<sam::local::MemoryLedger>& ledger,
      std::vector<std::uint64_t> sealed_checksums);
  friend class detail::PersistentRegroupStateBuilder;
#ifdef SAM_REGROUP_INTEGRITY_TEST_HOOKS
  friend class detail::RegroupIntegrityTestPeer;
#endif
  static DistributedBlockMps CreateImpl(
      std::string source_circuit_fingerprint,
      std::uint64_t partition_generation,
      std::uint64_t state_generation,
      std::size_t logical_rank,
      std::size_t world_size,
      std::vector<LogicalTensorShard> manifest,
      std::vector<LocalTensorShardInput> local_payloads,
      std::unique_ptr<DistributedPartitionIdentityInput> partition_input,
      std::vector<DistributedSchmidtBondInput> bond_inputs,
      std::vector<sam::local::MemoryReservation> local_reservations,
      std::vector<sam::local::MemoryReservation> bond_reservations,
      const std::shared_ptr<sam::local::MemoryLedger> &ledger,
      std::vector<std::uint64_t> sealed_checksums = {});

  DistributedBlockMps(
      std::string source_circuit_fingerprint,
      std::uint64_t partition_generation,
      std::uint64_t state_generation,
      std::size_t logical_rank,
      std::size_t world_size,
      std::string process_group_id,
      std::vector<LogicalTensorShard> manifest,
      std::vector<LocalTensorShard> local_shards,
      std::unique_ptr<DistributedPartitionIdentity> partition_identity,
      std::vector<DistributedSchmidtBond> bonds,
      std::shared_ptr<sam::local::MemoryLedger> ledger,
      std::shared_ptr<detail::DistributedCommitControl> commit_control,
      std::size_t local_resident_bytes,
      std::shared_ptr<const DistributedNativeMpsStorage> native_storage = nullptr);
  friend void InstallCanonicalNativeMaterialization(DistributedBlockMps*,
      DistributedBlockMps, CollectiveTransport&, std::uint64_t);
  void CommitTail(DistributedBlockMps &&successor,
                  DistributedCommitLease &&lease) noexcept;
  friend class DistributedMpsSuccessorCandidate;
  friend class DistributedLayerWaveTransaction;
  friend class DistributedNativeStateTransaction;
  friend CommittedGenerationSnapshot BindCommittedGenerationSnapshot(
      const DistributedBlockMps &, CollectiveTransport &);
#if defined(SAM_STAGE2B4A_EXECUTOR_TEST_HOOKS) && \
    SAM_STAGE2B4A_EXECUTOR_TEST_HOOKS == 1
  friend class detail::ExecutorTestPeer;
#endif

  std::string source_circuit_fingerprint_;
  std::uint64_t partition_generation_;
  std::uint64_t state_generation_;
  std::size_t logical_rank_;
  std::size_t world_size_;
  std::string process_group_id_;
  std::vector<LogicalTensorShard> manifest_;
  std::vector<LocalTensorShard> local_shards_;
  std::unique_ptr<DistributedPartitionIdentity> partition_identity_;
  std::vector<DistributedSchmidtBond> bonds_;
  std::shared_ptr<sam::local::MemoryLedger> ledger_;
  std::shared_ptr<detail::DistributedCommitControl> commit_control_;
  std::size_t local_resident_bytes_;
  std::shared_ptr<const DistributedNativeMpsStorage> native_storage_;
  friend class detail::FactorDenseImportAccess;
};

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_BLOCK_MPS_H_

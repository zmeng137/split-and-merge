#ifndef SAM_DISTRIBUTED_DISTRIBUTED_NATIVE_STATE_TRANSACTION_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_NATIVE_STATE_TRANSACTION_H_

#include "distributed/distributed_block_mps.h"
#include "distributed/distributed_native_storage.h"
#include <optional>

namespace sam::distributed {

enum class NativeStateTransition { kLayer, kRegroup, kFinalNormalization };

class DistributedNativeStateTransaction final {
 public:
  DistributedNativeStateTransaction(DistributedNativeStateTransaction&&) noexcept;
  DistributedNativeStateTransaction& operator=(DistributedNativeStateTransaction&&) noexcept;
  DistributedNativeStateTransaction(const DistributedNativeStateTransaction&) = delete;
  DistributedNativeStateTransaction& operator=(const DistributedNativeStateTransaction&) = delete;
  ~DistributedNativeStateTransaction();
  std::uint64_t source_generation() const noexcept { return source_generation_; }
  std::uint64_t successor_generation() const noexcept { return successor_.state_generation(); }
  std::uint64_t fingerprint() const noexcept { return fingerprint_; }
  std::uint64_t target_partition_fingerprint() const noexcept {
    return successor_.partition_identity()->fingerprint();
  }
 private:
  DistributedNativeStateTransaction(DistributedBlockMps successor,
      std::shared_ptr<detail::DistributedCommitControl> control,
      std::uint64_t source_generation, std::uint64_t source_partition,
      std::uint64_t source_storage, std::uint64_t fingerprint) noexcept;
  static DistributedNativeStateTransaction Build(const DistributedBlockMps&,
      NativeStateTransition, DistributedPartitionIdentityInput,
      std::shared_ptr<const DistributedNativeMpsStorage>,
      std::optional<std::vector<LeasedDistributedSchmidtBondInput>>,
      std::uint64_t, const std::shared_ptr<sam::local::MemoryLedger>&);
  bool Matches(const DistributedBlockMps&) const noexcept;
  void Release() noexcept;
  friend DistributedNativeStateTransaction BuildDistributedNativeStateTransaction(
      const DistributedBlockMps&, NativeStateTransition, DistributedPartitionIdentityInput,
      std::shared_ptr<const DistributedNativeMpsStorage>,
      std::optional<std::vector<LeasedDistributedSchmidtBondInput>>,
      std::uint64_t, const std::shared_ptr<sam::local::MemoryLedger>&);
  friend void CommitDistributedNativeStateTransaction(DistributedBlockMps*,
      DistributedNativeStateTransaction&&, CollectiveTransport&, std::uint64_t);
  friend void InstallCanonicalNativeMaterialization(DistributedBlockMps*,
      DistributedBlockMps, CollectiveTransport&, std::uint64_t);
  DistributedBlockMps successor_;
  std::shared_ptr<detail::DistributedCommitControl> control_;
  bool active_ = true;
  std::uint64_t source_generation_, source_partition_, source_storage_, fingerprint_;
};

DistributedNativeStateTransaction BuildDistributedNativeStateTransaction(
    const DistributedBlockMps& source, NativeStateTransition transition,
    DistributedPartitionIdentityInput successor_partition,
    std::shared_ptr<const DistributedNativeMpsStorage> native_payload,
    std::optional<std::vector<LeasedDistributedSchmidtBondInput>> replacement_bonds,
    std::uint64_t execution_fingerprint,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger);
void CommitDistributedNativeStateTransaction(DistributedBlockMps*,
    DistributedNativeStateTransaction&&, CollectiveTransport&, std::uint64_t event_id);

/// Installs a genuine canonical observation copy without changing G or P.
/// Used once at the final normalization boundary; periodic copies stay temporary.
void InstallCanonicalNativeMaterialization(DistributedBlockMps*,
    DistributedBlockMps canonical, CollectiveTransport&, std::uint64_t event_id);

}  // namespace sam::distributed
#endif

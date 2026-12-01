#ifndef SAM_LOCAL_FIXED_PARTITION_STATE_H_
#define SAM_LOCAL_FIXED_PARTITION_STATE_H_

/**
 * @file fixed_partition_state.h
 * @brief Stable partition identity, mutation tracking, and atomic replacement.
 */

#include "local/dense_block_state.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sam::local {

class CheckpointCodec;
class LayerExecutionTransaction;
class VerifiedCheckpointPublication;
void CommitVerifiedPublication(
    LayerExecutionTransaction *, VerifiedCheckpointPublication &&) noexcept;
struct ResidualTolerancePolicy;

/// Immutable stable identity for one ordered fixed-partition block.
class PartitionBlockIdentity {
 public:
  PartitionBlockIdentity(const PartitionBlockIdentity &) = default;
  PartitionBlockIdentity &operator=(const PartitionBlockIdentity &) = default;
  PartitionBlockIdentity(PartitionBlockIdentity &&) = delete;
  PartitionBlockIdentity &operator=(PartitionBlockIdentity &&) = delete;

  std::size_t block_id() const noexcept;
  const std::vector<std::size_t> &physical_sites() const noexcept;

 private:
  friend PartitionBlockIdentity MakePartitionBlockIdentity(
      std::size_t, std::vector<std::size_t>);

  PartitionBlockIdentity(std::size_t block_id,
                         std::vector<std::size_t> physical_sites);

  std::size_t block_id_;
  std::vector<std::size_t> physical_sites_;
};

/// Circuit- and generation-bound identity that deliberately excludes chi.
class PartitionIdentity {
 public:
  PartitionIdentity(const PartitionIdentity &) = default;
  PartitionIdentity &operator=(const PartitionIdentity &) = default;
  PartitionIdentity(PartitionIdentity &&) = delete;
  PartitionIdentity &operator=(PartitionIdentity &&) = delete;

  const std::string &circuit_fingerprint() const noexcept;
  std::uint64_t partition_generation() const noexcept;
  const std::vector<PartitionBlockIdentity> &blocks() const noexcept;
  bool operator==(const PartitionIdentity &other) const noexcept;

 private:
  friend PartitionIdentityHandle BuildPartitionIdentity(
      const std::string &, std::uint64_t,
      const std::vector<BlockDescriptor> &);

  PartitionIdentity(std::string circuit_fingerprint,
                    std::uint64_t partition_generation,
                    std::vector<PartitionBlockIdentity> blocks);

  std::string circuit_fingerprint_;
  std::uint64_t partition_generation_;
  std::vector<PartitionBlockIdentity> blocks_;
};

/// Validates stable block records and constructs one immutable shared identity.
PartitionIdentityHandle BuildPartitionIdentity(
    const std::string &circuit_fingerprint,
    std::uint64_t partition_generation,
    const std::vector<BlockDescriptor> &blocks);

/// State-level monotonic invalidation, shape-dirty, and certificate storage.
class MutationTracker {
 public:
  MutationTracker() = default;

  void RecordMutableExposure() noexcept;
  std::uint64_t epoch() const noexcept;
  bool epoch_exhausted() const noexcept;
  bool shape_dirty() const noexcept;
  const CanonicalGaugeCertificate &canonical_certificate() const noexcept;

 private:
  friend class DenseBlockMps;
  friend class FixedPartitionStateEditor;
  friend class CheckpointCodec;
  friend class PayloadMutationTracker;
  friend class detail::FixedPartitionStateTestPeer;

  std::uint64_t epoch_ = 0;
  bool epoch_exhausted_ = false;
  bool shape_dirty_ = false;
  CanonicalGaugeCertificate canonical_certificate_;
};

/// Sticky per-payload mutable-exposure record with a weak state binding.
class PayloadMutationTracker {
 public:
  PayloadMutationTracker() = default;

  void RecordMutableExposure() noexcept;
  bool mutable_exposed() const noexcept;
  bool IsBoundTo(const std::shared_ptr<MutationTracker> &owner) const noexcept;

 private:
  friend class DenseBlockTensor;
  friend class SchmidtBond;
  friend class DenseBlockMps;
  friend class FixedPartitionStateEditor;
  friend class detail::FixedPartitionStateTestPeer;

  void BindParent(const std::shared_ptr<MutationTracker> &owner) noexcept;

  bool mutable_exposed_ = false;
  std::weak_ptr<MutationTracker> parent_;
};

/// Move-only prospective single-block payload; it cannot be committed directly.
class PreparedRawSingleBlockReplacement {
 public:
  PreparedRawSingleBlockReplacement(
      PreparedRawSingleBlockReplacement &&) noexcept;
  PreparedRawSingleBlockReplacement &operator=(
      PreparedRawSingleBlockReplacement &&) noexcept;
  PreparedRawSingleBlockReplacement(
      const PreparedRawSingleBlockReplacement &) = delete;
  PreparedRawSingleBlockReplacement &operator=(
      const PreparedRawSingleBlockReplacement &) = delete;

  const DenseBlockTensor &block() const noexcept;
  std::size_t block_index() const noexcept;
  std::uint64_t prior_revision() const noexcept;

 private:
  friend class FixedPartitionStateEditor;
  friend class detail::FixedPartitionStateTestPeer;
  friend PreparedSingleBlockReplacement VerifyAndFinalizeCanonicalSuccessor(
      const CanonicalGaugeCertificate &, const DenseBlockMps &,
      PreparedRawSingleBlockReplacement &&,
      const ResidualTolerancePolicy &, std::size_t);

  PreparedRawSingleBlockReplacement(
      std::shared_ptr<MutationTracker> owner,
      PartitionIdentityHandle partition_identity,
      std::shared_ptr<MemoryLedger> ledger, std::size_t block_index,
      std::uint64_t prior_revision, std::uint64_t prior_epoch,
      std::uint64_t successor_revision, ShapeSnapshot successor_shape,
      DenseBlockTensor block);

  std::shared_ptr<MutationTracker> owner_;
  PartitionIdentityHandle partition_identity_;
  std::shared_ptr<MemoryLedger> ledger_;
  std::size_t block_index_;
  std::uint64_t prior_revision_;
  std::uint64_t prior_epoch_;
  std::uint64_t successor_revision_;
  ShapeSnapshot successor_shape_;
  DenseBlockTensor block_;
};

/// Move-only prospective adjacent left/bond/right payload triple.
class PreparedRawAdjacentBlockReplacement {
 public:
  PreparedRawAdjacentBlockReplacement(
      PreparedRawAdjacentBlockReplacement &&) noexcept;
  PreparedRawAdjacentBlockReplacement &operator=(
      PreparedRawAdjacentBlockReplacement &&) noexcept;
  PreparedRawAdjacentBlockReplacement(
      const PreparedRawAdjacentBlockReplacement &) = delete;
  PreparedRawAdjacentBlockReplacement &operator=(
      const PreparedRawAdjacentBlockReplacement &) = delete;

  const DenseBlockTensor &left() const noexcept;
  const SchmidtBond &bond() const noexcept;
  const DenseBlockTensor &right() const noexcept;
  std::size_t left_block_index() const noexcept;
  std::uint64_t prior_revision() const noexcept;

 private:
  friend class FixedPartitionStateEditor;
  friend class detail::FixedPartitionStateTestPeer;
  friend PreparedAdjacentBlockReplacement VerifyAndFinalizeCanonicalSuccessor(
      const CanonicalGaugeCertificate &, const DenseBlockMps &,
      PreparedRawAdjacentBlockReplacement &&,
      const ResidualTolerancePolicy &, std::size_t);

  PreparedRawAdjacentBlockReplacement(
      std::shared_ptr<MutationTracker> owner,
      PartitionIdentityHandle partition_identity,
      std::shared_ptr<MemoryLedger> ledger, std::size_t left_block_index,
      std::uint64_t prior_revision, std::uint64_t prior_epoch,
      std::uint64_t successor_revision, ShapeSnapshot successor_shape,
      DenseBlockTensor left, SchmidtBond bond, DenseBlockTensor right);

  std::shared_ptr<MutationTracker> owner_;
  PartitionIdentityHandle partition_identity_;
  std::shared_ptr<MemoryLedger> ledger_;
  std::size_t left_block_index_;
  std::uint64_t prior_revision_;
  std::uint64_t prior_epoch_;
  std::uint64_t successor_revision_;
  ShapeSnapshot successor_shape_;
  DenseBlockTensor left_;
  SchmidtBond bond_;
  DenseBlockTensor right_;
};

/// Privately finalized single-block replacement consumed by a transaction.
class PreparedSingleBlockReplacement {
 public:
  PreparedSingleBlockReplacement(PreparedSingleBlockReplacement &&) noexcept;
  PreparedSingleBlockReplacement &operator=(
      PreparedSingleBlockReplacement &&) noexcept;
  PreparedSingleBlockReplacement(
      const PreparedSingleBlockReplacement &) = delete;
  PreparedSingleBlockReplacement &operator=(
      const PreparedSingleBlockReplacement &) = delete;

 private:
  friend class FixedPartitionStateEditor;
  friend class LayerExecutionTransaction;
  friend class detail::FixedPartitionStateTestPeer;
  friend PreparedSingleBlockReplacement VerifyAndFinalizeCanonicalSuccessor(
      const CanonicalGaugeCertificate &, const DenseBlockMps &,
      PreparedRawSingleBlockReplacement &&,
      const ResidualTolerancePolicy &, std::size_t);

  PreparedSingleBlockReplacement(
      PreparedRawSingleBlockReplacement raw,
      CanonicalGaugeCertificate certificate) noexcept;

  PreparedRawSingleBlockReplacement raw_;
  CanonicalGaugeCertificate certificate_;
};

/// Privately finalized adjacent replacement consumed by a transaction.
class PreparedAdjacentBlockReplacement {
 public:
  PreparedAdjacentBlockReplacement(
      PreparedAdjacentBlockReplacement &&) noexcept;
  PreparedAdjacentBlockReplacement &operator=(
      PreparedAdjacentBlockReplacement &&) noexcept;
  PreparedAdjacentBlockReplacement(
      const PreparedAdjacentBlockReplacement &) = delete;
  PreparedAdjacentBlockReplacement &operator=(
      const PreparedAdjacentBlockReplacement &) = delete;

 private:
  friend class FixedPartitionStateEditor;
  friend class LayerExecutionTransaction;
  friend class detail::FixedPartitionStateTestPeer;
  friend PreparedAdjacentBlockReplacement VerifyAndFinalizeCanonicalSuccessor(
      const CanonicalGaugeCertificate &, const DenseBlockMps &,
      PreparedRawAdjacentBlockReplacement &&,
      const ResidualTolerancePolicy &, std::size_t);

  PreparedAdjacentBlockReplacement(
      PreparedRawAdjacentBlockReplacement raw,
      CanonicalGaugeCertificate certificate) noexcept;

  PreparedRawAdjacentBlockReplacement raw_;
  CanonicalGaugeCertificate certificate_;
};

/// Prepares checked successors and owns the only atomic state replacement path.
class FixedPartitionStateEditor {
 public:
  static PreparedRawSingleBlockReplacement PrepareSingle(
      const DenseBlockMps &, std::size_t, DenseBlockTensor);
  static PreparedRawAdjacentBlockReplacement PrepareAdjacent(
      const DenseBlockMps &, std::size_t, DenseBlockTensor, SchmidtBond,
      DenseBlockTensor);

 private:
  friend class LayerExecutionTransaction;
  friend void CommitVerifiedPublication(
      LayerExecutionTransaction *, VerifiedCheckpointPublication &&) noexcept;
  friend class detail::FixedPartitionStateTestPeer;
  friend class detail::LayerExecutionTransactionTestPeer;

  static PreparedSingleBlockReplacement FinalizeWithoutCertificate(
      PreparedRawSingleBlockReplacement &&) noexcept;
  static PreparedAdjacentBlockReplacement FinalizeWithoutCertificate(
      PreparedRawAdjacentBlockReplacement &&) noexcept;
  static bool CanCommit(
      const PreparedSingleBlockReplacement &, const DenseBlockMps *) noexcept;
  static bool CanCommit(
      const PreparedAdjacentBlockReplacement &, const DenseBlockMps *) noexcept;
  static bool TryCommit(
      PreparedSingleBlockReplacement &&, DenseBlockMps *) noexcept;
  static bool TryCommit(
      PreparedAdjacentBlockReplacement &&, DenseBlockMps *) noexcept;

  static void BeginLayer(DenseBlockMps *);
  static void MarkTransactionNumericalFailure(DenseBlockMps *) noexcept;
  static bool TryPublishLayer(std::uint64_t expected_revision,
                              std::uint64_t successor_generation,
                              DenseBlockMps *) noexcept;
  static void MarkCheckpointDurabilityUncertain(DenseBlockMps *) noexcept;
};

}  // namespace sam::local

#endif  // SAM_LOCAL_FIXED_PARTITION_STATE_H_

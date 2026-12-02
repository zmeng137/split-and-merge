#include "local/fixed_partition_state.h"

#include "local/local_errors.h"

#include <cmath>
#include <limits>
#include <unordered_set>
#include <utility>

namespace sam::local {

PartitionBlockIdentity MakePartitionBlockIdentity(
    const std::size_t block_id, std::vector<std::size_t> physical_sites) {
  return PartitionBlockIdentity(block_id, std::move(physical_sites));
}

PartitionBlockIdentity::PartitionBlockIdentity(
    const std::size_t block_id, std::vector<std::size_t> physical_sites)
    : block_id_(block_id), physical_sites_(std::move(physical_sites)) {}

std::size_t PartitionBlockIdentity::block_id() const noexcept {
  return block_id_;
}

const std::vector<std::size_t> &PartitionBlockIdentity::physical_sites()
    const noexcept {
  return physical_sites_;
}

PartitionIdentity::PartitionIdentity(
    std::string circuit_fingerprint,
    const std::uint64_t partition_generation,
    std::vector<PartitionBlockIdentity> blocks)
    : circuit_fingerprint_(std::move(circuit_fingerprint)),
      partition_generation_(partition_generation),
      blocks_(std::move(blocks)) {}

const std::string &PartitionIdentity::circuit_fingerprint() const noexcept {
  return circuit_fingerprint_;
}

std::uint64_t PartitionIdentity::partition_generation() const noexcept {
  return partition_generation_;
}

const std::vector<PartitionBlockIdentity> &PartitionIdentity::blocks()
    const noexcept {
  return blocks_;
}

bool PartitionIdentity::operator==(
    const PartitionIdentity &other) const noexcept {
  if (circuit_fingerprint_ != other.circuit_fingerprint_ ||
      partition_generation_ != other.partition_generation_ ||
      blocks_.size() != other.blocks_.size()) {
    return false;
  }
  for (std::size_t index = 0; index < blocks_.size(); ++index) {
    if (blocks_[index].block_id() != other.blocks_[index].block_id() ||
        blocks_[index].physical_sites() !=
            other.blocks_[index].physical_sites()) {
      return false;
    }
  }
  return true;
}

PartitionIdentityHandle BuildPartitionIdentity(
    const std::string &circuit_fingerprint,
    const std::uint64_t partition_generation,
    const std::vector<BlockDescriptor> &blocks) {
  if (circuit_fingerprint.empty()) {
    throw LocalInputError("partition identity requires a circuit fingerprint");
  }
  if (blocks.empty()) {
    throw LocalInputError("partition identity requires at least one block");
  }

  std::unordered_set<std::size_t> block_ids;
  std::unordered_set<std::size_t> physical_sites;
  std::vector<PartitionBlockIdentity> block_identities;
  block_identities.reserve(blocks.size());
  for (const BlockDescriptor &block : blocks) {
    if (!block_ids.insert(block.block_id).second) {
      throw LocalInputError("partition identity block IDs must be unique");
    }
    if (block.physical_sites.empty()) {
      throw LocalInputError("partition identity blocks require physical sites");
    }
    for (const std::size_t site : block.physical_sites) {
      if (!physical_sites.insert(site).second) {
        throw LocalInputError(
            "partition identity physical sites must be uniquely ordered");
      }
    }
    const PartitionBlockIdentity identity = MakePartitionBlockIdentity(
        block.block_id, block.physical_sites);
    block_identities.push_back(identity);
  }
  return PartitionIdentityHandle(new PartitionIdentity(
      circuit_fingerprint, partition_generation, std::move(block_identities)));
}

void MutationTracker::RecordMutableExposure() noexcept {
  canonical_certificate_.reset();
  shape_dirty_ = true;
  if (epoch_ == std::numeric_limits<std::uint64_t>::max()) {
    epoch_exhausted_ = true;
    return;
  }
  ++epoch_;
}

std::uint64_t MutationTracker::epoch() const noexcept { return epoch_; }

bool MutationTracker::epoch_exhausted() const noexcept {
  return epoch_exhausted_;
}

bool MutationTracker::shape_dirty() const noexcept { return shape_dirty_; }

const CanonicalGaugeCertificate &MutationTracker::canonical_certificate()
    const noexcept {
  return canonical_certificate_;
}

void PayloadMutationTracker::RecordMutableExposure() noexcept {
  mutable_exposed_ = true;
  if (const std::shared_ptr<MutationTracker> parent = parent_.lock()) {
    parent->RecordMutableExposure();
  }
}

bool PayloadMutationTracker::mutable_exposed() const noexcept {
  return mutable_exposed_;
}

bool PayloadMutationTracker::IsBoundTo(
    const std::shared_ptr<MutationTracker> &owner) const noexcept {
  return parent_.lock().get() == owner.get();
}

void PayloadMutationTracker::BindParent(
    const std::shared_ptr<MutationTracker> &owner) noexcept {
  parent_ = owner;
}

PreparedRawSingleBlockReplacement::PreparedRawSingleBlockReplacement(
    PreparedRawSingleBlockReplacement &&) noexcept = default;

PreparedRawSingleBlockReplacement &
PreparedRawSingleBlockReplacement::operator=(
    PreparedRawSingleBlockReplacement &&) noexcept = default;

PreparedRawSingleBlockReplacement::PreparedRawSingleBlockReplacement(
    std::shared_ptr<MutationTracker> owner,
    PartitionIdentityHandle partition_identity,
    std::shared_ptr<MemoryLedger> ledger, const std::size_t block_index,
    const std::uint64_t prior_revision, const std::uint64_t prior_epoch,
    const std::uint64_t successor_revision, ShapeSnapshot successor_shape,
    DenseBlockTensor block)
    : owner_(std::move(owner)),
      partition_identity_(std::move(partition_identity)),
      ledger_(std::move(ledger)),
      block_index_(block_index),
      prior_revision_(prior_revision),
      prior_epoch_(prior_epoch),
      successor_revision_(successor_revision),
      successor_shape_(std::move(successor_shape)),
      block_(std::move(block)) {}

const DenseBlockTensor &PreparedRawSingleBlockReplacement::block()
    const noexcept {
  return block_;
}

std::size_t PreparedRawSingleBlockReplacement::block_index() const noexcept {
  return block_index_;
}

std::uint64_t PreparedRawSingleBlockReplacement::prior_revision()
    const noexcept {
  return prior_revision_;
}

PreparedRawAdjacentBlockReplacement::PreparedRawAdjacentBlockReplacement(
    PreparedRawAdjacentBlockReplacement &&) noexcept = default;

PreparedRawAdjacentBlockReplacement &
PreparedRawAdjacentBlockReplacement::operator=(
    PreparedRawAdjacentBlockReplacement &&) noexcept = default;

PreparedRawAdjacentBlockReplacement::PreparedRawAdjacentBlockReplacement(
    std::shared_ptr<MutationTracker> owner,
    PartitionIdentityHandle partition_identity,
    std::shared_ptr<MemoryLedger> ledger,
    const std::size_t left_block_index, const std::uint64_t prior_revision,
    const std::uint64_t prior_epoch,
    const std::uint64_t successor_revision, ShapeSnapshot successor_shape,
    DenseBlockTensor left, SchmidtBond bond, DenseBlockTensor right)
    : owner_(std::move(owner)),
      partition_identity_(std::move(partition_identity)),
      ledger_(std::move(ledger)),
      left_block_index_(left_block_index),
      prior_revision_(prior_revision),
      prior_epoch_(prior_epoch),
      successor_revision_(successor_revision),
      successor_shape_(std::move(successor_shape)),
      left_(std::move(left)),
      bond_(std::move(bond)),
      right_(std::move(right)) {}

const DenseBlockTensor &PreparedRawAdjacentBlockReplacement::left()
    const noexcept {
  return left_;
}

const SchmidtBond &PreparedRawAdjacentBlockReplacement::bond() const noexcept {
  return bond_;
}

const DenseBlockTensor &PreparedRawAdjacentBlockReplacement::right()
    const noexcept {
  return right_;
}

std::size_t PreparedRawAdjacentBlockReplacement::left_block_index()
    const noexcept {
  return left_block_index_;
}

std::uint64_t PreparedRawAdjacentBlockReplacement::prior_revision()
    const noexcept {
  return prior_revision_;
}

PreparedSingleBlockReplacement::PreparedSingleBlockReplacement(
    PreparedSingleBlockReplacement &&) noexcept = default;

PreparedSingleBlockReplacement &PreparedSingleBlockReplacement::operator=(
    PreparedSingleBlockReplacement &&) noexcept = default;

PreparedSingleBlockReplacement::PreparedSingleBlockReplacement(
    PreparedRawSingleBlockReplacement raw,
    CanonicalGaugeCertificate certificate) noexcept
    : raw_(std::move(raw)), certificate_(std::move(certificate)) {}

PreparedAdjacentBlockReplacement::PreparedAdjacentBlockReplacement(
    PreparedAdjacentBlockReplacement &&) noexcept = default;

PreparedAdjacentBlockReplacement &PreparedAdjacentBlockReplacement::operator=(
    PreparedAdjacentBlockReplacement &&) noexcept = default;

PreparedAdjacentBlockReplacement::PreparedAdjacentBlockReplacement(
    PreparedRawAdjacentBlockReplacement raw,
    CanonicalGaugeCertificate certificate) noexcept
    : raw_(std::move(raw)), certificate_(std::move(certificate)) {}

}  // namespace sam::local

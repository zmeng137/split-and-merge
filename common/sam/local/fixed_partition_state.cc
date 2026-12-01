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

PreparedRawSingleBlockReplacement FixedPartitionStateEditor::PrepareSingle(
    const DenseBlockMps &state, const std::size_t block_index,
    DenseBlockTensor block) {
  if (state.working_state_revision_ ==
      std::numeric_limits<std::uint64_t>::max()) {
    throw ResourceLimit("working state revision is exhausted");
  }
  const std::uint64_t successor_revision =
      state.working_state_revision_ + 1;
  if (block_index >= state.blocks_.size()) {
    throw LocalInputError("single replacement block index is out of range");
  }
  if (state.partition_identity_ == nullptr ||
      state.partition_identity_->blocks().size() != state.blocks_.size()) {
    throw InternalFault("state partition identity does not match its blocks");
  }
  const PartitionBlockIdentity &stable =
      state.partition_identity_->blocks()[block_index];
  if (stable.block_id() != block.block_id() ||
      stable.physical_sites() != block.physical_sites()) {
    throw LocalInputError(
        "single replacement does not match the stable block identity");
  }
  for (std::size_t index = 0; index < state.blocks_.size(); ++index) {
    const DenseBlockTensor &current = state.blocks_[index];
    const PartitionBlockIdentity &current_stable =
        state.partition_identity_->blocks()[index];
    if (current_stable.block_id() != current.block_id() ||
        current_stable.physical_sites() != current.physical_sites() ||
        current.mutation_tracker_ == nullptr ||
        !current.mutation_tracker_->IsBoundTo(state.mutation_tracker_)) {
      throw LocalInputError(
          "state block identity or mutation owner is inconsistent");
    }
  }
  for (const SchmidtBond &current : state.bonds_) {
    if (current.mutation_tracker_ == nullptr ||
        !current.mutation_tracker_->IsBoundTo(state.mutation_tracker_)) {
      throw LocalInputError("state bond mutation owner is inconsistent");
    }
  }
  if (state.mutation_tracker_ == nullptr ||
      state.mutation_tracker_->epoch_exhausted_) {
    throw ResourceLimit("state mutation epoch is exhausted");
  }
  if (block.mutation_tracker_ == nullptr ||
      block.mutation_tracker_->mutable_exposed_ ||
      !block.mutation_tracker_->parent_.expired()) {
    throw LocalInputError("single replacement payload is not cleanly detached");
  }
  const std::shared_ptr<MemoryLedger> &ledger = state.blocks_.front().ledger();
  if (ledger == nullptr || block.ledger().get() != ledger.get()) {
    throw LocalInputError("single replacement must use the state memory ledger");
  }
  if ((block_index == 0 && block.chi_left() != 1) ||
      (block_index != 0 &&
       block.chi_left() != state.bonds_[block_index - 1].size()) ||
      (block_index + 1 == state.blocks_.size() && block.chi_right() != 1) ||
      (block_index + 1 != state.blocks_.size() &&
       block.chi_right() != state.bonds_[block_index].size())) {
    throw LocalInputError(
        "single replacement dimensions do not match adjacent bonds");
  }
  for (const Complex &value : block.data_) {
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
      throw NumericalFailure("single replacement payload must be finite");
    }
  }
  ShapeSnapshot successor_shape = state.shape_snapshot_;
  successor_shape[block_index].chi_left = block.chi_left();
  successor_shape[block_index].chi_right = block.chi_right();
  return PreparedRawSingleBlockReplacement(
      state.mutation_tracker_, state.partition_identity_, ledger, block_index,
      state.working_state_revision_, state.mutation_tracker_->epoch_,
      successor_revision, std::move(successor_shape), std::move(block));
}

PreparedRawAdjacentBlockReplacement FixedPartitionStateEditor::PrepareAdjacent(
    const DenseBlockMps &state, const std::size_t left_block_index,
    DenseBlockTensor left, SchmidtBond bond, DenseBlockTensor right) {
  if (state.working_state_revision_ ==
      std::numeric_limits<std::uint64_t>::max()) {
    throw ResourceLimit("working state revision is exhausted");
  }
  const std::uint64_t successor_revision =
      state.working_state_revision_ + 1;
  if (left_block_index >= state.bonds_.size() ||
      left_block_index + 1 >= state.blocks_.size()) {
    throw LocalInputError("adjacent replacement index is out of range");
  }
  if (state.partition_identity_ == nullptr ||
      state.partition_identity_->blocks().size() != state.blocks_.size()) {
    throw InternalFault("state partition identity does not match its blocks");
  }
  const PartitionBlockIdentity &stable_left =
      state.partition_identity_->blocks()[left_block_index];
  const PartitionBlockIdentity &stable_right =
      state.partition_identity_->blocks()[left_block_index + 1];
  if (stable_left.block_id() != left.block_id() ||
      stable_left.physical_sites() != left.physical_sites() ||
      stable_right.block_id() != right.block_id() ||
      stable_right.physical_sites() != right.physical_sites()) {
    throw LocalInputError(
        "adjacent replacement does not match stable block identities");
  }
  for (std::size_t index = 0; index < state.blocks_.size(); ++index) {
    const DenseBlockTensor &current = state.blocks_[index];
    const PartitionBlockIdentity &current_stable =
        state.partition_identity_->blocks()[index];
    if (current_stable.block_id() != current.block_id() ||
        current_stable.physical_sites() != current.physical_sites() ||
        current.mutation_tracker_ == nullptr ||
        !current.mutation_tracker_->IsBoundTo(state.mutation_tracker_)) {
      throw LocalInputError(
          "state block identity or mutation owner is inconsistent");
    }
  }
  for (const SchmidtBond &current : state.bonds_) {
    if (current.mutation_tracker_ == nullptr ||
        !current.mutation_tracker_->IsBoundTo(state.mutation_tracker_)) {
      throw LocalInputError("state bond mutation owner is inconsistent");
    }
  }
  if (state.mutation_tracker_ == nullptr ||
      state.mutation_tracker_->epoch_exhausted_) {
    throw ResourceLimit("state mutation epoch is exhausted");
  }
  if (left.mutation_tracker_ == nullptr ||
      bond.mutation_tracker_ == nullptr ||
      right.mutation_tracker_ == nullptr ||
      left.mutation_tracker_->mutable_exposed_ ||
      bond.mutation_tracker_->mutable_exposed_ ||
      right.mutation_tracker_->mutable_exposed_ ||
      !left.mutation_tracker_->parent_.expired() ||
      !bond.mutation_tracker_->parent_.expired() ||
      !right.mutation_tracker_->parent_.expired()) {
    throw LocalInputError("adjacent replacement payloads are not cleanly detached");
  }
  const std::shared_ptr<MemoryLedger> &ledger = state.blocks_.front().ledger();
  if (ledger == nullptr || left.ledger().get() != ledger.get() ||
      bond.ledger().get() != ledger.get() ||
      right.ledger().get() != ledger.get()) {
    throw LocalInputError(
        "adjacent replacement must use the state memory ledger");
  }
  if (left.chi_left() != state.blocks_[left_block_index].chi_left() ||
      left.chi_right() != bond.size() ||
      right.chi_left() != bond.size() ||
      right.chi_right() !=
          state.blocks_[left_block_index + 1].chi_right()) {
    throw LocalInputError(
        "adjacent replacement dimensions do not match left bond right");
  }
  for (const Complex &value : left.data_) {
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
      throw NumericalFailure("adjacent left replacement must be finite");
    }
  }
  for (const double value : bond.values_) {
    if (!std::isfinite(value)) {
      throw NumericalFailure("adjacent bond replacement must be finite");
    }
  }
  for (const Complex &value : right.data_) {
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
      throw NumericalFailure("adjacent right replacement must be finite");
    }
  }
  ShapeSnapshot successor_shape = state.shape_snapshot_;
  successor_shape[left_block_index].chi_left = left.chi_left();
  successor_shape[left_block_index].chi_right = left.chi_right();
  successor_shape[left_block_index + 1].chi_left = right.chi_left();
  successor_shape[left_block_index + 1].chi_right = right.chi_right();
  return PreparedRawAdjacentBlockReplacement(
      state.mutation_tracker_, state.partition_identity_, ledger,
      left_block_index, state.working_state_revision_,
      state.mutation_tracker_->epoch_, successor_revision,
      std::move(successor_shape), std::move(left), std::move(bond),
      std::move(right));
}

PreparedSingleBlockReplacement
FixedPartitionStateEditor::FinalizeWithoutCertificate(
    PreparedRawSingleBlockReplacement &&raw) noexcept {
  return PreparedSingleBlockReplacement(std::move(raw), nullptr);
}

PreparedAdjacentBlockReplacement
FixedPartitionStateEditor::FinalizeWithoutCertificate(
    PreparedRawAdjacentBlockReplacement &&raw) noexcept {
  return PreparedAdjacentBlockReplacement(std::move(raw), nullptr);
}

bool FixedPartitionStateEditor::CanCommit(
    const PreparedSingleBlockReplacement &replacement,
    const DenseBlockMps *state) noexcept {
  const PreparedRawSingleBlockReplacement &raw = replacement.raw_;
  if (state == nullptr) {
    return false;
  }
  if (state->mutation_tracker_ == nullptr ||
      state->partition_identity_ == nullptr || state->blocks_.empty() ||
      state->blocks_.front().ledger() == nullptr || raw.owner_ == nullptr ||
      raw.partition_identity_ == nullptr || raw.ledger_ == nullptr ||
      raw.block_.ledger() == nullptr ||
      raw.block_.mutation_tracker_ == nullptr) {
    return false;
  }
  if (raw.owner_.get() != state->mutation_tracker_.get() ||
      raw.partition_identity_.get() != state->partition_identity_.get() ||
      raw.prior_revision_ != state->working_state_revision_ ||
      raw.prior_epoch_ != state->mutation_tracker_->epoch_ ||
      raw.block_index_ >= state->blocks_.size() ||
      raw.successor_revision_ != raw.prior_revision_ + 1 ||
      raw.successor_shape_.size() != state->blocks_.size() ||
      state->partition_identity_->blocks().size() != state->blocks_.size() ||
      raw.ledger_.get() != state->blocks_.front().ledger().get() ||
      raw.block_.ledger().get() != raw.ledger_.get() ||
      raw.block_.mutation_tracker_->mutable_exposed_ ||
      !raw.block_.mutation_tracker_->parent_.expired() ||
      state->mutation_tracker_->epoch_exhausted_) {
    return false;
  }
  for (std::size_t index = 0; index < state->blocks_.size(); ++index) {
    const DenseBlockTensor &current = state->blocks_[index];
    const PartitionBlockIdentity &stable =
        state->partition_identity_->blocks()[index];
    if (current.mutation_tracker_ == nullptr ||
        !current.mutation_tracker_->IsBoundTo(state->mutation_tracker_) ||
        current.block_id() != stable.block_id() ||
        current.physical_sites() != stable.physical_sites()) {
      return false;
    }
  }
  for (const SchmidtBond &current : state->bonds_) {
    if (current.mutation_tracker_ == nullptr ||
        !current.mutation_tracker_->IsBoundTo(state->mutation_tracker_)) {
      return false;
    }
  }
  return true;
}

bool FixedPartitionStateEditor::TryCommit(
    PreparedSingleBlockReplacement &&replacement,
    DenseBlockMps *state) noexcept {
  if (!CanCommit(replacement, state)) {
    return false;
  }

  PreparedSingleBlockReplacement consumed(std::move(replacement));
  PreparedRawSingleBlockReplacement &commit = consumed.raw_;
  using std::swap;
  swap(state->blocks_[commit.block_index_], commit.block_);
  swap(state->shape_snapshot_, commit.successor_shape_);
  state->working_state_revision_ = commit.successor_revision_;
  swap(state->mutation_tracker_->canonical_certificate_,
       consumed.certificate_);
  state->blocks_[commit.block_index_].mutation_tracker_->BindParent(
      state->mutation_tracker_);
  state->mutation_tracker_->shape_dirty_ = false;
  return true;
}

bool FixedPartitionStateEditor::CanCommit(
    const PreparedAdjacentBlockReplacement &replacement,
    const DenseBlockMps *state) noexcept {
  const PreparedRawAdjacentBlockReplacement &raw = replacement.raw_;
  if (state == nullptr) {
    return false;
  }
  if (state->mutation_tracker_ == nullptr ||
      state->partition_identity_ == nullptr || state->blocks_.empty() ||
      state->blocks_.front().ledger() == nullptr || raw.owner_ == nullptr ||
      raw.partition_identity_ == nullptr || raw.ledger_ == nullptr ||
      raw.left_.ledger() == nullptr || raw.bond_.ledger() == nullptr ||
      raw.right_.ledger() == nullptr ||
      raw.left_.mutation_tracker_ == nullptr ||
      raw.bond_.mutation_tracker_ == nullptr ||
      raw.right_.mutation_tracker_ == nullptr) {
    return false;
  }
  if (raw.owner_.get() != state->mutation_tracker_.get() ||
      raw.partition_identity_.get() != state->partition_identity_.get() ||
      raw.prior_revision_ != state->working_state_revision_ ||
      raw.prior_epoch_ != state->mutation_tracker_->epoch_ ||
      raw.left_block_index_ >= state->bonds_.size() ||
      raw.left_block_index_ + 1 >= state->blocks_.size() ||
      raw.successor_revision_ != raw.prior_revision_ + 1 ||
      raw.successor_shape_.size() != state->blocks_.size() ||
      state->partition_identity_->blocks().size() != state->blocks_.size() ||
      raw.ledger_.get() != state->blocks_.front().ledger().get() ||
      raw.left_.ledger().get() != raw.ledger_.get() ||
      raw.bond_.ledger().get() != raw.ledger_.get() ||
      raw.right_.ledger().get() != raw.ledger_.get() ||
      raw.left_.mutation_tracker_->mutable_exposed_ ||
      raw.bond_.mutation_tracker_->mutable_exposed_ ||
      raw.right_.mutation_tracker_->mutable_exposed_ ||
      !raw.left_.mutation_tracker_->parent_.expired() ||
      !raw.bond_.mutation_tracker_->parent_.expired() ||
      !raw.right_.mutation_tracker_->parent_.expired() ||
      state->mutation_tracker_->epoch_exhausted_) {
    return false;
  }
  for (std::size_t index = 0; index < state->blocks_.size(); ++index) {
    const DenseBlockTensor &current = state->blocks_[index];
    const PartitionBlockIdentity &stable =
        state->partition_identity_->blocks()[index];
    if (current.mutation_tracker_ == nullptr ||
        !current.mutation_tracker_->IsBoundTo(state->mutation_tracker_) ||
        current.block_id() != stable.block_id() ||
        current.physical_sites() != stable.physical_sites()) {
      return false;
    }
  }
  for (const SchmidtBond &current : state->bonds_) {
    if (current.mutation_tracker_ == nullptr ||
        !current.mutation_tracker_->IsBoundTo(state->mutation_tracker_)) {
      return false;
    }
  }
  return true;
}

bool FixedPartitionStateEditor::TryCommit(
    PreparedAdjacentBlockReplacement &&replacement,
    DenseBlockMps *state) noexcept {
  if (!CanCommit(replacement, state)) {
    return false;
  }

  PreparedAdjacentBlockReplacement consumed(std::move(replacement));
  PreparedRawAdjacentBlockReplacement &commit = consumed.raw_;
  const std::size_t left_index = commit.left_block_index_;
  using std::swap;
  swap(state->blocks_[left_index], commit.left_);
  swap(state->bonds_[left_index], commit.bond_);
  swap(state->blocks_[left_index + 1], commit.right_);
  swap(state->shape_snapshot_, commit.successor_shape_);
  state->working_state_revision_ = commit.successor_revision_;
  swap(state->mutation_tracker_->canonical_certificate_,
       consumed.certificate_);
  state->blocks_[left_index].mutation_tracker_->BindParent(
      state->mutation_tracker_);
  state->bonds_[left_index].mutation_tracker_->BindParent(
      state->mutation_tracker_);
  state->blocks_[left_index + 1].mutation_tracker_->BindParent(
      state->mutation_tracker_);
  state->mutation_tracker_->shape_dirty_ = false;
  return true;
}

void FixedPartitionStateEditor::BeginLayer(DenseBlockMps *state) {
  if (state == nullptr) {
    throw LocalInputError("cannot begin a layer on a null state");
  }
  if (state->layer_generation_ ==
      std::numeric_limits<std::uint64_t>::max()) {
    throw ResourceLimit("layer generation is exhausted");
  }
  switch (state->status_) {
    case StateStatus::kValid:
      state->status_ = StateStatus::kIncompleteLayer;
      return;
    case StateStatus::kIncompleteLayer:
    case StateStatus::kTaintedByNumericalFailure:
    case StateStatus::kIncompleteLayerTainted:
    case StateStatus::kCheckpointDurabilityUncertain:
      throw LocalInputError("only a valid state can begin a layer");
  }
  throw InternalFault("state has an unknown lifecycle status");
}

void FixedPartitionStateEditor::MarkTransactionNumericalFailure(
    DenseBlockMps *state) noexcept {
  if (state == nullptr) {
    return;
  }
  switch (state->status_) {
    case StateStatus::kValid:
      state->status_ = StateStatus::kTaintedByNumericalFailure;
      return;
    case StateStatus::kIncompleteLayer:
      state->status_ = StateStatus::kIncompleteLayerTainted;
      return;
    case StateStatus::kTaintedByNumericalFailure:
    case StateStatus::kIncompleteLayerTainted:
    case StateStatus::kCheckpointDurabilityUncertain:
      return;
  }
  state->status_ = StateStatus::kIncompleteLayerTainted;
}

bool FixedPartitionStateEditor::TryPublishLayer(
    const std::uint64_t expected_revision,
    const std::uint64_t successor_generation,
    DenseBlockMps *state) noexcept {
  if (state == nullptr || state->status_ != StateStatus::kIncompleteLayer ||
      state->working_state_revision_ != expected_revision ||
      state->layer_generation_ ==
          std::numeric_limits<std::uint64_t>::max() ||
      successor_generation != state->layer_generation_ + 1) {
    return false;
  }
  state->layer_generation_ = successor_generation;
  state->status_ = StateStatus::kValid;
  return true;
}

void FixedPartitionStateEditor::MarkCheckpointDurabilityUncertain(
    DenseBlockMps *state) noexcept {
  if (state != nullptr && state->status_ == StateStatus::kIncompleteLayer) {
    state->status_ = StateStatus::kCheckpointDurabilityUncertain;
  }
}

}  // namespace sam::local

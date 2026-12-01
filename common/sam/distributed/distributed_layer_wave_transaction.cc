#include "distributed/distributed_layer_wave_transaction.h"

#include "distributed/collective_transport.h"
#include "local/local_errors.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

namespace sam::distributed {
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
namespace {
thread_local std::size_t layer_wave_payload_scans = 0;
}
std::size_t LayerWavePayloadScansForTest() noexcept {
  return layer_wave_payload_scans;
}
void RecordLayerWavePayloadScanForTest() noexcept {
  ++layer_wave_payload_scans;
}
#endif
namespace {

void HashByte(std::uint64_t *hash, std::uint8_t byte) noexcept {
  *hash ^= byte;
  *hash *= UINT64_C(1099511628211);
}

void HashWord(std::uint64_t *hash, std::uint64_t word) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    HashByte(hash, static_cast<std::uint8_t>(word >> shift));
  }
}

bool SameShapeAndRange(const LogicalTensorShard &left,
                       const LogicalTensorShard &right) noexcept {
  return left.block_id() == right.block_id() &&
         left.owner_rank() == right.owner_rank() &&
         left.global_shape().scalar_type() ==
             right.global_shape().scalar_type() &&
         left.global_shape().extents() == right.global_shape().extents() &&
         left.logical_range().begin() == right.logical_range().begin() &&
         left.logical_range().extent() == right.logical_range().extent();
}

DistributedFailureCode CurrentFailureCode() noexcept {
  try {
    throw;
  } catch (const sam::local::ResourceLimit &) {
    return DistributedFailureCode::kResource;
  } catch (const sam::local::NumericalFailure &) {
    return DistributedFailureCode::kNonFinite;
  } catch (const sam::local::LocalInputError &) {
    return DistributedFailureCode::kShape;
  } catch (...) {
    return DistributedFailureCode::kProtocolMismatch;
  }
}

void RequireAgreement(const DistributedFailureRecord &local,
                      const DistributedFailureRecord &agreed) {
  if (agreed.ok()) {
    if (!local.ok()) {
      throw sam::local::InternalFault(
          "within-block wave agreement accepted a local failure");
    }
    return;
  }
  switch (agreed.code()) {
    case DistributedFailureCode::kResource:
      throw sam::local::ResourceLimit(
          "within-block wave commit resource failure");
    case DistributedFailureCode::kNonFinite:
      throw sam::local::NumericalFailure(
          "within-block wave commit numerical failure");
    case DistributedFailureCode::kNone:
      throw sam::local::InternalFault(
          "attempted to throw successful wave agreement");
    default:
      throw sam::local::InternalFault(
          "within-block wave commit protocol failure");
  }
}

void CommitAndDestroyOldState(DistributedBlockMps *state,
                              DistributedBlockMps successor) noexcept {
  using std::swap;
  swap(*state, successor);
}

}  // namespace

DistributedLayerWaveTransaction::DistributedLayerWaveTransaction(
    DistributedBlockMps successor,
    std::shared_ptr<detail::DistributedCommitControl> control,
    std::uint64_t source_generation, std::uint64_t successor_generation,
    std::uint64_t fingerprint, std::uint64_t wave_fingerprint,
    std::size_t local_new_resident_bytes) noexcept
    : successor_(std::move(successor)),
      control_(std::move(control)),
      active_(true),
      source_generation_(source_generation),
      successor_generation_(successor_generation),
      fingerprint_(fingerprint),
      wave_fingerprint_(wave_fingerprint),
      local_new_resident_bytes_(local_new_resident_bytes) {}

DistributedLayerWaveTransaction::DistributedLayerWaveTransaction(
    DistributedLayerWaveTransaction &&other) noexcept
    : successor_(std::move(other.successor_)),
      control_(std::move(other.control_)),
      active_(other.active_),
      source_generation_(other.source_generation_),
      successor_generation_(other.successor_generation_),
      fingerprint_(other.fingerprint_),
      wave_fingerprint_(other.wave_fingerprint_),
      local_new_resident_bytes_(other.local_new_resident_bytes_) {
  other.active_ = false;
}

DistributedLayerWaveTransaction &
DistributedLayerWaveTransaction::operator=(
    DistributedLayerWaveTransaction &&other) noexcept {
  if (this == &other) return *this;
  Release();
  successor_ = std::move(other.successor_);
  control_ = std::move(other.control_);
  active_ = other.active_;
  source_generation_ = other.source_generation_;
  successor_generation_ = other.successor_generation_;
  fingerprint_ = other.fingerprint_;
  wave_fingerprint_ = other.wave_fingerprint_;
  local_new_resident_bytes_ = other.local_new_resident_bytes_;
  other.active_ = false;
  return *this;
}

DistributedLayerWaveTransaction::~DistributedLayerWaveTransaction() {
  Release();
}

std::uint64_t DistributedLayerWaveTransaction::source_generation()
    const noexcept {
  return source_generation_;
}

std::uint64_t DistributedLayerWaveTransaction::successor_generation()
    const noexcept {
  return successor_generation_;
}

std::uint64_t DistributedLayerWaveTransaction::fingerprint() const noexcept {
  return fingerprint_;
}

std::size_t DistributedLayerWaveTransaction::local_new_resident_bytes()
    const noexcept {
  return local_new_resident_bytes_;
}

void DistributedLayerWaveTransaction::Release() noexcept {
  if (active_) {
    detail::ReleaseDistributedCommitControl(control_);
    active_ = false;
  }
}

bool DistributedLayerWaveTransaction::Matches(
    const DistributedBlockMps &state) const noexcept {
  return active_ && state.commit_control_ == control_ &&
         state.state_generation_ == source_generation_ &&
         source_generation_ != std::numeric_limits<std::uint64_t>::max() &&
         successor_generation_ == source_generation_ + 1 &&
         successor_.logical_rank_ == state.logical_rank_ &&
         successor_.world_size_ == state.world_size_;
}

void DistributedLayerWaveTransaction::CommitInto(
    DistributedBlockMps *state) noexcept {
  CommitAndDestroyOldState(state, std::move(successor_));
  Release();
}

template <typename Replacement>
DistributedLayerWaveTransaction
DistributedLayerWaveTransaction::AssembleImpl(
    const DistributedBlockMps &current,
    const std::vector<std::size_t> &replaced_block_ids,
    std::vector<Replacement> replacements,
    const std::vector<std::uint64_t> &successor_manifest_checksums,
    std::uint64_t wave_fingerprint,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    std::shared_ptr<detail::DistributedCommitControl> control) {
  try {
    if (current.storage_kind() != DistributedMpsStorageKind::kCanonicalShards ||
        !current.formal_bound() || ledger == nullptr ||
        current.ledger_ != ledger || control == nullptr ||
        current.commit_control_ != control || wave_fingerprint == 0 ||
        replaced_block_ids.empty() ||
        successor_manifest_checksums.size() != current.manifest_.size()) {
      throw sam::local::LocalInputError(
          "within-block wave transaction identity is incomplete");
    }
    std::vector<std::size_t> replaced_blocks;
    replaced_blocks.reserve(replaced_block_ids.size());
    for (const auto block : replaced_block_ids) {
      if (std::find(replaced_blocks.begin(), replaced_blocks.end(), block) !=
          replaced_blocks.end()) {
        throw sam::local::LocalInputError(
            "within-block wave replacement blocks must be unique");
      }
      replaced_blocks.push_back(block);
    }
    const auto successor_generation = sam::local::CheckedAdd(
        {current.state_generation_, std::uint64_t{1}});
    std::vector<LogicalTensorShard> manifest;
    manifest.reserve(current.manifest_.size());
    for (std::size_t ordinal = 0; ordinal < current.manifest_.size();
         ++ordinal) {
      const auto &source = current.manifest_[ordinal];
      if (std::find(replaced_blocks.begin(), replaced_blocks.end(),
                    source.block_id()) == replaced_blocks.end() &&
          successor_manifest_checksums[ordinal] != source.checksum()) {
        throw sam::local::LocalInputError(
            "unchanged wave shard checksum was modified");
      }
      const auto rebuilt = BuildLogicalTensorShard(
          {source.shard_id(), source.block_id(), successor_generation,
           source.global_shape(), source.logical_range(),
           source.process_group_id(), source.owner_rank(),
           successor_manifest_checksums[ordinal]});
      manifest.push_back(rebuilt);
    }
    std::vector<std::size_t> consumed_replacements;
    consumed_replacements.reserve(replacements.size());
    std::vector<LocalTensorShard> local_shards;
    local_shards.reserve(current.local_shards_.size());
    std::size_t local_resident_bytes = 0;
    std::size_t local_new_resident_bytes = 0;
    for (const auto &logical : manifest) {
      if (logical.owner_rank() != current.logical_rank_) continue;
      const bool replaced =
          std::find(replaced_blocks.begin(), replaced_blocks.end(),
                    logical.block_id()) != replaced_blocks.end();
      if (replaced) {
        auto input = std::find_if(
            replacements.begin(), replacements.end(), [&](const auto &value) {
              return value.shard_id == logical.shard_id();
            });
        if (input == replacements.end() ||
            std::find(consumed_replacements.begin(),
                      consumed_replacements.end(), input->shard_id) !=
                consumed_replacements.end() ||
            input->payload.size() != logical.logical_range().element_count() ||
            !CheckReplacement(*input, current, logical.checksum())) {
          throw sam::local::LocalInputError(
              "within-block wave replacement shard is incomplete");
        }
        const auto bytes = sam::local::CheckedMultiply(
            {input->payload.size(), sizeof(sam::Complex)});
        auto storage = detail::AdoptLocalTensorShardStorage(
            std::move(input->payload), std::move(input->reservation));
        local_shards.push_back(LocalTensorShard(logical, std::move(storage)));
        local_resident_bytes =
            sam::local::CheckedAdd({local_resident_bytes, bytes});
        local_new_resident_bytes =
            sam::local::CheckedAdd({local_new_resident_bytes, bytes});
        consumed_replacements.push_back(input->shard_id);
      } else {
        const auto source = std::find_if(
            current.local_shards_.begin(), current.local_shards_.end(),
            [&](const auto &value) {
              return value.logical().shard_id() == logical.shard_id();
            });
        if (source == current.local_shards_.end() ||
            !SameShapeAndRange(source->logical(), logical)) {
          throw sam::local::LocalInputError(
              "unchanged wave shard storage is incompatible");
        }
        const auto bytes = sam::local::CheckedMultiply(
            {source->payload().size(), sizeof(sam::Complex)});
        local_shards.push_back(LocalTensorShard(logical, source->storage_));
        local_resident_bytes =
            sam::local::CheckedAdd({local_resident_bytes, bytes});
      }
    }
    if (consumed_replacements.size() != replacements.size()) {
      throw sam::local::LocalInputError(
          "within-block wave has an unexpected local replacement");
    }

    DistributedPartitionIdentityInput partition_input{
        current.partition_identity_->partition_fingerprint_,
        current.partition_identity_->partition_generation_,
        current.partition_identity_->source_circuit_fingerprint_,
        current.partition_identity_->ordered_blocks_};
    auto partition = std::unique_ptr<DistributedPartitionIdentity>(
        new DistributedPartitionIdentity(
            std::move(partition_input),
            current.partition_identity_->fingerprint_));

    std::vector<DistributedSchmidtBond> bonds;
    bonds.reserve(current.bonds_.size());
    for (const auto &bond : current.bonds_) {
      bonds.push_back(DistributedSchmidtBond(
          bond.left_block_id_, bond.right_block_id_, successor_generation,
          bond.checksum_, bond.storage_));
      local_resident_bytes = sam::local::CheckedAdd(
          {local_resident_bytes,
           sam::local::CheckedMultiply(
               {bond.singular_values().size(), sizeof(double)})});
    }

    std::uint64_t fingerprint = UINT64_C(14695981039346656037);
    HashWord(&fingerprint, wave_fingerprint);
    HashWord(&fingerprint, current.state_generation_);
    HashWord(&fingerprint, successor_generation);
    HashWord(&fingerprint, current.partition_identity_->fingerprint_);
    HashWord(&fingerprint, replaced_block_ids.size());
    for (const auto block : replaced_block_ids) HashWord(&fingerprint, block);
    for (const auto checksum : successor_manifest_checksums) {
      HashWord(&fingerprint, checksum);
    }

    DistributedBlockMps successor(
        current.source_circuit_fingerprint_, current.partition_generation_,
        successor_generation, current.logical_rank_, current.world_size_,
        current.process_group_id_, std::move(manifest),
        std::move(local_shards), std::move(partition), std::move(bonds),
        current.ledger_, current.commit_control_, local_resident_bytes);
    return DistributedLayerWaveTransaction(
        std::move(successor), std::move(control),
        current.state_generation_, successor_generation, fingerprint,
        wave_fingerprint, local_new_resident_bytes);
  } catch (...) {
    detail::ReleaseDistributedCommitControl(control);
    throw;
  }
}

DistributedLayerWaveTransaction::OwnedReplacement::OwnedReplacement(
    const DistributedBlockMps &state, DistributedLayerWaveReplacementInput input)
    : DistributedLayerWaveReplacementInput(std::move(input)), checksum(0),
      source(&state), generation(state.state_generation()) {
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
  RecordLayerWavePayloadScanForTest();
#endif
  if (!TryComputeFiniteComplex128Checksum(payload, &checksum)) {
    throw sam::local::NumericalFailure("within-block wave candidate is nonfinite");
  }
}

bool DistributedLayerWaveTransaction::CheckReplacement(
    const DistributedLayerWaveReplacementInput &input,
    const DistributedBlockMps &, std::uint64_t checksum) {
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
  RecordLayerWavePayloadScanForTest();
#endif
  std::uint64_t actual = 0;
  if (!TryComputeFiniteComplex128Checksum(input.payload, &actual)) {
    throw sam::local::NumericalFailure("within-block wave replacement is nonfinite");
  }
  return actual == checksum;
}

bool DistributedLayerWaveTransaction::CheckReplacement(
    const OwnedReplacement &input, const DistributedBlockMps &current,
    std::uint64_t checksum) {
  return input.source == &current &&
         input.generation == current.state_generation() &&
         input.checksum == checksum;
}

DistributedLayerWaveTransaction
DistributedLayerWaveTransaction::AssembleUsingAcquiredControl(
    const DistributedBlockMps &current,
    const std::vector<std::size_t> &replaced_block_ids,
    std::vector<DistributedLayerWaveReplacementInput> replacements,
    const std::vector<std::uint64_t> &checksums, std::uint64_t fingerprint,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    std::shared_ptr<detail::DistributedCommitControl> control) {
  return AssembleImpl(current, replaced_block_ids, std::move(replacements),
                      checksums, fingerprint, ledger, std::move(control));
}

DistributedLayerWaveTransaction DistributedLayerWaveTransaction::AssembleOwned(
    const DistributedBlockMps &current,
    const std::vector<std::size_t> &replaced_block_ids,
    std::vector<OwnedReplacement> replacements,
    const std::vector<std::uint64_t> &checksums, std::uint64_t fingerprint,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  if (!detail::TryAcquireDistributedCommitControl(current.commit_control_)) {
    throw sam::local::LocalInputError(
        "distributed state already has a live wave transaction");
  }
  return AssembleImpl(current, replaced_block_ids, std::move(replacements),
                      checksums, fingerprint, ledger, current.commit_control_);
}

DistributedLayerWaveTransaction DistributedLayerWaveTransaction::Assemble(
    const DistributedBlockMps &current,
    const std::vector<std::size_t> &replaced_block_ids,
    std::vector<DistributedLayerWaveReplacementInput> replacements,
    const std::vector<std::uint64_t> &successor_manifest_checksums,
    std::uint64_t wave_fingerprint,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  if (current.storage_kind() != DistributedMpsStorageKind::kCanonicalShards ||
        !current.formal_bound() || ledger == nullptr ||
      current.ledger_ != ledger || wave_fingerprint == 0 ||
      replaced_block_ids.empty() ||
      successor_manifest_checksums.size() != current.manifest_.size()) {
    throw sam::local::LocalInputError(
        "within-block wave transaction identity is incomplete");
  }
  if (!detail::TryAcquireDistributedCommitControl(current.commit_control_)) {
    throw sam::local::LocalInputError(
        "distributed state already has a live wave transaction");
  }
  return AssembleUsingAcquiredControl(
      current, replaced_block_ids, std::move(replacements),
      successor_manifest_checksums, wave_fingerprint, ledger,
      current.commit_control_);
}

DistributedLayerWaveTransaction BuildDistributedLayerWaveTransaction(
    const DistributedBlockMps &current,
    const std::vector<std::size_t> &replaced_block_ids,
    std::vector<DistributedLayerWaveReplacementInput> replacements,
    const std::vector<std::uint64_t> &successor_manifest_checksums,
    std::uint64_t wave_fingerprint,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  return DistributedLayerWaveTransaction::Assemble(
      current, replaced_block_ids, std::move(replacements),
      successor_manifest_checksums, wave_fingerprint, ledger);
}

void CommitDistributedLayerWaveTransaction(
    DistributedBlockMps *state, DistributedLayerWaveTransaction &&transaction,
    CollectiveTransport &transport, std::uint64_t commit_event_id) {
  auto local = NoDistributedFailure();
  try {
    if (state == nullptr || !transaction.Matches(*state) ||
        state->logical_rank() != transport.logical_rank() ||
        state->world_size() != transport.logical_size() ||
        commit_event_id == 0) {
      throw sam::local::LocalInputError(
          "within-block wave commit identity is stale");
    }
  } catch (...) {
    local = BuildDistributedFailure(CurrentFailureCode(),
                                    transport.logical_rank(),
                                    commit_event_id, 0);
  }
  const auto key = BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), transaction.wave_fingerprint_,
       commit_event_id, 0, transaction.source_generation_});
  RequireAgreement(local, transport.Agree(key, local));
  transaction.CommitInto(state);
}

void CommitDistributedLayerWaveTransactionForTest(
    DistributedBlockMps *state,
    DistributedLayerWaveTransaction &&transaction) noexcept {
  if (state != nullptr && transaction.Matches(*state)) {
    transaction.CommitInto(state);
  }
}

}  // namespace sam::distributed

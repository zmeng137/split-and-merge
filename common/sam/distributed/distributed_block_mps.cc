#include "distributed/distributed_block_mps.h"
#include "distributed/distributed_partition_fingerprint.h"

#include "local/local_errors.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <unordered_set>
#include <utility>

namespace sam::distributed {

namespace detail {

class LocalTensorShardStorage {
 public:
  LocalTensorShardStorage(std::vector<sam::Complex> payload,
                          sam::local::MemoryReservation reservation)
      : payload_(std::move(payload)), reservation_(std::move(reservation)) {}

  const std::vector<sam::Complex> &payload() const noexcept { return payload_; }

 private:
  std::vector<sam::Complex> payload_;
  sam::local::MemoryReservation reservation_;
};

class DistributedSchmidtBondStorage {
 public:
  DistributedSchmidtBondStorage(
      std::vector<double> singular_values,
      sam::local::MemoryReservation reservation)
      : singular_values_(std::move(singular_values)),
        reservation_(std::move(reservation)) {}

  const std::vector<double> &singular_values() const noexcept {
    return singular_values_;
  }

 private:
  std::vector<double> singular_values_;
  sam::local::MemoryReservation reservation_;
};

class DistributedCommitControl {
 public:
  std::atomic<bool> leased{false};
};

bool TryAcquireDistributedCommitControl(
    const std::shared_ptr<DistributedCommitControl> &control) noexcept {
  bool expected = false;
  return control != nullptr && control->leased.compare_exchange_strong(
                                   expected, true,
                                   std::memory_order_acq_rel,
                                   std::memory_order_acquire);
}

void ReleaseDistributedCommitControl(
    const std::shared_ptr<DistributedCommitControl> &control) noexcept {
  if (control != nullptr) {
    control->leased.store(false, std::memory_order_release);
  }
}

std::shared_ptr<const LocalTensorShardStorage> AdoptLocalTensorShardStorage(
    std::vector<sam::Complex> payload,
    sam::local::MemoryReservation reservation) {
  return std::shared_ptr<const LocalTensorShardStorage>(
      new LocalTensorShardStorage(std::move(payload),
                                  std::move(reservation)));
}

std::shared_ptr<const DistributedSchmidtBondStorage>
AdoptDistributedSchmidtBondStorage(
    std::vector<double> singular_values,
    sam::local::MemoryReservation reservation) {
  return std::shared_ptr<const DistributedSchmidtBondStorage>(
      new DistributedSchmidtBondStorage(std::move(singular_values),
                                        std::move(reservation)));
}

}  // namespace detail

namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void HashByte(std::uint64_t *hash, std::uint8_t value) noexcept {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashWord(std::uint64_t *hash, std::uint64_t value) noexcept {
  for (unsigned int shift = 0; shift < 64; shift += 8) {
    HashByte(hash, static_cast<std::uint8_t>((value >> shift) & UINT64_C(0xff)));
  }
}

void HashString(std::uint64_t *hash, const std::string &value) noexcept {
  HashWord(hash, value.size());
  for (const unsigned char byte : value) {
    HashByte(hash, byte);
  }
}


std::uint64_t ComputeSpectrumChecksum(
    const std::vector<double> &singular_values) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashWord(&hash, singular_values.size());
  for (const auto value : singular_values) {
    std::uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value),
                  "double checksum requires 64-bit values");
    std::memcpy(&bits, &value, sizeof(bits));
    HashWord(&hash, bits);
  }
  return hash;
}

void ValidatePartitionInput(
    const DistributedPartitionIdentityInput &input,
    const std::string &source_circuit_fingerprint,
    const std::vector<LogicalTensorShard> &canonical_manifest) {
  if (input.source_circuit_fingerprint.empty() ||
      input.source_circuit_fingerprint != source_circuit_fingerprint ||
      input.ordered_blocks.empty()) {
    throw sam::local::LocalInputError(
        "distributed partition identity is invalid");
  }

  std::vector<std::size_t> manifest_block_ids;
  for (const auto &shard : canonical_manifest) {
    if (manifest_block_ids.empty() ||
        manifest_block_ids.back() != shard.block_id()) {
      manifest_block_ids.push_back(shard.block_id());
    }
  }
  if (manifest_block_ids.size() != input.ordered_blocks.size()) {
    throw sam::local::LocalInputError(
        "distributed partition block set does not match the manifest");
  }

  std::unordered_set<std::size_t> site_ids;
  for (std::size_t index = 0; index < input.ordered_blocks.size(); ++index) {
    const auto &block = input.ordered_blocks[index];
    if (block.block_id != manifest_block_ids[index] ||
        block.physical_site_ids.empty()) {
      throw sam::local::LocalInputError(
          "distributed partition block order is not canonical");
    }
    for (const auto site_id : block.physical_site_ids) {
      if (!site_ids.insert(site_id).second) {
        throw sam::local::LocalInputError(
            "distributed partition physical sites must be unique");
      }
    }
  }
}

}  // namespace

std::uint64_t detail::ComputeDistributedPartitionFingerprint(
    const DistributedPartitionIdentityInput &input) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashWord(&hash, input.partition_fingerprint);
  HashWord(&hash, input.partition_generation);
  HashString(&hash, input.source_circuit_fingerprint);
  HashWord(&hash, input.ordered_blocks.size());
  for (const auto &block : input.ordered_blocks) {
    HashWord(&hash, block.block_id);
    HashWord(&hash, block.physical_site_ids.size());
    for (const auto site_id : block.physical_site_ids) {
      HashWord(&hash, site_id);
    }
  }
  return hash;
}

DistributedPartitionIdentity::DistributedPartitionIdentity(
    DistributedPartitionIdentityInput input,
    std::uint64_t fingerprint)
    : partition_fingerprint_(input.partition_fingerprint),
      partition_generation_(input.partition_generation),
      source_circuit_fingerprint_(
          std::move(input.source_circuit_fingerprint)),
      ordered_blocks_(std::move(input.ordered_blocks)),
      fingerprint_(fingerprint) {}

std::uint64_t DistributedPartitionIdentity::partition_fingerprint()
    const noexcept {
  return partition_fingerprint_;
}

std::uint64_t DistributedPartitionIdentity::partition_generation()
    const noexcept {
  return partition_generation_;
}

const std::string &
DistributedPartitionIdentity::source_circuit_fingerprint() const noexcept {
  return source_circuit_fingerprint_;
}

const std::vector<DistributedPartitionBlockInput> &
DistributedPartitionIdentity::ordered_blocks() const noexcept {
  return ordered_blocks_;
}

std::uint64_t DistributedPartitionIdentity::fingerprint() const noexcept {
  return fingerprint_;
}

DistributedSchmidtBond::DistributedSchmidtBond(
    std::size_t left_block_id,
    std::size_t right_block_id,
    std::uint64_t state_generation,
    std::uint64_t checksum,
    std::shared_ptr<const detail::DistributedSchmidtBondStorage> storage)
    : left_block_id_(left_block_id),
      right_block_id_(right_block_id),
      state_generation_(state_generation),
      checksum_(checksum),
      storage_(std::move(storage)) {}

std::size_t DistributedSchmidtBond::left_block_id() const noexcept {
  return left_block_id_;
}

std::size_t DistributedSchmidtBond::right_block_id() const noexcept {
  return right_block_id_;
}

std::uint64_t DistributedSchmidtBond::state_generation() const noexcept {
  return state_generation_;
}

const std::vector<double> &DistributedSchmidtBond::singular_values()
    const noexcept {
  return storage_->singular_values();
}

std::uint64_t DistributedSchmidtBond::checksum() const noexcept {
  return checksum_;
}

LocalTensorShard::LocalTensorShard(
    const LogicalTensorShard &logical,
    std::shared_ptr<const detail::LocalTensorShardStorage> storage)
    : logical_(new LogicalTensorShard(logical)), storage_(std::move(storage)) {}

const LogicalTensorShard &LocalTensorShard::logical() const noexcept {
  return *logical_;
}

const std::vector<sam::Complex> &LocalTensorShard::payload() const noexcept {
  return storage_->payload();
}

DistributedBlockMps::DistributedBlockMps(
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
    std::shared_ptr<const DistributedNativeMpsStorage> native_storage)
    : source_circuit_fingerprint_(std::move(source_circuit_fingerprint)),
      partition_generation_(partition_generation),
      state_generation_(state_generation),
      logical_rank_(logical_rank),
      world_size_(world_size),
      process_group_id_(std::move(process_group_id)),
      manifest_(std::move(manifest)),
      local_shards_(std::move(local_shards)),
      partition_identity_(std::move(partition_identity)),
      bonds_(std::move(bonds)),
      ledger_(std::move(ledger)),
      commit_control_(std::move(commit_control)),
      local_resident_bytes_(local_resident_bytes),
      native_storage_(std::move(native_storage)) {}

const std::string &DistributedBlockMps::source_circuit_fingerprint()
    const noexcept {
  return source_circuit_fingerprint_;
}

std::uint64_t DistributedBlockMps::partition_generation() const noexcept {
  return partition_generation_;
}

std::uint64_t DistributedBlockMps::state_generation() const noexcept {
  return state_generation_;
}

std::size_t DistributedBlockMps::logical_rank() const noexcept {
  return logical_rank_;
}

std::size_t DistributedBlockMps::world_size() const noexcept {
  return world_size_;
}

const std::string &DistributedBlockMps::process_group_id() const noexcept {
  return process_group_id_;
}

const std::vector<LogicalTensorShard> &DistributedBlockMps::manifest()
    const {
  if (native_storage_) throw sam::local::LocalInputError("native state has no canonical shard manifest; materialize explicitly");
  return manifest_;
}

const std::vector<LocalTensorShard> &DistributedBlockMps::local_shards()
    const {
  if (native_storage_) throw sam::local::LocalInputError("native state has no canonical shard payload; materialize explicitly");
  return local_shards_;
}

std::uint64_t DistributedBlockMps::storage_fingerprint() const noexcept {
  if (native_storage_) return native_storage_->fingerprint();
  std::uint64_t h=UINT64_C(1469598103934665603);
  // Canonical metadata identity is distinct from native execution receipts.
  h ^= UINT64_C(0x43414e4f4e494341);
  for (const auto& shard : manifest_) {
    h ^= shard.checksum(); h *= UINT64_C(1099511628211);
  }
  return h;
}

bool DistributedBlockMps::formal_bound() const noexcept {
  return partition_identity_ != nullptr;
}

const DistributedPartitionIdentity *
DistributedBlockMps::partition_identity() const noexcept {
  return partition_identity_.get();
}

const std::vector<DistributedSchmidtBond> &DistributedBlockMps::bonds()
    const noexcept {
  return bonds_;
}

std::size_t DistributedBlockMps::local_resident_bytes() const noexcept {
  return local_resident_bytes_;
}

DistributedBlockMps DistributedBlockMps::Create(
    std::string source_circuit_fingerprint,
    std::uint64_t partition_generation,
    std::uint64_t state_generation,
    std::size_t logical_rank,
    std::size_t world_size,
    std::vector<LogicalTensorShard> manifest,
    std::vector<LocalTensorShardInput> local_payloads,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  return CreateImpl(
      std::move(source_circuit_fingerprint), partition_generation,
      state_generation, logical_rank, world_size, std::move(manifest),
      std::move(local_payloads), nullptr, {}, {}, {}, ledger);
}

DistributedBlockMps DistributedBlockMps::CreateFormal(
    DistributedPartitionIdentityInput partition,
    std::uint64_t state_generation,
    std::size_t logical_rank,
    std::size_t world_size,
    std::vector<LogicalTensorShard> manifest,
    std::vector<LocalTensorShardInput> local_payloads,
    std::vector<DistributedSchmidtBondInput> bonds,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  const auto partition_generation = partition.partition_generation;
  auto source_circuit_fingerprint = partition.source_circuit_fingerprint;
  return CreateImpl(
      std::move(source_circuit_fingerprint), partition_generation,
      state_generation, logical_rank, world_size, std::move(manifest),
      std::move(local_payloads),
      std::unique_ptr<DistributedPartitionIdentityInput>(
          new DistributedPartitionIdentityInput(std::move(partition))),
      std::move(bonds), {}, {}, ledger);
}

DistributedBlockMps DistributedBlockMps::CreateFormalLeased(
    DistributedPartitionIdentityInput partition,
    std::uint64_t state_generation, std::size_t logical_rank,
    std::size_t world_size, std::vector<LogicalTensorShard> manifest,
    std::vector<LeasedLocalTensorShardInput> local_payloads,
    std::vector<LeasedDistributedSchmidtBondInput> bonds,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  return CreateFormalLeasedImpl(
      std::move(partition), state_generation, logical_rank, world_size,
      std::move(manifest), std::move(local_payloads), std::move(bonds), ledger, {});
}

DistributedBlockMps::ValidatedRegroupPayload
DistributedBlockMps::SealRegroupPayload(
    LeasedBuffer<sam::Complex> payload, const LogicalTensorShard& identity,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger) {
  if (!ledger || !payload.BelongsTo(ledger) ||
      payload.memory_kind() != sam::local::MemoryKind::kResident ||
      payload.reserved_bytes() != sam::local::CheckedMultiply(
          {payload.size(), sizeof(sam::Complex)})) {
    throw sam::local::LocalInputError("regroup seal requires exact resident ownership");
  }
  if (payload.size() != identity.logical_range().element_count()) {
    throw sam::local::LocalInputError("regroup seal shape does not match payload");
  }
  std::uint64_t checksum = 0;
  if (!TryComputeFiniteComplex128Checksum(payload.values(), &checksum)) {
    throw sam::local::LocalInputError("regroup candidate payload must be finite");
  }
  return ValidatedRegroupPayload(std::move(payload), checksum, identity);
}

DistributedBlockMps DistributedBlockMps::CreateFormalSealed(
    DistributedPartitionIdentityInput partition,
    std::uint64_t state_generation, std::size_t logical_rank,
    std::size_t world_size, std::vector<LogicalTensorShard> manifest,
    std::vector<ValidatedRegroupShardInput> local_payloads,
    std::vector<LeasedDistributedSchmidtBondInput> bonds,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger) {
  std::vector<LeasedLocalTensorShardInput> inputs;
  std::vector<std::uint64_t> checksums;
  inputs.reserve(local_payloads.size());
  checksums.reserve(local_payloads.size());
  for (auto& input : local_payloads) {
    if (!input.second.identity_) {
      throw sam::local::LocalInputError("regroup integrity seal has been consumed");
    }
    const auto& sealed = *input.second.identity_;
    const auto found = std::find_if(manifest.begin(), manifest.end(),
        [&](const LogicalTensorShard& logical) { return logical.shard_id() == input.first; });
    if (found == manifest.end() || sealed.owner_rank() != logical_rank ||
        sealed.generation() != state_generation ||
        sealed.block_id() != found->block_id() ||
        sealed.owner_rank() != found->owner_rank() ||
        sealed.generation() != found->generation() ||
        sealed.process_group_id() != found->process_group_id() ||
        sealed.global_shape().extents() != found->global_shape().extents() ||
        sealed.logical_range().begin() != found->logical_range().begin() ||
        sealed.logical_range().extent() != found->logical_range().extent()) {
      throw sam::local::LocalInputError("regroup seal identity does not match candidate");
    }
    checksums.push_back(input.second.checksum_);
    inputs.push_back({input.first, std::move(input.second.payload_)});
  }
  // No user callback or mutable alias is admitted between releasing the seals
  // and adopting the exact buffers with the usual manifest/lease validation.
  return CreateFormalLeasedImpl(
      std::move(partition), state_generation, logical_rank, world_size,
      std::move(manifest), std::move(inputs), std::move(bonds), ledger,
      std::move(checksums));
}

DistributedBlockMps DistributedBlockMps::CreateFormalLeasedImpl(
    DistributedPartitionIdentityInput partition,
    std::uint64_t state_generation, std::size_t logical_rank,
    std::size_t world_size, std::vector<LogicalTensorShard> manifest,
    std::vector<LeasedLocalTensorShardInput> local_payloads,
    std::vector<LeasedDistributedSchmidtBondInput> bonds,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger,
    std::vector<std::uint64_t> sealed_checksums) {
  if (ledger == nullptr) {
    throw sam::local::LocalInputError(
        "leased formal state requires a memory ledger");
  }
  std::vector<LocalTensorShardInput> values;
  std::vector<sam::local::MemoryReservation> reservations;
  values.reserve(local_payloads.size());
  reservations.reserve(local_payloads.size());
  for (auto &input : local_payloads) {
    if (input.payload.memory_kind() != sam::local::MemoryKind::kResident ||
        !input.payload.BelongsTo(ledger) ||
        input.payload.reserved_bytes() !=
            sam::local::CheckedMultiply(
                {input.payload.size(), sizeof(sam::Complex)})) {
      throw sam::local::LocalInputError(
          "leased local tensor input is not an exact resident payload");
    }
    auto released = std::move(input.payload).ReleaseStorage();
    values.push_back({input.shard_id, std::move(released.values)});
    reservations.push_back(std::move(released.reservation));
  }

  std::vector<DistributedSchmidtBondInput> bond_values;
  std::vector<sam::local::MemoryReservation> bond_reservations;
  bond_values.reserve(bonds.size());
  bond_reservations.reserve(bonds.size());
  for (auto &input : bonds) {
    if (input.singular_values.memory_kind() !=
            sam::local::MemoryKind::kResident ||
        !input.singular_values.BelongsTo(ledger) ||
        input.singular_values.reserved_bytes() !=
            sam::local::CheckedMultiply(
                {input.singular_values.size(), sizeof(double)})) {
      throw sam::local::LocalInputError(
          "leased Schmidt input is not an exact resident payload");
    }
    auto released = std::move(input.singular_values).ReleaseStorage();
    bond_values.push_back({input.left_block_id, input.right_block_id,
                           std::move(released.values)});
    bond_reservations.push_back(std::move(released.reservation));
  }

  const auto partition_generation = partition.partition_generation;
  auto source_circuit_fingerprint = partition.source_circuit_fingerprint;
  return CreateImpl(
      std::move(source_circuit_fingerprint), partition_generation,
      state_generation, logical_rank, world_size, std::move(manifest),
      std::move(values),
      std::unique_ptr<DistributedPartitionIdentityInput>(
          new DistributedPartitionIdentityInput(std::move(partition))),
      std::move(bond_values), std::move(reservations),
      std::move(bond_reservations), ledger, std::move(sealed_checksums));
}

DistributedBlockMps DistributedBlockMps::CreateImpl(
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
    std::vector<std::uint64_t> sealed_checksums) {
  if (source_circuit_fingerprint.empty() || ledger == nullptr ||
      world_size == 0 || logical_rank >= world_size) {
    throw sam::local::LocalInputError(
        "distributed block MPS construction identity is invalid");
  }
  ValidateLogicalTensorManifest(manifest, world_size, state_generation);

  std::vector<std::size_t> order(manifest.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::sort(order.begin(), order.end(), [&](std::size_t left,
                                            std::size_t right) {
    if (manifest[left].block_id() != manifest[right].block_id()) {
      return manifest[left].block_id() < manifest[right].block_id();
    }
    return manifest[left].shard_id() < manifest[right].shard_id();
  });
  std::vector<LogicalTensorShard> canonical_manifest;
  canonical_manifest.reserve(manifest.size());
  for (const auto index : order) {
    canonical_manifest.push_back(manifest[index]);
  }

  std::unique_ptr<DistributedPartitionIdentity> partition_identity;
  if (partition_input != nullptr) {
    ValidatePartitionInput(*partition_input, source_circuit_fingerprint,
                           canonical_manifest);
    const auto fingerprint = detail::ComputeDistributedPartitionFingerprint(*partition_input);
    partition_identity.reset(new DistributedPartitionIdentity(
        std::move(*partition_input), fingerprint));
  } else if (!bond_inputs.empty()) {
    throw sam::local::LocalInputError(
        "unbound distributed state cannot carry Schmidt bonds");
  }

  std::vector<std::size_t> expected_local_indices;
  for (std::size_t index = 0; index < canonical_manifest.size(); ++index) {
    if (canonical_manifest[index].owner_rank() == logical_rank) {
      expected_local_indices.push_back(index);
    }
  }
  if (local_payloads.size() != expected_local_indices.size()) {
    throw sam::local::LocalInputError(
        "local tensor shard payload set is incomplete");
  }
  if (!sealed_checksums.empty() &&
      sealed_checksums.size() != local_payloads.size()) {
    throw sam::local::LocalInputError("regroup integrity seal set is incomplete");
  }
  if ((!local_reservations.empty() &&
       local_reservations.size() != local_payloads.size()) ||
      (!bond_reservations.empty() &&
       bond_reservations.size() != bond_inputs.size())) {
    throw sam::local::LocalInputError(
        "leased formal state reservation set is incomplete");
  }

  std::vector<std::size_t> payload_for_manifest(
      canonical_manifest.size(), local_payloads.size());
  std::unordered_set<std::size_t> supplied_ids;
  supplied_ids.reserve(local_payloads.size());
  std::size_t local_resident_bytes = 0;
  for (std::size_t payload_index = 0;
       payload_index < local_payloads.size(); ++payload_index) {
    const auto shard_id = local_payloads[payload_index].shard_id;
    if (!supplied_ids.insert(shard_id).second) {
      throw sam::local::LocalInputError(
          "local tensor shard payload identity must be unique");
    }
    const auto found = std::find_if(
        expected_local_indices.begin(), expected_local_indices.end(),
        [&](std::size_t index) {
          return canonical_manifest[index].shard_id() == shard_id;
        });
    if (found == expected_local_indices.end()) {
      throw sam::local::LocalInputError(
          "local tensor shard payload is not owned by this rank");
    }
    const auto manifest_index = *found;
    const auto &logical = canonical_manifest[manifest_index];
    const auto &payload = local_payloads[payload_index].payload;
    if (payload.size() != logical.logical_range().element_count()) {
      throw sam::local::LocalInputError(
          "local tensor shard payload size does not match its range");
    }
    std::uint64_t checksum = 0;
    if (sealed_checksums.empty()) {
      if (!TryComputeFiniteComplex128Checksum(payload, &checksum)) {
        throw sam::local::LocalInputError("local tensor shard payload must be finite");
      }
    } else {
      checksum = sealed_checksums[payload_index];
    }
    if (checksum != logical.checksum()) {
      throw sam::local::LocalInputError(
          "local tensor shard payload checksum mismatch");
    }
    payload_for_manifest[manifest_index] = payload_index;
    local_resident_bytes = sam::local::CheckedAdd(
        {local_resident_bytes,
         sam::local::CheckedMultiply({payload.size(), sizeof(sam::Complex)})});
  }
  for (const auto manifest_index : expected_local_indices) {
    if (payload_for_manifest[manifest_index] == local_payloads.size()) {
      throw sam::local::LocalInputError(
          "local tensor shard payload set is incomplete");
    }
  }

  if (partition_identity != nullptr) {
    const auto &blocks = partition_identity->ordered_blocks();
    const auto expected_bonds = blocks.size() - 1;
    if (bond_inputs.size() != expected_bonds) {
      throw sam::local::LocalInputError(
          "distributed Schmidt bond set is incomplete");
    }
    for (std::size_t index = 0; index < bond_inputs.size(); ++index) {
      const auto &bond = bond_inputs[index];
      if (bond.left_block_id != blocks[index].block_id ||
          bond.right_block_id != blocks[index + 1].block_id ||
          bond.singular_values.empty()) {
        throw sam::local::LocalInputError(
            "distributed Schmidt bond order is invalid");
      }
      for (const auto value : bond.singular_values) {
        if (!std::isfinite(value) || value < 0.0) {
          throw sam::local::LocalInputError(
              "distributed Schmidt values must be finite and nonnegative");
        }
      }
    }
  }

  std::vector<LocalTensorShard> local_shards;
  local_shards.reserve(expected_local_indices.size());
  for (const auto manifest_index : expected_local_indices) {
    const auto payload_index = payload_for_manifest[manifest_index];
    auto &payload = local_payloads[payload_index].payload;
    const auto bytes = sam::local::CheckedMultiply(
        {payload.size(), sizeof(sam::Complex)});
    auto reservation = local_reservations.empty()
                           ? ledger->ReserveResident(bytes)
                           : std::move(local_reservations[payload_index]);
    if (reservation.kind() != sam::local::MemoryKind::kResident ||
        reservation.bytes() != bytes || !reservation.BelongsTo(ledger)) {
      throw sam::local::LocalInputError(
          "local tensor reservation is inconsistent");
    }
    auto storage = std::shared_ptr<const detail::LocalTensorShardStorage>(
        new detail::LocalTensorShardStorage(
            std::move(payload), std::move(reservation)));
    local_shards.push_back(
        LocalTensorShard(canonical_manifest[manifest_index],
                         std::move(storage)));
  }

  std::vector<DistributedSchmidtBond> bonds;
  bonds.reserve(bond_inputs.size());
  for (std::size_t bond_index = 0; bond_index < bond_inputs.size();
       ++bond_index) {
    auto &bond = bond_inputs[bond_index];
    const auto bytes = sam::local::CheckedMultiply(
        {bond.singular_values.size(), sizeof(double)});
    auto reservation = bond_reservations.empty()
                           ? ledger->ReserveResident(bytes)
                           : std::move(bond_reservations[bond_index]);
    if (reservation.kind() != sam::local::MemoryKind::kResident ||
        reservation.bytes() != bytes || !reservation.BelongsTo(ledger)) {
      throw sam::local::LocalInputError(
          "Schmidt reservation is inconsistent");
    }
    const auto checksum = ComputeSpectrumChecksum(bond.singular_values);
    auto storage =
        std::shared_ptr<const detail::DistributedSchmidtBondStorage>(
            new detail::DistributedSchmidtBondStorage(
                std::move(bond.singular_values), std::move(reservation)));
    bonds.push_back(DistributedSchmidtBond(
        bond.left_block_id, bond.right_block_id, state_generation, checksum,
        std::move(storage)));
    local_resident_bytes =
        sam::local::CheckedAdd({local_resident_bytes, bytes});
  }

  const auto process_group_id = canonical_manifest.front().process_group_id();
  return DistributedBlockMps(
      std::move(source_circuit_fingerprint), partition_generation,
      state_generation, logical_rank, world_size, process_group_id,
      std::move(canonical_manifest), std::move(local_shards),
      std::move(partition_identity), std::move(bonds), ledger,
      std::make_shared<detail::DistributedCommitControl>(),
      local_resident_bytes);
}

}  // namespace sam::distributed

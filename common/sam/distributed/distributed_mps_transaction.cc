#include "distributed/distributed_mps_transaction.h"

#include "local/local_errors.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);
constexpr std::size_t kManifestWords = 6;

void HashWord(std::uint64_t value, std::uint64_t *hash) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    *hash ^= (value >> shift) & UINT64_C(0xff);
    *hash *= kFnvPrime;
  }
}

void HashString(const std::string &value, std::uint64_t *hash) noexcept {
  HashWord(value.size(), hash);
  for (const unsigned char byte : value) {
    *hash ^= byte;
    *hash *= kFnvPrime;
  }
}

bool FitsU64(std::size_t value) noexcept {
  return value <= static_cast<std::size_t>(
                      std::numeric_limits<std::uint64_t>::max());
}

bool FitsSize(std::uint64_t value) noexcept {
  if constexpr (sizeof(std::size_t) < sizeof(std::uint64_t)) {
    return value <= std::numeric_limits<std::size_t>::max();
  }
  return true;
}

std::uint64_t SpectrumChecksum(const std::vector<double> &values) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashWord(values.size(), &hash);
  for (const double value : values) {
    std::uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    HashWord(bits, &hash);
  }
  return hash;
}

std::uint64_t LogicalTaskFingerprint(
    const sam::local::CrossBlockGateTask &task) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashWord(task.layer_index(), &hash);
  HashWord(task.gate_ordinal(), &hash);
  HashWord(task.left_block_index(), &hash);
  HashWord(task.right_block_index(), &hash);
  HashWord(task.left_block_id(), &hash);
  HashWord(task.right_block_id(), &hash);
  const auto hash_endpoint = [&](const sam::local::EndpointBinding &endpoint) {
    HashWord(endpoint.site(), &hash);
    HashWord(static_cast<std::uint64_t>(endpoint.side()), &hash);
    HashWord(endpoint.local_position(), &hash);
  };
  hash_endpoint(task.first_endpoint());
  hash_endpoint(task.second_endpoint());
  for (const auto value : task.matrix()) {
    std::uint64_t real_bits = 0;
    std::uint64_t imaginary_bits = 0;
    const auto real = value.real();
    const auto imaginary = value.imag();
    std::memcpy(&real_bits, &real, sizeof(real_bits));
    std::memcpy(&imaginary_bits, &imaginary, sizeof(imaginary_bits));
    HashWord(real_bits, &hash);
    HashWord(imaginary_bits, &hash);
  }
  return hash;
}

void ValidatePublicationTask(
    const DistributedBlockMps &state,
    const sam::local::CrossBlockGateTask &task,
    const FixedPartitionExecutionSchedule &schedule) {
  const auto *partition = state.partition_identity();
  if (partition == nullptr || task.layer_index() != schedule.layer_ordinal() ||
      task.gate_ordinal() != schedule.gate_ordinal() ||
      task.left_block_index() >= partition->ordered_blocks().size() ||
      task.right_block_index() != task.left_block_index() + 1 ||
      task.right_block_index() >= partition->ordered_blocks().size() ||
      partition->ordered_blocks()[task.left_block_index()].block_id !=
          task.left_block_id() ||
      partition->ordered_blocks()[task.right_block_index()].block_id !=
          task.right_block_id()) {
    throw sam::local::LocalInputError(
        "distributed publication task binding is invalid");
  }
}

bool SameShapeAndRange(const LogicalTensorShard &left,
                       const LogicalTensorShard &right) noexcept {
  return left.shard_id() == right.shard_id() &&
         left.block_id() == right.block_id() &&
         left.global_shape().extents() == right.global_shape().extents() &&
         left.logical_range().begin() == right.logical_range().begin() &&
         left.logical_range().extent() == right.logical_range().extent() &&
         left.process_group_id() == right.process_group_id() &&
         left.owner_rank() == right.owner_rank();
}

const std::vector<std::size_t> &CurrentBlockShape(
    const DistributedBlockMps &current, std::size_t block_id) {
  const auto first = std::find_if(
      current.manifest().begin(), current.manifest().end(),
      [block_id](const auto &shard) { return shard.block_id() == block_id; });
  if (first == current.manifest().end() ||
      first->global_shape().extents().size() != 3) {
    throw sam::local::LocalInputError(
        "distributed successor source block shape is missing");
  }
  const auto &shape = first->global_shape().extents();
  for (const auto &shard : current.manifest()) {
    if (shard.block_id() == block_id &&
        shard.global_shape().extents() != shape) {
      throw sam::local::LocalInputError(
          "distributed successor source block shapes disagree");
    }
  }
  return shape;
}

void ValidateReplacementShape(
    const DistributedBlockMps &current, const GateLayout &layout,
    const FactorizationToGateRedistributionPlan &plan,
    FactorizationToGateSide side) {
  const auto &old_shape = CurrentBlockShape(
      current, plan.affected_block_id());
  const std::vector<std::size_t> expected =
      side == FactorizationToGateSide::kLeft
          ? std::vector<std::size_t>{
                old_shape[0], old_shape[1], plan.retained_rank()}
          : std::vector<std::size_t>{
                plan.retained_rank(), old_shape[1], old_shape[2]};
  if (plan.physical_fold_extent() == 0 || layout.shards().empty()) {
    throw sam::local::LocalInputError(
        "distributed successor replacement fold is invalid");
  }
  for (const auto &shard : layout.shards()) {
    if (shard.global_shape().extents() != expected ||
        shard.global_shape().extents()[1] %
                plan.physical_fold_extent() !=
            0) {
      throw sam::local::LocalInputError(
          "distributed successor replacement shape changes block semantics");
    }
  }
}

DistributedFailureCode CurrentFailureCode() noexcept {
  try {
    throw;
  } catch (const sam::local::ResourceLimit &) {
    return DistributedFailureCode::kResource;
  } catch (const std::bad_alloc &) {
    return DistributedFailureCode::kResource;
  } catch (const sam::local::NumericalFailure &) {
    return DistributedFailureCode::kBackend;
  } catch (const sam::local::LocalInputError &) {
    return DistributedFailureCode::kShape;
  } catch (...) {
    return DistributedFailureCode::kTransportFatal;
  }
}

[[noreturn]] void ThrowAgreedFailure(const DistributedFailureRecord &failure,
                                     const char *site) {
  switch (failure.code()) {
    case DistributedFailureCode::kResource:
      throw sam::local::ResourceLimit(site);
    case DistributedFailureCode::kNonFinite:
    case DistributedFailureCode::kBackend:
      throw sam::local::NumericalFailure(site);
    case DistributedFailureCode::kShape:
    case DistributedFailureCode::kProtocolMismatch:
      throw sam::local::LocalInputError(site);
    case DistributedFailureCode::kTransportFatal:
      throw sam::local::InternalFault(site);
    case DistributedFailureCode::kNone:
      throw sam::local::InternalFault(
          "distributed transaction attempted to throw success");
  }
  throw sam::local::InternalFault("unknown distributed transaction failure");
}

void RequireAgreed(const DistributedFailureRecord &local,
                   const DistributedFailureRecord &agreed,
                   const char *site) {
  if (!local.ok() && agreed.ok()) {
    throw sam::local::InternalFault(
        "distributed transaction lost a local failure");
  }
  if (!agreed.ok()) ThrowAgreedFailure(agreed, site);
}

CollectiveOperationKey PhaseKey(
    const CollectiveTransport &transport, std::uint64_t event,
    std::uint64_t phase, std::uint64_t generation,
    std::uint64_t schedule_fingerprint) {
  return BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), schedule_fingerprint, event,
       phase, generation});
}

void ValidatePreflight(
    const DistributedBlockMps &current,
    const DistributedSvdBackTransformCandidate &back_transform,
    const FixedPartitionExecutionSchedule &schedule,
    const GateLayout &left_layout, const GateLayout &right_layout,
    const FactorizationToGateRedistributionPlan &left_plan,
    const FactorizationToGateRedistributionPlan &right_plan,
    const CollectiveTransport &transport) {
  const auto *partition = current.partition_identity();
  if (!current.formal_bound() || partition == nullptr ||
      current.source_circuit_fingerprint() != schedule.circuit_fingerprint() ||
      partition->partition_fingerprint() != schedule.partition_fingerprint() ||
      current.partition_generation() != partition->partition_generation() ||
      current.state_generation() != schedule.state_generation() ||
      current.logical_rank() != transport.logical_rank() ||
      current.world_size() != transport.logical_size() ||
      current.world_size() != schedule.placement().ranks().size() ||
      current.process_group_id() != schedule.placement().process_group_id() ||
      transport.process_group_fingerprint() != schedule.placement().fingerprint() ||
      back_transform.logical_rank() != current.logical_rank()) {
    throw sam::local::LocalInputError(
        "distributed successor source identity is stale or incompatible");
  }
  const auto successor_generation = sam::local::CheckedAdd(
      {current.state_generation(), std::uint64_t{1}});
  const auto &events = schedule.events();
  if (left_plan.side() != FactorizationToGateSide::kLeft ||
      right_plan.side() != FactorizationToGateSide::kRight ||
      left_plan.completion_event_id() != events.left_reverse_redistribution ||
      right_plan.completion_event_id() != events.right_reverse_redistribution ||
      left_plan.destination_layout_fingerprint() != left_layout.fingerprint() ||
      right_plan.destination_layout_fingerprint() != right_layout.fingerprint() ||
      left_plan.source_plan_fingerprint() !=
          back_transform.left_plan_fingerprint() ||
      right_plan.source_plan_fingerprint() !=
          back_transform.right_plan_fingerprint() ||
      left_plan.retained_rank() != right_plan.retained_rank() ||
      left_plan.retained_rank() != back_transform.singular_values().size() ||
      back_transform.decision().retained_rank() != left_plan.retained_rank() ||
      left_layout.world_size() != current.world_size() ||
      right_layout.world_size() != current.world_size() ||
      left_layout.process_group_id() != current.process_group_id() ||
      right_layout.process_group_id() != current.process_group_id() ||
      left_plan.process_group_id() != current.process_group_id() ||
      right_plan.process_group_id() != current.process_group_id() ||
      left_plan.affected_block_id() == right_plan.affected_block_id()) {
    throw sam::local::LocalInputError(
        "distributed successor plan binding is invalid");
  }
  for (const auto *layout : {&left_layout, &right_layout}) {
    if (layout->shards().empty()) {
      throw sam::local::LocalInputError(
          "distributed successor layout is empty");
    }
    for (const auto &shard : layout->shards()) {
      const auto expected_block = layout == &left_layout
          ? left_plan.affected_block_id() : right_plan.affected_block_id();
      if (shard.block_id() != expected_block ||
          shard.generation() != successor_generation) {
        throw sam::local::LocalInputError(
            "distributed successor layout identity is invalid");
      }
    }
  }
  ValidateReplacementShape(
      current, left_layout, left_plan, FactorizationToGateSide::kLeft);
  ValidateReplacementShape(
      current, right_layout, right_plan, FactorizationToGateSide::kRight);
  const auto &blocks = partition->ordered_blocks();
  const auto left = std::find_if(
      blocks.begin(), blocks.end(), [&](const auto &block) {
        return block.block_id == left_plan.affected_block_id();
      });
  if (left == blocks.end() || std::next(left) == blocks.end() ||
      std::next(left)->block_id != right_plan.affected_block_id()) {
    throw sam::local::LocalInputError(
        "distributed successor blocks are not adjacent");
  }
}

std::vector<LogicalTensorShard> BuildManifestTemplate(
    const DistributedBlockMps &current, const GateLayout &left_layout,
    const GateLayout &right_layout,
    const FactorizationToGateRedistributionPlan &left_plan,
    const FactorizationToGateRedistributionPlan &right_plan,
    std::uint64_t successor_generation) {
  std::vector<LogicalTensorShardInput> inputs;
  inputs.reserve(current.manifest().size() -
                 std::count_if(current.manifest().begin(),
                               current.manifest().end(), [&](const auto &shard) {
                                 return shard.block_id() == left_plan.affected_block_id() ||
                                        shard.block_id() == right_plan.affected_block_id();
                               }) +
                 left_layout.shards().size() + right_layout.shards().size());
  for (const auto &shard : current.manifest()) {
    if (shard.block_id() == left_plan.affected_block_id() ||
        shard.block_id() == right_plan.affected_block_id()) {
      continue;
    }
    inputs.push_back(
        {shard.shard_id(), shard.block_id(), successor_generation,
         shard.global_shape(), shard.logical_range(), shard.process_group_id(),
         shard.owner_rank(), shard.checksum()});
  }
  const auto append_layout = [&](const GateLayout &layout) {
    for (const auto &shard : layout.shards()) {
      inputs.push_back(
          {shard.shard_id(), shard.block_id(), successor_generation,
           shard.global_shape(), shard.logical_range(), shard.process_group_id(),
           shard.owner_rank(), shard.checksum()});
    }
  };
  append_layout(left_layout);
  append_layout(right_layout);
  std::sort(inputs.begin(), inputs.end(), [](const auto &left,
                                             const auto &right) {
    return left.block_id != right.block_id
        ? left.block_id < right.block_id
        : left.shard_id < right.shard_id;
  });
  std::vector<LogicalTensorShard> result;
  result.reserve(inputs.size());
  for (auto &input : inputs) {
    const auto shard = BuildLogicalTensorShard(std::move(input));
    result.push_back(shard);
  }
  return result;
}

const RankLocalGateReplacementShard *FindReplacementShard(
    const RankLocalGateReplacement &replacement, std::size_t shard_id) {
  const auto found = std::find_if(
      replacement.local_shards().begin(), replacement.local_shards().end(),
      [&](const auto &shard) { return shard.logical().shard_id() == shard_id; });
  return found == replacement.local_shards().end() ? nullptr : &*found;
}

const LocalTensorShard *FindCurrentShard(const DistributedBlockMps &current,
                                         std::size_t shard_id) {
  const auto found = std::find_if(
      current.local_shards().begin(), current.local_shards().end(),
      [&](const auto &shard) { return shard.logical().shard_id() == shard_id; });
  return found == current.local_shards().end() ? nullptr : &*found;
}

FixedMetadataWords BuildLocalManifestWords(
    const DistributedBlockMps &current,
    const std::vector<LogicalTensorShard> &manifest,
    const RankLocalGateReplacement &left,
    const RankLocalGateReplacement &right,
    std::size_t left_block_id, std::size_t right_block_id,
    std::size_t *words_per_rank) {
  std::vector<std::size_t> counts(current.world_size(), 0);
  for (const auto &shard : manifest) ++counts.at(shard.owner_rank());
  const auto maximum = *std::max_element(counts.begin(), counts.end());
  *words_per_rank = sam::local::CheckedAdd(
      {std::size_t{1}, sam::local::CheckedMultiply({maximum, kManifestWords})});
  FixedMetadataWords words(*words_per_rank, 0);
  words[0] = counts[current.logical_rank()];
  std::size_t slot = 0;
  for (const auto &shard : manifest) {
    if (shard.owner_rank() != current.logical_rank()) continue;
    const RankLocalGateReplacementShard *replacement = nullptr;
    if (shard.block_id() == left_block_id) {
      replacement = FindReplacementShard(left, shard.shard_id());
    } else if (shard.block_id() == right_block_id) {
      replacement = FindReplacementShard(right, shard.shard_id());
    }
    const auto *unchanged = FindCurrentShard(current, shard.shard_id());
    const std::uint64_t checksum = replacement != nullptr
        ? replacement->checksum()
        : unchanged != nullptr ? unchanged->logical().checksum()
                               : shard.checksum();
    if (!FitsU64(shard.owner_rank()) || !FitsU64(shard.shard_id()) ||
        !FitsU64(shard.block_id()) ||
        !FitsU64(shard.logical_range().element_count())) {
      throw sam::local::ResourceLimit(
          "distributed successor manifest field exceeds uint64");
    }
    const std::size_t base = 1 + slot * kManifestWords;
    words[base] = shard.owner_rank();
    words[base + 1] = shard.shard_id();
    words[base + 2] = shard.block_id();
    words[base + 3] = shard.generation();
    words[base + 4] = shard.logical_range().element_count();
    words[base + 5] = checksum;
    ++slot;
  }
  return words;
}

std::vector<std::uint64_t> ValidateManifestWords(
    const std::vector<LogicalTensorShard> &manifest,
    const FixedMetadataWords &gathered, std::size_t words_per_rank,
    std::size_t world_size) {
  if (gathered.size() !=
      sam::local::CheckedMultiply({words_per_rank, world_size})) {
    throw sam::local::LocalInputError(
        "distributed successor metadata length is invalid");
  }
  std::vector<std::uint64_t> checksums(manifest.size());
  for (std::size_t rank = 0; rank < world_size; ++rank) {
    std::vector<std::size_t> owned;
    for (std::size_t index = 0; index < manifest.size(); ++index) {
      if (manifest[index].owner_rank() == rank) owned.push_back(index);
    }
    const std::size_t base = rank * words_per_rank;
    if (gathered[base] != owned.size()) {
      throw sam::local::LocalInputError(
          "distributed successor metadata owner count is invalid");
    }
    for (std::size_t slot = 0; slot < (words_per_rank - 1) / kManifestWords;
         ++slot) {
      const std::size_t record = base + 1 + slot * kManifestWords;
      if (slot >= owned.size()) {
        for (std::size_t word = 0; word < kManifestWords; ++word) {
          if (gathered[record + word] != 0) {
            throw sam::local::LocalInputError(
                "distributed successor metadata padding is nonzero");
          }
        }
        continue;
      }
      const auto &expected = manifest[owned[slot]];
      if (gathered[record] != rank ||
          gathered[record + 1] != expected.shard_id() ||
          gathered[record + 2] != expected.block_id() ||
          gathered[record + 3] != expected.generation() ||
          gathered[record + 4] != expected.logical_range().element_count()) {
        throw sam::local::LocalInputError(
            "distributed successor metadata slot is invalid");
      }
      checksums[owned[slot]] = gathered[record + 5];
    }
  }
  return checksums;
}

std::uint64_t ManifestFingerprint(
    const DistributedBlockMps &current,
    const FixedPartitionExecutionSchedule &schedule,
    const DistributedSvdBackTransformCandidate &back_transform,
    const FactorizationToGateRedistributionPlan &left_plan,
    const FactorizationToGateRedistributionPlan &right_plan,
    std::uint64_t successor_generation,
    const std::vector<LogicalTensorShard> &manifest,
    const FixedMetadataWords &gathered) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(current.source_circuit_fingerprint(), &hash);
  HashWord(current.partition_generation(), &hash);
  HashWord(current.partition_identity()->partition_fingerprint(), &hash);
  HashWord(current.partition_identity()->fingerprint(), &hash);
  HashString(current.process_group_id(), &hash);
  HashWord(current.state_generation(), &hash);
  HashWord(successor_generation, &hash);
  HashWord(schedule.fingerprint(), &hash);
  HashWord(schedule.layer_ordinal(), &hash);
  HashWord(schedule.gate_ordinal(), &hash);
  HashWord(back_transform.plan_fingerprint(), &hash);
  HashWord(left_plan.fingerprint(), &hash);
  HashWord(right_plan.fingerprint(), &hash);
  HashWord(SpectrumChecksum(back_transform.singular_values()), &hash);
  HashWord(manifest.size(), &hash);
  for (const auto word : gathered) HashWord(word, &hash);
  return hash;
}

}  // namespace

std::uint64_t CanonicalCrossBlockTaskFingerprint(
    const sam::local::CrossBlockGateTask &task) noexcept {
  return LogicalTaskFingerprint(task);
}

void DistributedBlockMps::CommitTail(
    DistributedBlockMps &&successor,
    DistributedCommitLease &&lease) noexcept {
  using std::swap;
  swap(*this, successor);
  lease.ReleaseAfterCommit();
}

DistributedCommitLease::DistributedCommitLease(
    std::shared_ptr<detail::DistributedCommitControl> control) noexcept
    : control_(std::move(control)), active_(true) {}

DistributedCommitLease DistributedCommitLease::Acquire(
    const std::shared_ptr<detail::DistributedCommitControl> &control) {
  if (!detail::TryAcquireDistributedCommitControl(control)) {
    throw sam::local::LocalInputError(
        "distributed state already has a live successor candidate");
  }
  return DistributedCommitLease(control);
}

DistributedCommitLease::DistributedCommitLease(
    DistributedCommitLease &&other) noexcept
    : control_(std::move(other.control_)), active_(other.active_) {
  other.active_ = false;
}

DistributedCommitLease &DistributedCommitLease::operator=(
    DistributedCommitLease &&other) noexcept {
  if (this == &other) return *this;
  if (active_) detail::ReleaseDistributedCommitControl(control_);
  control_ = std::move(other.control_);
  active_ = other.active_;
  other.active_ = false;
  return *this;
}

DistributedCommitLease::~DistributedCommitLease() {
  if (active_) detail::ReleaseDistributedCommitControl(control_);
}

bool DistributedCommitLease::active() const noexcept { return active_; }

bool DistributedCommitLease::SameControl(
    const std::shared_ptr<detail::DistributedCommitControl> &control)
    const noexcept {
  return active_ && control_ == control;
}

void DistributedCommitLease::ReleaseAfterCommit() noexcept {
  if (!active_) return;
  detail::ReleaseDistributedCommitControl(control_);
  active_ = false;
  control_.reset();
}

DistributedMpsSuccessorCandidate::DistributedMpsSuccessorCandidate(
    DistributedBlockMps successor, DistributedCommitLease lease,
    std::uint64_t source_generation, std::uint64_t successor_generation,
    std::uint64_t manifest_fingerprint, std::uint64_t schedule_fingerprint,
    std::uint64_t process_group_fingerprint, std::size_t layer_ordinal,
    std::size_t gate_ordinal, sam::local::TruncationDecision decision,
    std::size_t local_new_resident_bytes) noexcept
    : successor_(std::move(successor)), lease_(std::move(lease)),
      source_generation_(source_generation),
      successor_generation_(successor_generation),
      manifest_fingerprint_(manifest_fingerprint),
      schedule_fingerprint_(schedule_fingerprint),
      process_group_fingerprint_(process_group_fingerprint),
      layer_ordinal_(layer_ordinal), gate_ordinal_(gate_ordinal),
      decision_(std::move(decision)),
      local_new_resident_bytes_(local_new_resident_bytes) {}

std::uint64_t DistributedMpsSuccessorCandidate::source_generation()
    const noexcept { return source_generation_; }
std::uint64_t DistributedMpsSuccessorCandidate::successor_generation()
    const noexcept { return successor_generation_; }
std::uint64_t DistributedMpsSuccessorCandidate::manifest_fingerprint()
    const noexcept { return manifest_fingerprint_; }
std::size_t DistributedMpsSuccessorCandidate::local_new_resident_bytes()
    const noexcept { return local_new_resident_bytes_; }
bool DistributedMpsSuccessorCandidate::active() const noexcept {
  return lease_.active();
}

bool DistributedMpsSuccessorCandidate::MatchesState(
    const DistributedBlockMps &state) const noexcept {
  if (!active() || !lease_.SameControl(state.commit_control_) ||
      state.state_generation_ != source_generation_ ||
      state.logical_rank_ != successor_.logical_rank_ ||
      state.world_size_ != successor_.world_size_) {
    return false;
  }
  return source_generation_ != std::numeric_limits<std::uint64_t>::max() &&
         successor_generation_ == source_generation_ + 1;
}

DistributedCommitLease DistributedMpsSuccessorCandidate::AcquireLease(
    const DistributedBlockMps &current,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  if (ledger == nullptr || current.ledger_ != ledger) {
    throw sam::local::LocalInputError(
        "distributed successor uses the wrong memory ledger");
  }
  return DistributedCommitLease::Acquire(current.commit_control_);
}

DistributedMpsSuccessorCandidate
DistributedMpsSuccessorCandidate::Assemble(
    const DistributedBlockMps &current,
    DistributedSvdBackTransformCandidate &&back_transform,
    RankLocalGateReplacement &&left_replacement,
    RankLocalGateReplacement &&right_replacement,
    const FixedPartitionExecutionSchedule &schedule,
    const GateLayout &left_successor_layout,
    const GateLayout &right_successor_layout,
    const FactorizationToGateRedistributionPlan &left_plan,
    const FactorizationToGateRedistributionPlan &right_plan,
    const std::vector<std::uint64_t> &manifest_checksums,
    std::uint64_t manifest_fingerprint, DistributedCommitLease lease) {
  auto owned_back_transform = std::move(back_transform);
  const auto publication_decision = owned_back_transform.decision_;
  const std::uint64_t successor_generation = sam::local::CheckedAdd(
      {current.state_generation_, std::uint64_t{1}});
  const auto manifest_template = BuildManifestTemplate(
      current, left_successor_layout, right_successor_layout, left_plan,
      right_plan, successor_generation);
  if (manifest_template.size() != manifest_checksums.size()) {
    throw sam::local::InternalFault(
        "distributed successor manifest checksum count changed");
  }
  std::vector<LogicalTensorShard> manifest;
  manifest.reserve(manifest_template.size());
  for (std::size_t index = 0; index < manifest_template.size(); ++index) {
    const auto &shard = manifest_template[index];
    const auto rebuilt = BuildLogicalTensorShard(
        {shard.shard_id(), shard.block_id(), successor_generation,
         shard.global_shape(), shard.logical_range(), shard.process_group_id(),
         shard.owner_rank(), manifest_checksums[index]});
    manifest.push_back(rebuilt);
  }
  ValidateLogicalTensorManifest(manifest, current.world_size_,
                                successor_generation);

  std::vector<LocalTensorShard> local_shards;
  local_shards.reserve(std::count_if(
      manifest.begin(), manifest.end(), [&](const auto &shard) {
        return shard.owner_rank() == current.logical_rank_;
      }));
  std::size_t local_resident_bytes = 0;
  std::size_t local_new_bytes = 0;
  for (const auto &logical : manifest) {
    if (logical.owner_rank() != current.logical_rank_) continue;
    RankLocalGateReplacement *replacement = nullptr;
    if (logical.block_id() == left_plan.affected_block_id()) {
      replacement = &left_replacement;
    } else if (logical.block_id() == right_plan.affected_block_id()) {
      replacement = &right_replacement;
    }
    if (replacement != nullptr) {
      auto found = std::find_if(
          replacement->local_shards_.begin(),
          replacement->local_shards_.end(), [&](const auto &shard) {
            return shard.logical().shard_id() == logical.shard_id();
          });
      if (found == replacement->local_shards_.end() ||
          !SameShapeAndRange(found->logical(), logical) ||
          found->checksum() != logical.checksum()) {
        throw sam::local::LocalInputError(
            "distributed successor replacement shard is incomplete");
      }
      const auto bytes = sam::local::CheckedMultiply(
          {found->payload_.size(), sizeof(sam::Complex)});
      auto storage = detail::AdoptLocalTensorShardStorage(
          std::move(found->payload_), std::move(found->reservation_));
      local_shards.push_back(LocalTensorShard(logical, std::move(storage)));
      local_resident_bytes = sam::local::CheckedAdd(
          {local_resident_bytes, bytes});
      local_new_bytes = sam::local::CheckedAdd({local_new_bytes, bytes});
    } else {
      const auto found = std::find_if(
          current.local_shards_.begin(), current.local_shards_.end(),
          [&](const auto &shard) {
            return shard.logical().shard_id() == logical.shard_id();
          });
      if (found == current.local_shards_.end() ||
          found->logical().checksum() != logical.checksum() ||
          !SameShapeAndRange(found->logical(), logical)) {
        throw sam::local::LocalInputError(
            "distributed successor unchanged shard is incompatible");
      }
      local_shards.push_back(LocalTensorShard(logical, found->storage_));
      local_resident_bytes = sam::local::CheckedAdd(
          {local_resident_bytes,
           sam::local::CheckedMultiply(
               {found->payload().size(), sizeof(sam::Complex)})});
    }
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
  bool replaced_bond = false;
  for (const auto &bond : current.bonds_) {
    if (bond.left_block_id_ == left_plan.affected_block_id() &&
        bond.right_block_id_ == right_plan.affected_block_id()) {
      if (replaced_bond || owned_back_transform.singular_values_.empty()) {
        throw sam::local::LocalInputError(
            "distributed successor replacement bond is invalid");
      }
      for (const double value : owned_back_transform.singular_values_) {
        if (!std::isfinite(value) || value < 0.0) {
          throw sam::local::NumericalFailure(
              "distributed successor spectrum is nonfinite");
        }
      }
      const auto checksum =
          SpectrumChecksum(owned_back_transform.singular_values_);
      const auto bytes = sam::local::CheckedMultiply(
          {owned_back_transform.singular_values_.size(), sizeof(double)});
      auto storage = detail::AdoptDistributedSchmidtBondStorage(
          std::move(owned_back_transform.singular_values_),
          std::move(owned_back_transform.spectrum_reservation_));
      bonds.push_back(DistributedSchmidtBond(
          bond.left_block_id_, bond.right_block_id_, successor_generation,
          checksum, std::move(storage)));
      local_resident_bytes = sam::local::CheckedAdd(
          {local_resident_bytes, bytes});
      local_new_bytes = sam::local::CheckedAdd({local_new_bytes, bytes});
      replaced_bond = true;
    } else {
      bonds.push_back(DistributedSchmidtBond(
          bond.left_block_id_, bond.right_block_id_, successor_generation,
          bond.checksum_, bond.storage_));
      local_resident_bytes = sam::local::CheckedAdd(
          {local_resident_bytes,
           sam::local::CheckedMultiply(
               {bond.singular_values().size(), sizeof(double)})});
    }
  }
  if (!replaced_bond) {
    throw sam::local::LocalInputError(
        "distributed successor middle bond is missing");
  }

  DistributedBlockMps successor(
      current.source_circuit_fingerprint_, current.partition_generation_,
      successor_generation, current.logical_rank_, current.world_size_,
      current.process_group_id_, std::move(manifest),
      std::move(local_shards), std::move(partition), std::move(bonds),
      current.ledger_, current.commit_control_, local_resident_bytes);
  return DistributedMpsSuccessorCandidate(
      std::move(successor), std::move(lease), current.state_generation_,
      successor_generation, manifest_fingerprint, schedule.fingerprint(),
      schedule.placement().fingerprint(), schedule.layer_ordinal(),
      schedule.gate_ordinal(), publication_decision, local_new_bytes);
}

void DistributedMpsSuccessorCandidate::CommitInto(
    DistributedBlockMps *state) noexcept {
  state->CommitTail(std::move(successor_), std::move(lease_));
}

void DistributedMpsSuccessorCandidate::CommitAfterFinalAgreement(
    DistributedBlockMps *state,
    const FixedPartitionExecutionSchedule &schedule,
    CollectiveTransport &transport) {
  DistributedFailureRecord local = NoDistributedFailure();
  try {
    if (state == nullptr || !MatchesState(*state) ||
        schedule_fingerprint_ != schedule.fingerprint() ||
        process_group_fingerprint_ != schedule.placement().fingerprint() ||
        layer_ordinal_ != schedule.layer_ordinal() ||
        gate_ordinal_ != schedule.gate_ordinal() ||
        state->logical_rank() != transport.logical_rank() ||
        state->world_size() != transport.logical_size()) {
      throw sam::local::LocalInputError(
          "distributed successor commit identity is stale");
    }
  } catch (...) {
    local = BuildDistributedFailure(
        CurrentFailureCode(), transport.logical_rank(),
        schedule.events().commit_ready, 0);
  }
  const auto key = PhaseKey(
      transport, schedule.events().commit_ready, 0, source_generation_,
      manifest_fingerprint_);
  RequireAgreed(local, transport.Agree(key, local),
                "distributed successor commit-ready agreement failed");
  CommitInto(state);
}

DistributedMpsSuccessorCandidate BuildDistributedMpsSuccessorCandidate(
    const DistributedBlockMps &current,
    DistributedSvdBackTransformCandidate &&back_transform,
    const FixedPartitionExecutionSchedule &schedule,
    const GateLayout &left_successor_layout,
    const GateLayout &right_successor_layout,
    const FactorizationToGateRedistributionPlan &left_plan,
    const FactorizationToGateRedistributionPlan &right_plan,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  std::optional<DistributedCommitLease> lease;
  DistributedFailureRecord local_preflight = NoDistributedFailure();
  try {
    lease.emplace(DistributedMpsSuccessorCandidate::AcquireLease(current,
                                                                  ledger));
    ValidatePreflight(current, back_transform, schedule,
                      left_successor_layout, right_successor_layout,
                      left_plan, right_plan, transport);
  } catch (...) {
    local_preflight = BuildDistributedFailure(
        CurrentFailureCode(), transport.logical_rank(),
        schedule.events().left_reverse_redistribution, 0);
  }
  const auto preflight_key = PhaseKey(
      transport, schedule.events().left_reverse_redistribution, 0,
      current.state_generation(), schedule.fingerprint());
  RequireAgreed(local_preflight,
                transport.Agree(preflight_key, local_preflight),
                "distributed successor preflight failed");

  auto left = ExecuteFactorizationToGateRedistribution(
      back_transform.left_payload(), left_plan, left_successor_layout,
      transport, ledger);
  auto right = ExecuteFactorizationToGateRedistribution(
      back_transform.right_payload(), right_plan, right_successor_layout,
      transport, ledger);

  const auto successor_generation = sam::local::CheckedAdd(
      {current.state_generation(), std::uint64_t{1}});
  std::vector<LogicalTensorShard> manifest;
  std::size_t words_per_rank = 0;
  FixedMetadataWords local_words;
  DistributedFailureRecord local_construction = NoDistributedFailure();
  try {
    manifest = BuildManifestTemplate(
        current, left_successor_layout, right_successor_layout, left_plan,
        right_plan, successor_generation);
    local_words = BuildLocalManifestWords(
        current, manifest, left, right, left_plan.affected_block_id(),
        right_plan.affected_block_id(), &words_per_rank);
  } catch (...) {
    local_construction = BuildDistributedFailure(
        CurrentFailureCode(), transport.logical_rank(),
        schedule.events().candidate_construction, 0);
  }
  const auto construction_key = PhaseKey(
      transport, schedule.events().candidate_construction, 0,
      current.state_generation(), schedule.fingerprint());
  RequireAgreed(local_construction,
                transport.Agree(construction_key, local_construction),
                "distributed successor local construction failed");
  const auto metadata_key = PhaseKey(
      transport, schedule.events().manifest_exchange, 0,
      current.state_generation(), schedule.fingerprint());
  const auto gathered = transport.ExchangeFixedWords(
      metadata_key, local_words, words_per_rank);
  const auto fingerprint = ManifestFingerprint(
      current, schedule, back_transform, left_plan, right_plan,
      successor_generation, manifest, gathered);

  std::optional<DistributedMpsSuccessorCandidate> candidate;
  DistributedFailureRecord local_candidate = NoDistributedFailure();
  std::vector<std::uint64_t> checksums;
  try {
    checksums = ValidateManifestWords(
        manifest, gathered, words_per_rank, current.world_size());
    candidate.emplace(DistributedMpsSuccessorCandidate::Assemble(
        current, std::move(back_transform), std::move(left), std::move(right),
        schedule, left_successor_layout, right_successor_layout, left_plan,
        right_plan, checksums, fingerprint, std::move(*lease)));
  } catch (...) {
    local_candidate = BuildDistributedFailure(
        CurrentFailureCode(), transport.logical_rank(),
        schedule.events().candidate_agreement, 0);
  }
  const auto candidate_key = PhaseKey(
      transport, schedule.events().candidate_agreement, 0,
      current.state_generation(), fingerprint);
  RequireAgreed(local_candidate,
                transport.Agree(candidate_key, local_candidate),
                "distributed successor candidate agreement failed");
  if (!candidate.has_value()) {
    throw sam::local::InternalFault(
        "distributed successor candidate disappeared after agreement");
  }
  return std::move(*candidate);
}

void CommitDistributedMpsSuccessor(
    DistributedBlockMps *state,
    DistributedMpsSuccessorCandidate &&candidate,
    const FixedPartitionExecutionSchedule &schedule,
    CollectiveTransport &transport) {
  candidate.CommitAfterFinalAgreement(state, schedule, transport);
}

DistributedOccurrencePublicationReceipt
CommitDistributedMpsSuccessorForPublication(
    DistributedBlockMps *state,
    DistributedMpsSuccessorCandidate &&candidate,
    const sam::local::CrossBlockGateTask &task,
    const FixedPartitionExecutionSchedule &schedule,
    CollectiveTransport &transport, double reconstruction_residual,
    DistributedPublicationClass publication_class) {
  if (state == nullptr || !std::isfinite(reconstruction_residual) ||
      reconstruction_residual < 0.0) {
    throw sam::local::LocalInputError(
        "distributed publication receipt input is invalid");
  }
  ValidatePublicationTask(*state, task, schedule);
  if (!FitsU64(task.gate_ordinal()) ||
      !FitsSize(candidate.source_generation_)) {
    throw sam::local::ResourceLimit(
        "distributed publication occurrence ordinal is unrepresentable");
  }
  auto receipt = DistributedOccurrencePublicationReceipt::Prepare(
      CanonicalOccurrenceRecordInput{
          task.layer_index(), task.gate_ordinal(),
          static_cast<std::size_t>(candidate.source_generation_),
          candidate.source_generation_, candidate.successor_generation_,
          CanonicalCrossBlockTaskFingerprint(task), candidate.decision_.kind(),
          candidate.decision_, reconstruction_residual, publication_class});
  candidate.CommitAfterFinalAgreement(state, schedule, transport);
  return receipt;
}

}  // namespace sam::distributed

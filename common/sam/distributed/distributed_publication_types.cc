#include "distributed/distributed_publication_types.h"

#include "local/local_errors.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
constexpr std::uint64_t kSnapshotEventId = 0x53414d4450334301ULL;

#if defined(SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS) && \
    SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS == 1
thread_local std::size_t g_snapshot_metadata_failure_countdown =
    std::numeric_limits<std::size_t>::max();

void MaybeFailSnapshotMetadataAllocationForTest() {
  if (g_snapshot_metadata_failure_countdown ==
      std::numeric_limits<std::size_t>::max()) {
    return;
  }
  if (g_snapshot_metadata_failure_countdown == 0) {
    g_snapshot_metadata_failure_countdown =
        std::numeric_limits<std::size_t>::max();
    throw std::bad_alloc();
  }
  --g_snapshot_metadata_failure_countdown;
}
#endif

void HashWord(std::uint64_t word, std::uint64_t *hash) noexcept {
  for (unsigned shift = 0; shift != 64; shift += 8) {
    *hash ^= static_cast<std::uint8_t>(word >> shift);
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

std::uint64_t DoubleBits(double value) noexcept {
  std::uint64_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value), "binary64 is required");
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

DistributedFailureCode SnapshotPreparationFailureCode() noexcept {
  try {
    throw;
  } catch (const sam::local::ResourceLimit &) {
    return DistributedFailureCode::kResource;
  } catch (const std::bad_alloc &) {
    return DistributedFailureCode::kResource;
  } catch (const sam::local::NumericalFailure &) {
    return DistributedFailureCode::kNonFinite;
  } catch (const sam::local::LocalInputError &) {
    return DistributedFailureCode::kShape;
  } catch (...) {
    return DistributedFailureCode::kProtocolMismatch;
  }
}

[[noreturn]] void ThrowSnapshotPreparationFailure(
    const DistributedFailureRecord &failure) {
  if (failure.code() == DistributedFailureCode::kResource) {
    throw sam::local::ResourceLimit(
        "distributed snapshot metadata preparation failed");
  }
  if (failure.code() == DistributedFailureCode::kNonFinite) {
    throw sam::local::NumericalFailure(
        "distributed snapshot metadata preparation failed");
  }
  if (failure.code() == DistributedFailureCode::kShape) {
    throw sam::local::LocalInputError(
        "distributed snapshot metadata preparation failed");
  }
  throw sam::local::InternalFault(
      "distributed snapshot metadata preparation failed");
}

std::uint64_t RecordFingerprint(
    const CanonicalOccurrenceRecordInput &input) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashWord(input.layer_ordinal, &hash);
  HashWord(input.gate_ordinal, &hash);
  HashWord(input.occurrence_ordinal, &hash);
  HashWord(input.source_generation, &hash);
  HashWord(input.successor_generation, &hash);
  HashWord(input.logical_task_fingerprint, &hash);
  HashWord(static_cast<std::uint64_t>(input.decision_kind), &hash);
  HashWord(input.decision.full_rank(), &hash);
  HashWord(input.decision.retained_rank(), &hash);
  HashWord(input.decision.source_spectrum_bits().size(), &hash);
  for (const auto bits : input.decision.source_spectrum_bits()) {
    HashWord(bits, &hash);
  }
  HashWord(DoubleBits(static_cast<double>(input.decision.total_weight())),
           &hash);
  HashWord(DoubleBits(static_cast<double>(input.decision.kept_weight())),
           &hash);
  HashWord(DoubleBits(static_cast<double>(input.decision.discarded_weight())),
           &hash);
  HashWord(DoubleBits(input.decision.relative_discarded_weight()), &hash);
  HashWord(
      DoubleBits(static_cast<double>(input.decision.renormalization_factor())),
      &hash);
  HashWord(DoubleBits(input.decision.minimum_retained_singular_value()), &hash);
  HashWord(input.decision.tolerance_satisfied() ? 1U : 0U, &hash);
  HashWord(input.decision.hit_dmax() ? 1U : 0U, &hash);
  HashWord(DoubleBits(input.reconstruction_residual), &hash);
  HashWord(static_cast<std::uint64_t>(input.publication_class), &hash);
  return hash;
}

void ValidateCanonicalRecordInput(
    const CanonicalOccurrenceRecordInput &input) {
  const auto finite = [](long double value) {
    return std::isfinite(value) &&
           std::isfinite(static_cast<double>(value));
  };
  if (input.source_generation == std::numeric_limits<std::uint64_t>::max() ||
      input.successor_generation != input.source_generation + 1 ||
      !std::isfinite(input.reconstruction_residual) ||
      input.reconstruction_residual < 0.0 ||
      input.decision_kind != input.decision.kind() ||
      !finite(input.decision.total_weight()) ||
      !finite(input.decision.kept_weight()) ||
      !finite(input.decision.discarded_weight()) ||
      !finite(input.decision.renormalization_factor()) ||
      !std::isfinite(input.decision.relative_discarded_weight()) ||
      !std::isfinite(input.decision.minimum_retained_singular_value())) {
    throw sam::local::LocalInputError(
        "canonical occurrence scientific fields are invalid");
  }
  if ((input.publication_class ==
           DistributedPublicationClass::kExactPublishable &&
       input.decision_kind !=
           sam::local::RetentionDecisionKind::kExactFullRank) ||
      (input.publication_class ==
           DistributedPublicationClass::kCertifiedTruncatedPublishable &&
       input.decision_kind !=
           sam::local::RetentionDecisionKind::kTruncatedNormalized)) {
    throw sam::local::LocalInputError(
        "canonical occurrence publication class is inconsistent");
  }
}

void ValidateCanonicalJournal(
    const std::vector<CanonicalOccurrenceRecord> &records) {
  if (records.empty()) {
    throw sam::local::LocalInputError(
        "canonical occurrence journal requires an explicit generation");
  }
  for (std::size_t index = 1; index < records.size(); ++index) {
    const auto &before = records[index - 1];
    const auto &current = records[index];
    if (current.source_generation() != before.successor_generation() ||
        current.occurrence_ordinal() != before.occurrence_ordinal() + 1) {
      throw sam::local::LocalInputError(
          "canonical occurrence journal is not contiguous");
    }
  }
}

std::uint64_t SnapshotFingerprint(const DistributedBlockMps &state) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(state.source_circuit_fingerprint(), &hash);
  HashWord(state.partition_generation(), &hash);
  HashWord(state.state_generation(), &hash);
  const auto *partition = state.partition_identity();
  HashWord(partition->partition_fingerprint(), &hash);
  HashWord(partition->fingerprint(), &hash);
  if (state.native_storage()) {
    // Immutable storage receipt already binds native owner digests and geometry.
    // Never inspect or materialize canonical payloads to acquire a read lease.
    HashWord(state.storage_fingerprint(), &hash);
    HashWord(state.world_size(), &hash);
    HashString(state.process_group_id(), &hash);
    for (const auto &bond : state.bonds()) {
      HashWord(bond.left_block_id(), &hash);
      HashWord(bond.right_block_id(), &hash);
      HashWord(bond.checksum(), &hash);
    }
    return hash;
  }
  HashWord(partition->ordered_blocks().size(), &hash);
  for (const auto &block : partition->ordered_blocks()) {
    HashWord(block.block_id, &hash);
    HashWord(block.physical_site_ids.size(), &hash);
    for (const auto site : block.physical_site_ids) HashWord(site, &hash);
    for (const auto &shard : state.manifest()) {
      if (shard.block_id() != block.block_id) continue;
      HashWord(static_cast<std::uint64_t>(shard.scalar_type()), &hash);
      HashWord(shard.global_shape().rank(), &hash);
      for (const auto extent : shard.global_shape().extents()) {
        HashWord(extent, &hash);
      }
      break;
    }
  }
  HashWord(state.world_size(), &hash);
  HashString(state.process_group_id(), &hash);
  HashWord(state.manifest().size(), &hash);
  for (const auto &shard : state.manifest()) {
    HashWord(shard.shard_id(), &hash);
    HashWord(shard.block_id(), &hash);
    HashWord(shard.generation(), &hash);
    HashWord(static_cast<std::uint64_t>(shard.scalar_type()), &hash);
    HashWord(shard.global_shape().rank(), &hash);
    for (const auto extent : shard.global_shape().extents()) {
      HashWord(extent, &hash);
    }
    for (const auto begin : shard.logical_range().begin()) {
      HashWord(begin, &hash);
    }
    for (const auto extent : shard.logical_range().extent()) {
      HashWord(extent, &hash);
    }
    HashString(shard.process_group_id(), &hash);
    HashWord(shard.owner_rank(), &hash);
    HashWord(shard.checksum(), &hash);
  }
  HashWord(state.bonds().size(), &hash);
  for (const auto &bond : state.bonds()) {
    HashWord(bond.left_block_id(), &hash);
    HashWord(bond.right_block_id(), &hash);
    HashWord(bond.singular_values().size(), &hash);
    for (const auto value : bond.singular_values()) {
      HashWord(DoubleBits(value), &hash);
    }
  }
  return hash;
}

}  // namespace

CanonicalOccurrenceRecord CanonicalOccurrenceRecord::ValidateAndCreate(
    const CanonicalOccurrenceRecordInput &input) {
  ValidateCanonicalRecordInput(input);
  return CanonicalOccurrenceRecord(input, RecordFingerprint(input));
}

CanonicalOccurrenceJournal CanonicalOccurrenceJournal::ValidateAndCreate(
    std::vector<CanonicalOccurrenceRecord> records) {
  ValidateCanonicalJournal(records);
  std::uint64_t hash = kFnvOffset;
  HashWord(records.size(), &hash);
  for (const auto &record : records) {
    HashWord(record.canonical_fingerprint(), &hash);
  }
  const auto first = records.front().source_generation();
  const auto final = records.back().successor_generation();
  return CanonicalOccurrenceJournal(std::move(records), first, final, hash);
}

CanonicalOccurrenceJournal CanonicalOccurrenceJournal::Bootstrap(
    std::uint64_t generation) {
  std::uint64_t hash = kFnvOffset;
  HashWord(0, &hash);
  return CanonicalOccurrenceJournal({}, generation, generation, hash);
}

CanonicalOccurrenceRecord::CanonicalOccurrenceRecord(
    CanonicalOccurrenceRecordInput input, std::uint64_t fingerprint)
    : input_(std::move(input)), fingerprint_(fingerprint) {}

std::size_t CanonicalOccurrenceRecord::layer_ordinal() const noexcept {
  return input_.layer_ordinal;
}
std::size_t CanonicalOccurrenceRecord::gate_ordinal() const noexcept {
  return input_.gate_ordinal;
}
std::size_t CanonicalOccurrenceRecord::occurrence_ordinal() const noexcept {
  return input_.occurrence_ordinal;
}
std::uint64_t CanonicalOccurrenceRecord::source_generation() const noexcept {
  return input_.source_generation;
}
std::uint64_t CanonicalOccurrenceRecord::successor_generation() const noexcept {
  return input_.successor_generation;
}
std::uint64_t CanonicalOccurrenceRecord::logical_task_fingerprint()
    const noexcept {
  return input_.logical_task_fingerprint;
}
sam::local::RetentionDecisionKind CanonicalOccurrenceRecord::decision_kind()
    const noexcept {
  return input_.decision_kind;
}
const sam::local::TruncationDecision &CanonicalOccurrenceRecord::decision()
    const noexcept {
  return input_.decision;
}
double CanonicalOccurrenceRecord::reconstruction_residual() const noexcept {
  return input_.reconstruction_residual;
}
DistributedPublicationClass CanonicalOccurrenceRecord::publication_class()
    const noexcept {
  return input_.publication_class;
}
std::uint64_t CanonicalOccurrenceRecord::canonical_fingerprint()
    const noexcept {
  return fingerprint_;
}

DistributedOccurrencePublicationReceipt::
    DistributedOccurrencePublicationReceipt(
        CanonicalOccurrenceRecord record) noexcept
    : record_(std::move(record)) {}

DistributedOccurrencePublicationReceipt::
    DistributedOccurrencePublicationReceipt(
        DistributedOccurrencePublicationReceipt &&other) noexcept
    : record_(std::move(other.record_)), valid_(other.valid_) {
  other.valid_ = false;
}

DistributedOccurrencePublicationReceipt &
DistributedOccurrencePublicationReceipt::operator=(
    DistributedOccurrencePublicationReceipt &&other) noexcept {
  if (this == &other) return *this;
  record_ = std::move(other.record_);
  valid_ = other.valid_;
  other.valid_ = false;
  return *this;
}

DistributedOccurrencePublicationReceipt
DistributedOccurrencePublicationReceipt::Prepare(
    const CanonicalOccurrenceRecordInput &input) {
  return DistributedOccurrencePublicationReceipt(
      CanonicalOccurrenceRecord::ValidateAndCreate(input));
}

const CanonicalOccurrenceRecord &
DistributedOccurrencePublicationReceipt::canonical_record() const noexcept {
  return record_;
}
bool DistributedOccurrencePublicationReceipt::valid() const noexcept {
  return valid_;
}

CanonicalOccurrenceJournal::CanonicalOccurrenceJournal(
    std::vector<CanonicalOccurrenceRecord> records,
    std::uint64_t first_generation, std::uint64_t final_generation,
    std::uint64_t fingerprint)
    : records_(std::move(records)),
      first_generation_(first_generation),
      final_generation_(final_generation),
      fingerprint_(fingerprint) {}

const std::vector<CanonicalOccurrenceRecord> &
CanonicalOccurrenceJournal::records() const noexcept {
  return records_;
}
std::uint64_t CanonicalOccurrenceJournal::first_generation() const noexcept {
  return first_generation_;
}
std::uint64_t CanonicalOccurrenceJournal::final_generation() const noexcept {
  return final_generation_;
}
std::uint64_t CanonicalOccurrenceJournal::fingerprint() const noexcept {
  return fingerprint_;
}

CommittedGenerationSnapshot::CommittedGenerationSnapshot(
    const DistributedBlockMps *state,
    std::shared_ptr<detail::DistributedCommitControl> control,
    std::uint64_t canonical_identity_fingerprint) noexcept
    : state_(state),
      control_(std::move(control)),
      canonical_identity_fingerprint_(canonical_identity_fingerprint) {}

CommittedGenerationSnapshot::CommittedGenerationSnapshot(
    CommittedGenerationSnapshot &&other) noexcept
    : state_(other.state_),
      control_(std::move(other.control_)),
      canonical_identity_fingerprint_(other.canonical_identity_fingerprint_) {
  other.state_ = nullptr;
  other.canonical_identity_fingerprint_ = 0;
}

CommittedGenerationSnapshot &CommittedGenerationSnapshot::operator=(
    CommittedGenerationSnapshot &&other) noexcept {
  if (this == &other) return *this;
  Release();
  state_ = other.state_;
  control_ = std::move(other.control_);
  canonical_identity_fingerprint_ = other.canonical_identity_fingerprint_;
  other.state_ = nullptr;
  other.canonical_identity_fingerprint_ = 0;
  return *this;
}

CommittedGenerationSnapshot::~CommittedGenerationSnapshot() noexcept {
  Release();
}

void CommittedGenerationSnapshot::Release() noexcept {
  if (control_ != nullptr) {
    detail::ReleaseDistributedCommitControl(control_);
    control_.reset();
  }
  state_ = nullptr;
  canonical_identity_fingerprint_ = 0;
}

const DistributedBlockMps &CommittedGenerationSnapshot::state() const noexcept {
  return *state_;
}
std::uint64_t CommittedGenerationSnapshot::generation() const noexcept {
  return state_->state_generation();
}
std::uint64_t
CommittedGenerationSnapshot::canonical_identity_fingerprint() const noexcept {
  return canonical_identity_fingerprint_;
}

VerifiedDistributedNorm::VerifiedDistributedNorm(
    std::uint64_t generation, std::uint64_t snapshot_fingerprint,
    std::uint64_t arithmetic_fingerprint, double norm2,
    double imaginary_residual) noexcept
    : generation_(generation),
      snapshot_fingerprint_(snapshot_fingerprint),
      arithmetic_fingerprint_(arithmetic_fingerprint),
      norm2_(norm2),
      imaginary_residual_(imaginary_residual) {}

VerifiedDistributedNorm::VerifiedDistributedNorm(
    VerifiedDistributedNorm &&other) noexcept
    : generation_(other.generation_),
      snapshot_fingerprint_(other.snapshot_fingerprint_),
      arithmetic_fingerprint_(other.arithmetic_fingerprint_),
      norm2_(other.norm2_),
      imaginary_residual_(other.imaginary_residual_),
      valid_(other.valid_) {
  other.valid_ = false;
}

VerifiedDistributedNorm &VerifiedDistributedNorm::operator=(
    VerifiedDistributedNorm &&other) noexcept {
  if (this == &other) return *this;
  generation_ = other.generation_;
  snapshot_fingerprint_ = other.snapshot_fingerprint_;
  arithmetic_fingerprint_ = other.arithmetic_fingerprint_;
  norm2_ = other.norm2_;
  imaginary_residual_ = other.imaginary_residual_;
  valid_ = other.valid_;
  other.valid_ = false;
  return *this;
}

std::uint64_t VerifiedDistributedNorm::generation() const noexcept {
  return generation_;
}
std::uint64_t VerifiedDistributedNorm::snapshot_fingerprint() const noexcept {
  return snapshot_fingerprint_;
}
std::uint64_t VerifiedDistributedNorm::arithmetic_fingerprint() const noexcept {
  return arithmetic_fingerprint_;
}
double VerifiedDistributedNorm::norm2() const noexcept { return norm2_; }
double VerifiedDistributedNorm::imaginary_residual() const noexcept {
  return imaginary_residual_;
}
std::uint64_t VerifiedDistributedNorm::algorithm_identity() const noexcept {
  return 0x53414d4e4f524d31ULL;
}
bool VerifiedDistributedNorm::valid() const noexcept { return valid_; }

VerifiedDistributedCheckpoint::VerifiedDistributedCheckpoint(
    std::uint64_t generation, std::uint64_t snapshot_fingerprint,
    std::uint64_t norm_arithmetic_fingerprint,
    std::uint64_t plan_fingerprint, std::uint64_t request_identity,
    std::uint64_t total_bytes, std::array<std::uint8_t, 32> sha256,
    DistributedPublicationClass publication_class) noexcept
    : generation_(generation),
      snapshot_fingerprint_(snapshot_fingerprint),
      norm_arithmetic_fingerprint_(norm_arithmetic_fingerprint),
      plan_fingerprint_(plan_fingerprint),
      request_identity_(request_identity),
      total_bytes_(total_bytes),
      sha256_(sha256),
      publication_class_(publication_class) {}

VerifiedDistributedCheckpoint::VerifiedDistributedCheckpoint(
    VerifiedDistributedCheckpoint &&other) noexcept
    : generation_(other.generation_),
      snapshot_fingerprint_(other.snapshot_fingerprint_),
      norm_arithmetic_fingerprint_(other.norm_arithmetic_fingerprint_),
      plan_fingerprint_(other.plan_fingerprint_),
      request_identity_(other.request_identity_),
      total_bytes_(other.total_bytes_),
      sha256_(other.sha256_),
      publication_class_(other.publication_class_),
      valid_(other.valid_) {
  other.valid_ = false;
}

VerifiedDistributedCheckpoint &VerifiedDistributedCheckpoint::operator=(
    VerifiedDistributedCheckpoint &&other) noexcept {
  if (this == &other) return *this;
  generation_ = other.generation_;
  snapshot_fingerprint_ = other.snapshot_fingerprint_;
  norm_arithmetic_fingerprint_ = other.norm_arithmetic_fingerprint_;
  plan_fingerprint_ = other.plan_fingerprint_;
  request_identity_ = other.request_identity_;
  total_bytes_ = other.total_bytes_;
  sha256_ = other.sha256_;
  publication_class_ = other.publication_class_;
  valid_ = other.valid_;
  other.valid_ = false;
  return *this;
}

std::uint64_t VerifiedDistributedCheckpoint::generation() const noexcept {
  return generation_;
}
std::uint64_t VerifiedDistributedCheckpoint::snapshot_fingerprint()
    const noexcept {
  return snapshot_fingerprint_;
}
std::uint64_t VerifiedDistributedCheckpoint::norm_arithmetic_fingerprint()
    const noexcept {
  return norm_arithmetic_fingerprint_;
}
std::uint64_t VerifiedDistributedCheckpoint::plan_fingerprint()
    const noexcept {
  return plan_fingerprint_;
}
std::uint64_t VerifiedDistributedCheckpoint::request_identity()
    const noexcept {
  return request_identity_;
}
std::uint64_t VerifiedDistributedCheckpoint::total_bytes() const noexcept {
  return total_bytes_;
}
const std::array<std::uint8_t, 32> &
VerifiedDistributedCheckpoint::sha256() const noexcept {
  return sha256_;
}
DistributedPublicationClass
VerifiedDistributedCheckpoint::publication_class() const noexcept {
  return publication_class_;
}
bool VerifiedDistributedCheckpoint::valid() const noexcept { return valid_; }

DurableGenerationAnchor::DurableGenerationAnchor(
    std::uint64_t generation, std::uint64_t snapshot_fingerprint,
    std::array<std::uint8_t, 32> checkpoint_sha256) noexcept
    : generation_(generation),
      snapshot_fingerprint_(snapshot_fingerprint),
      checkpoint_sha256_(checkpoint_sha256) {}

DurableGenerationAnchor::DurableGenerationAnchor(
    DurableGenerationAnchor &&other) noexcept
    : generation_(other.generation_),
      snapshot_fingerprint_(other.snapshot_fingerprint_),
      checkpoint_sha256_(other.checkpoint_sha256_),
      valid_(other.valid_) {
  other.valid_ = false;
}

DurableGenerationAnchor &DurableGenerationAnchor::operator=(
    DurableGenerationAnchor &&other) noexcept {
  if (this == &other) return *this;
  generation_ = other.generation_;
  snapshot_fingerprint_ = other.snapshot_fingerprint_;
  checkpoint_sha256_ = other.checkpoint_sha256_;
  valid_ = other.valid_;
  other.valid_ = false;
  return *this;
}

std::uint64_t DurableGenerationAnchor::generation() const noexcept {
  return generation_;
}
std::uint64_t DurableGenerationAnchor::snapshot_fingerprint() const noexcept {
  return snapshot_fingerprint_;
}
const std::array<std::uint8_t, 32> &
DurableGenerationAnchor::checkpoint_sha256() const noexcept {
  return checkpoint_sha256_;
}
bool DurableGenerationAnchor::valid() const noexcept { return valid_; }

DurableDiagnosticArtifact::DurableDiagnosticArtifact(
    std::uint64_t generation,
    std::array<std::uint8_t, 32> checkpoint_sha256) noexcept
    : generation_(generation), checkpoint_sha256_(checkpoint_sha256) {}

DurableDiagnosticArtifact::DurableDiagnosticArtifact(
    DurableDiagnosticArtifact &&other) noexcept
    : generation_(other.generation_),
      checkpoint_sha256_(other.checkpoint_sha256_),
      valid_(other.valid_) {
  other.valid_ = false;
}

DurableDiagnosticArtifact &DurableDiagnosticArtifact::operator=(
    DurableDiagnosticArtifact &&other) noexcept {
  if (this == &other) return *this;
  generation_ = other.generation_;
  checkpoint_sha256_ = other.checkpoint_sha256_;
  valid_ = other.valid_;
  other.valid_ = false;
  return *this;
}

std::uint64_t DurableDiagnosticArtifact::generation() const noexcept {
  return generation_;
}
const std::array<std::uint8_t, 32> &
DurableDiagnosticArtifact::checkpoint_sha256() const noexcept {
  return checkpoint_sha256_;
}
bool DurableDiagnosticArtifact::valid() const noexcept { return valid_; }

CommittedGenerationSnapshot BindCommittedGenerationSnapshot(
    const DistributedBlockMps &state, CollectiveTransport &transport) {
  const bool identity_ok =
      state.formal_bound() && state.partition_identity() != nullptr &&
      transport.logical_rank() == state.logical_rank() &&
      transport.logical_size() == state.world_size();
  const bool lease_acquired =
      identity_ok &&
      detail::TryAcquireDistributedCommitControl(state.commit_control_);
  const auto key = BuildCollectiveOperationKey(CollectiveOperationKeyInput{
      transport.process_group_fingerprint(),
      state.partition_identity() == nullptr
          ? 0
          : state.partition_identity()->fingerprint(),
      kSnapshotEventId, 0, state.state_generation()});
  const auto local_status =
      identity_ok && lease_acquired
          ? NoDistributedFailure()
          : BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,
                                    transport.logical_rank(), kSnapshotEventId,
                                    0);
  DistributedFailureRecord agreed = NoDistributedFailure();
  try {
    agreed = transport.Agree(key, local_status);
  } catch (...) {
    if (lease_acquired) {
      detail::ReleaseDistributedCommitControl(state.commit_control_);
    }
    throw;
  }
  if (!agreed.ok()) {
    if (lease_acquired) {
      detail::ReleaseDistributedCommitControl(state.commit_control_);
    }
    throw sam::local::LocalInputError(
        "distributed committed snapshot binding was rejected");
  }

  const auto fingerprint = SnapshotFingerprint(state);
  CommittedGenerationSnapshot snapshot(&state, state.commit_control_,
                                        fingerprint);
  FixedMetadataWords local_words;
  auto preparation_status = NoDistributedFailure();
  try {
#if defined(SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS) && \
    SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS == 1
    MaybeFailSnapshotMetadataAllocationForTest();
#endif
    local_words.reserve(2);
    local_words.push_back(fingerprint);
    local_words.push_back(state.state_generation());
  } catch (...) {
    preparation_status = BuildDistributedFailure(
        SnapshotPreparationFailureCode(), transport.logical_rank(),
        kSnapshotEventId, 1);
  }
  const auto preparation_key = BuildCollectiveOperationKey(
      CollectiveOperationKeyInput{transport.process_group_fingerprint(),
                                  key.schedule_fingerprint(), kSnapshotEventId,
                                  1, state.state_generation()});
  const auto agreed_preparation =
      transport.Agree(preparation_key, preparation_status);
  if (!agreed_preparation.ok()) {
    ThrowSnapshotPreparationFailure(agreed_preparation);
  }
  if (!preparation_status.ok()) {
    throw sam::local::InternalFault(
        "snapshot preparation agreement accepted a local failure");
  }
  const auto exchange_key = BuildCollectiveOperationKey(
      CollectiveOperationKeyInput{transport.process_group_fingerprint(),
                                  key.schedule_fingerprint(), kSnapshotEventId,
                                  2, state.state_generation()});
  const auto words = transport.ExchangeFixedWords(
      exchange_key, local_words, 2);
  if (words.size() != transport.logical_size() * 2) {
    throw sam::local::LocalInputError(
        "distributed committed snapshot metadata length is invalid");
  }
  for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
    if (words[rank * 2] != fingerprint ||
        words[rank * 2 + 1] != state.state_generation()) {
      throw sam::local::LocalInputError(
          "distributed committed snapshot metadata disagrees");
    }
  }
  return snapshot;
}

#if defined(SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS) && \
    SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS == 1
CanonicalOccurrenceRecord detail::PublicationTypesTestPeer::MakeRecord(
    const CanonicalOccurrenceRecordInput &input) {
  return CanonicalOccurrenceRecord::ValidateAndCreate(input);
}

CanonicalOccurrenceJournal detail::PublicationTypesTestPeer::MakeJournal(
    std::vector<CanonicalOccurrenceRecord> records) {
  return CanonicalOccurrenceJournal::ValidateAndCreate(std::move(records));
}

CanonicalOccurrenceJournal
detail::PublicationTypesTestPeer::MakeBootstrapJournal(
    std::uint64_t generation) {
  return CanonicalOccurrenceJournal::Bootstrap(generation);
}

VerifiedDistributedNorm detail::PublicationTypesTestPeer::MakeVerifiedNorm(
    std::uint64_t generation, std::uint64_t snapshot_fingerprint,
    std::uint64_t arithmetic_fingerprint, double norm2,
    double imaginary_residual) {
  return VerifiedDistributedNorm(generation, snapshot_fingerprint,
                                 arithmetic_fingerprint, norm2,
                                 imaginary_residual);
}

DurableGenerationAnchor detail::PublicationTypesTestPeer::MakeAnchor(
    std::uint64_t generation, std::uint64_t snapshot_fingerprint,
    std::array<std::uint8_t, 32> checkpoint_sha256) {
  return DurableGenerationAnchor(generation, snapshot_fingerprint,
                                 checkpoint_sha256);
}

void detail::PublicationTypesTestPeer::FailSnapshotMetadataAllocationAfter(
    std::size_t successful_calls) noexcept {
  g_snapshot_metadata_failure_countdown = successful_calls;
}
#endif

}  // namespace sam::distributed

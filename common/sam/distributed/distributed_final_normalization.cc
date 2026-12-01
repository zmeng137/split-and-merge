#include "distributed/distributed_final_normalization.h"

#include "benchmark/performance_profile.h"
#include "local/local_errors.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);
constexpr std::uint64_t kFinalNormalizationIdentity =
    UINT64_C(0x53414d4e4f524d5a);
constexpr std::uint64_t kFinalNormalizationCommitEvent =
    UINT64_C(0x53414d4e4f524d43);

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
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

DistributedFailureCode CurrentFailureCode() noexcept {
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

[[noreturn]] void ThrowAgreedFailure(const DistributedFailureRecord &agreed,
                                     const char *message) {
  if (agreed.code() == DistributedFailureCode::kResource) {
    throw sam::local::ResourceLimit(message);
  }
  if (agreed.code() == DistributedFailureCode::kNonFinite) {
    throw sam::local::NumericalFailure(message);
  }
  throw sam::local::InternalFault(message);
}

CollectiveOperationKey NextKey(const CollectiveTransport &transport,
                               std::uint64_t fingerprint,
                               std::uint64_t generation,
                               std::uint64_t *phase) {
  if (*phase == std::numeric_limits<std::uint64_t>::max()) {
    throw sam::local::ResourceLimit(
        "final normalization collective phase overflows");
  }
  return BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), fingerprint,
       kFinalNormalizationIdentity, (*phase)++, generation});
}

void AgreeOrThrow(const DistributedFailureRecord &local,
                  const CollectiveOperationKey &key,
                  CollectiveTransport *transport, const char *message) {
  const auto agreed = transport->Agree(key, local);
  if (!agreed.ok()) ThrowAgreedFailure(agreed, message);
  if (!local.ok()) {
    throw sam::local::InternalFault(
        "final normalization agreement accepted a local failure");
  }
}

template <typename Operation>
void RunAgreedPhase(Operation operation, std::uint64_t runtime_fingerprint,
                    std::uint64_t generation, CollectiveTransport *transport,
                    std::uint64_t *phase, const char *message) {
  auto local = NoDistributedFailure();
  try {
    operation();
  } catch (...) {
    local = BuildDistributedFailure(CurrentFailureCode(),
                                    transport->logical_rank(),
                                    kFinalNormalizationIdentity, *phase);
  }
  const auto key =
      NextKey(*transport, runtime_fingerprint, generation, phase);
  AgreeOrThrow(local, key, transport, message);
}

std::size_t CanonicalElementOffset(const LogicalTensorShard &logical,
                                   std::size_t local_offset) {
  const auto &local_extent = logical.logical_range().extent();
  const auto &begin = logical.logical_range().begin();
  const auto &global_extent = logical.global_shape().extents();
  std::array<std::size_t, 3> coordinate{};
  for (std::size_t reverse = 0; reverse < coordinate.size(); ++reverse) {
    const auto axis = coordinate.size() - 1 - reverse;
    coordinate[axis] = begin[axis] + local_offset % local_extent[axis];
    local_offset /= local_extent[axis];
  }
  return sam::local::CheckedAdd(
      {sam::local::CheckedMultiply(
           {sam::local::CheckedAdd(
                {sam::local::CheckedMultiply(
                     {coordinate[0], global_extent[1]}),
                 coordinate[1]}),
            global_extent[2]}),
       coordinate[2]});
}

std::uint64_t CanonicalSourceContentFingerprint(
    const DistributedBlockMps &state, std::uint64_t runtime_fingerprint,
    CollectiveTransport *transport, std::uint64_t *phase) {
  std::uint64_t local_xor = 0;
  std::uint64_t local_sum = 0;
  std::uint64_t local_count = 0;
  for (const auto &shard : state.local_shards()) {
    for (std::size_t offset = 0; offset < shard.payload().size(); ++offset) {
      std::uint64_t record = kFnvOffset;
      HashWord(shard.logical().block_id(), &record);
      HashWord(CanonicalElementOffset(shard.logical(), offset), &record);
      HashWord(DoubleBits(shard.payload()[offset].real()), &record);
      HashWord(DoubleBits(shard.payload()[offset].imag()), &record);
      const auto rotation = static_cast<unsigned>(record & 63U);
      const auto rotated = rotation == 0
                               ? record
                               : (record << rotation) |
                                     (record >> (64U - rotation));
      local_xor ^= rotated;
      local_sum += record * UINT64_C(0x9e3779b97f4a7c15);
      ++local_count;
    }
  }
  FixedMetadataWords local_words;
  FixedMetadataWords gathered;
  std::optional<CollectiveOperationKey> metadata_key;
  RunAgreedPhase(
      [&] {
        local_words = {local_xor, local_sum, local_count};
        metadata_key = NextKey(*transport, runtime_fingerprint,
                               state.state_generation(), phase);
      },
      runtime_fingerprint, state.state_generation(), transport, phase,
      "final normalization canonical source preparation failed");
  std::uint64_t global_xor = 0;
  std::uint64_t global_sum = 0;
  std::uint64_t global_count = 0;
  RunAgreedPhase(
      [&] {
        gathered = transport->ExchangeFixedWords(*metadata_key, local_words, 3);
        if (gathered.size() !=
            sam::local::CheckedMultiply({transport->logical_size(), 3})) {
          throw sam::local::InternalFault(
              "final normalization canonical source width is invalid");
        }
    for (std::size_t rank = 0; rank < transport->logical_size(); ++rank) {
      global_xor ^= gathered[rank * 3];
      global_sum += gathered[rank * 3 + 1];
          if (gathered[rank * 3 + 2] >
              std::numeric_limits<std::uint64_t>::max() - global_count) {
            throw sam::local::InternalFault(
                "final normalization canonical source count overflows");
          }
          global_count += gathered[rank * 3 + 2];
    }
    std::uint64_t expected_count = 0;
    for (const auto &logical : state.manifest()) {
          const auto count = logical.logical_range().element_count();
          if (count > std::numeric_limits<std::uint64_t>::max() -
                          expected_count) {
            throw sam::local::InternalFault(
                "final normalization manifest count overflows");
          }
          expected_count += count;
        }
        if (global_count != expected_count) {
          throw sam::local::InternalFault(
              "final normalization canonical source count disagrees");
    }
      },
      runtime_fingerprint, state.state_generation(), transport, phase,
      "final normalization canonical source identity failed");

  std::uint64_t hash = kFnvOffset;
  HashWord(kFinalNormalizationIdentity, &hash);
  HashString(state.source_circuit_fingerprint(), &hash);
  HashWord(state.partition_identity()->partition_fingerprint(), &hash);
  HashWord(state.partition_generation(), &hash);
  HashWord(global_count, &hash);
  HashWord(global_xor, &hash);
  HashWord(global_sum, &hash);
  for (const auto &block : state.partition_identity()->ordered_blocks()) {
    HashWord(block.block_id, &hash);
    HashWord(block.physical_site_ids.size(), &hash);
    for (const auto site : block.physical_site_ids) HashWord(site, &hash);
    const auto logical = std::find_if(
        state.manifest().begin(), state.manifest().end(),
        [&](const LogicalTensorShard &candidate) {
          return candidate.block_id() == block.block_id;
        });
    if (logical == state.manifest().end()) {
      throw sam::local::InternalFault(
          "final normalization canonical block shape is missing");
    }
    HashWord(static_cast<std::uint64_t>(logical->scalar_type()), &hash);
    HashWord(logical->global_shape().extents().size(), &hash);
    for (const auto extent : logical->global_shape().extents()) {
      HashWord(extent, &hash);
    }
  }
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

std::uint64_t RuntimeChecksumFingerprint(
    const std::vector<std::uint64_t> &successor_checksums) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashWord(successor_checksums.size(), &hash);
  for (const auto checksum : successor_checksums) HashWord(checksum, &hash);
  return hash;
}

std::uint64_t NormalizationFingerprint(
    const DistributedBlockMps &state, const VerifiedDistributedNorm &norm,
    std::uint64_t canonical_source_fingerprint, double scale,
    std::size_t anchor_block_id) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashWord(kFinalNormalizationIdentity, &hash);
  HashWord(state.state_generation(), &hash);
  HashWord(state.state_generation() + 1, &hash);
  HashWord(canonical_source_fingerprint, &hash);
  HashWord(norm.arithmetic_fingerprint(), &hash);
  HashWord(DoubleBits(norm.norm2()), &hash);
  HashWord(DoubleBits(norm.imaginary_residual()), &hash);
  HashWord(DoubleBits(scale), &hash);
  HashWord(anchor_block_id, &hash);
  return hash;
}

std::uint64_t ExchangeAnchorChecksum(
    const LogicalTensorShard &logical, std::uint64_t local_checksum,
    std::uint64_t runtime_fingerprint, std::uint64_t generation,
    CollectiveTransport *transport, std::uint64_t *phase) {
  const bool owns = logical.owner_rank() == transport->logical_rank();
  FixedMetadataWords local_words;
  FixedMetadataWords gathered;
  std::optional<CollectiveOperationKey> metadata_key;
  RunAgreedPhase(
      [&] {
        local_words = {owns ? UINT64_C(1) : UINT64_C(0),
                       owns ? local_checksum : UINT64_C(0)};
        metadata_key =
            NextKey(*transport, runtime_fingerprint, generation, phase);
      },
      runtime_fingerprint, generation, transport, phase,
      "final normalization checksum preparation failed");
  std::uint64_t checksum = 0;
  RunAgreedPhase(
      [&] {
        gathered =
            transport->ExchangeFixedWords(*metadata_key, local_words, 2);
        if (gathered.size() !=
            sam::local::CheckedMultiply({transport->logical_size(), 2})) {
          throw sam::local::InternalFault(
              "final normalization checksum width is invalid");
        }
    for (std::size_t rank = 0; rank < transport->logical_size(); ++rank) {
      const bool present = gathered[rank * 2] == 1;
      if (present != (rank == logical.owner_rank()) ||
          (!present && gathered[rank * 2 + 1] != 0)) {
            throw sam::local::InternalFault(
                "final normalization checksum owner is invalid");
      }
      if (present) checksum = gathered[rank * 2 + 1];
    }
      },
      runtime_fingerprint, generation, transport, phase,
               "final normalization checksum agreement failed");
  return checksum;
}

}  // namespace

FinalNormalizationCandidate::FinalNormalizationCandidate(
    DistributedLayerWaveTransaction transaction,
    std::uint64_t source_generation, std::uint64_t normalized_generation,
    double measured_pre_normalization_norm2, double scale,
    std::size_t anchor_block_id, std::uint64_t fingerprint) noexcept
    : transaction_(std::move(transaction)),
      source_generation_(source_generation),
      normalized_generation_(normalized_generation),
      measured_pre_normalization_norm2_(measured_pre_normalization_norm2),
      scale_(scale),
      anchor_block_id_(anchor_block_id),
      fingerprint_(fingerprint) {}

std::uint64_t FinalNormalizationCandidate::source_generation() const noexcept {
  return source_generation_;
}
std::uint64_t FinalNormalizationCandidate::normalized_generation()
    const noexcept {
  return normalized_generation_;
}
double FinalNormalizationCandidate::measured_pre_normalization_norm2()
    const noexcept {
  return measured_pre_normalization_norm2_;
}
double FinalNormalizationCandidate::scale() const noexcept { return scale_; }
std::size_t FinalNormalizationCandidate::anchor_block_id() const noexcept {
  return anchor_block_id_;
}
std::uint64_t FinalNormalizationCandidate::fingerprint() const noexcept {
  return fingerprint_;
}

FinalNormalizationCandidate FinalNormalizationCandidate::Build(
    CommittedGenerationSnapshot &&snapshot, VerifiedDistributedNorm &&norm,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  auto consumed_norm = std::move(norm);
  const auto *state = snapshot.state_;
  const bool identity_ok =
      state != nullptr && ledger != nullptr && state->formal_bound() &&
      state->partition_identity() != nullptr &&
      !state->partition_identity()->ordered_blocks().empty() &&
      state->logical_rank() == transport.logical_rank() &&
      state->world_size() == transport.logical_size() && consumed_norm.valid() &&
      consumed_norm.generation() == snapshot.generation() &&
      consumed_norm.snapshot_fingerprint() ==
          snapshot.canonical_identity_fingerprint() &&
      std::isfinite(consumed_norm.norm2()) && consumed_norm.norm2() > 0.0 &&
      std::isfinite(consumed_norm.imaginary_residual()) &&
      state->state_generation() != std::numeric_limits<std::uint64_t>::max();
  const auto runtime_fingerprint =
      identity_ok ? snapshot.canonical_identity_fingerprint() : UINT64_C(1);
  std::uint64_t phase = 0;
  const auto identity_key =
      NextKey(transport, runtime_fingerprint,
              state == nullptr ? 0 : state->state_generation(), &phase);
  const auto identity_status =
      identity_ok
          ? NoDistributedFailure()
          : BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,
                                    transport.logical_rank(),
                                    kFinalNormalizationIdentity,
                                    identity_key.phase_ordinal());
  AgreeOrThrow(identity_status, identity_key, &transport,
               "final normalization authority is stale");

  const auto source_generation = state->state_generation();
  const auto normalized_generation =
      sam::local::CheckedAdd({source_generation, UINT64_C(1)});
  const auto anchor_block_id =
      state->partition_identity()->ordered_blocks().front().block_id;
  const double scale = 1.0 / std::sqrt(consumed_norm.norm2());
  const auto canonical_source_fingerprint = CanonicalSourceContentFingerprint(
      *state, runtime_fingerprint, &transport, &phase);

  std::vector<DistributedLayerWaveReplacementInput> replacements;
  std::vector<std::uint64_t> successor_checksums;
  auto preparation_status = NoDistributedFailure();
  try {
    if (!std::isfinite(scale) || scale <= 0.0) {
      throw sam::local::NumericalFailure(
          "final normalization scale is not finite positive");
    }
    successor_checksums.reserve(state->manifest().size());
    for (const auto &logical : state->manifest()) {
      successor_checksums.push_back(logical.checksum());
    }
    const auto local_anchor_count = static_cast<std::size_t>(std::count_if(
        state->manifest().begin(), state->manifest().end(),
        [&](const LogicalTensorShard &logical) {
          return logical.block_id() == anchor_block_id &&
                 logical.owner_rank() == state->logical_rank();
        }));
    replacements.reserve(local_anchor_count);
    for (const auto &local : state->local_shards()) {
      if (local.logical().block_id() != anchor_block_id) continue;
      const auto bytes = sam::local::CheckedMultiply(
          {local.payload().size(), sizeof(Complex)});
      auto reservation = ledger->ReserveResident(bytes);
      std::vector<Complex> payload;
      payload.reserve(local.payload().size());
      for (const auto value : local.payload()) {
        const auto scaled = value * scale;
        if (!std::isfinite(scaled.real()) || !std::isfinite(scaled.imag())) {
          throw sam::local::NumericalFailure(
              "final normalization produced a nonfinite anchor payload");
        }
        payload.push_back(scaled);
      }
      replacements.push_back(DistributedLayerWaveReplacementInput{
          local.logical().shard_id(), std::move(payload),
          std::move(reservation)});
    }
    if (replacements.size() != local_anchor_count) {
      throw sam::local::InternalFault(
          "final normalization anchor ownership is incomplete");
    }
  } catch (...) {
    preparation_status = BuildDistributedFailure(
        CurrentFailureCode(), transport.logical_rank(),
        kFinalNormalizationIdentity, phase);
  }
  const auto preparation_key =
      NextKey(transport, runtime_fingerprint, source_generation, &phase);
  AgreeOrThrow(preparation_status, preparation_key, &transport,
               "final normalization payload preparation failed");

  for (std::size_t ordinal = 0; ordinal < state->manifest().size(); ++ordinal) {
    const auto &logical = state->manifest()[ordinal];
    if (logical.block_id() != anchor_block_id) continue;
    std::uint64_t local_checksum = 0;
    if (logical.owner_rank() == state->logical_rank()) {
      const auto replacement = std::find_if(
          replacements.begin(), replacements.end(), [&](const auto &value) {
            return value.shard_id == logical.shard_id();
          });
      if (replacement == replacements.end()) {
        throw sam::local::InternalFault(
            "final normalization local checksum source is missing");
      }
      local_checksum = ComputeComplex128Checksum(replacement->payload);
    }
    successor_checksums[ordinal] = ExchangeAnchorChecksum(
        logical, local_checksum, runtime_fingerprint, source_generation,
        &transport, &phase);
  }

  const auto fingerprint = NormalizationFingerprint(
      *state, consumed_norm, canonical_source_fingerprint, scale,
      anchor_block_id);
  const auto runtime_checksum_fingerprint =
      RuntimeChecksumFingerprint(successor_checksums);
  FixedMetadataWords local_identity;
  FixedMetadataWords gathered_identity;
  std::optional<CollectiveOperationKey> metadata_key;
  RunAgreedPhase(
      [&] {
        local_identity = {
            source_generation,
            normalized_generation,
            DoubleBits(consumed_norm.norm2()),
            DoubleBits(scale),
            anchor_block_id,
            fingerprint,
            canonical_source_fingerprint,
            runtime_checksum_fingerprint,
        };
        metadata_key = NextKey(transport, runtime_fingerprint,
                               source_generation, &phase);
      },
      runtime_fingerprint, source_generation, &transport, &phase,
      "final normalization metadata preparation failed");
  RunAgreedPhase(
      [&] {
        gathered_identity = transport.ExchangeFixedWords(
            *metadata_key, local_identity, local_identity.size());
        if (gathered_identity.size() != sam::local::CheckedMultiply(
                                                {transport.logical_size(),
                                                 local_identity.size()})) {
          throw sam::local::InternalFault(
              "final normalization metadata width is invalid");
        }
        for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
          for (std::size_t word = 0; word < local_identity.size(); ++word) {
            if (gathered_identity[rank * local_identity.size() + word] !=
                local_identity[word]) {
              throw sam::local::InternalFault(
                  "final normalization metadata identity disagreed");
            }
          }
        }
      },
      runtime_fingerprint, source_generation, &transport, &phase,
      "final normalization metadata identity disagreed");

  auto control = std::move(snapshot.control_);
  snapshot.state_ = nullptr;
  snapshot.canonical_identity_fingerprint_ = 0;
  std::optional<DistributedLayerWaveTransaction> transaction;
  RunAgreedPhase(
      [&] {
        transaction.emplace(
            DistributedLayerWaveTransaction::AssembleUsingAcquiredControl(
                *state, {anchor_block_id}, std::move(replacements),
                successor_checksums, fingerprint, ledger, std::move(control)));
        if (transaction->source_generation() != source_generation ||
            transaction->successor_generation() != normalized_generation) {
          throw sam::local::InternalFault(
              "final normalization successor identity is incomplete");
        }
      },
      runtime_fingerprint, source_generation, &transport, &phase,
      "final normalization successor construction failed");
  return FinalNormalizationCandidate(
      std::move(*transaction), source_generation, normalized_generation,
      consumed_norm.norm2(), scale, anchor_block_id, fingerprint);
}

FinalNormalizationCandidate BuildFinalNormalizationCandidate(
    CommittedGenerationSnapshot &&snapshot, VerifiedDistributedNorm &&norm,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  return FinalNormalizationCandidate::Build(
      std::move(snapshot), std::move(norm), transport, ledger);
}

AppliedNormalizationRecord CommitFinalNormalization(
    DistributedBlockMps *state, FinalNormalizationCandidate &&candidate,
    CollectiveTransport &transport) {
  const AppliedNormalizationRecord record{
      candidate.source_generation_, candidate.normalized_generation_,
      candidate.measured_pre_normalization_norm2_, candidate.scale_,
      candidate.anchor_block_id_, candidate.fingerprint_};
  CommitDistributedLayerWaveTransaction(
      state, std::move(candidate.transaction_), transport,
      kFinalNormalizationCommitEvent);
  return record;
}

DistributedFinalNormalizationResult NormalizeFinalDistributedMps(
    DistributedBlockMps *state,
    const DistributedFinalNormalizationOptions &options,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  if (state == nullptr || ledger == nullptr) {
    throw sam::local::LocalInputError(
        "final normalization requires state and memory ledger");
  }
  auto snapshot = BindCommittedGenerationSnapshot(*state, transport);
  const auto plan = PlanMemoryBoundedDistributedNorm(
      snapshot, options.norm_options, transport, ledger, performance_profile);
  auto norm = ComputeDistributedNorm(snapshot, plan, transport, ledger,
                                     performance_profile);
  FinalNormalizationCandidate candidate = [&] {
    sam::benchmark::ScopedPerformanceRegion candidate_profile(
        performance_profile,
        sam::benchmark::PerformanceRegion::kNormScaleCandidate);
    return BuildFinalNormalizationCandidate(
        std::move(snapshot), std::move(norm), transport, ledger);
  }();
  const auto normalization = [&] {
    sam::benchmark::ScopedPerformanceRegion commit_profile(
        performance_profile, sam::benchmark::PerformanceRegion::kNormCommit);
    return CommitFinalNormalization(state, std::move(candidate), transport);
  }();

  NormEvidence evidence = DerivedNormalizedEvidence{
      normalization.source_generation, normalization.normalized_generation,
      normalization.measured_pre_normalization_norm2, normalization.scale,
      normalization.anchor_block_id, normalization.normalization_fingerprint};
  if (options.verify_after_commit) {
    sam::benchmark::ScopedPerformanceRegion verification_profile(
        performance_profile,
        sam::benchmark::PerformanceRegion::kNormPostCommitVerification);
    auto normalized_snapshot =
        BindCommittedGenerationSnapshot(*state, transport);
    const auto verification_plan = PlanMemoryBoundedDistributedNorm(
        normalized_snapshot, options.norm_options, transport, ledger,
        performance_profile);
    const auto verified = ComputeDistributedNorm(
        normalized_snapshot, verification_plan, transport, ledger,
        performance_profile);
    evidence = VerifiedNormEvidence{
        verified.generation(), verified.snapshot_fingerprint(),
        verified.arithmetic_fingerprint(), verified.norm2(),
        verified.imaginary_residual()};
  }
  return {normalization, std::move(evidence)};
}

}  // namespace sam::distributed

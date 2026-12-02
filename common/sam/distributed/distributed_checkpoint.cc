#include "distributed/distributed_checkpoint.h"

#include "local/local_errors.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sam::distributed {

struct RecoveryBlockMetadata {
  std::size_t block_id;
  std::vector<std::size_t> sites;
  std::array<std::size_t, 3> extent;
  std::uint64_t payload_offset;
  std::uint64_t element_count;
};

struct DecodedRecoveryHeader {
  std::string source_circuit_fingerprint;
  std::uint64_t partition_fingerprint;
  std::uint64_t partition_generation;
  std::uint64_t state_generation;
  std::vector<RecoveryBlockMetadata> blocks;
  std::vector<DistributedSchmidtBondInput> bonds;
  std::uint64_t norm_arithmetic_fingerprint;
  double norm2;
  double imaginary_residual;
  DistributedPublicationClass publication_class;
  CanonicalOccurrenceJournal journal;
};

class CanonicalDistributedCheckpointDecoder final {
 public:
};

namespace {

constexpr std::uint64_t kCheckpointPublicationEvent =
    0x53414d4450435055ULL;
constexpr std::uint64_t kCheckpointRecoveryEvent = 0x53414d4450435243ULL;
constexpr std::uint64_t kSha256Bytes = 32;

CollectiveOperationKey PublicationKey(const CollectiveTransport &transport,
                                      std::uint64_t plan_fingerprint,
                                      std::uint64_t generation,
                                      std::uint64_t phase) {
  return BuildCollectiveOperationKey(CollectiveOperationKeyInput{
      transport.process_group_fingerprint(), plan_fingerprint,
      kCheckpointPublicationEvent, phase, generation});
}

DistributedFailureCode CurrentFailureCode() noexcept {
  try {
    throw;
  } catch (const sam::local::ResourceLimit &) {
    return DistributedFailureCode::kResource;
  } catch (const sam::local::NumericalFailure &) {
    return DistributedFailureCode::kNonFinite;
  } catch (const sam::local::LocalInputError &) {
    return DistributedFailureCode::kProtocolMismatch;
  } catch (...) {
    return DistributedFailureCode::kBackend;
  }
}

template <typename Operation>
void RunAgreedPhase(CollectiveTransport &transport,
                    std::uint64_t plan_fingerprint,
                    std::uint64_t generation, std::uint64_t phase,
                    Operation &&operation, const char *message) {
  auto local = NoDistributedFailure();
  try {
    operation();
  } catch (...) {
    local = BuildDistributedFailure(CurrentFailureCode(),
                                    transport.logical_rank(),
                                    kCheckpointPublicationEvent, phase);
  }
  const auto agreed = transport.Agree(
      PublicationKey(transport, plan_fingerprint, generation, phase), local);
  if (!agreed.ok()) throw std::runtime_error(message);
}

void RequireUniformWords(const FixedMetadataWords &words,
                         const FixedMetadataWords &expected,
                         std::size_t logical_size, const char *message) {
  if (words.size() != expected.size() * logical_size) {
    throw sam::local::LocalInputError(message);
  }
  for (std::size_t rank = 0; rank < logical_size; ++rank) {
    if (!std::equal(expected.begin(), expected.end(),
                    words.begin() +
                        static_cast<std::ptrdiff_t>(rank * expected.size()))) {
      throw sam::local::LocalInputError(message);
    }
  }
}

void ValidateExactGlobalCoverage(
    const CanonicalDistributedCheckpointPlan &plan,
    CollectiveTransport &transport, std::uint64_t generation) {
  const auto count_key =
      PublicationKey(transport, plan.fingerprint(), generation, 2);
  const auto counts = transport.ExchangeFixedWords(
      count_key, {static_cast<std::uint64_t>(plan.local_intervals().size())},
      1);
  if (counts.size() != transport.logical_size()) {
    throw sam::local::LocalInputError(
        "distributed checkpoint interval counts are invalid");
  }
  const auto maximum = *std::max_element(counts.begin(), counts.end());
  std::vector<std::pair<std::uint64_t, std::uint64_t>> intervals;
  for (std::uint64_t ordinal = 0; ordinal < maximum; ++ordinal) {
    FixedMetadataWords local{std::numeric_limits<std::uint64_t>::max(), 0};
    if (ordinal < plan.local_intervals().size()) {
      const auto &interval =
          plan.local_intervals()[static_cast<std::size_t>(ordinal)];
      local = {interval.file_offset, interval.byte_count};
    }
    const auto gathered = transport.ExchangeFixedWords(
        PublicationKey(transport, plan.fingerprint(), generation, 3 + ordinal),
        local, 2);
    if (gathered.size() != transport.logical_size() * 2) {
      throw sam::local::LocalInputError(
          "distributed checkpoint interval metadata is invalid");
    }
    for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
      const auto offset = gathered[2 * rank];
      const auto count = gathered[2 * rank + 1];
      if (ordinal < counts[rank]) {
        if (offset == std::numeric_limits<std::uint64_t>::max() || count == 0 ||
            offset > plan.pre_trailer_bytes() ||
            count > plan.pre_trailer_bytes() - offset) {
          throw sam::local::LocalInputError(
              "distributed checkpoint interval is out of bounds");
        }
        intervals.emplace_back(offset, count);
      } else if (offset != std::numeric_limits<std::uint64_t>::max() ||
                 count != 0) {
        throw sam::local::LocalInputError(
            "distributed checkpoint interval absence is invalid");
      }
    }
  }
  std::sort(intervals.begin(), intervals.end());
  auto cursor = plan.header_bytes();
  for (const auto &interval : intervals) {
    if (interval.first != cursor) {
      throw sam::local::LocalInputError(
          "distributed checkpoint intervals do not exactly cover payload");
    }
    cursor += interval.second;
  }
  if (cursor != plan.pre_trailer_bytes()) {
    throw sam::local::LocalInputError(
        "distributed checkpoint intervals leave a payload gap");
  }
}

FixedMetadataWords DigestWords(const std::array<std::uint8_t, 32> &digest) {
  FixedMetadataWords words(4, 0);
  for (std::size_t word = 0; word < words.size(); ++word) {
    for (unsigned byte = 0; byte < 8; ++byte) {
      words[word] |= static_cast<std::uint64_t>(digest[8 * word + byte])
                     << (8U * byte);
    }
  }
  return words;
}

std::array<std::uint8_t, 32> WordsDigest(const FixedMetadataWords &words) {
  if (words.size() != 4) {
    throw sam::local::LocalInputError(
        "distributed checkpoint digest metadata is invalid");
  }
  std::array<std::uint8_t, 32> digest{};
  for (std::size_t word = 0; word < words.size(); ++word) {
    for (unsigned byte = 0; byte < 8; ++byte) {
      digest[8 * word + byte] =
          static_cast<std::uint8_t>(words[word] >> (8U * byte));
    }
  }
  return digest;
}

std::array<std::uint8_t, 32> BroadcastCoordinatorDigest(
    const std::array<std::uint8_t, 32> &local_digest,
    const CanonicalDistributedCheckpointPlan &plan,
    const CommittedGenerationSnapshot &snapshot,
    CollectiveTransport &transport, std::uint64_t phase) {
  const FixedMetadataWords local =
      transport.logical_rank() == 0 ? DigestWords(local_digest)
                                    : FixedMetadataWords(4, 0);
  const auto gathered = transport.ExchangeFixedWords(
      PublicationKey(transport, plan.fingerprint(), snapshot.generation(),
                     phase),
      local, 4);
  if (gathered.size() != transport.logical_size() * 4) {
    throw sam::local::LocalInputError(
        "distributed checkpoint digest exchange is invalid");
  }
  return WordsDigest(FixedMetadataWords(gathered.begin(), gathered.begin() + 4));
}

void ReadExact(DistributedCheckpointIo &io, std::uint64_t offset,
               std::uint8_t *data, std::size_t size) {
  io.ReadExactAt(offset, reinterpret_cast<std::byte *>(data), size);
}

std::size_t RecoverySize(std::uint64_t value) {
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw sam::local::ResourceLimit(
        "checkpoint recovery size_t conversion overflows");
  }
  return static_cast<std::size_t>(value);
}

class RecoveryScaledSquares final {
 public:
  void Add(double value) noexcept {
    const auto magnitude = std::fabs(static_cast<long double>(value));
    if (magnitude == 0.0L) return;
    if (scale_ < magnitude) {
      const auto ratio = scale_ / magnitude;
      scaled_sum_ = 1.0L + scaled_sum_ * ratio * ratio;
      scale_ = magnitude;
    } else {
      const auto ratio = magnitude / scale_;
      scaled_sum_ += ratio * ratio;
    }
  }
  long double Value() const noexcept {
    return scale_ == 0.0L ? 0.0L : scale_ * scale_ * scaled_sum_;
  }

 private:
  long double scale_ = 0.0L;
  long double scaled_sum_ = 0.0L;
};

class RecoveryHeaderReader final {
 public:
  explicit RecoveryHeaderReader(const std::vector<std::uint8_t> &bytes)
      : bytes_(bytes) {}

  std::uint8_t ReadU8() {
    Require(1);
    return bytes_[offset_++];
  }
  std::uint32_t ReadU32() {
    Require(4);
    std::uint32_t value = 0;
    for (unsigned shift = 0; shift != 32; shift += 8) {
      value |= static_cast<std::uint32_t>(bytes_[offset_++]) << shift;
    }
    return value;
  }
  std::uint64_t ReadU64() {
    Require(8);
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift != 64; shift += 8) {
      value |= static_cast<std::uint64_t>(bytes_[offset_++]) << shift;
    }
    return value;
  }
  std::string ReadString() {
    const auto size = RecoverySize(ReadU64());
    Require(size);
    std::string result(
        bytes_.begin() + static_cast<std::ptrdiff_t>(offset_),
        bytes_.begin() + static_cast<std::ptrdiff_t>(offset_ + size));
    offset_ += size;
    return result;
  }
  std::size_t offset() const noexcept { return offset_; }

 private:
  void Require(std::size_t count) const {
    if (offset_ > bytes_.size() || count > bytes_.size() - offset_) {
      throw sam::local::LocalInputError(
          "checkpoint recovery header is truncated");
    }
  }
  const std::vector<std::uint8_t> &bytes_;
  std::size_t offset_ = 0;
};

CollectiveOperationKey RecoveryKey(const CollectiveTransport &transport,
                                   const RecoveryPlacementPlan &plan,
                                   std::uint64_t phase) {
  return BuildCollectiveOperationKey(CollectiveOperationKeyInput{
      transport.process_group_fingerprint(),
      plan.fingerprint(), kCheckpointRecoveryEvent, phase,
      plan.expected_state_generation()});
}

template <typename Operation>
void RunRecoveryPhase(CollectiveTransport &transport,
                      const RecoveryPlacementPlan &plan,
                      std::uint64_t phase, Operation &&operation,
                      const char *message) {
  auto local = NoDistributedFailure();
  try {
    operation();
  } catch (...) {
    local = BuildDistributedFailure(CurrentFailureCode(),
                                    transport.logical_rank(),
                                    kCheckpointRecoveryEvent, phase);
  }
  if (!transport.Agree(RecoveryKey(transport, plan, phase), local).ok()) {
    throw std::runtime_error(message);
  }
}

template <typename Operation>
void WithPublishedReadback(DistributedCheckpointIo &io,
                           Operation &&operation) {
  io.OpenPublishedForReadback();
  try {
    operation();
    io.ClosePublishedReadback();
  } catch (...) {
    try {
      io.ClosePublishedReadback();
    } catch (...) {
    }
    throw;
  }
}

}  // namespace

DistributedCheckpointDurabilityUncertain::
    DistributedCheckpointDurabilityUncertain(
        std::uint64_t request_identity, const char *message)
    : std::runtime_error(message), request_identity_(request_identity) {}

std::uint64_t DistributedCheckpointDurabilityUncertain::request_identity()
    const noexcept {
  return request_identity_;
}

RecoveryPlacementPlan::RecoveryPlacementPlan(RecoveryPlacementPlanInput input,
                                             std::uint64_t fingerprint)
    : input_(std::move(input)), fingerprint_(fingerprint) {}

std::size_t RecoveryPlacementPlan::target_world_size() const noexcept {
  return input_.target_world_size;
}
const std::string &RecoveryPlacementPlan::target_process_group_id()
    const noexcept {
  return input_.target_process_group_id;
}
std::uint64_t RecoveryPlacementPlan::expected_partition_fingerprint()
    const noexcept {
  return input_.expected_partition_fingerprint;
}
std::uint64_t RecoveryPlacementPlan::expected_partition_generation()
    const noexcept {
  return input_.expected_partition_generation;
}
std::uint64_t RecoveryPlacementPlan::expected_state_generation()
    const noexcept {
  return input_.expected_state_generation;
}
const std::string &
RecoveryPlacementPlan::expected_source_circuit_fingerprint() const noexcept {
  return input_.expected_source_circuit_fingerprint;
}
const std::vector<DistributedPartitionBlockInput> &
RecoveryPlacementPlan::expected_ordered_blocks() const noexcept {
  return input_.expected_ordered_blocks;
}
std::size_t RecoveryPlacementPlan::io_tile_bytes() const noexcept {
  return input_.io_tile_bytes;
}
const std::vector<std::size_t> &
RecoveryPlacementPlan::per_rank_resident_byte_limits() const noexcept {
  return input_.per_rank_resident_byte_limits;
}
const std::vector<RecoveryShardInput> &RecoveryPlacementPlan::shards()
    const noexcept {
  return input_.shards;
}
std::uint64_t RecoveryPlacementPlan::fingerprint() const noexcept {
  return fingerprint_;
}

RecoveryPlacementPlan BuildRecoveryPlacementPlan(
    RecoveryPlacementPlanInput input) {
  constexpr std::size_t kMaximumIoTileBytes = 64U << 20;
  if (input.target_world_size == 0 ||
      input.target_process_group_id.empty() ||
      input.expected_source_circuit_fingerprint.empty() ||
      input.expected_ordered_blocks.empty() || input.shards.empty() ||
      input.shards.size() > kMaxLogicalTensorShards ||
      input.per_rank_resident_byte_limits.size() !=
          input.target_world_size ||
      input.io_tile_bytes < 16 || input.io_tile_bytes % 16 != 0 ||
      input.io_tile_bytes > kMaximumIoTileBytes) {
    throw sam::local::LocalInputError(
        "recovery placement plan identity or limits are invalid");
  }
  std::unordered_set<std::size_t> block_ids;
  std::unordered_set<std::size_t> site_ids;
  for (const auto &block : input.expected_ordered_blocks) {
    if (!block_ids.insert(block.block_id).second ||
        block.physical_site_ids.empty()) {
      throw sam::local::LocalInputError(
          "recovery expected partition blocks are invalid");
    }
    for (const auto site : block.physical_site_ids) {
      if (!site_ids.insert(site).second) {
        throw sam::local::LocalInputError(
            "recovery expected physical sites are duplicated");
      }
    }
  }
  std::unordered_set<std::size_t> shard_ids;
  std::vector<std::size_t> resident_bytes(input.target_world_size, 0);
  for (const auto &shard : input.shards) {
    if (!shard_ids.insert(shard.runtime_shard_id).second ||
        block_ids.count(shard.block_id) == 0 ||
        shard.owner_rank >= input.target_world_size ||
        shard.begin.size() != 3 || shard.extent.size() != 3 ||
        std::any_of(shard.extent.begin(), shard.extent.end(),
                    [](std::size_t value) { return value == 0; })) {
      throw sam::local::LocalInputError(
          "recovery shard identity or rank-three range is invalid");
    }
    const auto elements = sam::local::CheckedMultiply(
        {shard.extent[0], shard.extent[1], shard.extent[2]});
    resident_bytes[shard.owner_rank] = sam::local::CheckedAdd(
        {resident_bytes[shard.owner_rank],
         sam::local::CheckedMultiply({elements, sizeof(sam::Complex)})});
  }
  for (std::size_t rank = 0; rank < input.target_world_size; ++rank) {
    if (resident_bytes[rank] > input.per_rank_resident_byte_limits[rank]) {
      throw sam::local::ResourceLimit(
          "recovery shard payload exceeds its rank resident limit");
    }
  }
  constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
  constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
  std::uint64_t fingerprint = kFnvOffset;
  const auto hash_word = [&](std::uint64_t value) {
    for (unsigned shift = 0; shift != 64; shift += 8) {
      fingerprint ^= static_cast<std::uint8_t>(value >> shift);
      fingerprint *= kFnvPrime;
    }
  };
  const auto hash_string = [&](const std::string &value) {
    hash_word(value.size());
    for (const unsigned char byte : value) {
      fingerprint ^= byte;
      fingerprint *= kFnvPrime;
    }
  };
  hash_word(input.target_world_size);
  hash_string(input.target_process_group_id);
  hash_word(input.expected_partition_fingerprint);
  hash_word(input.expected_partition_generation);
  hash_word(input.expected_state_generation);
  hash_string(input.expected_source_circuit_fingerprint);
  hash_word(input.expected_ordered_blocks.size());
  for (const auto &block : input.expected_ordered_blocks) {
    hash_word(block.block_id);
    hash_word(block.physical_site_ids.size());
    for (const auto site : block.physical_site_ids) hash_word(site);
  }
  hash_word(input.io_tile_bytes);
  hash_word(input.per_rank_resident_byte_limits.size());
  for (const auto limit : input.per_rank_resident_byte_limits) hash_word(limit);
  hash_word(input.shards.size());
  for (const auto &shard : input.shards) {
    hash_word(shard.runtime_shard_id);
    hash_word(shard.block_id);
    hash_word(shard.owner_rank);
    for (const auto value : shard.begin) hash_word(value);
    for (const auto value : shard.extent) hash_word(value);
  }
  return RecoveryPlacementPlan(std::move(input), fingerprint);
}

VerifiedDistributedCheckpoint PublishDistributedCheckpoint(
    const CommittedGenerationSnapshot &snapshot,
    const VerifiedDistributedNorm &norm,
    const CanonicalDistributedCheckpointPlan &plan,
    const CanonicalOccurrenceJournal &journal,
    DistributedPublicationClass publication_class,
    CollectiveTransport &transport, DistributedCheckpointIo &io,
    std::size_t readback_tile_bytes) {
  const bool local_preflight =
      readback_tile_bytes != 0 &&
      io.SupportsExclusiveTempNoReplaceAndDirectorySync() &&
      io.request_identity() != 0 &&
      transport.logical_rank() == snapshot.state().logical_rank() &&
      transport.logical_size() == snapshot.state().world_size() &&
      norm.valid() &&
      norm.generation() == snapshot.generation() &&
      norm.snapshot_fingerprint() ==
          snapshot.canonical_identity_fingerprint() &&
      plan.snapshot_fingerprint_ == snapshot.canonical_identity_fingerprint() &&
      plan.generation_ == snapshot.generation() &&
      plan.norm_arithmetic_fingerprint_ == norm.arithmetic_fingerprint() &&
      plan.journal_fingerprint_ == journal.fingerprint() &&
      plan.publication_class_ == publication_class &&
      journal.final_generation() == snapshot.generation() &&
      plan.total_bytes() == plan.pre_trailer_bytes() + kSha256Bytes &&
      plan.header_bytes() <= plan.pre_trailer_bytes();
  const auto preflight_status =
      local_preflight
          ? NoDistributedFailure()
          : BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,
                                    transport.logical_rank(),
                                    kCheckpointPublicationEvent, 0);
  if (!transport
           .Agree(PublicationKey(transport, plan.fingerprint(),
                                 snapshot.generation(), 0),
                  preflight_status)
           .ok()) {
    throw sam::local::LocalInputError(
        "distributed checkpoint publication preflight failed");
  }

  const FixedMetadataWords identity{
      snapshot.canonical_identity_fingerprint(), snapshot.generation(),
      norm.arithmetic_fingerprint(), plan.fingerprint(), journal.fingerprint(),
      static_cast<std::uint64_t>(publication_class), io.request_identity(),
      plan.header_bytes(), plan.pre_trailer_bytes(), plan.total_bytes()};
  RequireUniformWords(
      transport.ExchangeFixedWords(
          PublicationKey(transport, plan.fingerprint(), snapshot.generation(),
                         1),
          identity, identity.size()),
      identity, transport.logical_size(),
      "distributed checkpoint publication identities disagree");
  ValidateExactGlobalCoverage(plan, transport, snapshot.generation());

  bool globally_published = false;
  try {
    RunAgreedPhase(
        transport, plan.fingerprint(), snapshot.generation(), 100,
        [&] {
          if (transport.logical_rank() == 0) {
            io.CreateExclusiveTemporary(io.request_identity(),
                                        plan.total_bytes());
          }
        },
        "distributed checkpoint temporary creation failed");
    RunAgreedPhase(
        transport, plan.fingerprint(), snapshot.generation(), 101,
        [&] { io.OpenTemporaryForPayloadWrites(); },
        "distributed checkpoint payload open failed");
    RunAgreedPhase(
        transport, plan.fingerprint(), snapshot.generation(), 102,
        [&] {
          if (transport.logical_rank() == 0) {
            const auto header =
                EncodeCanonicalDistributedCheckpointHeader(plan);
            io.WriteExactAt(0,
                            reinterpret_cast<const std::byte *>(header.data()),
                            header.size());
          }
          for (const auto &fragment :
               EncodeLocalCanonicalPayloadFragments(snapshot, plan)) {
            io.WriteExactAt(
                fragment.file_offset,
                reinterpret_cast<const std::byte *>(fragment.bytes.data()),
                fragment.bytes.size());
          }
        },
        "distributed checkpoint payload write failed");
    RunAgreedPhase(
        transport, plan.fingerprint(), snapshot.generation(), 103,
        [&] { io.SyncAndClosePayloadWrites(); },
        "distributed checkpoint payload sync failed");

    std::array<std::uint8_t, 32> local_digest{};
    RunAgreedPhase(
        transport, plan.fingerprint(), snapshot.generation(), 104,
        [&] {
          if (transport.logical_rank() != 0) return;
          io.OpenTemporaryForReadback();
          if (io.TemporaryLength() != plan.total_bytes()) {
            throw std::runtime_error(
                "distributed checkpoint temporary length changed");
          }
          local_digest = ComputeCanonicalCheckpointSha256Streaming(
              plan.pre_trailer_bytes(), readback_tile_bytes,
              [&](std::uint64_t offset, std::uint8_t *data,
                  std::size_t size) { ReadExact(io, offset, data, size); });
          io.CloseReadback();
        },
        "distributed checkpoint checksum readback failed");
    const auto digest = BroadcastCoordinatorDigest(
        local_digest, plan, snapshot, transport, 105);

    RunAgreedPhase(
        transport, plan.fingerprint(), snapshot.generation(), 106,
        [&] {
          if (transport.logical_rank() != 0) return;
          io.OpenTemporaryForTrailerWrite();
          io.WriteExactAt(
              plan.pre_trailer_bytes(),
              reinterpret_cast<const std::byte *>(digest.data()),
              digest.size());
          io.SyncAndCloseTrailerWrite();
        },
        "distributed checkpoint trailer write failed");
    RunAgreedPhase(
        transport, plan.fingerprint(), snapshot.generation(), 107,
        [&] {
          if (transport.logical_rank() != 0) return;
          io.OpenTemporaryForReadback();
          if (io.TemporaryLength() != plan.total_bytes()) {
            throw std::runtime_error(
                "distributed checkpoint final length is invalid");
          }
          const auto verified = ComputeCanonicalCheckpointSha256Streaming(
              plan.pre_trailer_bytes(), readback_tile_bytes,
              [&](std::uint64_t offset, std::uint8_t *data,
                  std::size_t size) { ReadExact(io, offset, data, size); });
          std::array<std::uint8_t, 32> trailer{};
          ReadExact(io, plan.pre_trailer_bytes(), trailer.data(),
                    trailer.size());
          io.CloseReadback();
          if (verified != digest || trailer != digest) {
            throw std::runtime_error(
                "distributed checkpoint final checksum is invalid");
          }
        },
        "distributed checkpoint final verification failed");
    auto publish_status = NoDistributedFailure();
    try {
      if (transport.logical_rank() == 0) io.PublishNoReplace();
    } catch (...) {
      publish_status = BuildDistributedFailure(
          CurrentFailureCode(), transport.logical_rank(),
          kCheckpointPublicationEvent, 108);
    }
    DistributedFailureRecord agreed_publish = NoDistributedFailure();
    try {
      agreed_publish = transport.Agree(
          PublicationKey(transport, plan.fingerprint(), snapshot.generation(),
                         108),
          publish_status);
    } catch (...) {
      throw DistributedCheckpointDurabilityUncertain(
          io.request_identity(),
          "distributed checkpoint publication is uncertain after rename");
    }
    if (!agreed_publish.ok()) {
      throw std::runtime_error(
          "distributed checkpoint no-replace publication failed");
    }
    globally_published = true;
    try {
      RunAgreedPhase(
          transport, plan.fingerprint(), snapshot.generation(), 109,
          [&] {
            if (transport.logical_rank() == 0) io.SyncParentDirectory();
          },
          "distributed checkpoint directory sync failed");
    } catch (...) {
      throw DistributedCheckpointDurabilityUncertain(
          io.request_identity(),
          "distributed checkpoint durability is uncertain after publication");
    }
    try {
      RunAgreedPhase(
          transport, plan.fingerprint(), snapshot.generation(), 110, [] {},
          "distributed checkpoint final agreement failed");
    } catch (...) {
      throw DistributedCheckpointDurabilityUncertain(
          io.request_identity(),
          "distributed checkpoint durability agreement is uncertain");
    }
    return VerifiedDistributedCheckpoint(
        snapshot.generation(), snapshot.canonical_identity_fingerprint(),
        norm.arithmetic_fingerprint(), plan.fingerprint(),
        io.request_identity(), plan.total_bytes(), digest, publication_class);
  } catch (...) {
    if (!globally_published) io.CleanupTemporaryNoThrow();
    throw;
  }
}

}  // namespace sam::distributed

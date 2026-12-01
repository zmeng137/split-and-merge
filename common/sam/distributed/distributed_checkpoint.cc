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
  static DecodedRecoveryHeader DecodeHeader(
      const std::vector<std::uint8_t> &header,
      std::uint64_t pre_trailer_bytes);
  static VerifiedDistributedNorm MakeVerifiedNorm(
      std::uint64_t generation, std::uint64_t snapshot_fingerprint,
      std::uint64_t arithmetic_fingerprint, double norm2,
      double imaginary_residual) noexcept;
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

std::uint64_t RecoveryAdd(std::uint64_t left, std::uint64_t right) {
  if (left > std::numeric_limits<std::uint64_t>::max() - right) {
    throw sam::local::ResourceLimit("checkpoint recovery offset overflows");
  }
  return left + right;
}

double RecoveryDouble(std::uint64_t bits) noexcept {
  double value = 0.0;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

std::uint64_t RecoveryDoubleBits(double value) noexcept {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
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

void ValidateRecoveredDecisionMetrics(
    sam::local::RetentionDecisionKind kind, std::size_t retained_rank,
    const std::vector<std::uint64_t> &spectrum_bits, double total,
    double kept, double discarded, double relative, double renormalization,
    double minimum, bool tolerance, bool hit_dmax) {
  std::vector<double> spectrum;
  spectrum.reserve(spectrum_bits.size());
  for (std::size_t index = 0; index < spectrum_bits.size(); ++index) {
    const auto value = RecoveryDouble(spectrum_bits[index]);
    if (!std::isfinite(value) || value < 0.0 ||
        (value == 0.0 && spectrum_bits[index] != 0)) {
      throw sam::local::LocalInputError(
          "checkpoint recovery source spectrum bits are noncanonical");
    }
    if (!spectrum.empty()) {
      const auto previous = spectrum.back();
      const auto scale = std::max(std::fabs(previous), std::fabs(value));
      const auto tolerance_value =
          64.0 * std::numeric_limits<double>::epsilon() * scale;
      if (value > previous + tolerance_value) {
        throw sam::local::LocalInputError(
            "checkpoint recovery source spectrum is not descending");
      }
    }
    spectrum.push_back(value);
  }
  RecoveryScaledSquares total_sum;
  if (kind == sam::local::RetentionDecisionKind::kExactFullRank) {
    for (const auto value : spectrum) total_sum.Add(value);
  } else {
    for (std::size_t index = spectrum.size(); index > 0; --index) {
      total_sum.Add(spectrum[index - 1]);
    }
  }
  RecoveryScaledSquares kept_sum;
  for (std::size_t index = 0; index < retained_rank; ++index) {
    kept_sum.Add(spectrum[index]);
  }
  RecoveryScaledSquares discarded_sum;
  for (std::size_t index = spectrum.size(); index > retained_rank; --index) {
    discarded_sum.Add(spectrum[index - 1]);
  }
  const auto expected_total = total_sum.Value();
  const auto expected_kept = kept_sum.Value();
  const auto expected_discarded = discarded_sum.Value();
  const auto expected_relative = expected_discarded / expected_total;
  const auto expected_renormalization =
      kind == sam::local::RetentionDecisionKind::kExactFullRank
          ? 1.0L
          : 1.0L / std::sqrt(expected_kept);
  const bool flags_valid =
      kind == sam::local::RetentionDecisionKind::kExactFullRank
          ? retained_rank == spectrum.size() && tolerance && !hit_dmax
          : ((tolerance && !hit_dmax) ||
             (!tolerance && hit_dmax && retained_rank < spectrum.size()));
  if (!flags_valid ||
      RecoveryDoubleBits(total) !=
          RecoveryDoubleBits(static_cast<double>(expected_total)) ||
      RecoveryDoubleBits(kept) !=
          RecoveryDoubleBits(static_cast<double>(expected_kept)) ||
      RecoveryDoubleBits(discarded) !=
          RecoveryDoubleBits(static_cast<double>(expected_discarded)) ||
      RecoveryDoubleBits(relative) !=
          RecoveryDoubleBits(static_cast<double>(expected_relative)) ||
      RecoveryDoubleBits(renormalization) !=
          RecoveryDoubleBits(static_cast<double>(expected_renormalization)) ||
      RecoveryDoubleBits(minimum) !=
          RecoveryDoubleBits(spectrum[retained_rank - 1])) {
    throw sam::local::LocalInputError(
        "checkpoint recovery decision metrics are inconsistent");
  }
}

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

bool RecoveryClassAccepts(DistributedPublicationClass aggregate,
                          DistributedPublicationClass record) noexcept {
  if (aggregate == DistributedPublicationClass::kDiagnosticOnly) return true;
  if (aggregate == DistributedPublicationClass::kExactPublishable) {
    return record == DistributedPublicationClass::kExactPublishable;
  }
  return record != DistributedPublicationClass::kDiagnosticOnly;
}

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

void ReadPublished(DistributedCheckpointIo &io, std::uint64_t offset,
                   std::uint8_t *data, std::size_t size) {
  io.ReadPublishedExactAt(offset, reinterpret_cast<std::byte *>(data), size);
}

std::uint64_t ReadLittleU64(const std::uint8_t *data) noexcept {
  std::uint64_t value = 0;
  for (unsigned byte = 0; byte < 8; ++byte) {
    value |= static_cast<std::uint64_t>(data[byte]) << (8U * byte);
  }
  return value;
}

}  // namespace

DecodedRecoveryHeader CanonicalDistributedCheckpointDecoder::DecodeHeader(
    const std::vector<std::uint8_t> &header,
    std::uint64_t pre_trailer_bytes) {
  constexpr std::uint64_t kComplexBytes = 16;
  constexpr std::uint64_t kNormAlgorithm = 0x53414d4e4f524d31ULL;
  RecoveryHeaderReader reader(header);
  for (const auto expected : kSamDistributedCheckpointMagic) {
    if (reader.ReadU8() != expected) {
      throw sam::local::LocalInputError("checkpoint recovery magic is invalid");
    }
  }
  if (reader.ReadU32() != kSamDistributedCheckpointVersion ||
      reader.ReadU64() != header.size()) {
    throw sam::local::LocalInputError(
        "checkpoint recovery version or header length is invalid");
  }
  auto source = reader.ReadString();
  if (source.empty()) {
    throw sam::local::LocalInputError(
        "checkpoint recovery source circuit is empty");
  }
  const auto partition_fingerprint = reader.ReadU64();
  const auto partition_generation = reader.ReadU64();
  const auto state_generation = reader.ReadU64();
  const auto block_count = RecoverySize(reader.ReadU64());
  if (block_count == 0 || block_count > kMaxLogicalTensorShards) {
    throw sam::local::LocalInputError(
        "checkpoint recovery block count is invalid");
  }
  std::vector<RecoveryBlockMetadata> blocks;
  blocks.reserve(block_count);
  for (std::size_t ordinal = 0; ordinal < block_count; ++ordinal) {
    const auto block_id = RecoverySize(reader.ReadU64());
    if (!blocks.empty() && block_id <= blocks.back().block_id) {
      throw sam::local::LocalInputError(
          "checkpoint recovery block order is invalid");
    }
    const auto site_count = RecoverySize(reader.ReadU64());
    if (site_count == 0 || site_count > kMaxLogicalTensorShards) {
      throw sam::local::LocalInputError(
          "checkpoint recovery site count is invalid");
    }
    std::vector<std::size_t> sites;
    sites.reserve(site_count);
    for (std::size_t index = 0; index < site_count; ++index) {
      const auto site = RecoverySize(reader.ReadU64());
      if (std::find(sites.begin(), sites.end(), site) != sites.end()) {
        throw sam::local::LocalInputError(
            "checkpoint recovery sites are duplicated");
      }
      sites.push_back(site);
    }
    if (reader.ReadU32() !=
        static_cast<std::uint32_t>(DistributedScalarType::kComplex128)) {
      throw sam::local::LocalInputError(
          "checkpoint recovery scalar type is unsupported");
    }
    std::array<std::size_t, 3> extent{};
    for (auto &value : extent) {
      value = RecoverySize(reader.ReadU64());
      if (value == 0) {
        throw sam::local::LocalInputError(
            "checkpoint recovery block extent is zero");
      }
    }
    const auto payload_offset = reader.ReadU64();
    const auto element_count = reader.ReadU64();
    const auto expected = sam::local::CheckedMultiply(
        {extent[0], extent[1], extent[2]});
    if (element_count != expected) {
      throw sam::local::LocalInputError(
          "checkpoint recovery element count is invalid");
    }
    blocks.push_back({block_id, std::move(sites), extent, payload_offset,
                      element_count});
  }
  const auto bond_count = RecoverySize(reader.ReadU64());
  if (bond_count + 1 != block_count) {
    throw sam::local::LocalInputError(
        "checkpoint recovery bond count is invalid");
  }
  std::vector<DistributedSchmidtBondInput> bonds;
  bonds.reserve(bond_count);
  for (std::size_t ordinal = 0; ordinal < bond_count; ++ordinal) {
    const auto left = RecoverySize(reader.ReadU64());
    const auto right = RecoverySize(reader.ReadU64());
    const auto count = RecoverySize(reader.ReadU64());
    if (left != blocks[ordinal].block_id ||
        right != blocks[ordinal + 1].block_id ||
        count != blocks[ordinal].extent[2] ||
        count != blocks[ordinal + 1].extent[0]) {
      throw sam::local::LocalInputError(
          "checkpoint recovery bond metadata is invalid");
    }
    std::vector<double> values;
    values.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
      const auto value = RecoveryDouble(reader.ReadU64());
      if (!std::isfinite(value) || value < 0.0) {
        throw sam::local::LocalInputError(
            "checkpoint recovery Schmidt value is invalid");
      }
      values.push_back(value);
    }
    bonds.push_back({left, right, std::move(values)});
  }
  if (reader.ReadU64() != kNormAlgorithm) {
    throw sam::local::LocalInputError(
        "checkpoint recovery norm algorithm is unsupported");
  }
  const auto norm_arithmetic_fingerprint = reader.ReadU64();
  const auto norm2 = RecoveryDouble(reader.ReadU64());
  const auto imaginary_residual = RecoveryDouble(reader.ReadU64());
  if (!std::isfinite(norm2) || norm2 <= 0.0 ||
      !std::isfinite(imaginary_residual)) {
    throw sam::local::LocalInputError("checkpoint recovery norm is invalid");
  }
  const auto publication_raw = reader.ReadU32();
  if (publication_raw > static_cast<std::uint32_t>(
                            DistributedPublicationClass::kDiagnosticOnly)) {
    throw sam::local::LocalInputError(
        "checkpoint recovery publication class is invalid");
  }
  const auto publication_class =
      static_cast<DistributedPublicationClass>(publication_raw);
  const auto journal_first = reader.ReadU64();
  const auto journal_final = reader.ReadU64();
  const auto journal_fingerprint = reader.ReadU64();
  const auto journal_count = RecoverySize(reader.ReadU64());
  if (journal_count > (1U << 20)) {
    throw sam::local::LocalInputError(
        "checkpoint recovery journal count is invalid");
  }
  std::vector<CanonicalOccurrenceRecord> records;
  records.reserve(journal_count);
  for (std::size_t ordinal = 0; ordinal < journal_count; ++ordinal) {
    const auto layer = RecoverySize(reader.ReadU64());
    const auto gate = RecoverySize(reader.ReadU64());
    const auto occurrence = RecoverySize(reader.ReadU64());
    const auto source_generation = reader.ReadU64();
    const auto successor_generation = reader.ReadU64();
    const auto task_fingerprint = reader.ReadU64();
    const auto kind_raw = reader.ReadU32();
    if (kind_raw > static_cast<std::uint32_t>(
                       sam::local::RetentionDecisionKind::kExactFullRank)) {
      throw sam::local::LocalInputError(
          "checkpoint recovery decision kind is invalid");
    }
    const auto kind =
        static_cast<sam::local::RetentionDecisionKind>(kind_raw);
    const auto full_rank = RecoverySize(reader.ReadU64());
    const auto retained_rank = RecoverySize(reader.ReadU64());
    const auto spectrum_count = RecoverySize(reader.ReadU64());
    if (full_rank == 0 || retained_rank == 0 || retained_rank > full_rank ||
        spectrum_count != full_rank || spectrum_count > (1U << 20)) {
      throw sam::local::LocalInputError(
          "checkpoint recovery decision ranks are invalid");
    }
    std::vector<std::uint64_t> spectrum_bits;
    spectrum_bits.reserve(spectrum_count);
    for (std::size_t index = 0; index < spectrum_count; ++index) {
      const auto bits = reader.ReadU64();
      const auto value = RecoveryDouble(bits);
      if (!std::isfinite(value) || value < 0.0) {
        throw sam::local::LocalInputError(
            "checkpoint recovery source spectrum is invalid");
      }
      spectrum_bits.push_back(bits);
    }
    const auto total = RecoveryDouble(reader.ReadU64());
    const auto kept = RecoveryDouble(reader.ReadU64());
    const auto discarded = RecoveryDouble(reader.ReadU64());
    const auto relative = RecoveryDouble(reader.ReadU64());
    const auto renormalization = RecoveryDouble(reader.ReadU64());
    const auto minimum = RecoveryDouble(reader.ReadU64());
    const auto tolerance = reader.ReadU32();
    const auto hit_dmax = reader.ReadU32();
    const auto residual = RecoveryDouble(reader.ReadU64());
    const auto record_class_raw = reader.ReadU32();
    const auto stored_fingerprint = reader.ReadU64();
    if (record_class_raw > static_cast<std::uint32_t>(
                               DistributedPublicationClass::kDiagnosticOnly) ||
        tolerance > 1 || hit_dmax > 1) {
      throw sam::local::LocalInputError(
          "checkpoint recovery record flags are invalid");
    }
    const auto record_class =
        static_cast<DistributedPublicationClass>(record_class_raw);
    ValidateRecoveredDecisionMetrics(
        kind, retained_rank, spectrum_bits, total, kept, discarded, relative,
        renormalization, minimum, tolerance != 0, hit_dmax != 0);
    sam::local::TruncationDecision decision(
        kind, full_rank, retained_rank, total, kept, discarded, relative,
        renormalization, minimum, tolerance != 0, hit_dmax != 0,
        std::move(spectrum_bits));
    auto record = CanonicalOccurrenceRecord::ValidateAndCreate(
        CanonicalOccurrenceRecordInput{
            layer, gate, occurrence, source_generation, successor_generation,
            task_fingerprint, kind, std::move(decision), residual,
            record_class});
    if (record.canonical_fingerprint() != stored_fingerprint ||
        !RecoveryClassAccepts(publication_class, record_class)) {
      throw sam::local::LocalInputError(
          "checkpoint recovery record fingerprint is invalid");
    }
    records.push_back(std::move(record));
  }
  auto journal = journal_count == 0
                     ? CanonicalOccurrenceJournal::Bootstrap(state_generation)
                     : CanonicalOccurrenceJournal::ValidateAndCreate(
                           std::move(records));
  if (journal.first_generation() != journal_first ||
      journal.final_generation() != journal_final ||
      journal.fingerprint() != journal_fingerprint ||
      journal.final_generation() != state_generation ||
      reader.offset() != header.size()) {
    throw sam::local::LocalInputError(
        "checkpoint recovery journal or header boundary is invalid");
  }
  auto payload_cursor = static_cast<std::uint64_t>(header.size());
  for (const auto &block : blocks) {
    if (block.payload_offset != payload_cursor ||
        block.element_count >
            std::numeric_limits<std::uint64_t>::max() / kComplexBytes) {
      throw sam::local::LocalInputError(
          "checkpoint recovery payload offset is invalid");
    }
    payload_cursor =
        RecoveryAdd(payload_cursor, block.element_count * kComplexBytes);
  }
  if (payload_cursor != pre_trailer_bytes) {
    throw sam::local::LocalInputError(
        "checkpoint recovery payload length is invalid");
  }
  return {std::move(source),
          partition_fingerprint,
          partition_generation,
          state_generation,
          std::move(blocks),
          std::move(bonds),
          norm_arithmetic_fingerprint,
          norm2,
          imaginary_residual,
          publication_class,
          std::move(journal)};
}

VerifiedDistributedNorm
CanonicalDistributedCheckpointDecoder::MakeVerifiedNorm(
    std::uint64_t generation, std::uint64_t snapshot_fingerprint,
    std::uint64_t arithmetic_fingerprint, double norm2,
    double imaginary_residual) noexcept {
  return VerifiedDistributedNorm(generation, snapshot_fingerprint,
                                 arithmetic_fingerprint, norm2,
                                 imaginary_residual);
}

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

RecoveredDistributedCheckpoint RecoverDistributedCheckpoint(
    DistributedCheckpointIo &io, const RecoveryPlacementPlan &plan,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    bool require_formal_publication) {
  const bool local_binding =
      ledger != nullptr &&
      transport.logical_size() == plan.target_world_size() &&
      transport.logical_rank() < plan.target_world_size();
  const auto binding_status =
      local_binding
          ? NoDistributedFailure()
          : BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,
                                    transport.logical_rank(),
                                    kCheckpointRecoveryEvent, 0);
  if (!transport.Agree(RecoveryKey(transport, plan, 0), binding_status).ok()) {
    throw sam::local::LocalInputError(
        "checkpoint recovery runtime binding is invalid");
  }

  constexpr std::uint64_t kMinimumCheckpointBytes = 8 + 4 + 8 + 32;
  constexpr std::uint64_t kMaximumRecoveryHeaderBytes = 64U << 20;
  std::uint64_t coordinator_total = 0;
  std::uint64_t coordinator_header_bytes = 0;
  std::array<std::uint8_t, 32> coordinator_digest{};
  std::vector<std::uint8_t> header;
  RunRecoveryPhase(
      transport, plan, 1,
      [&] {
        if (transport.logical_rank() != 0) return;
        WithPublishedReadback(io, [&] {
          coordinator_total = io.PublishedLength();
          if (coordinator_total < kMinimumCheckpointBytes) {
            throw sam::local::LocalInputError(
                "published checkpoint is truncated");
          }
          const auto pre_trailer = coordinator_total - kSha256Bytes;
          std::array<std::uint8_t, 32> trailer{};
          ReadPublished(io, pre_trailer, trailer.data(), trailer.size());
          coordinator_digest = ComputeCanonicalCheckpointSha256Streaming(
              pre_trailer, plan.io_tile_bytes(),
              [&](std::uint64_t offset, std::uint8_t *data,
                  std::size_t size) {
                ReadPublished(io, offset, data, size);
              });
          if (coordinator_digest != trailer) {
            throw sam::local::LocalInputError(
                "published checkpoint SHA-256 is invalid");
          }
          std::array<std::uint8_t, 20> prefix{};
          ReadPublished(io, 0, prefix.data(), prefix.size());
          coordinator_header_bytes = ReadLittleU64(prefix.data() + 12);
          if (coordinator_header_bytes < prefix.size() ||
              coordinator_header_bytes > pre_trailer ||
              coordinator_header_bytes > kMaximumRecoveryHeaderBytes) {
            throw sam::local::LocalInputError(
                "published checkpoint header length is invalid");
          }
          header.resize(RecoverySize(coordinator_header_bytes));
          ReadPublished(io, 0, header.data(), header.size());
        });
      },
      "checkpoint recovery coordinator verification failed");

  FixedMetadataWords local_summary(6, 0);
  if (transport.logical_rank() == 0) {
    local_summary[0] = coordinator_total;
    local_summary[1] = coordinator_header_bytes;
    const auto digest_words = DigestWords(coordinator_digest);
    std::copy(digest_words.begin(), digest_words.end(),
              local_summary.begin() + 2);
  }
  const auto summary = transport.ExchangeFixedWords(
      RecoveryKey(transport, plan, 2), local_summary, local_summary.size());
  if (summary.size() != transport.logical_size() * local_summary.size()) {
    throw sam::local::LocalInputError(
        "checkpoint recovery summary exchange is invalid");
  }
  for (std::size_t rank = 1; rank < transport.logical_size(); ++rank) {
    if (std::any_of(summary.begin() +
                        static_cast<std::ptrdiff_t>(rank * local_summary.size()),
                    summary.begin() + static_cast<std::ptrdiff_t>(
                                          (rank + 1) * local_summary.size()),
                    [](std::uint64_t value) { return value != 0; })) {
      throw sam::local::LocalInputError(
          "noncoordinator checkpoint recovery summary is nonzero");
    }
  }
  const auto total_bytes = summary[0];
  const auto header_bytes = summary[1];
  const auto checkpoint_digest = WordsDigest(
      FixedMetadataWords(summary.begin() + 2, summary.begin() + 6));
  if (total_bytes < kMinimumCheckpointBytes || header_bytes < 20 ||
      header_bytes > total_bytes - kSha256Bytes ||
      header_bytes > kMaximumRecoveryHeaderBytes) {
    throw sam::local::LocalInputError(
        "checkpoint recovery coordinator summary is invalid");
  }
  if (transport.logical_rank() != 0) {
    header.resize(RecoverySize(header_bytes));
    RunRecoveryPhase(
        transport, plan, 3,
        [&] {
          WithPublishedReadback(io, [&] {
            if (io.PublishedLength() != total_bytes) {
              throw sam::local::LocalInputError(
                  "checkpoint length changed during recovery");
            }
            ReadPublished(io, 0, header.data(), header.size());
          });
        },
        "checkpoint recovery header read failed");
  } else {
    RunRecoveryPhase(transport, plan, 3, [] {},
                     "checkpoint recovery header read failed");
  }
  const auto header_digest =
      ComputeCanonicalCheckpointSha256(header.data(), header.size());
  RequireUniformWords(
      transport.ExchangeFixedWords(RecoveryKey(transport, plan, 4),
                                   DigestWords(header_digest), 4),
      DigestWords(header_digest), transport.logical_size(),
      "checkpoint recovery headers disagree");

  std::unique_ptr<DecodedRecoveryHeader> decoded;
  RunRecoveryPhase(
      transport, plan, 5,
      [&] {
        decoded.reset(new DecodedRecoveryHeader(
            CanonicalDistributedCheckpointDecoder::DecodeHeader(
                header, total_bytes - kSha256Bytes)));
      },
      "checkpoint recovery metadata is invalid");

  std::vector<LogicalTensorShard> preliminary_manifest;
  std::vector<std::size_t> required_bytes(plan.target_world_size(), 0);
  RunRecoveryPhase(
      transport, plan, 6,
      [&] {
        if (decoded->source_circuit_fingerprint !=
                plan.expected_source_circuit_fingerprint() ||
            decoded->partition_fingerprint !=
                plan.expected_partition_fingerprint() ||
            decoded->partition_generation !=
                plan.expected_partition_generation() ||
            decoded->state_generation != plan.expected_state_generation() ||
            decoded->blocks.size() != plan.expected_ordered_blocks().size()) {
          throw sam::local::LocalInputError(
              "checkpoint recovery expected identity is inconsistent");
        }
        for (std::size_t ordinal = 0; ordinal < decoded->blocks.size();
             ++ordinal) {
          const auto &actual = decoded->blocks[ordinal];
          const auto &expected = plan.expected_ordered_blocks()[ordinal];
          if (actual.block_id != expected.block_id ||
              actual.sites != expected.physical_site_ids) {
            throw sam::local::LocalInputError(
                "checkpoint recovery physical-site membership disagrees");
          }
        }
        if (require_formal_publication &&
            decoded->publication_class ==
                DistributedPublicationClass::kDiagnosticOnly) {
          throw sam::local::LocalInputError(
              "diagnostic checkpoint cannot create formal recovery authority");
        }

        preliminary_manifest.reserve(plan.shards().size());
        for (const auto &shard : plan.shards()) {
          const auto block = std::find_if(
              decoded->blocks.begin(), decoded->blocks.end(),
              [&](const RecoveryBlockMetadata &candidate) {
                return candidate.block_id == shard.block_id;
              });
          if (block == decoded->blocks.end()) {
            throw sam::local::LocalInputError(
                "checkpoint recovery shard references an unknown block");
          }
          const auto shape = BuildTensorShape(
              {block->extent[0], block->extent[1], block->extent[2]},
              DistributedScalarType::kComplex128);
          const auto range =
              BuildTensorIndexRange(shape, shard.begin, shard.extent);
          const auto logical = BuildLogicalTensorShard(
              LogicalTensorShardInput{shard.runtime_shard_id,
                                      shard.block_id,
                                      decoded->state_generation,
                                      shape,
                                      range,
                                      plan.target_process_group_id(),
                                      shard.owner_rank,
                                      0});
          preliminary_manifest.push_back(logical);
          required_bytes[shard.owner_rank] = sam::local::CheckedAdd(
              {required_bytes[shard.owner_rank],
               sam::local::CheckedMultiply(
                   {range.element_count(), sizeof(sam::Complex)})});
        }
        ValidateLogicalTensorManifest(preliminary_manifest,
                                      plan.target_world_size(),
                                      decoded->state_generation);
        std::size_t bond_bytes = 0;
        for (const auto &bond : decoded->bonds) {
          bond_bytes = sam::local::CheckedAdd(
              {bond_bytes, sam::local::CheckedMultiply(
                               {bond.singular_values.size(), sizeof(double)})});
        }
        for (std::size_t rank = 0; rank < plan.target_world_size(); ++rank) {
          required_bytes[rank] =
              sam::local::CheckedAdd({required_bytes[rank], bond_bytes});
          if (required_bytes[rank] >
              plan.per_rank_resident_byte_limits()[rank]) {
            throw sam::local::ResourceLimit(
                "checkpoint recovery exceeds a target rank resident limit");
          }
        }
        if (required_bytes[transport.logical_rank()] >
            ledger->available_headroom().available_resident_bytes) {
          throw sam::local::ResourceLimit(
              "checkpoint recovery exceeds local resident headroom");
        }
      },
      "checkpoint recovery placement validation failed");

  std::vector<LocalTensorShardInput> local_payloads;
  std::vector<std::uint64_t> local_checksums(plan.shards().size(), 0);
  RunRecoveryPhase(
      transport, plan, 7,
      [&] {
        WithPublishedReadback(io, [&] {
          if (io.PublishedLength() != total_bytes) {
            throw sam::local::LocalInputError(
                "checkpoint length changed before payload recovery");
          }
          for (std::size_t shard_ordinal = 0;
               shard_ordinal < plan.shards().size(); ++shard_ordinal) {
            const auto &shard = plan.shards()[shard_ordinal];
            if (shard.owner_rank != transport.logical_rank()) continue;
            const auto block = std::find_if(
                decoded->blocks.begin(), decoded->blocks.end(),
                [&](const RecoveryBlockMetadata &candidate) {
                  return candidate.block_id == shard.block_id;
                });
            const auto element_count = sam::local::CheckedMultiply(
                {shard.extent[0], shard.extent[1], shard.extent[2]});
            std::vector<sam::Complex> payload(element_count);
            std::size_t local_cursor = 0;
            const auto row_bytes = sam::local::CheckedMultiply(
                {shard.extent[2], sizeof(sam::Complex)});
            std::vector<std::uint8_t> tile(
                std::min(row_bytes, plan.io_tile_bytes()));
            for (std::size_t first = 0; first < shard.extent[0]; ++first) {
              for (std::size_t second = 0; second < shard.extent[1]; ++second) {
                const auto global_first = shard.begin[0] + first;
                const auto global_second = shard.begin[1] + second;
                const auto global_element = sam::local::CheckedAdd(
                    {sam::local::CheckedMultiply(
                         {sam::local::CheckedAdd(
                              {sam::local::CheckedMultiply(
                                   {global_first, block->extent[1]}),
                               global_second}),
                          block->extent[2]}),
                     shard.begin[2]});
                if (global_element >
                    std::numeric_limits<std::uint64_t>::max() / 16U) {
                  throw sam::local::ResourceLimit(
                      "checkpoint recovery row offset overflows");
                }
                auto file_offset = RecoveryAdd(
                    block->payload_offset,
                    static_cast<std::uint64_t>(global_element) * 16U);
                std::size_t remaining = row_bytes;
                while (remaining != 0) {
                  const auto count = std::min(remaining, tile.size());
                  ReadPublished(io, file_offset, tile.data(), count);
                  for (std::size_t byte = 0; byte < count; byte += 16) {
                    const auto real = RecoveryDouble(
                        ReadLittleU64(tile.data() + byte));
                    const auto imaginary = RecoveryDouble(
                        ReadLittleU64(tile.data() + byte + 8));
                    if (!std::isfinite(real) || !std::isfinite(imaginary)) {
                      throw sam::local::NumericalFailure(
                          "checkpoint recovery payload is nonfinite");
                    }
                    payload[local_cursor++] = {real, imaginary};
                  }
                  file_offset += count;
                  remaining -= count;
                }
              }
            }
            if (local_cursor != payload.size()) {
              throw sam::local::InternalFault(
                  "checkpoint recovery local payload length is inconsistent");
            }
            local_checksums[shard_ordinal] =
                ComputeComplex128Checksum(payload);
            local_payloads.push_back(
                {shard.runtime_shard_id, std::move(payload)});
          }
        });
      },
      "checkpoint recovery payload read failed");

  RunRecoveryPhase(
      transport, plan, 8,
      [&] {
        if (transport.logical_rank() != 0) return;
        WithPublishedReadback(io, [&] {
          if (io.PublishedLength() != total_bytes) {
            throw sam::local::LocalInputError(
                "checkpoint length changed after payload recovery");
          }
          const auto verified = ComputeCanonicalCheckpointSha256Streaming(
              total_bytes - kSha256Bytes, plan.io_tile_bytes(),
              [&](std::uint64_t offset, std::uint8_t *data,
                  std::size_t size) {
                ReadPublished(io, offset, data, size);
              });
          if (verified != checkpoint_digest) {
            throw sam::local::LocalInputError(
                "checkpoint changed during payload recovery");
          }
        });
      },
      "checkpoint recovery post-read verification failed");

  std::vector<std::uint64_t> checksums(plan.shards().size(), 0);
  for (std::size_t ordinal = 0; ordinal < plan.shards().size(); ++ordinal) {
    const auto owner = plan.shards()[ordinal].owner_rank;
    const auto gathered = transport.ExchangeFixedWords(
        RecoveryKey(transport, plan, 100 + ordinal),
        {transport.logical_rank() == owner ? local_checksums[ordinal] : 0}, 1);
    if (gathered.size() != plan.target_world_size()) {
      throw sam::local::LocalInputError(
          "checkpoint recovery checksum exchange is invalid");
    }
    for (std::size_t rank = 0; rank < gathered.size(); ++rank) {
      if (rank != owner && gathered[rank] != 0) {
        throw sam::local::LocalInputError(
            "checkpoint recovery checksum has multiple owners");
      }
    }
    checksums[ordinal] = gathered[owner];
  }

  std::vector<LogicalTensorShard> manifest;
  manifest.reserve(plan.shards().size());
  for (std::size_t ordinal = 0; ordinal < plan.shards().size(); ++ordinal) {
    const auto &shard = plan.shards()[ordinal];
    const auto block = std::find_if(
        decoded->blocks.begin(), decoded->blocks.end(),
        [&](const RecoveryBlockMetadata &candidate) {
          return candidate.block_id == shard.block_id;
        });
    const auto shape = BuildTensorShape(
        {block->extent[0], block->extent[1], block->extent[2]},
        DistributedScalarType::kComplex128);
    const auto logical = BuildLogicalTensorShard(LogicalTensorShardInput{
        shard.runtime_shard_id,
        shard.block_id,
        decoded->state_generation,
        shape,
        BuildTensorIndexRange(shape, shard.begin, shard.extent),
        plan.target_process_group_id(),
        shard.owner_rank,
        checksums[ordinal]});
    manifest.push_back(logical);
  }

  std::unique_ptr<DistributedBlockMps> state_holder;
  RunRecoveryPhase(
      transport, plan, 200,
      [&] {
        state_holder.reset(new DistributedBlockMps(
            DistributedBlockMps::CreateFormal(
                DistributedPartitionIdentityInput{
                    decoded->partition_fingerprint,
                    decoded->partition_generation,
                    decoded->source_circuit_fingerprint,
                    plan.expected_ordered_blocks()},
                decoded->state_generation, transport.logical_rank(),
                plan.target_world_size(), std::move(manifest),
                std::move(local_payloads), std::move(decoded->bonds),
                ledger)));
      },
      "checkpoint recovery state construction failed");
  auto state = std::move(*state_holder);
  std::uint64_t snapshot_fingerprint = 0;
  {
    auto snapshot = BindCommittedGenerationSnapshot(state, transport);
    snapshot_fingerprint = snapshot.canonical_identity_fingerprint();
  }
  RunRecoveryPhase(transport, plan, 201, [] {},
                   "checkpoint recovery final agreement failed");
  auto norm = CanonicalDistributedCheckpointDecoder::MakeVerifiedNorm(
      decoded->state_generation, snapshot_fingerprint,
      decoded->norm_arithmetic_fingerprint, decoded->norm2,
      decoded->imaginary_residual);
  std::optional<DurableGenerationAnchor> anchor;
  std::optional<DurableDiagnosticArtifact> diagnostic;
  if (decoded->publication_class ==
      DistributedPublicationClass::kDiagnosticOnly) {
    diagnostic = DurableDiagnosticArtifact(decoded->state_generation,
                                            checkpoint_digest);
  } else {
    anchor = DurableGenerationAnchor(decoded->state_generation,
                                     snapshot_fingerprint,
                                     checkpoint_digest);
  }
  return {std::move(state), std::move(anchor), std::move(diagnostic),
          std::move(decoded->journal), std::move(norm)};
}

}  // namespace sam::distributed

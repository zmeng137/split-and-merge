#include "distributed/distributed_checkpoint_v2.h"
#include "distributed/checkpoint_write_tiles.h"
#include "distributed/checkpoint_recovery_sha256.h"
#include "distributed/checkpoint_chunk_integrity.h"
#include "distributed/checkpoint_integrity_batch.h"
#include "benchmark/live_probe.h"

#include "benchmark/performance_profile.h"
#include "local/local_errors.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

namespace sam::distributed {

std::size_t CheckpointV2MetadataWorkspaceBytes(const std::size_t index_bytes) {
  constexpr auto fixed = sizeof(CanonicalDistributedCheckpointV2Header);
  if (index_bytes > (std::numeric_limits<std::size_t>::max() - fixed) / 4)
    throw sam::local::ResourceLimit("checkpoint-v2 metadata workspace size overflows");
  return fixed + 4 * index_bytes;
}

std::size_t CheckpointV2MaximumIndexBytesForMetadataBudget(
    const std::size_t metadata_budget_bytes) noexcept {
  constexpr auto fixed = sizeof(CanonicalDistributedCheckpointV2Header);
  return metadata_budget_bytes <= fixed ? 0 : (metadata_budget_bytes - fixed) / 4;
}

#if defined(SAM_CHECKPOINT_V2_TEST_HOOKS)
namespace {
thread_local std::size_t checkpoint_v2_chunk_lookup_work = 0;
}

void ResetCheckpointV2ChunkLookupWorkForTesting() noexcept {
  checkpoint_v2_chunk_lookup_work = 0;
}

std::size_t CheckpointV2ChunkLookupWorkForTesting() noexcept {
  return checkpoint_v2_chunk_lookup_work;
}
#endif

namespace {

constexpr std::size_t kPrefixBytes = 8 + 4 + 8 + 8;
constexpr std::size_t kDigestBytes = 32;
constexpr std::size_t kTrailerBytes = 2 * kDigestBytes;
constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

void Require(bool condition, const char *message) {
  if (!condition) throw sam::local::LocalInputError(message);
}

template <typename Operation>
void RunProfiledCheckpointRegion(
    sam::benchmark::PerformanceProfileRecorder *profile,
    const sam::benchmark::PerformanceRegion region,
    const std::size_t outbound_bytes, const std::size_t inbound_bytes,
    Operation &&operation) {
  if (profile == nullptr) {
    operation();
    return;
  }
  const auto begin = profile->Now();
  sam::benchmark::ScopedExclusiveActivity exclusive(
      profile, sam::benchmark::ExclusiveActivityCategory::kCheckpointIo,
      sam::benchmark::ProfileSourceSite::kDistributedCheckpoint);
  try {
    operation();
  } catch (...) {
    profile->RecordRegionBytes(region, begin, profile->Now(), outbound_bytes,
                               inbound_bytes);
    throw;
  }
  profile->RecordRegionBytes(region, begin, profile->Now(), outbound_bytes,
                             inbound_bytes);
}

template <typename Operation>
void RunProfiledCheckpointWriteRegion(
    sam::benchmark::PerformanceProfileRecorder *profile,
    const sam::benchmark::PerformanceRegion region, Operation &&operation) {
  const auto begin = profile == nullptr ? 0 : profile->Now();
  sam::benchmark::ScopedExclusiveActivity exclusive(
      profile, sam::benchmark::ExclusiveActivityCategory::kCheckpointIo,
      sam::benchmark::ProfileSourceSite::kDistributedCheckpoint);
  std::size_t outbound_bytes = 0;
  try {
    outbound_bytes = operation();
  } catch (...) {
    if (profile != nullptr) {
      profile->RecordRegionBytes(region, begin, profile->Now(), 0, 0);
    }
    throw;
  }
  if (profile != nullptr) {
    profile->RecordRegionBytes(region, begin, profile->Now(), outbound_bytes,
                               0);
  }
}

std::uint64_t ToU64(std::size_t value) {
  Require(value <= std::numeric_limits<std::uint64_t>::max(),
          "checkpoint-v2 size is not representable");
  return static_cast<std::uint64_t>(value);
}

std::size_t ToSize(std::uint64_t value) {
  Require(value <= std::numeric_limits<std::size_t>::max(),
          "checkpoint-v2 size exceeds this platform");
  return static_cast<std::size_t>(value);
}

std::uint64_t CheckedAdd(std::uint64_t left, std::uint64_t right) {
  Require(right <= std::numeric_limits<std::uint64_t>::max() - left,
          "checkpoint-v2 offset overflows");
  return left + right;
}

std::uint64_t CheckedMultiply(std::uint64_t left, std::uint64_t right) {
  Require(left == 0 || right <= std::numeric_limits<std::uint64_t>::max() / left,
          "checkpoint-v2 byte count overflows");
  return left * right;
}

std::uint64_t DoubleBits(double value) noexcept {
  std::uint64_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

double BitsDouble(std::uint64_t bits) noexcept {
  double value = 0.0;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

class Writer final {
 public:
  void Reserve(std::size_t bytes) { bytes_.reserve(bytes); }
  void U8(std::uint8_t value) { bytes_.push_back(value); }
  void U32(std::uint32_t value) {
    for (unsigned shift = 0; shift != 32; shift += 8) {
      U8(static_cast<std::uint8_t>((value >> shift) & 0xffU));
    }
  }
  void U64(std::uint64_t value) {
    for (unsigned shift = 0; shift != 64; shift += 8) {
      U8(static_cast<std::uint8_t>((value >> shift) & 0xffU));
    }
  }
  void String(const std::string &value) {
    U64(ToU64(value.size()));
    bytes_.insert(bytes_.end(), value.begin(), value.end());
  }
  void Raw(const std::uint8_t *begin, std::size_t count) {
    bytes_.insert(bytes_.end(), begin, begin + count);
  }
  void Digest(const std::array<std::uint8_t, 32> &digest) {
    Raw(digest.data(), digest.size());
  }
  const std::vector<std::uint8_t> &bytes() const noexcept { return bytes_; }
  std::vector<std::uint8_t> Take() { return std::move(bytes_); }

 private:
  std::vector<std::uint8_t> bytes_;
};

class Reader final {
 public:
  Reader(const std::uint8_t *data, std::size_t size) : data_(data), size_(size) {}

  std::uint8_t U8() {
    Need(1);
    return data_[offset_++];
  }
  std::uint32_t U32() {
    std::uint32_t value = 0;
    for (unsigned shift = 0; shift != 32; shift += 8) {
      value |= static_cast<std::uint32_t>(U8()) << shift;
    }
    return value;
  }
  std::uint64_t U64() {
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift != 64; shift += 8) {
      value |= static_cast<std::uint64_t>(U8()) << shift;
    }
    return value;
  }
  std::string String() {
    const auto count = ToSize(U64());
    Need(count);
    std::string value(reinterpret_cast<const char *>(data_ + offset_), count);
    offset_ += count;
    return value;
  }
  std::size_t offset() const noexcept { return offset_; }
  bool done() const noexcept { return offset_ == size_; }
  std::size_t remaining() const noexcept { return size_ - offset_; }

 private:
  void Need(std::size_t count) const {
    Require(offset_ <= size_ && count <= size_ - offset_,
            "checkpoint-v2 record is truncated");
  }
  const std::uint8_t *data_;
  std::size_t size_;
  std::size_t offset_ = 0;
};

std::uint64_t FnvBytes(const std::uint8_t *data, std::size_t count) noexcept {
  auto hash = kFnvOffset;
  for (std::size_t index = 0; index < count; ++index) {
    hash ^= data[index];
    hash *= kFnvPrime;
  }
  return hash;
}

std::uint32_t RotateRight(std::uint32_t value, unsigned amount) noexcept {
  return (value >> amount) | (value << (32U - amount));
}

class Sha256 final {
 public:
  void Update(const std::uint8_t *data, std::size_t size) noexcept {
    total_bytes_ += size;
    while (size != 0) {
      const auto copied = std::min(size, block_.size() - block_size_);
      std::memcpy(block_.data() + block_size_, data, copied);
      block_size_ += copied;
      data += copied;
      size -= copied;
      if (block_size_ == block_.size()) {
        Transform(block_.data());
        block_size_ = 0;
      }
    }
  }

  std::array<std::uint8_t, 32> Final() noexcept {
    const std::uint64_t bit_count = total_bytes_ * 8U;
    block_[block_size_++] = 0x80;
    if (block_size_ > 56) {
      std::fill(block_.begin() + static_cast<std::ptrdiff_t>(block_size_),
                block_.end(), 0);
      Transform(block_.data());
      block_size_ = 0;
    }
    std::fill(block_.begin() + static_cast<std::ptrdiff_t>(block_size_),
              block_.begin() + 56, 0);
    for (unsigned byte = 0; byte < 8; ++byte) {
      block_[63 - byte] =
          static_cast<std::uint8_t>(bit_count >> (8U * byte));
    }
    Transform(block_.data());
    std::array<std::uint8_t, 32> result{};
    for (std::size_t index = 0; index < state_.size(); ++index) {
      result[4 * index] = static_cast<std::uint8_t>(state_[index] >> 24U);
      result[4 * index + 1] =
          static_cast<std::uint8_t>(state_[index] >> 16U);
      result[4 * index + 2] =
          static_cast<std::uint8_t>(state_[index] >> 8U);
      result[4 * index + 3] = static_cast<std::uint8_t>(state_[index]);
    }
    return result;
  }

 private:
  void Transform(const std::uint8_t *block) noexcept {
    static constexpr std::array<std::uint32_t, 64> constants{
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
        0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
        0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
        0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
        0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
        0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
        0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
        0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
        0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
        0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
        0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
        0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
        0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};
    std::array<std::uint32_t, 64> words{};
    for (std::size_t index = 0; index < 16; ++index) {
      words[index] =
          (static_cast<std::uint32_t>(block[4 * index]) << 24U) |
          (static_cast<std::uint32_t>(block[4 * index + 1]) << 16U) |
          (static_cast<std::uint32_t>(block[4 * index + 2]) << 8U) |
          static_cast<std::uint32_t>(block[4 * index + 3]);
    }
    for (std::size_t index = 16; index < words.size(); ++index) {
      const auto x = words[index - 15];
      const auto y = words[index - 2];
      const auto sigma0 = RotateRight(x, 7) ^ RotateRight(x, 18) ^ (x >> 3U);
      const auto sigma1 = RotateRight(y, 17) ^ RotateRight(y, 19) ^ (y >> 10U);
      words[index] = words[index - 16] + sigma0 + words[index - 7] + sigma1;
    }
    auto a = state_[0];
    auto b = state_[1];
    auto c = state_[2];
    auto d = state_[3];
    auto e = state_[4];
    auto f = state_[5];
    auto g = state_[6];
    auto h = state_[7];
    for (std::size_t index = 0; index < words.size(); ++index) {
      const auto sum1 =
          RotateRight(e, 6) ^ RotateRight(e, 11) ^ RotateRight(e, 25);
      const auto choose = (e & f) ^ ((~e) & g);
      const auto temporary1 =
          h + sum1 + choose + constants[index] + words[index];
      const auto sum0 =
          RotateRight(a, 2) ^ RotateRight(a, 13) ^ RotateRight(a, 22);
      const auto majority = (a & b) ^ (a & c) ^ (b & c);
      const auto temporary2 = sum0 + majority;
      h = g;
      g = f;
      f = e;
      e = d + temporary1;
      d = c;
      c = b;
      b = a;
      a = temporary1 + temporary2;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
  }

  std::array<std::uint32_t, 8> state_{
      0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
      0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
  std::array<std::uint8_t, 64> block_{};
  std::size_t block_size_ = 0;
  std::uint64_t total_bytes_ = 0;
};

std::array<std::uint8_t, 32> Sha256Digest(const std::uint8_t *data,
                                          std::size_t size) noexcept {
  Sha256 hash;
  hash.Update(data, size);
  return hash.Final();
}

void WriteNorm(Writer *writer, const NormEvidence &evidence) {
  std::visit(
      [writer](const auto &value) {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, NotEvaluatedForGeneration>) {
          writer->U8(0);
          writer->U64(value.generation);
        } else if constexpr (std::is_same_v<T, VerifiedNormEvidence>) {
          writer->U8(1);
          writer->U64(value.generation);
          writer->U64(value.snapshot_fingerprint);
          writer->U64(value.arithmetic_fingerprint);
          writer->U64(DoubleBits(value.norm2));
          writer->U64(DoubleBits(value.imaginary_residual));
        } else {
          writer->U8(2);
          writer->U64(value.source_generation);
          writer->U64(value.normalized_generation);
          writer->U64(DoubleBits(value.measured_pre_normalization_norm2));
          writer->U64(DoubleBits(value.scale));
          writer->U64(ToU64(value.anchor_block_id));
          writer->U64(value.normalization_fingerprint);
        }
      },
      evidence);
}

NormEvidence ReadNorm(Reader *reader) {
  switch (reader->U8()) {
    case 0:
      return NotEvaluatedForGeneration{reader->U64()};
    case 1:
      return VerifiedNormEvidence{reader->U64(), reader->U64(), reader->U64(),
                                  BitsDouble(reader->U64()),
                                  BitsDouble(reader->U64())};
    case 2:
      return DerivedNormalizedEvidence{
          reader->U64(), reader->U64(), BitsDouble(reader->U64()),
          BitsDouble(reader->U64()), ToSize(reader->U64()), reader->U64()};
    default:
      throw sam::local::LocalInputError(
          "checkpoint-v2 norm evidence tag is invalid");
  }
}

void WriteNormalization(Writer *writer, const NormalizationRecord &record) {
  std::visit(
      [writer](const auto &value) {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, NotNormalizedForGeneration>) {
          writer->U8(0);
          writer->U64(value.generation);
        } else {
          writer->U8(1);
          writer->U64(value.source_generation);
          writer->U64(value.normalized_generation);
          writer->U64(DoubleBits(value.measured_pre_normalization_norm2));
          writer->U64(DoubleBits(value.scale));
          writer->U64(ToU64(value.anchor_block_id));
          writer->U64(value.normalization_fingerprint);
        }
      },
      record);
}

NormalizationRecord ReadNormalization(Reader *reader) {
  switch (reader->U8()) {
    case 0:
      return NotNormalizedForGeneration{reader->U64()};
    case 1:
      return AppliedNormalizationRecord{
          reader->U64(), reader->U64(), BitsDouble(reader->U64()),
          BitsDouble(reader->U64()), ToSize(reader->U64()), reader->U64()};
    default:
      throw sam::local::LocalInputError(
          "checkpoint-v2 normalization tag is invalid");
  }
}

void WriteWarning(Writer *writer, const ToleranceWarningAnchor &warning) {
  std::visit(
      [writer](const auto &value) {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, NoToleranceWarningAnchor>) {
          writer->U8(0);
        } else {
          writer->U8(1);
          writer->U64(ToU64(value.rollback_layer_ordinal));
          writer->U64(ToU64(value.first_warning_layer_ordinal));
          writer->U64(value.first_warning_evidence_fingerprint);
        }
      },
      warning);
}

ToleranceWarningAnchor ReadWarning(Reader *reader) {
  switch (reader->U8()) {
    case 0:
      return NoToleranceWarningAnchor{};
    case 1:
      return ToleranceWarningAnchorRecord{
          ToSize(reader->U64()), ToSize(reader->U64()), reader->U64()};
    default:
      throw sam::local::LocalInputError(
          "checkpoint-v2 warning anchor tag is invalid");
  }
}

std::size_t FixedEncodedIndexBytes(const CircuitLayerIdentityRecord& identity,
    const NormEvidence& norm,const NormalizationRecord& normalization,
    const ToleranceWarningAnchor& warning) {
  // Sixteen fixed U64 fields include the string length and vector counts.
  auto bytes=CheckedAdd(16*8,ToU64(identity.source_circuit_fingerprint.size()));
  bytes=CheckedAdd(bytes,norm.index()==0?9:(norm.index()==1?41:49));
  bytes=CheckedAdd(bytes,normalization.index()==0?9:49);
  return ToSize(CheckedAdd(bytes,warning.index()==0?1:25));
}

std::size_t EncodedIndexBytes(const CanonicalDistributedCheckpointV2Header& h) {
  auto bytes=ToU64(FixedEncodedIndexBytes(h.identity,h.norm_evidence,h.normalization,h.warning_anchor));
  for(const auto& b:h.logical_blocks)
    bytes=CheckedAdd(bytes,CheckedAdd(40,CheckedMultiply(ToU64(b.physical_site_ids.size()),8)));
  bytes=CheckedAdd(bytes,CheckedMultiply(ToU64(h.logical_chunks.size()),48));
  bytes=CheckedAdd(bytes,CheckedMultiply(ToU64(h.schmidt_bonds.size()),48));
  return ToSize(CheckedAdd(bytes,CheckedMultiply(ToU64(h.truncation_journal.size()),50)));
}

std::vector<std::uint8_t> EncodeIndex(
    const CanonicalDistributedCheckpointV2Header &header) {
  Writer writer;
  writer.Reserve(EncodedIndexBytes(header));
  writer.U64(header.identity.circuit_fingerprint);
  writer.String(header.identity.source_circuit_fingerprint);
  writer.U64(ToU64(header.identity.completed_layer_count));
  writer.U64(header.identity.final_layer_fingerprint);
  writer.U64(header.identity.runner_configuration_fingerprint);
  writer.U64(header.generation);
  writer.U64(header.partition_generation);
  writer.U64(ToU64(header.logical_blocks.size()));
  for (const auto &block : header.logical_blocks) {
    writer.U64(ToU64(block.block_id));
    writer.U64(ToU64(block.physical_site_ids.size()));
    for (const auto site : block.physical_site_ids) writer.U64(ToU64(site));
    for (const auto extent : block.extents) writer.U64(ToU64(extent));
  }
  writer.U64(ToU64(header.logical_chunks.size()));
  for (const auto &chunk : header.logical_chunks) {
    writer.U64(ToU64(chunk.block_id));
    writer.U64(chunk.logical_begin);
    writer.U64(chunk.logical_count);
    writer.U64(chunk.payload_offset);
    writer.U64(chunk.payload_bytes);
    writer.U64(chunk.payload_checksum);
  }
  writer.U64(ToU64(header.schmidt_bonds.size()));
  for (const auto &bond : header.schmidt_bonds) {
    writer.U64(ToU64(bond.left_block_id));
    writer.U64(ToU64(bond.right_block_id));
    writer.U64(ToU64(bond.bond_dimension));
    writer.U64(ToU64(bond.spectrum_count));
    writer.U64(bond.payload_offset);
    writer.U64(bond.spectrum_checksum);
  }
  writer.U64(ToU64(header.truncation_journal.size()));
  for (const auto &entry : header.truncation_journal) {
    writer.U64(ToU64(entry.layer_ordinal));
    writer.U64(ToU64(entry.occurrence_ordinal));
    writer.U64(ToU64(entry.full_rank));
    writer.U64(ToU64(entry.retained_rank));
    writer.U64(DoubleBits(entry.relative_discarded_weight));
    writer.U8(entry.tolerance_satisfied ? 1 : 0);
    writer.U8(entry.hit_rank_cap ? 1 : 0);
    writer.U64(entry.evidence_fingerprint);
  }
  writer.U64(header.provenance.layer_plan_fingerprint);
  writer.U64(header.provenance.capability_snapshot_fingerprint);
  writer.U64(header.provenance.partition_fingerprint);
  writer.U64(header.provenance.runtime_fingerprint);
  writer.U64(ToU64(header.provenance.writer_world_size));
  WriteNorm(&writer, header.norm_evidence);
  WriteNormalization(&writer, header.normalization);
  WriteWarning(&writer, header.warning_anchor);
  return writer.Take();
}

CanonicalDistributedCheckpointV2Header DecodeIndex(
    const std::uint8_t *data, std::size_t size) {
  Reader reader(data, size);
  CanonicalDistributedCheckpointV2Header header{};
  header.version = kSamDistributedCheckpointV2Version;
  header.identity.circuit_fingerprint = reader.U64();
  header.identity.source_circuit_fingerprint = reader.String();
  header.identity.completed_layer_count = ToSize(reader.U64());
  header.identity.final_layer_fingerprint = reader.U64();
  header.identity.runner_configuration_fingerprint = reader.U64();
  header.generation = reader.U64();
  header.partition_generation = reader.U64();
  const auto block_count = ToSize(reader.U64());
  Require(block_count != 0 && block_count <= reader.remaining() / 48,
          "checkpoint-v2 block count is invalid");
  header.logical_blocks.reserve(block_count);
  for (std::size_t index = 0; index < block_count; ++index) {
    LogicalBlockRecord block{};
    block.block_id = ToSize(reader.U64());
    const auto site_count = ToSize(reader.U64());
    Require(site_count != 0 && site_count < std::numeric_limits<std::size_t>::digits &&
                site_count <= reader.remaining() / 8,
            "checkpoint-v2 site count is invalid");
    block.physical_site_ids.reserve(site_count);
    for (std::size_t site = 0; site < site_count; ++site) {
      block.physical_site_ids.push_back(ToSize(reader.U64()));
    }
    for (auto &extent : block.extents) extent = ToSize(reader.U64());
    header.logical_blocks.push_back(std::move(block));
  }
  const auto chunk_count = ToSize(reader.U64());
  Require(chunk_count != 0 && chunk_count <= reader.remaining() / 48,
          "checkpoint-v2 chunk count is invalid");
  header.logical_chunks.reserve(chunk_count);
  for (std::size_t index = 0; index < chunk_count; ++index) {
    header.logical_chunks.push_back(LogicalChunkRecord{
        ToSize(reader.U64()), reader.U64(), reader.U64(), reader.U64(),
        reader.U64(), reader.U64()});
  }
  const auto bond_count = ToSize(reader.U64());
  Require(bond_count == block_count - 1 && bond_count <= reader.remaining() / 48,
          "checkpoint-v2 bond count is invalid");
  header.schmidt_bonds.reserve(bond_count);
  for (std::size_t index = 0; index < bond_count; ++index) {
    header.schmidt_bonds.push_back(SchmidtBondRecord{
        ToSize(reader.U64()), ToSize(reader.U64()), ToSize(reader.U64()),
        ToSize(reader.U64()), reader.U64(), reader.U64()});
  }
  const auto journal_count = ToSize(reader.U64());
  Require(journal_count <= reader.remaining() / 50,
          "checkpoint-v2 journal count is invalid");
  header.truncation_journal.reserve(journal_count);
  for (std::size_t index = 0; index < journal_count; ++index) {
    const auto layer = ToSize(reader.U64());
    const auto occurrence = ToSize(reader.U64());
    const auto full = ToSize(reader.U64());
    const auto retained = ToSize(reader.U64());
    const auto discarded = BitsDouble(reader.U64());
    const auto tolerance = reader.U8();
    const auto cap = reader.U8();
    Require(tolerance <= 1 && cap <= 1,
            "checkpoint-v2 journal flags are invalid");
    header.truncation_journal.push_back(TruncationJournalRecord{
        layer, occurrence, full, retained, discarded, tolerance != 0,
        cap != 0, reader.U64()});
  }
  header.provenance = ExecutionProvenanceRecord{
      reader.U64(), reader.U64(), reader.U64(), reader.U64(),
      ToSize(reader.U64())};
  header.norm_evidence = ReadNorm(&reader);
  header.normalization = ReadNormalization(&reader);
  header.warning_anchor = ReadWarning(&reader);
  Require(reader.done(), "checkpoint-v2 index has trailing bytes");
  return header;
}

}  // namespace

EncodedCanonicalDistributedCheckpointV2
EncodeCanonicalDistributedCheckpointV2(
    CanonicalDistributedCheckpointV2Header header,
    const std::vector<std::vector<sam::Complex>> &logical_chunk_payloads,
    const std::vector<std::vector<double>> &schmidt_bond_payloads) {
  Require(header.logical_chunks.size() == logical_chunk_payloads.size(),
          "checkpoint-v2 logical payload count is invalid");
  Require(header.schmidt_bonds.size() == schmidt_bond_payloads.size(),
          "checkpoint-v2 bond payload count is invalid");

  Writer payload;
  std::uint64_t cursor = 0;
  for (std::size_t index = 0; index < logical_chunk_payloads.size(); ++index) {
    const auto &values = logical_chunk_payloads[index];
    Require(!values.empty(), "checkpoint-v2 logical payload is empty");
    const auto begin = payload.bytes().size();
    for (const auto &value : values) {
      Require(std::isfinite(value.real()) && std::isfinite(value.imag()),
              "checkpoint-v2 logical payload is nonfinite");
      payload.U64(DoubleBits(value.real()));
      payload.U64(DoubleBits(value.imag()));
    }
    const auto count = ToU64(values.size());
    const auto bytes = CheckedMultiply(count, 16);
    auto &record = header.logical_chunks[index];
    record.logical_count = count;
    record.payload_offset = cursor;
    record.payload_bytes = bytes;
    record.payload_checksum =
        FnvBytes(payload.bytes().data() + begin, ToSize(bytes));
    cursor = CheckedAdd(cursor, bytes);
  }
  for (std::size_t index = 0; index < schmidt_bond_payloads.size(); ++index) {
    const auto &values = schmidt_bond_payloads[index];
    Require(!values.empty(), "checkpoint-v2 Schmidt payload is empty");
    const auto begin = payload.bytes().size();
    for (const auto value : values) {
      Require(std::isfinite(value) && value >= 0.0,
              "checkpoint-v2 Schmidt payload is invalid");
      payload.U64(DoubleBits(value));
    }
    const auto count = ToU64(values.size());
    const auto bytes = CheckedMultiply(count, 8);
    auto &record = header.schmidt_bonds[index];
    record.bond_dimension = ToSize(count);
    record.spectrum_count = ToSize(count);
    record.payload_offset = cursor;
    record.spectrum_checksum =
        FnvBytes(payload.bytes().data() + begin, ToSize(bytes));
    cursor = CheckedAdd(cursor, bytes);
  }

  header.checksums = CheckpointChecksumRecord{};
  const auto index = EncodeIndex(header);
  header.checksums.header_sha256 =
      Sha256Digest(index.data(), index.size());
  header.checksums.payload_sha256 = Sha256Digest(
      payload.bytes().data(), payload.bytes().size());
  ValidateCanonicalDistributedCheckpointV2Header(header);

  Writer file;
  file.Raw(kSamDistributedCheckpointV2Magic.data(),
           kSamDistributedCheckpointV2Magic.size());
  file.U32(kSamDistributedCheckpointV2Version);
  file.U64(ToU64(index.size()));
  file.U64(ToU64(payload.bytes().size()));
  file.Raw(index.data(), index.size());
  file.Raw(payload.bytes().data(), payload.bytes().size());
  file.Digest(header.checksums.header_sha256);
  file.Digest(header.checksums.payload_sha256);
  return {std::move(header), file.Take()};
}

DecodedCanonicalDistributedCheckpointV2
DecodeCanonicalDistributedCheckpointV2(
    const std::vector<std::uint8_t> &bytes) {
  Require(bytes.size() >= kPrefixBytes + kTrailerBytes,
          "checkpoint-v2 file is truncated");
  Reader prefix(bytes.data(), kPrefixBytes);
  for (const auto expected : kSamDistributedCheckpointV2Magic) {
    Require(prefix.U8() == expected, "checkpoint-v2 magic is invalid");
  }
  Require(prefix.U32() == kSamDistributedCheckpointV2Version,
          "checkpoint-v2 version is invalid");
  const auto index_size = prefix.U64();
  const auto payload_size = prefix.U64();
  auto total = CheckedAdd(ToU64(kPrefixBytes), index_size);
  total = CheckedAdd(total, payload_size);
  total = CheckedAdd(total, ToU64(kTrailerBytes));
  Require(total == bytes.size(), "checkpoint-v2 length is invalid");

  const auto index_begin = kPrefixBytes;
  const auto payload_begin = index_begin + ToSize(index_size);
  const auto trailer_begin = payload_begin + ToSize(payload_size);
  const auto index_digest = Sha256Digest(
      bytes.data() + index_begin, ToSize(index_size));
  const auto payload_digest = Sha256Digest(
      bytes.data() + payload_begin, ToSize(payload_size));
  Require(std::equal(index_digest.begin(), index_digest.end(),
                     bytes.begin() + static_cast<std::ptrdiff_t>(trailer_begin)),
          "checkpoint-v2 index checksum is invalid");
  Require(std::equal(payload_digest.begin(), payload_digest.end(),
                     bytes.begin() + static_cast<std::ptrdiff_t>(trailer_begin +
                                                                 kDigestBytes)),
          "checkpoint-v2 payload checksum is invalid");

  auto header = DecodeIndex(bytes.data() + index_begin, ToSize(index_size));
  header.checksums = {index_digest, payload_digest};
  ValidateCanonicalDistributedCheckpointV2Header(header);

  std::vector<std::vector<sam::Complex>> chunks;
  chunks.reserve(header.logical_chunks.size());
  for (const auto &record : header.logical_chunks) {
    Require(record.payload_offset <= payload_size &&
                record.payload_bytes <= payload_size - record.payload_offset,
            "checkpoint-v2 logical payload range is invalid");
    const auto *data = bytes.data() + payload_begin +
                       ToSize(record.payload_offset);
    Require(FnvBytes(data, ToSize(record.payload_bytes)) ==
                record.payload_checksum,
            "checkpoint-v2 logical payload checksum is invalid");
    Reader reader(data, ToSize(record.payload_bytes));
    std::vector<sam::Complex> values;
    values.reserve(ToSize(record.logical_count));
    for (std::uint64_t index = 0; index < record.logical_count; ++index) {
      const auto real = BitsDouble(reader.U64());
      const auto imaginary = BitsDouble(reader.U64());
      Require(std::isfinite(real) && std::isfinite(imaginary),
              "checkpoint-v2 logical payload is nonfinite");
      values.emplace_back(real, imaginary);
    }
    Require(reader.done(), "checkpoint-v2 logical payload length is invalid");
    chunks.push_back(std::move(values));
  }

  std::vector<std::vector<double>> bonds;
  bonds.reserve(header.schmidt_bonds.size());
  for (const auto &record : header.schmidt_bonds) {
    const auto bytes_count = CheckedMultiply(record.spectrum_count, 8);
    Require(record.payload_offset <= payload_size &&
                bytes_count <= payload_size - record.payload_offset,
            "checkpoint-v2 Schmidt payload range is invalid");
    const auto *data = bytes.data() + payload_begin +
                       ToSize(record.payload_offset);
    Require(FnvBytes(data, ToSize(bytes_count)) == record.spectrum_checksum,
            "checkpoint-v2 Schmidt checksum is invalid");
    Reader reader(data, ToSize(bytes_count));
    std::vector<double> values;
    values.reserve(record.spectrum_count);
    for (std::size_t index = 0; index < record.spectrum_count; ++index) {
      const auto value = BitsDouble(reader.U64());
      Require(std::isfinite(value) && value >= 0.0,
              "checkpoint-v2 Schmidt payload is invalid");
      values.push_back(value);
    }
    bonds.push_back(std::move(values));
  }
  return {std::move(header), std::move(chunks), std::move(bonds)};
}

namespace {

constexpr std::uint64_t kCheckpointV2PublicationEvent =
    0x53414d4450433250ULL;
constexpr std::uint64_t kV2PublicationPlanningPhase = 0;
constexpr std::uint64_t kV2PublicationIdentityPreparationPhase = 1;
constexpr std::uint64_t kV2PublicationIdentityExchangePhase = 2;
constexpr std::uint64_t kV2PublicationIdentityCompletionPhase = 3;
constexpr std::uint64_t kV2PublicationTemporaryCreationPhase = 100;
constexpr std::uint64_t kV2PublicationPayloadOpenPhase = 101;
constexpr std::uint64_t kV2PublicationPayloadWritePhase = 102;
constexpr std::uint64_t kV2PublicationPayloadSyncPhase = 103;
constexpr std::uint64_t kV2PublicationChecksumReadbackPhase = 104;
constexpr std::uint64_t kV2PublicationChecksumPreparationPhase = 105;
constexpr std::uint64_t kV2PublicationChecksumExchangePhase = 106;
constexpr std::uint64_t kV2PublicationChecksumCompletionPhase = 107;
constexpr std::uint64_t kV2PublicationFinalIndexWritePhase = 108;
constexpr std::uint64_t kV2PublicationFinalVerificationPhase = 109;
constexpr std::uint64_t kV2PublicationPublishPhase = 110;
constexpr std::uint64_t kV2PublicationDirectorySyncPhase = 111;
constexpr std::uint64_t kV2PublicationFinalAgreementPhase = 112;

using V2WriteFragment = detail::CheckpointWriteFragment;

struct V2PublicationPlan final {
  CanonicalDistributedCheckpointV2Header header;
  std::vector<std::uint8_t> provisional_prefix_and_index;
  std::vector<V2WriteFragment> local_fragments;
  std::vector<std::uint8_t> bond_payload;
  std::uint64_t payload_base;
  std::uint64_t payload_bytes;
  std::uint64_t total_bytes;
  std::uint64_t fingerprint;
};

struct LogicalChunkRange final {
  std::size_t begin;
  std::size_t count;
  std::uint64_t logical_count;
};

struct V2MetadataAdmission final {
  std::size_t blocks=0,chunks=0,fragments=0,bond_bytes=0,workspace_bytes=0;
};

// Arithmetic only: reject before allocating a chunk index or fragment vector.
V2MetadataAdmission PlanV2MetadataAdmission(const CommittedGenerationSnapshot& snapshot,
    const DistributedCheckpointV2PublicationInput& input) {
  const auto& state=snapshot.state();
  Require(state.formal_bound()&&state.partition_identity(),"checkpoint-v2 metadata needs a formal state");
  V2MetadataAdmission result;const auto& blocks=state.partition_identity()->ordered_blocks();
  result.blocks=blocks.size();std::uint64_t sites=0,chunks=0,fragments=0,bond_bytes=0;
  for(const auto& block:blocks){
    sites=CheckedAdd(sites,ToU64(block.physical_site_ids.size()));
    const auto found=std::find_if(state.manifest().begin(),state.manifest().end(),
        [&](const LogicalTensorShard& shard){return shard.block_id()==block.block_id;});
    Require(found!=state.manifest().end()&&found->global_shape().rank()==3,
            "checkpoint-v2 metadata block shape missing");
    const auto& shape=found->global_shape().extents();
    const auto elements=CheckedMultiply(CheckedMultiply(ToU64(shape[0]),ToU64(shape[1])),ToU64(shape[2]));
    chunks=CheckedAdd(chunks,elements/kSamDistributedCheckpointV2ChunkElements+
        (elements%kSamDistributedCheckpointV2ChunkElements!=0));
  }
  for(const auto& shard:state.local_shards()){
    const auto& extent=shard.logical().logical_range().extent();
    Require(extent.size()==3&&extent[2],"checkpoint-v2 metadata shard shape invalid");
    const auto width=ToU64(extent[2]);
    // A row can begin anywhere inside a logical chunk. Width one is exact.
    const auto tail=width-1;
    const auto per_row=CheckedAdd(1,tail/kSamDistributedCheckpointV2ChunkElements+
        (tail%kSamDistributedCheckpointV2ChunkElements!=0));
    fragments=CheckedAdd(fragments,CheckedMultiply(CheckedMultiply(ToU64(extent[0]),ToU64(extent[1])),per_row));
  }
  for(const auto& bond:state.bonds())bond_bytes=CheckedAdd(bond_bytes,CheckedMultiply(ToU64(bond.singular_values().size()),8));
  auto index=ToU64(FixedEncodedIndexBytes(input.identity,input.norm_evidence,input.normalization,input.warning_anchor));
  index=CheckedAdd(index,CheckedAdd(CheckedMultiply(ToU64(blocks.size()),40),CheckedMultiply(sites,8)));
  index=CheckedAdd(index,CheckedMultiply(chunks,48));
  index=CheckedAdd(index,CheckedMultiply(ToU64(state.bonds().size()),48));
  index=CheckedAdd(index,CheckedMultiply(ToU64(input.truncation_journal.size()),50));
  // Four exact-reserved index buffers can coexist during final checksumming.
  auto bytes=CheckedAdd(sizeof(V2PublicationPlan),CheckedAdd(CheckedMultiply(index,4),2*kPrefixBytes));
  bytes=CheckedAdd(bytes,CheckedMultiply(ToU64(blocks.size()),sizeof(LogicalBlockRecord)+sizeof(LogicalChunkRange)));
  bytes=CheckedAdd(bytes,CheckedMultiply(chunks,sizeof(LogicalChunkRecord)));
  bytes=CheckedAdd(bytes,CheckedMultiply(ToU64(state.bonds().size()),sizeof(SchmidtBondRecord)));
  bytes=CheckedAdd(bytes,CheckedMultiply(ToU64(input.truncation_journal.capacity()),sizeof(TruncationJournalRecord)));
  bytes=CheckedAdd(bytes,ToU64(input.identity.source_circuit_fingerprint.capacity()));
  // Header site lists plus the validator's geometrically grown scratch list.
  bytes=CheckedAdd(bytes,CheckedMultiply(sites,3*sizeof(std::size_t)));
  bytes=CheckedAdd(bytes,CheckedMultiply(fragments,sizeof(V2WriteFragment)));
  bytes=CheckedAdd(bytes,bond_bytes);
  bytes=CheckedAdd(bytes,CheckedMultiply(CheckedAdd(20,CheckedMultiply(ToU64(state.world_size()),12)),sizeof(std::uint64_t)));
  result.chunks=ToSize(chunks);result.fragments=ToSize(fragments);result.bond_bytes=ToSize(bond_bytes);result.workspace_bytes=ToSize(bytes);
  return result;
}

CollectiveOperationKey V2PublicationKey(
    const CollectiveTransport &transport, std::uint64_t snapshot_fingerprint,
    std::uint64_t generation, std::uint64_t phase) {
  return BuildCollectiveOperationKey(CollectiveOperationKeyInput{
      transport.process_group_fingerprint(), snapshot_fingerprint,
      kCheckpointV2PublicationEvent, phase, generation});
}

DistributedFailureCode PublicationFailureCode() noexcept {
  try {
    throw;
  } catch (const std::bad_alloc &) {
    return DistributedFailureCode::kResource;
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
void RunV2PublicationPhase(
    CollectiveTransport &transport, std::uint64_t snapshot_fingerprint,
    std::uint64_t generation, std::uint64_t phase, Operation &&operation,
    const char *message) {
  auto local = NoDistributedFailure();
  std::exception_ptr local_error;
  try {
    operation();
  } catch (...) {
    local_error = std::current_exception();
    local = BuildDistributedFailure(PublicationFailureCode(),
                                    transport.logical_rank(),
                                    kCheckpointV2PublicationEvent, phase);
  }
  const auto agreed = transport.Agree(
      V2PublicationKey(transport, snapshot_fingerprint, generation, phase),
      local);
  if (!agreed.ok()) {
    if (transport.logical_size() == 1 && local_error != nullptr) {
      std::rethrow_exception(local_error);
    }
    throw std::runtime_error(message);
  }
}

std::size_t FindBlock(const std::vector<LogicalBlockRecord> &blocks,
                      std::size_t block_id) {
  const auto found = std::find_if(
      blocks.begin(), blocks.end(),
      [block_id](const LogicalBlockRecord &block) {
        return block.block_id == block_id;
      });
  Require(found != blocks.end(), "checkpoint-v2 shard block is unknown");
  return static_cast<std::size_t>(found - blocks.begin());
}

std::vector<std::uint8_t> PrefixAndIndex(
    const CanonicalDistributedCheckpointV2Header &header,
    std::uint64_t payload_bytes) {
  const auto index = EncodeIndex(header);
  Writer writer;
  writer.Reserve(ToSize(CheckedAdd(kPrefixBytes,ToU64(index.size()))));
  writer.Raw(kSamDistributedCheckpointV2Magic.data(),
             kSamDistributedCheckpointV2Magic.size());
  writer.U32(kSamDistributedCheckpointV2Version);
  writer.U64(ToU64(index.size()));
  writer.U64(payload_bytes);
  writer.Raw(index.data(), index.size());
  return writer.Take();
}

V2PublicationPlan BuildV2PublicationPlan(
    const CommittedGenerationSnapshot &snapshot,
    DistributedCheckpointV2PublicationInput input,
    const CollectiveTransport &transport,const V2MetadataAdmission& metadata) {
  const auto &state = snapshot.state();
  Require(state.formal_bound() && state.partition_identity() != nullptr,
          "checkpoint-v2 publication requires a formal state");
  Require(snapshot.generation() == state.state_generation() &&
              input.identity.source_circuit_fingerprint ==
                  state.source_circuit_fingerprint() &&
              input.provenance.partition_fingerprint ==
                  state.partition_identity()->partition_fingerprint() &&
              input.provenance.writer_world_size == transport.logical_size() &&
              input.readback_tile_bytes != 0,
          "checkpoint-v2 publication authority is incompatible");
  Require(NormEvidenceGeneration(input.norm_evidence) == snapshot.generation(),
          "checkpoint-v2 publication norm evidence is stale");

  CanonicalDistributedCheckpointV2Header header{};
  header.version = kSamDistributedCheckpointV2Version;
  header.identity = std::move(input.identity);
  header.generation = snapshot.generation();
  header.partition_generation = state.partition_generation();
  header.truncation_journal = std::move(input.truncation_journal);
  header.provenance = std::move(input.provenance);
  header.norm_evidence = std::move(input.norm_evidence);
  header.normalization = std::move(input.normalization);
  header.warning_anchor = std::move(input.warning_anchor);
  header.logical_blocks.reserve(metadata.blocks);
  header.logical_chunks.reserve(metadata.chunks);
  header.schmidt_bonds.reserve(state.bonds().size());

  std::vector<LogicalChunkRange> block_chunk_ranges;
  block_chunk_ranges.reserve(
      state.partition_identity()->ordered_blocks().size());

  for (const auto &partition_block :
       state.partition_identity()->ordered_blocks()) {
    const auto found = std::find_if(
        state.manifest().begin(), state.manifest().end(),
        [&](const LogicalTensorShard &shard) {
          return shard.block_id() == partition_block.block_id;
        });
    Require(found != state.manifest().end() &&
                found->global_shape().rank() == 3,
            "checkpoint-v2 publication block shape is missing");
    const auto &extent = found->global_shape().extents();
    header.logical_blocks.push_back(
        {partition_block.block_id, partition_block.physical_site_ids,
         {extent[0], extent[1], extent[2]}});
    const auto element_count = CheckedMultiply(
        CheckedMultiply(ToU64(extent[0]), ToU64(extent[1])),
        ToU64(extent[2]));
    const auto chunk_begin = header.logical_chunks.size();
    for (std::uint64_t begin = 0; begin < element_count;) {
      const auto count = std::min(
          kSamDistributedCheckpointV2ChunkElements, element_count - begin);
      header.logical_chunks.push_back(
          {partition_block.block_id, begin, count, 0, 0, 0});
      begin = CheckedAdd(begin, count);
    }
    block_chunk_ranges.push_back(
        {chunk_begin, header.logical_chunks.size() - chunk_begin,
         element_count});
  }

  std::uint64_t payload_cursor = 0;
  for (auto &chunk : header.logical_chunks) {
    chunk.payload_offset = payload_cursor;
    chunk.payload_bytes = CheckedMultiply(chunk.logical_count, 16);
    payload_cursor = CheckedAdd(payload_cursor, chunk.payload_bytes);
  }
  Writer bond_writer;
  bond_writer.Reserve(metadata.bond_bytes);
  for (const auto &bond : state.bonds()) {
    const auto begin = bond_writer.bytes().size();
    for (const auto value : bond.singular_values()) {
      Require(std::isfinite(value) && value >= 0.0,
              "checkpoint-v2 publication Schmidt value is invalid");
      bond_writer.U64(DoubleBits(value));
    }
    const auto count = ToU64(bond.singular_values().size());
    const auto bytes = CheckedMultiply(count, 8);
    header.schmidt_bonds.push_back(
        {bond.left_block_id(), bond.right_block_id(), ToSize(count),
         ToSize(count), payload_cursor,
         FnvBytes(bond_writer.bytes().data() + begin, ToSize(bytes))});
    payload_cursor = CheckedAdd(payload_cursor, bytes);
  }
  header.checksums = {};
  auto provisional = PrefixAndIndex(header, payload_cursor);
  const auto payload_base = ToU64(provisional.size());
  const auto total_bytes =
      CheckedAdd(CheckedAdd(payload_base, payload_cursor), kTrailerBytes);
  Require(total_bytes <= input.native_offset_max,
          "checkpoint-v2 exceeds native offset range");

  std::vector<V2WriteFragment> fragments;
  fragments.reserve(metadata.fragments);
  for (std::size_t local_shard_ordinal = 0;
       local_shard_ordinal < state.local_shards().size();
       ++local_shard_ordinal) {
    const auto &local = state.local_shards()[local_shard_ordinal];
    const auto &logical = local.logical();
    const auto block_ordinal =
        FindBlock(header.logical_blocks, logical.block_id());
    Require(block_ordinal < block_chunk_ranges.size(),
            "checkpoint-v2 shard block chunk range is missing");
    const auto &block_chunks = block_chunk_ranges[block_ordinal];
    const auto &range = logical.logical_range();
    const auto &shape = logical.global_shape().extents();
    for (std::size_t first = 0; first < range.extent()[0]; ++first) {
      for (std::size_t second = 0; second < range.extent()[1]; ++second) {
        const auto global_first = range.begin()[0] + first;
        const auto global_second = range.begin()[1] + second;
        const auto global_element =
            (ToU64(global_first) * ToU64(shape[1]) +
             ToU64(global_second)) *
                ToU64(shape[2]) +
            ToU64(range.begin()[2]);
        const auto local_element =
            (first * range.extent()[1] + second) * range.extent()[2];
        const auto count = range.extent()[2];
        Require(local_element <= local.payload().size() &&
                    count <= local.payload().size() - local_element,
                "checkpoint-v2 local payload interval is invalid");
        std::size_t consumed = 0;
        while (consumed < count) {
          const auto current_element =
              CheckedAdd(global_element, ToU64(consumed));
          Require(current_element < block_chunks.logical_count,
                  "checkpoint-v2 shard fragment exceeds logical block");
          const auto chunk_in_block = ToSize(
              current_element / kSamDistributedCheckpointV2ChunkElements);
          Require(chunk_in_block < block_chunks.count &&
                      block_chunks.begin <= header.logical_chunks.size() &&
                      chunk_in_block <=
                          header.logical_chunks.size() - block_chunks.begin,
                  "checkpoint-v2 shard fragment has no logical chunk");
          const auto chunk_ordinal = block_chunks.begin + chunk_in_block;
          Require(chunk_ordinal < header.logical_chunks.size(),
                  "checkpoint-v2 shard fragment has no logical chunk");
          const auto chunk = header.logical_chunks.begin() + chunk_ordinal;
#if defined(SAM_CHECKPOINT_V2_TEST_HOOKS)
          ++checkpoint_v2_chunk_lookup_work;
#endif
          Require(chunk->block_id == logical.block_id() &&
                      current_element >= chunk->logical_begin &&
                      current_element < CheckedAdd(chunk->logical_begin,
                                                   chunk->logical_count),
                  "checkpoint-v2 shard fragment has no logical chunk");
          const auto available = ToSize(
              chunk->logical_count - (current_element - chunk->logical_begin));
          const auto fragment_count = std::min(count - consumed, available);
          for (std::size_t index = 0; index < fragment_count; ++index) {
            const auto value =
                local.payload()[local_element + consumed + index];
            Require(std::isfinite(value.real()) &&
                        std::isfinite(value.imag()),
                    "checkpoint-v2 publication payload is nonfinite");
          }
          fragments.push_back({
              CheckedAdd(payload_base,
                         CheckedAdd(
                             chunk->payload_offset,
                             CheckedMultiply(current_element -
                                                 chunk->logical_begin,
                                             16))),
              local_shard_ordinal, local_element + consumed,
              fragment_count});
          consumed += fragment_count;
        }
      }
    }
  }
  std::sort(fragments.begin(), fragments.end(),
            [](const auto &left, const auto &right) {
              return left.file_offset < right.file_offset;
            });
  const auto provisional_index = EncodeIndex(header);
  auto fingerprint = FnvBytes(provisional_index.data(),
                              provisional_index.size());
  fingerprint ^= snapshot.canonical_identity_fingerprint();
  fingerprint *= kFnvPrime;
  Require(fingerprint != 0, "checkpoint-v2 plan fingerprint is zero");
  return {std::move(header), std::move(provisional), std::move(fragments),
          bond_writer.Take(), payload_base, payload_cursor, total_bytes,
          fingerprint};
}

using V2EncodeCursor = detail::CheckpointWriteCursor;
using V2EncodeTile = detail::CheckpointWriteTile;

bool NextV2EncodeTile(const V2PublicationPlan &plan,
                      const std::size_t maximum_elements,
                      V2EncodeCursor *cursor, V2EncodeTile *tile) {
  return detail::NextCheckpointWriteTile(
      plan.local_fragments, maximum_elements, cursor, tile);
}

void StoreU64LittleEndian(const std::uint64_t value,
                          std::uint8_t *destination) noexcept {
  for (unsigned byte = 0; byte < 8; ++byte) {
    destination[byte] =
        static_cast<std::uint8_t>(value >> (8U * byte));
  }
}

std::size_t EncodeV2Tile(const CommittedGenerationSnapshot &snapshot,
                         const V2PublicationPlan &plan,
                         const V2EncodeTile &tile,
                         std::vector<std::uint8_t> *buffer) {
  Require(buffer != nullptr && tile.element_count != 0,
          "checkpoint-v2 encode tile is invalid");
  const auto encoded_bytes = ToSize(
      CheckedMultiply(ToU64(tile.element_count), UINT64_C(16)));
  Require(encoded_bytes <= buffer->size(),
          "checkpoint-v2 encode tile exceeds its buffer");
  auto cursor = tile.begin;
  std::size_t encoded_elements = 0;
  while (encoded_elements < tile.element_count) {
    Require(cursor.fragment_ordinal < plan.local_fragments.size(),
            "checkpoint-v2 encode fragment is missing");
    const auto &fragment = plan.local_fragments[cursor.fragment_ordinal];
    Require(fragment.local_shard_ordinal < snapshot.state().local_shards().size() &&
                cursor.fragment_element_offset < fragment.element_count,
            "checkpoint-v2 encode fragment is invalid");
    const auto &payload =
        snapshot.state().local_shards()[fragment.local_shard_ordinal].payload();
    const auto count = std::min(tile.element_count - encoded_elements,
        fragment.element_count - cursor.fragment_element_offset);
    Require(fragment.local_element_offset <= payload.size() &&
                cursor.fragment_element_offset <= payload.size() - fragment.local_element_offset,
            "checkpoint-v2 encode tile offset is invalid");
    const auto source = fragment.local_element_offset + cursor.fragment_element_offset;
    Require(count <= payload.size() - source &&
                detail::CheckpointElementOffset(fragment.file_offset,
                    cursor.fragment_element_offset) ==
                    detail::CheckpointElementOffset(tile.file_offset, encoded_elements),
            "checkpoint-v2 encode tile payload is invalid or noncontiguous");
    for (std::size_t index = 0; index < count; ++index) {
      const auto value = payload[source + index];
      Require(std::isfinite(value.real()) && std::isfinite(value.imag()),
              "checkpoint-v2 encode payload is nonfinite");
      auto *destination = buffer->data() + 16 * (encoded_elements + index);
      StoreU64LittleEndian(DoubleBits(value.real()), destination);
      StoreU64LittleEndian(DoubleBits(value.imag()), destination + 8);
    }
    encoded_elements += count;
    ++cursor.fragment_ordinal;
    cursor.fragment_element_offset = 0;
  }
  return encoded_bytes;
}

void ReadExact(DistributedCheckpointIo &io, std::uint64_t offset,
               std::uint8_t *data, std::size_t size) {
  io.ReadExactAt(offset, reinterpret_cast<std::byte *>(data), size);
}

std::uint64_t ReadFnv(DistributedCheckpointIo &io, std::uint64_t offset,
                      std::uint64_t size,
                      std::vector<std::uint8_t> *tile,
                      Sha256 *payload_sha) {
  Require(tile != nullptr && !tile->empty() && payload_sha != nullptr,
          "checkpoint-v2 checksum readback buffer is invalid");
  auto hash = kFnvOffset;
  std::uint64_t cursor = 0;
  while (cursor < size) {
    const auto count = static_cast<std::size_t>(
        std::min<std::uint64_t>(size - cursor, tile->size()));
    ReadExact(io, offset + cursor, tile->data(), count);
    payload_sha->Update(tile->data(), count);
    for (std::size_t index = 0; index < count; ++index) {
      hash ^= (*tile)[index];
      hash *= kFnvPrime;
    }
    cursor += count;
  }
  return hash;
}

std::array<std::uint8_t, 32> ReadSha(
    DistributedCheckpointIo &io, std::uint64_t offset, std::uint64_t size,
    std::size_t tile_bytes) {
  std::vector<std::uint8_t> tile(
      static_cast<std::size_t>(std::min<std::uint64_t>(size, tile_bytes)));
  Sha256 hash;
  std::uint64_t cursor = 0;
  while (cursor < size) {
    const auto count = static_cast<std::size_t>(
        std::min<std::uint64_t>(size - cursor, tile.size()));
    ReadExact(io, offset + cursor, tile.data(), count);
    hash.Update(tile.data(), count);
    cursor += count;
  }
  return hash.Final();
}

FixedMetadataWords ChecksumWords(
    const CheckpointChecksumRecord &checksums) {
  FixedMetadataWords words;
  words.reserve(8);
  const auto append = [&](const std::array<std::uint8_t, 32> &digest) {
    for (std::size_t word = 0; word < 4; ++word) {
      std::uint64_t value = 0;
      for (std::size_t byte = 0; byte < 8; ++byte) {
        value |= static_cast<std::uint64_t>(digest[word * 8 + byte])
                 << (8U * byte);
      }
      words.push_back(value);
    }
  };
  append(checksums.header_sha256);
  append(checksums.payload_sha256);
  return words;
}

CheckpointChecksumRecord WordsChecksums(const FixedMetadataWords &words) {
  Require(words.size() == 8,
          "checkpoint-v2 checksum broadcast length is invalid");
  CheckpointChecksumRecord result{};
  const auto extract = [&](std::size_t first,
                           std::array<std::uint8_t, 32> *digest) {
    for (std::size_t word = 0; word < 4; ++word) {
      for (std::size_t byte = 0; byte < 8; ++byte) {
        (*digest)[word * 8 + byte] = static_cast<std::uint8_t>(
            words[first + word] >> (8U * byte));
      }
    }
  };
  extract(0, &result.header_sha256);
  extract(4, &result.payload_sha256);
  return result;
}

}  // namespace

VerifiedDistributedCheckpointV2Receipt PublishDistributedCheckpointV2(
    const CommittedGenerationSnapshot &snapshot,
    DistributedCheckpointV2PublicationInput input,
    CollectiveTransport &transport, DistributedCheckpointIo &io,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  const auto snapshot_fingerprint = snapshot.canonical_identity_fingerprint();
  const auto generation = snapshot.generation();
  const auto readback_tile_bytes = input.readback_tile_bytes;
  const auto streaming = input.streaming;
  const auto encode_tile_bytes =
      streaming.encode_tile_bytes == 0 ? readback_tile_bytes
                                       : streaming.encode_tile_bytes;
  // Leases precede payload owners so exceptional unwinding frees owners first.
  std::optional<sam::local::MemoryReservation> metadata_reservation;
  std::optional<sam::local::MemoryReservation> streaming_reservation;
  std::unique_ptr<V2PublicationPlan> plan;
  std::array<std::vector<std::uint8_t>, 2> encode_buffers;
  std::size_t encode_slot_count = 1;
  RunV2PublicationPhase(
      transport, snapshot_fingerprint, generation,
       kV2PublicationPlanningPhase,
       [&] {
         RunProfiledCheckpointRegion(
             performance_profile,
             sam::benchmark::PerformanceRegion::kCheckpointPlanEncode, 0, 0,
             [&] {
               if (!io.SupportsExclusiveTempNoReplaceAndDirectorySync() ||
                   input.native_offset_max == 0 ||
                   input.readback_tile_bytes == 0 ||
                   encode_tile_bytes < 16 ||
                   (streaming.encode_slot_count != 1 &&
                    streaming.encode_slot_count != 2) ||
                   streaming.encode_workers > 1 ||
                   transport.logical_size() != snapshot.state().world_size() ||
                   transport.logical_rank() !=
                       snapshot.state().logical_rank()) {
                 throw sam::local::LocalInputError(
                     "checkpoint-v2 publication runtime is incompatible");
               }
               const auto metadata=PlanV2MetadataAdmission(snapshot,input);
               if(streaming.ledger)
                 metadata_reservation.emplace(streaming.ledger->ReserveWorkspace(metadata.workspace_bytes));
               plan = std::make_unique<V2PublicationPlan>(
                   BuildV2PublicationPlan(snapshot, std::move(input),
                                          transport,metadata));
               if (streaming.ledger != nullptr) {
                 const auto reservation_bytes = [&](const std::size_t slots) {
                   return std::max(
                       readback_tile_bytes,
                       sam::local::CheckedMultiply(
                           {slots, encode_tile_bytes}));
                 };
                 if (streaming.encode_slot_count == 2 &&
                     streaming.encode_workers == 1) {
                   try {
                     streaming_reservation.emplace(
                         streaming.ledger->ReserveWorkspace(
                             reservation_bytes(2)));
                     encode_slot_count = 2;
                   } catch (const sam::local::ResourceLimit &) {
                     streaming_reservation.emplace(
                         streaming.ledger->ReserveWorkspace(
                             reservation_bytes(1)));
                   }
                 } else {
                   streaming_reservation.emplace(
                       streaming.ledger->ReserveWorkspace(
                           reservation_bytes(1)));
                 }
               }
               for (std::size_t slot = 0; slot < encode_slot_count; ++slot) {
                 encode_buffers[slot].resize(encode_tile_bytes);
               }
             });
       },
      "checkpoint-v2 publication planning failed");
  FixedMetadataWords identity;
  std::optional<CollectiveOperationKey> identity_exchange_key;
  RunV2PublicationPhase(
      transport, snapshot_fingerprint, generation,
      kV2PublicationIdentityPreparationPhase,
      [&] {
        identity = {plan->fingerprint, plan->payload_base,
                    plan->payload_bytes, plan->total_bytes};
        identity_exchange_key = V2PublicationKey(
            transport, snapshot_fingerprint, generation,
            kV2PublicationIdentityExchangePhase);
      },
      "checkpoint-v2 publication identity preparation failed");
  FixedMetadataWords gathered;
  RunV2PublicationPhase(
      transport, snapshot_fingerprint, generation,
      kV2PublicationIdentityCompletionPhase,
      [&] {
        gathered = transport.ExchangeFixedWords(
            *identity_exchange_key, identity, identity.size());
        Require(gathered.size() == identity.size() * transport.logical_size(),
                "checkpoint-v2 publication identity exchange is invalid");
        for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
          Require(std::equal(
                      identity.begin(), identity.end(),
                      gathered.begin() + static_cast<std::ptrdiff_t>(
                                             rank * identity.size())),
                  "checkpoint-v2 publication plans diverge");
        }
      },
      "checkpoint-v2 publication identity exchange failed");

  bool globally_published = false;
  CheckpointChecksumRecord checksums{};
  try {
    RunV2PublicationPhase(
        transport, snapshot_fingerprint, generation,
        kV2PublicationTemporaryCreationPhase,
        [&] {
          if (transport.logical_rank() == 0) {
            io.CreateExclusiveTemporary(io.request_identity(),
                                        plan->total_bytes);
          }
        },
        "checkpoint-v2 temporary creation failed");
    RunV2PublicationPhase(
        transport, snapshot_fingerprint, generation,
        kV2PublicationPayloadOpenPhase,
        [&] {
          RunProfiledCheckpointRegion(
              performance_profile,
              sam::benchmark::PerformanceRegion::kCheckpointPayloadOpen, 0,
              0, [&] { io.OpenTemporaryForPayloadWrites(); });
        },
        "checkpoint-v2 payload open failed");
    RunV2PublicationPhase(
        transport, snapshot_fingerprint, generation,
        kV2PublicationPayloadWritePhase,
        [&] {
          RunProfiledCheckpointWriteRegion(
              performance_profile,
              sam::benchmark::PerformanceRegion::kCheckpointPayloadWrite,
              [&] {
                std::uint64_t written = 0;
                if (transport.logical_rank() == 0) {
                  io.WriteExactAt(
                      0,
                      reinterpret_cast<const std::byte *>(
                          plan->provisional_prefix_and_index.data()),
                      plan->provisional_prefix_and_index.size());
                  written = ToU64(
                      plan->provisional_prefix_and_index.size());
                }
                const auto maximum_tile_elements = encode_tile_bytes / 16;
                V2EncodeCursor cursor;
                V2EncodeTile current_tile;
                bool has_current = NextV2EncodeTile(
                    *plan, maximum_tile_elements, &cursor, &current_tile);
                std::size_t current_slot = 0;
                std::size_t current_bytes = 0;
                if (has_current) {
                  current_bytes = EncodeV2Tile(
                      snapshot, *plan, current_tile, &encode_buffers[current_slot]);
                }
                while (has_current) {
                  V2EncodeTile next_tile;
                  const bool has_next = NextV2EncodeTile(
                      *plan, maximum_tile_elements, &cursor, &next_tile);
                  const auto next_slot =
                      (current_slot + 1) % encode_slot_count;
                  std::size_t next_bytes = 0;
                  std::exception_ptr encode_error;
                  std::thread encoder;
                  if (has_next && encode_slot_count == 2) {
                    encoder = std::thread([&] {
                      sam::benchmark::ObserveLiveAffinity("checkpoint_encoder");
                      try {
                        next_bytes = EncodeV2Tile(
                            snapshot, *plan, next_tile,
                            &encode_buffers[next_slot]);
                      } catch (...) {
                        encode_error = std::current_exception();
                      }
                    });
                  }
                  std::exception_ptr write_error;
                  try {
                    io.WriteExactAt(
                        current_tile.file_offset,
                        reinterpret_cast<const std::byte *>(
                            encode_buffers[current_slot].data()),
                        current_bytes);
                  } catch (...) {
                    write_error = std::current_exception();
                  }
                  if (encoder.joinable()) encoder.join();
                  if (write_error != nullptr) {
                    std::rethrow_exception(write_error);
                  }
                  if (encode_error != nullptr) {
                    std::rethrow_exception(encode_error);
                  }
                  written = CheckedAdd(written, ToU64(current_bytes));
                  if (!has_next) break;
                  if (encode_slot_count == 1) {
                    next_bytes = EncodeV2Tile(
                        snapshot, *plan, next_tile,
                        &encode_buffers[next_slot]);
                  }
                  current_tile = next_tile;
                  current_slot = next_slot;
                  current_bytes = next_bytes;
                }
                if (transport.logical_rank() == 0 &&
                    !plan->bond_payload.empty()) {
                  const auto bond_offset =
                      plan->payload_base +
                      plan->header.schmidt_bonds.front().payload_offset;
                  io.WriteExactAt(
                      bond_offset,
                      reinterpret_cast<const std::byte *>(
                          plan->bond_payload.data()),
                      plan->bond_payload.size());
                  written =
                      CheckedAdd(written, ToU64(plan->bond_payload.size()));
                }
                return ToSize(written);
              });
        },
        "checkpoint-v2 payload write failed");
    for (auto &buffer : encode_buffers) {
      std::vector<std::uint8_t>().swap(buffer);
    }
    RunV2PublicationPhase(
        transport, snapshot_fingerprint, generation,
        kV2PublicationPayloadSyncPhase,
        [&] {
          RunProfiledCheckpointRegion(
              performance_profile,
              sam::benchmark::PerformanceRegion::kCheckpointPayloadSync, 0,
              0, [&] { io.SyncAndClosePayloadWrites(); });
        },
        "checkpoint-v2 payload sync failed");

    std::vector<std::uint8_t> final_prefix;
    std::array<std::uint8_t, kTrailerBytes> trailer{};
    RunV2PublicationPhase(
        transport, snapshot_fingerprint, generation,
        kV2PublicationChecksumReadbackPhase,
        [&] {
          const auto read_bytes =
              transport.logical_rank() == 0
                  ? ToSize(plan->payload_bytes)
                  : 0;
          RunProfiledCheckpointRegion(
              performance_profile,
              sam::benchmark::PerformanceRegion::kCheckpointChecksumReadback,
              0, read_bytes, [&] {
                if (transport.logical_rank() != 0) return;
                io.OpenTemporaryForReadback();
                if (io.TemporaryLength() != plan->total_bytes) {
                  throw std::runtime_error(
                      "checkpoint-v2 temporary length changed");
                }
                std::vector<std::uint8_t> tile(static_cast<std::size_t>(
                    std::min<std::uint64_t>(plan->payload_bytes,
                                            readback_tile_bytes)));
                Sha256 payload_sha;
                std::uint64_t payload_cursor = 0;
                for (auto &chunk : plan->header.logical_chunks) {
                  Require(chunk.payload_offset == payload_cursor,
                          "checkpoint-v2 logical payload is not contiguous");
                  chunk.payload_checksum = ReadFnv(
                      io, plan->payload_base + chunk.payload_offset,
                      chunk.payload_bytes, &tile, &payload_sha);
                  payload_cursor =
                      CheckedAdd(payload_cursor, chunk.payload_bytes);
                }
                for (auto &bond : plan->header.schmidt_bonds) {
                  Require(bond.payload_offset == payload_cursor,
                          "checkpoint-v2 Schmidt payload is not contiguous");
                  const auto bond_bytes =
                      CheckedMultiply(bond.spectrum_count, 8);
                  bond.spectrum_checksum = ReadFnv(
                      io, plan->payload_base + bond.payload_offset,
                      bond_bytes, &tile, &payload_sha);
                  payload_cursor = CheckedAdd(payload_cursor, bond_bytes);
                }
                Require(payload_cursor == plan->payload_bytes,
                        "checkpoint-v2 payload coverage is incomplete");
                checksums.payload_sha256 = payload_sha.Final();
                io.CloseReadback();
                const auto final_index = EncodeIndex(plan->header);
                checksums.header_sha256 =
                    Sha256Digest(final_index.data(), final_index.size());
                plan->header.checksums = checksums;
                ValidateCanonicalDistributedCheckpointV2Header(plan->header);
                final_prefix = PrefixAndIndex(plan->header,
                                              plan->payload_bytes);
                if (final_prefix.size() != plan->payload_base) {
                  throw std::runtime_error(
                      "checkpoint-v2 finalized index length changed");
                }
                std::copy(checksums.header_sha256.begin(),
                          checksums.header_sha256.end(), trailer.begin());
                std::copy(checksums.payload_sha256.begin(),
                          checksums.payload_sha256.end(),
                          trailer.begin() + kDigestBytes);
              });
        },
        "checkpoint-v2 checksum readback failed");
    FixedMetadataWords local_words;
    std::optional<CollectiveOperationKey> checksum_exchange_key;
    RunV2PublicationPhase(
        transport, snapshot_fingerprint, generation,
        kV2PublicationChecksumPreparationPhase,
        [&] {
          local_words = transport.logical_rank() == 0
                            ? ChecksumWords(checksums)
                            : FixedMetadataWords(8, 0);
          checksum_exchange_key = V2PublicationKey(
              transport, snapshot_fingerprint, generation,
              kV2PublicationChecksumExchangePhase);
        },
        "checkpoint-v2 checksum preparation failed");
    FixedMetadataWords checksum_exchange;
    RunV2PublicationPhase(
        transport, snapshot_fingerprint, generation,
        kV2PublicationChecksumCompletionPhase,
        [&] {
          checksum_exchange = transport.ExchangeFixedWords(
              *checksum_exchange_key, local_words, 8);
          Require(checksum_exchange.size() == transport.logical_size() * 8,
                  "checkpoint-v2 checksum broadcast is invalid");
          checksums = WordsChecksums(FixedMetadataWords(
              checksum_exchange.begin(), checksum_exchange.begin() + 8));
          for (std::size_t rank = 1; rank < transport.logical_size(); ++rank) {
            for (std::size_t word = 0; word < 8; ++word) {
              Require(checksum_exchange[rank * 8 + word] == 0,
                      "checkpoint-v2 noncoordinator checksum is nonzero");
            }
          }
        },
        "checkpoint-v2 checksum exchange failed");
    RunV2PublicationPhase(
        transport, snapshot_fingerprint, generation,
        kV2PublicationFinalIndexWritePhase,
        [&] {
          const auto write_bytes =
              transport.logical_rank() == 0
                  ? ToSize(CheckedAdd(ToU64(final_prefix.size()),
                                      ToU64(trailer.size())))
                  : 0;
          RunProfiledCheckpointRegion(
              performance_profile,
              sam::benchmark::PerformanceRegion::kCheckpointFinalIndexWrite,
              write_bytes, 0, [&] {
                if (transport.logical_rank() != 0) return;
                io.OpenTemporaryForTrailerWrite();
                io.WriteExactAt(
                    0,
                    reinterpret_cast<const std::byte *>(final_prefix.data()),
                    final_prefix.size());
                io.WriteExactAt(
                    plan->total_bytes - kTrailerBytes,
                    reinterpret_cast<const std::byte *>(trailer.data()),
                    trailer.size());
                io.SyncAndCloseTrailerWrite();
              });
        },
        "checkpoint-v2 final index write failed");
    RunV2PublicationPhase(
        transport, snapshot_fingerprint, generation,
        kV2PublicationFinalVerificationPhase,
        [&] {
          const auto read_bytes =
              transport.logical_rank() == 0
                  ? ToSize(plan->total_bytes - ToU64(kPrefixBytes))
                  : 0;
          RunProfiledCheckpointRegion(
              performance_profile,
              sam::benchmark::PerformanceRegion::
                  kCheckpointFinalVerification,
              0, read_bytes, [&] {
                if (transport.logical_rank() != 0) return;
                io.OpenTemporaryForReadback();
                const auto verified_index = ReadSha(
                    io, kPrefixBytes, plan->payload_base - kPrefixBytes,
                    readback_tile_bytes);
                const auto verified_payload = ReadSha(
                    io, plan->payload_base, plan->payload_bytes,
                    readback_tile_bytes);
                std::array<std::uint8_t, kTrailerBytes> verified_trailer{};
                ReadExact(io, plan->total_bytes - kTrailerBytes,
                          verified_trailer.data(), verified_trailer.size());
                io.CloseReadback();
                if (verified_index != checksums.header_sha256 ||
                    verified_payload != checksums.payload_sha256 ||
                    verified_trailer != trailer) {
                  throw std::runtime_error(
                      "checkpoint-v2 final verification failed");
                }
              });
        },
        "checkpoint-v2 final verification failed");

    auto publish_status = NoDistributedFailure();
    try {
      RunProfiledCheckpointRegion(
          performance_profile,
          sam::benchmark::PerformanceRegion::kCheckpointRename, 0, 0, [&] {
            if (transport.logical_rank() == 0) io.PublishNoReplace();
          });
    } catch (...) {
      publish_status = BuildDistributedFailure(
          PublicationFailureCode(), transport.logical_rank(),
          kCheckpointV2PublicationEvent, kV2PublicationPublishPhase);
    }
    DistributedFailureRecord agreed_publish = NoDistributedFailure();
    try {
      agreed_publish = transport.Agree(
          V2PublicationKey(transport, snapshot_fingerprint, generation,
                           kV2PublicationPublishPhase),
          publish_status);
    } catch (...) {
      throw DistributedCheckpointDurabilityUncertain(
          io.request_identity(),
          "checkpoint-v2 publication is uncertain after rename");
    }
    if (!agreed_publish.ok()) {
      throw std::runtime_error(
          "checkpoint-v2 no-replace publication failed");
    }
    globally_published = true;
    try {
      RunV2PublicationPhase(
          transport, snapshot_fingerprint, generation,
          kV2PublicationDirectorySyncPhase,
          [&] {
            RunProfiledCheckpointRegion(
                performance_profile,
                sam::benchmark::PerformanceRegion::kCheckpointDirectorySync,
                0, 0, [&] {
                  if (transport.logical_rank() == 0) {
                    io.SyncParentDirectory();
                  }
                });
          },
          "checkpoint-v2 directory sync failed");
      RunV2PublicationPhase(
          transport, snapshot_fingerprint, generation,
          kV2PublicationFinalAgreementPhase, [] {},
          "checkpoint-v2 final agreement failed");
    } catch (...) {
      throw DistributedCheckpointDurabilityUncertain(
          io.request_identity(),
          "checkpoint-v2 durability is uncertain after publication");
    }
  } catch (...) {
    if (!globally_published) io.CleanupTemporaryNoThrow();
    throw;
  }
  return {true, generation, io.request_identity(), plan->total_bytes,
          checksums};
}

namespace {

constexpr std::uint64_t kCheckpointV2StreamingRecoveryEvent =
    0x53414d4450433252ULL;
constexpr std::uint64_t kV2StreamingRecoveryIdentityPreparationPhase = 1;
constexpr std::uint64_t kV2StreamingRecoveryIdentityExchangePhase = 2;
constexpr std::uint64_t kV2StreamingRecoveryIdentityCompletionPhase = 3;
constexpr std::uint64_t kV2StreamingRecoveryChecksumExchangePhase = 4;
constexpr std::uint64_t kV2StreamingRecoveryChecksumCompletionPhase = 5;
constexpr std::uint64_t kV2StreamingRecoveryStatePhase = 6;
constexpr std::uint64_t kCheckpointV2InspectionEvent =
    0x53414d4450433249ULL;
constexpr std::uint64_t kV2InspectionReadPhase = 0;
constexpr std::uint64_t kV2InspectionMetadataPhase = 1;

CollectiveOperationKey V2StreamingRecoveryKey(
    const CollectiveTransport &transport, const RecoveryPlacementPlan &target,
    std::uint64_t phase) {
  return BuildCollectiveOperationKey(CollectiveOperationKeyInput{
      transport.process_group_fingerprint(), target.fingerprint(),
      kCheckpointV2StreamingRecoveryEvent, phase,
      target.expected_state_generation()});
}

template <typename Operation>
void RunV2StreamingRecoveryPhase(
    CollectiveTransport &transport, const RecoveryPlacementPlan &target,
    std::uint64_t phase, Operation &&operation, const char *message) {
  auto local = NoDistributedFailure();
  try {
    operation();
  } catch (...) {
    local = BuildDistributedFailure(PublicationFailureCode(),
                                    transport.logical_rank(),
                                    kCheckpointV2StreamingRecoveryEvent,
                                    phase);
  }
  if (!transport.Agree(V2StreamingRecoveryKey(transport, target, phase), local)
           .ok()) {
    throw std::runtime_error(message);
  }
}

void ReadPublishedExact(DistributedCheckpointIo &io, std::uint64_t offset,
                        std::uint8_t *data, std::size_t size) {
  io.ReadPublishedExactAt(offset, reinterpret_cast<std::byte *>(data), size);
}

// Throttle at the producer too: other profile sinks need not rate-limit.
// Diagnostics carry local progress only and never introduce MPI operations.
class RecoveryProgress final {
 public:
  explicit RecoveryProgress(sam::benchmark::PerformanceProfileRecorder *profile)
      : profile_(profile) {}
  void operator()(const char *stage, std::size_t completed = 0) noexcept {
    if (!profile_) return;
    const auto now = sam::benchmark::SteadyClockNanoseconds();
    if (std::strcmp(stage_, stage) == 0 && now >= last_ &&
        now - last_ < UINT64_C(30000000000)) return;
    stage_ = stage;
    last_ = now;
    profile_->LiveMilestone(stage, completed);
  }
 private:
  sam::benchmark::PerformanceProfileRecorder *profile_;
  const char *stage_ = "";
  std::uint64_t last_ = 0;
};

struct PublishedHeaderRead final {
  CanonicalDistributedCheckpointV2Header header;
  std::uint64_t total_bytes;
  std::uint64_t payload_base;
  std::uint64_t payload_bytes;
  std::optional<sam::local::MemoryReservation> metadata_reservation;
};

PublishedHeaderRead ReadPublishedHeader(
    DistributedCheckpointIo &io, const std::size_t maximum_index_bytes,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    detail::CheckpointRecoverySha256* document_sha = nullptr) {
  const auto total = io.PublishedLength();
  Require(total >= kPrefixBytes + kTrailerBytes,
          "checkpoint-v2 published file is truncated");
  std::array<std::uint8_t, kPrefixBytes> prefix_bytes{};
  ReadPublishedExact(io, 0, prefix_bytes.data(), prefix_bytes.size());
  Reader prefix(prefix_bytes.data(), prefix_bytes.size());
  for (const auto expected : kSamDistributedCheckpointV2Magic) {
    Require(prefix.U8() == expected,
            "checkpoint-v2 published magic is invalid");
  }
  Require(prefix.U32() == kSamDistributedCheckpointV2Version,
          "checkpoint-v2 published version is invalid");
  const auto index_bytes = prefix.U64();
  const auto payload_bytes = prefix.U64();
  const auto payload_base = CheckedAdd(kPrefixBytes, index_bytes);
  Require(CheckedAdd(CheckedAdd(payload_base, payload_bytes), kTrailerBytes) ==
              total,
          "checkpoint-v2 published length is invalid");
  if (index_bytes > ToU64(maximum_index_bytes)) {
    throw sam::local::ResourceLimit(
        "checkpoint-v2 semantic index exceeds current workspace budget");
  }
  std::optional<sam::local::MemoryReservation> reservation;
  if (ledger) reservation.emplace(ledger->ReserveWorkspace(
      CheckpointV2MetadataWorkspaceBytes(ToSize(index_bytes))));
  std::vector<std::uint8_t> index(ToSize(index_bytes));
  ReadPublishedExact(io, kPrefixBytes, index.data(), index.size());
  if (document_sha) {
    document_sha->Update(prefix_bytes.data(), prefix_bytes.size());
    document_sha->Update(index.data(), index.size());
  }
  std::array<std::uint8_t, kTrailerBytes> trailer{};
  ReadPublishedExact(io, total - kTrailerBytes, trailer.data(), trailer.size());
  const auto index_digest = Sha256Digest(index.data(), index.size());
  Require(std::equal(index_digest.begin(), index_digest.end(), trailer.begin()),
          "checkpoint-v2 published index checksum is invalid");
  auto header = DecodeIndex(index.data(), index.size());
  std::copy(index_digest.begin(), index_digest.end(),
            header.checksums.header_sha256.begin());
  std::copy(trailer.begin() + kDigestBytes, trailer.end(),
            header.checksums.payload_sha256.begin());
  ValidateCanonicalDistributedCheckpointV2Header(header);
  const auto& last_chunk = header.logical_chunks.back();
  auto covered_bytes = CheckedAdd(last_chunk.payload_offset, last_chunk.payload_bytes);
  if (!header.schmidt_bonds.empty()) {
    const auto& last_bond = header.schmidt_bonds.back();
    covered_bytes = CheckedAdd(last_bond.payload_offset,
                               CheckedMultiply(last_bond.spectrum_count, 8));
  }
  Require(covered_bytes == payload_bytes,
          "checkpoint-v2 published payload length disagrees with index");
  return {std::move(header), total, payload_base, payload_bytes, std::move(reservation)};
}

CollectiveOperationKey V2InspectionKey(
    const CollectiveTransport &transport, const std::uint64_t phase) {
  return BuildCollectiveOperationKey(CollectiveOperationKeyInput{
      transport.process_group_fingerprint(), UINT64_C(0x535441474537),
      kCheckpointV2InspectionEvent, phase, 0});
}

FixedMetadataWords InspectionWords(
    const PublishedHeaderRead &read) {
  FixedMetadataWords words;
  words.reserve(7);
  for (std::size_t word = 0; word < 4; ++word) {
    std::uint64_t value = 0;
    for (std::size_t byte = 0; byte < 8; ++byte) {
      value |= static_cast<std::uint64_t>(
                   read.header.checksums.header_sha256[word * 8 + byte])
               << (byte * 8);
    }
    words.push_back(value);
  }
  words.push_back(read.header.generation);
  words.push_back(read.header.partition_generation);
  words.push_back(read.total_bytes);
  return words;
}

std::uint64_t ReadPublishedValidatedRecord(
    DistributedCheckpointIo &io, const std::uint64_t offset,
    const std::uint64_t size, const std::size_t element_bytes,
    const bool complex_payload, const std::size_t tile_bytes,
    Sha256 *payload_sha) {
  Require(element_bytes != 0 && tile_bytes != 0 && payload_sha != nullptr &&
              size != 0 && size % element_bytes == 0,
          "checkpoint-v2 published payload record length is invalid");
  const std::size_t aligned_tile = std::max(
      element_bytes, (tile_bytes / element_bytes) * element_bytes);
  std::vector<std::uint8_t> tile(static_cast<std::size_t>(
      std::min<std::uint64_t>(size, aligned_tile)));
  std::uint64_t checksum = kFnvOffset;
  std::uint64_t cursor = 0;
  while (cursor < size) {
    const auto count = static_cast<std::size_t>(
        std::min<std::uint64_t>(size - cursor, tile.size()));
    ReadPublishedExact(io, offset + cursor, tile.data(), count);
    payload_sha->Update(tile.data(), count);
    for (std::size_t index = 0; index < count; ++index) {
      checksum ^= tile[index];
      checksum *= kFnvPrime;
    }
    Reader reader(tile.data(), count);
    while (!reader.done()) {
      const double first = BitsDouble(reader.U64());
      Require(std::isfinite(first),
              "checkpoint-v2 published payload is nonfinite");
      if (complex_payload) {
        const double second = BitsDouble(reader.U64());
        Require(std::isfinite(second),
                "checkpoint-v2 published payload is nonfinite");
      } else {
        Require(first >= 0.0,
                "checkpoint-v2 published Schmidt payload is invalid");
      }
    }
    cursor += count;
  }
  return checksum;
}

[[maybe_unused]] const LogicalChunkRecord &ChunkForElement(
    const CanonicalDistributedCheckpointV2Header &header,
    std::size_t block_id, std::uint64_t logical_element) {
  // ReadPublishedHeader has validated canonical (block_id, logical_begin)
  // order and contiguous coverage. Find the first chunk whose end exceeds
  // the requested element; chunk lengths need not be uniform.
  const auto found = std::lower_bound(
      header.logical_chunks.begin(), header.logical_chunks.end(),
      std::make_pair(block_id, logical_element),
      [](const LogicalChunkRecord &chunk, const auto &key) {
#if defined(SAM_CHECKPOINT_V2_TEST_HOOKS)
        ++checkpoint_v2_chunk_lookup_work;
#endif
        return chunk.block_id < key.first ||
               (chunk.block_id == key.first &&
                CheckedAdd(chunk.logical_begin, chunk.logical_count) <= key.second);
      });
  Require(found != header.logical_chunks.end() && found->block_id == block_id &&
              logical_element >= found->logical_begin &&
              logical_element - found->logical_begin < found->logical_count,
          "checkpoint-v2 target element has no logical chunk");
  return *found;
}

// Visit contiguous intersections of one canonical file chunk and a rectangular
// target shard. Work is proportional to intersecting rows, never all elements.
template<class F>
bool VisitRecoveryChunk(const LogicalChunkRecord &chunk,
    const LogicalBlockRecord &block, const RecoveryShardInput &shard, F visit) {
  const auto width = block.extents[2];
  const auto plane = ToSize(CheckedMultiply(block.extents[1], width));
  const auto begin = ToSize(chunk.logical_begin);
  const auto end = ToSize(CheckedAdd(chunk.logical_begin, chunk.logical_count));
  const auto first = std::max(shard.begin[0], begin / plane);
  const auto last = std::min(shard.begin[0]+shard.extent[0], (end-1)/plane+1);
  for (auto left=first; left<last; ++left) {
    const auto base=left*plane;
    const auto low=std::max(begin,base)-base;
    const auto high=std::min(end,base+plane)-base;
    const auto pfirst=std::max(shard.begin[1],low/width);
    const auto plast=std::min(shard.begin[1]+shard.extent[1],(high-1)/width+1);
    for (auto physical=pfirst; physical<plast; ++physical) {
      const auto row=base+physical*width;
      const auto a=std::max(begin,row+shard.begin[2]);
      const auto b=std::min(end,row+shard.begin[2]+shard.extent[2]);
      if (a>=b) continue;
      const auto local=((left-shard.begin[0])*shard.extent[1]+
          physical-shard.begin[1])*shard.extent[2]+a-row-shard.begin[2];
      if (visit(a-begin,local,b-a)) return true;
    }
  }
  return false;
}

// A bounded positional read cache. The caller supplies the end of a contiguous
// required run, so peers never read gaps belonging only to other ranks.
class RecoveryReadWindow final {
 public:
  RecoveryReadWindow(DistributedCheckpointIo &io, std::size_t maximum_read,
      std::vector<std::uint8_t> &buffer, CheckpointRecoveryReadStatistics &stats)
      : io_(io), maximum_read_(maximum_read), buffer_(buffer), stats_(stats) {}
  const std::uint8_t *Get(std::uint64_t offset, std::size_t count,
      std::uint64_t run_end, bool verifier) {
    Require(count<=buffer_.size() && run_end>=offset && count<=run_end-offset,
            "checkpoint-v2 recovery read window is invalid");
    if (offset<begin_ || offset-begin_>size_ || count>size_-(offset-begin_)) {
      std::size_t retained=0;
      if (offset>=begin_ && offset-begin_<size_) {
        retained=size_-ToSize(offset-begin_);
        std::memmove(buffer_.data(),buffer_.data()+ToSize(offset-begin_),retained);
      }
      begin_=offset;size_=ToSize(std::min<std::uint64_t>(buffer_.size(),run_end-offset));
      Require(retained<=size_,"checkpoint-v2 read window retained excess bytes");
      for (std::size_t done=retained;done<size_;) {
        const auto n=std::min(maximum_read_,size_-done);
        const auto started=sam::benchmark::SteadyClockNanoseconds();
        ReadPublishedExact(io_,begin_+done,buffer_.data()+done,n);
        stats_.payload_io_nanoseconds+=sam::benchmark::SteadyClockNanoseconds()-started;
        auto &bytes=verifier ? stats_.verifier_read_bytes : stats_.owned_chunk_read_bytes;
        bytes=CheckedAdd(bytes,n);stats_.payload_read_calls=CheckedAdd(stats_.payload_read_calls,1);
        done+=n;
      }
    }
    return buffer_.data()+ToSize(offset-begin_);
  }
 private:
  DistributedCheckpointIo &io_;
  std::size_t maximum_read_;
  std::vector<std::uint8_t> &buffer_;
  CheckpointRecoveryReadStatistics &stats_;
  std::uint64_t begin_=0;
  std::size_t size_=0;
};

}  // namespace

InspectedDistributedCheckpointV2 InspectPublishedDistributedCheckpointV2(
    DistributedCheckpointIo &io, CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    const std::size_t maximum_index_bytes) {
  std::optional<PublishedHeaderRead> read;
  std::exception_ptr local_error;
  auto local_status = NoDistributedFailure();
  bool opened = false;
  try {
    if (!ledger || maximum_index_bytes == 0) {
      throw sam::local::LocalInputError(
          "checkpoint-v2 inspection requires a positive memory authority");
    }
    io.OpenPublishedForReadback();
    opened = true;
    read.emplace(ReadPublishedHeader(io, maximum_index_bytes, ledger));
    io.ClosePublishedReadback();
    opened = false;
  } catch (...) {
    local_error = std::current_exception();
    if (opened) {
      try {
        io.ClosePublishedReadback();
      } catch (...) {
      }
    }
    local_status = BuildDistributedFailure(
        DistributedFailureCode::kProtocolMismatch, transport.logical_rank(),
        kCheckpointV2InspectionEvent, kV2InspectionReadPhase);
  }
  if (!transport
           .Agree(V2InspectionKey(transport, kV2InspectionReadPhase),
                  local_status)
           .ok()) {
    if (local_error) std::rethrow_exception(local_error);
    throw sam::local::LocalInputError(
        "checkpoint-v2 inspection failed on a peer rank");
  }

  const auto local_words = InspectionWords(*read);
  const auto all_words = transport.ExchangeFixedWords(
      V2InspectionKey(transport, kV2InspectionMetadataPhase), local_words,
      local_words.size());
  for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
    if (!std::equal(local_words.begin(), local_words.end(),
                    all_words.begin() + rank * local_words.size())) {
      throw sam::local::LocalInputError(
          "checkpoint-v2 inspection identity differs across ranks");
    }
  }
  return {std::move(read->header), read->total_bytes, read->payload_bytes};
}

InspectedDistributedCheckpointV2 InspectPublishedDistributedCheckpointV2(
    DistributedCheckpointIo &io, const std::size_t maximum_index_bytes) {
  if (maximum_index_bytes == 0) {
    throw sam::local::LocalInputError("checkpoint inspection needs a positive index bound");
  }
  bool opened = false;
  try {
    io.OpenPublishedForReadback();
    opened = true;
    auto read = ReadPublishedHeader(io, maximum_index_bytes, nullptr);
    io.ClosePublishedReadback();
    opened = false;
    return {std::move(read.header), read.total_bytes, read.payload_bytes};
  } catch (...) {
    if (opened) {
      try { io.ClosePublishedReadback(); } catch (...) {}
    }
    throw;
  }
}

InspectedDistributedCheckpointV2 VerifyPublishedDistributedCheckpointV2(
    DistributedCheckpointIo &io, const std::size_t io_tile_bytes,
    const std::size_t maximum_index_bytes) {
  if (io_tile_bytes == 0 || maximum_index_bytes == 0) {
    throw sam::local::LocalInputError(
        "checkpoint-v2 local verification requires positive I/O bounds");
  }
  bool opened = false;
  try {
    io.OpenPublishedForReadback();
    opened = true;
    auto read = ReadPublishedHeader(io, maximum_index_bytes, nullptr);
    Sha256 payload_sha;
    std::uint64_t cursor = 0;
    for (const auto &chunk : read.header.logical_chunks) {
      Require(chunk.payload_offset == cursor,
              "checkpoint-v2 published logical payload is not contiguous");
      const auto checksum = ReadPublishedValidatedRecord(
          io, read.payload_base + chunk.payload_offset, chunk.payload_bytes,
          16, true, io_tile_bytes, &payload_sha);
      Require(checksum == chunk.payload_checksum,
              "checkpoint-v2 published logical payload checksum is invalid");
      cursor = CheckedAdd(cursor, chunk.payload_bytes);
    }
    for (const auto &bond : read.header.schmidt_bonds) {
      Require(bond.payload_offset == cursor,
              "checkpoint-v2 published Schmidt payload is not contiguous");
      const auto bytes = CheckedMultiply(bond.spectrum_count, 8);
      const auto checksum = ReadPublishedValidatedRecord(
          io, read.payload_base + bond.payload_offset, bytes, 8, false,
          io_tile_bytes, &payload_sha);
      Require(checksum == bond.spectrum_checksum,
              "checkpoint-v2 published Schmidt checksum is invalid");
      cursor = CheckedAdd(cursor, bytes);
    }
    Require(cursor == read.payload_bytes,
            "checkpoint-v2 published payload coverage is incomplete");
    Require(payload_sha.Final() == read.header.checksums.payload_sha256,
            "checkpoint-v2 published payload checksum is invalid");
    io.ClosePublishedReadback();
    opened = false;
    return {std::move(read.header), read.total_bytes, read.payload_bytes};
  } catch (...) {
    if (opened) {
      try {
        io.ClosePublishedReadback();
      } catch (...) {
      }
    }
    throw;
  }
}

void BuildCheckpointChunkIntegrityIndex(
    DistributedCheckpointIo &io, const std::filesystem::path &path,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    const std::size_t io_tile_bytes, const std::size_t maximum_index_bytes,
    sam::benchmark::PerformanceProfileRecorder *profile,
    CheckpointRecoveryReadStatistics *statistics,
    const std::size_t checksum_workers) {
  Require(ledger && io_tile_bytes>=16 && maximum_index_bytes && checksum_workers,
      "checkpoint index construction needs bounded memory and I/O");
  CheckpointRecoveryReadStatistics unobserved{};
  if(statistics)*statistics={};
  auto &stats=statistics ? *statistics : unobserved;
  stats.integrity_strategy="coalesced-parallel-index-build";
  RecoveryProgress progress(profile);
  bool opened=false;
  try {
    detail::CheckpointRecoverySha256 document,payload,record;
    stats.sha256_backend=payload.backend();
    progress("integrity_index_header");
    io.OpenPublishedForReadback();opened=true;
    auto read=ReadPublishedHeader(io,maximum_index_bytes,ledger,&document);
    stats.source_payload_bytes=read.payload_bytes;
    const auto &h=read.header;
    const ChunkIntegrityBinding binding{read.total_bytes,
        h.logical_chunks.size(),h.schmidt_bonds.size(),
        h.checksums.header_sha256,h.checksums.payload_sha256,{}};
    CheckpointChunkIndexWriter writer(path,binding,ledger);
    const auto tile_size=std::min<std::size_t>(io_tile_bytes/16*16,16U<<20);
    using Batch=detail::CheckpointIntegrityBatchHasher;
    using Record=detail::CheckpointIntegrityRecord;
    auto reservation=ledger->ReserveWorkspace(tile_size+8192+
        Batch::kMaxRecords*(sizeof(Record)+sizeof(sam::Sha256Digest)));
    Batch hasher(checksum_workers,ledger);
    std::vector<std::uint8_t> tile(tile_size);
    std::vector<Record> records;records.reserve(Batch::kMaxRecords);
    std::vector<sam::Sha256Digest> hashes;hashes.reserve(Batch::kMaxRecords);
    Require(tile.capacity()<=tile_size,"checkpoint integrity tile exceeds admission");
    Require(records.capacity()<=Batch::kMaxRecords && hashes.capacity()<=Batch::kMaxRecords,
        "checkpoint integrity batch exceeds admission");
    std::uint64_t cursor=0;
    const auto read_payload=[&](std::uint64_t offset,std::size_t count) {
      const auto start=sam::benchmark::SteadyClockNanoseconds();
      ReadPublishedExact(io,read.payload_base+offset,tile.data(),count);
      stats.payload_io_nanoseconds+=sam::benchmark::SteadyClockNanoseconds()-start;
      stats.verifier_read_bytes=CheckedAdd(stats.verifier_read_bytes,count);
      stats.payload_read_calls=CheckedAdd(stats.payload_read_calls,1);
    };
    // An individual record may exceed the admitted tile. Preserve its streaming
    // SHA/FNV state across reads instead of increasing memory or splitting SHA.
    const auto consume=[&](std::uint64_t offset,std::uint64_t bytes,
        std::uint64_t expected_fnv,bool complex) {
      Require(offset==cursor && bytes%(complex?16:8)==0,
          "checkpoint integrity record coverage invalid");
      record.Reset();auto fnv=kFnvOffset;
      for(std::uint64_t done=0;done<bytes;) {
        const auto count=ToSize(std::min<std::uint64_t>(tile.size(),bytes-done));
        read_payload(offset+done,count);
        const auto started=sam::benchmark::SteadyClockNanoseconds();
        payload.Update(tile.data(),count);document.Update(tile.data(),count);
        record.Update(tile.data(),count);
        for(std::size_t i=0;i<count;++i){fnv^=tile[i];fnv*=kFnvPrime;}
        Reader values(tile.data(),count);
        for(std::size_t i=0;i<count;i+=8) {
          const auto value=BitsDouble(values.U64());
          Require(std::isfinite(value) && (complex || value>=0),
              "checkpoint integrity source contains invalid values");
        }
        stats.checksum_nanoseconds+=sam::benchmark::SteadyClockNanoseconds()-started;
        stats.checksum_threads=std::max<std::size_t>(stats.checksum_threads,1);
        done+=count;progress("integrity_index_payload",ToSize(offset+done));
      }
      Require(fnv==expected_fnv,"checkpoint integrity source FNV mismatch");
      writer.Append(record.Final());cursor=CheckedAdd(cursor,bytes);
    };
    const auto record_count=ToSize(CheckedAdd(h.logical_chunks.size(),h.schmidt_bonds.size()));
    const auto descriptor=[&](std::size_t ordinal)->Record {
      if(ordinal<h.logical_chunks.size()) {
        const auto &c=h.logical_chunks[ordinal];
        return {ToSize(c.payload_offset),ToSize(c.payload_bytes),c.payload_checksum,true};
      }
      const auto &b=h.schmidt_bonds[ordinal-h.logical_chunks.size()];
      return {ToSize(b.payload_offset),ToSize(CheckedMultiply(b.spectrum_count,8)),b.spectrum_checksum,false};
    };
    for(std::size_t ordinal=0;ordinal<record_count;) {
      const auto first=descriptor(ordinal);
      if(first.bytes>tile_size) {
        consume(first.offset,first.bytes,first.expected_fnv,first.complex);++ordinal;continue;
      }
      records.clear();std::size_t bytes=0;
      while(ordinal<record_count && records.size()<Batch::kMaxRecords) {
        auto next=descriptor(ordinal);
        Require(next.offset==CheckedAdd(cursor,bytes) && next.bytes>0,
            "checkpoint integrity record coverage invalid");
        if(next.bytes>tile_size-bytes)break;
        next.offset=bytes;records.push_back(next);bytes+=next.bytes;++ordinal;
      }
      Require(bytes>0,"checkpoint integrity empty batch");
      read_payload(cursor,bytes);
      const auto started=sam::benchmark::SteadyClockNanoseconds();
      hasher.Hash(tile.data(),bytes,records,payload,document,hashes);
      // Wall time of the concurrent validation group, not the sum of workers.
      stats.checksum_nanoseconds+=sam::benchmark::SteadyClockNanoseconds()-started;
      stats.checksum_threads=std::max(stats.checksum_threads,hasher.observed_threads());
      for(const auto &hash:hashes)writer.Append(hash);
      cursor=CheckedAdd(cursor,bytes);
      progress("integrity_index_payload",ToSize(cursor));
    }
    progress("integrity_index_finalize",ToSize(cursor));
    Require(cursor==read.payload_bytes && payload.Final()==h.checksums.payload_sha256,
        "checkpoint integrity source payload SHA mismatch");
    std::array<std::uint8_t,kTrailerBytes> trailer{};
    ReadPublishedExact(io,read.total_bytes-kTrailerBytes,trailer.data(),trailer.size());
    Require(std::equal(h.checksums.header_sha256.begin(),h.checksums.header_sha256.end(),trailer.begin()) &&
        std::equal(h.checksums.payload_sha256.begin(),h.checksums.payload_sha256.end(),trailer.begin()+32),
        "checkpoint integrity source trailer changed");
    document.Update(trailer.data(),trailer.size());
    Require(io.PublishedLength()==read.total_bytes,"checkpoint integrity source length changed");
    io.ClosePublishedReadback();opened=false;
    writer.Finish(document.Final());
    progress("integrity_index_complete",ToSize(read.payload_bytes));
  } catch (...) {
    if(opened)try{io.ClosePublishedReadback();}catch(...){}
    throw;
  }
}

RecoveredDistributedCheckpointV2 RecoverDistributedCheckpointV2(
    DistributedCheckpointIo &io, const RecoveryPlacementPlan &target,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile,
    CheckpointRecoveryReadStatistics *statistics,
    const std::optional<std::array<std::uint8_t, 32>>& expected_file_sha256,
    const std::optional<std::filesystem::path>& integrity_index) {
  RecoveryProgress progress(performance_profile);
  CheckpointRecoveryReadStatistics unobserved_stats{};
  if(statistics)*statistics={};
  auto &local_stats=statistics ? *statistics : unobserved_stats;
  std::optional<detail::CheckpointRecoverySha256> document_sha, full_sha, chunk_sha;
  std::unique_ptr<CheckpointChunkIndexReader> chunk_index;
  std::optional<PublishedHeaderRead> published;
  std::unique_ptr<CanonicalDistributedCheckpointV2Header> header;
  std::vector<std::optional<LeasedBuffer<sam::Complex>>> local_payloads;
  std::vector<LeasedBuffer<double>> bond_payloads;
  std::vector<std::uint64_t> local_checksums;
  std::vector<std::size_t> filled;
  std::vector<std::vector<std::size_t>> local_targets;
  std::optional<sam::local::MemoryReservation> scratch_reservation;
  std::vector<std::uint8_t> buffer;
  FixedMetadataWords digests;
  std::vector<std::unique_ptr<detail::CheckpointRecoverySha256>> owner_receipts;
  std::vector<std::vector<std::size_t>> all_targets;
  bool opened=false;
  // A separate event distinguishes repeated batch phases from state installation.
  std::uint64_t phase=100;
  const auto run = [&](auto operation, const char *message) {
    auto status=NoDistributedFailure();
    try { operation(); }
    catch (...) {
      status=BuildDistributedFailure(PublicationFailureCode(),transport.logical_rank(),
          kCheckpointV2StreamingRecoveryEvent,phase);
    }
    const auto started=sam::benchmark::SteadyClockNanoseconds();
    const auto agreed=transport.Agree(V2StreamingRecoveryKey(transport,target,phase++),status);
    local_stats.collective_nanoseconds+=sam::benchmark::SteadyClockNanoseconds()-started;
    if(!agreed.ok())throw std::runtime_error(message);
  };
  const auto broadcast = [&](FixedMetadataWords &words) {
    const auto started=sam::benchmark::SteadyClockNanoseconds();
    transport.BroadcastFixedWords(V2StreamingRecoveryKey(transport,target,phase++),0,words);
    local_stats.collective_nanoseconds+=sam::benchmark::SteadyClockNanoseconds()-started;
  };
  try {
    progress("recovery_header");
    run([&] {
      if (!ledger || !target.io_tile_bytes() ||
          target.target_world_size()!=transport.logical_size() ||
          transport.logical_rank()>=transport.logical_size())
        throw sam::local::LocalInputError("checkpoint-v2 streaming recovery runtime is incompatible");
      if (expected_file_sha256 && !integrity_index && transport.logical_rank()==0) document_sha.emplace();
      io.OpenPublishedForReadback();opened=true;
      published.emplace(ReadPublishedHeader(io,CheckpointV2MaximumIndexBytesForMetadataBudget(
          std::min(ledger->available_headroom().available_workspace_bytes,
              ledger->available_headroom().available_total_bytes.value_or(
                  std::numeric_limits<std::size_t>::max()))),ledger,
          document_sha ? &*document_sha : nullptr));
      const auto &h=published->header;
      Require(h.generation==target.expected_state_generation() &&
          h.partition_generation==target.expected_partition_generation() &&
          h.provenance.partition_fingerprint==target.expected_partition_fingerprint() &&
          h.identity.source_circuit_fingerprint==target.expected_source_circuit_fingerprint(),
          "checkpoint-v2 published identity is incompatible");
      local_stats.source_payload_bytes=published->payload_bytes;
      if(integrity_index) {
        const ChunkIntegrityBinding binding{published->total_bytes,
            h.logical_chunks.size(),h.schmidt_bonds.size(),
            h.checksums.header_sha256,h.checksums.payload_sha256,{}};
        chunk_index=std::make_unique<CheckpointChunkIndexReader>(*integrity_index,binding,ledger);
        if(expected_file_sha256)Require(chunk_index->document_sha256()==*expected_file_sha256,
            "checkpoint integrity index differs from expected bundle digest");
        local_stats.integrity_strategy="parallel-indexed-chunk-sha256";
        local_stats.integrity_index_sha256=chunk_index->identity();
        local_stats.indexed_document_sha256=chunk_index->document_sha256();
      }
    },"checkpoint-v2 header read failed");
    // Agree on the authenticated header before any loop/collective count can diverge.
    FixedMetadataWords source_identity, source_identities;
    run([&]{source_identity=ChecksumWords(published->header.checksums);
      source_identity.push_back(target.fingerprint());
      source_identity.push_back(integrity_index.has_value());
      const auto index_digest=chunk_index ? chunk_index->identity() : std::array<std::uint8_t,32>{};
      for(std::size_t word=0;word<4;++word) {
        std::uint64_t value=0;
        for(std::size_t byte=0;byte<8;++byte)value|=std::uint64_t(index_digest[word*8+byte])<<(8*byte);
        source_identity.push_back(value);
      }
      source_identity.push_back(expected_file_sha256.has_value());
      if (expected_file_sha256) {
        for (std::size_t word=0; word<4; ++word) {
          std::uint64_t value=0;
          for (std::size_t byte=0; byte<8; ++byte)
            value |= std::uint64_t((*expected_file_sha256)[word*8+byte]) << (8*byte);
          source_identity.push_back(value);
        }
      } else {
        source_identity.insert(source_identity.end(), 4, 0);
      }
    },"checkpoint-v2 source identity preparation failed");
    const auto source_key=V2StreamingRecoveryKey(transport,target,phase++);
    run([&]{source_identities=transport.ExchangeFixedWords(source_key,source_identity,source_identity.size());
      Require(source_identities.size()==CheckedMultiply(source_identity.size(),transport.logical_size()),
          "checkpoint-v2 source identity size mismatch");
      for(std::size_t rank=0;rank<transport.logical_size();++rank)
        Require(std::equal(source_identity.begin(),source_identity.end(),
            source_identities.begin()+rank*source_identity.size()),"checkpoint-v2 source files differ across ranks");
    },"checkpoint-v2 source identity agreement failed");
    const auto &h=published->header;
    const std::size_t batch_count=std::min<std::size_t>(4096,h.logical_chunks.size());
    std::size_t scratch_bytes=0;
    run([&] {
      local_targets.resize(h.logical_blocks.size());
      local_payloads.resize(target.shards().size());
      local_checksums.assign(target.shards().size(),0);filled.assign(target.shards().size(),0);
      std::size_t resident=0,largest_chunk=0;
      for(const auto &c:h.logical_chunks)largest_chunk=std::max(largest_chunk,ToSize(c.payload_bytes));
      const auto buffer_size=ToSize(std::min<std::uint64_t>(published->payload_bytes,
          std::max(largest_chunk,std::min<std::size_t>(target.io_tile_bytes(),16*1024*1024))));
      const auto bond_words=std::min<std::size_t>(buffer_size/8,131072);
      scratch_bytes=ToSize(CheckedAdd(CheckedAdd(buffer_size,CheckedMultiply(
          std::max(transport.logical_size()*4,bond_words),8)),CheckedAdd(batch_count,CheckedAdd(
          CheckedMultiply(target.shards().size(),256),CheckedMultiply(transport.logical_size(),8192)))));
      scratch_reservation.emplace(ledger->ReserveWorkspace(scratch_bytes));
      buffer.resize(buffer_size);digests.reserve(std::max(transport.logical_size()*4,bond_words));
      all_targets.resize(h.logical_blocks.size());
      const auto receipts=chunk_index ? 0 : (transport.logical_rank()==0 ? transport.logical_size() : 1);
      owner_receipts.reserve(receipts);
      for(std::size_t rank=0;rank<receipts;++rank)
        owner_receipts.push_back(std::make_unique<detail::CheckpointRecoverySha256>());
      chunk_sha.emplace();
      local_stats.sha256_backend=chunk_sha->backend();
      if(transport.logical_rank()==0 && !chunk_index)full_sha.emplace();
      Require(h.logical_blocks.size()==target.expected_ordered_blocks().size(),"checkpoint-v2 target block count mismatch");
      for(std::size_t b=0;b<h.logical_blocks.size();++b)
        Require(h.logical_blocks[b].block_id==target.expected_ordered_blocks()[b].block_id &&
            h.logical_blocks[b].physical_site_ids==target.expected_ordered_blocks()[b].physical_site_ids,
            "checkpoint-v2 target partition mismatch");
      for(std::size_t s=0;s<target.shards().size();++s) {
        const auto &shard=target.shards()[s];
        const auto block=std::lower_bound(h.logical_blocks.begin(),h.logical_blocks.end(),shard.block_id,
            [](const auto &b,std::size_t id){return b.block_id<id;});
        Require(block!=h.logical_blocks.end() && block->block_id==shard.block_id && shard.begin.size()==3 && shard.extent.size()==3,
            "checkpoint-v2 target shard metadata is invalid");
        const auto shape=BuildTensorShape({block->extents[0],block->extents[1],block->extents[2]},DistributedScalarType::kComplex128);
        (void)BuildTensorIndexRange(shape,shard.begin,shard.extent);
        if(transport.logical_rank()==0 && !chunk_index)all_targets[block-h.logical_blocks.begin()].push_back(s);
        if(shard.owner_rank==transport.logical_rank()) {
          local_targets[block-h.logical_blocks.begin()].push_back(s);
          resident=ToSize(CheckedAdd(resident,CheckedMultiply(CheckedMultiply(CheckedMultiply(shard.extent[0],shard.extent[1]),shard.extent[2]),16)));
        }
      }
      for(auto &targets:all_targets)std::sort(targets.begin(),targets.end(),[&](auto a,auto b) {
        return target.shards()[a].owner_rank<target.shards()[b].owner_rank;
      });
      local_stats.owned_payload_bytes=resident;
      for(const auto &bond:h.schmidt_bonds)resident=ToSize(CheckedAdd(resident,CheckedMultiply(bond.spectrum_count,8)));
      if(resident>target.per_rank_resident_byte_limits().at(transport.logical_rank()))
        throw sam::local::ResourceLimit("checkpoint-v2 recovery resident limit exceeded");
      for(std::size_t s=0;s<target.shards().size();++s)if(target.shards()[s].owner_rank==transport.logical_rank()) {
        const auto &e=target.shards()[s].extent;
        local_payloads[s].emplace(ledger,ToSize(CheckedMultiply(CheckedMultiply(e[0],e[1]),e[2])));
      }
      for(const auto &bond:h.schmidt_bonds)bond_payloads.emplace_back(ledger,bond.spectrum_count);
    },"checkpoint-v2 recovery allocation failed");
    RecoveryReadWindow window(io,target.io_tile_bytes(),buffer,local_stats);
    const auto block_ordinal=[&](const LogicalChunkRecord &chunk) {
      const auto block=std::lower_bound(h.logical_blocks.begin(),h.logical_blocks.end(),chunk.block_id,
          [](const auto &b,std::size_t id){return b.block_id<id;});
      Require(block!=h.logical_blocks.end() && block->block_id==chunk.block_id,"checkpoint-v2 chunk block missing");
      return std::size_t(block-h.logical_blocks.begin());
    };
    const auto install=[&](const LogicalChunkRecord &chunk,const std::uint8_t *data) {
      const auto started=sam::benchmark::SteadyClockNanoseconds();
      const auto b=block_ordinal(chunk);
      for(auto s:local_targets[b])VisitRecoveryChunk(chunk,h.logical_blocks[b],target.shards()[s],
          [&](std::size_t source,std::size_t local,std::size_t count) {
            Require(local<=local_payloads[s]->size() && count<=local_payloads[s]->size()-local,
                "checkpoint-v2 recovery target write exceeds allocation");
            Require(source<=chunk.logical_count && count<=chunk.logical_count-source,
                "checkpoint-v2 recovery source range exceeds chunk");
            for(std::size_t i=0;i<count;++i) {
              double real=0,imag=0;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
              std::memcpy(&real,data+(source+i)*16,8);
              std::memcpy(&imag,data+(source+i)*16+8,8);
#else
              Reader reader(data+(source+i)*16,16);
              real=BitsDouble(reader.U64());imag=BitsDouble(reader.U64());
#endif
              Require(std::isfinite(real)&&std::isfinite(imag),"checkpoint-v2 target payload is nonfinite");
              (*local_payloads[s])[local+i]={real,imag};
            }
            filled[s]=ToSize(CheckedAdd(filled[s],count));return false;
          });
      local_stats.decode_nanoseconds+=sam::benchmark::SteadyClockNanoseconds()-started;
    };
    const auto digest_chunk=[&](const LogicalChunkRecord &chunk,const std::uint8_t *data,
        std::size_t ordinal,bool verifier) {
      const auto started=sam::benchmark::SteadyClockNanoseconds();
      const auto bytes=ToSize(chunk.payload_bytes);
      if(verifier) {
        full_sha->Update(data,bytes);
        if(document_sha)document_sha->Update(data,bytes);
      }
      chunk_sha->Reset();chunk_sha->Update(data,bytes);
      const auto digest=chunk_sha->Final();
      if(chunk_index) {
        Require(digest==chunk_index->Digest(ordinal),"checkpoint indexed chunk SHA mismatch");
        local_stats.checksum_nanoseconds+=sam::benchmark::SteadyClockNanoseconds()-started;
        return;
      }
      // Ordered compact receipts bind every owner read to the verifier's byte
      // stream without broadcasting a digest array for each file batch.
      std::array<std::uint8_t,40> record{};
      for(std::size_t b=0;b<8;++b)record[b]=std::uint8_t(std::uint64_t(ordinal)>>(8*b));
      std::copy(digest.begin(),digest.end(),record.begin()+8);
      bool verify_record=!verifier;
      if(verifier) {
        bool assigned=false;
        std::size_t previous=transport.logical_size();
        const auto b=block_ordinal(chunk);
        for(auto s:all_targets[b]) {
          const auto owner=target.shards()[s].owner_rank;
          if(owner==previous)continue;
          if(VisitRecoveryChunk(chunk,h.logical_blocks[b],target.shards()[s],
              [](std::size_t,std::size_t,std::size_t){return true;})) {
            owner_receipts[owner]->Update(record.data(),record.size());previous=owner;
            assigned=true;
            if(owner==0)verify_record=true;
          }
        }
        Require(assigned,"checkpoint-v2 chunk has no recovery owner");
      } else {
        owner_receipts[0]->Update(record.data(),record.size());
      }
      if(verify_record)Require(FnvBytes(data,bytes)==chunk.payload_checksum,
          "checkpoint-v2 published chunk checksum is invalid");
      local_stats.checksum_nanoseconds+=sam::benchmark::SteadyClockNanoseconds()-started;
    };
    progress("recovery_distributed_chunks");
    std::size_t owner_cursor=0;
    const auto needed=[&](std::size_t ordinal) {
      const auto &chunk=h.logical_chunks[ordinal];const auto b=block_ordinal(chunk);
      for(auto s:local_targets[b])if(VisitRecoveryChunk(chunk,h.logical_blocks[b],target.shards()[s],
          [](std::size_t,std::size_t,std::size_t){return true;}))return true;
      return false;
    };
    // Independent file cursors: a peer may read the tail while rank zero reads
    // the head. Limit each rank's work per round so I/O/allocation/FNV failures
    // reach collective agreement without waiting for the entire checkpoint.
    for(std::size_t first=0;chunk_index || first<h.logical_chunks.size();first+=batch_count) {
      const auto count=std::min(batch_count,h.logical_chunks.size()-first);
      run([&] {
        if(transport.logical_rank()==0 && !chunk_index) {
          const auto &last=h.logical_chunks[first+count-1];
          const auto end=published->payload_base+last.payload_offset+last.payload_bytes;
          for(std::size_t i=0;i<count;++i) {
            const auto &chunk=h.logical_chunks[first+i];
            const auto *data=window.Get(published->payload_base+chunk.payload_offset,ToSize(chunk.payload_bytes),end,true);
            digest_chunk(chunk,data,first+i,true);
            install(chunk,data);
            progress("recovery_distributed_chunks",ToSize(chunk.payload_offset+chunk.payload_bytes));
          }
        } else {
          std::size_t reads=0;
          while(owner_cursor<h.logical_chunks.size() && reads<batch_count) {
            if(!needed(owner_cursor)){++owner_cursor;continue;}
            auto stop=owner_cursor+1;
            while(stop<h.logical_chunks.size() && stop-owner_cursor<batch_count-reads && needed(stop))++stop;
            const auto &last=h.logical_chunks[stop-1];
            const auto end=published->payload_base+last.payload_offset+last.payload_bytes;
            for(;owner_cursor<stop;++owner_cursor,++reads) {
              const auto &chunk=h.logical_chunks[owner_cursor];
              const auto *data=window.Get(published->payload_base+chunk.payload_offset,ToSize(chunk.payload_bytes),end,false);
              digest_chunk(chunk,data,owner_cursor,false);
              install(chunk,data);
              progress("recovery_distributed_chunks",ToSize(local_stats.owned_chunk_read_bytes));
            }
          }
        }
      },"checkpoint-v2 parallel payload read failed");
      if(chunk_index) {
        FixedMetadataWords done,all_done;bool complete=false;
        run([&]{done={owner_cursor==h.logical_chunks.size()?1U:0U};},
            "checkpoint indexed progress preparation failed");
        const auto done_key=V2StreamingRecoveryKey(transport,target,phase++);
        run([&]{
          all_done=transport.ExchangeFixedWords(done_key,done,1);
          Require(all_done.size()==transport.logical_size(),"checkpoint indexed progress size mismatch");
          complete=std::all_of(all_done.begin(),all_done.end(),[](auto v){return v==1;});
        },"checkpoint indexed progress agreement failed");
        if(complete)break;
        first=0; // Indexed rounds follow owner work, not root's complete file.
      }
    }
    if(!chunk_index) {
    run([&] {
      if(transport.logical_rank()!=0)Require(owner_cursor==h.logical_chunks.size(),
          "checkpoint-v2 owner read cursor is incomplete");
      digests.resize(transport.logical_size()*4);
      if(transport.logical_rank()==0)for(std::size_t rank=0;rank<transport.logical_size();++rank) {
        const auto digest=owner_receipts[rank]->Final();
        for(std::size_t w=0;w<4;++w) {
          std::uint64_t word=0;
          for(std::size_t b=0;b<8;++b)word|=std::uint64_t(digest[w*8+b])<<(8*b);
          digests[rank*4+w]=word;
        }
      }
      progress("recovery_owner_read_complete",ToSize(local_stats.verifier_read_bytes+local_stats.owned_chunk_read_bytes));
    },"checkpoint-v2 owner receipt preparation failed");
    broadcast(digests);
    run([&] {
      if(transport.logical_rank()!=0) {
        const auto digest=owner_receipts[0]->Final();
        for(std::size_t b=0;b<32;++b)
          Require(digest[b]==std::uint8_t(digests[transport.logical_rank()*4+b/8]>>(8*(b%8))),
              "checkpoint-v2 owner chunks differ from verified stream");
      }
    },"checkpoint-v2 owner verification failed");
    } else {
      progress("recovery_owner_read_complete",ToSize(local_stats.owned_chunk_read_bytes));
    }
    progress("recovery_bonds");
    for(std::size_t b=0;b<h.schmidt_bonds.size();++b) {
      const auto &bond=h.schmidt_bonds[b];auto fnv=kFnvOffset;
      run([&]{if(chunk_index && transport.logical_rank()==0)chunk_sha->Reset();},
          "checkpoint bond digest preparation failed");
      for(std::size_t first=0;first<bond.spectrum_count;) {
        const auto count=std::min<std::size_t>({bond.spectrum_count-first,buffer.size()/8,131072});
        run([&] {
          digests.resize(count);
          if(transport.logical_rank()==0) {
            const auto offset=published->payload_base+bond.payload_offset+first*8;
            const auto *data=window.Get(offset,count*8,offset+count*8,!chunk_index);
            if(full_sha)full_sha->Update(data,count*8);
            if(chunk_index)chunk_sha->Update(data,count*8);
            if (document_sha) document_sha->Update(data,count*8);
            for(std::size_t j=0;j<count*8;++j){fnv^=data[j];fnv*=kFnvPrime;}
            Reader reader(data,count*8);for(auto &word:digests)word=reader.U64();
          }
        },"checkpoint-v2 bond read failed");
        broadcast(digests);
        run([&] {
          for(std::size_t i=0;i<count;++i){const auto value=BitsDouble(digests[i]);
            Require(std::isfinite(value)&&value>=0,"checkpoint-v2 recovered bond is invalid");bond_payloads[b][first+i]=value;}
        },"checkpoint-v2 bond decode failed");
        first+=count;
      }
      run([&]{if(transport.logical_rank()==0)Require(fnv==bond.spectrum_checksum,"checkpoint-v2 bond checksum is invalid");},
          "checkpoint-v2 bond verification failed");
      run([&]{if(chunk_index && transport.logical_rank()==0)
        Require(chunk_sha->Final()==chunk_index->Digest(h.logical_chunks.size()+b),
            "checkpoint indexed bond SHA mismatch");},"checkpoint indexed bond verification failed");
    }
    progress("recovery_sha_agreement");
    run([&] {
      if(full_sha)Require(full_sha->Final()==h.checksums.payload_sha256,
          "checkpoint-v2 published payload checksum is invalid");
      for(std::size_t s=0;s<local_payloads.size();++s)if(local_payloads[s]){
        Require(filled[s]==local_payloads[s]->size(),"checkpoint-v2 recovery shard coverage incomplete");
        local_checksums[s]=ComputeComplex128Checksum(local_payloads[s]->values());
      }
      Require(io.PublishedLength()==published->total_bytes,"checkpoint-v2 source length changed during recovery");
      std::array<std::uint8_t,kTrailerBytes> trailer{};
      ReadPublishedExact(io,published->total_bytes-kTrailerBytes,trailer.data(),trailer.size());
      Require(std::equal(h.checksums.header_sha256.begin(),h.checksums.header_sha256.end(),trailer.begin()) &&
          std::equal(h.checksums.payload_sha256.begin(),h.checksums.payload_sha256.end(),trailer.begin()+32),
          "checkpoint-v2 source identity changed during recovery");
      if (document_sha) {
        document_sha->Update(trailer.data(),trailer.size());
        Require(document_sha->Final() == *expected_file_sha256,
                "checkpoint-v2 file differs from expected bundle digest");
      }
      io.ClosePublishedReadback();opened=false;
      if(chunk_index){chunk_index->Finish();chunk_index.reset();}
      header=std::make_unique<CanonicalDistributedCheckpointV2Header>(std::move(published->header));
    },"checkpoint-v2 final payload verification failed");
  } catch (...) {
    progress("recovery_read_failed");
    if(opened)try{io.ClosePublishedReadback();}catch(...){}
    if(statistics)*statistics=local_stats;
    throw;
  }
  if(statistics)*statistics=local_stats;
  progress("recovery_read_agreement");

  progress("recovery_identity_agreement");
  FixedMetadataWords identity;
  std::optional<CollectiveOperationKey> identity_exchange_key;
  RunV2StreamingRecoveryPhase(
      transport, target, kV2StreamingRecoveryIdentityPreparationPhase,
      [&] {
        identity = ChecksumWords(header->checksums);
        identity_exchange_key = V2StreamingRecoveryKey(
            transport, target, kV2StreamingRecoveryIdentityExchangePhase);
      },
      "checkpoint-v2 recovery identity preparation failed");
  FixedMetadataWords identities;
  std::optional<CollectiveOperationKey> checksum_exchange_key;
  RunV2StreamingRecoveryPhase(
      transport, target, kV2StreamingRecoveryIdentityCompletionPhase,
      [&] {
        identities = transport.ExchangeFixedWords(
            *identity_exchange_key, identity, identity.size());
        Require(identities.size() ==
                    identity.size() * transport.logical_size(),
                "checkpoint-v2 recovery identity exchange is invalid");
        for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
          Require(std::equal(identity.begin(), identity.end(),
                             identities.begin() +
                                 static_cast<std::ptrdiff_t>(
                                     rank * identity.size())),
                  "checkpoint-v2 recovery files diverge across ranks");
        }
        checksum_exchange_key = V2StreamingRecoveryKey(
            transport, target, kV2StreamingRecoveryChecksumExchangePhase);
      },
      "checkpoint-v2 recovery identity exchange failed");

  FixedMetadataWords gathered_checksums;
  std::vector<std::uint64_t> shard_checksums;
  RunV2StreamingRecoveryPhase(
      transport, target, kV2StreamingRecoveryChecksumCompletionPhase,
      [&] {
        gathered_checksums = transport.ExchangeFixedWords(
            *checksum_exchange_key, local_checksums, local_checksums.size());
        Require(gathered_checksums.size() ==
                    local_checksums.size() * transport.logical_size(),
                "checkpoint-v2 target checksum exchange is invalid");
        shard_checksums.assign(target.shards().size(), 0);
        for (std::size_t shard = 0; shard < target.shards().size(); ++shard) {
          for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
            const auto value =
                gathered_checksums[rank * target.shards().size() + shard];
            if (rank == target.shards()[shard].owner_rank) {
              Require(value != 0,
                      "checkpoint-v2 target owner checksum is missing");
              shard_checksums[shard] = value;
            } else {
              Require(value == 0,
                      "checkpoint-v2 nonowner supplied a target checksum");
            }
          }
        }
      },
      "checkpoint-v2 target checksum exchange failed");

  progress("recovery_state_install");
  std::unique_ptr<DistributedBlockMps> state;
  RunV2StreamingRecoveryPhase(
      transport, target, kV2StreamingRecoveryStatePhase,
      [&] {
        std::vector<DistributedPartitionBlockInput> blocks;
        blocks.reserve(header->logical_blocks.size());
        for (const auto &block : header->logical_blocks) {
          blocks.push_back({block.block_id, block.physical_site_ids});
        }
        Require(blocks.size() == target.expected_ordered_blocks().size(),
                "checkpoint-v2 target partition size changed");
        for (std::size_t index = 0; index < blocks.size(); ++index) {
          Require(blocks[index].block_id ==
                          target.expected_ordered_blocks()[index].block_id &&
                      blocks[index].physical_site_ids ==
                          target.expected_ordered_blocks()[index]
                              .physical_site_ids,
                  "checkpoint-v2 target partition changed");
        }
        std::vector<LogicalTensorShard> manifest;
        std::vector<LeasedLocalTensorShardInput> locals;
        manifest.reserve(target.shards().size());
        for (std::size_t ordinal = 0; ordinal < target.shards().size();
             ++ordinal) {
          const auto &shard = target.shards()[ordinal];
          const auto block = std::find_if(
              header->logical_blocks.begin(), header->logical_blocks.end(),
              [&](const LogicalBlockRecord &candidate) {
                return candidate.block_id == shard.block_id;
              });
          Require(block != header->logical_blocks.end(),
                  "checkpoint-v2 target block is unknown");
          const auto shape = BuildTensorShape(
              {block->extents[0], block->extents[1], block->extents[2]},
              DistributedScalarType::kComplex128);
          const auto range =
              BuildTensorIndexRange(shape, shard.begin, shard.extent);
          const auto logical = BuildLogicalTensorShard(
              {shard.runtime_shard_id, shard.block_id, header->generation,
               shape, range, target.target_process_group_id(),
               shard.owner_rank, shard_checksums[ordinal]});
          manifest.push_back(logical);
          if (shard.owner_rank == transport.logical_rank()) {
            Require(local_payloads[ordinal].has_value(),
                    "checkpoint-v2 target payload is missing");
            locals.push_back(
                {shard.runtime_shard_id,
                 std::move(*local_payloads[ordinal])});
          }
        }
        std::vector<LeasedDistributedSchmidtBondInput> bonds;
        bonds.reserve(header->schmidt_bonds.size());
        for (std::size_t index = 0; index < header->schmidt_bonds.size();
             ++index) {
          bonds.push_back({header->schmidt_bonds[index].left_block_id,
                           header->schmidt_bonds[index].right_block_id,
                           std::move(bond_payloads[index])});
        }
        state = std::make_unique<DistributedBlockMps>(
            DistributedBlockMps::CreateFormalLeased(
                {header->provenance.partition_fingerprint,
                 header->partition_generation,
                 header->identity.source_circuit_fingerprint,
                 std::move(blocks)},
                header->generation, transport.logical_rank(),
                transport.logical_size(), std::move(manifest),
                std::move(locals), std::move(bonds), ledger));
      },
      "checkpoint-v2 target state construction failed");
  return {std::move(*state), std::move(*header)};
}

}  // namespace sam::distributed

#include "distributed/canonical_distributed_checkpoint.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

namespace sam::distributed {
namespace {

constexpr std::size_t kComplex128Bytes = 16;
constexpr std::size_t kSha256Bytes = 32;
constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
constexpr std::uint64_t kNormAlgorithmIdentity = 0x53414d4e4f524d31ULL;

std::uint64_t CheckedU64Add(std::uint64_t left, std::uint64_t right) {
  if (left > std::numeric_limits<std::uint64_t>::max() - right) {
    throw sam::local::ResourceLimit("checkpoint byte offset overflows");
  }
  return left + right;
}

std::uint64_t CheckedU64Multiply(std::uint64_t left, std::uint64_t right) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw sam::local::ResourceLimit("checkpoint byte count overflows");
  }
  return left * right;
}

std::uint64_t ToU64(std::size_t value) {
  if constexpr (sizeof(std::size_t) > sizeof(std::uint64_t)) {
    if (value > std::numeric_limits<std::uint64_t>::max()) {
      throw sam::local::ResourceLimit("checkpoint size is not representable");
    }
  }
  return static_cast<std::uint64_t>(value);
}

std::size_t ToSize(std::uint64_t value) {
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw sam::local::ResourceLimit("checkpoint size_t conversion overflows");
  }
  return static_cast<std::size_t>(value);
}

std::uint64_t DoubleBits(double value) noexcept {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

class ByteWriter final {
 public:
  void WriteU32(std::uint32_t value) {
    for (unsigned shift = 0; shift != 32; shift += 8) {
      bytes_.push_back(static_cast<std::uint8_t>(value >> shift));
    }
  }
  void WriteU64(std::uint64_t value) {
    for (unsigned shift = 0; shift != 64; shift += 8) {
      bytes_.push_back(static_cast<std::uint8_t>(value >> shift));
    }
  }
  void WriteString(const std::string &value) {
    WriteU64(ToU64(value.size()));
    bytes_.insert(bytes_.end(), value.begin(), value.end());
  }
  void WriteDouble(double value) { WriteU64(DoubleBits(value)); }
  void WriteRaw(const std::uint8_t *begin, std::size_t count) {
    bytes_.insert(bytes_.end(), begin, begin + count);
  }
  std::vector<std::uint8_t> Take() && { return std::move(bytes_); }

 private:
  std::vector<std::uint8_t> bytes_;
};

class ByteReader final {
 public:
  ByteReader(const std::vector<std::uint8_t> &bytes, std::size_t limit)
      : bytes_(bytes), limit_(limit) {
    if (limit > bytes.size()) Fail("checkpoint read limit is invalid");
  }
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
    const auto size = ToSize(ReadU64());
    Require(size);
    std::string value(bytes_.begin() + static_cast<std::ptrdiff_t>(offset_),
                      bytes_.begin() +
                          static_cast<std::ptrdiff_t>(offset_ + size));
    offset_ += size;
    return value;
  }
  std::size_t offset() const noexcept { return offset_; }

 private:
  [[noreturn]] static void Fail(const char *message) {
    throw sam::local::LocalInputError(message);
  }
  void Require(std::size_t count) const {
    if (count > limit_ - offset_) Fail("checkpoint bytes are truncated");
  }

  const std::vector<std::uint8_t> &bytes_;
  std::size_t limit_;
  std::size_t offset_ = 0;
};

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

struct BlockMetadata {
  std::size_t block_id;
  std::vector<std::size_t> sites;
  std::array<std::size_t, 3> extent;
  std::uint64_t payload_offset = 0;
  std::uint64_t element_count = 0;
};

std::vector<BlockMetadata> BuildBlocks(const DistributedBlockMps &state) {
  std::vector<BlockMetadata> blocks;
  for (const auto &partition_block :
       state.partition_identity()->ordered_blocks()) {
    const LogicalTensorShard *first = nullptr;
    for (const auto &shard : state.manifest()) {
      if (shard.block_id() == partition_block.block_id) {
        first = &shard;
        break;
      }
    }
    if (first == nullptr || first->global_shape().rank() != 3) {
      throw sam::local::LocalInputError(
          "checkpoint requires rank-three block tensors");
    }
    const auto &extent = first->global_shape().extents();
    blocks.push_back(
        {partition_block.block_id, partition_block.physical_site_ids,
         {extent[0], extent[1], extent[2]}, 0,
         ToU64(first->global_shape().element_count())});
  }
  return blocks;
}

void WriteRecord(ByteWriter *writer, const CanonicalOccurrenceRecord &record) {
  writer->WriteU64(ToU64(record.layer_ordinal()));
  writer->WriteU64(ToU64(record.gate_ordinal()));
  writer->WriteU64(ToU64(record.occurrence_ordinal()));
  writer->WriteU64(record.source_generation());
  writer->WriteU64(record.successor_generation());
  writer->WriteU64(record.logical_task_fingerprint());
  writer->WriteU32(static_cast<std::uint32_t>(record.decision_kind()));
  const auto &decision = record.decision();
  writer->WriteU64(ToU64(decision.full_rank()));
  writer->WriteU64(ToU64(decision.retained_rank()));
  writer->WriteU64(ToU64(decision.source_spectrum_bits().size()));
  for (const auto bits : decision.source_spectrum_bits()) writer->WriteU64(bits);
  writer->WriteDouble(static_cast<double>(decision.total_weight()));
  writer->WriteDouble(static_cast<double>(decision.kept_weight()));
  writer->WriteDouble(static_cast<double>(decision.discarded_weight()));
  writer->WriteDouble(decision.relative_discarded_weight());
  writer->WriteDouble(static_cast<double>(decision.renormalization_factor()));
  writer->WriteDouble(decision.minimum_retained_singular_value());
  writer->WriteU32(decision.tolerance_satisfied() ? 1U : 0U);
  writer->WriteU32(decision.hit_dmax() ? 1U : 0U);
  writer->WriteDouble(record.reconstruction_residual());
  writer->WriteU32(static_cast<std::uint32_t>(record.publication_class()));
  writer->WriteU64(record.canonical_fingerprint());
}

std::vector<std::uint8_t> SerializeHeader(
    const DistributedBlockMps &state, const VerifiedDistributedNorm &norm,
    const CanonicalOccurrenceJournal &journal,
    DistributedPublicationClass publication_class,
    const std::vector<BlockMetadata> &blocks, std::uint64_t header_bytes) {
  ByteWriter writer;
  writer.WriteRaw(kSamDistributedCheckpointMagic.data(),
                  kSamDistributedCheckpointMagic.size());
  writer.WriteU32(kSamDistributedCheckpointVersion);
  writer.WriteU64(header_bytes);
  writer.WriteString(state.source_circuit_fingerprint());
  writer.WriteU64(state.partition_identity()->partition_fingerprint());
  writer.WriteU64(state.partition_generation());
  writer.WriteU64(state.state_generation());
  writer.WriteU64(ToU64(blocks.size()));
  for (const auto &block : blocks) {
    writer.WriteU64(ToU64(block.block_id));
    writer.WriteU64(ToU64(block.sites.size()));
    for (const auto site : block.sites) writer.WriteU64(ToU64(site));
    writer.WriteU32(static_cast<std::uint32_t>(
        DistributedScalarType::kComplex128));
    for (const auto extent : block.extent) writer.WriteU64(ToU64(extent));
    writer.WriteU64(block.payload_offset);
    writer.WriteU64(block.element_count);
  }
  writer.WriteU64(ToU64(state.bonds().size()));
  for (const auto &bond : state.bonds()) {
    writer.WriteU64(ToU64(bond.left_block_id()));
    writer.WriteU64(ToU64(bond.right_block_id()));
    writer.WriteU64(ToU64(bond.singular_values().size()));
    for (const auto value : bond.singular_values()) writer.WriteDouble(value);
  }
  writer.WriteU64(norm.algorithm_identity());
  writer.WriteU64(norm.arithmetic_fingerprint());
  writer.WriteDouble(norm.norm2());
  writer.WriteDouble(norm.imaginary_residual());
  writer.WriteU32(static_cast<std::uint32_t>(publication_class));
  writer.WriteU64(journal.first_generation());
  writer.WriteU64(journal.final_generation());
  writer.WriteU64(journal.fingerprint());
  writer.WriteU64(ToU64(journal.records().size()));
  for (const auto &record : journal.records()) WriteRecord(&writer, record);
  return std::move(writer).Take();
}

std::uint64_t HashBytes(const std::vector<std::uint8_t> &bytes) noexcept {
  std::uint64_t hash = kFnvOffset;
  for (const auto byte : bytes) {
    hash ^= byte;
    hash *= kFnvPrime;
  }
  return hash;
}

std::size_t BlockOrdinal(const std::vector<BlockMetadata> &blocks,
                         std::size_t block_id) {
  for (std::size_t index = 0; index < blocks.size(); ++index) {
    if (blocks[index].block_id == block_id) return index;
  }
  throw sam::local::InternalFault("checkpoint shard block is unknown");
}

bool PublicationClassAccepts(DistributedPublicationClass aggregate,
                             DistributedPublicationClass record) noexcept {
  if (aggregate == DistributedPublicationClass::kDiagnosticOnly) return true;
  if (aggregate == DistributedPublicationClass::kExactPublishable) {
    return record == DistributedPublicationClass::kExactPublishable;
  }
  return record != DistributedPublicationClass::kDiagnosticOnly;
}

}  // namespace

CanonicalDistributedCheckpointPlan::CanonicalDistributedCheckpointPlan(
    std::uint64_t snapshot_fingerprint, std::uint64_t generation,
    std::uint64_t norm_arithmetic_fingerprint,
    std::uint64_t journal_fingerprint,
    DistributedPublicationClass publication_class,
    std::vector<std::uint8_t> encoded_header,
    std::vector<CanonicalPayloadInterval> local_intervals,
    std::uint64_t pre_trailer_bytes, std::uint64_t total_bytes,
    std::uint64_t fingerprint)
    : snapshot_fingerprint_(snapshot_fingerprint),
      generation_(generation),
      norm_arithmetic_fingerprint_(norm_arithmetic_fingerprint),
      journal_fingerprint_(journal_fingerprint),
      publication_class_(publication_class),
      encoded_header_(std::move(encoded_header)),
      local_intervals_(std::move(local_intervals)),
      pre_trailer_bytes_(pre_trailer_bytes),
      total_bytes_(total_bytes),
      fingerprint_(fingerprint) {}

std::uint64_t CanonicalDistributedCheckpointPlan::header_bytes()
    const noexcept {
  return encoded_header_.size();
}
std::uint64_t CanonicalDistributedCheckpointPlan::pre_trailer_bytes()
    const noexcept {
  return pre_trailer_bytes_;
}
std::uint64_t CanonicalDistributedCheckpointPlan::total_bytes() const noexcept {
  return total_bytes_;
}
std::uint64_t CanonicalDistributedCheckpointPlan::fingerprint() const noexcept {
  return fingerprint_;
}
const std::vector<CanonicalPayloadInterval> &
CanonicalDistributedCheckpointPlan::local_intervals() const noexcept {
  return local_intervals_;
}

CanonicalDistributedCheckpointPlan PlanCanonicalDistributedCheckpoint(
    const CommittedGenerationSnapshot &snapshot,
    const VerifiedDistributedNorm &norm,
    const CanonicalOccurrenceJournal &journal,
    DistributedPublicationClass publication_class,
    std::uint64_t native_offset_max) {
  if (!norm.valid() || norm.generation() != snapshot.generation() ||
      norm.snapshot_fingerprint() !=
          snapshot.canonical_identity_fingerprint() ||
      !std::isfinite(norm.norm2()) || norm.norm2() <= 0.0 ||
      !std::isfinite(norm.imaginary_residual()) ||
      journal.final_generation() != snapshot.generation() ||
      (journal.records().empty() &&
       journal.first_generation() != journal.final_generation())) {
    throw sam::local::LocalInputError(
        "canonical checkpoint authority binding is invalid");
  }
  for (const auto &record : journal.records()) {
    if (!PublicationClassAccepts(publication_class,
                                 record.publication_class())) {
      throw sam::local::LocalInputError(
          "canonical checkpoint publication class is inconsistent");
    }
  }
  auto blocks = BuildBlocks(snapshot.state());
  auto provisional = SerializeHeader(snapshot.state(), norm, journal,
                                     publication_class, blocks, 0);
  const auto header_bytes = ToU64(provisional.size());
  std::uint64_t payload_cursor = header_bytes;
  for (auto &block : blocks) {
    block.payload_offset = payload_cursor;
    payload_cursor = CheckedU64Add(
        payload_cursor,
        CheckedU64Multiply(block.element_count, kComplex128Bytes));
  }
  auto encoded_header = SerializeHeader(snapshot.state(), norm, journal,
                                        publication_class, blocks,
                                        header_bytes);
  if (encoded_header.size() != provisional.size()) {
    throw sam::local::InternalFault(
        "canonical checkpoint header length is unstable");
  }
  const auto total_bytes = CheckedU64Add(payload_cursor, kSha256Bytes);
  if (payload_cursor > std::numeric_limits<std::uint64_t>::max() / 8 ||
      total_bytes > native_offset_max) {
    throw sam::local::ResourceLimit(
        "canonical checkpoint exceeds native offset range");
  }

  std::vector<CanonicalPayloadInterval> local_intervals;
  for (const auto &local : snapshot.state().local_shards()) {
    const auto &logical = local.logical();
    const auto block_index = BlockOrdinal(blocks, logical.block_id());
    const auto &range = logical.logical_range();
    const auto &shape = logical.global_shape().extents();
    for (std::size_t first = 0; first < range.extent()[0]; ++first) {
      for (std::size_t second = 0; second < range.extent()[1]; ++second) {
        const auto global_first = range.begin()[0] + first;
        const auto global_second = range.begin()[1] + second;
        const auto global_element = CheckedU64Add(
            CheckedU64Multiply(
                CheckedU64Add(CheckedU64Multiply(ToU64(global_first),
                                                 ToU64(shape[1])),
                              ToU64(global_second)),
                ToU64(shape[2])),
            ToU64(range.begin()[2]));
        const auto local_element = sam::local::CheckedAdd(
            {sam::local::CheckedMultiply(
                 {sam::local::CheckedAdd(
                      {sam::local::CheckedMultiply(
                           {first, range.extent()[1]}),
                       second}),
                  range.extent()[2]})});
        const auto count = range.extent()[2];
        local_intervals.push_back(
            {block_index,
             CheckedU64Add(
                 blocks[block_index].payload_offset,
                 CheckedU64Multiply(global_element, kComplex128Bytes)),
             CheckedU64Multiply(ToU64(count), kComplex128Bytes),
             logical.shard_id(), local_element, count});
      }
    }
  }
  std::sort(local_intervals.begin(), local_intervals.end(),
            [](const auto &left, const auto &right) {
              return left.file_offset < right.file_offset;
            });
  for (std::size_t index = 1; index < local_intervals.size(); ++index) {
    if (CheckedU64Add(local_intervals[index - 1].file_offset,
                      local_intervals[index - 1].byte_count) >
        local_intervals[index].file_offset) {
      throw sam::local::InternalFault(
          "rank-local canonical checkpoint intervals overlap");
    }
  }
  const auto fingerprint = HashBytes(encoded_header);
  return CanonicalDistributedCheckpointPlan(
      snapshot.canonical_identity_fingerprint(), snapshot.generation(),
      norm.arithmetic_fingerprint(), journal.fingerprint(), publication_class,
      std::move(encoded_header), std::move(local_intervals), payload_cursor,
      total_bytes, fingerprint);
}

std::vector<std::uint8_t> EncodeCanonicalDistributedCheckpointHeader(
    const CanonicalDistributedCheckpointPlan &plan) {
  return plan.encoded_header_;
}

std::vector<CanonicalCheckpointByteFragment>
EncodeLocalCanonicalPayloadFragments(
    const CommittedGenerationSnapshot &snapshot,
    const CanonicalDistributedCheckpointPlan &plan) {
  if (plan.snapshot_fingerprint_ !=
          snapshot.canonical_identity_fingerprint() ||
      plan.generation_ != snapshot.generation()) {
    throw sam::local::LocalInputError(
        "canonical checkpoint plan is bound to another snapshot");
  }
  std::vector<CanonicalCheckpointByteFragment> fragments;
  fragments.reserve(plan.local_intervals_.size());
  for (const auto &interval : plan.local_intervals_) {
    const auto shard = std::find_if(
        snapshot.state().local_shards().begin(),
        snapshot.state().local_shards().end(),
        [&](const LocalTensorShard &candidate) {
          return candidate.logical().shard_id() == interval.runtime_shard_id;
        });
    if (shard == snapshot.state().local_shards().end() ||
        interval.local_element_offset > shard->payload().size() ||
        interval.element_count >
            shard->payload().size() - interval.local_element_offset) {
      throw sam::local::InternalFault(
          "canonical checkpoint local payload interval is invalid");
    }
    ByteWriter writer;
    for (std::size_t index = 0; index < interval.element_count; ++index) {
      const auto value =
          shard->payload()[interval.local_element_offset + index];
      if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
        throw sam::local::NumericalFailure(
            "canonical checkpoint payload is nonfinite");
      }
      writer.WriteDouble(value.real());
      writer.WriteDouble(value.imag());
    }
    auto bytes = std::move(writer).Take();
    if (bytes.size() != interval.byte_count) {
      throw sam::local::InternalFault(
          "canonical checkpoint fragment length is inconsistent");
    }
    fragments.push_back({interval.file_offset, std::move(bytes)});
  }
  return fragments;
}

std::array<std::uint8_t, 32> ComputeCanonicalCheckpointSha256Streaming(
    std::uint64_t size, std::size_t tile_bytes,
    const std::function<void(std::uint64_t, std::uint8_t *, std::size_t)> &
        read_exact) {
  if (tile_bytes == 0 || !read_exact) {
    throw sam::local::LocalInputError(
        "checkpoint SHA-256 readback tile is invalid");
  }
  std::vector<std::uint8_t> tile(
      static_cast<std::size_t>(std::min<std::uint64_t>(size, tile_bytes)));
  Sha256 hash;
  std::uint64_t offset = 0;
  while (offset != size) {
    const auto count = static_cast<std::size_t>(
        std::min<std::uint64_t>(size - offset, tile_bytes));
    read_exact(offset, tile.data(), count);
    hash.Update(tile.data(), count);
    offset += count;
  }
  return hash.Final();
}

}  // namespace sam::distributed

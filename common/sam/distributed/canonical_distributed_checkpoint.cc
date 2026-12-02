#include "contracts/sha256_stream.h"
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
  void WriteU64(std::uint64_t value) {
    for (unsigned shift = 0; shift != 64; shift += 8) {
      bytes_.push_back(static_cast<std::uint8_t>(value >> shift));
    }
  }
  void WriteDouble(double value) { WriteU64(DoubleBits(value)); }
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

using Sha256 = ::sam::detail::Sha256State;

struct BlockMetadata {
  std::size_t block_id;
  std::vector<std::size_t> sites;
  std::array<std::size_t, 3> extent;
  std::uint64_t payload_offset = 0;
  std::uint64_t element_count = 0;
};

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

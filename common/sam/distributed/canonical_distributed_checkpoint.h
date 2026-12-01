#ifndef SAM_DISTRIBUTED_CANONICAL_DISTRIBUTED_CHECKPOINT_H_
#define SAM_DISTRIBUTED_CANONICAL_DISTRIBUTED_CHECKPOINT_H_

#include "distributed/distributed_publication_types.h"
#include "distributed/tensor_shard.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace sam::distributed {

inline constexpr std::array<std::uint8_t, 8>
    kSamDistributedCheckpointMagic{'S', 'A', 'M', 'D', 'P', 'C', '1', 0};
inline constexpr std::uint32_t kSamDistributedCheckpointVersion = 1;

/// One local row segment mapped into the canonical global payload stream.
struct CanonicalPayloadInterval {
  std::size_t block_ordinal;
  std::uint64_t file_offset;
  std::uint64_t byte_count;
  std::size_t runtime_shard_id;
  std::size_t local_element_offset;
  std::size_t element_count;
};

/// Owned bytes for one positional write; offsets never enter the file grammar.
struct CanonicalCheckpointByteFragment {
  std::uint64_t file_offset;
  std::vector<std::uint8_t> bytes;
};

/// Immutable canonical layout plus rank-local positional-write intervals.
class CanonicalDistributedCheckpointPlan final {
 public:
  CanonicalDistributedCheckpointPlan(
      const CanonicalDistributedCheckpointPlan &) = default;
  CanonicalDistributedCheckpointPlan &operator=(
      const CanonicalDistributedCheckpointPlan &) = default;
  CanonicalDistributedCheckpointPlan(
      CanonicalDistributedCheckpointPlan &&) noexcept = default;
  CanonicalDistributedCheckpointPlan &operator=(
      CanonicalDistributedCheckpointPlan &&) noexcept = default;

  std::uint64_t header_bytes() const noexcept;
  std::uint64_t pre_trailer_bytes() const noexcept;
  std::uint64_t total_bytes() const noexcept;
  std::uint64_t fingerprint() const noexcept;
  const std::vector<CanonicalPayloadInterval> &local_intervals()
      const noexcept;

 private:
  CanonicalDistributedCheckpointPlan(
      std::uint64_t snapshot_fingerprint, std::uint64_t generation,
      std::uint64_t norm_arithmetic_fingerprint,
      std::uint64_t journal_fingerprint,
      DistributedPublicationClass publication_class,
      std::vector<std::uint8_t> encoded_header,
      std::vector<CanonicalPayloadInterval> local_intervals,
      std::uint64_t pre_trailer_bytes, std::uint64_t total_bytes,
      std::uint64_t fingerprint);
  friend CanonicalDistributedCheckpointPlan
  PlanCanonicalDistributedCheckpoint(
      const CommittedGenerationSnapshot &, const VerifiedDistributedNorm &,
      const CanonicalOccurrenceJournal &, DistributedPublicationClass,
      std::uint64_t);
  friend std::vector<std::uint8_t>
  EncodeCanonicalDistributedCheckpointHeader(
      const CanonicalDistributedCheckpointPlan &);
  friend std::vector<CanonicalCheckpointByteFragment>
  EncodeLocalCanonicalPayloadFragments(
      const CommittedGenerationSnapshot &,
      const CanonicalDistributedCheckpointPlan &);
  friend VerifiedDistributedCheckpoint PublishDistributedCheckpoint(
      const CommittedGenerationSnapshot &, const VerifiedDistributedNorm &,
      const CanonicalDistributedCheckpointPlan &,
      const CanonicalOccurrenceJournal &, DistributedPublicationClass,
      CollectiveTransport &, DistributedCheckpointIo &, std::size_t);

  std::uint64_t snapshot_fingerprint_;
  std::uint64_t generation_;
  std::uint64_t norm_arithmetic_fingerprint_;
  std::uint64_t journal_fingerprint_;
  DistributedPublicationClass publication_class_;
  std::vector<std::uint8_t> encoded_header_;
  std::vector<CanonicalPayloadInterval> local_intervals_;
  std::uint64_t pre_trailer_bytes_;
  std::uint64_t total_bytes_;
  std::uint64_t fingerprint_;
};

CanonicalDistributedCheckpointPlan PlanCanonicalDistributedCheckpoint(
    const CommittedGenerationSnapshot &snapshot,
    const VerifiedDistributedNorm &norm,
    const CanonicalOccurrenceJournal &journal,
    DistributedPublicationClass publication_class,
    std::uint64_t native_offset_max);

std::vector<std::uint8_t> EncodeCanonicalDistributedCheckpointHeader(
    const CanonicalDistributedCheckpointPlan &plan);

std::vector<CanonicalCheckpointByteFragment>
EncodeLocalCanonicalPayloadFragments(
    const CommittedGenerationSnapshot &snapshot,
    const CanonicalDistributedCheckpointPlan &plan);

std::array<std::uint8_t, 32> ComputeCanonicalCheckpointSha256(
    const std::uint8_t *data, std::size_t size) noexcept;

/// Computes SHA-256 through bounded positional reads without whole-file staging.
std::array<std::uint8_t, 32> ComputeCanonicalCheckpointSha256Streaming(
    std::uint64_t size, std::size_t tile_bytes,
    const std::function<void(std::uint64_t, std::uint8_t *, std::size_t)> &
        read_exact);

/// Full-buffer validator used by byte oracles; production recovery is streaming.
void ValidateCanonicalDistributedCheckpointBytes(
    const std::vector<std::uint8_t> &bytes);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_CANONICAL_DISTRIBUTED_CHECKPOINT_H_

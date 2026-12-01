#ifndef SAM_PLATFORM_ZN_CHECKPOINT_CHUNKS_H_
#define SAM_PLATFORM_ZN_CHECKPOINT_CHUNKS_H_

#include "contracts/sha256_stream.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace sam::platform::detail {

inline constexpr std::size_t kZnCheckpointChunkBytes = 1U << 20;

constexpr std::uint64_t ZnCheckpointChunkCount(std::uint64_t bytes) noexcept {
  return bytes / kZnCheckpointChunkBytes + (bytes % kZnCheckpointChunkBytes != 0);
}

inline std::size_t PlanZnCheckpointChunks(std::size_t payload_bytes,
                                         std::size_t existing_metadata_bytes,
                                         std::size_t metadata_budget_bytes) {
  const auto chunks = static_cast<std::size_t>(ZnCheckpointChunkCount(payload_bytes));
  // Allow 67 serialized bytes per digest (hex, quotes and comma) plus the
  // fixed fields. Match the writer's 8x admission for JSON and its serialization.
  const auto index_bytes = local::CheckedMultiply({8, local::CheckedAdd({
      128, local::CheckedMultiply({chunks, 67})})});
  if (local::CheckedAdd({existing_metadata_bytes, index_bytes}) > metadata_budget_bytes) {
    throw local::ResourceLimit("Zn checkpoint chunk index exceeds metadata admission");
  }
  return chunks;
}

class ZnCheckpointPayloadHash {
 public:
  template<class Emit>
  void Update(const std::uint8_t* data, std::size_t size, const Emit& emit) {
    whole_.Update(data, size);
    while (size != 0) {
      const auto copied = std::min(size, kZnCheckpointChunkBytes - chunk_bytes_);
      chunk_.Update(data, copied);
      chunk_bytes_ += copied;
      if (chunk_bytes_ == kZnCheckpointChunkBytes) {
        emit(chunk_.Final());
        chunk_ = {};
        chunk_bytes_ = 0;
      }
      data += copied;
      size -= copied;
    }
  }

  template<class Emit>
  sam::Sha256Digest Final(const Emit& emit) {
    if (chunk_bytes_ != 0) {
      emit(chunk_.Final());
    }
    return whole_.Final();
  }

 private:
  sam::detail::Sha256State whole_;
  sam::detail::Sha256State chunk_;
  std::size_t chunk_bytes_ = 0;
};

}  // namespace sam::platform::detail
#endif  // SAM_PLATFORM_ZN_CHECKPOINT_CHUNKS_H_

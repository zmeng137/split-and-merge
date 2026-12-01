#ifndef SAM_DISTRIBUTED_CHECKPOINT_WRITE_TILES_H_
#define SAM_DISTRIBUTED_CHECKPOINT_WRITE_TILES_H_

#include "local/local_errors.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace sam::distributed::detail {

/// A rank-owned interval; sorted file offsets need not share source storage.
struct CheckpointWriteFragment final {
  std::uint64_t file_offset;
  std::size_t local_shard_ordinal;
  std::size_t local_element_offset;
  std::size_t element_count;
};

struct CheckpointWriteCursor final {
  std::size_t fragment_ordinal = 0;
  std::size_t fragment_element_offset = 0;
};

/// A bounded contiguous file interval borrowing an immutable fragment plan.
/// Encoding starts at begin and consumes element_count elements across shards.
struct CheckpointWriteTile final {
  std::uint64_t file_offset = 0;
  CheckpointWriteCursor begin;
  std::size_t element_count = 0;
};

/// Checked SAMDPC2 complex128 byte position, independent of host endianness.
inline std::uint64_t CheckpointElementOffset(std::uint64_t base,
                                             std::size_t elements) {
  if (elements > (std::numeric_limits<std::uint64_t>::max() - base) / 16) {
    throw sam::local::LocalInputError("checkpoint-v2 tile offset overflows");
  }
  return base + static_cast<std::uint64_t>(elements) * 16;
}

/// Coalesces adjacent file fragments without allocating segment metadata.
/// Does not fill gaps, move ownership, or exceed the caller's buffer capacity.
inline bool NextCheckpointWriteTile(
    const std::vector<CheckpointWriteFragment> &fragments,
    std::size_t maximum_elements, CheckpointWriteCursor *cursor,
    CheckpointWriteTile *tile) {
  if (cursor == nullptr || tile == nullptr || maximum_elements == 0) {
    throw sam::local::LocalInputError("checkpoint-v2 encode cursor is invalid");
  }
  if (cursor->fragment_ordinal == fragments.size() &&
      cursor->fragment_element_offset == 0) return false;
  if (cursor->fragment_ordinal >= fragments.size()) {
    throw sam::local::LocalInputError("checkpoint-v2 fragment cursor is invalid");
  }
  *tile = {CheckpointElementOffset(
               fragments[cursor->fragment_ordinal].file_offset,
               cursor->fragment_element_offset), *cursor, 0};
  while (cursor->fragment_ordinal < fragments.size() &&
         tile->element_count < maximum_elements) {
    const auto &fragment = fragments[cursor->fragment_ordinal];
    if (cursor->fragment_element_offset >= fragment.element_count) {
      throw sam::local::LocalInputError("checkpoint-v2 fragment is empty or exhausted");
    }
    const auto position = CheckpointElementOffset(
        fragment.file_offset, cursor->fragment_element_offset);
    const auto end = CheckpointElementOffset(tile->file_offset, tile->element_count);
    if (position != end) break;
    const auto count = std::min(maximum_elements - tile->element_count,
        fragment.element_count - cursor->fragment_element_offset);
    // Validate the exclusive end before modifying the caller's cursor.
    CheckpointElementOffset(position, count);
    tile->element_count += count;
    cursor->fragment_element_offset += count;
    if (cursor->fragment_element_offset == fragment.element_count) {
      ++cursor->fragment_ordinal;
      cursor->fragment_element_offset = 0;
    }
  }
  return true;
}

}  // namespace sam::distributed::detail

#endif  // SAM_DISTRIBUTED_CHECKPOINT_WRITE_TILES_H_

#include "local/fixed_partition_layout_sequence.h"

#include "local/local_errors.h"

#include <limits>
#include <string>
#include <utility>

namespace sam::local {

FixedPartitionLayoutSequence::FixedPartitionLayoutSequence(
    std::vector<std::size_t> layout) {
  layouts_.push_back(std::move(layout));
}

const std::vector<std::vector<std::size_t>> &
FixedPartitionLayoutSequence::layouts() const noexcept {
  return layouts_;
}

std::size_t FixedPartitionLayoutSequence::transition_count() const noexcept {
  return layouts_.empty() ? 0 : layouts_.size() - 1;
}

FixedPartitionLayoutSequence NormalizeFixedPartitionLayouts(
    const std::vector<std::size_t> &source,
    const std::vector<std::size_t> &target, std::size_t num_sites) {
  const auto require_valid_layout = [num_sites](
                                        const std::vector<std::size_t> &layout,
                                        const char *name) {
    if (layout.empty()) {
      throw LocalInputError(std::string(name) + " partition is empty");
    }
    std::size_t total = 0;
    for (const std::size_t block_size : layout) {
      if (block_size == 0) {
        throw LocalInputError(std::string(name) +
                              " partition contains an empty block");
      }
      if (block_size > std::numeric_limits<std::size_t>::max() - total) {
        throw LocalInputError(std::string(name) +
                              " partition site count overflows size_t");
      }
      total += block_size;
    }
    if (total != num_sites) {
      throw LocalInputError(std::string(name) +
                            " partition site count does not match num_sites");
    }
  };

  require_valid_layout(source, "source");
  require_valid_layout(target, "target");
  if (source != target) {
    throw LocalInputError(
        "fixed partition normalization requires identical layouts");
  }
  return FixedPartitionLayoutSequence(source);
}

}  // namespace sam::local

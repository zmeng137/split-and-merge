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

}  // namespace sam::local

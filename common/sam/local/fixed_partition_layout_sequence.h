#ifndef SAM_LOCAL_FIXED_PARTITION_LAYOUT_SEQUENCE_H_
#define SAM_LOCAL_FIXED_PARTITION_LAYOUT_SEQUENCE_H_

#include <cstddef>
#include <vector>

namespace sam::local {

/**
 * @brief Immutable normalization result for a fixed P-to-P layout request.
 *
 * A successful sequence owns exactly one layout and has no transitions.
 */
class FixedPartitionLayoutSequence {
 public:
  const std::vector<std::vector<std::size_t>> &layouts() const noexcept;
  std::size_t transition_count() const noexcept;

 private:

  explicit FixedPartitionLayoutSequence(std::vector<std::size_t> layout);

  std::vector<std::vector<std::size_t>> layouts_;
};

}  // namespace sam::local

#endif  // SAM_LOCAL_FIXED_PARTITION_LAYOUT_SEQUENCE_H_

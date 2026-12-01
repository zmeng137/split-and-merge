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
  friend FixedPartitionLayoutSequence NormalizeFixedPartitionLayouts(
      const std::vector<std::size_t> &, const std::vector<std::size_t> &,
      std::size_t);

  explicit FixedPartitionLayoutSequence(std::vector<std::size_t> layout);

  std::vector<std::vector<std::size_t>> layouts_;
};

/**
 * @brief Validates and folds an exact fixed-partition P-to-P request.
 * @throws LocalInputError for malformed or different layouts.
 */
FixedPartitionLayoutSequence NormalizeFixedPartitionLayouts(
    const std::vector<std::size_t> &source,
    const std::vector<std::size_t> &target, std::size_t num_sites);

}  // namespace sam::local

#endif  // SAM_LOCAL_FIXED_PARTITION_LAYOUT_SEQUENCE_H_

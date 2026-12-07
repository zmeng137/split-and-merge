#ifndef SAM_LOCAL_REGROUPING_PLAN_H_
#define SAM_LOCAL_REGROUPING_PLAN_H_

#include <cstddef>
#include <vector>

namespace sam::local {

struct SourceSplit {
  std::size_t source_block_index;
  std::vector<std::size_t> refinement_segments;

  bool operator==(const SourceSplit &other) const {
    return source_block_index == other.source_block_index &&
           refinement_segments == other.refinement_segments;
  }
};

struct TargetMerge {
  std::size_t refinement_begin;
  std::size_t refinement_count;

  bool operator==(const TargetMerge &other) const {
    return refinement_begin == other.refinement_begin &&
           refinement_count == other.refinement_count;
  }
};

/// Immutable topology-only refinement/coarsening plan.
class RegroupingPlan {
 public:
  const std::vector<std::size_t> &source_partition() const;
  const std::vector<std::size_t> &target_partition() const;
  const std::vector<std::size_t> &refinement_partition() const;
  const std::vector<SourceSplit> &source_splits() const;
  const std::vector<TargetMerge> &target_merges() const;

 private:
  friend RegroupingPlan BuildRegroupingPlan(
      const std::vector<std::size_t> &,
      const std::vector<std::size_t> &);

  RegroupingPlan(std::vector<std::size_t> source_partition,
                 std::vector<std::size_t> target_partition,
                 std::vector<std::size_t> refinement_partition,
                 std::vector<SourceSplit> source_splits,
                 std::vector<TargetMerge> target_merges);

  std::vector<std::size_t> source_partition_;
  std::vector<std::size_t> target_partition_;
  std::vector<std::size_t> refinement_partition_;
  std::vector<SourceSplit> source_splits_;
  std::vector<TargetMerge> target_merges_;
};

RegroupingPlan BuildRegroupingPlan(
    const std::vector<std::size_t> &source_partition,
    const std::vector<std::size_t> &target_partition);

}  // namespace sam::local

#endif  // SAM_LOCAL_REGROUPING_PLAN_H_

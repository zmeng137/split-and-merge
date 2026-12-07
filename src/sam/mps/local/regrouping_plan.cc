#include "mps/local/regrouping_plan.h"

#include "core/local_errors.h"
#include "linalg/memory_budget.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace sam::local {
namespace {

std::vector<std::size_t> PartitionBoundaries(
    const std::vector<std::size_t> &partition) {
  if (partition.empty()) {
    throw LocalInputError("a regrouping partition must not be empty");
  }
  std::vector<std::size_t> boundaries;
  boundaries.reserve(partition.size() + 1);
  boundaries.push_back(0);
  std::size_t prefix = 0;
  for (const std::size_t part : partition) {
    if (part == 0) {
      throw LocalInputError("regrouping partition entries must be positive");
    }
    prefix = CheckedAdd({prefix, part});
    boundaries.push_back(prefix);
  }
  return boundaries;
}

std::size_t BoundaryIndex(const std::vector<std::size_t> &boundaries,
                          std::size_t value) {
  const auto found = std::lower_bound(boundaries.begin(), boundaries.end(),
                                      value);
  if (found == boundaries.end() || *found != value) {
    throw InternalFault("partition boundary is missing from its union");
  }
  return static_cast<std::size_t>(found - boundaries.begin());
}

}  // namespace

RegroupingPlan::RegroupingPlan(
    std::vector<std::size_t> source_partition,
    std::vector<std::size_t> target_partition,
    std::vector<std::size_t> refinement_partition,
    std::vector<SourceSplit> source_splits,
    std::vector<TargetMerge> target_merges)
    : source_partition_(std::move(source_partition)),
      target_partition_(std::move(target_partition)),
      refinement_partition_(std::move(refinement_partition)),
      source_splits_(std::move(source_splits)),
      target_merges_(std::move(target_merges)) {}

const std::vector<std::size_t> &RegroupingPlan::source_partition() const {
  return source_partition_;
}

const std::vector<std::size_t> &RegroupingPlan::target_partition() const {
  return target_partition_;
}

const std::vector<std::size_t> &RegroupingPlan::refinement_partition() const {
  return refinement_partition_;
}

const std::vector<SourceSplit> &RegroupingPlan::source_splits() const {
  return source_splits_;
}

const std::vector<TargetMerge> &RegroupingPlan::target_merges() const {
  return target_merges_;
}

RegroupingPlan BuildRegroupingPlan(
    const std::vector<std::size_t> &source_partition,
    const std::vector<std::size_t> &target_partition) {
  const std::vector<std::size_t> source_boundaries =
      PartitionBoundaries(source_partition);
  const std::vector<std::size_t> target_boundaries =
      PartitionBoundaries(target_partition);
  if (source_boundaries.back() != target_boundaries.back()) {
    throw LocalInputError(
        "source and target partitions must cover the same site count");
  }

  std::vector<std::size_t> refinement_boundaries;
  refinement_boundaries.reserve(source_boundaries.size() +
                                target_boundaries.size());
  std::set_union(source_boundaries.begin(), source_boundaries.end(),
                 target_boundaries.begin(), target_boundaries.end(),
                 std::back_inserter(refinement_boundaries));
  std::vector<std::size_t> refinement_partition;
  refinement_partition.reserve(refinement_boundaries.size() - 1);
  for (std::size_t index = 1; index < refinement_boundaries.size(); ++index) {
    refinement_partition.push_back(refinement_boundaries[index] -
                                   refinement_boundaries[index - 1]);
  }

  std::vector<SourceSplit> source_splits;
  source_splits.reserve(source_partition.size());
  for (std::size_t block = 0; block < source_partition.size(); ++block) {
    const std::size_t begin =
        BoundaryIndex(refinement_boundaries, source_boundaries[block]);
    const std::size_t end =
        BoundaryIndex(refinement_boundaries, source_boundaries[block + 1]);
    source_splits.push_back(
        SourceSplit{block,
                    std::vector<std::size_t>(refinement_partition.begin() +
                                                 static_cast<std::ptrdiff_t>(begin),
                                             refinement_partition.begin() +
                                                 static_cast<std::ptrdiff_t>(end))});
  }

  std::vector<TargetMerge> target_merges;
  target_merges.reserve(target_partition.size());
  for (std::size_t block = 0; block < target_partition.size(); ++block) {
    const std::size_t begin =
        BoundaryIndex(refinement_boundaries, target_boundaries[block]);
    const std::size_t end =
        BoundaryIndex(refinement_boundaries, target_boundaries[block + 1]);
    target_merges.push_back(TargetMerge{begin, end - begin});
  }

  return RegroupingPlan(source_partition, target_partition,
                        std::move(refinement_partition),
                        std::move(source_splits), std::move(target_merges));
}

}  // namespace sam::local

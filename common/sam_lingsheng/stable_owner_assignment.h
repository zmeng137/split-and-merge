#ifndef SAM_LINGSHENG_STABLE_OWNER_ASSIGNMENT_H_
#define SAM_LINGSHENG_STABLE_OWNER_ASSIGNMENT_H_

#include "resource/checked_arithmetic.h"
#include "local/local_errors.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace sam::lingsheng {
struct StablePartitionOwners {
  std::vector<std::size_t> widths;
  std::vector<std::uint64_t> owners;
};
namespace detail {
using OwnerInterval = std::pair<std::uint64_t, std::uint64_t>;
using OwnerCost = std::vector<std::int64_t>;
inline OwnerCost CombineOwnerCost(const OwnerCost& a, const OwnerCost& b, bool subtract) {
  OwnerCost result(a.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    auto rhs = b[i];
    if (subtract) {
      if (rhs == std::numeric_limits<std::int64_t>::min())
        throw local::ResourceLimit("owner assignment score overflow");
      rhs = -rhs;
    }
    if ((rhs > 0 && a[i] > std::numeric_limits<std::int64_t>::max() - rhs) ||
        (rhs < 0 && a[i] < std::numeric_limits<std::int64_t>::min() - rhs))
      throw local::ResourceLimit("owner assignment score overflow");
    result[i] = a[i] + rhs;
  }
  return result;
}
inline std::vector<OwnerInterval> OwnerIntervals(const std::vector<std::size_t>& widths) {
  std::uint64_t begin = 0;
  std::vector<OwnerInterval> result;
  for (const auto width : widths) {
    if (!width) throw local::LocalInputError("owner partition has an empty block");
    const auto end = resource::CheckedAddU64({begin, width});
    if (end > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
      throw local::ResourceLimit("owner interval exceeds score representation");
    result.emplace_back(begin, end); begin = end;
  }
  if (result.empty()) throw local::LocalInputError("owner partition is empty");
  return result;
}
inline std::vector<std::uint64_t> MatchResidentOwners(
    const std::vector<OwnerInterval>& source, const std::vector<OwnerInterval>& target,
    const std::map<OwnerInterval, std::set<std::uint64_t>>& history) {
  const auto rows = target.size(), columns = source.size(), components = rows + 2;
  // Hungarian assignment in a lexicographically ordered additive cost group.
  // All zero-overlap edges remain legal, so K slots suffice for any partition.
  // Costs: maximum total overlap, then exact-interval reuse, then rightmost
  // owner for each target in physical order. No exponentially weighted integer.
  const auto cost = [&](std::size_t i, std::size_t j) {
    OwnerCost result(components, 0);
    const auto begin = std::max(source[j].first, target[i].first);
    const auto end = std::min(source[j].second, target[i].second);
    result[0] = -static_cast<std::int64_t>(end > begin ? end - begin : 0);
    const auto prior = history.find(target[i]);
    result[1] = prior != history.end() && prior->second.count(j + 1) ? -1 : 0;
    result[i + 2] = -static_cast<std::int64_t>(j + 1);
    return result;
  };
  std::vector<OwnerCost> u(rows + 1, OwnerCost(components)), v(columns + 1, OwnerCost(components));
  std::vector<std::size_t> p(columns + 1), way(columns + 1);
  for (std::size_t row = 1; row <= rows; ++row) {
    p[0] = row;
    std::size_t column = 0;
    std::vector<std::optional<OwnerCost>> minimum(columns + 1);
    std::vector<bool> used(columns + 1, false);
    do {
      used[column] = true;
      const auto active = p[column];
      std::optional<OwnerCost> delta;
      std::size_t next = 0;
      for (std::size_t j = 1; j <= columns; ++j) if (!used[j]) {
        const auto current = CombineOwnerCost(CombineOwnerCost(cost(active - 1, j - 1), u[active], true), v[j], true);
        if (!minimum[j] || current < *minimum[j]) { minimum[j] = current; way[j] = column; }
        if (!delta || *minimum[j] < *delta) { delta = minimum[j]; next = j; }
      }
      if (!delta) throw local::InternalFault("complete owner assignment has no augmenting path");
      for (std::size_t j = 0; j <= columns; ++j) {
        if (used[j]) {
          u[p[j]] = CombineOwnerCost(u[p[j]], *delta, false);
          v[j] = CombineOwnerCost(v[j], *delta, true);
        } else if (minimum[j]) minimum[j] = CombineOwnerCost(*minimum[j], *delta, true);
      }
      column = next;
    } while (p[column] != 0);
    do {
      const auto previous = way[column];
      p[column] = p[previous]; column = previous;
    } while (column != 0);
  }
  std::vector<std::uint64_t> result(rows);
  for (std::size_t j = 1; j <= columns; ++j) if (p[j]) result[p[j] - 1] = j;
  return result;
}
}  // namespace detail

/** Freeze all candidate mappings together, independently of transition order.
 * The first lexicographic maximum-block partition defines physical owner slots.
 * Owner identity is (partition, interval); exact interval reuse is preferred,
 * not required, because a universal interval-only K-coloring need not exist.
 */
inline std::vector<StablePartitionOwners> BuildStableOwnerAssignments(
    std::vector<std::vector<std::size_t>> partitions) {
  if (partitions.empty()) throw local::LocalInputError("no resident owner partitions");
  std::sort(partitions.begin(), partitions.end());
  partitions.erase(std::unique(partitions.begin(), partitions.end()), partitions.end());
  std::size_t anchor = 0;
  std::vector<std::vector<detail::OwnerInterval>> intervals;
  for (std::size_t i = 0; i < partitions.size(); ++i) {
    intervals.push_back(detail::OwnerIntervals(partitions[i]));
    if (intervals[i].back().second != intervals.front().back().second)
      throw local::LocalInputError("resident partitions cover different site counts");
    if (partitions[i].size() > partitions[anchor].size()) anchor = i;
  }
  std::map<detail::OwnerInterval, std::set<std::uint64_t>> history;
  std::vector<StablePartitionOwners> result(partitions.size());
  result[anchor].widths = partitions[anchor];
  for (std::size_t j = 0; j < partitions[anchor].size(); ++j) {
    result[anchor].owners.push_back(j + 1);
    history[intervals[anchor][j]].insert(j + 1);
  }
  for (std::size_t i = 0; i < partitions.size(); ++i) if (i != anchor) {
    result[i] = {partitions[i], detail::MatchResidentOwners(intervals[anchor], intervals[i], history)};
    for (std::size_t j = 0; j < result[i].owners.size(); ++j)
      history[intervals[i][j]].insert(result[i].owners[j]);
  }
  return result;
}
}  // namespace sam::lingsheng
#endif

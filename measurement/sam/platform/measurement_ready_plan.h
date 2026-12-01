#ifndef SAM_PLATFORM_MEASUREMENT_READY_PLAN_H_
#define SAM_PLATFORM_MEASUREMENT_READY_PLAN_H_

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <limits>
#include <queue>
#include <stdexcept>
#include <vector>

namespace sam::platform {

struct MeasurementReadyWork {
  double work = 0.0;
  std::vector<std::size_t> source_ranks;
};

struct MeasurementReadyPlan {
  std::vector<std::vector<std::size_t>> ranks;
  std::vector<std::size_t> group_by_rank;
  std::vector<std::size_t> local_by_rank;
  std::vector<bool> borrow_source;
};

inline MeasurementReadyPlan PlanMeasurementReadyGroups(
    const std::vector<MeasurementReadyWork> &jobs, std::size_t world) {
  if (jobs.empty()) {
    throw std::invalid_argument("measurement ready plan requires a job");
  }
  if (world == 0 || jobs.size() > world) {
    throw std::invalid_argument(
        "measurement ready jobs must fit in the nonempty world");
  }
  if (world > static_cast<std::size_t>(INT_MAX)) {
    throw std::length_error("measurement ready world exceeds MPI int range");
  }

  const std::size_t unmarked = std::numeric_limits<std::size_t>::max();
  std::vector<std::size_t> owner_seen(world, unmarked);
  for (std::size_t group = 0; group < jobs.size(); ++group) {
    const auto &job = jobs[group];
    if (!(job.work > 0.0) || !std::isfinite(job.work)) {
      throw std::invalid_argument(
          "measurement ready work must be finite and positive");
    }
    if (job.source_ranks.empty()) {
      throw std::invalid_argument(
          "measurement ready job requires a source owner");
    }
    for (const std::size_t rank : job.source_ranks) {
      if (rank >= world) {
        throw std::invalid_argument(
            "measurement ready source owner is outside the world");
      }
      if (owner_seen[rank] == group) {
        throw std::invalid_argument(
            "measurement ready source owners must be unique per job");
      }
      owner_seen[rank] = group;
    }
  }

  struct HeapEntry {
    double load;
    std::size_t group;
  };
  struct LowerPriority {
    bool operator()(const HeapEntry &left, const HeapEntry &right) const {
      if (left.load != right.load) return left.load < right.load;
      return left.group > right.group;
    }
  };

  std::vector<std::size_t> quotas(jobs.size(), 1);
  std::priority_queue<HeapEntry, std::vector<HeapEntry>, LowerPriority> heap;
  for (std::size_t group = 0; group < jobs.size(); ++group) {
    heap.push({jobs[group].work, group});
  }
  for (std::size_t assigned = jobs.size(); assigned < world; ++assigned) {
    const HeapEntry current = heap.top();
    heap.pop();
    ++quotas[current.group];
    heap.push({jobs[current.group].work /
                   static_cast<double>(quotas[current.group]),
               current.group});
  }

  MeasurementReadyPlan plan;
  plan.ranks.resize(jobs.size());
  plan.borrow_source.assign(jobs.size(), false);
  std::vector<bool> rank_used(world, false);

  // Claim whole source-owner sets first so later partial locality claims cannot
  // break a source-borrowing opportunity. Job index is the deterministic tie.
  for (std::size_t group = 0; group < jobs.size(); ++group) {
    const auto &owners = jobs[group].source_ranks;
    if (owners.size() > quotas[group]) continue;
    bool all_available = true;
    for (const std::size_t rank : owners) {
      if (rank_used[rank]) {
        all_available = false;
        break;
      }
    }
    if (!all_available) continue;
    for (const std::size_t rank : owners) {
      plan.ranks[group].push_back(rank);
      rank_used[rank] = true;
    }
  }

  // Preserve any additional available owners even when a complete set was
  // impossible (for example because source-owner sets overlap).
  for (std::size_t group = 0; group < jobs.size(); ++group) {
    for (const std::size_t rank : jobs[group].source_ranks) {
      if (plan.ranks[group].size() == quotas[group]) break;
      if (!rank_used[rank]) {
        plan.ranks[group].push_back(rank);
        rank_used[rank] = true;
      }
    }
  }

  std::size_t next_unused = 0;
  for (std::size_t group = 0; group < jobs.size(); ++group) {
    while (plan.ranks[group].size() < quotas[group]) {
      while (next_unused < world && rank_used[next_unused]) ++next_unused;
      if (next_unused == world) {
        throw std::logic_error("measurement ready rank assignment exhausted");
      }
      plan.ranks[group].push_back(next_unused);
      rank_used[next_unused] = true;
    }
    std::sort(plan.ranks[group].begin(), plan.ranks[group].end());
  }

  plan.group_by_rank.resize(world);
  plan.local_by_rank.resize(world);
  for (std::size_t group = 0; group < jobs.size(); ++group) {
    for (std::size_t local = 0; local < plan.ranks[group].size(); ++local) {
      const std::size_t rank = plan.ranks[group][local];
      plan.group_by_rank[rank] = group;
      plan.local_by_rank[rank] = local;
    }
  }
  for (std::size_t group = 0; group < jobs.size(); ++group) {
    plan.borrow_source[group] = std::all_of(
        jobs[group].source_ranks.begin(), jobs[group].source_ranks.end(),
        [&](std::size_t rank) { return plan.group_by_rank[rank] == group; });
  }
  return plan;
}

}  // namespace sam::platform

#endif  // SAM_PLATFORM_MEASUREMENT_READY_PLAN_H_

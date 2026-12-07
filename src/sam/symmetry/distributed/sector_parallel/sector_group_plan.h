#ifndef SAM_PLATFORM_SECTOR_GROUP_PLAN_H_
#define SAM_PLATFORM_SECTOR_GROUP_PLAN_H_

#include "sector_grid_plan.h"

#include <numeric>

namespace sam::platform::detail {

struct SectorGroupRequest {
  SectorGridSize count = 1;  // zero selects automatic grouping
  bool legacy = false;
  // Opt-in contiguous node placement. The launcher must verify rank ordering
  // and actual ranks per node. Zero preserves the historical policy.
  SectorGridSize node_ranks = 0;
  bool completion = false;
};

struct SectorGroupPlan {
  std::vector<SectorGridSize> assignment, starts, sizes;
  std::vector<long double> loads;
};

inline bool LegacySectorGroups(SectorGridSize order, SectorGridSize ranks,
                               SectorGridSize count) {
  return order == 7 && (count == 3 || count == 7) &&
         ranks % 16 == 0 && ranks / 16 >= count;
}

inline SectorGridSize ResolveSectorGroupCount(SectorGridSize order, SectorGridSize active,
    SectorGridSize ranks, SectorGroupRequest request) {
  if (!order || !ranks || ranks > INT_MAX || active > order ||
      request.count > std::min(order, ranks) ||
      (request.completion && (request.legacy || request.node_ranks)) ||
      (request.legacy && !LegacySectorGroups(order, ranks, request.count)) ||
      (request.node_ranks && (request.legacy || !request.count ||
       ranks % request.node_ranks || ranks / request.node_ranks < request.count)))
    throw std::invalid_argument("sector group count or placement exceeds order/rank budget");
  return request.count ? request.count : std::max<SectorGridSize>(1, std::min(active, ranks));
}

inline SectorGroupPlan PlanSectorGroups(const std::vector<SectorGridWork>& work,
                                       SectorGridSize ranks, SectorGroupRequest request) {
  using S = SectorGridSize;
  const auto active = static_cast<S>(std::count_if(work.begin(), work.end(),
      [](const auto& sector) { return sector.rows && sector.columns; }));
  const S count = ResolveSectorGroupCount(work.size(), active, ranks, request);
  SectorGroupPlan plan;
  plan.assignment.resize(work.size());
  plan.starts.resize(count);
  plan.sizes.assign(count, 1);
  plan.loads.resize(count);
  std::vector<long double> loads(work.size());
  for (S q = 0; q < work.size(); ++q) {
    const auto& sector = work[q];
    if (!sector.rows || !sector.columns) continue;
    const S rank = std::min(sector.rows, sector.columns);
    if (!sector.tile || !sector.keep || sector.keep > sector.width || sector.width > rank)
      throw std::invalid_argument("invalid sector group matrix shape or factor widths");
    const auto elements = SectorGridProduct(sector.rows, sector.columns);
    (void)SectorGridProduct(elements, 16);  // complex-double matrix bytes
    loads[q] = static_cast<long double>(elements) * (sector.partial ? sector.width : rank) *
               (sector.partial ? 1 + 2 * static_cast<long double>(sector.powers) : 1);
  }
  if (request.legacy || request.node_ranks) {
    for (S q = 0; q < work.size(); ++q) {
      plan.assignment[q] = q % count;
      plan.loads[q % count] += loads[q];
    }
    const S quantum = request.node_ranks ? request.node_ranks : 16;
    const S nodes = ranks / quantum;
    for (S g = 0; g < count; ++g) plan.sizes[g] = quantum * (nodes / count + (g < nodes % count));
  } else {
    std::vector<S> ordered(work.size());
    std::iota(ordered.begin(), ordered.end(), 0);
    std::stable_sort(ordered.begin(), ordered.end(),
                     [&](S a, S b) { return loads[a] > loads[b]; });
    for (S q : ordered) {
      const S g = static_cast<S>(std::min_element(plan.loads.begin(), plan.loads.end()) -
                                 plan.loads.begin());
      plan.assignment[q] = g;
      plan.loads[g] += loads[q];
    }

    // Seed every requested group with one rank and distribute the remaining
    // ranks proportionally to work. Give integer tails to largest remainders,
    // with group index as the stable tie breaker.
    const S extras = ranks - count;
    S remaining = extras;
    const long double total = std::accumulate(plan.loads.begin(), plan.loads.end(), 0.L);
    std::vector<long double> fraction(count);
    std::vector<S> groups(count);
    std::iota(groups.begin(), groups.end(), 0);
    for (S g = 0; g < count; ++g) {
      const long double share = total ? extras * (plan.loads[g] / total)
                                      : static_cast<long double>(extras) / count;
      const S whole = std::min(remaining, static_cast<S>(share));
      plan.sizes[g] += whole;
      remaining -= whole;
      fraction[g] = share - whole;
    }
    std::stable_sort(groups.begin(), groups.end(),
                     [&](S a, S b) { return fraction[a] > fraction[b]; });
    for (S i = 0; i < count; ++i)
      plan.sizes[groups[i]] += remaining / count + (i < remaining % count);
  }
  for (S g = 1; g < count; ++g) plan.starts[g] = plan.starts[g - 1] + plan.sizes[g - 1];
  return plan;
}

}  // namespace sam::platform::detail
#endif

#include "platform/sector_parallel/sector_completion_plan.h"

#include <cstdlib>
#include <iostream>

using namespace sam::platform::detail;
using S = SectorGridSize;

void Check(bool ok, const char* why) {
  if (!ok) {
    std::cerr << "FAIL " << why << '\n';
    std::exit(1);
  }
}

template<class E = std::invalid_argument, class F>
void Reject(F action, const char* why) {
  try { action(); } catch (const E&) { return; }
  Check(false, why);
}

SectorCompletionOptions Options(S ranks, S ranks_per_node) {
  SectorCompletionOptions o;
  o.grid.mode = SectorGridMode::kAuto;
  o.node_by_rank.resize(ranks);
  o.rank_total_bytes.assign(ranks, 1000000000);
  o.maximum_node_bytes = ranks_per_node * o.rank_total_bytes[0];
  for (S r = 0; r < ranks; ++r) o.node_by_rank[r] = 42 + 7 * (r / ranks_per_node);
  return o;
}

void CheckPartition(const SectorCompletionPlan& p, S ranks, S order) {
  S next = 0;
  Check(p.groups.sizes.size() == p.grids.size() && p.grids.size() == p.costs.size(),
        "inconsistent group plan lengths");
  Check(p.groups.assignment.size() == order, "charge assignment order changed");
  for (S g = 0; g < p.groups.sizes.size(); ++g) {
    Check(p.groups.starts[g] == next && p.groups.sizes[g], "partition has a gap or overlap");
    const auto grid = p.grids[g].grid;
    Check(grid[0] * grid[1] == p.groups.sizes[g], "group grid does not use its allocated ranks");
    Check(p.grids[g].selected.admitted && std::isfinite(p.costs[g]), "group not admitted");
    next += p.groups.sizes[g];
  }
  Check(next == ranks, "partition lost ranks");
  for (const S group : p.groups.assignment)
    Check(group < p.grids.size(), "sector assignment outside group set");
}

// Independent tiny-fixture oracle: enumerate every element's owner, not the
// planner's quotient/remainder formulas. Native allocations pad empty local
// rows and reserve one element for an otherwise empty local matrix.
S Count(S n, S tile, S c, S p) {
  S count = 0;
  for (S i = 0; i < n; ++i) if ((i / tile) % p == c) ++count;
  return count;
}

std::vector<S> CheckInitialBytes(const std::vector<SectorGridWork>& work,
                               const SectorCompletionPlan& p,
                               const SectorCompletionOptions& o) {
  const S ranks = o.node_by_rank.size();
  std::vector<S> by_node, by_rank(ranks);
  for (S g = 0; g < p.grids.size(); ++g) {
    const auto grid = p.grids[g].grid;
    S maximum = 0;
    for (S slot = 0; slot < p.groups.sizes[g]; ++slot) {
      const S pr = slot / grid[1], pc = slot % grid[1];
      S persistent = 0, scratch = 0, cache_peak = 0;
      for (S q = 0; q < work.size(); ++q) {
        const auto& a = work[q];
        if (p.groups.assignment[q] != g || !a.rows || !a.columns) continue;
        const auto local = [&](S m, S n) {
          return std::max<S>(1, std::max<S>(1, Count(m, a.tile, pr, grid[0])) *
                                    Count(n, a.tile, pc, grid[1]));
        };
        persistent += local(a.rows, a.columns) + local(a.rows, a.keep) + local(a.keep, a.columns);
        if (a.partial) {
          const S w = a.width;
          const S phase = std::max(4 * (local(a.rows, w) + local(a.columns, w) + local(w, a.columns)) + 8 * w * w,
                                   local(a.rows, w) + local(a.columns, 32) + local(a.rows, 32) + local(w, 32));
          const S cache = o.row_cache ? 16 * a.columns *
              (Count(a.rows, a.tile, pr, grid[0]) + 2 * Count(w, a.tile, pc, grid[1])) +
              1024 + (a.columns / a.tile + (a.columns % a.tile != 0)) * 4 * sizeof(S) +
              (grid[0] + grid[1]) * (sizeof(S) + 2 * sizeof(int)) + o.safety_reserve_bytes : 0;
          if (cache <= p.row_cache_workspace_limits[g]) cache_peak = std::max(cache_peak, cache);
          scratch = std::max(scratch, phase);
        } else {
          const S f = std::min(a.rows, a.columns);
          scratch = std::max(scratch, 4 * local(a.rows, a.columns) + 8 * local(f, f));
        }
      }
      const S bytes = o.grid.parent_input_bytes + 16 * (persistent + scratch) + cache_peak;
      by_rank[p.groups.starts[g] + slot] = bytes;
      maximum = std::max(maximum, bytes);
    }
    Check(maximum == p.grids[g].selected.maximum_local_bytes, "group initial byte maximum differs from oracle");
  }
  for (S r = 0; r < ranks; ++r) {
    if (!r || o.node_by_rank[r] != o.node_by_rank[r - 1]) by_node.push_back(0);
    by_node.back() += by_rank[r];
    Check(by_rank[r] <= o.rank_total_bytes[r], "per-rank initial budget exceeded");
  }
  Check(by_node == p.node_initial_bytes, "node initial bytes differ from independent enumeration");
  return by_rank;
}

// Recompute the same cut-wide normalization for an established plan's raw
// grid costs. Its prior per-group normalized scores are not comparable.
long double BaselineCritical(const std::vector<SectorGridWork>& work,
                             const SectorGroupPlan& groups, SectorGridOptions grid) {
  long double arithmetic = 1, traffic = 1;
  for (const auto& a : work) if (a.rows && a.columns) {
    const long double elements = static_cast<long double>(a.rows) * a.columns;
    arithmetic += 16 * elements * a.width * (a.partial ? 1 + 2 * static_cast<long double>(a.powers) : 1);
    traffic += 16 * elements;
  }
  long double maximum = 0;
  for (S g = 0; g < groups.sizes.size(); ++g) {
    std::vector<SectorGridWork> assigned;
    for (S q = 0; q < work.size(); ++q) if (groups.assignment[q] == g) assigned.push_back(work[q]);
    grid.ranks = groups.sizes[g];
    const auto c = PlanSectorGrid(assigned, grid).selected;
    maximum = std::max(maximum, c.arithmetic_proxy / arithmetic + c.traffic_bytes_proxy / traffic);
  }
  return maximum;
}

int main() {
  const SectorGroupRequest automatic{0, false, 0, true};
  for (S order : {S{3}, S{5}, S{11}}) {
    const S ranks = 4 * order + 1;
    const auto o = Options(ranks, ranks);  // all subgroups share a node
    const std::vector<SectorGridWork> equal(order, {2048, 1024, 32, 64, 128, 2, true});
    auto fixed = o;
    fixed.grid.mode = SectorGridMode::kForcedColumns;
    fixed.grid.forced_columns = 1;
    const auto p = PlanSectorCompletion(equal, ranks, automatic, fixed);
    CheckPartition(p, ranks, order);
    Check(p.grids.size() == order && p.node_initial_bytes.size() == 1, "shared node did not host independent groups");
    const auto extents = std::minmax_element(p.groups.sizes.begin(), p.groups.sizes.end());
    Check(*extents.second - *extents.first <= 1, "equal sectors were given unequal rank quanta");
    auto again = PlanSectorCompletion(equal, ranks, automatic, fixed);
    Check(again.groups.sizes == p.groups.sizes && again.groups.assignment == p.groups.assignment &&
          again.costs == p.costs && again.node_initial_bytes == p.node_initial_bytes &&
          again.used_baseline == p.used_baseline, "planning is not deterministic");
  }

  const std::vector<SectorGridWork> skew{{2048, 1024, 32, 32, 128, 8, true}, {},
      {173, 423, 16, 17, 173, 0, false}, {95, 125, 16, 8, 16, 2, true}, {0, 9, 2, 0, 0, 0, false}};
  auto o = Options(12, 5);
  auto p = PlanSectorCompletion(skew, 12, automatic, o);
  CheckPartition(p, 12, skew.size());
  Check(p.grids.size() == 3, "empty sector created a group");
  Check(p.groups.sizes[p.groups.assignment[0]] > p.groups.sizes[p.groups.assignment[3]],
        "heavy sector got no more ranks than light sector");
  const auto three_nodes = Options(12, 4);
  const auto compared = PlanSectorCompletion(skew, 12, automatic, three_nodes);
  const auto critical = *std::max_element(compared.costs.begin(), compared.costs.end());
  for (const auto legacy : {SectorGroupRequest{0, false, 0}, SectorGroupRequest{3, false, 4}}) {
    const auto previous = PlanSectorGroups(skew, 12, legacy);
    Check(critical <= BaselineCritical(skew, previous, three_nodes.grid) + 1e-15L,
          "candidate search degraded an admitted baseline critical objective");
  }
  o.grid.mode = SectorGridMode::kForcedRows;
  o.grid.forced_rows = 4;
  p = PlanSectorCompletion(skew, 12, automatic, o);
  for (const auto& g : p.grids) Check(g.grid[0] == 4, "forced row quantum ignored");
  o.grid.forced_rows = 6;
  Reject([&] { PlanSectorCompletion(skew, 12, automatic, o); }, "automatic count silently changed to fit forced grid");
  p = PlanSectorCompletion(skew, 12, {2, false, 0, true}, o);
  Check(p.grids.size() == 2, "explicit feasible group count could not honor rank quantum");
  Reject([&] { PlanSectorCompletion(skew, 12, {3, false, 0, true}, o); }, "explicit infeasible group count accepted");
  o.grid.forced_rows = 5;
  Reject([&] { PlanSectorCompletion(skew, 12, automatic, o); }, "nondivisor forced rows accepted");

  // Two groups share the first physical node; the uneven tiles also force
  // padded storage on empty subspace ranks. More than one sector per group
  // checks that child matrices/factors coexist but temporary peaks do not add.
  const std::vector<SectorGridWork> tiny{{31, 19, 4, 2, 6, 2, true},
      {11, 25, 4, 2, 3, 1, true}, {23, 13, 4, 2, 13, 0, false},
      {15, 11, 3, 2, 4, 1, true}, {}};
  o = Options(6, 4);
  o.grid.mode = SectorGridMode::kForcedColumns;
  o.grid.forced_columns = 3;
  o.grid.parent_input_bytes = 768;
  p = PlanSectorCompletion(tiny, 6, {2, false, 0, true}, o);
  CheckPartition(p, 6, tiny.size());
  for (const auto& g : p.grids) Check(g.grid[1] == 3, "forced column quantum ignored");
  CheckInitialBytes(tiny, p, o);
  const auto no_cache = p.node_initial_bytes;
  o.row_cache = true;
  p = PlanSectorCompletion(tiny, 6, {2, false, 0, true}, o);
  const auto local = CheckInitialBytes(tiny, p, o);
  Check(p.node_initial_bytes[0] > no_cache[0], "replicated row cache did not consume node budget");
  auto constrained = o;
  constrained.rank_total_bytes = local;
  constrained.maximum_node_bytes = *std::max_element(p.node_initial_bytes.begin(), p.node_initial_bytes.end());
  CheckInitialBytes(tiny, PlanSectorCompletion(tiny, 6, {2, false, 0, true}, constrained), constrained);
  --constrained.rank_total_bytes[0];
  CheckInitialBytes(tiny, PlanSectorCompletion(tiny, 6, {2, false, 0, true}, constrained), constrained);
  // Optional cache may decline; the mandatory resident envelope may not.
  auto mandatory=o;mandatory.row_cache=false;
  const auto base=PlanSectorCompletion(tiny,6,{2,false,0,true},mandatory);
  const auto required=CheckInitialBytes(tiny,base,mandatory);
  mandatory.rank_total_bytes=required;--mandatory.rank_total_bytes[0];
  Reject([&] { PlanSectorCompletion(tiny,6,{2,false,0,true},mandatory); }, "mandatory rank cap not enforced");
  ++constrained.rank_total_bytes[0];
  --constrained.maximum_node_bytes;
  Reject([&] { PlanSectorCompletion(tiny, 6, {2, false, 0, true}, constrained); }, "shared-node allowance not enforced");

  auto empty = Options(6, 4);
  empty.grid.parent_input_bytes = 123;
  const std::vector<SectorGridWork> zero(5);
  p = PlanSectorCompletion(zero, 6, automatic, empty);
  CheckPartition(p, 6, zero.size());
  Check(p.grids.size() == 1 && p.costs[0] == 0 && p.node_initial_bytes == std::vector<S>{492, 246},
        "all-empty cut should charge parent storage only");
  const auto attempt = [&](const SectorCompletionOptions& a) { PlanSectorCompletion(zero, 6, automatic, a); };
  const S unlimited = std::numeric_limits<S>::max();
  auto invalid = empty;
  invalid.node_by_rank = {0, 0, 1, 1, 0, 0};
  Reject([&] { attempt(invalid); }, "noncontiguous shared-node topology accepted");
  invalid = empty; invalid.node_by_rank[0] = unlimited;
  Reject([&] { attempt(invalid); }, "unknown node accepted");
  invalid = empty; invalid.rank_total_bytes.pop_back();
  Reject([&] { attempt(invalid); }, "missing rank ceiling accepted");
  invalid = empty; invalid.rank_total_bytes[0] = unlimited;
  Reject([&] { attempt(invalid); }, "unlimited rank ceiling accepted");
  invalid.rank_total_bytes[0] = 0;
  Reject([&] { attempt(invalid); }, "zero rank ceiling accepted");
  invalid = empty; invalid.maximum_node_bytes = unlimited;
  Reject([&] { attempt(invalid); }, "unlimited node allowance accepted");
  invalid.maximum_node_bytes = 0;
  Reject([&] { attempt(invalid); }, "zero node allowance accepted");
  invalid.maximum_node_bytes = unlimited - 1;
  invalid.rank_total_bytes[0] = unlimited / 2 + 1;
  invalid.rank_total_bytes[1] = unlimited / 2 + 1;
  Reject<std::overflow_error>([&] { attempt(invalid); }, "overflowing node rank ceilings accepted");
  Reject([&] { PlanSectorCompletion(zero, 6, {2, false, 3, true}, empty); }, "completion accepted legacy node placement");
  Reject<std::overflow_error>([&] {
    PlanSectorCompletion({{S(INT_MAX), S(INT_MAX), 1, 1, 1, 0, false}}, 6, automatic, empty);
  }, "matrix byte overflow accepted");

  // Generic assignment starts with the heavy sector on the first node,
  // where it cannot fit. The old cyclic plan is still legal on the second
  // node; a forced quantum of two makes rank transfers impossible.
  const std::vector<SectorGridWork> fallback{{10, 11, 4, 2, 10, 0, false},
      {128, 231, 8, 8, 128, 0, false}, {}};
  auto heterogeneous = Options(4, 2);
  heterogeneous.grid.mode = SectorGridMode::kForcedColumns;
  heterogeneous.grid.forced_columns = 2;
  heterogeneous.rank_total_bytes[0] = heterogeneous.rank_total_bytes[1] = 50000;
  const auto retained = PlanSectorCompletion(fallback, 4, automatic, heterogeneous);
  Check(retained.used_baseline && retained.groups.assignment[1] == 1,
        "legal whole-node baseline discarded with inadmissible generic seed");
  CheckInitialBytes(fallback, retained, heterogeneous);

  // Production rank counts without a combinatorial search or a fixed Z7 limit.
  const S ranks = 1024;
  auto large = Options(ranks, 64);
  std::vector<SectorGridWork> many(63, {512, 1017, 32, 8, 16, 2, true});
  CheckPartition(PlanSectorCompletion(many, ranks, automatic, large), ranks, many.size());
  std::cout << "PASS completion planner: shared nodes, memory oracle, budgets, forced quanta, empty/skew, determinism and 1024 ranks\n";
}

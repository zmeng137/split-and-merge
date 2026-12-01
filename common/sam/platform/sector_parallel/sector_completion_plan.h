#ifndef SAM_PLATFORM_SECTOR_COMPLETION_PLAN_H_
#define SAM_PLATFORM_SECTOR_COMPLETION_PLAN_H_

#include "sector_group_plan.h"
#include "platform/zn_svd_orientation.h"
#include "platform/bounded_transpose.h"

#include <set>
#include <tuple>

namespace sam::platform::detail {

struct SectorCompletionOptions {
  SectorGridOptions grid;
  // Indexed by actual parent communicator rank. Labels need not be dense;
  // an unknown label (size_t max) or a repeated nonadjacent run is illegal.
  std::vector<SectorGridSize> node_by_rank, rank_total_bytes;
  SectorGridSize maximum_node_bytes = 0;
  bool row_cache = false;
  ZnSvdOrientation orientation=ZnSvdOrientation::kNative;
  SectorGridSize workspace_limit_bytes=std::numeric_limits<SectorGridSize>::max();
  SectorGridSize safety_reserve_bytes=0;
};

struct SectorCompletionPlan {
  SectorGroupPlan groups;
  std::vector<SectorGridPlan> grids;
  std::vector<long double> costs;
  std::vector<SectorGridSize> row_cache_workspace_limits;
  std::vector<SectorGridSize> node_initial_bytes;  // in parent rank run order
  bool used_baseline = false;  // retained existing generic or whole-node plan/grid
};

namespace completion_detail {
using S = SectorGridSize;
using F = long double;
using Grid = std::array<S, 2>;
constexpr S kUnlimited = std::numeric_limits<S>::max();
constexpr S kComplexBytes = 16;

inline S Add(S a, S b) {
  if (b > kUnlimited - a) throw std::overflow_error("sector completion byte estimate overflow");
  return a + b;
}

inline S Mul(S a, S b) { return SectorGridProduct(a, b); }

inline bool FiniteLimit(S n) { return n && n != kUnlimited; }
}  // namespace completion_detail

inline std::vector<SectorGridSize> ValidateSectorCompletionTopology(
    SectorGridSize ranks, const SectorCompletionOptions& options) {
  using namespace completion_detail;
  if (!ranks || ranks > S(INT_MAX) || options.node_by_rank.size() != ranks ||
      options.rank_total_bytes.size() != ranks || !FiniteLimit(options.maximum_node_bytes))
    throw std::invalid_argument("completion requires actual rank topology and finite numerical node allowance");
  std::set<S> nodes;
  std::vector<S> ceilings;
  S last = kUnlimited;
  for (S r = 0; r < ranks; ++r) {
    const S node = options.node_by_rank[r], ceiling = options.rank_total_bytes[r];
    if (node == kUnlimited || !FiniteLimit(ceiling))
      throw std::invalid_argument("completion requires known node and finite numerical total for every rank");
    if (node != last) {
      if (!nodes.insert(node).second)
        throw std::invalid_argument("completion requires contiguous parent ranks on each shared-memory node");
      ceilings.push_back(0);
      last = node;
    }
    ceilings.back() = Add(ceilings.back(), ceiling);
  }
  if (*std::max_element(ceilings.begin(), ceilings.end()) > options.maximum_node_bytes)
    throw std::invalid_argument("sum of completion rank ceilings exceeds the shared numerical node allowance");
  return ceilings;
}

namespace completion_detail {

inline S RankQuantum(const SectorGridOptions& options, S ranks) {
  S quantum = 1;
  switch (options.mode) {
    case SectorGridMode::kLegacy:
    case SectorGridMode::kAuto: break;
    case SectorGridMode::kForcedRows: quantum = options.forced_rows; break;
    case SectorGridMode::kForcedColumns: quantum = options.forced_columns; break;
    default: throw std::invalid_argument("unknown sector grid policy");
  }
  if (!quantum || ranks % quantum)
    throw std::invalid_argument("forced grid factor must divide the parent rank count");
  return quantum;
}

inline std::vector<Grid> LegalGrids(const SectorGridOptions& options, S ranks, S quantum) {
  switch (options.mode) {
    case SectorGridMode::kLegacy: return {SectorLegacyGrid(ranks)};
    case SectorGridMode::kForcedRows: return {{quantum, ranks / quantum}};
    case SectorGridMode::kForcedColumns: return {{ranks / quantum, quantum}};
    default: break;
  }
  std::vector<Grid> grids;
  for (S r = 1; r <= ranks / r; ++r) if (ranks % r == 0) {
    const S c = ranks / r;
    grids.push_back({r, c});
    if (r != c) grids.push_back({c, r});
  }
  std::sort(grids.begin(), grids.end());
  return grids;
}

// This is the existing initial matrix envelope, evaluated at each exact
// block-cyclic coordinate. It includes all assigned input copies and retained
// factors plus the largest initial temporary phase and admitted cache metadata.
// Prepared adjoints persist through retries; bounded transpose stripes are
// included. Library workspaces, live MPS and retry/fallback queries remain
// separately admitted against the live ledger at runtime.
inline S InitialRankBytes(const std::vector<SectorGridWork>& work, Grid grid,
                         S slot, const SectorCompletionOptions& options,S cache_limit=0) {
  S persistent=0,temporary=0,cache_maximum=0;
  for(const auto& a:work){
    // Absent charges are default views, with no tile or matrix storage.
    if(!a.rows||!a.columns)continue;
    const bool adjoint=ZnUseAdjoint(a.rows,a.columns,options.orientation);
    const S m=adjoint?a.columns:a.rows,n=adjoint?a.rows:a.columns,k=a.keep,w=a.width;
    const auto rows=[&](S size){return RowCacheLocalCount(size,a.tile,slot/grid[1],grid[0]);};
    const auto cols=[&](S size){return RowCacheLocalCount(size,a.tile,slot%grid[1],grid[1]);};
    const auto local=[&](S r,S c){return std::max<S>(1,Mul(std::max<S>(1,rows(r)),cols(c)));};
    const S input=local(m,n);
    persistent=Add(persistent,Add(local(a.rows,a.columns),Add(local(a.rows,k),local(k,a.columns))));
    if(adjoint)persistent=Add(persistent,input);
    S scratch=a.partial?ZnPartialTemporaryElements(m,n,w,local):
        Add(Mul(4,input),Mul(8,local(std::min(m,n),std::min(m,n))));
    if(adjoint){
      // Prepared inputs persist through retries. During restoration old tall
      // factors, original-coordinate output factors and cached Q coexist.
      scratch=std::max(scratch,Add(local(m,k),Add(local(k,n),a.partial?local(m,w):0)));
      const S stripe=Mul(Mul(a.tile,bounded_transpose::Round(std::min(m,n),a.tile)),32);
      if(Mul(Mul(a.tile,a.tile),32)>options.workspace_limit_bytes)
        throw std::invalid_argument("orientation workspace cannot hold one transpose tile");
      const S transfer=std::min(stripe,options.workspace_limit_bytes);
      scratch=std::max(scratch,transfer/16+(transfer%16!=0));
    }
    temporary=std::max(temporary,scratch);
    if(options.row_cache&&a.partial&&cache_limit){
      const S bytes=ZnRowCacheBytes(m,n,w,a.tile,grid,slot,options.safety_reserve_bytes);
      if(bytes<=cache_limit)cache_maximum=std::max(cache_maximum,bytes);
    }
  }
  return Add(Add(options.grid.parent_input_bytes,Mul(kComplexBytes,Add(persistent,temporary))),cache_maximum);
}

struct Scale {
  F arithmetic = 1, traffic = 1;
};

inline Scale CommonScale(const std::vector<SectorGridWork>& work) {
  // One problem-size scale for the entire cut, independent of the group
  // sizes, grids, and cap admission. The weights are geometry heuristics.
  Scale s;
  for (const auto& a : work) if (a.rows && a.columns) {
    const F elements = static_cast<F>(a.rows) * a.columns;
    s.arithmetic += 16 * elements * (a.partial ? a.width * (1 + 2 * F(a.powers)) : a.width);
    s.traffic += kComplexBytes * elements;
  }
  return s;
}

inline F CacheTraffic(const std::vector<SectorGridWork>& work, Grid grid) {
  F bytes = 0;
  for (const auto& a : work) if (a.partial) {
    const S mr = RowCacheLocalCount(a.rows, a.tile, 0, grid[0]);
    const S wc = RowCacheLocalCount(a.width, a.tile, 0, grid[1]);
    // Critical rank A gather and B gathers/packing. Add to the existing
    // generic traffic proxy as a geometry penalty, not as measured wire bytes.
    const F a_receive = F(mr) * (a.columns - RowCacheLocalCount(a.columns, a.tile, grid[1] - 1, grid[1]));
    const F b_receive = F(wc) * (a.columns - RowCacheLocalCount(a.columns, a.tile, grid[0] - 1, grid[0]));
    bytes += kComplexBytes * (a_receive + (1 + F(a.powers)) * (b_receive + 2 * F(wc) * a.columns));
  }
  return bytes;
}

struct Choice {
  SectorGridPlan plan;
  F deficit = std::numeric_limits<F>::infinity();
  S row_cache_workspace_limit=0;
};

inline std::vector<std::vector<SectorGridWork>> AssignWork(
    const std::vector<SectorGridWork>& work, const SectorGroupPlan& groups) {
  std::vector<std::vector<SectorGridWork>> assigned(groups.sizes.size());
  for (S q = 0; q < work.size(); ++q) if (work[q].rows && work[q].columns)
    assigned[groups.assignment[q]].push_back(work[q]);
  return assigned;
}

inline Choice ChooseGrid(const std::vector<SectorGridWork>& work, S start, S ranks, S quantum,
                         const SectorCompletionOptions& options, Scale scale, bool baseline) {
  Choice out;
  auto raw = options.grid;
  raw.ranks = ranks;
  raw.resource.first_rank=start;
  auto oriented=work;
  for(auto& a:oriented)if(ZnUseAdjoint(a.rows,a.columns,options.orientation))std::swap(a.rows,a.columns);
  Grid preferred = SectorLegacyGrid(ranks);
  if (baseline) {
    try { preferred = PlanSectorGrid(oriented, raw).grid; }
    catch (const std::invalid_argument&) { return out; }
    catch (const std::overflow_error&) { return out; }
  }
  raw.parent_input_bytes = 0;
  const auto choices = baseline ? std::vector<Grid>{preferred} : LegalGrids(raw, ranks, quantum);
  for (const Grid grid : choices) {
    SectorGridCandidate c;
    F deficit = 0;
    S cache_limit=0;
    try {
      S maximum = 0;
      cache_limit=options.row_cache?options.workspace_limit_bytes:0;
      for(S slot=0;slot<ranks;++slot){
        const S base=InitialRankBytes(work,grid,slot,options);
        const S cap=std::min(raw.maximum_local_bytes,options.rank_total_bytes[start+slot]);
        cache_limit=std::min(cache_limit,base<cap?cap-base:0);
      }
      for (S slot = 0; slot < ranks; ++slot) {
        const S bytes = InitialRankBytes(work, grid, slot, options,cache_limit);
        const S cap = std::min(raw.maximum_local_bytes, options.rank_total_bytes[start + slot]);
        if (bytes > cap) deficit = std::max(deficit, cap ? F(bytes - cap) / cap : std::numeric_limits<F>::infinity());
        maximum = std::max(maximum, bytes);
      }
      c = EvaluateSectorGrid(oriented, raw, grid);
      c.maximum_local_bytes = maximum;
      if(cache_limit)for(const auto& a:oriented)if(a.partial&&
          ZnRowCacheBytes(a.rows,a.columns,a.width,a.tile,grid,0,options.safety_reserve_bytes)<=cache_limit)
        c.traffic_bytes_proxy+=CacheTraffic({a},grid);
      c.score = c.arithmetic_proxy / scale.arithmetic + c.traffic_bytes_proxy / scale.traffic;
      if(raw.resource.profile!=sam::resource::Profile::kDisabled){
        // The same seconds model as the offline and ordinary grid planners.
        // Cached operand traffic is an additional setup cost, not a speedup
        // assumed from another run's row-cache policy.
        c.score=c.estimated_seconds+(cache_limit?CacheTraffic(oriented,grid)/
            raw.resource.network_bytes_per_node_second:0);
      }
      c.admitted = deficit == 0;
    } catch (const std::overflow_error&) {
      c.grid = grid;
      deficit = c.score = std::numeric_limits<F>::infinity();
    }
    out.plan.candidates.push_back(c);
    const auto key = [&](const SectorGridCandidate& x, F d) {
      return std::make_tuple(d, raw.mode==SectorGridMode::kAuto&&!x.current_execution_evidence,
          x.score, x.empty_subspace_columns, x.grid != preferred, x.grid);
    };
    if (!out.plan.grid[0] || key(c, deficit) < key(out.plan.selected, out.deficit)) {
      out.plan.grid = grid;
      out.plan.selected = c;
      out.deficit = deficit;
      out.row_cache_workspace_limit=cache_limit;
    }
  }
  return out;
}

// Compare critical group work first, then total work, then the number of
// node boundaries the groups cross. The leading fields only guide a bounded
// search out of an infeasible seed; an infeasible plan never leaves this API.
using Objective = std::tuple<S, F, F, F, S>;
struct Trial {
  SectorCompletionPlan plan;
  Objective objective;
  std::vector<F> deficits;
};

inline Trial TryAssignment(const SectorGroupPlan& base, const std::vector<S>& sizes,
                           const std::vector<std::vector<SectorGridWork>>& assigned,
                           S quantum, const SectorCompletionOptions& options,
                           Scale scale, bool baseline = false) {
  Trial t;
  auto& p = t.plan;
  p.groups = base;
  p.groups.sizes = sizes;
  p.used_baseline = baseline;
  F largest = 0, sum = 0, largest_deficit = 0;
  S start = 0, bad = 0, crossings = 0;
  for (S g = 0; g < sizes.size(); ++g) {
    const S size = sizes[g];
    p.groups.starts[g] = start;
    auto selected = ChooseGrid(assigned[g], start, size, quantum, options, scale, baseline);
    const F cost = selected.plan.selected.score;
    p.costs.push_back(cost);
    p.row_cache_workspace_limits.push_back(selected.row_cache_workspace_limit);
    p.grids.push_back(std::move(selected.plan));
    t.deficits.push_back(selected.deficit);
    bad += selected.deficit > 0;
    largest_deficit = std::max(largest_deficit, selected.deficit);
    largest = std::max(largest, cost);
    sum += cost;
    for (S r = start + 1; r < start + size; ++r)
      crossings += options.node_by_rank[r - 1] != options.node_by_rank[r];
    start += size;
  }
  t.objective = {bad, largest_deficit, largest, sum, crossings};
  return t;
}

inline void Improve(Trial& best, const SectorGroupPlan& base,
                    const std::vector<std::vector<SectorGridWork>>& assigned,
                    S quantum, const SectorCompletionOptions& options, Scale scale) {
  const S count = base.sizes.size();
  if (count == 1 || count == options.node_by_rank.size() / quantum) return;
  // Only the critical groups and least costly donors are visited, with a
  // fixed number of sweeps. No all-pairs rank-size table or group scan.
  constexpr S kSweeps = 8, kRecipients = 2, kDonors = 3;
  std::vector<S> groups(count);
  std::iota(groups.begin(), groups.end(), 0);
  for (S step = 0; step < kSweeps; ++step) {
    const auto priority = [&](S g) { return std::make_pair(best.deficits[g], best.plan.costs[g]); };
    std::stable_sort(groups.begin(), groups.end(), [&](S a, S b) { return priority(a) > priority(b); });
    Trial next;
    next.objective = best.objective;
    for (S i = 0; i < std::min(count, kRecipients); ++i) {
      const S receive = groups[i];
      S tried = 0;
      for (auto donor = groups.rbegin(); donor != groups.rend() && tried < kDonors; ++donor) {
        if (*donor == receive || best.plan.groups.sizes[*donor] == quantum) continue;
        auto sizes = best.plan.groups.sizes;
        sizes[*donor] -= quantum;
        sizes[receive] += quantum;
        auto candidate = TryAssignment(base, sizes, assigned, quantum, options, scale);
        if (candidate.objective < next.objective) next = std::move(candidate);
        ++tried;
      }
    }
    if (!(next.objective < best.objective)) break;
    best = std::move(next);
  }
}
}  // namespace completion_detail

inline SectorCompletionPlan PlanSectorCompletion(const std::vector<SectorGridWork>& work,
    SectorGridSize ranks, SectorGroupRequest request, const SectorCompletionOptions& options) {
  using namespace completion_detail;
  const auto node_ceilings = ValidateSectorCompletionTopology(ranks, options);
  if(options.orientation==ZnSvdOrientation::kAuto&&!FiniteLimit(options.workspace_limit_bytes))
    throw std::invalid_argument("automatic orientation requires a finite workspace ceiling");
  if (request.legacy || request.node_ranks)
    throw std::invalid_argument("completion conflicts with explicit legacy or node rank placement");
  const S quantum = RankQuantum(options.grid, ranks);
  const S units = ranks / quantum;
  const S active = std::count_if(work.begin(), work.end(), [](const auto& a) { return a.rows && a.columns; });
  request.count = ResolveSectorGroupCount(work.size(), active, ranks, request);
  if (request.count > units)
    throw std::invalid_argument("forced grid factor leaves too few ranks for requested sector groups");
  for (const auto& a : work) if (a.rows && a.columns) {
    (void)Mul(kComplexBytes, Mul(a.rows, a.columns));
    if (std::max({a.rows, a.columns, a.tile}) > S(INT_MAX))
      throw std::invalid_argument("sector completion matrix exceeds descriptor integer limit");
  }
  if (std::any_of(options.rank_total_bytes.begin(), options.rank_total_bytes.end(), [&](S cap) {
        return options.grid.parent_input_bytes > std::min(cap, options.grid.maximum_local_bytes);
      }))
    throw std::invalid_argument("parent inputs alone exceed a completion rank ceiling");
  auto base = PlanSectorGroups(work, units, request);
  const S count = base.sizes.size();
  auto assigned = AssignWork(work, base);
  for (auto& n : base.sizes) n *= quantum;
  const auto scale = CommonScale(work);
  auto best = TryAssignment(base, base.sizes, assigned, quantum, options, scale, true);
  auto seed = TryAssignment(base, base.sizes, assigned, quantum, options, scale);
  if (seed.objective < best.objective) best = std::move(seed);
  auto equal = base.sizes;
  for (S g = 0; g < count; ++g) equal[g] = quantum * (units / count + (g < units % count));
  if (equal != base.sizes) {
    seed = TryAssignment(base, equal, assigned, quantum, options, scale);
    if (seed.objective < best.objective) best = std::move(seed);
  }
  Improve(best, base, assigned, quantum, options, scale);
  // Keep the old node-aligned cyclic plan as an additional baseline when
  // actual shared-memory runs support its uniform-node precondition.
  const S nodes = node_ceilings.size();
  if (nodes >= count && ranks % nodes == 0) {
    const S per_node = ranks / nodes;
    bool uniform = true;
    for (S r = 1; r < ranks; ++r)
      if ((options.node_by_rank[r] != options.node_by_rank[r - 1]) != (r % per_node == 0)) {
        uniform = false;
        break;
      }
    if (uniform) {
      const auto whole = PlanSectorGroups(work, ranks, {count, false, per_node});
      if (std::all_of(whole.sizes.begin(), whole.sizes.end(), [&](S size) { return size % quantum == 0; })) {
        auto whole_work = AssignWork(work, whole);
        auto trial = TryAssignment(whole, whole.sizes, whole_work, quantum, options, scale, true);
        if (trial.objective < best.objective) {
          best = std::move(trial);
          assigned = std::move(whole_work);
        }
      }
    }
  }
  if (std::get<0>(best.objective))
    throw std::invalid_argument("no evaluated sector completion plan satisfies the initial rank and grid budgets");
  auto& p = best.plan;
  p.node_initial_bytes.assign(node_ceilings.size(), 0);
  S node = 0;
  for (S g = 0; g < count; ++g) {
    const S start = p.groups.starts[g];
    for (S slot = 0; slot < p.groups.sizes[g]; ++slot) {
      const S rank = start + slot;
      if (rank && options.node_by_rank[rank - 1] != options.node_by_rank[rank]) ++node;
      p.node_initial_bytes[node] = Add(p.node_initial_bytes[node],
          InitialRankBytes(assigned[g], p.grids[g].grid, slot, options,p.row_cache_workspace_limits[g]));
    }
  }
  for (S n = 0; n < node_ceilings.size(); ++n) if (p.node_initial_bytes[n] > node_ceilings[n])
    throw std::invalid_argument("initial sector completion envelope exceeds node numerical allowance");
  return std::move(best.plan);
}
}  // namespace sam::platform::detail
#endif

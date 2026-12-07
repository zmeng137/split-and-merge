#include "layout_handoff.h"
#include "core/sha256.h"
#include "mps/native/mpi_native_tensor_runtime.h"
#include "symmetry/distributed/scalapack_zn_columns.h"
#include <algorithm>
#include <array>
#include <limits>
#include <numeric>

namespace layout_handoff {
namespace {
using Value = native::ScalapackComplex128;
using Tuple = std::array<std::pair<Size, Size>, 3>;
using Groups = std::vector<std::vector<Tuple>>;
using Pair = native::NativeZnTwoColumn;
using Stats = native::NativeZnColumnStatistics;
constexpr Size kFrame = 127, kBatchBudget = kMiB;

// Independent coefficient oracle, adapted from the developer-only
// native_local_threading_test.cc. Never calls the production cut coordinate map.
Groups Tuples(const Sizes& one, Size width) {
  Groups groups(one.size());
  groups[0].push_back({});
  for (Size i = 0; i < width; ++i) {
    Groups next(one.size());
    for (Size prefix = 0; prefix < one.size(); ++prefix)
      for (Size q = 0; q < one.size(); ++q) for (Size p = 0; p < one[q]; ++p)
        for (auto tuple : groups[prefix]) {
          tuple[i] = {q, p};
          next[(prefix + q) % one.size()].push_back(tuple);
        }
    groups = std::move(next);
  }
  return groups;
}
zn::ZnChargeSpace Space(const Groups& groups) {
  Sizes counts;
  for (const auto& tuples : groups) counts.push_back(tuples.size());
  return zn::ZnChargeSpace(std::move(counts));
}
Value Factor(Size seed, Size q, Size row, const Tuple& tuple, Size width, Size col) {
  Size code = seed + 13 * q + 37 * row + 17 * col;
  for (Size i = 0; i < width; ++i) code = 29 * code + 7 * tuple[i].first + tuple[i].second + 1;
  return {double(int(code % 31) - 15) * 0x1p-4, double(int((code / 11) % 29) - 14) * 0x1p-4};
}
native::NativeZnTensor BuildFactor(const Session& s, const Sizes& left, const Groups& physical,
                                   const Sizes& right, Size width, Size tile, Size seed) {
  auto result = native::AllocateScalapackZnTensor(
      s, zn::ZnTensorLayout(zn::ZnChargeSpace(left), Space(physical), zn::ZnChargeSpace(right)), tile);
  Size block = 0;
  for (Size q = 0; q < left.size(); ++q) for (Size p = 0; p < physical.size(); ++p) {
    const Size r = (q + p) % left.size();
    if (!left[q] || physical[p].empty() || !right[r]) continue;
    const auto& label = result.layout->blocks().at(block);
    const auto& view = result.blocks.at(block++).matrix;
    Check(label.left_charge == q && label.physical_charge == p && label.right_charge == r &&
          view.shape == Shape{left[q] * physical[p].size(), right[r]}, "fixture tensor block differs from oracle");
    LocalEntries(s, view, [&](Size row, Size col, Value& value) {
      value = Factor(seed, q, row % left[q], physical[p][row / left[q]], width, col);
    });
  }
  Check(block == result.blocks.size(), "fixture tensor block count differs from oracle");
  return result;
}
struct CutCheck { Size local = 0, total = 0, empty = 0, empty_shards = 0, uneven = 0; };
struct Edge { Size charge, bond; Tuple physical; };
template <class Oracle>
CutCheck VerifyCut(const Session& s, const Pair& cut, const Sizes& left, const Groups& first,
                   const Groups& second, const Sizes& right, Size lw, Size rw, Size tile, Oracle oracle) {
  const Size order = left.size();
  Check(cut.layout && cut.layout->left() == zn::ZnChargeSpace(left) &&
        cut.layout->right() == zn::ZnChargeSpace(right) &&
        cut.layout->first_physical() == Space(first) && cut.layout->second_physical() == Space(second) &&
        cut.sectors.size() == order, "cut spaces differ from tuple oracle");
  CutCheck evidence;
  for (Size mid = 0; mid < order; ++mid) {
    std::vector<Edge> rows, columns;
    for (Size q = 0; q < order; ++q)
      for (const auto& p : first[(mid + order - q) % order])
        for (Size i = 0; i < left[q]; ++i) rows.push_back({q, i, p});
    for (Size k = 0; k < order; ++k) {
      const Size q = (mid + k) % order;
      for (Size j = 0; j < right[q]; ++j)
        for (const auto& p : second[k]) columns.push_back({q, j, p});
    }
    const auto& view = cut.sectors[mid].matrix;
    if (rows.empty() || columns.empty()) {
      Check(!view.data && view.shape == Shape{}, "empty cut sector has payload");
      ++evidence.empty;
      continue;
    }
    Check(view.shape == Shape{rows.size(), columns.size()} && view.tile == tile, "cut shape/tile differs from oracle");
    evidence.total += rows.size() * columns.size();
    evidence.uneven += rows.size() % tile || columns.size() % tile;
    const auto owned = s.LocalLayout(view.shape, view.tile).local_elements;
    evidence.empty_shards += !owned;
    evidence.local += owned;
    LocalEntries(s, view, [&](Size i, Size j, const Value& value) {
      const auto& a = rows[i]; const auto& b = columns[j];
      auto tuple = a.physical;
      std::copy_n(b.physical.begin(), rw, tuple.begin() + lw);
      const auto expected = oracle(a.charge, a.bond, tuple, b.bond);
      Check(value.real == expected.real && value.imag == expected.imag, "cut coefficient differs from tuple contraction");
    });
  }
  Check(evidence.total > 0, "cut oracle fixture has no entries");
  return evidence;
}

struct Fixture {
  Sizes one, left, middle, right;
  Size width, source_left;
  Groups first, second;
  native::NativeZnTensor a, b;
  Fixture(const Session& s, const Sizes& physical, const Sizes& l, const Sizes& m, const Sizes& r,
          Size w, Size lw) : one(physical), left(l), middle(m), right(r), width(w), source_left(lw),
          first(Tuples(one, lw)), second(Tuples(one, w - lw)),
          a(BuildFactor(s, left, first, middle, lw, 7, 17)),
          b(BuildFactor(s, middle, second, right, w - lw, 11, 73)) {}
  CutCheck Verify(const Session& s, const Pair& pair, Size lw, const Sizes& permutation, Size tile) const {
    return VerifyCut(s, pair, left, Tuples(one, lw), Tuples(one, width - lw), right, lw, width - lw, tile,
      [&](Size q, Size l, const Tuple& physical, Size r) {
        Tuple old{}, tail{};
        for (Size i = 0; i < width; ++i) old[permutation[i]] = physical[i];
        Size mid = q;
        for (Size i = 0; i < source_left; ++i) mid += old[i].first;
        mid %= one.size();
        std::copy(old.begin() + source_left, old.end(), tail.begin());
        Value value{};
        for (Size k = 0; k < middle[mid]; ++k) {
          const auto x = Factor(17, q, l, old, source_left, k), y = Factor(73, mid, k, tail, width - source_left, r);
          // Exact dyadic arithmetic; no floating-point summation-order allowance.
          value.real += x.real * y.real - x.imag * y.imag;
          value.imag += x.real * y.imag + x.imag * y.real;
        }
        return value;
      });
  }
};

Sizes Identity(Size width) {
  Sizes result(width);
  std::iota(result.begin(), result.end(), Size{0});
  return result;
}
std::array<Size, 2> Charges(const Session& s) { return {s.ledger()->resident_bytes(), s.ledger()->workspace_bytes()}; }
void Drained(const Session& s, const std::array<Size, 2>& start) {
  Check(Charges(s) == start, "column fixture did not restore resident/workspace ledger");
}
std::string Snapshot(const Session& s, const Pair& pair) {
  std::vector<Value> data;
  for (const auto& sector : pair.sectors) LocalEntries(s, sector.matrix, [&](Size, Size, Value value) {
    Check(data.size() < 64 * 1024, "column immutability oracle exceeded coefficient bound");
    data.push_back(value);
  });
  return sam::Sha256Hex(sam::ComputeSha256(reinterpret_cast<const std::uint8_t*>(data.data()),
                                          data.size() * sizeof(Value)));
}
struct Route {
  std::uint64_t passes = 0, frames = 0, values = 0, wire_bytes = 0, decoded = 0;
  double max_seconds = 0;
  Json JsonValue() const {
    return {{"passes", passes}, {"frames", frames}, {"remote_values", values}, {"wire_bytes", wire_bytes},
            {"decoded", decoded}, {"max_member_route_seconds", max_seconds}};
  }
};
Route Inspect(const Session& s, const Stats& stats, const CutCheck* cut = nullptr) {
  const auto& r = stats.route;
  const auto comm = s.borrowed_communicator();
  const std::array<std::uint64_t, 6> local{r.redistribution_coordinate_decodes, r.remote_sent_values,
      r.remote_received_values, r.redistribution_wire_sent_bytes, r.redistribution_wire_received_bytes,
      cut ? cut->local : 0};
  std::array<std::uint64_t, local.size()> all{};
  Mpi(MPI_Allreduce(local.data(), all.data(), int(all.size()), MPI_UINT64_T, MPI_SUM, comm));
  Check(r.owner_exchange_detail_available && r.redistribution_passes == 1 &&
        r.redistribution_payload_exchange_calls == r.redistribution_frames &&
        all[1] == all[2] && all[3] == all[4] && all[3] == all[1] * sizeof(native::native_runtime::Entry),
        "route accounting differs from explicit owner exchange");
  if (cut) Check(cut->local + local[1] == local[0] + local[2] && all[5] == all[0] && all[5] == cut->total,
                 "route coefficient coverage differs from independent ownership oracle");
  double seconds = 0.;
  Mpi(MPI_Allreduce(&r.redistribution_seconds, &seconds, 1, MPI_DOUBLE, MPI_MAX, comm));
  Check(std::isfinite(seconds) && seconds >= 0., "invalid column route time");
  return {r.redistribution_passes, r.redistribution_frames, all[1], all[3], all[0], seconds};
}
double Maximum(const Session& s, double local) {
  double result = 0.;
  Mpi(MPI_Allreduce(&local, &result, 1, MPI_DOUBLE, MPI_MAX, s.borrowed_communicator()));
  Check(std::isfinite(result) && result >= 0., "invalid fragment time");
  return result;
}
struct Comparison {
  CutCheck cut;
  Route merge_route, old_cut_route, recut_route;
  double old_seconds = 0., new_seconds = 0.;
  native::NativeZnMergeRoute old_merge{}, new_merge{};
};
Comparison Compare(const Session& s, const Fixture& f, Size lw, const Sizes& permutation, Size budget,
                   Size tile = 7) {
  const auto before = Charges(s);
  const auto comm = s.borrowed_communicator();
  const zn::ZnChargeSpace one(f.one);
  native::NativeZnTensorOptions options;
  options.tile = 5; options.frame_elements = kFrame; options.route_policy.admitted_workspace_bytes = budget;
  Stats merge, legacy, recut;
  Comparison result;
  Mpi(MPI_Barrier(comm));
  {
    const double started = MPI_Wtime();
    const auto merged = native::MergeScalapackZnColumns(s, one, f.a, f.source_left, f.b,
                                                        f.width - f.source_left, options, &merge);
    options.tile = tile;
    const auto old = native::CutPermutedScalapackZnColumns(s, one, merged, f.width, lw, permutation, options, &legacy);
    result.old_seconds = Maximum(s, MPI_Wtime() - started);
    const auto checked = f.Verify(s, old, lw, permutation, tile);
    result.old_cut_route = Inspect(s, legacy, &checked);
  }
  Drained(s, before);
  result.merge_route = Inspect(s, merge);
  result.old_merge = merge.merge_route;
  options.tile = 5;
  Mpi(MPI_Barrier(comm));
  {
    const double start_merge = MPI_Wtime();
    const auto pair = native::MergeScalapackZnTensors(s, f.a, f.b, options, result.new_merge);
    const double end_merge = MPI_Wtime();
    f.Verify(s, pair, f.source_left, Identity(f.width), options.tile);
    const auto fingerprint = Snapshot(s, pair);
    const auto pair_baseline = Charges(s);
    options.tile = tile;
    {
      const double start_recut = MPI_Wtime();
      const auto cut = native::RecutScalapackZnColumns(s, one, pair, f.width, f.source_left, lw, permutation, options, &recut);
      result.new_seconds = Maximum(s, (end_merge - start_merge) + (MPI_Wtime() - start_recut));
      result.cut = f.Verify(s, cut, lw, permutation, tile);
      result.recut_route = Inspect(s, recut, &result.cut);
    }
    Drained(s, pair_baseline);
    Check(fingerprint == Snapshot(s, pair), "recut changed retained source coefficients");
  }
  Drained(s, before);
  Check(result.old_merge != native::NativeZnMergeRoute::kNone && result.old_merge == result.new_merge,
        "merge pipelines did not use the same actual numerical route");
  return result;
}
Json CompareJson(const Comparison& c) {
  return {{"target_elements", c.cut.total}, {"empty_sectors", c.cut.empty}, {"uneven_target_sectors", c.cut.uneven},
          {"merge_path", int(c.old_merge)}, {"legacy_merge_to_site", c.merge_route.JsonValue()},
          {"legacy_site_to_cut", c.old_cut_route.JsonValue()}, {"retained_pair_to_cut", c.recut_route.JsonValue()},
          {"legacy_merge_through_cut_max_seconds", c.old_seconds},
          {"retained_merge_plus_recut_max_seconds", c.new_seconds},
          {"timing_scope", "merge and cut only; no oracle or SVD; retained timings summed on each member"}};
}
template <class Action>
void Rejected(const Session& s, Action run, const Stats& stats) {
  const auto before = Charges(s);
  bool rejected = false;
  try { run(); } catch (const std::exception&) { rejected = true; }
  Check(rejected && !stats.route.redistribution_payload_exchange_calls &&
        !stats.route.redistribution_passes, "invalid column input did not reject before payload on this rank");
  Drained(s, before);
}
Json Rejections(const Session& s, const Fixture& f) {
  const zn::ZnChargeSpace one(f.one);
  native::NativeZnTensorOptions opts;
  opts.tile = 5; opts.frame_elements = kFrame;
  auto pair = native::MergeScalapackZnTensors(s, f.a, f.b, opts);
  const auto fingerprint = Snapshot(s, pair);
  Json tests = Json::array();
  const auto reject = [&](const char* name, Size width, Size from, Size to, Sizes permutation,
                          native::NativeZnTensorOptions options) {
    Stats stats;
    Rejected(s, [&]{ (void)native::RecutScalapackZnColumns(s, one, pair, width, from, to, permutation, options, &stats); }, stats);
    tests.push_back(name);
  };
  const bool one_rank = s.logical_rank() == s.rank_order().front();
  auto mismatch = opts;
  if (one_rank) mismatch.route_policy.admitted_workspace_bytes = kBatchBudget;
  reject("one_rank_budget", 3, 1, 2, {2, 0, 1}, mismatch);
  mismatch = opts;
  if (one_rank) ++mismatch.frame_elements;
  reject("one_rank_frame", 3, 1, 2, {2, 0, 1}, mismatch);
  mismatch = opts;
  if (one_rank) ++mismatch.tile;
  reject("one_rank_tile", 3, 1, 2, {2, 0, 1}, mismatch);
  reject("width_zero", 0, 0, 0, {}, opts);
  reject("width_one", 1, 0, 1, {0}, opts);
  reject("zero_source_cut", 3, 0, 2, {2, 0, 1}, opts);
  reject("whole_target_cut", 3, 1, 3, {2, 0, 1}, opts);
  reject("duplicate_permutation", 3, 1, 2, {2, 0, 0}, opts);
  reject("missing_permutation_entry", 3, 1, 2, {2, 0}, opts);
  reject("wrong_source_physical_spaces", 3, 2, 1, {2, 0, 1}, opts);
  Value* victim = nullptr;
  if (one_rank) for (auto& sector : pair.sectors) {
    LocalEntries(s, sector.matrix, [&](Size, Size, Value& value) { if (!victim) victim = &value; });
    if (victim) break;
  }
  Value saved{};
  if (one_rank) {
    Check(victim, "NaN fixture rank has no source coefficient");
    saved = *victim; victim->real = std::numeric_limits<double>::quiet_NaN();
  }
  opts.route_policy.admitted_workspace_bytes = kBatchBudget;
  reject("one_rank_source_nan", 3, 1, 2, {2, 0, 1}, opts);
  if (victim) {
    Check(std::isnan(victim->real) && victim->imag == saved.imag, "failed recut mutated the poisoned input");
    *victim = saved;
  }
  const auto before = Charges(s);
  Stats recovery;
  {
    const auto cut = native::RecutScalapackZnColumns(s, one, pair, 3, 1, 2, {2, 0, 1}, opts, &recovery);
    const auto check = f.Verify(s, cut, 2, {2, 0, 1}, opts.tile);
    Check(Inspect(s, recovery, &check).values > 0, "recovery failed to reach cross-rank route");
  }
  Drained(s, before);
  Check(fingerprint == Snapshot(s, pair), "failed/recovered recut changed source pair");
  return tests;
}
}  // namespace

Json Columns() {
  return OnWorld([](const Session& s) {
    const auto start = Charges(s);
    Json cases = Json::array();
    std::uint64_t empty_shards = 0, total = 0;
    Size empty_sectors = 0, uneven = 0;
    for (Size order : {3U, 4U, 7U}) {
      Sizes one(order), left(order), middle(order), right(order);
      one[0] = 2; one[2] = 1; left[0] = 2; left[2] = 1; right[0] = right[2] = 2;
      middle[0] = 3; middle[1] = 1; middle[2] = 2;
      for (Size width : {2U, 3U}) for (Size from = 1; from < width; ++from) {
        const Fixture fixture(s, one, left, middle, right, width, from);
        for (Size to = 1; to < width; ++to) {
          auto permutation = Identity(width);
          do {
            auto c = Compare(s, fixture, to, permutation, 0, to == 1 ? 7 : 9);
            auto row = CompareJson(c);
            row["order"] = order; row["width"] = width; row["source_left"] = from;
            row["target_left"] = to; row["permutation"] = permutation;
            cases.push_back(std::move(row));
            empty_sectors += c.cut.empty; empty_shards += c.cut.empty_shards;
            uneven += c.cut.uneven; total += c.cut.total;
          } while (std::next_permutation(permutation.begin(), permutation.end()));
        }
      }
      Drained(s, start);
    }
    Mpi(MPI_Allreduce(MPI_IN_PLACE, &empty_shards, 1, MPI_UINT64_T, MPI_SUM, s.borrowed_communicator()));
    Check(cases.size() == 78 && total && empty_sectors && empty_shards && uneven,
          "recut cases did not cover all permutations/cuts and empty/uneven geometry");

    Json routes, rejections;
    {
      // Larger cross-rank fixture exceeds frame127 with the same metadata and
      // payload under zero, insufficient, and explicitly admitted 1 MiB.
      const Fixture f(s, {3, 2, 2}, {5, 3, 2}, {4, 1, 3}, {4, 3, 3}, 3, 1);
      const Sizes p{2, 0, 1};
      const auto zero = Compare(s, f, 2, p, 0);
      const auto small = Compare(s, f, 2, p, 128);
      const auto batch = Compare(s, f, 2, p, kBatchBudget);
      const auto compare = [&](const Route& a, const Route& b, const Route& c) {
        Check(a.values > 0 && a.frames > 1 && b.frames == a.frames && c.frames < a.frames &&
              a.decoded == b.decoded && a.decoded == c.decoded &&
              a.wire_bytes == b.wire_bytes && a.wire_bytes == c.wire_bytes,
              "admitted grouped route did not reduce actual frames at identical coverage and wire bytes");
      };
      compare(zero.merge_route, small.merge_route, batch.merge_route);
      compare(zero.old_cut_route, small.old_cut_route, batch.old_cut_route);
      compare(zero.recut_route, small.recut_route, batch.recut_route);
      routes = {{"legacy_budget_bytes", 0}, {"insufficient_budget_bytes", 128}, {"batch_budget_bytes", kBatchBudget},
                {"legacy_frame_elements", kFrame}, {"legacy", CompareJson(zero)}, {"fallback", CompareJson(small)},
                {"bounded_batch", CompareJson(batch)}};
      rejections = Rejections(s, f);
    }
    Drained(s, start);
    return Json{{"coverage", {{"direct_recut", true}, {"independent_reference", true}, {"exact_tuple_oracle", true},
                {"all_permutations", true}, {"both_cut_directions", true}, {"immutable_source", true},
                {"legacy_route", true}, {"bounded_batch_route", true}, {"collective_rejection", true},
                {"empty_shards", true}, {"ledger_drained", true}}},
                {"results", {{"subcases", std::move(cases)}, {"route_budget_control", std::move(routes)},
                {"collective_rejections_and_recovery", std::move(rejections)}, {"empty_rank_shards", empty_shards},
                {"empty_sectors", empty_sectors}, {"uneven_sectors", uneven}, {"total_oracle_coefficients", total}}}};
  });
}
}  // namespace layout_handoff

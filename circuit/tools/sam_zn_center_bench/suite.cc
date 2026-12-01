#include "harness.h"
#include "local/local_errors.h"

#include <iostream>
#include <numeric>
#include <optional>

namespace center_bench {
namespace {
using native::NativeZnCenterDirection;
using native::NativeZnCenterResult;
using native::NativeZnCenterStatistics;
using native::NativeZnTensorOptions;
using Context = native::detail::NativeZnSectorExecutionContext;

std::array<Size, 2> Grid(Size ranks) {
  Size rows = 1;
  for (Size r = 2; r <= ranks / r; ++r) {
    if (ranks % r == 0) rows = r;
  }
  return {rows, ranks / rows};
}

template <class Function>
Json OnSession(MPI_Comm communicator, bool permute, bool rectangular, Function function) {
  int size = 0;
  Mpi(MPI_Comm_size(communicator, &size));
  auto ledger = sam::local::MemoryLedger::Create({Size{256} << 20, kWorkspaceBytes, Size{512} << 20});
  Json result;
  {
    Sizes rank_order(static_cast<Size>(size));
    std::iota(rank_order.begin(), rank_order.end(), 0);
    if (permute) std::rotate(rank_order.begin(), rank_order.begin() + 1, rank_order.end());
    const auto grid = rectangular ? std::array<Size, 2>{1, Size(size)} : Grid(size);
    auto assembly = native::BuildScalapackNativeGemmForAssembly(
        communicator, grid, rank_order, ledger, Size{1} << 20);
    auto session = assembly.TakeBackend();
    // An assertion on one rank must stop its peers before unwinding the
    // collective BLACS/MPI lifetimes that they may still be using.
    try {
      result = function(session);
    } catch (const std::exception& error) {
      Abort("session", error.what());
    } catch (...) {
      Abort("session", "unknown exception");
    }
  }
  Check(!ledger->resident_bytes() && !ledger->workspace_bytes(), "final provider ledger leaked");
  return result;
}

Json Geometry(const Dimensions& spec) {
  Sizes rows, columns;
  for (Size q = 0; q < spec.order(); ++q) {
    rows.push_back(Coordinates(spec, q, true).size());
    columns.push_back(Coordinates(spec, q, false).size());
  }
  return {{"order", spec.order()}, {"left_outer", spec.left}, {"first_physical", spec.first},
          {"input_bond", spec.middle}, {"second_physical", spec.second}, {"right_outer", spec.right},
          {"aggregate_rows_by_charge", rows}, {"aggregate_columns_by_charge", columns}};
}

NativeZnTensorOptions Options(Size tile, Size frame) {
  NativeZnTensorOptions options;
  options.tile = tile;
  options.frame_elements = frame;
  options.factor_workspace_limit_bytes = kWorkspaceBytes / 2;
  return options;
}

Json ErrorsJson(const Errors& e, bool full) {
  return {{"merged_relative_frobenius", e.merged_relative_frobenius},
          {"maximum_sector_relative_frobenius", e.maximum_sector_relative_frobenius},
          {"canonical_error", e.canonical_error},
          {"checked_coefficients", e.checked_coefficients},
          {"checked_gram_entries", e.checked_gram_entries},
          {"oracle_coverage", full ? "complete_charge_allowed_state" : "deterministic_sample"}};
}

Json GroupEvidence(const Session& session, const NativeZnCenterStatistics& s, Size active) {
  const Size expected = std::max(Size{1}, std::min(session.logical_size(), active));
  Check(s.groups == expected && s.parallel == (expected > 1) &&
        s.local_group < s.groups && (s.waves > 0) == (active > 0),
        "unexpected actual center group count or execution");
  const std::array<std::uint64_t, 3> mine{s.groups, s.local_group, s.local_group_ranks};
  std::vector<std::uint64_t> all(3 * session.logical_size());
  Mpi(MPI_Allgather(mine.data(), int(mine.size()), MPI_UINT64_T,
                    all.data(), int(mine.size()), MPI_UINT64_T, session.borrowed_communicator()));
  std::vector<Sizes> members(s.groups);
  for (Size rank = 0; rank < session.logical_size(); ++rank) {
    Check(all[3 * rank] == s.groups && all[3 * rank + 1] < s.groups, "member group records disagree");
    members[all[3 * rank + 1]].push_back(rank);
  }
  for (Size rank = 0; rank < session.logical_size(); ++rank) {
    Check(members[all[3 * rank + 1]].size() == all[3 * rank + 2], "child communicator rank count differs");
  }
  return {{"groups", s.groups}, {"parallel", s.parallel}, {"parent_grid", session.grid()},
          {"parent_owner_order", session.rank_order()}, {"parent_members_by_group", members},
          {"session_reused", s.session_reused}, {"session_builds", s.session_builds},
          {"session_hits", s.session_hits}, {"waves", s.waves}};
}

Json RankLocalStageEvidence(const Session& session, const NativeZnCenterStatistics& s, Size active) {
  const auto comm = session.borrowed_communicator();
  const std::array<double, 9> times{s.planning_seconds, s.session_seconds, s.output_allocation_seconds,
      s.input_route_seconds, s.factor_seconds, s.absorb_seconds, s.output_route_seconds,
      s.validation_seconds, s.total_seconds};
  std::array<double, times.size()> maxima{};
  for (const auto elapsed : times) Check(std::isfinite(elapsed) && elapsed >= 0., "invalid center stage time");
  Mpi(MPI_Allreduce(times.data(), maxima.data(), int(times.size()), MPI_DOUBLE, MPI_MAX, comm));
  const std::array<std::uint64_t, 6> route{s.input_route.local_repacked_values, s.input_route.remote_sent_values,
      s.input_route.redistribution_wire_sent_bytes, s.output_route.local_repacked_values,
      s.output_route.remote_sent_values, s.output_route.redistribution_wire_sent_bytes};
  std::array<std::uint64_t, route.size()> summed{};
  Mpi(MPI_Allreduce(route.data(), summed.data(), int(route.size()), MPI_UINT64_T, MPI_SUM, comm));
  std::uint64_t peak = s.ledger_peak_total_bytes;
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &peak, 1, MPI_UINT64_T, MPI_MAX, comm));
  Check(peak && bool(summed[0] + summed[1]) == (active > 0) && bool(summed[3] + summed[4]) == (active > 0),
        "center direct-route or ledger evidence differs");
  return {{"maximum_rank_local_stage_seconds", {
      {"planning", maxima[0]}, {"session", maxima[1]}, {"output_allocation", maxima[2]},
      {"input_route", maxima[3]}, {"factor", maxima[4]}, {"absorption", maxima[5]},
      {"output_route", maxima[6]}, {"validation", maxima[7]}, {"total", maxima[8]}}},
      {"summed_rank_route_values", {{"input_local", summed[0]}, {"input_remote_sent", summed[1]},
        {"input_wire_sent_bytes", summed[2]}, {"output_local", summed[3]},
        {"output_remote_sent", summed[4]}, {"output_wire_sent_bytes", summed[5]}}},
      {"maximum_member_ledger_high_water_bytes", peak}};
}

Size Active(const Sizes& kept) {
  return std::count_if(kept.begin(), kept.end(), [](Size value) { return value != 0; });
}

struct Observations {
  Json evidence;
  std::vector<Wide> coefficients;
};
struct MoveResult {
  NativeZnCenterResult pair;
  Observations observed;
};

double CompareStates(const Observations& baseline, const Observations& candidate) {
  Check(baseline.coefficients.size() == candidate.coefficients.size(), "same-input state coverage differs");
  long double difference = 0.L, baseline_weight = 0.L;
  for (Size i = 0; i < baseline.coefficients.size(); ++i) {
    difference += std::norm(candidate.coefficients[i] - baseline.coefficients[i]);
    baseline_weight += std::norm(baseline.coefficients[i]);
  }
  Check(baseline_weight > 0.L || difference == 0.L, "zero baseline became nonzero");
  const long double relative = baseline_weight > 0.L ? std::sqrt(difference / baseline_weight) : 0.L;
  Check(relative <= kTolerance, "candidate merged state disagrees with same-input baseline");
  return double(relative);
}

MoveResult Move(const Session& session, const Dimensions& spec, Size seed, const Pair& input,
                bool right, NativeZnTensorOptions options, bool grouped, Context* context,
                bool full, const Dimensions* original = nullptr) {
  const auto comm = session.borrowed_communicator();
  const auto direction = right ? NativeZnCenterDirection::kRight : NativeZnCenterDirection::kLeft;
  const InputBytes bytes(input);
  const Size builds = context ? context->session_builds : 0;
  const Size hits = context ? context->session_hits : 0;
  const void* previous = context ? context->implementation.get() : nullptr;
  const Size workspace = session.ledger()->workspace_bytes();
  Mpi(MPI_Barrier(comm));
  const double started = MPI_Wtime();
  auto result = grouped
      ? native::CenterScalapackZnPairGrouped(session, input.left, input.right, direction, options, context)
      : native::CenterScalapackZnPair(session, input.left, input.right, direction, options);
  double maximum = MPI_Wtime() - started;
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &maximum, 1, MPI_DOUBLE, MPI_MAX, comm));
  bytes.CheckUnchanged(input);
  Check(std::isfinite(maximum) && maximum >= 0., "invalid complete center wall time");
  Check(session.ledger()->workspace_bytes() == workspace, "center retained transient workspace");
  const auto kept = Kept(spec, right);
  const Size active = Active(kept);
  Check(result.factorized_sectors == active, "factorized sector count differs");
  std::vector<Wide> coefficients;
  Json evidence = ErrorsJson(
      Verify(session, original ? *original : spec, seed, input, result, kept, right, full, coefficients), full);
  evidence["maximum_rank_seconds"] = maximum;
  evidence["factorized_sectors"] = result.factorized_sectors;
  evidence["output_bond"] = kept;
  evidence["input_bytes_unchanged"] = true;
  if (grouped) {
    const auto& s = result.statistics;
    evidence.update(GroupEvidence(session, s, active));
    evidence.update(RankLocalStageEvidence(session, s, active));
    if (context) {
      Check(context->implementation && context->parent == &session &&
            context->parent_grid_identity == session.grid_identity() && context->groups == s.groups,
            "center cache does not own the actual parent session and group count");
      Check(context->session_builds == builds + s.session_builds &&
            context->session_hits == hits + s.session_hits &&
            s.session_builds == Size(!s.session_reused) && s.session_hits == Size(s.session_reused),
            "center cache diagnostics disagree with actual context state");
      Check(!s.session_reused || context->implementation.get() == previous, "cache hit changed session identity");
    }
  }
  return {std::move(result), {std::move(evidence), std::move(coefficients)}};
}

Dimensions Z3() { return {{2, 1, 0}, {1, 1, 0}, {6, 3, 0}, {2, 1, 0}, {1, 2, 0}}; }
Dimensions Z4() { return {{0, 0, 2, 0}, {2, 0, 1, 0}, {3, 0, 6, 2}, {2, 1, 0, 3}, {2, 0, 3, 1}}; }
Dimensions Z7() { return {{4, 3, 0, 2, 1, 4, 2}, {3, 2, 1, 0, 2, 1, 1}, {3, 7, 4, 0, 8, 5, 7},
                         {4, 2, 3, 2, 0, 1, 2}, {2, 0, 4, 5, 1, 3, 2}}; }

const char* Direction(bool right) { return right ? "right" : "left"; }

Json BasicCases(const Session& session, const Dimensions& spec, const std::string& label, bool round_trip) {
  const auto options = Options(3, 73);
  constexpr Size seed = 102;
  const auto input = MakeInput(session, spec, 2, seed);
  const InputBytes original(input);
  Json results = Json::array();
  for (bool right : {true, false}) {
    Context context;
    auto baseline = Move(session, spec, seed, input, right, options, false, nullptr, true).observed;
    auto grouped = Move(session, spec, seed, input, right, options, true, &context, true);
    Check(!grouped.pair.statistics.session_reused && grouped.pair.statistics.session_builds == 1,
          "fresh context did not build a center session");
    const double difference = CompareStates(baseline, grouped.observed);
    Json sample{{"label", label}, {"direction", Direction(right)}, {"geometry", Geometry(spec)},
                {"baseline", std::move(baseline.evidence)}, {"grouped", grouped.observed.evidence},
                {"candidate_vs_baseline_relative_frobenius", difference}};
    if (round_trip) {
      auto changed = spec;
      changed.middle = Kept(spec, right);
      sample["round_trip"] =
          Move(session, changed, seed, grouped.pair, !right, options, true, nullptr, true, &spec).observed.evidence;
    }
    original.CheckUnchanged(input);
    results.push_back(std::move(sample));
  }
  return results;
}

template <class Expected, class Function>
void Rejected(const Session& session, const Pair& input, Function function, const char* label) {
  const InputBytes original(input);
  int right_type = 0;
  try {
    function();
  } catch (const Expected&) {
    right_type = 1;
  } catch (const std::exception& error) {
    std::cerr << label << " raised unexpected exception on parent rank " << session.logical_rank()
              << ' ' << error.what() << '\n';
  }
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &right_type, 1, MPI_INT, MPI_MIN, session.borrowed_communicator()));
  Check(right_type == 1, label);
  original.CheckUnchanged(input);
}

Json CacheAndFailures(const Session& session) {
  const auto options = Options(3, 73);
  const auto spec = Z7();
  const auto input = MakeInput(session, spec, 2, 701);
  const auto other_values = MakeInput(session, spec, 2, 702);
  Context context;
  const auto cold = Move(session, spec, 701, input, true, options, true, &context, true).observed.evidence;
  const auto warm = Move(session, spec, 702, other_values, true, options, true, &context, true).observed.evidence;
  Check(context.session_builds == 1 && context.session_hits == 1,
        "unchanged geometry and changed numeric payload did not reuse session");

  const auto workspace = session.ledger()->workspace_bytes();
  const auto resident = session.ledger()->resident_bytes();
  const InputBytes pristine(input);
  const auto test = [&](NativeZnCenterDirection direction, NativeZnTensorOptions opts) {
    (void)native::CenterScalapackZnPairGrouped(session, input.left, input.right, direction, opts, &context);
  };
  const auto right = NativeZnCenterDirection::kRight;
  Rejected<sam::local::LocalInputError>(session, input, [&] {
    test(session.logical_rank() == 0 ? NativeZnCenterDirection::kLeft : right, options);
  }, "rank-local direction mismatch must reject collectively");
  Rejected<sam::local::LocalInputError>(session, input, [&] {
    auto opts = options;
    if (session.logical_rank() == 0) ++opts.frame_elements;
    test(right, opts);
  }, "rank-local route options mismatch must reject collectively");

  {
    std::optional<sam::local::MemoryReservation> pressure;
    if (session.logical_rank() == 0) {
      const auto headroom = session.ledger()->available_headroom();
      pressure.emplace(session.ledger()->ReserveWorkspace(std::min(headroom.available_workspace_bytes,
                                                                  headroom.available_total_bytes.value())));
    }
    Rejected<sam::local::ResourceLimit>(session, input, [&] { test(right, options); },
                                       "rank-local ledger pressure must reject collectively");
  }
  Rejected<sam::local::LocalInputError>(session, input, [&] {
    auto opts = options;
    opts.factor_workspace_limit_bytes = 1;
    test(right, opts);
  }, "child factor workspace cap must reject on all parent members");
  {
    auto& matrix = input.left.blocks.front().matrix;
    const bool owner = session.logical_rank() == session.rank_order().front();
    native::ScalapackComplex128 saved{};
    if (owner) {
      Check(matrix.data && matrix.storage_elements, "NaN control has no local owner bytes");
      saved = matrix.data[0];
      matrix.data[0].imag = std::numeric_limits<double>::quiet_NaN();
    }
    Rejected<sam::local::NumericalFailure>(session, input, [&] { test(right, options); },
                                           "one owned NaN must reject collectively");
    if (owner) matrix.data[0] = saved;
  }
  pristine.CheckUnchanged(input);
  Check(session.ledger()->resident_bytes() == resident && session.ledger()->workspace_bytes() == workspace,
        "failed center retained buffers or discarded a compatible cached session");
  const auto recovered = Move(session, spec, 701, input, true, options, true, &context, true).observed.evidence;
  Check(recovered["session_reused"].get<bool>(), "center did not reuse a compatible session after rejection");

  std::weak_ptr<void> stale = context.implementation;
  const Size builds = context.session_builds;
  auto changed = spec;
  std::fill(changed.middle.begin() + 1, changed.middle.end(), 0);
  changed.left[0] += 2;
  const auto different = MakeInput(session, changed, 4, 703);
  const auto rebuilt = Move(session, changed, 703, different, true, options, true, &context, true).observed.evidence;
  Check(context.groups == 1 && context.session_builds == builds + 1 && stale.expired(),
        "changed active geometry did not invalidate the old group topology");
  const auto singleton_warm = Move(session, changed, 703, different, true, options, true, &context, true).observed.evidence;
  Check(singleton_warm["session_reused"].get<bool>(), "single group on rectangular parent did not reuse its session");
  auto resized = changed;
  resized.left[0] += 1;
  resized.middle[0] += 2;
  const auto resized_input = MakeInput(session, resized, 2, 704);
  const auto resized_warm = Move(session, resized, 704, resized_input, true, options, true, &context, true).observed.evidence;
  Check(resized_warm["session_reused"].get<bool>(), "new shape with unchanged singleton topology rebuilt the session");
  return {{"label", "z7_cache_and_collective_failures"}, {"cold", cold}, {"warm_new_values", warm},
          {"recovered", recovered}, {"changed_geometry", Geometry(changed)}, {"rebuilt", rebuilt},
          {"single_group_warm", singleton_warm}, {"resized_single_group_geometry", Geometry(resized)},
          {"resized_single_group_warm", resized_warm},
          {"rejections", {"direction_mismatch", "route_options_mismatch", "single_rank_ledger_pressure",
                           "child_factor_workspace_limit", "single_owned_nan"}}};
}

Dimensions PerformanceDimensions(const Arguments& args, bool wide) {
  constexpr Size order = 4;
  const sam::symmetry::ZnColumnBasis basis(order);
  Sizes one(order), two(order), left(order), middle(order), right(order);
  for (Size q = 0; q < order; ++q) {
    one[q] = basis.charge_size(q);
    left[q] = args.outer_left + q % 3;
    middle[q] = args.bond + q % 3;
    right[q] = args.outer_right + (q + 1) % 3;
  }
  for (Size q = 0; q < order; ++q) {
    for (Size p = 0; p < order; ++p) two[q] += one[p] * one[(q + order - p) % order];
  }
  return {left, one, middle, wide ? two : one, right};
}
}  // namespace

Json Correctness(int world_rank, int world_size) {
  auto results = OnSession(MPI_COMM_WORLD, true, true, [&](const Session& session) {
    Json records = Json::array();
    for (const auto& spec : {Z3(), Z4(), Z7()}) {
      for (auto& record : BasicCases(session, spec, "z" + std::to_string(spec.order()), true)) {
        records.push_back(std::move(record));
      }
    }
    records.push_back(CacheAndFailures(session));
    auto empty = Z3();
    std::fill(empty.middle.begin(), empty.middle.end(), 0);
    for (auto& record : BasicCases(session, empty, "z3_all_empty_middle", false)) {
      records.push_back(std::move(record));
    }
    return records;
  });
  const int members = std::min(3, world_size - 1);
  const bool included = world_rank < members;
  MPI_Comm subset = MPI_COMM_NULL;
  Mpi(MPI_Comm_split(MPI_COMM_WORLD, included ? 0 : MPI_UNDEFINED, -world_rank, &subset));
  if (included) {
    auto subgroup = OnSession(subset, true, false, [&](const Session& session) {
      auto records = BasicCases(session, Z4(), "z4_reordered_proper_subcommunicator", true);
      Sizes world_members;
      for (int rank = members; rank > 0; --rank) world_members.push_back(static_cast<Size>(rank - 1));
      for (auto& record : records) record["parent_members_in_world"] = world_members;
      return records;
    });
    for (auto& record : subgroup) results.push_back(std::move(record));
    Mpi(MPI_Comm_free(&subset));
  }
  Mpi(MPI_Barrier(MPI_COMM_WORLD));
  return results;
}

Json Performance(const Arguments& args, int world_size) {
  Check(world_size > 4, "performance requires at least five parent ranks for a distributed Z4 subgroup");
  return OnSession(MPI_COMM_WORLD, false, false, [&](const Session& session) {
    Json results = Json::array();
    const auto options = Options(args.tile, 65536);
    constexpr Size seed = 277;
    for (bool wide : {false, true}) {
      const auto spec = PerformanceDimensions(args, wide);
      const auto input = MakeInput(session, spec, args.tile, seed);
      for (bool right : {true, false}) {
        Context context;
        auto first = Move(session, spec, seed, input, right, options, false, nullptr, false).observed;
        auto repeat = Move(session, spec, seed, input, right, options, false, nullptr, false).observed;
        auto cold = Move(session, spec, seed, input, right, options, true, &context, false).observed;
        auto warm = Move(session, spec, seed, input, right, options, true, &context, false).observed;
        Check(context.session_builds == 1 && context.session_hits == 1, "performance cold/warm context failed");
        const auto membership = warm.evidence.at("parent_members_by_group").get<std::vector<Sizes>>();
        Check(membership.size() > 1 &&
              std::any_of(membership.begin(), membership.end(), [](const auto& group) { return group.size() > 1; }),
              "performance did not exercise both multiple groups and a distributed child factorization");
        const double cold_difference = CompareStates(first, cold), warm_difference = CompareStates(repeat, warm);
        results.push_back({{"label", wide ? "z4_single_double" : "z4_single_single"},
                           {"direction", Direction(right)}, {"geometry", Geometry(spec)},
                           {"tile", options.tile}, {"frame_elements", options.frame_elements},
                           {"baseline_cold", std::move(first.evidence)}, {"baseline_warm", std::move(repeat.evidence)},
                           {"grouped_cold", std::move(cold.evidence)}, {"grouped_warm", std::move(warm.evidence)},
                           {"cold_candidate_vs_baseline_relative_frobenius", cold_difference},
                           {"warm_candidate_vs_baseline_relative_frobenius", warm_difference}});
      }
    }
    return results;
  });
}
}  // namespace center_bench

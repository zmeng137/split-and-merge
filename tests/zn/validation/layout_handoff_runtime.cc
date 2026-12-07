#include "layout_handoff.h"
#include "core/sha256.h"
#include "mps/native/mpi_native_tensor_runtime.h"
#include "symmetry/distributed/scalapack_zn_state_io.h"
#include "symmetry/distributed/scalapack_zn_swap_runtime.h"
#include <algorithm>
#include <array>
#include <fstream>
#include <numeric>

namespace layout_handoff {
namespace {
namespace dist = sam::distributed;
namespace fs = std::filesystem;
using Kind = dist::SwapOperationKind;
using Moment = native::NativeZnMoments;
using Complex = std::complex<double>;
constexpr Size kTile = 7, kFrame = 127;
constexpr Size kDeveloperBudget = 8 * kMiB;
struct Case {
  const char* name;
  bool automatic, exact;
  Size columns, chi, operations, splits;
  double tolerance;
  const char* fingerprint;
};
constexpr std::array<Case, 3> kCases{{
    {"auto_3x5_chi64", true, true, 5, 64, 46, 6, 0., "572a01be78c30ec8"},
    {"auto_3x5_chi8", true, false, 5, 8, 46, 6, 1e-10, "c31b6ba75df78c12"},
    {"single_3x4_chi64", false, true, 4, 64, 66, 16, 0., "cbfab277ebbe192e"},
}};

dist::SwapProgram Program(const Case& c) {
  sam::torus::Json input{{"schema", "sam.swap_ising.v1"},
      {"grid", {{"rows", 3}, {"columns", c.columns}}}, {"hamiltonian", {{"J", -1.}, {"h", 2.}}},
      {"evolution", {{"dt", .25}, {"steps", 2}}},
      {"initial_state", {{"kind", "uniform_ry"}, {"theta", .17453292519943295}}},
      {"numerics", {{"chi_max", c.chi}, {"trunc_tol", c.tolerance}}}};
  if (c.automatic) input["routing"] = {{"mode", "auto_pairs"}};
  else input["partitions"] = {{{"name", "single_a"}, {"columns", {{1}, {2}, {3}, {4}}}},
                              {{"name", "single_b"}, {"columns", {{2}, {3}, {4}, {1}}}}};
  auto program = dist::CompileSwapProgram(dist::ParseSwapIsingSpec(input));
  auto rebuilt = dist::ParseAuthenticatedSwapProgram(dist::ToCanonicalJson(program));
  Check(rebuilt.fingerprint == c.fingerprint && rebuilt.operations.size() == c.operations &&
        rebuilt.split_count == c.splits, "authenticated runtime program differs from the approved fixture");
  return rebuilt;
}

// Bounded developer-only ED moments adapted from zn_matched_resume_control.cc.
// All RX/ZZ edges come from torus geometry, never the compiled schedule.
std::array<Moment, 3> DenseMoments(const sam::torus::TorusIsingSpec& spec) {
  const Size rows = spec.grid.rows, cols = spec.grid.columns, n = rows * cols;
  Check(n <= 15 && spec.steps == 2, "runtime oracle exceeds independent Dense envelope");
  const Size dimension = Size{1} << n;
  Check(dimension * (2 * sizeof(Complex) + sizeof(int)) <= 2 * kMiB, "dense allocation exceeds its envelope");
  const auto z = [](Size word, Size i) { return word & (Size{1} << i) ? -1 : 1; };
  std::vector<Complex> state(dimension, 1.), zz(dimension);
  std::vector<int> magnetization(dimension);
  const double up = std::cos(spec.initial.theta / 2), down = std::sin(spec.initial.theta / 2);
  for (Size word = 0; word < dimension; ++word) {
    int energy = 0;
    for (Size i = 0; i < n; ++i) {
      const int spin = z(word, i);
      state[word] *= spin > 0 ? up : down;
      magnetization[word] += spin;
      const Size row = i % rows, col = i / rows;
      energy += spin * (z(word, col * rows + (row + 1) % rows) + z(word, ((col + 1) % cols) * rows + row));
    }
    zz[word] = std::polar(1., -spec.model.J * spec.dt * energy);
  }
  const auto rx = [&] {
    const double c = std::cos(spec.model.h * spec.dt / 2);
    const Complex d(0., -std::sin(spec.model.h * spec.dt / 2));
    for (Size bit = 1; bit < dimension; bit *= 2) for (Size word = 0; word < dimension; ++word) if (!(word & bit)) {
      const Complex a = state[word], b = state[word | bit];
      state[word] = c * a + d * b;
      state[word | bit] = d * a + c * b;
    }
  };
  std::array<Moment, 3> result{};
  for (Size step = 0; step < result.size(); ++step) {
    if (step) {
      rx();
      for (Size i = 0; i < dimension; ++i) state[i] *= zz[i];
      rx();
    }
    auto& m = result[step];
    for (Size i = 0; i < dimension; ++i) {
      const double w = std::norm(state[i]), z_scaled = double(magnetization[i]) / n;
      m.norm2 += w; m.mz += w * z_scaled; m.mz2 += w * z_scaled * z_scaled;
    }
    m.mz /= m.norm2; m.mz2 /= m.norm2;
  }
  return result;
}
double Error(const Moment& a, const Moment& b) {
  return std::max({std::abs(a.norm2 - b.norm2), std::abs(a.mz - b.mz), std::abs(a.mz2 - b.mz2)});
}
Json Moments(Size step, const Moment& value) {
  return {{"step", step}, {"norm2", value.norm2}, {"mz", value.mz}, {"mz2", value.mz2}};
}
struct Split {
  Size ordinal = 0;
  sam::local::ZnTruncationDecision decision;
  bool normalized = false, consumed = false, partial = false;
  std::vector<std::vector<double>> lambda;
  std::vector<std::array<double, 4>> residuals;
};
struct Run {
  Json result;
  std::array<Moment, 3> moments{};
  std::vector<Split> splits;
  long double log_retained = 0;
};

std::vector<std::pair<char, Size>> EventOrder(const dist::SwapProgram& program) {
  std::vector<std::pair<char, Size>> result;
  for (Size i = 0; i < program.operations.size(); ++i) {
    const auto& op = program.operations[i];
    if (op.kind == Kind::kSplit) result.emplace_back('S', i);
    if (op.kind == Kind::kMeasurement) result.emplace_back('M', op.step);
    result.emplace_back('O', i);
  }
  return result;
}
std::string Hash(const fs::path& path) { return sam::Sha256Hex(sam::ComputeFileSha256(path)); }
void WriteNew(const fs::path& path, const std::string& content) {
  native::native_runtime::Require(!fs::exists(path), "refusing to overwrite input/program evidence");
  std::ofstream file(path, std::ios::binary);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  file.write(content.data(), static_cast<std::streamsize>(content.size()));
  file.close();
}
double Delta(long double a, long double b) {
  native::native_runtime::Require(std::isfinite(a) && std::isfinite(b), "nonfinite split or state evidence");
  return double(std::abs(a - b) / std::max({1.L, std::abs(a), std::abs(b)}));
}

Run Execute(const Session& s, const Case& c, const dist::SwapProgram& program, const ExportIdentity& identity,
            bool enabled, const std::array<Moment, 3>& dense) {
  using native::native_runtime::Phase;
  const auto comm = s.borrowed_communicator();
  const std::array<Size, 2> baseline{s.ledger()->resident_bytes(), s.ledger()->workspace_bytes()};
  Setting("SAM_ZN_MERGE_CUT_HANDOFF", enabled ? "1" : "0");
  const bool hits = enabled && c.automatic;
  const Sizes expected_merges = hits ? Sizes{9, 31} : Sizes{}, expected_recuts = hits ? Sizes{10, 32} : Sizes{};
  const Sizes barriers = c.automatic ? Sizes{12, 20, 34, 42} : Sizes{};
  for (Size at : barriers)
    Check(program.operations.at(at).kind == Kind::kMerge && program.operations.at(at + 1).kind == Kind::kZZ,
          "approved gate barrier no longer has merge followed by ZZ");
  const auto expected = EventOrder(program);
  const auto name = std::string(c.name) + (enabled ? "-on" : "-off");
  const std::string input_file = name + ".input.json", program_file = name + ".program.json";
  const auto spec = dist::SwapSpecToJson(program.spec);
  const auto spec_bytes = spec.dump(2) + "\n", program_bytes = dist::ToCanonicalJson(program).dump(2) + "\n";
  Check(program_bytes.size() + spec_bytes.size() <= 512 * 1024, "program evidence exceeds developer admission");
  Phase(comm, [&] {
    native::native_runtime::Require(fs::is_directory(identity.root) && !fs::exists(identity.root / name),
                                    "state export requires an existing shared parent and a new run directory");
    if (!s.logical_rank()) {
      WriteNew(identity.root / input_file, spec_bytes);
      WriteNew(identity.root / program_file, program_bytes);
    }
  });
  native::NativeZnStateExportContext context;
  context.source_commit = identity.source_commit;
  context.source_sha256 = identity.source_sha256;
  context.executable_sha256 = identity.executable_sha256;
  Phase(comm, [&] {
    context.input_sha256 = Hash(identity.root / input_file);
    context.program_sha256 = Hash(identity.root / program_file);
  });
  const auto actual_hashes = Json::array({context.input_sha256, context.program_sha256});
  for (const auto& other : GatherJson(actual_hashes, comm))
    Check(actual_hashes == other, "export input/program digests differ among ranks");
  const auto expected_hash = [](const std::string& bytes) {
    return sam::Sha256Hex(sam::ComputeSha256(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
  };
  Check(context.input_sha256 == expected_hash(spec_bytes) && context.program_sha256 == expected_hash(program_bytes),
        "published exact spec/program hash differs from actual execution inputs");

  Run run;
  run.splits.reserve(c.splits);
  std::vector<native::NativeZnSwapOperationRecord> operations;
  operations.reserve(c.operations);
  Size next_event = 0, next_measurement = 0;
  const auto Event = [&](char type, Size ordinal) {
    native::native_runtime::Require(next_event < expected.size() && expected[next_event++] == std::make_pair(type, ordinal),
          "runtime callback order differs from original authenticated program");
  };
  native::NativeZnSwapObserver observer;
  observer.split = [&](Size ordinal, const native::NativeZnSvdResult& svd) {
    Event('S', ordinal);
    const auto& d = svd.truncation;
    native::native_runtime::Require(run.splits.size() < c.splits && svd.sectors.size() == program.spec.grid.rows &&
          d.retained_by_charge.size() == svd.sectors.size() && d.retained_rank && d.retained_rank <= c.chi &&
          d.total_weight > 0 && d.kept_weight > 0 && d.discarded_weight >= 0 &&
          Delta(d.total_weight, d.kept_weight + d.discarded_weight) <= kTolerance && svd.lambda_normalized &&
          std::accumulate(d.retained_by_charge.begin(), d.retained_by_charge.end(), Size{0}) == d.retained_rank,
          "runtime split weight/rank/lambda normalization invalid");
    if (c.exact) native::native_runtime::Require(d.relative_discarded_weight <= kTolerance * kTolerance,
                       "chi64 independent ED control discarded appreciable weight");
    Split result;
    result.ordinal = ordinal; result.decision = d; result.normalized = svd.lambda_normalized;
    result.consumed = svd.factors_consumed_by_split; result.partial = svd.partial_svd_used;
    long double lambda_weight = 0;
    for (Size q = 0; q < svd.sectors.size(); ++q) {
      const auto& sector = svd.sectors[q];
      native::native_runtime::Require(sector.retained_rank == d.retained_by_charge[q] && sector.lambda.size() == sector.retained_rank,
            "runtime split sector retained rank/lambda differs");
      if (result.consumed) native::native_runtime::Require(sector.u.shape == Shape{} && sector.vh.shape == Shape{},
                                 "split-from-group retained consumed factor payload");
      else if (sector.retained_rank) native::native_runtime::Require(sector.u.shape[1] == sector.retained_rank &&
                                          sector.vh.shape[0] == sector.retained_rank,
                                          "split observer lost its live factors");
      for (double value : sector.lambda) {
        native::native_runtime::Require(std::isfinite(value) && value >= 0, "runtime split lambda is invalid");
        lambda_weight += static_cast<long double>(value) * value;
      }
      result.lambda.push_back(sector.lambda);
      const std::array<double, 4> residuals{sector.projection_residual_upper, sector.missing_after_prefix_upper,
          sector.maximum_retained_relative_residual, sector.retained_normalized_residual_frobenius};
      for (double value : residuals) native::native_runtime::Require(std::isfinite(value) && value >= 0, "invalid split residual diagnostic");
      result.residuals.push_back(residuals);
    }
    native::native_runtime::Require(Delta(lambda_weight, 1.L) <= kTolerance, "observed Schmidt lambda has wrong total weight");
    run.splits.push_back(std::move(result));
  };
  observer.measurement = [&](Size step, const Moment& value) {
    Event('M', step);
    native::native_runtime::Require(step == next_measurement++ && step < run.moments.size() && std::isfinite(value.norm2) &&
          value.norm2 > 0 && std::isfinite(value.mz) && std::isfinite(value.mz2),
          "runtime measurement is missing, out of sequence or invalid");
    run.moments[step] = value;
  };
  observer.operation = [&](const native::NativeZnSwapOperationRecord& row) {
    Event('O', row.operation);
    native::native_runtime::Require(operations.size() < c.operations && row.operation == operations.size(), "invalid operation ordinal");
    const auto& op = program.operations[row.operation];
    native::native_runtime::Require(row.step == op.step && row.center == op.after.center && row.peak_total_bytes <= kRankLimit &&
          std::isfinite(row.elapsed_seconds) && std::isfinite(row.maximum_member_seconds) &&
          row.elapsed_seconds >= 0 && row.maximum_member_seconds >= row.elapsed_seconds &&
          std::isfinite(row.log_retained_weight_product), "runtime operation boundary or ledger evidence differs");
    operations.push_back(row);
  };

  Json measurements = Json::array(), exact_moments = Json::array(), steps = Json::array(), splits = Json::array();
  Json fragments = Json::array();
  Sizes merge_ordinals, recut_ordinals;
  std::array<std::uint64_t, 3> local_route{}, global_route{};
  Size pending_split = c.operations;
  double exact_error = 0., max_runtime = 0.;
  native::NativeZnStateExportReceipt receipt;
  native::NativeZnSwapOptions options;
  options.tensor.tile = options.gate.output_tile = kTile;
  options.tensor.frame_elements = options.gate.route_frame_elements = kFrame;
  {
    const auto state = native::RunScalapackZnSwap(s, program, options, observer);
    Check(next_event == expected.size() && operations.size() == c.operations &&
          run.splits.size() == c.splits && next_measurement == run.moments.size(),
          "runtime lost an authenticated callback");
    for (const auto& row : operations) {
      const auto& op = program.operations[row.operation];
      const auto at = row.operation;
      const auto& route = row.column_statistics.route;
      const bool retain = std::find(expected_merges.begin(), expected_merges.end(), at) != expected_merges.end();
      const bool recut = std::find(expected_recuts.begin(), expected_recuts.end(), at) != expected_recuts.end();
      Check(row.merge_pair_retained == retain && row.cut_from_retained_pair == recut,
            "actual retained-pair hits differ from expected original ordinals");
      if (op.kind == Kind::kRX || op.kind == Kind::kZZ || op.kind == Kind::kMoveCenter ||
          op.kind == Kind::kMeasurement || op.kind == Kind::kInitialize)
        Check(pending_split == c.operations && !retain && !recut, "pending pair escaped a runtime barrier");
      if (retain) {
        Check(pending_split == c.operations && op.kind == Kind::kMerge && !route.redistribution_passes &&
              row.merge_route != native::NativeZnMergeRoute::kNone && row.column_statistics.merge_seconds >= 0.,
              "retained merge performed an extra remap or has no numerical merge route");
        pending_split = at + 2; merge_ordinals.push_back(at);
      }
      if (recut) {
        Check(at + 1 == pending_split && op.kind == Kind::kPermute && row.permutation_fused_with_cut &&
              route.owner_exchange_detail_available && route.redistribution_passes == 1,
              "retained recut did not perform exactly one observed owner route");
        recut_ordinals.push_back(at);
      }
      if (at == pending_split) {
        Check(op.kind == Kind::kSplit && row.used_prepared_cut && !retain && !recut,
              "retained recut was not consumed once by its original split");
        pending_split = c.operations;
      }
      if (std::find(barriers.begin(), barriers.end(), at) != barriers.end())
        Check(!retain && route.redistribution_passes == 1, "merge with following physical gate bypassed grouped storage");
      local_route[0] += route.redistribution_passes;
      local_route[1] += route.redistribution_wire_sent_bytes;
      local_route[2] += route.redistribution_wire_received_bytes;
      max_runtime += row.maximum_member_seconds;
      steps.push_back({{"operation", at}, {"step", row.step}, {"center", row.center},
          {"merge_pair_retained", retain}, {"cut_from_retained_pair", recut},
          {"used_prepared_cut", row.used_prepared_cut}, {"split_direct_from_sector_groups", row.split_direct_from_sector_groups},
          {"column_route_passes", route.redistribution_passes}, {"maximum_member_seconds", row.maximum_member_seconds}});
    }
    Check(merge_ordinals == expected_merges && recut_ordinals == expected_recuts && pending_split == c.operations,
          "runtime pending pair did not drain before export");
    Mpi(MPI_Allreduce(local_route.data(), global_route.data(), int(global_route.size()), MPI_UINT64_T, MPI_SUM, comm));
    Check(global_route[0] == local_route[0] * s.logical_size() && global_route[1] == global_route[2],
          "runtime grouped column route evidence disagrees across ranks");
    if (c.automatic) for (Size at : {9U, 31U}) {
      double local_seconds = 0, max_member_seconds = 0;
      std::uint64_t local_wire = 0, global_wire = 0, passes = 0, frames = 0;
      for (Size i = at; i <= at + 2; ++i) {
        const auto& row = operations.at(i);
        const auto& route = row.column_statistics.route;
        local_seconds += row.elapsed_seconds;
        local_wire += route.redistribution_wire_sent_bytes;
        passes += route.redistribution_passes; frames += route.redistribution_frames;
      }
      Check(passes == (enabled ? 1U : 2U), "actual merge/permute/split fragment did not remove one grouped route");
      Mpi(MPI_Allreduce(&local_seconds, &max_member_seconds, 1, MPI_DOUBLE, MPI_MAX, comm));
      Mpi(MPI_Allreduce(&local_wire, &global_wire, 1, MPI_UINT64_T, MPI_SUM, comm));
      fragments.push_back({{"merge", at}, {"permute", at + 1}, {"split", at + 2},
          {"max_member_sum_operation_seconds", max_member_seconds}, {"grouped_column_route_passes", passes},
          {"grouped_column_route_frames", frames}, {"grouped_column_route_global_wire_bytes", global_wire}});
    }
    for (Size i = 0; i < run.moments.size(); ++i) {
      exact_error = std::max(exact_error, Error(run.moments[i], dense[i]));
      measurements.push_back(Moments(i, run.moments[i]));
      exact_moments.push_back(Moments(i, dense[i]));
    }
    if (c.exact) Check(exact_error <= kTolerance, "runtime chi64 measurement differs from independent Dense moments");
    else Check(std::any_of(run.splits.begin(), run.splits.end(), [](const Split& row) {
      return row.decision.discarded_weight > kTolerance && row.decision.rank_cap_prevented_next_group;
    }), "finite-chi case did not exercise actual truncation");
    run.log_retained = state.log_retained_weight_product;
    const auto& final = program.operations.back();
    Check(final.kind == Kind::kMeasurement && state.completed_steps == program.spec.steps &&
          state.center == final.after.center && state.tensors.size() == final.after.columns.size() &&
          state.columns.size() == program.spec.grid.columns && state.metadata_lease &&
          state.metadata_lease->BelongsTo(s.ledger()) && std::isfinite(run.log_retained),
          "runtime final state is not an exportable complete measurement boundary");
    Size offset = 0;
    const zn::ZnColumnBasis physical(program.spec.grid.rows);
    for (Size i = 0; i < state.tensors.size(); ++i) {
      const auto& site = final.after.columns[i];
      const auto& tensor = state.tensors[i];
      Check(tensor.layout && tensor.metadata_lease && tensor.metadata_lease->BelongsTo(s.ledger()) &&
            tensor.layout->physical() == zn::ZnColumnProduct(zn::ZnChargeSpace::Physical(physical), site.size()).space(), "final tensor has wrong physical basis");
      for (Size column : site) Check(state.columns.at(offset++) == column, "final tensor physical columns differ");
    }
    Check(offset == state.columns.size(), "incomplete final physical column ordering");
    context.final_moments_available = true;
    context.final_moments = run.moments.back();
    context.execution_metadata = {{"case", c.name}, {"flag", int(enabled)}, {"tile", kTile}, {"frame_elements", kFrame},
        {"grid", s.grid()}, {"rank_order", s.rank_order()}, {"rank_ledger_limit_bytes", kRankLimit},
        {"node_ledger_allowance_bytes", kNodeLimit}, {"route_admitted_workspace_bytes", 0},
        {"maximum_rank_developer_output_envelope_bytes", kDeveloperBudget}};
    receipt = native::WriteScalapackZnFinalState(s, state, program, identity.root / name, context);
    Check(receipt.manifest_path == identity.root / name / "manifest.json" && receipt.payload_bytes &&
          receipt.shard_count == s.logical_size() && receipt.manifest_sha256.size() == 64,
          "native writer did not produce an actual complete final-state receipt");
  }
  Check(s.ledger()->resident_bytes() == baseline[0] && s.ledger()->workspace_bytes() == baseline[1],
        "runtime execution/export leaked ledger charges");
  for (const auto& row : run.splits) {
    const auto& d = row.decision;
    splits.push_back({{"ordinal", row.ordinal}, {"retained_by_charge", d.retained_by_charge}, {"full_rank", d.full_rank},
        {"retained_rank", d.retained_rank}, {"total_weight", d.total_weight}, {"kept_weight", d.kept_weight},
        {"discarded_weight", d.discarded_weight}, {"relative_discarded_weight", d.relative_discarded_weight},
        {"tolerance_satisfied", d.tolerance_satisfied}, {"tolerance_uncertain", d.tolerance_uncertain},
        {"rank_cap_prevented_next_group", d.rank_cap_prevented_next_group}, {"rank_cap_conflict", d.rank_cap_conflict},
        {"cluster_boundary", d.cluster_boundary}, {"lambda_normalized", row.normalized},
        {"factors_consumed_by_split", row.consumed}, {"partial_svd_used", row.partial},
        {"lambda", row.lambda}, {"residuals_by_charge", row.residuals}});
  }
  run.result = {{"name", name}, {"fixture", c.name}, {"spec", spec}, {"flag", int(enabled)},
      {"flag_overrides", {{"SAM_ZN_MERGE_CUT_HANDOFF", enabled ? "1" : "0"}}},
      {"input_file", input_file}, {"program_file", program_file}, {"manifest_file", name + "/manifest.json"},
      {"input_sha256", context.input_sha256}, {"program_sha256", context.program_sha256},
      {"manifest_sha256", receipt.manifest_sha256}, {"program_fingerprint", program.fingerprint},
      {"payload_bytes", receipt.payload_bytes}, {"shards", receipt.shard_count}, {"measurements", std::move(measurements)},
      {"dense_moments", std::move(exact_moments)}, {"maximum_dense_moment_error", exact_error},
      {"dense_equality_required", c.exact}, {"operations", std::move(steps)}, {"splits", std::move(splits)},
      {"completed_steps", program.spec.steps}, {"callback_count", expected.size()}, {"log_retained_weight_product", run.log_retained},
      {"merge_ordinals", merge_ordinals}, {"recut_ordinals", recut_ordinals}, {"gate_barrier_merge_ordinals", barriers},
      {"column_route_passes", local_route[0]}, {"global_column_route_wire_bytes", global_route[1]},
      {"merge_permute_split_fragments", std::move(fragments)},
      {"sum_maximum_operation_seconds", max_runtime}};
  Check(run.result.dump().size() <= 128 * 1024, "runtime output evidence exceeds bounded per-run envelope");
  return run;
}

Json Compare(const Case& c, const Run& off, const Run& on) {
  double moments = 0., weights = Delta(off.log_retained, on.log_retained), lambda = 0.;
  for (Size i = 0; i < off.moments.size(); ++i) moments = std::max(moments, Error(off.moments[i], on.moments[i]));
  Check(off.splits.size() == on.splits.size(), "off/on split counts differ");
  for (Size i = 0; i < off.splits.size(); ++i) {
    const auto& x = off.splits[i]; const auto& y = on.splits[i];
    const auto& a = x.decision; const auto& b = y.decision;
    Check(x.ordinal == y.ordinal && a.retained_by_charge == b.retained_by_charge && a.full_rank == b.full_rank &&
          a.retained_rank == b.retained_rank && a.tolerance_satisfied == b.tolerance_satisfied &&
          a.tolerance_uncertain == b.tolerance_uncertain && a.rank_cap_conflict == b.rank_cap_conflict &&
          a.rank_cap_prevented_next_group == b.rank_cap_prevented_next_group && a.cluster_boundary == b.cluster_boundary &&
          x.normalized == y.normalized && x.consumed == y.consumed && x.partial == y.partial,
          "off/on retained rank, numerical policy or original split ordinals differ");
    weights = std::max({weights, Delta(a.total_weight, b.total_weight), Delta(a.kept_weight, b.kept_weight),
                        Delta(a.discarded_weight, b.discarded_weight)});
    for (Size q = 0; q < x.lambda.size(); ++q) {
      Check(x.lambda[q].size() == y.lambda.at(q).size(), "off/on Schmidt lambda shape differs");
      for (Size j = 0; j < x.lambda[q].size(); ++j)
        lambda = std::max(lambda, Delta(x.lambda[q][j], y.lambda[q][j]));
    }
  }
  Check(moments <= kTolerance && weights <= kTolerance && lambda <= kTolerance,
        "off/on measurement, truncation weights or Schmidt lambda changed");
  const auto old_passes = off.result.at("column_route_passes").get<Size>();
  const auto new_passes = on.result.at("column_route_passes").get<Size>();
  Check(old_passes == new_passes + (c.automatic ? 2 : 0), "runtime grouped pass count did not reflect actual handoff hits");
  return {{"fixture", c.name}, {"maximum_moment_difference", moments}, {"maximum_weight_difference", weights},
          {"maximum_lambda_difference", lambda}, {"removed_grouped_column_route_passes", old_passes - new_passes}};
}
}  // namespace

Json Runtime(const ExportIdentity& identity) {
  return OnWorld([&](const Session& s) {
    // These allocations are caller-owned. Bound the reference vectors, specs,
    // callbacks, and result JSON separately from native production memory.
    auto budget = sam::local::MemoryLedger::Create({0, kDeveloperBudget, kDeveloperBudget});
    const auto admission = budget->ReserveWorkspace(kDeveloperBudget);
    Json runs = Json::array(), pairs = Json::array();
    for (const auto& c : kCases) {
      const auto program = Program(c);
      const auto dense = DenseMoments(program.spec);
      auto off = Execute(s, c, program, identity, false, dense);
      auto on = Execute(s, c, program, identity, true, dense);
      pairs.push_back(Compare(c, off, on));
      runs.push_back(std::move(off.result));
      runs.push_back(std::move(on.result));
    }
    Setting("SAM_ZN_MERGE_CUT_HANDOFF", "0");
    return Json{{"coverage", {{"auto_pairs", true}, {"single_columns", true}, {"odd_even_steps", true},
                {"callback_sequence", true}, {"handoff_hits", true}, {"flag_off_zero_hits", true},
                {"gate_barriers", true}, {"independent_reference", true}, {"finite_chi_pair", true},
                {"final_state_export", true}, {"export_no_pending", true}}},
                {"results", {{"runs", std::move(runs)}, {"pairwise", std::move(pairs)},
                {"developer_workspace_envelope_bytes", admission.bytes()},
                {"independent_full_state_scope", "campaign reads actual native exports; native check covers Dense moments"}}}};
  });
}
}  // namespace layout_handoff

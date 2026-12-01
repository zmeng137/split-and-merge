#include "optimization_compatibility.h"
#include "../sam_zn_center_bench/harness.h"
#include <map>
#include <numeric>
#include <tuple>

// Link the existing fixture/suite, never its old main. Its mathematics and
// coordinated-failure controls remain single-sourced in sam_zn_center_bench.
namespace center_bench {
void Mpi(int status) { optimization_compatibility::Mpi(status); }
[[noreturn]] void Abort(const char* scope, const char* message) noexcept {
  std::fprintf(stderr, "CENTER_COMPAT_SCOPE %s\n", scope);
  optimization_compatibility::Abort(message);
}
}  // namespace center_bench

namespace optimization_compatibility {
namespace {
using Dimensions = center_bench::Dimensions;
using Pair = native::NativeZnTensorPair;
using Direction = native::NativeZnCenterDirection;
using Side = native::NativeZnLambdaSide;
Dimensions Geometry() { return {{2, 1, 1}, {1, 1, 0}, {3, 2, 2}, {1, 1, 0}, {1, 2, 1}}; }
constexpr Size kSeed = 917;

long double ReferenceWeight(const Dimensions& spec) {
  long double norm = 0;
  const auto generated = [&](bool first, Size q, Size p, Size i, Size j, Size k) {
    return center_bench::Generated(kSeed, first, q, p, i, j, k);
  };
  for (Size q = 0; q < spec.order(); ++q)
    for (const auto& row : center_bench::Coordinates(spec, q, true))
      for (const auto& col : center_bench::Coordinates(spec, q, false))
        norm += std::norm(center_bench::Coefficient(q, row, col, spec.middle[q], generated));
  Check(norm > 0 && std::isfinite(norm), "invalid independent chain norm");
  return norm;
}
struct DenseBlock { Size left, physical, right; std::vector<Wide> values; };
using TensorData = std::map<std::pair<Size, Size>, DenseBlock>;
TensorData ReadTensor(const Session& s, const native::NativeZnTensor& tensor,
                      const Sizes& left, const Sizes& physical, const Sizes& right) {
  Check(tensor.layout && tensor.layout->left().multiplicities() == left &&
        tensor.layout->physical().multiplicities() == physical && tensor.layout->right().multiplicities() == right,
        "chain output multiplicities differ");
  TensorData result;
  for (Size i = 0; i < tensor.blocks.size(); ++i) {
    const auto& label = tensor.layout->blocks()[i];
    const auto q = label.left_charge, p = label.physical_charge;
    Check(q < left.size() && p < physical.size() && label.right_charge == (q + p) % left.size(),
          "chain block charge conservation differs");
    const auto r = (q + p) % left.size();
    Check(label.left_size == left[q] && label.physical_size == physical[p] && label.right_size == right[r],
          "chain block dimensions differ");
    auto dense = Dense(s, &s, tensor.blocks[i].matrix, {left[q] * physical[p], right[r]});
    Check(result.emplace(std::make_pair(q, p), DenseBlock{left[q], physical[p], right[r], std::move(dense)}).second,
          "duplicate chain tensor block");
  }
  for (Size q = 0; q < left.size(); ++q) for (Size p = 0; p < physical.size(); ++p)
    Check(bool(result.count({q, p})) == bool(left[q] && physical[p] && right[(q + p) % left.size()]),
          "missing/extraneous chain tensor block");
  return result;
}
Json VerifyState(const Session& s, const Dimensions& spec, const Pair& pair, bool right_canonical,
                 long double norm) {
  const auto middle = pair.left.layout->right().multiplicities();
  Check(pair.right.layout->left().multiplicities() == middle, "chain tensors have incompatible shared bond");
  const auto left = ReadTensor(s, pair.left, spec.left, spec.first, middle);
  const auto right = ReadTensor(s, pair.right, middle, spec.second, spec.right);
  const auto actual = [&](bool first, Size q, Size p, Size i, Size j, Size k) {
    const auto& block = (first ? left : right).at({q, p});
    Check(i < block.left && j < block.physical && k < block.right, "chain oracle coordinate out of range");
    return block.values[i + block.left * (j + block.physical * k)];
  };
  const auto generated = [&](bool first, Size q, Size p, Size i, Size j, Size k) {
    return center_bench::Generated(kSeed, first, q, p, i, j, k);
  };
  long double error = 0, gram = 0;
  Size coefficients = 0, gram_entries = 0;
  for (Size q = 0; q < spec.order(); ++q) {
    const auto rows = center_bench::Coordinates(spec, q, true);
    const auto columns = center_bench::Coordinates(spec, q, false);
    for (const auto& row : rows) for (const auto& col : columns) {
      const auto expected = center_bench::Coefficient(q, row, col, spec.middle[q], generated) / std::sqrt(norm);
      const auto got = center_bench::Coefficient(q, row, col, middle[q], actual);
      error += std::norm(got - expected); ++coefficients;
    }
    for (Size i = 0; i < middle[q]; ++i) for (Size j = 0; j < middle[q]; ++j) {
      const auto entry = center_bench::GramElement(q, right_canonical ? rows : columns,
                                                  right_canonical, i, j, actual) - Wide(i == j);
      Check(std::isfinite(entry.real()) && std::isfinite(entry.imag()), "nonfinite chain Gram entry");
      gram = std::max(gram, std::abs(entry));
      ++gram_entries;
    }
  }
  Check(coefficients && gram_entries && std::sqrt(error) < kTolerance && gram < kTolerance,
        "composed chain differs from normalized independent coefficient/Gram reference");
  return {{"relative_state_error", double(std::sqrt(error))}, {"maximum_gram_error", double(gram)},
          {"checked_coefficients", coefficients}, {"checked_gram_entries", gram_entries},
          {"normalized_reference_weight", double(norm)}};
}
Json VerifyMerged(const Session& s, const Dimensions& spec, const native::NativeZnTwoColumn& merged, long double norm) {
  long double error = 0; std::uint64_t count = 0;
  const auto generated = [&](bool first, Size q, Size p, Size i, Size j, Size k) {
    return center_bench::Generated(kSeed, first, q, p, i, j, k);
  };
  for (Size q = 0; q < spec.order(); ++q) {
    auto rows = center_bench::Coordinates(spec, q, true);
    const auto cols = center_bench::Coordinates(spec, q, false);
    // The mathematical oracle enumerates physical charge first. Public matrix
    // storage orders incoming outer charge first, then physical, then left.
    // Derive this independently rather than calling the production mapper.
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      return std::tie(a.outer_charge, a.physical_index, a.outer_index) <
             std::tie(b.outer_charge, b.physical_index, b.outer_index);
    });
    Check(merged.sectors[q].matrix.shape == Shape{rows.size(), cols.size()}, "merged chain sector shape differs");
    LocalEntries(s, merged.sectors[q].matrix, [&](Size i, Size j, const auto& z) {
      const auto reference = center_bench::Coefficient(q, rows[i], cols[j], spec.middle[q], generated) / std::sqrt(norm);
      error += std::norm(Wide(z.real, z.imag) - reference); ++count;
    });
  }
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_LONG_DOUBLE, MPI_SUM, s.borrowed_communicator()));
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_UINT64_T, MPI_SUM, s.borrowed_communicator()));
  Check(count && std::sqrt(error) < kTolerance, "final native merge differs from independently normalized input");
  return {{"relative_state_error", double(std::sqrt(error))}, {"checked_coefficients", count}};
}
}  // namespace

Json Center(int rank, int ranks) {
  auto results = center_bench::Correctness(rank, ranks);
  Check(results.size() == Size(rank < 3 ? 11 : 9), "reused center suite did not execute every required subcase");
  return {{"coverage", {{"qr", true}, {"lq", true}, {"independent_reference", true},
      {"session_reuse", true}, {"collective_rejection", true}, {"immutable_inputs", true},
      {"failure_recovery", true}, {"cache_geometry_change", true}}},
      {"expected_subcases", 11}, {"observed_subcases", results.size()},
      {"reused_suite", "sam_zn_center_bench::Correctness"},
      {"center_grouping_policy", "independent_shape_wave_planner"},
      {"suite_rank_ledger_limit_bytes", Size{512} << 20}, {"results", std::move(results)}};
}
Json Chain() {
  return OnWorld([](const Session& s) {
    const auto spec = Geometry();
    const auto input = center_bench::MakeInput(s, spec, 2, kSeed);
    const center_bench::InputBytes input_bytes(input);
    const auto norm = ReferenceWeight(spec);
    native::NativeZnTensorOptions options;
    options.tile = 3; options.frame_elements = 73; options.factor_workspace_limit_bytes = kWorkspace;
    Setting("SAM_ZN_PARTIAL_SVD", "0");
    Context svd_context, center_context;
    Json results = Json::array();
    for (const auto side : {Side::kLeft, Side::kRight}) {
      auto merged_input = native::MergeScalapackZnTensors(s, input.left, input.right, options);
      // The independent expected total precedes any destructive SVD.
      std::vector<Matrix> matrices;
      for (const auto& sector : merged_input.sectors) matrices.push_back(sector.matrix);
      const auto* prior_center = center_context.implementation.get();
      const auto center_builds = center_context.session_builds, center_hits = center_context.session_hits;
      const native::NativeZnSplitConsumer consumer{*merged_input.layout, side, options, s.grid(), s.rank_order()};
      const Size chi = std::accumulate(spec.middle.begin(), spec.middle.end(), Size{0});
      auto split = native::FactorAndSplitScalapackZnConsuming(s, std::move(matrices), {chi, kTolerance, false},
          consumer, false, true, &svd_context);
      Check(split.direct_from_sector_groups && split.svd.factors_consumed_by_split &&
            split.svd.lambda_normalized && std::abs(split.svd.truncation.kept_weight - norm) < kTolerance * norm,
            "composed split did not directly consume normalized child factors without extra truncation");
      Check(center_context.implementation.get() == prior_center && center_context.session_builds == center_builds &&
            center_context.session_hits == center_hits, "SVD evicted/mutated independent center context");
      const auto* svd_identity = svd_context.implementation.get();
      const auto* svd_topology = svd_context.completion_topology.get();
      const auto svd_builds = svd_context.session_builds, svd_hits = svd_context.session_hits;
      const center_bench::InputBytes split_bytes(split.tensors);
      Json record{{"lambda_side", side == Side::kLeft ? "left" : "right"},
                  {"split", VerifyState(s, spec, split.tensors, side == Side::kRight, norm)}};
      auto qr = native::CenterScalapackZnPairGrouped(s, split.tensors.left, split.tensors.right, Direction::kRight, options, &center_context);
      record["qr"] = VerifyState(s, spec, qr, true, norm);
      { auto warm = native::CenterScalapackZnPairGrouped(s, split.tensors.left, split.tensors.right, Direction::kRight, options, &center_context);
        Check(warm.statistics.session_reused, "same chain QR did not reuse actual center session");
        record["qr_warm"] = VerifyState(s, spec, warm, true, norm); }
      const center_bench::InputBytes qr_bytes(qr);
      auto lq = native::CenterScalapackZnPairGrouped(s, qr.left, qr.right, Direction::kLeft, options, &center_context);
      record["lq"] = VerifyState(s, spec, lq, false, norm);
      native::NativeZnMergeRoute route{};
      auto final = native::MergeScalapackZnTensors(s, lq.left, lq.right, options, route);
      record["merge"] = VerifyMerged(s, spec, final, norm);
      record["merge_route"] = static_cast<int>(route);
      split_bytes.CheckUnchanged(split.tensors); qr_bytes.CheckUnchanged(qr); input_bytes.CheckUnchanged(input);
      Check(svd_context.implementation.get() == svd_identity && svd_context.completion_topology.get() == svd_topology &&
            svd_context.session_builds == svd_builds && svd_context.session_hits == svd_hits &&
            svd_context.implementation.get() != center_context.implementation.get(), "center operations evicted/misbound SVD context");
      // Change only the center topology; next iteration must reuse the SVD.
      auto changed = spec;
      std::fill(changed.middle.begin() + 1, changed.middle.end(), 0);
      const auto singleton = center_bench::MakeInput(s, changed, 2, kSeed);
      const auto builds = center_context.session_builds;
      { auto changed_result = native::CenterScalapackZnPairGrouped(s, singleton.left, singleton.right,
            Direction::kRight, options, &center_context);
        Check(changed_result.statistics.groups == 1 && center_context.session_builds == builds + 1,
              "center topology change did not rebuild independent session"); }
      Check(svd_context.implementation.get() == svd_identity && svd_context.completion_topology.get() == svd_topology,
            "center topology change evicted cached SVD grouping");
      record["svd_session_builds"] = svd_context.session_builds;
      record["svd_session_hits"] = svd_context.session_hits;
      record["center_session_builds"] = center_context.session_builds;
      record["center_session_hits"] = center_context.session_hits;
      results.push_back(std::move(record));
    }
    Check(svd_context.session_builds == 1 && svd_context.session_hits == 1,
          "composed chain failed SVD cache reuse after center topology replacement");
    return Json{{"coverage", {{"split_qr_lq_merge", true}, {"left_lambda", true}, {"right_lambda", true},
        {"independent_reference", true}, {"separate_contexts", true}, {"immutable_inputs", true},
        {"svd_session_reuse", true}, {"center_session_reuse", true}, {"center_topology_change", true}}},
        {"flag_overrides", {{"SAM_ZN_PARTIAL_SVD", "0"}}},
        {"expected_subcases", 2}, {"observed_subcases", results.size()}, {"results", std::move(results)}};
  });
}
}  // namespace optimization_compatibility

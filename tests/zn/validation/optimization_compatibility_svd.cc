#include "optimization_compatibility.h"
#include "cluster_native_control.h"
#include "symmetry/distributed/sector_parallel/sector_parallel_support.h"
#include <algorithm>
#include <numeric>

namespace optimization_compatibility {
namespace {
struct Fixture {
  std::string name;
  Sizes rows, columns;
  std::vector<std::vector<double>> peak;
  double tail = 0;
  Size chi = 0;
  bool partial = false, complex = false, compare_unique_reconstruction = true;
  double reconstruction_tolerance = kTolerance;
  double Sigma(Size q, Size i) const { return i < peak[q].size() ? peak[q][i] : tail; }
  Wide Value(Size q, Size i, Size j) const {
    if (i != j) return {};
    const Wide phase = complex ? (q % 2 ? Wide(0, -1) : Wide(.6L, .8L)) : Wide(1);
    return phase * static_cast<long double>(Sigma(q, i));
  }
  zn::ZnTwoColumnLayout Layout() const {
    Sizes physical(rows.size(), 0); physical[0] = 1;
    return {zn::ZnChargeSpace(rows), zn::ZnChargeSpace(physical),
            zn::ZnChargeSpace(physical), zn::ZnChargeSpace(columns)};
  }
};
Fixture Complete() { return {"complete_mixed_empty", {35, 17, 0}, {31, 19, 0}, {{7, 2}, {4, 1}, {}}, 0, 2, false, true}; }
Fixture Mixed() { return {"randomized_mixed_empty", {2048, 17, 0}, {2048, 15, 0}, {{7, 2}, {4, 1}, {}}, 0, 2, true, true}; }
Fixture Fast() { return {"randomized_separated_fast", {2048, 2048, 2048}, {2048, 2048, 2048},
                         {{7, 2}, {6, 1}, {5, .5}}, 1e-14, 3, true}; }
Fixture Certificate() {
  // The physical fixture, not a lowered guard, creates a near-boundary gap:
  // band distance is above 1e-3, while the tighter residual certificate can
  // meet the explicit legacy 1e-5 limit. Runtime assertions require ACCEPT.
  return {"certificate_fast_accept", {2048, 2048, 2048}, {2048, 2048, 2048},
          {{1, 3.8e-4, 3.8e-4 - 1.4e-11}, {.1}, {1e-4}}, 1e-14, 3, true, false, true, 1e-5};
}
Fixture Difficult() { return {"nonnegligible_degenerate_cutoff", {2048, 2048, 2048}, {2048, 2048, 2048},
                              {{1, .1, .1}, {1, .1, .1}, {1, .1, .1}}, 1e-14, 4, true, false, false}; }

struct Expected {
  long double total = 0, kept = 0, discarded = 0;
  std::vector<std::pair<double, Size>> sorted;
};
Expected Spectrum(const Fixture& f) {
  Expected out;
  for (Size q = 0; q < f.rows.size(); ++q) for (Size i = 0; i < std::min(f.rows[q], f.columns[q]); ++i)
    out.sorted.emplace_back(f.Sigma(q, i), q);
  std::stable_sort(out.sorted.begin(), out.sorted.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  for (Size i = 0; i < out.sorted.size(); ++i) {
    const auto weight = static_cast<long double>(out.sorted[i].first) * out.sorted[i].first;
    out.total += weight;
    if (i < f.chi) out.kept += weight; else out.discarded += weight;
  }
  return out;
}
std::vector<Matrix> Inputs(const Session& s, const Fixture& f) {
  std::vector<Matrix> result(f.rows.size());
  for (Size q = 0; q < result.size(); ++q) if (f.rows[q] && f.columns[q])
    result[q] = Allocate(s, {f.rows[q], f.columns[q]}, 32, [&](Size i, Size j) { return f.Value(q, i, j); });
  return result;
}
Json Verify(const Session& parent, const Fixture& f, const native::NativeZnSvdResult& result,
            const native::detail::NativeZnFactorPlacement& placement) {
  const auto exact = Spectrum(f);
  const auto& tr = result.truncation;
  Check(result.sectors.size() == f.rows.size() && tr.retained_rank == f.chi &&
        tr.full_rank == exact.sorted.size() && result.lambda_normalized && placement.sources.size() == f.rows.size(),
        "SVD output rank, normalization or placement differs");
  Check(std::abs(tr.total_weight - exact.total) < kTolerance * exact.total &&
        std::abs(tr.kept_weight - exact.kept) < kTolerance * exact.total &&
        std::abs(tr.discarded_weight - exact.discarded) < kTolerance * exact.total,
        "SVD total/retained/discarded weights differ from exact singular values");
  long double residual = 0, reconstruction = 0, gram_error = 0;
  std::uint64_t checked = 0, child_owners = 0;
  Json sectors = Json::array();
  for (Size q = 0; q < result.sectors.size(); ++q) {
    const auto& factor = result.sectors[q];
    const Size kept = factor.retained_rank, m = f.rows[q], n = f.columns[q];
    Check(factor.full_rank == std::min(m, n) && factor.lambda.size() == kept && tr.retained_by_charge[q] == kept,
          "sector SVD dimensions disagree with global decision");
    const auto& values = factor.spectrum_complete ? factor.complete_spectrum : factor.projected_spectrum;
    Check(factor.spectrum_complete ? values.size() == std::min(m, n) : values.size() == factor.partial_subspace,
          "available spectrum size does not match complete/projected label");
    for (Size i = 0; i < values.size(); ++i)
      Check(std::isfinite(values[i]) && std::abs(values[i] - f.Sigma(q, i)) < kTolerance, "analytic singular spectrum mismatch");
    const auto* owner = placement.sources[q];
    std::vector<Wide> u, vh;
    if (kept) {
      Check(!owner || owner != &parent, "required direct factors were materialized on parent session");
      child_owners += owner != nullptr;
      u = Dense(parent, owner, factor.u, {m, kept});
      vh = Dense(parent, owner, factor.vh, {kept, n});
      for (Size i = 0; i < kept; ++i)
        Check(std::abs(factor.lambda[i] * std::sqrt(exact.kept) - f.Sigma(q, i)) < kTolerance,
              "normalized retained lambda differs from exact spectrum");
      for (Size j = 0; j < kept; ++j) for (Size i = 0; i < kept; ++i) {
        Wide gu{}, gv{};
        for (Size k = 0; k < m; ++k) gu += std::conj(u[k + m * i]) * u[k + m * j];
        for (Size k = 0; k < n; ++k) gv += vh[i + kept * k] * std::conj(vh[j + kept * k]);
        Check(std::isfinite(gu.real()) && std::isfinite(gu.imag()) &&
              std::isfinite(gv.real()) && std::isfinite(gv.imag()), "nonfinite independent factor Gram entry");
        gram_error = std::max({gram_error, std::abs(gu - Wide(i == j)), std::abs(gv - Wide(i == j))});
      }
    } else Check(!owner && factor.u.shape == Shape{} && factor.vh.shape == Shape{}, "discarded charge retained factors");
    for (Size i = parent.logical_rank(); i < m; i += parent.logical_size()) for (Size j = 0; j < n; ++j) {
      Wide got{};
      for (Size k = 0; k < kept; ++k) got += u[i + m * k] *
          (static_cast<long double>(factor.lambda[k]) * std::sqrt(exact.kept)) * vh[k + kept * j];
      residual += std::norm(got - f.Value(q, i, j));
      if (f.compare_unique_reconstruction) reconstruction += std::norm(got - (i == j && i < kept ? f.Value(q, i, j) : Wide{}));
      ++checked;
    }
    sectors.push_back({{"q", q}, {"complete", factor.spectrum_complete}, {"retained", kept},
        {"attempts", factor.partial_attempts}, {"final_subspace", factor.partial_subspace},
        {"final_power_steps", factor.partial_power_steps}, {"spectrum_values", values.size()},
        {"retained_residual", factor.retained_normalized_residual_frobenius}});
  }
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &residual, 1, MPI_LONG_DOUBLE, MPI_SUM, parent.borrowed_communicator()));
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &reconstruction, 1, MPI_LONG_DOUBLE, MPI_SUM, parent.borrowed_communicator()));
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &child_owners, 1, MPI_UINT64_T, MPI_SUM, parent.borrowed_communicator()));
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &checked, 1, MPI_UINT64_T, MPI_SUM, parent.borrowed_communicator()));
  Check(child_owners && std::abs(residual - exact.discarded) < kTolerance * exact.total &&
        gram_error < kTolerance && std::sqrt(reconstruction / exact.kept) < f.reconstruction_tolerance,
        "independent SVD reconstruction, optimal discarded weight or orthogonality mismatch");
  Json evidence{{"expected_total_weight", double(exact.total)}, {"expected_kept_weight", double(exact.kept)},
      {"expected_discarded_weight", double(exact.discarded)}, {"observed_residual_weight", double(residual)},
      {"weight_error", double(std::abs(residual - exact.discarded) / exact.total)},
      {"unique_reconstruction_required", f.compare_unique_reconstruction},
      {"maximum_gram_error", double(gram_error)}, {"checked_coefficients", checked},
      {"direct_child_factor_owners", child_owners}, {"sectors", std::move(sectors)}};
  if (f.compare_unique_reconstruction) {
    evidence["reconstruction_error"] = double(std::sqrt(reconstruction / exact.kept));
    evidence["reconstruction_tolerance"] = f.reconstruction_tolerance;
  } else evidence["reconstruction_reference"] = "optimal_residual_and_orthonormal_factors_without_fixing_degenerate_basis";
  return evidence;
}

Json SplitCheck(const Session& parent, const Fixture& f, const native::NativeZnSvdResult& result,
                const native::detail::NativeZnFactorPlacement& placement, const zn::ZnTwoColumnLayout& layout) {
  const auto exact = Spectrum(f);
  native::NativeZnTensorOptions options;
  options.tile = 8; options.frame_elements = 257; options.factor_workspace_limit_bytes = kWorkspace;
  const auto pair = native::detail::SplitScalapackZnSvdFromSources(parent, layout, result,
      native::NativeZnLambdaSide::kRight, options, placement);
  // Direct block factors allow a full dense-reference contraction without
  // gathering the 2048-square input or allocating a duplicate parent merge.
  const auto left = [&] {
    std::vector<std::vector<Wide>> dense(pair.left.blocks.size());
    for (Size i = 0; i < dense.size(); ++i) dense[i] = Dense(parent, &parent, pair.left.blocks[i].matrix, pair.left.blocks[i].matrix.shape);
    return dense;
  }();
  std::vector<std::vector<Wide>> right(pair.right.blocks.size());
  for (Size i = 0; i < right.size(); ++i) right[i] = Dense(parent, &parent, pair.right.blocks[i].matrix, pair.right.blocks[i].matrix.shape);
  long double residual = 0;
  for (Size q = 0; q < f.rows.size(); ++q) {
    const Size kept = result.sectors[q].retained_rank;
    const std::vector<Wide>* a = nullptr; const std::vector<Wide>* b = nullptr;
    for (Size i = 0; i < left.size(); ++i) if (pair.left.layout->blocks()[i].left_charge == q) a = &left[i];
    for (Size i = 0; i < right.size(); ++i) if (pair.right.layout->blocks()[i].left_charge == q) b = &right[i];
    Check((a && b) == bool(kept), "direct split charge/block membership differs");
    for (Size i = parent.logical_rank(); i < f.rows[q]; i += parent.logical_size()) for (Size j = 0; j < f.columns[q]; ++j) {
      Wide got{};
      for (Size k = 0; k < kept; ++k) got += (*a)[i + f.rows[q] * k] * (*b)[k + kept * j];
      residual += std::norm(got * std::sqrt(exact.kept) - f.Value(q, i, j));
    }
  }
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &residual, 1, MPI_LONG_DOUBLE, MPI_SUM, parent.borrowed_communicator()));
  Check(std::abs(residual - exact.discarded) < kTolerance * exact.total,
        "child-direct split normalized contraction differs from known optimal residual");
  return {{"normalized_reference_scale", double(1 / std::sqrt(exact.kept))},
          {"residual_weight", double(residual)}, {"relative_weight_error", double(std::abs(residual - exact.discarded) / exact.total)}};
}

Json Run(const Session& s, const Fixture& f, Context& context, const char* policy, bool require_certificate, bool retry, bool early) {
  Setting("SAM_ZN_PARTIAL_SVD", f.partial ? "1" : "0");
  Setting("SAM_ZN_SVD_EARLY_EXIT", early ? "1" : "0");
  Setting("SAM_ZN_SVD_CUTOFF_MILLI", require_certificate ? "0" : "1");
  Setting("SAM_ZN_SECTOR_BALANCE", policy);
  const bool completion = std::string(policy) == "completion";
  Setting("SAM_ZN_SECTOR_NODE_MAX_BYTES", completion ? std::to_string(kNodeLimit).c_str() : nullptr);
  Setting("SAM_ZN_SECTOR_NODE_RANKS", completion ? nullptr : "4");
  const auto layout = f.Layout();
  const Size builds = context.session_builds, hits = context.session_hits;
  const auto* prior = context.implementation.get();
  native::detail::NativeZnFactorPlacement placement;
  auto input = Inputs(s, f);
  TraceCapture capture;
  const auto result = native::detail::FactorizeScalapackZnSvdToConsumer(s, input, layout,
      {f.chi, kTolerance, false}, kWorkspace, true, true, false, placement, &context);
  auto traces = capture.Finish();
  // The consuming public contract permits destruction. Observe whether this
  // grouped direct route preserved the world input without imposing a new
  // production immutability guarantee on that consuming API.
  int unchanged = 1;
  for (Size q = 0; q < input.size(); ++q) LocalEntries(s, input[q], [&](Size i, Size j, const auto& z) {
    const auto expected = f.Value(q, i, j);
    unchanged = unchanged && z.real == double(expected.real()) && z.imag == double(expected.imag());
  });
  Mpi(MPI_Allreduce(MPI_IN_PLACE, &unchanged, 1, MPI_INT, MPI_MIN, s.borrowed_communicator()));
  input.clear();
  Check(context.implementation && placement.lifetime == context.implementation && context.parent == &s &&
        context.parent_grid_identity == s.grid_identity() && context.groups == 2,
        "native direct-factor session was absent or bound to wrong parent");
  const auto* groups = static_cast<const sector_parallel::Groups*>(context.implementation.get());
  Check(groups && groups->local && groups->count == 2 && groups->id < 2 &&
        groups->starts.size() == 2 && groups->sizes.size() == 2 && groups->grids.size() == 2 &&
        groups->assignment.size() == f.rows.size() && bool(context.completion_topology) == completion,
        "actual group topology does not match selected legacy/completion policy");
  const auto& child = *groups->local;
  int child_ranks = 0;
  Mpi(MPI_Comm_size(child.borrowed_communicator(), &child_ranks));
  Check(Size(child_ranks) == groups->sizes[groups->id] && child.grid() == groups->grids[groups->id],
        "live child session differs from admitted size/grid");
  const int parent_rank = int(s.logical_rank());
  std::vector<int> actual_members(child_ranks);
  Mpi(MPI_Allgather(&parent_rank, 1, MPI_INT, actual_members.data(), 1, MPI_INT, child.borrowed_communicator()));
  for (Size i = 0; i < actual_members.size(); ++i)
    Check(actual_members[i] == int(groups->starts[groups->id] + i), "live child communicator members differ from admitted rank interval");
  for (Size q = 0; q < f.rows.size(); ++q) {
    const auto* expected = result.sectors[q].retained_rank && groups->assignment[q] == groups->id ? &child : nullptr;
    Check(placement.sources[q] == expected, "factor placement does not name its actual subgroup owner");
  }
  if (prior) Check(context.implementation.get() == prior && context.session_builds == builds &&
                   context.session_hits == hits + 1, "same SVD geometry did not reuse actual child session");
  else Check(context.session_builds == builds + 1 && context.session_hits == hits, "fresh SVD context did not build exactly one session");
  auto verified = Verify(s, f, result, placement);
  verified["split"] = SplitCheck(s, f, result, placement, layout);
  const auto begins = Events(traces, "sam.zn_partial_begin");
  const auto certificates = Events(traces, "sam.zn_boundary_certificate");
  const auto retries = Events(traces, "sam.zn_bounded_retry");
  const auto caches = Events(traces, "sam.zn_row_cache");
  Size randomized = 0, full = 0, accepted = 0;
  for (const auto& event : begins) (FieldSize(event, "partial") ? randomized : full)++;
  for (const auto& event : certificates) {
    accepted += FieldSize(event, "accepted");
    Check(std::stod(event.at("limit").get<std::string>()) == (require_certificate ? 1e-5 : 1e-3),
          "grouped fine certificate did not report the configured cutoff limit");
  }
  Check(!f.partial || randomized > 0, "requested randomized SVD path was not executed");
  Check(caches.size() == randomized, "randomized attempts lack actual row-cache evidence");
  for (const auto& cache : caches)
    Check(FieldSize(cache, "active") == 1 && FieldSize(cache, "memory_fallback") == 0 &&
          FieldSize(cache, "adjoint_requested") == 1 && FieldSize(cache, "forward_calls") > 0 &&
          FieldSize(cache, "adjoint_calls") > 0 && FieldSize(cache, "adjoint_count_fallbacks") == 0,
          "fixture did not execute both forward and adjoint cached products");
  if (require_certificate) Check(accepted == 1 && certificates.size() == 1 && retries.empty() &&
                                 result.partial_fallback_reason.empty(), "automatic boundary certificate did not accept the fast fixture");
  if (retry) {
    Check(certificates.size() == 3 && accepted == 0 && retries.size() == 6 && full == 3 && randomized == 9 &&
          result.partial_fallback_reason == "unresolved global cutoff", "difficult fixture did not execute certificate rejection, both retries and full fallback");
    const Size initial_power = early ? 2 : 8, next_power = 2 * initial_power;
    const Size initial_width = f.chi + 32, next_width = initial_width + (initial_width + 4) / 5;
    for (Size q = 0; q < 3; ++q) {
      std::vector<Json> attempts, reuse;
      for (const auto& event : begins) if (FieldSize(event, "q") == q) attempts.push_back(event);
      for (const auto& event : Events(traces, "sam.zn_partial_reuse")) if (FieldSize(event, "q") == q) reuse.push_back(event);
      std::sort(attempts.begin(), attempts.end(), [](const Json& a, const Json& b) { return FieldSize(a, "attempt") < FieldSize(b, "attempt"); });
      Check(attempts.size() == 4 && reuse.size() == 3 && FieldSize(reuse[0], "reused") == 0 &&
            FieldSize(reuse[1], "reused") == initial_power && FieldSize(reuse[2], "reused") == 0,
            "same-width power retry did not reuse range or width retry kept stale range");
      for (Size i = 0; i < attempts.size(); ++i) {
        Check(FieldSize(attempts[i], "attempt") == i + 1 && FieldSize(attempts[i], "cap") == f.chi &&
              FieldSize(attempts[i], "powers") == (i ? next_power : initial_power) &&
              FieldSize(attempts[i], "cap") + FieldSize(attempts[i], "oversampling") == (i < 2 ? initial_width : next_width) &&
              FieldSize(attempts[i], "partial") == Size(i < 3), "bounded SVD effort sequence differs from one 100% power and one 20% width increase");
      }
      Check(result.sectors[q].spectrum_complete && result.sectors[q].partial_attempts == 4,
            "full fallback did not return complete spectrum and observed attempt count");
    }
  } else Check(result.partial_fallback_reason.empty(), "fast/complete compatibility fixture unexpectedly fell back");
  verified["fixture"] = f.name; verified["policy"] = policy; verified["early_exit"] = early;
  verified["consuming_input_unchanged_observed"] = bool(unchanged);
  verified["flag_overrides"] = {{"SAM_ZN_PARTIAL_SVD", f.partial ? "1" : "0"},
      {"SAM_ZN_SVD_EARLY_EXIT", early ? "1" : "0"}, {"SAM_ZN_SECTOR_BALANCE", policy},
      {"SAM_ZN_SVD_CUTOFF_MILLI", require_certificate ? "0" : "1"},
      {"SAM_ZN_SECTOR_NODE_MAX_BYTES", completion ? std::to_string(kNodeLimit) : "UNSET"},
      {"SAM_ZN_SECTOR_NODE_RANKS", completion ? "UNSET" : "4"}};
  verified["chi"] = f.chi; verified["truncation_tolerance"] = kTolerance;
  verified["automatic_certificate_invocations"] = certificates.size(); verified["automatic_certificate_acceptances"] = accepted;
  verified["randomized_attempts"] = randomized; verified["complete_attempts"] = full;
  verified["bounded_retry_records"] = retries.size(); verified["fallback_reason"] = result.partial_fallback_reason;
  verified["session_builds"] = context.session_builds; verified["session_hits"] = context.session_hits;
  verified["actual_group_starts"] = groups->starts; verified["actual_group_sizes"] = groups->sizes;
  verified["actual_group_grids"] = groups->grids; verified["sector_assignment"] = groups->assignment;
  verified["row_and_adjoint_cache_attempts"] = caches.size();
  verified["trace"] = std::move(traces);
  return verified;
}
}  // namespace

Json Svd() {
  return OnWorld([](const Session& s) {
    auto cluster=ClusterCertificateControls(s);
    Json results = Json::array();
    for (const auto* policy : {"legacy", "completion"}) {
      { Context context; results.push_back(Run(s, Complete(), context, policy, false, false, true));
        results.push_back(Run(s, Complete(), context, policy, false, false, true)); }
      { Context context; results.push_back(Run(s, Mixed(), context, policy, false, false, true)); }
    }
    { Context context; results.push_back(Run(s, Fast(), context, "completion", false, false, true)); }
    { Context context; results.push_back(Run(s, Certificate(), context, "completion", true, false, true)); }
    return Json{{"cluster_controls",std::move(cluster)},{"coverage", {{"complete", true}, {"randomized", true}, {"positive_tol", true},
        {"direct_split", true}, {"boundary_certificate", true}, {"session_reuse", true},
        {"independent_reference", true}}}, {"expected_subcases", 8}, {"observed_subcases", results.size()},
        {"results", std::move(results)}};
  });
}
Json Retry() {
  return OnWorld([](const Session& s) {
    Json results = Json::array();
    for (bool early : {true, false}) { Context context;
      results.push_back(Run(s, Difficult(), context, "completion", false, true, early)); }
    return Json{{"coverage", {{"bounded_power_retry", true}, {"bounded_width_retry", true},
        {"full_fallback", true}, {"range_reuse", true}, {"independent_reference", true},
        {"automatic_certificate_rejection", true}}}, {"expected_subcases", 2},
        {"observed_subcases", results.size()}, {"results", std::move(results)}};
  });
}
Json OrientationRetry(){
  Setting("SAM_ZN_SVD_ORIENTATION","auto");
  Setting("SAM_ZN_SECTOR_GRID","cols:1");
  auto result=OnWorld([](const Session& s){
    auto f=Difficult();f.name="wide_tall_original_cutoff_full_fallback";
    f.rows={2049,4099,2049};f.columns={4099,2049,4099};f.complex=true;
    Context context;
    auto proof=Run(s,f,context,"completion",false,true,false);
    const auto orientations=Events(proof.at("trace"),"sam.zn_orientation");
    for(Size q=0;q<3;++q){
      std::vector<Json> events;
      for(const auto& e:orientations)if(FieldSize(e,"q")==q)events.push_back(e);
      std::sort(events.begin(),events.end(),[](const Json& a,const Json& b){return FieldSize(a,"attempt")<FieldSize(b,"attempt");});
      Check(events.size()==4,"missing orientation attempt truth");
      for(Size i=0;i<4;++i){
        Check(events[i].at("orientation")==Json(q==1?"native":"adjoint")&&FieldSize(events[i],"complete")==Size(i==3),
            "actual partial/full orientation differs");
        Check(FieldSize(events[i],"prepared_reused")==Size(q!=1&&i!=0),"power/width/full fallback did not retain prepared AH");
      }
    }
    return Json{{"expected_subcases",1},{"observed_subcases",1},{"results",Json::array({proof})},
      {"coverage",{{"actual_production_wide_and_tall",true},{"original_boundary_certificate",true},
       {"bounded_power_width_retry",true},{"consuming_complete_fallback",true},{"original_discarded_weight",true}}}};
  });
  result["flag_overrides"]={{"SAM_ZN_SVD_ORIENTATION","auto"},{"SAM_ZN_SECTOR_GRID","cols:1"}};
  return result;
}
}  // namespace optimization_compatibility

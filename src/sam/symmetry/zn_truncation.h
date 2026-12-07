#ifndef SAM_LOCAL_ZN_TRUNCATION_H_
#define SAM_LOCAL_ZN_TRUNCATION_H_

#include "core/local_errors.h"
#include "symmetry/zn_cluster_gap_policy.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sam::local {

// dmax counts all retained Schmidt vectors, summed over charges. Reflection
// partners are an additional D_n assumption, never inferred from accidental
// degeneracy. Callers must certify reflection symmetry before enabling it.
struct ZnTruncationConfig {
  std::size_t dmax = 1;
  double trunc_tol = 0;
  bool reflection_partners = false;
  double partner_rtol = 1e-10;
  double partner_atol = 1e-14;
  double cluster_gap_multiplier = 1;
};

struct ZnTruncationDecision {
  std::vector<std::size_t> retained_by_charge;
  std::size_t full_rank = 0, retained_rank = 0;
  long double total_weight = 0, kept_weight = 0, discarded_weight = 0;
  // Reporting-only double ratio may underflow for extreme spectra. The policy
  // decision below compares weights directly and never uses this rounded ratio.
  double relative_discarded_weight = 0;
  double renormalization_factor = 1;
  bool tolerance_satisfied = false, rank_cap_prevented_next_group = false;
  // Budget-comparison estimates for D-tol*W under the supplied error model;
  // these are not independent rigorous intervals for physical D or D/W.
  long double discarded_weight_lower = 0, discarded_weight_upper = 0;
  double relative_discarded_weight_upper = 0;
  bool tolerance_uncertain = false, cluster_boundary = true, rank_cap_conflict = false;
  double cluster_gap_multiplier = 1;
  long double cluster_absolute_gap = 0, cluster_relative_gap = 0;
  std::size_t boundary_cluster_begin_rank = 0, boundary_cluster_end_rank = 0;
};

// Conditional numerical evidence, NOT rigorous interval bounds. The caller's
// weight uncertainty bounds absolute error in (discarded - tol*input_weight),
// including solver and input-norm errors; it is expressed in squared-value
// units. The selector adds its accumulation/comparison allowance. Singular-value
// uncertainty is an absolute per-value error scale used for cluster separation.
struct ZnTruncationEvidence {
  double singular_value_uncertainty = 0;
  double cluster_relative_gap = 1e-10;
  long double weight_uncertainty = 0;
};

namespace detail {
// Each charge spectrum is descending; empty sectors are legal and retained
// sectors are prefixes. Reflection partners remain indivisible atoms ordered
// by mean squared singular value. A nonnegative input_weight denotes incomplete
// spectra; public complete-spectrum calls use stable suffixes instead.
inline ZnTruncationDecision SelectZnTruncationImpl(
    const std::vector<std::vector<double>>& spectra,
    const ZnTruncationConfig& config, const ZnTruncationEvidence& evidence,
    long double input_weight = -1, std::size_t maximum_full_rank = 0) {
  const auto require = [](bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
  };
  require(!spectra.empty() && config.dmax > 0, "Zn truncation requires sectors and positive total chi");
  require(std::isfinite(config.trunc_tol) && config.trunc_tol >= 0 && config.trunc_tol < 1,
          "Zn truncation tolerance must be in [0,1)");
  require(ValidZnClusterGapMultiplier(config.cluster_gap_multiplier),
          "Zn cluster gap multiplier must be finite in [1,64]");
  require(std::isfinite(config.partner_rtol) && config.partner_rtol >= 0 &&
          std::isfinite(config.partner_atol) && config.partner_atol >= 0,
          "Zn partner tolerances must be finite and nonnegative");
  require(std::isfinite(evidence.singular_value_uncertainty)&&evidence.singular_value_uncertainty>=0&&
          std::isfinite(evidence.cluster_relative_gap)&&evidence.cluster_relative_gap>=0&&
          std::isfinite(evidence.weight_uncertainty)&&evidence.weight_uncertainty>=0,
          "Zn numerical evidence must be finite and nonnegative");
  struct Group {
    std::size_t charge, partner, index, count;
    long double weight;
  };
  ZnTruncationDecision out;
  out.cluster_gap_multiplier=config.cluster_gap_multiplier;
  out.retained_by_charge.resize(spectra.size());
  for (const auto& spectrum : spectra) {
    maximum_full_rank=std::max(maximum_full_rank,spectrum.size());
    require(spectrum.size() <= std::numeric_limits<std::size_t>::max()-out.full_rank,
            "Zn spectrum rank overflow");
    out.full_rank += spectrum.size();
    for (std::size_t j = 0; j < spectrum.size(); ++j) {
      require(std::isfinite(spectrum[j]) && spectrum[j] >= 0, "Zn singular value is invalid");
      require(j == 0 || spectrum[j] <= spectrum[j-1], "Zn spectrum is not descending");
    }
  }
  require(out.full_rank > 0, "Zn spectrum is empty");
  std::vector<Group> groups;
  groups.reserve(out.full_rank);
  const std::size_t n = spectra.size();
  for (std::size_t q = 0; q < n; ++q) {
    const std::size_t p = config.reflection_partners ? (n-q)%n : q;
    if (p < q) continue;
    require(p == q || spectra[q].size() == spectra[p].size(),
            "reflection partner spectra have different lengths");
    for (std::size_t j = 0; j < spectra[q].size(); ++j) {
      const double a = spectra[q][j], b = spectra[p][j];
      require(p == q || std::abs(a-b) <= config.partner_atol + config.partner_rtol*std::max(a,b),
              "reflection partner spectra disagree; no projection was performed");
      long double weight = static_cast<long double>(a)*a;
      if (p != q) weight += static_cast<long double>(b)*b;
      require(std::isfinite(weight), "Zn singular-value weight overflow");
      groups.push_back({q,p,j,p==q?std::size_t{1}:std::size_t{2},weight});
    }
  }
  std::stable_sort(groups.begin(), groups.end(), [](const Group& a, const Group& b) {
    return a.weight/static_cast<long double>(a.count) > b.weight/static_cast<long double>(b.count);
  });
  std::vector<long double> tail(groups.size()+1,0);
  for (std::size_t i=groups.size(); i>0; --i) tail[i-1]=tail[i]+groups[i-1].weight;
  out.total_weight=tail.front();
  require(std::isfinite(out.total_weight) && out.total_weight > 0, "Zn state has no finite positive weight");
  const bool incomplete=input_weight>=0;
  // Incomplete-prefix products and sums, subtraction from the input norm and
  // the budget comparison all use long double. Use that accumulator's actual
  // precision for the allowance scaled by the full input weight; otherwise a
  // large prefix imposes a double-precision error floor larger than trunc_tol,
  // even for an exactly known negligible tail. FP64 solver/input-norm error
  // remains separately supplied in evidence. Preserve the historical FP64
  // comparison allowance on stable complete suffixes (scaled by tail weight).
  // This conditional model with safety factor 32 is not an interval proof.
  const long double arithmetic_epsilon=incomplete?std::numeric_limits<long double>::epsilon():
      static_cast<long double>(std::numeric_limits<double>::epsilon());
  const long double arithmetic_factor=32*arithmetic_epsilon*
      (static_cast<long double>(out.full_rank)+1);
  if(incomplete){
    require(std::isfinite(input_weight)&&input_weight>0,"Zn full input weight invalid");
    require(out.total_weight<=input_weight+evidence.weight_uncertainty+arithmetic_factor*input_weight,
            "Zn computed spectrum exceeds actual input weight");
    out.total_weight=input_weight;
  }
  std::size_t kept_groups=0;
  const auto retain=[&](const Group& group){
    require(out.retained_by_charge[group.charge] == group.index,
            "Zn cutoff failed charge-prefix invariant");
    ++out.retained_by_charge[group.charge];
    if (group.partner != group.charge) {
      require(out.retained_by_charge[group.partner] == group.index,
              "Zn cutoff failed partner-prefix invariant");
      ++out.retained_by_charge[group.partner];
    }
    out.retained_rank+=group.count;
    out.kept_weight+=group.weight;
    ++kept_groups;
  };
  const auto discarded=[&](){return incomplete?std::max(0.L,out.total_weight-out.kept_weight):tail[kept_groups];};
  const auto assess=[&](){
    out.discarded_weight=discarded();
    const long double allowance=evidence.weight_uncertainty+
        arithmetic_factor*(incomplete?out.total_weight:out.discarded_weight);
    require(std::isfinite(allowance),"Zn weight uncertainty overflow");
    out.discarded_weight_lower=std::max(0.L,out.discarded_weight-allowance);
    out.discarded_weight_upper=out.discarded_weight+allowance;
    const long double budget=static_cast<long double>(config.trunc_tol)*out.total_weight;
    out.tolerance_satisfied=out.discarded_weight_upper<=budget;
    // A conservative extra cluster may resolve an earlier tentative boundary.
    // Only the currently retained result must satisfy the budget certificate.
    out.tolerance_uncertain=out.discarded_weight_lower<=budget&&out.discarded_weight_upper>budget;
  };
  if(config.trunc_tol>0){
    const long double largest=std::sqrt(groups.front().weight/groups.front().count);
    const long double absolute_gap=config.cluster_gap_multiplier*(2*static_cast<long double>(evidence.singular_value_uncertainty)+
        32*static_cast<long double>(std::numeric_limits<double>::epsilon())*maximum_full_rank*largest);
    const long double relative_gap=static_cast<long double>(config.cluster_gap_multiplier)*evidence.cluster_relative_gap;
    require(std::isfinite(absolute_gap)&&std::isfinite(relative_gap),"Zn cluster gap overflow");
    out.cluster_absolute_gap=absolute_gap;out.cluster_relative_gap=relative_gap;
    while(kept_groups<groups.size()){
      std::size_t end=kept_groups+1,cluster_rank=groups[kept_groups].count;
      while(end<groups.size()){
        const long double a=std::sqrt(groups[end-1].weight/groups[end-1].count);
        const long double b=std::sqrt(groups[end].weight/groups[end].count);
        if(a-b>absolute_gap+relative_gap*std::max(a,b))break;
        cluster_rank+=groups[end].count;++end;
      }
      out.boundary_cluster_begin_rank=out.retained_rank;
      out.boundary_cluster_end_rank=out.retained_rank+cluster_rank;
      if(cluster_rank>config.dmax-out.retained_rank){
        // The preceding complete boundary did not meet the total budget.
        // Preserve the original capped ordering, including reflection atoms.
        out.rank_cap_prevented_next_group=true;out.rank_cap_conflict=true;
        const std::size_t start=kept_groups;
        while(kept_groups<end&&groups[kept_groups].count<=config.dmax-out.retained_rank)
          retain(groups[kept_groups]);
        out.cluster_boundary=kept_groups==start||kept_groups==end;
        break;
      }
      while(kept_groups<end)retain(groups[kept_groups]);
      assess();
      if(out.tolerance_satisfied)break;
    }
    assess();
  }else for (const auto& group : groups) {
    if (group.count > config.dmax-out.retained_rank) {
      out.rank_cap_prevented_next_group=true;
      break;
    }
    retain(group);
    // Division may underflow even when the discarded tail is positive. In
    // particular, trunc_tol==0 must retain every positive Schmidt direction.
    if (tail[kept_groups] <= static_cast<long double>(config.trunc_tol)*out.total_weight) break;
  }
  require(out.retained_rank > 0 && out.kept_weight > 0,
          "total chi cannot retain the leading symmetry multiplet");
  if(config.trunc_tol==0){
    out.discarded_weight=tail[kept_groups];
    out.discarded_weight_lower=out.discarded_weight_upper=out.discarded_weight;
    out.tolerance_satisfied=out.discarded_weight==0;
  }
  out.relative_discarded_weight=static_cast<double>(out.discarded_weight/out.total_weight);
  out.relative_discarded_weight_upper=static_cast<double>(out.discarded_weight_upper/out.total_weight);
  out.renormalization_factor=static_cast<double>(1/std::sqrt(out.kept_weight));
  require(std::isfinite(out.renormalization_factor), "Zn normalization factor is invalid");
  return out;
}
} // namespace detail

inline ZnTruncationDecision SelectZnTruncation(
    const std::vector<std::vector<double>>& spectra,
    const ZnTruncationConfig& config, const ZnTruncationEvidence& evidence = {}) {
  return detail::SelectZnTruncationImpl(spectra,config,evidence);
}

// Use after a complete solve, when no incomplete sector can be refined.
inline void RequireResolvedZnTruncation(const ZnTruncationDecision& decision) {
  if (decision.tolerance_uncertain)
    throw NumericalFailure("Zn truncation budget unresolved after complete SVD");
}

}  // namespace sam::local
#endif

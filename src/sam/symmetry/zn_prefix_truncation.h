#ifndef SAM_LOCAL_ZN_PREFIX_TRUNCATION_H_
#define SAM_LOCAL_ZN_PREFIX_TRUNCATION_H_
#include "symmetry/zn_truncation.h"
#include "symmetry/zn_svd_accuracy_policy.h"

namespace sam::local {
struct ZnRetainedResidualCheck {
  double maximum_relative=0,absolute_frobenius=0,normalized_frobenius=0;
  bool accepted=false;
};

// Tiny singular values cannot reliably meet a per-vector relative tolerance.
// The alternative is a STRICTER aggregate backward residual: 1e-12 of ||A||F.
// This does not certify a state fidelity or replace the missing-tail check.
inline ZnRetainedResidualCheck CheckZnRetainedResidual(
    const std::vector<double>& relative,const std::vector<double>& absolute,
    std::size_t kept,long double input_weight) {
  if(kept>relative.size()||kept>absolute.size()||
      !std::isfinite(input_weight)||input_weight<0||(!input_weight&&kept))
    throw std::invalid_argument("invalid Zn retained residual metadata");
  ZnRetainedResidualCheck out;
  if(!kept){out.accepted=true;return out;}
  for(std::size_t i=0;i<kept;++i){
    if(!std::isfinite(relative[i])||relative[i]<0||
        !std::isfinite(absolute[i])||absolute[i]<0)return out;
    out.maximum_relative=std::max(out.maximum_relative,relative[i]);
    out.absolute_frobenius=std::hypot(out.absolute_frobenius,absolute[i]);
  }
  out.normalized_frobenius=static_cast<double>(out.absolute_frobenius/std::sqrt(input_weight));
  out.accepted=out.maximum_relative<=1e-10||out.normalized_frobenius<=1e-12;
  return out;
}

struct ZnPrefixTruncation {
  ZnTruncationDecision decision;
  std::vector<bool> sufficient;
  double cutoff=0;
  bool all_sufficient=false;
};

struct ZnCutoffBandCheck {
  long double weight=0;
  double normalized_distance_bound=0;
  bool accepted=false;
};

// A near-degenerate cut need not force a full solve when ALL computed vectors
// that can exchange order carry negligible weight. Keep the original global
// ordering and chi; do not merge values or form artificial degeneracy groups.
// 2 sqrt(weight/(kept_weight-weight)) bounds normalized choices WITHIN this
// computed band by retaining the common component outside it.
// It is not a true-state or accumulated trajectory error bound.
inline ZnCutoffBandCheck CheckZnNegligibleCutoffBand(
    const std::vector<std::vector<double>>& spectra,
    const std::vector<double>& missing_upper,double lowest,double highest,
    double uncertainty,long double kept_weight,double distance_limit=1e-5) {
  if(spectra.size()!=missing_upper.size()||!std::isfinite(lowest)||
      !std::isfinite(highest)||!std::isfinite(uncertainty)||uncertainty<0||
      !std::isfinite(kept_weight)||kept_weight<=0||
      !ValidZnSvdDistanceLimit(distance_limit))
    throw std::invalid_argument("invalid Zn cutoff band metadata");
  ZnCutoffBandCheck out;
  const double lower=std::max(0.0,std::min(lowest,highest)-uncertainty);
  const double upper=std::max(lowest,highest)+uncertainty;
  for(std::size_t q=0;q<spectra.size();++q){
    if(!std::isfinite(missing_upper[q])||missing_upper[q]<0||
        missing_upper[q]+uncertainty>=lower)return out;
    for(const double value:spectra[q])if(value>=lower&&value<=upper){
      const long double padded=static_cast<long double>(value)+uncertainty;
      out.weight+=padded*padded;
    }
  }
  out.normalized_distance_bound=out.weight<kept_weight?
      2*std::sqrt(out.weight/(kept_weight-out.weight)):std::numeric_limits<double>::infinity();
  // Explicit bound on the normalized boundary component, not a tolerance for
  // strong singular vectors and not a whole-trajectory physical error budget.
  out.accepted=std::isfinite(out.weight)&&out.normalized_distance_bound<=distance_limit;
  return out;
}

// Select among explicitly computed prefixes, using the full input Frobenius
// weights. Missing singular values are NEVER inserted as zeros. The caller
// supplies a conservative bound on the largest singular value after each
// prefix and must refine every insufficient sector before applying the result.
// Reflection-paired policies continue through the complete-spectrum solver.
// Positive tolerance uses all input weight, including the uncomputed tail.
// Numerical uncertainty is a conditional FP64 model, not an interval proof;
// callers must refine/fall back whenever all_sufficient is false.
inline ZnPrefixTruncation SelectZnPrefixTruncation(
    const std::vector<std::vector<double>>& prefixes,
    const std::vector<std::size_t>& full_ranks,
    const std::vector<long double>& total_weights,
    const std::vector<double>& missing_upper,
    const ZnTruncationConfig& config, const ZnTruncationEvidence& evidence = {}) {
  const auto require=[](bool ok,const char* reason){if(!ok)throw std::invalid_argument(reason);};
  const auto n=prefixes.size();
  require(n&&full_ranks.size()==n&&total_weights.size()==n&&missing_upper.size()==n,
          "Zn prefix metadata lengths differ");
  require(!config.reflection_partners,
          "Zn prefixes require a policy without reflection pairing");
  std::size_t full=0,maximum_full_rank=0;long double total=0;bool complete=true;
  for(std::size_t q=0;q<n;++q){
    require(prefixes[q].size()<=full_ranks[q],"Zn prefix exceeds physical matrix rank");
    require(full_ranks[q]<=std::numeric_limits<std::size_t>::max()-full,"Zn prefix rank overflow");
    full+=full_ranks[q];
    maximum_full_rank=std::max(maximum_full_rank,full_ranks[q]);
    complete=complete&&prefixes[q].size()==full_ranks[q];
    require(std::isfinite(total_weights[q])&&total_weights[q]>=0,"Zn input weight invalid");
    require(std::isfinite(missing_upper[q])&&missing_upper[q]>=0,"Zn missing-spectrum bound invalid");
    require(full_ranks[q]||total_weights[q]==0,"Zn empty matrix has nonzero weight");
    require(prefixes[q].size()!=full_ranks[q]||missing_upper[q]==0,"Zn complete spectrum has a missing tail");
    total+=total_weights[q];
  }
  require(std::isfinite(total)&&total>0,"Zn prefix total input weight invalid");
  ZnPrefixTruncation out;
  out.decision=config.trunc_tol==0||complete?SelectZnTruncation(prefixes,config,evidence):
      detail::SelectZnTruncationImpl(prefixes,config,evidence,total,maximum_full_rank);
  auto& d=out.decision;
  if(complete&&config.trunc_tol>0){
    // All values are present: stable known suffixes take precedence over a
    // subtractive norm difference. Check norm consistency within the explicit
    // FP64/evidence model before using their complete-spectrum normalization.
    const long double allowance=evidence.weight_uncertainty+
        32*static_cast<long double>(std::numeric_limits<double>::epsilon())*
        (static_cast<long double>(full)+1)*std::max(total,d.total_weight);
    require(std::abs(total-d.total_weight)<=allowance,"Zn complete spectrum disagrees with input weight");
  }
  if(config.trunc_tol==0){
  require(d.kept_weight<=total*(1+1e-10L),"Zn retained prefix exceeds actual input weight");
  // Keep the normalization calculated from the computed singular vectors;
  // clip only a roundoff-sized negative diagnostic tail.
  d.kept_weight=std::min(d.kept_weight,total);
  d.total_weight=total;d.full_rank=full;d.discarded_weight=total-d.kept_weight;
  d.relative_discarded_weight=static_cast<double>(d.discarded_weight/total);
  d.tolerance_satisfied=d.discarded_weight==0;
  d.rank_cap_prevented_next_group=d.retained_rank==config.dmax&&d.discarded_weight>0;
  d.discarded_weight_lower=d.discarded_weight_upper=d.discarded_weight;
  d.relative_discarded_weight_upper=d.relative_discarded_weight;
  }else d.full_rank=full;
  out.cutoff=std::numeric_limits<double>::infinity();
  for(std::size_t q=0;q<n;++q)if(d.retained_by_charge[q])
    out.cutoff=std::min(out.cutoff,prefixes[q][d.retained_by_charge[q]-1]);
  out.sufficient.assign(n,true);out.all_sufficient=!d.tolerance_uncertain;
  double largest=0;
  for(const auto& spectrum:prefixes)if(!spectrum.empty())largest=std::max(largest,spectrum.front());
  const long double gap=config.cluster_gap_multiplier*(2*static_cast<long double>(evidence.singular_value_uncertainty)+
      32*static_cast<long double>(std::numeric_limits<double>::epsilon())*maximum_full_rank*largest+
      evidence.cluster_relative_gap*out.cutoff);
  for(std::size_t q=0;q<n;++q)if(prefixes[q].size()<full_ranks[q]){
    out.sufficient[q]=config.trunc_tol==0?
        (d.retained_rank==std::min(config.dmax,full)&&missing_upper[q]<out.cutoff*(1-1e-10)):
        (!d.tolerance_uncertain&&missing_upper[q]+gap<out.cutoff&&
         (d.tolerance_satisfied||d.retained_rank==std::min(config.dmax,full)));
    out.all_sufficient=out.all_sufficient&&out.sufficient[q];
  }
  return out;
}
} // namespace sam::local
#endif

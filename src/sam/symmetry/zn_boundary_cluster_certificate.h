#pragma once
#include "symmetry/zn_boundary_certificate.h"
#include <functional>
#include <string>

namespace sam::local {
inline constexpr char kZnUnresolvedPrefixTail[]="unresolved prefix tail for cluster";
// Certify a rank-k output without requiring uniqueness inside a weak boundary
// cluster. A0 is the SAME polar/complement model as the original certificate.
// For a separated rank r<k, split the error through A0_r and A_r:
//   ||raw_k-A_k|| <= correction + ||A0_k-A0_r||
//                    + L_r*eta + ||A_k-A_r||.
// Weyl bounds the last norm by sqrt(sum_{r<=j<k}(sigma_j+epsilon)^2).
// For weak parts B=A0_k-A0_r and C=A_k-A_r, positivity of singular
// values gives Re<B,C> >= -eta^2/2. Indeed, with a=U0*U, b=V0*V,
// e=U0^*(A-A0)V, f=V0^*(A-A0)^*U,
// (sigma_i+sigma_j)(a_ij-b_ij)=e_ij-f_ij. Thus
// sigma_i*sigma_j*Re(a_ij*conj(b_ij)) >= -|e_ij-f_ij|^2/8;
// ||e-f||_F <= 2*eta. Zero singular-value terms contribute zero.
// Consequently ||B-C|| <= sqrt(||B||^2+||C||^2+eta^2).
// The same global polar-model eta is required here, including all prefix
// columns. The chosen r is only a proof device: no factor is removed and
// the physical truncation policy is unchanged.
inline ZnBoundaryCertificate CheckZnBoundaryClusterCertificate(
    const std::vector<ZnBoundarySectorEvidence>& evidence,
    const std::vector<std::vector<double>>& spectra,
    const std::vector<std::size_t>& retained,long double kept_weight,
    double distance_limit=1e-5) {
  ZnBoundaryCertificate invalid;
  const auto n=evidence.size();
  if(!n||spectra.size()!=n||retained.size()!=n||!std::isfinite(kept_weight)||kept_weight<=0)
    return invalid;
  std::size_t count=0;double lowest=std::numeric_limits<double>::infinity(),highest=0;
  long double weight=0,tail=0;
  for(std::size_t q=0;q<n;++q){
    if(retained[q]>spectra[q].size()||retained[q]>std::numeric_limits<std::size_t>::max()-count)
      return invalid;
    count+=retained[q];double previous=std::numeric_limits<double>::infinity();
    for(std::size_t j=0;j<spectra[q].size();++j){
      const auto value=spectra[q][j];
      if(!std::isfinite(value)||value<0||value>previous)return invalid;
      previous=value;
      if(j<retained[q])weight+=static_cast<long double>(value)*value;
    }
    if(retained[q])lowest=std::min(lowest,spectra[q][retained[q]-1]);
    if(retained[q]<spectra[q].size())highest=std::max(highest,spectra[q][retained[q]]);
    if(!std::isfinite(evidence[q].tail_upper)||evidence[q].tail_upper<0)return invalid;
    tail=std::max(tail,evidence[q].tail_upper);
  }
  if(!count||!std::isfinite(weight)||weight<=0||highest>lowest||
      std::abs(weight-kept_weight)>64*std::numeric_limits<double>::epsilon()*(count+1.L)*weight)
    return invalid;
  auto out=CheckZnBoundaryCertificate(evidence,lowest,highest,kept_weight,distance_limit);
  if(out.accepted){out.certified_strong_rank=count;return out;}
  if(std::string(out.reason)!="unresolved certified gap"&&
      std::string(out.reason)!="distance exceeds configured limit")return out;
  // Explicit prefixes must contain the entire top-k part of the model, and
  // its omitted complement must not cross that boundary under perturbation.
  if(tail+2*out.epsilon>=lowest){out.reason=kZnUnresolvedPrefixTail;return out;}
  const long double inflate=1+64*std::numeric_limits<long double>::epsilon();
  const long double norm=ZnBoundaryNormalizationLower(weight,out.eta,out.output_correction);
  if(norm<=0){out.reason="unresolved output norm";return out;}
  std::vector<double> values;values.reserve(count);
  for(std::size_t q=0;q<n;++q)
    values.insert(values.end(),spectra[q].begin(),spectra[q].begin()+retained[q]);
  std::sort(values.begin(),values.end(),std::greater<double>());
  long double weak=0,perturbed=0;
  out.distance_bound=std::numeric_limits<long double>::infinity();
  out.reason="cluster distance exceeds configured limit";
  for(std::size_t removed=1;removed<count;++removed){
    const long double value=values[count-removed];
    weak=(weak+value*value)*inflate;
    const long double padded=(value+out.epsilon)*inflate;
    perturbed=(perturbed+padded*padded)*inflate;
    const long double weak_error=std::hypot(std::sqrt(weak),std::hypot(std::sqrt(perturbed),out.eta))*inflate;
    if((weak_error+out.output_correction)/norm>distance_limit)break;
    const long double upper=values[count-removed-1];
    const long double gap=upper-value,remaining=gap-2*out.epsilon;
    if(remaining<=0)continue;
    const long double lipschitz=(upper-out.epsilon)/remaining;
    const long double bound=(weak_error+lipschitz*out.eta+out.output_correction)/norm*inflate;
    if(bound<out.distance_bound){
      out.distance_bound=bound;out.certified_strong_rank=count-removed;
      out.ambiguous_retained_rank=removed;out.ambiguous_weight=weak;out.strong_gap=gap;
    }
    if(std::isfinite(bound)&&bound<=distance_limit){
      out.accepted=true;out.reason="accepted weak boundary cluster";return out;
    }
  }
  return out;
}
} // namespace sam::local

#pragma once
#include "symmetry/zn_svd_accuracy_policy.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
namespace sam::local {
struct ZnBoundarySectorEvidence {
  long double left_residual=0,right_residual=0,left_gram=0,right_gram=0;
  long double left_weighted_gram=0,right_weighted_gram=0,tail_upper=0;
};
struct ZnBoundaryCertificate {
  bool accepted=false;
  long double eta=0,epsilon=0,output_correction=0;
  long double distance_bound=std::numeric_limits<long double>::infinity();
  std::size_t certified_strong_rank=0,ambiguous_retained_rank=0;
  long double ambiguous_weight=0,strong_gap=0;
  const char* reason="invalid evidence";
};
// Conditional a-posteriori bound, not an interval-arithmetic certificate.
// Evidence must upper-bound BOTH residuals and weighted Gram errors for ALL
// materialized prefix columns. tail_upper bounds the orthogonal complement
// of those columns, not just an unordered next singular value.
//
// With exact polar factors Ubar,Vbar, define
// A0=Ubar Sigma Vbar*+(I-Pu) A (I-Pv). Weighted Gram corrections below
// bound the raw output's difference from this exact orthonormal model.
// Along A0+t(A-A0), Weyl keeps the cutoff separated if g>2*epsilon.
// Hermitian dilation's spectral divided differences then bound TSVD change
// by (a-epsilon)/(g-2*epsilon)*eta. Normalization uses lower bounds
// for BOTH the raw candidate norm and the exact rank-k output norm.
// If ||X-X0||<=nu, ||A-A0||<=eta and s=||X0||, then
// ||X||>=s-nu and ||A_k||>=s-eta. The latter follows by testing A
// against X0's rank-k right projector in the variational characterization.
// For a=||X||, b=||Y||, the exact identity is
// ||X/a-Y/b||^2=(||X-Y||^2-(a-b)^2)/(ab).
// Return a conservative denominator, or zero when no positive bound exists.
inline long double ZnBoundaryNormalizationLower(long double weight,
    long double eta,long double nu) {
  const long double inflate=1+64*std::numeric_limits<long double>::epsilon();
  if(!std::isfinite(weight)||weight<=0||!std::isfinite(eta)||eta<0||
      !std::isfinite(nu)||nu<0)return 0;
  const long double s=std::sqrt(weight)/inflate;
  const long double a=(s-nu)/inflate,b=(s-eta)/inflate;
  if(a<=0||b<=0)return 0;
  // Separate square roots avoid overflow of a*b at large matrix scales.
  const long double denominator=std::sqrt(a)*std::sqrt(b)/inflate;
  return std::isfinite(denominator)&&denominator>0?denominator:0;
}
inline ZnBoundaryCertificate CheckZnBoundaryCertificate(
    const std::vector<ZnBoundarySectorEvidence>& sectors,long double lowest,
    long double highest,long double kept_weight,double distance_limit=1e-5) {
  ZnBoundaryCertificate out;
  if(!ValidZnSvdDistanceLimit(distance_limit)){
    out.reason="invalid distance limit";return out;
  }
  // Match the agreed double-valued policy to its decimal threshold in the
  // long-double comparison, including the historical default exactly.
  long double limit=distance_limit;
  if(distance_limit==1e-5)limit=1e-5L;
  if(distance_limit==1e-3)limit=1e-3L;
  const auto valid=[](long double x){return std::isfinite(x)&&x>=0;};
  if(sectors.empty()||!valid(lowest)||!valid(highest)||!valid(kept_weight)||
      lowest==0||kept_weight==0)return out;
  const long double inflate=1+64*std::numeric_limits<long double>::epsilon();
  for(const auto& x:sectors){
    for(const auto value:{x.left_residual,x.right_residual,x.left_gram,x.right_gram,
          x.left_weighted_gram,x.right_weighted_gram,x.tail_upper})if(!valid(value))return out;
    if(x.left_gram>=1||x.right_gram>=1){out.reason="nonorthogonal prefix";return out;}
    const long double su=std::sqrt(1-x.left_gram),sv=std::sqrt(1-x.right_gram);
    const long double cu=1/(1+su),cv=1/(1+sv),du=cu/su,dv=cv/sv;
    const long double r=((x.left_residual+cu*x.left_weighted_gram)/sv+dv*x.right_weighted_gram)*inflate;
    const long double t=((x.right_residual+cv*x.right_weighted_gram)/su+du*x.left_weighted_gram)*inflate;
    const long double eta=std::hypot(r,t)*inflate;
    out.eta=std::hypot(out.eta,eta)*inflate;
    out.epsilon=std::max(out.epsilon,eta);
    const long double nu=std::min(cu*x.left_weighted_gram*std::sqrt(1+x.right_gram)+cv*x.right_weighted_gram,
        cu*x.left_weighted_gram+std::sqrt(1+x.left_gram)*cv*x.right_weighted_gram)*inflate;
    out.output_correction=std::hypot(out.output_correction,nu)*inflate;
    highest=std::max(highest,x.tail_upper);
  }
  const long double gap=lowest-highest,remaining=gap-2*out.epsilon;
  if(!std::isfinite(out.eta)||!std::isfinite(out.output_correction)||remaining<=0){
    out.reason="unresolved certified gap";return out;
  }
  const long double norm=ZnBoundaryNormalizationLower(kept_weight,out.eta,out.output_correction);
  if(norm<=0){out.reason="unresolved output norm";return out;}
  const long double lipschitz=(lowest-out.epsilon)/remaining;
  out.distance_bound=(lipschitz*out.eta+out.output_correction)/norm*inflate;
  out.accepted=valid(out.distance_bound)&&out.distance_bound<=limit;
  out.reason=out.accepted?"accepted":"distance exceeds configured limit";
  return out;
}
}

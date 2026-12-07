#pragma once
#include "symmetry/zn_truncation.h"
#include "symmetry/zn_svd_accuracy_policy.h"

namespace sam::local {
// A probe contains the intentional truncation tail plus a confidence margin.
// Below the rank cap it can therefore miss the physical tail budget even for
// an exact truncated SVD. If that SAME probe still certifies the requested
// state distance, let the existing strict physical path check this candidate
// before recomputing it. Prefix sufficiency, retained residuals, the cutoff
// boundary, and physical-budget uncertainty remain required by that path.
// This predicate only defers a retry; it never accepts a candidate.
inline bool ZnRetryAfterIndependentCertificate(const ZnTruncationDecision& decision,
    const ZnTruncationConfig& config,long double distance_bound,double distance_limit) {
  return !(config.trunc_tol>0&&config.trunc_tol<1&&
      decision.retained_rank<std::min(config.dmax,decision.full_rank)&&
      decision.tolerance_satisfied&&!decision.tolerance_uncertain&&
      ValidZnSvdDistanceLimit(distance_limit)&&std::isfinite(distance_bound)&&
      distance_bound>=0&&distance_bound<=distance_limit);
}
// A reject-only necessary condition shared by the strict and cluster proofs.
// This is not a lower bound on the true tail or an acceptance certificate.
// Invalid evidence must reach the normal failure guards, never hide in a skip.
inline bool ZnPrefixTailPrecludesCertificate(long double tail,double lowest) {
  return std::isfinite(tail)&&tail>=0&&std::isfinite(lowest)&&lowest>0&&tail>=lowest;
}
inline bool ZnSameChiCertificateEligible(const ZnTruncationDecision& decision,
                                        const ZnTruncationConfig& config) {
  return !decision.tolerance_uncertain &&
      decision.retained_rank==std::min(config.dmax,decision.full_rank);
}
// The reported tail is only a scheduling hint, not a residual lower bound.
// Skipping must return UNACCEPTED and run the independent same-chi certificate.
// An inaccurate hint can lose a fast acceptance, never authorize an output.
inline bool ZnSkipPhysicalProbe(const ZnTruncationDecision& decision,
                               const ZnTruncationConfig& config,double distance_limit) {
  const double tail=decision.relative_discarded_weight;
  if(!ZnSameChiCertificateEligible(decision,config)||!ValidZnSvdDistanceLimit(distance_limit)||
     !std::isfinite(tail)||tail<0||tail>1)return false;
  const long double half=static_cast<long double>(distance_limit)/2;
  return static_cast<long double>(tail)>half*half;
}
} // namespace sam::local

#pragma once
#include "symmetry/zn_prefix_truncation.h"
#include "symmetry/distributed/zn_randomized_svd.h"

namespace sam::platform::experimental {
// Reuse the norm and triplet residuals already measured by the partial solver.
// This is a conditional numerical allowance for the orthonormal projected-SVD
// model, not an interval certificate. No extra matrix products/collectives.
inline local::ZnTruncationEvidence ZnPrefixToleranceEvidence(
    const std::vector<NativeGemmMatrixView>& inputs,const std::vector<PartialSvd>& sectors,
    const std::vector<bool>& complete,const std::vector<std::vector<double>>& prefixes,
    const std::vector<long double>& weights) {
  local::ZnTruncationEvidence evidence;
  const Size n=inputs.size();
  if(sectors.size()!=n||complete.size()!=n||prefixes.size()!=n||weights.size()!=n)
    throw std::invalid_argument("Zn tolerance evidence lengths differ");
  if(std::all_of(complete.begin(),complete.end(),[](bool x){return x;}))return evidence;
  for(Size q=0;q<n;++q){
    // NormSquared accumulates products and MPI sums in long double. Counting
    // all entries also bounds any local subset and its reduction tree.
    const long double terms=8+4*static_cast<long double>(inputs[q].shape[0])*inputs[q].shape[1];
    const long double neps=terms*std::numeric_limits<long double>::epsilon();
    if(!std::isfinite(weights[q])||weights[q]<0||neps>=.25L)
      throw std::invalid_argument("Zn tolerance input-norm allowance unresolved");
    evidence.weight_uncertainty+=2*neps/(1-neps)*weights[q];
    if(complete[q])continue;
    const auto& residual=sectors[q].absolute_triplet_residual;
    if(residual.size()<prefixes[q].size())
      throw std::invalid_argument("Zn tolerance prefix lacks triplet evidence");
    for(Size j=0;j<prefixes[q].size();++j){
      const long double sigma=prefixes[q][j],delta=residual[j];
      if(!std::isfinite(delta)||delta<0)
        throw std::runtime_error("Zn tolerance triplet residual is nonfinite");
      evidence.weight_uncertainty+=(2*sigma+delta)*delta;
      evidence.singular_value_uncertainty=std::max(evidence.singular_value_uncertainty,4*residual[j]);
    }
  }
  return evidence;
}
}

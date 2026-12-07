#pragma once
#include "symmetry/zn_truncation.h"
#include <cstdio>

namespace sam::platform::detail {
inline void TraceZnTruncationBudget(const local::ZnTruncationConfig& config,
    const local::ZnTruncationDecision& d,bool root){
  if(!root||config.trunc_tol==0)return;
  std::fprintf(stderr,"[sam.zn_truncation_budget] tol=%.17g chi_max=%zu retained=%zu total_weight=%.18Lg discarded_fraction=%.17g budget_comparison_upper=%.17g tolerance_satisfied=%d tolerance_uncertain=%d cluster_boundary=%d rank_cap_conflict=%d cluster_gap_multiplier=%.9g cluster_absolute_gap=%.18Lg cluster_relative_gap=%.18Lg boundary_cluster_begin=%zu boundary_cluster_end=%zu model=conditional_fp64_not_interval\n",
      config.trunc_tol,config.dmax,d.retained_rank,d.total_weight,d.relative_discarded_weight,
      d.relative_discarded_weight_upper,int(d.tolerance_satisfied),int(d.tolerance_uncertain),
      int(d.cluster_boundary),int(d.rank_cap_conflict),d.cluster_gap_multiplier,
      d.cluster_absolute_gap,d.cluster_relative_gap,d.boundary_cluster_begin_rank,d.boundary_cluster_end_rank);
  std::fflush(stderr);
}
}

#pragma once
#include "symmetry/zn_prefix_truncation.h"
#include "core/local_errors.h"

namespace sam::local {
// Consumer boundary: a successful global certificate can replace the legacy
// convergence threshold, but cannot replace valid retained diagnostics.
inline ZnRetainedResidualCheck RequireZnRetainedCandidate(
    const std::vector<double>& relative,const std::vector<double>& absolute,
    std::size_t kept,long double weight,bool probe_accepted,double probe_bound,
    bool boundary_accepted,double boundary_bound) {
  if(relative.size()<kept||absolute.size()<kept||!std::isfinite(weight)||weight<0||(kept&&weight<=0))
    throw NumericalFailure("invalid retained Zn residual diagnostic geometry or weight");
  for(std::size_t i=0;i<kept;++i)if(!std::isfinite(relative[i])||!std::isfinite(absolute[i])||
      relative[i]<0||absolute[i]<0)
    throw NumericalFailure("invalid retained Zn residual diagnostic entry");
  if((probe_accepted&&(!std::isfinite(probe_bound)||probe_bound<0))||
      (boundary_accepted&&(!std::isfinite(boundary_bound)||boundary_bound<0)))
    throw NumericalFailure("invalid accepted Zn certificate distance");
  const auto check=CheckZnRetainedResidual(relative,absolute,kept,weight);
  if(!std::isfinite(check.maximum_relative)||!std::isfinite(check.absolute_frobenius)||
      !std::isfinite(check.normalized_frobenius))
    throw NumericalFailure("nonfinite retained Zn residual diagnostic");
  if(!check.accepted&&!probe_accepted&&!boundary_accepted)
    throw NumericalFailure("unconverged retained Zn residual");
  return check;
}
}

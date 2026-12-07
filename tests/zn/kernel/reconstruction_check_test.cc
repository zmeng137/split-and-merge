#include "symmetry/zn_reconstruction_check.h"
#include "symmetry/zn_prefix_truncation.h"
#include <cassert>
#include <iostream>
int main(){
  using sam::local::CheckZnReconstruction;
  assert(CheckZnReconstruction(1,1e-7L).accepted);
  assert(CheckZnReconstruction(1,2e-6L).accepted);
  assert(!CheckZnReconstruction(1,3e-6L).accepted);
  assert(!CheckZnReconstruction(1,.01L).accepted);
  assert(!CheckZnReconstruction(1,1).accepted);
  assert(!CheckZnReconstruction(0,0).accepted);
  assert(!CheckZnReconstruction(1,-1).accepted);
  assert(!CheckZnReconstruction(1,std::numeric_limits<long double>::quiet_NaN()).accepted);
  assert(!CheckZnReconstruction(std::numeric_limits<long double>::infinity(),0).accepted);
  // Scale invariance and a known diagonal rank-one truncation comparison.
  auto a=CheckZnReconstruction(4,2e-7L),b=CheckZnReconstruction(1,1e-7L);
  assert(std::abs(a.normalized_distance_bound-b.normalized_distance_bound)<1e-18);
  const std::vector<std::vector<double>> spectra{{1.,1e-4},{1e-4}};
  assert(!sam::local::CheckZnNegligibleCutoffBand(spectra,{0,0},1e-4,1e-4,1e-8,1).accepted);
  assert(sam::local::CheckZnNegligibleCutoffBand(spectra,{0,0},1e-4,1e-4,1e-8,1,1e-3).accepted);
  assert(!sam::local::CheckZnNegligibleCutoffBand(spectra,{1e-4,0},1e-4,1e-4,1e-8,1,1e-3).accepted);
  std::cout<<"PASS reconstruction threshold, scale invariance and rejection checks\n";
}

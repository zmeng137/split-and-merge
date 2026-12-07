#include "symmetry/zn_boundary_certificate.h"
#ifdef SAM_TEST_DISTANCE_POLICY
#include "symmetry/zn_svd_accuracy_policy.h"
#endif
#include <cassert>
#include <iostream>
int main(){
  // Same factors/evidence, different explicit state-distance budgets.
  sam::local::ZnBoundarySectorEvidence e;
  e.left_residual=e.right_residual=std::sqrt(2.L)*.001L*std::sin(.001L);
  const auto strict=sam::local::CheckZnBoundaryCertificate({e},1,.999L,1,1e-3);
  const auto loose=sam::local::CheckZnBoundaryCertificate({e},1,.999L,1,5e-3);
  if(!loose.accepted){std::cerr<<"FAIL explicit 5e-3 distance budget rejected: "<<loose.reason<<'\n';return 1;}
  assert(!strict.accepted&&loose.distance_bound==strict.distance_bound);
  assert(std::sqrt(2.L)*std::sin(.001L)<=loose.distance_bound);
#ifdef SAM_TEST_DISTANCE_POLICY
  using sam::local::ParseZnSvdDistanceLimit;
  assert(ParseZnSvdDistanceLimit(nullptr,1e-3)==1e-3);
  assert(ParseZnSvdDistanceLimit("0.005",1e-3)==5e-3);
  assert(ParseZnSvdDistanceLimit("1e-2",1e-3)==1e-2);
  for(const auto* s:{"","0","-1","nan","inf","0.1junk"," 0.1","0.1 ","2.1","1e-999"}){
    bool rejected=false;try{(void)ParseZnSvdDistanceLimit(s,1e-3);}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);
  }
#endif
  std::cout<<"PASS configurable distance policy, same numerical evidence and strict parsing\n";
}

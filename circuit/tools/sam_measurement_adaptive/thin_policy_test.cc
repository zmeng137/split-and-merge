#include "local/zn_partial_effort.h"
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {
bool StartsRandom(std::size_t m, std::size_t n, std::size_t chi,
                  std::size_t active, double tol) {
  const auto rank=std::min(m,n);
  const auto seed=sam::local::ZnPlanPrefixEffort(chi,rank,active,false,tol);
  bool partial=sam::local::ZnPrefixEffortAdmitted(rank,seed.baseline,seed.cap,seed.extra,tol);
#ifdef SAM_THIN_POLICY_CANDIDATE
  partial=partial&&!sam::local::ZnPreferThinComplete(m,n,chi,active,tol);
#endif
  return partial;
}
void Check(bool ok,const char* text) { if(!ok)throw std::runtime_error(text); }
}
int main() {
  try {
    // Captured OP88: the old legal seed (271) retries at542 then completes.
    Check(!StartsRandom(2176,61500,8192,7,1e-10),"measured thin input still starts futile small-prefix attempts");
    Check(!StartsRandom(149892,2344,8192,7,1e-10),"transposed later thin input not covered");
    Check(StartsRandom(60052,61588,8192,7,1e-10),"large near-square random path changed");
    Check(StartsRandom(2176,61500,1024,7,1e-10),"small budget random path changed");
    Check(StartsRandom(2176,61500,8192,31,1e-10),"small charge-share random path changed");
    Check(StartsRandom(8193,32772,8192,7,1e-10),"admitted target-width random path changed");
    Check(StartsRandom(100000,800000,100000,7,1e-10),"large thin matrix sent to full only because projected core cap is small");
#ifdef SAM_THIN_POLICY_CANDIDATE
    using sam::local::ZnPreferThinComplete;
    Check(!ZnPreferThinComplete(0,55,8192,7,1e-10),"empty matrix classified thin");
    Check(!ZnPreferThinComplete(2176,61500,8192,7,0),"strict zero-tolerance route changed");
    Check(!ZnPreferThinComplete(2176,8703,8192,7,1e-10),"aspect boundary changed");
    Check(ZnPreferThinComplete(2176,8704,8192,7,1e-10),"aspect boundary excluded");
    const auto maximum=std::numeric_limits<std::size_t>::max();
    Check(ZnPreferThinComplete(2176,maximum,maximum,1,1e-10),"large integers overflowed");
    Check(!ZnPreferThinComplete(maximum/2,maximum,maximum,1,1e-10),"aspect arithmetic overflowed");
    for(double invalid:{-1.0,1.0,std::numeric_limits<double>::quiet_NaN()}){
      bool caught=false;try{(void)ZnPreferThinComplete(2176,61500,8192,7,invalid);}catch(const std::invalid_argument&){caught=true;}
      Check(caught,"invalid tolerance silently accepted");
    }
    bool caught=false;try{(void)ZnPreferThinComplete(2176,61500,8192,0,1e-10);}catch(const std::invalid_argument&){caught=true;}
    Check(caught,"empty charge count silently accepted");
#endif
    std::puts("THIN_POLICY_PASS");return 0;
  }catch(const std::exception& e){std::fprintf(stderr,"THIN_POLICY_FAIL %s\n",e.what());return 1;}
}

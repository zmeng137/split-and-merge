#include "symmetry/zn_partial_effort.h"
#include <cassert>
#include <iostream>
#include <limits>
int main(){
  using namespace sam::local;
  auto a=ZnPlanBoundedRetry(0,150000,2048,2048,8);
  if(a.stage!=ZnBoundedRetryStage::kPower||a.powers!=16||a.extra!=2048){
    std::cerr<<"FAIL first retry did not double powers while preserving width\n";return 1;
  }
  auto b=ZnPlanBoundedRetry(1,150000,2048,a.extra,a.powers);
  assert(b.stage==ZnBoundedRetryStage::kWidth&&b.powers==16&&b.extra==2868);
  assert(ZnPlanBoundedRetry(2,150000,2048,b.extra,b.powers).stage==ZnBoundedRetryStage::kNone);
  assert(ZnPlanBoundedRetry(0,150000,2048,2048,std::numeric_limits<std::size_t>::max()).stage==ZnBoundedRetryStage::kNone);
  for(std::size_t p:{1u,2u,3u,5u,12u})assert(ZnPlanBoundedRetry(0,150000,2048,2048,p).powers==2*p);
  std::cout<<"PASS doubled powers, unchanged width, bounded retries and overflow rejection\n";
}

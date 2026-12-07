#include "symmetry/distributed/zn_svd_orientation.h"
#include "symmetry/distributed/sector_parallel/sector_completion_plan.h"
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
using namespace sam::platform::detail;
void Check(bool ok,const char* message){if(!ok){std::cerr<<message<<'\n';std::exit(1);}}
int main(){
  Check(ParseZnSvdOrientation(nullptr)==ZnSvdOrientation::kNative,"default changed");
  Check(!ZnUseAdjoint(3,2,ZnSvdOrientation::kAuto)&&!ZnUseAdjoint(3,3,ZnSvdOrientation::kAuto)&&
        !ZnUseAdjoint(2,3,ZnSvdOrientation::kAuto)&&ZnUseAdjoint(2,4,ZnSvdOrientation::kAuto)&&
        !ZnUseAdjoint(2,4,ZnSvdOrientation::kNative),"strict 1.5 shape policy");
  for(std::size_t m=1;m<32;++m)for(std::size_t n=1;n<64;++n)
    Check(ZnUseAdjoint(m,n,ZnSvdOrientation::kAuto)==(2*n>3*m),
          "integer policy disagrees with exact small-shape inequality");
  const auto large=std::numeric_limits<std::size_t>::max()/2;
  Check(!ZnUseAdjoint(large,large+large/2,ZnSvdOrientation::kAuto)&&
        ZnUseAdjoint(large,large+large/2+1,ZnSvdOrientation::kAuto),
        "large integer threshold rounded or overflowed");
  bool rejected=false;try{(void)ParseZnSvdOrientation("mirror");}catch(const std::invalid_argument&){rejected=true;}
  Check(rejected,"invalid policy accepted");
  // Independent rank-one projection of A^H for A=diag(2,1) with a zero
  // third column. A*v-sigma*u vanishes, but A^H*u-sigma*v does not.
  const double sigma=std::sqrt(2.5),u[]{2/std::sqrt(5.),1/std::sqrt(5.)};
  const double v[]{1/std::sqrt(2.),1/std::sqrt(2.),0};
  const double original=std::hypot(2*v[0]-sigma*u[0],v[1]-sigma*u[1]);
  const double oriented=std::hypot(2*u[0]-sigma*v[0],u[1]-sigma*v[1]);
  Check(original<1e-14&&std::abs(oriented-3/std::sqrt(10.))<1e-14,"independent residual fixture");
  Check(ZnConservativeTripletResidual(original/sigma,oriented/sigma)>.59,"bad right subspace accepted by original residual alone");
  Check(std::abs(ZnConservativeTripletResidual(original/sigma,oriented/sigma)-.6)<1e-14,"retained evidence changed");
  rejected=false;try{(void)ZnRowCacheBytes(1,std::numeric_limits<std::size_t>::max(),128,32,{1,1},0);}
  catch(const std::overflow_error&){rejected=true;}Check(rejected,"cache byte overflow accepted");
  // Enumerate physical owners independently, including padding/empty shards.
  const SectorGridWork work{7,19,4,2,4,8,true};
  SectorCompletionOptions options;options.orientation=ZnSvdOrientation::kAuto;options.workspace_limit_bytes=4096;
  for(std::size_t slot=0;slot<6;++slot){
    const auto count=[](std::size_t n,std::size_t tile,std::size_t rank,std::size_t ranks){
      std::size_t out=0;for(std::size_t i=0;i<n;++i)out+=(i/tile)%ranks==rank;return out;};
    const auto local=[&](std::size_t m,std::size_t n){return std::max<std::size_t>(1,
        std::max<std::size_t>(1,count(m,4,slot/2,3))*count(n,4,slot%2,2));};
    const auto persistent=local(7,19)+local(19,7)+local(7,2)+local(2,19);
    const auto random=4*(local(19,4)+local(7,4)+local(4,7))+8*4*4;
    const auto probes=local(19,4)+local(7,32)+local(19,32)+local(4,32);
    const auto restore=local(19,2)+local(2,7)+local(19,4);
    const auto expected=16*(persistent+std::max({random,probes,restore,std::size_t{64}}));
    Check(completion_detail::InitialRankBytes({work},{3,2},slot,options)==expected,
        "orientation resident/restore/stripe estimate disagrees with owner enumeration");
  }
  options.workspace_limit_bytes=1;rejected=false;
  try{(void)completion_detail::InitialRankBytes({work},{3,2},0,options);}
  catch(const std::invalid_argument&){rejected=true;}Check(rejected,"transpose below one-tile workspace admitted");
  std::cout<<"PASS orientation defaults/shapes/overflow and original-zero oriented-0.6 rejection\n";
}

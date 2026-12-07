#include "parallel/scalapack_core_route_workspace.h"
#include <cstdio>
#include <stdexcept>

// This arithmetic-only control must also compile on hosts without MPI headers.
#ifdef MPI_VERSION
#error "core route workspace policy must not depend on MPI"
#endif

int main(){
  namespace p=sam::platform;
  const std::size_t ranks=4,metadata=5*ranks*sizeof(int),entry=(ranks+1)*p::kNativeCoreSvdRouteEntryBytes;
  const auto check=[](bool ok){if(!ok)throw std::runtime_error("core route workspace assertion failed");};
  for(const auto frames:{std::size_t{1},std::size_t{17},p::kNativeCoreSvdRouteFrameElements}){
    const auto cap=metadata+frames*entry;
    const auto exact=p::PlanNativeCoreRouteWorkspace(ranks,cap);
    check(exact.frame_elements==frames&&exact.operation_bytes==cap);
    const auto slack=p::PlanNativeCoreRouteWorkspace(ranks,cap+entry-1);
    check(slack.frame_elements==frames&&slack.operation_bytes==cap);
  }
  bool rejected=false;
  try{(void)p::PlanNativeCoreRouteWorkspace(ranks,metadata+entry-1);}
  catch(const sam::local::LocalInputError&){rejected=true;}
  check(rejected);
  const auto unbounded=p::PlanNativeCoreRouteWorkspace(ranks,std::numeric_limits<std::size_t>::max());
  check(unbounded.frame_elements==p::kNativeCoreSvdRouteFrameElements);
  std::puts("SAM_CORE_ROUTE_WORKSPACE PASS");
}

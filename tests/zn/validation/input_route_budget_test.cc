#include "symmetry/distributed/zn_input_route_budget.h"
#include <cassert>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

int main(){
  using sam::platform::detail::ZnInputRouteWorkspaceLimit;
  const std::size_t factor=std::size_t{16}<<30;
  assert(ZnInputRouteWorkspaceLimit(nullptr,factor)==factor);
  assert(ZnInputRouteWorkspaceLimit("536870912",factor)==(std::size_t{512}<<20));
  assert(ZnInputRouteWorkspaceLimit("0",factor)==0);
  assert(ZnInputRouteWorkspaceLimit("17179869184",1024)==1024);
  assert(ZnInputRouteWorkspaceLimit("000128",factor)==128);
  for(const char* value:{"","-1","+1"," 1","1 ","1.5","1MiB","999999999999999999999999999999999"}){
    bool rejected=false;
    try{(void)ZnInputRouteWorkspaceLimit(value,factor);}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);
  }
  const auto maximum=std::to_string(std::numeric_limits<std::size_t>::max());
  assert(ZnInputRouteWorkspaceLimit(maximum.c_str(),factor)==factor);
  std::cout<<"INPUT_ROUTE_BUDGET_PASS\n";
}

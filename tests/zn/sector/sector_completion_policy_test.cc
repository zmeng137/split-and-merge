#include "symmetry/distributed/sector_parallel/sector_completion_policy.h"
#include <iostream>
#include <stdexcept>
using namespace sam::platform::detail;
void Check(bool value,const char* why){if(!value)throw std::runtime_error(why);}
template<class F> void Reject(F action){bool rejected=false;try{action();}catch(const std::invalid_argument&){rejected=true;}Check(rejected,"invalid development policy accepted");}
int main(){
  Check(!ParseSectorCompletionEnabled(nullptr),"default changed");
  Check(!ParseSectorCompletionEnabled("legacy"),"explicit legacy changed");
  Check(ParseSectorCompletionEnabled("completion"),"completion not enabled");
  Reject([]{(void)ParseSectorCompletionEnabled("");});
  Reject([]{(void)ParseSectorCompletionEnabled("auto");});
  auto p=ParseSectorCompletionPolicy("completion","1048576","1","1");
  Check(p.maximum_node_bytes==1048576&&p.row_cache&&p.adjoint_cache,"policy values differ");
  Check(!ParseSectorCompletionPolicy("completion","8",nullptr,nullptr).row_cache,"cache default changed");
  for(const char* value:{"0","-1","1G"," 1","18446744073709551616"})
    Reject([&]{(void)ParseSectorCompletionPolicy("completion",value,"0","0");});
  Reject([]{(void)ParseSectorCompletionPolicy("completion",nullptr,"1","0");});
  Reject([]{(void)ParseSectorCompletionPolicy("completion","8","true","0");});
  Reject([]{(void)ParseSectorCompletionPolicy("completion","8","0","2");});
  // A node allowance is an explicit part of the development policy.
  Reject([]{(void)ParseSectorCompletionPolicy("legacy","8","0","0");});
  std::cout<<"PASS completion policy defaults, finite allowance, cache and malformed settings\n";
}

#include "symmetry/distributed/sector_parallel/sector_completion_plan.h"
#include <cstdio>

int main(){
  using namespace sam::platform::detail;
  try{
    SectorCompletionOptions options;options.grid.parent_input_bytes=91;
    options.workspace_limit_bytes=1U<<26;options.orientation=ZnSvdOrientation::kAuto;
    const SectorGridWork nonempty{9,7,2,4,7,0,false};
    const auto expected=completion_detail::InitialRankBytes({nonempty},{3,2},4,options);
    const auto actual=completion_detail::InitialRankBytes({nonempty,{}},{3,2},4,options);
    if(actual!=expected||completion_detail::InitialRankBytes({{}},{3,2},4,options)!=91)
      throw std::runtime_error("empty charge changes memory admission");
    bool rejected=false;try{(void)completion_detail::InitialRankBytes({{9,7,0,4,7,0,false}},{3,2},4,options);}
    catch(const std::invalid_argument&){rejected=true;}
    if(!rejected)throw std::runtime_error("invalid nonempty tile was silently accepted");
    std::puts("EMPTY_SECTOR_PASS");return 0;
  }catch(const std::exception& error){std::fprintf(stderr,"EMPTY_SECTOR_FAIL %s\n",error.what());return 1;}
}

#include "symmetry/distributed/sector_parallel/sector_group_plan.h"
#include "symmetry/distributed/sector_parallel/sector_session_plan.h"
#include <iostream>
#include <stdexcept>
using namespace sam::platform::detail;
using S=std::size_t;
struct Plan {
  S count=2; bool legacy=false;
  std::vector<S> starts,sizes,assignment,planning_key;
  std::vector<std::array<S,2>> grids;
};
void Check(bool x,const char* why){if(!x)throw std::runtime_error(why);}
Plan Build(S first,S second,S forced=1,S limit=1500) {
  const std::vector<SectorGridWork> work{{first,3,1,2,std::min(first,S{3}),0,false},{second,3,1,2,std::min(second,S{3}),0,false}};
  auto groups=PlanSectorGroups(work,4,{2,false});
  Plan p;p.starts=groups.starts;p.sizes=groups.sizes;p.assignment=groups.assignment;
  p.planning_key={first,second,forced,limit};
  for(S g=0;g<2;++g){
    std::vector<SectorGridWork> assigned;
    for(S q=0;q<2;++q)if(groups.assignment[q]==g)assigned.push_back(work[q]);
    SectorGridOptions o;o.ranks=groups.sizes[g];o.mode=SectorGridMode::kForcedRows;o.forced_rows=forced;
    o.maximum_local_bytes=limit;
    for(const auto& v:work)o.parent_input_bytes+=SectorGridMaximumExtent(v.rows,1,2)*SectorGridMaximumExtent(v.columns,1,2)*16;
    p.grids.push_back(PlanSectorGrid(assigned,o).grid);
  }
  return p;
}
int main(){try{
  const auto a=Build(3,2),b=Build(2,3);
  Check(a.assignment!=b.assignment,"fixture must change sector ownership");
  Check(SameSectorSessionTopology(a,b),"same communicator/grid should survive shape and assignment changes");
  Check(!SameSectorSessionTopology(a,Build(3,2,2,100000)),"changed BLACS grid must rebuild");
  bool rejected=false;try{(void)Build(4,3);}catch(const std::invalid_argument&){rejected=true;}
  Check(rejected,"fresh admission must reject larger input despite reusable topology");
  Check(SameSectorSessionTopology(a,Build(3,2)),"rejected plan must not invalidate old topology");
  auto changed=a;changed.starts[1]++;Check(!SameSectorSessionTopology(a,changed),"changed membership must rebuild");
  std::cout<<"PASS sector session shape/assignment reuse; grid/membership invalidation; fresh admission\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}

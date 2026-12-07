#include "symmetry/distributed/sector_parallel/sector_grid_plan.h"
#include <cstdlib>
#include <iostream>
#include <limits>
using namespace sam::platform::detail;
using S=std::size_t;
void Check(bool x,const char* why){if(!x){std::cerr<<"FAIL "<<why<<"\n";std::exit(1);}}
int main(){
  S cases=0;
  for(S size=0;size<80;++size)for(S tile:{S{1},S{3},S{8}})for(S processes:{S{1},S{2},S{5}}){
    S maximum=0;for(S process=0;process<processes;++process){S local=0;
      for(S i=0;i<size;++i)if(i/tile%processes==process)++local;
      maximum=std::max(maximum,local);
    }
    Check(SectorGridMaximumExtent(size,tile,processes)==maximum,"extent independent enumeration");
  }
  for(S ranks:{S{1},S{3},S{8},S{16},S{32}})for(S n:{S{3},S{4},S{7}}){
    std::vector<SectorGridWork> work;
    for(S q=0;q<n;++q)work.push_back({2048+q*79,1536+q*91,32,32,64,2,true});
    SectorGridOptions o;o.ranks=ranks;o.mode=SectorGridMode::kAuto;
    const auto plan=PlanSectorGrid(work,o);Check(plan.grid[0]*plan.grid[1]==ranks,"rank product");
    for(const auto& c:plan.candidates){Check(c.grid[0]*c.grid[1]==ranks,"candidate product");Check(c.maximum_local_bytes>0,"input A omitted");Check(c.maximum_occupancy_imbalance>=1,"invalid imbalance");}
    if(ranks>=4)Check(plan.grid[1]<=2,"avoidable empty subspace columns");
    Check(plan.selected.maximum_local_bytes>=16*(work[0].rows/ranks)*work[0].columns,"matrix lower bound");
    o.mode=SectorGridMode::kLegacy;const auto legacy=PlanSectorGrid(work,o);Check(legacy.grid==SectorLegacyGrid(ranks),"legacy changed");
    o.mode=SectorGridMode::kForcedRows;o.forced_rows=ranks;const auto forced=PlanSectorGrid(work,o);Check(forced.grid==std::array<S,2>{ranks,1},"forced candidate unused");
    ++cases;
  }
  SectorGridOptions o;o.ranks=16;o.mode=SectorGridMode::kAuto;
  std::vector<SectorGridWork> work{{4096,2048,32,64,128,2,true},{2048,4096,32,64,128,2,true}};
  const auto base=PlanSectorGrid(work,o);
  o.parent_input_bytes=1234;const auto with_parent=PlanSectorGrid(work,o);
  Check(with_parent.selected.maximum_local_bytes==base.selected.maximum_local_bytes+1234,"parent source shards omitted");
  o.parent_input_bytes=0;o.maximum_local_bytes=base.selected.maximum_local_bytes;
  Check(PlanSectorGrid(work,o).selected.maximum_local_bytes<=o.maximum_local_bytes,"budget not enforced");
  bool rejected=false;o.maximum_local_bytes=1;try{(void)PlanSectorGrid(work,o);}catch(const std::invalid_argument&){rejected=true;}Check(rejected,"impossible budget accepted");
  o.maximum_local_bytes=std::numeric_limits<S>::max();o.mode=SectorGridMode::kForcedRows;o.forced_rows=3;rejected=false;
  try{(void)PlanSectorGrid(work,o);}catch(const std::invalid_argument&){rejected=true;}Check(rejected,"nondivisor forced rows accepted");
  o.mode=SectorGridMode::kAuto;rejected=false;work={{std::numeric_limits<S>::max(),std::numeric_limits<S>::max(),32,1,1,2,true}};
  try{(void)PlanSectorGrid(work,o);}catch(const std::overflow_error&){rejected=true;}Check(rejected,"overflow accepted");
  work={{0,0,32,0,0,0,false}};Check(PlanSectorGrid(work,o).grid==SectorLegacyGrid(16),"empty work preference");
  o.ranks=32;work={{8192,4096,32,128,256,2,true},{4096,12288,64,128,256,8,true},{3072,2048,32,256,2048,0,false}};
  auto extra=work;extra[0].powers+=2;
  Check(EvaluateSectorGrid(extra,o,{8,4}).arithmetic_proxy>EvaluateSectorGrid(work,o,{8,4}).arithmetic_proxy,"operation count ignored");
  const auto uneven=PlanSectorGrid(work,o);Check(uneven.grid[0]*uneven.grid[1]==32,"uneven group");
  std::cout<<"PASS sector grid planner cases="<<cases<<" plus budget/nondivisor/overflow/empty/uneven boundaries\n";
  for(const auto& c:uneven.candidates)std::cout<<"grid="<<c.grid[0]<<"x"<<c.grid[1]<<" arithmetic_proxy="<<c.arithmetic_proxy<<" traffic_bytes_proxy="<<c.traffic_bytes_proxy<<" maximum_local_bytes="<<c.maximum_local_bytes<<" imbalance="<<c.maximum_occupancy_imbalance<<" score="<<c.score<<"\n";
}

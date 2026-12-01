#include "platform/sector_parallel/sector_completion_plan.h"
#include "local/zn_partial_effort.h"
#include <cstdlib>
#include <iostream>
using namespace sam::platform::detail;
using S=std::size_t;
int main(){
  const std::vector<std::vector<std::array<S,2>>> cases{
    {{4686,599188},{4674,599184},{4686,599184},{4672,599192},{4680,599188},{4680,599184},{4690,599184}},
    {{599176,4676},{599180,4680},{599188,4682},{599196,4684},{599196,4684},{599188,4682},{599180,4680}},
    {{4696,599216},{4678,599192},{4676,599176},{4682,599176},{4682,599176},{4676,599176},{4678,599192}},
    {{4700,599276},{4684,599224},{4678,599176},{4672,599116},{4670,599112},{4680,599176},{4684,599224}}};
  for(const auto policy:{ZnSvdOrientation::kNative,ZnSvdOrientation::kAuto})for(const auto& shape:cases){
    SectorCompletionOptions o;o.grid.mode=SectorGridMode::kForcedColumns;o.grid.forced_columns=1;
    o.maximum_node_bytes=S{192}<<30;o.row_cache=true;o.orientation=policy;
    o.workspace_limit_bytes=S{2}<<30;
    o.rank_total_bytes.assign(1024,S{3}<<30);
    for(S r=0;r<1024;++r)o.node_by_rank.push_back(r/64);
    std::vector<SectorGridWork> work;
    for(const auto a:shape){
      const S rank=std::min(a[0],a[1]);
      const auto effort=sam::local::ZnPlanPrefixEffort(256,rank,shape.size(),false,1e-10);
      work.push_back({a[0],a[1],32,effort.cap,effort.cap+effort.extra,8,true});
      o.grid.parent_input_bytes+=16*SectorGridMaximumExtent(a[0],32,512)*SectorGridMaximumExtent(a[1],32,2);
    }
    try{
      const auto p=PlanSectorCompletion(work,1024,{0,false,0,true},o);
      for(S group=0;group<p.grids.size();++group){
        const auto& g=p.grids[group];
        if(g.grid[1]!=1||g.selected.maximum_local_bytes>(S{3}<<30)||p.row_cache_workspace_limits[group]>(S{2}<<30))return 2;
        if(policy==ZnSvdOrientation::kNative&&shape[0][0]<shape[0][1]&&
            ZnRowCacheBytes(shape[0][0],shape[0][1],128,32,g.grid,0)<=p.row_cache_workspace_limits[group])return 3;
      }
      if(policy==ZnSvdOrientation::kAuto){
        o.grid.forced_columns=2;
        const auto cols2=PlanSectorCompletion(work,1024,{0,false,0,true},o);
        for(const auto& g:cols2.grids)if(g.grid[1]!=2)return 4;
      }
    }catch(const std::exception& e){std::cerr<<"FAIL optional cache rejected legal observed cut: "<<e.what()<<'\n';return 1;}
  }
  std::cout<<"PASS observed OP46/71/106/166 native/auto cache admission and forced cols1/cols2\n";
}

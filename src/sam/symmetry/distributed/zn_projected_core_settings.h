#pragma once
#include "planning/zn_resource_cost.h"
#include <climits>

namespace sam::platform::experimental {
struct ZnProjectedCoreSettings {
  bool group=false,trace=false;
  // Optional explicit subgroup, in parent communicator rank order. Zero
  // preserves the original owner/full-group behavior.
  std::size_t ranks=0;
  std::array<std::size_t,2> grid{0,0};
  bool automatic=false;
  std::size_t threads=16;
  std::size_t CoreRanks(std::size_t width,std::size_t parent_ranks) const {
    if(automatic&&!ranks)return sam::resource::Ranks(sam::resource::AutomaticCoreGrid(width,parent_ranks,threads));
    if(ranks){
      if(!group||ranks<2||ranks>parent_ranks||width<ranks||!grid[0]||!grid[1]||
          grid[0]>std::size_t(INT_MAX)/grid[1]||grid[0]*grid[1]!=ranks)
        throw std::invalid_argument("invalid projected core subgroup for matrix or parent");
      return ranks;
    }
    if(grid[0]||grid[1])throw std::invalid_argument("projected core grid requires rank count");
    // Preserve the historical singleton guard for a tiny projected core.
    return group&&parent_ranks>1&&width>=parent_ranks?parent_ranks:1;
  }
  bool Group(std::size_t width,std::size_t parent_ranks) const {
    return CoreRanks(width,parent_ranks)>1;
  }
  std::array<std::size_t,2> CoreGrid(std::size_t width,std::array<std::size_t,2> parent) const {
    if(automatic&&!ranks)return sam::resource::AutomaticCoreGrid(width,parent[0]*parent[1],threads);
    return CoreRanks(width,parent[0]*parent[1])==1?std::array<std::size_t,2>{1,1}:
        ranks?grid:parent;
  }
  ZnProjectedCoreSettings Resolved(std::size_t width,std::array<std::size_t,2> parent) const {
    if(!automatic||ranks)return *this;
    const auto selected=CoreGrid(width,parent);const auto count=sam::resource::Ranks(selected);
    return {count>1,trace,count>1?count:0,count>1?selected:std::array<std::size_t,2>{0,0},false,threads};
  }
};
inline ZnProjectedCoreSettings AgreedZnProjectedCoreSettings(int low,int high,bool trace,
    std::array<int,3> request_low={0,0,0},std::array<int,3> request_high={0,0,0},
    int threads_low=16,int threads_high=16){
  if(low<0||low>2)throw std::invalid_argument("SAM_ZN_PROJECTED_CORE must be owner, group or auto");
  if(low!=high||request_low!=request_high)
    throw std::invalid_argument("inconsistent SAM_ZN_PROJECTED_CORE settings");
  for(auto value:request_low)if(value<0)
    throw std::invalid_argument("projected core subgroup must use positive LP64 integers");
  const auto count=std::size_t(request_low[0]),rows=std::size_t(request_low[1]),cols=std::size_t(request_low[2]);
  if(count||rows||cols){
    if(low==0||count<2||!rows||!cols||rows>std::size_t(INT_MAX)/cols||rows*cols!=count)
      throw std::invalid_argument("projected core subgroup requires group mode and matching rank/grid tuple");
  }
  if(low==2&&(threads_low<=0||threads_low!=threads_high))throw std::invalid_argument("automatic core requires agreed positive thread budget");
  return {low!=0,trace,count,{rows,cols},low==2,std::size_t(threads_low)};
}
} // namespace sam::platform::experimental

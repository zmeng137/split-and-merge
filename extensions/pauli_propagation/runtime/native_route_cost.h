#ifndef SAM_MPO_MEASUREMENT_NATIVE_ROUTE_COST_H_
#define SAM_MPO_MEASUREMENT_NATIVE_ROUTE_COST_H_
#include "native_panel_geometry.h"
#include <array>
#include <algorithm>
#include <map>
#include <vector>
#include <cstdint>

namespace sam::mpo_measurement::route_cost {
using S=std::size_t;
using Grid=std::array<S,2>;
// Metadata-only ownership model. Small maps are exact; larger maps use one
// deterministic jittered point per stratum. Never inspect numerical tensors.
class Sampler {
  Grid grid_;S tile_,points_=0;
  std::map<std::vector<S>,double> cache_;
  static std::uint64_t Mix(std::uint64_t x){
    x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);
  }
  S Owner(S row,S col)const{return (row/tile_%grid_[0])*grid_[1]+col/tile_%grid_[1];}
  template<class F> double Estimate(S n,F remote){
    const S count=std::min(S{256},n);
    points_=panel::Add(points_,count);
    if(points_>(S{1}<<21))throw std::length_error("route sampling work bound");
    double value=0;
    for(S i=0;i<count;++i){
      // Quotient/remainder avoid n*i overflow, and strata cover every entry.
      const S first=(n/count)*i+std::min(i,n%count);
      const S width=n/count+(i<n%count);
      if(remote(first+Mix(i)%width))value+=double(width);
    }
    return value;
  }
 public:
  static constexpr S WorkspaceBytes=2u<<20;
  Sampler(Grid grid,S tile):grid_(grid),tile_(tile){
    if(!tile||!grid[0]||!grid[1])throw std::invalid_argument("route model grid");
    (void)panel::Multiply(grid[0],grid[1]);
  }
  double Tensor(const std::vector<S>& dims,const std::vector<S>& ar,const std::vector<S>& ac,
      const std::vector<S>& br,const std::vector<S>& bc){
    if(dims.size()>128)throw std::length_error("route model axis bound");
    S n=1;for(S d:dims){if(!d)throw std::invalid_argument("route model empty axis");n=panel::Multiply(n,d);}
    std::vector<S> key;
    for(const auto* list:{&dims,&ar,&ac,&br,&bc}){key.push_back(list->size());key.insert(key.end(),list->begin(),list->end());}
    const auto found=cache_.find(key);if(found!=cache_.end())return found->second;
    std::vector<S> coordinate(dims.size());
    const auto flatten=[&](const auto& axes){S v=0;for(S a:axes)v=panel::Add(panel::Multiply(v,dims.at(a)),coordinate.at(a));return v;};
    const double value=ar==br&&ac==bc?0:Estimate(n,[&](S index){
      for(S i=dims.size();i>0;--i){coordinate[i-1]=index%dims[i-1];index/=dims[i-1];}
      return Owner(flatten(ar),flatten(ac))!=Owner(flatten(br),flatten(bc));
    });
    if(cache_.size()<512)cache_.emplace(std::move(key),value);
    return value;
  }
  double Rectangle(S rows,S cols,S sr,S sc,S dr,S dc){
    (void)panel::Add(sr,rows);(void)panel::Add(sc,cols);
    (void)panel::Add(dr,rows);(void)panel::Add(dc,cols);
    return Estimate(panel::Multiply(rows,cols),[&](S index){
      const S r=index/cols,c=index%cols;return Owner(sr+r,sc+c)!=Owner(dr+r,dc+c);
    });
  }
};
}
#endif

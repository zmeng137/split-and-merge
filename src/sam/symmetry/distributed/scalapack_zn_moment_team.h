#ifndef SAM_PLATFORM_SCALAPACK_ZN_MOMENT_TEAM_H_
#define SAM_PLATFORM_SCALAPACK_ZN_MOMENT_TEAM_H_
#include <algorithm>
#include <cstddef>
namespace sam::platform::zn_moment_team {
struct Choice {std::size_t groups=0,lanes=1;};
// Caller owns/admitted all arrays. sorted orders parent ranks by discovered
// shared-node label, then rank. Uniform lanes make stripe reductions identical.
inline Choice Choose(const std::size_t* nodes,const std::size_t* sorted,
    std::size_t ranks,std::size_t terms,std::size_t right_min,std::size_t cap,
    std::size_t lane_bound,std::size_t* map){
  cap=std::min(cap,ranks);
  Choice best{std::min(cap,terms),1};
  if(terms<cap)for(std::size_t lanes=2;lanes<=std::min({lane_bound,right_min,cap});++lanes){
    std::size_t groups=0;
    for(std::size_t first=0;first<ranks;){
      auto last=first+1;while(last<ranks&&nodes[sorted[last]]==nodes[sorted[first]])++last;
      groups+=(last-first)/lanes;first=last;
    }
    groups=std::min({groups,terms,cap/lanes});
    if(groups*lanes>best.groups*best.lanes)best={groups,lanes};
  }
  if(best.lanes==1){
    for(std::size_t i=0;i<best.groups;++i)map[i]=i*ranks/best.groups;
  }else{
    std::size_t used=0;
    for(std::size_t first=0;first<ranks&&used<best.groups;){
      auto last=first+1;while(last<ranks&&nodes[sorted[last]]==nodes[sorted[first]])++last;
      for(auto at=first;at+best.lanes<=last&&used<best.groups;at+=best.lanes,++used)
        for(std::size_t lane=0;lane<best.lanes;++lane)map[used*best.lanes+lane]=sorted[at+lane];
      first=last;
    }
  }
  return best;
}
// floor(lane*columns/lanes), with production LP64 column/rank bounds.
// The remainder product is at most INT_MAX squared on the 64-bit host.
inline std::size_t Column(std::size_t lane,std::size_t columns,std::size_t lanes){
  return lane*(columns/lanes)+(lane*(columns%lanes))/lanes;
}
}  // namespace sam::platform::zn_moment_team
#endif

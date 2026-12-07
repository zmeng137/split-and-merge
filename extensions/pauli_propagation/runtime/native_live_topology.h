#ifndef SAM_MPO_MEASUREMENT_NATIVE_LIVE_TOPOLOGY_H_
#define SAM_MPO_MEASUREMENT_NATIVE_LIVE_TOPOLOGY_H_
#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>
namespace sam::mpo_measurement::live {
struct Layout {
  using S=std::size_t;
  std::vector<S> members,rank_order; // local communicator rank -> parent, BLACS slot -> local
  std::array<S,2> grid;
  S Owner(S row,S column,S tile)const{
    const S slot=(row/tile%grid[0])*grid[1]+column/tile%grid[1];
    return members[rank_order[slot]];
  }
};
inline std::vector<std::array<std::size_t,2>> ValidateLayouts(const std::vector<Layout>& teams,std::size_t ranks){
  using S=std::size_t;
  const auto unset=std::numeric_limits<S>::max();
  std::vector<std::array<S,2>> slots(ranks,{unset,unset});
  for(S g=0;g<teams.size();++g){
    const auto& t=teams[g];const auto n=t.members.size();
    if(!n||!t.grid[0]||n%t.grid[0]||n/t.grid[0]!=t.grid[1]||t.rank_order.size()!=n)
      throw std::invalid_argument("invalid resident measurement team geometry");
    std::vector<bool> order(n);
    for(S i=0;i<n;++i){
      const auto p=t.members[i],r=t.rank_order[i];
      if(p>=ranks||r>=n||slots[p][0]!=unset||order[r])
        throw std::invalid_argument("duplicate or out-of-range resident member");
      slots[p]={g,i};order[r]=true;
    }
  }
  if(std::any_of(slots.begin(),slots.end(),[&](const auto& entry){return entry[0]==unset;}))
    throw std::invalid_argument("incomplete original allocation coverage");
  return slots;
}
}
#endif

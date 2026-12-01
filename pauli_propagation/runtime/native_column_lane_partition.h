#ifndef SAM_MPO_MEASUREMENT_NATIVE_COLUMN_LANE_PARTITION_H_
#define SAM_MPO_MEASUREMENT_NATIVE_COLUMN_LANE_PARTITION_H_
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sam::mpo_measurement {
struct ColumnLaneInterval {
  std::size_t right_charge=0,first=0,width=0,multiply_adds=0;
};
namespace lane_partition {
using Size=std::size_t;
using Intervals=std::vector<ColumnLaneInterval>;
inline Size CheckedAdd(Size a,Size b) {
  if(b>std::numeric_limits<Size>::max()-a)throw std::overflow_error("lane interval sum overflow");
  return a+b;
}
// Split only at absolute tile boundaries. Iterate without storing one object per tile.
template<class Visitor>
void ForAtoms(const Intervals& input,Size tile,Visitor visit) {
  for(auto p:input) {
    const Size unit=p.multiply_adds/p.width;
    while(p.width) {
      const Size width=std::min(p.width,tile-p.first%tile);
      visit(ColumnLaneInterval{p.right_charge,p.first,width,width*unit});
      p.first+=width;
      p.width-=width;
    }
  }
}
inline std::vector<Intervals> Plan(const Intervals& input,Size groups,Size tile,bool balanced) {
  if(!groups||!tile||input.empty())throw std::invalid_argument("empty lane geometry");
  Size total=0;
  for(Size i=0;i<input.size();++i) {
    const auto& p=input[i];
    if(!p.width||!p.multiply_adds||p.multiply_adds%p.width||
       (i&&input[i-1].right_charge>=p.right_charge))
      throw std::invalid_argument("invalid lane charge interval or work");
    CheckedAdd(p.first,p.width);
    total=CheckedAdd(total,p.multiply_adds);
  }
  std::vector<Intervals> result(groups);
  if(!balanced) {
    for(auto p:input)result[p.right_charge%groups].push_back(p);
    return result;
  }
  Size atoms=0,low=0,high=total;
  ForAtoms(input,tile,[&](auto p){++atoms;low=std::max(low,p.multiply_adds);});
  if(atoms<groups)throw std::invalid_argument("insufficient lane tile intervals");
  // Greedy feasibility is exact for ordered positive weights. Binary search the
  // smallest maximum load, then retain the longest feasible prefix per team.
  while(low<high) {
    const Size cap=low+(high-low)/2;
    Size teams=1,load=0;
    ForAtoms(input,tile,[&](auto p){
      if(load>cap-p.multiply_adds){++teams;load=0;}
      load+=p.multiply_adds;
    });
    if(teams>groups)low=cap+1;else high=cap;
  }
  Size group=0,load=0,remaining=atoms;
  ForAtoms(input,tile,[&](auto p){
    if(load&&(load>low-p.multiply_adds||remaining==groups-group-1)){++group;load=0;}
    auto& output=result.at(group);
    if(!output.empty()&&output.back().right_charge==p.right_charge) {
      output.back().width+=p.width;
      output.back().multiply_adds+=p.multiply_adds;
    } else output.push_back(p);
    load+=p.multiply_adds;
    --remaining;
  });
  return result;
}
inline const ColumnLaneInterval* Find(const Intervals& owned,Size right_charge) {
  const auto it=std::lower_bound(owned.begin(),owned.end(),right_charge,
      [](const auto& p,Size charge){return p.right_charge<charge;});
  return it!=owned.end()&&it->right_charge==right_charge?&*it:nullptr;
}
} // namespace lane_partition
} // namespace sam::mpo_measurement
#endif

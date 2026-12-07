#ifndef SAM_PLATFORM_MEASUREMENT_READY_COST_H_
#define SAM_PLATFORM_MEASUREMENT_READY_COST_H_

#include "measurement/measurement_ready_plan.h"
#include <array>

namespace sam::platform {
// Fixed expectation work only. Counts describe the existing serial kernel;
// summing them deliberately gives no credit for new cross-bundle reuse.
struct MeasurementReadyGeometry {
  std::size_t left=0,physical=0,right=0;
  std::size_t queries=0,parents=0,propagated=0,right_products=0,dots=0;
  bool modeled=false;
};

// A structural guard, not a time model. Every possible physical power-of-two
// panel is considered, so the decision does not assume unlimited headroom or
// invent a target panel size. The execution path retains its own admission.
// GridCost must use the backend's existing grid selector and return its cost
// for the actual matrix dimensions on the proposed group rank count.
template<class GridCost>
bool PreservesMeasurementReadyGeometry(
    const std::vector<MeasurementReadyGeometry>& shape,
    const std::vector<std::vector<std::size_t>>& before,
    const MeasurementReadyPlan& before_plan,
    const std::vector<std::vector<std::size_t>>& after,
    const MeasurementReadyPlan& after_plan,GridCost grid_cost){
  using S=std::size_t;
  S maximum=1;
  for(const auto& job:shape){
    if(!job.left||!job.physical||!job.right||!job.queries)
      throw std::invalid_argument("measurement ready geometry is empty");
    if(job.left>S(INT_MAX)||job.right>S(INT_MAX))return false;
    maximum=std::max(maximum,std::min({job.physical,S(INT_MAX)/job.left,S(INT_MAX)/job.right}));
  }
  // Specialized scalar, amplitude and shared-closure/cache paths keep their
  // original rank allocation as well as their original query bundle.
  for(S g=0;g<after.size();++g)for(S index:after[g])if(!shape.at(index).modeled){
    if(after[g].size()!=1)return false;
    for(S p=0;p<before.size();++p)if(std::find(before[p].begin(),before[p].end(),index)!=before[p].end())
      if(before_plan.ranks[p]!=after_plan.ranks[g])return false;
  }
  const auto peak=[&](const std::vector<std::vector<S>>& members,
      const MeasurementReadyPlan& plan,S proposed_panel,bool geometry){
    // Separate serial-call, cache and geometry bounds. Unlike a weighted sum,
    // reduced copying cannot purchase more serial work or cache pressure.
    std::array<long double,4> result{};
    for(S g=0;g<members.size();++g){
      const auto& first=shape.at(members[g].front());
      if(!first.modeled)continue;
      const S ranks=plan.ranks[g].size();
      S panel=1;const S limit=std::min({proposed_panel,first.physical,
          S(INT_MAX)/first.left,S(INT_MAX)/first.right});
      if(!limit)return std::array<long double,4>{
          INFINITY,INFINITY,INFINITY,INFINITY};
      while(panel<=limit/2)panel*=2;
      long double queries=0,parents=0,propagated=0,right=0,dots=0;
      for(S index:members[g]){const auto& value=shape.at(index);
        if(!value.modeled||value.left!=first.left||value.physical!=first.physical||value.right!=first.right)
          throw std::invalid_argument("measurement ready merged geometry differs");
        queries+=value.queries;parents+=value.parents;propagated+=value.propagated;
        right+=value.right_products;dots+=value.dots;
      }
      const long double panels=first.physical/panel+(first.physical%panel!=0);
      const long double l=first.left,r=first.right;
      result[0]=std::max(result[0],panels*(parents+propagated+right+dots));
      // Scalar coefficients/table entries are charged separately from tensor
      // values. These bounds capture both Q-square outputs and P transformed
      // input panels; they are not a replacement for the real memory ledger.
      result[1]=std::max(result[1],queries);
      result[2]=std::max(result[2],parents*l*l+queries*r*r+
          static_cast<long double>(panel)*l*r*(parents+right));
      if(geometry){
        const std::array<S,3> first_shape{first.left,panel*first.right,first.left};
        const std::array<S,3> next_shape{first.right,first.right,panel*first.left};
        const long double cost=parents*grid_cost(first_shape,ranks,first_shape)+
            propagated*grid_cost(next_shape,ranks,next_shape)+
            right*grid_cost({panel*first.left,first.right,first.right},ranks,next_shape);
        result[3]=std::max(result[3],panels*cost);
      }
    }
    return result;
  };
  // Cheap structural rejection precedes all grid enumeration. Balanced work
  // normally exits on the first panel instead of scanning candidate grids.
  for(bool geometry:{false,true}){
    for(S panel=1;;){
      const auto baseline=peak(before,before_plan,panel,geometry),candidate=peak(after,after_plan,panel,geometry);
      for(S i=0;i<candidate.size();++i)
        if(!std::isfinite(candidate[i])||candidate[i]>baseline[i])return false;
      if(panel>maximum/2)break;
      panel*=2;
    }
  }
  return true;
}
}  // namespace sam::platform
#endif  // SAM_PLATFORM_MEASUREMENT_READY_COST_H_

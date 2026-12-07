#ifndef SAM_PLATFORM_MEASUREMENT_READY_COALESCE_H_
#define SAM_PLATFORM_MEASUREMENT_READY_COALESCE_H_

#include "measurement/measurement_ready_plan.h"
#include <numeric>
#include <functional>

namespace sam::platform {
using MeasurementReadyAssessment = std::function<bool(
    const std::vector<std::vector<std::size_t>>&,const MeasurementReadyPlan&,
    const std::vector<std::vector<std::size_t>>&,const MeasurementReadyPlan&)>;

// Bounded pairing rounds: each accepted merge removes a job, and at least two
// independent groups remain. No calibrated bandwidth/flop ratio is assumed:
// accept only a Pareto improvement in copies/work plus an explicit fixed
// execution assessment. Missing geometry conservatively keeps the original
// plan. This is a planning proxy, not a runtime prediction.
inline std::vector<std::vector<std::size_t>> CoalesceMeasurementReadyJobs(
    const std::vector<MeasurementReadyWork>& original,
    const std::vector<std::size_t>& compatible,
    const std::vector<std::size_t>& source_values,std::size_t world,
    const MeasurementReadyAssessment& assessment={}){
  const auto count=original.size();
  if(compatible.size()!=count||source_values.size()!=count)
    throw std::invalid_argument("measurement coalescing metadata differs");
  auto work=original;
  std::vector<std::vector<std::size_t>> groups(count);
  for(std::size_t i=0;i<count;++i)groups[i].push_back(i);
  const auto score=[&](const std::vector<MeasurementReadyWork>& candidate,
      const std::vector<std::vector<std::size_t>>& members){
    const auto plan=PlanMeasurementReadyGroups(candidate,world);
    long double peak=0,copies=0;
    for(std::size_t g=0;g<candidate.size();++g){
      peak=std::max(peak,static_cast<long double>(candidate[g].work)/plan.ranks[g].size());
      if(!plan.borrow_source[g])copies+=source_values[members[g].front()];
    }
    return std::pair<long double,long double>{peak,copies};
  };
  auto current=score(work,groups);
  if(!assessment)return groups;
  // Reconsider previously merged bundles after a successful round. At most
  // count-2 merges are accepted; each pair is tested once per round. Every
  // accepted candidate preserves the current minimax bound and reduces source
  // copies. Bundles retain their shared-parent dependencies intact.
  bool changed=true;
  while(changed&&groups.size()>2){
    changed=false;
    for(std::size_t first=0;first<groups.size()&&groups.size()>2;++first){
      std::size_t second=first+1;
      for(;second<groups.size();++second)
        if(compatible[groups[first][0]]==compatible[groups[second][0]])break;
      if(second==groups.size())continue;
      auto candidate=work;auto members=groups;
      candidate[first].work+=candidate[second].work;
      if(!std::isfinite(candidate[first].work))continue;
      members[first].insert(members[first].end(),members[second].begin(),members[second].end());
      candidate.erase(candidate.begin()+static_cast<std::ptrdiff_t>(second));
      members.erase(members.begin()+static_cast<std::ptrdiff_t>(second));
      const auto proposed=score(candidate,members);
      if(proposed.first<=current.first&&proposed.second<current.second&&
          assessment(groups,PlanMeasurementReadyGroups(work,world),
              members,PlanMeasurementReadyGroups(candidate,world))){
        work=std::move(candidate);groups=std::move(members);current=proposed;changed=true;
      }
    }
  }
  return groups;
}
}  // namespace sam::platform
#endif  // SAM_PLATFORM_MEASUREMENT_READY_COALESCE_H_

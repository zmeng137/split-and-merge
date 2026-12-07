#ifndef SAM_LINGSHENG_SWAP_MOMENT_PLACEMENTS_H_
#define SAM_LINGSHENG_SWAP_MOMENT_PLACEMENTS_H_
#include "platforms/lingsheng/swap_job_plan.h"
#include "platforms/lingsheng/swap_group_policy.h"
#include "mps/native/mpi_native_tensor_runtime.h"
namespace sam::lingsheng {
// Single finite domain for sealed memory admission and startup preparation.
// Only owners that actually carry a measured block, never arbitrary core groups.
inline std::vector<platform::NativeResidentBlockPlacement> SwapMomentPlacements(const SwapJobPlan& plan){
  std::vector<platform::NativeResidentBlockPlacement> result;if(!plan.prefer_resident_moments)return result;
  std::set<std::uint64_t> measured;
  for(std::size_t i=0;i<plan.program.operations.size();++i)if(plan.program.operations[i].kind==distributed::SwapOperationKind::kMeasurement)for(auto owner:plan.operations.at(i).before_owners)measured.insert(owner);
  NativeGroupRequests unique;const auto tiles=SwapNativeTileDomain(plan);const auto allowed=FrozenSwapGroupRequests(plan);
  for(auto id:measured){const auto owner=std::find_if(plan.resources.resident_owners.begin(),plan.resources.resident_owners.end(),[&](const auto& x){return x.id==id;});
    platform::native_runtime::Require(owner!=plan.resources.resident_owners.end(),"moment source owner absent");
    for(auto tile:tiles)for(auto grid:{std::array<std::size_t,2>{owner->process_rows,owner->process_cols},std::array<std::size_t,2>{1,owner->ranks.size()}}){
      platform::NativeResidentBlockPlacement p;p.owners.assign(owner->ranks.begin(),owner->ranks.end());p.grid=grid;p.tile=tile;p.threads=owner->threads;p.nodes=owner->nodes;
      RequireFrozenNativeGroupRequest(allowed,p.owners,p.grid,p.tile,p.threads);
      if(unique.emplace(p.owners,p.grid,p.tile,p.threads).second)result.push_back(std::move(p));
    }
  }
  return result;
}
}
#endif

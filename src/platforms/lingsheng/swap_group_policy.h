#ifndef SAM_LINGSHENG_SWAP_GROUP_POLICY_H_
#define SAM_LINGSHENG_SWAP_GROUP_POLICY_H_
#include "platforms/lingsheng/native_group_requests.h"
#include "platforms/lingsheng/swap_job_plan.h"
#include "platforms/lingsheng/resource_plan_json.h"
#include "core/local_errors.h"
namespace sam::lingsheng {
// The caller supplies the authenticated/rebuilt swap plan, never an untrusted
// list of extra tiles. This grants layout admission, not qualification authority.
inline NativeGroupRequests FrozenSwapGroupRequests(const SwapJobPlan& plan) {
  auto allowed=FrozenBaseNativeGroupRequests(plan.resources,plan.moment_tile);
  for(const auto& owner:plan.resources.resident_owners)
    for(auto tile:SwapNativeTileDomain(plan))
      for(auto grid:{std::array<std::size_t,2>{owner.process_rows,owner.process_cols},std::array<std::size_t,2>{1,owner.ranks.size()}})
        allowed.emplace(std::vector<std::size_t>(owner.ranks.begin(),owner.ranks.end()),grid,tile,owner.threads);
  return allowed;
}
inline NativeGroupRequests FrozenNativeGroupRequests(const ResourcePlan& resources,
    std::size_t moment_tile,const SwapJobPlan* authenticated_swap_plan=nullptr) {
  if(!authenticated_swap_plan)return FrozenBaseNativeGroupRequests(resources,moment_tile);
  if(authenticated_swap_plan->moment_tile!=moment_tile||
      ResourcePlanToJson(authenticated_swap_plan->resources)!=ResourcePlanToJson(resources))
    throw local::LocalInputError("swap native policy differs from authenticated resource plan");
  return FrozenSwapGroupRequests(*authenticated_swap_plan);
}
// Shared production/contract boundary. Qualification is still supplied by the
// existing exact subgroup manifest verifier, and checked for every admitted grid.
template<class RequireProof>
void RequireFrozenNativeGroupProofs(const NativeGroupRequests& allowed,RequireProof&& proof) {
  for(const auto& entry:allowed)proof(std::get<0>(entry).size(),std::get<1>(entry));
}
inline void RequireFrozenNativeGroupRequest(const NativeGroupRequests& allowed,
    const std::vector<std::size_t>& owners,std::array<std::size_t,2> grid,
    std::size_t tile,std::size_t threads) {
  if(!MatchesFrozenNativeGroup(allowed,owners,grid,tile,threads))
    throw local::LocalInputError("native owner/grid/tile/thread request differs from frozen policy");
}
}
#endif

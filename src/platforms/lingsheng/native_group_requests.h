#ifndef SAM_LINGSHENG_NATIVE_GROUP_REQUESTS_H_
#define SAM_LINGSHENG_NATIVE_GROUP_REQUESTS_H_
#include "platforms/lingsheng/resource_plan.h"
#include "runtime/generic_mpi_qualification.h"
#include <algorithm>
#include <array>
#include <numeric>
#include <set>
#include <tuple>
#include <vector>
namespace sam::lingsheng {
using NativeGroupRequest=std::tuple<std::vector<std::size_t>,std::array<std::size_t,2>,std::size_t,std::size_t>;
using NativeGroupRequests=std::set<NativeGroupRequest>;
// Exact native requests admitted by the frozen resource plan; this grants no
// qualification authority. Every grid still requires its actual subgroup proof.
inline NativeGroupRequests FrozenBaseNativeGroupRequests(const ResourcePlan& resources,std::size_t moment_tile) {
  NativeGroupRequests allowed;
    const auto add=[&](const auto& ranks,std::array<std::size_t,2> grid,
        std::size_t tile,std::size_t threads) {
      allowed.emplace(std::vector<std::size_t>(ranks.begin(),ranks.end()),grid,tile,threads);
    };
    // Exact moments may use the already qualified complete world pool while
    // retained MPS storage stays on its independent frozen owner groups.
    std::vector<std::size_t> world(resources.world_ranks);std::iota(world.begin(),world.end(),0);
    add(world,platform::DefaultGenericMpiQualificationGrid(resources.world_ranks),
        moment_tile,resources.threads_per_rank);
    for(const auto& owner:resources.resident_owners) {
      for(const auto grid:{std::array<std::size_t,2>{owner.process_rows,owner.process_cols},
                           std::array<std::size_t,2>{1,owner.ranks.size()}}) {
        add(owner.ranks,grid,std::min<std::size_t>(64,resources.request.budget.max_tile),owner.threads);
        add(owner.ranks,grid,moment_tile,owner.threads);
      }
      if(resources.request.native_resident_memory.packed_frame_elements) {
        const std::array<std::size_t,2> packed_grid{1,owner.ranks.size()};
        add(owner.ranks,packed_grid,2,owner.threads);
        add(owner.ranks,packed_grid,4,owner.threads);
      }
    }
    for(const auto& stage:resources.stages) for(const auto& task:stage.tasks) {
      const auto& core=task.core_svd;
      if(!core.ranks.empty()) add(core.ranks,{core.process_rows,core.process_cols},core.tile,core.threads);
    }
  return allowed;
}
inline bool MatchesFrozenNativeGroup(const NativeGroupRequests& allowed,const std::vector<std::size_t>& owners,
    std::array<std::size_t,2> grid,std::size_t tile,std::size_t threads) {
  return allowed.count(std::make_tuple(owners,grid,tile,threads))!=0;
}
}
#endif

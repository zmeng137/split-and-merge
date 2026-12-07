#ifndef SAM_LINGSHENG_DETAIL_RESIDENT_GEOMETRY_PROPOSAL_H_
#define SAM_LINGSHENG_DETAIL_RESIDENT_GEOMETRY_PROPOSAL_H_
#include "platforms/lingsheng/resource_plan.h"
namespace sam::lingsheng::detail {
// Internal bootstrap input for NEXT selection, never an admitted ResourcePlan.
// No memory ceilings, memory peaks or serialization/runtime interface exist.
struct ResidentGeometryProposal {
  std::uint64_t required_nodes=0,world_ranks=0,ranks_per_node=0,threads_per_rank=0;
  std::vector<PlannedResidentOwner> resident_owners;
  std::vector<PlannedStage> stages;
};
ResidentGeometryProposal ProposeOperationPoolGeometry(const ResourcePlanRequest& request);
}
#endif

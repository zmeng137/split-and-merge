#ifndef SAM_LINGSHENG_ALLOCATION_H_
#define SAM_LINGSHENG_ALLOCATION_H_

#include "platforms/lingsheng/resource_plan.h"
#include "platforms/lingsheng/authenticated_swap_resources.h"
#include "runtime/resource_inventory.h"

namespace sam::lingsheng {

/** Verify the frozen plan against granted resources, independent of queue state.
 * World rank r belongs to planned node r / ranks_per_node. Actual node names
 * are opaque and need not sort in the same order as world ranks.
 */
void ApplyPlannedAllocation(
    const ResourcePlan& plan,
    const sam::resource::ResourceInventory& inventory,
    const sam::resource::ExclusiveRankQuota& quota,
    sam::resource::ResourceCaps* caps);
// Reuse immutable swap authentication; all current grant checks remain required.
void ApplyPlannedAllocation(const AuthenticatedSwapResources&,
    const sam::resource::ResourceInventory&,const sam::resource::ExclusiveRankQuota&,
    sam::resource::ResourceCaps*);

}  // namespace sam::lingsheng
#endif  // SAM_LINGSHENG_ALLOCATION_H_

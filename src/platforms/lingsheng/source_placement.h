#ifndef SAM_LINGSHENG_SOURCE_PLACEMENT_H_
#define SAM_LINGSHENG_SOURCE_PLACEMENT_H_
#include "platforms/lingsheng/job_plan.h"
#include "io/distributed_checkpoint.h"
#include "mps/distributed_product_state_bootstrap.h"

namespace sam::lingsheng {
/** Bind authenticated source geometry to the frozen old-state physical slices.
 * No payload is allocated; block IDs may differ after checkpoint recovery.
 */
std::vector<distributed::RecoveryShardInput> BuildPlannedSourceSlices(
    const PlannedSamJob& plan,
    const std::vector<distributed::LogicalBlockRecord>& blocks);
std::vector<distributed::DistributedProductShardAssignment>
BuildPlannedBootstrapPlacement(
    const PlannedSamJob& plan,
    const std::vector<distributed::DistributedPartitionBlockInput>& blocks);
}
#endif
#ifndef SAM_LINGSHENG_JOB_INPUT_H_
#define SAM_LINGSHENG_JOB_INPUT_H_
#include "app/sam_distributed_cli.h"
#include "platforms/lingsheng/job_plan.h"
namespace sam::lingsheng {
/** Bind actual decoded inputs to the frozen plan before materializing MPS.
 * This is local preparation; the runtime agrees its outcome across MPI ranks.
 */
void ValidatePlannedJobInput(
    const PlannedSamJob&, const app::SamDistributedCliCommand&, const CircuitIR&,
    const std::vector<distributed::DistributedPartitionBlockInput>&,
    const distributed::DynamicPartitionSchedule*,
    const distributed::CanonicalDistributedCheckpointV2Header*);
}
#endif
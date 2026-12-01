#ifndef SAM_DISTRIBUTED_PHYSICAL_AXIS_RECOVERY_PLACEMENT_H_
#define SAM_DISTRIBUTED_PHYSICAL_AXIS_RECOVERY_PLACEMENT_H_

#include "distributed/canonical_distributed_checkpoint_v2.h"
#include "distributed/distributed_checkpoint.h"

#include <cstddef>
#include <string>

namespace sam::distributed {

/// Builds a memory-admitted recovery layout with balanced physical-axis shards.
///
/// Every Schmidt spectrum is replicated on every target rank. Gamma payloads
/// are split into balanced contiguous physical-axis slices, and the first owner
/// rotates between logical blocks. No checkpoint payload is read or copied.
RecoveryPlacementPlan BuildPhysicalAxisRecoveryPlacement(
    const CanonicalDistributedCheckpointV2Header &header,
    std::size_t target_world_size,
    const std::string &target_process_group_id,
    std::size_t memory_bytes_per_rank, std::size_t io_tile_bytes);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_PHYSICAL_AXIS_RECOVERY_PLACEMENT_H_

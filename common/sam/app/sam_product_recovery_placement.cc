#include "app/sam_product_recovery_placement.h"

#include "distributed/physical_axis_recovery_placement.h"

#include <cstddef>

namespace sam::app {

sam::distributed::RecoveryPlacementPlan BuildSamProductRecoveryPlacement(
    const sam::distributed::CanonicalDistributedCheckpointV2Header &header,
    const std::size_t target_world_size,
    const std::size_t memory_bytes_per_rank,
    const std::size_t io_tile_bytes) {
  return sam::distributed::BuildPhysicalAxisRecoveryPlacement(
      header, target_world_size, kSamProductProcessGroupId,
      memory_bytes_per_rank, io_tile_bytes);
}

}  // namespace sam::app

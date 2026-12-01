#ifndef SAM_APP_SAM_PRODUCT_RECOVERY_PLACEMENT_H_
#define SAM_APP_SAM_PRODUCT_RECOVERY_PLACEMENT_H_

#include "distributed/canonical_distributed_checkpoint_v2.h"
#include "distributed/distributed_checkpoint.h"

#include <cstddef>

namespace sam::app {

inline constexpr char kSamProductProcessGroupId[] = "sam-product-world-v1";

/// Builds the automatic target layout for product-runtime checkpoint resume.
///
/// A single-rank target retains whole logical blocks.  A multi-rank target
/// splits every block into balanced contiguous physical-axis shards, rotating
/// owners between blocks.  The returned plan has already passed the recovery
/// planner's layout-syntax, ownership, I/O-tile, and resident-byte validation.
/// Canonical shape and coverage are revalidated by checkpoint recovery before
/// payload transfer; this function reads or materializes no checkpoint payload.
sam::distributed::RecoveryPlacementPlan BuildSamProductRecoveryPlacement(
    const sam::distributed::CanonicalDistributedCheckpointV2Header &header,
    std::size_t target_world_size, std::size_t memory_bytes_per_rank,
    std::size_t io_tile_bytes);

}  // namespace sam::app

#endif  // SAM_APP_SAM_PRODUCT_RECOVERY_PLACEMENT_H_

#ifndef SAM_DISTRIBUTED_PERSISTENT_MPS_STATE_BRIDGE_H_
#define SAM_DISTRIBUTED_PERSISTENT_MPS_STATE_BRIDGE_H_

#include "distributed/distributed_block_mps.h"
#include "distributed/persistent_tensor_layout.h"

#include <cstddef>

namespace sam::distributed {

class GateLayout;

/// Validate and describe canonical physical shards without reading payloads.
PersistentTensorLayoutV1 BuildPersistentMpsBlockLayout(
    const DistributedBlockMps &state, std::size_t block_id);

/// Borrows a single local shard; multiple cyclic pieces are packed locally
/// under the state's ledger and retained by the returned immutable view.
/// The formal state must outlive views that borrow a single local shard.
PersistentDistributedTensorView BuildPersistentMpsBlockReadView(
    const DistributedBlockMps &state, std::size_t block_id);

/// Borrows one gate-layout block as a canonical persistent tensor view when
/// every rank owns one rectangular tile spanning the physical axis, or the
/// block uses canonical physical-axis slices, including cyclic pieces.
PersistentDistributedTensorView BuildPersistentGateBlockReadView(
    const DistributedBlockMps &state, const GateLayout &gate,
    std::size_t block_id);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_PERSISTENT_MPS_STATE_BRIDGE_H_

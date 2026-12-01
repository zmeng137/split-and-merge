#ifndef SAM_DISTRIBUTED_PERSISTENT_TENSOR_PACKING_H_
#define SAM_DISTRIBUTED_PERSISTENT_TENSOR_PACKING_H_
#include "distributed/persistent_tensor_layout.h"

namespace sam::distributed {
/// Compares every actual canonical tile, including physical ownership and
/// packed offset. Optional maps translate communicator ranks to common IDs.
/// Empty members may differ; a matching local shard alone is insufficient.
inline bool SamePersistentTensorPacking(
    const PersistentTensorLayoutV1& source,
    const PersistentTensorLayoutV1& target,
    const std::vector<std::size_t>& source_owners = {},
    const std::vector<std::size_t>& target_owners = {}) {
  if(source.identity().fingerprint()!=target.identity().fingerprint() ||
     source.global_shape().scalar_type()!=target.global_shape().scalar_type() ||
     source.global_shape().extents()!=target.global_shape().extents() ||
     source.tile_counts()!=target.tile_counts()) return false;
  const auto counts=source.tile_counts();
  for(std::size_t a=0;a<counts[0];++a)
    for(std::size_t p=0;p<counts[1];++p)
      for(std::size_t b=0;b<counts[2];++b) {
        const auto x=LocatePersistentTensorTile(source,{{a,p,b}});
        const auto y=LocatePersistentTensorTile(target,{{a,p,b}});
        if((!source_owners.empty() && x.owner_rank>=source_owners.size()) ||
           (!target_owners.empty() && y.owner_rank>=target_owners.size())) return false;
        const auto owner_x=source_owners.empty() ? x.owner_rank : source_owners[x.owner_rank];
        const auto owner_y=target_owners.empty() ? y.owner_rank : target_owners[y.owner_rank];
        if(owner_x!=owner_y || x.begin!=y.begin || x.extent!=y.extent ||
           x.element_count!=y.element_count ||
           x.local_payload_offset!=y.local_payload_offset) return false;
      }
  return true;
}
}  // namespace sam::distributed
#endif

#ifndef SAM_DISTRIBUTED_DISTRIBUTED_PARTITION_FINGERPRINT_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_PARTITION_FINGERPRINT_H_
#include "distributed/distributed_block_mps.h"
namespace sam::distributed::detail {
// Exact existing dense partition-identity checksum, now shared as a pure
// metadata helper. It neither validates tensor dimensions nor creates authority.
std::uint64_t ComputeDistributedPartitionFingerprint(const DistributedPartitionIdentityInput&) noexcept;
}
#endif

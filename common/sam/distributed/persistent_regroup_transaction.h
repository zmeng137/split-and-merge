#ifndef SAM_DISTRIBUTED_PERSISTENT_REGROUP_TRANSACTION_H_
#define SAM_DISTRIBUTED_PERSISTENT_REGROUP_TRANSACTION_H_

#include "distributed/collective_replicated_regroup.h"
#include "distributed/distributed_gemm_backend.h"
#include "distributed/distributed_svd_backend.h"

#include <array>
#include <cstddef>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::distributed {

inline constexpr char kPersistentShardedRegroupBackend[] =
    "persistent-sharded-regroup-v1";

CollectiveReplicatedRegroupReceipt ExecutePersistentRegroupTransaction(
    DistributedBlockMps *state,
    const MaterializedColumnPartition &target_partition,
    const CollectiveReplicatedRegroupOptions &options,
    const DistributedSvdBackend &distributed_svd,
    const DistributedGemmBackend &distributed_gemm,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_PERSISTENT_REGROUP_TRANSACTION_H_

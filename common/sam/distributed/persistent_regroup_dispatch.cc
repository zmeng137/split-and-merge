#include "distributed/collective_replicated_regroup.h"

#include "distributed/persistent_regroup_transaction.h"

namespace sam::distributed {

CollectiveReplicatedRegroupReceipt ExecuteCollectiveRegroup(
    DistributedBlockMps *state,
    const MaterializedColumnPartition &target_partition,
    const CollectiveReplicatedRegroupOptions &options,
    const sam::local::LocalMathBackend &local_math,
    const DistributedSvdBackend *distributed_svd,
    const DistributedGemmBackend *distributed_gemm,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  if (transport.logical_size() == 1) {
    return ExecuteCollectiveReplicatedRegroup(
        state, target_partition, options, local_math, transport, ledger);
  }
  if (distributed_svd == nullptr || distributed_gemm == nullptr) {
    throw DistributedBackendUnavailable(
        "multi-rank persistent regroup requires SVD and GEMM backends");
  }
  return ExecutePersistentRegroupTransaction(
      state, target_partition, options, *distributed_svd, *distributed_gemm,
      transport, ledger, performance_profile);
}

}  // namespace sam::distributed

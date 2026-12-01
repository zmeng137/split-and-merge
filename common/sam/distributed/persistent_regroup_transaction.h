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

#ifdef SAM_PERSISTENT_REGROUP_TRANSACTION_TEST_HOOKS
namespace test_support {

enum class PersistentRegroupTransactionFaultPoint {
  kPreparation,
  kBeforeSplit,
  kAfterSplit,
  kBeforeMerge,
  kBeforeRelayout,
  kMetadata,
  kAfterPublicationPiece,
  kFinalReadiness,
};

using PersistentRegroupTransactionFaultProbe = void (*)(
    PersistentRegroupTransactionFaultPoint point,
    std::size_t operation_index);

/// Installs a thread-local rank-local fault probe for transaction rollback
/// tests. The callback is never retained outside the current thread.
void SetPersistentRegroupTransactionFaultProbe(
    PersistentRegroupTransactionFaultProbe probe) noexcept;

/// Returns the square PZGESVD tile selected for one split matrix.
std::array<std::size_t, 2> PersistentRegroupSvdTileForTest(
    const std::array<std::size_t, 2> &matrix,
    const std::array<std::size_t, 2> &grid);

}  // namespace test_support
#endif

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_PERSISTENT_REGROUP_TRANSACTION_H_

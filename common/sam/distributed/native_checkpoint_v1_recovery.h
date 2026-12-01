#ifndef SAM_DISTRIBUTED_NATIVE_CHECKPOINT_V1_RECOVERY_H_
#define SAM_DISTRIBUTED_NATIVE_CHECKPOINT_V1_RECOVERY_H_
#include "distributed/native_checkpoint_v1.h"
namespace sam::distributed {
// Each chunk has one reader/verifier; bounded routing reconstructs target-rank
// canonical shards. The caller binds normalization evidence to the verified
// header; a separate norm contraction is only needed without such authority.
// Returned header is native semantic metadata, not an encoded SAMDPC2 index;
// do not pass its empty logical_chunks/checksum domains to a SAMDPC2 serializer.
RecoveredDistributedCheckpointV2 RecoverNativeCheckpointV1(
    const std::filesystem::path& directory, const RecoveryPlacementPlan& target,
    CollectiveTransport& transport,
    const std::shared_ptr<local::MemoryLedger>& ledger,
    std::size_t maximum_metadata_bytes,
    sam::benchmark::PerformanceProfileRecorder* profile = nullptr,
    CheckpointRecoveryReadStatistics* statistics = nullptr);
}
#endif

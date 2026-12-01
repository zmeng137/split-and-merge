#ifndef SAM_DISTRIBUTED_COLLECTIVE_REPLICATED_REGROUP_H_
#define SAM_DISTRIBUTED_COLLECTIVE_REPLICATED_REGROUP_H_

#include "distributed/collective_transport.h"
#include "distributed/distributed_block_mps.h"
#include "distributed/dynamic_partition_program.h"
#include "local/local_math_backend.h"
#include "local/memory_budget.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::distributed {

class DistributedSvdBackend;
class DistributedGemmBackend;
class PersistentRegroupTaskExecutor;

inline constexpr char kCollectiveReplicatedRegroupBackend[] =
    "collective-replicated-regroup-v1";
inline constexpr char kCollectiveBlockDistributedRegroupBackend[] =
    "collective-block-distributed-regroup-v1";
inline constexpr char kBlockDistributedRegroupSvdBackend[] =
    "netlib-scalapack-pzgesvd";

/// Internal protocol selection; product code must choose identically on ranks.
enum class RegroupVectorTransferProtocol : std::uint8_t {
  kLegacySingleFrame = 0,
  kFixedTranscriptBatch = 1,
};

struct CollectiveReplicatedRegroupOptions final {
  std::size_t layer_ordinal;
  char pattern;
  double truncation_tolerance;
  std::size_t memory_bytes_per_rank;
  std::size_t transfer_tile_elements;
  RegroupVectorTransferProtocol vector_transfer_protocol =
      RegroupVectorTransferProtocol::kLegacySingleFrame;
  std::optional<std::size_t> chi_max = std::nullopt;
  /// Borrowed for the transaction; null preserves the existing execution path.
  PersistentRegroupTaskExecutor* task_executor = nullptr;
  bool fixed_rank = false;
};

/// Public, rank-identical evidence for one real regroup split SVD.
struct RegroupSvdEvidence final {
  std::size_t event_index;
  std::size_t full_rank;
  std::size_t retained_rank;
  double relative_discarded_weight;
  bool tolerance_satisfied;
  bool hit_rank_cap;
  double reconstruction_residual;
  double left_orthogonality_residual;
  double right_orthogonality_residual;
  std::uint64_t fingerprint;
  /// False when no separate distributed residual contraction was executed.
  /// The residual fields must not be published as measured diagnostics then.
  bool diagnostics_measured = true;
};

/// Describes whether the published byte value is a calculated stage peak or
/// the enforced total per-rank admission ceiling.
enum class RegroupPreflightUpperBoundKind {
  kPlannedConservativePeak,
  kHardTotalBudgetCeiling,
};

struct CollectiveReplicatedRegroupReceipt final {
  std::string backend_identity;
  std::uint64_t source_partition_fingerprint;
  std::uint64_t target_partition_fingerprint;
  std::size_t preflight_upper_bound_bytes;
  std::vector<RegroupSvdEvidence> svd_evidence;
  RegroupPreflightUpperBoundKind preflight_upper_bound_kind =
      RegroupPreflightUpperBoundKind::kPlannedConservativePeak;
};

/// Executes a bounded replicated local regroup and collectively installs the
/// re-sharded successor. State generation is preserved; partition generation
/// advances by one.
CollectiveReplicatedRegroupReceipt ExecuteCollectiveReplicatedRegroup(
    DistributedBlockMps *state,
    const MaterializedColumnPartition &target_partition,
    const CollectiveReplicatedRegroupOptions &options,
    const sam::local::LocalMathBackend &local_math,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger);

/// Selects the compatible single-rank reference or the multi-rank
/// block-distributed regroup backend. Multi-rank execution never silently
/// falls back to the replicated rank-0 implementation.
CollectiveReplicatedRegroupReceipt ExecuteCollectiveRegroup(
    DistributedBlockMps *state,
    const MaterializedColumnPartition &target_partition,
    const CollectiveReplicatedRegroupOptions &options,
    const sam::local::LocalMathBackend &local_math,
    const DistributedSvdBackend *distributed_svd,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger);

/// Product dispatch with an explicitly qualified distributed GEMM provider.
/// N=1 preserves the bounded local reference; N>1 uses only persistent shards.
CollectiveReplicatedRegroupReceipt ExecuteCollectiveRegroup(
    DistributedBlockMps *state,
    const MaterializedColumnPartition &target_partition,
    const CollectiveReplicatedRegroupOptions &options,
    const sam::local::LocalMathBackend &local_math,
    const DistributedSvdBackend *distributed_svd,
    const DistributedGemmBackend *distributed_gemm,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_COLLECTIVE_REPLICATED_REGROUP_H_

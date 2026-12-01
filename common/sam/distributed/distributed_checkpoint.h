#ifndef SAM_DISTRIBUTED_DISTRIBUTED_CHECKPOINT_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_CHECKPOINT_H_

#include "distributed/canonical_distributed_checkpoint.h"
#include "distributed/distributed_checkpoint_io.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <optional>
#include <string>
#include <vector>

namespace sam::distributed {

/// The rename happened, but directory durability could not be established.
class DistributedCheckpointDurabilityUncertain final
    : public std::runtime_error {
 public:
  DistributedCheckpointDurabilityUncertain(std::uint64_t request_identity,
                                           const char *message);
  std::uint64_t request_identity() const noexcept;

 private:
  std::uint64_t request_identity_;
};

struct RecoveryShardInput {
  std::size_t runtime_shard_id;
  std::size_t block_id;
  std::size_t owner_rank;
  std::vector<std::size_t> begin;
  std::vector<std::size_t> extent;
};

struct RecoveryPlacementPlanInput {
  std::size_t target_world_size;
  std::string target_process_group_id;
  std::uint64_t expected_partition_fingerprint;
  std::uint64_t expected_partition_generation;
  std::uint64_t expected_state_generation;
  std::string expected_source_circuit_fingerprint;
  std::vector<DistributedPartitionBlockInput> expected_ordered_blocks;
  std::size_t io_tile_bytes;
  std::vector<std::size_t> per_rank_resident_byte_limits;
  std::vector<RecoveryShardInput> shards;
};

/// Immutable syntactically validated target layout for checkpoint recovery.
class RecoveryPlacementPlan final {
 public:
  std::size_t target_world_size() const noexcept;
  const std::string &target_process_group_id() const noexcept;
  std::uint64_t expected_partition_fingerprint() const noexcept;
  std::uint64_t expected_partition_generation() const noexcept;
  std::uint64_t expected_state_generation() const noexcept;
  const std::string &expected_source_circuit_fingerprint() const noexcept;
  const std::vector<DistributedPartitionBlockInput> &expected_ordered_blocks()
      const noexcept;
  std::size_t io_tile_bytes() const noexcept;
  const std::vector<std::size_t> &per_rank_resident_byte_limits()
      const noexcept;
  const std::vector<RecoveryShardInput> &shards() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  RecoveryPlacementPlan(RecoveryPlacementPlanInput input,
                        std::uint64_t fingerprint);
  friend RecoveryPlacementPlan BuildRecoveryPlacementPlan(
      RecoveryPlacementPlanInput);

  RecoveryPlacementPlanInput input_;
  std::uint64_t fingerprint_;
};

RecoveryPlacementPlan BuildRecoveryPlacementPlan(
    RecoveryPlacementPlanInput input);

struct RecoveredDistributedCheckpoint {
  DistributedBlockMps state;
  std::optional<DurableGenerationAnchor> anchor;
  std::optional<DurableDiagnosticArtifact> diagnostic_artifact;
  CanonicalOccurrenceJournal journal;
  VerifiedDistributedNorm norm;
};

RecoveredDistributedCheckpoint RecoverDistributedCheckpoint(
    DistributedCheckpointIo &io, const RecoveryPlacementPlan &plan,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    bool require_formal_publication);

VerifiedDistributedCheckpoint PublishDistributedCheckpoint(
    const CommittedGenerationSnapshot &snapshot,
    const VerifiedDistributedNorm &norm,
    const CanonicalDistributedCheckpointPlan &plan,
    const CanonicalOccurrenceJournal &journal,
    DistributedPublicationClass publication_class,
    CollectiveTransport &transport, DistributedCheckpointIo &io,
    std::size_t readback_tile_bytes);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_CHECKPOINT_H_

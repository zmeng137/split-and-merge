#ifndef SAM_DISTRIBUTED_DISTRIBUTED_LAYER_PLAN_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_LAYER_PLAN_H_

#include "distributed/distributed_runner_contracts.h"
#include "local/fixed_partition_layer_schedule.h"

#include "json.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sam::distributed {

class DistributedLayerCompiler;

enum class DistributedLayerTaskKind : std::uint8_t {
  kWithinBlockOneSite = 0,
  kWithinBlockTwoSite = 1,
  kCrossBlockTwoSite = 2,
};

enum class CompiledOperationKind : std::uint8_t {
  kOneSite = 0,
  kWithinBlockTwoSite = 1,
  kCrossBlockTwoSite = 2,
  kSkippedIdentity = 3,
};

/// Immutable evidence for one executed operation or one exact skipped identity.
struct CompiledOperationReceipt final {
  CompiledOperationReceipt()=default;
  CompiledOperationReceipt(const CompiledOperationReceipt&);
  CompiledOperationReceipt(CompiledOperationReceipt&&) noexcept=default;
  CompiledOperationReceipt& operator=(const CompiledOperationReceipt&);
  CompiledOperationReceipt& operator=(CompiledOperationReceipt&&) noexcept;
  ~CompiledOperationReceipt() noexcept;
  std::string operation_id;
  CompiledOperationKind kind;
  std::vector<std::string> source_gate_ids;
  std::vector<std::size_t> ordered_sites;
  nlohmann::ordered_json matrix;
  std::string matrix_sha256;
  std::optional<std::size_t> wave_ordinal;
  std::optional<std::size_t> task_ordinal;
  std::string fusion_order;
  std::optional<std::string> skip_reason;
};

/// Exact result of the same compilation call that produced executable tasks.
struct CompiledLayerReceipt final {
  std::size_t layer_ordinal;
  std::string circuit_fingerprint;
  std::uint64_t plan_fingerprint;
  std::vector<CompiledOperationReceipt> operations;
};

inline constexpr char kCompiledLayerReceiptSchema[] =
    "sam.compiled_layer_receipt.v1";

nlohmann::ordered_json CompiledLayerReceiptToJson(
    const CompiledLayerReceipt &receipt);

/// One canonical authenticated task; waves refer to it only by ordinal.
class DistributedPlannedTask final {
 public:
  DistributedPlannedTask(const DistributedPlannedTask &) = default;
  DistributedPlannedTask &operator=(const DistributedPlannedTask &) = default;
  DistributedPlannedTask(DistributedPlannedTask &&) noexcept = default;
  DistributedPlannedTask &operator=(DistributedPlannedTask &&) noexcept =
      default;

  DistributedLayerTaskKind kind() const noexcept;
  std::size_t occurrence_ordinal() const noexcept;
  std::uint64_t source_generation() const noexcept;
  std::uint64_t gate_checksum() const noexcept;
  const std::vector<std::size_t> &touched_block_indices() const noexcept;
  const sam::local::FixedPartitionTask &authenticated_task() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  DistributedPlannedTask(
      DistributedLayerTaskKind kind, std::size_t occurrence_ordinal,
      std::uint64_t source_generation, std::uint64_t gate_checksum,
      std::vector<std::size_t> touched_block_indices,
      sam::local::FixedPartitionTask authenticated_task,
      std::uint64_t fingerprint);
  friend class DistributedLayerCompiler;

  DistributedLayerTaskKind kind_;
  std::size_t occurrence_ordinal_;
  std::uint64_t source_generation_;
  std::uint64_t gate_checksum_;
  std::vector<std::size_t> touched_block_indices_;
  sam::local::FixedPartitionTask authenticated_task_;
  std::uint64_t fingerprint_;
};

/// One deterministic wave containing canonical task ordinals only.
class DistributedExecutionWave final {
 public:
  DistributedExecutionWave(const DistributedExecutionWave &) = default;
  DistributedExecutionWave &operator=(const DistributedExecutionWave &) =
      default;
  DistributedExecutionWave(DistributedExecutionWave &&) noexcept = default;
  DistributedExecutionWave &operator=(DistributedExecutionWave &&) noexcept =
      default;

  std::size_t ordinal() const noexcept;
  const std::vector<std::size_t> &task_ordinals() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  DistributedExecutionWave(std::size_t ordinal,
                           std::vector<std::size_t> task_ordinals,
                           std::uint64_t fingerprint);
  friend class DistributedLayerCompiler;

  std::size_t ordinal_;
  std::vector<std::size_t> task_ordinals_;
  std::uint64_t fingerprint_;
};

/// Immutable rank-independent scientific layer plan.
class DistributedLayerPlan final {
 public:
  DistributedLayerPlan(const DistributedLayerPlan &) = default;
  DistributedLayerPlan &operator=(const DistributedLayerPlan &) = default;
  DistributedLayerPlan(DistributedLayerPlan &&) noexcept = default;
  DistributedLayerPlan &operator=(DistributedLayerPlan &&) noexcept = default;

  const std::string &circuit_fingerprint() const noexcept;
  std::size_t layer_ordinal() const noexcept;
  std::uint64_t source_generation() const noexcept;
  std::uint64_t partition_fingerprint() const noexcept;
  std::uint64_t fingerprint() const noexcept;
  const std::vector<DistributedExecutionWave> &waves() const noexcept;
  const runner::RetentionPolicy &retention_policy() const noexcept;
  const runner::NormSchedule &norm_schedule() const noexcept;
  std::size_t max_cross_block_occurrences() const noexcept;
  const CompiledLayerReceipt &compiled_receipt() const noexcept;
  std::size_t task_count() const noexcept;
  const DistributedPlannedTask &TaskInCanonicalOrder(
      std::size_t occurrence_ordinal) const;

 private:
  DistributedLayerPlan(
      std::string circuit_fingerprint, std::size_t layer_ordinal,
      std::uint64_t source_generation, std::uint64_t partition_fingerprint,
      std::vector<DistributedPlannedTask> canonical_tasks,
      std::vector<DistributedExecutionWave> waves,
      runner::RetentionPolicy retention_policy,
      runner::NormSchedule norm_schedule,
      std::size_t max_cross_block_occurrences, std::uint64_t fingerprint,
      CompiledLayerReceipt compiled_receipt);
  friend class DistributedLayerCompiler;

  std::string circuit_fingerprint_;
  std::size_t layer_ordinal_;
  std::uint64_t source_generation_;
  std::uint64_t partition_fingerprint_;
  std::vector<DistributedPlannedTask> canonical_tasks_;
  std::vector<DistributedExecutionWave> waves_;
  runner::RetentionPolicy retention_policy_;
  runner::NormSchedule norm_schedule_;
  std::size_t max_cross_block_occurrences_;
  std::uint64_t fingerprint_;
  CompiledLayerReceipt compiled_receipt_;
};

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_LAYER_PLAN_H_

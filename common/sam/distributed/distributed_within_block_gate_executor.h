#ifndef SAM_DISTRIBUTED_DISTRIBUTED_WITHIN_BLOCK_GATE_EXECUTOR_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_WITHIN_BLOCK_GATE_EXECUTOR_H_

#include "distributed/distributed_block_mps.h"
#include "distributed/distributed_layer_plan.h"
#include "distributed/distributed_tensor_ownership_index.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sam::benchmark {
class PerformanceProfileRecorder;
struct PerformanceProfileSnapshot;
}

namespace sam::platform {
class WorkerCpuRoleReservation;
}

namespace sam::distributed {

class CollectiveTransport;
class DistributedLayerSession;
class DistributedWithinBlockGateExecutionPlan;

/// Session-issued proof that one frozen layer wave may bind a later live
/// generation. Direct planner callers retain the original strict binding.
class DistributedLayerLiveGenerationBinding final {
 public:
  std::uint64_t state_generation() const noexcept;
  std::uint64_t layer_fingerprint() const noexcept;
  std::uint64_t wave_fingerprint() const noexcept;

 private:
  DistributedLayerLiveGenerationBinding(
      std::uint64_t state_generation, std::uint64_t layer_fingerprint,
      std::uint64_t wave_fingerprint) noexcept;
  friend class DistributedLayerSession;

  std::uint64_t state_generation_;
  std::uint64_t layer_fingerprint_;
  std::uint64_t wave_fingerprint_;
};

/// One immutable packed source-shard contribution to a bounded output panel.
///
/// The executor packs the selected source elements in output-major order.
/// `source_local_offset` and `staging_offset` are zero for this packed format.
struct DistributedWithinBlockSourceRoute {
  std::size_t panel_ordinal;
  std::size_t source_logical_rank;
  std::size_t destination_logical_rank;
  std::size_t source_shard_ordinal;
  std::size_t source_local_offset;
  std::size_t staging_offset;
  std::size_t element_count;
  std::uint64_t source_checksum;
  std::uint64_t destination_checksum;
  std::uint64_t fingerprint;
};

/// Complete logical memory authority for one rank during one wave.
struct DistributedWithinBlockRankMemory {
  std::size_t source_resident_bytes;
  std::size_t candidate_resident_bytes;
  std::size_t staging_workspace_bytes;
  std::size_t plan_control_bytes;
  std::size_t planning_workspace_bytes = 0;
  std::size_t execution_control_bytes;
  std::size_t transaction_control_bytes;
  std::size_t transcript_workspace_bytes;
  std::size_t request_workspace_bytes;
  std::size_t panel_slot_workspace_bytes;
  std::size_t safety_workspace_bytes;
  std::size_t complete_resident_bytes;
  std::size_t complete_workspace_bytes;
};

/// Bounded execution policy for one deterministic within-block wave.
struct DistributedWithinBlockGateOptions {
  std::size_t maximum_panel_elements;
  std::size_t panel_compute_workers;
  std::size_t fully_local_workers;
  std::size_t panel_slot_count;
  std::uint64_t event_id;
  /// Borrowed rank-local manual T1 authority. Caller storage must outlive this
  /// plan and all joined workers; it is not part of the common plan identity.
  const std::vector<std::size_t> *worker_cpu_reservation = nullptr;
  /// General role policy; runtime storage outlives this plan and its workers.
  const sam::platform::WorkerCpuRoleReservation *worker_cpu_roles = nullptr;
};

/// Immutable arithmetic/storage layout for one within-block panel.
enum class DistributedWithinBlockPanelLayout {
  kOutputMajor,
  kSpectatorMajorGroups,
  kSharedSpectatorGather,
  kSharedSpectatorScatter,
};

/// One bounded panel bound to a contiguous range of frozen source routes.
class DistributedWithinBlockPanel final {
 public:
  std::size_t ordinal() const noexcept;
  std::size_t task_ordinal() const noexcept;
  std::size_t destination_shard_ordinal() const noexcept;
  std::size_t destination_logical_rank() const noexcept;
  std::size_t output_local_offset() const noexcept;
  std::size_t output_element_count() const noexcept;
  std::size_t input_basis_count() const noexcept;
  std::size_t first_route_ordinal() const noexcept;
  std::size_t route_count() const noexcept;
  DistributedWithinBlockPanelLayout layout() const noexcept;
  std::size_t first_group_ordinal() const noexcept;
  std::size_t group_span_count() const noexcept;
  std::size_t active_group_count() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  DistributedWithinBlockPanel(
      std::size_t ordinal, std::size_t task_ordinal,
      std::size_t destination_shard_ordinal,
      std::size_t destination_logical_rank,
      std::size_t output_local_offset, std::size_t output_element_count,
      std::size_t input_basis_count, std::size_t first_route_ordinal,
      std::size_t route_count, DistributedWithinBlockPanelLayout layout,
      std::size_t first_group_ordinal, std::size_t group_span_count,
      std::size_t active_group_count, std::uint64_t fingerprint) noexcept;
  friend class DistributedWithinBlockGateExecutionPlan;
  friend class WithinBlockGatePlanner;
  friend DistributedWithinBlockGateExecutionPlan
  PlanDistributedWithinBlockGateWave(
      const DistributedBlockMps &, const DistributedLayerPlan &,
      const DistributedExecutionWave &,
      DistributedWithinBlockGateOptions,
      const DistributedLayerLiveGenerationBinding *, const CollectiveTransport *);

  std::size_t ordinal_;
  std::size_t task_ordinal_;
  std::size_t destination_shard_ordinal_;
  std::size_t destination_logical_rank_;
  std::size_t output_local_offset_;
  std::size_t output_element_count_;
  std::size_t input_basis_count_;
  std::size_t first_route_ordinal_;
  std::size_t route_count_;
  DistributedWithinBlockPanelLayout layout_;
  std::size_t first_group_ordinal_;
  std::size_t group_span_count_;
  std::size_t active_group_count_;
  std::uint64_t fingerprint_;
};

/// Immutable rank-independent panel schedule for one local-only layer wave.
class DistributedWithinBlockGateExecutionPlan final {
 public:
  DistributedWithinBlockGateExecutionPlan(
      const DistributedWithinBlockGateExecutionPlan &) = default;
  DistributedWithinBlockGateExecutionPlan &operator=(
      const DistributedWithinBlockGateExecutionPlan &) = default;
  DistributedWithinBlockGateExecutionPlan(
      DistributedWithinBlockGateExecutionPlan &&) noexcept = default;
  DistributedWithinBlockGateExecutionPlan &operator=(
      DistributedWithinBlockGateExecutionPlan &&) noexcept = default;

  std::uint64_t source_generation() const noexcept;
  std::uint64_t layer_fingerprint() const noexcept;
  std::uint64_t wave_fingerprint() const noexcept;
  std::uint64_t fingerprint() const noexcept;
  std::uint64_t event_id() const noexcept;
  std::size_t maximum_panel_elements() const noexcept;
  std::size_t panel_compute_workers() const noexcept;
  std::size_t fully_local_workers() const noexcept;
  std::size_t panel_slot_count() const noexcept;
  std::size_t task_count() const noexcept;
  std::size_t panel_count() const noexcept;
  const std::vector<std::size_t> &task_ordinals() const noexcept;
  const std::vector<std::size_t> &replaced_block_ids() const noexcept;
  const std::vector<DistributedWithinBlockPanel> &panels() const noexcept;
  const std::vector<DistributedWithinBlockSourceRoute> &routes()
      const noexcept;
  const std::vector<DistributedWithinBlockRankMemory> &rank_memory()
      const noexcept;

 private:
  friend class WithinBlockGatePlanner;
  DistributedWithinBlockGateExecutionPlan(
      std::uint64_t source_generation, std::uint64_t partition_fingerprint,
      std::uint64_t layer_fingerprint, std::uint64_t wave_fingerprint,
      std::uint64_t fingerprint, DistributedWithinBlockGateOptions options,
      std::shared_ptr<const DistributedTensorOwnershipIndex> ownership,
      std::vector<std::size_t> task_ordinals,
      std::vector<std::size_t> replaced_block_ids,
      std::vector<bool> task_is_fully_local,
      std::vector<DistributedWithinBlockPanel> panels,
      std::vector<DistributedWithinBlockSourceRoute> routes,
      std::vector<DistributedWithinBlockRankMemory> rank_memory,
      bool certified_native_window);
  friend DistributedWithinBlockGateExecutionPlan
  PlanDistributedWithinBlockGateWave(
      const DistributedBlockMps &, const DistributedLayerPlan &,
      const DistributedExecutionWave &,
      DistributedWithinBlockGateOptions,
      const DistributedLayerLiveGenerationBinding *, const CollectiveTransport *);
  friend void ExecuteAndCommitDistributedWithinBlockGateWave(
      DistributedBlockMps *, const DistributedLayerPlan &,
      const DistributedWithinBlockGateExecutionPlan &,
      CollectiveTransport &,
      const std::shared_ptr<sam::local::MemoryLedger> &,
      sam::benchmark::PerformanceProfileRecorder *);

  std::uint64_t source_generation_;
  std::uint64_t partition_fingerprint_;
  std::uint64_t layer_fingerprint_;
  std::uint64_t wave_fingerprint_;
  std::uint64_t fingerprint_;
  DistributedWithinBlockGateOptions options_;
  std::shared_ptr<const DistributedTensorOwnershipIndex> ownership_;
  std::vector<std::size_t> task_ordinals_;
  std::vector<std::size_t> replaced_block_ids_;
  std::vector<bool> task_is_fully_local_;
  std::vector<DistributedWithinBlockPanel> panels_;
  std::vector<DistributedWithinBlockSourceRoute> routes_;
  std::vector<DistributedWithinBlockRankMemory> rank_memory_;
  bool certified_native_window_;
};

/// Builds a deterministic plan without invoking MPI or numerical backends.
/// A transport certifies native request storage; it is not retained. Without
/// one, the legacy offline estimate must be revalidated before MPI execution.
DistributedWithinBlockGateExecutionPlan
PlanDistributedWithinBlockGateWave(
    const DistributedBlockMps &state, const DistributedLayerPlan &layer,
    const DistributedExecutionWave &wave,
    DistributedWithinBlockGateOptions options,
    const DistributedLayerLiveGenerationBinding *live_binding = nullptr,
    const CollectiveTransport *transport = nullptr);

/// Selects the largest power-of-two panel whose complete predicted rank peak
/// fits the common hard memory budget. A zero budget preserves `options`.
DistributedWithinBlockGateExecutionPlan
PlanMemoryBoundedDistributedWithinBlockGateWave(
    const DistributedBlockMps &state, const DistributedLayerPlan &layer,
    const DistributedExecutionWave &wave,
    DistributedWithinBlockGateOptions compatibility_options,
    std::size_t hard_memory_budget_bytes_per_rank,
    const DistributedLayerLiveGenerationBinding *live_binding = nullptr,
    const CollectiveTransport *transport = nullptr);

/// Executes one planned wave and commits all replaced blocks atomically.
void ExecuteAndCommitDistributedWithinBlockGateWave(
    DistributedBlockMps *state, const DistributedLayerPlan &layer,
    const DistributedWithinBlockGateExecutionPlan &plan,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile =
        nullptr);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_WITHIN_BLOCK_GATE_EXECUTOR_H_

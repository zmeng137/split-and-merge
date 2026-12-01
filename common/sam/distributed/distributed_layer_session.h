#ifndef SAM_DISTRIBUTED_DISTRIBUTED_LAYER_SESSION_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_LAYER_SESSION_H_

#include "distributed/adaptive_core_svd_orchestrator.h"
#include "distributed/distributed_layer_plan.h"
#include "distributed/distributed_runner_contracts.h"
#include "distributed/distributed_within_block_gate_executor.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace sam::platform { class MpiNativeContainedLayer; }

namespace sam::distributed {

class CollectiveTransport;
class DistributedLayerWaveTransaction;
class DistributedNativeStateTransaction;
class NativeResidentFlowExecutor;
class DistributedBlockMps;
class DistributedLazyPublishingOccurrenceExecutor;
struct DistributedLayerExecutorOptions;

/// A durable recovery source or a non-durable committed in-memory state.
struct DistributedLayerRecoveryAnchor {
  std::size_t completed_layer_count;
  std::uint64_t state_generation;
  std::uint64_t checkpoint_fingerprint;
  // Present only when no checkpoint was published for this exact source state.
  std::optional<std::uint64_t> memory_state_fingerprint = std::nullopt;
};

/// One canonical task result, independent of worker or MPI completion order.
struct DistributedLayerTaskDiagnostic {
  DistributedLayerTaskKind kind;
  std::size_t occurrence_ordinal;
  std::uint64_t source_generation;
  std::uint64_t successor_generation;
  std::uint64_t task_fingerprint;
  std::uint64_t occurrence_receipt_fingerprint;
  sam::resource::CoreSvdPlacement selected_placement;
  std::uint64_t selected_plan_fingerprint;
  std::uint64_t schedule_fingerprint;
  std::uint64_t retention_decision_fingerprint;
  std::size_t full_rank;
  std::size_t retained_rank;
  double relative_discarded_weight;
  bool tolerance_satisfied;
  bool hit_rank_cap;
  std::uint64_t resource_feedback_fingerprint;
  std::uint64_t telemetry_receipt_fingerprint;
  std::uint64_t operation_ordinal;
};

/// Move-only state machine for one immutable layer plan.
class DistributedLayerSession final : public AdaptiveOccurrenceObserver {
 public:
  DistributedLayerSession(DistributedLayerSession &&) noexcept = default;
  DistributedLayerSession &operator=(DistributedLayerSession &&) noexcept =
      default;
  DistributedLayerSession(const DistributedLayerSession &) = delete;
  DistributedLayerSession &operator=(const DistributedLayerSession &) =
      delete;

  runner::DistributedLayerSessionStatus status() const noexcept;
  const DistributedLayerRecoveryAnchor &source_anchor() const noexcept;
  std::size_t layer_ordinal() const noexcept;
  std::uint64_t layer_plan_fingerprint() const noexcept;
  std::size_t current_wave_ordinal() const noexcept;
  std::size_t completed_occurrence_prefix() const noexcept;
  bool numerical_payload_started() const noexcept;
  const std::vector<std::uint64_t> &committed_generations() const noexcept;
  const std::vector<DistributedLayerTaskDiagnostic> &diagnostics()
      const noexcept;

  const std::vector<std::uint64_t>& native_execution_receipts() const noexcept {
    return native_execution_receipts_;
  }
 private:
  // Only the native executor can attest executed kernels. All potentially
  // allocating completion work precedes the final formal transaction commit.
  struct PreparedNativeCompletion {
    PreparedNativeCompletion(DistributedLayerSession* session, std::size_t wave_count,
        std::uint64_t generation, std::vector<bool> flags,
        std::vector<std::uint64_t> commits, std::vector<std::uint64_t> execution,
        std::vector<DistributedLayerTaskDiagnostic> task_diagnostics)
        : owner(session), waves(wave_count), source_generation(generation),
          completed(std::move(flags)), generations(std::move(commits)),
          receipts(std::move(execution)), diagnostics(std::move(task_diagnostics)) {}
    PreparedNativeCompletion(PreparedNativeCompletion&&) noexcept = default;
    PreparedNativeCompletion& operator=(PreparedNativeCompletion&&) noexcept = default;
    PreparedNativeCompletion(const PreparedNativeCompletion&) = delete;
    PreparedNativeCompletion& operator=(const PreparedNativeCompletion&) = delete;
    DistributedLayerSession* owner;
    std::size_t waves;
    std::uint64_t source_generation;
    std::vector<bool> completed;
    std::vector<std::uint64_t> generations, receipts;
    std::vector<DistributedLayerTaskDiagnostic> diagnostics;
  };
  PreparedNativeCompletion PrepareNativeCompletion(const DistributedLayerPlan&,
      const DistributedBlockMps&, std::vector<std::uint64_t>,
      const DistributedLayerWaveTransaction&);
  PreparedNativeCompletion PrepareNativeCompletion(const DistributedLayerPlan&,
      const DistributedBlockMps&, std::vector<std::uint64_t>,
      const DistributedNativeStateTransaction&);
  PreparedNativeCompletion PrepareNativeCompletionIdentity(const DistributedLayerPlan&,
      const DistributedBlockMps&, std::vector<std::uint64_t>,
      std::uint64_t source_generation, std::uint64_t successor_generation,
      std::uint64_t transaction_fingerprint);
  friend class NativeResidentFlowExecutor;
  void CompleteNative(PreparedNativeCompletion&&) noexcept;
  friend class sam::platform::MpiNativeContainedLayer;
  DistributedLayerSession(DistributedLayerRecoveryAnchor anchor,
                          const DistributedLayerPlan &plan);
  std::uint64_t ExpectedWaveGeneration() const noexcept;
  bool CanBeginWave(const DistributedLayerPlan &plan,
                    const DistributedExecutionWave &wave,
                    const DistributedBlockMps &state) const noexcept;
  void BeginAgreedWave(const DistributedLayerPlan &plan,
                       const DistributedExecutionWave &wave,
                       const DistributedBlockMps &state) noexcept;
  DistributedLayerLiveGenerationBinding BindCurrentWave(
      const DistributedLayerPlan &plan,
      const DistributedExecutionWave &wave,
      const DistributedBlockMps &state) const;
  void NoteNumericalPayloadStarted() noexcept;
  void RecordWithinWave(const DistributedLayerPlan &plan,
                        const DistributedExecutionWave &wave,
                        std::uint64_t source_generation,
                        const DistributedBlockMps &state);
  void CompleteWave(const DistributedLayerPlan &plan,
                    const DistributedBlockMps &state);
  void MarkReplanRequired() noexcept;
  void MarkRecoveryRequired() noexcept;
  void MarkFailed() noexcept;
  bool OnNumericalPayloadStarted(
      std::uint64_t source_generation) noexcept override;
  void OnCommittedOccurrence(
      const AdaptiveOccurrenceCommitObservation &observation);
  friend DistributedLayerSession BeginDistributedLayerSession(
      DistributedLayerRecoveryAnchor, const DistributedLayerPlan &,
      const DistributedBlockMps &);
  friend void ExecuteDistributedLayer(
      DistributedBlockMps *, const DistributedLayerPlan &,
      DistributedLayerSession *,
      DistributedLazyPublishingOccurrenceExecutor &, CollectiveTransport &,
      const std::shared_ptr<sam::local::MemoryLedger> &,
      DistributedLayerExecutorOptions,
      sam::benchmark::PerformanceProfileRecorder *);

  DistributedLayerRecoveryAnchor source_anchor_;
  runner::DistributedLayerSessionStatus status_;
  std::size_t layer_ordinal_;
  std::uint64_t layer_plan_fingerprint_;
  std::uint64_t partition_fingerprint_;
  std::size_t current_wave_ordinal_;
  std::size_t completed_occurrence_prefix_;
  bool numerical_payload_started_;
  bool current_wave_payload_started_;
  bool current_wave_is_cross_;
  std::size_t current_task_ordinal_;
  std::uint64_t current_task_fingerprint_;
  std::uint64_t current_source_generation_;
  std::vector<bool> completed_occurrences_;
  std::vector<std::uint64_t> committed_generations_;
  std::vector<DistributedLayerTaskDiagnostic> diagnostics_;
  std::vector<std::uint64_t> native_execution_receipts_;
};

/// Validates and binds one frozen plan to its durable recovery anchor.
DistributedLayerSession BeginDistributedLayerSession(
    DistributedLayerRecoveryAnchor anchor, const DistributedLayerPlan &plan,
    const DistributedBlockMps &state);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_LAYER_SESSION_H_

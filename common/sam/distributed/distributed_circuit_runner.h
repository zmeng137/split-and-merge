#ifndef SAM_DISTRIBUTED_DISTRIBUTED_CIRCUIT_RUNNER_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_CIRCUIT_RUNNER_H_

#include "contracts/circuit_ir.h"
#include "distributed/mps_output_policy.h"
#include "distributed/layer_scalar_record.h"
#include "distributed/canonical_distributed_checkpoint_v2.h"
#include "distributed/collective_replicated_regroup.h"
#include "distributed/distributed_checkpoint_v2.h"
#include "distributed/distributed_final_normalization.h"
#include "distributed/distributed_layer_compiler.h"
#include "distributed/distributed_layer_executor.h"
#include "distributed/distributed_product_state_bootstrap.h"
#include "distributed/native_checkpoint_v1.h"
#include "distributed/distributed_runner_contracts.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <variant>
#include <vector>
#include <functional>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::distributed {
class NativeResidentFlowExecutor;
// Called collectively on the MPI control thread. Consumers must agree local
// preparation failures before entering their first numerical collective.
using DistributedFinalStateConsumer = std::function<void(
    const CommittedGenerationSnapshot&,
    const CanonicalDistributedCheckpointV2Header&,
    const std::vector<CompiledLayerReceipt>&, CollectiveTransport&,
    const std::shared_ptr<sam::local::MemoryLedger>&)>;

class CollectiveTransport;
class DistributedCheckpointIo;
class DistributedLazyPublishingOccurrenceExecutor;
class FixedPartitionBackendFactory;
class RecoveryPlacementPlan;

enum class DistributedRunObservationPhase {
  kLayerPublished,
  kFinalNormalized,
  kFinalPublished,
  kLayerComputed,
};

/// Immutable, rank-local diagnostics emitted only after a phase completed.
/// No state, session, backend or transport handle crosses this interface.
struct DistributedRunObservation final {
  DistributedRunObservationPhase phase;
  std::size_t completed_layer_count;
  std::uint64_t state_generation;
  std::uint64_t layer_plan_fingerprint;
  std::size_t local_core_occurrences;
  std::size_t distributed_core_occurrences;
  std::size_t ledger_resident_bytes;
  std::size_t ledger_workspace_bytes;
  std::uint64_t layer_compute_nanoseconds = 0;
  std::uint64_t checkpoint_publish_nanoseconds = 0;
  std::uint64_t local_total_before_gate_nanoseconds = 0;
  std::uint64_t runtime_fingerprint = 0;
};

/// Read-only post-phase observer. Implementations must not throw or perform
/// collectives; the runner never consults observer output.
class DistributedRunObserver {
 public:
  virtual ~DistributedRunObserver() = default;
  virtual void OnCompletedPhase(
      const DistributedRunObservation &observation) noexcept = 0;
};

/// Authoritative post-publication validation boundary. Implementations must
/// not throw or call MPI. The runner collectively agrees each boolean result
/// before any rank may enter the next layer.
class DistributedRunGate {
 public:
  virtual ~DistributedRunGate() = default;
  virtual std::uint64_t configuration_fingerprint() const noexcept = 0;
  virtual bool PublishReady(
      const DistributedRunObservation &observation) noexcept = 0;
  virtual bool WaitForRelease(
      const DistributedRunObservation &observation) noexcept = 0;
};

/** @brief Optional scalar-only observer; invoked by the MPI control thread.
 * The observer must retain no MPS/journal pointers and call no MPI. Prepare
 * allocates all output storage. Failures are agreed at existing runner gates.
 */
class DistributedRunScalarObserver {
 public:
  virtual ~DistributedRunScalarObserver() = default;
  virtual bool Prepare(std::size_t layers, std::size_t truncations) noexcept = 0;
  virtual bool OnCompletedLayer(const LayerScalarRecord& record,
      const TruncationJournalRecord* events, std::size_t count) noexcept = 0;
  virtual bool healthy() const noexcept = 0;
  virtual bool Finish() noexcept = 0;
};

/// Generation-zero product-state source for one complete circuit run.
struct DistributedBootstrapRunSource final {
  DistributedPartitionIdentityInput partition;
  DistributedProductStateBootstrapPlan bootstrap;
};

/// Existing SAMDPC2 source and the explicit target placement for resumption.
struct DistributedResumeRunSource final {
  DistributedCheckpointIo *checkpoint_io;
  const RecoveryPlacementPlan *placement;
};

using DistributedRunSource =
    std::variant<DistributedBootstrapRunSource, DistributedResumeRunSource>;

/// Supplies one immutable, no-replace publication target per completed layer.
class DistributedRunCheckpointTargets {
 public:
  virtual ~DistributedRunCheckpointTargets() = default;
  virtual DistributedCheckpointIo &ForCompletedLayer(
      std::size_t completed_layer_count) = 0;
};

/// Separates Stage 4 provider assembly from Stage 5 orchestration.
class DistributedRunOccurrenceExecutorFactory {
 public:
  virtual ~DistributedRunOccurrenceExecutorFactory() = default;
  virtual std::unique_ptr<DistributedLazyPublishingOccurrenceExecutor> Build(
      FixedPartitionBackendFactory &backends, CollectiveTransport &transport,
      const std::shared_ptr<sam::local::MemoryLedger> &ledger,
      sam::benchmark::PerformanceProfileRecorder *performance_profile =
          nullptr) = 0;
};

/// Caller-owned immutable policy and runtime bindings for one run.
struct DistributedRunOptions final {
  DistributedRunSource source;
  runner::RetentionPolicy retention_policy;
  runner::NormSchedule norm_schedule;
  DistributedLayerCompilerContext compiler_context;
  DistributedLayerExecutorOptions layer_executor_options;
  DistributedFinalNormalizationOptions final_normalization_options;
  DistributedRunOccurrenceExecutorFactory *occurrence_executor_factory;
  DistributedRunCheckpointTargets *layer_checkpoint_targets;
  std::shared_ptr<sam::local::MemoryLedger> ledger;
  std::uint64_t runner_configuration_fingerprint;
  std::uint64_t runtime_fingerprint;
  std::uint64_t native_offset_max;
  std::size_t readback_tile_bytes;
  DistributedRunObserver *observer = nullptr;
  const CircuitLoweringLineage *lowering_lineage = nullptr;
  const DynamicPartitionSchedule *dynamic_partition_schedule = nullptr;
  std::size_t regroup_memory_bytes_per_rank = 0;
  std::size_t regroup_transfer_tile_elements = 0;
  sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr;
  DistributedRunGate *gate = nullptr;
  PersistentRegroupTaskExecutor* regroup_task_executor = nullptr;
  MpsOutputPolicy mps_output = MpsOutputPolicy::kFull;
  std::size_t mps_every_layers = 0;
  // Enabled is collective; the observer itself may exist on rank zero only.
  bool scalar_output_enabled = false;
  DistributedRunScalarObserver* scalar_observer = nullptr;
  std::shared_ptr<NativeResidentFlowExecutor> native_resident_flow = nullptr;
  std::filesystem::path native_final_checkpoint_directory{};
  NativeCheckpointV1Options native_checkpoint_options{};
  DistributedFinalStateConsumer final_state_consumer{};
};

/// Move-only final state plus every durable publication receipt.
class DistributedRunResult final {
 public:
  DistributedRunResult(DistributedRunResult &&) noexcept = default;
  DistributedRunResult &operator=(DistributedRunResult &&) noexcept = default;
  DistributedRunResult(const DistributedRunResult &) = delete;
  DistributedRunResult &operator=(const DistributedRunResult &) = delete;

  const DistributedBlockMps &state() const noexcept;
  DistributedBlockMps ReleaseState() && noexcept;
  std::size_t completed_layer_count() const noexcept;
  const std::vector<VerifiedDistributedCheckpointV2Receipt> &layer_receipts()
      const noexcept;
  const VerifiedDistributedCheckpointV2Receipt &final_receipt() const noexcept;
  const std::optional<NativeCheckpointV1Receipt>& native_final_receipt() const noexcept {
    return native_final_receipt_;
  }
  const std::vector<TruncationJournalRecord> &truncation_journal()
      const noexcept;
  const NormEvidence &norm_evidence() const noexcept;
  const NormalizationRecord &normalization() const noexcept;
  const ToleranceWarningAnchor &warning_anchor() const noexcept;
  const std::vector<CompiledLayerReceipt> &compiled_layer_receipts()
      const noexcept;
  const std::vector<CollectiveReplicatedRegroupReceipt> &regroup_receipts()
      const noexcept;

 private:
  DistributedRunResult(
      DistributedBlockMps state, std::size_t completed_layer_count,
      std::vector<VerifiedDistributedCheckpointV2Receipt> layer_receipts,
      VerifiedDistributedCheckpointV2Receipt final_receipt,
      std::vector<TruncationJournalRecord> truncation_journal,
      NormEvidence norm_evidence, NormalizationRecord normalization,
      ToleranceWarningAnchor warning_anchor,
      std::vector<CompiledLayerReceipt> compiled_layer_receipts,
      std::vector<CollectiveReplicatedRegroupReceipt>
          regroup_receipts,
      std::optional<NativeCheckpointV1Receipt> native_final_receipt) noexcept;
  friend DistributedRunResult RunDistributedCircuit(
      const CircuitIR &, const DistributedRunOptions &,
      FixedPartitionBackendFactory &, CollectiveTransport &,
      DistributedCheckpointIo &);

  DistributedBlockMps state_;
  std::size_t completed_layer_count_;
  std::vector<VerifiedDistributedCheckpointV2Receipt> layer_receipts_;
  VerifiedDistributedCheckpointV2Receipt final_receipt_;
  std::optional<NativeCheckpointV1Receipt> native_final_receipt_;
  std::vector<TruncationJournalRecord> truncation_journal_;
  NormEvidence norm_evidence_;
  NormalizationRecord normalization_;
  ToleranceWarningAnchor warning_anchor_;
  std::vector<CompiledLayerReceipt> compiled_layer_receipts_;
  std::vector<CollectiveReplicatedRegroupReceipt> regroup_receipts_;
};

/// Executes a run with optional intermediate and mandatory normalized final
/// final checkpoint. Circuit JSON parsing is deliberately outside this API.
DistributedRunResult RunDistributedCircuit(
    const CircuitIR &circuit, const DistributedRunOptions &options,
    FixedPartitionBackendFactory &backends, CollectiveTransport &transport,
    DistributedCheckpointIo &checkpoint_io);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_CIRCUIT_RUNNER_H_

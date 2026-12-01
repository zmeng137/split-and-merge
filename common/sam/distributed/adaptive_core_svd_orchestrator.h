#ifndef SAM_DISTRIBUTED_ADAPTIVE_CORE_SVD_ORCHESTRATOR_H_
#define SAM_DISTRIBUTED_ADAPTIVE_CORE_SVD_ORCHESTRATOR_H_

#include "distributed/collective_transport.h"
#include "distributed/distributed_publication.h"
#include "distributed/execution_layout.h"
#include "distributed/fixed_partition_backend_factory.h"
#include "distributed/fixed_partition_execution_schedule.h"
#include "distributed/process_group_placement.h"
#include "distributed/process_peak_memory_telemetry.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"
#include "local/truncation_policy.h"
#include "resource/adaptive_core_svd_policy.h"
#include "resource/core_svd_backend_registry.h"
#include "resource/cross_block_factorization_shape.h"
#include "resource/factorization_mapping_estimator.h"
#include "resource/resource_inventory.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sam::distributed {

class AdaptiveDistributedOccurrenceExecutor;
class RuntimeCapabilitySnapshot;
struct RuntimeCapabilitySnapshotInput;

/// Diagnostic summary of executable placement families in one snapshot.
enum class RuntimeExecutionMode {
  kSingleProcessLocalCapable,
  kDistributedAllocationCapable,
};

/// One canonical registry/factory binding copied into a capability snapshot.
class RuntimeCapabilityRecord final {
 public:
  RuntimeCapabilityRecord(const RuntimeCapabilityRecord &) = default;
  RuntimeCapabilityRecord &operator=(const RuntimeCapabilityRecord &) =
      default;
  RuntimeCapabilityRecord(RuntimeCapabilityRecord &&) = delete;
  RuntimeCapabilityRecord &operator=(RuntimeCapabilityRecord &&) = delete;

  const std::string &mapping_id() const noexcept;
  const std::string &layout_version() const noexcept;
  const std::string &backend_id() const noexcept;
  const std::string &factory_identity() const noexcept;
  sam::resource::CoreSvdPlacement placement() const noexcept;
  sam::resource::CoreSvdBackendReadiness readiness() const noexcept;
  bool executable() const noexcept;
  std::uint64_t provider_kind() const noexcept;
  const std::string &provider_version() const noexcept;
  const std::string &build_manifest() const noexcept;
  const std::string &validation_manifest() const noexcept;
  std::size_t complex128_bytes() const noexcept;
  std::size_t complex128_alignment() const noexcept;
  const std::string &integer_abi() const noexcept;
  bool supports_thin_svd() const noexcept;
  bool supports_block_cyclic() const noexcept;
  bool supports_exact_workspace() const noexcept;

 private:
  RuntimeCapabilityRecord(
      std::string mapping_id, std::string layout_version,
      std::string backend_id, std::string factory_identity,
      sam::resource::CoreSvdPlacement placement,
      sam::resource::CoreSvdBackendReadiness readiness, bool executable,
      std::uint64_t provider_kind,
      std::string provider_version, std::string build_manifest,
      std::string validation_manifest, std::size_t complex128_bytes,
      std::size_t complex128_alignment, std::string integer_abi,
      bool supports_thin_svd, bool supports_block_cyclic,
      bool supports_exact_workspace);
  friend class RuntimeCapabilitySnapshot;
  friend RuntimeCapabilitySnapshot BuildRuntimeCapabilitySnapshot(
      RuntimeCapabilitySnapshotInput input);

  std::string mapping_id_;
  std::string layout_version_;
  std::string backend_id_;
  std::string factory_identity_;
  sam::resource::CoreSvdPlacement placement_;
  sam::resource::CoreSvdBackendReadiness readiness_;
  bool executable_;
  std::uint64_t provider_kind_;
  std::string provider_version_;
  std::string build_manifest_;
  std::string validation_manifest_;
  std::size_t complex128_bytes_;
  std::size_t complex128_alignment_;
  std::string integer_abi_;
  bool supports_thin_svd_;
  bool supports_block_cyclic_;
  bool supports_exact_workspace_;
};

/// Caller-owned references used only while constructing an owning snapshot.
struct RuntimeCapabilitySnapshotInput {
  std::string schema_version;
  const sam::resource::ResourceInventory *inventory;
  const sam::resource::ExclusiveRankQuota *quota;
  const sam::resource::ResourceEnvelope *resources;
  const sam::resource::CertifiedMappingTable *mapping_table;
  const sam::resource::CoreSvdBackendRegistry *registry;
  const FixedPartitionBackendFactory *backends;
  const ProcessGroupPlacement *placement;
  const sam::resource::AdaptiveCoreSvdPolicyConfig *policy;
  ProcessPeakMemorySample telemetry_identity;
  std::uint64_t process_group_fingerprint;
};

/// Immutable value-only cross-validation result for one runtime allocation.
class RuntimeCapabilitySnapshot final {
 public:
  RuntimeCapabilitySnapshot(const RuntimeCapabilitySnapshot &) = default;
  RuntimeCapabilitySnapshot &operator=(const RuntimeCapabilitySnapshot &) =
      default;
  RuntimeCapabilitySnapshot(RuntimeCapabilitySnapshot &&) = delete;
  RuntimeCapabilitySnapshot &operator=(RuntimeCapabilitySnapshot &&) = delete;

  const std::string &schema_version() const noexcept;
  const std::string &inventory_version() const noexcept;
  std::uint64_t inventory_fingerprint() const noexcept;
  const std::string &allocation_version() const noexcept;
  std::uint64_t quota_fingerprint() const noexcept;
  const std::string &mapping_table_version() const noexcept;
  std::uint64_t mapping_table_fingerprint() const noexcept;
  const std::string &registry_version() const noexcept;
  const std::string &policy_version() const noexcept;
  const std::string &process_group_id() const noexcept;
  std::uint64_t process_group_fingerprint() const noexcept;
  std::size_t logical_world_size() const noexcept;
  RuntimeExecutionMode mode() const noexcept;
  const std::string &telemetry_adapter_id() const noexcept;
  sam::resource::AdaptiveMemoryTelemetryScope telemetry_scope() const noexcept;
  bool telemetry_available() const noexcept;
  const std::vector<RuntimeCapabilityRecord> &capabilities() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  RuntimeCapabilitySnapshot(
      std::string schema_version, std::string inventory_version,
      std::uint64_t inventory_fingerprint, std::string allocation_version,
      std::uint64_t quota_fingerprint,
      std::string mapping_table_version,
      std::uint64_t mapping_table_fingerprint, std::string registry_version,
      std::string policy_version, std::string process_group_id,
      std::uint64_t process_group_fingerprint,
      std::size_t logical_world_size, RuntimeExecutionMode mode,
      std::string telemetry_adapter_id,
      sam::resource::AdaptiveMemoryTelemetryScope telemetry_scope,
      bool telemetry_available,
      std::vector<RuntimeCapabilityRecord> capabilities,
      std::uint64_t fingerprint);
  friend RuntimeCapabilitySnapshot BuildRuntimeCapabilitySnapshot(
      RuntimeCapabilitySnapshotInput input);

  std::string schema_version_;
  std::string inventory_version_;
  std::uint64_t inventory_fingerprint_;
  std::string allocation_version_;
  std::uint64_t quota_fingerprint_;
  std::string mapping_table_version_;
  std::uint64_t mapping_table_fingerprint_;
  std::string registry_version_;
  std::string policy_version_;
  std::string process_group_id_;
  std::uint64_t process_group_fingerprint_;
  std::size_t logical_world_size_;
  RuntimeExecutionMode mode_;
  std::string telemetry_adapter_id_;
  sam::resource::AdaptiveMemoryTelemetryScope telemetry_scope_;
  bool telemetry_available_;
  std::vector<RuntimeCapabilityRecord> capabilities_;
  std::uint64_t fingerprint_;
};

/// Validates all caller-owned inputs and copies only canonical values.
RuntimeCapabilitySnapshot BuildRuntimeCapabilitySnapshot(
    RuntimeCapabilitySnapshotInput input);

/// Move-only state for one adaptive execution run.
class AdaptiveCoreSvdExecutionSession final {
 public:
  AdaptiveCoreSvdExecutionSession(AdaptiveCoreSvdExecutionSession &&) noexcept =
      default;
  AdaptiveCoreSvdExecutionSession &operator=(
      AdaptiveCoreSvdExecutionSession &&) noexcept = default;
  AdaptiveCoreSvdExecutionSession(const AdaptiveCoreSvdExecutionSession &) =
      delete;
  AdaptiveCoreSvdExecutionSession &operator=(
      const AdaptiveCoreSvdExecutionSession &) = delete;

  std::uint64_t snapshot_fingerprint() const noexcept;
  const sam::resource::AdaptiveCoreSvdFeedbackState &feedback() const noexcept;
  std::uint64_t operation_ordinal() const noexcept;
  std::uint64_t feedback_revision_fingerprint() const noexcept;

 private:
  AdaptiveCoreSvdExecutionSession(
      std::uint64_t snapshot_fingerprint,
      sam::resource::AdaptiveCoreSvdFeedbackState feedback,
      std::uint64_t operation_ordinal,
      std::uint64_t feedback_revision_fingerprint);
  friend AdaptiveCoreSvdExecutionSession
  BeginAdaptiveCoreSvdExecutionSession(
      const RuntimeCapabilitySnapshot &snapshot);
  friend class AdaptiveDistributedOccurrenceExecutor;

  std::uint64_t snapshot_fingerprint_;
  sam::resource::AdaptiveCoreSvdFeedbackState feedback_;
  std::uint64_t operation_ordinal_;
  std::uint64_t feedback_revision_fingerprint_;
};

/// Starts an independent session with empty feedback and ordinal one.
AdaptiveCoreSvdExecutionSession BeginAdaptiveCoreSvdExecutionSession(
    const RuntimeCapabilitySnapshot &snapshot);

/// Owning value encoded into the fixed-width pre-execution rank record.
class AdaptiveCoreSvdRankMetadata final {
 public:
  AdaptiveCoreSvdRankMetadata(const AdaptiveCoreSvdRankMetadata &) = default;
  AdaptiveCoreSvdRankMetadata &operator=(const AdaptiveCoreSvdRankMetadata &) =
      default;

  std::uint64_t state_fingerprint() const noexcept;
  std::uint64_t task_fingerprint() const noexcept;
  std::uint64_t state_generation() const noexcept;
  std::uint64_t partition_fingerprint() const noexcept;
  std::uint64_t candidate_set_fingerprint() const noexcept;
  sam::resource::CoreSvdPlacement selected_placement() const noexcept;
  const std::string &selected_backend_id() const noexcept;
  std::uint64_t selected_candidate_index() const noexcept;
  sam::resource::AdaptiveCoreSvdSelectionReason selection_reason()
      const noexcept;
  std::uint64_t selected_plan_fingerprint() const noexcept;
  std::uint64_t schedule_fingerprint() const noexcept;
  std::uint64_t feedback_revision_fingerprint() const noexcept;
  std::uint64_t operation_ordinal() const noexcept;

 private:
  AdaptiveCoreSvdRankMetadata(
      std::uint64_t state_fingerprint, std::uint64_t task_fingerprint,
      std::uint64_t state_generation,
      std::uint64_t partition_fingerprint,
      std::uint64_t candidate_set_fingerprint,
      sam::resource::CoreSvdPlacement selected_placement,
      std::string selected_backend_id,
      std::uint64_t selected_candidate_index,
      sam::resource::AdaptiveCoreSvdSelectionReason selection_reason,
      std::uint64_t selected_plan_fingerprint,
      std::uint64_t schedule_fingerprint,
      std::uint64_t feedback_revision_fingerprint,
      std::uint64_t operation_ordinal);
  friend AdaptiveCoreSvdRankMetadata BuildAdaptiveCoreSvdRankMetadata(
      std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
      std::uint64_t,
      sam::resource::CoreSvdPlacement, std::string, std::uint64_t,
      sam::resource::AdaptiveCoreSvdSelectionReason, std::uint64_t,
      std::uint64_t, std::uint64_t, std::uint64_t);
  friend void AgreeAdaptiveCoreSvdRankMetadata(
      const RuntimeCapabilitySnapshot &, const AdaptiveCoreSvdRankMetadata &,
      CollectiveTransport &);

  std::uint64_t state_fingerprint_;
  std::uint64_t task_fingerprint_;
  std::uint64_t state_generation_;
  std::uint64_t partition_fingerprint_;
  std::uint64_t candidate_set_fingerprint_;
  sam::resource::CoreSvdPlacement selected_placement_;
  std::string selected_backend_id_;
  std::uint64_t selected_candidate_index_;
  sam::resource::AdaptiveCoreSvdSelectionReason selection_reason_;
  std::uint64_t selected_plan_fingerprint_;
  std::uint64_t schedule_fingerprint_;
  std::uint64_t feedback_revision_fingerprint_;
  std::uint64_t operation_ordinal_;
};

AdaptiveCoreSvdRankMetadata BuildAdaptiveCoreSvdRankMetadata(
    std::uint64_t state_fingerprint, std::uint64_t task_fingerprint,
    std::uint64_t state_generation,
    std::uint64_t partition_fingerprint,
    std::uint64_t candidate_set_fingerprint,
    sam::resource::CoreSvdPlacement selected_placement,
    std::string selected_backend_id,
    std::uint64_t selected_candidate_index,
    sam::resource::AdaptiveCoreSvdSelectionReason selection_reason,
    std::uint64_t selected_plan_fingerprint,
    std::uint64_t schedule_fingerprint,
    std::uint64_t feedback_revision_fingerprint,
    std::uint64_t operation_ordinal);

/// Requires exact equality of every pre-execution rank metadata word.
void AgreeAdaptiveCoreSvdRankMetadata(
    const RuntimeCapabilitySnapshot &snapshot,
    const AdaptiveCoreSvdRankMetadata &metadata,
    CollectiveTransport &transport);

/// Aggregates one process-peak sample without selecting an authority rank.
ProcessPeakMemorySample AggregateAdaptiveCoreSvdProcessPeakMemory(
    const RuntimeCapabilitySnapshot &snapshot, std::uint64_t state_generation,
    std::uint64_t task_fingerprint, std::uint64_t operation_ordinal,
    const ProcessPeakMemorySample &local_sample,
    CollectiveTransport &transport);

/// Borrowed logical values copied into one move-only occurrence input.
struct AdaptiveOccurrencePlanInputSource {
  std::string schedule_version;
  std::uint64_t partition_fingerprint;
  std::size_t local_root_logical_rank;
  std::size_t maximum_chunk_elements;
  std::size_t left_target_local_position;
  std::size_t right_target_local_position;
  std::uint64_t reserved_local_core_gather_event_id;
  FixedPartitionScheduleEvents common_events;
  const sam::resource::CrossBlockFactorizationShape *shape;
  const GateLayout *left_gate_layout;
  const GateLayout *right_gate_layout;
  const FactorizationLayout *left_factorization_layout;
  const FactorizationLayout *right_factorization_layout;
  const FactorizationLayout *core_layout;
  const GateLayout *left_successor_layout;
  const GateLayout *right_successor_layout;
  std::vector<double> middle_lambda;
  std::optional<sam::local::TruncationConfig> truncation;
  /// Compatibility hint only; Stage 3C publication owns executable memory.
  std::size_t publication_reserve_bytes;
  DistributedPublicationClass publication_class;
};

/// Owning logical occurrence description; it contains no route or prebuilt plan.
class AdaptiveOccurrencePlanInput final {
 public:
  AdaptiveOccurrencePlanInput(AdaptiveOccurrencePlanInput &&) noexcept;
  AdaptiveOccurrencePlanInput &operator=(
      AdaptiveOccurrencePlanInput &&) noexcept;
  AdaptiveOccurrencePlanInput(const AdaptiveOccurrencePlanInput &) = delete;
  AdaptiveOccurrencePlanInput &operator=(
      const AdaptiveOccurrencePlanInput &) = delete;
  ~AdaptiveOccurrencePlanInput();

  const std::string &schedule_version() const noexcept;
  std::uint64_t partition_fingerprint() const noexcept;
  std::size_t local_root_logical_rank() const noexcept;
  std::size_t maximum_chunk_elements() const noexcept;
  std::size_t left_target_local_position() const noexcept;
  std::size_t right_target_local_position() const noexcept;
  std::uint64_t reserved_local_core_gather_event_id() const noexcept;
  const FixedPartitionScheduleEvents &common_events() const noexcept;
  const sam::resource::CrossBlockFactorizationShape &shape() const noexcept;
  const GateLayout &left_gate_layout() const noexcept;
  const GateLayout &right_gate_layout() const noexcept;
  const FactorizationLayout &left_factorization_layout() const noexcept;
  const FactorizationLayout &right_factorization_layout() const noexcept;
  const FactorizationLayout &core_layout() const noexcept;
  const GateLayout &left_successor_layout() const noexcept;
  const GateLayout &right_successor_layout() const noexcept;
  /// Materializes the immutable left successor prototype for an exact bond k.
  GateLayout BuildLeftSuccessorLayout(std::size_t retained_rank) const;
  /// Materializes the immutable right successor prototype for an exact bond k.
  GateLayout BuildRightSuccessorLayout(std::size_t retained_rank) const;
  const std::vector<double> &middle_lambda() const noexcept;
  const std::optional<sam::local::TruncationConfig> &truncation()
      const noexcept;
  /// Returns the caller's compatibility hint; Task 7 does not reserve it.
  std::size_t publication_reserve_bytes() const noexcept;
  DistributedPublicationClass publication_class() const noexcept;

 private:
  class Impl;
  explicit AdaptiveOccurrencePlanInput(std::unique_ptr<Impl> impl);
  friend AdaptiveOccurrencePlanInput BuildAdaptiveOccurrencePlanInput(
      AdaptiveOccurrencePlanInputSource);
  std::unique_ptr<Impl> impl_;
};

AdaptiveOccurrencePlanInput BuildAdaptiveOccurrencePlanInput(
    AdaptiveOccurrencePlanInputSource source);

/// Synchronous seam for rebuilding one occurrence's logical input.
///
/// Build must be rank-local: it must not enter MPI, a backend collective, or
/// otherwise require another rank to make progress.  The executor closes this
/// preparation phase collectively, agrees the complete input fingerprint, and
/// only then permits backend planning collectives.
class AdaptiveOccurrencePlanProvider {
 public:
  virtual ~AdaptiveOccurrencePlanProvider() = default;
  virtual AdaptiveOccurrencePlanInput Build(
      const sam::local::CrossBlockGateTask &task,
      const DistributedBlockMps &state) = 0;
};

enum class AdaptiveOccurrenceTraceStep {
  kProviderInput,
  kPlanner,
  kPlacementSelection,
  kSchedules,
  kAdaptiveSelection,
  kExactBinding,
  kRankAgreement,
  kLeftRedistribution,
  kLeftOrthogonalization,
  kRightRedistribution,
  kRightOrthogonalization,
  kCoreConstruction,
  kSelectedSvd,
  kRetention,
  kBackTransform,
  kReverseRedistribution,
  kSuccessorCandidate,
  kFinalAgreement,
  kCommit,
  kTelemetry,
  kFeedback,
};

enum class AdaptiveOccurrenceMemoryPhase {
  kRedistribution,
  kOrthogonalization,
  kCoreConstruction,
  kSvd,
  kRetentionBackTransform,
  kReverseRedistributionCandidate,
};

struct AdaptiveOccurrenceMemoryPhaseRecord {
  sam::resource::CoreSvdPlacement placement;
  AdaptiveOccurrenceMemoryPhase phase;
  sam::resource::AdaptiveCoreSvdMemoryBreakdownInput components;
  std::size_t simultaneous_bytes;
  bool exact_workspace;
};

/// Exact memory and identity values materialized after retention determines k.
struct AdaptiveOccurrencePostRetentionDiagnostics {
  std::size_t retained_rank = 0;
  std::size_t folded_workspace_bytes = 0;
  std::size_t folded_candidate_resident_bytes = 0;
  std::size_t reverse_destination_resident_bytes = 0;
  std::size_t reverse_staging_bytes = 0;
  std::uint64_t left_layout_fingerprint = 0;
  std::uint64_t right_layout_fingerprint = 0;
  std::uint64_t left_reverse_fingerprint = 0;
  std::uint64_t right_reverse_fingerprint = 0;
};

struct AdaptiveOccurrenceDiagnostics {
  std::size_t planner_call_count = 0;
  std::size_t local_schedule_count = 0;
  std::size_t distributed_schedule_count = 0;
  std::size_t local_backend_call_count = 0;
  std::size_t distributed_backend_call_count = 0;
  std::size_t commit_call_count = 0;
  std::optional<sam::resource::CoreSvdPlacement> selected_placement;
  std::vector<AdaptiveOccurrenceTraceStep> trace;
  std::vector<AdaptiveOccurrenceMemoryPhaseRecord> memory_phases;
  std::optional<AdaptiveOccurrencePostRetentionDiagnostics> post_retention;
};

/// Canonical layer-runner observation emitted by the one real adaptive path.
struct AdaptiveOccurrenceCommitObservation {
  std::uint64_t source_generation;
  std::uint64_t successor_generation;
  std::uint64_t logical_task_fingerprint;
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
  std::uint64_t feedback_revision_fingerprint;
  std::uint64_t telemetry_receipt_fingerprint;
  std::uint64_t operation_ordinal;
};

/// Synchronous observer used only to classify layer-level failure boundaries.
class AdaptiveOccurrenceObserver {
 public:
  virtual ~AdaptiveOccurrenceObserver() = default;
  virtual bool OnNumericalPayloadStarted(
      std::uint64_t source_generation) noexcept = 0;
};

/// Uniform, collective-safe request to rebuild the next occurrence plan.
class ReplanRequired final : public sam::local::ResourceLimit {
 public:
  const sam::resource::AdaptiveCoreSvdOperationIdentity &operation()
      const noexcept;
  std::uint64_t selected_plan_fingerprint() const noexcept;
  std::uint64_t agreed_failure_phase() const noexcept;
  std::uint64_t feedback_fingerprint() const noexcept;

 private:
  ReplanRequired(
      std::string message,
      sam::resource::AdaptiveCoreSvdOperationIdentity operation,
      std::uint64_t selected_plan_fingerprint,
      std::uint64_t agreed_failure_phase,
      std::uint64_t feedback_fingerprint);
  friend class AdaptiveDistributedOccurrenceExecutor;

  sam::resource::AdaptiveCoreSvdOperationIdentity operation_;
  std::uint64_t selected_plan_fingerprint_;
  std::uint64_t agreed_failure_phase_;
  std::uint64_t feedback_fingerprint_;
};

/// Builds, selects, executes and publishes exactly one adaptive occurrence.
class AdaptiveDistributedOccurrenceExecutor final
    : public DistributedLazyPublishingOccurrenceExecutor {
 public:
  AdaptiveDistributedOccurrenceExecutor(
      const RuntimeCapabilitySnapshot &snapshot,
      const sam::resource::ResourceEnvelope &resources,
      const sam::resource::CertifiedMappingTable &mappings,
      const sam::resource::CoreSvdBackendRegistry &registry,
      const FixedPartitionBackendFactory &backends,
      const ProcessGroupPlacement &placement,
      const sam::resource::AdaptiveCoreSvdPolicyConfig &policy,
      AdaptiveOccurrencePlanProvider &provider,
      AdaptiveCoreSvdExecutionSession *session,
      CollectiveTransport &transport,
      const ProcessPeakMemoryTelemetry &telemetry,
      std::shared_ptr<sam::local::MemoryLedger> ledger);
  ~AdaptiveDistributedOccurrenceExecutor() override;

  DistributedOccurrencePublicationReceipt ExecuteAndCommit(
      const sam::local::CrossBlockGateTask &task,
      DistributedBlockMps *state) override;
  bool BindAdaptiveOccurrenceObserver(
      AdaptiveOccurrenceObserver *observer) noexcept override;
  const AdaptiveOccurrenceCommitObservation *
  LastAdaptiveOccurrenceCommitObservation() const noexcept override;
  const AdaptiveOccurrenceDiagnostics &last_diagnostics() const noexcept;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

namespace test_support {

enum class AdaptiveOccurrenceTerminalPreparationPoint {
  kTelemetryWire,
  kTelemetryDecode,
  kFeedback,
};

}  // namespace test_support

#ifdef SAM_ADAPTIVE_OCCURRENCE_TEST_HOOKS
namespace test_support {

/// One rank-local incremental requirement used by the runtime-preflight seam.
struct AdaptiveOccurrenceRuntimeMemoryRequirement {
  std::size_t additional_resident_bytes;
  std::size_t additional_workspace_bytes;
};

/// Runs the production rank-indexed resource agreement without numerical work.
/// The outer vector is indexed by logical rank and each inner vector by phase.
std::optional<std::uint64_t> AgreeAdaptiveOccurrenceRuntimeMemoryForTest(
    const std::vector<
        std::vector<AdaptiveOccurrenceRuntimeMemoryRequirement>> &authority,
    const RuntimeCapabilitySnapshot &snapshot,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport);

/// Installs a thread-local fault probe at the collective-safe source-allocation
/// boundary. The callback is never retained outside the current thread.
void SetAdaptiveOccurrenceSourceAllocationProbe(void (*probe)()) noexcept;

/// Installs a thread-local fault probe at rank-resident metadata allocation
/// boundaries. The callback is never retained outside the current thread.
void SetAdaptiveOccurrenceRankResidentAllocationProbe(
    void (*probe)()) noexcept;

/// Installs a thread-local fault probe at rank-metadata preparation and decode
/// allocation boundaries. The callback is never retained outside the current
/// thread.
void SetAdaptiveOccurrenceRankMetadataAllocationProbe(
    void (*probe)()) noexcept;

/// Installs a thread-local fault probe at successor layout/reverse-plan
/// materialization. The callback is never retained outside the current thread.
void SetAdaptiveOccurrenceSuccessorMaterializationProbe(
    void (*probe)()) noexcept;

/// Installs a thread-local fault probe at post-retention binding metadata
/// preparation. The callback is never retained outside the current thread.
void SetAdaptiveOccurrencePostRetentionBindingAllocationProbe(
    void (*probe)()) noexcept;

/// Installs a thread-local fault probe at distributed-provider entry
/// preparation. The callback is never retained outside the current thread.
void SetAdaptiveOccurrenceDistributedProviderPreparationProbe(
    void (*probe)()) noexcept;

/// Installs a thread-local fault probe while complete replan transitions are
/// prepared inside the agreed selection boundary.
void SetAdaptiveOccurrenceReplanPreparationProbe(void (*probe)()) noexcept;

/// Installs a thread-local fault probe at successful terminal preparation
/// boundaries. The callback is never retained outside the current thread.
void SetAdaptiveOccurrenceTerminalPreparationProbe(
    void (*probe)(AdaptiveOccurrenceTerminalPreparationPoint)) noexcept;

}  // namespace test_support
#endif

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_ADAPTIVE_CORE_SVD_ORCHESTRATOR_H_

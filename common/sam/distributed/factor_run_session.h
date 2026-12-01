#ifndef SAM_DISTRIBUTED_FACTOR_RUN_SESSION_H_
#define SAM_DISTRIBUTED_FACTOR_RUN_SESSION_H_
#include "distributed/factor_layer_executor.h"
#include "distributed/factor_product_state_bootstrap.h"
#include "distributed/factor_final_normalization.h"
#include "distributed/factor_local_gate_flush.h"
#include <optional>
#include "local/factored_svd_retention.h"
namespace sam::platform {class MpiFactorRunAccess;}
namespace sam::distributed {
namespace detail {struct FactorRunData;}
enum class FactorRunStage:std::uint8_t {
  kBoundary, kBuildWave, kCommitWave, kAdvanceWave, kJournalLayer,
  kLayerNormPlan, kLayerNormCompute, kFinalNormPlan, kFinalNormCompute,
  kBuildNormalization, kCommitNormalization, kVerificationPlan,
  kVerificationCompute, kComplete, kRegroupPlan, kRegroupExecute,
  kRegroupBuild, kRegroupCommit, kRegroupValidate, kRegroupJournal,
  kFlushPlan, kFlushBuild, kFlushCommit, kFlushJournal, kInvalid=255
};
struct FactorRunOptions final {
  DistributedPartitionIdentityInput initial_partition;
  std::vector<StorageFactorInput> refinement;
  // Optional explicit initial maps in refinement order, then original site order.
  std::optional<std::vector<std::vector<std::size_t>>> initial_bit_maps;
  DistributedProductStateBootstrapPlan placement;
  runner::RetentionPolicy retention=runner::FullRankRetention{};
  runner::NormSchedule norm_schedule=runner::FinalOnly{};
  DistributedLayerCompilerContext compiler_context{};
  FactorNormOptions norm_options{};
  FactorStateLimits state_limits{};
  bool verify_after_normalization=true;
  // Explicit representation strategy; every real whole-layer boundary is tested.
  // A no-work plan does not commit or increment representation revision.
  std::optional<FactorLocalGateFlushOptions> local_gate_flush;
  std::optional<CircuitLoweringLineage> lineage;
  std::shared_ptr<sam::local::MemoryLedger> ledger;
};
// Read-only diagnostics when exposed by a private session/result. This public
// record cannot be supplied to a session as execution or completion authority.
struct FactorRunLayerRecord final {
  CompiledLayerReceipt compiled;
  std::uint64_t source_fingerprint=0,source_generation=0,source_revision=0;
  std::uint64_t successor_fingerprint=0,successor_generation=0,successor_revision=0;
  std::size_t task_count=0,wave_count=0;
};
// Diagnostic copies, exposed only from internally journaled real executions.
struct FactorRunSplitRecord final {
  std::size_t left_factor_id=0;
  std::uint64_t execution_fingerprint=0,plan_fingerprint=0,window_fingerprint=0;
  local::FactoredSvdRetention retention{};
};
struct FactorRunBoundaryRecord final {
  std::size_t before_layer=0;
  std::uint64_t source_fingerprint=0,source_generation=0,source_revision=0;
  std::uint64_t successor_fingerprint=0,successor_generation=0,successor_revision=0;
  std::uint64_t target_partition_fingerprint=0,target_partition_generation=0;
  bool had_next_owner_intent=false;
  // Diagnostics from the private projected journal, never input authority.
  std::uint64_t next_projected_fingerprint=0,validated_projected_fingerprint=0;
  std::size_t expected_flush_occurrence_count=0;
  std::vector<FactorRunSplitRecord> splits;
};
// Only diagnostic data from an internally committed private flush receipt.
struct FactorRunFlushRecord final {
  std::size_t after_layer=0,consumed_gate_count=0;
  std::size_t source_tape_count=0,successor_tape_count=0;
  std::uint64_t source_fingerprint=0,source_generation=0,source_revision=0;
  std::uint64_t successor_fingerprint=0,successor_generation=0,successor_revision=0;
  std::uint64_t plan_fingerprint=0,selected_indices_fingerprint=0;
  std::uint64_t storage_fingerprint=0;
  // Local diagnostics only; these fields confer no commit or scientific authority.
  FactorLocalGateFlushStatistics statistics{};
};
class InMemoryCompletedFactorRun;
class FactorRunSession final {
 public:
  FactorRunSession(FactorRunSession&&) noexcept;
  FactorRunSession& operator=(FactorRunSession&&) noexcept;
  ~FactorRunSession() noexcept;
  FactorRunSession(const FactorRunSession&)=delete;
  FactorRunSession& operator=(const FactorRunSession&)=delete;
  bool valid() const noexcept;
  FactorRunStage stage() const noexcept;
  std::uint64_t fingerprint() const noexcept;
  std::size_t completed_layer_count() const noexcept;
  std::size_t committed_wave_count() const noexcept;
  std::size_t normalization_commit_count() const noexcept;
  std::size_t completed_regroup_count() const noexcept;
  std::size_t completed_flush_count() const noexcept;
  const FactorRunFlushRecord& flush_record(std::size_t) const;
  std::size_t numerical_execution_count() const noexcept;
  const FactorRunBoundaryRecord& regroup_record(std::size_t) const;
  // Coordinator config/record/slot leases, including each journaled projection
  // once. Runtime aliases do not duplicate its lease. Other component and payload
  // leases are charged separately to the same original ledger.
  std::size_t metadata_reserved_bytes() const noexcept;
  const DistributedFactorBlockMps& state() const;
  const FactorRunLayerRecord& layer_record(std::size_t) const;
  const VerifiedFactorNorm* layer_norm(std::size_t) const;
 private:
  explicit FactorRunSession(std::unique_ptr<detail::FactorRunData>) noexcept;
  std::unique_ptr<detail::FactorRunData> data_;
  friend class sam::platform::MpiFactorRunAccess;
  friend FactorRunSession BeginFactorRun(const CircuitIR&,const FactorRunOptions&,std::size_t,CollectiveTransport&);
  friend void AdvanceFactorRun(FactorRunSession*,CollectiveTransport&);
  friend InMemoryCompletedFactorRun FinishFactorRun(FactorRunSession&&,CollectiveTransport&);
};
// Completion of the admitted in-memory computation only. This is neither
// a published-run receipt nor resume authority; no checkpoint input is accepted.
class InMemoryCompletedFactorRun final {
 public:
  InMemoryCompletedFactorRun(InMemoryCompletedFactorRun&&) noexcept;
  InMemoryCompletedFactorRun& operator=(InMemoryCompletedFactorRun&&) noexcept;
  ~InMemoryCompletedFactorRun() noexcept;
  InMemoryCompletedFactorRun(const InMemoryCompletedFactorRun&)=delete;
  InMemoryCompletedFactorRun& operator=(const InMemoryCompletedFactorRun&)=delete;
  bool valid() const noexcept;
  const DistributedFactorBlockMps& state() const;
  std::size_t completed_layer_count() const noexcept;
  std::size_t completed_regroup_count() const noexcept;
  std::size_t completed_flush_count() const noexcept;
  const FactorRunFlushRecord& flush_record(std::size_t) const;
  std::size_t numerical_execution_count() const noexcept;
  const FactorRunBoundaryRecord& regroup_record(std::size_t) const;
  const FactorRunLayerRecord& layer_record(std::size_t) const;
  const VerifiedFactorNorm* layer_norm(std::size_t) const;
  const AppliedFactorNormalizationReceipt& normalization() const;
  const VerifiedFactorNorm* verified_final_norm() const;
 private:
  explicit InMemoryCompletedFactorRun(std::unique_ptr<detail::FactorRunData>) noexcept;
  std::unique_ptr<detail::FactorRunData> data_;
  friend InMemoryCompletedFactorRun FinishFactorRun(FactorRunSession&&,CollectiveTransport&);
  friend class FactorCompletedRunCheckpointAccess;
};
// All future tasks receive pure metadata eligibility checks. The first slice
// requires every touched leaf to have one owner; closed split-owner layouts are
// conservatively unsupported. Actual programs compile only at real boundaries.
FactorRunSession BeginFactorRun(const CircuitIR&,const FactorRunOptions&,
    std::size_t runtime_rank,CollectiveTransport&);
// One private stage per call. Successful commits retain their receipt before
// any later fallible work; retries never repeat an already committed wave/scale.
void AdvanceFactorRun(FactorRunSession*,CollectiveTransport&);
InMemoryCompletedFactorRun FinishFactorRun(FactorRunSession&&,CollectiveTransport&);
}
#endif

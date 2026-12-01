#include "distributed/distributed_native_state_transaction.h"
#include "distributed/distributed_layer_session.h"

#include "distributed/distributed_block_mps.h"
#include "distributed/distributed_layer_wave_transaction.h"
#include <limits>
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace sam::distributed {

DistributedLayerSession::DistributedLayerSession(
    DistributedLayerRecoveryAnchor anchor, const DistributedLayerPlan &plan)
    : source_anchor_(anchor),
      status_(runner::DistributedLayerSessionStatus::kPlanning),
      layer_ordinal_(plan.layer_ordinal()),
      layer_plan_fingerprint_(plan.fingerprint()),
      partition_fingerprint_(plan.partition_fingerprint()),
      current_wave_ordinal_(0),
      completed_occurrence_prefix_(0),
      numerical_payload_started_(false),
      current_wave_payload_started_(false),
      current_wave_is_cross_(false),
      current_task_ordinal_(0),
      current_task_fingerprint_(0),
      current_source_generation_(anchor.state_generation),
      completed_occurrences_(plan.task_count(), false) {
  committed_generations_.reserve(plan.waves().size());
  diagnostics_.reserve(plan.task_count());
}

runner::DistributedLayerSessionStatus DistributedLayerSession::status()
    const noexcept {
  return status_;
}
const DistributedLayerRecoveryAnchor &DistributedLayerSession::source_anchor()
    const noexcept {
  return source_anchor_;
}
std::size_t DistributedLayerSession::layer_ordinal() const noexcept {
  return layer_ordinal_;
}
std::uint64_t DistributedLayerSession::layer_plan_fingerprint()
    const noexcept {
  return layer_plan_fingerprint_;
}
std::size_t DistributedLayerSession::current_wave_ordinal() const noexcept {
  return current_wave_ordinal_;
}
std::size_t DistributedLayerSession::completed_occurrence_prefix()
    const noexcept {
  return completed_occurrence_prefix_;
}
bool DistributedLayerSession::numerical_payload_started() const noexcept {
  return numerical_payload_started_;
}
const std::vector<std::uint64_t> &
DistributedLayerSession::committed_generations() const noexcept {
  return committed_generations_;
}
const std::vector<DistributedLayerTaskDiagnostic> &
DistributedLayerSession::diagnostics() const noexcept {
  return diagnostics_;
}

std::uint64_t DistributedLayerSession::ExpectedWaveGeneration()
    const noexcept {
  return committed_generations_.empty() ? source_anchor_.state_generation
                                        : committed_generations_.back();
}

bool DistributedLayerSession::CanBeginWave(
    const DistributedLayerPlan &plan, const DistributedExecutionWave &wave,
    const DistributedBlockMps &state) const noexcept {
  if (status_ != runner::DistributedLayerSessionStatus::kReady ||
      plan.fingerprint() != layer_plan_fingerprint_ ||
      plan.partition_fingerprint() != partition_fingerprint_ ||
      wave.ordinal() != current_wave_ordinal_ ||
      state.state_generation() != ExpectedWaveGeneration() ||
      state.partition_identity() == nullptr ||
      state.partition_identity()->fingerprint() != partition_fingerprint_) {
    return false;
  }
  std::size_t cross_count = 0;
  for (const auto occurrence : wave.task_ordinals()) {
    if (occurrence >= plan.task_count()) return false;
    if (plan.TaskInCanonicalOrder(occurrence).kind() ==
        DistributedLayerTaskKind::kCrossBlockTwoSite) {
      ++cross_count;
    }
  }
  return cross_count == 0 ||
         (cross_count == 1 && wave.task_ordinals().size() == 1);
}

void DistributedLayerSession::BeginAgreedWave(
    const DistributedLayerPlan &plan, const DistributedExecutionWave &wave,
    const DistributedBlockMps &state) noexcept {
  current_wave_payload_started_ = false;
  current_wave_is_cross_ = false;
  current_task_ordinal_ = 0;
  current_task_fingerprint_ = 0;
  current_source_generation_ = state.state_generation();
  for (const auto occurrence : wave.task_ordinals()) {
    const auto &task = plan.TaskInCanonicalOrder(occurrence);
    if (task.kind() == DistributedLayerTaskKind::kCrossBlockTwoSite) {
      current_wave_is_cross_ = true;
      current_task_ordinal_ = occurrence;
      current_task_fingerprint_ = task.fingerprint();
    }
  }
  status_ = runner::DistributedLayerSessionStatus::kExecutingWave;
}

DistributedLayerLiveGenerationBinding
DistributedLayerSession::BindCurrentWave(
    const DistributedLayerPlan &plan, const DistributedExecutionWave &wave,
    const DistributedBlockMps &state) const {
  if (status_ != runner::DistributedLayerSessionStatus::kExecutingWave ||
      plan.fingerprint() != layer_plan_fingerprint_ ||
      wave.ordinal() != current_wave_ordinal_) {
    throw sam::local::InternalFault(
        "distributed layer live-generation binding is unavailable");
  }
  return DistributedLayerLiveGenerationBinding(
      state.state_generation(), plan.fingerprint(), wave.fingerprint());
}

void DistributedLayerSession::NoteNumericalPayloadStarted() noexcept {
  numerical_payload_started_ = true;
  current_wave_payload_started_ = true;
}

void DistributedLayerSession::RecordWithinWave(
    const DistributedLayerPlan &plan, const DistributedExecutionWave &wave,
    std::uint64_t source_generation, const DistributedBlockMps &state) {
  if (status_ != runner::DistributedLayerSessionStatus::kExecutingWave ||
      state.state_generation() != source_generation + 1) {
    throw sam::local::InternalFault(
        "within-block wave generation did not advance exactly once");
  }
  committed_generations_.push_back(state.state_generation());
  for (const auto occurrence : wave.task_ordinals()) {
    const auto &task = plan.TaskInCanonicalOrder(occurrence);
    if (task.kind() == DistributedLayerTaskKind::kCrossBlockTwoSite ||
        occurrence >= completed_occurrences_.size() ||
        completed_occurrences_[occurrence]) {
      throw sam::local::InternalFault(
          "within-block wave diagnostic order is invalid");
    }
    const DistributedLayerTaskDiagnostic diagnostic{
        task.kind(), occurrence, source_generation, state.state_generation(),
        task.fingerprint(), 0, sam::resource::CoreSvdPlacement::kLocalNode,
        0, 0, 0, 0, 0, 0.0, false, false, 0, 0, 0};
    const auto position = std::lower_bound(
        diagnostics_.begin(), diagnostics_.end(), occurrence,
        [](const auto &value, std::size_t ordinal) {
          return value.occurrence_ordinal < ordinal;
        });
    diagnostics_.insert(position, diagnostic);
    completed_occurrences_[occurrence] = true;
  }
  while (completed_occurrence_prefix_ < completed_occurrences_.size() &&
         completed_occurrences_[completed_occurrence_prefix_]) {
    ++completed_occurrence_prefix_;
  }
}

void DistributedLayerSession::CompleteWave(
    const DistributedLayerPlan &plan, const DistributedBlockMps &state) {
  if (status_ != runner::DistributedLayerSessionStatus::kExecutingWave ||
      committed_generations_.empty() ||
      committed_generations_.back() != state.state_generation()) {
    throw sam::local::InternalFault(
        "distributed layer wave completion is inconsistent");
  }
  ++current_wave_ordinal_;
  status_ = current_wave_ordinal_ == plan.waves().size()
                ? runner::DistributedLayerSessionStatus::kLayerComplete
                : runner::DistributedLayerSessionStatus::kReady;
}

void DistributedLayerSession::MarkReplanRequired() noexcept {
  status_ = runner::DistributedLayerSessionStatus::kReplanRequired;
}
void DistributedLayerSession::MarkRecoveryRequired() noexcept {
  status_ = runner::DistributedLayerSessionStatus::kRecoveryRequired;
}
void DistributedLayerSession::MarkFailed() noexcept {
  status_ = runner::DistributedLayerSessionStatus::kFailed;
}

bool DistributedLayerSession::OnNumericalPayloadStarted(
    std::uint64_t source_generation) noexcept {
  if (status_ != runner::DistributedLayerSessionStatus::kExecutingWave ||
      !current_wave_is_cross_ ||
      source_generation != current_source_generation_) {
    return false;
  }
  NoteNumericalPayloadStarted();
  return true;
}

void DistributedLayerSession::OnCommittedOccurrence(
    const AdaptiveOccurrenceCommitObservation &observation) {
  if (status_ != runner::DistributedLayerSessionStatus::kExecutingWave ||
      !current_wave_is_cross_ || !current_wave_payload_started_ ||
      observation.source_generation != current_source_generation_ ||
      observation.successor_generation != current_source_generation_ + 1 ||
      observation.logical_task_fingerprint != current_task_fingerprint_ ||
      observation.occurrence_receipt_fingerprint == 0 ||
      (observation.selected_placement !=
           sam::resource::CoreSvdPlacement::kLocalNode &&
       observation.selected_placement !=
           sam::resource::CoreSvdPlacement::kDistributed) ||
      observation.selected_plan_fingerprint == 0 ||
      observation.schedule_fingerprint == 0 ||
      observation.retention_decision_fingerprint == 0 ||
      observation.full_rank == 0 ||
      observation.retained_rank == 0 ||
      observation.retained_rank > observation.full_rank ||
      !std::isfinite(observation.relative_discarded_weight) ||
      observation.relative_discarded_weight < 0.0 ||
      observation.relative_discarded_weight > 1.0 ||
      observation.feedback_revision_fingerprint == 0 ||
      observation.telemetry_receipt_fingerprint == 0 ||
      observation.operation_ordinal == 0 ||
      current_task_ordinal_ >= completed_occurrences_.size() ||
      completed_occurrences_[current_task_ordinal_]) {
    throw sam::local::InternalFault(
        "adaptive occurrence observation is inconsistent with layer wave");
  }
  diagnostics_.push_back(
      {DistributedLayerTaskKind::kCrossBlockTwoSite,
       current_task_ordinal_, observation.source_generation,
       observation.successor_generation, current_task_fingerprint_,
       observation.occurrence_receipt_fingerprint,
       observation.selected_placement,
       observation.selected_plan_fingerprint,
       observation.schedule_fingerprint,
       observation.retention_decision_fingerprint,
       observation.full_rank,
       observation.retained_rank,
       observation.relative_discarded_weight,
       observation.tolerance_satisfied,
       observation.hit_rank_cap,
       observation.feedback_revision_fingerprint,
       observation.telemetry_receipt_fingerprint,
       observation.operation_ordinal});
  completed_occurrences_[current_task_ordinal_] = true;
  committed_generations_.push_back(observation.successor_generation);
  while (completed_occurrence_prefix_ < completed_occurrences_.size() &&
         completed_occurrences_[completed_occurrence_prefix_]) {
    ++completed_occurrence_prefix_;
  }
}

DistributedLayerSession BeginDistributedLayerSession(
    DistributedLayerRecoveryAnchor anchor, const DistributedLayerPlan &plan,
    const DistributedBlockMps &state) {
  const bool valid_anchor = anchor.memory_state_fingerprint.has_value()
      ? anchor.checkpoint_fingerprint == 0 && *anchor.memory_state_fingerprint != 0
      : anchor.checkpoint_fingerprint != 0;
  if (!state.formal_bound() || !valid_anchor ||
      anchor.completed_layer_count != plan.layer_ordinal() ||
      anchor.state_generation != plan.source_generation() ||
      anchor.state_generation != state.state_generation() ||
      plan.circuit_fingerprint() != state.source_circuit_fingerprint() ||
      state.partition_identity() == nullptr ||
      plan.partition_fingerprint() !=
          state.partition_identity()->fingerprint() ||
      plan.fingerprint() == 0) {
    throw sam::local::LocalInputError(
        "distributed layer recovery anchor is incompatible");
  }
  DistributedLayerSession session(anchor, plan);
  session.status_ = plan.waves().empty()
                        ? runner::DistributedLayerSessionStatus::kLayerComplete
                        : runner::DistributedLayerSessionStatus::kReady;
  return session;
}

DistributedLayerSession::PreparedNativeCompletion
DistributedLayerSession::PrepareNativeCompletion(const DistributedLayerPlan& plan,
    const DistributedBlockMps& source, std::vector<std::uint64_t> receipts,
    const DistributedLayerWaveTransaction& transaction) {
  return PrepareNativeCompletionIdentity(plan, source, std::move(receipts),
      transaction.source_generation(), transaction.successor_generation(), transaction.fingerprint());
}
DistributedLayerSession::PreparedNativeCompletion
DistributedLayerSession::PrepareNativeCompletion(const DistributedLayerPlan& plan,
    const DistributedBlockMps& source, std::vector<std::uint64_t> receipts,
    const DistributedNativeStateTransaction& transaction) {
  if (transaction.target_partition_fingerprint()!=source.partition_identity()->fingerprint())
    throw sam::local::LocalInputError("native layer transaction changed partition");
  return PrepareNativeCompletionIdentity(plan, source, std::move(receipts),
      transaction.source_generation(), transaction.successor_generation(), transaction.fingerprint());
}
DistributedLayerSession::PreparedNativeCompletion
DistributedLayerSession::PrepareNativeCompletionIdentity(const DistributedLayerPlan& plan,
    const DistributedBlockMps& source, std::vector<std::uint64_t> receipts,
    std::uint64_t transaction_source, std::uint64_t transaction_successor,
    std::uint64_t transaction_fingerprint) {
  if (status_ != runner::DistributedLayerSessionStatus::kReady ||
      current_wave_ordinal_ != 0 || completed_occurrence_prefix_ != 0 ||
      !committed_generations_.empty() || !diagnostics_.empty() ||
      plan.waves().empty() || !CanBeginWave(plan, plan.waves().front(), source) ||
      plan.source_generation() != source.state_generation() ||
      source.state_generation() == std::numeric_limits<std::uint64_t>::max() ||
      transaction_source != source.state_generation() ||
      transaction_successor != source.state_generation()+1 ||
      transaction_fingerprint == 0 || receipts.size() != plan.waves().size())
    throw sam::local::LocalInputError("native layer completion binding is invalid");
  PreparedNativeCompletion result{this, plan.waves().size(), source.state_generation(),
      std::vector<bool>(plan.task_count(), false), {transaction_successor},
      std::move(receipts), {}};
  result.diagnostics.resize(plan.task_count());
  for (const auto& wave : plan.waves()) {
    if (wave.ordinal() >= result.receipts.size() || !result.receipts[wave.ordinal()])
      throw sam::local::LocalInputError("native layer execution receipt is absent");
    for (auto ordinal : wave.task_ordinals()) {
      const auto& task=plan.TaskInCanonicalOrder(ordinal);
      if (ordinal >= result.completed.size() || result.completed[ordinal] ||
          task.kind()==DistributedLayerTaskKind::kCrossBlockTwoSite)
        throw sam::local::LocalInputError("native layer task coverage is invalid");
      result.completed[ordinal]=true;
      result.diagnostics[ordinal]={task.kind(),ordinal,source.state_generation(),
          transaction_successor,task.fingerprint(),result.receipts[wave.ordinal()],
          sam::resource::CoreSvdPlacement::kLocalNode,0,0,0,0,0,0.0,false,false,0,0,0};
    }
  }
  if (std::find(result.completed.begin(),result.completed.end(),false)!=result.completed.end())
    throw sam::local::LocalInputError("native layer task coverage is incomplete");
  return result;
}
void DistributedLayerSession::CompleteNative(PreparedNativeCompletion&& prepared) noexcept {
  // Construction and consumption are private to the synchronous executor;
  // there is no allocation, validation or other fallible operation here.
  prepared.owner=nullptr;
  completed_occurrences_.swap(prepared.completed);
  committed_generations_.swap(prepared.generations);
  diagnostics_.swap(prepared.diagnostics);
  native_execution_receipts_.swap(prepared.receipts);
  current_wave_ordinal_=prepared.waves;
  completed_occurrence_prefix_=completed_occurrences_.size();
  current_source_generation_=prepared.source_generation;
  numerical_payload_started_=true;
  current_wave_payload_started_=false;
  current_wave_is_cross_=false;
  status_=runner::DistributedLayerSessionStatus::kLayerComplete;
}

}  // namespace sam::distributed

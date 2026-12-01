#include "distributed/distributed_publication.h"

#include "local/local_errors.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace sam::distributed {
namespace {

bool HasValidTaskIdentity(const sam::local::CrossBlockGateTask &task,
                          const DistributedBlockMps &state) {
  const auto *partition = state.partition_identity();
  return state.formal_bound() && partition != nullptr &&
      task.left_block_index() < partition->ordered_blocks().size() &&
      task.right_block_index() == task.left_block_index() + 1 &&
      task.right_block_index() < partition->ordered_blocks().size() &&
      partition->ordered_blocks()[task.left_block_index()].block_id ==
          task.left_block_id() &&
      partition->ordered_blocks()[task.right_block_index()].block_id ==
          task.right_block_id();
}

void ValidateOccurrence(
    const sam::local::CrossBlockGateTask &task,
    const FixedPartitionExecutionSchedule &schedule,
    const DistributedBlockMps &state, std::uint64_t expected_generation) {
  const auto *partition = state.partition_identity();
  if (!HasValidTaskIdentity(task, state) ||
      schedule.circuit_fingerprint() != state.source_circuit_fingerprint() ||
      schedule.partition_fingerprint() != partition->partition_fingerprint() ||
      schedule.state_generation() != expected_generation ||
      schedule.layer_ordinal() != task.layer_index() ||
      schedule.gate_ordinal() != task.gate_ordinal() ||
      schedule.placement().process_group_id() != state.process_group_id() ||
      schedule.placement().ranks().size() != state.world_size()) {
    throw sam::local::LocalInputError(
        "distributed publication occurrence identity is invalid");
  }
  const auto contains = [](const DistributedPartitionBlockInput &block,
                           std::size_t site) {
    return std::find(block.physical_site_ids.begin(),
                     block.physical_site_ids.end(), site) !=
           block.physical_site_ids.end();
  };
  if (!contains(partition->ordered_blocks()[task.left_block_index()],
                task.first_endpoint().site()) ||
      !contains(partition->ordered_blocks()[task.right_block_index()],
                task.second_endpoint().site())) {
    throw sam::local::LocalInputError(
        "distributed publication endpoint identity is invalid");
  }
}

void ValidateLazyOccurrence(
    const sam::local::CrossBlockGateTask &task,
    const DistributedBlockMps &state) {
  if (state.state_generation() == std::numeric_limits<std::uint64_t>::max() ||
      !HasValidTaskIdentity(task, state)) {
    throw sam::local::LocalInputError(
        "distributed publication occurrence identity is invalid");
  }
  const auto *partition = state.partition_identity();
  const auto contains = [](const DistributedPartitionBlockInput &block,
                           std::size_t site) {
    return std::find(block.physical_site_ids.begin(),
                     block.physical_site_ids.end(), site) !=
           block.physical_site_ids.end();
  };
  if (!contains(partition->ordered_blocks()[task.left_block_index()],
                task.first_endpoint().site()) ||
      !contains(partition->ordered_blocks()[task.right_block_index()],
                task.second_endpoint().site())) {
    throw sam::local::LocalInputError(
        "distributed publication endpoint identity is invalid");
  }
}

void PrevalidateRange(
    const std::vector<sam::local::CrossBlockGateTask> &tasks,
    const std::vector<const FixedPartitionExecutionSchedule *> &schedules,
    const DistributedBlockMps &state) {
  if (tasks.size() != schedules.size()) {
    throw sam::local::LocalInputError(
        "distributed publication range sizes disagree");
  }
  auto generation = state.state_generation();
  for (std::size_t index = 0; index < tasks.size(); ++index) {
    if (schedules[index] == nullptr ||
        generation == std::numeric_limits<std::uint64_t>::max()) {
      throw sam::local::LocalInputError(
          "distributed publication range schedule is invalid");
    }
    ValidateOccurrence(tasks[index], *schedules[index], state, generation);
    ++generation;
  }
}

bool PublicationClassAcceptsRecord(
    DistributedPublicationClass aggregate,
    DistributedPublicationClass record) noexcept {
  if (aggregate == DistributedPublicationClass::kDiagnosticOnly) return true;
  if (aggregate == DistributedPublicationClass::kExactPublishable) {
    return record == DistributedPublicationClass::kExactPublishable;
  }
  return record != DistributedPublicationClass::kDiagnosticOnly;
}

}  // namespace

class DistributedPublicationSession::OccurrenceDispatcher {
 public:
  virtual ~OccurrenceDispatcher() = default;
  virtual void Prevalidate(
      const std::vector<sam::local::CrossBlockGateTask> &tasks,
      const DistributedBlockMps &state) const = 0;
  virtual bool RetryArgumentsEmpty(
      const std::vector<sam::local::CrossBlockGateTask> &tasks) const
      noexcept = 0;
  virtual DistributedOccurrencePublicationReceipt Execute(
      const sam::local::CrossBlockGateTask &task, std::size_t index,
      DistributedBlockMps *state) = 0;
};

class DistributedPublicationSession::StaticOccurrenceDispatcher final
    : public DistributedPublicationSession::OccurrenceDispatcher {
 public:
  StaticOccurrenceDispatcher(
      const std::vector<const FixedPartitionExecutionSchedule *> &schedules,
      DistributedPublishingOccurrenceExecutor &executor)
      : schedules_(schedules), executor_(executor) {}

  void Prevalidate(
      const std::vector<sam::local::CrossBlockGateTask> &tasks,
      const DistributedBlockMps &state) const override {
    PrevalidateRange(tasks, schedules_, state);
  }

  bool RetryArgumentsEmpty(
      const std::vector<sam::local::CrossBlockGateTask> &tasks) const
      noexcept override {
    return tasks.empty() && schedules_.empty();
  }

  DistributedOccurrencePublicationReceipt Execute(
      const sam::local::CrossBlockGateTask &task, std::size_t index,
      DistributedBlockMps *state) override {
    return executor_.ExecuteAndCommit(task, *schedules_[index], state);
  }

 private:
  const std::vector<const FixedPartitionExecutionSchedule *> &schedules_;
  DistributedPublishingOccurrenceExecutor &executor_;
};

class DistributedPublicationSession::LazyOccurrenceDispatcher final
    : public DistributedPublicationSession::OccurrenceDispatcher {
 public:
  explicit LazyOccurrenceDispatcher(
      DistributedLazyPublishingOccurrenceExecutor &executor)
      : executor_(executor) {}

  void Prevalidate(
      const std::vector<sam::local::CrossBlockGateTask> &,
      const DistributedBlockMps &) const override {}

  bool RetryArgumentsEmpty(
      const std::vector<sam::local::CrossBlockGateTask> &tasks) const
      noexcept override {
    return tasks.empty();
  }

  DistributedOccurrencePublicationReceipt Execute(
      const sam::local::CrossBlockGateTask &task, std::size_t,
      DistributedBlockMps *state) override {
    ValidateLazyOccurrence(task, *state);
    return executor_.ExecuteAndCommit(task, state);
  }

 private:
  DistributedLazyPublishingOccurrenceExecutor &executor_;
};

DistributedPublicationSession::DistributedPublicationSession(
    std::uint64_t durable_generation,
    std::uint64_t durable_snapshot_fingerprint)
    : durable_generation_(durable_generation),
      durable_snapshot_fingerprint_(durable_snapshot_fingerprint) {}

std::uint64_t DistributedPublicationSession::durable_generation()
    const noexcept {
  return durable_generation_;
}
bool DistributedPublicationSession::mutation_allowed() const noexcept {
  return mutation_allowed_;
}
PublicationSessionStatus DistributedPublicationSession::status()
    const noexcept {
  return status_;
}

CanonicalOccurrenceJournal DistributedPublicationSession::BuildJournal(
    const std::vector<CanonicalOccurrenceRecord> &records,
    std::uint64_t generation) {
  if (records.empty()) return CanonicalOccurrenceJournal::Bootstrap(generation);
  auto journal = CanonicalOccurrenceJournal::ValidateAndCreate(records);
  if (journal.final_generation() != generation) {
    throw sam::local::LocalInputError(
        "distributed publication journal final generation is invalid");
  }
  return journal;
}

DurableGenerationAnchor DistributedPublicationSession::MakeAnchor(
    const VerifiedDistributedCheckpoint &checkpoint) {
  if (!checkpoint.valid() ||
      checkpoint.publication_class() ==
          DistributedPublicationClass::kDiagnosticOnly) {
    throw sam::local::InternalFault(
        "formal anchor requires a valid formal checkpoint");
  }
  return DurableGenerationAnchor(checkpoint.generation(),
                                 checkpoint.snapshot_fingerprint(),
                                 checkpoint.sha256());
}

DurableDiagnosticArtifact DistributedPublicationSession::MakeDiagnostic(
    const VerifiedDistributedCheckpoint &checkpoint) {
  if (!checkpoint.valid() ||
      checkpoint.publication_class() !=
          DistributedPublicationClass::kDiagnosticOnly) {
    throw sam::local::InternalFault(
        "diagnostic artifact requires a diagnostic checkpoint");
  }
  return DurableDiagnosticArtifact(checkpoint.generation(),
                                   checkpoint.sha256());
}

DistributedBootstrapPublicationResult BootstrapAndPublishDistributedState(
    const DistributedBlockMps &state, CollectiveTransport &transport,
    DistributedCheckpointIo &io,
    const DistributedPublicationOptions &options) {
  if (options.publication_class !=
          DistributedPublicationClass::kExactPublishable ||
      options.ledger == nullptr || options.readback_tile_bytes == 0 ||
      options.native_offset_max == 0) {
    throw sam::local::LocalInputError(
        "distributed bootstrap publication arguments are invalid");
  }
  auto snapshot = BindCommittedGenerationSnapshot(state, transport);
  const auto journal = DistributedPublicationSession::BuildJournal(
      {}, snapshot.generation());
  const auto norm_plan = PlanDistributedNorm(snapshot, options.norm,
                                             transport);
  auto norm = ComputeDistributedNorm(snapshot, norm_plan, transport,
                                     options.ledger);
  const auto checkpoint_plan = PlanCanonicalDistributedCheckpoint(
      snapshot, norm, journal, options.publication_class,
      options.native_offset_max);
  auto checkpoint = PublishDistributedCheckpoint(
      snapshot, norm, checkpoint_plan, journal, options.publication_class,
      transport, io, options.readback_tile_bytes);
  auto anchor = DistributedPublicationSession::MakeAnchor(checkpoint);
  DistributedPublicationSession session(checkpoint.generation(),
                                        checkpoint.snapshot_fingerprint());
  return {{0,
           checkpoint.generation(),
           norm.norm2(),
           norm.imaginary_residual(),
           checkpoint.request_identity(),
           checkpoint.sha256(),
           journal.fingerprint(),
           options.publication_class,
           std::optional<DurableGenerationAnchor>(std::move(anchor)),
           std::nullopt,
           {transport.process_group_fingerprint(),
            norm_plan.runtime_fingerprint(), transport.logical_rank(),
            transport.logical_size()}},
          std::move(session)};
}

DistributedPublicationSession BeginDistributedPublicationSession(
    const DistributedBlockMps &state,
    const DurableGenerationAnchor &anchor,
    CollectiveTransport &transport) {
  if (!anchor.valid() || anchor.generation() != state.state_generation()) {
    throw sam::local::LocalInputError(
        "distributed publication anchor generation is invalid");
  }
  auto snapshot = BindCommittedGenerationSnapshot(state, transport);
  if (anchor.snapshot_fingerprint() !=
      snapshot.canonical_identity_fingerprint()) {
    throw sam::local::LocalInputError(
        "distributed publication anchor snapshot is invalid");
  }
  return DistributedPublicationSession(
      anchor.generation(), anchor.snapshot_fingerprint());
}

DistributedRangePublicationResult
DistributedPublicationSession::ExecuteAndPublishRange(
    const std::vector<sam::local::CrossBlockGateTask> &tasks,
    DistributedBlockMps *state, DurableGenerationAnchor &&input_anchor,
    OccurrenceDispatcher &dispatcher,
    CollectiveTransport &transport, DistributedCheckpointIo &io,
    const DistributedPublicationOptions &options,
    DistributedPublicationSession *session) {
  if (state == nullptr || session == nullptr || !input_anchor.valid() ||
      options.ledger == nullptr || options.readback_tile_bytes == 0 ||
      options.native_offset_max == 0) {
    throw sam::local::LocalInputError(
        "distributed publication arguments are invalid");
  }
  const bool retry =
      session->status_ == PublicationSessionStatus::kPublicationRetryRequired;
  if (!retry && tasks.empty() &&
      options.publication_class ==
          DistributedPublicationClass::kCertifiedTruncatedPublishable) {
    throw sam::local::LocalInputError(
        "certified truncation publication requires a real occurrence");
  }
  if ((!retry && session->status_ != PublicationSessionStatus::kReady) ||
      (retry && !dispatcher.RetryArgumentsEmpty(tasks)) ||
      input_anchor.generation() != session->durable_generation_ ||
      input_anchor.snapshot_fingerprint() !=
          session->durable_snapshot_fingerprint_) {
    throw sam::local::LocalInputError(
        "distributed publication session state is invalid");
  }
  if (retry) {
    if (state->state_generation() != session->pending_generation_ ||
        io.request_identity() != session->pending_request_identity_ ||
        options.publication_class != session->pending_publication_class_) {
      throw sam::local::LocalInputError(
          "distributed publication retry identity changed");
    }
  } else {
    if (!session->mutation_allowed_ ||
        state->state_generation() != session->durable_generation_) {
      throw sam::local::LocalInputError(
          "distributed publication mutation boundary is invalid");
    }
    dispatcher.Prevalidate(tasks, *state);
  }

  std::size_t completed = 0;
  if (!retry) {
    std::vector<CanonicalOccurrenceRecord> records;
    records.reserve(tasks.size());
    const std::uint64_t range_source_generation = state->state_generation();
    try {
      for (std::size_t index = 0; index < tasks.size(); ++index) {
        const auto before = state->state_generation();
        auto receipt = dispatcher.Execute(tasks[index], index, state);
        if (!receipt.valid() || state->state_generation() != before + 1) {
          throw sam::local::InternalFault(
              "distributed publication executor did not commit once");
        }
        const auto &record = receipt.canonical_record();
        if (record.source_generation() != before ||
            record.successor_generation() != before + 1 ||
            record.occurrence_ordinal() != before ||
            record.layer_ordinal() != tasks[index].layer_index() ||
            record.gate_ordinal() != tasks[index].gate_ordinal() ||
            record.logical_task_fingerprint() !=
                CanonicalCrossBlockTaskFingerprint(tasks[index]) ||
            !PublicationClassAcceptsRecord(options.publication_class,
                                           record.publication_class())) {
          throw sam::local::LocalInputError(
              "distributed publication receipt chain is invalid");
        }
        records.push_back(record);
        ++completed;
      }
    } catch (...) {
      if (completed != 0 ||
          state->state_generation() != range_source_generation) {
        session->status_ = PublicationSessionStatus::kRecoveryRequired;
        session->mutation_allowed_ = false;
      }
      throw;
    }
    session->pending_records_ = std::move(records);
    session->pending_generation_ = state->state_generation();
    session->pending_request_identity_ = io.request_identity();
    session->pending_publication_class_ = options.publication_class;
  }

  try {
    auto snapshot = BindCommittedGenerationSnapshot(*state, transport);
    if (retry && session->pending_snapshot_fingerprint_ != 0 &&
        snapshot.canonical_identity_fingerprint() !=
            session->pending_snapshot_fingerprint_) {
      throw sam::local::LocalInputError(
          "distributed publication retry snapshot changed");
    }
    session->pending_snapshot_fingerprint_ =
        snapshot.canonical_identity_fingerprint();
    session->mutation_allowed_ = false;
    auto journal = DistributedPublicationSession::BuildJournal(
        session->pending_records_, snapshot.generation());
    const auto norm_plan = PlanDistributedNorm(snapshot, options.norm,
                                               transport);
    auto norm = ComputeDistributedNorm(snapshot, norm_plan, transport,
                                       options.ledger);
    const auto checkpoint_plan = PlanCanonicalDistributedCheckpoint(
        snapshot, norm, journal, options.publication_class,
        options.native_offset_max);
    auto checkpoint = PublishDistributedCheckpoint(
        snapshot, norm, checkpoint_plan, journal, options.publication_class,
        transport, io, options.readback_tile_bytes);

    const std::size_t completed_occurrences =
        session->pending_records_.size();
    std::optional<DurableGenerationAnchor> anchor;
    std::optional<DurableDiagnosticArtifact> diagnostic;
    if (options.publication_class ==
        DistributedPublicationClass::kDiagnosticOnly) {
      diagnostic = DistributedPublicationSession::MakeDiagnostic(checkpoint);
      session->status_ = PublicationSessionStatus::kRecoveryRequired;
      session->mutation_allowed_ = false;
    } else {
      anchor = DistributedPublicationSession::MakeAnchor(checkpoint);
      session->durable_generation_ = checkpoint.generation();
      session->durable_snapshot_fingerprint_ =
          checkpoint.snapshot_fingerprint();
      session->status_ = PublicationSessionStatus::kReady;
      session->mutation_allowed_ = true;
      session->pending_records_.clear();
      session->pending_generation_ = 0;
      session->pending_snapshot_fingerprint_ = 0;
      session->pending_request_identity_ = 0;
      auto consumed_input = std::move(input_anchor);
      (void)consumed_input;
    }
    return {retry ? completed_occurrences : completed,
            checkpoint.generation(),
            norm.norm2(),
            norm.imaginary_residual(),
            checkpoint.request_identity(),
            checkpoint.sha256(),
            journal.fingerprint(),
            options.publication_class,
            std::move(anchor),
            std::move(diagnostic),
            {transport.process_group_fingerprint(),
             norm_plan.runtime_fingerprint(), transport.logical_rank(),
             transport.logical_size()}};
  } catch (const DistributedCheckpointDurabilityUncertain &) {
    session->status_ = PublicationSessionStatus::kDurabilityUncertain;
    session->mutation_allowed_ = false;
    throw;
  } catch (const sam::local::NumericalFailure &) {
    session->status_ = PublicationSessionStatus::kScientificFailure;
    session->mutation_allowed_ = false;
    throw;
  } catch (...) {
    session->status_ = PublicationSessionStatus::kPublicationRetryRequired;
    session->mutation_allowed_ = false;
    throw;
  }
}

DistributedRangePublicationResult ExecuteAndPublishDistributedRange(
    const std::vector<sam::local::CrossBlockGateTask> &tasks,
    const std::vector<const FixedPartitionExecutionSchedule *> &schedules,
    DistributedBlockMps *state, DurableGenerationAnchor &&input_anchor,
    DistributedPublishingOccurrenceExecutor &executor,
    CollectiveTransport &transport, DistributedCheckpointIo &io,
    const DistributedPublicationOptions &options,
    DistributedPublicationSession *session) {
  DistributedPublicationSession::StaticOccurrenceDispatcher dispatcher(
      schedules, executor);
  return DistributedPublicationSession::ExecuteAndPublishRange(
      tasks, state, std::move(input_anchor), dispatcher, transport, io,
      options, session);
}

DistributedRangePublicationResult ExecuteAndPublishLazyDistributedRange(
    const std::vector<sam::local::CrossBlockGateTask> &tasks,
    DistributedBlockMps *state, DurableGenerationAnchor &&input_anchor,
    DistributedLazyPublishingOccurrenceExecutor &executor,
    CollectiveTransport &transport, DistributedCheckpointIo &io,
    const DistributedPublicationOptions &options,
    DistributedPublicationSession *session) {
  DistributedPublicationSession::LazyOccurrenceDispatcher dispatcher(executor);
  return DistributedPublicationSession::ExecuteAndPublishRange(
      tasks, state, std::move(input_anchor), dispatcher, transport, io,
      options, session);
}

}  // namespace sam::distributed

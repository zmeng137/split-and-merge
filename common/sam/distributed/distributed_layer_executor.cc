#include "distributed/distributed_layer_executor.h"

#include "benchmark/native_operation_profile.h"
#include "benchmark/performance_profile.h"
#include "distributed/collective_transport.h"
#include "distributed/collective_transcript.h"
#include "distributed/distributed_block_mps.h"
#include "distributed/distributed_layer_plan.h"
#include "distributed/distributed_layer_session.h"
#include "distributed/distributed_publication.h"
#include "distributed/distributed_within_block_gate_executor.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <limits>
#include <new>
#include <variant>
#include <utility>

namespace sam::distributed {
namespace {

void HashWord(std::uint64_t *hash, std::uint64_t word) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    *hash ^= static_cast<std::uint8_t>(word >> shift);
    *hash *= UINT64_C(1099511628211);
  }
}

struct WaveEventIds final {
  std::uint64_t entry;
  std::uint64_t planning;
  std::uint64_t execution;
};

bool TryWaveEventIds(std::uint64_t base, std::size_t wave,
                     WaveEventIds *result) noexcept {
  constexpr std::uint64_t kEventsPerWave = 3;
  const auto maximum = std::numeric_limits<std::uint64_t>::max();
  if (result == nullptr || base == 0 ||
      wave > static_cast<std::size_t>((maximum - base) / kEventsPerWave)) {
    if (result != nullptr) *result = {base, base, base};
    return false;
  }
  const auto entry =
      base + kEventsPerWave * static_cast<std::uint64_t>(wave);
  if (entry > maximum - 2) {
    *result = {base, base, base};
    return false;
  }
  *result = {entry, entry + 1, entry + 2};
  return true;
}

DistributedFailureCode CurrentFailureCode() noexcept {
  try {
    throw;
  } catch (const sam::local::ResourceLimit &) {
    return DistributedFailureCode::kResource;
  } catch (const std::bad_alloc &) {
    return DistributedFailureCode::kResource;
  } catch (const sam::local::NumericalFailure &) {
    return DistributedFailureCode::kNonFinite;
  } catch (...) {
    return DistributedFailureCode::kProtocolMismatch;
  }
}

std::uint64_t FailureFingerprint(const DistributedFailureRecord &failure,
                                 std::uint64_t layer_fingerprint,
                                 std::uint64_t wave_fingerprint) noexcept {
  std::uint64_t hash = UINT64_C(14695981039346656037);
  HashWord(&hash, UINT64_C(0x53414d4c59524631));
  HashWord(&hash, layer_fingerprint);
  HashWord(&hash, wave_fingerprint);
  HashWord(&hash, static_cast<std::uint64_t>(failure.code()));
  HashWord(&hash, failure.logical_rank());
  HashWord(&hash, failure.event_id());
  HashWord(&hash, failure.phase_ordinal());
  return hash;
}

class PayloadTrackingTransport final : public CollectiveTransport {
 public:
  explicit PayloadTrackingTransport(CollectiveTransport &delegate) noexcept
      : delegate_(delegate) {}

  std::size_t logical_rank() const noexcept override {
    return delegate_.logical_rank();
  }
  std::size_t logical_size() const noexcept override {
    return delegate_.logical_size();
  }
  std::uint64_t process_group_fingerprint() const noexcept override {
    return delegate_.process_group_fingerprint();
  }
  DistributedFailureRecord Agree(
      const CollectiveOperationKey &key,
      const DistributedFailureRecord &local) override {
    auto result = delegate_.Agree(key, local);
    if (!result.ok()) last_failure_ = result;
    if (key.phase_ordinal() == 0 && result.ok()) numerical_window_open_ = true;
    return result;
  }
  void Exchange(
      const CollectiveOperationKey &key,
      const std::optional<OutboundTransferFrameView> &outbound,
      const std::optional<InboundTransferFrameView> &inbound) override {
    payload_started_ = true;
    delegate_.Exchange(key, outbound, inbound);
  }
  FixedMetadataWords ExchangeFixedWords(
      const CollectiveOperationKey &key,
      const FixedMetadataWords &local_words,
      std::size_t words_per_rank) override {
    return delegate_.ExchangeFixedWords(key, local_words, words_per_rank);
  }
  FixedTranscriptBatchCapability fixed_transcript_batch_capability()
      const noexcept override {
    return delegate_.fixed_transcript_batch_capability();
  }
  std::optional<std::size_t> FixedTranscriptWindowStorageBytes(
      std::size_t elements, std::size_t width) const override {
    return delegate_.FixedTranscriptWindowStorageBytes(elements, width);
  }
  std::optional<std::size_t> FixedTranscriptWaveWindowStorageBytes(
      std::size_t elements, std::size_t width) const override {
    return delegate_.FixedTranscriptWaveWindowStorageBytes(elements, width);
  }
  PreparedFixedTranscriptBatchResult ExchangePreparedFixedTranscript(
      const CollectiveTranscriptIntentV1 &intent,
      const FixedTranscriptFrameProvider &provider,
      FixedTranscriptBatchWorkspace workspace) override {
    payload_started_ = true;
    return delegate_.ExchangePreparedFixedTranscript(
        intent, provider, std::move(workspace));
  }
  PreparedFixedTranscriptWaveResult PrepareFixedTranscriptWave(
      const std::vector<FixedTranscriptWavePreparationView> &panels) override {
    return delegate_.PrepareFixedTranscriptWave(panels);
  }
  PreparedFixedTranscriptBatchResult
  ExchangePreparedFixedTranscriptWavePanel(
      PreparedFixedTranscriptWaveSession &session,
      const std::size_t panel_ordinal,
      const CollectiveTranscriptIntentV1 &intent,
      const FixedTranscriptFrameProvider &provider) override {
    payload_started_ = true;
    return delegate_.ExchangePreparedFixedTranscriptWavePanel(
        session, panel_ordinal, intent, provider);
  }

  bool payload_started() const noexcept { return payload_started_; }
  bool numerical_window_open() const noexcept {
    return numerical_window_open_;
  }
  const std::optional<DistributedFailureRecord> &last_failure() const noexcept {
    return last_failure_;
  }

 private:
  CollectiveTransport &delegate_;
  bool payload_started_ = false;
  bool numerical_window_open_ = false;
  std::optional<DistributedFailureRecord> last_failure_;
};

bool IsWithinBlockWave(const DistributedLayerPlan &plan,
                       const DistributedExecutionWave &wave) {
  for (const auto ordinal : wave.task_ordinals()) {
    if (plan.TaskInCanonicalOrder(ordinal).kind() ==
        DistributedLayerTaskKind::kCrossBlockTwoSite) {
      return false;
    }
  }
  return true;
}

std::uint64_t WaveEntryFingerprint(
    const DistributedLayerPlan &plan,
    const DistributedExecutionWave &wave,
    const DistributedLayerExecutorOptions &options,
    const WaveEventIds &events, bool within) noexcept {
  std::uint64_t hash = UINT64_C(14695981039346656037);
  HashWord(&hash, UINT64_C(0x53414d4c59454e31));
  HashWord(&hash, plan.fingerprint());
  HashWord(&hash, wave.fingerprint());
  HashWord(&hash, options.maximum_panel_elements);
  HashWord(&hash, options.panel_compute_workers);
  HashWord(&hash, options.fully_local_workers);
  HashWord(&hash, options.panel_slot_count);
  HashWord(&hash, options.hard_memory_budget_bytes_per_rank);
  HashWord(&hash, events.entry);
  HashWord(&hash, events.planning);
  HashWord(&hash, events.execution);
  HashWord(&hash, within ? 1 : 0);
  return hash;
}

class AdaptiveObserverBinding final {
 public:
  AdaptiveObserverBinding(DistributedLazyPublishingOccurrenceExecutor &owner,
                          AdaptiveOccurrenceObserver *observer)
      : owner_(owner) {
    if (!owner_.BindAdaptiveOccurrenceObserver(observer)) {
      throw sam::local::LocalInputError(
          "cross-block executor does not support layer observation");
    }
  }
  AdaptiveObserverBinding(const AdaptiveObserverBinding &) = delete;
  AdaptiveObserverBinding &operator=(const AdaptiveObserverBinding &) =
      delete;
  ~AdaptiveObserverBinding() noexcept {
    static_cast<void>(owner_.BindAdaptiveOccurrenceObserver(nullptr));
  }

 private:
  DistributedLazyPublishingOccurrenceExecutor &owner_;
};

}  // namespace

void ExecuteDistributedLayer(
    DistributedBlockMps *state, const DistributedLayerPlan &plan,
    DistributedLayerSession *session,
    DistributedLazyPublishingOccurrenceExecutor &cross_executor,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    DistributedLayerExecutorOptions options,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  if (state == nullptr || session == nullptr || ledger == nullptr) {
    throw sam::local::LocalInputError(
        "distributed layer execution binding is invalid");
  }
  if (options.native_contained_layer_executor) {
    options.native_contained_layer_executor->Execute(state, plan, session,
        transport, options.event_id_base, performance_profile);
    return;
  }
  if (plan.waves().empty() &&
      (options.maximum_panel_elements == 0 ||
       options.panel_compute_workers > 1 ||
       options.fully_local_workers > 1 ||
       (options.panel_slot_count != 1 && options.panel_slot_count != 2) ||
       options.event_id_base == 0 ||
       state->logical_rank() != transport.logical_rank() ||
       state->world_size() != transport.logical_size())) {
    throw sam::local::LocalInputError(
        "distributed layer execution binding is invalid");
  }

#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
  if (!plan.waves().empty() && performance_profile != nullptr &&
      options.within_block_test_hooks != nullptr &&
      options.within_block_test_hooks->record_layer_profile_boundary !=
          nullptr) {
    options.within_block_test_hooks->record_layer_profile_boundary(
        options.within_block_test_hooks->context, plan.layer_ordinal(),
        performance_profile->snapshot());
  }
#endif
  for (const auto &wave : plan.waves()) {
    const auto entry_generation = state->state_generation();
    PayloadTrackingTransport tracked(transport);
    try {
      WaveEventIds events{};
      const bool events_valid =
          TryWaveEventIds(options.event_id_base, wave.ordinal(), &events);
      const bool within = IsWithinBlockWave(plan, wave);
      const bool local_entry_valid =
          events_valid && options.maximum_panel_elements != 0 &&
          options.panel_compute_workers <= 1 &&
          options.fully_local_workers <= 1 &&
          (options.panel_slot_count == 1 ||
           options.panel_slot_count == 2) &&
          !(options.panel_slot_count == 2 &&
            options.panel_compute_workers == 0 &&
            options.hard_memory_budget_bytes_per_rank == 0) &&
          state->logical_rank() == transport.logical_rank() &&
          state->world_size() == transport.logical_size() &&
          session->CanBeginWave(plan, wave, *state);
      const auto entry_key = BuildCollectiveOperationKey(
          {transport.process_group_fingerprint(),
           WaveEntryFingerprint(plan, wave, options, events, within),
           events.entry, 0, session->ExpectedWaveGeneration()});
      const auto local_entry =
          local_entry_valid
              ? NoDistributedFailure()
              : BuildDistributedFailure(
                    DistributedFailureCode::kProtocolMismatch,
                    transport.logical_rank(), entry_key.event_id(),
                    entry_key.phase_ordinal());
      const auto agreed_entry = transport.Agree(entry_key, local_entry);
      if (!agreed_entry.ok() || !local_entry_valid) {
        session->MarkFailed();
        throw sam::local::InternalFault(
            "distributed layer wave entry agreement failed");
      }
      session->BeginAgreedWave(plan, wave, *state);
      if (within) {
        std::optional<DistributedWithinBlockGateExecutionPlan> wave_plan;
        auto local_status = NoDistributedFailure();
        const auto planning_event = events.planning;
        try {
          sam::benchmark::ScopedPerformanceRegion planning_profile(
              performance_profile,
              sam::benchmark::PerformanceRegion::kWithinBlockPlan);
          const auto binding = session->BindCurrentWave(plan, wave, *state);
          DistributedWithinBlockGateOptions within_options{
              options.maximum_panel_elements,
              options.panel_compute_workers,
              options.fully_local_workers,
              options.panel_slot_count,
              events.execution};
          within_options.worker_cpu_reservation = options.worker_cpu_reservation;
          within_options.worker_cpu_roles = options.worker_cpu_roles;
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
          within_options.test_hooks = options.within_block_test_hooks;
#endif
          wave_plan.emplace(
              PlanMemoryBoundedDistributedWithinBlockGateWave(
                  *state, plan, wave, within_options,
                  options.hard_memory_budget_bytes_per_rank, &binding,
                  &transport));
        } catch (...) {
          local_status = BuildDistributedFailure(
              CurrentFailureCode(), transport.logical_rank(), planning_event,
              0);
        }
        const auto planning_key = BuildCollectiveOperationKey(
            {transport.process_group_fingerprint(), plan.fingerprint(),
             planning_event, 0, entry_generation});
        const auto agreed = transport.Agree(planning_key, local_status);
        if (!agreed.ok()) {
          if (agreed.code() == DistributedFailureCode::kResource) {
            session->MarkReplanRequired();
            throw runner::ReplanRequired(
                "distributed layer wave planning requires replanning",
                plan.layer_ordinal(), wave.ordinal(), agreed.phase_ordinal(),
                plan.fingerprint(),
                FailureFingerprint(agreed, plan.fingerprint(),
                                   wave.fingerprint()));
          }
          throw sam::local::InternalFault(
              "distributed layer wave planning agreement failed");
        }
        if (!local_status.ok() || !wave_plan.has_value()) {
          throw sam::local::InternalFault(
              "distributed layer planning accepted a local failure");
        }

        ExecuteAndCommitDistributedWithinBlockGateWave(
            state, plan, *wave_plan, tracked, ledger, performance_profile);
        if (tracked.numerical_window_open()) {
          session->NoteNumericalPayloadStarted();
        }
        session->RecordWithinWave(plan, wave, entry_generation, *state);
      } else {
        const auto ordinal = wave.task_ordinals().front();
        const auto *task = std::get_if<sam::local::CrossBlockGateTask>(
            &plan.TaskInCanonicalOrder(ordinal).authenticated_task());
        if (wave.task_ordinals().size() != 1 || task == nullptr) {
          throw sam::local::InternalFault(
              "cross-block layer wave authentication is invalid");
        }
        AdaptiveObserverBinding observer_binding(cross_executor, session);
        // This is the local occurrence/commit boundary, including its existing
        // distributed coordination. It does not claim arithmetic on spectators.
        sam::benchmark::NativeOperationMetadata apply_metadata;
        apply_metadata.frontend_boundaries = true;
        apply_metadata.kind = "apply_cross_block_occurrence";
        apply_metadata.layer = plan.layer_ordinal();
        apply_metadata.ordinal =
            plan.TaskInCanonicalOrder(ordinal).occurrence_ordinal();
        apply_metadata.block = task->right_block_id();
        apply_metadata.source_block = task->left_block_id();
        apply_metadata.selection_reason = "local_occurrence_through_commit";
        sam::benchmark::NativeOperationScope apply_operation(apply_metadata);
        auto receipt = cross_executor.ExecuteAndCommit(*task, state);
        const auto *adaptive_observation =
            cross_executor.LastAdaptiveOccurrenceCommitObservation();
        if (!receipt.valid() || adaptive_observation == nullptr) {
          throw sam::local::InternalFault(
              "cross-block layer commit observation is missing");
        }
        auto committed_observation = *adaptive_observation;
        committed_observation.logical_task_fingerprint =
            plan.TaskInCanonicalOrder(ordinal).fingerprint();
        committed_observation.occurrence_receipt_fingerprint =
            receipt.canonical_record().canonical_fingerprint();
        session->OnCommittedOccurrence(committed_observation);
      }
      session->CompleteWave(plan, *state);
    } catch (const ReplanRequired &error) {
      if (!session->committed_generations().empty() ||
          state->state_generation() != entry_generation) {
        if (session->source_anchor().memory_state_fingerprint.has_value()) {
          session->MarkFailed();
          throw sam::local::InternalFault(
              "distributed layer failed; its in-memory source has no recovery checkpoint");
        }
        session->MarkRecoveryRequired();
        throw runner::RecoveryRequired(
            "distributed layer cannot replan after an earlier commit",
            session->source_anchor().completed_layer_count,
            session->source_anchor().state_generation,
            session->source_anchor().checkpoint_fingerprint);
      }
      session->MarkReplanRequired();
      throw runner::ReplanRequired(
          "distributed occurrence requires replanning", plan.layer_ordinal(),
          wave.ordinal(), error.agreed_failure_phase(),
          error.selected_plan_fingerprint(), error.feedback_fingerprint());
    } catch (const runner::ReplanRequired &) {
      if (!session->committed_generations().empty() ||
          state->state_generation() != entry_generation) {
        if (session->source_anchor().memory_state_fingerprint.has_value()) {
          session->MarkFailed();
          throw sam::local::InternalFault(
              "distributed layer failed; its in-memory source has no recovery checkpoint");
        }
        session->MarkRecoveryRequired();
        throw runner::RecoveryRequired(
            "distributed layer cannot replan after an earlier commit",
            session->source_anchor().completed_layer_count,
            session->source_anchor().state_generation,
            session->source_anchor().checkpoint_fingerprint);
      }
      throw;
    } catch (const sam::local::ResourceLimit &error) {
      if (!session->committed_generations().empty() ||
          session->current_wave_payload_started_ ||
          tracked.numerical_window_open() ||
          state->state_generation() != entry_generation) {
        if (session->source_anchor().memory_state_fingerprint.has_value()) {
          session->MarkFailed();
          throw sam::local::InternalFault(
              "distributed layer failed; its in-memory source has no recovery checkpoint");
        }
        session->MarkRecoveryRequired();
        throw runner::RecoveryRequired(
            "distributed layer resource failure requires checkpoint recovery",
            session->source_anchor().completed_layer_count,
            session->source_anchor().state_generation,
            session->source_anchor().checkpoint_fingerprint);
      }
      session->MarkReplanRequired();
      std::uint64_t feedback = UINT64_C(14695981039346656037);
      HashWord(&feedback, plan.fingerprint());
      HashWord(&feedback, wave.fingerprint());
      HashWord(&feedback, entry_generation);
      throw runner::ReplanRequired(
          error.what(), plan.layer_ordinal(), wave.ordinal(), 0,
          plan.fingerprint(), feedback);
    } catch (...) {
      if (!session->committed_generations().empty() ||
          tracked.numerical_window_open() || tracked.payload_started() ||
          state->state_generation() != entry_generation) {
        if (session->source_anchor().memory_state_fingerprint.has_value()) {
          session->MarkFailed();
          throw sam::local::InternalFault(
              "distributed layer failed; its in-memory source has no recovery checkpoint");
        }
        session->MarkRecoveryRequired();
        throw runner::RecoveryRequired(
            "distributed layer failed after numerical mutation began",
            session->source_anchor().completed_layer_count,
            session->source_anchor().state_generation,
            session->source_anchor().checkpoint_fingerprint);
      }
      session->MarkFailed();
      throw;
    }
  }
#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
  if (!plan.waves().empty() && performance_profile != nullptr &&
      options.within_block_test_hooks != nullptr &&
      options.within_block_test_hooks->record_layer_profile_boundary !=
          nullptr) {
    options.within_block_test_hooks->record_layer_profile_boundary(
        options.within_block_test_hooks->context, plan.layer_ordinal(),
        performance_profile->snapshot());
  }
#endif
}

}  // namespace sam::distributed

#include "distributed/collective_transcript.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace sam::distributed {
namespace {

std::uint64_t Mix(std::uint64_t state, std::uint64_t value) noexcept {
  state ^= value;
  return state * UINT64_C(1099511628211);
}

std::uint64_t Fingerprint(const CollectiveTranscriptIntentV1Input &input,
                          const bool include_local_resource_policy) {
  std::uint64_t result = UINT64_C(1469598103934665603);
  // Sparse pair-count certification changes the preparation wire protocol.
  result = Mix(result, UINT64_C(0x5350415253455632));  // SPARSEV2
  result = Mix(result, input.process_group_fingerprint);
  result = Mix(result, static_cast<std::uint64_t>(input.logical_size));
  result = Mix(result, input.schedule_fingerprint);
  result = Mix(result, input.provider_contract_fingerprint);
  result = Mix(result, input.event_id);
  result = Mix(result, input.state_generation);
  result = Mix(result, input.base_phase_ordinal);
  result = Mix(result, static_cast<std::uint64_t>(input.symmetric_phase_count));
  result = Mix(result, static_cast<std::uint64_t>(input.maximum_frame_elements));
  result = Mix(result, static_cast<std::uint64_t>(input.maximum_rounds));
  if (include_local_resource_policy) {
    result =
        Mix(result, static_cast<std::uint64_t>(input.maximum_inflight_frames));
  }
  return result == 0 ? UINT64_C(1) : result;
}

std::size_t ExpectedPhaseCount(std::size_t logical_size) noexcept {
  if (logical_size <= 1) return 0;
  return logical_size % 2 == 0 ? logical_size - 1 : logical_size;
}

CollectiveOperationKey BatchKey(const CollectiveTranscriptIntentV1 &intent,
                                std::uint64_t phase) {
  return BuildCollectiveOperationKey(
      {intent.process_group_fingerprint(), intent.protocol_fingerprint(),
       intent.event_id(), phase, intent.state_generation()});
}

DistributedFailureRecord ProtocolFailure(
    const CollectiveTransport &transport,
    const CollectiveTranscriptIntentV1 &intent, std::uint64_t phase) {
  return BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,
                                 transport.logical_rank(), intent.event_id(),
                                 phase);
}

}  // namespace

CollectiveTranscriptIntentV1 BuildCollectiveTranscriptIntentV1(
    const CollectiveTranscriptIntentV1Input input) {
  if (input.process_group_fingerprint == 0 || input.logical_size == 0 ||
      input.schedule_fingerprint == 0 ||
      input.provider_contract_fingerprint == 0 ||
      input.symmetric_phase_count != ExpectedPhaseCount(input.logical_size) ||
      input.maximum_frame_elements == 0 ||
      input.maximum_inflight_frames == 0) {
    throw sam::local::LocalInputError(
        "fixed transcript intent identity or shape is invalid");
  }
  if (input.logical_size >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      input.symmetric_phase_count >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) -
              (input.logical_size > 1 ? 2 : 0) ||
      input.maximum_inflight_frames >
          static_cast<std::size_t>(
              std::numeric_limits<std::uint64_t>::max()) ||
      input.base_phase_ordinal == std::numeric_limits<std::uint64_t>::max()) {
    throw sam::local::ResourceLimit(
        "fixed transcript intent exceeds wire limits");
  }
  static_cast<void>(sam::local::CheckedMultiply(
      {input.maximum_frame_elements, sizeof(sam::Complex)}));
  static_cast<void>(sam::local::CheckedMultiply(
      {input.maximum_frame_elements, input.maximum_rounds,
       sizeof(sam::Complex)}));
  return CollectiveTranscriptIntentV1(
      input, Fingerprint(input, true), Fingerprint(input, false));
}

FixedTranscriptBatchWorkspace::FixedTranscriptBatchWorkspace(
    const CollectiveTranscriptIntentV1 &intent)
    : bound_intent_fingerprint_(intent.fingerprint()),
      phase_count_(intent.symmetric_phase_count()),
      wire_word_count_(phase_count_ + (intent.logical_size() > 1 ? 2 : 0)),
      consumed_(false),
      local_counts_bound_(false),
      local_phase_counts_(wire_word_count_),
      reduced_phase_counts_(wire_word_count_),
      nonempty_phase_ordinals_(phase_count_), phase_repeats_(phase_count_),
      round_prefixes_(phase_count_ + 1) {}

std::size_t FixedTranscriptBatchDynamicStorageBytes(std::size_t logical_size) {
  if (logical_size == 0 || logical_size >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw sam::local::LocalInputError("invalid transcript storage group size");
  }
  const auto phases = ExpectedPhaseCount(logical_size);
  const auto words = sam::local::CheckedAdd(
      {phases, logical_size > 1 ? std::size_t{2} : std::size_t{0}});
  return sam::local::CheckedAdd(
      {sam::local::CheckedMultiply({words, std::size_t{2}, sizeof(std::uint64_t)}),
       sam::local::CheckedMultiply({phases, std::size_t{2}, sizeof(std::size_t)}),
       sam::local::CheckedMultiply({phases + 1, sizeof(std::size_t)})});
}

std::size_t FixedTranscriptWaveAggregateStorageBytes(
    std::size_t logical_size, std::size_t panel_count) {
  // Reuse the same rank-domain validation as prepared batches.
  static_cast<void>(FixedTranscriptBatchDynamicStorageBytes(logical_size));
  if (panel_count == 0) return 0;
  const auto words = sam::local::CheckedAdd(
      {ExpectedPhaseCount(logical_size), logical_size > 1 ? std::size_t{2} : std::size_t{0}});
  return sam::local::CheckedAdd({
      sam::local::CheckedMultiply({panel_count, words, std::size_t{2}, sizeof(std::uint64_t)}),
      sam::local::CheckedMultiply({sam::local::CheckedAdd({panel_count, std::size_t{1}}), sizeof(std::size_t)})});
}

FixedTranscriptBatchWorkspace PrepareFixedTranscriptBatchWorkspace(
    const CollectiveTranscriptIntentV1 &intent) {
  return FixedTranscriptBatchWorkspace(intent);
}

FixedTranscriptBatchWorkspace PrepareFixedTranscriptBatchWorkspace(
    const CollectiveTranscriptIntentV1 &intent,
    const FixedTranscriptFrameProvider &provider,
    const std::size_t logical_rank) {
  auto workspace = PrepareFixedTranscriptBatchWorkspace(intent);
  const bool provider_valid =
      logical_rank < intent.logical_size() &&
      provider.provider_contract_fingerprint() ==
          intent.provider_contract_fingerprint() &&
      provider.phase_count() == intent.symmetric_phase_count() &&
      provider.valid_for(intent, logical_rank);
  if (!provider_valid ||
      !detail::FixedTranscriptBatchWorkspaceAccess::BindLocalCounts(
          &workspace, intent, provider)) {
    throw sam::local::LocalInputError(
        "fixed transcript wave batch preflight is invalid");
  }
  return workspace;
}

FixedTranscriptBatchResult RunFixedTranscriptBatch(
    CollectiveTransport &transport, const CollectiveTranscriptIntentV1 &intent,
    const FixedTranscriptFrameProvider *provider,
    std::optional<FixedTranscriptBatchWorkspace> workspace,
    const DistributedFailureRecord &local_preflight_status) {
  DistributedFailureRecord readiness = local_preflight_status;
  if (readiness.ok()) {
    const bool supported = SupportsPreparedFixedTranscript(
        transport.fixed_transcript_batch_capability());
    const bool identity_matches =
        transport.process_group_fingerprint() ==
            intent.process_group_fingerprint() &&
        transport.logical_size() == intent.logical_size() &&
        transport.logical_rank() < transport.logical_size();
    const bool provider_valid =
        provider != nullptr &&
        provider->provider_contract_fingerprint() ==
            intent.provider_contract_fingerprint() &&
        provider->phase_count() == intent.symmetric_phase_count() &&
        provider->valid_for(intent, transport.logical_rank());
    const bool workspace_valid =
        workspace.has_value() && workspace->bound_to(intent);
    const bool counts_valid =
        workspace_valid && provider_valid &&
        detail::FixedTranscriptBatchWorkspaceAccess::BindLocalCounts(
            &*workspace, intent, *provider);
    if (!supported || !identity_matches || !provider_valid ||
        !workspace_valid || !counts_valid) {
      readiness =
          ProtocolFailure(transport, intent, intent.base_phase_ordinal());
    }
  }

  const auto readiness_key =
      BatchKey(intent, intent.base_phase_ordinal());
  const auto agreed_readiness = transport.Agree(readiness_key, readiness);
  if (!agreed_readiness.ok()) {
    return {agreed_readiness, std::nullopt, {}};
  }

  auto prepared = transport.ExchangePreparedFixedTranscript(
      intent, *provider, std::move(*workspace));
  if (prepared.local_status.ok() && !prepared.transcript.has_value()) {
    prepared.local_status = ProtocolFailure(
        transport, intent, intent.base_phase_ordinal() + UINT64_C(1));
  }
  const auto final_key =
      BatchKey(intent, intent.base_phase_ordinal() + UINT64_C(1));
  auto agreed = transport.Agree(final_key, prepared.local_status);
  return {agreed, std::move(prepared.transcript), prepared.statistics};
}

}  // namespace sam::distributed

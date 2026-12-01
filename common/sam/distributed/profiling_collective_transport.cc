#include "distributed/profiling_collective_transport.h"

#include "distributed/collective_transcript.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

namespace sam::distributed {
namespace {

std::size_t ObservedProduct(const std::size_t left,
                            const std::size_t right) noexcept {
  if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
    return std::numeric_limits<std::size_t>::max();
  }
  return left * right;
}

std::size_t OutboundBytes(
    const std::optional<OutboundTransferFrameView> &outbound) noexcept {
  return outbound.has_value()
             ? ObservedProduct(outbound->identity.element_count,
                               sizeof(sam::Complex))
             : 0;
}

std::size_t InboundBytes(
    const std::optional<InboundTransferFrameView> &inbound) noexcept {
  return inbound.has_value()
             ? ObservedProduct(inbound->identity.element_count,
                               sizeof(sam::Complex))
             : 0;
}

}  // namespace

ProfilingCollectiveTransport::ProfilingCollectiveTransport(
    CollectiveTransport &delegate,
    sam::benchmark::PerformanceProfileRecorder &recorder) noexcept
    : delegate_(delegate), recorder_(recorder) {}

std::size_t ProfilingCollectiveTransport::logical_rank() const noexcept {
  return delegate_.logical_rank();
}

std::size_t ProfilingCollectiveTransport::logical_size() const noexcept {
  return delegate_.logical_size();
}

std::uint64_t ProfilingCollectiveTransport::process_group_fingerprint() const
    noexcept {
  return delegate_.process_group_fingerprint();
}

DistributedFailureRecord ProfilingCollectiveTransport::Agree(
    const CollectiveOperationKey &key,
    const DistributedFailureRecord &local_status) {
  const auto begin = recorder_.Now();
  try {
    auto result = delegate_.Agree(key, local_status);
    recorder_.RecordSemantic(
        sam::benchmark::SemanticTransportOperation::kAgree, begin,
        recorder_.Now(), 0, 0, key.event_id(), key.phase_ordinal());
    return result;
  } catch (...) {
    recorder_.RecordSemantic(
        sam::benchmark::SemanticTransportOperation::kAgree, begin,
        recorder_.Now(), 0, 0, key.event_id(), key.phase_ordinal());
    throw;
  }
}

void ProfilingCollectiveTransport::Exchange(
    const CollectiveOperationKey &key,
    const std::optional<OutboundTransferFrameView> &outbound,
    const std::optional<InboundTransferFrameView> &inbound) {
  const std::size_t outbound_bytes = OutboundBytes(outbound);
  const std::size_t inbound_bytes = InboundBytes(inbound);
  const auto begin = recorder_.Now();
  try {
    delegate_.Exchange(key, outbound, inbound);
    recorder_.RecordSemantic(
        sam::benchmark::SemanticTransportOperation::kExchange, begin,
        recorder_.Now(), outbound_bytes, inbound_bytes, key.event_id(),
        key.phase_ordinal());
  } catch (...) {
    recorder_.RecordSemantic(
        sam::benchmark::SemanticTransportOperation::kExchange, begin,
        recorder_.Now(), outbound_bytes, inbound_bytes, key.event_id(),
        key.phase_ordinal());
    throw;
  }
}

void ProfilingCollectiveTransport::ExchangeValidatedPayload(
    const CollectiveOperationKey &key,
    const std::optional<OutboundTransferFrameView> &outbound,
    const std::optional<InboundTransferFrameView> &inbound) {
  const std::size_t outbound_bytes = OutboundBytes(outbound);
  const std::size_t inbound_bytes = InboundBytes(inbound);
  const auto begin = recorder_.Now();
  try {
    delegate_.ExchangeValidatedPayload(key, outbound, inbound);
    recorder_.RecordSemantic(
        sam::benchmark::SemanticTransportOperation::kExchange, begin,
        recorder_.Now(), outbound_bytes, inbound_bytes, key.event_id(),
        key.phase_ordinal());
  } catch (...) {
    recorder_.RecordSemantic(
        sam::benchmark::SemanticTransportOperation::kExchange, begin,
        recorder_.Now(), outbound_bytes, inbound_bytes, key.event_id(),
        key.phase_ordinal());
    throw;
  }
}

FixedMetadataWords ProfilingCollectiveTransport::ExchangeFixedWords(
    const CollectiveOperationKey &key,
    const FixedMetadataWords &local_words,
    const std::size_t words_per_rank) {
  const std::size_t outbound_bytes =
      ObservedProduct(local_words.size(), sizeof(std::uint64_t));
  const std::size_t inbound_bytes =
      ObservedProduct(ObservedProduct(logical_size(), words_per_rank),
                      sizeof(std::uint64_t));
  const auto begin = recorder_.Now();
  try {
    auto result = delegate_.ExchangeFixedWords(key, local_words, words_per_rank);
    recorder_.RecordSemantic(
        sam::benchmark::SemanticTransportOperation::kExchangeFixedWords,
        begin, recorder_.Now(), outbound_bytes, inbound_bytes, key.event_id(),
        key.phase_ordinal());
    return result;
  } catch (...) {
    recorder_.RecordSemantic(
        sam::benchmark::SemanticTransportOperation::kExchangeFixedWords,
        begin, recorder_.Now(), outbound_bytes, inbound_bytes, key.event_id(),
        key.phase_ordinal());
    throw;
  }
}

FixedTranscriptBatchCapability
ProfilingCollectiveTransport::fixed_transcript_batch_capability() const
    noexcept {
  return delegate_.fixed_transcript_batch_capability();
}

PreparedFixedTranscriptBatchResult
ProfilingCollectiveTransport::ExchangePreparedFixedTranscript(
    const CollectiveTranscriptIntentV1 &intent,
    const FixedTranscriptFrameProvider &provider,
    FixedTranscriptBatchWorkspace workspace) {
  const auto begin = recorder_.Now();
  auto result = delegate_.ExchangePreparedFixedTranscript(
      intent, provider, std::move(workspace));
  recorder_.RecordSemanticBatch(
      sam::benchmark::SemanticTransportOperation::kExchange,
      result.statistics.scheduled_pair_rounds, begin, recorder_.Now(),
      result.statistics.outbound_payload_bytes,
      result.statistics.inbound_payload_bytes, intent.event_id(),
      intent.base_phase_ordinal());
  return result;
}

PreparedFixedTranscriptWaveResult
ProfilingCollectiveTransport::PrepareFixedTranscriptWave(
    const std::vector<FixedTranscriptWavePreparationView> &panels) {
  return delegate_.PrepareFixedTranscriptWave(panels);
}

PreparedFixedTranscriptBatchResult
ProfilingCollectiveTransport::ExchangePreparedFixedTranscriptWavePanel(
    PreparedFixedTranscriptWaveSession &session,
    const std::size_t panel_ordinal,
    const CollectiveTranscriptIntentV1 &intent,
    const FixedTranscriptFrameProvider &provider) {
  const auto begin = recorder_.Now();
  auto result = delegate_.ExchangePreparedFixedTranscriptWavePanel(
      session, panel_ordinal, intent, provider);
  recorder_.RecordSemanticBatch(
      sam::benchmark::SemanticTransportOperation::kExchange,
      result.statistics.scheduled_pair_rounds, begin, recorder_.Now(),
      result.statistics.outbound_payload_bytes,
      result.statistics.inbound_payload_bytes, intent.event_id(),
      intent.base_phase_ordinal());
  return result;
}

}  // namespace sam::distributed

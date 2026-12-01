#ifndef SAM_DISTRIBUTED_PROFILING_COLLECTIVE_TRANSPORT_H_
#define SAM_DISTRIBUTED_PROFILING_COLLECTIVE_TRANSPORT_H_

#include "benchmark/performance_profile.h"
#include "distributed/collective_transport.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace sam::distributed {

/// Observation-only decorator that forwards every semantic call exactly once.
class ProfilingCollectiveTransport final : public CollectiveTransport {
 public:
  ProfilingCollectiveTransport(
      CollectiveTransport &delegate,
      sam::benchmark::PerformanceProfileRecorder &recorder) noexcept;

  std::size_t logical_rank() const noexcept override;
  std::size_t logical_size() const noexcept override;
  std::uint64_t process_group_fingerprint() const noexcept override;
  DistributedFailureRecord Agree(
      const CollectiveOperationKey &key,
      const DistributedFailureRecord &local_status) override;
  void Exchange(
      const CollectiveOperationKey &key,
      const std::optional<OutboundTransferFrameView> &outbound,
      const std::optional<InboundTransferFrameView> &inbound) override;
  void ExchangeValidatedPayload(
      const CollectiveOperationKey &key,
      const std::optional<OutboundTransferFrameView> &outbound,
      const std::optional<InboundTransferFrameView> &inbound) override;
  bool supports_direct_fixed_word_broadcast() const noexcept override {
    return delegate_.supports_direct_fixed_word_broadcast();
  }
  void BroadcastFixedWords(const CollectiveOperationKey &key,
      std::size_t root, FixedMetadataWords &words) override {
    delegate_.BroadcastFixedWords(key, root, words);
  }
  FixedMetadataWords ExchangeFixedWords(
      const CollectiveOperationKey &key,
      const FixedMetadataWords &local_words,
      std::size_t words_per_rank) override;
  FixedTranscriptBatchCapability fixed_transcript_batch_capability()
      const noexcept override;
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
      FixedTranscriptBatchWorkspace workspace) override;
  PreparedFixedTranscriptWaveResult PrepareFixedTranscriptWave(
      const std::vector<FixedTranscriptWavePreparationView> &panels) override;
  PreparedFixedTranscriptBatchResult
  ExchangePreparedFixedTranscriptWavePanel(
      PreparedFixedTranscriptWaveSession &session, std::size_t panel_ordinal,
      const CollectiveTranscriptIntentV1 &intent,
      const FixedTranscriptFrameProvider &provider) override;

 private:
  CollectiveTransport &delegate_;
  sam::benchmark::PerformanceProfileRecorder &recorder_;
};

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_PROFILING_COLLECTIVE_TRANSPORT_H_

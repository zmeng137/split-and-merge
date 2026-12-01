#ifndef SAM_PLATFORM_MPI_COLLECTIVE_TRANSPORT_H_
#define SAM_PLATFORM_MPI_COLLECTIVE_TRANSPORT_H_

#include "distributed/collective_transport.h"
#include "distributed/process_group_placement.h"

#include <mpi.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::platform {
class MpiFactorRunAccess;

namespace detail {
class MpiCoreConstructionProcessGroupAccess;
class ScalapackProcessGroupAccess;
class GenericFactoryProcessGroupAccess;
class MpiResidentFactorPairProcessGroupAccess;
class ScalarFactorOutputProcessGroupAccess;
class MpiTransportFactoryAccess;
class MpiNativeFactorNormProcessGroupAccess;
}

#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
namespace detail {
class MpiTransportTestPeer;
}
#endif

/// MPI-backed owner of one immutable logical process group.
///
/// The factory borrows its world communicator only while it executes its
/// world-collective construction protocol; it never frees or stores that
/// communicator. Every member receives one derived communicator. Members must
/// destroy or move-assign adapters in the same group-collective order before
/// MPI_Finalize, because destruction frees that derived communicator exactly
/// once. Move assignment first releases the destination's derived communicator
/// and transfers the source ownership; an adapter must not outlive MPI.
/// Nonmembers receive nullptr and own no communicator.
class MpiCollectiveTransport final
    : public sam::distributed::CollectiveTransport {
 public:
  MpiCollectiveTransport(MpiCollectiveTransport &&) noexcept;
  MpiCollectiveTransport &operator=(MpiCollectiveTransport &&) noexcept;
  MpiCollectiveTransport(const MpiCollectiveTransport &) = delete;
  MpiCollectiveTransport &operator=(const MpiCollectiveTransport &) = delete;
  ~MpiCollectiveTransport() override;

  std::size_t logical_rank() const noexcept override;
  std::size_t logical_size() const noexcept override;
  std::uint64_t process_group_fingerprint() const noexcept override;
  sam::benchmark::PerformanceProfileRecorder *performance_profile_recorder()
      const noexcept;
  sam::distributed::DistributedFailureRecord Agree(
      const sam::distributed::CollectiveOperationKey &key,
      const sam::distributed::DistributedFailureRecord &local_status) override;
  /// Completes one fully synchronous framed exchange before returning.
  ///
  /// The supplied frame views are borrowed only for this call.  Header words,
  /// fixed-size nonblocking request slots, and payload byte cursors are all
  /// stack-owned by the call; `MPI_Waitall` completes every posted request
  /// before any borrowed payload or writeback pointer can become invalid.
  /// Recoverable frame/header/digest failures first reach rank-wide agreement
  /// and then throw uniformly rather than leaving a peer in a later phase.
  void Exchange(
      const sam::distributed::CollectiveOperationKey &key,
      const std::optional<sam::distributed::OutboundTransferFrameView> &outbound,
      const std::optional<sam::distributed::InboundTransferFrameView> &inbound)
      override;
  void ExchangeValidatedPayload(
      const sam::distributed::CollectiveOperationKey &key,
      const std::optional<sam::distributed::OutboundTransferFrameView> &outbound,
      const std::optional<sam::distributed::InboundTransferFrameView> &inbound)
      override;
  sam::distributed::FixedMetadataWords ExchangeFixedWords(
      const sam::distributed::CollectiveOperationKey &key,
      const sam::distributed::FixedMetadataWords &local_words,
      std::size_t words_per_rank) override;
  void ExchangeRoutedBytes(const sam::distributed::CollectiveOperationKey &key,
      const std::uint8_t *outbound, std::size_t outbound_bytes,
      const std::vector<std::size_t> &offsets, std::uint8_t *scratch,
      std::size_t scratch_bytes,
      const std::function<void(const std::uint8_t *, std::size_t)> &consume) override;
  bool supports_direct_fixed_word_broadcast() const noexcept override {
    return true;
  }
  void BroadcastFixedWords(const sam::distributed::CollectiveOperationKey &key,
      std::size_t root, sam::distributed::FixedMetadataWords &words) override;
  sam::distributed::FixedTranscriptBatchCapability
  fixed_transcript_batch_capability() const noexcept override;
  std::optional<std::size_t> FixedTranscriptWindowStorageBytes(
      std::size_t maximum_frame_elements,
      std::size_t maximum_inflight_frames) const override;
  std::optional<std::size_t> FixedTranscriptWaveWindowStorageBytes(
      std::size_t maximum_frame_elements,
      std::size_t maximum_inflight_frames) const override;
  sam::distributed::PreparedFixedTranscriptBatchResult
  ExchangePreparedFixedTranscript(
      const sam::distributed::CollectiveTranscriptIntentV1 &intent,
      const sam::distributed::FixedTranscriptFrameProvider &provider,
      sam::distributed::FixedTranscriptBatchWorkspace workspace) override;
  sam::distributed::PreparedFixedTranscriptWaveResult
  PrepareFixedTranscriptWave(
      const std::vector<sam::distributed::FixedTranscriptWavePreparationView>
          &panels) override;
  sam::distributed::PreparedFixedTranscriptBatchResult
  ExchangePreparedFixedTranscriptWavePanel(
      sam::distributed::PreparedFixedTranscriptWaveSession &session,
      std::size_t panel_ordinal,
      const sam::distributed::CollectiveTranscriptIntentV1 &intent,
      const sam::distributed::FixedTranscriptFrameProvider &provider) override;

 private:
  void ExchangeImpl(
      const sam::distributed::CollectiveOperationKey &key,
      std::optional<sam::distributed::OutboundTransferFrameView> outbound,
      const std::optional<sam::distributed::InboundTransferFrameView> &inbound,
      bool compute_sender_digest);
  class Impl;
  sam::distributed::PreparedFixedTranscriptBatchResult
  ExchangePreparedFixedTranscriptImpl(
      const sam::distributed::CollectiveTranscriptIntentV1 &intent,
      const sam::distributed::FixedTranscriptFrameProvider &provider,
      std::optional<sam::distributed::FixedTranscriptBatchWorkspace> workspace,
      sam::distributed::PreparedFixedTranscriptWaveSession *wave_session,
      std::size_t panel_ordinal);
  explicit MpiCollectiveTransport(std::unique_ptr<Impl> impl) noexcept;
  friend std::unique_ptr<MpiCollectiveTransport> BuildMpiCollectiveTransport(
      MPI_Comm world,
      const sam::distributed::ProcessGroupPlacement &placement,
      std::size_t maximum_mpi_byte_count,
      sam::benchmark::PerformanceProfileRecorder *recorder);
  MPI_Comm BorrowGroupCommunicatorForScalapack() const noexcept;
  MPI_Comm BorrowGroupCommunicatorForCoreConstruction() const noexcept;
  friend class detail::MpiCoreConstructionProcessGroupAccess;
  friend class detail::ScalapackProcessGroupAccess;
  friend class detail::GenericFactoryProcessGroupAccess;
  friend class detail::MpiResidentFactorPairProcessGroupAccess;
  friend class detail::ScalarFactorOutputProcessGroupAccess;
  friend class detail::MpiTransportFactoryAccess;
  friend class MpiFactorRunAccess;
  friend class detail::MpiNativeFactorNormProcessGroupAccess;

 std::unique_ptr<Impl> impl_;
#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
  friend class detail::MpiTransportTestPeer;
#endif
};

#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
/// Test-only peer for deterministic wire corruption and request completion.
/// This declaration exists only in the MPI focused-test composition target.
class detail::MpiTransportTestPeer {
 public:
  static void CorruptTransmittedEvent(MpiCollectiveTransport *transport);
  static void CorruptReceivedDigest(MpiCollectiveTransport *transport);
  static void OmitExplicitWaitOnce(MpiCollectiveTransport *transport);
  static void CorruptBatchHeaderPresent(MpiCollectiveTransport *transport,
                                        std::size_t sequence);
  static void CorruptBatchHeaderStatus(MpiCollectiveTransport *transport,
                                       std::size_t sequence);
  static void CorruptBatchHeaderPhase(MpiCollectiveTransport *transport,
                                      std::size_t sequence);
  static void CorruptBatchHeaderSequence(MpiCollectiveTransport *transport,
                                         std::size_t sequence);
  static void CorruptBatchHeaderDigest(MpiCollectiveTransport *transport,
                                       std::size_t sequence);
  static void CorruptBatchHeaderCount(MpiCollectiveTransport *transport,
                                      std::size_t sequence);
  static void CorruptWindowBundleIdentity(MpiCollectiveTransport *transport,
                                          std::size_t sequence);
  static void CorruptWindowBundleEntryCount(
      MpiCollectiveTransport *transport, std::size_t sequence);
  static void CorruptWindowBundleDecisionIdentity(
      MpiCollectiveTransport *transport, std::size_t sequence);
  static void CorruptBatchReceivedPayloadNonfinite(
      MpiCollectiveTransport *transport, std::size_t sequence);
  static void ResetRouteManifestBroadcastCount(MpiCollectiveTransport *transport);
  static std::size_t route_manifest_broadcast_count(
      const MpiCollectiveTransport &transport);
  static std::size_t fallback_wait_pairs(
      const MpiCollectiveTransport &transport);
};
#endif

/// Builds a process-group adapter from a caller-initialized borrowed communicator.
///
/// Every world rank calls this function in the same order. The supplied world
/// communicator remains caller-owned; a non-null result owns only its derived
/// group communicator and follows MpiCollectiveTransport's destruction rules.
std::unique_ptr<MpiCollectiveTransport> BuildMpiCollectiveTransport(
    MPI_Comm world, const sam::distributed::ProcessGroupPlacement &placement,
    std::size_t maximum_mpi_byte_count =
        static_cast<std::size_t>(std::numeric_limits<int>::max()),
    sam::benchmark::PerformanceProfileRecorder *recorder = nullptr);

// Selects only members of the already authenticated parent communicator.
// Owner IDs are PARENT logical ranks; their order becomes subgroup rank order.
// All parent members enter, including nonowners. No resources are invented or
// reallocated. Invalid/asymmetric metadata rejects collectively before split.
std::unique_ptr<MpiCollectiveTransport> BuildMpiOwnerSubgroupTransport(
    MpiCollectiveTransport& parent,const std::string& group_id,
    const std::vector<std::size_t>& owner_cycle,
    std::size_t maximum_mpi_byte_count=static_cast<std::size_t>(std::numeric_limits<int>::max()));

// Actual communicator construction from rank order only; no inventory/quota claim.
std::unique_ptr<MpiCollectiveTransport> BuildMpiRankOrderTransport(
    MPI_Comm world,const std::string& group_id,
    const std::vector<std::size_t>& world_ranks_by_logical_rank,
    std::size_t maximum_mpi_byte_count,
    sam::benchmark::PerformanceProfileRecorder* recorder=nullptr);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_MPI_COLLECTIVE_TRANSPORT_H_

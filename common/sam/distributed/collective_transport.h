#ifndef SAM_DISTRIBUTED_COLLECTIVE_TRANSPORT_H_
#define SAM_DISTRIBUTED_COLLECTIVE_TRANSPORT_H_

#include "contracts/sam_types.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <functional>
#include <optional>
#include <vector>

namespace sam::distributed {

class CollectiveTranscriptIntentV1;
class FixedTranscriptFrameProvider;
class FixedTranscriptBatchWorkspace;
struct PreparedFixedTranscriptBatchResult;
enum class FixedTranscriptBatchCapability : std::uint8_t;

/// Opaque move-only authority for one transport-owned prepared wave.
class PreparedFixedTranscriptWaveSession {
 public:
  virtual ~PreparedFixedTranscriptWaveSession() = default;
  PreparedFixedTranscriptWaveSession(
      const PreparedFixedTranscriptWaveSession &) = delete;
  PreparedFixedTranscriptWaveSession &operator=(
      const PreparedFixedTranscriptWaveSession &) = delete;

 protected:
  PreparedFixedTranscriptWaveSession() = default;
};

/// Borrowed panel preparation consumed synchronously by wave preparation.
struct FixedTranscriptWavePreparationView {
  const CollectiveTranscriptIntentV1 *intent;
  FixedTranscriptBatchWorkspace *workspace;
};

/// Stable, rank-wide failure categories for one collective operation.
enum class DistributedFailureCode : std::uint8_t {
  kNone = 0,
  kShape = 1,
  kResource = 2,
  kNonFinite = 3,
  kBackend = 4,
  kProtocolMismatch = 5,
  kTransportFatal = 6,
};

/// Immutable inputs that identify one ordered collective operation.
struct CollectiveOperationKeyInput {
  std::uint64_t process_group_fingerprint;
  std::uint64_t schedule_fingerprint;
  std::uint64_t event_id;
  std::uint64_t phase_ordinal;
  std::uint64_t state_generation;
};

/// Immutable protocol key whose values must agree on every logical rank.
class CollectiveOperationKey final {
 public:
  /// Returns the frozen process-group identity.
  std::uint64_t process_group_fingerprint() const noexcept;
  /// Returns the frozen redistribution schedule identity.
  std::uint64_t schedule_fingerprint() const noexcept;
  /// Returns the ordered event identifier.
  std::uint64_t event_id() const noexcept;
  /// Returns the event phase within its protocol state machine.
  std::uint64_t phase_ordinal() const noexcept;
  /// Returns the immutable source-state generation.
  std::uint64_t state_generation() const noexcept;
  /// Returns a deterministic fingerprint of all five protocol fields.
  std::uint64_t fingerprint() const noexcept;

 private:
  explicit CollectiveOperationKey(CollectiveOperationKeyInput input,
                                  std::uint64_t fingerprint) noexcept;
  friend CollectiveOperationKey BuildCollectiveOperationKey(
      CollectiveOperationKeyInput input);

  CollectiveOperationKeyInput input_;
  std::uint64_t fingerprint_;
};

/// Builds one immutable key; all input fields participate in its fingerprint.
CollectiveOperationKey BuildCollectiveOperationKey(
    CollectiveOperationKeyInput input);

/// Immutable consensus result for an operation phase.
class DistributedFailureRecord final {
 public:
  /// Reports whether this is the rank-wide success record.
  bool ok() const noexcept;
  /// Returns the stable result category.
  DistributedFailureCode code() const noexcept;
  /// Returns the first failing logical rank, or the success sentinel.
  std::size_t logical_rank() const noexcept;
  /// Returns the failed event identifier.
  std::uint64_t event_id() const noexcept;
  /// Returns the failed phase ordinal.
  std::uint64_t phase_ordinal() const noexcept;

 private:
  DistributedFailureRecord(DistributedFailureCode code,
                           std::size_t logical_rank,
                           std::uint64_t event_id,
                           std::uint64_t phase_ordinal) noexcept;
  friend DistributedFailureRecord NoDistributedFailure() noexcept;
  friend DistributedFailureRecord BuildDistributedFailure(
      DistributedFailureCode code, std::size_t logical_rank,
      std::uint64_t event_id, std::uint64_t phase_ordinal);

  DistributedFailureCode code_;
  std::size_t logical_rank_;
  std::uint64_t event_id_;
  std::uint64_t phase_ordinal_;
};

/// Sentinel logical rank used exclusively by a successful consensus record.
inline constexpr std::size_t kNoFailingLogicalRank =
    std::numeric_limits<std::size_t>::max();

/// Returns the canonical successful consensus record.
DistributedFailureRecord NoDistributedFailure() noexcept;
/// Builds a validated failure consensus record for one logical rank.
DistributedFailureRecord BuildDistributedFailure(
    DistributedFailureCode code, std::size_t logical_rank,
    std::uint64_t event_id, std::uint64_t phase_ordinal);

/// Result of one bounded wave-level transcript and request allocation.
struct PreparedFixedTranscriptWaveResult {
  DistributedFailureRecord local_status;
  std::unique_ptr<PreparedFixedTranscriptWaveSession> session;
};

/// One deterministic byte subrange of a contiguous Complex payload.
struct TransferByteRange {
  std::size_t byte_offset;
  std::size_t byte_count;
  std::size_t ordinal;
};

/// Returns the nonallocating number of byte subranges for one payload.
std::size_t TransferByteRangeCount(std::size_t element_count,
                                   std::size_t complex_bytes,
                                   std::size_t maximum_mpi_byte_count);
/// Builds one checked byte subrange without allocating staging storage.
TransferByteRange BuildTransferByteRange(std::size_t element_count,
                                         std::size_t complex_bytes,
                                         std::size_t maximum_mpi_byte_count,
                                         std::size_t ordinal);
/// Materializes small-test byte subranges; production callers use the primitives.
std::vector<TransferByteRange> PlanTransferByteRanges(
    std::size_t element_count, std::size_t complex_bytes,
    std::size_t maximum_mpi_byte_count);

/// Identity carried by matching outbound and inbound synchronous frame views.
struct TransferIdentity {
  std::size_t source_logical_rank;
  std::size_t destination_logical_rank;
  std::size_t frame_ordinal;
  std::size_t element_offset;
  std::size_t element_count;
};

/// Borrowed immutable payload view valid only for one synchronous Exchange call.
///
/// `payload` is null only when `identity.element_count` is zero; otherwise it
/// addresses at least that many readable `sam::Complex` objects owned by the
/// executor. The transport neither frees, retains, nor writes through it after
/// `Exchange` returns. `payload_digest` covers the exact object bytes.
struct OutboundTransferFrameView {
  TransferIdentity identity;
  const sam::Complex *payload;
  std::uint64_t payload_digest;
};

/// Borrowed mutable receive view valid only for one synchronous Exchange call.
///
/// `payload` is null only when `identity.element_count` is zero; otherwise it
/// addresses executor-owned writable capacity for exactly that many
/// `sam::Complex` objects. `sender_payload_digest` is non-null and points to
/// executor-owned POD writeback storage. The transport writes the sender's
/// digest before returning and must not retain either pointer afterwards.
struct InboundTransferFrameView {
  TransferIdentity identity;
  sam::Complex *payload;
  std::uint64_t *sender_payload_digest;
};

/// Hashes the exact object bytes of a Complex payload without numeric canonicalization.
std::uint64_t BitwiseComplexDigest(const sam::Complex *payload,
                                   std::size_t element_count);

/// Fixed-width payload-free metadata ordered by logical rank.
using FixedMetadataWords = std::vector<std::uint64_t>;

/// Validates one fixed-width metadata collective and returns its result length.
///
/// `local_word_count` must equal the immutable `words_per_rank`. The logical
/// group must be nonempty, and the returned product is checked for overflow.
std::size_t ValidateFixedMetadataWordCounts(
    std::size_t local_word_count, std::size_t words_per_rank,
    std::size_t logical_size);

/// Synchronous constrained collective interface with no exposed communicator or request.
class CollectiveTransport {
 public:
  /// Destroys a concrete adapter after every borrowed frame view has expired.
  virtual ~CollectiveTransport() = default;
  /// Returns this adapter's immutable logical rank.
  virtual std::size_t logical_rank() const noexcept = 0;
  /// Returns the immutable logical process-group size.
  virtual std::size_t logical_size() const noexcept = 0;
  /// Returns the immutable adapter process-group fingerprint.
  virtual std::uint64_t process_group_fingerprint() const noexcept = 0;
  /// Reaches rank-wide agreement before a payload operation may proceed.
  virtual DistributedFailureRecord Agree(
      const CollectiveOperationKey &key,
      const DistributedFailureRecord &local_status) = 0;
  /// Synchronously exchanges at most one outbound and inbound borrowed frame.
  virtual void Exchange(
      const CollectiveOperationKey &key,
      const std::optional<OutboundTransferFrameView> &outbound,
      const std::optional<InboundTransferFrameView> &inbound) = 0;
  /// Computes the sender digest and validates finite values, route identity and
  /// received digest, with rank-wide failure before returning. The outbound
  /// payload_digest is ignored; legacy Exchange retains its supplied-digest
  /// contract. Default adapters use a fully checked legacy fallback.
  virtual void ExchangeValidatedPayload(
      const CollectiveOperationKey &key,
      const std::optional<OutboundTransferFrameView> &outbound,
      const std::optional<InboundTransferFrameView> &inbound);
  /// Bounded personalized byte stream. Offsets has logical_size()+1 entries;
  /// each destination's bytes are contiguous. Scratch bounds any one sender,
  /// not the sum of incoming bytes. Consumer failures are agreed only after
  /// draining the round. All storage is borrowed until this call returns.
  /// Caller admits O(logical_size()) metadata in addition to both buffers.
  virtual void ExchangeRoutedBytes(const CollectiveOperationKey &key,
      const std::uint8_t *outbound, std::size_t outbound_bytes,
      const std::vector<std::size_t> &offsets, std::uint8_t *scratch,
      std::size_t scratch_bytes,
      const std::function<void(const std::uint8_t *, std::size_t)> &consume);
  /// Exchanges a bounded fixed-width metadata record from every logical rank.
  ///
  /// The key and `words_per_rank` are collective inputs and must be identical
  /// on every member. `local_words` is borrowed only for this synchronous call.
  /// The returned vector owns exactly `logical_size() * words_per_rank` words
  /// in canonical logical-rank-major order. Zero words per rank is valid.
  virtual FixedMetadataWords ExchangeFixedWords(
      const CollectiveOperationKey &key,
      const FixedMetadataWords &local_words,
      std::size_t words_per_rank) = 0;
  /// Immutable, rank-wide capability: every member must return the same value.
  /// True promises an in-place BroadcastFixedWords implementation. Legacy
  /// adapters default to singleton support and may use a caller's checked
  /// fixed-width metadata-exchange fallback for larger groups.
  virtual bool supports_direct_fixed_word_broadcast() const noexcept {
    return logical_size() == 1;
  }
  /// Broadcasts a bounded metadata buffer in place. All ranks supply the same
  /// root and word count; receivers allocate before entering this call.
  /// The base adapter supports only a singleton group; parallel adapters must
  /// override this rather than replicating an allgather of empty peer buffers.
  virtual void BroadcastFixedWords(const CollectiveOperationKey &key,
      std::size_t root, FixedMetadataWords &words);
  /// Reports whether the additive prepared point-to-point batch is available.
  virtual FixedTranscriptBatchCapability fixed_transcript_batch_capability()
      const noexcept;
  /// Allocation-free local query for additional native SAM element storage.
  /// Excludes provider/transcript storage, allocator overhead and MPI internals.
  /// Unknown implementations return nullopt; invalid capacities may throw.
  virtual std::optional<std::size_t> FixedTranscriptWindowStorageBytes(
      std::size_t, std::size_t) const { return std::nullopt; }
  /// Raw retained wave window (including W=1). For mixed panel shapes callers
  /// must admit componentwise maxima, not the maximum of individual byte sums.
  virtual std::optional<std::size_t> FixedTranscriptWaveWindowStorageBytes(
      std::size_t, std::size_t) const { return std::nullopt; }
  /// Executes a pre-readiness-prepared fixed transcript without legacy fallback.
  virtual PreparedFixedTranscriptBatchResult ExchangePreparedFixedTranscript(
      const CollectiveTranscriptIntentV1 &intent,
      const FixedTranscriptFrameProvider &provider,
      FixedTranscriptBatchWorkspace workspace);
  /// Collectively finalizes every prepared panel and allocates request storage
  /// once before the wave starts issuing point-to-point work.
  virtual PreparedFixedTranscriptWaveResult PrepareFixedTranscriptWave(
      const std::vector<FixedTranscriptWavePreparationView> &panels);
  /// Executes exactly the next panel from a prepared wave session.
  virtual PreparedFixedTranscriptBatchResult
  ExchangePreparedFixedTranscriptWavePanel(
      PreparedFixedTranscriptWaveSession &session, std::size_t panel_ordinal,
      const CollectiveTranscriptIntentV1 &intent,
      const FixedTranscriptFrameProvider &provider);
};

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_COLLECTIVE_TRANSPORT_H_

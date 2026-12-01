#include "platform/mpi_uint64_range.h"
#include "platform/mpi_collective_transport.h"

#include "benchmark/profiled_external_call.h"
#include "distributed/collective_transcript.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <array>
#include <algorithm>
#include <cmath>
#include <climits>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace sam::platform {
namespace {

constexpr int kMpiFatalExitCode = 86;
constexpr int kExchangeTag = 0;
constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

std::size_t ObservedProduct(const std::size_t left,
                            const std::size_t right) noexcept {
  if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
    return std::numeric_limits<std::size_t>::max();
  }
  return left * right;
}

template <class Operation>
int ProfileMpiCall(sam::benchmark::PerformanceProfileRecorder *recorder,
                   const sam::benchmark::NativeMpiOperation operation,
                   const std::size_t outbound_bytes,
                   const std::size_t inbound_bytes,
                   Operation &&invoke) noexcept {
  return sam::benchmark::InvokeSamMpiCall(
      recorder, operation,
      sam::benchmark::ProfileSourceSite::kMpiCollectiveTransport,
      {sam::benchmark::LogicalPayloadState::kObserved, outbound_bytes,
       inbound_bytes, sam::benchmark::UnavailableReason::kNotApplicable},
      std::forward<Operation>(invoke));
}

/// Stable, padding-free payload frame metadata encoded as eight wire words.
///
/// This type is never transmitted as a C++ object.  `WireWords` transfers its
/// fields in order as exactly eight `MPI_UINT64_T` values, so padding and ABI
/// layout never cross an MPI boundary.
struct WireTransferHeader {
  std::uint64_t event_id;
  std::uint64_t phase_ordinal;
  std::uint64_t source_logical_rank;
  std::uint64_t destination_logical_rank;
  std::uint64_t frame_ordinal;
  std::uint64_t element_offset;
  std::uint64_t element_count;
  std::uint64_t payload_digest;
};

static_assert(std::is_standard_layout_v<WireTransferHeader>);

void RequireMpiSuccessOrAbort(MPI_Comm communicator, int result,
                              const char *site);

/// Fixed, payload-free route descriptor used only before point-to-point work.
///
/// Each member broadcasts its at-most-one outbound or inbound descriptor from
/// its logical rank. The deterministic source-by-destination scan proves a
/// one-to-one exact route pairing before any `MPI_Irecv` or `MPI_Isend` call.
struct RouteManifest {
  std::uint64_t present;
  std::uint64_t source_logical_rank;
  std::uint64_t destination_logical_rank;
  std::uint64_t frame_ordinal;
  std::uint64_t element_offset;
  std::uint64_t element_count;
};

static_assert(std::is_standard_layout_v<RouteManifest>);

/// Stack-only request owner: explicit completion is the normal path.
///
/// The destructor is a fail-safe boundary for the test-only omitted-wait
/// witness: it completes any live request before its wire or payload backing
/// storage dies. Production never asks for that fallback.
class RequestPair {
 public:
  RequestPair(MPI_Comm communicator, bool *omit_explicit_wait_once,
              std::size_t *fallback_wait_pairs,
              sam::benchmark::PerformanceProfileRecorder *recorder) noexcept
      : communicator_(communicator), omit_explicit_wait_once_(omit_explicit_wait_once),
        fallback_wait_pairs_(fallback_wait_pairs), recorder_(recorder) {}
  RequestPair(const RequestPair &) = delete;
  RequestPair &operator=(const RequestPair &) = delete;
  ~RequestPair() {
    if (requests_[0] != MPI_REQUEST_NULL || requests_[1] != MPI_REQUEST_NULL) {
      if (fallback_wait_pairs_ != nullptr) ++*fallback_wait_pairs_;
      RequireMpiSuccessOrAbort(
          communicator_,
          ProfileMpiCall(
              recorder_, sam::benchmark::NativeMpiOperation::kWaitall, 0, 0,
              [&] {
                return MPI_Waitall(static_cast<int>(requests_.size()),
                                   requests_.data(), MPI_STATUSES_IGNORE);
              }),
          "MPI_Waitall(request-pair fallback)");
    }
  }

  MPI_Request *receive_slot() noexcept { return &requests_[0]; }
  MPI_Request *send_slot() noexcept { return &requests_[1]; }
  void Complete(const char *site) {
    if (omit_explicit_wait_once_ != nullptr && *omit_explicit_wait_once_) {
      *omit_explicit_wait_once_ = false;
      return;
    }
    RequireMpiSuccessOrAbort(
        communicator_,
        ProfileMpiCall(
            recorder_, sam::benchmark::NativeMpiOperation::kWaitall, 0, 0,
            [&] {
              return MPI_Waitall(static_cast<int>(requests_.size()),
                                 requests_.data(), MPI_STATUSES_IGNORE);
            }),
        site);
  }

 private:
  MPI_Comm communicator_;
  std::array<MPI_Request, 2> requests_ = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};
  bool *omit_explicit_wait_once_;
  std::size_t *fallback_wait_pairs_;
  sam::benchmark::PerformanceProfileRecorder *recorder_;
};

/// Bounded request owner backed by storage allocated before a transcript
/// window posts any request.  One owner exists per header/decision/payload
/// stage so an omitted explicit wait is completed before stage buffers are
/// inspected or reused.
class RequestBatch {
 public:
  RequestBatch(MPI_Comm communicator, std::vector<MPI_Request> *storage,
               bool *omit_explicit_wait_once,
               std::size_t *fallback_wait_batches,
               sam::benchmark::PerformanceProfileRecorder *recorder)
      : communicator_(communicator), storage_(storage),
        omit_explicit_wait_once_(omit_explicit_wait_once),
        fallback_wait_batches_(fallback_wait_batches), recorder_(recorder) {
    std::fill(storage_->begin(), storage_->end(), MPI_REQUEST_NULL);
  }
  RequestBatch(const RequestBatch &) = delete;
  RequestBatch &operator=(const RequestBatch &) = delete;
  ~RequestBatch() {
    if (!HasOutstandingRequests()) return;
    if (fallback_wait_batches_ != nullptr) ++*fallback_wait_batches_;
    Wait("MPI_Waitall(request-batch fallback)");
  }

  MPI_Request *receive_slot() { return NextSlot(nullptr); }
  MPI_Request *send_slot() { return NextSlot(nullptr); }
  MPI_Request *receive_slot(std::size_t *index) { return NextSlot(index); }
  MPI_Request *send_slot(std::size_t *index) { return NextSlot(index); }
  std::size_t used() const noexcept { return used_; }

  void Complete(const char *site) {
    if (used_ == 0) return;
    if (omit_explicit_wait_once_ != nullptr && *omit_explicit_wait_once_) {
      *omit_explicit_wait_once_ = false;
      return;
    }
    Wait(site);
  }

  template <class Completion>
  void CompleteSome(const char *site, std::vector<int> *completed_indices,
                    Completion completion, std::size_t *waitsome_calls) {
    if (used_ == 0) return;
    if (completed_indices == nullptr || completed_indices->size() < used_ ||
        waitsome_calls == nullptr) {
      std::fputs("fixed transcript Waitsome workspace is invalid\n", stderr);
      static_cast<void>(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAbort,
        sam::benchmark::ProfileSourceSite::kMpiCollectiveTransport,
        [&]() noexcept { return MPI_Abort(communicator_, kMpiFatalExitCode); }));
      std::abort();
    }
    std::size_t remaining = used_;
    while (remaining != 0) {
      int completed_count = 0;
      RequireMpiSuccessOrAbort(
          communicator_,
          ProfileMpiCall(
              recorder_, sam::benchmark::NativeMpiOperation::kWaitsome, 0, 0,
              [&] {
                return MPI_Waitsome(static_cast<int>(used_), storage_->data(),
                                    &completed_count,
                                    completed_indices->data(),
                                    MPI_STATUSES_IGNORE);
              }),
          site);
      ++*waitsome_calls;
      if (completed_count == MPI_UNDEFINED || completed_count <= 0 ||
          static_cast<std::size_t>(completed_count) > remaining) {
        std::fputs("fixed transcript Waitsome completion is invalid\n",
                   stderr);
        static_cast<void>(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAbort,
        sam::benchmark::ProfileSourceSite::kMpiCollectiveTransport,
        [&]() noexcept { return MPI_Abort(communicator_, kMpiFatalExitCode); }));
        std::abort();
      }
      remaining -= static_cast<std::size_t>(completed_count);
      for (int ordinal = 0; ordinal < completed_count; ++ordinal) {
        const int request_index = (*completed_indices)[ordinal];
        if (request_index < 0 ||
            static_cast<std::size_t>(request_index) >= used_) {
          std::fputs("fixed transcript Waitsome request index is invalid\n",
                     stderr);
          static_cast<void>(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAbort,
        sam::benchmark::ProfileSourceSite::kMpiCollectiveTransport,
        [&]() noexcept { return MPI_Abort(communicator_, kMpiFatalExitCode); }));
          std::abort();
        }
        completion(static_cast<std::size_t>(request_index));
      }
    }
  }

 private:
  MPI_Request *NextSlot(std::size_t *index) {
    if (used_ >= storage_->size()) {
      std::fputs("fixed transcript request batch exceeded capacity\n", stderr);
      static_cast<void>(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAbort,
        sam::benchmark::ProfileSourceSite::kMpiCollectiveTransport,
        [&]() noexcept { return MPI_Abort(communicator_, kMpiFatalExitCode); }));
      std::abort();
    }
    if (index != nullptr) *index = used_;
    return &(*storage_)[used_++];
  }

  bool HasOutstandingRequests() const noexcept {
    for (std::size_t index = 0; index < used_; ++index) {
      if ((*storage_)[index] != MPI_REQUEST_NULL) return true;
    }
    return false;
  }

  void Wait(const char *site) {
    RequireMpiSuccessOrAbort(
        communicator_,
        ProfileMpiCall(
            recorder_, sam::benchmark::NativeMpiOperation::kWaitall, 0, 0,
            [&] {
              return MPI_Waitall(static_cast<int>(used_), storage_->data(),
                                 MPI_STATUSES_IGNORE);
            }),
        site);
  }

  MPI_Comm communicator_;
  std::vector<MPI_Request> *storage_;
  std::size_t used_ = 0;
  bool *omit_explicit_wait_once_;
  std::size_t *fallback_wait_batches_;
  sam::benchmark::PerformanceProfileRecorder *recorder_;
};

void RequireMpiSuccessOrAbort(MPI_Comm communicator, int result,
                              const char *site) {
  if (result == MPI_SUCCESS) return;
  std::fputs("Stage 2B4-A MPI failure at ", stderr);
  std::fputs(site, stderr);
  std::fputc('\n', stderr);
  static_cast<void>(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAbort,
        sam::benchmark::ProfileSourceSite::kMpiCollectiveTransport,
        [&]() noexcept { return MPI_Abort(communicator, kMpiFatalExitCode); }));
  std::abort();
}

void HashU64(std::uint64_t value, std::uint64_t *hash) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    *hash ^= (value >> shift) & UINT64_C(0xff);
    *hash *= kFnvPrime;
  }
}

bool FitsU64(std::size_t value) noexcept {
  return value <= static_cast<std::size_t>(std::numeric_limits<std::uint64_t>::max());
}

bool FitsSizeT(std::uint64_t value) noexcept {
  return value <= static_cast<std::uint64_t>(
                      std::numeric_limits<std::size_t>::max());
}

int CheckedMpiByteCount(std::size_t byte_count) {
  if (byte_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw sam::local::InternalFault("MPI byte subframe exceeds MPI int count");
  }
  return static_cast<int>(byte_count);
}

bool HasAddressableElements(std::size_t element_count) noexcept {
  return element_count <= std::numeric_limits<std::size_t>::max() /
                              sizeof(sam::Complex);
}

bool PayloadIsFinite(const sam::Complex *payload,
                     std::size_t element_count) noexcept {
  for (std::size_t index = 0; index < element_count; ++index) {
    if (!std::isfinite(payload[index].real()) ||
        !std::isfinite(payload[index].imag())) {
      return false;
    }
  }
  return true;
}

bool FitsWire(const sam::distributed::TransferIdentity &identity) noexcept {
  return FitsU64(identity.source_logical_rank) &&
         FitsU64(identity.destination_logical_rank) &&
         FitsU64(identity.frame_ordinal) && FitsU64(identity.element_offset) &&
         FitsU64(identity.element_count);
}

bool SameIdentity(const sam::distributed::TransferIdentity &left,
                  const sam::distributed::TransferIdentity &right) noexcept {
  return left.source_logical_rank == right.source_logical_rank &&
         left.destination_logical_rank == right.destination_logical_rank &&
         left.frame_ordinal == right.frame_ordinal &&
         left.element_offset == right.element_offset &&
         left.element_count == right.element_count;
}

std::array<std::uint64_t, 6> RouteWords(const RouteManifest &route) noexcept {
  return {route.present, route.source_logical_rank,
          route.destination_logical_rank, route.frame_ordinal,
          route.element_offset, route.element_count};
}

RouteManifest DecodeRouteWords(
    const std::array<std::uint64_t, 6> &words) noexcept {
  return {words[0], words[1], words[2], words[3], words[4], words[5]};
}

RouteManifest OutboundRoute(
    const std::optional<sam::distributed::OutboundTransferFrameView> &outbound)
    noexcept {
  if (!outbound.has_value()) return {};
  const auto &identity = outbound->identity;
  return {1, static_cast<std::uint64_t>(identity.source_logical_rank),
          static_cast<std::uint64_t>(identity.destination_logical_rank),
          static_cast<std::uint64_t>(identity.frame_ordinal),
          static_cast<std::uint64_t>(identity.element_offset),
          static_cast<std::uint64_t>(identity.element_count)};
}

RouteManifest InboundRoute(
    const std::optional<sam::distributed::InboundTransferFrameView> &inbound)
    noexcept {
  if (!inbound.has_value()) return {};
  const auto &identity = inbound->identity;
  return {1, static_cast<std::uint64_t>(identity.source_logical_rank),
          static_cast<std::uint64_t>(identity.destination_logical_rank),
          static_cast<std::uint64_t>(identity.frame_ordinal),
          static_cast<std::uint64_t>(identity.element_offset),
          static_cast<std::uint64_t>(identity.element_count)};
}

bool SameRoute(const RouteManifest &left, const RouteManifest &right) noexcept {
  return left.present == right.present &&
         left.source_logical_rank == right.source_logical_rank &&
         left.destination_logical_rank == right.destination_logical_rank &&
         left.frame_ordinal == right.frame_ordinal &&
         left.element_offset == right.element_offset &&
         left.element_count == right.element_count;
}

bool RouteOwnerIsValid(const RouteManifest &route, std::size_t owner,
                       bool outbound, std::size_t logical_size) noexcept {
  if (route.present == 0) return true;
  if (route.present != 1 || !FitsSizeT(route.source_logical_rank) ||
      !FitsSizeT(route.destination_logical_rank) ||
      !FitsSizeT(route.frame_ordinal) || !FitsSizeT(route.element_offset) ||
      !FitsSizeT(route.element_count)) {
    return false;
  }
  const std::size_t source = static_cast<std::size_t>(route.source_logical_rank);
  const std::size_t destination =
      static_cast<std::size_t>(route.destination_logical_rank);
  return source < logical_size && destination < logical_size &&
         (outbound ? source == owner : destination == owner);
}

/// Executes a fixed payload-free route manifest schedule before any P2P call.
bool HasExactRouteManifestPairing(
    MPI_Comm communicator, std::size_t logical_rank, std::size_t logical_size,
    const std::optional<sam::distributed::OutboundTransferFrameView> &outbound,
    const std::optional<sam::distributed::InboundTransferFrameView> &inbound,
    std::size_t *broadcast_count,
    sam::benchmark::PerformanceProfileRecorder *recorder) {
  const RouteManifest local_outbound = OutboundRoute(outbound);
  const RouteManifest local_inbound = InboundRoute(inbound);
  bool matched = true;
  for (std::size_t source = 0; source < logical_size; ++source) {
    auto outbound_words =
        RouteWords(source == logical_rank ? local_outbound : RouteManifest{});
    RequireMpiSuccessOrAbort(
        communicator,
        ProfileMpiCall(
            recorder, sam::benchmark::NativeMpiOperation::kBcast,
            logical_rank == source
                ? ObservedProduct(outbound_words.size() * sizeof(std::uint64_t),
                                  logical_size - 1)
                : 0,
            logical_rank == source
                ? 0
                : outbound_words.size() * sizeof(std::uint64_t),
            [&] {
              return MPI_Bcast(
                  outbound_words.data(),
                  static_cast<int>(outbound_words.size()), MPI_UINT64_T,
                  static_cast<int>(source), communicator);
            }),
        "MPI_Bcast(route outbound manifest)");
    if (broadcast_count != nullptr) ++*broadcast_count;
    const RouteManifest source_outbound = DecodeRouteWords(outbound_words);
    matched = matched && RouteOwnerIsValid(source_outbound, source, true,
                                           logical_size);
    const bool source_targets_local =
        source_outbound.present == 1 &&
        source_outbound.destination_logical_rank == logical_rank;
    const bool local_expects_source =
        local_inbound.present == 1 &&
        local_inbound.source_logical_rank == source;
    if (source_targets_local != local_expects_source ||
        (source_targets_local && !SameRoute(source_outbound, local_inbound))) {
      matched = false;
    }
  }
  matched = matched && RouteOwnerIsValid(local_inbound, logical_rank, false,
                                         logical_size);
  return matched;
}

WireTransferHeader BuildWireHeader(
    const sam::distributed::CollectiveOperationKey &key,
    const sam::distributed::OutboundTransferFrameView &outbound) noexcept {
  const auto &identity = outbound.identity;
  return {key.event_id(), key.phase_ordinal(),
          static_cast<std::uint64_t>(identity.source_logical_rank),
          static_cast<std::uint64_t>(identity.destination_logical_rank),
          static_cast<std::uint64_t>(identity.frame_ordinal),
          static_cast<std::uint64_t>(identity.element_offset),
          static_cast<std::uint64_t>(identity.element_count),
          outbound.payload_digest};
}

std::array<std::uint64_t, 8> WireWords(
    const WireTransferHeader &header) noexcept {
  return {header.event_id, header.phase_ordinal, header.source_logical_rank,
          header.destination_logical_rank, header.frame_ordinal,
          header.element_offset, header.element_count, header.payload_digest};
}

bool DecodeWireHeader(const std::array<std::uint64_t, 8> &words,
                      WireTransferHeader *header) noexcept {
  if (!FitsSizeT(words[2]) || !FitsSizeT(words[3]) || !FitsSizeT(words[4]) ||
      !FitsSizeT(words[5]) || !FitsSizeT(words[6])) {
    return false;
  }
  *header = {words[0], words[1], words[2], words[3], words[4], words[5],
             words[6], words[7]};
  return true;
}

bool HeaderMatchesInbound(
    const WireTransferHeader &header,
    const sam::distributed::CollectiveOperationKey &key,
    const sam::distributed::InboundTransferFrameView &inbound) noexcept {
  const auto &identity = inbound.identity;
  return header.event_id == key.event_id() &&
         header.phase_ordinal == key.phase_ordinal() &&
         header.source_logical_rank == identity.source_logical_rank &&
         header.destination_logical_rank == identity.destination_logical_rank &&
         header.frame_ordinal == identity.frame_ordinal &&
         header.element_offset == identity.element_offset &&
         header.element_count == identity.element_count;
}

const unsigned char *BytePointer(const sam::Complex *payload,
                                 std::size_t byte_offset) noexcept {
  return reinterpret_cast<const unsigned char *>(payload) + byte_offset;
}

unsigned char *BytePointer(sam::Complex *payload, std::size_t byte_offset) noexcept {
  return reinterpret_cast<unsigned char *>(payload) + byte_offset;
}

constexpr std::uint64_t kBatchHeaderMagic = UINT64_C(0x53414d4654425631);
constexpr std::size_t kBatchHeaderWordCount = 21;
using BatchHeaderWords = std::array<std::uint64_t, kBatchHeaderWordCount>;

enum BatchHeaderIndex : std::size_t {
  kBatchMagic = 0,
  kBatchIntent = 1,
  kBatchPhase = 2,
  kBatchRepeat = 3,
  kBatchSequence = 4,
  kBatchSender = 5,
  kBatchPeer = 6,
  kBatchStatus = 7,
  kBatchOutboundPresent = 8,
  kBatchOutboundSource = 9,
  kBatchOutboundDestination = 10,
  kBatchOutboundFrame = 11,
  kBatchOutboundOffset = 12,
  kBatchOutboundCount = 13,
  kBatchOutboundDigest = 14,
  kBatchInboundPresent = 15,
  kBatchInboundSource = 16,
  kBatchInboundDestination = 17,
  kBatchInboundFrame = 18,
  kBatchInboundOffset = 19,
  kBatchInboundCount = 20,
};

bool KnownBatchFailureCode(std::uint64_t value) noexcept {
  return value <= static_cast<std::uint64_t>(
                      sam::distributed::DistributedFailureCode::kTransportFatal);
}

bool BatchFrameIsValid(
    const sam::distributed::FixedTranscriptRoundFrameView &frame,
    std::size_t logical_rank, std::size_t peer,
    std::size_t maximum_frame_elements) noexcept {
  if (frame.outbound.has_value()) {
    const auto &outbound = *frame.outbound;
    if (outbound.identity.source_logical_rank != logical_rank ||
        outbound.identity.destination_logical_rank != peer ||
        outbound.identity.element_count > maximum_frame_elements ||
        !FitsWire(outbound.identity) ||
        (outbound.identity.element_count != 0 && outbound.payload == nullptr) ||
        !PayloadIsFinite(outbound.payload, outbound.identity.element_count) ||
        outbound.payload_digest != sam::distributed::BitwiseComplexDigest(
                                           outbound.payload,
                                           outbound.identity.element_count)) {
      return false;
    }
  }
  if (frame.inbound.has_value()) {
    const auto &inbound = *frame.inbound;
    if (inbound.identity.destination_logical_rank != logical_rank ||
        inbound.identity.source_logical_rank != peer ||
        inbound.identity.element_count > maximum_frame_elements ||
        !FitsWire(inbound.identity) ||
        (inbound.identity.element_count != 0 && inbound.payload == nullptr) ||
        inbound.sender_payload_digest == nullptr) {
      return false;
    }
  }
  return true;
}

BatchHeaderWords BuildBatchHeader(
    const sam::distributed::CollectiveTranscriptIntentV1 &intent,
    std::size_t phase, std::size_t repeat, std::size_t sequence,
    std::size_t logical_rank, std::size_t peer,
    const sam::distributed::DistributedFailureRecord &status,
    const sam::distributed::FixedTranscriptRoundFrameView &frame) noexcept {
  BatchHeaderWords words{};
  words[kBatchMagic] = kBatchHeaderMagic;
  words[kBatchIntent] = intent.protocol_fingerprint();
  words[kBatchPhase] = static_cast<std::uint64_t>(phase);
  words[kBatchRepeat] = static_cast<std::uint64_t>(repeat);
  words[kBatchSequence] = static_cast<std::uint64_t>(sequence);
  words[kBatchSender] = static_cast<std::uint64_t>(logical_rank);
  words[kBatchPeer] = static_cast<std::uint64_t>(peer);
  words[kBatchStatus] = static_cast<std::uint64_t>(status.code());
  if (frame.outbound.has_value()) {
    const auto &outbound = *frame.outbound;
    words[kBatchOutboundPresent] = 1;
    words[kBatchOutboundSource] =
        static_cast<std::uint64_t>(outbound.identity.source_logical_rank);
    words[kBatchOutboundDestination] =
        static_cast<std::uint64_t>(outbound.identity.destination_logical_rank);
    words[kBatchOutboundFrame] =
        static_cast<std::uint64_t>(outbound.identity.frame_ordinal);
    words[kBatchOutboundOffset] =
        static_cast<std::uint64_t>(outbound.identity.element_offset);
    words[kBatchOutboundCount] =
        static_cast<std::uint64_t>(outbound.identity.element_count);
    words[kBatchOutboundDigest] = outbound.payload_digest;
  }
  if (frame.inbound.has_value()) {
    const auto &inbound = *frame.inbound;
    words[kBatchInboundPresent] = 1;
    words[kBatchInboundSource] =
        static_cast<std::uint64_t>(inbound.identity.source_logical_rank);
    words[kBatchInboundDestination] =
        static_cast<std::uint64_t>(inbound.identity.destination_logical_rank);
    words[kBatchInboundFrame] =
        static_cast<std::uint64_t>(inbound.identity.frame_ordinal);
    words[kBatchInboundOffset] =
        static_cast<std::uint64_t>(inbound.identity.element_offset);
    words[kBatchInboundCount] =
        static_cast<std::uint64_t>(inbound.identity.element_count);
  }
  return words;
}

bool BatchIdentityMatches(const BatchHeaderWords &remote,
                          std::size_t base,
                          const sam::distributed::TransferIdentity &local)
    noexcept {
  return remote[base] == local.source_logical_rank &&
         remote[base + 1] == local.destination_logical_rank &&
         remote[base + 2] == local.frame_ordinal &&
         remote[base + 3] == local.element_offset &&
         remote[base + 4] == local.element_count;
}

bool BatchHeaderMatches(
    const BatchHeaderWords &remote,
    const sam::distributed::CollectiveTranscriptIntentV1 &intent,
    std::size_t phase, std::size_t repeat, std::size_t sequence,
    std::size_t logical_rank, std::size_t peer,
    const sam::distributed::FixedTranscriptRoundFrameView &local) noexcept {
  if (remote[kBatchMagic] != kBatchHeaderMagic ||
      remote[kBatchIntent] != intent.protocol_fingerprint() ||
      remote[kBatchPhase] != phase || remote[kBatchRepeat] != repeat ||
      remote[kBatchSequence] != sequence || remote[kBatchSender] != peer ||
      remote[kBatchPeer] != logical_rank ||
      !KnownBatchFailureCode(remote[kBatchStatus]) ||
      remote[kBatchOutboundPresent] > 1 || remote[kBatchInboundPresent] > 1) {
    return false;
  }
  const bool remote_outbound = remote[kBatchOutboundPresent] == 1;
  const bool remote_inbound = remote[kBatchInboundPresent] == 1;
  if (remote_outbound != local.inbound.has_value() ||
      remote_inbound != local.outbound.has_value()) {
    return false;
  }
  if (remote_outbound &&
      !BatchIdentityMatches(remote, kBatchOutboundSource,
                            local.inbound->identity)) {
    return false;
  }
  if (remote_inbound &&
      !BatchIdentityMatches(remote, kBatchInboundSource,
                            local.outbound->identity)) {
    return false;
  }
  return true;
}

std::optional<std::size_t> RoundRobinPeer(std::size_t logical_size,
                                         std::size_t phase,
                                         std::size_t logical_rank) noexcept {
  if (logical_size <= 1) return std::nullopt;
  const std::size_t participants =
      logical_size % 2 == 0 ? logical_size : logical_size + 1;
  const std::size_t fixed = participants - 1;
  std::size_t peer = fixed;
  if (logical_rank == phase) {
    peer = fixed;
  } else if (logical_rank == fixed) {
    peer = phase;
  } else {
    peer = (2 * phase + participants - 1 - logical_rank) %
           (participants - 1);
  }
  if (peer >= logical_size) return std::nullopt;
  return peer;
}

// Pair summaries reuse the reduced-count array before its global reduction.
// For waves, stride is the panel count and the aggregate is peer-major.
void PackPairCounts(
    sam::distributed::FixedTranscriptBatchWorkspace *workspace,
    const sam::distributed::CollectiveTranscriptIntentV1 &intent,
    std::size_t rank, std::uint64_t *words, std::size_t stride) noexcept {
  using Access = sam::distributed::detail::FixedTranscriptBatchWorkspaceAccess;
  for (std::size_t peer = 0; peer < intent.logical_size(); ++peer) {
    words[peer * stride] = 0;
  }
  const auto *counts = Access::local_counts(workspace);
  for (std::size_t phase = 0; phase < intent.symmetric_phase_count(); ++phase) {
    const auto peer = RoundRobinPeer(intent.logical_size(), phase, rank);
    if (peer.has_value()) words[*peer * stride] = counts[phase];
  }
}

void BindPairCountCertification(
    sam::distributed::FixedTranscriptBatchWorkspace *workspace,
    const sam::distributed::CollectiveTranscriptIntentV1 &intent,
    std::size_t rank, const std::uint64_t *words, std::size_t stride) noexcept {
  using Access = sam::distributed::detail::FixedTranscriptBatchWorkspaceAccess;
  const auto *counts = Access::local_counts(workspace);
  bool mismatch = words[rank * stride] != 0;
  for (std::size_t phase = 0; phase < intent.symmetric_phase_count(); ++phase) {
    const auto peer = RoundRobinPeer(intent.logical_size(), phase, rank);
    if (peer.has_value() && words[*peer * stride] != counts[phase]) mismatch = true;
  }
  Access::SetPairCountMismatch(workspace, mismatch);
}

// Monotone interval cursor: O(phases + local frames), with no global empty
// repeat/window traversal or frame materialization. Canonical sequence numbers
// and window boundaries remain identical at both endpoints of each real edge.
std::size_t NextLocalSequence(
    const sam::distributed::FinalizedCollectiveTranscriptV1 &transcript,
    std::size_t size, std::size_t rank, std::size_t sequence,
    std::size_t *phase_index) noexcept {
  while (*phase_index < transcript.nonempty_phase_count()) {
    const auto phase = transcript.phase_ordinal(*phase_index);
    const auto begin = transcript.round_prefix(*phase_index);
    const auto count = RoundRobinPeer(size, phase, rank).has_value()
        ? transcript.local_phase_repeat_count(phase) : 0;
    if (count != 0 && sequence < begin + count) return std::max(sequence, begin);
    ++*phase_index;
  }
  return transcript.total_rounds();
}

template<class Placement> std::uint64_t PlacementRankDigest(
    const Placement &placement) noexcept {
  std::uint64_t digest = kFnvOffset;
  for (std::size_t i=0;i<placement.ranks().size();++i) {
    const auto& rank=placement.ranks()[i];
    HashU64(static_cast<std::uint64_t>(rank.logical_rank()), &digest);
    HashU64(static_cast<std::uint64_t>(rank.world_rank()), &digest);
  }
  return digest;
}

template<class Placement> bool ValidatePlacementForWorld(
    const Placement &placement, int world_size,
    std::size_t maximum_mpi_byte_count) noexcept {
  if (world_size <= 0 || placement.ranks().empty() ||
      maximum_mpi_byte_count == 0 ||
      maximum_mpi_byte_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      sizeof(sam::Complex) != 16 || !FitsU64(placement.ranks().size())) {
    return false;
  }
  for (std::size_t logical = 0; logical < placement.ranks().size(); ++logical) {
    const auto &rank = placement.ranks()[logical];
    if (rank.logical_rank() != logical ||
        rank.world_rank() >= static_cast<std::size_t>(world_size) ||
        !FitsU64(rank.world_rank())) {
      return false;
    }
    for (std::size_t earlier = 0; earlier < logical; ++earlier) {
      if (placement.ranks()[earlier].world_rank() == rank.world_rank()) {
        return false;
      }
    }
  }
  return true;
}

struct WorldFactorySummary {
  std::uint64_t placement_valid;
  std::uint64_t impl_allocated;
  std::uint64_t thread_level_valid;
  std::uint64_t placement_fingerprint;
  std::uint64_t logical_size;
  std::uint64_t rank_order_digest;
  std::uint64_t maximum_mpi_byte_count;
};

std::array<std::uint64_t, 7> SummaryWords(
    const WorldFactorySummary &summary) noexcept {
  return {summary.placement_valid, summary.impl_allocated,
          summary.thread_level_valid, summary.placement_fingerprint,
          summary.logical_size, summary.rank_order_digest,
          summary.maximum_mpi_byte_count};
}

void RequireWorldSummaryAgreement(MPI_Comm world,
                                  const WorldFactorySummary &summary,
                                  sam::benchmark::PerformanceProfileRecorder
                                      *recorder) {
  const auto words = SummaryWords(summary);
  std::array<std::uint64_t, 7> minimum{};
  std::array<std::uint64_t, 7> maximum{};
  RequireMpiSuccessOrAbort(world,
                    ProfileMpiCall(
                        recorder,
                        sam::benchmark::NativeMpiOperation::kAllreduce,
                        words.size() * sizeof(std::uint64_t),
                        words.size() * sizeof(std::uint64_t),
                        [&] {
                          return MPI_Allreduce(
                              words.data(), minimum.data(),
                              static_cast<int>(words.size()), MPI_UINT64_T,
                              MPI_MIN, world);
                        }),
                    "MPI_Allreduce(world factory minimum)");
  RequireMpiSuccessOrAbort(world,
                    ProfileMpiCall(
                        recorder,
                        sam::benchmark::NativeMpiOperation::kAllreduce,
                        words.size() * sizeof(std::uint64_t),
                        words.size() * sizeof(std::uint64_t),
                        [&] {
                          return MPI_Allreduce(
                              words.data(), maximum.data(),
                              static_cast<int>(words.size()), MPI_UINT64_T,
                              MPI_MAX, world);
                        }),
                    "MPI_Allreduce(world factory maximum)");
  if (minimum[0] != 1 || maximum[0] != 1 || minimum[2] != 1 ||
      maximum[2] != 1 || minimum[3] != maximum[3] ||
      minimum[4] != maximum[4] || minimum[5] != maximum[5] ||
      minimum[6] != maximum[6]) {
    throw sam::local::LocalInputError(
        "MPI process-group placement does not agree across world ranks");
  }
  if (minimum[1] != 1 || maximum[1] != 1) {
    throw sam::local::ResourceLimit(
        "MPI process-group implementation allocation failed");
  }
}

template<class Placement> void RequireWorldRankOrderAgreement(
    MPI_Comm world, const Placement &placement,
    sam::benchmark::PerformanceProfileRecorder *recorder) {
  // The factory summary already authenticates the common rank-list length.
  // Compare every element exactly with bounded, allocation-free scratch space.
  constexpr std::size_t kRanksPerChunk = 64;
  std::array<std::uint64_t, kRanksPerChunk> local{};
  std::array<std::uint64_t, kRanksPerChunk> minimum{};
  std::array<std::uint64_t, kRanksPerChunk> maximum{};
  for (std::size_t begin = 0; begin < placement.ranks().size();
       begin += kRanksPerChunk) {
    const auto count = std::min(kRanksPerChunk, placement.ranks().size() - begin);
    for (std::size_t i = 0; i < count; ++i) {
      local[i] = placement.ranks()[begin + i].world_rank();
    }
    const auto bytes = count * sizeof(std::uint64_t);
    RequireMpiSuccessOrAbort(
        world,
        ProfileMpiCall(
            recorder, sam::benchmark::NativeMpiOperation::kAllreduce,
            bytes, bytes, [&] {
              return MPI_Allreduce(local.data(), minimum.data(),
                                   static_cast<int>(count), MPI_UINT64_T,
                                   MPI_MIN, world);
            }),
        "MPI_Allreduce(world rank-order minimum)");
    RequireMpiSuccessOrAbort(
        world,
        ProfileMpiCall(
            recorder, sam::benchmark::NativeMpiOperation::kAllreduce,
            bytes, bytes, [&] {
              return MPI_Allreduce(local.data(), maximum.data(),
                                   static_cast<int>(count), MPI_UINT64_T,
                                   MPI_MAX, world);
            }),
        "MPI_Allreduce(world rank-order maximum)");
    for (std::size_t i = 0; i < count; ++i) {
      if (minimum[i] != maximum[i]) {
        throw sam::local::LocalInputError(
            "MPI process-group world-rank order does not agree");
      }
    }
  }
}

void ReleaseDerivedCommunicator(
    MPI_Comm *communicator,
    sam::benchmark::PerformanceProfileRecorder *recorder) noexcept {
  if (*communicator == MPI_COMM_NULL) return;
  RequireMpiSuccessOrAbort(*communicator,
                           ProfileMpiCall(
                               recorder,
                               sam::benchmark::NativeMpiOperation::kCommFree,
                               0, 0,
                               [&] { return MPI_Comm_free(communicator); }),
                           "MPI_Comm_free(derived process group)");
}

bool IsKnownFailureCode(sam::distributed::DistributedFailureCode code) noexcept {
  using Code = sam::distributed::DistributedFailureCode;
  switch (code) {
    case Code::kNone:
    case Code::kShape:
    case Code::kResource:
    case Code::kNonFinite:
    case Code::kBackend:
    case Code::kProtocolMismatch:
    case Code::kTransportFatal:
      return true;
  }
  return false;
}

sam::distributed::DistributedFailureRecord ProtocolMismatch(
    const std::array<std::uint64_t, 5> &minimum) {
  return sam::distributed::BuildDistributedFailure(
      sam::distributed::DistributedFailureCode::kProtocolMismatch, 0,
      minimum[2], minimum[3]);
}

[[noreturn]] void ThrowAgreedExchangeFailure(
    const sam::distributed::DistributedFailureRecord &failure,
    const char *site) {
  using Code = sam::distributed::DistributedFailureCode;
  switch (failure.code()) {
    case Code::kResource:
      throw sam::local::ResourceLimit(site);
    case Code::kNonFinite:
    case Code::kBackend:
      throw sam::local::NumericalFailure(site);
    case Code::kTransportFatal:
      throw sam::local::InternalFault(site);
    case Code::kNone:
      throw sam::local::InternalFault("exchange attempted to throw success");
    case Code::kShape:
    case Code::kProtocolMismatch:
      throw sam::local::LocalInputError(site);
  }
  throw sam::local::InternalFault("unknown exchange failure code");
}

struct PreparedWindowFrame final {
  std::size_t phase = 0;
  std::size_t repeat = 0;
  std::size_t sequence = 0;
  std::optional<std::size_t> peer;
  sam::distributed::FixedTranscriptRoundFrameView frame{};
  BatchHeaderWords outbound_header{};
  BatchHeaderWords inbound_header{};
  std::uint64_t local_decision = 0;
  std::uint64_t peer_decision = 0;
  bool transfer = false;
  std::size_t inbound_request_count = 0;
  std::size_t inbound_completed_request_count = 0;
  bool inbound_progress_notified = false;
  bool outbound_batched = false;
  bool inbound_batched = false;
};

constexpr std::uint64_t kWindowBundleMagic =
    UINT64_C(0x53414d57424e5632);
constexpr std::uint64_t kSmallPayloadBundleMagic =
    UINT64_C(0x53414d57424e5634);
// Prepared peers independently know the complete opposite frame identities.
// Bind those full descriptors once per bundle instead of repeating
// 21 wire words for every scalar. Only status and payload digest vary remotely.
constexpr std::size_t kWindowBundleEnvelopeWordCount = 9;
constexpr std::size_t kWindowBundleEntryWordCount = 2;

enum WindowBundleIndex : std::size_t {
  kWindowBundleMagicIndex = 0,
  kWindowBundleIntent = 1,
  kWindowBundleBegin = 2,
  kWindowBundleSender = 3,
  kWindowBundlePeer = 4,
  kWindowBundleEntryCount = 5,
  kWindowBundleWordCount = 6,
  kWindowBundleDigest = 7,
  kWindowBundleDescriptorDigest = 8,
};

constexpr std::uint64_t kWindowBundleDecisionMagic =
    UINT64_C(0x53414d5742445632);
constexpr std::uint64_t kSmallPayloadDecisionMagic =
    UINT64_C(0x53414d5742445634);
constexpr std::size_t kSmallPayloadByteLimit = 4096;
constexpr std::size_t kWindowBundleDecisionWordCount = 8;

enum WindowBundleDecisionIndex : std::size_t {
  kWindowDecisionMagic = 0,
  kWindowDecisionIntent = 1,
  kWindowDecisionBegin = 2,
  kWindowDecisionSender = 3,
  kWindowDecisionPeer = 4,
  kWindowDecisionBundleDigest = 5,
  kWindowDecisionAccepted = 6,
  kWindowDecisionFailure = 7,
};

struct PreparedPeerBundle final {
  std::size_t peer = 0;
  std::size_t ordered_slot_begin = 0;
  std::size_t entry_count = 0;
  std::size_t word_begin = 0;
  std::size_t word_count = 0;
  std::size_t decision_word_begin = 0;
  std::uint64_t outbound_digest = 0;
  std::uint64_t inbound_digest = 0;
  std::uint64_t remote_failure = 0;
  bool headers_match = false;
  bool local_accepted = false;
  bool decision_matches = false;
  bool peer_accepted = false;
  std::size_t outbound_batch_bytes = 0;
  std::size_t inbound_batch_bytes = 0;
  std::size_t inbound_batch_request_count = 0;
  std::size_t inbound_batch_completed_request_count = 0;
};

std::uint64_t CanonicalWireDigest(const std::uint64_t *words,
                                  const std::size_t word_count,
                                  const std::size_t zeroed_word) noexcept {
  std::uint64_t result = kFnvOffset;
  for (std::size_t index = 0; index < word_count; ++index) {
    const std::uint64_t value = index == zeroed_word ? 0 : words[index];
    for (std::size_t byte = 0; byte < sizeof(value); ++byte) {
      result ^= (value >> (8U * byte)) & UINT64_C(0xff);
      result *= kFnvPrime;
    }
  }
  return result;
}

bool BuildPreparedPeerBundles(
    const std::vector<PreparedWindowFrame> &frames,
    const std::size_t window_count, const std::size_t logical_size,
    std::vector<PreparedPeerBundle> *bundles,
    std::vector<std::size_t> *ordered_slots,
    const std::size_t wire_word_capacity,
    const std::size_t decision_word_capacity,
    std::size_t *bundle_count) noexcept {
  if (bundles == nullptr || ordered_slots == nullptr || bundle_count == nullptr ||
      window_count > frames.size() || window_count > bundles->size() ||
      window_count > ordered_slots->size()) {
    return false;
  }
  *bundle_count = 0;
  for (std::size_t slot = 0; slot < window_count; ++slot) {
    if (!frames[slot].peer.has_value()) continue;
    const std::size_t peer = *frames[slot].peer;
    if (peer >= logical_size) return false;
    std::size_t bundle = 0;
    while (bundle < *bundle_count && (*bundles)[bundle].peer != peer) {
      ++bundle;
    }
    if (bundle == *bundle_count) {
      if (*bundle_count == bundles->size()) return false;
      (*bundles)[bundle] = {};
      (*bundles)[bundle].peer = peer;
      ++*bundle_count;
    }
    if ((*bundles)[bundle].entry_count ==
        std::numeric_limits<std::size_t>::max()) {
      return false;
    }
    ++(*bundles)[bundle].entry_count;
  }

  std::size_t slot_begin = 0;
  std::size_t word_begin = 0;
  for (std::size_t bundle = 0; bundle < *bundle_count; ++bundle) {
    auto &descriptor = (*bundles)[bundle];
    if (descriptor.entry_count >
        (std::numeric_limits<std::size_t>::max() -
         kWindowBundleEnvelopeWordCount) /
            kWindowBundleEntryWordCount) {
      return false;
    }
    const std::size_t word_count =
        kWindowBundleEnvelopeWordCount +
        descriptor.entry_count * kWindowBundleEntryWordCount;
    if (descriptor.entry_count > ordered_slots->size() ||
        slot_begin > ordered_slots->size() - descriptor.entry_count ||
        word_count > wire_word_capacity ||
        word_begin > wire_word_capacity - word_count) {
      return false;
    }
    descriptor.ordered_slot_begin = slot_begin;
    descriptor.word_begin = word_begin;
    descriptor.word_count = word_count;
    descriptor.decision_word_begin =
        bundle * kWindowBundleDecisionWordCount;
    slot_begin += descriptor.entry_count;
    word_begin += descriptor.word_count;
  }
  if (*bundle_count >
      decision_word_capacity / kWindowBundleDecisionWordCount) {
    return false;
  }

  for (std::size_t bundle = 0; bundle < *bundle_count; ++bundle) {
    const auto &descriptor = (*bundles)[bundle];
    std::size_t cursor = descriptor.ordered_slot_begin;
    for (std::size_t slot = 0; slot < window_count; ++slot) {
      if (frames[slot].peer.has_value() &&
          *frames[slot].peer == descriptor.peer) {
        (*ordered_slots)[cursor++] = slot;
      }
    }
    if (cursor != descriptor.ordered_slot_begin + descriptor.entry_count) {
      return false;
    }
  }
  return true;
}

bool PackWindowBundle(
    PreparedPeerBundle *bundle,
    const sam::distributed::CollectiveTranscriptIntentV1 &intent,
    const std::size_t window_begin, const std::size_t logical_rank,
    const std::vector<std::size_t> &ordered_slots,
    const std::vector<PreparedWindowFrame> &frames,
    std::vector<std::uint64_t> *words, const bool small_payloads) noexcept {
  if (bundle == nullptr || words == nullptr ||
      bundle->word_count > words->size() ||
      bundle->word_begin > words->size() - bundle->word_count ||
      bundle->entry_count > ordered_slots.size() ||
      bundle->ordered_slot_begin >
          ordered_slots.size() - bundle->entry_count) {
    return false;
  }
  auto *wire = words->data() + bundle->word_begin;
  wire[kWindowBundleMagicIndex] =
      small_payloads ? kSmallPayloadBundleMagic : kWindowBundleMagic;
  wire[kWindowBundleIntent] = intent.protocol_fingerprint();
  wire[kWindowBundleBegin] = static_cast<std::uint64_t>(window_begin);
  wire[kWindowBundleSender] = static_cast<std::uint64_t>(logical_rank);
  wire[kWindowBundlePeer] = static_cast<std::uint64_t>(bundle->peer);
  wire[kWindowBundleEntryCount] =
      static_cast<std::uint64_t>(bundle->entry_count);
  wire[kWindowBundleWordCount] =
      static_cast<std::uint64_t>(bundle->word_count);
  wire[kWindowBundleDigest] = 0;
  std::uint64_t descriptor_digest = kFnvOffset;
  std::size_t destination = kWindowBundleEnvelopeWordCount;
  std::size_t previous_sequence = 0;
  for (std::size_t entry = 0; entry < bundle->entry_count; ++entry) {
    const std::size_t slot =
        ordered_slots[bundle->ordered_slot_begin + entry];
    if (slot >= frames.size() || !frames[slot].peer.has_value() ||
        *frames[slot].peer != bundle->peer ||
        (entry != 0 && frames[slot].sequence <= previous_sequence)) {
      return false;
    }
    previous_sequence = frames[slot].sequence;
    const auto &header = frames[slot].outbound_header;
    for (const auto word : header) HashU64(word, &descriptor_digest);
    wire[destination] = header[kBatchStatus];
    wire[destination + 1] = header[kBatchOutboundDigest];
    destination += kWindowBundleEntryWordCount;
  }
  if (destination != bundle->word_count) return false;
  wire[kWindowBundleDescriptorDigest] = descriptor_digest;
  bundle->outbound_digest = CanonicalWireDigest(
      wire, bundle->word_count, kWindowBundleDigest);
  wire[kWindowBundleDigest] = bundle->outbound_digest;
  return true;
}

bool ValidateWindowBundle(
    PreparedPeerBundle *bundle,
    const sam::distributed::CollectiveTranscriptIntentV1 &intent,
    const std::size_t window_begin, const std::size_t logical_rank,
    const std::vector<std::size_t> &ordered_slots,
    std::vector<PreparedWindowFrame> *frames,
    const std::vector<std::uint64_t> &words, const bool small_payloads) noexcept {
  if (bundle == nullptr || frames == nullptr ||
      bundle->word_count > words.size() ||
      bundle->word_begin > words.size() - bundle->word_count ||
      bundle->entry_count > ordered_slots.size() ||
      bundle->ordered_slot_begin >
          ordered_slots.size() - bundle->entry_count) {
    return false;
  }
  const auto *wire = words.data() + bundle->word_begin;
  bundle->inbound_digest = wire[kWindowBundleDigest];
  if (wire[kWindowBundleMagicIndex] !=
          (small_payloads ? kSmallPayloadBundleMagic : kWindowBundleMagic) ||
      wire[kWindowBundleIntent] != intent.protocol_fingerprint() ||
      wire[kWindowBundleBegin] != window_begin ||
      wire[kWindowBundleSender] != bundle->peer ||
      wire[kWindowBundlePeer] != logical_rank ||
      wire[kWindowBundleEntryCount] != bundle->entry_count ||
      wire[kWindowBundleWordCount] != bundle->word_count ||
      wire[kWindowBundleDigest] !=
          CanonicalWireDigest(wire, bundle->word_count,
                              kWindowBundleDigest)) {
    return false;
  }
  bundle->remote_failure =
      static_cast<std::uint64_t>(
          sam::distributed::DistributedFailureCode::kNone);
  std::uint64_t descriptor_digest = kFnvOffset;
  std::size_t source = kWindowBundleEnvelopeWordCount;
  std::size_t previous_sequence = 0;
  for (std::size_t entry = 0; entry < bundle->entry_count; ++entry) {
    const std::size_t slot =
        ordered_slots[bundle->ordered_slot_begin + entry];
    if (slot >= frames->size()) return false;
    auto &frame = (*frames)[slot];
    // Reconstruct from this peer's independently certified receive/send
    // descriptors, not from untrusted remote offsets or counts. The digest
    // below still checks every field of the original expanded wire header.
    sam::distributed::FixedTranscriptRoundFrameView remote;
    if (frame.frame.inbound) {
      remote.outbound = sam::distributed::OutboundTransferFrameView{
          frame.frame.inbound->identity, nullptr, wire[source + 1]};
    } else if (wire[source + 1] != 0) {
      return false;
    }
    if (frame.frame.outbound) {
      remote.inbound = sam::distributed::InboundTransferFrameView{
          frame.frame.outbound->identity, nullptr, nullptr};
    }
    frame.inbound_header = BuildBatchHeader(
        intent, frame.phase, frame.repeat, frame.sequence, bundle->peer,
        logical_rank, sam::distributed::NoDistributedFailure(), remote);
    frame.inbound_header[kBatchStatus] = wire[source];
    for (const auto word : frame.inbound_header) HashU64(word, &descriptor_digest);
    source += kWindowBundleEntryWordCount;
    if ((entry != 0 && frame.sequence <= previous_sequence) ||
        !BatchHeaderMatches(frame.inbound_header, intent, frame.phase,
                            frame.repeat, frame.sequence, logical_rank,
                            bundle->peer, frame.frame)) {
      return false;
    }
    previous_sequence = frame.sequence;
    const std::uint64_t remote_status = frame.inbound_header[kBatchStatus];
    if (remote_status != static_cast<std::uint64_t>(
                             sam::distributed::DistributedFailureCode::kNone) &&
        bundle->remote_failure == static_cast<std::uint64_t>(
                                      sam::distributed::
                                          DistributedFailureCode::kNone)) {
      bundle->remote_failure = remote_status;
    }
  }
  return source == bundle->word_count &&
         descriptor_digest == wire[kWindowBundleDescriptorDigest] &&
         KnownBatchFailureCode(bundle->remote_failure);
}

void BuildWindowBundleDecision(
    const PreparedPeerBundle &bundle,
    const sam::distributed::CollectiveTranscriptIntentV1 &intent,
    const std::size_t window_begin, const std::size_t logical_rank,
    const bool accepted,
    const sam::distributed::DistributedFailureCode failure,
    std::vector<std::uint64_t> *words, const bool small_payloads) noexcept {
  auto *wire = words->data() + bundle.decision_word_begin;
  wire[kWindowDecisionMagic] =
      small_payloads ? kSmallPayloadDecisionMagic : kWindowBundleDecisionMagic;
  wire[kWindowDecisionIntent] = intent.protocol_fingerprint();
  wire[kWindowDecisionBegin] = static_cast<std::uint64_t>(window_begin);
  wire[kWindowDecisionSender] = static_cast<std::uint64_t>(logical_rank);
  wire[kWindowDecisionPeer] = static_cast<std::uint64_t>(bundle.peer);
  wire[kWindowDecisionBundleDigest] = bundle.inbound_digest;
  wire[kWindowDecisionAccepted] = accepted ? 1 : 0;
  wire[kWindowDecisionFailure] = static_cast<std::uint64_t>(failure);
}

bool WindowBundleDecisionMatches(
    const PreparedPeerBundle &bundle,
    const sam::distributed::CollectiveTranscriptIntentV1 &intent,
    const std::size_t window_begin, const std::size_t logical_rank,
    const std::vector<std::uint64_t> &words, const bool small_payloads) noexcept {
  if (bundle.decision_word_begin >
          words.size() ||
      kWindowBundleDecisionWordCount > words.size() ||
      bundle.decision_word_begin >
          words.size() - kWindowBundleDecisionWordCount) {
    return false;
  }
  const auto *wire = words.data() + bundle.decision_word_begin;
  return wire[kWindowDecisionMagic] ==
             (small_payloads ? kSmallPayloadDecisionMagic : kWindowBundleDecisionMagic) &&
         wire[kWindowDecisionIntent] == intent.protocol_fingerprint() &&
         wire[kWindowDecisionBegin] == window_begin &&
         wire[kWindowDecisionSender] == bundle.peer &&
         wire[kWindowDecisionPeer] == logical_rank &&
         wire[kWindowDecisionBundleDigest] == bundle.outbound_digest &&
         wire[kWindowDecisionAccepted] <= 1 &&
         KnownBatchFailureCode(wire[kWindowDecisionFailure]) &&
         (wire[kWindowDecisionAccepted] == 0 ||
          wire[kWindowDecisionFailure] == static_cast<std::uint64_t>(
                                               sam::distributed::
                                                   DistributedFailureCode::
                                                       kNone));
}

enum class PreparedPayloadRequestKind : std::uint8_t {
  kSend = 0,
  kReceive = 1,
  kBundleReceive = 2,
};

struct PreparedPayloadRequestDescriptor final {
  PreparedPayloadRequestKind kind = PreparedPayloadRequestKind::kSend;
  std::size_t window_slot = 0;
};

/// One source of truth for admitted vector capacities and their element bytes.
/// Standalone W=1 bypasses this heap window; prepared waves never do.
struct PreparedWindowStorageRequirements {
  std::size_t width = 0;
  std::size_t requests = 0;
  std::size_t payloads = 0;
  std::size_t words = 0;
  std::size_t decisions = 0;
  std::size_t staging_per_peer = 0;

  std::size_t bytes() const {
    using sam::local::CheckedMultiply;
    return sam::local::CheckedAdd({
        CheckedMultiply({width, sizeof(PreparedWindowFrame)}),
        CheckedMultiply({width, sizeof(PreparedPeerBundle)}),
        CheckedMultiply({width, sizeof(std::size_t)}),
        CheckedMultiply({2, words, sizeof(std::uint64_t)}),
        CheckedMultiply({2, decisions, sizeof(std::uint64_t)}),
        CheckedMultiply({2, requests, sizeof(MPI_Request)}),
        CheckedMultiply({payloads, sizeof(MPI_Request)}),
        CheckedMultiply({payloads, sizeof(PreparedPayloadRequestDescriptor)}),
        CheckedMultiply({payloads, sizeof(int)}),
        CheckedMultiply({2, width, staging_per_peer})});
  }
};

template <typename T>
void CheckVectorCapacity(const std::size_t count) {
  // No allocation, including in public workspace queries.
  if (count > std::vector<T>().max_size())
    throw sam::local::ResourceLimit("native window vector capacity is too large");
}

PreparedWindowStorageRequirements BuildPreparedWindowStorageRequirements(
    const std::size_t elements, const std::size_t width,
    const std::size_t byte_cap, const bool small_payloads) {
  using sam::local::CheckedMultiply;
  if (elements == 0 || width == 0 || byte_cap == 0 || byte_cap > INT_MAX)
    throw sam::local::ResourceLimit("invalid native window capacity");
  PreparedWindowStorageRequirements result;
  result.width = width;
  result.requests = CheckedMultiply({2, width});
  result.payloads = CheckedMultiply({result.requests,
      sam::distributed::TransferByteRangeCount(elements, sizeof(sam::Complex), byte_cap)});
  result.words = CheckedMultiply({width, kWindowBundleEnvelopeWordCount + kWindowBundleEntryWordCount});
  result.decisions = CheckedMultiply({width, kWindowBundleDecisionWordCount});
  result.staging_per_peer = small_payloads ? std::min({kSmallPayloadByteLimit,
      byte_cap, CheckedMultiply({elements, sizeof(sam::Complex)})}) : 0;
  if (result.requests > INT_MAX || result.payloads > INT_MAX || result.words > INT_MAX)
    throw sam::local::ResourceLimit("native window exceeds MPI request limits");
  CheckVectorCapacity<PreparedWindowFrame>(width);
  CheckVectorCapacity<PreparedPeerBundle>(width);
  CheckVectorCapacity<std::size_t>(width);
  CheckVectorCapacity<std::uint64_t>(result.words);
  CheckVectorCapacity<std::uint64_t>(result.decisions);
  CheckVectorCapacity<MPI_Request>(result.requests);
  CheckVectorCapacity<MPI_Request>(result.payloads);
  CheckVectorCapacity<PreparedPayloadRequestDescriptor>(result.payloads);
  CheckVectorCapacity<int>(result.payloads);
  CheckVectorCapacity<unsigned char>(CheckedMultiply({width, result.staging_per_peer}));
  static_cast<void>(result.bytes());
  return result;
}

template <typename T>
void ResizeAdmitted(std::vector<T> *values, const std::size_t count,
                    const T &initial = T{}) {
  values->resize(count, initial);
  if (values->capacity() != count)
    throw sam::local::ResourceLimit("native vector exceeded admitted capacity");
}

/// Reject overlapping destination object ranges before either peer decides.
bool InboundWindowRangesDisjoint(const std::vector<PreparedWindowFrame> &frames,
                                 const std::size_t count) noexcept {
  for (std::size_t a = 0; a < count; ++a) {
    if (!frames[a].frame.inbound) continue;
    const auto &left = *frames[a].frame.inbound;
    const auto begin = reinterpret_cast<std::uintptr_t>(left.payload);
    const auto bytes = left.identity.element_count * sizeof(sam::Complex);
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) return false;
    if (bytes == 0) continue;
    for (std::size_t b = 0; b < a; ++b) {
      if (!frames[b].frame.inbound) continue;
      const auto &right = *frames[b].frame.inbound;
      const auto other = reinterpret_cast<std::uintptr_t>(right.payload);
      const auto other_bytes = right.identity.element_count * sizeof(sam::Complex);
      if (other_bytes && begin < other + other_bytes && other < begin + bytes)
        return false;
    }
  }
  return true;
}

/// Select each small frame independently. Each canonical slot contributes one
/// admitted staging slice; a peer may use all of its consecutive slot slices.
/// Both endpoints derive the same directional selection from validated headers.
void PrepareSmallPayloadBundle(PreparedPeerBundle *bundle,
    const std::vector<std::size_t> &ordered,
    std::vector<PreparedWindowFrame> *frames, const std::size_t limit,
    unsigned char *outbound) noexcept {
  std::size_t out_count = 0, in_count = 0, out_bytes = 0, in_bytes = 0;
  for (std::size_t i = 0; i < bundle->entry_count; ++i) {
    const auto &entry = (*frames)[ordered[bundle->ordered_slot_begin + i]];
    const auto add = [limit](std::size_t bytes, std::size_t *count,
                            std::size_t *total) {
      if (bytes == 0 || bytes > limit) return;
      ++*count;
      *total += bytes;  // bounded by entry_count * admitted staging slice
    };
    if (entry.frame.outbound)
      add(entry.frame.outbound->identity.element_count * sizeof(sam::Complex),
          &out_count, &out_bytes);
    if (entry.frame.inbound)
      add(entry.frame.inbound->identity.element_count * sizeof(sam::Complex),
          &in_count, &in_bytes);
  }
  bundle->outbound_batch_bytes = out_count >= 2 ? out_bytes : 0;
  bundle->inbound_batch_bytes = in_count >= 2 ? in_bytes : 0;
  std::size_t offset = 0;
  for (std::size_t i = 0; i < bundle->entry_count; ++i) {
    auto &entry = (*frames)[ordered[bundle->ordered_slot_begin + i]];
    const auto out_bytes = entry.frame.outbound
        ? entry.frame.outbound->identity.element_count * sizeof(sam::Complex) : 0;
    const auto in_bytes = entry.frame.inbound
        ? entry.frame.inbound->identity.element_count * sizeof(sam::Complex) : 0;
    entry.outbound_batched = bundle->outbound_batch_bytes != 0 &&
                             out_bytes != 0 && out_bytes <= limit;
    entry.inbound_batched = bundle->inbound_batch_bytes != 0 &&
                            in_bytes != 0 && in_bytes <= limit;
    if (entry.outbound_batched) {
      std::memcpy(outbound + offset, entry.frame.outbound->payload, out_bytes);
      offset += out_bytes;
    }
  }
}

struct MpiPreparedWaveEntry final {
  std::uint64_t intent_fingerprint = 0;
  std::optional<sam::distributed::FinalizedCollectiveTranscriptV1> transcript;
  std::size_t effective_window = 0;
};

class MpiPreparedFixedTranscriptWaveSession final
    : public sam::distributed::PreparedFixedTranscriptWaveSession {
 public:
  std::uint64_t transport_fingerprint = 0;
  std::size_t next_panel_ordinal = 0;
  std::vector<MpiPreparedWaveEntry> entries;
  std::vector<PreparedWindowFrame> window_frames;
  std::vector<PreparedPeerBundle> peer_bundles;
  std::vector<std::size_t> ordered_window_slots;
  std::vector<std::uint64_t> outbound_bundle_words;
  std::vector<std::uint64_t> inbound_bundle_words;
  std::vector<std::uint64_t> outbound_bundle_decisions;
  std::vector<std::uint64_t> inbound_bundle_decisions;
  std::vector<MPI_Request> header_requests;
  std::vector<MPI_Request> decision_requests;
  std::vector<MPI_Request> payload_requests;
  std::vector<PreparedPayloadRequestDescriptor> payload_request_descriptors;
  std::vector<int> completed_request_indices;
};

}  // namespace

class MpiCollectiveTransport::Impl {
 public:
  Impl() = default;
  ~Impl() { ReleaseDerivedCommunicator(&communicator, recorder); }

  MPI_Comm communicator = MPI_COMM_NULL;
  std::size_t logical_rank = 0;
  std::size_t logical_size = 0;
  std::uint64_t fingerprint = 0;
  std::size_t maximum_mpi_byte_count = 0;
  sam::benchmark::PerformanceProfileRecorder *recorder = nullptr;
#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
  bool corrupt_transmitted_event_once = false;
  bool corrupt_received_digest_once = false;
  bool omit_explicit_wait_once = false;
  bool corrupt_batch_header_present_once = false;
  bool corrupt_batch_header_status_once = false;
  bool corrupt_batch_header_phase_once = false;
  bool corrupt_batch_header_sequence_once = false;
  bool corrupt_batch_header_digest_once = false;
  bool corrupt_batch_header_count_once = false;
  bool corrupt_window_bundle_identity_once = false;
  bool corrupt_window_bundle_entry_count_once = false;
  bool corrupt_window_bundle_decision_identity_once = false;
  bool corrupt_batch_received_payload_nonfinite_once = false;
  std::size_t corrupt_batch_target_sequence = 0;
  std::size_t route_manifest_broadcast_count = 0;
  std::size_t fallback_wait_pairs = 0;
#endif
};

MpiCollectiveTransport::MpiCollectiveTransport(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}
MpiCollectiveTransport::MpiCollectiveTransport(MpiCollectiveTransport &&) noexcept =
    default;
MpiCollectiveTransport &MpiCollectiveTransport::operator=(
    MpiCollectiveTransport &&) noexcept = default;
MpiCollectiveTransport::~MpiCollectiveTransport() = default;

MPI_Comm MpiCollectiveTransport::BorrowGroupCommunicatorForScalapack()
    const noexcept {
  return impl_ == nullptr ? MPI_COMM_NULL : impl_->communicator;
}

MPI_Comm MpiCollectiveTransport::BorrowGroupCommunicatorForCoreConstruction()
    const noexcept {
  return impl_ == nullptr ? MPI_COMM_NULL : impl_->communicator;
}

#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
void detail::MpiTransportTestPeer::CorruptTransmittedEvent(
    MpiCollectiveTransport *transport) {
  transport->impl_->corrupt_transmitted_event_once = true;
}

void detail::MpiTransportTestPeer::CorruptReceivedDigest(
    MpiCollectiveTransport *transport) {
  transport->impl_->corrupt_received_digest_once = true;
}

void detail::MpiTransportTestPeer::OmitExplicitWaitOnce(
    MpiCollectiveTransport *transport) {
  transport->impl_->omit_explicit_wait_once = true;
}

void detail::MpiTransportTestPeer::CorruptBatchHeaderPresent(
    MpiCollectiveTransport *transport, std::size_t sequence) {
  transport->impl_->corrupt_batch_header_present_once = true;
  transport->impl_->corrupt_batch_target_sequence = sequence;
}

void detail::MpiTransportTestPeer::CorruptBatchHeaderStatus(
    MpiCollectiveTransport *transport, std::size_t sequence) {
  transport->impl_->corrupt_batch_header_status_once = true;
  transport->impl_->corrupt_batch_target_sequence = sequence;
}

void detail::MpiTransportTestPeer::CorruptBatchHeaderPhase(
    MpiCollectiveTransport *transport, std::size_t sequence) {
  transport->impl_->corrupt_batch_header_phase_once = true;
  transport->impl_->corrupt_batch_target_sequence = sequence;
}

void detail::MpiTransportTestPeer::CorruptBatchHeaderSequence(
    MpiCollectiveTransport *transport, std::size_t sequence) {
  transport->impl_->corrupt_batch_header_sequence_once = true;
  transport->impl_->corrupt_batch_target_sequence = sequence;
}

void detail::MpiTransportTestPeer::CorruptBatchHeaderDigest(
    MpiCollectiveTransport *transport, std::size_t sequence) {
  transport->impl_->corrupt_batch_header_digest_once = true;
  transport->impl_->corrupt_batch_target_sequence = sequence;
}

void detail::MpiTransportTestPeer::CorruptBatchHeaderCount(
    MpiCollectiveTransport *transport, std::size_t sequence) {
  transport->impl_->corrupt_batch_header_count_once = true;
  transport->impl_->corrupt_batch_target_sequence = sequence;
}

void detail::MpiTransportTestPeer::CorruptWindowBundleIdentity(
    MpiCollectiveTransport *transport, std::size_t sequence) {
  transport->impl_->corrupt_window_bundle_identity_once = true;
  transport->impl_->corrupt_batch_target_sequence = sequence;
}

void detail::MpiTransportTestPeer::CorruptWindowBundleEntryCount(
    MpiCollectiveTransport *transport, std::size_t sequence) {
  transport->impl_->corrupt_window_bundle_entry_count_once = true;
  transport->impl_->corrupt_batch_target_sequence = sequence;
}

void detail::MpiTransportTestPeer::CorruptWindowBundleDecisionIdentity(
    MpiCollectiveTransport *transport, std::size_t sequence) {
  transport->impl_->corrupt_window_bundle_decision_identity_once = true;
  transport->impl_->corrupt_batch_target_sequence = sequence;
}

void detail::MpiTransportTestPeer::CorruptBatchReceivedPayloadNonfinite(
    MpiCollectiveTransport *transport, std::size_t sequence) {
  transport->impl_->corrupt_batch_received_payload_nonfinite_once = true;
  transport->impl_->corrupt_batch_target_sequence = sequence;
}

void detail::MpiTransportTestPeer::ResetRouteManifestBroadcastCount(
    MpiCollectiveTransport *transport) {
  transport->impl_->route_manifest_broadcast_count = 0;
}

std::size_t detail::MpiTransportTestPeer::route_manifest_broadcast_count(
    const MpiCollectiveTransport &transport) {
  return transport.impl_->route_manifest_broadcast_count;
}

std::size_t detail::MpiTransportTestPeer::fallback_wait_pairs(
    const MpiCollectiveTransport &transport) {
  return transport.impl_->fallback_wait_pairs;
}
#endif

std::size_t MpiCollectiveTransport::logical_rank() const noexcept {
  return impl_->logical_rank;
}
std::size_t MpiCollectiveTransport::logical_size() const noexcept {
  return impl_->logical_size;
}
std::uint64_t MpiCollectiveTransport::process_group_fingerprint() const noexcept {
  return impl_->fingerprint;
}
sam::benchmark::PerformanceProfileRecorder *
MpiCollectiveTransport::performance_profile_recorder() const noexcept {
  return impl_ == nullptr ? nullptr : impl_->recorder;
}

sam::distributed::DistributedFailureRecord MpiCollectiveTransport::Agree(
    const sam::distributed::CollectiveOperationKey &key,
    const sam::distributed::DistributedFailureRecord &local_status) {
  const std::array<std::uint64_t, 5> key_words = {
      key.process_group_fingerprint(), key.schedule_fingerprint(), key.event_id(),
      key.phase_ordinal(), key.state_generation()};
  const bool local_record_valid =
      IsKnownFailureCode(local_status.code()) &&
      (local_status.ok() ||
       (local_status.logical_rank() == impl_->logical_rank &&
        local_status.event_id() == key.event_id() &&
        local_status.phase_ordinal() == key.phase_ordinal()));

  // One unsigned MIN obtains key minima, complemented key maxima, validity,
  // and the first failing logical rank. Complement reverses the full uint64
  // order, including zero and UINT64_MAX, without signed conversion or overflow.
  constexpr std::size_t kValidityIndex = 2 * key_words.size();
  constexpr std::size_t kWinnerIndex = kValidityIndex + 1;
  std::array<std::uint64_t, kWinnerIndex + 1> local_words{};
  for (std::size_t index = 0; index < key_words.size(); ++index) {
    local_words[index] = key_words[index];
    local_words[key_words.size() + index] = ~key_words[index];
  }
  local_words[kValidityIndex] = local_record_valid ? 1 : 0;
  local_words[kWinnerIndex] =
      local_status.ok() ? std::numeric_limits<std::uint64_t>::max()
                        : static_cast<std::uint64_t>(impl_->logical_rank);
  std::array<std::uint64_t, local_words.size()> agreed_words{};
  RequireMpiSuccessOrAbort(
      impl_->communicator,
      ProfileMpiCall(
          impl_->recorder, sam::benchmark::NativeMpiOperation::kAllreduce,
          local_words.size() * sizeof(std::uint64_t),
          agreed_words.size() * sizeof(std::uint64_t), [&] {
            return MPI_Allreduce(local_words.data(), agreed_words.data(),
                                 static_cast<int>(local_words.size()),
                                 MPI_UINT64_T, MPI_MIN, impl_->communicator);
          }),
      "MPI_Allreduce(operation agreement)");

  std::array<std::uint64_t, key_words.size()> minimum{};
  bool keys_match = true;
  for (std::size_t index = 0; index < key_words.size(); ++index) {
    minimum[index] = agreed_words[index];
    keys_match = keys_match &&
        minimum[index] == ~agreed_words[key_words.size() + index];
  }
  if (!keys_match || minimum[0] != impl_->fingerprint ||
      agreed_words[kValidityIndex] != 1) {
    return ProtocolMismatch(minimum);
  }
  const std::uint64_t winner = agreed_words[kWinnerIndex];
  if (winner == std::numeric_limits<std::uint64_t>::max()) {
    return sam::distributed::NoDistributedFailure();
  }

  std::array<std::uint64_t, 4> failure_words{};
  if (winner == static_cast<std::uint64_t>(impl_->logical_rank)) {
    failure_words = {static_cast<std::uint64_t>(local_status.code()), winner,
                     local_status.event_id(), local_status.phase_ordinal()};
  }
  RequireMpiSuccessOrAbort(impl_->communicator,
                    ProfileMpiCall(
                        impl_->recorder,
                        sam::benchmark::NativeMpiOperation::kBcast,
                        winner == impl_->logical_rank
                            ? ObservedProduct(
                                  failure_words.size() * sizeof(std::uint64_t),
                                  impl_->logical_size - 1)
                            : 0,
                        winner == impl_->logical_rank
                            ? 0
                            : failure_words.size() * sizeof(std::uint64_t),
                        [&] {
                          return MPI_Bcast(
                              failure_words.data(),
                              static_cast<int>(failure_words.size()),
                              MPI_UINT64_T, static_cast<int>(winner),
                              impl_->communicator);
                        }),
                    "MPI_Bcast(first failure record)");
  return sam::distributed::BuildDistributedFailure(
      static_cast<sam::distributed::DistributedFailureCode>(failure_words[0]),
      static_cast<std::size_t>(failure_words[1]), failure_words[2],
      failure_words[3]);
}

sam::distributed::FixedTranscriptBatchCapability
MpiCollectiveTransport::fixed_transcript_batch_capability() const noexcept {
  return sam::distributed::FixedTranscriptBatchCapability::
       kPreparedPointToPointProgressV2;
}

std::optional<std::size_t> MpiCollectiveTransport::FixedTranscriptWindowStorageBytes(
    const std::size_t elements, const std::size_t width) const {
  if (width == 1) {
    if (elements == 0)
      throw sam::local::ResourceLimit("invalid native frame capacity");
    static_cast<void>(sam::local::CheckedMultiply({elements, sizeof(sam::Complex)}));
    return 0;
  }
  return BuildPreparedWindowStorageRequirements(
      elements, width, impl_->maximum_mpi_byte_count, true).bytes();
}

std::optional<std::size_t> MpiCollectiveTransport::FixedTranscriptWaveWindowStorageBytes(
    const std::size_t elements, const std::size_t width) const {
  return BuildPreparedWindowStorageRequirements(
      elements, width, impl_->maximum_mpi_byte_count, false).bytes();
}

sam::distributed::PreparedFixedTranscriptWaveResult
MpiCollectiveTransport::PrepareFixedTranscriptWave(
    const std::vector<sam::distributed::FixedTranscriptWavePreparationView>
        &panels) {
  sam::benchmark::ScopedPerformanceRegion metadata(
      impl_->recorder,
      sam::benchmark::PerformanceRegion::kRedistributionMetadata);
  using sam::distributed::BuildDistributedFailure;
  using sam::distributed::DistributedFailureCode;
  using WorkspaceAccess =
      sam::distributed::detail::FixedTranscriptBatchWorkspaceAccess;

  const auto event_id = panels.empty() || panels.front().intent == nullptr
                            ? UINT64_C(0)
                            : panels.front().intent->event_id();
  const auto phase = panels.empty() || panels.front().intent == nullptr
                         ? UINT64_C(0)
                         : panels.front().intent->base_phase_ordinal();
  const auto failure = [&](const DistributedFailureCode code) {
    return BuildDistributedFailure(code, impl_->logical_rank, event_id, phase);
  };

  std::unique_ptr<MpiPreparedFixedTranscriptWaveSession> session;
  std::vector<std::size_t> word_offsets;
  std::vector<std::uint64_t> local_counts;
  std::vector<std::uint64_t> reduced_counts;
  int local_allocation_ok = 1;
  try {
    if (panels.empty()) {
      throw sam::local::LocalInputError(
          "prepared fixed transcript wave is empty");
    }
    session = std::make_unique<MpiPreparedFixedTranscriptWaveSession>();
    session->transport_fingerprint = impl_->fingerprint;
    session->entries.reserve(panels.size());
    word_offsets.reserve(panels.size() + 1);
    word_offsets.push_back(0);
    std::size_t total_words = 0;
    std::size_t maximum_window_width = 0;
    std::size_t maximum_request_capacity = 0;
    std::size_t maximum_payload_capacity = 0;
    std::size_t maximum_bundle_word_capacity = 0;
    std::size_t maximum_bundle_decision_capacity = 0;
    for (const auto &panel : panels) {
      if (panel.intent == nullptr || panel.workspace == nullptr ||
          !panel.workspace->bound_to(*panel.intent) ||
          !WorkspaceAccess::local_counts_bound(*panel.workspace) ||
          panel.intent->process_group_fingerprint() != impl_->fingerprint ||
          panel.intent->logical_size() != impl_->logical_size ||
          panel.intent->event_id() != event_id) {
        throw sam::local::LocalInputError(
            "prepared fixed transcript wave panel is invalid");
      }
      const auto panel_words = panel.workspace->wire_word_capacity();
      if (panel_words >
          std::numeric_limits<std::size_t>::max() - total_words) {
        throw sam::local::ResourceLimit(
            "prepared fixed transcript wave metadata overflowed");
      }
      total_words += panel_words;
      if (total_words >
          static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw sam::local::ResourceLimit(
            "prepared fixed transcript wave metadata is too large");
      }
      word_offsets.push_back(total_words);

      MpiPreparedWaveEntry entry;
      entry.intent_fingerprint = panel.intent->fingerprint();
      const std::size_t window_width =
          panel.intent->maximum_inflight_frames();
      const auto requirements = BuildPreparedWindowStorageRequirements(
          panel.intent->maximum_frame_elements(), window_width,
          impl_->maximum_mpi_byte_count, false);
      maximum_window_width = std::max(maximum_window_width, window_width);
      maximum_request_capacity =
          std::max(maximum_request_capacity, requirements.requests);
      maximum_payload_capacity =
          std::max(maximum_payload_capacity, requirements.payloads);
      maximum_bundle_word_capacity =
          std::max(maximum_bundle_word_capacity, requirements.words);
      maximum_bundle_decision_capacity = std::max(
          maximum_bundle_decision_capacity, requirements.decisions);
      session->entries.push_back(std::move(entry));
    }
    ResizeAdmitted(&session->window_frames, maximum_window_width);
    ResizeAdmitted(&session->peer_bundles, maximum_window_width);
    ResizeAdmitted(&session->ordered_window_slots, maximum_window_width);
    ResizeAdmitted(&session->outbound_bundle_words, maximum_bundle_word_capacity);
    ResizeAdmitted(&session->inbound_bundle_words, maximum_bundle_word_capacity);
    ResizeAdmitted(&session->outbound_bundle_decisions, maximum_bundle_decision_capacity);
    ResizeAdmitted(&session->inbound_bundle_decisions, maximum_bundle_decision_capacity);
    ResizeAdmitted(&session->header_requests, maximum_request_capacity, MPI_REQUEST_NULL);
    ResizeAdmitted(&session->decision_requests, maximum_request_capacity, MPI_REQUEST_NULL);
    ResizeAdmitted(&session->payload_requests, maximum_payload_capacity, MPI_REQUEST_NULL);
    ResizeAdmitted(&session->payload_request_descriptors, maximum_payload_capacity);
    ResizeAdmitted(&session->completed_request_indices, maximum_payload_capacity);
    local_counts.resize(total_words);
    reduced_counts.resize(total_words);
    for (std::size_t index = 0; index < panels.size(); ++index) {
      if (impl_->logical_size > 1) {
        PackPairCounts(panels[index].workspace, *panels[index].intent,
                       impl_->logical_rank, local_counts.data() + index,
                       panels.size());
      }
    }
  } catch (const std::exception &) {
    local_allocation_ok = 0;
  }

  int collective_allocation_ok = 0;
  RequireMpiSuccessOrAbort(
      impl_->communicator,
      ProfileMpiCall(
          impl_->recorder, sam::benchmark::NativeMpiOperation::kAllreduce,
          sizeof(local_allocation_ok), sizeof(collective_allocation_ok), [&] {
            return MPI_Allreduce(&local_allocation_ok,
                                 &collective_allocation_ok, 1, MPI_INT,
                                 MPI_MIN, impl_->communicator);
          }),
      "MPI_Allreduce(fixed transcript wave allocation)");
  if (collective_allocation_ok == 0 || session == nullptr) {
    return {failure(DistributedFailureCode::kResource), nullptr};
  }

  if (impl_->logical_size > 1) {
    RequireMpiSuccessOrAbort(
        impl_->communicator,
        ProfileMpiCall(impl_->recorder, sam::benchmark::NativeMpiOperation::kAlltoall,
            impl_->logical_size * panels.size() * sizeof(std::uint64_t),
            impl_->logical_size * panels.size() * sizeof(std::uint64_t), [&] {
              return MPI_Alltoall(MPI_IN_PLACE, 0, MPI_UINT64_T,
                  local_counts.data(), static_cast<int>(panels.size()),
                  MPI_UINT64_T, impl_->communicator);
            }), "MPI_Alltoall(fixed transcript wave pair counts)");
    // Validate all peer-major panels before overwriting the aggregate buffer.
    for (std::size_t index = 0; index < panels.size(); ++index) {
      BindPairCountCertification(panels[index].workspace, *panels[index].intent,
          impl_->logical_rank, local_counts.data() + index, panels.size());
    }
  }
  for (std::size_t index = 0; index < panels.size(); ++index) {
    const auto words = panels[index].workspace->wire_word_capacity();
    const auto *source = WorkspaceAccess::local_counts(panels[index].workspace);
    if (words != 0) {
      std::copy(source, source + words, local_counts.data() + word_offsets[index]);
    }
  }
  std::uint64_t zero_count = 0;
  const int wire_word_count = static_cast<int>(local_counts.size());
  RequireMpiSuccessOrAbort(
      impl_->communicator,
      ProfileMpiCall(
          impl_->recorder, sam::benchmark::NativeMpiOperation::kAllreduce,
          local_counts.size() * sizeof(std::uint64_t),
          reduced_counts.size() * sizeof(std::uint64_t), [&] {
            return MPI_Allreduce(
                wire_word_count == 0 ? &zero_count : local_counts.data(),
                wire_word_count == 0 ? &zero_count : reduced_counts.data(),
                wire_word_count, MPI_UINT64_T, MPI_MAX,
                impl_->communicator);
          }),
      "MPI_Allreduce(fixed transcript wave phase counts)");

  for (std::size_t index = 0; index < panels.size(); ++index) {
    auto &workspace = *panels[index].workspace;
    const auto words = workspace.wire_word_capacity();
    auto *destination = WorkspaceAccess::reduced_counts(&workspace);
    if (words != 0) {
      std::copy(reduced_counts.begin() +
                    static_cast<std::ptrdiff_t>(word_offsets[index]),
                reduced_counts.begin() +
                    static_cast<std::ptrdiff_t>(word_offsets[index] + words),
                destination);
    }
    if (!WorkspaceAccess::PairCountsCertified(workspace, *panels[index].intent)) {
      return {failure(DistributedFailureCode::kProtocolMismatch), nullptr};
    }
    std::size_t effective_window = 0;
    std::size_t total_rounds = 0;
    if (!WorkspaceAccess::DeriveEffectiveWindow(
            workspace, *panels[index].intent, &effective_window) ||
        !WorkspaceAccess::DeriveFinalizedCounts(
            &workspace, *panels[index].intent, &total_rounds)) {
      return {failure(DistributedFailureCode::kResource), nullptr};
    }
    auto &entry = session->entries[index];
    entry.effective_window = effective_window;
    entry.transcript.emplace(WorkspaceAccess::Finalize(
        *panels[index].intent, std::move(workspace), total_rounds));
  }
  return {sam::distributed::NoDistributedFailure(), std::move(session)};
}

sam::distributed::PreparedFixedTranscriptBatchResult
MpiCollectiveTransport::ExchangePreparedFixedTranscript(
    const sam::distributed::CollectiveTranscriptIntentV1 &intent,
    const sam::distributed::FixedTranscriptFrameProvider &provider,
    sam::distributed::FixedTranscriptBatchWorkspace workspace) {
  return ExchangePreparedFixedTranscriptImpl(
      intent, provider, std::move(workspace), nullptr, 0);
}

sam::distributed::PreparedFixedTranscriptBatchResult
MpiCollectiveTransport::ExchangePreparedFixedTranscriptWavePanel(
    sam::distributed::PreparedFixedTranscriptWaveSession &session,
    const std::size_t panel_ordinal,
    const sam::distributed::CollectiveTranscriptIntentV1 &intent,
    const sam::distributed::FixedTranscriptFrameProvider &provider) {
  return ExchangePreparedFixedTranscriptImpl(
      intent, provider, std::nullopt, &session, panel_ordinal);
}

sam::distributed::PreparedFixedTranscriptBatchResult
MpiCollectiveTransport::ExchangePreparedFixedTranscriptImpl(
    const sam::distributed::CollectiveTranscriptIntentV1 &intent,
    const sam::distributed::FixedTranscriptFrameProvider &provider,
    std::optional<sam::distributed::FixedTranscriptBatchWorkspace> workspace,
    sam::distributed::PreparedFixedTranscriptWaveSession *wave_session,
    const std::size_t panel_ordinal) {
  using sam::distributed::BuildDistributedFailure;
  using sam::distributed::DistributedFailureCode;
  using sam::distributed::DistributedFailureRecord;
  using sam::distributed::FixedTranscriptBatchWorkspace;
  using sam::distributed::NoDistributedFailure;
  using WorkspaceAccess =
      sam::distributed::detail::FixedTranscriptBatchWorkspaceAccess;

  const std::uint64_t final_phase = intent.base_phase_ordinal() + UINT64_C(1);
  const auto failure = [&](DistributedFailureCode code) {
    return BuildDistributedFailure(code, impl_->logical_rank, intent.event_id(),
                                   final_phase);
  };

  auto *prepared_wave =
      dynamic_cast<MpiPreparedFixedTranscriptWaveSession *>(wave_session);
  MpiPreparedWaveEntry *wave_entry = nullptr;
  const bool provider_valid =
      provider.provider_contract_fingerprint() ==
          intent.provider_contract_fingerprint() &&
      provider.phase_count() == intent.symmetric_phase_count();
  if (wave_session != nullptr) {
    if (prepared_wave == nullptr ||
        prepared_wave->transport_fingerprint != impl_->fingerprint ||
        panel_ordinal != prepared_wave->next_panel_ordinal ||
        panel_ordinal >= prepared_wave->entries.size()) {
      return {failure(DistributedFailureCode::kProtocolMismatch), std::nullopt,
              {}};
    }
    wave_entry = &prepared_wave->entries[panel_ordinal];
    if (wave_entry->intent_fingerprint != intent.fingerprint() ||
        !wave_entry->transcript.has_value()) {
      return {failure(DistributedFailureCode::kProtocolMismatch), std::nullopt,
              {}};
    }
  }
  const bool workspace_valid =
      workspace.has_value() && workspace->bound_to(intent) &&
      WorkspaceAccess::local_counts_bound(*workspace);
  if (!provider_valid || (wave_entry == nullptr && !workspace_valid) ||
      (wave_entry != nullptr && workspace.has_value())) {
    return {failure(DistributedFailureCode::kProtocolMismatch), std::nullopt,
            {}};
  }

  std::size_t effective_window = 0;
  std::optional<sam::distributed::FinalizedCollectiveTranscriptV1> transcript;
  if (wave_entry != nullptr) {
    effective_window = wave_entry->effective_window;
    transcript.emplace(std::move(*wave_entry->transcript));
    wave_entry->transcript.reset();
    ++prepared_wave->next_panel_ordinal;
  } else {
    std::uint64_t zero_count = 0;
    const int wire_word_count =
        static_cast<int>(workspace->wire_word_capacity());
    auto *local_counts = WorkspaceAccess::local_counts(&*workspace);
    auto *reduced_counts = WorkspaceAccess::reduced_counts(&*workspace);
    {
      sam::benchmark::ScopedPerformanceRegion metadata(
          impl_->recorder,
          sam::benchmark::PerformanceRegion::kRedistributionMetadata);
      if (impl_->logical_size > 1) {
        PackPairCounts(&*workspace, intent, impl_->logical_rank, reduced_counts, 1);
        RequireMpiSuccessOrAbort(
            impl_->communicator,
            ProfileMpiCall(impl_->recorder, sam::benchmark::NativeMpiOperation::kAlltoall,
                impl_->logical_size * sizeof(std::uint64_t),
                impl_->logical_size * sizeof(std::uint64_t), [&] {
                  return MPI_Alltoall(MPI_IN_PLACE, 0, MPI_UINT64_T,
                      reduced_counts, 1, MPI_UINT64_T, impl_->communicator);
                }), "MPI_Alltoall(fixed transcript pair counts)");
        BindPairCountCertification(&*workspace, intent, impl_->logical_rank,
                                   reduced_counts, 1);
      }
    }
    {
      sam::benchmark::ScopedPerformanceRegion metadata(
          impl_->recorder,
          sam::benchmark::PerformanceRegion::kRedistributionMetadata);
      RequireMpiSuccessOrAbort(
          impl_->communicator,
          ProfileMpiCall(
              impl_->recorder, sam::benchmark::NativeMpiOperation::kAllreduce,
              workspace->wire_word_capacity() * sizeof(std::uint64_t),
              workspace->wire_word_capacity() * sizeof(std::uint64_t), [&] {
                return MPI_Allreduce(
                    wire_word_count == 0 ? &zero_count : local_counts,
                    wire_word_count == 0 ? &zero_count : reduced_counts,
                    wire_word_count, MPI_UINT64_T, MPI_MAX,
                    impl_->communicator);
              }),
          "MPI_Allreduce(fixed transcript phase repeats and window cap)");
    }
    if (!WorkspaceAccess::PairCountsCertified(*workspace, intent)) {
      return {failure(DistributedFailureCode::kProtocolMismatch), std::nullopt, {}};
    }
    std::size_t total_rounds = 0;
    if (!WorkspaceAccess::DeriveEffectiveWindow(*workspace, intent,
                                                &effective_window) ||
        !WorkspaceAccess::DeriveFinalizedCounts(&*workspace, intent,
                                                &total_rounds)) {
      return {failure(DistributedFailureCode::kResource), std::nullopt, {}};
    }
    transcript.emplace(WorkspaceAccess::Finalize(
        intent, std::move(*workspace), total_rounds));
  }
  sam::distributed::FixedTranscriptBatchStatistics statistics{};
  statistics.local_inflight_frame_cap = intent.maximum_inflight_frames();
  statistics.effective_inflight_frames = effective_window;
  DistributedFailureRecord sticky = NoDistributedFailure();

  if (effective_window == 1) {
  for (std::size_t nonempty = 0;
       nonempty < transcript->nonempty_phase_count(); ++nonempty) {
    const std::size_t phase = transcript->phase_ordinal(nonempty);
    const auto peer = RoundRobinPeer(impl_->logical_size, phase,
                                     impl_->logical_rank);
    if (!peer.has_value()) continue;
    const std::size_t repeats = transcript->local_phase_repeat_count(phase);
    const std::size_t prefix = transcript->round_prefix(nonempty);
    for (std::size_t repeat = 0; repeat < repeats; ++repeat) {
      const std::size_t sequence = prefix + repeat;
      const auto frame = provider.frame(phase, repeat, *peer);
      if (sticky.ok() &&
          !BatchFrameIsValid(frame, impl_->logical_rank, *peer,
                             intent.maximum_frame_elements())) {
        sticky = failure(DistributedFailureCode::kProtocolMismatch);
      }

      BatchHeaderWords outbound_header = BuildBatchHeader(
          intent, phase, repeat, sequence, impl_->logical_rank, *peer, sticky,
          frame);
#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
      if (impl_->corrupt_batch_header_present_once &&
          sequence == impl_->corrupt_batch_target_sequence) {
        outbound_header[kBatchOutboundPresent] =
            outbound_header[kBatchOutboundPresent] == 0 ? 1 : 0;
        impl_->corrupt_batch_header_present_once = false;
      }
      if (impl_->corrupt_batch_header_status_once &&
          sequence == impl_->corrupt_batch_target_sequence) {
        outbound_header[kBatchStatus] = static_cast<std::uint64_t>(
            DistributedFailureCode::kResource);
        impl_->corrupt_batch_header_status_once = false;
      }
      if (impl_->corrupt_batch_header_phase_once &&
          sequence == impl_->corrupt_batch_target_sequence) {
        ++outbound_header[kBatchPhase];
        impl_->corrupt_batch_header_phase_once = false;
      }
      if (impl_->corrupt_batch_header_sequence_once &&
          sequence == impl_->corrupt_batch_target_sequence) {
        ++outbound_header[kBatchSequence];
        impl_->corrupt_batch_header_sequence_once = false;
      }
      if (impl_->corrupt_batch_header_digest_once &&
          sequence == impl_->corrupt_batch_target_sequence) {
        ++outbound_header[kBatchOutboundDigest];
        impl_->corrupt_batch_header_digest_once = false;
      }
      if (impl_->corrupt_batch_header_count_once &&
          sequence == impl_->corrupt_batch_target_sequence) {
        ++outbound_header[kBatchOutboundCount];
        impl_->corrupt_batch_header_count_once = false;
      }
#endif
      BatchHeaderWords inbound_header{};
      {
        sam::benchmark::ScopedPerformanceRegion metadata(
            impl_->recorder,
            sam::benchmark::PerformanceRegion::kRedistributionMetadata);
#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
        RequestPair requests(impl_->communicator,
                             &impl_->omit_explicit_wait_once,
                             &impl_->fallback_wait_pairs, impl_->recorder);
#else
        RequestPair requests(impl_->communicator, nullptr, nullptr,
                             impl_->recorder);
#endif
        RequireMpiSuccessOrAbort(
            impl_->communicator,
            ProfileMpiCall(
                impl_->recorder, sam::benchmark::NativeMpiOperation::kIrecv, 0,
                sizeof(inbound_header), [&] {
                  return MPI_Irecv(
                      inbound_header.data(),
                      static_cast<int>(inbound_header.size()), MPI_UINT64_T,
                      static_cast<int>(*peer), kExchangeTag,
                      impl_->communicator, requests.receive_slot());
                }),
            "MPI_Irecv(fixed transcript header)");
        RequireMpiSuccessOrAbort(
            impl_->communicator,
            ProfileMpiCall(
                impl_->recorder, sam::benchmark::NativeMpiOperation::kIsend,
                sizeof(outbound_header), 0, [&] {
                  return MPI_Isend(
                      outbound_header.data(),
                      static_cast<int>(outbound_header.size()), MPI_UINT64_T,
                      static_cast<int>(*peer), kExchangeTag,
                      impl_->communicator, requests.send_slot());
                }),
            "MPI_Isend(fixed transcript header)");
        requests.Complete("MPI_Waitall(fixed transcript header)");
      }
      ++statistics.scheduled_pair_rounds;
      ++statistics.header_exchanges;

      const bool header_matches =
          BatchHeaderMatches(inbound_header, intent, phase, repeat, sequence,
                             impl_->logical_rank, *peer, frame);
      if (sticky.ok() && !header_matches) {
        sticky = failure(DistributedFailureCode::kProtocolMismatch);
      }
      if (sticky.ok() &&
          inbound_header[kBatchStatus] !=
              static_cast<std::uint64_t>(DistributedFailureCode::kNone)) {
        sticky = failure(static_cast<DistributedFailureCode>(
            inbound_header[kBatchStatus]));
      }
      std::uint64_t local_decision =
          sticky.ok() && header_matches &&
                  inbound_header[kBatchStatus] ==
                      static_cast<std::uint64_t>(DistributedFailureCode::kNone)
              ? 1
              : 0;
      std::uint64_t peer_decision = 0;
      {
        sam::benchmark::ScopedPerformanceRegion metadata(
            impl_->recorder,
            sam::benchmark::PerformanceRegion::kRedistributionMetadata);
#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
        RequestPair requests(impl_->communicator,
                             &impl_->omit_explicit_wait_once,
                             &impl_->fallback_wait_pairs, impl_->recorder);
#else
        RequestPair requests(impl_->communicator, nullptr, nullptr,
                             impl_->recorder);
#endif
        RequireMpiSuccessOrAbort(
            impl_->communicator,
            ProfileMpiCall(
                impl_->recorder, sam::benchmark::NativeMpiOperation::kIrecv, 0,
                sizeof(peer_decision), [&] {
                  return MPI_Irecv(&peer_decision, 1, MPI_UINT64_T,
                                   static_cast<int>(*peer), kExchangeTag,
                                   impl_->communicator,
                                   requests.receive_slot());
                }),
            "MPI_Irecv(fixed transcript decision)");
        RequireMpiSuccessOrAbort(
            impl_->communicator,
            ProfileMpiCall(
                impl_->recorder, sam::benchmark::NativeMpiOperation::kIsend,
                sizeof(local_decision), 0, [&] {
                  return MPI_Isend(&local_decision, 1, MPI_UINT64_T,
                                   static_cast<int>(*peer), kExchangeTag,
                                   impl_->communicator,
                                   requests.send_slot());
                }),
            "MPI_Isend(fixed transcript decision)");
        requests.Complete("MPI_Waitall(fixed transcript decision)");
      }
      ++statistics.decision_exchanges;
      if (sticky.ok() && peer_decision != 1) {
        sticky = failure(DistributedFailureCode::kProtocolMismatch);
      }
      const bool transfer = local_decision == 1 && peer_decision == 1;
      if (!transfer) continue;

      const std::size_t outbound_ranges =
          frame.outbound.has_value()
              ? sam::distributed::TransferByteRangeCount(
                    frame.outbound->identity.element_count,
                    sizeof(sam::Complex), impl_->maximum_mpi_byte_count)
              : 0;
      const std::size_t inbound_ranges =
          frame.inbound.has_value()
              ? sam::distributed::TransferByteRangeCount(
                    frame.inbound->identity.element_count,
                    sizeof(sam::Complex), impl_->maximum_mpi_byte_count)
              : 0;
      const std::size_t range_count =
          std::max(outbound_ranges, inbound_ranges);
      sam::benchmark::ScopedPerformanceRegion payload_region(
          impl_->recorder,
          sam::benchmark::PerformanceRegion::kRedistributionPayload);
      for (std::size_t ordinal = 0; ordinal < range_count; ++ordinal) {
#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
        RequestPair requests(impl_->communicator,
                             &impl_->omit_explicit_wait_once,
                             &impl_->fallback_wait_pairs, impl_->recorder);
#else
        RequestPair requests(impl_->communicator, nullptr, nullptr,
                             impl_->recorder);
#endif
        if (frame.inbound.has_value() && ordinal < inbound_ranges) {
          const auto range = sam::distributed::BuildTransferByteRange(
              frame.inbound->identity.element_count, sizeof(sam::Complex),
              impl_->maximum_mpi_byte_count, ordinal);
          RequireMpiSuccessOrAbort(
              impl_->communicator,
              ProfileMpiCall(
                  impl_->recorder, sam::benchmark::NativeMpiOperation::kIrecv,
                  0, range.byte_count, [&] {
                    return MPI_Irecv(
                        BytePointer(frame.inbound->payload, range.byte_offset),
                        CheckedMpiByteCount(range.byte_count), MPI_BYTE,
                        static_cast<int>(*peer), kExchangeTag,
                        impl_->communicator, requests.receive_slot());
                  }),
              "MPI_Irecv(fixed transcript payload)");
        }
        if (frame.outbound.has_value() && ordinal < outbound_ranges) {
          const auto range = sam::distributed::BuildTransferByteRange(
              frame.outbound->identity.element_count, sizeof(sam::Complex),
              impl_->maximum_mpi_byte_count, ordinal);
          RequireMpiSuccessOrAbort(
              impl_->communicator,
              ProfileMpiCall(
                  impl_->recorder, sam::benchmark::NativeMpiOperation::kIsend,
                  range.byte_count, 0, [&] {
                    return MPI_Isend(
                        BytePointer(frame.outbound->payload, range.byte_offset),
                        CheckedMpiByteCount(range.byte_count), MPI_BYTE,
                        static_cast<int>(*peer), kExchangeTag,
                        impl_->communicator, requests.send_slot());
                  }),
              "MPI_Isend(fixed transcript payload)");
        }
        requests.Complete("MPI_Waitall(fixed transcript payload)");
      }

      if (frame.outbound.has_value()) {
        ++statistics.outbound_payload_frames;
        statistics.outbound_payload_elements +=
            frame.outbound->identity.element_count;
        statistics.outbound_payload_bytes +=
            frame.outbound->identity.element_count * sizeof(sam::Complex);
      }
      if (frame.inbound.has_value()) {
        ++statistics.inbound_payload_frames;
        statistics.inbound_payload_elements +=
            frame.inbound->identity.element_count;
        statistics.inbound_payload_bytes +=
            frame.inbound->identity.element_count * sizeof(sam::Complex);
#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
        if (impl_->corrupt_batch_received_payload_nonfinite_once &&
            sequence == impl_->corrupt_batch_target_sequence &&
            frame.inbound->identity.element_count != 0) {
          frame.inbound->payload[0] = sam::Complex(
              std::numeric_limits<double>::quiet_NaN(), 0.0);
          impl_->corrupt_batch_received_payload_nonfinite_once = false;
        }
#endif
        if (sticky.ok() &&
            (!PayloadIsFinite(frame.inbound->payload,
                              frame.inbound->identity.element_count) ||
             sam::distributed::BitwiseComplexDigest(
                 frame.inbound->payload,
                 frame.inbound->identity.element_count) !=
                 inbound_header[kBatchOutboundDigest])) {
          sticky = failure(DistributedFailureCode::kProtocolMismatch);
        }
        if (sticky.ok()) {
          *frame.inbound->sender_payload_digest =
              inbound_header[kBatchOutboundDigest];
          const auto completion = provider.OnInboundFrameComplete(
              phase, repeat, *peer);
          if (completion != DistributedFailureCode::kNone) {
            sticky = failure(completion);
          }
        }
        ++statistics.progressively_completed_inbound_frames;
      }
    }
  }
  return {sticky, std::move(transcript), statistics};
  }

  const std::size_t window_width = effective_window;
  const bool small_payloads = wave_entry == nullptr;
  std::size_t staging_per_peer = 0;
  std::vector<unsigned char> outbound_staging;
  std::vector<unsigned char> inbound_staging;
  std::vector<PreparedWindowFrame> local_window_frames;
  std::vector<PreparedPeerBundle> local_peer_bundles;
  std::vector<std::size_t> local_ordered_window_slots;
  std::vector<std::uint64_t> local_outbound_bundle_words;
  std::vector<std::uint64_t> local_inbound_bundle_words;
  std::vector<std::uint64_t> local_outbound_bundle_decisions;
  std::vector<std::uint64_t> local_inbound_bundle_decisions;
  std::vector<MPI_Request> local_header_requests;
  std::vector<MPI_Request> local_decision_requests;
  std::vector<MPI_Request> local_payload_requests;
  std::vector<PreparedPayloadRequestDescriptor>
      local_payload_request_descriptors;
  std::vector<int> local_completed_request_indices;
  auto *window_frames = wave_entry == nullptr ? &local_window_frames
                                               : &prepared_wave->window_frames;
  auto *peer_bundles = wave_entry == nullptr ? &local_peer_bundles
                                              : &prepared_wave->peer_bundles;
  auto *ordered_window_slots =
      wave_entry == nullptr ? &local_ordered_window_slots
                            : &prepared_wave->ordered_window_slots;
  auto *outbound_bundle_words =
      wave_entry == nullptr ? &local_outbound_bundle_words
                            : &prepared_wave->outbound_bundle_words;
  auto *inbound_bundle_words =
      wave_entry == nullptr ? &local_inbound_bundle_words
                            : &prepared_wave->inbound_bundle_words;
  auto *outbound_bundle_decisions =
      wave_entry == nullptr ? &local_outbound_bundle_decisions
                            : &prepared_wave->outbound_bundle_decisions;
  auto *inbound_bundle_decisions =
      wave_entry == nullptr ? &local_inbound_bundle_decisions
                            : &prepared_wave->inbound_bundle_decisions;
  auto *header_requests = wave_entry == nullptr ? &local_header_requests
                                                 : &prepared_wave->header_requests;
  auto *decision_requests =
      wave_entry == nullptr ? &local_decision_requests
                            : &prepared_wave->decision_requests;
  auto *payload_requests = wave_entry == nullptr ? &local_payload_requests
                                                  : &prepared_wave->payload_requests;
  auto *payload_request_descriptors =
      wave_entry == nullptr ? &local_payload_request_descriptors
                            : &prepared_wave->payload_request_descriptors;
  auto *completed_request_indices =
      wave_entry == nullptr ? &local_completed_request_indices
                            : &prepared_wave->completed_request_indices;
  if (wave_entry == nullptr) {
    int local_allocation_ok = 1;
    try {
      const auto requirements = BuildPreparedWindowStorageRequirements(
          intent.maximum_frame_elements(), window_width,
          impl_->maximum_mpi_byte_count, true);
      ResizeAdmitted(window_frames, requirements.width);
      ResizeAdmitted(peer_bundles, requirements.width);
      ResizeAdmitted(ordered_window_slots, requirements.width);
      ResizeAdmitted(outbound_bundle_words, requirements.words);
      ResizeAdmitted(inbound_bundle_words, requirements.words);
      ResizeAdmitted(outbound_bundle_decisions, requirements.decisions);
      ResizeAdmitted(inbound_bundle_decisions, requirements.decisions);
      ResizeAdmitted(header_requests, requirements.requests, MPI_REQUEST_NULL);
      ResizeAdmitted(decision_requests, requirements.requests, MPI_REQUEST_NULL);
      ResizeAdmitted(payload_requests, requirements.payloads, MPI_REQUEST_NULL);
      ResizeAdmitted(payload_request_descriptors, requirements.payloads);
      ResizeAdmitted(completed_request_indices, requirements.payloads);
      staging_per_peer = requirements.staging_per_peer;
      ResizeAdmitted(&outbound_staging, requirements.width * staging_per_peer);
      ResizeAdmitted(&inbound_staging, requirements.width * staging_per_peer);
    } catch (const std::exception &) {
      local_allocation_ok = 0;
    }
    int collective_allocation_ok = 0;
    {
      sam::benchmark::ScopedPerformanceRegion metadata(
          impl_->recorder,
          sam::benchmark::PerformanceRegion::kRedistributionMetadata);
      RequireMpiSuccessOrAbort(
          impl_->communicator,
          ProfileMpiCall(
              impl_->recorder, sam::benchmark::NativeMpiOperation::kAllreduce,
              sizeof(local_allocation_ok), sizeof(collective_allocation_ok),
              [&] {
                return MPI_Allreduce(&local_allocation_ok,
                                     &collective_allocation_ok, 1, MPI_INT,
                                     MPI_MIN, impl_->communicator);
              }),
          "MPI_Allreduce(fixed transcript window allocation)");
    }
    if (collective_allocation_ok == 0) {
      return {failure(DistributedFailureCode::kResource),
              std::move(transcript), statistics};
    }
  }

  bool *omit_explicit_wait_once = nullptr;
  std::size_t *fallback_wait_batches = nullptr;
#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
  omit_explicit_wait_once = &impl_->omit_explicit_wait_once;
  fallback_wait_batches = &impl_->fallback_wait_pairs;
#endif

  std::size_t nonempty_index = 0;
  std::size_t next_sequence = NextLocalSequence(*transcript, impl_->logical_size,
      impl_->logical_rank, 0, &nonempty_index);
  while (next_sequence < transcript->total_rounds()) {
    const std::size_t window_begin = next_sequence - next_sequence % window_width;
    const std::size_t window_end = window_begin +
        std::min(window_width, transcript->total_rounds() - window_begin);
    std::size_t window_count = 0;
    while (next_sequence < window_end) {
      auto &entry = (*window_frames)[window_count++];
      entry = {};
      entry.sequence = next_sequence;
      entry.phase = transcript->phase_ordinal(nonempty_index);
      entry.repeat = entry.sequence - transcript->round_prefix(nonempty_index);
      entry.peer = RoundRobinPeer(impl_->logical_size, entry.phase,
                                  impl_->logical_rank);
      next_sequence = NextLocalSequence(*transcript, impl_->logical_size,
          impl_->logical_rank, next_sequence + 1, &nonempty_index);
      if (!entry.peer.has_value()) continue;
      entry.frame =
          provider.frame(entry.phase, entry.repeat, *entry.peer);
      if (sticky.ok() &&
          !BatchFrameIsValid(entry.frame, impl_->logical_rank, *entry.peer,
                             intent.maximum_frame_elements())) {
        sticky = failure(DistributedFailureCode::kProtocolMismatch);
      }
      entry.outbound_header = BuildBatchHeader(
          intent, entry.phase, entry.repeat, entry.sequence,
          impl_->logical_rank, *entry.peer, sticky, entry.frame);
#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
      if (impl_->corrupt_batch_header_present_once &&
          entry.sequence == impl_->corrupt_batch_target_sequence) {
        entry.outbound_header[kBatchOutboundPresent] =
            entry.outbound_header[kBatchOutboundPresent] == 0 ? 1 : 0;
        impl_->corrupt_batch_header_present_once = false;
      }
      if (impl_->corrupt_batch_header_status_once &&
          entry.sequence == impl_->corrupt_batch_target_sequence) {
        entry.outbound_header[kBatchStatus] = static_cast<std::uint64_t>(
            DistributedFailureCode::kResource);
        impl_->corrupt_batch_header_status_once = false;
      }
      if (impl_->corrupt_batch_header_phase_once &&
          entry.sequence == impl_->corrupt_batch_target_sequence) {
        ++entry.outbound_header[kBatchPhase];
        impl_->corrupt_batch_header_phase_once = false;
      }
      if (impl_->corrupt_batch_header_sequence_once &&
          entry.sequence == impl_->corrupt_batch_target_sequence) {
        ++entry.outbound_header[kBatchSequence];
        impl_->corrupt_batch_header_sequence_once = false;
      }
      if (impl_->corrupt_batch_header_count_once &&
          entry.sequence == impl_->corrupt_batch_target_sequence) {
        ++entry.outbound_header[kBatchOutboundCount];
        impl_->corrupt_batch_header_count_once = false;
      }
#endif
    }

    std::size_t bundle_count = 0;
    if (!BuildPreparedPeerBundles(
            *window_frames, window_count, impl_->logical_size, peer_bundles,
            ordered_window_slots, outbound_bundle_words->size(),
            outbound_bundle_decisions->size(), &bundle_count)) {
      throw sam::local::InternalFault(
          "fixed transcript peer-bundle construction failed");
    }
    for (std::size_t bundle_index = 0; bundle_index < bundle_count;
         ++bundle_index) {
      if (!PackWindowBundle(
              &(*peer_bundles)[bundle_index], intent, window_begin,
              impl_->logical_rank, *ordered_window_slots, *window_frames,
              outbound_bundle_words, small_payloads)) {
        throw sam::local::InternalFault(
            "fixed transcript peer-bundle packing failed");
      }
    }

#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
    for (std::size_t bundle_index = 0; bundle_index < bundle_count;
         ++bundle_index) {
      const auto &bundle = (*peer_bundles)[bundle_index];
      for (std::size_t entry_index = 0; entry_index < bundle.entry_count;
           ++entry_index) {
        const std::size_t slot = (*ordered_window_slots)[
            bundle.ordered_slot_begin + entry_index];
        if ((*window_frames)[slot].sequence !=
            impl_->corrupt_batch_target_sequence) {
          continue;
        }
        if (impl_->corrupt_window_bundle_identity_once) {
          ++(*outbound_bundle_words)[bundle.word_begin +
                                     kWindowBundleBegin];
          impl_->corrupt_window_bundle_identity_once = false;
        }
        if (impl_->corrupt_window_bundle_entry_count_once) {
          ++(*outbound_bundle_words)[bundle.word_begin +
                                     kWindowBundleEntryCount];
          impl_->corrupt_window_bundle_entry_count_once = false;
        }
        if (impl_->corrupt_batch_header_digest_once) {
          const std::size_t embedded_digest =
              bundle.word_begin + kWindowBundleEnvelopeWordCount +
              entry_index * kWindowBundleEntryWordCount + 1;
          ++(*outbound_bundle_words)[embedded_digest];
          impl_->corrupt_batch_header_digest_once = false;
        }
      }
    }
#endif

    {
      sam::benchmark::ScopedPerformanceRegion metadata(
          impl_->recorder,
          sam::benchmark::PerformanceRegion::kRedistributionMetadata);
      RequestBatch requests(impl_->communicator, header_requests,
                            omit_explicit_wait_once, fallback_wait_batches,
                            impl_->recorder);
      for (std::size_t bundle_index = 0; bundle_index < bundle_count;
           ++bundle_index) {
        const auto &bundle = (*peer_bundles)[bundle_index];
        const std::size_t bytes =
            bundle.word_count * sizeof(std::uint64_t);
        RequireMpiSuccessOrAbort(
            impl_->communicator,
            ProfileMpiCall(
                impl_->recorder, sam::benchmark::NativeMpiOperation::kIrecv,
                0, bytes, [&] {
                  return MPI_Irecv(
                      inbound_bundle_words->data() + bundle.word_begin,
                      static_cast<int>(bundle.word_count), MPI_UINT64_T,
                      static_cast<int>(bundle.peer), kExchangeTag,
                      impl_->communicator, requests.receive_slot());
                }),
            "MPI_Irecv(fixed transcript header bundle)");
        RequireMpiSuccessOrAbort(
            impl_->communicator,
            ProfileMpiCall(
                impl_->recorder, sam::benchmark::NativeMpiOperation::kIsend,
                bytes, 0, [&] {
                  return MPI_Isend(
                      outbound_bundle_words->data() + bundle.word_begin,
                      static_cast<int>(bundle.word_count), MPI_UINT64_T,
                      static_cast<int>(bundle.peer), kExchangeTag,
                      impl_->communicator, requests.send_slot());
                }),
            "MPI_Isend(fixed transcript header bundle)");
      }
      requests.Complete("MPI_Waitall(fixed transcript header bundles)");
    }

    statistics.peer_metadata_bundles += bundle_count;
    statistics.control_isend_calls += bundle_count;
    statistics.control_irecv_calls += bundle_count;
    for (std::size_t bundle_index = 0; bundle_index < bundle_count;
         ++bundle_index) {
      auto &bundle = (*peer_bundles)[bundle_index];
      statistics.scheduled_pair_rounds += bundle.entry_count;
      statistics.header_exchanges += bundle.entry_count;
      statistics.bundled_header_entries += bundle.entry_count;
      statistics.bundled_header_bytes +=
          bundle.word_count * sizeof(std::uint64_t);
      bundle.headers_match = ValidateWindowBundle(
          &bundle, intent, window_begin, impl_->logical_rank,
          *ordered_window_slots, window_frames, *inbound_bundle_words, small_payloads);
      if (sticky.ok() && !bundle.headers_match) {
        sticky = failure(DistributedFailureCode::kProtocolMismatch);
      }
      if (sticky.ok() &&
          bundle.remote_failure != static_cast<std::uint64_t>(
                                       DistributedFailureCode::kNone)) {
        sticky = failure(
            static_cast<DistributedFailureCode>(bundle.remote_failure));
      }
    }

    if (small_payloads && sticky.ok() &&
        !InboundWindowRangesDisjoint(*window_frames, window_count)) {
      sticky = failure(DistributedFailureCode::kProtocolMismatch);
    }
    for (std::size_t bundle_index = 0; bundle_index < bundle_count;
         ++bundle_index) {
      auto &bundle = (*peer_bundles)[bundle_index];
      if (small_payloads && sticky.ok()) {
        PrepareSmallPayloadBundle(&bundle, *ordered_window_slots, window_frames,
            staging_per_peer, outbound_staging.data() +
                bundle.ordered_slot_begin * staging_per_peer);
      }
      bundle.local_accepted =
          sticky.ok() && bundle.headers_match &&
          bundle.remote_failure == static_cast<std::uint64_t>(
                                       DistributedFailureCode::kNone);
      BuildWindowBundleDecision(bundle, intent, window_begin,
                                impl_->logical_rank, bundle.local_accepted,
                                sticky.code(), outbound_bundle_decisions, small_payloads);
    }

#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
    if (impl_->corrupt_window_bundle_decision_identity_once) {
      for (std::size_t bundle_index = 0; bundle_index < bundle_count;
           ++bundle_index) {
        const auto &bundle = (*peer_bundles)[bundle_index];
        bool contains_target = false;
        for (std::size_t entry_index = 0; entry_index < bundle.entry_count;
             ++entry_index) {
          const std::size_t slot = (*ordered_window_slots)[
              bundle.ordered_slot_begin + entry_index];
          contains_target = contains_target ||
                            (*window_frames)[slot].sequence ==
                                impl_->corrupt_batch_target_sequence;
        }
        if (contains_target) {
          ++(*outbound_bundle_decisions)[bundle.decision_word_begin +
                                         kWindowDecisionBegin];
          impl_->corrupt_window_bundle_decision_identity_once = false;
          break;
        }
      }
    }
#endif

    {
      sam::benchmark::ScopedPerformanceRegion metadata(
          impl_->recorder,
          sam::benchmark::PerformanceRegion::kRedistributionMetadata);
      RequestBatch requests(impl_->communicator, decision_requests,
                            omit_explicit_wait_once, fallback_wait_batches,
                            impl_->recorder);
      for (std::size_t bundle_index = 0; bundle_index < bundle_count;
           ++bundle_index) {
        const auto &bundle = (*peer_bundles)[bundle_index];
        constexpr std::size_t kDecisionBytes =
            kWindowBundleDecisionWordCount * sizeof(std::uint64_t);
        RequireMpiSuccessOrAbort(
            impl_->communicator,
            ProfileMpiCall(
                impl_->recorder, sam::benchmark::NativeMpiOperation::kIrecv,
                0, kDecisionBytes, [&] {
                  return MPI_Irecv(
                      inbound_bundle_decisions->data() +
                          bundle.decision_word_begin,
                      static_cast<int>(kWindowBundleDecisionWordCount),
                      MPI_UINT64_T, static_cast<int>(bundle.peer),
                      kExchangeTag, impl_->communicator,
                      requests.receive_slot());
                }),
            "MPI_Irecv(fixed transcript bundle decision)");
        RequireMpiSuccessOrAbort(
            impl_->communicator,
            ProfileMpiCall(
                impl_->recorder, sam::benchmark::NativeMpiOperation::kIsend,
                kDecisionBytes, 0, [&] {
                  return MPI_Isend(
                      outbound_bundle_decisions->data() +
                          bundle.decision_word_begin,
                      static_cast<int>(kWindowBundleDecisionWordCount),
                      MPI_UINT64_T, static_cast<int>(bundle.peer),
                      kExchangeTag, impl_->communicator,
                      requests.send_slot());
                }),
            "MPI_Isend(fixed transcript bundle decision)");
      }
      requests.Complete("MPI_Waitall(fixed transcript bundle decisions)");
    }

    statistics.control_isend_calls += bundle_count;
    statistics.control_irecv_calls += bundle_count;
    statistics.bundled_decision_bytes +=
        bundle_count * kWindowBundleDecisionWordCount * sizeof(std::uint64_t);
    for (std::size_t bundle_index = 0; bundle_index < bundle_count;
         ++bundle_index) {
      auto &bundle = (*peer_bundles)[bundle_index];
      statistics.decision_exchanges += bundle.entry_count;
      bundle.decision_matches = WindowBundleDecisionMatches(
          bundle, intent, window_begin, impl_->logical_rank,
          *inbound_bundle_decisions, small_payloads);
      // Without a valid decision identity the peer may already post payloads.
      // This two-message control protocol cannot safely negotiate recovery;
      // terminate the communicator instead of entering an unmatched wait.
      RequireMpiSuccessOrAbort(impl_->communicator,
          bundle.decision_matches ? MPI_SUCCESS : MPI_ERR_OTHER,
          "invalid fixed transcript bundle decision identity");
      const auto *decision = inbound_bundle_decisions->data() +
                             bundle.decision_word_begin;
      bundle.peer_accepted =
          bundle.decision_matches && decision[kWindowDecisionAccepted] == 1;
      if (sticky.ok() && !bundle.decision_matches) {
        sticky = failure(DistributedFailureCode::kProtocolMismatch);
      }
      if (sticky.ok() && !bundle.peer_accepted) {
        const auto remote_failure =
            decision[kWindowDecisionFailure];
        sticky = failure(
            remote_failure == static_cast<std::uint64_t>(
                                  DistributedFailureCode::kNone)
                ? DistributedFailureCode::kProtocolMismatch
                : static_cast<DistributedFailureCode>(remote_failure));
      }
    }
    for (std::size_t bundle_index = 0; bundle_index < bundle_count;
         ++bundle_index) {
      const auto &bundle = (*peer_bundles)[bundle_index];
      // A different peer's rejection must not cancel this already accepted
      // pair: its matching payloads still have to drain before final agreement.
      const bool transfer = bundle.local_accepted &&
                            bundle.decision_matches && bundle.peer_accepted;
      for (std::size_t entry_index = 0; entry_index < bundle.entry_count;
           ++entry_index) {
        const std::size_t slot = (*ordered_window_slots)[
            bundle.ordered_slot_begin + entry_index];
        (*window_frames)[slot].transfer = transfer;
      }
    }

    const auto complete_inbound_frame = [&](const std::size_t slot) noexcept {
      auto &entry = (*window_frames)[slot];
      if (entry.inbound_progress_notified || !entry.transfer ||
          !entry.frame.inbound.has_value()) {
        return;
      }
      entry.inbound_progress_notified = true;
#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
      if (impl_->corrupt_batch_received_payload_nonfinite_once &&
          entry.sequence == impl_->corrupt_batch_target_sequence &&
          entry.frame.inbound->identity.element_count != 0) {
        entry.frame.inbound->payload[0] = sam::Complex(
            std::numeric_limits<double>::quiet_NaN(), 0.0);
        impl_->corrupt_batch_received_payload_nonfinite_once = false;
      }
#endif
      if (sticky.ok() &&
          (!PayloadIsFinite(entry.frame.inbound->payload,
                            entry.frame.inbound->identity.element_count) ||
           sam::distributed::BitwiseComplexDigest(
               entry.frame.inbound->payload,
               entry.frame.inbound->identity.element_count) !=
               entry.inbound_header[kBatchOutboundDigest])) {
        sticky = failure(DistributedFailureCode::kProtocolMismatch);
      }
      if (sticky.ok()) {
        *entry.frame.inbound->sender_payload_digest =
            entry.inbound_header[kBatchOutboundDigest];
        const auto completion = provider.OnInboundFrameComplete(
            entry.phase, entry.repeat, *entry.peer);
        if (completion != DistributedFailureCode::kNone) {
          sticky = failure(completion);
        }
      }
      ++statistics.progressively_completed_inbound_frames;
    };

    {
      sam::benchmark::ScopedPerformanceRegion payload_region(
          impl_->recorder,
          sam::benchmark::PerformanceRegion::kRedistributionPayload);
      RequestBatch requests(impl_->communicator, payload_requests,
                            omit_explicit_wait_once, fallback_wait_batches,
                            impl_->recorder);
      for (std::size_t b = 0; b < bundle_count; ++b) {
        auto &bundle = (*peer_bundles)[b];
        if (!bundle.local_accepted || !bundle.decision_matches || !bundle.peer_accepted)
          continue;
        const auto arena_offset = bundle.ordered_slot_begin * staging_per_peer;
        // Aggregate request count never exceeds the selected per-frame range
        // count, so the already admitted request/descriptor arrays suffice.
        for (std::size_t offset = 0; offset < bundle.inbound_batch_bytes;) {
          const auto bytes = std::min(impl_->maximum_mpi_byte_count,
                                     bundle.inbound_batch_bytes - offset);
          std::size_t request_index = 0;
          RequireMpiSuccessOrAbort(impl_->communicator,
              ProfileMpiCall(impl_->recorder, sam::benchmark::NativeMpiOperation::kIrecv,
                  0, bytes, [&] {
                    return MPI_Irecv(inbound_staging.data() + arena_offset + offset,
                        CheckedMpiByteCount(bytes), MPI_BYTE,
                        static_cast<int>(bundle.peer), kExchangeTag, impl_->communicator,
                        requests.receive_slot(&request_index));
                  }), "MPI_Irecv(small payload bundle range)");
          (*payload_request_descriptors)[request_index] =
              {PreparedPayloadRequestKind::kBundleReceive, b};
          ++bundle.inbound_batch_request_count;
          offset += bytes;
        }
        for (std::size_t offset = 0; offset < bundle.outbound_batch_bytes;) {
          const auto bytes = std::min(impl_->maximum_mpi_byte_count,
                                     bundle.outbound_batch_bytes - offset);
          std::size_t request_index = 0;
          RequireMpiSuccessOrAbort(impl_->communicator,
              ProfileMpiCall(impl_->recorder, sam::benchmark::NativeMpiOperation::kIsend,
                  bytes, 0, [&] {
                    return MPI_Isend(outbound_staging.data() + arena_offset + offset,
                        CheckedMpiByteCount(bytes), MPI_BYTE,
                        static_cast<int>(bundle.peer), kExchangeTag, impl_->communicator,
                        requests.send_slot(&request_index));
                  }), "MPI_Isend(small payload bundle range)");
          (*payload_request_descriptors)[request_index] =
              {PreparedPayloadRequestKind::kSend, b};
          offset += bytes;
        }
      }
      for (std::size_t slot = 0; slot < window_count; ++slot) {
        auto &entry = (*window_frames)[slot];
        if (!entry.peer.has_value() || !entry.transfer) continue;
        const std::size_t outbound_ranges =
            entry.frame.outbound.has_value() && !entry.outbound_batched
                ? sam::distributed::TransferByteRangeCount(
                      entry.frame.outbound->identity.element_count,
                      sizeof(sam::Complex), impl_->maximum_mpi_byte_count)
                : 0;
        const std::size_t inbound_ranges =
            entry.frame.inbound.has_value() && !entry.inbound_batched
                ? sam::distributed::TransferByteRangeCount(
                      entry.frame.inbound->identity.element_count,
                      sizeof(sam::Complex), impl_->maximum_mpi_byte_count)
                : 0;
        const std::size_t range_count =
            std::max(outbound_ranges, inbound_ranges);
        for (std::size_t ordinal = 0; ordinal < range_count; ++ordinal) {
          if (entry.frame.inbound.has_value() && ordinal < inbound_ranges) {
            const auto range = sam::distributed::BuildTransferByteRange(
                entry.frame.inbound->identity.element_count,
                sizeof(sam::Complex), impl_->maximum_mpi_byte_count, ordinal);
            std::size_t request_index = 0;
            RequireMpiSuccessOrAbort(
                impl_->communicator,
                ProfileMpiCall(
                    impl_->recorder,
                    sam::benchmark::NativeMpiOperation::kIrecv, 0,
                    range.byte_count, [&] {
                      return MPI_Irecv(
                          BytePointer(entry.frame.inbound->payload,
                                      range.byte_offset),
                          CheckedMpiByteCount(range.byte_count), MPI_BYTE,
                          static_cast<int>(*entry.peer), kExchangeTag,
                          impl_->communicator,
                          requests.receive_slot(&request_index));
                    }),
                "MPI_Irecv(fixed transcript payload window)");
            (*payload_request_descriptors)[request_index] =
                {PreparedPayloadRequestKind::kReceive, slot};
            ++entry.inbound_request_count;
          }
          if (entry.frame.outbound.has_value() && ordinal < outbound_ranges) {
            const auto range = sam::distributed::BuildTransferByteRange(
                entry.frame.outbound->identity.element_count,
                sizeof(sam::Complex), impl_->maximum_mpi_byte_count, ordinal);
            std::size_t request_index = 0;
            RequireMpiSuccessOrAbort(
                impl_->communicator,
                ProfileMpiCall(
                    impl_->recorder,
                    sam::benchmark::NativeMpiOperation::kIsend,
                    range.byte_count, 0, [&] {
                      return MPI_Isend(
                          BytePointer(entry.frame.outbound->payload,
                                      range.byte_offset),
                          CheckedMpiByteCount(range.byte_count), MPI_BYTE,
                          static_cast<int>(*entry.peer), kExchangeTag,
                          impl_->communicator,
                          requests.send_slot(&request_index));
                    }),
                "MPI_Isend(fixed transcript payload window)");
            (*payload_request_descriptors)[request_index] =
                {PreparedPayloadRequestKind::kSend, slot};
          }
        }
      }
      requests.CompleteSome(
          "MPI_Waitsome(fixed transcript payload window)",
          completed_request_indices,
          [&](const std::size_t request_index) noexcept {
            const auto descriptor =
                (*payload_request_descriptors)[request_index];
            if (descriptor.kind == PreparedPayloadRequestKind::kBundleReceive) {
              auto &bundle = (*peer_bundles)[descriptor.window_slot];
              ++bundle.inbound_batch_completed_request_count;
              if (bundle.inbound_batch_completed_request_count !=
                  bundle.inbound_batch_request_count) return;
              const auto *bytes = inbound_staging.data() +
                                  bundle.ordered_slot_begin * staging_per_peer;
              std::size_t offset = 0;
              // Scatter and validate each logical frame in canonical order.
              for (std::size_t i = 0; i < bundle.entry_count; ++i) {
                const auto slot = (*ordered_window_slots)[bundle.ordered_slot_begin + i];
                const auto &entry = (*window_frames)[slot];
                if (!entry.inbound_batched || !entry.frame.inbound) continue;
                const auto count = entry.frame.inbound->identity.element_count * sizeof(sam::Complex);
                if (count) std::memcpy(entry.frame.inbound->payload, bytes + offset, count);
                offset += count;
                complete_inbound_frame(slot);
              }
              return;
            }
            if (descriptor.kind != PreparedPayloadRequestKind::kReceive) return;
            auto &entry = (*window_frames)[descriptor.window_slot];
            ++entry.inbound_completed_request_count;
            if (entry.inbound_completed_request_count ==
                entry.inbound_request_count) {
              complete_inbound_frame(descriptor.window_slot);
            }
          },
          &statistics.waitsome_calls);
    }

    for (std::size_t slot = 0; slot < window_count; ++slot) {
      auto &entry = (*window_frames)[slot];
      if (!entry.peer.has_value() || !entry.transfer) continue;
      if (entry.frame.outbound.has_value()) {
        ++statistics.outbound_payload_frames;
        statistics.outbound_payload_elements +=
            entry.frame.outbound->identity.element_count;
        statistics.outbound_payload_bytes +=
            entry.frame.outbound->identity.element_count *
            sizeof(sam::Complex);
      }
      if (entry.frame.inbound.has_value()) {
        ++statistics.inbound_payload_frames;
        statistics.inbound_payload_elements +=
            entry.frame.inbound->identity.element_count;
        statistics.inbound_payload_bytes +=
            entry.frame.inbound->identity.element_count * sizeof(sam::Complex);
        complete_inbound_frame(slot);
      }
    }
  }
  return {sticky, std::move(transcript), statistics};
}

void MpiCollectiveTransport::ExchangeRoutedBytes(
    const sam::distributed::CollectiveOperationKey &key,
    const std::uint8_t *outbound, std::size_t bytes,
    const std::vector<std::size_t> &offsets, std::uint8_t *scratch,
    std::size_t capacity,
    const std::function<void(const std::uint8_t *, std::size_t)> &consume) {
  using namespace sam::distributed;
  using S=std::size_t;
  const auto digest=[](const std::uint8_t *data,S n) {
    std::uint64_t value=kFnvOffset;
    for(S i=0;i<n;++i){value^=data[i];value*=kFnvPrime;}
    return value;
  };
  const auto failure=[&]{return BuildDistributedFailure(
      DistributedFailureCode::kProtocolMismatch,logical_rank(),key.event_id(),key.phase_ordinal());};
  auto status=NoDistributedFailure();
  std::vector<std::uint64_t> incoming;
  try {
    if(offsets.size()!=logical_size()+1 || offsets.front()!=0 || offsets.back()!=bytes ||
        !std::is_sorted(offsets.begin(),offsets.end()) || bytes>capacity ||
        (bytes&&!outbound) || !capacity || !scratch)
      throw local::LocalInputError("invalid bounded route buffers");
    incoming.resize(local::CheckedMultiply({logical_size(),S{2}}));
    for(S peer=0;peer<logical_size();++peer){
      incoming[2*peer]=offsets[peer+1]-offsets[peer];
      incoming[2*peer+1]=digest(bytes?outbound+offsets[peer]:nullptr,incoming[2*peer]);
    }
  } catch(...) {status=failure();}
  auto agreed=Agree(key,status);
  if(!agreed.ok())ThrowAgreedExchangeFailure(agreed,"bounded route preparation failed");
  RequireMpiSuccessOrAbort(impl_->communicator,
      ProfileMpiCall(impl_->recorder,sam::benchmark::NativeMpiOperation::kAlltoall,
        incoming.size()*sizeof(std::uint64_t),incoming.size()*sizeof(std::uint64_t),[&]{
          return MPI_Alltoall(MPI_IN_PLACE,0,MPI_UINT64_T,incoming.data(),2,
                              MPI_UINT64_T,impl_->communicator);
        }),"MPI_Alltoall(bounded route counts and digests)");
  for(S peer=0;peer<logical_size();++peer)if(incoming[2*peer]>capacity)status=failure();
  agreed=Agree(key,status);
  if(!agreed.ok())ThrowAgreedExchangeFailure(agreed,"bounded route receive exceeds admission");
  const auto accept=[&](const std::uint8_t *data,S count,S source){
    try{
      if(digest(data,count)!=incoming[2*source+1])
        throw local::LocalInputError("bounded route digest mismatch");
      if(count)consume(data,count);
    }catch(...){status=failure();}
  };
  const S self=logical_rank(),world=logical_size();
  accept(bytes?outbound+offsets[self]:nullptr,offsets[self+1]-offsets[self],self);
  // Ring schedule needs only one peer's receive buffer even if every reader
  // targets the same rank. All posted requests finish before a callback runs.
  const S limit=std::min(impl_->maximum_mpi_byte_count,S(INT_MAX));
  for(S step=1;step<world;++step){
    const S destination=(self+step)%world,source=(self+world-step)%world;
    const S sent=offsets[destination+1]-offsets[destination],received=incoming[2*source];
    for(S at=0;at<std::max(sent,received);){
      const S sn=at<sent?std::min(limit,sent-at):0;
      const S rn=at<received?std::min(limit,received-at):0;
      RequestPair requests(impl_->communicator,nullptr,nullptr,impl_->recorder);
      if(rn)RequireMpiSuccessOrAbort(impl_->communicator,
        ProfileMpiCall(impl_->recorder,sam::benchmark::NativeMpiOperation::kIrecv,0,rn,[&]{
          return MPI_Irecv(scratch+at,int(rn),MPI_BYTE,int(source),kExchangeTag,
                           impl_->communicator,requests.receive_slot());
        }),"MPI_Irecv(bounded route)");
      if(sn)RequireMpiSuccessOrAbort(impl_->communicator,
        ProfileMpiCall(impl_->recorder,sam::benchmark::NativeMpiOperation::kIsend,sn,0,[&]{
          return MPI_Isend(outbound+offsets[destination]+at,int(sn),MPI_BYTE,
                           int(destination),kExchangeTag,impl_->communicator,requests.send_slot());
        }),"MPI_Isend(bounded route)");
      requests.Complete("MPI_Waitall(bounded route)");
      at+=std::max(sn,rn);
    }
    accept(scratch,received,source);
  }
  agreed=Agree(key,status);
  if(!agreed.ok())ThrowAgreedExchangeFailure(agreed,"bounded route consumer or digest failed");
}

sam::distributed::FixedMetadataWords
MpiCollectiveTransport::ExchangeFixedWords(
    const sam::distributed::CollectiveOperationKey &key,
    const sam::distributed::FixedMetadataWords &local_words,
    std::size_t words_per_rank) {
  using sam::distributed::BuildDistributedFailure;
  using sam::distributed::DistributedFailureCode;
  using sam::distributed::DistributedFailureRecord;
  using sam::distributed::NoDistributedFailure;

  const auto failure = [&](DistributedFailureCode code) {
    return BuildDistributedFailure(code, impl_->logical_rank, key.event_id(),
                                   key.phase_ordinal());
  };
  const auto require_success = [&](const DistributedFailureRecord &status,
                                   const char *site) {
    if (!status.ok()) ThrowAgreedExchangeFailure(status, site);
  };

  std::size_t result_words = 0;
  DistributedFailureRecord preflight = NoDistributedFailure();
  try {
    result_words = sam::distributed::ValidateFixedMetadataWordCounts(
        local_words.size(), words_per_rank, impl_->logical_size);
    if (words_per_rank >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw sam::local::ResourceLimit(
          "fixed metadata MPI count exceeds int");
    }
  } catch (const sam::local::ResourceLimit &) {
    preflight = failure(DistributedFailureCode::kResource);
  } catch (const sam::local::LocalInputError &) {
    preflight = failure(DistributedFailureCode::kShape);
  }
  require_success(Agree(key, preflight),
                  "MPI fixed metadata preflight failed");

  const std::uint64_t local_width =
      static_cast<std::uint64_t>(words_per_rank);
  std::uint64_t minimum_width = 0;
  std::uint64_t maximum_width = 0;
  RequireMpiSuccessOrAbort(
      impl_->communicator,
      ProfileMpiCall(
          impl_->recorder, sam::benchmark::NativeMpiOperation::kAllreduce,
          2 * sizeof(local_width), 2 * sizeof(minimum_width), [&] {
            return sam::platform::AllreduceUint64Range(
                impl_->communicator, local_width, &minimum_width, &maximum_width);
          }),
      "MPI_Allreduce(fixed metadata width range)");
  const auto width_status =
      minimum_width == maximum_width
          ? NoDistributedFailure()
          : failure(DistributedFailureCode::kProtocolMismatch);
  require_success(Agree(key, width_status),
                  "MPI fixed metadata width mismatch");

  sam::distributed::FixedMetadataWords result;
  DistributedFailureRecord allocation = NoDistributedFailure();
  try {
    result.resize(result_words);
  } catch (const std::bad_alloc &) {
    allocation = failure(DistributedFailureCode::kResource);
  }
  require_success(Agree(key, allocation),
                  "MPI fixed metadata allocation failed");

  std::uint64_t zero_word = 0;
  const auto *send = local_words.empty() ? &zero_word : local_words.data();
  auto *receive = result.empty() ? &zero_word : result.data();
  RequireMpiSuccessOrAbort(
      impl_->communicator,
      ProfileMpiCall(
          impl_->recorder, sam::benchmark::NativeMpiOperation::kAllgather,
          words_per_rank * sizeof(std::uint64_t),
          result_words * sizeof(std::uint64_t), [&] {
            return MPI_Allgather(
                send, static_cast<int>(words_per_rank), MPI_UINT64_T, receive,
                static_cast<int>(words_per_rank), MPI_UINT64_T,
                impl_->communicator);
          }),
      "MPI_Allgather(fixed metadata words)");
  return result;
}

void MpiCollectiveTransport::BroadcastFixedWords(
    const sam::distributed::CollectiveOperationKey &key, std::size_t root,
    sam::distributed::FixedMetadataWords &words) {
  using namespace sam::distributed;
  auto status = NoDistributedFailure();
  if (root >= impl_->logical_size || root > std::size_t(std::numeric_limits<int>::max()) ||
      words.size() > std::size_t(std::numeric_limits<int>::max()))
    status = BuildDistributedFailure(DistributedFailureCode::kShape,
        impl_->logical_rank, key.event_id(), key.phase_ordinal());
  auto agreed = Agree(key, status);
  if (!agreed.ok()) ThrowAgreedExchangeFailure(agreed, "metadata broadcast preflight failed");
  // Check both collective inputs before MPI_Bcast, including empty buffers.
  for (const auto value : {std::uint64_t(root), std::uint64_t(words.size())}) {
    std::uint64_t minimum = 0, maximum = 0;
    RequireMpiSuccessOrAbort(impl_->communicator,
        ProfileMpiCall(impl_->recorder, sam::benchmark::NativeMpiOperation::kAllreduce,
            2*sizeof(value), 2*sizeof(value), [&] {
              return AllreduceUint64Range(impl_->communicator, value, &minimum, &maximum);
            }), "MPI_Allreduce(metadata broadcast input)");
    if (minimum != maximum) status = BuildDistributedFailure(
        DistributedFailureCode::kProtocolMismatch, impl_->logical_rank,
        key.event_id(), key.phase_ordinal());
  }
  agreed = Agree(key, status);
  if (!agreed.ok()) ThrowAgreedExchangeFailure(agreed, "metadata broadcast inputs differ");
  std::uint64_t empty = 0;
  RequireMpiSuccessOrAbort(impl_->communicator,
      ProfileMpiCall(impl_->recorder, sam::benchmark::NativeMpiOperation::kBcast,
          impl_->logical_rank == root ? words.size()*8 : 0,
          impl_->logical_rank == root ? 0 : words.size()*8, [&] {
            return MPI_Bcast(words.empty() ? &empty : words.data(),
                static_cast<int>(words.size()), MPI_UINT64_T,
                static_cast<int>(root), impl_->communicator);
          }), "MPI_Bcast(metadata words)");
}

void MpiCollectiveTransport::Exchange(
    const sam::distributed::CollectiveOperationKey &key,
    const std::optional<sam::distributed::OutboundTransferFrameView> &outbound,
    const std::optional<sam::distributed::InboundTransferFrameView> &inbound) {
  ExchangeImpl(key, outbound, inbound, false);
}

void MpiCollectiveTransport::ExchangeValidatedPayload(
    const sam::distributed::CollectiveOperationKey &key,
    const std::optional<sam::distributed::OutboundTransferFrameView> &outbound,
    const std::optional<sam::distributed::InboundTransferFrameView> &inbound) {
  ExchangeImpl(key, outbound, inbound, true);
}

void MpiCollectiveTransport::ExchangeImpl(
    const sam::distributed::CollectiveOperationKey &key,
    std::optional<sam::distributed::OutboundTransferFrameView> outbound,
    const std::optional<sam::distributed::InboundTransferFrameView> &inbound,
    const bool compute_sender_digest) {
  using sam::distributed::BuildDistributedFailure;
  using sam::distributed::DistributedFailureCode;
  using sam::distributed::DistributedFailureRecord;
  using sam::distributed::NoDistributedFailure;

  const auto protocol_failure = [&]() {
    return BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,
                                   impl_->logical_rank, key.event_id(),
                                   key.phase_ordinal());
  };
  const auto nonfinite_failure = [&]() {
    return BuildDistributedFailure(DistributedFailureCode::kNonFinite,
                                   impl_->logical_rank, key.event_id(),
                                   key.phase_ordinal());
  };
  const auto require_agreed_success = [&](const DistributedFailureRecord &status,
                                           const char *site) {
    if (!status.ok()) ThrowAgreedExchangeFailure(status, site);
  };

  DistributedFailureRecord preflight = NoDistributedFailure();
  const bool outbound_self =
      outbound.has_value() && outbound->identity.destination_logical_rank ==
                                  impl_->logical_rank;
  const bool inbound_self =
      inbound.has_value() && inbound->identity.source_logical_rank ==
                                 impl_->logical_rank;
  if (outbound.has_value()) {
    const auto &frame = *outbound;
    if (frame.identity.source_logical_rank != impl_->logical_rank ||
        frame.identity.destination_logical_rank >= impl_->logical_size ||
        !FitsWire(frame.identity) || !HasAddressableElements(frame.identity.element_count) ||
        (frame.identity.element_count != 0 && frame.payload == nullptr)) {
      preflight = protocol_failure();
    } else if (!PayloadIsFinite(frame.payload, frame.identity.element_count)) {
      preflight = nonfinite_failure();
    } else {
      const auto digest = sam::distributed::BitwiseComplexDigest(
          frame.payload, frame.identity.element_count);
      if (compute_sender_digest) outbound->payload_digest = digest;
      else if (frame.payload_digest != digest) preflight = protocol_failure();
    }
  }
  if (preflight.ok() && inbound.has_value()) {
    const auto &frame = *inbound;
    if (frame.identity.destination_logical_rank != impl_->logical_rank ||
        frame.identity.source_logical_rank >= impl_->logical_size ||
        !FitsWire(frame.identity) || !HasAddressableElements(frame.identity.element_count) ||
        (frame.identity.element_count != 0 && frame.payload == nullptr) ||
        frame.sender_payload_digest == nullptr) {
      preflight = protocol_failure();
    }
  }
  if (preflight.ok() && outbound_self != inbound_self) {
    preflight = protocol_failure();
  }
  if (preflight.ok() && outbound_self &&
      !SameIdentity(outbound->identity, inbound->identity)) {
    preflight = protocol_failure();
  }
  require_agreed_success(Agree(key, preflight),
                          "MPI frame exchange preflight failed");

  const bool route_pairing_valid = HasExactRouteManifestPairing(
      impl_->communicator, impl_->logical_rank, impl_->logical_size, outbound,
      inbound,
#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
      &impl_->route_manifest_broadcast_count, impl_->recorder);
#else
      nullptr, impl_->recorder);
#endif
  require_agreed_success(
      Agree(key, route_pairing_valid ? NoDistributedFailure() : protocol_failure()),
      "MPI frame route manifest mismatch");

  std::array<std::uint64_t, 8> outbound_words{};
  std::array<std::uint64_t, 8> inbound_words{};
  WireTransferHeader received_header{};
  if (outbound.has_value()) {
    outbound_words = WireWords(BuildWireHeader(key, *outbound));
  }
#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
  if (impl_->corrupt_transmitted_event_once && outbound.has_value()) {
    ++outbound_words[0];
    impl_->corrupt_transmitted_event_once = false;
  }
#endif

  if (inbound.has_value() && inbound_self) {
    received_header = BuildWireHeader(key, *outbound);
  } else {
#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
    RequestPair requests(impl_->communicator, &impl_->omit_explicit_wait_once,
                         &impl_->fallback_wait_pairs, impl_->recorder);
#else
    RequestPair requests(impl_->communicator, nullptr, nullptr,
                         impl_->recorder);
#endif
    if (inbound.has_value()) {
      RequireMpiSuccessOrAbort(
          impl_->communicator,
          ProfileMpiCall(
              impl_->recorder, sam::benchmark::NativeMpiOperation::kIrecv, 0,
              inbound_words.size() * sizeof(std::uint64_t), [&] {
                return MPI_Irecv(
                    inbound_words.data(),
                    static_cast<int>(inbound_words.size()), MPI_UINT64_T,
                    static_cast<int>(inbound->identity.source_logical_rank),
                    kExchangeTag, impl_->communicator,
                    requests.receive_slot());
              }),
          "MPI_Irecv(frame header)");
    }
    if (outbound.has_value()) {
      RequireMpiSuccessOrAbort(
          impl_->communicator,
          ProfileMpiCall(
              impl_->recorder, sam::benchmark::NativeMpiOperation::kIsend,
              outbound_words.size() * sizeof(std::uint64_t), 0, [&] {
                return MPI_Isend(
                    outbound_words.data(),
                    static_cast<int>(outbound_words.size()), MPI_UINT64_T,
                    static_cast<int>(outbound->identity.destination_logical_rank),
                    kExchangeTag, impl_->communicator, requests.send_slot());
              }),
          "MPI_Isend(frame header)");
    }
    requests.Complete("MPI_Waitall(frame header)");
  }

  DistributedFailureRecord header_status = NoDistributedFailure();
  if (inbound.has_value() && !inbound_self &&
      (!DecodeWireHeader(inbound_words, &received_header) ||
       !HeaderMatchesInbound(received_header, key, *inbound))) {
    header_status = protocol_failure();
  }
  if (inbound.has_value() && inbound_self &&
      !HeaderMatchesInbound(received_header, key, *inbound)) {
    header_status = protocol_failure();
  }
#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
  if (impl_->corrupt_received_digest_once && inbound.has_value()) {
    ++received_header.payload_digest;
    impl_->corrupt_received_digest_once = false;
  }
#endif
  require_agreed_success(Agree(key, header_status),
                          "MPI frame header validation failed");

  if (outbound_self) {
    const std::size_t byte_count =
        outbound->identity.element_count * sizeof(sam::Complex);
    if (byte_count != 0) {
      std::memmove(inbound->payload, outbound->payload, byte_count);
    }
  } else {
    const std::size_t outbound_range_count =
        outbound.has_value()
            ? sam::distributed::TransferByteRangeCount(
                  outbound->identity.element_count, sizeof(sam::Complex),
                  impl_->maximum_mpi_byte_count)
            : 0;
    const std::size_t inbound_range_count =
        inbound.has_value()
            ? sam::distributed::TransferByteRangeCount(
                  inbound->identity.element_count, sizeof(sam::Complex),
                  impl_->maximum_mpi_byte_count)
            : 0;
    const std::size_t range_count =
        std::max(outbound_range_count, inbound_range_count);
    for (std::size_t ordinal = 0; ordinal < range_count; ++ordinal) {
#if defined(SAM_STAGE2B4A_MPI_TEST_HOOKS) && \
    SAM_STAGE2B4A_MPI_TEST_HOOKS == 1
      RequestPair requests(impl_->communicator, &impl_->omit_explicit_wait_once,
                           &impl_->fallback_wait_pairs, impl_->recorder);
#else
      RequestPair requests(impl_->communicator, nullptr, nullptr,
                           impl_->recorder);
#endif
      if (inbound.has_value() && ordinal < inbound_range_count) {
        const auto range = sam::distributed::BuildTransferByteRange(
            inbound->identity.element_count, sizeof(sam::Complex),
            impl_->maximum_mpi_byte_count, ordinal);
        RequireMpiSuccessOrAbort(
            impl_->communicator,
            ProfileMpiCall(
                impl_->recorder, sam::benchmark::NativeMpiOperation::kIrecv, 0,
                range.byte_count, [&] {
                  return MPI_Irecv(
                      BytePointer(inbound->payload, range.byte_offset),
                      CheckedMpiByteCount(range.byte_count), MPI_BYTE,
                      static_cast<int>(inbound->identity.source_logical_rank),
                      kExchangeTag, impl_->communicator,
                      requests.receive_slot());
                }),
            "MPI_Irecv(frame payload)");
      }
      if (outbound.has_value() && ordinal < outbound_range_count) {
        const auto range = sam::distributed::BuildTransferByteRange(
            outbound->identity.element_count, sizeof(sam::Complex),
            impl_->maximum_mpi_byte_count, ordinal);
        RequireMpiSuccessOrAbort(
            impl_->communicator,
            ProfileMpiCall(
                impl_->recorder, sam::benchmark::NativeMpiOperation::kIsend,
                range.byte_count, 0, [&] {
                  return MPI_Isend(
                      BytePointer(outbound->payload, range.byte_offset),
                      CheckedMpiByteCount(range.byte_count), MPI_BYTE,
                      static_cast<int>(outbound->identity.destination_logical_rank),
                      kExchangeTag, impl_->communicator,
                      requests.send_slot());
                }),
            "MPI_Isend(frame payload)");
      }
      requests.Complete("MPI_Waitall(frame payload)");
    }
  }

  DistributedFailureRecord payload_status = NoDistributedFailure();
  if (inbound.has_value()) {
    if (!PayloadIsFinite(inbound->payload, inbound->identity.element_count)) {
      payload_status = nonfinite_failure();
    } else if (sam::distributed::BitwiseComplexDigest(
                   inbound->payload, inbound->identity.element_count) !=
               received_header.payload_digest) {
      payload_status = protocol_failure();
    }
  }
  require_agreed_success(Agree(key, payload_status),
                          "MPI frame payload validation failed");
  if (inbound.has_value()) {
    *inbound->sender_payload_digest = received_header.payload_digest;
  }
}

namespace detail {
class MpiTransportFactoryAccess final {
 public:
  static MPI_Comm Parent(const MpiCollectiveTransport& parent) noexcept {
    return parent.BorrowGroupCommunicatorForCoreConstruction();
  }
  template<class Placement> static std::unique_ptr<MpiCollectiveTransport> Build(
    MPI_Comm world,const Placement& placement,std::size_t maximum_mpi_byte_count,
    sam::benchmark::PerformanceProfileRecorder* recorder) {
  int world_rank = 0;
  int world_size = 0;
  int thread_level = MPI_THREAD_SINGLE;
  RequireMpiSuccessOrAbort(world, ProfileMpiCall(
                                      recorder,
                                      sam::benchmark::NativeMpiOperation::kCommRank,
                                      0, 0, [&] { return MPI_Comm_rank(world, &world_rank); }),
                           "MPI_Comm_rank(world)");
  RequireMpiSuccessOrAbort(world, ProfileMpiCall(
                                      recorder,
                                      sam::benchmark::NativeMpiOperation::kCommSize,
                                      0, 0, [&] { return MPI_Comm_size(world, &world_size); }),
                           "MPI_Comm_size(world)");
  RequireMpiSuccessOrAbort(world, ProfileMpiCall(
                                      recorder,
                                      sam::benchmark::NativeMpiOperation::kQueryThread,
                                      0, 0, [&] { return MPI_Query_thread(&thread_level); }),
                           "MPI_Query_thread");

  const bool placement_valid =
      ValidatePlacementForWorld(placement, world_size, maximum_mpi_byte_count);
  std::unique_ptr<MpiCollectiveTransport::Impl> impl(
      new (std::nothrow) MpiCollectiveTransport::Impl());
  const WorldFactorySummary summary = {
      placement_valid ? UINT64_C(1) : UINT64_C(0),
      impl != nullptr ? UINT64_C(1) : UINT64_C(0),
      thread_level >= MPI_THREAD_FUNNELED ? UINT64_C(1) : UINT64_C(0),
      placement.fingerprint(),
      static_cast<std::uint64_t>(placement.ranks().size()),
      PlacementRankDigest(placement), static_cast<std::uint64_t>(maximum_mpi_byte_count)};
  try {
    RequireWorldSummaryAgreement(world, summary, recorder);
    // This deliberately allocates nothing: placement already owns the rank list.
    RequireWorldRankOrderAgreement(world, placement, recorder);
  } catch (...) {
    impl.reset();
    throw;
  }

  std::size_t logical_rank = placement.ranks().size();
  for (std::size_t index = 0; index < placement.ranks().size(); ++index) {
    if (placement.ranks()[index].world_rank() ==
        static_cast<std::size_t>(world_rank)) {
      logical_rank = index;
      break;
    }
  }
  const int color = logical_rank == placement.ranks().size() ? MPI_UNDEFINED : 1;
  MPI_Comm group = MPI_COMM_NULL;
  RequireMpiSuccessOrAbort(world,
                    ProfileMpiCall(
                        recorder,
                        sam::benchmark::NativeMpiOperation::kCommSplit, 0, 0,
                        [&] { return MPI_Comm_split(
                            world, color,
                            color == MPI_UNDEFINED
                                ? 0
                                : static_cast<int>(logical_rank),
                            &group); }),
                    "MPI_Comm_split(process group)");
  if (color == MPI_UNDEFINED) return nullptr;

  impl->communicator = group;
  impl->logical_rank = logical_rank;
  impl->logical_size = placement.ranks().size();
  impl->fingerprint = placement.fingerprint();
  impl->maximum_mpi_byte_count = maximum_mpi_byte_count;
  impl->recorder = recorder;
  RequireMpiSuccessOrAbort(group, ProfileMpiCall(
                                      recorder,
                                      sam::benchmark::NativeMpiOperation::kCommSetErrhandler,
                                      0, 0, [&] { return MPI_Comm_set_errhandler(group, MPI_ERRORS_RETURN); }),
                           "MPI_Comm_set_errhandler(process group)");

  int actual_rank = 0;
  int actual_size = 0;
  RequireMpiSuccessOrAbort(group, ProfileMpiCall(
                                      recorder,
                                      sam::benchmark::NativeMpiOperation::kCommRank,
                                      0, 0, [&] { return MPI_Comm_rank(group, &actual_rank); }),
                           "MPI_Comm_rank(process group)");
  RequireMpiSuccessOrAbort(group, ProfileMpiCall(
                                      recorder,
                                      sam::benchmark::NativeMpiOperation::kCommSize,
                                      0, 0, [&] { return MPI_Comm_size(group, &actual_size); }),
                           "MPI_Comm_size(process group)");
  MPI_Group world_group = MPI_GROUP_NULL;
  MPI_Group group_group = MPI_GROUP_NULL;
  RequireMpiSuccessOrAbort(world, ProfileMpiCall(
                                      recorder,
                                      sam::benchmark::NativeMpiOperation::kCommGroup,
                                      0, 0, [&] { return MPI_Comm_group(world, &world_group); }),
                           "MPI_Comm_group(world)");
  RequireMpiSuccessOrAbort(group, ProfileMpiCall(
                                      recorder,
                                      sam::benchmark::NativeMpiOperation::kCommGroup,
                                      0, 0, [&] { return MPI_Comm_group(group, &group_group); }),
                           "MPI_Comm_group(process group)");
  bool local_mapping_valid =
      actual_rank == static_cast<int>(logical_rank) &&
      actual_size == static_cast<int>(placement.ranks().size());
  for (std::size_t index = 0; index < placement.ranks().size(); ++index) {
    const int local_index = static_cast<int>(index);
    int translated_world_rank = MPI_UNDEFINED;
    RequireMpiSuccessOrAbort(group,
                      ProfileMpiCall(
                          recorder,
                          sam::benchmark::NativeMpiOperation::kGroupTranslateRanks,
                          0, 0, [&] { return MPI_Group_translate_ranks(
                              group_group, 1, &local_index, world_group,
                              &translated_world_rank); }),
                      "MPI_Group_translate_ranks(process group mapping)");
    local_mapping_valid = local_mapping_valid &&
                          translated_world_rank == static_cast<int>(
                              placement.ranks()[index].world_rank());
  }
  RequireMpiSuccessOrAbort(group, ProfileMpiCall(
                                      recorder,
                                      sam::benchmark::NativeMpiOperation::kGroupFree,
                                      0, 0, [&] { return MPI_Group_free(&group_group); }),
                           "MPI_Group_free(process group)");
  RequireMpiSuccessOrAbort(world, ProfileMpiCall(
                                      recorder,
                                      sam::benchmark::NativeMpiOperation::kGroupFree,
                                      0, 0, [&] { return MPI_Group_free(&world_group); }),
                           "MPI_Group_free(world)");
  const std::uint64_t local_mapping_word = local_mapping_valid ? 1 : 0;
  std::uint64_t group_mapping_word = 0;
  RequireMpiSuccessOrAbort(group,
                    ProfileMpiCall(
                        recorder,
                        sam::benchmark::NativeMpiOperation::kAllreduce,
                        sizeof(local_mapping_word), sizeof(group_mapping_word),
                        [&] {
                          return MPI_Allreduce(
                              &local_mapping_word, &group_mapping_word, 1,
                              MPI_UINT64_T, MPI_MIN, group);
                        }),
                    "MPI_Allreduce(process group mapping)");
  if (group_mapping_word != 1) {
    impl.reset();
    throw sam::local::LocalInputError("MPI process-group rank mapping is invalid");
  }

  auto *raw = new (std::nothrow) MpiCollectiveTransport(std::move(impl));
  const std::uint64_t local_outer_word = raw == nullptr ? 0 : 1;
  std::uint64_t group_outer_word = 0;
  RequireMpiSuccessOrAbort(group,
                    ProfileMpiCall(
                        recorder,
                        sam::benchmark::NativeMpiOperation::kAllreduce,
                        sizeof(local_outer_word), sizeof(group_outer_word),
                        [&] {
                          return MPI_Allreduce(
                              &local_outer_word, &group_outer_word, 1,
                              MPI_UINT64_T, MPI_MIN, group);
                        }),
                    "MPI_Allreduce(process group outer allocation)");
  if (group_outer_word != 1) {
    delete raw;
    throw sam::local::ResourceLimit("MPI collective transport allocation failed");
  }
  return std::unique_ptr<MpiCollectiveTransport>(raw);
  }
};
} // namespace detail
std::unique_ptr<MpiCollectiveTransport> BuildMpiCollectiveTransport(
    MPI_Comm world,const sam::distributed::ProcessGroupPlacement& placement,
    std::size_t maximum_mpi_byte_count,sam::benchmark::PerformanceProfileRecorder* recorder) {
  return detail::MpiTransportFactoryAccess::Build(world,placement,maximum_mpi_byte_count,recorder);
}
namespace {
struct BorrowedOwnerRank final {
  std::size_t slot,owner;
  std::size_t logical_rank()const noexcept{return slot;}
  std::size_t world_rank()const noexcept{return owner;}
};
struct BorrowedOwnerRanks final {
  const std::vector<std::size_t>& values;
  std::size_t size()const noexcept{return values.size();}
  bool empty()const noexcept{return values.empty();}
  BorrowedOwnerRank operator[](std::size_t i)const noexcept{return {i,values[i]};}
};
struct BorrowedOwnerPlacement final {
  const std::vector<std::size_t>& values;std::uint64_t identity;
  BorrowedOwnerRanks ranks()const noexcept{return {values};}
  std::uint64_t fingerprint()const noexcept{return identity;}
};
}
std::unique_ptr<MpiCollectiveTransport> BuildMpiRankOrderTransport(
    MPI_Comm world,const std::string& group_id,const std::vector<std::size_t>& ranks,
    std::size_t maximum_mpi_byte_count,sam::benchmark::PerformanceProfileRecorder* recorder) {
  auto hash=UINT64_C(14695981039346656037);HashU64(UINT64_C(0x5357415052414e4b),&hash);
  HashU64(group_id.size(),&hash);for(unsigned char c:group_id)HashU64(c,&hash);
  HashU64(ranks.size(),&hash);for(auto rank:ranks)HashU64(rank,&hash);
  return detail::MpiTransportFactoryAccess::Build(world,BorrowedOwnerPlacement{ranks,hash?hash:1},
      group_id.empty()?0:maximum_mpi_byte_count,recorder);
}
std::unique_ptr<MpiCollectiveTransport> BuildMpiOwnerSubgroupTransport(
    MpiCollectiveTransport& parent,const std::string& group_id,
    const std::vector<std::size_t>& owner_cycle,std::size_t maximum_mpi_byte_count) {
  auto hash=parent.process_group_fingerprint();HashU64(UINT64_C(0x4f574e4552475250),&hash);
  HashU64(group_id.size(),&hash);for(unsigned char c:group_id)HashU64(c,&hash);
  HashU64(owner_cycle.size(),&hash);for(auto rank:owner_cycle)HashU64(rank,&hash);
  std::unique_ptr<MpiCollectiveTransport> result;std::exception_ptr error;
  auto status=sam::distributed::NoDistributedFailure();
  constexpr auto event=UINT64_C(0x4f574e4552475250);
  try {
    // The shared factory verifies every rank word before MPI_Comm_split; its
    // allocation/mapping failures are first agreed by the whole affected group.
    result=detail::MpiTransportFactoryAccess::Build(detail::MpiTransportFactoryAccess::Parent(parent),
        BorrowedOwnerPlacement{owner_cycle,hash?hash:1},group_id.empty()?0:maximum_mpi_byte_count,
        parent.performance_profile_recorder());
  } catch(const sam::local::ResourceLimit&) {error=std::current_exception();status=sam::distributed::BuildDistributedFailure(sam::distributed::DistributedFailureCode::kResource,parent.logical_rank(),event,0);}
  catch(const std::bad_alloc&) {error=std::current_exception();status=sam::distributed::BuildDistributedFailure(sam::distributed::DistributedFailureCode::kResource,parent.logical_rank(),event,0);}
  catch(...) {error=std::current_exception();status=sam::distributed::BuildDistributedFailure(sam::distributed::DistributedFailureCode::kShape,parent.logical_rank(),event,0);}
  const auto agreed=parent.Agree(sam::distributed::BuildCollectiveOperationKey({parent.process_group_fingerprint(),event,event,0,0}),status);
  if(!agreed.ok()) {
    result.reset();
    if(agreed.code()==sam::distributed::DistributedFailureCode::kResource)throw sam::local::ResourceLimit("owner subgroup transport allocation failed");
    if(error && agreed.logical_rank()==parent.logical_rank())std::rethrow_exception(error);
    throw sam::local::LocalInputError("owner subgroup transport failed on a parent peer");
  }
  return result;
}

}  // namespace sam::platform

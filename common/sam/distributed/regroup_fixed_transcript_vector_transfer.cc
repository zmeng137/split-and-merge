#include "distributed/regroup_fixed_transcript_vector_transfer.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <utility>
#include <vector>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kFingerprintOffset =
    UINT64_C(14695981039346656037);
constexpr std::uint64_t kFingerprintPrime = UINT64_C(1099511628211);
constexpr std::uint64_t kProviderDomain = UINT64_C(0x5256474654505631);

std::uint64_t Mix(const std::uint64_t state,
                  const std::uint64_t value) noexcept {
  return (state ^ value) * kFingerprintPrime;
}

std::uint64_t ProviderFingerprint(
    const CollectiveTransport &transport,
    const RegroupFixedTranscriptVectorTransferRequest &request) noexcept {
  std::uint64_t result = kFingerprintOffset;
  result = Mix(result, kProviderDomain);
  result = Mix(result, transport.process_group_fingerprint());
  result = Mix(result, static_cast<std::uint64_t>(transport.logical_size()));
  result = Mix(result, request.schedule_fingerprint);
  result = Mix(result, request.event_id);
  result = Mix(result, request.state_generation);
  result = Mix(result, request.base_phase_ordinal);
  result = Mix(result,
               static_cast<std::uint64_t>(request.source_logical_rank));
  result = Mix(result,
               static_cast<std::uint64_t>(request.destination_logical_rank));
  result = Mix(result, static_cast<std::uint64_t>(request.element_count));
  result = Mix(result,
               static_cast<std::uint64_t>(request.maximum_frame_elements));
  return result == 0 ? UINT64_C(1) : result;
}

std::size_t SymmetricPhaseCount(const std::size_t logical_size) noexcept {
  if (logical_size <= 1) return 0;
  return logical_size % 2 == 0 ? logical_size - 1 : logical_size;
}

std::optional<std::size_t> RoundRobinPeer(
    const std::size_t logical_size, const std::size_t phase,
    const std::size_t logical_rank) noexcept {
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

std::optional<std::size_t> PairPhase(const std::size_t logical_size,
                                     const std::size_t source,
                                     const std::size_t destination) noexcept {
  std::optional<std::size_t> result;
  for (std::size_t phase = 0; phase < SymmetricPhaseCount(logical_size);
       ++phase) {
    if (RoundRobinPeer(logical_size, phase, source) == destination) {
      if (result.has_value()) return std::nullopt;
      result = phase;
    }
  }
  return result;
}

DistributedFailureRecord Failure(const CollectiveTransport &transport,
                                 const std::uint64_t event_id,
                                 const std::uint64_t phase,
                                 const DistributedFailureCode code) {
  return BuildDistributedFailure(code, transport.logical_rank(), event_id,
                                 phase);
}

DistributedFailureRecord FailureForCurrentException(
    const CollectiveTransport &transport, const std::uint64_t event_id,
    const std::uint64_t phase) noexcept {
  try {
    throw;
  } catch (const sam::local::ResourceLimit &) {
    return Failure(transport, event_id, phase,
                   DistributedFailureCode::kResource);
  } catch (const std::bad_alloc &) {
    return Failure(transport, event_id, phase,
                   DistributedFailureCode::kResource);
  } catch (const sam::local::NumericalFailure &) {
    return Failure(transport, event_id, phase,
                   DistributedFailureCode::kNonFinite);
  } catch (const sam::local::LocalInputError &) {
    return Failure(transport, event_id, phase, DistributedFailureCode::kShape);
  } catch (...) {
    return Failure(transport, event_id, phase,
                   DistributedFailureCode::kProtocolMismatch);
  }
}

struct CommonPreparation final {
  std::uint64_t event_id;
  std::uint64_t base_phase;
  std::uint64_t next_phase;
  std::size_t logical_size;
  std::size_t phase_count;
  std::size_t frame_count;
  std::size_t maximum_frame_elements;
  DistributedFailureRecord local_status;
};

CommonPreparation PrepareCommon(
    const CollectiveTransport &transport,
    const RegroupFixedTranscriptVectorTransferRequest &request) {
  const std::uint64_t event_id =
      request.event_id == 0 ? UINT64_C(1) : request.event_id;
  const std::uint64_t safe_base =
      request.base_phase_ordinal == std::numeric_limits<std::uint64_t>::max()
          ? UINT64_C(0)
          : request.base_phase_ordinal;
  std::uint64_t next_phase = safe_base;
  auto local_status = NoDistributedFailure();

  if (request.base_phase_ordinal >
      std::numeric_limits<std::uint64_t>::max() - UINT64_C(2)) {
    local_status = Failure(transport, event_id, safe_base,
                           DistributedFailureCode::kResource);
  } else {
    next_phase = request.base_phase_ordinal + UINT64_C(2);
  }

  const bool logical_size_valid =
      transport.logical_size() > 1 &&
      transport.logical_size() <=
          static_cast<std::size_t>(std::numeric_limits<int>::max());
  const std::size_t logical_size =
      logical_size_valid ? transport.logical_size() : 2;
  const std::size_t phase_count = SymmetricPhaseCount(logical_size);

  const bool identity_valid =
      transport.process_group_fingerprint() != 0 &&
      request.schedule_fingerprint != 0 && request.event_id != 0 &&
      request.source_logical_rank < transport.logical_size() &&
      request.destination_logical_rank < transport.logical_size() &&
      request.source_logical_rank != request.destination_logical_rank &&
      request.element_count != 0 && request.maximum_frame_elements != 0;
  if (!identity_valid && local_status.ok()) {
    local_status = Failure(transport, event_id, safe_base,
                           DistributedFailureCode::kShape);
  }
  if (!logical_size_valid && local_status.ok()) {
    local_status = Failure(transport, event_id, safe_base,
                           DistributedFailureCode::kResource);
  }

  std::size_t maximum_frame_elements =
      request.maximum_frame_elements == 0 ? 1
                                          : request.maximum_frame_elements;
  std::size_t frame_count = 1;
  if (request.element_count != 0 && request.maximum_frame_elements != 0) {
    frame_count =
        1 + (request.element_count - 1) / request.maximum_frame_elements;
  }
  try {
    static_cast<void>(sam::local::CheckedMultiply(
        {maximum_frame_elements, frame_count, sizeof(sam::Complex)}));
  } catch (...) {
    if (local_status.ok()) {
      local_status = Failure(transport, event_id, safe_base,
                             DistributedFailureCode::kResource);
    }
    maximum_frame_elements = 1;
    frame_count = 1;
  }
  return {event_id, safe_base, next_phase, logical_size, phase_count,
          frame_count, maximum_frame_elements, local_status};
}

class VectorFrameProvider final : public FixedTranscriptFrameProvider {
 public:
  VectorFrameProvider(
      const CollectiveTranscriptIntentV1 &intent,
      const std::size_t local_rank, const std::size_t logical_size,
      const std::size_t source, const std::size_t destination,
      const sam::Complex *source_payload, sam::Complex *destination_payload,
      const std::size_t element_count,
      const std::size_t maximum_frame_elements,
      const std::size_t frame_count, const std::size_t pair_phase,
      const std::uint64_t provider_fingerprint) noexcept
      : intent_fingerprint_(intent.fingerprint()),
        provider_fingerprint_(provider_fingerprint),
        local_rank_(local_rank),
        logical_size_(logical_size),
        source_(source),
        destination_(destination),
        source_payload_(source_payload),
        destination_payload_(destination_payload),
        element_count_(element_count),
        maximum_frame_elements_(maximum_frame_elements),
        frame_count_(frame_count),
        pair_phase_(pair_phase) {}

  std::uint64_t provider_contract_fingerprint() const noexcept override {
    return provider_fingerprint_;
  }

  std::size_t phase_count() const noexcept override {
    return SymmetricPhaseCount(logical_size_);
  }

  bool valid_for(const CollectiveTranscriptIntentV1 &intent,
                 const std::size_t logical_rank) const noexcept override {
    if (intent.fingerprint() != intent_fingerprint_ ||
        intent.provider_contract_fingerprint() != provider_fingerprint_ ||
        intent.logical_size() != logical_size_ ||
        intent.symmetric_phase_count() != phase_count() ||
        intent.maximum_frame_elements() != maximum_frame_elements_ ||
        logical_rank != local_rank_ || source_ >= logical_size_ ||
        destination_ >= logical_size_ || source_ == destination_ ||
        pair_phase_ >= phase_count() || element_count_ == 0 ||
        frame_count_ == 0) {
      return false;
    }
    if (local_rank_ == source_) return source_payload_ != nullptr;
    if (local_rank_ == destination_) return destination_payload_ != nullptr;
    return source_payload_ == nullptr && destination_payload_ == nullptr;
  }

  std::size_t local_phase_repeat_count(
      const std::size_t phase) const noexcept override {
    if (phase != pair_phase_) return 0;
    return local_rank_ == source_ || local_rank_ == destination_ ? frame_count_
                                                                 : 0;
  }

  FixedTranscriptRoundFrameView frame(
      const std::size_t phase, const std::size_t repeat,
      const std::size_t peer_logical_rank) const noexcept override {
    FixedTranscriptRoundFrameView result;
    if (phase != pair_phase_ || repeat >= frame_count_) return result;
    if (local_rank_ != source_ && local_rank_ != destination_) return result;
    const std::size_t opposite =
        local_rank_ == source_ ? destination_ : source_;
    if (peer_logical_rank != opposite) return result;

    const std::size_t offset = repeat * maximum_frame_elements_;
    const std::size_t count =
        std::min(maximum_frame_elements_, element_count_ - offset);
    const TransferIdentity identity{source_, destination_, repeat, offset,
                                    count};
    if (local_rank_ == source_) {
      result.outbound = OutboundTransferFrameView{
          identity, source_payload_ + offset,
          BitwiseComplexDigest(source_payload_ + offset, count)};
    } else {
      result.inbound = InboundTransferFrameView{
          identity, destination_payload_ + offset, &sender_payload_digest_};
    }
    return result;
  }

 private:
  std::uint64_t intent_fingerprint_;
  std::uint64_t provider_fingerprint_;
  std::size_t local_rank_;
  std::size_t logical_size_;
  std::size_t source_;
  std::size_t destination_;
  const sam::Complex *source_payload_;
  sam::Complex *destination_payload_;
  std::size_t element_count_;
  std::size_t maximum_frame_elements_;
  std::size_t frame_count_;
  std::size_t pair_phase_;
  mutable std::uint64_t sender_payload_digest_ = 0;
};

}  // namespace

RegroupFixedTranscriptVectorTransferResult
RunRegroupFixedTranscriptVectorTransfer(
    CollectiveTransport &transport,
    const RegroupFixedTranscriptVectorTransferRequest &request) {
  const CommonPreparation common = PrepareCommon(transport, request);
  const std::uint64_t group_fingerprint =
      transport.process_group_fingerprint() == 0
          ? UINT64_C(1)
          : transport.process_group_fingerprint();
  const std::uint64_t schedule_fingerprint =
      request.schedule_fingerprint == 0 ? UINT64_C(1)
                                        : request.schedule_fingerprint;
  const std::uint64_t provider_fingerprint =
      ProviderFingerprint(transport, request);
  const auto intent = BuildCollectiveTranscriptIntentV1(
      {group_fingerprint,
       common.logical_size,
       schedule_fingerprint,
       provider_fingerprint,
       common.event_id,
       request.state_generation,
       common.base_phase,
       common.phase_count,
       common.maximum_frame_elements,
       common.frame_count});

  auto local_status = common.local_status;
  std::vector<sam::Complex> candidate;
  std::optional<VectorFrameProvider> provider;
  std::optional<FixedTranscriptBatchWorkspace> workspace;
  try {
    if (local_status.ok()) {
      const auto pair_phase = PairPhase(
          transport.logical_size(), request.source_logical_rank,
          request.destination_logical_rank);
      if (!pair_phase.has_value()) {
        throw sam::local::LocalInputError(
            "regroup fixed transcript pair has no unique phase");
      }
      const sam::Complex *source_payload = nullptr;
      if (transport.logical_rank() == request.source_logical_rank) {
        if (request.source_values == nullptr ||
            request.source_values->size() != request.element_count) {
          throw sam::local::InternalFault(
              "regroup fixed transcript source payload is incomplete");
        }
        source_payload = request.source_values->data();
      }
      sam::Complex *destination_payload = nullptr;
      if (transport.logical_rank() == request.destination_logical_rank) {
        candidate.assign(request.element_count, sam::Complex{});
        destination_payload = candidate.data();
      }
      provider.emplace(intent, transport.logical_rank(),
                       transport.logical_size(),
                       request.source_logical_rank,
                       request.destination_logical_rank, source_payload,
                       destination_payload, request.element_count,
                       request.maximum_frame_elements, common.frame_count,
                       *pair_phase, provider_fingerprint);
      workspace.emplace(PrepareFixedTranscriptBatchWorkspace(intent));
    }
  } catch (...) {
    local_status = FailureForCurrentException(
        transport, common.event_id, common.base_phase);
    provider.reset();
    workspace.reset();
    std::vector<sam::Complex>().swap(candidate);
  }

  auto batch = RunFixedTranscriptBatch(
      transport, intent, provider.has_value() ? &*provider : nullptr,
      std::move(workspace), local_status);
  if (!batch.agreed_status.ok()) {
    std::vector<sam::Complex>().swap(candidate);
  }
  return {std::move(candidate), batch.agreed_status, batch.statistics,
          common.next_phase};
}

}  // namespace sam::distributed

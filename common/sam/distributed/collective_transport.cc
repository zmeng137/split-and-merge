#include "distributed/collective_transport.h"

#include "distributed/collective_transcript.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <new>
#include <cstddef>
#include <cstdint>

namespace sam::distributed {
namespace {

std::uint64_t Mix(std::uint64_t state, std::uint64_t value) noexcept {
  state ^= value;
  return state * UINT64_C(1099511628211);
}

void ValidateFailureCode(DistributedFailureCode code) {
  switch (code) {
    case DistributedFailureCode::kNone:
    case DistributedFailureCode::kShape:
    case DistributedFailureCode::kResource:
    case DistributedFailureCode::kNonFinite:
    case DistributedFailureCode::kBackend:
    case DistributedFailureCode::kProtocolMismatch:
    case DistributedFailureCode::kTransportFatal:
      return;
  }
  throw sam::local::LocalInputError("unknown distributed failure code");
}

std::size_t CheckedTotalBytes(std::size_t element_count,
                              std::size_t complex_bytes,
                              std::size_t maximum_mpi_byte_count) {
  if (complex_bytes == 0 || maximum_mpi_byte_count == 0) {
    throw sam::local::LocalInputError("collective byte range limit is zero");
  }
  return sam::local::CheckedMultiply({element_count, complex_bytes});
}

}  // namespace

void CollectiveTransport::ExchangeRoutedBytes(const CollectiveOperationKey &,
    const std::uint8_t *outbound, std::size_t bytes,
    const std::vector<std::size_t> &offsets, std::uint8_t *,
    std::size_t scratch_bytes,
    const std::function<void(const std::uint8_t *, std::size_t)> &consume) {
  if (logical_size()!=1 || offsets!=std::vector<std::size_t>{0,bytes} ||
      bytes>scratch_bytes || (bytes && !outbound))
    throw local::LocalInputError("transport does not support bounded routed bytes");
  if(bytes) consume(outbound,bytes);
}

void CollectiveTransport::ExchangeValidatedPayload(
    const CollectiveOperationKey &key,
    const std::optional<OutboundTransferFrameView> &outbound,
    const std::optional<InboundTransferFrameView> &inbound) {
  auto send = outbound;
  // Separate the fallback's internal protocol domain from caller phase keys.
  const auto subkey = [&](std::uint64_t phase) {
    return BuildCollectiveOperationKey({key.process_group_fingerprint(),
        key.fingerprint(), UINT64_C(0x76616c6964617465), phase,
        key.state_generation()});
  };
  auto status = NoDistributedFailure();
  const auto fail = [&](DistributedFailureCode code) {
    status = BuildDistributedFailure(code, logical_rank(), key.event_id(),
                                     key.phase_ordinal());
  };
  const auto require = [&](std::uint64_t phase) {
    const auto agreed = Agree(subkey(phase), status);
    if (agreed.ok()) return;
    if (agreed.code() == DistributedFailureCode::kResource)
      throw local::ResourceLimit("validated exchange allocation failed");
    if (agreed.code() == DistributedFailureCode::kNonFinite)
      throw local::NumericalFailure("validated exchange nonfinite payload");
    throw local::InternalFault("validated exchange identity or digest mismatch");
  };
  const auto finite = [](const sam::Complex *p, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
      if (!std::isfinite(p[i].real()) || !std::isfinite(p[i].imag())) return false;
    return true;
  };
  const auto valid_identity = [&](const TransferIdentity &id, bool sending) {
    return id.source_logical_rank < logical_size() &&
        id.destination_logical_rank < logical_size() &&
        (sending ? id.source_logical_rank : id.destination_logical_rank) == logical_rank() &&
        id.element_count <= std::numeric_limits<std::size_t>::max() / sizeof(sam::Complex) &&
        id.element_offset <= std::numeric_limits<std::size_t>::max() - id.element_count;
  };
  FixedMetadataWords routes;
  try {
    routes.assign(12, 0);
    const auto encode = [&](std::size_t offset, const TransferIdentity &id) {
      routes[offset] = 1;
      routes[offset+1] = id.source_logical_rank;
      routes[offset+2] = id.destination_logical_rank;
      routes[offset+3] = id.frame_ordinal;
      routes[offset+4] = id.element_offset;
      routes[offset+5] = id.element_count;
    };
    if (send) {
      if (!valid_identity(send->identity, true) ||
          (send->identity.element_count && !send->payload))
        fail(DistributedFailureCode::kProtocolMismatch);
      else if (!finite(send->payload, send->identity.element_count))
        fail(DistributedFailureCode::kNonFinite);
      else {
        send->payload_digest = BitwiseComplexDigest(send->payload, send->identity.element_count);
        encode(0, send->identity);
      }
    }
    if (inbound) {
      if (!valid_identity(inbound->identity, false) ||
          (inbound->identity.element_count && !inbound->payload) ||
          !inbound->sender_payload_digest)
        fail(DistributedFailureCode::kProtocolMismatch);
      else encode(6, inbound->identity);
    }
  } catch (const std::bad_alloc &) { fail(DistributedFailureCode::kResource); }
  require(0);
  const auto all = ExchangeFixedWords(subkey(1), routes, 12);
  if (all.size() != ValidateFixedMetadataWordCounts(12, 12, logical_size()))
    fail(DistributedFailureCode::kProtocolMismatch);
  else {
    for (std::size_t rank = 0; rank < logical_size(); ++rank) {
      for (std::size_t side = 0; side < 2; ++side) {
        const auto offset = rank * 12 + side * 6;
        if (!all[offset]) continue;
        const auto peer = all[offset + (side == 0 ? 2 : 1)];
        if (peer >= logical_size()) { fail(DistributedFailureCode::kProtocolMismatch); continue; }
        const auto counterpart = peer * 12 + (1-side)*6;
        for (std::size_t word = 0; word < 6; ++word)
          if (all[offset+word] != all[counterpart+word])
            fail(DistributedFailureCode::kProtocolMismatch);
      }
    }
  }
  require(2);
  Exchange(key, send, inbound);
  if (inbound) {
    if (!finite(inbound->payload, inbound->identity.element_count))
      fail(DistributedFailureCode::kNonFinite);
    else if (BitwiseComplexDigest(inbound->payload, inbound->identity.element_count) !=
             *inbound->sender_payload_digest)
      fail(DistributedFailureCode::kProtocolMismatch);
  }
  require(3);
}

void CollectiveTransport::BroadcastFixedWords(const CollectiveOperationKey &,
    std::size_t root, FixedMetadataWords &) {
  if (logical_size() != 1 || logical_rank() != 0 || root != 0)
    throw sam::local::LocalInputError("transport lacks bounded metadata broadcast");
}

CollectiveOperationKey::CollectiveOperationKey(
    CollectiveOperationKeyInput input, std::uint64_t fingerprint) noexcept
    : input_(input), fingerprint_(fingerprint) {}

std::uint64_t CollectiveOperationKey::process_group_fingerprint() const noexcept {
  return input_.process_group_fingerprint;
}
std::uint64_t CollectiveOperationKey::schedule_fingerprint() const noexcept {
  return input_.schedule_fingerprint;
}
std::uint64_t CollectiveOperationKey::event_id() const noexcept {
  return input_.event_id;
}
std::uint64_t CollectiveOperationKey::phase_ordinal() const noexcept {
  return input_.phase_ordinal;
}
std::uint64_t CollectiveOperationKey::state_generation() const noexcept {
  return input_.state_generation;
}
std::uint64_t CollectiveOperationKey::fingerprint() const noexcept {
  return fingerprint_;
}

CollectiveOperationKey BuildCollectiveOperationKey(
    CollectiveOperationKeyInput input) {
  std::uint64_t fingerprint = UINT64_C(1469598103934665603);
  fingerprint = Mix(fingerprint, input.process_group_fingerprint);
  fingerprint = Mix(fingerprint, input.schedule_fingerprint);
  fingerprint = Mix(fingerprint, input.event_id);
  fingerprint = Mix(fingerprint, input.phase_ordinal);
  fingerprint = Mix(fingerprint, input.state_generation);
  return CollectiveOperationKey(input, fingerprint);
}

DistributedFailureRecord::DistributedFailureRecord(
    DistributedFailureCode code, std::size_t logical_rank,
    std::uint64_t event_id, std::uint64_t phase_ordinal) noexcept
    : code_(code), logical_rank_(logical_rank), event_id_(event_id),
      phase_ordinal_(phase_ordinal) {}

bool DistributedFailureRecord::ok() const noexcept {
  return code_ == DistributedFailureCode::kNone;
}
DistributedFailureCode DistributedFailureRecord::code() const noexcept {
  return code_;
}
std::size_t DistributedFailureRecord::logical_rank() const noexcept {
  return logical_rank_;
}
std::uint64_t DistributedFailureRecord::event_id() const noexcept {
  return event_id_;
}
std::uint64_t DistributedFailureRecord::phase_ordinal() const noexcept {
  return phase_ordinal_;
}

DistributedFailureRecord NoDistributedFailure() noexcept {
  return DistributedFailureRecord(DistributedFailureCode::kNone,
                                  kNoFailingLogicalRank, 0, 0);
}

DistributedFailureRecord BuildDistributedFailure(
    DistributedFailureCode code, std::size_t logical_rank,
    std::uint64_t event_id, std::uint64_t phase_ordinal) {
  ValidateFailureCode(code);
  if (code == DistributedFailureCode::kNone) {
    throw sam::local::LocalInputError("failure record cannot use kNone");
  }
  if (logical_rank == kNoFailingLogicalRank) {
    throw sam::local::LocalInputError(
        "failure record cannot use the success rank sentinel");
  }
  return DistributedFailureRecord(code, logical_rank, event_id, phase_ordinal);
}

std::size_t TransferByteRangeCount(std::size_t element_count,
                                   std::size_t complex_bytes,
                                   std::size_t maximum_mpi_byte_count) {
  const std::size_t total = CheckedTotalBytes(element_count, complex_bytes,
                                              maximum_mpi_byte_count);
  const std::size_t quotient = total / maximum_mpi_byte_count;
  const std::size_t remainder = total % maximum_mpi_byte_count;
  return remainder == 0 ? quotient : sam::local::CheckedAdd({quotient, 1});
}

TransferByteRange BuildTransferByteRange(std::size_t element_count,
                                         std::size_t complex_bytes,
                                         std::size_t maximum_mpi_byte_count,
                                         std::size_t ordinal) {
  const std::size_t total = CheckedTotalBytes(element_count, complex_bytes,
                                              maximum_mpi_byte_count);
  const std::size_t count = TransferByteRangeCount(
      element_count, complex_bytes, maximum_mpi_byte_count);
  if (ordinal >= count) {
    throw sam::local::LocalInputError("collective byte range ordinal is invalid");
  }
  const std::size_t offset =
      sam::local::CheckedMultiply({ordinal, maximum_mpi_byte_count});
  return {offset, std::min(maximum_mpi_byte_count, total - offset), ordinal};
}

std::vector<TransferByteRange> PlanTransferByteRanges(
    std::size_t element_count, std::size_t complex_bytes,
    std::size_t maximum_mpi_byte_count) {
  const std::size_t count = TransferByteRangeCount(
      element_count, complex_bytes, maximum_mpi_byte_count);
  std::vector<TransferByteRange> ranges;
  ranges.reserve(count);
  for (std::size_t ordinal = 0; ordinal < count; ++ordinal) {
    ranges.push_back(BuildTransferByteRange(element_count, complex_bytes,
                                            maximum_mpi_byte_count, ordinal));
  }
  return ranges;
}

std::uint64_t BitwiseComplexDigest(const sam::Complex *payload,
                                   std::size_t element_count) {
  const std::size_t bytes =
      sam::local::CheckedMultiply({sizeof(sam::Complex), element_count});
  if (bytes != 0 && payload == nullptr) {
    throw sam::local::LocalInputError("nonempty collective payload is null");
  }
  std::uint64_t digest = UINT64_C(1469598103934665603);
  const auto *raw = reinterpret_cast<const unsigned char *>(payload);
  for (std::size_t index = 0; index < bytes; ++index) {
    digest ^= raw[index];
    digest *= UINT64_C(1099511628211);
  }
  return digest;
}

std::size_t ValidateFixedMetadataWordCounts(
    std::size_t local_word_count, std::size_t words_per_rank,
    std::size_t logical_size) {
  if (logical_size == 0) {
    throw sam::local::LocalInputError(
        "fixed metadata collective has an empty logical group");
  }
  if (local_word_count != words_per_rank) {
    throw sam::local::LocalInputError(
        "fixed metadata local word count does not match the plan");
  }
  return sam::local::CheckedMultiply({logical_size, words_per_rank});
}

FixedTranscriptBatchCapability
CollectiveTransport::fixed_transcript_batch_capability() const noexcept {
  return FixedTranscriptBatchCapability::kUnsupported;
}

PreparedFixedTranscriptBatchResult
CollectiveTransport::ExchangePreparedFixedTranscript(
    const CollectiveTranscriptIntentV1 &intent,
    const FixedTranscriptFrameProvider &,
    FixedTranscriptBatchWorkspace) {
  return {BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,
                                  logical_rank(), intent.event_id(),
                                  intent.base_phase_ordinal()),
          std::nullopt, {}};
}

PreparedFixedTranscriptWaveResult
CollectiveTransport::PrepareFixedTranscriptWave(
    const std::vector<FixedTranscriptWavePreparationView> &panels) {
  const auto event = panels.empty() || panels.front().intent == nullptr
                         ? UINT64_C(0)
                         : panels.front().intent->event_id();
  const auto phase = panels.empty() || panels.front().intent == nullptr
                         ? UINT64_C(0)
                         : panels.front().intent->base_phase_ordinal();
  return {BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,
                                  logical_rank(), event, phase),
          nullptr};
}

PreparedFixedTranscriptBatchResult
CollectiveTransport::ExchangePreparedFixedTranscriptWavePanel(
    PreparedFixedTranscriptWaveSession &, const std::size_t,
    const CollectiveTranscriptIntentV1 &intent,
    const FixedTranscriptFrameProvider &) {
  return {BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,
                                  logical_rank(), intent.event_id(),
                                  intent.base_phase_ordinal()),
          std::nullopt, {}};
}

}  // namespace sam::distributed

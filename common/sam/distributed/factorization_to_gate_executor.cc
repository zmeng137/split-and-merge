#include "distributed/factorization_to_gate_executor.h"

#include "local/local_errors.h"

#include <algorithm>
#include <cmath>
#include <new>
#include <optional>
#include <utility>

namespace sam::distributed {
namespace {

struct PendingShard {
  PendingShard(const LogicalTensorShard *logical_value,
               std::vector<sam::Complex> payload_value,
               sam::local::MemoryReservation reservation_value)
      : logical(logical_value),
        payload(std::move(payload_value)),
        reservation(std::move(reservation_value)) {}
  PendingShard(PendingShard &&) noexcept = default;
  PendingShard &operator=(PendingShard &&) noexcept = default;
  PendingShard(const PendingShard &) = delete;
  PendingShard &operator=(const PendingShard &) = delete;

  const LogicalTensorShard *logical;
  std::vector<sam::Complex> payload;
  sam::local::MemoryReservation reservation;
};

bool IsFinite(const sam::Complex &value) noexcept {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

std::size_t LastElement(std::size_t offset, std::size_t rows,
                        std::size_t stride, std::size_t row_width) {
  if (rows == 0 || row_width == 0) {
    throw sam::local::LocalInputError(
        "reverse redistribution chunk must be nonempty");
  }
  return sam::local::CheckedAdd(
      {offset, sam::local::CheckedMultiply({rows - 1, stride}), row_width});
}

CollectiveOperationKey BuildWaveKey(
    const FactorizationToGateRedistributionPlan &plan,
    const CollectiveTransport &transport, std::uint64_t generation,
    std::size_t phase_ordinal) {
  return BuildCollectiveOperationKey(CollectiveOperationKeyInput{
      transport.process_group_fingerprint(), plan.fingerprint(),
      plan.completion_event_id(), phase_ordinal, generation});
}

DistributedFailureCode FailureCodeForCurrentException() noexcept {
  try {
    throw;
  } catch (const sam::local::NumericalFailure &) {
    return DistributedFailureCode::kNonFinite;
  } catch (const sam::local::ResourceLimit &) {
    return DistributedFailureCode::kResource;
  } catch (const std::bad_alloc &) {
    return DistributedFailureCode::kResource;
  } catch (...) {
    return DistributedFailureCode::kShape;
  }
}

[[noreturn]] void ThrowFailure(const DistributedFailureRecord &failure) {
  switch (failure.code()) {
    case DistributedFailureCode::kResource:
      throw sam::local::ResourceLimit(
          "reverse redistribution resource failure");
    case DistributedFailureCode::kNonFinite:
    case DistributedFailureCode::kBackend:
      throw sam::local::NumericalFailure(
          "reverse redistribution numerical failure");
    case DistributedFailureCode::kNone:
      throw sam::local::InternalFault(
          "attempted to throw a successful reverse consensus");
    default:
      throw sam::local::LocalInputError(
          "reverse redistribution input or protocol failure");
  }
}

void RequireAgreedSuccess(const DistributedFailureRecord &local,
                          const DistributedFailureRecord &agreed) {
  if (agreed.ok()) {
    if (!local.ok()) {
      throw sam::local::InternalFault(
          "collective agreement accepted a local reverse failure");
    }
    return;
  }
  ThrowFailure(agreed);
}

const LogicalTensorShard &FindDestinationShard(
    const GateLayout &destination, std::size_t shard_id,
    std::size_t affected_block_id) {
  const auto found = std::find_if(
      destination.shards().begin(), destination.shards().end(),
      [shard_id, affected_block_id](const LogicalTensorShard &shard) {
        return shard.shard_id() == shard_id &&
               shard.block_id() == affected_block_id;
      });
  if (found == destination.shards().end()) {
    throw sam::local::LocalInputError(
        "reverse redistribution references an absent destination shard");
  }
  return *found;
}

PendingShard &FindPendingShard(std::vector<PendingShard> *pending,
                               std::size_t shard_id) {
  const auto found = std::find_if(
      pending->begin(), pending->end(),
      [shard_id](const PendingShard &shard) {
        return shard.logical->shard_id() == shard_id;
      });
  if (found == pending->end()) {
    throw sam::local::InternalFault(
        "local reverse destination shard was not prepared");
  }
  return *found;
}

void ValidatePreflight(
    const std::vector<sam::Complex> &source_payload,
    const FactorizationToGateRedistributionPlan &plan,
    const GateLayout &destination, const CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  const auto rank = transport.logical_rank();
  const auto world_size = transport.logical_size();
  if (ledger == nullptr || rank >= world_size ||
      plan.process_group_id() != destination.process_group_id() ||
      plan.destination_layout_fingerprint() != destination.fingerprint() ||
      destination.world_size() != world_size ||
      plan.destination_elements_per_rank().size() != world_size ||
      plan.maximum_chunk_elements() == 0 ||
      plan.completion_event_id() == 0) {
    throw sam::local::LocalInputError(
        "reverse redistribution preflight identity mismatch");
  }
  for (const auto &value : source_payload) {
    if (!IsFinite(value)) {
      throw sam::local::NumericalFailure(
          "reverse redistribution source contains a nonfinite value");
    }
  }

  std::vector<std::size_t> sent(world_size, 0);
  std::vector<std::size_t> received(world_size, 0);
  std::vector<std::size_t> maximum_send(world_size, 0);
  std::vector<std::size_t> maximum_receive(world_size, 0);
  std::size_t total = 0;
  for (std::size_t index = 0; index < plan.chunks().size(); ++index) {
    const auto &chunk = plan.chunks()[index];
    if (chunk.ordinal != index ||
        chunk.completion_event_id != plan.completion_event_id() ||
        chunk.source_logical_rank >= world_size ||
        chunk.destination_logical_rank >= world_size ||
        chunk.element_count == 0 ||
        chunk.element_count != sam::local::CheckedMultiply(
            {chunk.row_count, chunk.row_width}) ||
        chunk.element_count > plan.maximum_chunk_elements()) {
      throw sam::local::LocalInputError(
          "reverse redistribution chunk order or size is invalid");
    }
    const auto &destination_shard = FindDestinationShard(
        destination, chunk.destination_shard_id,
        plan.affected_block_id());
    if (destination_shard.owner_rank() !=
            chunk.destination_logical_rank ||
        LastElement(chunk.destination_element_offset, chunk.row_count,
                    chunk.destination_row_stride, chunk.row_width) >
            destination_shard.logical_range().element_count()) {
      throw sam::local::LocalInputError(
          "reverse redistribution destination offset is invalid");
    }
    if (chunk.source_logical_rank == rank &&
        LastElement(chunk.source_element_offset, chunk.row_count,
                    chunk.source_row_stride, chunk.row_width) >
            source_payload.size()) {
      throw sam::local::LocalInputError(
          "reverse redistribution source offset is invalid");
    }
    sent[chunk.source_logical_rank] = sam::local::CheckedAdd(
        {sent[chunk.source_logical_rank], chunk.element_count});
    received[chunk.destination_logical_rank] = sam::local::CheckedAdd(
        {received[chunk.destination_logical_rank], chunk.element_count});
    maximum_send[chunk.source_logical_rank] = std::max(
        maximum_send[chunk.source_logical_rank], chunk.element_count);
    maximum_receive[chunk.destination_logical_rank] = std::max(
        maximum_receive[chunk.destination_logical_rank], chunk.element_count);
    total = sam::local::CheckedAdd({total, chunk.element_count});
  }
  if (sent[rank] != source_payload.size()) {
    throw sam::local::LocalInputError(
        "rank-local reverse source does not match the plan");
  }
  std::size_t expected_total = 0;
  for (std::size_t logical_rank = 0; logical_rank < world_size;
       ++logical_rank) {
    if (received[logical_rank] !=
        plan.destination_elements_per_rank()[logical_rank]) {
      throw sam::local::LocalInputError(
          "reverse redistribution destination totals mismatch");
    }
    expected_total = sam::local::CheckedAdd(
        {expected_total, received[logical_rank]});
    if (sam::local::CheckedAdd(
            {maximum_send[logical_rank], maximum_receive[logical_rank]}) >
        plan.maximum_staging_elements()) {
      throw sam::local::ResourceLimit(
          "reverse redistribution staging plan is too small");
    }
  }
  std::size_t layout_total = 0;
  for (const auto &shard : destination.shards()) {
    if (shard.block_id() == plan.affected_block_id()) {
      layout_total = sam::local::CheckedAdd(
          {layout_total, shard.logical_range().element_count()});
    }
  }
  if (layout_total != expected_total) {
    throw sam::local::LocalInputError(
        "reverse redistribution plan does not cover the destination block");
  }
  static_cast<void>(sam::local::CheckedAdd(
      {sam::local::CheckedMultiply(
           {plan.chunks().size(), std::size_t{2}}),
       std::size_t{1}}));
}

void Pack(const FactorizationToGateChunk &chunk,
          const std::vector<sam::Complex> &source,
          std::vector<sam::Complex> *staging) {
  staging->resize(chunk.element_count);
  std::size_t output = 0;
  for (std::size_t row = 0; row < chunk.row_count; ++row) {
    const auto offset = sam::local::CheckedAdd(
        {chunk.source_element_offset,
         sam::local::CheckedMultiply({row, chunk.source_row_stride})});
    std::copy_n(source.data() + offset, chunk.row_width,
                staging->data() + output);
    output = sam::local::CheckedAdd({output, chunk.row_width});
  }
}

DistributedFailureRecord ValidateInbound(
    const FactorizationToGateChunk &chunk,
    const std::vector<sam::Complex> &staging,
    std::uint64_t expected_digest, std::uint64_t received_digest,
    std::size_t rank, const CollectiveOperationKey &key) noexcept {
  if (staging.size() != chunk.element_count ||
      expected_digest != received_digest) {
    return BuildDistributedFailure(
        DistributedFailureCode::kProtocolMismatch, rank,
        key.event_id(), key.phase_ordinal());
  }
  for (const auto &value : staging) {
    if (!IsFinite(value)) {
      return BuildDistributedFailure(
          DistributedFailureCode::kNonFinite, rank,
          key.event_id(), key.phase_ordinal());
    }
  }
  return NoDistributedFailure();
}

void Unpack(const FactorizationToGateChunk &chunk,
            const std::vector<sam::Complex> &staging,
            PendingShard *destination) {
  std::size_t input = 0;
  for (std::size_t row = 0; row < chunk.row_count; ++row) {
    const auto offset = sam::local::CheckedAdd(
        {chunk.destination_element_offset,
         sam::local::CheckedMultiply(
             {row, chunk.destination_row_stride})});
    std::copy_n(staging.data() + input, chunk.row_width,
                destination->payload.data() + offset);
    input = sam::local::CheckedAdd({input, chunk.row_width});
  }
}

}  // namespace

RankLocalGateReplacementShard::RankLocalGateReplacementShard(
    const LogicalTensorShard &logical, std::vector<sam::Complex> payload,
    sam::local::MemoryReservation reservation)
    : logical_(std::make_unique<LogicalTensorShard>(logical)),
      payload_(std::move(payload)),
      reservation_(std::move(reservation)) {}

const LogicalTensorShard &RankLocalGateReplacementShard::logical()
    const noexcept {
  return *logical_;
}
const std::vector<sam::Complex> &
RankLocalGateReplacementShard::payload() const noexcept {
  return payload_;
}
std::uint64_t RankLocalGateReplacementShard::checksum() const noexcept {
  return logical_->checksum();
}

RankLocalGateReplacement::RankLocalGateReplacement(
    FactorizationToGateSide side, std::uint64_t plan_fingerprint,
    std::vector<RankLocalGateReplacementShard> local_shards,
    std::size_t resident_bytes) noexcept
    : side_(side),
      plan_fingerprint_(plan_fingerprint),
      local_shards_(std::move(local_shards)),
      resident_bytes_(resident_bytes) {}

FactorizationToGateSide RankLocalGateReplacement::side() const noexcept {
  return side_;
}
std::uint64_t RankLocalGateReplacement::plan_fingerprint() const noexcept {
  return plan_fingerprint_;
}
const std::vector<RankLocalGateReplacementShard> &
RankLocalGateReplacement::local_shards() const noexcept {
  return local_shards_;
}
std::size_t RankLocalGateReplacement::resident_bytes() const noexcept {
  return resident_bytes_;
}

RankLocalGateReplacement ExecuteFactorizationToGateRedistribution(
    const std::vector<sam::Complex> &source_payload,
    const FactorizationToGateRedistributionPlan &plan,
    const GateLayout &destination_layout, CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  const auto logical_rank = transport.logical_rank();
  const auto generation = destination_layout.shards().front().generation();
  const auto preflight_key = BuildWaveKey(plan, transport, generation, 0);
  auto local_preflight = NoDistributedFailure();
  std::vector<PendingShard> pending;
  std::optional<sam::local::MemoryReservation> staging_reservation;
  std::vector<sam::Complex> send_staging;
  std::vector<sam::Complex> receive_staging;
  std::size_t resident_bytes = 0;
  try {
    ValidatePreflight(source_payload, plan, destination_layout, transport,
                      ledger);
    const auto local_shard_count = static_cast<std::size_t>(std::count_if(
        destination_layout.shards().begin(), destination_layout.shards().end(),
        [&](const LogicalTensorShard &shard) {
          return shard.block_id() == plan.affected_block_id() &&
                 shard.owner_rank() == logical_rank;
        }));
    pending.reserve(local_shard_count);
    for (const auto &shard : destination_layout.shards()) {
      if (shard.block_id() != plan.affected_block_id() ||
          shard.owner_rank() != logical_rank) {
        continue;
      }
      const auto bytes = sam::local::CheckedMultiply(
          {shard.logical_range().element_count(), sizeof(sam::Complex)});
      auto reservation = ledger->ReserveResident(bytes);
      std::vector<sam::Complex> payload(
          shard.logical_range().element_count());
      pending.emplace_back(&shard, std::move(payload),
                           std::move(reservation));
      resident_bytes = sam::local::CheckedAdd({resident_bytes, bytes});
    }
    const auto staging_bytes = sam::local::CheckedMultiply(
        {plan.maximum_staging_elements(), sizeof(sam::Complex)});
    staging_reservation.emplace(ledger->ReserveWorkspace(staging_bytes));
    std::size_t send_capacity = 0;
    std::size_t receive_capacity = 0;
    for (const auto &chunk : plan.chunks()) {
      if (chunk.source_logical_rank == logical_rank) {
        send_capacity = std::max(send_capacity, chunk.element_count);
      }
      if (chunk.destination_logical_rank == logical_rank) {
        receive_capacity = std::max(receive_capacity, chunk.element_count);
      }
    }
    send_staging.reserve(send_capacity);
    receive_staging.reserve(receive_capacity);
  } catch (...) {
    local_preflight = BuildDistributedFailure(
        FailureCodeForCurrentException(), logical_rank,
        preflight_key.event_id(), preflight_key.phase_ordinal());
  }
  const auto agreed_preflight =
      transport.Agree(preflight_key, local_preflight);
  RequireAgreedSuccess(local_preflight, agreed_preflight);

  for (const auto &chunk : plan.chunks()) {
    const auto chunk_phase = sam::local::CheckedMultiply(
        {chunk.ordinal, std::size_t{2}});
    const auto payload_key = BuildWaveKey(
        plan, transport, generation,
        sam::local::CheckedAdd({chunk_phase, std::size_t{1}}));
    const auto terminal_key = BuildWaveKey(
        plan, transport, generation,
        sam::local::CheckedAdd({chunk_phase, std::size_t{2}}));
    std::optional<OutboundTransferFrameView> outbound;
    std::optional<InboundTransferFrameView> inbound;
    std::uint64_t sender_digest = 0;
    const bool self_transfer =
        chunk.source_logical_rank == logical_rank &&
        chunk.destination_logical_rank == logical_rank;
    if (chunk.source_logical_rank == logical_rank) {
      Pack(chunk, source_payload, &send_staging);
      if (self_transfer) {
        receive_staging.assign(send_staging.begin(), send_staging.end());
      } else {
        outbound = OutboundTransferFrameView{
            {chunk.source_logical_rank, chunk.destination_logical_rank,
             chunk.ordinal, 0, chunk.element_count},
            send_staging.data(),
            BitwiseComplexDigest(send_staging.data(), send_staging.size())};
      }
    }
    if (chunk.destination_logical_rank == logical_rank && !self_transfer) {
      receive_staging.assign(chunk.element_count, sam::Complex{});
      inbound = InboundTransferFrameView{
          {chunk.source_logical_rank, chunk.destination_logical_rank,
           chunk.ordinal, 0, chunk.element_count},
          receive_staging.data(), &sender_digest};
    }
    transport.Exchange(payload_key, outbound, inbound);
    auto local_wave = NoDistributedFailure();
    if (chunk.destination_logical_rank == logical_rank) {
      const auto digest = BitwiseComplexDigest(
          receive_staging.data(), receive_staging.size());
      local_wave = ValidateInbound(
          chunk, receive_staging, digest,
          self_transfer ? digest : sender_digest,
          logical_rank, terminal_key);
    }
    const auto agreed_wave = transport.Agree(terminal_key, local_wave);
    RequireAgreedSuccess(local_wave, agreed_wave);
    if (chunk.destination_logical_rank == logical_rank) {
      auto &destination = FindPendingShard(
          &pending, chunk.destination_shard_id);
      Unpack(chunk, receive_staging, &destination);
    }
  }

  const auto completion_key = BuildWaveKey(
      plan, transport, generation,
      sam::local::CheckedAdd(
          {sam::local::CheckedMultiply(
               {plan.chunks().size(), std::size_t{2}}),
           std::size_t{1}}));
  auto local_completion = NoDistributedFailure();
  std::vector<RankLocalGateReplacementShard> local_shards;
  try {
    local_shards.reserve(pending.size());
    for (auto &pending_shard : pending) {
      const auto checksum =
          ComputeComplex128Checksum(pending_shard.payload);
      const auto &source = *pending_shard.logical;
      const auto logical = BuildLogicalTensorShard(
          {source.shard_id(), source.block_id(), source.generation(),
           source.global_shape(), source.logical_range(),
           source.process_group_id(), source.owner_rank(), checksum});
      RankLocalGateReplacementShard shard(
          logical, std::move(pending_shard.payload),
          std::move(pending_shard.reservation));
      local_shards.push_back(std::move(shard));
    }
  } catch (...) {
    local_completion = BuildDistributedFailure(
        FailureCodeForCurrentException(), logical_rank,
        completion_key.event_id(), completion_key.phase_ordinal());
  }
  const auto agreed_completion =
      transport.Agree(completion_key, local_completion);
  RequireAgreedSuccess(local_completion, agreed_completion);
  return RankLocalGateReplacement(
      plan.side(), plan.fingerprint(), std::move(local_shards),
      resident_bytes);
}

}  // namespace sam::distributed

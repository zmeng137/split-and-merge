#include "distributed/distributed_redistribution_executor.h"

#include "local/local_errors.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <optional>
#include <utility>

namespace sam::distributed {
namespace {

bool SameShard(const LogicalTensorShard &left,
               const LogicalTensorShard &right) noexcept {
  return left.shard_id() == right.shard_id() &&
         left.block_id() == right.block_id() &&
         left.generation() == right.generation() &&
         left.global_shape().scalar_type() == right.global_shape().scalar_type() &&
         left.global_shape().extents() == right.global_shape().extents() &&
         left.logical_range().begin() == right.logical_range().begin() &&
         left.logical_range().extent() == right.logical_range().extent() &&
         left.process_group_id() == right.process_group_id() &&
         left.owner_rank() == right.owner_rank() &&
         left.checksum() == right.checksum();
}

bool IsFinite(const sam::Complex &value) noexcept {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

void HashByte(std::uint64_t *state, std::uint8_t value) noexcept {
  *state ^= value;
  *state *= UINT64_C(1099511628211);
}

void HashSize(std::uint64_t *state, std::size_t value) noexcept {
  for (std::size_t index = 0; index < sizeof(value); ++index) {
    HashByte(state, static_cast<std::uint8_t>(value >> (index * 8)));
  }
}

void HashU64(std::uint64_t *state, std::uint64_t value) noexcept {
  for (std::size_t index = 0; index < sizeof(value); ++index) {
    HashByte(state, static_cast<std::uint8_t>(value >> (index * 8)));
  }
}

std::uint64_t PlanDigest(const RedistributionPlan &plan) noexcept {
  std::uint64_t state = UINT64_C(1469598103934665603);
  for (const auto byte : plan.process_group_id()) {
    HashByte(&state, static_cast<std::uint8_t>(byte));
  }
  HashU64(&state, plan.source_layout_fingerprint());
  HashU64(&state, plan.destination_layout_fingerprint());
  HashSize(&state, plan.max_chunk_elements());
  HashSize(&state, plan.total_elements());
  HashSize(&state, plan.peak_staging_bytes_per_rank());
  HashU64(&state, plan.completion_event_id());
  for (const auto value : plan.send_elements_per_rank()) HashSize(&state, value);
  for (const auto value : plan.receive_elements_per_rank()) HashSize(&state, value);
  for (const auto &chunk : plan.chunks()) {
    HashSize(&state, chunk.source_rank);
    HashSize(&state, chunk.destination_rank);
    HashSize(&state, chunk.source_shard_id);
    HashSize(&state, chunk.source_linear_offset);
    HashSize(&state, chunk.destination_linear_offset);
    HashSize(&state, chunk.row_count);
    HashSize(&state, chunk.row_elements);
    HashSize(&state, chunk.source_row_stride);
    HashSize(&state, chunk.destination_row_stride);
    HashSize(&state, chunk.element_count);
    HashSize(&state, chunk.ordinal);
  }
  return state;
}

std::uint64_t Mix(std::uint64_t left, std::uint64_t right) noexcept {
  left ^= right + UINT64_C(0x9e3779b97f4a7c15) + (left << 6) + (left >> 2);
  return left;
}

CollectiveOperationKey BuildRedistributionWaveKey(
    const CollectiveOperationKey &operation, const RedistributionPlan &plan,
    std::size_t wave_offset) {
  return BuildCollectiveOperationKey(CollectiveOperationKeyInput{
      operation.process_group_fingerprint(),
      Mix(operation.schedule_fingerprint(), PlanDigest(plan)),
      operation.event_id(),
      sam::local::CheckedAdd({operation.phase_ordinal(), wave_offset}),
      operation.state_generation()});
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
      throw sam::local::ResourceLimit("distributed redistribution resource failure");
    case DistributedFailureCode::kNonFinite:
    case DistributedFailureCode::kBackend:
      throw sam::local::NumericalFailure("distributed redistribution numerical failure");
    case DistributedFailureCode::kNone:
      throw sam::local::InternalFault("attempted to throw successful consensus");
    default:
      throw sam::local::LocalInputError("distributed redistribution input or protocol failure");
  }
}

void RequireAgreedSuccess(const DistributedFailureRecord &local,
                          const DistributedFailureRecord &agreed) {
  if (agreed.ok()) {
    if (!local.ok()) {
      throw sam::local::InternalFault(
          "collective agreement accepted a local redistribution failure");
    }
    return;
  }
  ThrowFailure(agreed);
}

std::size_t LocalExtent(std::size_t global_extent, std::size_t tile_extent,
                        std::size_t grid_extent, std::size_t coordinate) {
  const auto full_tiles = global_extent / tile_extent;
  const auto remainder = global_extent % tile_extent;
  auto extent = sam::local::CheckedMultiply(
      {full_tiles / grid_extent, tile_extent});
  if (coordinate < full_tiles % grid_extent) {
    extent = sam::local::CheckedAdd({extent, tile_extent});
  }
  if (remainder != 0 && full_tiles % grid_extent == coordinate) {
    extent = sam::local::CheckedAdd({extent, remainder});
  }
  return extent;
}

std::size_t LocalPayloadElements(const FactorizationLayout &layout,
                                 std::size_t rank) {
  const auto &order = layout.rank_order();
  const auto found = std::find(order.begin(), order.end(), rank);
  if (found == order.end()) {
    throw sam::local::LocalInputError("destination rank is absent from grid");
  }
  const auto position = static_cast<std::size_t>(found - order.begin());
  const auto grid = layout.process_grid();
  const auto tile = layout.tile_shape();
  const auto shape = layout.global_matrix_shape();
  const auto rows = LocalExtent(shape[0], tile[0], grid[0], position / grid[1]);
  const auto columns = LocalExtent(shape[1], tile[1], grid[1], position % grid[1]);
  return sam::local::CheckedMultiply({rows, columns});
}

const LogicalTensorShard &FindManifestShard(const DistributedBlockMps &source,
                                            std::size_t shard_id) {
  const auto found = std::find_if(
      source.manifest().begin(), source.manifest().end(),
      [shard_id](const LogicalTensorShard &shard) {
        return shard.shard_id() == shard_id;
      });
  if (found == source.manifest().end()) {
    throw sam::local::LocalInputError("redistribution chunk references missing shard");
  }
  return *found;
}

const LocalTensorShard &FindLocalShard(const DistributedBlockMps &source,
                                       std::size_t shard_id) {
  const auto found = std::find_if(
      source.local_shards().begin(), source.local_shards().end(),
      [shard_id](const LocalTensorShard &shard) {
        return shard.logical().shard_id() == shard_id;
      });
  if (found == source.local_shards().end()) {
    throw sam::local::LocalInputError("local redistribution source shard is absent");
  }
  return *found;
}

std::size_t LastElement(std::size_t offset, std::size_t rows,
                        std::size_t stride, std::size_t row_elements) {
  if (rows == 0 || row_elements == 0) {
    throw sam::local::LocalInputError("redistribution chunk must be nonempty");
  }
  return sam::local::CheckedAdd(
      {offset, sam::local::CheckedMultiply({rows - 1, stride}), row_elements});
}

void ValidatePreflight(const DistributedBlockMps &source,
                       const GateLayout &source_layout,
                       const FactorizationLayout &destination,
                       const RedistributionPlan &plan,
                       const CollectiveOperationKey &operation,
                       const std::shared_ptr<sam::local::MemoryLedger> &ledger,
                       CollectiveTransport &transport) {
  if (ledger == nullptr || source.logical_rank() != transport.logical_rank() ||
      source.world_size() != transport.logical_size() ||
      source.process_group_id() != source_layout.process_group_id() ||
      source_layout.process_group_id() != plan.process_group_id() ||
      plan.process_group_id() != destination.process_group_id() ||
      source_layout.world_size() != source.world_size() ||
      plan.source_layout_fingerprint() != source_layout.fingerprint() ||
      plan.destination_layout_fingerprint() != destination.fingerprint() ||
      operation.process_group_fingerprint() != transport.process_group_fingerprint() ||
      operation.event_id() != plan.completion_event_id() ||
      operation.state_generation() != source.state_generation()) {
    throw sam::local::LocalInputError("redistribution preflight identity mismatch");
  }
  // A gate layout may describe one block of a complete MPS. Authenticate every
  // supplied shard against that state, while requiring the selected block in
  // full. BuildGateLayout has already validated coverage of each supplied block.
  std::size_t manifest_block_shards = 0;
  for (const auto &shard : source.manifest()) {
    if (shard.block_id() == destination.source_block_id()) {
      ++manifest_block_shards;
    }
  }
  std::size_t layout_block_shards = 0;
  for (const auto &shard : source_layout.shards()) {
    if (!SameShard(shard, FindManifestShard(source, shard.shard_id()))) {
      throw sam::local::LocalInputError("source layout and manifest shard mismatch");
    }
    if (shard.block_id() == destination.source_block_id()) {
      ++layout_block_shards;
    }
  }
  if (manifest_block_shards == 0 ||
      manifest_block_shards != layout_block_shards) {
    throw sam::local::LocalInputError("source layout block shard count mismatch");
  }
  std::size_t expected_local_shards = 0;
  for (const auto &shard : source.manifest()) {
    if (shard.owner_rank() == source.logical_rank()) ++expected_local_shards;
  }
  if (expected_local_shards != source.local_shards().size()) {
    throw sam::local::LocalInputError("local shard ownership is incomplete");
  }
  for (const auto &local : source.local_shards()) {
    if (local.logical().owner_rank() != source.logical_rank() ||
        local.payload().size() != local.logical().logical_range().element_count() ||
        !SameShard(local.logical(), FindManifestShard(source, local.logical().shard_id()))) {
      throw sam::local::LocalInputError("local shard payload identity mismatch");
    }
    for (const auto &value : local.payload()) {
      if (!IsFinite(value)) {
        throw sam::local::NumericalFailure("source shard contains nonfinite value");
      }
    }
  }
  const auto world_size = transport.logical_size();
  if (plan.send_elements_per_rank().size() != world_size ||
      plan.receive_elements_per_rank().size() != world_size) {
    throw sam::local::LocalInputError("redistribution rank totals have wrong size");
  }
  std::size_t previous_ordinal = 0;
  for (std::size_t index = 0; index < plan.chunks().size(); ++index) {
    const auto &chunk = plan.chunks()[index];
    if (chunk.ordinal != index || (index != 0 && chunk.ordinal <= previous_ordinal) ||
        chunk.source_rank >= world_size || chunk.destination_rank >= world_size ||
        chunk.element_count != sam::local::CheckedMultiply(
            {chunk.row_count, chunk.row_elements}) ||
        chunk.element_count > plan.max_chunk_elements()) {
      throw sam::local::LocalInputError("redistribution chunk order or size is invalid");
    }
    previous_ordinal = chunk.ordinal;
    const auto &source_shard = FindManifestShard(source, chunk.source_shard_id);
    if (source_shard.block_id() != destination.source_block_id() ||
        source_shard.owner_rank() != chunk.source_rank ||
        LastElement(chunk.source_linear_offset, chunk.row_count,
                    chunk.source_row_stride, chunk.row_elements) >
            source_shard.logical_range().element_count() ||
        LastElement(chunk.destination_linear_offset, chunk.row_count,
                    chunk.destination_row_stride, chunk.row_elements) >
            LocalPayloadElements(destination, chunk.destination_rank)) {
      throw sam::local::LocalInputError("redistribution chunk offset exceeds payload");
    }
  }
  std::size_t total = 0;
  for (std::size_t rank = 0; rank < world_size; ++rank) {
    std::size_t sent = 0;
    std::size_t received = 0;
    for (const auto &chunk : plan.chunks()) {
      if (chunk.source_rank == rank) {
        sent = sam::local::CheckedAdd({sent, chunk.element_count});
      }
      if (chunk.destination_rank == rank) {
        received = sam::local::CheckedAdd({received, chunk.element_count});
      }
    }
    if (sent != plan.send_elements_per_rank()[rank] ||
        received != plan.receive_elements_per_rank()[rank]) {
      throw sam::local::LocalInputError("redistribution rank totals mismatch plan");
    }
    total = sam::local::CheckedAdd({total, sent});
  }
  if (total != plan.total_elements()) {
    throw sam::local::LocalInputError("redistribution rank totals mismatch plan");
  }
  static_cast<void>(sam::local::CheckedAdd(
      {operation.phase_ordinal(),
       sam::local::CheckedMultiply({plan.chunks().size(), std::size_t{2}})}));
}

void Pack(const RedistributionChunk &chunk, const LocalTensorShard &source,
          std::vector<sam::Complex> *staging) {
  staging->resize(chunk.element_count);
  std::size_t output = 0;
  for (std::size_t row = 0; row < chunk.row_count; ++row) {
    const auto offset = sam::local::CheckedAdd(
        {chunk.source_linear_offset,
         sam::local::CheckedMultiply({row, chunk.source_row_stride})});
    std::copy_n(source.payload().data() + offset, chunk.row_elements,
                staging->data() + output);
    output = sam::local::CheckedAdd({output, chunk.row_elements});
  }
}

DistributedFailureRecord ValidateInbound(
    const RedistributionChunk &chunk, const std::vector<sam::Complex> &staging,
    std::uint64_t expected_digest, std::uint64_t received_digest,
    std::size_t rank, const CollectiveOperationKey &key) noexcept {
  if (staging.size() != chunk.element_count || expected_digest != received_digest) {
    return BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,
                                   rank, key.event_id(), key.phase_ordinal());
  }
  for (const auto &value : staging) {
    if (!IsFinite(value)) {
      return BuildDistributedFailure(DistributedFailureCode::kNonFinite,
                                     rank, key.event_id(), key.phase_ordinal());
    }
  }
  return NoDistributedFailure();
}

void Unpack(const RedistributionChunk &chunk,
            const std::vector<sam::Complex> &staging,
            std::vector<sam::Complex> *destination) {
  std::size_t input = 0;
  for (std::size_t row = 0; row < chunk.row_count; ++row) {
    const auto offset = sam::local::CheckedAdd(
        {chunk.destination_linear_offset,
         sam::local::CheckedMultiply({row, chunk.destination_row_stride})});
    std::copy_n(staging.data() + input, chunk.row_elements,
                destination->data() + offset);
    input = sam::local::CheckedAdd({input, chunk.row_elements});
  }
}

}  // namespace

RankLocalRedistributedMatrix::RankLocalRedistributedMatrix(
    std::uint64_t layout_fingerprint, std::array<std::size_t, 2> global_shape,
    std::size_t logical_rank, std::vector<sam::Complex> local_payload,
    sam::local::MemoryReservation reservation) noexcept
    : layout_fingerprint_(layout_fingerprint),
      global_shape_(global_shape),
      logical_rank_(logical_rank),
      local_payload_(std::move(local_payload)),
      reservation_(std::move(reservation)) {}

RankLocalRedistributedMatrix::RankLocalRedistributedMatrix(
    RankLocalRedistributedMatrix &&) noexcept = default;
RankLocalRedistributedMatrix &RankLocalRedistributedMatrix::operator=(
    RankLocalRedistributedMatrix &&) noexcept = default;
std::uint64_t RankLocalRedistributedMatrix::layout_fingerprint() const noexcept {
  return layout_fingerprint_;
}
std::array<std::size_t, 2> RankLocalRedistributedMatrix::global_shape()
    const noexcept { return global_shape_; }
std::size_t RankLocalRedistributedMatrix::logical_rank() const noexcept {
  return logical_rank_;
}
const std::vector<sam::Complex> &RankLocalRedistributedMatrix::local_payload()
    const noexcept { return local_payload_; }

RankLocalRedistributedMatrix ExecuteDistributedRedistribution(
    const DistributedBlockMps &source, const GateLayout &source_layout,
    const FactorizationLayout &destination, const RedistributionPlan &plan,
    const CollectiveOperationKey &operation,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport) {
  const auto preflight_key = BuildRedistributionWaveKey(operation, plan, 0);
  auto local_preflight = NoDistributedFailure();
  std::optional<sam::local::MemoryReservation> destination_reservation;
  std::optional<sam::local::MemoryReservation> staging_reservation;
  std::vector<sam::Complex> destination_payload;
  std::vector<sam::Complex> send_staging;
  std::vector<sam::Complex> receive_staging;
  try {
    ValidatePreflight(source, source_layout, destination, plan, operation,
                      ledger, transport);
    const auto destination_bytes = sam::local::CheckedMultiply(
        {LocalPayloadElements(destination, source.logical_rank()),
         sizeof(sam::Complex)});
    destination_reservation.emplace(ledger->ReserveWorkspace(destination_bytes));
    staging_reservation.emplace(
        ledger->ReserveWorkspace(plan.peak_staging_bytes_per_rank()));
    destination_payload.assign(destination_bytes / sizeof(sam::Complex), {});
    std::size_t send_capacity = 0;
    std::size_t receive_capacity = 0;
    for (const auto &chunk : plan.chunks()) {
      if (chunk.source_rank == source.logical_rank()) {
        send_capacity = std::max(send_capacity, chunk.element_count);
      }
      if (chunk.destination_rank == source.logical_rank()) {
        receive_capacity = std::max(receive_capacity, chunk.element_count);
      }
    }
    if (sam::local::CheckedMultiply(
            {sam::local::CheckedAdd({send_capacity, receive_capacity}),
             sizeof(sam::Complex)}) > plan.peak_staging_bytes_per_rank()) {
      throw sam::local::ResourceLimit("planned staging reservation is too small");
    }
    send_staging.reserve(send_capacity);
    receive_staging.reserve(receive_capacity);
  } catch (...) {
    local_preflight = BuildDistributedFailure(
        FailureCodeForCurrentException(), source.logical_rank(),
        preflight_key.event_id(), preflight_key.phase_ordinal());
  }
  const auto agreed_preflight = transport.Agree(preflight_key, local_preflight);
  RequireAgreedSuccess(local_preflight, agreed_preflight);

  for (const auto &chunk : plan.chunks()) {
    const auto chunk_phase = sam::local::CheckedMultiply(
        {chunk.ordinal, std::size_t{2}});
    const auto payload_key = BuildRedistributionWaveKey(
        operation, plan,
        sam::local::CheckedAdd({chunk_phase, std::size_t{1}}));
    const auto terminal_key = BuildRedistributionWaveKey(
        operation, plan,
        sam::local::CheckedAdd({chunk_phase, std::size_t{2}}));
    std::optional<OutboundTransferFrameView> outbound;
    std::optional<InboundTransferFrameView> inbound;
    std::uint64_t sender_digest = 0;
    bool self_transfer = chunk.source_rank == source.logical_rank() &&
                         chunk.destination_rank == source.logical_rank();
    if (chunk.source_rank == source.logical_rank()) {
      Pack(chunk, FindLocalShard(source, chunk.source_shard_id), &send_staging);
      if (self_transfer) {
        receive_staging.assign(send_staging.begin(), send_staging.end());
      } else {
        outbound = OutboundTransferFrameView{
            {chunk.source_rank, chunk.destination_rank, chunk.ordinal, 0,
             chunk.element_count},
            send_staging.data(),
            BitwiseComplexDigest(send_staging.data(), send_staging.size())};
      }
    }
    if (chunk.destination_rank == source.logical_rank() && !self_transfer) {
      receive_staging.resize(chunk.element_count);
      inbound = InboundTransferFrameView{
          {chunk.source_rank, chunk.destination_rank, chunk.ordinal, 0,
           chunk.element_count},
          receive_staging.data(), &sender_digest};
    }
    transport.Exchange(payload_key, outbound, inbound);
    auto local_wave = NoDistributedFailure();
    if (chunk.destination_rank == source.logical_rank()) {
      const auto digest = BitwiseComplexDigest(receive_staging.data(),
                                               receive_staging.size());
      local_wave = ValidateInbound(chunk, receive_staging, digest,
          self_transfer ? digest : sender_digest, source.logical_rank(), terminal_key);
    }
    const auto agreed_wave = transport.Agree(terminal_key, local_wave);
    RequireAgreedSuccess(local_wave, agreed_wave);
    if (chunk.destination_rank == source.logical_rank()) {
      Unpack(chunk, receive_staging, &destination_payload);
    }
  }
  return RankLocalRedistributedMatrix(
      destination.fingerprint(), destination.global_matrix_shape(),
      source.logical_rank(), std::move(destination_payload),
      std::move(*destination_reservation));
}

}  // namespace sam::distributed

#include "distributed/persistent_matrix_redistribution.h"
#include "distributed/persistent_matrix_compatibility.h"
#include "distributed/persistent_matrix_peer_stream.h"
#include "benchmark/compute_probe.h"

#include "local/local_errors.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kPrime = UINT64_C(1099511628211);

void HashWord(std::uint64_t value, std::uint64_t *hash) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    *hash ^= (value >> shift) & UINT64_C(0xff);
    *hash *= kPrime;
  }
}
void HashText(std::string_view value, std::uint64_t *hash) noexcept {
  HashWord(value.size(), hash);
  for (const unsigned char byte : value) {
    *hash ^= byte;
    *hash *= kPrime;
  }
}
std::uint64_t Nonzero(std::uint64_t value) noexcept {
  return value == 0 ? 1 : value;
}

std::size_t PhaseCount(std::size_t size) noexcept {
  if (size <= 1) return 0;
  return size % 2 == 0 ? size - 1 : size;
}

std::size_t ModularAdd(std::size_t left, std::size_t right,
                       std::size_t modulus) noexcept {
  return left >= modulus - right ? left - (modulus - right) : left + right;
}

std::optional<std::size_t> RoundRobinPeer(std::size_t size,
                                         std::size_t phase,
                                         std::size_t rank) noexcept {
  if (size <= 1 || rank >= size || phase >= PhaseCount(size)) {
    return std::nullopt;
  }
  const std::size_t participants = size % 2 == 0 ? size : size + 1;
  const std::size_t fixed = participants - 1;
  std::size_t peer = fixed;
  if (rank == phase) {
    peer = fixed;
  } else if (rank == fixed) {
    peer = phase;
  } else {
    const std::size_t ring = participants - 1;
    peer = ModularAdd(ModularAdd(phase, phase, ring),
                      ring - (rank % ring), ring);
  }
  return peer < size ? std::optional<std::size_t>(peer) : std::nullopt;
}

template <typename T>
std::size_t ChargedVectorBytes(std::size_t count) {
  return sam::local::CheckedAdd(
      {sam::local::CheckedMultiply({count, sizeof(T)}), 3 * sizeof(void *)});
}

// A natural tensor/matrix flattened order proves contiguous runs across unit
// bonds and matrix row boundaries; non-natural views retain the bonded suffix.
bool NaturalLinearOrder(const MatrixViewPlanV1 &view) {
  std::vector<std::size_t> expected;
  const auto shape = view.source_tensor_shape().extents();
  if (shape[0] != 1) expected.push_back(0);
  for (std::size_t i = view.local_site_to_physical_bit().size(); i > 0; --i)
    expected.push_back(2 + i - 1);
  if (shape[2] != 1) expected.push_back(1);
  return matrix_compatibility_detail::LinearAxes(view) == expected;
}

std::size_t ContiguousColumnSpan(
    const PreparedMatrixCoordinateMapperV1 &mapper,
    const BlockCyclicMatrixLayoutV1 &matrix,
    const PersistentTensorTileRange &tile, std::size_t element,
    std::size_t matrix_column, bool natural,
    const std::vector<std::size_t> &shape, std::size_t matrix_row) noexcept {
  if (!natural && !mapper.right_bond_is_contiguous_column()) return 1;
  auto count = tile.extent[2] - element % tile.extent[2];
  if (natural && tile.extent[2] == shape[2]) {
    const auto yz = tile.extent[1] * tile.extent[2];
    count = yz - element % yz;
    if (tile.extent[1] == shape[1]) count = tile.element_count - element;
  }
  if (matrix.process_grid()[1] > 1) {
    const auto columns = matrix.tile_shape()[1];
    count = std::min(count, columns - matrix_column % columns);
    count = std::min(count, matrix.global_shape()[1] - matrix_column);
  } else if (natural) {
    // Oversized tiles are legal. Cap by the validated global shape before
    // multiplying, so a tiny matrix with a huge tile cannot wrap to zero.
    const auto rows = std::min(matrix.global_shape()[0] - matrix_row,
        matrix.process_grid()[0] > 1
            ? matrix.tile_shape()[0] - matrix_row % matrix.tile_shape()[0]
            : matrix.global_shape()[0] - matrix_row);
    count = std::min(count, rows * matrix.global_shape()[1] - matrix_column);
  }
  return count;
}

template <typename Callback>
void ForEachCanonicalRoute(const PersistentTensorLayoutV1 &source,
                           const PreparedMatrixCoordinateMapperV1 &mapper,
                           const BlockCyclicMatrixLayoutV1 &matrix,
                           bool natural, std::size_t source_rank,
                           Callback callback) {
  sam::benchmark::ScopedComputeProbeRegion route_probe(
      sam::benchmark::ComputeProbeRegion::kPersistentRoutePlanning);
  sam::benchmark::ComputeProbeSampleBatch samples;
  {
    const std::size_t tile_count =
        PersistentLocalTensorTileCount(source, source_rank);
    for (std::size_t tile_ordinal = 0; tile_ordinal < tile_count;
         ++tile_ordinal) {
      const auto tile =
          PersistentLocalTensorTileAt(source, source_rank, tile_ordinal);
      const std::size_t yz =
          sam::local::CheckedMultiply({tile.extent[1], tile.extent[2]});
      std::optional<PersistentMatrixRoute> current;
      for (std::size_t element = 0; element < tile.element_count;) {
        const auto coordinate_begin = samples.Begin(sam::benchmark::ComputeProbeRegion::kPersistentCoordinates);
        const std::array<std::size_t, 3> coordinate{
            sam::local::CheckedAdd({tile.begin[0], element / yz}),
            sam::local::CheckedAdd(
                {tile.begin[1], (element % yz) / tile.extent[2]}),
            sam::local::CheckedAdd(
                {tile.begin[2], element % tile.extent[2]})};
        const auto matrix_coordinate = mapper.Map(coordinate);
        samples.End(sam::benchmark::ComputeProbeRegion::kPersistentCoordinates, coordinate_begin);
        const auto ownership_begin = samples.Begin(sam::benchmark::ComputeProbeRegion::kPersistentOwnership);
        const auto destination = LocateBlockCyclicMatrixElementV1(
            matrix, matrix_coordinate[0], matrix_coordinate[1]);
        samples.End(sam::benchmark::ComputeProbeRegion::kPersistentOwnership, ownership_begin);
        sam::benchmark::ScopedSampledComputeProbeRegion grouping_probe(
            samples, sam::benchmark::ComputeProbeRegion::kPersistentRouteGrouping);
        const std::size_t source_offset =
            sam::local::CheckedAdd({tile.local_payload_offset, element});
        PersistentMatrixRoute scalar{source_rank,
                                     destination.owner_rank,
                                     tile_ordinal,
                                     source_offset,
                                     destination.local_offset,
                                     ContiguousColumnSpan(mapper, matrix, tile,
                                                          element, matrix_coordinate[1], natural,
                                                          source.global_shape().extents(), matrix_coordinate[0])};
        element += scalar.element_count;
        if (current.has_value() &&
            current->destination_rank == scalar.destination_rank &&
            current->source_tile_ordinal == scalar.source_tile_ordinal &&
            sam::local::CheckedAdd(
                {current->source_offset, current->element_count}) ==
                scalar.source_offset &&
            sam::local::CheckedAdd(
                {current->destination_offset, current->element_count}) ==
                scalar.destination_offset) {
          current->element_count = sam::local::CheckedAdd(
              {current->element_count, scalar.element_count});
        } else {
          if (current.has_value()) callback(*current);
          current = scalar;
        }
      }
      if (current.has_value()) callback(*current);
    }
  }
}

void AddOutbound(PersistentMatrixPeerSummary *summary,
                 const PersistentMatrixRoute &route,
                 std::size_t maximum_message_elements) {
  summary->outbound_route_count =
      sam::local::CheckedAdd({summary->outbound_route_count, 1});
  summary->outbound_frame_count = sam::local::CheckedAdd(
      {summary->outbound_frame_count,
       PersistentMatrixRouteFrameCount(route, maximum_message_elements)});
  summary->outbound_element_count = sam::local::CheckedAdd(
      {summary->outbound_element_count, route.element_count});
  summary->outbound_byte_count = sam::local::CheckedMultiply(
      {summary->outbound_element_count, sizeof(sam::Complex)});
}

void AddInbound(PersistentMatrixPeerSummary *summary,
                const PersistentMatrixRoute &route,
                std::size_t maximum_message_elements) {
  summary->inbound_route_count =
      sam::local::CheckedAdd({summary->inbound_route_count, 1});
  summary->inbound_frame_count = sam::local::CheckedAdd(
      {summary->inbound_frame_count,
       PersistentMatrixRouteFrameCount(route, maximum_message_elements)});
  summary->inbound_element_count = sam::local::CheckedAdd(
      {summary->inbound_element_count, route.element_count});
  summary->inbound_byte_count = sam::local::CheckedMultiply(
      {summary->inbound_element_count, sizeof(sam::Complex)});
}

std::uint64_t CommonFingerprint(
    const PersistentTensorLayoutV1 &source, const MatrixViewPlanV1 &view,
    const PersistentRedistributionOperationInput &operation,
    const PersistentRedistributionLimits &limits) noexcept {
  std::uint64_t hash = kOffset;
  HashText("persistent-matrix-redistribution-plan-v1", &hash);
  HashWord(source.fingerprint(), &hash);
  HashWord(source.identity().fingerprint(), &hash);
  HashWord(view.fingerprint(), &hash);
  HashWord(operation.process_group_fingerprint, &hash);
  HashWord(operation.event_id, &hash);
  HashWord(operation.base_phase_ordinal, &hash);
  HashWord(limits.process_group_size, &hash);
  HashWord(limits.maximum_message_elements, &hash);
  HashWord(limits.maximum_route_metadata_bytes, &hash);
  HashWord(limits.maximum_round_count, &hash);
  HashText("canonical-source-rank-tile-row-major/coalesce-contiguous/tid-src",
           &hash);
  if (limits.packed_peer_frames) HashText("peer-stream-packed-v1", &hash);
  return Nonzero(hash);
}

std::uint64_t ScheduleFingerprint(
    std::uint64_t common, PersistentRedistributionDirection direction,
    std::size_t base, const PersistentRedistributionLimits &limits,
    const PersistentRedistributionOperationInput &op) noexcept {
  std::uint64_t hash = kOffset;
  HashText("persistent-redistribution-schedule-v1", &hash);
  HashWord(common, &hash);
  HashWord(static_cast<std::uint64_t>(direction), &hash);
  HashWord(op.process_group_fingerprint, &hash);
  HashWord(op.event_id, &hash);
  HashWord(base, &hash);
  HashWord(limits.process_group_size, &hash);
  HashWord(PhaseCount(limits.process_group_size), &hash);
  HashWord(limits.maximum_message_elements, &hash);
  HashWord(limits.maximum_round_count, &hash);
  HashText("round-robin-max/pair-semantic-repeat-v1", &hash);
  return Nonzero(hash);
}

std::uint64_t ProviderFingerprint(
    std::uint64_t common, const PersistentTensorLayoutV1 &source,
    const MatrixViewPlanV1 &view,
    PersistentRedistributionDirection direction, std::uint64_t schedule,
    std::size_t base, const PersistentRedistributionLimits &limits,
    const PersistentRedistributionOperationInput &op,
    std::uint64_t successor_generation) noexcept {
  std::uint64_t hash = kOffset;
  HashText("persistent-redistribution-provider-v1", &hash);
  HashWord(common, &hash);
  HashWord(static_cast<std::uint64_t>(direction), &hash);
  HashWord(source.fingerprint(), &hash);
  HashWord(source.identity().fingerprint(), &hash);
  HashWord(view.fingerprint(), &hash);
  HashWord(view.forward_mapping_fingerprint(), &hash);
  HashWord(view.inverse_mapping_fingerprint(), &hash);
  HashWord(op.process_group_fingerprint, &hash);
  HashWord(limits.process_group_size, &hash);
  HashWord(schedule, &hash);
  HashWord(op.event_id, &hash);
  HashWord(source.identity().generation(), &hash);
  HashWord(base, &hash);
  HashWord(PhaseCount(limits.process_group_size), &hash);
  HashWord(limits.maximum_message_elements, &hash);
  HashWord(limits.maximum_round_count, &hash);
  HashWord(successor_generation, &hash);
  HashText("canonical-route-coalesce-frame-v1", &hash);
  HashText("identity-source-offset/separate-destination-write-v1", &hash);
  return Nonzero(hash);
}

}  // namespace

namespace detail {

struct PersistentMatrixRedistributionStorage {
  std::shared_ptr<const PersistentMatrixRedistributionStorage> matrix_source;
  PersistentTensorLayoutV1 source;
  MatrixViewPlanV1 view;
  PreparedMatrixCoordinateMapperV1 coordinate_mapper;
  bool natural_linear_order;
  BlockCyclicMatrixLayoutV1 matrix;
  PersistentRedistributionOperationInput operation;
  PersistentRedistributionLimits limits;
  std::vector<PersistentMatrixPeerSummary> forward;
  std::vector<PersistentMatrixPeerSummary> inverse;
  std::optional<sam::local::MemoryReservation> metadata_lease;
  DistributedFailureRecord status;
  std::size_t charged_metadata_bytes;
  std::size_t execution_workspace_bytes;
  std::size_t native_window_storage_bytes;
  std::array<std::size_t, 4> forward_totals;
  std::array<std::size_t, 4> inverse_totals;
  std::uint64_t common_fingerprint;
  std::uint64_t local_fingerprint;
  std::uint64_t forward_provider_fingerprint;
  std::uint64_t inverse_provider_fingerprint;
  std::uint64_t forward_schedule_fingerprint;
  std::uint64_t inverse_schedule_fingerprint;

  PersistentMatrixRedistributionStorage(
      const PersistentTensorLayoutV1 &source_in,
      const MatrixViewPlanV1 &view_in, BlockCyclicMatrixLayoutV1 matrix_in,
      PersistentRedistributionOperationInput operation_in,
      PersistentRedistributionLimits limits_in,
      std::vector<PersistentMatrixPeerSummary> forward_in,
      std::vector<PersistentMatrixPeerSummary> inverse_in,
      std::optional<sam::local::MemoryReservation> lease_in,
      DistributedFailureRecord status_in, std::size_t charged_in,
      std::size_t execution_workspace_in, std::size_t native_window_storage_in,
      std::array<std::size_t, 4> forward_totals_in,
      std::array<std::size_t, 4> inverse_totals_in,
      std::uint64_t common_in, std::uint64_t local_in,
      std::uint64_t forward_provider_in,
      std::uint64_t inverse_provider_in,
      std::uint64_t forward_schedule_in,
      std::uint64_t inverse_schedule_in)
      : source(source_in),
        view(view_in),
        coordinate_mapper(view_in),
        natural_linear_order(NaturalLinearOrder(view_in)),
        matrix(std::move(matrix_in)),
        operation(operation_in),
        limits(std::move(limits_in)),
        forward(std::move(forward_in)),
        inverse(std::move(inverse_in)),
        metadata_lease(std::move(lease_in)),
        status(status_in),
        charged_metadata_bytes(charged_in),
        execution_workspace_bytes(execution_workspace_in),
        native_window_storage_bytes(native_window_storage_in),
        forward_totals(forward_totals_in),
        inverse_totals(inverse_totals_in),
        common_fingerprint(common_in),
        local_fingerprint(local_in),
        forward_provider_fingerprint(forward_provider_in),
        inverse_provider_fingerprint(inverse_provider_in),
        forward_schedule_fingerprint(forward_schedule_in),
        inverse_schedule_fingerprint(inverse_schedule_in) {}
};

class PersistentMatrixInverseOwnershipAccess final {
 public:
  static bool SharesPlanStorage(
      const PersistentDistributedMatrix &matrix,
      const PersistentMatrixRedistributionPlan &plan) noexcept {
    return matrix.plan_.storage_.get() == plan.storage_.get();
  }

  static bool UsesLedger(
      const PersistentDistributedMatrix &matrix,
      const std::shared_ptr<sam::local::MemoryLedger> &ledger) noexcept {
    return matrix.resident_ledger_.get() == ledger.get();
  }

  static LeasedBuffer<sam::Complex> *MutablePayload(
      PersistentDistributedMatrix *matrix) noexcept {
    return matrix == nullptr ? nullptr : &matrix->local_payload_;
  }

  static LeasedBuffer<sam::Complex> TakePayload(
      PersistentDistributedMatrix *matrix) {
    if (matrix == nullptr || matrix->resident_ledger_ == nullptr ||
        matrix->local_payload_.memory_kind() !=
            sam::local::MemoryKind::kResident) {
      throw sam::local::LocalInputError(
          "cannot consume an invalid persistent matrix payload");
    }
    matrix->local_payload_digest_ = BitwiseComplexDigest(nullptr, 0);
    return std::move(matrix->local_payload_);
  }
};

}  // namespace detail

namespace {

const std::vector<PersistentMatrixPeerSummary> &Summaries(
    const detail::PersistentMatrixRedistributionStorage &storage,
    PersistentRedistributionDirection direction) {
  return direction == PersistentRedistributionDirection::kTensorToMatrix
             ? storage.forward
             : storage.inverse;
}

bool CheckedRange(std::size_t offset, std::size_t count,
                  std::size_t capacity) noexcept {
  return offset <= capacity && count <= capacity - offset;
}

bool PayloadFinite(const sam::Complex *payload, std::size_t count) noexcept {
  if (count != 0 && payload == nullptr) return false;
  for (std::size_t index = 0; index < count; ++index) {
    if (!std::isfinite(payload[index].real()) ||
        !std::isfinite(payload[index].imag())) {
      return false;
    }
  }
  return true;
}

bool CheckedAccumulate(std::size_t value, std::size_t *total) noexcept {
  if (value > std::numeric_limits<std::size_t>::max() - *total) return false;
  *total += value;
  return true;
}

class PairFrameCursorState final {
 public:
  PairFrameCursorState(PersistentMatrixRouteCursor cursor,
                       std::size_t maximum_message_elements,
                       std::size_t expected_frames)
      : cursor_(std::move(cursor)),
        maximum_message_elements_(maximum_message_elements),
        expected_frames_(expected_frames) {}

  bool ValidateAndReset() noexcept {
    cursor_.Reset();
    std::size_t frames = 0;
    PersistentMatrixRoute route{};
    for (;;) {
      const auto state = cursor_.Next(&route);
      if (state == PersistentMatrixRouteCursorState::kEnd) break;
      if (state != PersistentMatrixRouteCursorState::kRoute) return false;
      try {
        if (!CheckedAccumulate(PersistentMatrixRouteFrameCount(
                                   route, maximum_message_elements_),
                               &frames)) {
          return false;
        }
      } catch (...) {
        return false;
      }
    }
    ResetTraversal();
    return frames == expected_frames_;
  }

  bool FrameAt(std::size_t repeat, PersistentMatrixRoute *frame,
               bool *present, std::size_t *element_prefix) noexcept {
    if (frame == nullptr || present == nullptr || element_prefix == nullptr ||
        invariant_failure_) {
      invariant_failure_ = true;
      return false;
    }
    if (repeat >= expected_frames_) {
      *present = false;
      *element_prefix = 0;
      return true;
    }
    if (cache_valid_ && cache_repeat_ == repeat) {
      *frame = cache_;
      *present = true;
      *element_prefix = cache_element_prefix_;
      return true;
    }
    if (repeat < next_repeat_) ResetTraversal();
    while (next_repeat_ <= repeat) {
      if (!route_valid_ || within_route_ >= route_frame_count_) {
        const auto state = cursor_.Next(&route_);
        if (state != PersistentMatrixRouteCursorState::kRoute) {
          invariant_failure_ = true;
          return false;
        }
        try {
          route_frame_count_ = PersistentMatrixRouteFrameCount(
              route_, maximum_message_elements_);
        } catch (...) {
          invariant_failure_ = true;
          return false;
        }
        within_route_ = 0;
        route_valid_ = true;
      }
      try {
        cache_ = PersistentMatrixRouteFrameAt(
            route_, maximum_message_elements_, within_route_);
      } catch (...) {
        invariant_failure_ = true;
        return false;
      }
      cache_element_prefix_ = next_element_prefix_;
      if (!CheckedAccumulate(cache_.element_count, &next_element_prefix_)) {
        invariant_failure_ = true;
        return false;
      }
      cache_repeat_ = next_repeat_;
      cache_valid_ = true;
      ++within_route_;
      ++next_repeat_;
    }
    *frame = cache_;
    *present = true;
    *element_prefix = cache_element_prefix_;
    return true;
  }

  bool invariant_failure() const noexcept { return invariant_failure_; }

 private:
  void ResetTraversal() noexcept {
    cursor_.Reset();
    route_valid_ = false;
    route_frame_count_ = 0;
    within_route_ = 0;
    next_repeat_ = 0;
    next_element_prefix_ = 0;
    cache_valid_ = false;
  }

  PersistentMatrixRouteCursor cursor_;
  std::size_t maximum_message_elements_;
  std::size_t expected_frames_;
  PersistentMatrixRoute route_{};
  std::size_t route_frame_count_ = 0;
  std::size_t within_route_ = 0;
  std::size_t next_repeat_ = 0;
  std::size_t next_element_prefix_ = 0;
  bool route_valid_ = false;
  bool cache_valid_ = false;
  std::size_t cache_repeat_ = 0;
  std::size_t cache_element_prefix_ = 0;
  PersistentMatrixRoute cache_{};
  bool invariant_failure_ = false;
};

struct PendingInboundDigest {
  sam::Complex *payload = nullptr;
  std::size_t count = 0;
  std::size_t repeat = 0;
  std::uint64_t unwritten_sentinel = 0;
  bool active = false;
};

struct CommittedInboundAccounting {
  std::size_t next_repeat = 0;
  std::size_t elements = 0;
};

class RedistributionProvider final : public FixedTranscriptFrameProvider {
  mutable sam::benchmark::ComputeProbeSampleBatch frame_samples_;
 public:
  RedistributionProvider(
      PersistentMatrixRedistributionPlan plan,
      PersistentRedistributionDirection direction,
      const std::vector<sam::Complex> *read,
      LeasedBuffer<sam::Complex> *write,
      const CollectiveTranscriptIntentV1 &intent,
      std::uint64_t successor_generation,
      std::size_t self_inbound_elements,
      const std::vector<sam::Complex> *staged_remote_outbound = nullptr,
      std::vector<std::size_t> staged_peer_bases = {})
      : plan_(std::move(plan)),
        direction_(direction),
        read_(read),
        write_(write),
        staged_remote_outbound_(staged_remote_outbound),
        staged_peer_bases_(std::move(staged_peer_bases)),
        intent_fingerprint_(intent.fingerprint()),
        protocol_fingerprint_(intent.protocol_fingerprint()),
        common_fingerprint_(plan_.common_fingerprint()),
        local_fingerprint_(plan_.local_fingerprint()),
        source_generation_(plan_.source_generation()),
        successor_generation_(successor_generation),
        read_capacity_(read == nullptr ? 0 : read->size()),
        write_capacity_(write == nullptr ? 0 : write->size()),
        window_width_(plan_.limits().maximum_inflight_frames),
        sender_digests_(plan_.limits().process_group_size * window_width_, 0),
        pending_inbound_(plan_.limits().process_group_size * window_width_),
        committed_inbound_(plan_.limits().process_group_size),
        self_inbound_elements_(self_inbound_elements) {
    const std::size_t size = plan_.limits().process_group_size;
    if (plan_.limits().packed_peer_frames) {
      packed_outbound_states_.reserve(size);
      packed_inbound_states_.reserve(size);
      outbound_buffer_.resize(plan_.limits().maximum_message_elements);
      inbound_buffer_.resize(plan_.limits().maximum_message_elements);
      if (window_width_ != 1) initialization_ok_ = false;
    } else {
      outbound_states_.reserve(size);
      inbound_states_.reserve(size);
    }
    const std::size_t local = plan_.operation().logical_rank;
    for (std::size_t peer = 0; peer < size; ++peer) {
      const auto &summary = plan_.peer_summary(direction_, peer);
      const std::size_t outbound_expected =
          peer == local ? 0 : summary.outbound_frame_count;
      const std::size_t inbound_expected =
          peer == local ? 0 : summary.inbound_frame_count;
      const std::size_t outbound_source =
          direction_ == PersistentRedistributionDirection::kTensorToMatrix
              ? local
              : peer;
      const std::size_t outbound_destination =
          direction_ == PersistentRedistributionDirection::kTensorToMatrix
              ? peer
              : local;
      const std::size_t inbound_source =
          direction_ == PersistentRedistributionDirection::kTensorToMatrix
              ? peer
              : local;
      const std::size_t inbound_destination =
          direction_ == PersistentRedistributionDirection::kTensorToMatrix
              ? local
              : peer;
      if (plan_.limits().packed_peer_frames) {
        packed_outbound_states_.emplace_back(
            BuildPersistentMatrixRouteCursor(plan_, outbound_source,
                                             outbound_destination),
            peer == local ? 0 : summary.outbound_element_count);
        packed_inbound_states_.emplace_back(
            BuildPersistentMatrixRouteCursor(plan_, inbound_source,
                                             inbound_destination),
            peer == local ? 0 : summary.inbound_element_count);
        if (peer != local &&
            (!packed_outbound_states_.back().ValidateAndReset() ||
             !packed_inbound_states_.back().ValidateAndReset()))
          initialization_ok_ = false;
      } else {
        outbound_states_.emplace_back(
            BuildPersistentMatrixRouteCursor(plan_, outbound_source,
                                             outbound_destination),
            plan_.limits().maximum_message_elements, outbound_expected);
        inbound_states_.emplace_back(
            BuildPersistentMatrixRouteCursor(plan_, inbound_source,
                                             inbound_destination),
            plan_.limits().maximum_message_elements, inbound_expected);
        if (peer != local &&
            (!outbound_states_.back().ValidateAndReset() ||
             !inbound_states_.back().ValidateAndReset())) {
          initialization_ok_ = false;
        }
      }
    }
    if (staged_remote_outbound_ != nullptr) {
      if (direction_ != PersistentRedistributionDirection::kMatrixToTensor ||
          staged_peer_bases_.size() != size) {
        initialization_ok_ = false;
      } else {
        std::size_t expected = 0;
        for (std::size_t peer = 0; peer < size; ++peer) {
          if (staged_peer_bases_[peer] != expected) {
            initialization_ok_ = false;
            break;
          }
          if (peer != local &&
              !CheckedAccumulate(
                  plan_.peer_summary(direction_, peer).outbound_element_count,
                  &expected)) {
            initialization_ok_ = false;
            break;
          }
        }
        if (expected != staged_remote_outbound_->size()) {
          initialization_ok_ = false;
        }
      }
    } else if (!staged_peer_bases_.empty()) {
      initialization_ok_ = false;
    }
  }

  std::uint64_t provider_contract_fingerprint() const noexcept override {
    return plan_.provider_contract_fingerprint(direction_);
  }
  std::size_t phase_count() const noexcept override {
    return PhaseCount(plan_.limits().process_group_size);
  }
  bool valid_for(const CollectiveTranscriptIntentV1 &intent,
                  std::size_t logical_rank) const noexcept override {
    const std::size_t expected_read = plan_.local_element_count(direction_);
    const auto opposite =
        direction_ == PersistentRedistributionDirection::kTensorToMatrix
            ? PersistentRedistributionDirection::kMatrixToTensor
            : PersistentRedistributionDirection::kTensorToMatrix;
    const std::size_t expected_write = plan_.local_element_count(opposite);
    const std::uint64_t expected_successor =
        direction_ == PersistentRedistributionDirection::kMatrixToTensor
            ? successor_generation_
            : source_generation_;
    return read_ != nullptr && write_ != nullptr && plan_.ready() &&
           initialization_ok_ &&
           common_fingerprint_ == plan_.common_fingerprint() &&
           local_fingerprint_ == plan_.local_fingerprint() &&
           logical_rank == plan_.operation().logical_rank &&
           intent.fingerprint() == intent_fingerprint_ &&
           intent.process_group_fingerprint() ==
               plan_.operation().process_group_fingerprint &&
           intent.logical_size() == plan_.limits().process_group_size &&
           intent.schedule_fingerprint() ==
               plan_.schedule_fingerprint(direction_) &&
           intent.provider_contract_fingerprint() ==
               provider_contract_fingerprint() &&
           intent.event_id() == plan_.operation().event_id &&
            intent.state_generation() == source_generation_ &&
           intent.base_phase_ordinal() ==
               plan_.base_phase_ordinal(direction_) &&
           intent.symmetric_phase_count() ==
               PhaseCount(plan_.limits().process_group_size) &&
           intent.maximum_frame_elements() ==
               plan_.limits().maximum_message_elements &&
           intent.maximum_rounds() == plan_.limits().maximum_round_count &&
           intent.maximum_inflight_frames() ==
               plan_.limits().maximum_inflight_frames &&
            expected_successor == successor_generation_ &&
            read_capacity_ == read_->size() &&
            write_capacity_ == write_->size() &&
            read_capacity_ == expected_read && write_capacity_ == expected_write;
  }
  std::size_t local_phase_repeat_count(
      std::size_t phase) const noexcept override {
    const auto peer = RoundRobinPeer(plan_.limits().process_group_size, phase,
                                     plan_.operation().logical_rank);
    if (!peer.has_value()) return 0;
    const auto &summary = plan_.peer_summary(direction_, *peer);
    return std::max(summary.outbound_frame_count,
                    summary.inbound_frame_count);
  }
  FixedTranscriptRoundFrameView frame(
      std::size_t phase, std::size_t repeat,
      std::size_t peer_logical_rank) const noexcept override {
    sam::benchmark::ScopedSampledComputeProbeRegion frame_probe(
        frame_samples_, sam::benchmark::ComputeProbeRegion::kPersistentFrameTraversalDigest);
    if (plan_.limits().packed_peer_frames)
      return PackedFrame(phase, repeat, peer_logical_rank);
    FixedTranscriptRoundFrameView result;
    const auto expected = RoundRobinPeer(plan_.limits().process_group_size,
                                         phase,
                                         plan_.operation().logical_rank);
    if (!expected.has_value() || *expected != peer_logical_rank) return result;
    const std::size_t local = plan_.operation().logical_rank;
    PersistentMatrixRoute outbound{};
    PersistentMatrixRoute inbound{};
    bool has_outbound = false;
    bool has_inbound = false;
    std::size_t outbound_element_prefix = 0;
    std::size_t inbound_element_prefix = 0;
    const std::size_t pending_index = PendingIndex(peer_logical_rank, repeat);
    if (!ResolvePending(pending_index, repeat)) return result;
    if (!outbound_states_[peer_logical_rank].FrameAt(
            repeat, &outbound, &has_outbound, &outbound_element_prefix) ||
        !inbound_states_[peer_logical_rank].FrameAt(
            repeat, &inbound, &has_inbound, &inbound_element_prefix)) {
      terminal_code_ = DistributedFailureCode::kProtocolMismatch;
      return result;
    }
    if (has_outbound) {
      const std::size_t offset =
          direction_ == PersistentRedistributionDirection::kTensorToMatrix
              ? outbound.source_offset
              : outbound.destination_offset;
      const TransferIdentity identity{
          local, peer_logical_rank, repeat, offset, outbound.element_count};
      if (!CheckedRange(offset, outbound.element_count, read_capacity_)) {
        terminal_code_ = DistributedFailureCode::kProtocolMismatch;
        return {};
      }
      const sam::Complex *payload = read_->data() + offset;
      if (staged_remote_outbound_ != nullptr) {
        const std::size_t staged_offset = staged_peer_bases_[peer_logical_rank] +
                                          outbound_element_prefix;
        if (!CheckedRange(staged_offset, outbound.element_count,
                          staged_remote_outbound_->size())) {
          terminal_code_ = DistributedFailureCode::kProtocolMismatch;
          return {};
        }
        payload = staged_remote_outbound_->data() + staged_offset;
      }
      result.outbound = OutboundTransferFrameView{
          identity, payload,
          BitwiseComplexDigest(payload, outbound.element_count)};
    }
    if (has_inbound) {
      const std::size_t identity_offset =
          direction_ == PersistentRedistributionDirection::kTensorToMatrix
              ? inbound.source_offset
              : inbound.destination_offset;
      const std::size_t write_offset =
          direction_ == PersistentRedistributionDirection::kTensorToMatrix
              ? inbound.destination_offset
              : inbound.source_offset;
      if (!CheckedRange(write_offset, inbound.element_count, write_capacity_)) {
        terminal_code_ = DistributedFailureCode::kProtocolMismatch;
        return {};
      }
      auto &pending = pending_inbound_[pending_index];
      const auto &committed = committed_inbound_[peer_logical_rank];
      if (!pending.active && repeat >= committed.next_repeat) {
        const auto before = BitwiseComplexDigest(
            write_->data() + write_offset, inbound.element_count);
        sender_digests_[pending_index] = ~before;
        pending_inbound_[pending_index] =
            {write_->data() + write_offset, inbound.element_count, repeat,
             sender_digests_[pending_index], true};
      }
      result.inbound = InboundTransferFrameView{
          {peer_logical_rank, local, repeat, identity_offset,
           inbound.element_count},
          write_->data() + write_offset,
          &sender_digests_[pending_index]};
    }
    return result;
  }

  DistributedFailureCode ValidateTerminal(
      const PreparedFixedTranscriptBatchResult &prepared) const noexcept {
    if (terminal_code_ != DistributedFailureCode::kNone) return terminal_code_;
    for (std::size_t peer = 0; peer < committed_inbound_.size(); ++peer) {
      for (std::size_t step = 0; step < window_width_; ++step) {
        const auto expected = committed_inbound_[peer].next_repeat;
        std::optional<std::size_t> pending_index;
        for (std::size_t slot = 0; slot < window_width_; ++slot) {
          const auto index = peer * window_width_ + slot;
          if (pending_inbound_[index].active &&
              pending_inbound_[index].repeat == expected) {
            pending_index = index;
            break;
          }
        }
        if (!pending_index.has_value()) break;
        if (!ResolvePending(*pending_index,
                            std::numeric_limits<std::size_t>::max())) {
          return terminal_code_;
        }
      }
      for (std::size_t slot = 0; slot < window_width_; ++slot) {
        if (!pending_inbound_[peer * window_width_ + slot].active) continue;
        if (terminal_code_ == DistributedFailureCode::kNone) {
          terminal_code_ = DistributedFailureCode::kProtocolMismatch;
        }
        return terminal_code_;
      }
    }
    std::size_t expected_outbound_frames = 0;
    std::size_t expected_inbound_frames = 0;
    std::size_t expected_outbound_elements = 0;
    std::size_t expected_inbound_elements = 0;
    const std::size_t local = plan_.operation().logical_rank;
    for (std::size_t peer = 0; peer < plan_.limits().process_group_size;
         ++peer) {
      if (peer == local) continue;
      const auto &summary = plan_.peer_summary(direction_, peer);
      if (!CheckedAccumulate(summary.outbound_frame_count,
                             &expected_outbound_frames) ||
          !CheckedAccumulate(summary.inbound_frame_count,
                             &expected_inbound_frames) ||
          !CheckedAccumulate(summary.outbound_element_count,
                             &expected_outbound_elements) ||
          !CheckedAccumulate(summary.inbound_element_count,
                             &expected_inbound_elements)) {
        return DistributedFailureCode::kResource;
      }
      const bool cursor_failure = plan_.limits().packed_peer_frames
          ? (packed_outbound_states_[peer].invariant_failure() ||
             packed_inbound_states_[peer].invariant_failure())
          : (outbound_states_[peer].invariant_failure() ||
             inbound_states_[peer].invariant_failure());
      if (cursor_failure ||
          committed_inbound_[peer].next_repeat !=
              summary.inbound_frame_count ||
          committed_inbound_[peer].elements !=
              summary.inbound_element_count) {
        return DistributedFailureCode::kProtocolMismatch;
      }
    }
    std::size_t expected_scheduled_rounds = 0;
    if (!prepared.transcript.has_value() ||
        prepared.transcript->intent_fingerprint() != protocol_fingerprint_) {
      return DistributedFailureCode::kProtocolMismatch;
    }
    std::size_t expected_round_prefix = 0;
    for (std::size_t index = 0;
         index < prepared.transcript->nonempty_phase_count(); ++index) {
      if (prepared.transcript->phase_ordinal(index) >=
              PhaseCount(plan_.limits().process_group_size) ||
          prepared.transcript->phase_repeat_count(index) == 0 ||
          prepared.transcript->local_phase_repeat_count(
              prepared.transcript->phase_ordinal(index)) !=
              local_phase_repeat_count(prepared.transcript->phase_ordinal(index)) ||
          prepared.transcript->round_prefix(index) != expected_round_prefix ||
          !CheckedAccumulate(prepared.transcript->phase_repeat_count(index),
                             &expected_round_prefix)) {
        return DistributedFailureCode::kProtocolMismatch;
      }
      const auto peer = RoundRobinPeer(
          plan_.limits().process_group_size,
          prepared.transcript->phase_ordinal(index), local);
      if (peer.has_value() &&
          !CheckedAccumulate(prepared.transcript->local_phase_repeat_count(
                                 prepared.transcript->phase_ordinal(index)),
                             &expected_scheduled_rounds)) {
        return DistributedFailureCode::kResource;
      }
    }
    if (expected_round_prefix != prepared.transcript->total_rounds()) {
      return DistributedFailureCode::kProtocolMismatch;
    }
    std::size_t expected_outbound_bytes = 0;
    std::size_t expected_inbound_bytes = 0;
    if (expected_outbound_elements >
            std::numeric_limits<std::size_t>::max() / sizeof(sam::Complex) ||
        expected_inbound_elements >
            std::numeric_limits<std::size_t>::max() / sizeof(sam::Complex)) {
      return DistributedFailureCode::kResource;
    }
    expected_outbound_bytes = expected_outbound_elements * sizeof(sam::Complex);
    expected_inbound_bytes = expected_inbound_elements * sizeof(sam::Complex);
    const auto &statistics = prepared.statistics;
    if (statistics.header_exchanges != statistics.scheduled_pair_rounds ||
        statistics.decision_exchanges != statistics.scheduled_pair_rounds ||
        statistics.scheduled_pair_rounds != expected_scheduled_rounds ||
        statistics.outbound_payload_frames != expected_outbound_frames ||
        statistics.inbound_payload_frames != expected_inbound_frames ||
        statistics.outbound_payload_elements != expected_outbound_elements ||
        statistics.inbound_payload_elements != expected_inbound_elements ||
        statistics.outbound_payload_bytes != expected_outbound_bytes ||
        statistics.inbound_payload_bytes != expected_inbound_bytes ||
        self_inbound_elements_ > write_capacity_ ||
        expected_inbound_elements !=
            write_capacity_ - self_inbound_elements_) {
      return DistributedFailureCode::kProtocolMismatch;
    }
    if (!PayloadFinite(write_->data(), write_capacity_)) {
      return DistributedFailureCode::kNonFinite;
    }
    final_digest_ = BitwiseComplexDigest(write_->data(), write_capacity_);
    terminal_valid_ = true;
    return DistributedFailureCode::kNone;
  }

  bool terminal_valid() const noexcept { return terminal_valid_; }
  std::uint64_t final_digest() const noexcept { return final_digest_; }

 private:
  // W1 completes its payload before requesting another frame. Shared buffers
  // are therefore bounded by two frames, independent of the tensor and peers.
  FixedTranscriptRoundFrameView PackedFrame(
      std::size_t phase, std::size_t repeat, std::size_t peer) const noexcept {
    FixedTranscriptRoundFrameView result;
    const auto expected = RoundRobinPeer(plan_.limits().process_group_size,
                                         phase, plan_.operation().logical_rank);
    if (!expected || *expected != peer ||
        terminal_code_ != DistributedFailureCode::kNone) return result;
    if (active_packed_peer_ && *active_packed_peer_ != peer) {
      const auto old = *active_packed_peer_;
      // An unwritten dry-run callback may be discarded; a completed receive
      // must be authenticated and scattered before another peer reuses storage.
      const auto next = pending_inbound_[old].repeat == 0 ? 1 : 0;
      if (!ResolvePending(old, next)) return result;
    }
    active_packed_peer_ = peer;
    if (!ResolvePending(peer, repeat)) return result;
    const auto capacity = plan_.limits().maximum_message_elements;
    if (repeat > std::numeric_limits<std::size_t>::max() / capacity) {
      terminal_code_ = DistributedFailureCode::kProtocolMismatch;
      return result;
    }
    const auto prefix = repeat * capacity;
    const auto &summary = plan_.peer_summary(direction_, peer);
    const auto count = [prefix, capacity](std::size_t total) {
      return prefix < total ? std::min(capacity, total - prefix) : 0;
    };
    const auto outbound_count = count(summary.outbound_element_count);
    const auto inbound_count = count(summary.inbound_element_count);
    const auto local = plan_.operation().logical_rank;
    if (outbound_count != 0) {
      const sam::Complex *payload = outbound_buffer_.data();
      if (staged_remote_outbound_ != nullptr) {
        const auto base = staged_peer_bases_[peer];
        if (base > staged_remote_outbound_->size() ||
            !CheckedRange(prefix, outbound_count,
                          staged_remote_outbound_->size() - base)) {
          terminal_code_ = DistributedFailureCode::kProtocolMismatch;
          return {};
        }
        payload = staged_remote_outbound_->data() + base + prefix;
      } else if (!packed_outbound_states_[peer].Visit(
          prefix, outbound_count,
          [&](const PersistentMatrixRoute &piece, std::size_t frame_offset) {
            const auto offset =
                direction_ == PersistentRedistributionDirection::kTensorToMatrix
                    ? piece.source_offset : piece.destination_offset;
            if (!CheckedRange(offset, piece.element_count, read_capacity_) ||
                !CheckedRange(frame_offset, piece.element_count,
                              outbound_buffer_.size())) return false;
            std::memcpy(outbound_buffer_.data() + frame_offset,
                        read_->data() + offset,
                        piece.element_count * sizeof(sam::Complex));
            return true;
          })) {
        terminal_code_ = DistributedFailureCode::kProtocolMismatch;
        return {};
      }
      result.outbound = OutboundTransferFrameView{
          {local, peer, repeat, prefix, outbound_count}, payload,
          BitwiseComplexDigest(payload, outbound_count)};
    }
    if (inbound_count != 0) {
      auto &pending = pending_inbound_[peer];
      if (!pending.active && repeat >= committed_inbound_[peer].next_repeat) {
        sender_digests_[peer] =
            ~BitwiseComplexDigest(inbound_buffer_.data(), inbound_count);
        pending = {inbound_buffer_.data(), inbound_count, repeat,
                   sender_digests_[peer], true};
      }
      result.inbound = InboundTransferFrameView{
          {peer, local, repeat, prefix, inbound_count}, inbound_buffer_.data(),
          &sender_digests_[peer]};
    }
    return result;
  }

  std::size_t PendingIndex(const std::size_t peer,
                           const std::size_t repeat) const noexcept {
    return peer * window_width_ + repeat % window_width_;
  }

  bool ResolvePending(std::size_t pending_index,
                      std::size_t requested_repeat) const
      noexcept {
    auto &pending = pending_inbound_[pending_index];
    if (!pending.active) return true;
    const auto actual = BitwiseComplexDigest(pending.payload, pending.count);
    const auto supplied = sender_digests_[pending_index];
    if (supplied == pending.unwritten_sentinel && actual != supplied) {
      if (requested_repeat == std::numeric_limits<std::size_t>::max()) {
        terminal_code_ = DistributedFailureCode::kProtocolMismatch;
        return false;
      }
      if (requested_repeat != pending.repeat) pending.active = false;
      return true;
    }
    if (!PayloadFinite(pending.payload, pending.count)) {
      terminal_code_ = DistributedFailureCode::kNonFinite;
      return false;
    }
    if (supplied != actual) {
      terminal_code_ = DistributedFailureCode::kProtocolMismatch;
      return false;
    }
    const std::size_t peer = pending_index / window_width_;
    auto &committed = committed_inbound_[peer];
    if (pending.repeat != committed.next_repeat ||
        committed.next_repeat == std::numeric_limits<std::size_t>::max()) {
      terminal_code_ = DistributedFailureCode::kProtocolMismatch;
      return false;
    }
    if (plan_.limits().packed_peer_frames) {
      const auto capacity = plan_.limits().maximum_message_elements;
      if (pending.repeat > std::numeric_limits<std::size_t>::max() / capacity ||
          !packed_inbound_states_[peer].Visit(
              pending.repeat * capacity, pending.count,
              [&](const PersistentMatrixRoute &piece, std::size_t frame_offset) {
                const auto offset = direction_ ==
                        PersistentRedistributionDirection::kTensorToMatrix
                    ? piece.destination_offset : piece.source_offset;
                if (!CheckedRange(offset, piece.element_count, write_capacity_) ||
                    !CheckedRange(frame_offset, piece.element_count,
                                  pending.count)) return false;
                std::memcpy(write_->data() + offset,
                            pending.payload + frame_offset,
                            piece.element_count * sizeof(sam::Complex));
                return true;
              })) {
        terminal_code_ = DistributedFailureCode::kProtocolMismatch;
        return false;
      }
    }
    if (!CheckedAccumulate(pending.count, &committed.elements)) {
      terminal_code_ = DistributedFailureCode::kResource;
      return false;
    }
    ++committed.next_repeat;
    pending.active = false;
    return true;
  }

  PersistentMatrixRedistributionPlan plan_;
  PersistentRedistributionDirection direction_;
  const std::vector<sam::Complex> *read_;
  LeasedBuffer<sam::Complex> *write_;
  const std::vector<sam::Complex> *staged_remote_outbound_;
  std::vector<std::size_t> staged_peer_bases_;
  std::uint64_t intent_fingerprint_;
  std::uint64_t protocol_fingerprint_;
  std::uint64_t common_fingerprint_;
  std::uint64_t local_fingerprint_;
  std::uint64_t source_generation_;
  std::uint64_t successor_generation_;
  std::size_t read_capacity_;
  std::size_t write_capacity_;
  std::size_t window_width_;
  mutable std::vector<PairFrameCursorState> outbound_states_;
  mutable std::vector<PairFrameCursorState> inbound_states_;
  mutable std::vector<detail::PersistentMatrixPeerStream> packed_outbound_states_;
  mutable std::vector<detail::PersistentMatrixPeerStream> packed_inbound_states_;
  mutable std::vector<sam::Complex> outbound_buffer_, inbound_buffer_;
  mutable std::optional<std::size_t> active_packed_peer_;
  mutable std::vector<std::uint64_t> sender_digests_;
  mutable std::vector<PendingInboundDigest> pending_inbound_;
  mutable std::vector<CommittedInboundAccounting> committed_inbound_;
  std::size_t self_inbound_elements_;
  bool initialization_ok_ = true;
  mutable DistributedFailureCode terminal_code_ = DistributedFailureCode::kNone;
  mutable bool terminal_valid_ = false;
  mutable std::uint64_t final_digest_ = 0;
};

CollectiveTranscriptIntentV1 BuildIntent(
    const PersistentMatrixRedistributionPlan &plan,
    PersistentRedistributionDirection direction) {
  return BuildCollectiveTranscriptIntentV1(
      {plan.operation().process_group_fingerprint,
       plan.limits().process_group_size,
       plan.schedule_fingerprint(direction),
       plan.provider_contract_fingerprint(direction),
       plan.operation().event_id,
       plan.source_generation(),
       static_cast<std::uint64_t>(plan.base_phase_ordinal(direction)),
       PhaseCount(plan.limits().process_group_size),
        plan.limits().maximum_message_elements,
        plan.limits().maximum_round_count,
        plan.limits().maximum_inflight_frames});
}

bool LocalRoundLimitFits(
    const PersistentMatrixRedistributionPlan &plan,
    PersistentRedistributionDirection direction) noexcept {
  std::size_t total = 0;
  for (std::size_t phase = 0;
       phase < PhaseCount(plan.limits().process_group_size); ++phase) {
    const auto peer = RoundRobinPeer(plan.limits().process_group_size, phase,
                                     plan.operation().logical_rank);
    if (!peer.has_value()) continue;
    const auto &summary = plan.peer_summary(direction, *peer);
    const std::size_t repeat = std::max(summary.outbound_frame_count,
                                        summary.inbound_frame_count);
    if (repeat > plan.limits().maximum_round_count ||
        !CheckedAccumulate(repeat, &total) ||
        total > plan.limits().maximum_round_count) {
      return false;
    }
  }
  return true;
}

class TerminalValidatingTransport final : public CollectiveTransport {
 public:
  TerminalValidatingTransport(CollectiveTransport *transport,
                              const RedistributionProvider *provider) noexcept
      : transport_(transport), provider_(provider) {}

  std::size_t logical_rank() const noexcept override {
    return transport_->logical_rank();
  }
  std::size_t logical_size() const noexcept override {
    return transport_->logical_size();
  }
  std::uint64_t process_group_fingerprint() const noexcept override {
    return transport_->process_group_fingerprint();
  }
  DistributedFailureRecord Agree(
      const CollectiveOperationKey &key,
      const DistributedFailureRecord &status) override {
    return transport_->Agree(key, status);
  }
  void Exchange(
      const CollectiveOperationKey &key,
      const std::optional<OutboundTransferFrameView> &outbound,
      const std::optional<InboundTransferFrameView> &inbound) override {
    transport_->Exchange(key, outbound, inbound);
  }
  FixedMetadataWords ExchangeFixedWords(
      const CollectiveOperationKey &key, const FixedMetadataWords &words,
      std::size_t words_per_rank) override {
    return transport_->ExchangeFixedWords(key, words, words_per_rank);
  }
  FixedTranscriptBatchCapability fixed_transcript_batch_capability()
      const noexcept override {
    return transport_->fixed_transcript_batch_capability();
  }
  std::optional<std::size_t> FixedTranscriptWindowStorageBytes(
      std::size_t elements, std::size_t width) const override {
    return transport_->FixedTranscriptWindowStorageBytes(elements, width);
  }
  std::optional<std::size_t> FixedTranscriptWaveWindowStorageBytes(
      std::size_t elements, std::size_t width) const override {
    return transport_->FixedTranscriptWaveWindowStorageBytes(elements, width);
  }
  PreparedFixedTranscriptBatchResult ExchangePreparedFixedTranscript(
      const CollectiveTranscriptIntentV1 &intent,
      const FixedTranscriptFrameProvider &provider,
      FixedTranscriptBatchWorkspace workspace) override {
    auto result = transport_->ExchangePreparedFixedTranscript(
        intent, provider, std::move(workspace));
    if (result.local_status.ok() && provider_ != nullptr) {
      const auto code = provider_->ValidateTerminal(result);
      if (code != DistributedFailureCode::kNone) {
        result.local_status = BuildDistributedFailure(
            code, logical_rank(), intent.event_id(),
            intent.base_phase_ordinal() + UINT64_C(1));
      }
    } else if (result.local_status.ok()) {
      result.local_status = BuildDistributedFailure(
          DistributedFailureCode::kProtocolMismatch, logical_rank(),
          intent.event_id(), intent.base_phase_ordinal() + UINT64_C(1));
    }
    return result;
  }

 private:
  CollectiveTransport *transport_;
  const RedistributionProvider *provider_;
};

DistributedFailureRecord LocalFailure(
    const PersistentMatrixRedistributionPlan &plan,
    DistributedFailureCode code,
    PersistentRedistributionDirection direction) {
  return BuildDistributedFailure(code, plan.operation().logical_rank,
                                 plan.operation().event_id,
                                 plan.base_phase_ordinal(direction));
}

[[noreturn]] void ThrowFailure(const DistributedFailureRecord &status) {
  switch (status.code()) {
    case DistributedFailureCode::kShape:
    case DistributedFailureCode::kProtocolMismatch:
      throw sam::local::LocalInputError("persistent redistribution failed");
    case DistributedFailureCode::kResource:
      throw sam::local::ResourceLimit("persistent redistribution resource failure");
    case DistributedFailureCode::kNonFinite:
      throw sam::local::NumericalFailure("persistent redistribution nonfinite result");
    case DistributedFailureCode::kBackend:
    case DistributedFailureCode::kTransportFatal:
      throw sam::local::InternalFault("persistent redistribution backend failure");
    case DistributedFailureCode::kNone:
      break;
  }
  throw sam::local::InternalFault("persistent redistribution invalid failure");
}

DistributedFailureCode CopySelfRoutes(
    const PersistentMatrixRedistributionPlan &plan,
    PersistentRedistributionDirection direction,
    const std::vector<sam::Complex> &read,
    LeasedBuffer<sam::Complex> *write,
    std::size_t *copied_elements) noexcept {
  sam::benchmark::ScopedComputeProbeRegion movement_probe(
      sam::benchmark::ComputeProbeRegion::kPersistentLocalMovement);
  if (write == nullptr || copied_elements == nullptr) {
    return DistributedFailureCode::kProtocolMismatch;
  }
  *copied_elements = 0;
  const std::size_t rank = plan.operation().logical_rank;
  try {
    auto cursor = BuildPersistentMatrixRouteCursor(plan, rank, rank);
    PersistentMatrixRoute route{};
    std::size_t planned_routes = 0;
    std::size_t planned_frames = 0;
    std::size_t planned_elements = 0;
    // Both callers write an unpublished candidate. Validate totals during the
    // checked copies; a failed total still prevents payload transfer/publication.
    for (;;) {
      const auto state = cursor.Next(&route);
      if (state == PersistentMatrixRouteCursorState::kEnd) break;
      if (state != PersistentMatrixRouteCursorState::kRoute ||
          route.source_rank != rank || route.destination_rank != rank) {
        return DistributedFailureCode::kProtocolMismatch;
      }
      const std::size_t frame_count = PersistentMatrixRouteFrameCount(
          route, plan.limits().maximum_message_elements);
      if (!CheckedAccumulate(1, &planned_routes) ||
          !CheckedAccumulate(frame_count, &planned_frames) ||
          !CheckedAccumulate(route.element_count, &planned_elements)) {
        return DistributedFailureCode::kProtocolMismatch;
      }
      for (std::size_t ordinal = 0; ordinal < frame_count; ++ordinal) {
        const auto frame = PersistentMatrixRouteFrameAt(
            route, plan.limits().maximum_message_elements, ordinal);
        const std::size_t read_offset =
            direction == PersistentRedistributionDirection::kTensorToMatrix
                ? frame.source_offset
                : frame.destination_offset;
        const std::size_t write_offset =
            direction == PersistentRedistributionDirection::kTensorToMatrix
                ? frame.destination_offset
                : frame.source_offset;
        if (!CheckedRange(read_offset, frame.element_count, read.size()) ||
            !CheckedRange(write_offset, frame.element_count, write->size())) {
          return DistributedFailureCode::kProtocolMismatch;
        }
        const auto *source = read.data() + read_offset;
        auto *destination = write->data() + write_offset;
        if (!PayloadFinite(source, frame.element_count)) {
          return DistributedFailureCode::kNonFinite;
        }
        const auto source_digest =
            BitwiseComplexDigest(source, frame.element_count);
        std::copy_n(source, frame.element_count, destination);
        if (!PayloadFinite(destination, frame.element_count) ||
            source_digest !=
                BitwiseComplexDigest(destination, frame.element_count) ||
            !CheckedAccumulate(frame.element_count, copied_elements)) {
          return DistributedFailureCode::kProtocolMismatch;
        }
      }
    }
    const auto &summary = plan.peer_summary(direction, rank);
    if (planned_routes != summary.outbound_route_count ||
        planned_frames != summary.outbound_frame_count ||
        planned_elements != summary.outbound_element_count) {
      return DistributedFailureCode::kProtocolMismatch;
    }
  } catch (const sam::local::ResourceLimit &) {
    return DistributedFailureCode::kResource;
  } catch (...) {
    return DistributedFailureCode::kProtocolMismatch;
  }
  return DistributedFailureCode::kNone;
}

struct RedistributionMemoryCharges {
  std::size_t metadata_bytes;
  std::size_t execution_workspace_bytes;
};

// Bound both fragment bookkeeping and admitted native/provider bytes.
// A 256-scalar window fills the existing 4 KiB per-peer payload bundle.
constexpr std::size_t kMaximumRedistributionWindow = 256;
constexpr std::size_t kMaximumRedistributionWindowBytes = std::size_t{4} << 20;

std::size_t RedistributionWindowWorkspaceBytes(
    const std::size_t width, const std::size_t process_group_size,
    const std::size_t native_bytes) {
  const auto extra_provider_slots = sam::local::CheckedMultiply(
      {process_group_size, width - 1,
       sizeof(std::uint64_t) + sizeof(PendingInboundDigest)});
  return sam::local::CheckedAdd({extra_provider_slots, native_bytes});
}

bool NativeWindowStorageFits(const PersistentMatrixRedistributionPlan &plan,
                             const CollectiveTransport &transport) noexcept {
  try {
    const auto bytes = transport.FixedTranscriptWindowStorageBytes(
        plan.limits().maximum_message_elements, plan.limits().maximum_inflight_frames);
    if (!bytes) return plan.limits().maximum_inflight_frames == 1 &&
                       plan.native_window_storage_bytes() == 0;
    return *bytes <= plan.native_window_storage_bytes();
  } catch (...) {
    return false;
  }
}

std::size_t ChargedStringCharacters(std::size_t characters) {
  return sam::local::CheckedAdd({characters, std::size_t{1}});
}

RedistributionMemoryCharges ComputeRedistributionMemoryCharges(
    const PersistentTensorLayoutV1 &source, const MatrixViewPlanV1 &view,
    std::size_t process_group_size, std::size_t packed_frame_elements) {
  const std::size_t ranks = source.rank_order().size();
  const std::size_t twice_ranks =
      sam::local::CheckedMultiply({std::size_t{2}, ranks});
  const std::size_t legacy_rank_map_buckets =
      sam::local::CheckedAdd({twice_ranks, std::size_t{1}});
  const std::size_t legacy_rank_map = sam::local::CheckedAdd(
      {sam::local::CheckedMultiply(
           {ranks, 4 * sizeof(std::size_t) + 2 * sizeof(void *)}),
       sam::local::CheckedMultiply(
           {legacy_rank_map_buckets, sizeof(void *)})});

  const std::size_t metadata = sam::local::CheckedAdd(
      {sizeof(detail::PersistentMatrixRedistributionStorage),
       ChargedStringCharacters(source.version().size()),
       ChargedStringCharacters(source.process_group_id().size()),
       ChargedStringCharacters(view.version().size()),
       ChargedStringCharacters(view.process_group_id().size()),
       ChargedStringCharacters(
           std::string_view("block-cyclic-matrix-layout-v1").size()),
       ChargedStringCharacters(view.process_group_id().size()),
       ChargedVectorBytes<std::size_t>(
           source.identity().ordered_physical_sites().size()),
        ChargedVectorBytes<std::size_t>(
            source.identity().local_site_to_physical_bit().size()),
        ChargedVectorBytes<std::size_t>(
            source.global_shape().extents().size()),
        ChargedVectorBytes<std::size_t>(source.rank_order().size()),
        legacy_rank_map,
        ChargedVectorBytes<std::size_t>(
            view.source_tensor_shape().extents().size()),
        ChargedVectorBytes<std::size_t>(
            view.local_site_to_physical_bit().size()),
       ChargedVectorBytes<MatrixIndexComponent>(view.row_components().size()),
       ChargedVectorBytes<MatrixIndexComponent>(
           view.column_components().size()),
       ChargedVectorBytes<std::size_t>(view.rank_order().size()),
       ChargedVectorBytes<std::size_t>(view.rank_order().size()),
       ChargedVectorBytes<std::size_t>(process_group_size),
       ChargedVectorBytes<BlockCyclicMatrixLocalShapeV1>(process_group_size),
       ChargedVectorBytes<PersistentMatrixPeerSummary>(process_group_size),
       ChargedVectorBytes<PersistentMatrixPeerSummary>(process_group_size)});

  const auto cursor_bytes = packed_frame_elements != 0
      ? ChargedVectorBytes<detail::PersistentMatrixPeerStream>(process_group_size)
      : ChargedVectorBytes<PairFrameCursorState>(process_group_size);
  const auto buffer_bytes = packed_frame_elements != 0
      ? ChargedVectorBytes<sam::Complex>(packed_frame_elements) : 0;
  const std::size_t execution = sam::local::CheckedAdd(
      {sizeof(RedistributionProvider), cursor_bytes, cursor_bytes,
       buffer_bytes, buffer_bytes,
       ChargedVectorBytes<std::size_t>(process_group_size),
       ChargedVectorBytes<std::uint64_t>(process_group_size),
       ChargedVectorBytes<PendingInboundDigest>(process_group_size),
       ChargedVectorBytes<CommittedInboundAccounting>(process_group_size),
       FixedTranscriptBatchDynamicStorageBytes(process_group_size),
       5 * 3 * sizeof(void *)});
  return {metadata, execution};
}

std::array<std::size_t, 4> SummaryTotals(
    const std::vector<PersistentMatrixPeerSummary> &summaries) {
  std::array<std::size_t, 4> totals{};
  for (const auto &summary : summaries) {
    totals[0] = sam::local::CheckedAdd(
        {totals[0], summary.outbound_route_count});
    totals[1] = sam::local::CheckedAdd(
        {totals[1], summary.outbound_frame_count});
    totals[2] = sam::local::CheckedAdd(
        {totals[2], summary.outbound_element_count});
    totals[3] = sam::local::CheckedAdd(
        {totals[3], summary.outbound_byte_count});
  }
  return totals;
}

void HashSummary(const PersistentMatrixPeerSummary &summary,
                 std::uint64_t *hash) noexcept {
  HashWord(summary.outbound_route_count, hash);
  HashWord(summary.inbound_route_count, hash);
  HashWord(summary.outbound_frame_count, hash);
  HashWord(summary.inbound_frame_count, hash);
  HashWord(summary.outbound_element_count, hash);
  HashWord(summary.inbound_element_count, hash);
  HashWord(summary.outbound_byte_count, hash);
  HashWord(summary.inbound_byte_count, hash);
}

}  // namespace

PersistentMatrixRouteCursor::PersistentMatrixRouteCursor(
    std::shared_ptr<const detail::PersistentMatrixRedistributionStorage>
        storage,
    std::size_t source_rank, std::size_t destination_rank) noexcept
    : storage_(std::move(storage)),
      source_rank_(source_rank),
      destination_rank_(destination_rank) {
  try {
    // Only summaries involving this plan's rank are authenticated here.
    const auto local = storage_->operation.logical_rank;
    const bool known_empty = (source_rank_ == local &&
        storage_->forward[destination_rank_].outbound_element_count == 0) ||
        (destination_rank_ == local &&
         storage_->forward[source_rank_].inbound_element_count == 0);
    if (known_empty) return;
    source_tile_count_ = storage_->matrix_source
        ? storage_->matrix_source->matrix.local_shape(source_rank_).element_count
        : PersistentLocalTensorTileCount(storage_->source, source_rank_);
  } catch (...) {
    cursor_valid_ = false;
    invariant_failure_ = true;
  }
}

void PersistentMatrixRouteCursor::Reset() noexcept {
  next_tile_ordinal_ = 0;
  next_tile_element_ = 0;
  yielded_ = 0;
  current_tile_valid_ = false;
  pending_route_valid_ = false;
  finished_ = false;
  invariant_failure_ = !cursor_valid_;
}
PersistentMatrixRouteCursorState PersistentMatrixRouteCursor::Next(
    PersistentMatrixRoute *route) noexcept {
  if (route == nullptr || storage_ == nullptr || !cursor_valid_ ||
      invariant_failure_) {
    invariant_failure_ = true;
    return PersistentMatrixRouteCursorState::kInvariantFailure;
  }
  if (finished_) return PersistentMatrixRouteCursorState::kEnd;
  const auto emit_pending = [&]() noexcept {
    *route = pending_route_;
    pending_route_valid_ = false;
    ++yielded_;
    return PersistentMatrixRouteCursorState::kRoute;
  };
  try {
    if (storage_->matrix_source) {
      while (next_tile_ordinal_ < source_tile_count_) {
        const auto offset = next_tile_ordinal_++;
        const auto global = LocateBlockCyclicMatrixLocalElementV1(
            storage_->matrix_source->matrix, source_rank_, offset);
        const auto tensor = MatrixCoordinateToTensorCoordinate(
            storage_->matrix_source->view, {global.global_row, global.global_column});
        const auto mapped = storage_->coordinate_mapper.Map(tensor);
        const auto target = LocateBlockCyclicMatrixElementV1(
            storage_->matrix, mapped[0], mapped[1]);
        if (target.owner_rank != destination_rank_) continue;
        *route = {source_rank_, destination_rank_, 0, offset, target.local_offset, 1};
        ++yielded_;
        return PersistentMatrixRouteCursorState::kRoute;
      }
      finished_ = true;
      return PersistentMatrixRouteCursorState::kEnd;
    }
    while (next_tile_ordinal_ < source_tile_count_) {
      if (!current_tile_valid_) {
        current_tile_ = PersistentLocalTensorTileAt(
            storage_->source, source_rank_, next_tile_ordinal_);
        if (current_tile_.owner_rank != source_rank_ ||
            current_tile_.element_count == 0) {
          invariant_failure_ = true;
          return PersistentMatrixRouteCursorState::kInvariantFailure;
        }
        next_tile_element_ = 0;
        current_tile_yz_ = sam::local::CheckedMultiply(
            {current_tile_.extent[1], current_tile_.extent[2]});
        current_tile_valid_ = true;
      }
      while (next_tile_element_ < current_tile_.element_count) {
        const std::size_t element = next_tile_element_;
        const std::array<std::size_t, 3> coordinate{
            sam::local::CheckedAdd(
                {current_tile_.begin[0], element / current_tile_yz_}),
            sam::local::CheckedAdd(
                {current_tile_.begin[1],
                 (element % current_tile_yz_) / current_tile_.extent[2]}),
            sam::local::CheckedAdd(
                {current_tile_.begin[2], element % current_tile_.extent[2]})};
        const auto matrix_coordinate = storage_->coordinate_mapper.Map(coordinate);
        const auto destination = LocateBlockCyclicMatrixElementV1(
            storage_->matrix, matrix_coordinate[0], matrix_coordinate[1]);
        const PersistentMatrixRoute scalar{
            source_rank_, destination.owner_rank, next_tile_ordinal_,
            sam::local::CheckedAdd(
                {current_tile_.local_payload_offset, element}),
            destination.local_offset,
            ContiguousColumnSpan(storage_->coordinate_mapper, storage_->matrix,
                                 current_tile_, element, matrix_coordinate[1],
                                 storage_->natural_linear_order,
                                 storage_->source.global_shape().extents(),
                                 matrix_coordinate[0])};
        next_tile_element_ += scalar.element_count;
        if (scalar.destination_rank != destination_rank_) {
          if (pending_route_valid_) return emit_pending();
          continue;
        }
        if (pending_route_valid_ &&
            pending_route_.source_tile_ordinal == scalar.source_tile_ordinal &&
            sam::local::CheckedAdd(
                {pending_route_.source_offset,
                 pending_route_.element_count}) == scalar.source_offset &&
            sam::local::CheckedAdd(
                {pending_route_.destination_offset,
                 pending_route_.element_count}) == scalar.destination_offset) {
          pending_route_.element_count = sam::local::CheckedAdd(
              {pending_route_.element_count, scalar.element_count});
          continue;
        }
        if (pending_route_valid_) {
          const auto previous = pending_route_;
          pending_route_ = scalar;
          *route = previous;
          ++yielded_;
          return PersistentMatrixRouteCursorState::kRoute;
        }
        pending_route_ = scalar;
        pending_route_valid_ = true;
      }
      current_tile_valid_ = false;
      ++next_tile_ordinal_;
      if (pending_route_valid_) return emit_pending();
    }
    finished_ = true;
    return PersistentMatrixRouteCursorState::kEnd;
  } catch (...) {
    invariant_failure_ = true;
    return PersistentMatrixRouteCursorState::kInvariantFailure;
  }
}
std::size_t PersistentMatrixRouteCursor::yielded_route_count() const noexcept {
  return yielded_;
}

PersistentMatrixRedistributionPlan::PersistentMatrixRedistributionPlan(
    std::shared_ptr<const detail::PersistentMatrixRedistributionStorage>
        storage) noexcept
    : storage_(std::move(storage)) {}

PersistentMatrixRedistributionPlan::PersistentMatrixRedistributionPlan(
    PersistentRedistributionOperationInput operation,
    PersistentRedistributionLimits limits, DistributedFailureRecord status,
    std::size_t charged_metadata_bytes,
    std::size_t execution_workspace_bytes, std::uint64_t source_generation,
    std::uint64_t common_fingerprint, std::uint64_t local_fingerprint,
    std::uint64_t forward_provider_fingerprint,
    std::uint64_t inverse_provider_fingerprint,
    std::uint64_t forward_schedule_fingerprint,
    std::uint64_t inverse_schedule_fingerprint) noexcept
    : inline_operation_(operation),
      inline_limits_(std::move(limits)),
      inline_status_(status),
      inline_charged_metadata_bytes_(charged_metadata_bytes),
      inline_execution_workspace_bytes_(execution_workspace_bytes),
      inline_source_generation_(source_generation),
      inline_common_fingerprint_(common_fingerprint),
      inline_local_fingerprint_(local_fingerprint),
      inline_forward_provider_fingerprint_(forward_provider_fingerprint),
      inline_inverse_provider_fingerprint_(inverse_provider_fingerprint),
      inline_forward_schedule_fingerprint_(forward_schedule_fingerprint),
      inline_inverse_schedule_fingerprint_(inverse_schedule_fingerprint) {}

PersistentMatrixRedistributionPlan::PersistentMatrixRedistributionPlan(
    PersistentMatrixRedistributionPlan &&other) noexcept
    : PersistentMatrixRedistributionPlan(
          static_cast<const PersistentMatrixRedistributionPlan &>(other)) {}

PersistentMatrixRedistributionPlan &
PersistentMatrixRedistributionPlan::operator=(
    PersistentMatrixRedistributionPlan &&other) noexcept {
  return *this = static_cast<const PersistentMatrixRedistributionPlan &>(other);
}

bool PersistentMatrixRedistributionPlan::ready() const noexcept {
  return storage_ != nullptr && storage_->status.ok();
}
const DistributedFailureRecord &
PersistentMatrixRedistributionPlan::local_preflight_status() const noexcept {
  return storage_ != nullptr ? storage_->status : *inline_status_;
}
const PersistentTensorLayoutV1 &
PersistentMatrixRedistributionPlan::source_layout() const {
  if (storage_ == nullptr) {
    throw sam::local::LocalInputError("non-ready redistribution has no layout");
  }
  return storage_->source;
}
const MatrixViewPlanV1 &PersistentMatrixRedistributionPlan::matrix_view() const {
  if (storage_ == nullptr) {
    throw sam::local::LocalInputError("non-ready redistribution has no view");
  }
  return storage_->view;
}
const BlockCyclicMatrixLayoutV1 &
PersistentMatrixRedistributionPlan::matrix_layout() const {
  if (storage_ == nullptr) {
    throw sam::local::LocalInputError(
        "non-ready redistribution has no matrix layout");
  }
  return storage_->matrix;
}
const PersistentRedistributionOperationInput &
PersistentMatrixRedistributionPlan::operation() const noexcept {
  return storage_ != nullptr ? storage_->operation : inline_operation_;
}
const PersistentRedistributionLimits &
PersistentMatrixRedistributionPlan::limits() const noexcept {
  return storage_ != nullptr ? storage_->limits : inline_limits_;
}
const PersistentMatrixPeerSummary &
PersistentMatrixRedistributionPlan::peer_summary(
    PersistentRedistributionDirection direction, std::size_t peer_rank) const {
  if (storage_ == nullptr) {
    throw sam::local::LocalInputError("non-ready redistribution has no summary");
  }
  const auto &summaries = Summaries(*storage_, direction);
  if (peer_rank >= summaries.size()) {
    throw sam::local::LocalInputError("redistribution peer is out of range");
  }
  return summaries[peer_rank];
}
std::size_t PersistentMatrixRedistributionPlan::local_route_count(
    PersistentRedistributionDirection direction) const noexcept {
  if (storage_ == nullptr) return 0;
  return direction == PersistentRedistributionDirection::kTensorToMatrix
             ? storage_->forward_totals[0]
             : storage_->inverse_totals[0];
}
std::size_t PersistentMatrixRedistributionPlan::local_frame_count(
    PersistentRedistributionDirection direction) const noexcept {
  if (storage_ == nullptr) return 0;
  return direction == PersistentRedistributionDirection::kTensorToMatrix
             ? storage_->forward_totals[1]
             : storage_->inverse_totals[1];
}
std::size_t PersistentMatrixRedistributionPlan::local_element_count(
    PersistentRedistributionDirection direction) const noexcept {
  if (storage_ == nullptr) return 0;
  return direction == PersistentRedistributionDirection::kTensorToMatrix
             ? storage_->forward_totals[2]
             : storage_->inverse_totals[2];
}
std::size_t PersistentMatrixRedistributionPlan::local_byte_count(
    PersistentRedistributionDirection direction) const noexcept {
  if (storage_ == nullptr) return 0;
  return direction == PersistentRedistributionDirection::kTensorToMatrix
             ? storage_->forward_totals[3]
             : storage_->inverse_totals[3];
}
std::size_t PersistentMatrixRedistributionPlan::charged_metadata_bytes() const
    noexcept {
  return storage_ != nullptr ? storage_->charged_metadata_bytes
                             : inline_charged_metadata_bytes_;
}
std::size_t PersistentMatrixRedistributionPlan::execution_workspace_bytes()
    const noexcept {
  return storage_ != nullptr ? storage_->execution_workspace_bytes
                             : inline_execution_workspace_bytes_;
}
std::size_t PersistentMatrixRedistributionPlan::native_window_storage_bytes()
    const noexcept {
  return storage_ != nullptr ? storage_->native_window_storage_bytes : 0;
}
std::uint64_t PersistentMatrixRedistributionPlan::source_generation() const
    noexcept {
  return storage_ != nullptr ? storage_->source.identity().generation()
                             : inline_source_generation_;
}
std::uint64_t PersistentMatrixRedistributionPlan::common_fingerprint() const
    noexcept {
  return storage_ != nullptr ? storage_->common_fingerprint
                             : inline_common_fingerprint_;
}
std::uint64_t PersistentMatrixRedistributionPlan::local_fingerprint() const
    noexcept {
  return storage_ != nullptr ? storage_->local_fingerprint
                             : inline_local_fingerprint_;
}
std::uint64_t PersistentMatrixRedistributionPlan::provider_contract_fingerprint(
    PersistentRedistributionDirection direction) const noexcept {
  if (direction == PersistentRedistributionDirection::kTensorToMatrix) {
    return storage_ != nullptr ? storage_->forward_provider_fingerprint
                               : inline_forward_provider_fingerprint_;
  }
  return storage_ != nullptr ? storage_->inverse_provider_fingerprint
                             : inline_inverse_provider_fingerprint_;
}
std::uint64_t PersistentMatrixRedistributionPlan::schedule_fingerprint(
    PersistentRedistributionDirection direction) const noexcept {
  if (direction == PersistentRedistributionDirection::kTensorToMatrix) {
    return storage_ != nullptr ? storage_->forward_schedule_fingerprint
                               : inline_forward_schedule_fingerprint_;
  }
  return storage_ != nullptr ? storage_->inverse_schedule_fingerprint
                             : inline_inverse_schedule_fingerprint_;
}
std::uint64_t PersistentMatrixRedistributionPlan::base_phase_ordinal(
    PersistentRedistributionDirection direction) const noexcept {
  const auto base = operation().base_phase_ordinal;
  return direction == PersistentRedistributionDirection::kTensorToMatrix
             ? base
             : base + 2;
}

PersistentMatrixRedistributionPlan PlanPersistentMatrixRoutes(
    const PersistentTensorLayoutV1 &source,
    const MatrixViewPlanV1 &destination,
    PersistentRedistributionOperationInput operation,
    PersistentRedistributionLimits limits, const CollectiveTransport *transport,
    const PersistentMatrixRedistributionPlan *matrix_source) {
  if (limits.process_group_size == 0 || limits.maximum_message_elements == 0 ||
      limits.maximum_route_metadata_bytes == 0 ||
      limits.maximum_round_count == 0 || limits.metadata_ledger == nullptr ||
      operation.process_group_fingerprint == 0 || operation.event_id == 0 ||
      operation.logical_rank >= limits.process_group_size ||
      operation.base_phase_ordinal >
          static_cast<std::size_t>(
              std::numeric_limits<std::uint64_t>::max() - 3) ||
      destination.source_layout_fingerprint() != source.fingerprint() ||
      destination.source_identity_fingerprint() !=
          source.identity().fingerprint() ||
      destination.source_generation() != source.identity().generation() ||
      destination.process_group_id() != source.process_group_id() ||
      (transport != nullptr &&
       (transport->logical_rank() != operation.logical_rank ||
        transport->logical_size() != limits.process_group_size ||
        transport->process_group_fingerprint() != operation.process_group_fingerprint))) {
    throw sam::local::LocalInputError("invalid persistent redistribution input");
  }
  if (limits.process_group_size >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw sam::local::ResourceLimit(
        "persistent redistribution process group exceeds wire limits");
  }
  static_cast<void>(sam::local::CheckedMultiply(
      {limits.maximum_message_elements, sizeof(sam::Complex)}));
  static_cast<void>(sam::local::CheckedMultiply(
      {limits.maximum_message_elements, limits.maximum_round_count,
       sizeof(sam::Complex)}));
  // Planner-owned protocol selection: both endpoints derive it from the same
  // authenticated inputs. Retain scalar framing for explicit one-element tests.
  limits.packed_peer_frames = transport != nullptr &&
                              limits.maximum_message_elements > 1;
  if (limits.packed_peer_frames)
    limits.maximum_message_elements =
        std::min(limits.maximum_message_elements, std::size_t{4096});
  limits.maximum_inflight_frames = 1;
  for (const auto rank : source.rank_order()) {
    if (rank >= limits.process_group_size) {
      throw sam::local::LocalInputError(
          "persistent tensor rank is outside the process group");
    }
  }
  const auto tensor_elements = source.global_shape().element_count();
  const auto matrix_shape = destination.global_matrix_shape();
  if (sam::local::CheckedMultiply({matrix_shape[0], matrix_shape[1]}) !=
      tensor_elements) {
    throw sam::local::LocalInputError(
        "tensor and matrix redistribution element counts differ");
  }
  const std::uint64_t generation = source.identity().generation();
  std::uint64_t common = CommonFingerprint(source, destination, operation, limits);
  if (matrix_source != nullptr) {
    HashText("direct-matrix-to-matrix-v1", &common);
    HashWord(matrix_source->common_fingerprint(), &common);
    common = Nonzero(common);
  }
  const std::size_t inverse_base = operation.base_phase_ordinal + 2;
  const std::uint64_t successor =
      generation == std::numeric_limits<std::uint64_t>::max()
          ? generation
          : generation + UINT64_C(1);
  const std::uint64_t forward_schedule = ScheduleFingerprint(
      common, PersistentRedistributionDirection::kTensorToMatrix,
      operation.base_phase_ordinal, limits, operation);
  const std::uint64_t inverse_schedule = ScheduleFingerprint(
      common, PersistentRedistributionDirection::kMatrixToTensor, inverse_base,
      limits, operation);
  const std::uint64_t forward_provider = ProviderFingerprint(
      common, source, destination,
      PersistentRedistributionDirection::kTensorToMatrix, forward_schedule,
      operation.base_phase_ordinal, limits, operation, generation);
  const std::uint64_t inverse_provider = ProviderFingerprint(
      common, source, destination,
      PersistentRedistributionDirection::kMatrixToTensor, inverse_schedule,
      inverse_base, limits, operation, successor);

  auto resource_fallback = [&](std::size_t charged,
                               std::size_t execution) noexcept {
    const auto status = BuildDistributedFailure(
        DistributedFailureCode::kResource, operation.logical_rank,
        operation.event_id, operation.base_phase_ordinal);
    std::uint64_t local = kOffset;
    HashText("persistent-redistribution-local-v1", &local);
    HashWord(common, &local);
    HashWord(operation.logical_rank, &local);
    HashWord(static_cast<std::uint64_t>(status.code()), &local);
    HashWord(charged, &local);
    return PersistentMatrixRedistributionPlan(
        operation, limits, status, charged, execution, generation, common,
        Nonzero(local), forward_provider, inverse_provider, forward_schedule,
        inverse_schedule);
  };

  if (generation == std::numeric_limits<std::uint64_t>::max()) {
    return resource_fallback(0, 0);
  }

  RedistributionMemoryCharges charges{};
  std::size_t native_bytes = 0;
  try {
    charges = ComputeRedistributionMemoryCharges(
        source, destination, limits.process_group_size,
        limits.packed_peer_frames ? limits.maximum_message_elements : 0);
    const auto headroom = limits.metadata_ledger->available_headroom();
    const std::size_t ledger_available =
        headroom.available_total_bytes.has_value()
            ? std::min(headroom.available_workspace_bytes,
                       *headroom.available_total_bytes)
            : headroom.available_workspace_bytes;
    const auto available = std::min(ledger_available, limits.maximum_workspace_bytes);
    const std::size_t base_required = sam::local::CheckedAdd(
        {charges.metadata_bytes, charges.execution_workspace_bytes});
    bool selected = false;
    for (std::size_t candidate = limits.packed_peer_frames
             ? 1 : kMaximumRedistributionWindow; candidate != 0;
         candidate /= 2) {
      if (candidate > limits.maximum_round_count) continue;
      try {
        const auto estimate = transport != nullptr
            ? transport->FixedTranscriptWindowStorageBytes(limits.maximum_message_elements, candidate)
            : std::nullopt;
        if (!estimate && candidate > 1) continue;
        const auto extra = RedistributionWindowWorkspaceBytes(
            candidate, limits.process_group_size, estimate.value_or(0));
        if (extra <= kMaximumRedistributionWindowBytes &&
            sam::local::CheckedAdd({base_required, extra}) <= available) {
          limits.maximum_inflight_frames = candidate;
          native_bytes = estimate.value_or(0);
          charges.execution_workspace_bytes = sam::local::CheckedAdd(
              {charges.execution_workspace_bytes, extra});
          selected = true;
          break;
        }
      } catch (const sam::local::ResourceLimit &) {
        // A smaller window can satisfy both request-count and byte limits.
      }
    }
    if (!selected) return resource_fallback(charges.metadata_bytes,
                                            charges.execution_workspace_bytes);
  } catch (const sam::local::ResourceLimit &) {
    return resource_fallback(0, 0);
  } catch (const std::bad_alloc &) {
    return resource_fallback(0, 0);
  }
  if (charges.metadata_bytes > limits.maximum_route_metadata_bytes) {
    return resource_fallback(charges.metadata_bytes,
                             charges.execution_workspace_bytes);
  }

  std::optional<sam::local::MemoryReservation> lease;
  try {
    lease.emplace(
        limits.metadata_ledger->ReserveWorkspace(charges.metadata_bytes));
  } catch (const sam::local::ResourceLimit &) {
    return resource_fallback(charges.metadata_bytes,
                             charges.execution_workspace_bytes);
  } catch (const std::bad_alloc &) {
    return resource_fallback(charges.metadata_bytes,
                             charges.execution_workspace_bytes);
  }

  try {
    auto matrix = BuildBlockCyclicMatrixLayoutV1(
        destination, limits.process_group_size);
    std::vector<PersistentMatrixPeerSummary> forward(
        limits.process_group_size, {0, 0, 0, 0, 0, 0, 0, 0});
    std::vector<PersistentMatrixPeerSummary> inverse(
        limits.process_group_size, {0, 0, 0, 0, 0, 0, 0, 0});
    const PreparedMatrixCoordinateMapperV1 coordinate_mapper(destination);
    if (matrix_source != nullptr) {
      const auto &old = matrix_source->matrix_layout();
      // Counts use only rank-local source and destination ownership. No rank
      // performs a replicated scan of the global tensor.
      for (std::size_t offset = 0; offset < old.local_shape(operation.logical_rank).element_count; ++offset) {
        const auto g = LocateBlockCyclicMatrixLocalElementV1(old, operation.logical_rank, offset);
        const auto t = MatrixCoordinateToTensorCoordinate(matrix_source->matrix_view(), {g.global_row, g.global_column});
        const auto m = coordinate_mapper.Map(t);
        const auto d = LocateBlockCyclicMatrixElementV1(matrix, m[0], m[1]);
        const PersistentMatrixRoute r{operation.logical_rank, d.owner_rank, 0, offset, d.local_offset, 1};
        AddOutbound(&forward[d.owner_rank], r, limits.maximum_message_elements);
        AddInbound(&inverse[d.owner_rank], r, limits.maximum_message_elements);
      }
      const PreparedMatrixCoordinateMapperV1 old_mapper(matrix_source->matrix_view());
      for (std::size_t offset = 0; offset < matrix.local_shape(operation.logical_rank).element_count; ++offset) {
        const auto g = LocateBlockCyclicMatrixLocalElementV1(matrix, operation.logical_rank, offset);
        const auto t = MatrixCoordinateToTensorCoordinate(destination, {g.global_row, g.global_column});
        const auto m = old_mapper.Map(t);
        const auto d = LocateBlockCyclicMatrixElementV1(old, m[0], m[1]);
        const PersistentMatrixRoute r{d.owner_rank, operation.logical_rank, 0, d.local_offset, offset, 1};
        AddInbound(&forward[d.owner_rank], r, limits.maximum_message_elements);
        AddOutbound(&inverse[d.owner_rank], r, limits.maximum_message_elements);
      }
    } else {
      const bool natural = NaturalLinearOrder(destination);
      ForEachCanonicalRoute(source, coordinate_mapper, matrix, natural,
                            operation.logical_rank,
                            [&](const PersistentMatrixRoute &route) {
        AddOutbound(&forward[route.destination_rank], route,
                    limits.maximum_message_elements);
        AddInbound(&inverse[route.destination_rank], route,
                   limits.maximum_message_elements);
      });
      // Walk disjoint contiguous route intervals in this matrix owner's local
      // allocation. A canonical route is increasing and contiguous in both
      // allocations, so its first unvisited destination offset is its start.
      // This proves incoming coverage without visiting other ranks' payloads.
      const auto count = matrix.local_shape(operation.logical_rank).element_count;
      for (std::size_t offset = 0; offset < count;) {
        const auto g = LocateBlockCyclicMatrixLocalElementV1(matrix, operation.logical_rank, offset);
        const auto coordinate = MatrixCoordinateToTensorCoordinate(destination, {g.global_row, g.global_column});
        const auto location = LocatePersistentTensorElementV1(source, coordinate);
        const auto tile = PersistentLocalTensorTileAt(source, location.owner_rank, location.local_tile_ordinal);
        auto element = location.tile_element_offset;
        PersistentMatrixRoute route{location.owner_rank, operation.logical_rank,
            location.local_tile_ordinal, location.local_payload_offset, offset, 0};
        const auto yz = tile.extent[1] * tile.extent[2];
        while (element < tile.element_count) {
          const std::array<std::size_t, 3> c{tile.begin[0] + element / yz,
              tile.begin[1] + (element % yz) / tile.extent[2],
              tile.begin[2] + element % tile.extent[2]};
          const auto m = coordinate_mapper.Map(c);
          const auto d = LocateBlockCyclicMatrixElementV1(matrix, m[0], m[1]);
          if (d.owner_rank != operation.logical_rank ||
              d.local_offset != offset + route.element_count) break;
          const auto n = ContiguousColumnSpan(coordinate_mapper, matrix, tile,
              element, m[1], natural, source.global_shape().extents(), m[0]);
          route.element_count += n;
          element += n;
        }
        if (route.element_count == 0 || route.element_count > count - offset)
          throw sam::local::InternalFault("invalid local incoming route coverage");
        AddInbound(&forward[route.source_rank], route, limits.maximum_message_elements);
        AddOutbound(&inverse[route.source_rank], route, limits.maximum_message_elements);
        offset += route.element_count;
      }
    }
    if (limits.packed_peer_frames) {
      const auto frames = [cap = limits.maximum_message_elements](std::size_t n) {
        return n / cap + (n % cap != 0);
      };
      for (std::size_t peer = 0; peer < limits.process_group_size; ++peer) {
        if (peer == operation.logical_rank) continue;
        for (auto *summary : {&forward[peer], &inverse[peer]}) {
          summary->outbound_frame_count = frames(summary->outbound_element_count);
          summary->inbound_frame_count = frames(summary->inbound_element_count);
        }
      }
    }
    const auto forward_totals = SummaryTotals(forward);
    const auto inverse_totals = SummaryTotals(inverse);
    for (std::size_t peer = 0; peer < limits.process_group_size; ++peer) {
      if (forward[peer].outbound_route_count !=
              inverse[peer].inbound_route_count ||
          forward[peer].inbound_route_count !=
              inverse[peer].outbound_route_count ||
          forward[peer].outbound_frame_count !=
              inverse[peer].inbound_frame_count ||
          forward[peer].inbound_frame_count !=
              inverse[peer].outbound_frame_count ||
          forward[peer].outbound_element_count !=
              inverse[peer].inbound_element_count ||
          forward[peer].inbound_element_count !=
              inverse[peer].outbound_element_count ||
          forward[peer].outbound_byte_count !=
              inverse[peer].inbound_byte_count ||
          forward[peer].inbound_byte_count !=
              inverse[peer].outbound_byte_count) {
        throw sam::local::InternalFault(
            "redistribution direction summaries are inconsistent");
      }
    }

    const auto status = NoDistributedFailure();
    std::uint64_t local = kOffset;
    HashText("persistent-redistribution-local-v1", &local);
    HashWord(common, &local);
    HashWord(operation.logical_rank, &local);
    HashWord(static_cast<std::uint64_t>(status.code()), &local);
    HashWord(charges.metadata_bytes, &local);
    for (const auto *summaries : {&forward, &inverse}) {
      for (const auto &summary : *summaries) HashSummary(summary, &local);
    }
    auto storage =
        std::make_shared<detail::PersistentMatrixRedistributionStorage>(
            source, destination, std::move(matrix), operation, limits,
            std::move(forward), std::move(inverse), std::move(lease), status,
            charges.metadata_bytes, charges.execution_workspace_bytes, native_bytes,
            forward_totals, inverse_totals, common, Nonzero(local),
            forward_provider, inverse_provider, forward_schedule,
            inverse_schedule);
    if (matrix_source != nullptr) storage->matrix_source = matrix_source->storage_;
    return PersistentMatrixRedistributionPlan(std::move(storage));
  } catch (const sam::local::ResourceLimit &) {
    return resource_fallback(charges.metadata_bytes,
                             charges.execution_workspace_bytes);
  } catch (const std::bad_alloc &) {
    return resource_fallback(charges.metadata_bytes,
                             charges.execution_workspace_bytes);
  } catch (const std::length_error &) {
    return resource_fallback(charges.metadata_bytes,
                             charges.execution_workspace_bytes);
  }
}

PersistentMatrixRedistributionPlan PlanPersistentTensorToMatrix(
    const PersistentTensorLayoutV1 &source, const MatrixViewPlanV1 &destination,
    PersistentRedistributionOperationInput operation,
    PersistentRedistributionLimits limits, const CollectiveTransport *transport) {
  return PlanPersistentMatrixRoutes(source, destination, operation, limits, transport, nullptr);
}

PersistentMatrixRouteCursor BuildPersistentMatrixRouteCursor(
    const PersistentMatrixRedistributionPlan &plan,
    std::size_t source_rank, std::size_t destination_rank) {
  if (plan.storage_ == nullptr ||
      source_rank >= plan.limits().process_group_size ||
      destination_rank >= plan.limits().process_group_size) {
    throw sam::local::LocalInputError("invalid redistribution route cursor");
  }
  return PersistentMatrixRouteCursor(plan.storage_, source_rank,
                                     destination_rank);
}

std::size_t PersistentMatrixRouteFrameCount(
    const PersistentMatrixRoute &route,
    std::size_t maximum_message_elements) {
  if (route.element_count == 0 || maximum_message_elements == 0) {
    throw sam::local::LocalInputError("invalid redistribution route frame");
  }
  return route.element_count / maximum_message_elements +
         (route.element_count % maximum_message_elements != 0 ? 1 : 0);
}

PersistentMatrixRoute PersistentMatrixRouteFrameAt(
    const PersistentMatrixRoute &route,
    std::size_t maximum_message_elements,
    std::size_t frame_ordinal) {
  const std::size_t count =
      PersistentMatrixRouteFrameCount(route, maximum_message_elements);
  if (frame_ordinal >= count) {
    throw sam::local::LocalInputError("route frame ordinal is out of range");
  }
  const std::size_t delta = sam::local::CheckedMultiply(
      {frame_ordinal, maximum_message_elements});
  return {route.source_rank,
          route.destination_rank,
          route.source_tile_ordinal,
          sam::local::CheckedAdd({route.source_offset, delta}),
          sam::local::CheckedAdd({route.destination_offset, delta}),
          std::min(maximum_message_elements, route.element_count - delta)};
}

PersistentDistributedMatrix::PersistentDistributedMatrix(
    PersistentMatrixRedistributionPlan plan,
    LeasedBuffer<sam::Complex> payload, std::uint64_t digest,
    std::shared_ptr<sam::local::MemoryLedger> resident_ledger) noexcept
    : plan_(std::move(plan)),
      local_payload_(std::move(payload)),
      local_payload_digest_(digest),
      resident_ledger_(std::move(resident_ledger)) {}

PersistentDistributedMatrix::PersistentDistributedMatrix(
    PersistentDistributedMatrix &&other) noexcept
    : plan_(other.plan_),
      local_payload_(std::move(other.local_payload_)),
      local_payload_digest_(other.local_payload_digest_),
      resident_ledger_(other.resident_ledger_) {
  other.local_payload_digest_ = BitwiseComplexDigest(nullptr, 0);
}

PersistentDistributedMatrix &PersistentDistributedMatrix::operator=(
    PersistentDistributedMatrix &&other) noexcept {
  if (this != &other) {
    plan_ = other.plan_;
    local_payload_ = std::move(other.local_payload_);
    local_payload_digest_ = other.local_payload_digest_;
    resident_ledger_ = other.resident_ledger_;
    other.local_payload_digest_ = BitwiseComplexDigest(nullptr, 0);
  }
  return *this;
}

const BlockCyclicMatrixLayoutV1 &PersistentDistributedMatrix::layout() const
    noexcept {
  return plan_.matrix_layout();
}
const MatrixViewPlanV1 &PersistentDistributedMatrix::matrix_view() const
    noexcept {
  return plan_.matrix_view();
}
const PersistentMatrixRedistributionPlan &
PersistentDistributedMatrix::redistribution_plan() const noexcept {
  return plan_;
}
const PersistentTensorLayoutV1 &PersistentDistributedMatrix::source_layout()
    const noexcept {
  return plan_.source_layout();
}
const PersistentMpsTensorIdentity &PersistentDistributedMatrix::source_identity()
    const noexcept {
  return plan_.source_layout().identity();
}
std::uint64_t PersistentDistributedMatrix::source_generation() const noexcept {
  return source_identity().generation();
}
const std::string &PersistentDistributedMatrix::process_group_id() const
    noexcept {
  return plan_.source_layout().process_group_id();
}
std::uint64_t PersistentDistributedMatrix::process_group_fingerprint() const
    noexcept {
  return plan_.operation().process_group_fingerprint;
}
std::size_t PersistentDistributedMatrix::logical_rank() const noexcept {
  return plan_.operation().logical_rank;
}
BlockCyclicMatrixLocalShapeV1 PersistentDistributedMatrix::local_shape() const
    noexcept {
  return plan_.matrix_layout().local_shape(logical_rank());
}
PersistentMatrixStorageOrder
PersistentDistributedMatrix::local_storage_order() const noexcept {
  return plan_.matrix_layout().storage_order();
}
std::uint64_t PersistentDistributedMatrix::common_plan_fingerprint() const
    noexcept {
  return plan_.common_fingerprint();
}
std::uint64_t PersistentDistributedMatrix::local_plan_fingerprint() const
    noexcept {
  return plan_.local_fingerprint();
}
std::uint64_t PersistentDistributedMatrix::local_payload_digest() const
    noexcept {
  return local_payload_digest_;
}
const LeasedBuffer<sam::Complex> &PersistentDistributedMatrix::local_payload()
    const noexcept {
  return local_payload_;
}

PersistentDistributedMatrix RebindPersistentDistributedMatrixPlan(
    PersistentDistributedMatrix &&source,
    const PersistentMatrixRedistributionPlan &target_plan) {
  const auto &source_layout = source.layout();
  const auto &target_layout = target_plan.matrix_layout();
  if (!target_plan.ready() ||
      source_layout.global_shape() != target_layout.global_shape() ||
      source_layout.process_grid() != target_layout.process_grid() ||
      source_layout.tile_shape() != target_layout.tile_shape() ||
      source_layout.process_group_id() != target_layout.process_group_id() ||
      source_layout.process_group_size() !=
          target_layout.process_group_size() ||
      source_layout.rank_order() != target_layout.rank_order() ||
      source_layout.storage_order() != target_layout.storage_order() ||
      source.logical_rank() != target_plan.operation().logical_rank ||
      source.local_payload_.size() !=
          target_layout.local_shape(target_plan.operation().logical_rank)
              .element_count ||
      source.resident_ledger_ == nullptr) {
    throw sam::local::LocalInputError(
        "matrix plan rebind requires identical block-cyclic geometry");
  }
  return PersistentDistributedMatrix(
      target_plan, std::move(source.local_payload_),
      source.local_payload_digest_, std::move(source.resident_ledger_));
}

PersistentDistributedMatrix BuildPersistentDistributedMatrixFromProviderResult(
    const PersistentMatrixRedistributionPlan &plan,
    const std::vector<sam::Complex> &local_payload,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  if (!plan.ready() || ledger == nullptr) {
    throw sam::local::LocalInputError(
        "provider matrix adoption requires a ready plan and ledger");
  }
  const auto local_shape =
      plan.matrix_layout().local_shape(plan.operation().logical_rank);
  if (local_payload.size() != local_shape.element_count) {
    throw sam::local::LocalInputError(
        "provider matrix payload does not match the inverse layout");
  }
  LeasedBuffer<sam::Complex> adopted(ledger, local_payload.size());
  for (std::size_t index = 0; index < local_payload.size(); ++index) {
    const auto value = local_payload[index];
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
      throw sam::local::NumericalFailure(
          "provider matrix payload is nonfinite");
    }
    adopted[index] = value;
  }
  const auto digest =
      BitwiseComplexDigest(adopted.data(), adopted.size());
  return PersistentDistributedMatrix(plan, std::move(adopted), digest,
                                     ledger);
}

PersistentDistributedMatrix BuildPersistentDistributedMatrixFromProviderResult(
    const PersistentMatrixRedistributionPlan &plan,
    LeasedBuffer<sam::Complex> &&local_payload,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  if (!plan.ready() || ledger == nullptr) {
    throw sam::local::LocalInputError(
        "provider buffer adoption requires a ready plan and ledger");
  }
  const auto local_shape =
      plan.matrix_layout().local_shape(plan.operation().logical_rank);
  if (local_payload.size() != local_shape.element_count ||
      local_payload.memory_kind() != sam::local::MemoryKind::kResident ||
      !local_payload.BelongsTo(ledger)) {
    throw sam::local::LocalInputError(
        "provider buffer does not match the inverse layout");
  }
  for (const auto value : local_payload) {
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
      throw sam::local::NumericalFailure(
          "provider buffer payload is nonfinite");
    }
  }
  const auto digest =
      BitwiseComplexDigest(local_payload.data(), local_payload.size());
  return PersistentDistributedMatrix(plan, std::move(local_payload), digest,
                                     ledger);
}

PersistentDistributedMatrix BuildPersistentDistributedMatrixFromProviderResult(
    const PersistentMatrixRedistributionPlan &plan,
    std::vector<sam::Complex> &&local_payload,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::local::MemoryReservation reservation) {
  if (!plan.ready() || ledger == nullptr) {
    throw sam::local::LocalInputError(
        "provider matrix adoption requires a ready plan and ledger");
  }
  const auto local_shape =
      plan.matrix_layout().local_shape(plan.operation().logical_rank);
  if (local_payload.size() != local_shape.element_count) {
    throw sam::local::LocalInputError(
        "provider matrix payload does not match the inverse layout");
  }
  const auto reserved_bytes = sam::local::CheckedMultiply(
      {local_payload.capacity(), sizeof(sam::Complex)});
  if (reservation.kind() != sam::local::MemoryKind::kResident ||
      reservation.bytes() != reserved_bytes ||
      !reservation.BelongsTo(ledger)) {
    throw sam::local::LocalInputError(
        "provider matrix reservation is inconsistent");
  }
  for (const auto value : local_payload) {
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
      throw sam::local::NumericalFailure(
          "provider matrix payload is nonfinite");
    }
  }
  LeasedBuffer<sam::Complex> adopted(std::move(reservation),
                                     std::move(local_payload));
  const auto digest = BitwiseComplexDigest(adopted.data(), adopted.size());
  return PersistentDistributedMatrix(plan, std::move(adopted), digest,
                                     ledger);
}

namespace {

const std::vector<sam::Complex> &TensorReadPayload(
    const PersistentDistributedTensor &source) noexcept {
  return source.local_payload().values();
}

const std::vector<sam::Complex> &TensorReadPayload(
    const PersistentDistributedTensorView &source) noexcept {
  return source.local_payload();
}

struct DirectMatrixReadSource {
  const PersistentDistributedMatrix &matrix;
  const PersistentTensorLayoutV1 &canonical_layout;
  const PersistentTensorLayoutV1 &layout() const { return canonical_layout; }
  std::size_t logical_rank() const { return matrix.logical_rank(); }
};
const std::vector<sam::Complex> &TensorReadPayload(const DirectMatrixReadSource &source) {
  return source.matrix.local_payload().values();
}

bool SameTensorSemantics(const PersistentTensorLayoutV1 &a,
                         const PersistentTensorLayoutV1 &b) {
  return a.identity().fingerprint() == b.identity().fingerprint() &&
         a.global_shape().extents() == b.global_shape().extents() &&
         a.global_shape().scalar_type() == b.global_shape().scalar_type();
}

struct ForwardMatrixPayload final {
  LeasedBuffer<sam::Complex> payload;
  std::uint64_t digest;
};

template <typename TensorReadSource>
ForwardMatrixPayload ExecutePersistentTensorToMatrixImpl(
    const TensorReadSource &source,
    const PersistentMatrixRedistributionPlan &plan,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport,
    std::optional<PersistentRedistributionReservation> reservation,
    PersistentRedistributionExecutionObservation *observation) {
  sam::benchmark::ScopedComputeProbeRegion redistribution_probe(
      sam::benchmark::ComputeProbeRegion::kPersistentRedistribution);
  const auto direction = PersistentRedistributionDirection::kTensorToMatrix;
  const auto &source_payload = TensorReadPayload(source);
  auto intent = BuildIntent(plan, direction);
  DistributedFailureRecord status = plan.local_preflight_status().ok()
                                        ? NoDistributedFailure()
                                        : LocalFailure(
                                              plan,
                                              plan.local_preflight_status().code(),
                                              direction);
  if (status.ok() &&
      (source.layout().fingerprint() != plan.source_layout().fingerprint() ||
       source.layout().identity().fingerprint() !=
           plan.source_layout().identity().fingerprint() ||
       source.layout().identity().generation() != plan.source_generation() ||
       source.layout().process_group_id() !=
           plan.source_layout().process_group_id() ||
       source.logical_rank() != plan.operation().logical_rank ||
       source_payload.size() != plan.local_element_count(direction) ||
       transport.logical_rank() != plan.operation().logical_rank ||
       transport.logical_size() != plan.limits().process_group_size ||
       transport.process_group_fingerprint() !=
           plan.operation().process_group_fingerprint ||
       !SupportsPreparedFixedTranscript(
           transport.fixed_transcript_batch_capability()) ||
       ledger == nullptr)) {
    status = LocalFailure(plan, DistributedFailureCode::kShape, direction);
  }
  if (status.ok() &&
      !PayloadFinite(source_payload.data(), source_payload.size())) {
    status = LocalFailure(plan, DistributedFailureCode::kNonFinite, direction);
  }
  if (status.ok() && (!LocalRoundLimitFits(plan, direction) ||
                      !NativeWindowStorageFits(plan, transport))) {
    status = LocalFailure(plan, DistributedFailureCode::kResource, direction);
  }
  std::optional<LeasedBuffer<sam::Complex>> candidate;
  std::optional<sam::local::MemoryReservation> workspace_lease;
  std::unique_ptr<RedistributionProvider> provider;
  std::optional<FixedTranscriptBatchWorkspace> workspace;
  std::size_t self_elements = 0;
  if (status.ok()) {
    try {
      const auto candidate_elements =
          plan.matrix_layout().local_shape(plan.operation().logical_rank)
              .element_count;
      const auto candidate_bytes = sam::local::CheckedMultiply(
          {candidate_elements, sizeof(sam::Complex)});
      const auto workspace_bytes = plan.execution_workspace_bytes();
      if (reservation.has_value()) {
        if (reservation->candidate.kind() !=
                sam::local::MemoryKind::kResident ||
            reservation->candidate.bytes() != candidate_bytes ||
            !reservation->candidate.BelongsTo(ledger) ||
            reservation->workspace.kind() !=
                sam::local::MemoryKind::kWorkspace ||
            reservation->workspace.bytes() != workspace_bytes ||
            !reservation->workspace.BelongsTo(ledger)) {
          throw sam::local::LocalInputError(
              "forward redistribution reservation is inconsistent");
        }
        candidate.emplace(std::move(reservation->candidate),
                          candidate_elements);
        workspace_lease.emplace(std::move(reservation->workspace));
      } else {
        candidate.emplace(ledger, candidate_elements);
        workspace_lease.emplace(
            ledger->ReserveWorkspace(workspace_bytes));
      }
      const auto self_status = CopySelfRoutes(
          plan, direction, source_payload, &*candidate, &self_elements);
      if (self_status != DistributedFailureCode::kNone) {
        status = LocalFailure(plan, self_status, direction);
      } else if (self_elements !=
                 plan.peer_summary(direction, plan.operation().logical_rank)
                     .inbound_element_count) {
        status = LocalFailure(plan, DistributedFailureCode::kProtocolMismatch,
                              direction);
      }
      if (status.ok()) {
        provider = std::make_unique<RedistributionProvider>(
            plan, direction, &source_payload, &*candidate, intent,
            plan.source_generation(), self_elements);
        workspace.emplace(PrepareFixedTranscriptBatchWorkspace(intent));
      }
    } catch (const std::exception &) {
      status = LocalFailure(plan, DistributedFailureCode::kResource, direction);
      provider.reset();
      workspace.reset();
      candidate.reset();
      workspace_lease.reset();
    }
  }
  TerminalValidatingTransport validating_transport(&transport, provider.get());
  auto result = RunFixedTranscriptBatch(validating_transport, intent,
                                         provider.get(),
                                         std::move(workspace), status);
  if (observation != nullptr) observation->batch = result.statistics;
  if (!result.agreed_status.ok()) ThrowFailure(result.agreed_status);
  if (!candidate.has_value() || provider == nullptr ||
      !provider->terminal_valid()) {
    throw sam::local::InternalFault(
        "persistent matrix terminal validation was not completed");
  }
  return {std::move(*candidate), provider->final_digest()};
}

}  // namespace

PersistentDistributedMatrix ExecutePersistentMatrixToMatrix(
    const PersistentDistributedMatrix &source,
    const PersistentMatrixRedistributionPlan &target_plan,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport) {
  const auto direction = PersistentRedistributionDirection::kTensorToMatrix;
  auto status = NoDistributedFailure();
  std::optional<PersistentMatrixRedistributionPlan> direct;
  try {
    if (!target_plan.ready() || !source.redistribution_plan().ready() || !ledger ||
        !SameTensorSemantics(source.source_layout(), target_plan.source_layout()) ||
        source.process_group_id() != target_plan.source_layout().process_group_id() ||
        source.process_group_fingerprint() != target_plan.operation().process_group_fingerprint ||
        source.logical_rank() != target_plan.operation().logical_rank ||
        source.layout().process_group_size() != target_plan.limits().process_group_size ||
        source.local_payload().size() != source.local_shape().element_count ||
        transport.logical_rank() != source.logical_rank() ||
        transport.logical_size() != target_plan.limits().process_group_size ||
        transport.process_group_fingerprint() != source.process_group_fingerprint()) {
      status = LocalFailure(target_plan, DistributedFailureCode::kShape, direction);
    } else if (!PayloadFinite(source.local_payload().data(), source.local_payload().size())) {
      status = LocalFailure(target_plan, DistributedFailureCode::kNonFinite, direction);
    } else if (BitwiseComplexDigest(source.local_payload().data(), source.local_payload().size()) != source.local_payload_digest()) {
      status = LocalFailure(target_plan, DistributedFailureCode::kProtocolMismatch, direction);
    } else {
      direct.emplace(PlanPersistentMatrixRoutes(target_plan.source_layout(),
          target_plan.matrix_view(), target_plan.operation(), target_plan.limits(),
          &transport, &source.redistribution_plan()));
      if (!direct->ready()) status = direct->local_preflight_status();
    }
  } catch (const std::exception &) {
    status = LocalFailure(target_plan, DistributedFailureCode::kResource, direction);
  }
  const auto key = BuildCollectiveOperationKey({target_plan.operation().process_group_fingerprint,
      target_plan.common_fingerprint(), target_plan.operation().event_id,
      target_plan.operation().base_phase_ordinal, target_plan.source_generation()});
  const auto agreed = transport.Agree(key, status);
  if (!agreed.ok()) ThrowFailure(agreed);
  const DirectMatrixReadSource input{source, target_plan.source_layout()};
  auto result = ExecutePersistentTensorToMatrixImpl(input, *direct, ledger, transport,
                                                    std::nullopt, nullptr);
  return PersistentDistributedMatrix(target_plan, std::move(result.payload), result.digest, ledger);
}

PersistentDistributedMatrix RebindPersistentDistributedMatrixOwners(
    PersistentDistributedMatrix &&source,
    const PersistentMatrixRedistributionPlan &target_plan,
    const std::vector<std::size_t> &source_world_ranks,
    const std::vector<std::size_t> &target_world_ranks) {
  if (!target_plan.ready() || !source.redistribution_plan().ready())
    throw sam::local::LocalInputError("owner rebind requires ready plans");
  const auto &a = source.layout(); const auto &b = target_plan.matrix_layout();
  const auto valid_map = [](const std::vector<std::size_t> &map, std::size_t size) {
    if (map.empty()) return true;
    if (map.size() != size) return false;
    for (std::size_t i = 0; i < map.size(); ++i)
      for (std::size_t j = 0; j < i; ++j) if (map[i] == map[j]) return false;
    return true;
  };
  const auto world = [](const std::vector<std::size_t> &map, std::size_t rank) {
    return map.empty() ? rank : map.at(rank);
  };
  if (!valid_map(source_world_ranks, a.process_group_size()) ||
      !valid_map(target_world_ranks, b.process_group_size()) ||
      !SameTensorSemantics(source.source_layout(), target_plan.source_layout()) ||
      !SamePersistentMatrixLocalPacking(source.matrix_view(),target_plan.matrix_view()) ||
      a.storage_order() != b.storage_order() ||
      a.rank_order().size() != b.rank_order().size() ||
      world(source_world_ranks, source.logical_rank()) != world(target_world_ranks, target_plan.operation().logical_rank) ||
      source.local_payload_.size() != b.local_shape(target_plan.operation().logical_rank).element_count ||
      !source.resident_ledger_)
    throw sam::local::LocalInputError("owner rebind changes matrix semantics or ownership");
  for (std::size_t i = 0; i < a.rank_order().size(); ++i)
    if (world(source_world_ranks, a.rank_order()[i]) != world(target_world_ranks, b.rank_order()[i]))
      throw sam::local::LocalInputError("owner rebind changes matrix owners");
  if (!PayloadFinite(source.local_payload_.data(), source.local_payload_.size()) ||
      BitwiseComplexDigest(source.local_payload_.data(), source.local_payload_.size()) != source.local_payload_digest_)
    throw sam::local::NumericalFailure("owner rebind source payload integrity failure");
  return PersistentDistributedMatrix(target_plan, std::move(source.local_payload_),
      source.local_payload_digest_, std::move(source.resident_ledger_));
}

PersistentDistributedMatrix ExecutePersistentTensorToMatrix(
    const PersistentDistributedTensor &source,
    const PersistentMatrixRedistributionPlan &plan,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport,
    std::optional<PersistentRedistributionReservation> reservation,
    PersistentRedistributionExecutionObservation *observation) {
  // Do not construct a validated view here: a mutable or moved-from resident
  // tensor must publish its local failure before any rank enters the batch.
  auto result = ExecutePersistentTensorToMatrixImpl(
      source, plan, ledger, transport, std::move(reservation), observation);
  return PersistentDistributedMatrix(
      plan, std::move(result.payload), result.digest, ledger);
}

PersistentDistributedMatrix ExecutePersistentTensorToMatrix(
    const PersistentDistributedTensorView &source,
    const PersistentMatrixRedistributionPlan &plan,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport,
    std::optional<PersistentRedistributionReservation> reservation,
    PersistentRedistributionExecutionObservation *observation) {
  auto result = ExecutePersistentTensorToMatrixImpl(
      source, plan, ledger, transport, std::move(reservation), observation);
  return PersistentDistributedMatrix(
      plan, std::move(result.payload), result.digest, ledger);
}

namespace {

struct RemoteMatrixStaging final {
  LeasedBuffer<sam::Complex> payload;
  std::vector<std::size_t> peer_bases;
};

RemoteMatrixStaging StageRemoteMatrixElements(
    const PersistentDistributedMatrix &matrix,
    const PersistentMatrixRedistributionPlan &plan,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  const auto direction = PersistentRedistributionDirection::kMatrixToTensor;
  const std::size_t local = plan.operation().logical_rank;
  std::size_t total = 0;
  for (std::size_t peer = 0; peer < plan.limits().process_group_size; ++peer) {
    if (peer != local) {
      total = sam::local::CheckedAdd(
          {total, plan.peer_summary(direction, peer).outbound_element_count});
    }
  }
  LeasedBuffer<sam::Complex> staged(
      ledger, total, sam::local::MemoryKind::kWorkspace);
  std::vector<std::size_t> peer_bases(plan.limits().process_group_size, 0);
  std::size_t staged_offset = 0;
  for (std::size_t peer = 0; peer < plan.limits().process_group_size; ++peer) {
    peer_bases[peer] = staged_offset;
    if (peer == local || plan.peer_summary(direction, peer).outbound_element_count == 0) continue;
    auto cursor = BuildPersistentMatrixRouteCursor(plan, peer, local);
    PersistentMatrixRoute route{};
    std::size_t peer_elements = 0;
    for (;;) {
      const auto state = cursor.Next(&route);
      if (state == PersistentMatrixRouteCursorState::kEnd) break;
      if (state != PersistentMatrixRouteCursorState::kRoute) {
        throw sam::local::InternalFault(
            "consuming inverse remote route traversal failed");
      }
      const std::size_t frame_count = PersistentMatrixRouteFrameCount(
          route, plan.limits().maximum_message_elements);
      for (std::size_t ordinal = 0; ordinal < frame_count; ++ordinal) {
        const auto frame = PersistentMatrixRouteFrameAt(
            route, plan.limits().maximum_message_elements, ordinal);
        if (!CheckedRange(frame.destination_offset, frame.element_count,
                          matrix.local_payload().size()) ||
            !CheckedRange(staged_offset, frame.element_count, staged.size())) {
          throw sam::local::InternalFault(
              "consuming inverse remote route range is invalid");
        }
        std::copy_n(matrix.local_payload().data() + frame.destination_offset,
                    frame.element_count, staged.data() + staged_offset);
        staged_offset = sam::local::CheckedAdd(
            {staged_offset, frame.element_count});
        peer_elements = sam::local::CheckedAdd(
            {peer_elements, frame.element_count});
      }
    }
    if (peer_elements !=
        plan.peer_summary(direction, peer).outbound_element_count) {
      throw sam::local::InternalFault(
          "consuming inverse remote route total is invalid");
    }
  }
  if (staged_offset != staged.size()) {
    throw sam::local::InternalFault(
        "consuming inverse staging total is invalid");
  }
  return {std::move(staged), std::move(peer_bases)};
}

bool MatrixOffsetMapsToLocalTensor(
    const PersistentMatrixRedistributionPlan &plan,
    std::size_t matrix_offset, std::size_t *tensor_offset) {
  const auto matrix_coordinate = LocateBlockCyclicMatrixLocalElementV1(
      plan.matrix_layout(), plan.operation().logical_rank, matrix_offset);
  const auto tensor_coordinate = MatrixCoordinateToTensorCoordinate(
      plan.matrix_view(),
      {matrix_coordinate.global_row, matrix_coordinate.global_column});
  const auto tensor_location =
      LocatePersistentTensorElementV1(plan.source_layout(), tensor_coordinate);
  if (tensor_location.owner_rank != plan.operation().logical_rank) return false;
  if (tensor_offset == nullptr) {
    throw sam::local::LocalInputError(
        "consuming inverse local destination is missing");
  }
  *tensor_offset = tensor_location.local_payload_offset;
  return true;
}

bool Visited(const LeasedBuffer<std::uint64_t> &bits,
             std::size_t index) noexcept {
  return (bits[index / 64] & (UINT64_C(1) << (index % 64))) != 0;
}

void MarkVisited(LeasedBuffer<std::uint64_t> *bits,
                 std::size_t index) noexcept {
  (*bits)[index / 64] |= UINT64_C(1) << (index % 64);
}

std::size_t PermuteSelfMatrixElementsInPlace(
    const PersistentMatrixRedistributionPlan &plan,
    LeasedBuffer<sam::Complex> *payload,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  sam::benchmark::ScopedComputeProbeRegion movement_probe(
      sam::benchmark::ComputeProbeRegion::kPersistentLocalMovement);
  if (payload == nullptr) {
    throw sam::local::LocalInputError(
        "consuming inverse matrix payload is missing");
  }
  const std::size_t word_count = payload->size() / 64 +
                                 (payload->size() % 64 == 0 ? 0 : 1);
  LeasedBuffer<std::uint64_t> visited(
      ledger, word_count, sam::local::MemoryKind::kWorkspace);
  std::fill(visited.begin(), visited.end(), UINT64_C(0));
  std::size_t self_elements = 0;
  for (std::size_t source = 0; source < payload->size(); ++source) {
    if (Visited(visited, source)) continue;
    std::size_t destination = 0;
    if (!MatrixOffsetMapsToLocalTensor(plan, source, &destination)) continue;

    sam::Complex carried = (*payload)[source];
    std::size_t current = source;
    for (;;) {
      // The initial or preceding successful lookup already mapped current.
      // Payload writes cannot change this immutable plan's coordinate map.
      if (destination >= payload->size()) {
        throw sam::local::InternalFault(
            "consuming inverse self route is inconsistent");
      }
      MarkVisited(&visited, current);
      self_elements = sam::local::CheckedAdd({self_elements, std::size_t{1}});

      std::size_t next_destination = 0;
      const bool destination_is_self_source =
          MatrixOffsetMapsToLocalTensor(plan, destination, &next_destination);
      if (!destination_is_self_source || Visited(visited, destination)) {
        (*payload)[destination] = carried;
        break;
      }
      sam::Complex next = (*payload)[destination];
      (*payload)[destination] = carried;
      carried = next;
      current = destination;
      destination = next_destination;
    }
  }
  const auto expected = plan.peer_summary(
      PersistentRedistributionDirection::kMatrixToTensor,
      plan.operation().logical_rank).outbound_element_count;
  if (self_elements != expected) {
    throw sam::local::InternalFault(
        "consuming inverse self route total is invalid");
  }
  return self_elements;
}

PersistentDistributedTensor ExecuteMatrixToPersistentTensorImpl(
    const PersistentDistributedMatrix &local_matrix,
    PersistentDistributedMatrix *consuming_owner,
    const PersistentMatrixRedistributionPlan &inverse_plan,
    std::uint64_t successor_generation,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport,
    std::optional<PersistentRedistributionReservation> reservation,
    PersistentRedistributionExecutionObservation *observation) {
  sam::benchmark::ScopedComputeProbeRegion redistribution_probe(
      sam::benchmark::ComputeProbeRegion::kPersistentRedistribution);
  const auto direction = PersistentRedistributionDirection::kMatrixToTensor;
  auto intent = BuildIntent(inverse_plan, direction);
  DistributedFailureRecord status =
      inverse_plan.local_preflight_status().ok()
          ? NoDistributedFailure()
          : LocalFailure(inverse_plan,
                         inverse_plan.local_preflight_status().code(), direction);
  std::uint64_t expected_successor = inverse_plan.source_generation();
  if (status.ok() &&
      expected_successor == std::numeric_limits<std::uint64_t>::max()) {
    status = LocalFailure(inverse_plan, DistributedFailureCode::kResource,
                          direction);
  } else if (status.ok()) {
    ++expected_successor;
    if (successor_generation != expected_successor) {
      status = LocalFailure(inverse_plan, DistributedFailureCode::kShape,
                            direction);
    }
  }
  if (status.ok() &&
      (!detail::PersistentMatrixInverseOwnershipAccess::SharesPlanStorage(
           local_matrix, inverse_plan) ||
       !detail::PersistentMatrixInverseOwnershipAccess::UsesLedger(
           local_matrix, ledger) ||
       ledger == nullptr ||
       (consuming_owner != nullptr && consuming_owner != &local_matrix) ||
       local_matrix.source_layout().fingerprint() !=
           inverse_plan.source_layout().fingerprint() ||
       local_matrix.source_identity().fingerprint() !=
           inverse_plan.source_layout().identity().fingerprint() ||
       local_matrix.source_generation() != inverse_plan.source_generation() ||
       local_matrix.matrix_view().fingerprint() !=
           inverse_plan.matrix_view().fingerprint() ||
       local_matrix.matrix_view().forward_mapping_fingerprint() !=
           inverse_plan.matrix_view().forward_mapping_fingerprint() ||
       local_matrix.matrix_view().inverse_mapping_fingerprint() !=
           inverse_plan.matrix_view().inverse_mapping_fingerprint() ||
       local_matrix.layout().fingerprint() !=
           inverse_plan.matrix_layout().fingerprint() ||
       local_matrix.layout().rank_order() !=
           inverse_plan.matrix_layout().rank_order() ||
       local_matrix.local_storage_order() !=
           inverse_plan.matrix_layout().storage_order() ||
       local_matrix.process_group_id() !=
           inverse_plan.source_layout().process_group_id() ||
       local_matrix.process_group_fingerprint() !=
           inverse_plan.operation().process_group_fingerprint ||
       local_matrix.common_plan_fingerprint() !=
           inverse_plan.common_fingerprint() ||
       local_matrix.local_plan_fingerprint() !=
           inverse_plan.local_fingerprint() ||
       local_matrix.redistribution_plan().operation().event_id !=
           inverse_plan.operation().event_id ||
       local_matrix.redistribution_plan().operation().base_phase_ordinal !=
           inverse_plan.operation().base_phase_ordinal ||
       local_matrix.redistribution_plan().provider_contract_fingerprint(
           direction) !=
           inverse_plan.provider_contract_fingerprint(direction) ||
       local_matrix.redistribution_plan().schedule_fingerprint(direction) !=
           inverse_plan.schedule_fingerprint(direction) ||
       local_matrix.redistribution_plan().limits().metadata_ledger.get() !=
           inverse_plan.limits().metadata_ledger.get() ||
       local_matrix.logical_rank() != inverse_plan.operation().logical_rank ||
       local_matrix.local_payload().size() !=
           inverse_plan.local_element_count(direction) ||
       transport.logical_rank() != inverse_plan.operation().logical_rank ||
       transport.logical_size() != inverse_plan.limits().process_group_size ||
       transport.process_group_fingerprint() !=
           inverse_plan.operation().process_group_fingerprint ||
       !SupportsPreparedFixedTranscript(
           transport.fixed_transcript_batch_capability()))) {
    status = LocalFailure(inverse_plan, DistributedFailureCode::kShape,
                          direction);
  }
  if (status.ok()) {
    try {
      if (local_matrix.local_payload_digest() != BitwiseComplexDigest(
              local_matrix.local_payload().data(),
              local_matrix.local_payload().size())) {
        status = LocalFailure(inverse_plan, DistributedFailureCode::kShape,
                              direction);
      } else if (!PayloadFinite(local_matrix.local_payload().data(),
                                local_matrix.local_payload().size())) {
        status = LocalFailure(inverse_plan, DistributedFailureCode::kNonFinite,
                              direction);
      }
    } catch (const std::exception &) {
      status = LocalFailure(inverse_plan, DistributedFailureCode::kResource,
                            direction);
    }
  }
  if (status.ok() && (!LocalRoundLimitFits(inverse_plan, direction) ||
                      !NativeWindowStorageFits(inverse_plan, transport))) {
    status = LocalFailure(inverse_plan, DistributedFailureCode::kResource,
                          direction);
  }
  std::optional<PersistentTensorLayoutV1> successor_layout;
  if (status.ok()) {
    try {
      const auto built = BuildPersistentTensorLayoutSuccessorV1(
          inverse_plan.source_layout(), successor_generation);
      successor_layout.emplace(built);
    } catch (const sam::local::LocalInputError &) {
      status = LocalFailure(inverse_plan, DistributedFailureCode::kShape,
                            direction);
    } catch (const std::exception &) {
      status = LocalFailure(inverse_plan, DistributedFailureCode::kResource,
                            direction);
    }
  }
  std::optional<PersistentDistributedTensor> candidate;
  std::optional<sam::local::MemoryReservation> workspace_lease;
  std::optional<RemoteMatrixStaging> remote_staging;
  std::unique_ptr<RedistributionProvider> provider;
  std::optional<FixedTranscriptBatchWorkspace> workspace;
  std::size_t self_elements = 0;
  if (status.ok()) {
    try {
      const auto candidate_elements = inverse_plan.local_element_count(
          PersistentRedistributionDirection::kTensorToMatrix);
      const auto candidate_bytes = sam::local::CheckedMultiply(
          {candidate_elements, sizeof(sam::Complex)});
      const auto workspace_bytes = inverse_plan.execution_workspace_bytes();
      std::optional<LeasedBuffer<sam::Complex>> candidate_payload;
      if (consuming_owner != nullptr) {
        if (reservation.has_value() ||
            candidate_elements != local_matrix.local_payload().size()) {
          throw sam::local::LocalInputError(
              "consuming inverse redistribution geometry is inconsistent");
        }
        workspace_lease.emplace(
            ledger->ReserveWorkspace(workspace_bytes));
        remote_staging.emplace(
            StageRemoteMatrixElements(local_matrix, inverse_plan, ledger));
        auto *owned_payload =
            detail::PersistentMatrixInverseOwnershipAccess::MutablePayload(
                consuming_owner);
        self_elements = PermuteSelfMatrixElementsInPlace(
            inverse_plan, owned_payload, ledger);
        candidate_payload.emplace(
            detail::PersistentMatrixInverseOwnershipAccess::TakePayload(
                consuming_owner));
      } else if (reservation.has_value()) {
        if (reservation->candidate.kind() !=
                sam::local::MemoryKind::kResident ||
            reservation->candidate.bytes() != candidate_bytes ||
            !reservation->candidate.BelongsTo(ledger) ||
            reservation->workspace.kind() !=
                sam::local::MemoryKind::kWorkspace ||
            reservation->workspace.bytes() != workspace_bytes ||
            !reservation->workspace.BelongsTo(ledger)) {
          throw sam::local::LocalInputError(
              "inverse redistribution reservation is inconsistent");
        }
        candidate_payload.emplace(std::move(reservation->candidate),
                                  candidate_elements);
        workspace_lease.emplace(std::move(reservation->workspace));
      } else {
        candidate_payload.emplace(ledger, candidate_elements);
        workspace_lease.emplace(
            ledger->ReserveWorkspace(workspace_bytes));
      }
      candidate.emplace(BuildPersistentDistributedTensor(
          *successor_layout, inverse_plan.operation().logical_rank,
          std::move(*candidate_payload)));
      if (consuming_owner == nullptr) {
        const auto self_status = CopySelfRoutes(
            inverse_plan, direction, local_matrix.local_payload().values(),
            &candidate->local_payload(), &self_elements);
        if (self_status != DistributedFailureCode::kNone) {
          status = LocalFailure(inverse_plan, self_status, direction);
        }
      }
      if (status.ok() &&
          self_elements !=
              inverse_plan
                  .peer_summary(direction,
                                inverse_plan.operation().logical_rank)
                  .inbound_element_count) {
        status = LocalFailure(inverse_plan,
                              DistributedFailureCode::kProtocolMismatch,
                              direction);
      }
      if (status.ok()) {
        const auto *read = consuming_owner == nullptr
                               ? &local_matrix.local_payload().values()
                               : &candidate->local_payload().values();
        const auto *staged = remote_staging.has_value()
                                 ? &remote_staging->payload.values()
                                 : nullptr;
        auto peer_bases = remote_staging.has_value()
                              ? std::move(remote_staging->peer_bases)
                              : std::vector<std::size_t>{};
        provider = std::make_unique<RedistributionProvider>(
            inverse_plan, direction, read,
            &candidate->local_payload(), intent, successor_generation,
            self_elements, staged, std::move(peer_bases));
        workspace.emplace(PrepareFixedTranscriptBatchWorkspace(intent));
      }
    } catch (const std::exception &) {
      status = LocalFailure(inverse_plan, DistributedFailureCode::kResource,
                            direction);
      provider.reset();
      workspace.reset();
      candidate.reset();
      remote_staging.reset();
      workspace_lease.reset();
    }
  }
  TerminalValidatingTransport validating_transport(&transport, provider.get());
  auto result = RunFixedTranscriptBatch(validating_transport, intent,
                                         provider.get(),
                                         std::move(workspace), status);
  if (observation != nullptr) observation->batch = result.statistics;
  if (!result.agreed_status.ok()) ThrowFailure(result.agreed_status);
  if (!candidate.has_value() || provider == nullptr ||
      !provider->terminal_valid()) {
    throw sam::local::InternalFault(
        "persistent tensor terminal validation was not completed");
  }
  return std::move(*candidate);
}

}  // namespace

PersistentDistributedTensor ExecuteMatrixToPersistentTensor(
    const PersistentDistributedMatrix &local_matrix,
    const PersistentMatrixRedistributionPlan &inverse_plan,
    std::uint64_t successor_generation,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport,
    std::optional<PersistentRedistributionReservation> reservation,
    PersistentRedistributionExecutionObservation *observation) {
  return ExecuteMatrixToPersistentTensorImpl(
      local_matrix, nullptr, inverse_plan, successor_generation, ledger,
      transport, std::move(reservation), observation);
}

PersistentDistributedTensor ExecuteMatrixToPersistentTensorConsuming(
    PersistentDistributedMatrix &&local_matrix,
    const PersistentMatrixRedistributionPlan &inverse_plan,
    std::uint64_t successor_generation,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport) {
  const auto matrix_elements = local_matrix.local_payload().size();
  const auto tensor_elements = inverse_plan.local_element_count(
      PersistentRedistributionDirection::kTensorToMatrix);
  if (matrix_elements != tensor_elements) {
    return ExecuteMatrixToPersistentTensorImpl(
        local_matrix, nullptr, inverse_plan, successor_generation, ledger,
        transport, std::nullopt, nullptr);
  }
  return ExecuteMatrixToPersistentTensorImpl(
      local_matrix, &local_matrix, inverse_plan, successor_generation, ledger,
      transport, std::nullopt, nullptr);
}

}  // namespace sam::distributed

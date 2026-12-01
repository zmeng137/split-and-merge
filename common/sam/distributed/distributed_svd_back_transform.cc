#include "distributed/distributed_svd_back_transform.h"

#include "distributed/collective_transport.h"
#include "distributed/fixed_partition_execution_schedule.h"
#include "distributed/local_core_svd_execution.h"
#include "local/local_errors.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
constexpr std::uint64_t kFoldedMetadataMagic =
    UINT64_C(0x53414d464f4c4431);
constexpr std::uint64_t kFoldedMetadataVersion = 1;
constexpr std::size_t kFoldedMetadataWords = 16;

void HashByte(std::uint64_t *hash, const std::uint8_t value) {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashU64(std::uint64_t *hash, std::uint64_t value) {
  for (std::size_t index = 0; index < sizeof(value); ++index) {
    HashByte(hash, static_cast<std::uint8_t>(value & 0xffU));
    value >>= 8U;
  }
}

void HashSize(std::uint64_t *hash, const std::size_t value) {
  HashU64(hash, static_cast<std::uint64_t>(value));
}

void HashString(std::uint64_t *hash, const std::string &value) {
  HashSize(hash, value.size());
  for (const unsigned char character : value) HashByte(hash, character);
}

void HashSizes(std::uint64_t *hash,
               const std::vector<std::size_t> &values) {
  HashSize(hash, values.size());
  for (const std::size_t value : values) HashSize(hash, value);
}

void HashShape(std::uint64_t *hash,
               const std::array<std::size_t, 2> shape) {
  HashSize(hash, shape[0]);
  HashSize(hash, shape[1]);
}

void HashFoldSegments(
    std::uint64_t *hash,
    const std::vector<DistributedFoldedSvdBackTransformSegment> &segments) {
  HashSize(hash, segments.size());
  for (const auto &segment : segments) {
    HashSize(hash, segment.source_logical_rank);
    HashSize(hash, segment.destination_logical_rank);
    HashSize(hash, segment.source_element_offset);
    HashSize(hash, segment.destination_element_offset);
    HashSize(hash, segment.element_count);
    HashSize(hash, segment.ordinal);
  }
}

template <typename EmitCoordinates>
std::vector<DistributedFoldedSvdBackTransformSegment> BuildFoldSegments(
    const std::array<std::size_t, 2> source_shape,
    const std::array<std::size_t, 2> source_grid,
    const std::array<std::size_t, 2> source_tile,
    const std::vector<std::size_t> &source_ranks,
    const std::array<std::size_t, 2> destination_shape,
    const std::array<std::size_t, 2> destination_grid,
    const std::array<std::size_t, 2> destination_tile,
    const std::vector<std::size_t> &destination_ranks,
    const std::size_t maximum_chunk_elements,
    EmitCoordinates emit_coordinates) {
  std::vector<std::vector<bool>> source_seen(source_ranks.size());
  std::vector<std::vector<bool>> destination_seen(destination_ranks.size());
  for (const std::size_t logical_rank : source_ranks) {
    if (logical_rank >= source_seen.size()) {
      throw sam::local::LocalInputError(
          "folded source rank order is not logical-rank complete");
    }
    source_seen[logical_rank].resize(BlockCyclicLocalElementCount(
        source_shape, source_grid, source_tile, source_ranks, logical_rank));
  }
  for (const std::size_t logical_rank : destination_ranks) {
    if (logical_rank >= destination_seen.size()) {
      throw sam::local::LocalInputError(
          "folded destination rank order is not logical-rank complete");
    }
    destination_seen[logical_rank].resize(BlockCyclicLocalElementCount(
        destination_shape, destination_grid, destination_tile,
        destination_ranks, logical_rank));
  }

  std::vector<DistributedFoldedSvdBackTransformSegment> segments;
  std::size_t covered = 0;
  const auto append = [&](const std::size_t source_row,
                          const std::size_t source_column,
                          const std::size_t destination_row,
                          const std::size_t destination_column) {
    const auto source = LocateBlockCyclicElement(
        source_shape, source_grid, source_tile, source_ranks,
        source_row, source_column);
    const auto destination = LocateBlockCyclicElement(
        destination_shape, destination_grid, destination_tile,
        destination_ranks, destination_row, destination_column);
    if (source.logical_rank >= source_seen.size() ||
        destination.logical_rank >= destination_seen.size() ||
        source.local_element_offset >= source_seen[source.logical_rank].size() ||
        destination.local_element_offset >=
            destination_seen[destination.logical_rank].size() ||
        source_seen[source.logical_rank][source.local_element_offset] ||
        destination_seen[destination.logical_rank]
                        [destination.local_element_offset]) {
      throw sam::local::InternalFault(
          "folded coordinate coverage is not one-to-one");
    }
    source_seen[source.logical_rank][source.local_element_offset] = true;
    destination_seen[destination.logical_rank]
                    [destination.local_element_offset] = true;
    covered = sam::local::CheckedAdd({covered, std::size_t{1}});

    const bool extend =
        !segments.empty() &&
        segments.back().source_logical_rank == source.logical_rank &&
        segments.back().destination_logical_rank == destination.logical_rank &&
        segments.back().element_count < maximum_chunk_elements &&
        segments.back().source_element_offset <= source.local_element_offset &&
        segments.back().destination_element_offset <=
            destination.local_element_offset &&
        source.local_element_offset -
                segments.back().source_element_offset ==
            segments.back().element_count &&
        destination.local_element_offset -
                segments.back().destination_element_offset ==
            segments.back().element_count;
    if (extend) {
      ++segments.back().element_count;
    } else {
      segments.push_back(
          {source.logical_rank, destination.logical_rank,
           source.local_element_offset, destination.local_element_offset,
           1, segments.size()});
    }
  };
  emit_coordinates(append);

  const std::size_t expected =
      sam::local::CheckedMultiply({source_shape[0], source_shape[1]});
  if (expected !=
          sam::local::CheckedMultiply(
              {destination_shape[0], destination_shape[1]}) ||
      covered != expected) {
    throw sam::local::InternalFault(
        "folded coordinate coverage has the wrong global size");
  }
  for (const auto &rank_seen : source_seen) {
    if (std::find(rank_seen.begin(), rank_seen.end(), false) !=
        rank_seen.end()) {
      throw sam::local::InternalFault(
          "folded coordinate coverage omits a source element");
    }
  }
  for (const auto &rank_seen : destination_seen) {
    if (std::find(rank_seen.begin(), rank_seen.end(), false) !=
        rank_seen.end()) {
      throw sam::local::InternalFault(
          "folded coordinate coverage omits a destination element");
    }
  }
  return segments;
}

struct BackTransformTailResult {
  RankLocalBackTransformResult left;
  std::vector<double> singular_values;
  RankLocalBackTransformResult right;
  sam::local::TruncationDecision decision;
  sam::local::MemoryReservation left_reservation;
  sam::local::MemoryReservation spectrum_reservation;
  sam::local::MemoryReservation right_reservation;
};

struct BackTransformTailPreparation {
  RankLocalBackTransformInput left_input;
  RankLocalBackTransformInput right_input;
  std::size_t left_bytes;
  std::size_t spectrum_bytes;
  std::size_t right_bytes;
};

struct BackTransformTailReservations {
  sam::local::MemoryReservation left;
  sam::local::MemoryReservation spectrum;
  sam::local::MemoryReservation right;
};

static_assert(
    std::is_nothrow_move_constructible<BackTransformTailReservations>::value,
    "pre-reserved tail leases must move without a post-agreement failure");

BackTransformTailPreparation PrepareBackTransformTail(
    const std::size_t logical_rank, const std::size_t retained_rank,
    const std::vector<sam::Complex> &local_u,
    const std::vector<double> &singular_values,
    const std::vector<sam::Complex> &local_vh,
    const sam::local::TruncationDecision &decision,
    const std::uint64_t expected_u_checksum,
    const std::uint64_t expected_vh_checksum,
    const std::array<std::size_t, 2> left_input_shape,
    const std::array<std::size_t, 2> left_output_shape,
    const std::array<std::size_t, 2> right_input_shape,
    const std::array<std::size_t, 2> right_output_shape,
    const std::size_t expected_left_elements,
    const std::size_t expected_right_elements,
    const std::size_t expected_resident_bytes,
    const OrthogonalizationPlan &left_plan,
    const OrthogonalizationPlan &right_plan) {
  if (retained_rank == 0 || singular_values.size() != retained_rank ||
      decision.retained_rank() != retained_rank ||
      ComputeComplex128Checksum(local_u) != expected_u_checksum ||
      ComputeComplex128Checksum(local_vh) != expected_vh_checksum) {
    throw sam::local::LocalInputError(
        "back-transform retained input binding is inconsistent");
  }
  for (const double value : singular_values) {
    if (!std::isfinite(value) || value < 0.0) {
      throw sam::local::NumericalFailure(
          "distributed back-transform spectrum is invalid");
    }
  }
  const std::size_t expected_bytes = sam::local::CheckedAdd({
      sam::local::CheckedMultiply(
          {sam::local::CheckedAdd(
               {expected_left_elements, expected_right_elements}),
           sizeof(sam::Complex)}),
      sam::local::CheckedMultiply({retained_rank, sizeof(double)})});
  if (expected_bytes != expected_resident_bytes) {
    throw sam::local::InternalFault(
        "distributed back-transform byte plan is inconsistent");
  }

  const auto left_input = BuildRankLocalBackTransformInput(
      left_plan, logical_rank, left_input_shape, left_output_shape, local_u);
  const auto right_input = BuildRankLocalBackTransformInput(
      right_plan, logical_rank, right_input_shape, right_output_shape,
      local_vh);
  if (left_input.expected_output_elements() != expected_left_elements ||
      right_input.expected_output_elements() != expected_right_elements) {
    throw sam::local::InternalFault(
        "distributed back-transform output plan is inconsistent");
  }

  const auto left_bytes = sam::local::CheckedMultiply(
      {expected_left_elements, sizeof(sam::Complex)});
  const auto spectrum_bytes = sam::local::CheckedMultiply(
      {retained_rank, sizeof(double)});
  const auto right_bytes = sam::local::CheckedMultiply(
      {expected_right_elements, sizeof(sam::Complex)});
  return {left_input, right_input, left_bytes, spectrum_bytes, right_bytes};
}

BackTransformTailResult ExecuteBackTransformTail(
    const BackTransformTailPreparation &preparation,
    const std::size_t logical_rank,
    const std::vector<double> &singular_values,
    const sam::local::TruncationDecision &decision,
    const std::size_t expected_left_elements,
    const std::size_t expected_right_elements,
    const DistributedOrthogonalizationResult &left_factors,
    const DistributedOrthogonalizationResult &right_factors,
    const DistributedOrthogonalizationBackend &left_backend,
    const DistributedOrthogonalizationBackend &right_backend,
    const OrthogonalizationPlan &left_plan,
    const OrthogonalizationPlan &right_plan,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    std::optional<BackTransformTailReservations> reservations) {
  if (!reservations.has_value()) {
    if (ledger == nullptr) {
      throw sam::local::LocalInputError(
          "distributed back-transform requires a memory ledger");
    }
    reservations.emplace(BackTransformTailReservations{
        ledger->ReserveResident(preparation.left_bytes),
        ledger->ReserveResident(preparation.spectrum_bytes),
        ledger->ReserveResident(preparation.right_bytes)});
  }
  auto left = left_backend.Apply(
      left_factors.implicit_factor(), preparation.left_input, left_plan);
  if (left.plan_fingerprint() != left_plan.fingerprint() ||
      left.logical_rank() != logical_rank ||
      left.local_payload().size() != expected_left_elements ||
      left.checksum() != ComputeComplex128Checksum(left.local_payload())) {
    throw sam::local::InternalFault(
        "left distributed back-transform result is inconsistent");
  }
  auto right = right_backend.Apply(
      right_factors.implicit_factor(), preparation.right_input, right_plan);
  if (right.plan_fingerprint() != right_plan.fingerprint() ||
      right.logical_rank() != logical_rank ||
      right.local_payload().size() != expected_right_elements ||
      right.checksum() != ComputeComplex128Checksum(right.local_payload())) {
    throw sam::local::InternalFault(
        "right distributed back-transform result is inconsistent");
  }
  return {std::move(left), singular_values, std::move(right), decision,
          std::move(reservations->left),
          std::move(reservations->spectrum),
          std::move(reservations->right)};
}

DistributedFailureCode FoldedFailureCodeForCurrentException() noexcept {
  try {
    throw;
  } catch (const sam::local::ResourceLimit &) {
    return DistributedFailureCode::kResource;
  } catch (const std::bad_alloc &) {
    return DistributedFailureCode::kResource;
  } catch (const sam::local::NumericalFailure &) {
    return DistributedFailureCode::kNonFinite;
  } catch (const sam::local::LocalInputError &) {
    return DistributedFailureCode::kShape;
  } catch (const sam::local::InternalFault &) {
    return DistributedFailureCode::kProtocolMismatch;
  } catch (...) {
    return DistributedFailureCode::kTransportFatal;
  }
}

[[noreturn]] void ThrowFoldedAgreedFailure(
    const DistributedFailureRecord &failure, const char *site) {
  switch (failure.code()) {
    case DistributedFailureCode::kResource:
      throw sam::local::ResourceLimit(site);
    case DistributedFailureCode::kNonFinite:
    case DistributedFailureCode::kBackend:
      throw sam::local::NumericalFailure(site);
    case DistributedFailureCode::kShape:
      throw sam::local::LocalInputError(site);
    case DistributedFailureCode::kProtocolMismatch:
    case DistributedFailureCode::kTransportFatal:
      throw sam::local::InternalFault(site);
    case DistributedFailureCode::kNone:
      throw sam::local::InternalFault(
          "folded back-transform attempted to throw success");
  }
  throw sam::local::InternalFault(
      "folded back-transform received an unknown failure code");
}

void RequireFoldedAgreedSuccess(const DistributedFailureRecord &local,
                                const DistributedFailureRecord &agreed,
                                const char *site) {
  if (!local.ok() && agreed.ok()) {
    throw sam::local::InternalFault(
        "folded back-transform agreement lost a local failure");
  }
  if (!agreed.ok()) ThrowFoldedAgreedFailure(agreed, site);
}

std::vector<DistributedFoldedSvdBackTransformRankMemory>
BuildFoldedRankMemoryGeometry(
    const DistributedSvdExecutionPlan &source,
    const OrthogonalizationPlan &left, const OrthogonalizationPlan &right,
    std::size_t retained_rank,
    const std::array<std::size_t, 2> &left_input_shape,
    const std::array<std::size_t, 2> &left_output_shape,
    const std::array<std::size_t, 2> &right_input_shape,
    const std::array<std::size_t, 2> &right_output_shape,
    const std::vector<DistributedFoldedSvdBackTransformSegment> &left_segments,
    const std::vector<DistributedFoldedSvdBackTransformSegment> &right_segments) {
  std::vector<DistributedFoldedSvdBackTransformRankMemory> rank_memory(
      source.rank_order().size());
  for (const std::size_t logical_rank : source.rank_order()) {
    const std::size_t left_input = BlockCyclicLocalElementCount(
        left_input_shape, left.process_grid(), left.tile_shape(),
        left.rank_order(), logical_rank);
    const std::size_t right_input = BlockCyclicLocalElementCount(
        right_input_shape, right.process_grid(), right.tile_shape(),
        right.rank_order(), logical_rank);
    const std::size_t left_output = BlockCyclicLocalElementCount(
        left_output_shape, left.process_grid(), left.tile_shape(),
        left.rank_order(), logical_rank);
    const std::size_t right_output = BlockCyclicLocalElementCount(
        right_output_shape, right.process_grid(), right.tile_shape(),
        right.rank_order(), logical_rank);
    std::size_t staging_elements = 0;
    for (const auto &segment : left_segments) {
      if (segment.source_logical_rank == logical_rank) {
        staging_elements = std::max(staging_elements, segment.element_count);
      }
    }
    for (const auto &segment : right_segments) {
      if (segment.source_logical_rank == logical_rank) {
        staging_elements = std::max(staging_elements, segment.element_count);
      }
    }
    const std::size_t fold_input_bytes = sam::local::CheckedMultiply(
        {sam::local::CheckedAdd({left_input, right_input}),
         sizeof(sam::Complex)});
    constexpr std::size_t kMetadataWords = 16;
    const std::size_t transport_staging_bytes = sam::local::CheckedAdd({
        sam::local::CheckedMultiply({staging_elements, sizeof(sam::Complex)}),
        sam::local::CheckedMultiply({kMetadataWords, sizeof(std::uint64_t)}),
        sam::local::CheckedMultiply(
            {source.rank_order().size(), kMetadataWords,
             sizeof(std::uint64_t)})});
    const std::size_t apply_output_bytes = sam::local::CheckedMultiply(
        {sam::local::CheckedAdd({left_output, right_output}),
         sizeof(sam::Complex)});
    const std::size_t candidate_tail_resident_bytes = sam::local::CheckedAdd(
        {apply_output_bytes,
         sam::local::CheckedMultiply({retained_rank, sizeof(double)})});
    const std::size_t workspace_bytes = sam::local::CheckedAdd(
        {fold_input_bytes, transport_staging_bytes});
    rank_memory[logical_rank] = {
        fold_input_bytes, transport_staging_bytes, fold_input_bytes,
        apply_output_bytes, candidate_tail_resident_bytes, workspace_bytes,
        sam::local::CheckedAdd({workspace_bytes,
                                candidate_tail_resident_bytes})};
  }
  return rank_memory;
}

}  // namespace

class DistributedFoldedSvdBackTransformPlan::Impl {
 public:
  std::uint64_t schedule_fingerprint;
  std::uint64_t process_group_fingerprint;
  std::uint64_t state_generation;
  std::uint64_t left_event_id;
  std::uint64_t right_event_id;
  std::size_t retained_rank;
  std::size_t left_physical_extent;
  std::size_t right_physical_extent;
  std::size_t maximum_chunk_elements;
  std::array<std::size_t, 2> left_input_shape;
  std::array<std::size_t, 2> left_output_shape;
  std::array<std::size_t, 2> right_input_shape;
  std::array<std::size_t, 2> right_output_shape;
  std::vector<DistributedFoldedSvdBackTransformSegment> left_segments;
  std::vector<DistributedFoldedSvdBackTransformSegment> right_segments;
  std::vector<DistributedFoldedSvdBackTransformRankMemory> rank_memory;
  DistributedSvdExecutionPlan source_svd;
  DistributedSvdRetentionPlan retention;
  OrthogonalizationPlan left_plan;
  OrthogonalizationPlan right_plan;
  std::uint64_t fingerprint;
};

DistributedFoldedSvdBackTransformPlan::
    DistributedFoldedSvdBackTransformPlan(std::shared_ptr<const Impl> impl)
    : impl_(std::move(impl)) {}

std::uint64_t
DistributedFoldedSvdBackTransformPlan::schedule_fingerprint() const noexcept {
  return impl_->schedule_fingerprint;
}

std::uint64_t DistributedFoldedSvdBackTransformPlan::
source_svd_plan_fingerprint() const noexcept {
  return impl_->source_svd.fingerprint();
}

std::uint64_t DistributedFoldedSvdBackTransformPlan::
retention_plan_fingerprint() const noexcept {
  return impl_->retention.fingerprint();
}

std::uint64_t
DistributedFoldedSvdBackTransformPlan::left_plan_fingerprint() const noexcept {
  return impl_->left_plan.fingerprint();
}

std::uint64_t DistributedFoldedSvdBackTransformPlan::
right_plan_fingerprint() const noexcept {
  return impl_->right_plan.fingerprint();
}

std::uint64_t DistributedFoldedSvdBackTransformPlan::
process_group_fingerprint() const noexcept {
  return impl_->process_group_fingerprint;
}

const std::string &
DistributedFoldedSvdBackTransformPlan::process_group_id() const noexcept {
  return impl_->left_plan.process_group_id();
}

std::uint64_t
DistributedFoldedSvdBackTransformPlan::state_generation() const noexcept {
  return impl_->state_generation;
}

std::uint64_t
DistributedFoldedSvdBackTransformPlan::left_event_id() const noexcept {
  return impl_->left_event_id;
}

std::uint64_t
DistributedFoldedSvdBackTransformPlan::right_event_id() const noexcept {
  return impl_->right_event_id;
}

std::size_t
DistributedFoldedSvdBackTransformPlan::retained_rank() const noexcept {
  return impl_->retained_rank;
}

std::size_t DistributedFoldedSvdBackTransformPlan::
left_physical_extent() const noexcept {
  return impl_->left_physical_extent;
}

std::size_t DistributedFoldedSvdBackTransformPlan::
right_physical_extent() const noexcept {
  return impl_->right_physical_extent;
}

std::size_t DistributedFoldedSvdBackTransformPlan::
maximum_chunk_elements() const noexcept {
  return impl_->maximum_chunk_elements;
}

std::array<std::size_t, 2>
DistributedFoldedSvdBackTransformPlan::left_input_shape() const noexcept {
  return impl_->left_input_shape;
}

std::array<std::size_t, 2>
DistributedFoldedSvdBackTransformPlan::left_output_shape() const noexcept {
  return impl_->left_output_shape;
}

std::array<std::size_t, 2>
DistributedFoldedSvdBackTransformPlan::right_input_shape() const noexcept {
  return impl_->right_input_shape;
}

std::array<std::size_t, 2>
DistributedFoldedSvdBackTransformPlan::right_output_shape() const noexcept {
  return impl_->right_output_shape;
}

const std::vector<DistributedFoldedSvdBackTransformSegment> &
DistributedFoldedSvdBackTransformPlan::left_segments() const noexcept {
  return impl_->left_segments;
}

const std::vector<DistributedFoldedSvdBackTransformSegment> &
DistributedFoldedSvdBackTransformPlan::right_segments() const noexcept {
  return impl_->right_segments;
}

std::size_t DistributedFoldedSvdBackTransformPlan::
left_segment_phase_count() const noexcept {
  return impl_->left_segments.size();
}

std::size_t DistributedFoldedSvdBackTransformPlan::
right_segment_phase_count() const noexcept {
  return impl_->right_segments.size();
}

const std::vector<DistributedFoldedSvdBackTransformRankMemory> &
DistributedFoldedSvdBackTransformPlan::rank_memory() const noexcept {
  return impl_->rank_memory;
}

std::uint64_t
DistributedFoldedSvdBackTransformPlan::fingerprint() const noexcept {
  return impl_->fingerprint;
}

DistributedFoldedSvdBackTransformPlan
PlanFoldedDistributedSvdBackTransform(
    const FixedPartitionExecutionSchedule &schedule,
    const DistributedSvdRetentionPlan &retention,
    const std::size_t maximum_chunk_elements) {
  try {
    const auto *source_pointer = schedule.distributed_svd_plan();
    if (source_pointer == nullptr || schedule.local_core_gather() != nullptr ||
        maximum_chunk_elements == 0) {
      throw sam::local::LocalInputError(
          "folded distributed back-transform requires a distributed schedule");
    }
    const auto &source = *source_pointer;
    const auto &left = schedule.left_orthogonalization();
    const auto &right = schedule.right_orthogonalization();
    const std::size_t retained_rank = retention.decision().retained_rank();
    const std::size_t left_thin_rank = left.triangular_shape()[0];
    const std::size_t right_thin_rank = right.triangular_shape()[1];
    const auto source_shape = source.global_shape();
    if (left.side() != FactorizationSide::kLeftBoundaryQr ||
        right.side() != FactorizationSide::kRightBoundaryLq ||
        left_thin_rank == 0 || right_thin_rank == 0 ||
        left.implicit_shape()[1] != left_thin_rank ||
        right.implicit_shape()[0] != right_thin_rank ||
        source_shape != schedule.core_construction().core_shape() ||
        source_shape[0] % left_thin_rank != 0 ||
        source_shape[1] % right_thin_rank != 0 ||
        source.process_group_id() != left.process_group_id() ||
        source.process_group_id() != right.process_group_id() ||
        source.process_group_id() != schedule.placement().process_group_id() ||
        source.process_grid() != left.process_grid() ||
        source.process_grid() != right.process_grid() ||
        source.rank_order() != left.rank_order() ||
        source.rank_order() != right.rank_order() ||
        source.rank_order().size() != schedule.placement().ranks().size() ||
        retention.source_plan_fingerprint() != source.fingerprint() ||
        retention.decision().full_rank() != source.full_rank() ||
        retained_rank == 0 || retained_rank > source.full_rank() ||
        retention.u_elements_per_rank().size() != source.rank_order().size() ||
        retention.vh_elements_per_rank().size() != source.rank_order().size()) {
      throw sam::local::LocalInputError(
          "folded distributed back-transform plans are incompatible");
    }
    for (std::size_t logical_rank = 0;
         logical_rank < source.rank_order().size(); ++logical_rank) {
      if (source.rank_order()[logical_rank] != logical_rank) {
        throw sam::local::LocalInputError(
            "folded distributed back-transform needs complete logical ranks");
      }
    }

    const std::size_t left_physical_extent =
        source_shape[0] / left_thin_rank;
    const std::size_t right_physical_extent =
        source_shape[1] / right_thin_rank;
    const auto left_input_shape = std::array<std::size_t, 2>{
        left_thin_rank,
        sam::local::CheckedMultiply({left_physical_extent, retained_rank})};
    const auto left_output_shape = std::array<std::size_t, 2>{
        left.implicit_shape()[0], left_input_shape[1]};
    const auto right_input_shape = std::array<std::size_t, 2>{
        sam::local::CheckedMultiply({retained_rank,
                                     right_physical_extent}),
        right_thin_rank};
    const auto right_output_shape = std::array<std::size_t, 2>{
        right_input_shape[0], right.implicit_shape()[1]};
    const auto left_segments = BuildFoldSegments(
        {source_shape[0], retained_rank}, source.process_grid(),
        source.tile_shape(), source.rank_order(), left_input_shape,
        left.process_grid(), left.tile_shape(), left.rank_order(),
        maximum_chunk_elements, [&](const auto &append) {
          for (std::size_t a = 0; a < left_thin_rank; ++a) {
            for (std::size_t p = 0; p < left_physical_extent; ++p) {
              for (std::size_t s = 0; s < retained_rank; ++s) {
                append(a * left_physical_extent + p, s,
                       a, p * retained_rank + s);
              }
            }
          }
        });
    const auto right_segments = BuildFoldSegments(
        {retained_rank, source_shape[1]}, source.process_grid(),
        source.tile_shape(), source.rank_order(), right_input_shape,
        right.process_grid(), right.tile_shape(), right.rank_order(),
        maximum_chunk_elements, [&](const auto &append) {
          for (std::size_t s = 0; s < retained_rank; ++s) {
            for (std::size_t p = 0; p < right_physical_extent; ++p) {
              for (std::size_t b = 0; b < right_thin_rank; ++b) {
                append(s, p * right_thin_rank + b,
                       s * right_physical_extent + p, b);
              }
            }
          }
        });

    for (const std::size_t logical_rank : source.rank_order()) {
      const std::size_t expected_u = BlockCyclicLocalElementCount(
          {source_shape[0], retained_rank}, source.process_grid(),
          source.tile_shape(), source.rank_order(), logical_rank);
      const std::size_t expected_vh = BlockCyclicLocalElementCount(
          {retained_rank, source_shape[1]}, source.process_grid(),
          source.tile_shape(), source.rank_order(), logical_rank);
      if (retention.u_elements_per_rank()[logical_rank] != expected_u ||
          retention.vh_elements_per_rank()[logical_rank] != expected_vh) {
        throw sam::local::InternalFault(
            "folded retention footprint disagrees with its source layout");
      }
    }
    const auto rank_memory = BuildFoldedRankMemoryGeometry(
        source, left, right, retained_rank, left_input_shape, left_output_shape,
        right_input_shape, right_output_shape, left_segments, right_segments);

    std::uint64_t fingerprint = kFnvOffset;
    HashString(&fingerprint, "sam.distributed_folded_svd_back_transform.v1");
    HashU64(&fingerprint, schedule.fingerprint());
    HashU64(&fingerprint, schedule.placement().fingerprint());
    HashU64(&fingerprint, schedule.state_generation());
    HashU64(&fingerprint, schedule.events().left_back_transform);
    HashU64(&fingerprint, schedule.events().right_back_transform);
    HashU64(&fingerprint, source.fingerprint());
    HashU64(&fingerprint, retention.fingerprint());
    HashU64(&fingerprint, left.fingerprint());
    HashU64(&fingerprint, right.fingerprint());
    HashString(&fingerprint, source.process_group_id());
    HashSize(&fingerprint, retained_rank);
    HashSize(&fingerprint, left_physical_extent);
    HashSize(&fingerprint, right_physical_extent);
    HashSize(&fingerprint, maximum_chunk_elements);
    HashShape(&fingerprint, left_input_shape);
    HashShape(&fingerprint, left_output_shape);
    HashShape(&fingerprint, right_input_shape);
    HashShape(&fingerprint, right_output_shape);
    HashFoldSegments(&fingerprint, left_segments);
    HashFoldSegments(&fingerprint, right_segments);
    HashSize(&fingerprint, rank_memory.size());
    for (const auto &memory : rank_memory) {
      HashSize(&fingerprint, memory.fold_input_bytes);
      HashSize(&fingerprint, memory.transport_staging_bytes);
      HashSize(&fingerprint, memory.apply_input_bytes);
      HashSize(&fingerprint, memory.apply_output_bytes);
      HashSize(&fingerprint, memory.candidate_tail_resident_bytes);
      HashSize(&fingerprint, memory.workspace_bytes);
      HashSize(&fingerprint, memory.peak_bytes);
    }

    auto impl = std::shared_ptr<const DistributedFoldedSvdBackTransformPlan::Impl>(
        new DistributedFoldedSvdBackTransformPlan::Impl{
            schedule.fingerprint(), schedule.placement().fingerprint(),
            schedule.state_generation(),
            schedule.events().left_back_transform,
            schedule.events().right_back_transform, retained_rank,
            left_physical_extent, right_physical_extent,
            maximum_chunk_elements, left_input_shape, left_output_shape,
            right_input_shape, right_output_shape, left_segments,
            right_segments, std::move(rank_memory), source, retention,
            left, right, fingerprint});
    return DistributedFoldedSvdBackTransformPlan(std::move(impl));
  } catch (const std::bad_alloc &) {
    throw sam::local::ResourceLimit(
        "folded distributed back-transform planning allocation failed");
  }
}

std::vector<DistributedFoldedSvdBackTransformRankMemory>
PlanMaximumFoldedDistributedSvdBackTransformRankMemory(
    const FixedPartitionExecutionSchedule &schedule,
    const std::size_t retained_rank,
    const std::size_t maximum_chunk_elements) {
  try {
    const auto *source_pointer = schedule.distributed_svd_plan();
    if (source_pointer == nullptr || schedule.local_core_gather() != nullptr ||
        retained_rank == 0 || maximum_chunk_elements == 0) {
      throw sam::local::LocalInputError(
          "maximum folded memory requires a distributed schedule");
    }
    const auto &source = *source_pointer;
    const auto &left = schedule.left_orthogonalization();
    const auto &right = schedule.right_orthogonalization();
    const auto source_shape = source.global_shape();
    const std::size_t left_thin_rank = left.triangular_shape()[0];
    const std::size_t right_thin_rank = right.triangular_shape()[1];
    if (left.side() != FactorizationSide::kLeftBoundaryQr ||
        right.side() != FactorizationSide::kRightBoundaryLq ||
        left_thin_rank == 0 || right_thin_rank == 0 ||
        left.implicit_shape()[1] != left_thin_rank ||
        right.implicit_shape()[0] != right_thin_rank ||
        source_shape != schedule.core_construction().core_shape() ||
        source_shape[0] % left_thin_rank != 0 ||
        source_shape[1] % right_thin_rank != 0 ||
        retained_rank > source.full_rank() ||
        source.process_group_id() != left.process_group_id() ||
        source.process_group_id() != right.process_group_id() ||
        source.process_group_id() != schedule.placement().process_group_id() ||
        source.process_grid() != left.process_grid() ||
        source.process_grid() != right.process_grid() ||
        source.rank_order() != left.rank_order() ||
        source.rank_order() != right.rank_order()) {
      throw sam::local::LocalInputError(
          "maximum folded memory geometry is incompatible");
    }
    const std::size_t left_physical_extent = source_shape[0] / left_thin_rank;
    const std::size_t right_physical_extent = source_shape[1] / right_thin_rank;
    const auto left_input_shape = std::array<std::size_t, 2>{
        left_thin_rank,
        sam::local::CheckedMultiply({left_physical_extent, retained_rank})};
    const auto left_output_shape = std::array<std::size_t, 2>{
        left.implicit_shape()[0], left_input_shape[1]};
    const auto right_input_shape = std::array<std::size_t, 2>{
        sam::local::CheckedMultiply({retained_rank, right_physical_extent}),
        right_thin_rank};
    const auto right_output_shape = std::array<std::size_t, 2>{
        right_input_shape[0], right.implicit_shape()[1]};
    const auto left_segments = BuildFoldSegments(
        {source_shape[0], retained_rank}, source.process_grid(),
        source.tile_shape(), source.rank_order(), left_input_shape,
        left.process_grid(), left.tile_shape(), left.rank_order(),
        maximum_chunk_elements, [&](const auto &append) {
          for (std::size_t a = 0; a < left_thin_rank; ++a) {
            for (std::size_t p = 0; p < left_physical_extent; ++p) {
              for (std::size_t s = 0; s < retained_rank; ++s) {
                append(a * left_physical_extent + p, s, a,
                       p * retained_rank + s);
              }
            }
          }
        });
    const auto right_segments = BuildFoldSegments(
        {retained_rank, source_shape[1]}, source.process_grid(),
        source.tile_shape(), source.rank_order(), right_input_shape,
        right.process_grid(), right.tile_shape(), right.rank_order(),
        maximum_chunk_elements, [&](const auto &append) {
          for (std::size_t s = 0; s < retained_rank; ++s) {
            for (std::size_t p = 0; p < right_physical_extent; ++p) {
              for (std::size_t b = 0; b < right_thin_rank; ++b) {
                append(s, p * right_thin_rank + b,
                       s * right_physical_extent + p, b);
              }
            }
          }
        });
    return BuildFoldedRankMemoryGeometry(
        source, left, right, retained_rank, left_input_shape, left_output_shape,
        right_input_shape, right_output_shape, left_segments, right_segments);
  } catch (const std::bad_alloc &) {
    throw sam::local::ResourceLimit(
        "maximum folded memory planning allocation failed");
  }
}

DistributedSvdBackTransformPlan::DistributedSvdBackTransformPlan(
    const OrthogonalizationPlan &left,
    const OrthogonalizationPlan &right,
    const DistributedSvdExecutionPlan &source_svd,
    const DistributedSvdRetentionPlan &retention,
    std::vector<std::size_t> left_elements_per_rank,
    std::vector<std::size_t> right_elements_per_rank,
    std::vector<std::size_t> resident_bytes_per_rank,
    const std::uint64_t fingerprint)
    : left_plan_fingerprint_(left.fingerprint()),
      right_plan_fingerprint_(right.fingerprint()),
      source_svd_plan_fingerprint_(source_svd.fingerprint()),
      retention_plan_fingerprint_(retention.fingerprint()),
      process_group_id_(left.process_group_id()),
      process_grid_(source_svd.process_grid()),
      tile_shape_(source_svd.tile_shape()),
      rank_order_(source_svd.rank_order()),
      retained_rank_(retention.decision().retained_rank()),
      left_elements_per_rank_(std::move(left_elements_per_rank)),
      right_elements_per_rank_(std::move(right_elements_per_rank)),
      resident_bytes_per_rank_(std::move(resident_bytes_per_rank)),
      fingerprint_(fingerprint) {}

std::uint64_t DistributedSvdBackTransformPlan::left_plan_fingerprint()
    const noexcept {
  return left_plan_fingerprint_;
}

std::uint64_t DistributedSvdBackTransformPlan::right_plan_fingerprint()
    const noexcept {
  return right_plan_fingerprint_;
}

std::uint64_t
DistributedSvdBackTransformPlan::source_svd_plan_fingerprint() const noexcept {
  return source_svd_plan_fingerprint_;
}

std::uint64_t DistributedSvdBackTransformPlan::retention_plan_fingerprint()
    const noexcept {
  return retention_plan_fingerprint_;
}

const std::vector<std::size_t> &
DistributedSvdBackTransformPlan::left_elements_per_rank() const noexcept {
  return left_elements_per_rank_;
}

const std::vector<std::size_t> &
DistributedSvdBackTransformPlan::right_elements_per_rank() const noexcept {
  return right_elements_per_rank_;
}

const std::vector<std::size_t> &
DistributedSvdBackTransformPlan::resident_bytes_per_rank() const noexcept {
  return resident_bytes_per_rank_;
}

std::uint64_t DistributedSvdBackTransformPlan::fingerprint() const noexcept {
  return fingerprint_;
}

DistributedSvdBackTransformPlan PlanDistributedSvdBackTransform(
    const OrthogonalizationPlan &left,
    const OrthogonalizationPlan &right,
    const DistributedSvdExecutionPlan &source_svd,
    const DistributedSvdRetentionPlan &retention) {
  const auto expected_core_shape = std::array<std::size_t, 2>{
      left.triangular_shape()[0], right.triangular_shape()[1]};
  if (left.side() != FactorizationSide::kLeftBoundaryQr ||
      right.side() != FactorizationSide::kRightBoundaryLq ||
      left.process_group_id() != right.process_group_id() ||
      left.process_grid() != right.process_grid() ||
      left.tile_shape() != right.tile_shape() ||
      left.rank_order() != right.rank_order() ||
      source_svd.process_group_id() != left.process_group_id() ||
      source_svd.global_shape() != expected_core_shape ||
      source_svd.process_grid() != left.process_grid() ||
      source_svd.tile_shape() != left.tile_shape() ||
      source_svd.rank_order() != left.rank_order() ||
      retention.source_plan_fingerprint() != source_svd.fingerprint() ||
      retention.decision().full_rank() != source_svd.full_rank() ||
      retention.decision().retained_rank() == 0 ||
      retention.decision().retained_rank() > source_svd.full_rank()) {
    throw sam::local::LocalInputError(
        "distributed back-transform plans are incompatible");
  }

  const std::size_t retained_rank = retention.decision().retained_rank();
  std::vector<std::size_t> left_elements(source_svd.rank_order().size());
  std::vector<std::size_t> right_elements(source_svd.rank_order().size());
  std::vector<std::size_t> resident_bytes(source_svd.rank_order().size());
  for (const std::size_t logical_rank : source_svd.rank_order()) {
    const auto left_shape = BuildBlockCyclicLocalMatrixShape(
        {left.implicit_shape()[0], retained_rank}, source_svd.process_grid(),
        source_svd.tile_shape(), source_svd.rank_order(), logical_rank);
    const auto right_shape = BuildBlockCyclicLocalMatrixShape(
        {retained_rank, right.implicit_shape()[1]}, source_svd.process_grid(),
        source_svd.tile_shape(), source_svd.rank_order(), logical_rank);
    left_elements[logical_rank] = sam::local::CheckedMultiply(
        {left_shape.rows, left_shape.columns});
    right_elements[logical_rank] = sam::local::CheckedMultiply(
        {right_shape.rows, right_shape.columns});
    resident_bytes[logical_rank] = sam::local::CheckedAdd({
        sam::local::CheckedMultiply({
            sam::local::CheckedAdd({left_elements[logical_rank],
                                    right_elements[logical_rank]}),
            sizeof(sam::Complex)}),
        sam::local::CheckedMultiply({retained_rank, sizeof(double)})});
  }

  std::uint64_t fingerprint = kFnvOffset;
  HashString(&fingerprint, "sam.distributed_svd_back_transform.v1");
  HashU64(&fingerprint, left.fingerprint());
  HashU64(&fingerprint, right.fingerprint());
  HashU64(&fingerprint, source_svd.fingerprint());
  HashU64(&fingerprint, retention.fingerprint());
  HashString(&fingerprint, left.process_group_id());
  for (const auto value : source_svd.process_grid()) HashSize(&fingerprint, value);
  for (const auto value : source_svd.tile_shape()) HashSize(&fingerprint, value);
  HashSizes(&fingerprint, source_svd.rank_order());
  HashSize(&fingerprint, retained_rank);
  HashSizes(&fingerprint, left_elements);
  HashSizes(&fingerprint, right_elements);
  HashSizes(&fingerprint, resident_bytes);
  return DistributedSvdBackTransformPlan(
      left, right, source_svd, retention, std::move(left_elements),
      std::move(right_elements), std::move(resident_bytes), fingerprint);
}

DistributedSvdBackTransformCandidate::DistributedSvdBackTransformCandidate(
    const std::uint64_t plan_fingerprint, const std::size_t logical_rank,
    RankLocalBackTransformResult left,
    std::vector<double> singular_values,
    RankLocalBackTransformResult right,
    sam::local::TruncationDecision decision,
    sam::local::MemoryReservation left_reservation,
    sam::local::MemoryReservation spectrum_reservation,
    sam::local::MemoryReservation right_reservation)
    : plan_fingerprint_(plan_fingerprint),
      logical_rank_(logical_rank),
      left_reservation_(std::move(left_reservation)),
      left_(std::move(left)),
      spectrum_reservation_(std::move(spectrum_reservation)),
      singular_values_(std::move(singular_values)),
      right_reservation_(std::move(right_reservation)),
      right_(std::move(right)),
      decision_(std::move(decision)) {}

DistributedSvdBackTransformCandidate::DistributedSvdBackTransformCandidate(
    DistributedSvdBackTransformCandidate &&other) noexcept
    : plan_fingerprint_(other.plan_fingerprint_),
      logical_rank_(other.logical_rank_),
      left_reservation_(std::move(other.left_reservation_)),
      left_(std::move(other.left_)),
      spectrum_reservation_(std::move(other.spectrum_reservation_)),
      singular_values_(std::move(other.singular_values_)),
      right_reservation_(std::move(other.right_reservation_)),
      right_(std::move(other.right_)),
      decision_(std::move(other.decision_)) {}

DistributedSvdBackTransformCandidate &
DistributedSvdBackTransformCandidate::operator=(
    DistributedSvdBackTransformCandidate &&other) noexcept {
  if (this != &other) {
    plan_fingerprint_ = other.plan_fingerprint_;
    logical_rank_ = other.logical_rank_;
    left_ = std::move(other.left_);
    singular_values_ = std::move(other.singular_values_);
    right_ = std::move(other.right_);
    decision_ = std::move(other.decision_);
    left_reservation_ = std::move(other.left_reservation_);
    spectrum_reservation_ = std::move(other.spectrum_reservation_);
    right_reservation_ = std::move(other.right_reservation_);
  }
  return *this;
}

std::uint64_t DistributedSvdBackTransformCandidate::plan_fingerprint()
    const noexcept {
  return plan_fingerprint_;
}

std::uint64_t
DistributedSvdBackTransformCandidate::left_plan_fingerprint() const noexcept {
  return left_.plan_fingerprint();
}

std::uint64_t
DistributedSvdBackTransformCandidate::right_plan_fingerprint() const noexcept {
  return right_.plan_fingerprint();
}

std::size_t DistributedSvdBackTransformCandidate::logical_rank()
    const noexcept {
  return logical_rank_;
}

const std::vector<sam::Complex> &
DistributedSvdBackTransformCandidate::left_payload() const noexcept {
  return left_.local_payload();
}

const std::vector<double> &
DistributedSvdBackTransformCandidate::singular_values() const noexcept {
  return singular_values_;
}

const std::vector<sam::Complex> &
DistributedSvdBackTransformCandidate::right_payload() const noexcept {
  return right_.local_payload();
}

const sam::local::TruncationDecision &
DistributedSvdBackTransformCandidate::decision() const noexcept {
  return decision_;
}

std::array<std::size_t, 3>
DistributedSvdBackTransformCandidate::resident_component_bytes()
    const noexcept {
  return {
      left_.local_payload().size() * sizeof(sam::Complex),
      singular_values_.size() * sizeof(double),
      right_.local_payload().size() * sizeof(sam::Complex)};
}

std::uint64_t DistributedSvdBackTransformCandidate::left_checksum()
    const noexcept {
  return left_.checksum();
}

std::uint64_t DistributedSvdBackTransformCandidate::right_checksum()
    const noexcept {
  return right_.checksum();
}

DistributedSvdBackTransformCandidate ExecuteDistributedSvdBackTransform(
    const DistributedRetainedSvdResult &retained,
    const DistributedSvdBackTransformPlan &plan,
    const DistributedOrthogonalizationResult &left_factors,
    const DistributedOrthogonalizationResult &right_factors,
    const DistributedOrthogonalizationBackend &left_backend,
    const DistributedOrthogonalizationBackend &right_backend,
    const OrthogonalizationPlan &left_plan,
    const OrthogonalizationPlan &right_plan,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  const std::size_t logical_rank = retained.logical_rank();
  if (plan.left_plan_fingerprint_ != left_plan.fingerprint() ||
      plan.right_plan_fingerprint_ != right_plan.fingerprint() ||
      plan.source_svd_plan_fingerprint_ !=
          retained.source_plan_fingerprint() ||
      plan.retention_plan_fingerprint_ !=
          retained.retention_plan_fingerprint() ||
      logical_rank >= plan.rank_order_.size() ||
      logical_rank >= plan.resident_bytes_per_rank_.size() ||
      left_factors.implicit_factor().plan_fingerprint() !=
          plan.left_plan_fingerprint_ ||
      right_factors.implicit_factor().plan_fingerprint() !=
          plan.right_plan_fingerprint_ ||
      left_factors.implicit_factor().logical_rank() != logical_rank ||
      right_factors.implicit_factor().logical_rank() != logical_rank ||
      retained.decision().retained_rank() != plan.retained_rank_ ||
      retained.singular_values().size() != plan.retained_rank_ ||
      retained.local_u_checksum() !=
          ComputeComplex128Checksum(retained.local_u()) ||
      retained.local_vh_checksum() !=
          ComputeComplex128Checksum(retained.local_vh())) {
    throw sam::local::LocalInputError(
        "distributed back-transform call does not match its plan");
  }
  const auto preparation = PrepareBackTransformTail(
      logical_rank, plan.retained_rank_, retained.local_u(),
      retained.singular_values(), retained.local_vh(), retained.decision(),
      retained.local_u_checksum(), retained.local_vh_checksum(),
      {left_plan.implicit_shape()[1], plan.retained_rank_},
      {left_plan.implicit_shape()[0], plan.retained_rank_},
      {plan.retained_rank_, right_plan.implicit_shape()[0]},
      {plan.retained_rank_, right_plan.implicit_shape()[1]},
      plan.left_elements_per_rank_[logical_rank],
      plan.right_elements_per_rank_[logical_rank],
      plan.resident_bytes_per_rank_[logical_rank], left_plan, right_plan);
  auto tail = ExecuteBackTransformTail(
      preparation, logical_rank, retained.singular_values(),
      retained.decision(), plan.left_elements_per_rank_[logical_rank],
      plan.right_elements_per_rank_[logical_rank], left_factors,
      right_factors, left_backend, right_backend, left_plan, right_plan,
      ledger, std::nullopt);
  return DistributedSvdBackTransformCandidate(
      plan.fingerprint_, logical_rank, std::move(tail.left),
      std::move(tail.singular_values), std::move(tail.right),
      std::move(tail.decision), std::move(tail.left_reservation),
      std::move(tail.spectrum_reservation),
      std::move(tail.right_reservation));
}

DistributedSvdBackTransformCandidate
ExecuteFoldedDistributedSvdBackTransform(
    const DistributedRetainedSvdResult &retained,
    const DistributedFoldedSvdBackTransformPlan &plan,
    const DistributedOrthogonalizationResult &left_factors,
    const DistributedOrthogonalizationResult &right_factors,
    const DistributedOrthogonalizationBackend &left_backend,
    const DistributedOrthogonalizationBackend &right_backend,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  const auto &impl = *plan.impl_;
  const std::size_t logical_rank = retained.logical_rank();
  const auto &source = impl.source_svd;
  const auto &left_plan = impl.left_plan;
  const auto &right_plan = impl.right_plan;
  const auto operation_key = [&](const std::uint64_t event_id,
                                 const std::uint64_t phase_ordinal) {
    return BuildCollectiveOperationKey(
        {impl.process_group_fingerprint, impl.schedule_fingerprint,
         event_id, phase_ordinal, impl.state_generation});
  };
  constexpr std::uint64_t kSegmentSubphaseCount = 5;
  const auto segment_base_phase = [](const std::size_t ordinal) noexcept {
    return UINT64_C(1) + kSegmentSubphaseCount *
                             static_cast<std::uint64_t>(ordinal);
  };
  const auto coverage_phase = [](const auto &segments) noexcept {
    return UINT64_C(1) + kSegmentSubphaseCount *
                             static_cast<std::uint64_t>(segments.size());
  };
  const auto preflight_key = operation_key(impl.left_event_id, 0);

  struct LocalElementCounts {
    std::size_t left_input;
    std::size_t right_input;
    std::size_t left_output;
    std::size_t right_output;
  };
  LocalElementCounts local_elements{};
  std::size_t staging_elements = 0;
  DistributedFoldedSvdBackTransformRankMemory memory{};
  std::optional<sam::local::MemoryReservation> workspace;
  std::optional<sam::local::MemoryReservation> left_reservation;
  std::optional<sam::local::MemoryReservation> spectrum_reservation;
  std::optional<sam::local::MemoryReservation> right_reservation;
  std::vector<sam::Complex> local_left;
  std::vector<sam::Complex> local_right;
  std::vector<sam::Complex> staging;
  FixedMetadataWords local_metadata;
  DistributedFailureRecord local_preflight = NoDistributedFailure();
  try {
    if (ledger == nullptr ||
        retained.source_plan_fingerprint() != source.fingerprint() ||
        retained.retention_plan_fingerprint() !=
            impl.retention.fingerprint() ||
        retained.decision().retained_rank() != impl.retained_rank ||
        retained.singular_values().size() != impl.retained_rank ||
        logical_rank >= source.rank_order().size() ||
        logical_rank >= impl.rank_memory.size() ||
        transport.logical_rank() != logical_rank ||
        transport.logical_size() != source.rank_order().size() ||
        transport.process_group_fingerprint() !=
            impl.process_group_fingerprint ||
        left_factors.implicit_factor().plan_fingerprint() !=
            left_plan.fingerprint() ||
        right_factors.implicit_factor().plan_fingerprint() !=
            right_plan.fingerprint() ||
        left_factors.implicit_factor().logical_rank() != logical_rank ||
        right_factors.implicit_factor().logical_rank() != logical_rank ||
        retained.local_u().size() !=
            impl.retention.u_elements_per_rank()[logical_rank] ||
        retained.local_vh().size() !=
            impl.retention.vh_elements_per_rank()[logical_rank] ||
        retained.local_u_checksum() !=
            ComputeComplex128Checksum(retained.local_u()) ||
        retained.local_vh_checksum() !=
            ComputeComplex128Checksum(retained.local_vh())) {
      throw sam::local::LocalInputError(
          "folded distributed back-transform call does not match its plan");
    }
    const auto validate_segments = [](const auto &segments) {
      for (std::size_t index = 0; index < segments.size(); ++index) {
        if (segments[index].ordinal != index ||
            segments[index].ordinal >
                (std::numeric_limits<std::uint64_t>::max() - 5U) /
                    kSegmentSubphaseCount) {
          throw sam::local::InternalFault(
              "folded segment ordinal is not protocol representable");
        }
      }
    };
    validate_segments(impl.left_segments);
    validate_segments(impl.right_segments);
    local_elements = LocalElementCounts{
          BlockCyclicLocalElementCount(
              impl.left_input_shape, left_plan.process_grid(),
              left_plan.tile_shape(), left_plan.rank_order(), logical_rank),
          BlockCyclicLocalElementCount(
              impl.right_input_shape, right_plan.process_grid(),
              right_plan.tile_shape(), right_plan.rank_order(), logical_rank),
          BlockCyclicLocalElementCount(
              impl.left_output_shape, left_plan.process_grid(),
              left_plan.tile_shape(), left_plan.rank_order(), logical_rank),
          BlockCyclicLocalElementCount(
              impl.right_output_shape, right_plan.process_grid(),
              right_plan.tile_shape(), right_plan.rank_order(),
              logical_rank)};
    for (const auto &segment : impl.left_segments) {
      if (segment.source_logical_rank == logical_rank) {
        staging_elements = std::max(staging_elements, segment.element_count);
      }
    }
    for (const auto &segment : impl.right_segments) {
      if (segment.source_logical_rank == logical_rank) {
        staging_elements = std::max(staging_elements, segment.element_count);
      }
    }
    const std::size_t metadata_staging_bytes = sam::local::CheckedAdd({
      sam::local::CheckedMultiply(
          {kFoldedMetadataWords, sizeof(std::uint64_t)}),
      sam::local::CheckedMultiply(
          {source.rank_order().size(), kFoldedMetadataWords,
           sizeof(std::uint64_t)})});
    const std::size_t fold_input_bytes = sam::local::CheckedMultiply(
      {sam::local::CheckedAdd(
           {local_elements.left_input, local_elements.right_input}),
       sizeof(sam::Complex)});
    const std::size_t transport_staging_bytes = sam::local::CheckedAdd({
      sam::local::CheckedMultiply({staging_elements, sizeof(sam::Complex)}),
      metadata_staging_bytes});
    const std::size_t apply_output_bytes = sam::local::CheckedMultiply(
      {sam::local::CheckedAdd(
           {local_elements.left_output, local_elements.right_output}),
       sizeof(sam::Complex)});
    const std::size_t candidate_resident_bytes = sam::local::CheckedAdd(
      {apply_output_bytes,
       sam::local::CheckedMultiply({impl.retained_rank, sizeof(double)})});
    memory = impl.rank_memory[logical_rank];
    if (memory.fold_input_bytes != fold_input_bytes ||
        memory.transport_staging_bytes != transport_staging_bytes ||
        memory.apply_input_bytes != fold_input_bytes ||
        memory.apply_output_bytes != apply_output_bytes ||
        memory.candidate_tail_resident_bytes != candidate_resident_bytes ||
        memory.workspace_bytes != sam::local::CheckedAdd(
                                      {fold_input_bytes,
                                       transport_staging_bytes}) ||
        memory.peak_bytes != sam::local::CheckedAdd(
                                 {memory.workspace_bytes,
                                  candidate_resident_bytes})) {
      throw sam::local::InternalFault(
          "folded distributed back-transform memory plan is inconsistent");
    }
    workspace.emplace(ledger->ReserveWorkspace(memory.workspace_bytes));
    left_reservation.emplace(ledger->ReserveResident(
        sam::local::CheckedMultiply(
            {local_elements.left_output, sizeof(sam::Complex)})));
    spectrum_reservation.emplace(ledger->ReserveResident(
        sam::local::CheckedMultiply({impl.retained_rank, sizeof(double)})));
    right_reservation.emplace(ledger->ReserveResident(
        sam::local::CheckedMultiply(
            {local_elements.right_output, sizeof(sam::Complex)})));
    local_left.resize(local_elements.left_input);
    local_right.resize(local_elements.right_input);
    staging.resize(staging_elements);
    local_metadata.resize(kFoldedMetadataWords);
  } catch (...) {
    local_preflight = BuildDistributedFailure(
        FoldedFailureCodeForCurrentException(), transport.logical_rank(),
        preflight_key.event_id(), preflight_key.phase_ordinal());
  }
  RequireFoldedAgreedSuccess(
      local_preflight, transport.Agree(preflight_key, local_preflight),
      "folded distributed back-transform preflight failed");
  std::optional<BackTransformTailReservations> reservations;
  reservations.emplace(BackTransformTailReservations{
      std::move(*left_reservation), std::move(*spectrum_reservation),
      std::move(*right_reservation)});
  const auto exchange_fold = [&] (
      const std::uint64_t event_id,
      const std::vector<DistributedFoldedSvdBackTransformSegment> &segments,
      const std::vector<sam::Complex> &source_payload,
      std::vector<sam::Complex> *destination_payload) {
    std::size_t received_elements = 0;
    for (const auto &segment : segments) {
      const std::uint64_t base_phase = segment_base_phase(segment.ordinal);
      const auto prepare_key = operation_key(event_id, base_phase);
      const auto metadata_key = operation_key(event_id, base_phase + 1U);
      const auto decode_key = operation_key(event_id, base_phase + 2U);
      const auto payload_key = operation_key(event_id, base_phase + 3U);
      const auto digest_key = operation_key(event_id, base_phase + 4U);
      TransferIdentity identity{};
      std::optional<OutboundTransferFrameView> outbound;
      std::uint64_t sender_digest = 0;
      std::optional<InboundTransferFrameView> inbound;
      DistributedFailureRecord local_prepare = NoDistributedFailure();
      try {
        if (segment.ordinal >
            (std::numeric_limits<std::uint64_t>::max() - 5U) /
                kSegmentSubphaseCount) {
          throw sam::local::InternalFault(
              "folded segment ordinal is not protocol representable");
        }
        const std::size_t byte_count = sam::local::CheckedMultiply(
            {segment.element_count, sizeof(sam::Complex)});
        local_metadata[0] = kFoldedMetadataMagic;
        local_metadata[1] = kFoldedMetadataVersion;
        local_metadata[2] = impl.fingerprint;
        local_metadata[3] = impl.schedule_fingerprint;
        local_metadata[4] = source.fingerprint();
        local_metadata[5] = impl.retention.fingerprint();
        local_metadata[6] = left_plan.fingerprint();
        local_metadata[7] = right_plan.fingerprint();
        local_metadata[8] = event_id;
        local_metadata[9] = segment.ordinal;
        local_metadata[10] = segment.source_logical_rank;
        local_metadata[11] = segment.destination_logical_rank;
        local_metadata[12] = segment.source_element_offset;
        local_metadata[13] = segment.destination_element_offset;
        local_metadata[14] = segment.element_count;
        local_metadata[15] = byte_count;
        identity = TransferIdentity{
            segment.source_logical_rank, segment.destination_logical_rank,
            segment.ordinal, segment.source_element_offset,
            segment.element_count};
        if (logical_rank == segment.source_logical_rank) {
          if (segment.source_element_offset > source_payload.size() ||
              segment.element_count >
                  source_payload.size() - segment.source_element_offset ||
              segment.element_count > staging.size()) {
            throw sam::local::InternalFault(
                "folded source segment is outside its local payload");
          }
          std::copy(source_payload.begin() + segment.source_element_offset,
                    source_payload.begin() + segment.source_element_offset +
                        segment.element_count,
                    staging.begin());
          outbound.emplace(OutboundTransferFrameView{
              identity, staging.data(),
              BitwiseComplexDigest(staging.data(), segment.element_count)});
        }
        if (logical_rank == segment.destination_logical_rank) {
          if (segment.destination_element_offset >
                  destination_payload->size() ||
              segment.element_count > destination_payload->size() -
                                          segment.destination_element_offset) {
            throw sam::local::InternalFault(
                "folded destination segment is outside its local payload");
          }
          inbound.emplace(InboundTransferFrameView{
              identity,
              destination_payload->data() +
                  segment.destination_element_offset,
              &sender_digest});
        }
      } catch (...) {
        local_prepare = BuildDistributedFailure(
            FoldedFailureCodeForCurrentException(), transport.logical_rank(),
            prepare_key.event_id(), prepare_key.phase_ordinal());
      }
      RequireFoldedAgreedSuccess(
          local_prepare, transport.Agree(prepare_key, local_prepare),
          "folded segment frame preparation failed");

      const auto exchanged = transport.ExchangeFixedWords(
          metadata_key, local_metadata, kFoldedMetadataWords);
      DistributedFailureRecord local_decode = NoDistributedFailure();
      try {
        const std::size_t expected_words = ValidateFixedMetadataWordCounts(
            kFoldedMetadataWords, kFoldedMetadataWords,
            transport.logical_size());
        if (exchanged.size() != expected_words) {
          throw sam::local::InternalFault(
              "folded segment metadata collective has the wrong size");
        }
        for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
          const auto begin = exchanged.begin() + rank * kFoldedMetadataWords;
          if (!std::equal(local_metadata.begin(), local_metadata.end(), begin)) {
            throw sam::local::InternalFault(
                "folded segment metadata is inconsistent across ranks");
          }
        }
      } catch (...) {
        local_decode = BuildDistributedFailure(
            FoldedFailureCodeForCurrentException(), transport.logical_rank(),
            decode_key.event_id(), decode_key.phase_ordinal());
      }
      RequireFoldedAgreedSuccess(
          local_decode, transport.Agree(decode_key, local_decode),
          "folded segment metadata decode failed");

      transport.Exchange(payload_key, outbound, inbound);
      DistributedFailureRecord local_digest = NoDistributedFailure();
      try {
        if (inbound.has_value()) {
          const sam::Complex *const received =
              destination_payload->data() +
              segment.destination_element_offset;
          if (sender_digest !=
              BitwiseComplexDigest(received, segment.element_count)) {
            throw sam::local::InternalFault(
                "folded segment sender digest mismatch");
          }
          received_elements = sam::local::CheckedAdd(
              {received_elements, segment.element_count});
        }
      } catch (...) {
        local_digest = BuildDistributedFailure(
            FoldedFailureCodeForCurrentException(), transport.logical_rank(),
            digest_key.event_id(), digest_key.phase_ordinal());
      }
      RequireFoldedAgreedSuccess(
          local_digest, transport.Agree(digest_key, local_digest),
          "folded segment digest validation failed");
    }
    const auto exact_coverage_key =
        operation_key(event_id, coverage_phase(segments));
    DistributedFailureRecord local_coverage = NoDistributedFailure();
    try {
      if (received_elements != destination_payload->size()) {
        throw sam::local::InternalFault(
            "folded segment execution does not exactly cover its destination");
      }
    } catch (...) {
      local_coverage = BuildDistributedFailure(
          FoldedFailureCodeForCurrentException(), transport.logical_rank(),
          exact_coverage_key.event_id(),
          exact_coverage_key.phase_ordinal());
    }
    RequireFoldedAgreedSuccess(
        local_coverage,
        transport.Agree(exact_coverage_key, local_coverage),
        "folded segment exact coverage failed");
  };

  exchange_fold(impl.left_event_id, impl.left_segments, retained.local_u(),
                &local_left);
  exchange_fold(impl.right_event_id, impl.right_segments, retained.local_vh(),
                &local_right);
  const auto pre_apply_key = operation_key(
      impl.right_event_id, coverage_phase(impl.right_segments) + 1U);
  std::optional<BackTransformTailPreparation> preparation;
  DistributedFailureRecord local_pre_apply = NoDistributedFailure();
  try {
    const std::uint64_t left_checksum =
        ComputeComplex128Checksum(local_left);
    const std::uint64_t right_checksum =
        ComputeComplex128Checksum(local_right);
    preparation.emplace(PrepareBackTransformTail(
        logical_rank, impl.retained_rank, local_left,
        retained.singular_values(), local_right, retained.decision(),
        left_checksum, right_checksum, impl.left_input_shape,
        impl.left_output_shape, impl.right_input_shape,
        impl.right_output_shape, local_elements.left_output,
        local_elements.right_output, memory.candidate_tail_resident_bytes,
        left_plan, right_plan));
  } catch (...) {
    local_pre_apply = BuildDistributedFailure(
        FoldedFailureCodeForCurrentException(), transport.logical_rank(),
        pre_apply_key.event_id(), pre_apply_key.phase_ordinal());
  }
  RequireFoldedAgreedSuccess(
      local_pre_apply, transport.Agree(pre_apply_key, local_pre_apply),
      "folded distributed back-transform pre-Apply preparation failed");
  auto tail = ExecuteBackTransformTail(
      *preparation, logical_rank, retained.singular_values(),
      retained.decision(), local_elements.left_output,
      local_elements.right_output, left_factors, right_factors,
      left_backend, right_backend, left_plan, right_plan, ledger,
      std::move(reservations));
  return DistributedSvdBackTransformCandidate(
      impl.fingerprint, logical_rank, std::move(tail.left),
      std::move(tail.singular_values), std::move(tail.right),
      std::move(tail.decision), std::move(tail.left_reservation),
      std::move(tail.spectrum_reservation),
      std::move(tail.right_reservation));
}

DistributedSvdBackTransformCandidate ExecuteLocalCoreSvdBackTransform(
    const LocalRetainedCoreSvdResult &retained,
    const DistributedOrthogonalizationResult &left_factors,
    const DistributedOrthogonalizationResult &right_factors,
    const DistributedOrthogonalizationBackend &left_backend,
    const DistributedOrthogonalizationBackend &right_backend,
    const OrthogonalizationPlan &left_plan,
    const OrthogonalizationPlan &right_plan,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  try {
  const std::size_t logical_rank = retained.logical_rank();
  const std::size_t retained_rank = retained.decision().retained_rank();
  const std::size_t left_core_rows = left_plan.triangular_shape()[0];
  const std::size_t right_core_columns = right_plan.triangular_shape()[1];
  if (left_core_rows == 0 || right_core_columns == 0 ||
      retained.global_shape()[0] % left_core_rows != 0 ||
      retained.global_shape()[1] % right_core_columns != 0) {
    throw sam::local::LocalInputError(
        "local core back-transform physical folding is inconsistent");
  }
  const std::size_t left_physical_extent =
      retained.global_shape()[0] / left_core_rows;
  const std::size_t right_physical_extent =
      retained.global_shape()[1] / right_core_columns;
  const auto left_input_shape = std::array<std::size_t, 2>{
      left_core_rows,
      sam::local::CheckedMultiply({left_physical_extent, retained_rank})};
  const auto left_output_shape = std::array<std::size_t, 2>{
      left_plan.implicit_shape()[0], left_input_shape[1]};
  const auto right_input_shape = std::array<std::size_t, 2>{
      sam::local::CheckedMultiply({right_physical_extent, retained_rank}),
      right_core_columns};
  const auto right_output_shape = std::array<std::size_t, 2>{
      right_input_shape[0], right_plan.implicit_shape()[1]};
  if (left_plan.side() != FactorizationSide::kLeftBoundaryQr ||
      right_plan.side() != FactorizationSide::kRightBoundaryLq ||
      left_plan.process_group_id() != right_plan.process_group_id() ||
      retained.process_group_id() != left_plan.process_group_id() ||
      retained.process_group_id() != right_plan.process_group_id() ||
      retained.left_orthogonalization_plan_fingerprint() !=
          left_plan.fingerprint() ||
      retained.right_orthogonalization_plan_fingerprint() !=
          right_plan.fingerprint() ||
      left_plan.rank_order() != right_plan.rank_order() ||
      retained.rank_order() != left_plan.rank_order() ||
      logical_rank >= retained.rank_order().size() ||
      left_factors.implicit_factor().plan_fingerprint() !=
          left_plan.fingerprint() ||
      right_factors.implicit_factor().plan_fingerprint() !=
          right_plan.fingerprint() ||
      left_factors.implicit_factor().logical_rank() != logical_rank ||
      right_factors.implicit_factor().logical_rank() != logical_rank ||
      retained_rank == 0 ||
      retained.singular_values().size() != retained_rank ||
      retained.local_u().size() != BlockCyclicLocalElementCount(
          {retained.global_shape()[0], retained_rank},
          retained.process_grid(), retained.tile_shape(),
          retained.rank_order(), logical_rank) ||
      retained.local_vh().size() != BlockCyclicLocalElementCount(
          {retained_rank, retained.global_shape()[1]},
          retained.process_grid(), retained.tile_shape(),
          retained.rank_order(), logical_rank) ||
      retained.local_left_apply_.size() != BlockCyclicLocalElementCount(
          left_input_shape, left_plan.process_grid(), left_plan.tile_shape(),
          left_plan.rank_order(), logical_rank) ||
      retained.local_right_apply_.size() != BlockCyclicLocalElementCount(
          right_input_shape, right_plan.process_grid(),
          right_plan.tile_shape(), right_plan.rank_order(), logical_rank) ||
      retained.local_left_apply_checksum_ !=
          ComputeComplex128Checksum(retained.local_left_apply_) ||
      retained.local_right_apply_checksum_ !=
          ComputeComplex128Checksum(retained.local_right_apply_)) {
    throw sam::local::LocalInputError(
        "local core back-transform inputs are incompatible");
  }
  const std::size_t left_elements = BlockCyclicLocalElementCount(
      left_output_shape,
      left_plan.process_grid(), left_plan.tile_shape(),
      left_plan.rank_order(), logical_rank);
  const std::size_t right_elements = BlockCyclicLocalElementCount(
      right_output_shape,
      right_plan.process_grid(), right_plan.tile_shape(),
      right_plan.rank_order(), logical_rank);
  const std::size_t resident_bytes = sam::local::CheckedAdd({
      sam::local::CheckedMultiply(
          {sam::local::CheckedAdd({left_elements, right_elements}),
           sizeof(sam::Complex)}),
      sam::local::CheckedMultiply({retained_rank, sizeof(double)})});
  std::uint64_t fingerprint = kFnvOffset;
  HashString(&fingerprint, "sam.local_core_svd_back_transform.v2");
  HashU64(&fingerprint, retained.source_core_plan_fingerprint());
  HashU64(&fingerprint, retained.schedule_fingerprint());
  HashU64(&fingerprint, retained.core_layout_fingerprint());
  HashString(&fingerprint, retained.process_group_id());
  HashU64(&fingerprint, left_plan.fingerprint());
  HashU64(&fingerprint, right_plan.fingerprint());
  HashShape(&fingerprint, retained.global_shape());
  HashShape(&fingerprint, retained.process_grid());
  HashShape(&fingerprint, retained.tile_shape());
  HashSizes(&fingerprint, retained.rank_order());
  HashSize(&fingerprint, retained_rank);
  for (const std::uint64_t bits :
       retained.decision().source_spectrum_bits()) {
    HashU64(&fingerprint, bits);
  }
  const auto preparation = PrepareBackTransformTail(
      logical_rank, retained_rank, retained.local_left_apply_,
      retained.singular_values(), retained.local_right_apply_,
      retained.decision(), retained.local_left_apply_checksum_,
      retained.local_right_apply_checksum_, left_input_shape,
      left_output_shape, right_input_shape, right_output_shape,
      left_elements, right_elements, resident_bytes, left_plan, right_plan);
  auto tail = ExecuteBackTransformTail(
      preparation, logical_rank, retained.singular_values(),
      retained.decision(), left_elements, right_elements, left_factors,
      right_factors, left_backend, right_backend, left_plan, right_plan,
      ledger, std::nullopt);
  return DistributedSvdBackTransformCandidate(
      fingerprint, logical_rank, std::move(tail.left),
      std::move(tail.singular_values), std::move(tail.right),
      std::move(tail.decision), std::move(tail.left_reservation),
      std::move(tail.spectrum_reservation),
      std::move(tail.right_reservation));
  } catch (const std::bad_alloc &) {
    throw sam::local::ResourceLimit(
        "local core back-transform allocation failed");
  }
}

}  // namespace sam::distributed

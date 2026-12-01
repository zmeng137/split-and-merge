#include "distributed/factorization_to_gate_redistribution.h"

#include "distributed/physical_endpoint_map.h"
#include "distributed/route_planning_memory.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <tuple>
#include <utility>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

struct DestinationRectangle {
  std::size_t destination_rank;
  std::size_t destination_shard_id;
  std::size_t destination_linear_offset;
  std::size_t destination_row_stride;
  std::size_t matrix_row_begin;
  std::size_t matrix_column_begin;
  std::size_t row_count;
  std::size_t row_width;
};

void HashByte(std::uint64_t *hash, std::uint8_t value) {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashU64(std::uint64_t *hash, std::uint64_t value) {
  for (std::size_t index = 0; index < sizeof(value); ++index) {
    HashByte(hash, static_cast<std::uint8_t>(value & 0xffU));
    value >>= 8U;
  }
}

void HashSize(std::uint64_t *hash, std::size_t value) {
  HashU64(hash, static_cast<std::uint64_t>(value));
}

void HashString(std::uint64_t *hash, const std::string &value) {
  HashSize(hash, value.size());
  for (const unsigned char character : value) HashByte(hash, character);
}

std::size_t LocalExtent(std::size_t global_extent,
                        std::size_t tile_extent,
                        std::size_t grid_extent,
                        std::size_t grid_coordinate) {
  const auto full_tiles = global_extent / tile_extent;
  const auto remainder = global_extent % tile_extent;
  const auto full_tiles_owned =
      full_tiles / grid_extent +
      (grid_coordinate < full_tiles % grid_extent ? 1U : 0U);
  auto local_extent =
      sam::local::CheckedMultiply({full_tiles_owned, tile_extent});
  if (remainder != 0 && full_tiles % grid_extent == grid_coordinate) {
    local_extent = sam::local::CheckedAdd({local_extent, remainder});
  }
  return local_extent;
}

void AppendPhysicalSliceRectangles(
    FactorizationToGateSide side, const LogicalTensorShard &shard,
    const std::size_t *target_local_position,
    std::vector<DestinationRectangle> *rectangles) {
  const auto &shape = shard.global_shape().extents();
  const auto &begin = shard.logical_range().begin();
  const auto &extent = shard.logical_range().extent();
  const bool left = side == FactorizationToGateSide::kLeft;
  const detail::PhysicalEndpointMap canonical(shape[1], 0);
  const auto target = target_local_position == nullptr
      ? (left ? std::size_t{0} : canonical.bit_count() - 1)
      : *target_local_position;
  const detail::PhysicalEndpointMap endpoint_map(shape[1], target);
  for (std::size_t l = 0; l < extent[0]; ++l) {
    endpoint_map.VisitSliceRuns(begin[1], extent[1],
        [&](auto physical_begin, auto spectator, auto endpoint,
            auto count, auto stride) {
      const auto row = left ? (begin[0] + l) * endpoint_map.spectator_extent() + spectator
                            : (begin[0] + l) * 2 + endpoint;
      const auto column = left ? endpoint * shape[2] + begin[2]
                               : spectator * shape[2] + begin[2];
      const auto offset = sam::local::CheckedMultiply(
          {l * extent[1] + physical_begin - begin[1], extent[2]});
      if (left) {
        AppendRouteMetadata(rectangles, {shard.owner_rank(), shard.shard_id(), offset,
            stride * extent[2], row, column, count, extent[2]});
      } else if (stride == 1 && extent[2] == shape[2]) {
        AppendRouteMetadata(rectangles, {shard.owner_rank(), shard.shard_id(), offset,
            extent[2], row, column, 1, count * extent[2]});
      } else {
        for (std::size_t i = 0; i < count; ++i) {
          AppendRouteMetadata(rectangles, {shard.owner_rank(), shard.shard_id(),
              offset + i * stride * extent[2], extent[2],
              row, column + i * shape[2], 1, extent[2]});
        }
      }
    });
  }
}

std::vector<DestinationRectangle> BuildDestinationRectangles(
    FactorizationToGateSide side, const OrthogonalizationPlan &source,
    const GateLayout &destination, std::size_t affected_block_id,
    std::size_t retained_rank,
    const std::size_t *target_local_position,
    std::array<std::size_t, 2> *matrix_shape,
    std::size_t *expected_elements,
    std::size_t *physical_fold_extent) {
  const auto expected_factorization_side =
      side == FactorizationToGateSide::kLeft
          ? FactorizationSide::kLeftBoundaryQr
          : FactorizationSide::kRightBoundaryLq;
  if (source.side() != expected_factorization_side) {
    throw sam::local::LocalInputError(
        "reverse redistribution side does not match factorization");
  }

  std::vector<DestinationRectangle> rectangles;
  bool found_block = false;
  for (const auto &shard : destination.shards()) {
    if (shard.block_id() != affected_block_id) continue;
    found_block = true;
    const auto &shape = shard.global_shape().extents();
    const auto &begin = shard.logical_range().begin();
    const auto &extent = shard.logical_range().extent();
    if (shape.size() != 3) {
      throw sam::local::LocalInputError(
          "reverse redistribution destination must be rank three");
    }
    if (side == FactorizationToGateSide::kLeft) {
      if (shape[0] == 0 || source.implicit_shape()[0] % shape[0] != 0) {
        throw sam::local::LocalInputError(
            "left reverse redistribution dimensions are incompatible");
      }
      const auto spectator_extent = source.implicit_shape()[0] / shape[0];
      if (shape[2] != retained_rank || spectator_extent == 0 ||
          shape[1] % spectator_extent != 0) {
        throw sam::local::LocalInputError(
            "left reverse redistribution dimensions are incompatible");
      }
      const auto fold_extent = shape[1] / spectator_extent;
      if (fold_extent == 0 ||
          (*physical_fold_extent != 0 &&
           *physical_fold_extent != fold_extent)) {
        throw sam::local::LocalInputError(
            "left reverse redistribution fold extent is incompatible");
      }
      *physical_fold_extent = fold_extent;
      *matrix_shape = {
          source.implicit_shape()[0],
          sam::local::CheckedMultiply({fold_extent, retained_rank})};
      if (begin[1] != 0 || extent[1] != shape[1]) {
        if (fold_extent != 2) {
          throw sam::local::LocalInputError("physical gate slice requires a binary endpoint");
        }
        AppendPhysicalSliceRectangles(side, shard, target_local_position, &rectangles);
        *expected_elements = sam::local::CheckedAdd(
            {*expected_elements, shard.logical_range().element_count()});
        continue;
      }
      if (target_local_position != nullptr) {
        if (fold_extent != 2 || begin[1] != 0 || extent[1] != shape[1]) {
          throw sam::local::LocalInputError(
              "target-aware left reverse redistribution requires one "
              "whole binary physical axis");
        }
        const detail::PhysicalEndpointMap endpoint_map(
            shape[1], *target_local_position);
        if (endpoint_map.spectator_extent() != spectator_extent) {
          throw sam::local::LocalInputError(
              "left reverse redistribution spectator extent is invalid");
        }
        const auto run_extent = endpoint_map.contiguous_run_extent();
        for (std::size_t local_left = 0; local_left < extent[0];
             ++local_left) {
          for (std::size_t endpoint = 0; endpoint < 2; ++endpoint) {
            for (std::size_t spectator_begin = 0;
                 spectator_begin < spectator_extent;
                 spectator_begin += run_extent) {
              const auto bounded_run =
                  std::min(run_extent, spectator_extent - spectator_begin);
              AppendRouteMetadata(&rectangles, DestinationRectangle{
                  shard.owner_rank(), shard.shard_id(),
                  sam::local::CheckedMultiply({
                      sam::local::CheckedAdd({
                          sam::local::CheckedMultiply(
                              {local_left, shape[1]}),
                          endpoint_map.PhysicalIndex(spectator_begin,
                                                     endpoint)}),
                      extent[2]}),
                  extent[2],
                  sam::local::CheckedAdd({
                      sam::local::CheckedMultiply(
                          {begin[0] + local_left, spectator_extent}),
                      spectator_begin}),
                  sam::local::CheckedAdd({
                      sam::local::CheckedMultiply({endpoint, retained_rank}),
                      begin[2]}),
                  bounded_run, extent[2]});
            }
          }
        }
        *expected_elements = sam::local::CheckedAdd(
            {*expected_elements, shard.logical_range().element_count()});
        continue;
      }
      for (std::size_t endpoint = 0; endpoint < fold_extent; ++endpoint) {
        AppendRouteMetadata(&rectangles, DestinationRectangle{
            shard.owner_rank(), shard.shard_id(),
            sam::local::CheckedMultiply({endpoint, extent[2]}),
            sam::local::CheckedMultiply({fold_extent, extent[2]}),
            sam::local::CheckedMultiply({begin[0], spectator_extent}),
            sam::local::CheckedAdd({
                sam::local::CheckedMultiply({endpoint, retained_rank}),
                begin[2]}),
            sam::local::CheckedMultiply({extent[0], spectator_extent}),
            extent[2]});
      }
    } else {
      if (shape[2] == 0 || source.implicit_shape()[1] % shape[2] != 0) {
        throw sam::local::LocalInputError(
            "right reverse redistribution dimensions are incompatible");
      }
      const auto spectator_extent = source.implicit_shape()[1] / shape[2];
      if (shape[0] != retained_rank || spectator_extent == 0 ||
          shape[1] % spectator_extent != 0) {
        throw sam::local::LocalInputError(
            "right reverse redistribution dimensions are incompatible");
      }
      const auto fold_extent = shape[1] / spectator_extent;
      if (fold_extent == 0 ||
          (*physical_fold_extent != 0 &&
           *physical_fold_extent != fold_extent)) {
        throw sam::local::LocalInputError(
            "right reverse redistribution fold extent is incompatible");
      }
      *physical_fold_extent = fold_extent;
      *matrix_shape = {
          sam::local::CheckedMultiply({fold_extent, retained_rank}),
          source.implicit_shape()[1]};
      if (begin[1] != 0 || extent[1] != shape[1]) {
        if (fold_extent != 2) {
          throw sam::local::LocalInputError("physical gate slice requires a binary endpoint");
        }
        AppendPhysicalSliceRectangles(side, shard, target_local_position, &rectangles);
        *expected_elements = sam::local::CheckedAdd(
            {*expected_elements, shard.logical_range().element_count()});
        continue;
      }
      if (target_local_position != nullptr) {
        if (fold_extent != 2 || begin[1] != 0 || extent[1] != shape[1]) {
          throw sam::local::LocalInputError(
              "target-aware right reverse redistribution requires one "
              "whole binary physical axis");
        }
        const detail::PhysicalEndpointMap endpoint_map(
            shape[1], *target_local_position);
        if (endpoint_map.spectator_extent() != spectator_extent) {
          throw sam::local::LocalInputError(
              "right reverse redistribution spectator extent is invalid");
        }
        const auto run_extent = endpoint_map.contiguous_run_extent();
        for (std::size_t local_retained = 0;
             local_retained < extent[0]; ++local_retained) {
          for (std::size_t endpoint = 0; endpoint < 2; ++endpoint) {
            for (std::size_t spectator_begin = 0;
                 spectator_begin < spectator_extent;
                 spectator_begin += run_extent) {
              const auto bounded_run =
                  std::min(run_extent, spectator_extent - spectator_begin);
              if (begin[2] == 0 && extent[2] == shape[2]) {
                AppendRouteMetadata(&rectangles, DestinationRectangle{
                    shard.owner_rank(), shard.shard_id(),
                    sam::local::CheckedMultiply({
                        sam::local::CheckedAdd({
                            sam::local::CheckedMultiply(
                                {local_retained, shape[1]}),
                            endpoint_map.PhysicalIndex(spectator_begin,
                                                       endpoint)}),
                        extent[2]}),
                    extent[2],
                    sam::local::CheckedAdd({
                        sam::local::CheckedMultiply(
                            {begin[0] + local_retained, std::size_t{2}}),
                        endpoint}),
                    sam::local::CheckedMultiply(
                        {spectator_begin, shape[2]}),
                    1,
                    sam::local::CheckedMultiply(
                        {bounded_run, extent[2]})});
                continue;
              }
              for (std::size_t spectator = spectator_begin;
                   spectator < spectator_begin + bounded_run; ++spectator) {
                AppendRouteMetadata(&rectangles, DestinationRectangle{
                    shard.owner_rank(), shard.shard_id(),
                    sam::local::CheckedMultiply({
                        sam::local::CheckedAdd({
                            sam::local::CheckedMultiply(
                                {local_retained, shape[1]}),
                            endpoint_map.PhysicalIndex(spectator, endpoint)}),
                        extent[2]}),
                    extent[2],
                    sam::local::CheckedAdd({
                        sam::local::CheckedMultiply(
                            {begin[0] + local_retained, std::size_t{2}}),
                        endpoint}),
                    sam::local::CheckedAdd({
                        sam::local::CheckedMultiply({spectator, shape[2]}),
                        begin[2]}),
                    1, extent[2]});
              }
            }
          }
        }
        *expected_elements = sam::local::CheckedAdd(
            {*expected_elements, shard.logical_range().element_count()});
        continue;
      }
      const auto destination_stride =
          sam::local::CheckedMultiply({spectator_extent, extent[2]});
      for (std::size_t spectator = 0; spectator < spectator_extent;
           ++spectator) {
        AppendRouteMetadata(&rectangles, DestinationRectangle{
            shard.owner_rank(), shard.shard_id(),
            sam::local::CheckedMultiply({spectator, extent[2]}),
            destination_stride,
            sam::local::CheckedMultiply({begin[0], fold_extent}),
            sam::local::CheckedAdd({
                sam::local::CheckedMultiply({spectator, shape[2]}), begin[2]}),
            sam::local::CheckedMultiply({extent[0], fold_extent}),
            extent[2]});
      }
    }
    *expected_elements = sam::local::CheckedAdd(
        {*expected_elements, shard.logical_range().element_count()});
  }
  if (!found_block) {
    throw sam::local::LocalInputError(
        "reverse redistribution destination block is absent");
  }
  std::sort(rectangles.begin(), rectangles.end(),
            [](const DestinationRectangle &left,
               const DestinationRectangle &right) {
              return std::tie(left.matrix_row_begin,
                              left.matrix_column_begin,
                              left.destination_rank,
                              left.destination_shard_id,
                              left.destination_linear_offset) <
                     std::tie(right.matrix_row_begin,
                              right.matrix_column_begin,
                              right.destination_rank,
                              right.destination_shard_id,
                              right.destination_linear_offset);
            });
  return rectangles;
}

void AppendBoundedRectangle(
    std::size_t source_rank, const DestinationRectangle &destination,
    std::size_t source_linear_offset, std::size_t source_row_stride,
    std::size_t destination_linear_offset, std::size_t row_count,
    std::size_t row_width, std::size_t maximum_chunk_elements,
    std::uint64_t completion_event_id,
    std::vector<FactorizationToGateChunk> *chunks,
    std::vector<std::size_t> *destination_elements,
    std::vector<std::size_t> *maximum_send,
    std::vector<std::size_t> *maximum_receive,
    std::size_t *total_elements) {
  std::size_t column_offset = 0;
  while (column_offset < row_width) {
    const auto bounded_width =
        std::min(row_width - column_offset, maximum_chunk_elements);
    const auto rows_per_chunk = maximum_chunk_elements / bounded_width;
    std::size_t row_offset = 0;
    while (row_offset < row_count) {
      const auto bounded_rows =
          std::min(row_count - row_offset, rows_per_chunk);
      const auto element_count =
          sam::local::CheckedMultiply({bounded_rows, bounded_width});
      AppendRouteMetadata(chunks, FactorizationToGateChunk{
          source_rank,
          sam::local::CheckedAdd({
              source_linear_offset,
              sam::local::CheckedMultiply({row_offset, source_row_stride}),
              column_offset}),
          destination.destination_rank,
          destination.destination_shard_id,
          sam::local::CheckedAdd({
              destination_linear_offset,
              sam::local::CheckedMultiply(
                  {row_offset, destination.destination_row_stride}),
              column_offset}),
          bounded_rows,
          bounded_width,
          source_row_stride,
          destination.destination_row_stride,
          element_count,
          chunks->size(),
          completion_event_id});
      (*destination_elements)[destination.destination_rank] =
          sam::local::CheckedAdd(
              {(*destination_elements)[destination.destination_rank],
               element_count});
      (*maximum_send)[source_rank] =
          std::max((*maximum_send)[source_rank], element_count);
      (*maximum_receive)[destination.destination_rank] =
          std::max((*maximum_receive)[destination.destination_rank],
                   element_count);
      *total_elements =
          sam::local::CheckedAdd({*total_elements, element_count});
      row_offset += bounded_rows;
    }
    column_offset += bounded_width;
  }
}

}  // namespace

FactorizationToGateRedistributionPlan::
FactorizationToGateRedistributionPlan(
    FactorizationToGateSide side, std::string process_group_id,
    std::uint64_t source_plan_fingerprint,
    std::uint64_t destination_layout_fingerprint,
    std::size_t affected_block_id, std::size_t retained_rank,
    std::size_t physical_fold_extent,
    std::size_t target_local_position,
    std::size_t maximum_chunk_elements,
    std::uint64_t completion_event_id,
    std::vector<FactorizationToGateChunk> chunks,
    std::vector<std::size_t> destination_elements_per_rank,
    std::size_t maximum_staging_elements, std::uint64_t fingerprint)
    : side_(side),
      process_group_id_(std::move(process_group_id)),
      source_plan_fingerprint_(source_plan_fingerprint),
      destination_layout_fingerprint_(destination_layout_fingerprint),
      affected_block_id_(affected_block_id),
      retained_rank_(retained_rank),
      physical_fold_extent_(physical_fold_extent),
      target_local_position_(target_local_position),
      maximum_chunk_elements_(maximum_chunk_elements),
      completion_event_id_(completion_event_id),
      chunks_(std::move(chunks)),
      destination_elements_per_rank_(
          std::move(destination_elements_per_rank)),
      maximum_staging_elements_(maximum_staging_elements),
      fingerprint_(fingerprint) {}

FactorizationToGateSide
FactorizationToGateRedistributionPlan::side() const noexcept {
  return side_;
}
const std::string &
FactorizationToGateRedistributionPlan::process_group_id() const noexcept {
  return process_group_id_;
}
std::uint64_t FactorizationToGateRedistributionPlan::
source_plan_fingerprint() const noexcept {
  return source_plan_fingerprint_;
}
std::uint64_t FactorizationToGateRedistributionPlan::
destination_layout_fingerprint() const noexcept {
  return destination_layout_fingerprint_;
}
std::size_t FactorizationToGateRedistributionPlan::affected_block_id()
    const noexcept {
  return affected_block_id_;
}
std::size_t FactorizationToGateRedistributionPlan::retained_rank()
    const noexcept {
  return retained_rank_;
}
std::size_t FactorizationToGateRedistributionPlan::physical_fold_extent()
    const noexcept {
  return physical_fold_extent_;
}
std::size_t FactorizationToGateRedistributionPlan::target_local_position()
    const noexcept {
  return target_local_position_;
}
std::size_t FactorizationToGateRedistributionPlan::maximum_chunk_elements()
    const noexcept {
  return maximum_chunk_elements_;
}
std::uint64_t FactorizationToGateRedistributionPlan::completion_event_id()
    const noexcept {
  return completion_event_id_;
}
const std::vector<FactorizationToGateChunk> &
FactorizationToGateRedistributionPlan::chunks() const noexcept {
  return chunks_;
}
const std::vector<std::size_t> &FactorizationToGateRedistributionPlan::
destination_elements_per_rank() const noexcept {
  return destination_elements_per_rank_;
}
std::size_t FactorizationToGateRedistributionPlan::
maximum_staging_elements() const noexcept {
  return maximum_staging_elements_;
}
std::uint64_t FactorizationToGateRedistributionPlan::fingerprint()
    const noexcept {
  return fingerprint_;
}

FactorizationToGateRedistributionPlan
BuildFactorizationToGateRedistributionPlan(
    FactorizationToGateSide side, const OrthogonalizationPlan &source,
    const GateLayout &destination, std::size_t affected_block_id,
    std::size_t retained_rank, const std::size_t *target_local_position,
    std::size_t maximum_chunk_elements, std::uint64_t completion_event_id) {
  if ((side != FactorizationToGateSide::kLeft &&
       side != FactorizationToGateSide::kRight) ||
      retained_rank == 0 || maximum_chunk_elements == 0 ||
      completion_event_id == 0 ||
      source.process_group_id() != destination.process_group_id() ||
      source.rank_order().size() != destination.world_size()) {
    throw sam::local::LocalInputError(
        "reverse redistribution identity and bounds must be valid");
  }

  std::array<std::size_t, 2> matrix_shape{};
  std::size_t expected_elements = 0;
  std::size_t physical_fold_extent = 0;
  const auto rectangles = BuildDestinationRectangles(
      side, source, destination, affected_block_id, retained_rank,
      target_local_position, &matrix_shape, &expected_elements,
      &physical_fold_extent);
  if (expected_elements !=
      sam::local::CheckedMultiply({matrix_shape[0], matrix_shape[1]})) {
    throw sam::local::InternalFault(
        "reverse redistribution destination coverage is incomplete");
  }

  const auto grid = source.process_grid();
  const auto tile = source.tile_shape();
  const auto world_size = source.rank_order().size();
  std::vector<std::size_t> local_columns(grid[1]);
  for (std::size_t process_column = 0; process_column < grid[1];
       ++process_column) {
    local_columns[process_column] = LocalExtent(
        matrix_shape[1], tile[1], grid[1], process_column);
  }
  std::vector<FactorizationToGateChunk> chunks;
  std::vector<std::size_t> destination_elements(world_size, 0);
  std::vector<std::size_t> maximum_send(world_size, 0);
  std::vector<std::size_t> maximum_receive(world_size, 0);
  std::size_t total_elements = 0;

  for (const auto &rectangle : rectangles) {
    if (rectangle.destination_rank >= world_size) {
      throw sam::local::InternalFault(
          "reverse redistribution destination rank is invalid");
    }
    const auto row_end = sam::local::CheckedAdd(
        {rectangle.matrix_row_begin, rectangle.row_count});
    const auto column_end = sam::local::CheckedAdd(
        {rectangle.matrix_column_begin, rectangle.row_width});
    if (row_end > matrix_shape[0] || column_end > matrix_shape[1]) {
      throw sam::local::InternalFault(
          "reverse redistribution rectangle exceeds the source matrix");
    }
    const auto first_tile_row = rectangle.matrix_row_begin / tile[0];
    const auto last_tile_row = (row_end - 1) / tile[0];
    const auto first_tile_column = rectangle.matrix_column_begin / tile[1];
    const auto last_tile_column = (column_end - 1) / tile[1];
    for (std::size_t tile_row = first_tile_row;
         tile_row <= last_tile_row; ++tile_row) {
      const auto tile_row_begin =
          sam::local::CheckedMultiply({tile_row, tile[0]});
      const auto intersection_row_begin =
          std::max(rectangle.matrix_row_begin, tile_row_begin);
      const auto intersection_row_end = std::min(
          row_end, sam::local::CheckedAdd({tile_row_begin, tile[0]}));
      const auto process_row = tile_row % grid[0];
      const auto local_row = sam::local::CheckedAdd({
          sam::local::CheckedMultiply({tile_row / grid[0], tile[0]}),
          intersection_row_begin - tile_row_begin});
      for (std::size_t tile_column = first_tile_column;
           tile_column <= last_tile_column; ++tile_column) {
        const auto tile_column_begin =
            sam::local::CheckedMultiply({tile_column, tile[1]});
        const auto intersection_column_begin =
            std::max(rectangle.matrix_column_begin, tile_column_begin);
        const auto intersection_column_end = std::min(
            column_end,
            sam::local::CheckedAdd({tile_column_begin, tile[1]}));
        const auto process_column = tile_column % grid[1];
        const auto source_rank = source.rank_order()[
            process_row * grid[1] + process_column];
        const auto local_column = sam::local::CheckedAdd({
            sam::local::CheckedMultiply(
                {tile_column / grid[1], tile[1]}),
            intersection_column_begin - tile_column_begin});
        const auto source_offset = sam::local::CheckedAdd({
            sam::local::CheckedMultiply(
                {local_row, local_columns[process_column]}),
            local_column});
        const auto destination_offset = sam::local::CheckedAdd({
            rectangle.destination_linear_offset,
            sam::local::CheckedMultiply(
                {intersection_row_begin - rectangle.matrix_row_begin,
                 rectangle.destination_row_stride}),
            intersection_column_begin - rectangle.matrix_column_begin});
        AppendBoundedRectangle(
            source_rank, rectangle, source_offset,
            local_columns[process_column], destination_offset,
            intersection_row_end - intersection_row_begin,
            intersection_column_end - intersection_column_begin,
            maximum_chunk_elements, completion_event_id, &chunks,
            &destination_elements, &maximum_send, &maximum_receive,
            &total_elements);
      }
    }
  }
  if (total_elements != expected_elements) {
    throw sam::local::InternalFault(
        "reverse redistribution plan does not cover the block exactly once");
  }

  std::size_t maximum_staging = 0;
  for (std::size_t rank = 0; rank < world_size; ++rank) {
    maximum_staging = std::max(
        maximum_staging,
        sam::local::CheckedAdd({maximum_send[rank], maximum_receive[rank]}));
  }

  std::size_t resolved_target = 0;
  if (target_local_position != nullptr) {
    resolved_target = *target_local_position;
  } else if (physical_fold_extent == 2) {
    for (const auto &shard : destination.shards()) {
      if (shard.block_id() != affected_block_id) continue;
      const detail::PhysicalEndpointMap endpoint_map(
          shard.global_shape().extents()[1], 0);
      resolved_target = side == FactorizationToGateSide::kLeft
                            ? std::size_t{0}
                            : endpoint_map.bit_count() - 1;
      break;
    }
  }

  std::uint64_t fingerprint = kFnvOffset;
  HashString(&fingerprint, "sam.factorization_to_gate_redistribution.v3");
  HashSize(&fingerprint, static_cast<std::size_t>(side));
  HashString(&fingerprint, source.process_group_id());
  HashU64(&fingerprint, source.fingerprint());
  HashU64(&fingerprint, destination.fingerprint());
  HashSize(&fingerprint, affected_block_id);
  HashSize(&fingerprint, retained_rank);
  HashSize(&fingerprint, physical_fold_extent);
  HashSize(&fingerprint, resolved_target);
  HashSize(&fingerprint, maximum_chunk_elements);
  HashU64(&fingerprint, completion_event_id);
  HashSize(&fingerprint, chunks.size());
  for (const auto &chunk : chunks) {
    HashSize(&fingerprint, chunk.source_logical_rank);
    HashSize(&fingerprint, chunk.source_element_offset);
    HashSize(&fingerprint, chunk.destination_logical_rank);
    HashSize(&fingerprint, chunk.destination_shard_id);
    HashSize(&fingerprint, chunk.destination_element_offset);
    HashSize(&fingerprint, chunk.row_count);
    HashSize(&fingerprint, chunk.row_width);
    HashSize(&fingerprint, chunk.source_row_stride);
    HashSize(&fingerprint, chunk.destination_row_stride);
    HashSize(&fingerprint, chunk.element_count);
    HashSize(&fingerprint, chunk.ordinal);
    HashU64(&fingerprint, chunk.completion_event_id);
  }
  for (const auto elements : destination_elements) {
    HashSize(&fingerprint, elements);
  }
  HashSize(&fingerprint, maximum_staging);
  return FactorizationToGateRedistributionPlan(
      side, source.process_group_id(), source.fingerprint(),
      destination.fingerprint(), affected_block_id, retained_rank,
      physical_fold_extent, resolved_target, maximum_chunk_elements,
      completion_event_id,
      std::move(chunks),
      std::move(destination_elements), maximum_staging, fingerprint);
}

FactorizationToGateRedistributionPlan
PlanFactorizationToGateRedistribution(
    FactorizationToGateSide side, const OrthogonalizationPlan &source,
    const GateLayout &destination, std::size_t affected_block_id,
    std::size_t retained_rank, std::size_t maximum_chunk_elements,
    std::uint64_t completion_event_id) {
  return BuildFactorizationToGateRedistributionPlan(
      side, source, destination, affected_block_id, retained_rank, nullptr,
      maximum_chunk_elements, completion_event_id);
}

FactorizationToGateRedistributionPlan
PlanFactorizationToGateRedistribution(
    FactorizationToGateSide side, const OrthogonalizationPlan &source,
    const GateLayout &destination, std::size_t affected_block_id,
    std::size_t retained_rank, std::size_t target_local_position,
    std::size_t maximum_chunk_elements,
    std::uint64_t completion_event_id) {
  return BuildFactorizationToGateRedistributionPlan(
      side, source, destination, affected_block_id, retained_rank,
      &target_local_position, maximum_chunk_elements, completion_event_id);
}

}  // namespace sam::distributed

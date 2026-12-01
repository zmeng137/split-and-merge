#include "distributed/redistribution_plan.h"

#include "distributed/physical_endpoint_map.h"
#include "distributed/route_planning_memory.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <utility>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

struct SourceRectangle {
  std::size_t source_rank;
  std::size_t source_shard_id;
  std::size_t source_linear_offset;
  std::size_t source_row_stride;
  std::size_t matrix_row_begin;
  std::size_t matrix_column_begin;
  std::size_t row_count;
  std::size_t row_elements;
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

bool SameShape(const TensorShape &left, const TensorShape &right) noexcept {
  return left.scalar_type() == right.scalar_type() &&
         left.extents() == right.extents();
}

std::size_t LocalExtent(std::size_t global_extent,
                        std::size_t tile_extent,
                        std::size_t grid_extent,
                        std::size_t grid_coordinate) {
  const auto full_tiles = global_extent / tile_extent;
  const auto remainder = global_extent % tile_extent;
  const auto full_tiles_owned =
      full_tiles / grid_extent +
      (grid_coordinate < full_tiles % grid_extent ? 1 : 0);
  auto local_extent =
      sam::local::CheckedMultiply({full_tiles_owned, tile_extent});
  if (remainder != 0 && full_tiles % grid_extent == grid_coordinate) {
    local_extent = sam::local::CheckedAdd({local_extent, remainder});
  }
  return local_extent;
}

std::vector<SourceRectangle> BuildSourceRectangles(
    const GateLayout &source, const FactorizationLayout &destination,
    std::size_t target_local_position) {
  const auto &shape = destination.source_tensor_shape();
  const auto left = shape.extents()[0];
  const auto physical = shape.extents()[1];
  const auto right = shape.extents()[2];
  const detail::PhysicalEndpointMap endpoint_map(
      physical, target_local_position);
  const auto half_physical = endpoint_map.spectator_extent();
  std::vector<SourceRectangle> rectangles;
  bool found_source_block = false;
  for (const auto &shard : source.shards()) {
    if (shard.block_id() != destination.source_block_id()) continue;
    found_source_block = true;
    if (!SameShape(shard.global_shape(), shape)) {
      throw sam::local::LocalInputError(
          "redistribution source and destination shapes must match");
    }
    const auto &begin = shard.logical_range().begin();
    const auto &extent = shard.logical_range().extent();
    if (begin[1] != 0 || extent[1] != physical) {
      // Partial physical tiles use the same endpoint bijection as whole tiles.
      for (std::size_t l = 0; l < extent[0]; ++l) {
        endpoint_map.VisitSliceRuns(begin[1], extent[1],
            [&](auto physical_begin, auto spectator, auto endpoint,
                auto count, auto stride) {
          const bool left_side = destination.side() == FactorizationSide::kLeftBoundaryQr;
          if (!left_side && destination.side() != FactorizationSide::kRightBoundaryLq) {
            throw sam::local::LocalInputError("invalid physical-slice factorization side");
          }
          const auto row = left_side ? (begin[0] + l) * half_physical + spectator
                                     : (begin[0] + l) * 2 + endpoint;
          const auto column = left_side ? endpoint * right + begin[2]
                                        : spectator * right + begin[2];
          const auto offset = sam::local::CheckedMultiply(
              {l * extent[1] + physical_begin - begin[1], extent[2]});
          if (left_side) {
            AppendRouteMetadata(&rectangles, {shard.owner_rank(), shard.shard_id(), offset,
                stride * extent[2], row, column, count, extent[2]});
          } else if (stride == 1 && extent[2] == right) {
            AppendRouteMetadata(&rectangles, {shard.owner_rank(), shard.shard_id(), offset,
                extent[2], row, column, 1, count * extent[2]});
          } else {
            for (std::size_t i = 0; i < count; ++i) {
              AppendRouteMetadata(&rectangles, {shard.owner_rank(), shard.shard_id(),
                  offset + i * stride * extent[2], extent[2],
                  row, column + i * right, 1, extent[2]});
            }
          }
        });
      }
      continue;
    }
    switch (destination.side()) {
      case FactorizationSide::kLeftBoundaryQr: {
        if (target_local_position != 0) {
          const auto run_extent = endpoint_map.contiguous_run_extent();
          for (std::size_t local_left = 0; local_left < extent[0];
               ++local_left) {
            for (std::size_t endpoint = 0; endpoint < 2; ++endpoint) {
              for (std::size_t spectator_begin = 0;
                   spectator_begin < half_physical;
                   spectator_begin += run_extent) {
                const auto bounded_run =
                    std::min(run_extent, half_physical - spectator_begin);
                AppendRouteMetadata(&rectangles, SourceRectangle{
                    shard.owner_rank(), shard.shard_id(),
                    sam::local::CheckedMultiply({
                        sam::local::CheckedAdd({
                            sam::local::CheckedMultiply(
                                {local_left, physical}),
                            endpoint_map.PhysicalIndex(spectator_begin,
                                                       endpoint)}),
                        extent[2]}),
                    extent[2],
                    sam::local::CheckedAdd({
                        sam::local::CheckedMultiply(
                            {begin[0] + local_left, half_physical}),
                        spectator_begin}),
                    sam::local::CheckedAdd({
                        sam::local::CheckedMultiply({endpoint, right}),
                        begin[2]}),
                    bounded_run, extent[2]});
              }
            }
          }
          break;
        }
        const auto row_begin =
            sam::local::CheckedMultiply({begin[0], half_physical});
        const auto row_count =
            sam::local::CheckedMultiply({extent[0], half_physical});
        const auto source_stride =
            sam::local::CheckedMultiply({std::size_t{2}, extent[2]});
        for (std::size_t endpoint = 0; endpoint < 2; ++endpoint) {
          AppendRouteMetadata(&rectangles, SourceRectangle{
              shard.owner_rank(), shard.shard_id(), endpoint * extent[2],
              source_stride, row_begin,
              sam::local::CheckedAdd(
                  {sam::local::CheckedMultiply({endpoint, right}), begin[2]}),
              row_count, extent[2]});
        }
        break;
      }
      case FactorizationSide::kRightBoundaryLq: {
        if (target_local_position + 1 != endpoint_map.bit_count()) {
          const auto run_extent = endpoint_map.contiguous_run_extent();
          for (std::size_t local_left = 0; local_left < extent[0];
               ++local_left) {
            for (std::size_t endpoint = 0; endpoint < 2; ++endpoint) {
              for (std::size_t spectator_begin = 0;
                   spectator_begin < half_physical;
                   spectator_begin += run_extent) {
                const auto bounded_run =
                    std::min(run_extent, half_physical - spectator_begin);
                if (begin[2] == 0 && extent[2] == right) {
                  AppendRouteMetadata(&rectangles, SourceRectangle{
                      shard.owner_rank(), shard.shard_id(),
                      sam::local::CheckedMultiply({
                          sam::local::CheckedAdd({
                              sam::local::CheckedMultiply(
                                  {local_left, physical}),
                              endpoint_map.PhysicalIndex(spectator_begin,
                                                         endpoint)}),
                          extent[2]}),
                      extent[2],
                      sam::local::CheckedAdd({
                          sam::local::CheckedMultiply(
                              {begin[0] + local_left, std::size_t{2}}),
                          endpoint}),
                      sam::local::CheckedMultiply(
                          {spectator_begin, right}),
                      1,
                      sam::local::CheckedMultiply(
                          {bounded_run, extent[2]})});
                  continue;
                }
                for (std::size_t spectator = spectator_begin;
                     spectator < spectator_begin + bounded_run;
                     ++spectator) {
                  AppendRouteMetadata(&rectangles, SourceRectangle{
                      shard.owner_rank(), shard.shard_id(),
                      sam::local::CheckedMultiply({
                          sam::local::CheckedAdd({
                              sam::local::CheckedMultiply(
                                  {local_left, physical}),
                              endpoint_map.PhysicalIndex(spectator,
                                                         endpoint)}),
                          extent[2]}),
                      extent[2],
                      sam::local::CheckedAdd({
                          sam::local::CheckedMultiply(
                              {begin[0] + local_left, std::size_t{2}}),
                          endpoint}),
                      sam::local::CheckedAdd({
                          sam::local::CheckedMultiply({spectator, right}),
                          begin[2]}),
                      1, extent[2]});
                }
              }
            }
          }
          break;
        }
        const auto row_begin =
            sam::local::CheckedMultiply({std::size_t{2}, begin[0]});
        const auto row_count =
            sam::local::CheckedMultiply({std::size_t{2}, extent[0]});
        const auto source_stride =
            sam::local::CheckedMultiply({half_physical, extent[2]});
        for (std::size_t physical_index = 0;
             physical_index < half_physical; ++physical_index) {
          AppendRouteMetadata(&rectangles, SourceRectangle{
              shard.owner_rank(), shard.shard_id(),
              sam::local::CheckedMultiply(
                  {physical_index, extent[2]}),
              source_stride, row_begin,
              sam::local::CheckedAdd(
                  {sam::local::CheckedMultiply({physical_index, right}),
                   begin[2]}),
              row_count, extent[2]});
        }
        break;
      }
      default:
        throw sam::local::LocalInputError(
            "unknown factorization boundary side");
    }
  }
  if (!found_source_block) {
    throw sam::local::LocalInputError(
        "factorization source block is absent from the gate layout");
  }
  if (sam::local::CheckedMultiply(
          {destination.global_matrix_shape()[0],
           destination.global_matrix_shape()[1]}) !=
      sam::local::CheckedMultiply({left, physical, right})) {
    throw sam::local::InternalFault(
        "redistribution reshape changed the source element count");
  }
  return rectangles;
}

void AppendBoundedRectangle(
    std::size_t source_rank, std::size_t destination_rank,
    std::size_t source_shard_id, std::size_t source_linear_offset,
    std::size_t destination_linear_offset, std::size_t row_count,
    std::size_t row_elements, std::size_t source_row_stride,
    std::size_t destination_row_stride, std::size_t max_chunk_elements,
    std::vector<RedistributionChunk> *chunks,
    std::vector<std::size_t> *send_elements,
    std::vector<std::size_t> *receive_elements,
    std::vector<std::size_t> *max_send_chunk,
    std::vector<std::size_t> *max_receive_chunk,
    std::size_t *total_elements) {
  std::size_t column_offset = 0;
  while (column_offset < row_elements) {
    const auto bounded_columns =
        std::min(row_elements - column_offset, max_chunk_elements);
    const auto rows_per_chunk = max_chunk_elements / bounded_columns;
    std::size_t row_offset = 0;
    while (row_offset < row_count) {
      const auto bounded_rows =
          std::min(row_count - row_offset, rows_per_chunk);
      const auto element_count = sam::local::CheckedMultiply(
          {bounded_rows, bounded_columns});
      const auto source_offset = sam::local::CheckedAdd(
          {source_linear_offset,
           sam::local::CheckedMultiply({row_offset, source_row_stride}),
           column_offset});
      const auto destination_offset = sam::local::CheckedAdd(
          {destination_linear_offset,
           sam::local::CheckedMultiply(
               {row_offset, destination_row_stride}),
           column_offset});
      AppendRouteMetadata(chunks, RedistributionChunk{
          source_rank, destination_rank, source_shard_id, source_offset,
          destination_offset, bounded_rows, bounded_columns,
          source_row_stride, destination_row_stride, element_count,
          chunks->size()});
      (*send_elements)[source_rank] = sam::local::CheckedAdd(
          {(*send_elements)[source_rank], element_count});
      (*receive_elements)[destination_rank] = sam::local::CheckedAdd(
          {(*receive_elements)[destination_rank], element_count});
      (*max_send_chunk)[source_rank] =
          std::max((*max_send_chunk)[source_rank], element_count);
      (*max_receive_chunk)[destination_rank] =
          std::max((*max_receive_chunk)[destination_rank], element_count);
      *total_elements =
          sam::local::CheckedAdd({*total_elements, element_count});
      row_offset += bounded_rows;
    }
    column_offset += bounded_columns;
  }
}

}  // namespace

RedistributionPlan::RedistributionPlan(
    std::string process_group_id,
    std::uint64_t source_layout_fingerprint,
    std::uint64_t destination_layout_fingerprint,
    std::size_t target_local_position,
    std::size_t max_chunk_elements,
    std::vector<RedistributionChunk> chunks,
    std::vector<std::size_t> send_elements_per_rank,
    std::vector<std::size_t> receive_elements_per_rank,
    std::size_t total_elements,
    std::size_t peak_staging_bytes_per_rank,
    std::uint64_t completion_event_id, std::uint64_t fingerprint)
    : process_group_id_(std::move(process_group_id)),
      source_layout_fingerprint_(source_layout_fingerprint),
      destination_layout_fingerprint_(destination_layout_fingerprint),
      target_local_position_(target_local_position),
      max_chunk_elements_(max_chunk_elements),
      chunks_(std::move(chunks)),
      send_elements_per_rank_(std::move(send_elements_per_rank)),
      receive_elements_per_rank_(std::move(receive_elements_per_rank)),
      total_elements_(total_elements),
      peak_staging_bytes_per_rank_(peak_staging_bytes_per_rank),
      completion_event_id_(completion_event_id),
      fingerprint_(fingerprint) {}

const std::string &RedistributionPlan::process_group_id() const noexcept {
  return process_group_id_;
}
std::uint64_t RedistributionPlan::source_layout_fingerprint() const noexcept {
  return source_layout_fingerprint_;
}
std::uint64_t RedistributionPlan::destination_layout_fingerprint()
    const noexcept {
  return destination_layout_fingerprint_;
}
std::size_t RedistributionPlan::target_local_position() const noexcept {
  return target_local_position_;
}
std::size_t RedistributionPlan::max_chunk_elements() const noexcept {
  return max_chunk_elements_;
}
const std::vector<RedistributionChunk> &RedistributionPlan::chunks()
    const noexcept {
  return chunks_;
}
const std::vector<std::size_t> &
RedistributionPlan::send_elements_per_rank() const noexcept {
  return send_elements_per_rank_;
}
const std::vector<std::size_t> &
RedistributionPlan::receive_elements_per_rank() const noexcept {
  return receive_elements_per_rank_;
}
std::size_t RedistributionPlan::total_elements() const noexcept {
  return total_elements_;
}
std::size_t RedistributionPlan::peak_staging_bytes_per_rank()
    const noexcept {
  return peak_staging_bytes_per_rank_;
}
std::uint64_t RedistributionPlan::completion_event_id() const noexcept {
  return completion_event_id_;
}
std::uint64_t RedistributionPlan::fingerprint() const noexcept {
  return fingerprint_;
}

RedistributionPlan PlanGateToFactorizationRedistribution(
    const GateLayout &source, const FactorizationLayout &destination,
    std::size_t max_chunk_elements, std::uint64_t completion_event_id) {
  const detail::PhysicalEndpointMap physical(
      destination.source_tensor_shape().extents()[1], 0);
  const auto target =
      destination.side() == FactorizationSide::kLeftBoundaryQr
          ? std::size_t{0}
          : physical.bit_count() - 1;
  return PlanGateToFactorizationRedistribution(
      source, destination, target, max_chunk_elements, completion_event_id);
}

RedistributionPlan PlanGateToFactorizationRedistribution(
    const GateLayout &source, const FactorizationLayout &destination,
    std::size_t target_local_position, std::size_t max_chunk_elements,
    std::uint64_t completion_event_id) {
  if (max_chunk_elements == 0 || completion_event_id == 0) {
    throw sam::local::LocalInputError(
        "redistribution chunk limit and completion event must be positive");
  }
  if (source.process_group_id() != destination.process_group_id() ||
      source.world_size() != destination.rank_order().size()) {
    throw sam::local::LocalInputError(
        "redistribution layouts must use the same process group");
  }

  const auto rectangles = BuildSourceRectangles(
      source, destination, target_local_position);
  const auto world_size = source.world_size();
  const auto matrix = destination.global_matrix_shape();
  const auto grid = destination.process_grid();
  const auto tile = destination.tile_shape();
  std::vector<std::size_t> local_columns(grid[1]);
  for (std::size_t process_column = 0; process_column < grid[1];
       ++process_column) {
    local_columns[process_column] =
        LocalExtent(matrix[1], tile[1], grid[1], process_column);
  }

  std::vector<RedistributionChunk> chunks;
  std::vector<std::size_t> send_elements(world_size, 0);
  std::vector<std::size_t> receive_elements(world_size, 0);
  std::vector<std::size_t> max_send_chunk(world_size, 0);
  std::vector<std::size_t> max_receive_chunk(world_size, 0);
  std::size_t total_elements = 0;

  for (const auto &rectangle : rectangles) {
    const auto row_end = sam::local::CheckedAdd(
        {rectangle.matrix_row_begin, rectangle.row_count});
    const auto column_end = sam::local::CheckedAdd(
        {rectangle.matrix_column_begin, rectangle.row_elements});
    if (row_end > matrix[0] || column_end > matrix[1]) {
      throw sam::local::InternalFault(
          "source rectangle exceeds the factorization matrix");
    }
    const auto first_tile_row = rectangle.matrix_row_begin / tile[0];
    const auto last_tile_row = (row_end - 1) / tile[0];
    const auto first_tile_column =
        rectangle.matrix_column_begin / tile[1];
    const auto last_tile_column = (column_end - 1) / tile[1];
    for (std::size_t tile_row = first_tile_row;
         tile_row <= last_tile_row; ++tile_row) {
      const auto tile_row_begin =
          sam::local::CheckedMultiply({tile_row, tile[0]});
      const auto intersection_row_begin =
          std::max(rectangle.matrix_row_begin, tile_row_begin);
      const auto intersection_row_end =
          std::min(row_end,
                   sam::local::CheckedAdd({tile_row_begin, tile[0]}));
      const auto process_row = tile_row % grid[0];
      const auto local_row = sam::local::CheckedAdd(
          {sam::local::CheckedMultiply(
               {tile_row / grid[0], tile[0]}),
           intersection_row_begin - tile_row_begin});
      for (std::size_t tile_column = first_tile_column;
           tile_column <= last_tile_column; ++tile_column) {
        const auto tile_column_begin =
            sam::local::CheckedMultiply({tile_column, tile[1]});
        const auto intersection_column_begin =
            std::max(rectangle.matrix_column_begin, tile_column_begin);
        const auto intersection_column_end =
            std::min(column_end,
                     sam::local::CheckedAdd(
                         {tile_column_begin, tile[1]}));
        const auto process_column = tile_column % grid[1];
        const auto destination_rank = destination.rank_order()[
            process_row * grid[1] + process_column];
        const auto local_column = sam::local::CheckedAdd(
            {sam::local::CheckedMultiply(
                 {tile_column / grid[1], tile[1]}),
             intersection_column_begin - tile_column_begin});
        const auto destination_offset = sam::local::CheckedAdd(
            {sam::local::CheckedMultiply(
                 {local_row, local_columns[process_column]}),
             local_column});
        const auto source_offset = sam::local::CheckedAdd(
            {rectangle.source_linear_offset,
             sam::local::CheckedMultiply(
                 {intersection_row_begin - rectangle.matrix_row_begin,
                  rectangle.source_row_stride}),
             intersection_column_begin - rectangle.matrix_column_begin});
        AppendBoundedRectangle(
            rectangle.source_rank, destination_rank,
            rectangle.source_shard_id, source_offset, destination_offset,
            intersection_row_end - intersection_row_begin,
            intersection_column_end - intersection_column_begin,
            rectangle.source_row_stride, local_columns[process_column],
            max_chunk_elements, &chunks, &send_elements, &receive_elements,
            &max_send_chunk, &max_receive_chunk, &total_elements);
      }
    }
  }

  if (total_elements != destination.source_tensor_shape().element_count()) {
    throw sam::local::InternalFault(
        "redistribution plan does not cover the source exactly once");
  }
  std::size_t peak_staging_bytes = 0;
  for (std::size_t rank = 0; rank < world_size; ++rank) {
    const auto simultaneous_elements = sam::local::CheckedAdd(
        {max_send_chunk[rank], max_receive_chunk[rank]});
    peak_staging_bytes = std::max(
        peak_staging_bytes,
        sam::local::CheckedMultiply(
            {simultaneous_elements, sizeof(sam::Complex)}));
  }
  std::uint64_t fingerprint = kFnvOffset;
  HashString(&fingerprint, "sam.gate_to_factorization_redistribution.v2");
  HashString(&fingerprint, source.process_group_id());
  HashU64(&fingerprint, source.fingerprint());
  HashU64(&fingerprint, destination.fingerprint());
  HashSize(&fingerprint, target_local_position);
  HashSize(&fingerprint, max_chunk_elements);
  HashU64(&fingerprint, completion_event_id);
  HashSize(&fingerprint, chunks.size());
  for (const auto &chunk : chunks) {
    HashSize(&fingerprint, chunk.source_rank);
    HashSize(&fingerprint, chunk.destination_rank);
    HashSize(&fingerprint, chunk.source_shard_id);
    HashSize(&fingerprint, chunk.source_linear_offset);
    HashSize(&fingerprint, chunk.destination_linear_offset);
    HashSize(&fingerprint, chunk.row_count);
    HashSize(&fingerprint, chunk.row_elements);
    HashSize(&fingerprint, chunk.source_row_stride);
    HashSize(&fingerprint, chunk.destination_row_stride);
    HashSize(&fingerprint, chunk.element_count);
    HashSize(&fingerprint, chunk.ordinal);
  }
  for (const auto elements : send_elements) HashSize(&fingerprint, elements);
  for (const auto elements : receive_elements) {
    HashSize(&fingerprint, elements);
  }
  HashSize(&fingerprint, total_elements);
  HashSize(&fingerprint, peak_staging_bytes);
  return RedistributionPlan(
      source.process_group_id(), source.fingerprint(),
      destination.fingerprint(), target_local_position, max_chunk_elements,
      std::move(chunks),
      std::move(send_elements), std::move(receive_elements), total_elements,
      peak_staging_bytes, completion_event_id, fingerprint);
}

}  // namespace sam::distributed

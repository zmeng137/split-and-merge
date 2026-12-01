#include "distributed/persistent_tensor_layout.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);
constexpr std::size_t kNoLocalOwner =
    std::numeric_limits<std::size_t>::max();

void HashByte(unsigned char value, std::uint64_t *hash) noexcept {
  *hash ^= static_cast<std::uint64_t>(value);
  *hash *= kFnvPrime;
}

void HashWord(std::uint64_t value, std::uint64_t *hash) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    HashByte(static_cast<unsigned char>((value >> shift) & UINT64_C(0xff)),
             hash);
  }
}

void HashText(std::string_view text, std::uint64_t *hash) noexcept {
  HashWord(static_cast<std::uint64_t>(text.size()), hash);
  for (const unsigned char value : text) HashByte(value, hash);
}

std::uint64_t Nonzero(std::uint64_t value) noexcept {
  return value == 0 ? UINT64_C(1) : value;
}

std::size_t CheckedCeilDiv(std::size_t numerator, std::size_t denominator) {
  if (denominator == 0) {
    throw sam::local::LocalInputError(
        "persistent tensor divisor must be positive");
  }
  return numerator / denominator + (numerator % denominator != 0 ? 1 : 0);
}

void RequireRankThree(const TensorShape &shape) {
  if (shape.rank() != 3 ||
      shape.scalar_type() != DistributedScalarType::kComplex128) {
    throw sam::local::LocalInputError(
        "persistent tensor shape must be rank-3 complex128");
  }
}

void RequireUniqueRanks(const std::vector<std::size_t> &rank_order) {
  if (rank_order.empty()) {
    throw sam::local::LocalInputError(
        "persistent tensor rank order must be nonempty");
  }
  for (std::size_t left = 0; left < rank_order.size(); ++left) {
    for (std::size_t right = left + 1; right < rank_order.size(); ++right) {
      if (rank_order[left] == rank_order[right]) {
        throw sam::local::LocalInputError(
            "persistent tensor rank order must be unique");
      }
    }
  }
}

void RequireFullRankPermutation(
    const std::vector<std::size_t> &rank_order,
    const std::vector<std::size_t> &per_rank_usable_bytes,
    const std::vector<std::size_t> &per_rank_non_tensor_stage_bytes) {
  RequireUniqueRanks(rank_order);
  if (rank_order.size() != per_rank_usable_bytes.size() ||
      rank_order.size() != per_rank_non_tensor_stage_bytes.size()) {
    throw sam::local::LocalInputError(
        "persistent tensor rank order and both rank-budget vectors must have "
        "equal size");
  }
  std::vector<bool> seen(rank_order.size(), false);
  for (const auto rank : rank_order) {
    if (rank >= rank_order.size() || seen[rank]) {
      throw sam::local::LocalInputError(
          "persistent tensor rank order must permute logical ranks");
    }
    seen[rank] = true;
  }
}

void RequireOptionalPlacementVectors(
    const PersistentTensorPlacementRequest &request) {
  const auto ranks = request.rank_order.size();
  const auto rank_vector_valid = [ranks](const auto &values) {
    return values.empty() || values.size() == ranks;
  };
  if (!rank_vector_valid(request.per_rank_affinity_bytes) ||
      !rank_vector_valid(request.per_rank_available_resident_bytes) ||
      !rank_vector_valid(request.per_rank_available_workspace_bytes) ||
      request.per_rank_available_resident_bytes.empty() !=
          request.per_rank_available_workspace_bytes.empty()) {
    throw sam::local::LocalInputError(
        "persistent placement optional rank vectors have invalid width");
  }
  const auto active_vector_valid = [ranks](const auto &values) {
    return values.empty() || values.size() == ranks + 1;
  };
  if (!active_vector_valid(
          request.per_active_rank_resident_stage_bytes) ||
      !active_vector_valid(
          request.per_active_rank_workspace_stage_bytes) ||
      request.per_active_rank_resident_stage_bytes.empty() !=
          request.per_active_rank_workspace_stage_bytes.empty() ||
      (!request.per_active_rank_resident_stage_bytes.empty() &&
       (request.per_active_rank_resident_stage_bytes.front() != 0 ||
        request.per_active_rank_workspace_stage_bytes.front() != 0))) {
    throw sam::local::LocalInputError(
        "persistent placement active-rank overhead vectors are invalid");
  }
  const auto &global = request.global_shape.extents();
  for (std::size_t index = 0;
       index < request.per_rank_source_ranges.size(); ++index) {
    const auto &range = request.per_rank_source_ranges[index];
    if (range.owner_rank >= ranks) {
      throw sam::local::LocalInputError(
          "persistent placement source owner is outside the group");
    }
    for (std::size_t axis = 0; axis < 3; ++axis) {
      if (range.extent[axis] == 0 || range.begin[axis] > global[axis] ||
          range.extent[axis] > global[axis] - range.begin[axis]) {
        throw sam::local::LocalInputError(
            "persistent placement source range is invalid");
      }
    }
    for (std::size_t prior = 0; prior < index; ++prior) {
      const auto &left = request.per_rank_source_ranges[prior];
      bool overlaps = true;
      for (std::size_t axis = 0; axis < 3; ++axis) {
        const auto left_end = left.begin[axis] + left.extent[axis];
        const auto right_end = range.begin[axis] + range.extent[axis];
        overlaps = overlaps && left.begin[axis] < right_end &&
                   range.begin[axis] < left_end;
      }
      if (overlaps) {
        throw sam::local::LocalInputError(
            "persistent placement source ranges overlap");
      }
    }
  }
}

std::array<std::size_t, 3> Extents(const TensorShape &shape) {
  return {shape.extents()[0], shape.extents()[1], shape.extents()[2]};
}

std::uint64_t LayoutFingerprint(
    PersistentPlacementKind kind,
    const PersistentMpsTensorIdentity &identity, const TensorShape &shape,
    const std::array<std::size_t, 3> &tile_shape,
    const std::array<std::size_t, 3> &process_grid,
    const std::string &process_group_id,
    const std::vector<std::size_t> &rank_order) {
  std::uint64_t hash = kFnvOffset;
  HashText("persistent-tensor-layout-v1", &hash);
  HashWord(static_cast<std::uint64_t>(kind), &hash);
  HashWord(identity.fingerprint(), &hash);
  HashWord(static_cast<std::uint64_t>(shape.scalar_type()), &hash);
  for (const auto extent : shape.extents()) {
    HashWord(static_cast<std::uint64_t>(extent), &hash);
  }
  for (const auto extent : tile_shape) {
    HashWord(static_cast<std::uint64_t>(extent), &hash);
  }
  for (const auto extent : process_grid) {
    HashWord(static_cast<std::uint64_t>(extent), &hash);
  }
  HashText(process_group_id, &hash);
  HashWord(static_cast<std::uint64_t>(rank_order.size()), &hash);
  for (const auto rank : rank_order) {
    HashWord(static_cast<std::uint64_t>(rank), &hash);
  }
  return Nonzero(hash);
}

std::array<std::size_t, 3> TileCounts(
    const TensorShape &shape,
    const std::array<std::size_t, 3> &tile_shape) {
  std::array<std::size_t, 3> result{};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    if (tile_shape[axis] == 0) {
      throw sam::local::LocalInputError(
          "persistent tensor tile extents must be positive");
    }
    result[axis] = CheckedCeilDiv(shape.extents()[axis], tile_shape[axis]);
  }
  return result;
}

std::size_t GridProduct(
    const std::array<std::size_t, 3> &process_grid) {
  for (const auto extent : process_grid) {
    if (extent == 0) {
      throw sam::local::LocalInputError(
          "persistent tensor process-grid extents must be positive");
    }
  }
  return sam::local::CheckedMultiply(
      {process_grid[0], process_grid[1], process_grid[2]});
}

}  // namespace

PersistentTensorLayoutV1 PersistentTensorLayoutV1::Create(
    PersistentPlacementKind kind,
    const PersistentMpsTensorIdentity &identity, const TensorShape &shape,
    std::array<std::size_t, 3> tile_shape,
    std::array<std::size_t, 3> process_grid,
    std::string process_group_id, std::vector<std::size_t> rank_order) {
  RequireRankThree(shape);
  if (process_group_id.empty()) {
    throw sam::local::LocalInputError(
        "persistent tensor process-group ID must be nonempty");
  }
  RequireUniqueRanks(rank_order);
  if (GridProduct(process_grid) != rank_order.size()) {
    throw sam::local::LocalInputError(
        "persistent tensor grid product must equal rank-order size");
  }
  const auto tile_counts = TileCounts(shape, tile_shape);
  const auto total_tiles = sam::local::CheckedMultiply(
      {tile_counts[0], tile_counts[1], tile_counts[2]});
  const auto fingerprint = LayoutFingerprint(
      kind, identity, shape, tile_shape, process_grid, process_group_id,
      rank_order);
  return PersistentTensorLayoutV1(
      kind, identity, shape, tile_shape, tile_counts, process_grid,
      std::move(process_group_id), std::move(rank_order), total_tiles,
      fingerprint);
}

namespace {

std::array<std::size_t, 3> ProcessCoordinate(
    const std::array<std::size_t, 3> &process_grid,
    std::size_t process_slot) {
  const auto yz = sam::local::CheckedMultiply(
      {process_grid[1], process_grid[2]});
  return {process_slot / yz, (process_slot % yz) / process_grid[2],
          process_slot % process_grid[2]};
}

std::size_t ProcessSlot(
    const std::array<std::size_t, 3> &process_grid,
    const std::array<std::size_t, 3> &coordinate) {
  return sam::local::CheckedAdd(
      {sam::local::CheckedMultiply(
           {coordinate[0], process_grid[1], process_grid[2]}),
       sam::local::CheckedMultiply({coordinate[1], process_grid[2]}),
       coordinate[2]});
}

std::size_t RankSlot(const PersistentTensorLayoutV1 &layout,
                     std::size_t logical_rank) {
  return layout.process_slot_for_rank(logical_rank);
}

std::size_t AxisOwnedTileCount(std::size_t tile_count,
                               std::size_t grid_extent,
                               std::size_t process_coordinate) {
  if (process_coordinate >= tile_count) return 0;
  return 1 + (tile_count - 1 - process_coordinate) / grid_extent;
}

std::size_t AxisTileExtent(std::size_t global_extent, std::size_t tile_extent,
                           std::size_t tile_index) {
  const auto begin = sam::local::CheckedMultiply({tile_index, tile_extent});
  return std::min(tile_extent, global_extent - begin);
}

std::size_t AxisOwnedExtentTotal(std::size_t global_extent,
                                 std::size_t tile_extent,
                                 std::size_t tile_count,
                                 std::size_t grid_extent,
                                 std::size_t process_coordinate) {
  const auto count =
      AxisOwnedTileCount(tile_count, grid_extent, process_coordinate);
  if (count == 0) return 0;
  auto total = sam::local::CheckedMultiply({count, tile_extent});
  const auto final_tile = tile_count - 1;
  if (final_tile % grid_extent == process_coordinate) {
    const auto edge = AxisTileExtent(global_extent, tile_extent, final_tile);
    total -= tile_extent - edge;
  }
  return total;
}

std::array<std::size_t, 3> LocalTileCounts(
    const PersistentTensorLayoutV1 &layout,
    const std::array<std::size_t, 3> &process_coordinate) {
  std::array<std::size_t, 3> counts{};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    counts[axis] = AxisOwnedTileCount(
        layout.tile_counts()[axis], layout.process_grid()[axis],
        process_coordinate[axis]);
  }
  return counts;
}

std::size_t ExpectedLocalElements(const PersistentTensorLayoutV1 &layout,
                                  std::size_t logical_rank) {
  const auto slot = RankSlot(layout, logical_rank);
  if (slot == layout.rank_order().size()) return 0;
  const auto process = ProcessCoordinate(layout.process_grid(), slot);
  std::array<std::size_t, 3> owned_extents{};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    owned_extents[axis] = AxisOwnedExtentTotal(
        layout.global_shape().extents()[axis], layout.tile_shape()[axis],
        layout.tile_counts()[axis], layout.process_grid()[axis],
        process[axis]);
  }
  return sam::local::CheckedMultiply(
      {owned_extents[0], owned_extents[1], owned_extents[2]});
}

std::array<std::size_t, 3> CandidateTileShape(
    const TensorShape &shape,
    const std::array<std::size_t, 3> &process_grid) {
  std::array<std::size_t, 3> tile_shape{};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    tile_shape[axis] =
        CheckedCeilDiv(shape.extents()[axis], process_grid[axis]);
  }
  return tile_shape;
}

std::size_t CandidateLocalTensorBytes(
    const TensorShape &shape,
    const std::array<std::size_t, 3> &tile_shape,
    const std::array<std::size_t, 3> &process_grid,
    std::size_t process_slot) {
  const auto tile_counts = TileCounts(shape, tile_shape);
  const auto process = ProcessCoordinate(process_grid, process_slot);
  std::array<std::size_t, 3> owned_extents{};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    owned_extents[axis] = AxisOwnedExtentTotal(
        shape.extents()[axis], tile_shape[axis], tile_counts[axis],
        process_grid[axis], process[axis]);
  }
  const auto elements = sam::local::CheckedMultiply(
      {owned_extents[0], owned_extents[1], owned_extents[2]});
  return sam::local::CheckedMultiply({elements, sizeof(sam::Complex)});
}

std::vector<std::array<std::size_t, 3>> EnumerateProcessGrids(
    const TensorShape &shape, std::size_t rank_count) {
  std::vector<std::array<std::size_t, 3>> grids;
  for (std::size_t first = 1; first <= rank_count; ++first) {
    if (rank_count % first != 0) continue;
    const auto remaining = rank_count / first;
    for (std::size_t second = 1; second <= remaining; ++second) {
      if (remaining % second != 0) continue;
      grids.push_back({first, second, remaining / second});
    }
  }
  std::sort(grids.begin(), grids.end(), [&shape](const auto &left,
                                                 const auto &right) {
    const auto left_tile = CandidateTileShape(shape, left);
    const auto right_tile = CandidateTileShape(shape, right);
    std::size_t left_peak = 0;
    std::size_t right_peak = 0;
    const auto rank_count = GridProduct(left);
    for (std::size_t slot = 0; slot < rank_count; ++slot) {
      left_peak = std::max(
          left_peak,
          CandidateLocalTensorBytes(shape, left_tile, left, slot));
      right_peak = std::max(
          right_peak,
          CandidateLocalTensorBytes(shape, right_tile, right, slot));
    }
    return left_peak != right_peak ? left_peak < right_peak : left < right;
  });
  return grids;
}

std::size_t SaturatingAdd(std::size_t left, std::size_t right) noexcept {
  return right > std::numeric_limits<std::size_t>::max() - left
             ? std::numeric_limits<std::size_t>::max()
             : left + right;
}

std::size_t RankAffinity(
    const PersistentTensorPlacementRequest &request,
    std::size_t logical_rank) noexcept {
  return request.per_rank_affinity_bytes.empty()
             ? 0
             : request.per_rank_affinity_bytes[logical_rank];
}

std::size_t CandidateRetainedBytes(
    const PersistentTensorPlacementRequest &request,
    const std::array<std::size_t, 3> &tile_shape,
    const std::array<std::size_t, 3> &process_grid,
    std::size_t process_slot, std::size_t logical_rank) {
  if (request.per_rank_source_ranges.empty()) {
    return RankAffinity(request, logical_rank);
  }
  const auto process = ProcessCoordinate(process_grid, process_slot);
  std::array<std::size_t, 3> target_begin{};
  std::array<std::size_t, 3> target_end{};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    target_begin[axis] =
        sam::local::CheckedMultiply({process[axis], tile_shape[axis]});
    if (target_begin[axis] >= request.global_shape.extents()[axis]) return 0;
    target_end[axis] = std::min(
        request.global_shape.extents()[axis],
        sam::local::CheckedAdd({target_begin[axis], tile_shape[axis]}));
  }
  std::size_t retained_elements = 0;
  for (const auto &source : request.per_rank_source_ranges) {
    if (source.owner_rank != logical_rank) continue;
    std::array<std::size_t, 3> overlap{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const auto source_end =
          sam::local::CheckedAdd({source.begin[axis], source.extent[axis]});
      const auto begin = std::max(source.begin[axis], target_begin[axis]);
      const auto end = std::min(source_end, target_end[axis]);
      if (begin >= end) {
        overlap = {0, 0, 0};
        break;
      }
      overlap[axis] = end - begin;
    }
    if (overlap[0] == 0) continue;
    retained_elements = sam::local::CheckedAdd(
        {retained_elements,
         sam::local::CheckedMultiply(
             {overlap[0], overlap[1], overlap[2]})});
  }
  return sam::local::CheckedMultiply(
      {retained_elements, sizeof(sam::Complex)});
}

std::size_t ActiveResidentStageBytes(
    const PersistentTensorPlacementRequest &request,
    std::size_t active_count) noexcept {
  return request.per_active_rank_resident_stage_bytes.empty()
             ? 0
             : request.per_active_rank_resident_stage_bytes[active_count];
}

std::size_t ActiveWorkspaceStageBytes(
    const PersistentTensorPlacementRequest &request,
    std::size_t active_count) noexcept {
  return request.per_active_rank_workspace_stage_bytes.empty()
             ? 0
             : request.per_active_rank_workspace_stage_bytes[active_count];
}

bool RankCanHoldSlot(
    const PersistentTensorPlacementRequest &request,
    std::size_t logical_rank, std::size_t local_tensor_bytes,
    std::size_t active_count) {
  const auto resident_stage =
      ActiveResidentStageBytes(request, active_count);
  const auto workspace_stage = sam::local::CheckedAdd(
      {request.all_rank_workspace_stage_bytes,
       ActiveWorkspaceStageBytes(request, active_count)});
  const auto resident_required =
      sam::local::CheckedAdd({local_tensor_bytes, resident_stage});
  const auto total_required = sam::local::CheckedAdd(
      {resident_required, workspace_stage,
       request.per_rank_non_tensor_stage_bytes[logical_rank]});
  const auto usable_bytes = request.per_rank_usable_bytes[logical_rank];
  if (total_required > usable_bytes) return false;
  if (request.per_rank_available_resident_bytes.empty()) return true;
  return resident_required <=
             request.per_rank_available_resident_bytes[logical_rank] &&
         workspace_stage <=
             request.per_rank_available_workspace_bytes[logical_rank];
}

bool AllRanksCanPayCommonStage(
    const PersistentTensorPlacementRequest &request) {
  for (std::size_t rank = 0; rank < request.rank_order.size(); ++rank) {
    const auto total = sam::local::CheckedAdd(
        {request.all_rank_workspace_stage_bytes,
         request.per_rank_non_tensor_stage_bytes[rank]});
    if (total > request.per_rank_usable_bytes[rank]) return false;
    if (!request.per_rank_available_workspace_bytes.empty() &&
        request.all_rank_workspace_stage_bytes >
            request.per_rank_available_workspace_bytes[rank]) {
      return false;
    }
  }
  return true;
}

struct RankSubsetScore {
  std::size_t affinity_bytes;
  std::size_t usable_bytes;
};

RankSubsetScore AddRankScore(
    const RankSubsetScore &tail, std::size_t retained_bytes,
    const PersistentTensorPlacementRequest &request,
    std::size_t logical_rank) noexcept {
  return {SaturatingAdd(tail.affinity_bytes, retained_bytes),
          SaturatingAdd(tail.usable_bytes,
                        request.per_rank_usable_bytes[logical_rank])};
}

bool SameScore(const RankSubsetScore &left,
               const RankSubsetScore &right) noexcept {
  return left.affinity_bytes == right.affinity_bytes &&
         left.usable_bytes == right.usable_bytes;
}

bool BetterScore(const RankSubsetScore &left,
                 const RankSubsetScore &right,
                 bool locality_first) noexcept {
  if (locality_first && left.affinity_bytes != right.affinity_bytes) {
    return left.affinity_bytes > right.affinity_bytes;
  }
  if (left.usable_bytes != right.usable_bytes) {
    return left.usable_bytes > right.usable_bytes;
  }
  return !locality_first && left.affinity_bytes > right.affinity_bytes;
}

struct RankSubsetSelection {
  std::vector<std::size_t> active_ranks;
  RankSubsetScore score;
};

std::optional<RankSubsetSelection> FindActiveRanksForGrid(
    const PersistentTensorPlacementRequest &request,
    const std::array<std::size_t, 3> &process_grid,
    const std::array<std::size_t, 3> &tile_shape) {
  const auto active_count = GridProduct(process_grid);
  const auto rank_count = request.rank_order.size();
  std::vector<std::size_t> required_tensor_bytes(active_count);
  std::vector<std::vector<std::size_t>> retained_bytes(
      active_count, std::vector<std::size_t>(rank_count, 0));
  for (std::size_t slot = 0; slot < active_count; ++slot) {
    required_tensor_bytes[slot] = CandidateLocalTensorBytes(
        request.global_shape, tile_shape, process_grid, slot);
    for (std::size_t rank = 0; rank < rank_count; ++rank) {
      retained_bytes[slot][rank] = CandidateRetainedBytes(
          request, tile_shape, process_grid, slot, rank);
    }
  }

  // When complete_stage_peak equals the tensor payload, per-slot feasibility
  // already proves the aggregate bound. That production case may therefore
  // optimize locality first. Larger legacy stage peaks retain budget-first
  // selection so existing aggregate semantics remain unchanged.
  const bool locality_first =
      request.complete_stage_peak_bytes ==
          request.global_shape.byte_count() &&
      (!request.per_rank_affinity_bytes.empty() ||
       !request.per_rank_source_ranges.empty());
  std::vector<std::vector<std::optional<RankSubsetScore>>> best(
      rank_count + 1,
      std::vector<std::optional<RankSubsetScore>>(active_count + 1));
  for (std::size_t index = 0; index <= rank_count; ++index) {
    best[index][active_count] = RankSubsetScore{0, 0};
  }
  for (std::size_t index = rank_count; index-- > 0;) {
    const auto rank = request.rank_order[index];
    for (std::size_t slot = active_count; slot-- > 0;) {
      best[index][slot] = best[index + 1][slot];
      if (!RankCanHoldSlot(
              request, rank, required_tensor_bytes[slot], active_count) ||
          !best[index + 1][slot + 1].has_value()) {
        continue;
      }
      const auto take =
          AddRankScore(*best[index + 1][slot + 1],
                       retained_bytes[slot][rank], request, rank);
      if (!best[index][slot].has_value() ||
          BetterScore(take, *best[index][slot], locality_first) ||
          SameScore(take, *best[index][slot])) {
        best[index][slot] = take;
      }
    }
  }
  if (!best[0][0].has_value() ||
      best[0][0]->usable_bytes < request.complete_stage_peak_bytes) {
    return std::nullopt;
  }

  std::vector<std::size_t> active_ranks;
  active_ranks.reserve(active_count);
  std::size_t slot = 0;
  for (std::size_t index = 0;
       index < rank_count && slot < active_count; ++index) {
    const auto rank = request.rank_order[index];
    if (!RankCanHoldSlot(
            request, rank, required_tensor_bytes[slot], active_count) ||
        !best[index + 1][slot + 1].has_value()) {
      continue;
    }
    const auto take =
        AddRankScore(*best[index + 1][slot + 1],
                     retained_bytes[slot][rank], request, rank);
    if (!SameScore(take, *best[index][slot])) continue;
    active_ranks.push_back(rank);
    ++slot;
  }
  if (active_ranks.size() != active_count) {
    throw sam::local::InternalFault(
        "persistent distributed rank-subset reconstruction failed");
  }
  return RankSubsetSelection{std::move(active_ranks), *best[0][0]};
}

struct DistributedCandidate {
  std::vector<std::size_t> active_ranks;
  std::array<std::size_t, 3> process_grid;
  std::array<std::size_t, 3> tile_shape;
  RankSubsetScore score;
};

std::optional<DistributedCandidate> FindDistributedCandidate(
    const PersistentTensorPlacementRequest &request) {
  const auto rank_count = request.rank_order.size();
  if (rank_count < 2) return std::nullopt;
  const auto candidates_for_count = [&request](std::size_t active_count) {
    std::vector<DistributedCandidate> candidates;
    const auto grids =
        EnumerateProcessGrids(request.global_shape, active_count);
    for (const auto &grid : grids) {
      if (request.partition_policy ==
              PersistentTensorPartitionPolicy::kPhysicalAxisOnly &&
          (grid[0] != 1 || grid[2] != 1)) {
        continue;
      }
      const auto tile_shape = CandidateTileShape(request.global_shape, grid);
      auto selection =
          FindActiveRanksForGrid(request, grid, tile_shape);
      if (selection.has_value()) {
        candidates.push_back(DistributedCandidate{
            std::move(selection->active_ranks), grid, tile_shape,
            selection->score});
      }
    }
    return candidates;
  };
  if (request.rank_count_policy ==
      PersistentRankCountPolicy::kMinimizeCommunication) {
    std::optional<DistributedCandidate> best;
    for (std::size_t active_count = 2; active_count <= rank_count;
         ++active_count) {
      auto candidates = candidates_for_count(active_count);
      for (auto &candidate : candidates) {
        const bool better =
            !best.has_value() ||
            candidate.score.affinity_bytes > best->score.affinity_bytes ||
            (candidate.score.affinity_bytes == best->score.affinity_bytes &&
             candidate.active_ranks.size() < best->active_ranks.size()) ||
            (candidate.score.affinity_bytes == best->score.affinity_bytes &&
             candidate.active_ranks.size() == best->active_ranks.size() &&
             candidate.score.usable_bytes > best->score.usable_bytes) ||
            (candidate.score.affinity_bytes == best->score.affinity_bytes &&
             candidate.active_ranks.size() == best->active_ranks.size() &&
             candidate.score.usable_bytes == best->score.usable_bytes &&
             candidate.active_ranks < best->active_ranks);
        if (better) best = std::move(candidate);
      }
    }
    return best;
  } else {
    for (std::size_t active_count = rank_count; active_count > 1;
         --active_count) {
      auto candidates = candidates_for_count(active_count);
      if (!candidates.empty()) return std::move(candidates.front());
    }
  }
  return std::nullopt;
}

}  // namespace

PersistentTensorLayoutV1::PersistentTensorLayoutV1(
    PersistentPlacementKind placement_kind,
    const PersistentMpsTensorIdentity &identity, const TensorShape &global_shape,
    std::array<std::size_t, 3> tile_shape,
    std::array<std::size_t, 3> tile_counts,
    std::array<std::size_t, 3> process_grid, std::string process_group_id,
    std::vector<std::size_t> rank_order, std::size_t total_tile_count,
    std::uint64_t fingerprint)
    : version_("persistent-tensor-layout-v1"),
      placement_kind_(placement_kind),
      identity_(identity),
      global_shape_(global_shape),
      tile_shape_(tile_shape),
      tile_counts_(tile_counts),
      process_grid_(process_grid),
      process_group_id_(std::move(process_group_id)),
      rank_order_(std::move(rank_order)),
      total_tile_count_(total_tile_count),
      fingerprint_(fingerprint) {
  process_slot_by_rank_.reserve(rank_order_.size());
  for (std::size_t slot = 0; slot < rank_order_.size(); ++slot) {
    process_slot_by_rank_.emplace(rank_order_[slot], slot);
  }
}

const std::string &PersistentTensorLayoutV1::version() const noexcept {
  return version_;
}
PersistentPlacementKind PersistentTensorLayoutV1::placement_kind() const
    noexcept {
  return placement_kind_;
}
const PersistentMpsTensorIdentity &PersistentTensorLayoutV1::identity() const
    noexcept {
  return identity_;
}
const TensorShape &PersistentTensorLayoutV1::global_shape() const noexcept {
  return global_shape_;
}
const std::array<std::size_t, 3> &PersistentTensorLayoutV1::tile_shape() const
    noexcept {
  return tile_shape_;
}
const std::array<std::size_t, 3> &PersistentTensorLayoutV1::tile_counts() const
    noexcept {
  return tile_counts_;
}
const std::array<std::size_t, 3> &PersistentTensorLayoutV1::process_grid() const
    noexcept {
  return process_grid_;
}
const std::string &PersistentTensorLayoutV1::process_group_id() const noexcept {
  return process_group_id_;
}
const std::vector<std::size_t> &PersistentTensorLayoutV1::rank_order() const
    noexcept {
  return rank_order_;
}
std::size_t PersistentTensorLayoutV1::process_slot_for_rank(
    std::size_t logical_rank) const {
  const auto found = process_slot_by_rank_.find(logical_rank);
  return found == process_slot_by_rank_.end() ? rank_order_.size()
                                               : found->second;
}
std::size_t PersistentTensorLayoutV1::total_tile_count() const noexcept {
  return total_tile_count_;
}
std::uint64_t PersistentTensorLayoutV1::fingerprint() const noexcept {
  return fingerprint_;
}

PersistentTensorPlacementPlan::PersistentTensorPlacementPlan(
    PersistentPlacementKind placement_kind,
    const PersistentMpsTensorIdentity &identity, const TensorShape &global_shape,
    std::string process_group_id, std::vector<std::size_t> rank_order,
    std::array<std::size_t, 3> tile_shape,
    std::array<std::size_t, 3> process_grid,
    std::size_t complete_stage_peak_bytes, std::size_t local_owner_rank,
    std::uint64_t fingerprint)
    : placement_kind_(placement_kind),
      identity_(identity),
      global_shape_(global_shape),
      process_group_id_(std::move(process_group_id)),
      rank_order_(std::move(rank_order)),
      tile_shape_(tile_shape),
      process_grid_(process_grid),
      complete_stage_peak_bytes_(complete_stage_peak_bytes),
      local_owner_rank_(local_owner_rank),
      fingerprint_(fingerprint) {}

PersistentPlacementKind PersistentTensorPlacementPlan::placement_kind() const
    noexcept {
  return placement_kind_;
}
const PersistentMpsTensorIdentity &PersistentTensorPlacementPlan::identity()
    const noexcept {
  return identity_;
}
const TensorShape &PersistentTensorPlacementPlan::global_shape() const noexcept {
  return global_shape_;
}
const std::string &PersistentTensorPlacementPlan::process_group_id() const
    noexcept {
  return process_group_id_;
}
const std::vector<std::size_t> &PersistentTensorPlacementPlan::rank_order()
    const noexcept {
  return rank_order_;
}
const std::array<std::size_t, 3> &PersistentTensorPlacementPlan::tile_shape()
    const noexcept {
  return tile_shape_;
}
const std::array<std::size_t, 3> &PersistentTensorPlacementPlan::process_grid()
    const noexcept {
  return process_grid_;
}
std::size_t PersistentTensorPlacementPlan::complete_stage_peak_bytes() const
    noexcept {
  return complete_stage_peak_bytes_;
}
std::size_t PersistentTensorPlacementPlan::local_owner_rank() const {
  if (placement_kind_ != PersistentPlacementKind::kLocal) {
    throw sam::local::LocalInputError(
        "distributed persistent placement has no local owner");
  }
  return local_owner_rank_;
}
std::uint64_t PersistentTensorPlacementPlan::fingerprint() const noexcept {
  return fingerprint_;
}

PersistentTensorPlacementPlan PlanPersistentTensorPlacement(
    PersistentTensorPlacementRequest request) {
  RequireRankThree(request.global_shape);
  if (request.process_group_id.empty()) {
    throw sam::local::LocalInputError(
        "persistent placement process-group ID must be nonempty");
  }
  RequireFullRankPermutation(request.rank_order,
                             request.per_rank_usable_bytes,
                             request.per_rank_non_tensor_stage_bytes);
  RequireOptionalPlacementVectors(request);
  if (request.complete_stage_peak_bytes == 0 ||
      request.complete_stage_peak_bytes < request.global_shape.byte_count()) {
    throw sam::local::LocalInputError(
        "complete persistent stage peak must include the tensor payload");
  }
  if (!AllRanksCanPayCommonStage(request)) {
    throw sam::local::ResourceLimit(
        "a persistent placement transport member lacks common workspace");
  }

  std::size_t best_rank = kNoLocalOwner;
  std::size_t best_affinity = 0;
  std::size_t best_budget = 0;
  const auto local_tile = Extents(request.global_shape);
  const std::array<std::size_t, 3> local_grid{1, 1, 1};
  for (const auto rank : request.rank_order) {
    const auto budget = request.per_rank_usable_bytes[rank];
    const auto affinity = CandidateRetainedBytes(
        request, local_tile, local_grid, 0, rank);
    if (budget >= request.complete_stage_peak_bytes &&
        RankCanHoldSlot(request, rank,
                        request.global_shape.byte_count(), 1) &&
        (best_rank == kNoLocalOwner || affinity > best_affinity ||
         (affinity == best_affinity && budget > best_budget) ||
         (affinity == best_affinity && budget == best_budget &&
          rank < best_rank))) {
      best_rank = rank;
      best_affinity = affinity;
      best_budget = budget;
    }
  }
  const bool gathering_would_immediately_reshard =
      request.input_is_already_distributed &&
      !request.next_stage_local_feasible;
  const bool local_feasible = best_rank != kNoLocalOwner &&
                              !gathering_would_immediately_reshard;
  std::optional<DistributedCandidate> distributed;
  if (!local_feasible ||
      request.rank_count_policy ==
          PersistentRankCountPolicy::kMinimizeCommunication) {
    distributed = FindDistributedCandidate(request);
  }
  bool choose_local = local_feasible;
  if (request.rank_count_policy ==
          PersistentRankCountPolicy::kMinimizeCommunication &&
      distributed.has_value() &&
      (!local_feasible ||
       distributed->score.affinity_bytes > best_affinity)) {
    choose_local = false;
  }

  PersistentPlacementKind kind = PersistentPlacementKind::kLocal;
  std::array<std::size_t, 3> process_grid{1, 1, 1};
  auto tile_shape = Extents(request.global_shape);
  std::vector<std::size_t> selected_ranks{best_rank};
  std::size_t local_owner = best_rank;
  if (!choose_local) {
    if (!distributed.has_value()) {
      distributed = FindDistributedCandidate(request);
    }
    if (!distributed.has_value()) {
      throw sam::local::ResourceLimit(
          "no persistent process grid and active rank subset fits every rank");
    }
    kind = PersistentPlacementKind::kDistributed;
    selected_ranks = distributed->active_ranks;
    local_owner = kNoLocalOwner;
    process_grid = distributed->process_grid;
    tile_shape = distributed->tile_shape;
  }
  const auto fingerprint = LayoutFingerprint(
      kind, request.identity, request.global_shape, tile_shape, process_grid,
      request.process_group_id, selected_ranks);
  return PersistentTensorPlacementPlan(
      kind, request.identity, request.global_shape,
      std::move(request.process_group_id), std::move(selected_ranks), tile_shape,
      process_grid, request.complete_stage_peak_bytes, local_owner, fingerprint);
}

PersistentTensorLayoutV1 BuildPersistentTensorLayoutV1(
    const PersistentTensorPlacementPlan &plan) {
  return PersistentTensorLayoutV1::Create(
      plan.placement_kind(), plan.identity(), plan.global_shape(),
      plan.tile_shape(), plan.process_grid(), plan.process_group_id(),
      plan.rank_order());
}

PersistentTensorLayoutV1 BuildExplicitPersistentTensorLayoutForTest(
    PersistentMpsTensorIdentity identity, TensorShape global_shape,
    std::array<std::size_t, 3> tile_shape,
    std::array<std::size_t, 3> process_grid,
    std::string process_group_id, std::vector<std::size_t> rank_order) {
  return BuildCanonicalPersistentTensorLayoutV1(
      identity, global_shape, tile_shape, process_grid,
      std::move(process_group_id), std::move(rank_order));
}

PersistentTensorLayoutV1 BuildCanonicalPersistentTensorLayoutV1(
    PersistentMpsTensorIdentity identity, TensorShape global_shape,
    std::array<std::size_t, 3> tile_shape,
    std::array<std::size_t, 3> process_grid,
    std::string process_group_id, std::vector<std::size_t> rank_order) {
  const auto kind = rank_order.size() == 1
                        ? PersistentPlacementKind::kLocal
                        : PersistentPlacementKind::kDistributed;
  return PersistentTensorLayoutV1::Create(
      kind, identity, global_shape, tile_shape, process_grid,
      std::move(process_group_id), std::move(rank_order));
}

PersistentTensorTileRange LocatePersistentTensorTile(
    const PersistentTensorLayoutV1 &layout,
    PersistentTensorTileCoordinate coordinate) {
  std::array<std::size_t, 3> begin{};
  std::array<std::size_t, 3> extent{};
  std::array<std::size_t, 3> process{};
  std::array<std::size_t, 3> preceding_owned_extent{};
  std::array<std::size_t, 3> all_owned_extent{};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    if (coordinate.tile_index[axis] >= layout.tile_counts()[axis]) {
      throw sam::local::LocalInputError(
          "persistent tensor tile coordinate is out of range");
    }
    begin[axis] = sam::local::CheckedMultiply(
        {coordinate.tile_index[axis], layout.tile_shape()[axis]});
    extent[axis] = AxisTileExtent(
        layout.global_shape().extents()[axis], layout.tile_shape()[axis],
        coordinate.tile_index[axis]);
    process[axis] =
        coordinate.tile_index[axis] % layout.process_grid()[axis];
    const auto preceding_count =
        (coordinate.tile_index[axis] - process[axis]) /
        layout.process_grid()[axis];
    preceding_owned_extent[axis] = sam::local::CheckedMultiply(
        {preceding_count, layout.tile_shape()[axis]});
    all_owned_extent[axis] = AxisOwnedExtentTotal(
        layout.global_shape().extents()[axis], layout.tile_shape()[axis],
        layout.tile_counts()[axis], layout.process_grid()[axis], process[axis]);
  }
  const auto slot = ProcessSlot(layout.process_grid(), process);
  const auto owner = layout.rank_order()[slot];
  const auto offset = sam::local::CheckedAdd(
      {sam::local::CheckedMultiply({preceding_owned_extent[0],
                                    all_owned_extent[1], all_owned_extent[2]}),
       sam::local::CheckedMultiply(
           {extent[0], preceding_owned_extent[1], all_owned_extent[2]}),
       sam::local::CheckedMultiply(
           {extent[0], extent[1], preceding_owned_extent[2]})});
  const auto elements =
      sam::local::CheckedMultiply({extent[0], extent[1], extent[2]});
  return {coordinate, begin, extent, elements, owner, offset};
}

std::size_t PersistentLocalTensorTileCount(
    const PersistentTensorLayoutV1 &layout, std::size_t logical_rank) {
  const auto slot = RankSlot(layout, logical_rank);
  if (slot == layout.rank_order().size()) return 0;
  const auto counts =
      LocalTileCounts(layout, ProcessCoordinate(layout.process_grid(), slot));
  return sam::local::CheckedMultiply({counts[0], counts[1], counts[2]});
}

PersistentTensorTileRange PersistentLocalTensorTileAt(
    const PersistentTensorLayoutV1 &layout, std::size_t logical_rank,
    std::size_t local_tile_ordinal) {
  const auto slot = RankSlot(layout, logical_rank);
  if (slot == layout.rank_order().size()) {
    throw sam::local::LocalInputError(
        "persistent tensor logical rank is outside the process group");
  }
  const auto process = ProcessCoordinate(layout.process_grid(), slot);
  const auto counts = LocalTileCounts(layout, process);
  const auto local_count =
      sam::local::CheckedMultiply({counts[0], counts[1], counts[2]});
  if (local_tile_ordinal >= local_count) {
    throw sam::local::LocalInputError(
        "persistent tensor local tile ordinal is out of range");
  }
  const auto yz = sam::local::CheckedMultiply({counts[1], counts[2]});
  const std::array<std::size_t, 3> local_coordinate{
      local_tile_ordinal / yz,
      (local_tile_ordinal % yz) / counts[2],
      local_tile_ordinal % counts[2]};
  PersistentTensorTileCoordinate global{};
  for (std::size_t axis = 0; axis < 3; ++axis) {
    global.tile_index[axis] = sam::local::CheckedAdd(
        {process[axis], sam::local::CheckedMultiply(
                            {local_coordinate[axis],
                             layout.process_grid()[axis]})});
  }
  return LocatePersistentTensorTile(layout, global);
}

bool TryLocatePersistentTensorElementV1(
    const PersistentTensorLayoutV1 &layout,
    const std::array<std::size_t, 3> coordinate,
    PersistentTensorElementLocationV1 *location) noexcept {
  if (location == nullptr) return false;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    if (coordinate[axis] >= layout.global_shape().extents()[axis]) {
      return false;
    }
  }
  try {
    PersistentTensorTileCoordinate tile{};
    std::array<std::size_t, 3> in_tile{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
      tile.tile_index[axis] = coordinate[axis] / layout.tile_shape()[axis];
      in_tile[axis] = coordinate[axis] % layout.tile_shape()[axis];
    }
    const auto range = LocatePersistentTensorTile(layout, tile);
    const auto owner_slot = layout.process_slot_for_rank(range.owner_rank);
    const auto process = ProcessCoordinate(layout.process_grid(), owner_slot);
    const auto local_counts = LocalTileCounts(layout, process);
    std::array<std::size_t, 3> local_tile{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
      local_tile[axis] =
          (tile.tile_index[axis] - process[axis]) /
          layout.process_grid()[axis];
    }
    const std::size_t global_ordinal = sam::local::CheckedAdd(
        {sam::local::CheckedMultiply(
             {tile.tile_index[0], layout.tile_counts()[1],
              layout.tile_counts()[2]}),
         sam::local::CheckedMultiply(
             {tile.tile_index[1], layout.tile_counts()[2]}),
         tile.tile_index[2]});
    const std::size_t local_ordinal = sam::local::CheckedAdd(
        {sam::local::CheckedMultiply(
             {local_tile[0], local_counts[1], local_counts[2]}),
         sam::local::CheckedMultiply({local_tile[1], local_counts[2]}),
         local_tile[2]});
    const std::size_t within = sam::local::CheckedAdd(
        {sam::local::CheckedMultiply(
             {in_tile[0], range.extent[1], range.extent[2]}),
         sam::local::CheckedMultiply({in_tile[1], range.extent[2]}),
         in_tile[2]});
    PersistentTensorElementLocationV1 candidate{
        range.owner_rank, global_ordinal, local_ordinal, within,
        sam::local::CheckedAdd({range.local_payload_offset, within})};
    *location = candidate;
    return true;
  } catch (...) {
    return false;
  }
}

PersistentTensorElementLocationV1 LocatePersistentTensorElementV1(
    const PersistentTensorLayoutV1 &layout,
    const std::array<std::size_t, 3> coordinate) {
  PersistentTensorElementLocationV1 result{};
  if (!TryLocatePersistentTensorElementV1(layout, coordinate, &result)) {
    throw sam::local::LocalInputError(
        "persistent tensor scalar coordinate is out of range");
  }
  return result;
}

PersistentTensorLayoutV1 BuildPersistentTensorLayoutSuccessorV1(
    const PersistentTensorLayoutV1 &source,
    const std::uint64_t successor_generation) {
  if (source.identity().generation() ==
          std::numeric_limits<std::uint64_t>::max() ||
      successor_generation != source.identity().generation() + 1) {
    throw sam::local::LocalInputError(
        "persistent successor generation must be exact source plus one");
  }
  auto identity = BuildPersistentMpsTensorIdentity(
      {source.identity().tensor_id(), source.identity().partition_fingerprint(),
       source.identity().block_id(), successor_generation,
       source.identity().object_kind(),
       source.identity().ordered_physical_sites(),
       source.identity().local_site_to_physical_bit()});
  return PersistentTensorLayoutV1::Create(
      source.placement_kind(), identity, source.global_shape(),
      source.tile_shape(), source.process_grid(), source.process_group_id(),
      source.rank_order());
}

PersistentDistributedTensor::PersistentDistributedTensor(
    const PersistentTensorLayoutV1 &layout, std::size_t logical_rank,
    LeasedBuffer<sam::Complex> canonical_local_payload)
    : layout_(std::make_shared<const PersistentTensorLayoutV1>(layout)),
      logical_rank_(logical_rank),
      local_payload_(std::move(canonical_local_payload)) {}

PersistentDistributedTensor::PersistentDistributedTensor(
    PersistentDistributedTensor &&other) noexcept
    : layout_(other.layout_),
      logical_rank_(other.logical_rank_),
      local_payload_(std::move(other.local_payload_)) {}

PersistentDistributedTensor &PersistentDistributedTensor::operator=(
    PersistentDistributedTensor &&other) noexcept {
  if (this != &other) {
    layout_ = other.layout_;
    logical_rank_ = other.logical_rank_;
    local_payload_ = std::move(other.local_payload_);
  }
  return *this;
}

const PersistentTensorLayoutV1 &PersistentDistributedTensor::layout() const
    noexcept {
  return *layout_;
}
std::size_t PersistentDistributedTensor::logical_rank() const noexcept {
  return logical_rank_;
}
const LeasedBuffer<sam::Complex> &
PersistentDistributedTensor::local_payload() const noexcept {
  return local_payload_;
}
LeasedBuffer<sam::Complex> &PersistentDistributedTensor::local_payload()
    noexcept {
  return local_payload_;
}

PersistentDistributedTensor BuildPersistentDistributedTensor(
    const PersistentTensorLayoutV1 &layout, std::size_t logical_rank,
    LeasedBuffer<sam::Complex> canonical_local_payload) {
  const auto expected = ExpectedLocalElements(layout, logical_rank);
  if (canonical_local_payload.size() != expected) {
    throw sam::local::LocalInputError(
        "persistent tensor packed payload size does not match its layout");
  }
  for (const auto &value : canonical_local_payload) {
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
      throw sam::local::LocalInputError(
          "persistent tensor payload must contain only finite values");
    }
  }
  return PersistentDistributedTensor(layout, logical_rank,
                                     std::move(canonical_local_payload));
}

PersistentDistributedTensorView::PersistentDistributedTensorView(
    const PersistentTensorLayoutV1 &layout, std::size_t logical_rank,
    const std::vector<sam::Complex> &canonical_local_payload)
    : layout_(std::make_shared<const PersistentTensorLayoutV1>(layout)),
      logical_rank_(logical_rank),
      local_payload_(&canonical_local_payload) {}

const PersistentTensorLayoutV1 &PersistentDistributedTensorView::layout()
    const noexcept {
  return *layout_;
}

std::size_t PersistentDistributedTensorView::logical_rank() const noexcept {
  return logical_rank_;
}

const std::vector<sam::Complex> &
PersistentDistributedTensorView::local_payload() const noexcept {
  return *local_payload_;
}

PersistentDistributedTensorView BuildPersistentDistributedTensorView(
    const PersistentTensorLayoutV1 &layout, std::size_t logical_rank,
    const std::vector<sam::Complex> &canonical_local_payload) {
  if (canonical_local_payload.size() !=
      ExpectedLocalElements(layout, logical_rank)) {
    throw sam::local::LocalInputError(
        "persistent tensor view payload does not match its layout");
  }
  for (const auto &value : canonical_local_payload) {
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
      throw sam::local::LocalInputError(
          "persistent tensor view payload must be finite");
    }
  }
  return PersistentDistributedTensorView(layout, logical_rank,
                                         canonical_local_payload);
}

PersistentDistributedTensorView BuildPersistentDistributedTensorView(
    const PersistentDistributedTensor &source) {
  return BuildPersistentDistributedTensorView(
      source.layout(), source.logical_rank(),
      source.local_payload().values());
}

PersistentDistributedTensorView BuildPersistentDistributedTensorView(
    const PersistentTensorLayoutV1 &layout, std::size_t logical_rank,
    LeasedBuffer<sam::Complex> payload) {
  auto owned=std::make_shared<const LeasedBuffer<sam::Complex>>(std::move(payload));
  auto result=BuildPersistentDistributedTensorView(layout,logical_rank,owned->values());
  result.owned_payload_=std::move(owned);
  return result;
}

PersistentDistributedTensorView RebindPersistentTensorReadView(
    const PersistentDistributedTensorView &source,
    const PersistentTensorLayoutV1 &layout, std::size_t logical_rank) {
  auto result=BuildPersistentDistributedTensorView(layout,logical_rank,source.local_payload());
  result.owned_payload_=source.owned_payload_;
  return result;
}

}  // namespace sam::distributed

#include "distributed/execution_layout.h"

#include "distributed/matrix_view_plan.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <numeric>
#include <utility>

namespace sam::distributed {
namespace {

void HashByte(unsigned char byte, std::uint64_t *hash) noexcept {
  *hash ^= static_cast<std::uint64_t>(byte);
  *hash *= UINT64_C(1099511628211);
}

void HashU64(std::uint64_t value, std::uint64_t *hash) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    HashByte(static_cast<unsigned char>((value >> shift) & UINT64_C(0xff)),
             hash);
  }
}

void HashString(const std::string &value, std::uint64_t *hash) noexcept {
  HashU64(value.size(), hash);
  for (const auto byte : value) {
    HashByte(static_cast<unsigned char>(byte), hash);
  }
}

void HashShape(const TensorShape &shape, std::uint64_t *hash) noexcept {
  HashU64(static_cast<std::uint64_t>(shape.scalar_type()), hash);
  HashU64(shape.rank(), hash);
  for (const auto extent : shape.extents()) HashU64(extent, hash);
}

std::uint64_t GateFingerprint(
    const std::string &version, const std::string &process_group_id,
    std::size_t world_size,
    const std::vector<LogicalTensorShard> &shards) noexcept {
  std::uint64_t hash = UINT64_C(14695981039346656037);
  HashU64(static_cast<std::uint64_t>(DistributedLayoutKind::kGate), &hash);
  HashString(version, &hash);
  HashString(process_group_id, &hash);
  HashU64(world_size, &hash);
  HashU64(shards.size(), &hash);
  for (const auto &shard : shards) {
    HashU64(shard.block_id(), &hash);
    HashU64(shard.shard_id(), &hash);
    HashU64(shard.generation(), &hash);
    HashShape(shard.global_shape(), &hash);
    for (const auto begin : shard.logical_range().begin()) {
      HashU64(begin, &hash);
    }
    for (const auto extent : shard.logical_range().extent()) {
      HashU64(extent, &hash);
    }
    HashU64(shard.owner_rank(), &hash);
    HashU64(shard.checksum(), &hash);
  }
  return hash;
}

std::uint64_t FactorizationFingerprint(
    const std::string &version, const std::string &process_group_id,
    std::size_t source_block_id, const TensorShape &source_tensor_shape,
    FactorizationSide side,
    std::array<std::size_t, 2> global_matrix_shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order,
    std::uint64_t matrix_view_fingerprint,
    bool preserve_legacy_fingerprint) noexcept {
  std::uint64_t hash = UINT64_C(14695981039346656037);
  HashU64(static_cast<std::uint64_t>(
              DistributedLayoutKind::kFactorization),
          &hash);
  HashString(version, &hash);
  HashString(process_group_id, &hash);
  HashU64(source_block_id, &hash);
  HashShape(source_tensor_shape, &hash);
  HashU64(static_cast<std::uint64_t>(side), &hash);
  for (const auto value : global_matrix_shape) HashU64(value, &hash);
  for (const auto value : process_grid) HashU64(value, &hash);
  for (const auto value : tile_shape) HashU64(value, &hash);
  HashU64(rank_order.size(), &hash);
  for (const auto rank : rank_order) HashU64(rank, &hash);
  if (!preserve_legacy_fingerprint) {
    HashString("authenticated-matrix-view-v1", &hash);
    HashU64(matrix_view_fingerprint, &hash);
  }
  return hash;
}

bool IsPowerOfTwo(std::size_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

std::size_t PhysicalBitCount(std::size_t physical_extent) {
  if (physical_extent < 2 || !IsPowerOfTwo(physical_extent)) {
    throw sam::local::LocalInputError(
        "factorization physical extent must be a power of two");
  }
  std::size_t bits = 0;
  while (physical_extent > 1) {
    physical_extent /= 2;
    ++bits;
  }
  return bits;
}

void HashComponents(const std::vector<MatrixIndexComponent> &components,
                    std::uint64_t *hash) noexcept {
  HashU64(components.size(), hash);
  for (const auto &component : components) {
    HashU64(static_cast<std::uint64_t>(component.kind), hash);
    HashU64(component.physical_bit_begin, hash);
    HashU64(component.physical_bit_count, hash);
  }
}

std::uint64_t LegacyMatrixViewFingerprint(
    const std::string &version, const std::string &process_group_id,
    std::size_t source_block_id, const TensorShape &source_tensor_shape,
    const std::vector<MatrixIndexComponent> &row_components,
    const std::vector<MatrixIndexComponent> &column_components,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order) noexcept {
  std::uint64_t hash = UINT64_C(14695981039346656037);
  HashString("legacy-canonical-matrix-view-v1", &hash);
  HashString(version, &hash);
  HashString(process_group_id, &hash);
  HashU64(source_block_id, &hash);
  HashShape(source_tensor_shape, &hash);
  HashComponents(row_components, &hash);
  HashComponents(column_components, &hash);
  for (const auto value : process_grid) HashU64(value, &hash);
  for (const auto value : tile_shape) HashU64(value, &hash);
  for (const auto rank : rank_order) HashU64(rank, &hash);
  return hash == 0 ? UINT64_C(1) : hash;
}

void ValidateCompactRankPermutation(
    const std::vector<std::size_t> &rank_order) {
  std::vector<bool> seen(rank_order.size(), false);
  for (const auto rank : rank_order) {
    if (rank >= rank_order.size() || seen[rank]) {
      throw sam::local::LocalInputError(
          "legacy factorization rank order must be a compact permutation");
    }
    seen[rank] = true;
  }
}

}  // namespace

namespace detail {

std::array<std::size_t, 2> BuildMatrixConventionShape(
    const TensorShape &source_tensor_shape,
    const std::size_t authenticated_physical_bit_count,
    const std::vector<MatrixIndexComponent> &row_components,
    const std::vector<MatrixIndexComponent> &column_components) {
  if (source_tensor_shape.rank() != 3 || row_components.empty() ||
      column_components.empty() || authenticated_physical_bit_count == 0) {
    throw sam::local::LocalInputError(
        "matrix convention requires a rank-3 source and two nonempty axes");
  }
  const auto expected_physical =
      sam::local::CheckedPowerOfTwo(authenticated_physical_bit_count);
  if (source_tensor_shape.extents()[1] != expected_physical) {
    throw sam::local::LocalInputError(
        "matrix convention physical extent does not match authenticated bits");
  }

  std::size_t left_bond_count = 0;
  std::size_t right_bond_count = 0;
  std::vector<bool> seen_physical(authenticated_physical_bit_count, false);
  const auto axis_extent = [&](
                               const std::vector<MatrixIndexComponent>
                                   &components) {
    std::size_t result = 1;
    for (const auto &component : components) {
      std::size_t extent = 0;
      switch (component.kind) {
        case MatrixIndexComponentKind::kLeftBond:
          if (component.physical_bit_begin != 0 ||
              component.physical_bit_count != 0) {
            throw sam::local::LocalInputError(
                "bond components cannot carry physical-bit fields");
          }
          ++left_bond_count;
          extent = source_tensor_shape.extents()[0];
          break;
        case MatrixIndexComponentKind::kRightBond:
          if (component.physical_bit_begin != 0 ||
              component.physical_bit_count != 0) {
            throw sam::local::LocalInputError(
                "bond components cannot carry physical-bit fields");
          }
          ++right_bond_count;
          extent = source_tensor_shape.extents()[2];
          break;
        case MatrixIndexComponentKind::kPhysicalBitRange:
          if (component.physical_bit_count == 0 ||
              component.physical_bit_begin >=
                  authenticated_physical_bit_count ||
              component.physical_bit_count >
                  authenticated_physical_bit_count -
                      component.physical_bit_begin) {
            throw sam::local::LocalInputError(
                "physical-bit range is empty or outside the source");
          }
          for (std::size_t bit = component.physical_bit_begin;
               bit < component.physical_bit_begin +
                         component.physical_bit_count;
               ++bit) {
            if (seen_physical[bit]) {
              throw sam::local::LocalInputError(
                  "physical-bit ranges overlap");
            }
            seen_physical[bit] = true;
          }
          extent =
              sam::local::CheckedPowerOfTwo(component.physical_bit_count);
          break;
        default:
          throw sam::local::LocalInputError(
              "matrix convention contains an unknown component kind");
      }
      result = sam::local::CheckedMultiply({result, extent});
    }
    return result;
  };

  const std::array<std::size_t, 2> matrix_shape{
      axis_extent(row_components), axis_extent(column_components)};
  if (left_bond_count != 1 || right_bond_count != 1 ||
      std::find(seen_physical.begin(), seen_physical.end(), false) !=
          seen_physical.end()) {
    throw sam::local::LocalInputError(
        "matrix convention must own both bonds and every physical bit once");
  }
  if (sam::local::CheckedMultiply(
          {matrix_shape[0], matrix_shape[1]}) !=
      source_tensor_shape.element_count()) {
    throw sam::local::InternalFault(
        "matrix convention must preserve the source element count");
  }
  return matrix_shape;
}

void ValidateFactorizationTopology(
    const std::array<std::size_t, 2> process_grid,
    const std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order) {
  if (process_grid[0] == 0 || process_grid[1] == 0 ||
      tile_shape[0] == 0 || tile_shape[1] == 0) {
    throw sam::local::LocalInputError(
        "factorization grid and tile extents must be positive");
  }
  const auto rank_count =
      sam::local::CheckedMultiply({process_grid[0], process_grid[1]});
  if (rank_count != rank_order.size()) {
    throw sam::local::LocalInputError(
        "factorization process grid must match rank order");
  }
  for (std::size_t left = 0; left < rank_order.size(); ++left) {
    for (std::size_t right = left + 1; right < rank_order.size(); ++right) {
      if (rank_order[left] == rank_order[right]) {
        throw sam::local::LocalInputError(
            "factorization rank order must contain unique opaque ranks");
      }
    }
  }
}

FactorizationLayout FinalizeFactorizationLayout(
    std::string version, std::string process_group_id,
    const std::size_t source_block_id,
    const TensorShape &source_tensor_shape, const FactorizationSide side,
    const std::array<std::size_t, 2> global_matrix_shape,
    const std::array<std::size_t, 2> process_grid,
    const std::array<std::size_t, 2> tile_shape,
    std::vector<std::size_t> rank_order,
    const std::uint64_t matrix_view_fingerprint,
    const bool preserve_legacy_fingerprint) {
  if (version.empty() || process_group_id.empty() ||
      source_tensor_shape.rank() != 3 || matrix_view_fingerprint == 0) {
    throw sam::local::LocalInputError(
        "factorization layout identity and source must be valid");
  }
  switch (side) {
    case FactorizationSide::kLeftBoundaryQr:
    case FactorizationSide::kRightBoundaryLq:
    case FactorizationSide::kRegroupSplit:
      break;
    default:
      throw sam::local::LocalInputError(
          "factorization layout has an unknown semantic side");
  }
  ValidateFactorizationTopology(process_grid, tile_shape, rank_order);
  if (preserve_legacy_fingerprint) {
    ValidateCompactRankPermutation(rank_order);
  }
  if (global_matrix_shape[0] == 0 || global_matrix_shape[1] == 0 ||
      sam::local::CheckedMultiply(
          {global_matrix_shape[0], global_matrix_shape[1]}) !=
          source_tensor_shape.element_count()) {
    throw sam::local::LocalInputError(
        "factorization matrix shape must preserve the source elements");
  }
  const auto fingerprint = FactorizationFingerprint(
      version, process_group_id, source_block_id, source_tensor_shape, side,
      global_matrix_shape, process_grid, tile_shape, rank_order,
      matrix_view_fingerprint, preserve_legacy_fingerprint);
  return FactorizationLayout(
      std::move(version), std::move(process_group_id), source_block_id,
      source_tensor_shape, side, global_matrix_shape, process_grid, tile_shape,
      std::move(rank_order), matrix_view_fingerprint, fingerprint);
}

}  // namespace detail

GateLayout::GateLayout(std::string version, std::string process_group_id,
                       std::size_t world_size,
                       std::vector<LogicalTensorShard> shards,
                       std::uint64_t fingerprint)
    : version_(std::move(version)),
      process_group_id_(std::move(process_group_id)),
      world_size_(world_size),
      shards_(std::move(shards)),
      fingerprint_(fingerprint) {}

const std::string &GateLayout::version() const noexcept { return version_; }
const std::string &GateLayout::process_group_id() const noexcept {
  return process_group_id_;
}
std::size_t GateLayout::world_size() const noexcept { return world_size_; }
const std::vector<LogicalTensorShard> &GateLayout::shards() const noexcept {
  return shards_;
}
std::uint64_t GateLayout::fingerprint() const noexcept {
  return fingerprint_;
}

GateLayout BuildGateLayout(std::string version,
                           std::string process_group_id,
                           std::size_t world_size,
                           std::vector<LogicalTensorShard> shards,
                           bool allow_physical_axis_slices) {
  if (version.empty() || process_group_id.empty() || shards.empty()) {
    throw sam::local::LocalInputError(
        "gate layout identity must be non-empty");
  }
  ValidateLogicalTensorManifest(shards, world_size,
                                shards.front().generation());
  if (shards.front().process_group_id() != process_group_id) {
    throw sam::local::LocalInputError(
        "gate layout process group does not match its shards");
  }
  for (const auto &shard : shards) {
    const auto &shape = shard.global_shape();
    const auto &range = shard.logical_range();
    if (shape.rank() != 3 ||
        ((!allow_physical_axis_slices || range.begin()[0] != 0 ||
          range.begin()[2] != 0 || range.extent()[0] != shape.extents()[0] ||
          range.extent()[2] != shape.extents()[2]) &&
         (range.begin()[1] != 0 || range.extent()[1] != shape.extents()[1]))) {
      throw sam::local::LocalInputError(
          "gate shards must own the complete physical axis");
    }
  }

  std::vector<std::size_t> order(shards.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::sort(order.begin(), order.end(), [&](std::size_t left,
                                            std::size_t right) {
    if (shards[left].block_id() != shards[right].block_id()) {
      return shards[left].block_id() < shards[right].block_id();
    }
    return shards[left].shard_id() < shards[right].shard_id();
  });
  std::vector<LogicalTensorShard> canonical_shards;
  canonical_shards.reserve(shards.size());
  for (const auto index : order) canonical_shards.push_back(shards[index]);
  const auto fingerprint = GateFingerprint(
      version, process_group_id, world_size, canonical_shards);
  return GateLayout(std::move(version), std::move(process_group_id),
                    world_size, std::move(canonical_shards), fingerprint);
}

FactorizationLayout::FactorizationLayout(
    std::string version, std::string process_group_id,
    std::size_t source_block_id, const TensorShape &source_tensor_shape,
    FactorizationSide side,
    std::array<std::size_t, 2> global_matrix_shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    std::vector<std::size_t> rank_order,
    std::uint64_t matrix_view_fingerprint,
    std::uint64_t fingerprint)
    : version_(std::move(version)),
      process_group_id_(std::move(process_group_id)),
      source_block_id_(source_block_id),
      source_tensor_shape_(source_tensor_shape),
      side_(side),
      global_matrix_shape_(global_matrix_shape),
      process_grid_(process_grid),
      tile_shape_(tile_shape),
      rank_order_(std::move(rank_order)),
      matrix_view_fingerprint_(matrix_view_fingerprint),
      fingerprint_(fingerprint) {}

const std::string &FactorizationLayout::version() const noexcept {
  return version_;
}
const std::string &FactorizationLayout::process_group_id() const noexcept {
  return process_group_id_;
}
std::size_t FactorizationLayout::source_block_id() const noexcept {
  return source_block_id_;
}
const TensorShape &FactorizationLayout::source_tensor_shape() const noexcept {
  return source_tensor_shape_;
}
FactorizationSide FactorizationLayout::side() const noexcept { return side_; }
std::array<std::size_t, 2> FactorizationLayout::global_matrix_shape()
    const noexcept {
  return global_matrix_shape_;
}
std::array<std::size_t, 2> FactorizationLayout::process_grid()
    const noexcept {
  return process_grid_;
}
std::array<std::size_t, 2> FactorizationLayout::tile_shape() const noexcept {
  return tile_shape_;
}
const std::vector<std::size_t> &FactorizationLayout::rank_order()
    const noexcept {
  return rank_order_;
}
std::uint64_t FactorizationLayout::matrix_view_fingerprint() const noexcept {
  return matrix_view_fingerprint_;
}
std::uint64_t FactorizationLayout::fingerprint() const noexcept {
  return fingerprint_;
}

FactorizationLayout BuildFactorizationLayout(
    std::string version, std::string process_group_id,
    std::size_t source_block_id, const TensorShape &source_tensor_shape,
    FactorizationSide side, std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    std::vector<std::size_t> rank_order) {
  if (version.empty() || process_group_id.empty() ||
      source_tensor_shape.rank() != 3) {
    throw sam::local::LocalInputError(
        "factorization layout shape and topology must be valid");
  }
  const auto bit_count =
      PhysicalBitCount(source_tensor_shape.extents()[1]);
  std::vector<MatrixIndexComponent> rows;
  std::vector<MatrixIndexComponent> columns;
  switch (side) {
    case FactorizationSide::kLeftBoundaryQr:
      rows = {{MatrixIndexComponentKind::kLeftBond, 0, 0}};
      if (bit_count > 1) {
        rows.push_back({MatrixIndexComponentKind::kPhysicalBitRange, 0,
                        bit_count - 1});
      }
      columns = {{MatrixIndexComponentKind::kPhysicalBitRange,
                  bit_count - 1, 1},
                 {MatrixIndexComponentKind::kRightBond, 0, 0}};
      break;
    case FactorizationSide::kRightBoundaryLq:
      rows = {{MatrixIndexComponentKind::kLeftBond, 0, 0},
              {MatrixIndexComponentKind::kPhysicalBitRange, 0, 1}};
      columns.clear();
      if (bit_count > 1) {
        columns.push_back({MatrixIndexComponentKind::kPhysicalBitRange, 1,
                           bit_count - 1});
      }
      columns.push_back({MatrixIndexComponentKind::kRightBond, 0, 0});
      break;
    default:
      throw sam::local::LocalInputError(
          "unknown factorization boundary side");
  }
  const auto matrix_shape = detail::BuildMatrixConventionShape(
      source_tensor_shape, bit_count, rows, columns);
  const auto matrix_view_fingerprint = LegacyMatrixViewFingerprint(
      version, process_group_id, source_block_id, source_tensor_shape, rows,
      columns, process_grid, tile_shape, rank_order);
  return detail::FinalizeFactorizationLayout(
      std::move(version), std::move(process_group_id), source_block_id,
      source_tensor_shape, side, matrix_shape, process_grid, tile_shape,
      std::move(rank_order), matrix_view_fingerprint, true);
}

FactorizationLayout BuildRegroupSplitFactorizationLayout(
    std::string version, std::string process_group_id,
    const std::size_t source_block_id,
    const TensorShape &source_tensor_shape, const std::size_t cut,
    const std::array<std::size_t, 2> process_grid,
    const std::array<std::size_t, 2> tile_shape,
    std::vector<std::size_t> rank_order) {
  if (version.empty() || process_group_id.empty() ||
      source_tensor_shape.rank() != 3) {
    throw sam::local::LocalInputError(
        "regroup factorization layout shape and topology must be valid");
  }
  const auto bit_count =
      PhysicalBitCount(source_tensor_shape.extents()[1]);
  if (cut == 0 || cut >= bit_count) {
    throw sam::local::LocalInputError(
        "regroup factorization cut must be internal");
  }
  const std::vector<MatrixIndexComponent> rows{
      {MatrixIndexComponentKind::kLeftBond, 0, 0},
      {MatrixIndexComponentKind::kPhysicalBitRange, 0, cut}};
  const std::vector<MatrixIndexComponent> columns{
      {MatrixIndexComponentKind::kPhysicalBitRange, cut, bit_count - cut},
      {MatrixIndexComponentKind::kRightBond, 0, 0}};
  const auto matrix_shape = detail::BuildMatrixConventionShape(
      source_tensor_shape, bit_count, rows, columns);
  const auto matrix_view_fingerprint = LegacyMatrixViewFingerprint(
      version, process_group_id, source_block_id, source_tensor_shape, rows,
      columns, process_grid, tile_shape, rank_order);
  return detail::FinalizeFactorizationLayout(
      std::move(version), std::move(process_group_id), source_block_id,
      source_tensor_shape, FactorizationSide::kRegroupSplit, matrix_shape,
      process_grid, tile_shape, std::move(rank_order),
      matrix_view_fingerprint, true);
}

}  // namespace sam::distributed

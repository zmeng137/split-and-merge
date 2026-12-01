#include "distributed/persistent_mps_state_bridge.h"

#include "distributed/execution_layout.h"
#include "local/local_errors.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sam::distributed {

namespace {

const DistributedPartitionBlockInput &FindBlock(
    const DistributedBlockMps &state, std::size_t block_id) {
  if (!state.formal_bound() || state.partition_identity() == nullptr) {
    throw sam::local::LocalInputError(
        "persistent MPS bridge requires a formal state");
  }
  const auto &blocks = state.partition_identity()->ordered_blocks();
  const auto found = std::find_if(
      blocks.begin(), blocks.end(), [&](const auto &block) {
        return block.block_id == block_id;
      });
  if (found == blocks.end()) {
    throw sam::local::LocalInputError(
        "persistent MPS bridge block is absent");
  }
  return *found;
}

std::vector<const LogicalTensorShard *> OrderedShards(
    const DistributedBlockMps &state, std::size_t block_id) {
  std::vector<const LogicalTensorShard *> result;
  for (const auto &shard : state.manifest()) {
    if (shard.block_id() == block_id) result.push_back(&shard);
  }
  std::sort(result.begin(), result.end(), [](const auto *left,
                                             const auto *right) {
    return left->logical_range().begin()[1] <
           right->logical_range().begin()[1];
  });
  if (result.empty()) {
    throw sam::local::LocalInputError(
        "persistent MPS bridge block has no shards");
  }
  return result;
}

const std::vector<sam::Complex> &LocalPayload(
    const DistributedBlockMps &state, std::size_t block_id,
    bool expected) {
  const std::vector<sam::Complex> *result = nullptr;
  for (const auto &local : state.local_shards()) {
    if (local.logical().block_id() != block_id) continue;
    if (result != nullptr) {
      throw sam::local::LocalInputError(
          "persistent MPS bridge permits at most one local block shard");
    }
    result = &local.payload();
  }
  static const std::vector<sam::Complex> empty;
  if ((result != nullptr) != expected) {
    throw sam::local::LocalInputError(
        "persistent MPS bridge local ownership is inconsistent");
  }
  return result == nullptr ? empty : *result;
}

std::uint64_t TensorId(std::size_t block_id) {
  if (block_id == std::numeric_limits<std::uint64_t>::max()) {
    throw sam::local::ResourceLimit(
        "persistent MPS bridge block ID cannot form a tensor ID");
  }
  return static_cast<std::uint64_t>(block_id) + UINT64_C(1);
}

bool SameShape(const TensorShape &left, const TensorShape &right) noexcept {
  return left.scalar_type() == right.scalar_type() &&
         left.extents() == right.extents();
}

bool SameShard(const LogicalTensorShard &left,
               const LogicalTensorShard &right) noexcept {
  return left.shard_id() == right.shard_id() &&
         left.block_id() == right.block_id() &&
         left.generation() == right.generation() &&
         SameShape(left.global_shape(), right.global_shape()) &&
         left.logical_range().begin() == right.logical_range().begin() &&
         left.logical_range().extent() == right.logical_range().extent() &&
         left.process_group_id() == right.process_group_id() &&
         left.owner_rank() == right.owner_rank() &&
         left.checksum() == right.checksum();
}

const LogicalTensorShard &FindManifestShard(
    const DistributedBlockMps &state, const LogicalTensorShard &gate_shard) {
  const auto found = std::find_if(
      state.manifest().begin(), state.manifest().end(),
      [&](const LogicalTensorShard &candidate) {
        return candidate.shard_id() == gate_shard.shard_id();
      });
  if (found == state.manifest().end() || !SameShard(*found, gate_shard)) {
    throw sam::local::LocalInputError(
        "persistent gate bridge shard is not the resident manifest shard");
  }
  return *found;
}

const LocalTensorShard &FindLocalGateShard(
    const DistributedBlockMps &state, std::size_t block_id) {
  const LocalTensorShard *result = nullptr;
  for (const auto &local : state.local_shards()) {
    if (local.logical().block_id() != block_id) continue;
    if (result != nullptr) {
      throw sam::local::LocalInputError(
          "persistent gate bridge permits one local tile per rank");
    }
    result = &local;
  }
  if (result == nullptr) {
    throw sam::local::LocalInputError(
        "persistent gate bridge local tile is absent");
  }
  return *result;
}

std::size_t TileCount(std::size_t extent, std::size_t tile) {
  if (tile == 0) {
    throw sam::local::LocalInputError(
        "persistent gate bridge tile extent is empty");
  }
  return sam::local::CheckedAdd({extent, tile - 1}) / tile;
}

}  // namespace

PersistentTensorLayoutV1 BuildPersistentMpsBlockLayout(
    const DistributedBlockMps &state, std::size_t block_id) {
  const auto &block = FindBlock(state, block_id);
  auto shards = OrderedShards(state, block_id);
  const auto &shape = shards.front()->global_shape();
  if (shape.rank() != 3 ||
      shape.scalar_type() != DistributedScalarType::kComplex128 ||
      shards.size() > kMaxLogicalTensorShards) {
    throw sam::local::LocalInputError(
        "persistent MPS bridge block shape is invalid");
  }
  const auto extents = shape.extents();
  if (extents[1] !=
      sam::local::CheckedPowerOfTwo(block.physical_site_ids.size())) {
    throw sam::local::LocalInputError(
        "persistent MPS bridge physical extent disagrees with block sites");
  }
  const std::size_t physical_tile =
      shards.front()->logical_range().extent()[1];
  if (physical_tile == 0) {
    throw sam::local::LocalInputError(
        "persistent MPS bridge physical tile is empty");
  }

  std::vector<std::size_t> rank_order;
  rank_order.reserve(state.world_size());
  std::unordered_set<std::size_t> owners;
  owners.reserve(state.world_size());
  std::size_t physical_cursor = 0;
  std::size_t cycle = 0;
  for (std::size_t ordinal = 0; ordinal < shards.size(); ++ordinal) {
    const auto &shard = *shards[ordinal];
    const auto &range = shard.logical_range();
    const bool final = ordinal + 1 == shards.size();
    if (shard.process_group_id() != state.process_group_id() ||
        shard.generation() != state.state_generation() ||
        shard.owner_rank() >= state.world_size() ||
        range.begin()[0] != 0 || range.begin()[2] != 0 ||
        range.extent()[0] != extents[0] ||
        range.extent()[2] != extents[2] ||
        range.begin()[1] != physical_cursor ||
        (!final && range.extent()[1] != physical_tile) ||
        (final && range.extent()[1] > physical_tile)) {
      throw sam::local::LocalInputError(
          "persistent MPS bridge requires canonical physical-axis shards");
    }
    physical_cursor = sam::local::CheckedAdd(
        {physical_cursor, range.extent()[1]});
    if (!cycle && owners.count(shard.owner_rank())) cycle=rank_order.size();
    if (cycle) {
      if (shard.owner_rank()!=rank_order.at(ordinal%cycle))
        throw sam::local::LocalInputError("physical shard owners are not block cyclic");
    } else {
      owners.insert(shard.owner_rank());
      rank_order.push_back(shard.owner_rank());
    }
  }
  if (physical_cursor != extents[1]) {
    throw sam::local::LocalInputError(
        "persistent MPS bridge physical coverage is incomplete");
  }
  if (!cycle) for (std::size_t rank = 0; rank < state.world_size(); ++rank)
    if (owners.count(rank) == 0) rank_order.push_back(rank);

  std::vector<std::size_t> bits(block.physical_site_ids.size());
  std::iota(bits.begin(), bits.end(), std::size_t{0});
  const auto identity = BuildPersistentMpsTensorIdentity(
      {TensorId(block_id),
       state.partition_identity()->partition_fingerprint(), block_id,
       state.state_generation(), PersistentMpsObjectKind::kGamma,
       block.physical_site_ids, std::move(bits)});
  const auto group_size=rank_order.size();
  const auto layout = BuildCanonicalPersistentTensorLayoutV1(
      identity, shape, {extents[0], physical_tile, extents[2]},
      {1, group_size, 1}, state.process_group_id(),
      std::move(rank_order));
  return layout;
}

PersistentDistributedTensorView BuildPersistentMpsBlockReadView(
    const DistributedBlockMps &state, std::size_t block_id) {
  const auto layout=BuildPersistentMpsBlockLayout(state,block_id);
  const auto shards=OrderedShards(state,block_id);
  const auto physical_tile=layout.tile_shape()[1];
  const auto local_tile_count =
      PersistentLocalTensorTileCount(layout, state.logical_rank());
  if (local_tile_count > 1) {
    std::size_t elements=0;
    for(std::size_t i=0;i<local_tile_count;++i)
      elements=sam::local::CheckedAdd({elements,
          PersistentLocalTensorTileAt(layout,state.logical_rank(),i).element_count});
    LeasedBuffer<sam::Complex> packed(state.memory_ledger(),elements);
    std::size_t copied=0;
    for(std::size_t i=0;i<local_tile_count;++i) {
      const auto tile=PersistentLocalTensorTileAt(layout,state.logical_rank(),i);
      const auto ordinal=tile.begin[1]/physical_tile;
      const auto& logical=*shards.at(ordinal);
      const auto found=std::find_if(state.local_shards().begin(),state.local_shards().end(),
          [&](const auto& value){return value.logical().shard_id()==logical.shard_id();});
      if(found==state.local_shards().end() || !SameShard(found->logical(),logical) ||
          found->payload().size()!=tile.element_count || tile.local_payload_offset!=copied)
        throw sam::local::LocalInputError("cyclic bridge payload differs from its formal shard");
      std::copy(found->payload().begin(),found->payload().end(),packed.begin()+copied);
      copied=sam::local::CheckedAdd({copied,tile.element_count});
    }
    return BuildPersistentDistributedTensorView(layout,state.logical_rank(),std::move(packed));
  }
  const auto &payload = LocalPayload(state, block_id, local_tile_count == 1);
  return BuildPersistentDistributedTensorView(
      layout, state.logical_rank(), payload);
}

PersistentDistributedTensorView BuildPersistentGateBlockReadView(
    const DistributedBlockMps &state, const GateLayout &gate,
    const std::size_t block_id) {
  const auto &block = FindBlock(state, block_id);
  if (gate.process_group_id() != state.process_group_id() ||
      gate.world_size() != state.world_size()) {
    throw sam::local::LocalInputError(
        "persistent gate bridge process group does not match state");
  }

  std::vector<const LogicalTensorShard *> shards;
  for (const auto &shard : gate.shards()) {
    if (shard.block_id() != block_id) {
      throw sam::local::LocalInputError(
          "persistent gate bridge layout contains another block");
    }
    shards.push_back(&shard);
  }
  // A physical-axis layout may leave ranks empty. Authenticate the complete
  // block before borrowing its payload through the existing physical bridge.
  const bool physical_axis = !shards.empty() && std::all_of(
      shards.begin(), shards.end(), [](const auto *shard) {
        const auto &range = shard->logical_range();
        const auto &shape = shard->global_shape().extents();
        return range.begin()[0] == 0 && range.begin()[2] == 0 &&
            range.extent()[0] == shape[0] && range.extent()[2] == shape[2];
      });
  if (physical_axis) {
    std::unordered_set<std::uint64_t> ids;
    for (const auto *shard : shards) {
      static_cast<void>(FindManifestShard(state, *shard));
      if (!ids.insert(shard->shard_id()).second) {
        throw sam::local::LocalInputError("physical gate shard ID is duplicated");
      }
    }
    const auto count = std::count_if(state.manifest().begin(), state.manifest().end(),
        [block_id](const auto &shard) { return shard.block_id() == block_id; });
    if (static_cast<std::size_t>(count) != shards.size()) {
      throw sam::local::LocalInputError("physical gate manifest is incomplete");
    }
    return BuildPersistentMpsBlockReadView(state, block_id);
  }
  if (shards.size() != state.world_size() || shards.empty()) {
    throw sam::local::LocalInputError(
        "persistent gate bridge requires one tile per rank");
  }

  const LogicalTensorShard *origin = nullptr;
  for (const auto *shard : shards) {
    if (shard->logical_range().begin() ==
        std::vector<std::size_t>{0, 0, 0}) {
      origin = shard;
      break;
    }
  }
  if (origin == nullptr) {
    throw sam::local::LocalInputError(
        "persistent gate bridge origin tile is absent");
  }
  const auto &shape = origin->global_shape();
  const auto extents = shape.extents();
  if (shape.rank() != 3 ||
      shape.scalar_type() != DistributedScalarType::kComplex128 ||
      extents[1] !=
          sam::local::CheckedPowerOfTwo(block.physical_site_ids.size())) {
    throw sam::local::LocalInputError(
        "persistent gate bridge tensor shape is invalid");
  }
  const auto &origin_extent = origin->logical_range().extent();
  const std::array<std::size_t, 3> tile_shape{
      origin_extent[0], extents[1], origin_extent[2]};
  const std::size_t left_tiles = TileCount(extents[0], tile_shape[0]);
  const std::size_t right_tiles = TileCount(extents[2], tile_shape[2]);
  if (sam::local::CheckedMultiply({left_tiles, right_tiles}) !=
      state.world_size()) {
    throw sam::local::LocalInputError(
        "persistent gate bridge tiles do not form a rank-complete grid");
  }

  std::vector<const LogicalTensorShard *> ordered(state.world_size(), nullptr);
  std::unordered_set<std::size_t> owners;
  owners.reserve(state.world_size());
  for (const auto *shard : shards) {
    const auto &range = shard->logical_range();
    const auto &begin = range.begin();
    const auto &extent = range.extent();
    if (!SameShape(shard->global_shape(), shape) ||
        shard->process_group_id() != state.process_group_id() ||
        shard->generation() != state.state_generation() ||
        shard->owner_rank() >= state.world_size() ||
        !owners.insert(shard->owner_rank()).second || begin[1] != 0 ||
        extent[1] != extents[1] || begin[0] >= extents[0] ||
        begin[2] >= extents[2] || begin[0] % tile_shape[0] != 0 ||
        begin[2] % tile_shape[2] != 0 ||
        extent[0] != std::min(tile_shape[0], extents[0] - begin[0]) ||
        extent[2] != std::min(tile_shape[2], extents[2] - begin[2])) {
      throw sam::local::LocalInputError(
          "persistent gate bridge requires canonical rectangular tiles");
    }
    const std::size_t left = begin[0] / tile_shape[0];
    const std::size_t right = begin[2] / tile_shape[2];
    if (left >= left_tiles || right >= right_tiles) {
      throw sam::local::LocalInputError(
          "persistent gate bridge tile coordinate is outside its grid");
    }
    const std::size_t slot =
        sam::local::CheckedAdd(
            {sam::local::CheckedMultiply({left, right_tiles}), right});
    if (ordered[slot] != nullptr) {
      throw sam::local::LocalInputError(
          "persistent gate bridge tile coordinate is duplicated");
    }
    static_cast<void>(FindManifestShard(state, *shard));
    ordered[slot] = shard;
  }

  std::vector<std::size_t> rank_order;
  rank_order.reserve(ordered.size());
  for (const auto *shard : ordered) {
    if (shard == nullptr) {
      throw sam::local::LocalInputError(
          "persistent gate bridge tile coverage is incomplete");
    }
    rank_order.push_back(shard->owner_rank());
  }

  std::vector<std::size_t> bits(block.physical_site_ids.size());
  std::iota(bits.begin(), bits.end(), std::size_t{0});
  const auto identity = BuildPersistentMpsTensorIdentity(
      {TensorId(block_id),
       state.partition_identity()->partition_fingerprint(), block_id,
       state.state_generation(), PersistentMpsObjectKind::kGamma,
       block.physical_site_ids, std::move(bits)});
  const auto layout = BuildCanonicalPersistentTensorLayoutV1(
      identity, shape, tile_shape, {left_tiles, 1, right_tiles},
      state.process_group_id(), std::move(rank_order));
  if (PersistentLocalTensorTileCount(layout, state.logical_rank()) != 1) {
    throw sam::local::InternalFault(
        "persistent gate bridge layout did not preserve one local tile");
  }
  const auto tile =
      PersistentLocalTensorTileAt(layout, state.logical_rank(), 0);
  const auto &local = FindLocalGateShard(state, block_id);
  if (!SameShard(local.logical(), FindManifestShard(state, local.logical())) ||
      tile.begin !=
          std::array<std::size_t, 3>{local.logical().logical_range().begin()[0],
                                     local.logical().logical_range().begin()[1],
                                     local.logical().logical_range().begin()[2]} ||
      tile.extent !=
          std::array<std::size_t, 3>{
              local.logical().logical_range().extent()[0],
              local.logical().logical_range().extent()[1],
              local.logical().logical_range().extent()[2]} ||
      local.payload().size() != tile.element_count) {
    throw sam::local::LocalInputError(
        "persistent gate bridge local payload is not the canonical tile");
  }
  return BuildPersistentDistributedTensorView(
      layout, state.logical_rank(), local.payload());
}

}  // namespace sam::distributed

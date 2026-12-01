#include "distributed/physical_axis_recovery_placement.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace sam::distributed {
namespace {

std::size_t RotatedOwner(const std::size_t block_ordinal,
                         const std::size_t slice_ordinal,
                         const std::size_t world_size) noexcept {
  const std::size_t first_owner = block_ordinal % world_size;
  const std::size_t owners_until_wrap = world_size - first_owner;
  return slice_ordinal < owners_until_wrap
             ? first_owner + slice_ordinal
             : slice_ordinal - owners_until_wrap;
}

std::size_t ReplicatedSchmidtBytes(
    const CanonicalDistributedCheckpointV2Header &header) {
  std::size_t bytes = 0;
  for (const auto &bond : header.schmidt_bonds) {
    bytes = local::CheckedAdd(
        {bytes,
         local::CheckedMultiply({bond.spectrum_count, sizeof(double)})});
  }
  return bytes;
}

}  // namespace

RecoveryPlacementPlan BuildPhysicalAxisRecoveryPlacement(
    const CanonicalDistributedCheckpointV2Header &header,
    const std::size_t target_world_size,
    const std::string &target_process_group_id,
    const std::size_t memory_bytes_per_rank,
    const std::size_t io_tile_bytes) {
  if (target_world_size == 0 || target_process_group_id.empty()) {
    throw local::LocalInputError(
        "physical-axis recovery target is invalid");
  }

  std::vector<DistributedPartitionBlockInput> blocks;
  std::vector<RecoveryShardInput> shards;
  blocks.reserve(header.logical_blocks.size());
  std::vector<std::size_t> resident_bytes(
      target_world_size, ReplicatedSchmidtBytes(header));

  std::size_t next_shard_id = 1;
  for (std::size_t block_ordinal = 0;
       block_ordinal < header.logical_blocks.size(); ++block_ordinal) {
    const auto &block = header.logical_blocks[block_ordinal];
    const std::size_t physical_extent =
        local::CheckedPowerOfTwo(block.physical_site_ids.size());
    if (block.extents[1] != physical_extent) {
      throw local::LocalInputError(
          "checkpoint physical extent does not match its logical sites");
    }
    blocks.push_back({block.block_id, block.physical_site_ids});

    const std::size_t shard_count =
        std::min(target_world_size, physical_extent);
    const std::size_t base_extent = physical_extent / shard_count;
    const std::size_t extra_slices = physical_extent % shard_count;
    std::size_t physical_begin = 0;
    for (std::size_t slice_ordinal = 0; slice_ordinal < shard_count;
         ++slice_ordinal) {
      const std::size_t slice_extent =
          base_extent + (slice_ordinal < extra_slices ? 1 : 0);
      const std::size_t owner =
          RotatedOwner(block_ordinal, slice_ordinal, target_world_size);
      const std::size_t shard_bytes = local::CheckedMultiply(
          {block.extents[0], slice_extent, block.extents[2],
           sizeof(Complex)});
      resident_bytes[owner] =
          local::CheckedAdd({resident_bytes[owner], shard_bytes});
      shards.push_back({next_shard_id++,
                        block.block_id,
                        owner,
                        {0, physical_begin, 0},
                        {block.extents[0], slice_extent, block.extents[2]}});
      physical_begin = local::CheckedAdd({physical_begin, slice_extent});
    }
  }

  if (std::any_of(resident_bytes.begin(), resident_bytes.end(),
                  [memory_bytes_per_rank](const std::size_t bytes) {
                    return bytes > memory_bytes_per_rank;
                  })) {
    throw local::ResourceLimit(
        "physical-axis recovery placement exceeds per-rank memory");
  }

  return BuildRecoveryPlacementPlan(
      {target_world_size,
       target_process_group_id,
       header.provenance.partition_fingerprint,
       header.partition_generation,
       header.generation,
       header.identity.source_circuit_fingerprint,
       std::move(blocks),
       io_tile_bytes,
       std::vector<std::size_t>(target_world_size, memory_bytes_per_rank),
       std::move(shards)});
}

}  // namespace sam::distributed

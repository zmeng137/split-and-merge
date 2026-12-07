#include "platforms/lingsheng/source_placement.h"

#include "core/local_errors.h"
#include "linalg/memory_budget.h"

#include <algorithm>
#include <map>
#include <set>

namespace sam::lingsheng {
namespace {
void Require(bool valid, const char* message) {
  if (!valid) throw local::LocalInputError(message);
}
}

std::vector<distributed::RecoveryShardInput> BuildPlannedSourceSlices(
    const PlannedSamJob& plan,
    const std::vector<distributed::LogicalBlockRecord>& blocks) {
  ValidateResourcePlan(plan.resources);
  std::vector<std::size_t> partition;
  for (const auto& block : blocks) partition.push_back(block.physical_site_ids.size());
  std::map<std::vector<std::size_t>, std::uint64_t> bindings;
  for (const auto& binding : plan.storage_bindings) {
    if (plan.resources.request.resident.version) {
      Require(!binding.partition_widths.empty(), "resident source binding lacks partition identity");
      if (binding.partition_widths != partition) continue;
    } else Require(binding.partition_widths.empty(), "legacy source has a resident partition binding");
    Require(bindings.emplace(binding.physical_site_ids, binding.storage_id).second,
            "duplicate source storage binding");
  }
  std::set<std::size_t> block_ids, site_ids;
  std::vector<distributed::RecoveryShardInput> shards;
  for (const auto& block : blocks) {
    Require(block_ids.insert(block.block_id).second && !block.physical_site_ids.empty(),
            "invalid source block identity");
    for (const auto site : block.physical_site_ids) {
      Require(site_ids.insert(site).second, "source physical site is duplicated");
    }
    const auto binding = bindings.find(block.physical_site_ids);
    Require(binding != bindings.end(), "source physical interval is absent from plan");
    const auto& bounds = plan.resources.request.old_blocks;
    const auto bound = std::find_if(bounds.begin(), bounds.end(),
        [&](const auto& b) { return b.id == binding->second; });
    Require(bound != bounds.end() && block.extents[0] > 0 && block.extents[2] > 0 &&
                block.extents[0] <= bound->left && block.extents[2] <= bound->right &&
                block.extents[1] == bound->physical,
            "source dimensions exceed frozen MPS storage bounds");
    std::size_t covered = 0;
    for (const auto& slice : plan.resources.mps_slices) {
      if (slice.candidate || slice.block_id != bound->id) continue;
      Require(slice.physical_begin == covered && slice.physical_count > 0 &&
                  slice.rank < plan.resources.world_ranks,
              "source physical slice coverage is invalid");
      const auto bytes = local::CheckedMultiply(
          {block.extents[0], slice.physical_count, block.extents[2], sizeof(Complex)});
      Require(bytes <= slice.bytes, "source slice exceeds reserved bytes");
      shards.push_back({shards.size() + 1, block.block_id, slice.rank,
                        {0, slice.physical_begin, 0},
                        {block.extents[0], slice.physical_count, block.extents[2]}});
      covered = local::CheckedAdd({covered, slice.physical_count});
    }
    Require(covered == block.extents[1], "source physical slice coverage is incomplete");
  }
  return shards;
}

std::vector<distributed::DistributedProductShardAssignment>
BuildPlannedBootstrapPlacement(
    const PlannedSamJob& plan,
    const std::vector<distributed::DistributedPartitionBlockInput>& blocks) {
  std::vector<distributed::LogicalBlockRecord> logical;
  for (const auto& block : blocks) {
    logical.push_back({block.block_id, block.physical_site_ids,
                       {1, local::CheckedPowerOfTwo(block.physical_site_ids.size()), 1}});
  }
  const auto slices = BuildPlannedSourceSlices(plan, logical);
  std::vector<distributed::DistributedProductShardAssignment> assignments;
  for (const auto& slice : slices) {
    assignments.push_back({slice.runtime_shard_id, slice.block_id,
                            slice.begin[1], slice.extent[1], slice.owner_rank});
  }
  return assignments;
}
}  // namespace sam::lingsheng
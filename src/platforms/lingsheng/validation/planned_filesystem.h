#ifndef SAM_LINGSHENG_VALIDATION_PLANNED_FILESYSTEM_H_
#define SAM_LINGSHENG_VALIDATION_PLANNED_FILESYSTEM_H_

#include "platforms/lingsheng/resource_plan.h"
#include "runtime/shared_filesystem_qualification.h"

#include <array>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sam::lingsheng::validation {

/// Qualify the complete live placement using the frozen allocation plan.
inline platform::CompleteProductPlatformSharedFilesystemInput
QualifyPlannedSharedFilesystem(
    MPI_Comm world, const ResourcePlan& plan,
    const distributed::ProcessGroupPlacement& placement,
    const std::filesystem::path& path, std::size_t maximum_mpi_byte_count) {
  return platform::QualifySharedFilesystem(
      world, placement, path, maximum_mpi_byte_count,
      {plan.required_nodes, plan.ranks_per_node},
      platform::kCompleteProductCheckpointPayloadBackend);
}

/// Build context topology from the complete validated allocation.
inline platform::CompleteProductPlatformProcessGroupInput BuildContextProcessGroup(
    const resource::ResourceInventory& inventory,
    const resource::ExclusiveRankQuota& quota,
    const distributed::ProcessGroupPlacement& placement,
    std::array<std::size_t, 2> grid) {
  std::vector<std::size_t> order;
  for (const auto& rank : placement.ranks()) order.push_back(rank.world_rank());
  const auto node_count = inventory.node_count();
  if (node_count == 0 || quota.rank_count() % node_count != 0)
    throw std::invalid_argument("context requires a complete uniform allocation");
  return {placement.process_group_id(), std::move(order), grid,
          quota.rank_count() / node_count,
          placement.fingerprint()};
}

}  // namespace sam::lingsheng::validation
#endif  // SAM_LINGSHENG_VALIDATION_PLANNED_FILESYSTEM_H_

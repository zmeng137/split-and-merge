#include "platforms/lingsheng/allocation.h"

#include "core/local_errors.h"
#include "core/checked_arithmetic.h"

#include <algorithm>
#include <sstream>
#include <map>
#include <set>
#include <string>

namespace sam::lingsheng {
namespace {
void Require(bool condition, const char* message) {
  if (!condition) throw sam::local::ResourceLimit(message);
}
void ApplyGrantedAllocation(
    const ResourcePlan& plan,
    const sam::resource::ResourceInventory& inventory,
    const sam::resource::ExclusiveRankQuota& quota,
    sam::resource::ResourceCaps* caps) {
  if (caps == nullptr) throw sam::local::LocalInputError("allocation caps are absent");
  Require(inventory.node_count() == plan.required_nodes &&
              quota.rank_count() == plan.world_ranks,
          "granted node/rank count differs from frozen resource plan");
  Require(quota.inventory_fingerprint() == inventory.fingerprint() &&
              quota.inventory_version() == inventory.version(),
          "allocation belongs to another inventory");
  Require(caps->ddr_bytes_per_rank.has_value() &&
              *caps->ddr_bytes_per_rank <= plan.rank_memory_ceiling,
          "runtime memory ceiling exceeds frozen plan");

  Require(caps->max_blas_threads == plan.threads_per_rank,
          "context BLAS thread ceiling differs from the frozen allocation");

  const auto cpus = sam::resource::CheckedAddU64(
      {plan.threads_per_rank, plan.request.budget.auxiliary_threads});
  std::map<std::string, const sam::resource::NodeResourceCapacityInput*> nodes;
  for (const auto& node : inventory.nodes()) nodes.emplace(node.node_id, &node);
  std::vector<std::string> node_order(plan.required_nodes);
  std::set<std::string> used_nodes;
  for (std::size_t rank = 0; rank < quota.rank_count(); ++rank) {
    const auto& allocation = quota.allocations().at(rank);
    const auto node_index = rank / plan.ranks_per_node;
    if (rank % plan.ranks_per_node == 0) {
      Require(used_nodes.insert(allocation.node_id).second,
              "one physical node occupies multiple planned node slots");
      node_order[node_index] = allocation.node_id;
      const auto* node = nodes.at(allocation.node_id);
      Require(node->ddr_bytes >= plan.node_memory_ceiling &&
                  node->physical_cpu_ids.size() >= plan.ranks_per_node * cpus,
              "granted node cannot satisfy planned memory/CPU capacity");
    }
    Require(allocation.world_rank == rank &&
                allocation.node_id == node_order[node_index],
            "world ranks do not follow planned per-node ordering");
    Require(allocation.exclusive_cpu_ids.size() >= cpus,
            "rank CPU binding is smaller than planned thread reservation");
    if (!(allocation.ddr_quota_bytes >= *caps->ddr_bytes_per_rank &&
          plan.rank_peak_bytes.at(rank) <= *caps->ddr_bytes_per_rank)) {
      std::ostringstream error;
      error << "rank quota cannot hold planned resident and temporary data: rank=" << rank
            << " node=" << allocation.node_id
            << " granted_quota=" << allocation.ddr_quota_bytes
            << " runtime_cap=" << *caps->ddr_bytes_per_rank
            << " planned_peak=" << plan.rank_peak_bytes.at(rank);
      throw sam::local::ResourceLimit(error.str());
    }
  }

  // Replace topology assertions only; retain the runtime's validated thread caps.
  auto result = *caps;
  result.expected_nodes = plan.required_nodes;
  result.expected_world_ranks = plan.world_ranks;
  result.max_active_ranks = plan.world_ranks;
  result.expected_ranks_by_node.clear();
  for (const auto& id : node_order) {
    result.expected_ranks_by_node.push_back({id, plan.ranks_per_node});
  }
  *caps = std::move(result);
}
}  // namespace
void ApplyPlannedAllocation(const ResourcePlan& plan,
    const resource::ResourceInventory& inventory,const resource::ExclusiveRankQuota& quota,
    resource::ResourceCaps* caps) {
  ValidateResourcePlan(plan);ApplyGrantedAllocation(plan,inventory,quota,caps);
}
void ApplyPlannedAllocation(const AuthenticatedSwapResources& plan,
    const resource::ResourceInventory& inventory,const resource::ExclusiveRankQuota& quota,
    resource::ResourceCaps* caps) {
  ApplyGrantedAllocation(plan.resources(),inventory,quota,caps);
}
}  // namespace sam::lingsheng

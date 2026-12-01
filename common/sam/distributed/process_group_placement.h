#ifndef SAM_DISTRIBUTED_PROCESS_GROUP_PLACEMENT_H_
#define SAM_DISTRIBUTED_PROCESS_GROUP_PLACEMENT_H_

#include "resource/resource_inventory.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sam::distributed {

/// Scheduler-supplied mapping from group-local rank order to world ranks.
struct ProcessGroupPlacementInput {
  std::string process_group_id;
  std::vector<std::size_t> world_ranks_by_logical_rank;
};

class ProcessGroupPlacement;

/// Immutable scheduler allocation bound to one group-local rank.
class PlacedLogicalRank {
 public:
  std::size_t logical_rank() const noexcept;
  std::size_t world_rank() const noexcept;
  const std::string &node_id() const noexcept;
  std::size_t numa_id() const noexcept;
  const std::vector<std::size_t> &exclusive_cpu_ids() const noexcept;
  std::size_t hbm_quota_bytes() const noexcept;
  std::size_t ddr_quota_bytes() const noexcept;

 private:
  PlacedLogicalRank(std::size_t logical_rank,
                    sam::resource::ExclusiveRankAllocationInput allocation);
  friend class ProcessGroupPlacement;
  friend ProcessGroupPlacement BuildProcessGroupPlacement(
      const sam::resource::ResourceInventory &,
      const sam::resource::ExclusiveRankQuota &,
      ProcessGroupPlacementInput);

  std::size_t logical_rank_;
  sam::resource::ExclusiveRankAllocationInput allocation_;
};

/// Immutable complete owning MPS/TSQR process-group placement.
class ProcessGroupPlacement {
 public:
  ProcessGroupPlacement(const ProcessGroupPlacement &) = default;
  ProcessGroupPlacement &operator=(const ProcessGroupPlacement &) = default;
  ProcessGroupPlacement(ProcessGroupPlacement &&) = delete;
  ProcessGroupPlacement &operator=(ProcessGroupPlacement &&) = delete;

  const std::string &process_group_id() const noexcept;
  const std::string &inventory_version() const noexcept;
  std::uint64_t inventory_fingerprint() const noexcept;
  const std::string &allocation_version() const noexcept;
  const std::vector<PlacedLogicalRank> &ranks() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  ProcessGroupPlacement(std::string process_group_id,
                        std::string inventory_version,
                        std::uint64_t inventory_fingerprint,
                        std::string allocation_version,
                        std::vector<PlacedLogicalRank> ranks,
                        std::uint64_t fingerprint);
  friend ProcessGroupPlacement BuildProcessGroupPlacement(
      const sam::resource::ResourceInventory &,
      const sam::resource::ExclusiveRankQuota &,
      ProcessGroupPlacementInput);

  std::string process_group_id_;
  std::string inventory_version_;
  std::uint64_t inventory_fingerprint_;
  std::string allocation_version_;
  std::vector<PlacedLogicalRank> ranks_;
  std::uint64_t fingerprint_;
};

/// Binds an exact scheduler-supplied rank order to the immutable allocation.
///
/// This function never discovers, chooses, creates, or splits ranks.
ProcessGroupPlacement BuildProcessGroupPlacement(
    const sam::resource::ResourceInventory &inventory,
    const sam::resource::ExclusiveRankQuota &quota,
    ProcessGroupPlacementInput input);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_PROCESS_GROUP_PLACEMENT_H_

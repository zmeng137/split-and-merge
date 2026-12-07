#ifndef SAM_LOCAL_FIXED_PARTITION_LAYER_SCHEDULE_H_
#define SAM_LOCAL_FIXED_PARTITION_LAYER_SCHEDULE_H_

#include "mps/local/cross_block_gate_plan.h"

#include <cstddef>
#include <string>
#include <variant>
#include <vector>

namespace sam::local {

using FixedPartitionTask =
    std::variant<AuthenticatedLocalTwoSiteTask, CrossBlockGateTask,
                 AuthenticatedLocalOneSiteTask>;

/// Immutable occurrence-order schedule for one authenticated fixed layer.
class FixedPartitionLayerSchedule {
 public:
  FixedPartitionLayerSchedule(const FixedPartitionLayerSchedule &) = default;
  FixedPartitionLayerSchedule(FixedPartitionLayerSchedule &&) = delete;
  FixedPartitionLayerSchedule &operator=(
      const FixedPartitionLayerSchedule &) = default;
  FixedPartitionLayerSchedule &operator=(FixedPartitionLayerSchedule &&) =
      delete;

  const std::string &circuit_fingerprint() const noexcept;
  std::size_t layer_index() const noexcept;
  const PartitionIdentity &partition_identity() const noexcept;
  const std::vector<FixedPartitionTask> &tasks() const noexcept;
  std::size_t cross_task_count() const noexcept;

 private:
  friend class FixedPartitionTaskFactory;
  FixedPartitionLayerSchedule(
      std::string circuit_fingerprint, std::size_t layer_index,
      PartitionIdentity partition_identity,
      std::vector<FixedPartitionTask> tasks, std::size_t cross_task_count);

  std::string circuit_fingerprint_;
  std::size_t layer_index_;
  PartitionIdentity partition_identity_;
  std::vector<FixedPartitionTask> tasks_;
  std::size_t cross_task_count_;
};

}  // namespace sam::local

#endif  // SAM_LOCAL_FIXED_PARTITION_LAYER_SCHEDULE_H_

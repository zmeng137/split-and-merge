#include "mps/local/fixed_partition_layer_schedule.h"

#include <utility>

namespace sam::local {

FixedPartitionLayerSchedule::FixedPartitionLayerSchedule(
    std::string circuit_fingerprint, std::size_t layer_index,
    PartitionIdentity partition_identity, std::vector<FixedPartitionTask> tasks,
    std::size_t cross_task_count)
    : circuit_fingerprint_(std::move(circuit_fingerprint)),
      layer_index_(layer_index),
      partition_identity_(partition_identity),
      tasks_(std::move(tasks)),
      cross_task_count_(cross_task_count) {}

const std::string &
FixedPartitionLayerSchedule::circuit_fingerprint() const noexcept {
  return circuit_fingerprint_;
}
std::size_t FixedPartitionLayerSchedule::layer_index() const noexcept {
  return layer_index_;
}
const PartitionIdentity &
FixedPartitionLayerSchedule::partition_identity() const noexcept {
  return partition_identity_;
}
const std::vector<FixedPartitionTask> &
FixedPartitionLayerSchedule::tasks() const noexcept {
  return tasks_;
}
std::size_t FixedPartitionLayerSchedule::cross_task_count() const noexcept {
  return cross_task_count_;
}

}  // namespace sam::local

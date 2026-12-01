#ifndef SAM_DISTRIBUTED_FIXED_PARTITION_EXECUTION_SCHEDULE_H_
#define SAM_DISTRIBUTED_FIXED_PARTITION_EXECUTION_SCHEDULE_H_

#include "contracts/sam_types.h"
#include "distributed/fixed_partition_backend_factory.h"
#include "distributed/process_group_placement.h"
#include "distributed/redistribution_plan.h"
#include "resource/core_svd_planner.h"
#include "resource/resource_inventory.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sam::distributed {

class FixedPartitionExecutionSchedule;

/// Deterministic communication/compute event order for one cross-block gate.
struct FixedPartitionScheduleEvents {
  std::uint64_t left_redistribution;
  std::uint64_t right_redistribution;
  std::uint64_t left_orthogonalization;
  std::uint64_t right_orthogonalization;
  std::uint64_t core_construction;
  std::optional<std::uint64_t> local_core_gather;
  std::uint64_t core_svd;
  std::uint64_t left_back_transform;
  std::uint64_t right_back_transform;
  std::uint64_t left_reverse_redistribution;
  std::uint64_t right_reverse_redistribution;
  std::uint64_t candidate_construction;
  std::uint64_t manifest_exchange;
  std::uint64_t candidate_agreement;
  std::uint64_t commit_ready;
};

/// Immutable non-numerical request used to build one execution schedule.
struct FixedPartitionExecutionScheduleInput {
  std::string schedule_version;
  std::string circuit_fingerprint;
  std::uint64_t partition_fingerprint;
  std::uint64_t state_generation;
  std::size_t layer_ordinal;
  std::size_t gate_ordinal;
  std::vector<std::size_t> svd_participant_logical_ranks;
  std::size_t max_chunk_elements;
  FixedPartitionScheduleEvents events;
};

/// One bounded rank-local core segment transferred to a local SVD root.
struct CoreGatherChunk {
  std::size_t source_logical_rank;
  std::size_t destination_logical_rank;
  std::size_t source_element_offset;
  std::size_t element_count;
  std::size_t ordinal;
  std::size_t destination_element_offset = 0;
};

/// Explicit local-route gather metadata; absent for distributed core SVD.
class LocalCoreGatherPlan {
 public:
  std::size_t root_logical_rank() const noexcept;
  std::size_t max_chunk_elements() const noexcept;
  const std::vector<CoreGatherChunk> &chunks() const noexcept;
  std::size_t total_elements() const noexcept;
  std::uint64_t completion_event_id() const noexcept;

 private:
  static LocalCoreGatherPlan Build(
      const CoreConstructionPlan &core_plan,
      std::size_t root_logical_rank,
      std::size_t max_chunk_elements,
      std::uint64_t completion_event_id);
  LocalCoreGatherPlan(std::size_t root_logical_rank,
                      std::size_t max_chunk_elements,
                      std::vector<CoreGatherChunk> chunks,
                      std::size_t total_elements,
                      std::uint64_t completion_event_id);
  friend class FixedPartitionExecutionSchedule;
  friend FixedPartitionExecutionSchedule
  BuildFixedPartitionExecutionSchedule(
      FixedPartitionExecutionScheduleInput,
      const sam::resource::CoreSvdPlan &,
      const sam::resource::ResourceEnvelope &,
      const ProcessGroupPlacement &,
      const sam::resource::CrossBlockFactorizationShape &,
      const GateLayout &, const GateLayout &,
      const FactorizationLayout &, const FactorizationLayout &,
      const FactorizationLayout &, RedistributionPlan,
      RedistributionPlan, const std::vector<double> &,
      const sam::Matrix4 &, const FixedPartitionBackendFactory &);

  std::size_t root_logical_rank_;
  std::size_t max_chunk_elements_;
  std::vector<CoreGatherChunk> chunks_;
  std::size_t total_elements_;
  std::uint64_t completion_event_id_;
};

/// Complete immutable execution decision for one fixed-partition cross gate.
class FixedPartitionExecutionSchedule {
 public:
  FixedPartitionExecutionSchedule(FixedPartitionExecutionSchedule &&) noexcept;
  FixedPartitionExecutionSchedule &operator=(
      FixedPartitionExecutionSchedule &&) = delete;
  FixedPartitionExecutionSchedule(
      const FixedPartitionExecutionSchedule &) = delete;
  FixedPartitionExecutionSchedule &operator=(
      const FixedPartitionExecutionSchedule &) = delete;
  ~FixedPartitionExecutionSchedule();

  const std::string &schedule_version() const noexcept;
  const std::string &circuit_fingerprint() const noexcept;
  std::uint64_t partition_fingerprint() const noexcept;
  std::uint64_t state_generation() const noexcept;
  std::size_t layer_ordinal() const noexcept;
  std::size_t gate_ordinal() const noexcept;
  const ProcessGroupPlacement &placement() const noexcept;
  const std::vector<std::size_t> &svd_participant_logical_ranks()
      const noexcept;
  sam::resource::CoreSvdPlacement core_svd_placement() const noexcept;
  const std::string &core_svd_backend_id() const noexcept;
  std::size_t per_rank_budget_bytes() const noexcept;
  const RedistributionPlan &left_redistribution() const noexcept;
  const RedistributionPlan &right_redistribution() const noexcept;
  const OrthogonalizationPlan &left_orthogonalization() const noexcept;
  const OrthogonalizationPlan &right_orthogonalization() const noexcept;
  const CoreConstructionPlan &core_construction() const noexcept;
  const LocalCoreGatherPlan *local_core_gather() const noexcept;
  const DistributedSvdExecutionPlan *distributed_svd_plan() const noexcept;
  const FixedPartitionScheduleEvents &events() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  class Impl;
  explicit FixedPartitionExecutionSchedule(std::unique_ptr<Impl> impl);
  friend FixedPartitionExecutionSchedule
  BuildFixedPartitionExecutionSchedule(
      FixedPartitionExecutionScheduleInput,
      const sam::resource::CoreSvdPlan &,
      const sam::resource::ResourceEnvelope &,
      const ProcessGroupPlacement &,
      const sam::resource::CrossBlockFactorizationShape &,
      const GateLayout &, const GateLayout &,
      const FactorizationLayout &, const FactorizationLayout &,
      const FactorizationLayout &, RedistributionPlan,
      RedistributionPlan, const std::vector<double> &,
      const sam::Matrix4 &, const FixedPartitionBackendFactory &);

  std::unique_ptr<Impl> impl_;
};

/// Builds a schedule without allocating tensor payloads or executing kernels.
FixedPartitionExecutionSchedule BuildFixedPartitionExecutionSchedule(
    FixedPartitionExecutionScheduleInput input,
    const sam::resource::CoreSvdPlan &core_svd_plan,
    const sam::resource::ResourceEnvelope &resources,
    const ProcessGroupPlacement &placement,
    const sam::resource::CrossBlockFactorizationShape &shape,
    const GateLayout &left_gate_layout,
    const GateLayout &right_gate_layout,
    const FactorizationLayout &left_factorization_layout,
    const FactorizationLayout &right_factorization_layout,
    const FactorizationLayout &core_layout,
    RedistributionPlan left_redistribution,
    RedistributionPlan right_redistribution,
    const std::vector<double> &middle_lambda,
    const sam::Matrix4 &gate,
    const FixedPartitionBackendFactory &backends);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_FIXED_PARTITION_EXECUTION_SCHEDULE_H_

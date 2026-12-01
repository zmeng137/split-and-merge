#ifndef SAM_DISTRIBUTED_FACTORIZATION_TO_GATE_REDISTRIBUTION_H_
#define SAM_DISTRIBUTED_FACTORIZATION_TO_GATE_REDISTRIBUTION_H_

#include "distributed/distributed_orthogonalization.h"
#include "distributed/execution_layout.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sam::distributed {

/// Selects which post-SVD factor returns to gate-tensor storage.
enum class FactorizationToGateSide { kLeft, kRight };

/// One bounded rectangular copy from a rank-local block-cyclic matrix.
struct FactorizationToGateChunk {
  std::size_t source_logical_rank;
  std::size_t source_element_offset;
  std::size_t destination_logical_rank;
  std::size_t destination_shard_id;
  std::size_t destination_element_offset;
  std::size_t row_count;
  std::size_t row_width;
  std::size_t source_row_stride;
  std::size_t destination_row_stride;
  std::size_t element_count;
  std::size_t ordinal;
  std::uint64_t completion_event_id;
};

/// Immutable transport-neutral plan for returning one factor to gate shards.
class FactorizationToGateRedistributionPlan {
 public:
  FactorizationToGateRedistributionPlan(
      FactorizationToGateRedistributionPlan &&) noexcept = default;
  FactorizationToGateRedistributionPlan &operator=(
      FactorizationToGateRedistributionPlan &&) noexcept = default;
  FactorizationToGateRedistributionPlan(
      const FactorizationToGateRedistributionPlan &) = delete;
  FactorizationToGateRedistributionPlan &operator=(
      const FactorizationToGateRedistributionPlan &) = delete;

  FactorizationToGateSide side() const noexcept;
  const std::string &process_group_id() const noexcept;
  std::uint64_t source_plan_fingerprint() const noexcept;
  std::uint64_t destination_layout_fingerprint() const noexcept;
  std::size_t affected_block_id() const noexcept;
  std::size_t retained_rank() const noexcept;
  std::size_t physical_fold_extent() const noexcept;
  std::size_t target_local_position() const noexcept;
  std::size_t maximum_chunk_elements() const noexcept;
  std::uint64_t completion_event_id() const noexcept;
  const std::vector<FactorizationToGateChunk> &chunks() const noexcept;
  const std::vector<std::size_t> &destination_elements_per_rank()
      const noexcept;
  std::size_t maximum_staging_elements() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  FactorizationToGateRedistributionPlan(
      FactorizationToGateSide side, std::string process_group_id,
      std::uint64_t source_plan_fingerprint,
      std::uint64_t destination_layout_fingerprint,
      std::size_t affected_block_id, std::size_t retained_rank,
      std::size_t physical_fold_extent,
      std::size_t target_local_position,
      std::size_t maximum_chunk_elements,
      std::uint64_t completion_event_id,
      std::vector<FactorizationToGateChunk> chunks,
      std::vector<std::size_t> destination_elements_per_rank,
      std::size_t maximum_staging_elements, std::uint64_t fingerprint);
  friend FactorizationToGateRedistributionPlan
  PlanFactorizationToGateRedistribution(
      FactorizationToGateSide, const OrthogonalizationPlan &,
      const GateLayout &, std::size_t, std::size_t, std::size_t,
      std::uint64_t);
  friend FactorizationToGateRedistributionPlan
  PlanFactorizationToGateRedistribution(
      FactorizationToGateSide, const OrthogonalizationPlan &,
      const GateLayout &, std::size_t, std::size_t, std::size_t,
      std::size_t, std::uint64_t);
  friend FactorizationToGateRedistributionPlan
  BuildFactorizationToGateRedistributionPlan(
      FactorizationToGateSide, const OrthogonalizationPlan &,
      const GateLayout &, std::size_t, std::size_t, const std::size_t *,
      std::size_t, std::uint64_t);

  FactorizationToGateSide side_;
  std::string process_group_id_;
  std::uint64_t source_plan_fingerprint_;
  std::uint64_t destination_layout_fingerprint_;
  std::size_t affected_block_id_;
  std::size_t retained_rank_;
  std::size_t physical_fold_extent_;
  std::size_t target_local_position_;
  std::size_t maximum_chunk_elements_;
  std::uint64_t completion_event_id_;
  std::vector<FactorizationToGateChunk> chunks_;
  std::vector<std::size_t> destination_elements_per_rank_;
  std::size_t maximum_staging_elements_;
  std::uint64_t fingerprint_;
};

/// Builds an exact checked reverse-redistribution plan.
FactorizationToGateRedistributionPlan
PlanFactorizationToGateRedistribution(
    FactorizationToGateSide side, const OrthogonalizationPlan &source,
    const GateLayout &destination, std::size_t affected_block_id,
    std::size_t retained_rank, std::size_t maximum_chunk_elements,
    std::uint64_t completion_event_id);

/// Builds an exact reverse plan for an arbitrary physical endpoint bit.
FactorizationToGateRedistributionPlan
PlanFactorizationToGateRedistribution(
    FactorizationToGateSide side, const OrthogonalizationPlan &source,
    const GateLayout &destination, std::size_t affected_block_id,
    std::size_t retained_rank, std::size_t target_local_position,
    std::size_t maximum_chunk_elements,
    std::uint64_t completion_event_id);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_FACTORIZATION_TO_GATE_REDISTRIBUTION_H_

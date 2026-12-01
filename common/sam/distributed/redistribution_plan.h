#ifndef SAM_DISTRIBUTED_REDISTRIBUTION_PLAN_H_
#define SAM_DISTRIBUTED_REDISTRIBUTION_PLAN_H_

#include "distributed/execution_layout.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sam::distributed {

namespace detail {
class ExecutorTestPeer;
}

/// One bounded rectangular copy from a source shard into a rank-local matrix.
struct RedistributionChunk {
  std::size_t source_rank;
  std::size_t destination_rank;
  std::size_t source_shard_id;
  std::size_t source_linear_offset;
  std::size_t destination_linear_offset;
  std::size_t row_count;
  std::size_t row_elements;
  std::size_t source_row_stride;
  std::size_t destination_row_stride;
  std::size_t element_count;
  std::size_t ordinal;
};

/// Immutable, transport-neutral gate-to-factorization redistribution plan.
class RedistributionPlan {
 public:
  RedistributionPlan(RedistributionPlan &&) noexcept = default;
  RedistributionPlan &operator=(RedistributionPlan &&) noexcept = default;
  RedistributionPlan(const RedistributionPlan &) = delete;
  RedistributionPlan &operator=(const RedistributionPlan &) = delete;

  const std::string &process_group_id() const noexcept;
  std::uint64_t source_layout_fingerprint() const noexcept;
  std::uint64_t destination_layout_fingerprint() const noexcept;
  std::size_t target_local_position() const noexcept;
  std::size_t max_chunk_elements() const noexcept;
  const std::vector<RedistributionChunk> &chunks() const noexcept;
  const std::vector<std::size_t> &send_elements_per_rank() const noexcept;
  const std::vector<std::size_t> &receive_elements_per_rank() const noexcept;
  std::size_t total_elements() const noexcept;
  std::size_t peak_staging_bytes_per_rank() const noexcept;
  std::uint64_t completion_event_id() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  RedistributionPlan(
      std::string process_group_id,
      std::uint64_t source_layout_fingerprint,
      std::uint64_t destination_layout_fingerprint,
      std::size_t target_local_position,
      std::size_t max_chunk_elements,
      std::vector<RedistributionChunk> chunks,
      std::vector<std::size_t> send_elements_per_rank,
      std::vector<std::size_t> receive_elements_per_rank,
      std::size_t total_elements,
      std::size_t peak_staging_bytes_per_rank,
      std::uint64_t completion_event_id, std::uint64_t fingerprint);
  friend RedistributionPlan PlanGateToFactorizationRedistribution(
      const GateLayout &, const FactorizationLayout &, std::size_t,
      std::uint64_t);
  friend RedistributionPlan PlanGateToFactorizationRedistribution(
      const GateLayout &, const FactorizationLayout &, std::size_t,
      std::size_t, std::uint64_t);
#if defined(SAM_STAGE2B4A_EXECUTOR_TEST_HOOKS) && \
    SAM_STAGE2B4A_EXECUTOR_TEST_HOOKS == 1
  friend class detail::ExecutorTestPeer;
#endif

  std::string process_group_id_;
  std::uint64_t source_layout_fingerprint_;
  std::uint64_t destination_layout_fingerprint_;
  std::size_t target_local_position_;
  std::size_t max_chunk_elements_;
  std::vector<RedistributionChunk> chunks_;
  std::vector<std::size_t> send_elements_per_rank_;
  std::vector<std::size_t> receive_elements_per_rank_;
  std::size_t total_elements_;
  std::size_t peak_staging_bytes_per_rank_;
  std::uint64_t completion_event_id_;
  std::uint64_t fingerprint_;
};

RedistributionPlan PlanGateToFactorizationRedistribution(
    const GateLayout &source, const FactorizationLayout &destination,
    std::size_t max_chunk_elements, std::uint64_t completion_event_id);

/// Builds an exact redistribution for an arbitrary physical endpoint bit.
RedistributionPlan PlanGateToFactorizationRedistribution(
    const GateLayout &source, const FactorizationLayout &destination,
    std::size_t target_local_position, std::size_t max_chunk_elements,
    std::uint64_t completion_event_id);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_REDISTRIBUTION_PLAN_H_

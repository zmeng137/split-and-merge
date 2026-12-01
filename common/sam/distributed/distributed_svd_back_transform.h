#ifndef SAM_DISTRIBUTED_DISTRIBUTED_SVD_BACK_TRANSFORM_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_SVD_BACK_TRANSFORM_H_

#include "distributed/distributed_orthogonalization.h"
#include "distributed/distributed_svd_retention.h"
#include "local/memory_budget.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sam::distributed {

class DistributedSvdBackTransformCandidate;
class CollectiveTransport;
class FixedPartitionExecutionSchedule;
class LocalRetainedCoreSvdResult;

/// One contiguous source-to-destination slice in a folded factor exchange.
struct DistributedFoldedSvdBackTransformSegment {
  std::size_t source_logical_rank;
  std::size_t destination_logical_rank;
  std::size_t source_element_offset;
  std::size_t destination_element_offset;
  std::size_t element_count;
  std::size_t ordinal;
};

/// Exact simultaneously-live memory components for one logical rank.
struct DistributedFoldedSvdBackTransformRankMemory {
  std::size_t fold_input_bytes;
  std::size_t transport_staging_bytes;
  std::size_t apply_input_bytes;
  std::size_t apply_output_bytes;
  std::size_t candidate_tail_resident_bytes;
  std::size_t workspace_bytes;
  std::size_t peak_bytes;
};

/// Immutable schedule-bound plan for redistributing expanded retained factors.
class DistributedFoldedSvdBackTransformPlan {
 public:
  DistributedFoldedSvdBackTransformPlan(
      const DistributedFoldedSvdBackTransformPlan &) = default;
  DistributedFoldedSvdBackTransformPlan &operator=(
      const DistributedFoldedSvdBackTransformPlan &) = default;
  DistributedFoldedSvdBackTransformPlan(
      DistributedFoldedSvdBackTransformPlan &&) = delete;
  DistributedFoldedSvdBackTransformPlan &operator=(
      DistributedFoldedSvdBackTransformPlan &&) = delete;

  std::uint64_t schedule_fingerprint() const noexcept;
  std::uint64_t source_svd_plan_fingerprint() const noexcept;
  std::uint64_t retention_plan_fingerprint() const noexcept;
  std::uint64_t left_plan_fingerprint() const noexcept;
  std::uint64_t right_plan_fingerprint() const noexcept;
  std::uint64_t process_group_fingerprint() const noexcept;
  const std::string &process_group_id() const noexcept;
  std::uint64_t state_generation() const noexcept;
  std::uint64_t left_event_id() const noexcept;
  std::uint64_t right_event_id() const noexcept;
  std::size_t retained_rank() const noexcept;
  std::size_t left_physical_extent() const noexcept;
  std::size_t right_physical_extent() const noexcept;
  std::size_t maximum_chunk_elements() const noexcept;
  std::array<std::size_t, 2> left_input_shape() const noexcept;
  std::array<std::size_t, 2> left_output_shape() const noexcept;
  std::array<std::size_t, 2> right_input_shape() const noexcept;
  std::array<std::size_t, 2> right_output_shape() const noexcept;
  const std::vector<DistributedFoldedSvdBackTransformSegment> &
  left_segments() const noexcept;
  const std::vector<DistributedFoldedSvdBackTransformSegment> &
  right_segments() const noexcept;
  std::size_t left_segment_phase_count() const noexcept;
  std::size_t right_segment_phase_count() const noexcept;
  const std::vector<DistributedFoldedSvdBackTransformRankMemory> &
  rank_memory() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  class Impl;
  explicit DistributedFoldedSvdBackTransformPlan(
      std::shared_ptr<const Impl> impl);
  friend DistributedFoldedSvdBackTransformPlan
  PlanFoldedDistributedSvdBackTransform(
      const FixedPartitionExecutionSchedule &,
      const DistributedSvdRetentionPlan &, std::size_t);
  friend DistributedSvdBackTransformCandidate
  ExecuteFoldedDistributedSvdBackTransform(
      const DistributedRetainedSvdResult &,
      const DistributedFoldedSvdBackTransformPlan &,
      const DistributedOrthogonalizationResult &,
      const DistributedOrthogonalizationResult &,
      const DistributedOrthogonalizationBackend &,
      const DistributedOrthogonalizationBackend &, CollectiveTransport &,
      const std::shared_ptr<sam::local::MemoryLedger> &);

  std::shared_ptr<const Impl> impl_;
};

/// Plans a bounded distributed fold for one expanded retained SVD.
DistributedFoldedSvdBackTransformPlan
PlanFoldedDistributedSvdBackTransform(
    const FixedPartitionExecutionSchedule &schedule,
    const DistributedSvdRetentionPlan &retention,
    std::size_t maximum_chunk_elements);

/// Returns the exact folded rank-memory geometry for a prospective retained k.
/// This is a geometry view only: it creates neither a retention decision nor a
/// retention fingerprint.
std::vector<DistributedFoldedSvdBackTransformRankMemory>
PlanMaximumFoldedDistributedSvdBackTransformRankMemory(
    const FixedPartitionExecutionSchedule &schedule,
    std::size_t retained_rank, std::size_t maximum_chunk_elements);

/// Immutable binding and rank-local footprint for retained-factor apply.
class DistributedSvdBackTransformPlan {
 public:
  DistributedSvdBackTransformPlan(
      const DistributedSvdBackTransformPlan &) = default;
  DistributedSvdBackTransformPlan &operator=(
      const DistributedSvdBackTransformPlan &) = default;
  DistributedSvdBackTransformPlan(
      DistributedSvdBackTransformPlan &&) = delete;
  DistributedSvdBackTransformPlan &operator=(
      DistributedSvdBackTransformPlan &&) = delete;

  std::uint64_t left_plan_fingerprint() const noexcept;
  std::uint64_t right_plan_fingerprint() const noexcept;
  std::uint64_t source_svd_plan_fingerprint() const noexcept;
  std::uint64_t retention_plan_fingerprint() const noexcept;
  const std::vector<std::size_t> &left_elements_per_rank() const noexcept;
  const std::vector<std::size_t> &right_elements_per_rank() const noexcept;
  const std::vector<std::size_t> &resident_bytes_per_rank() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  DistributedSvdBackTransformPlan(
      const OrthogonalizationPlan &left,
      const OrthogonalizationPlan &right,
      const DistributedSvdExecutionPlan &source_svd,
      const DistributedSvdRetentionPlan &retention,
      std::vector<std::size_t> left_elements_per_rank,
      std::vector<std::size_t> right_elements_per_rank,
      std::vector<std::size_t> resident_bytes_per_rank,
      std::uint64_t fingerprint);
  friend DistributedSvdBackTransformPlan PlanDistributedSvdBackTransform(
      const OrthogonalizationPlan &, const OrthogonalizationPlan &,
      const DistributedSvdExecutionPlan &,
      const DistributedSvdRetentionPlan &);
  friend DistributedSvdBackTransformCandidate
  ExecuteDistributedSvdBackTransform(
      const DistributedRetainedSvdResult &,
      const DistributedSvdBackTransformPlan &,
      const DistributedOrthogonalizationResult &,
      const DistributedOrthogonalizationResult &,
      const DistributedOrthogonalizationBackend &,
      const DistributedOrthogonalizationBackend &,
      const OrthogonalizationPlan &, const OrthogonalizationPlan &,
      const std::shared_ptr<sam::local::MemoryLedger> &);
  friend class DistributedMpsSuccessorCandidate;
  friend class DistributedMpsSuccessorCandidate;

  std::uint64_t left_plan_fingerprint_;
  std::uint64_t right_plan_fingerprint_;
  std::uint64_t source_svd_plan_fingerprint_;
  std::uint64_t retention_plan_fingerprint_;
  std::string process_group_id_;
  std::array<std::size_t, 2> process_grid_;
  std::array<std::size_t, 2> tile_shape_;
  std::vector<std::size_t> rank_order_;
  std::size_t retained_rank_;
  std::vector<std::size_t> left_elements_per_rank_;
  std::vector<std::size_t> right_elements_per_rank_;
  std::vector<std::size_t> resident_bytes_per_rank_;
  std::uint64_t fingerprint_;
};

/// Plans two provider-neutral rank-local back transforms.
DistributedSvdBackTransformPlan PlanDistributedSvdBackTransform(
    const OrthogonalizationPlan &left,
    const OrthogonalizationPlan &right,
    const DistributedSvdExecutionPlan &source_svd,
    const DistributedSvdRetentionPlan &retention);

/// Move-only rank-local candidate factors and their resident-memory lease.
class DistributedSvdBackTransformCandidate {
 public:
  DistributedSvdBackTransformCandidate(
      DistributedSvdBackTransformCandidate &&) noexcept;
  DistributedSvdBackTransformCandidate &operator=(
      DistributedSvdBackTransformCandidate &&) noexcept;
  DistributedSvdBackTransformCandidate(
      const DistributedSvdBackTransformCandidate &) = delete;
  DistributedSvdBackTransformCandidate &operator=(
      const DistributedSvdBackTransformCandidate &) = delete;

  std::uint64_t plan_fingerprint() const noexcept;
  std::uint64_t left_plan_fingerprint() const noexcept;
  std::uint64_t right_plan_fingerprint() const noexcept;
  std::size_t logical_rank() const noexcept;
  const std::vector<sam::Complex> &left_payload() const noexcept;
  const std::vector<double> &singular_values() const noexcept;
  const std::vector<sam::Complex> &right_payload() const noexcept;
  const sam::local::TruncationDecision &decision() const noexcept;
  std::array<std::size_t, 3> resident_component_bytes() const noexcept;
  std::uint64_t left_checksum() const noexcept;
  std::uint64_t right_checksum() const noexcept;

 private:
  DistributedSvdBackTransformCandidate(
      std::uint64_t plan_fingerprint, std::size_t logical_rank,
      RankLocalBackTransformResult left,
      std::vector<double> singular_values,
      RankLocalBackTransformResult right,
      sam::local::TruncationDecision decision,
      sam::local::MemoryReservation left_reservation,
      sam::local::MemoryReservation spectrum_reservation,
      sam::local::MemoryReservation right_reservation);
  friend DistributedSvdBackTransformCandidate
  ExecuteDistributedSvdBackTransform(
      const DistributedRetainedSvdResult &,
      const DistributedSvdBackTransformPlan &,
      const DistributedOrthogonalizationResult &,
      const DistributedOrthogonalizationResult &,
      const DistributedOrthogonalizationBackend &,
      const DistributedOrthogonalizationBackend &,
      const OrthogonalizationPlan &, const OrthogonalizationPlan &,
      const std::shared_ptr<sam::local::MemoryLedger> &);
  friend DistributedSvdBackTransformCandidate
  ExecuteLocalCoreSvdBackTransform(
      const LocalRetainedCoreSvdResult &,
      const DistributedOrthogonalizationResult &,
      const DistributedOrthogonalizationResult &,
      const DistributedOrthogonalizationBackend &,
      const DistributedOrthogonalizationBackend &,
      const OrthogonalizationPlan &, const OrthogonalizationPlan &,
      const std::shared_ptr<sam::local::MemoryLedger> &);
  friend DistributedSvdBackTransformCandidate
  ExecuteFoldedDistributedSvdBackTransform(
      const DistributedRetainedSvdResult &,
      const DistributedFoldedSvdBackTransformPlan &,
      const DistributedOrthogonalizationResult &,
      const DistributedOrthogonalizationResult &,
      const DistributedOrthogonalizationBackend &,
      const DistributedOrthogonalizationBackend &, CollectiveTransport &,
      const std::shared_ptr<sam::local::MemoryLedger> &);

  friend class DistributedMpsSuccessorCandidate;
  std::uint64_t plan_fingerprint_;
  std::size_t logical_rank_;
  sam::local::MemoryReservation left_reservation_;
  RankLocalBackTransformResult left_;
  sam::local::MemoryReservation spectrum_reservation_;
  std::vector<double> singular_values_;
  sam::local::MemoryReservation right_reservation_;
  RankLocalBackTransformResult right_;
  sam::local::TruncationDecision decision_;
};

/// Applies the retained core factors without mutating distributed state.
DistributedSvdBackTransformCandidate ExecuteDistributedSvdBackTransform(
    const DistributedRetainedSvdResult &retained,
    const DistributedSvdBackTransformPlan &plan,
    const DistributedOrthogonalizationResult &left_factors,
    const DistributedOrthogonalizationResult &right_factors,
    const DistributedOrthogonalizationBackend &left_backend,
    const DistributedOrthogonalizationBackend &right_backend,
    const OrthogonalizationPlan &left_plan,
    const OrthogonalizationPlan &right_plan,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger);

/// Redistributes expanded retained factors, applies Q factors, and builds a
/// private candidate without mutating any source object.
DistributedSvdBackTransformCandidate
ExecuteFoldedDistributedSvdBackTransform(
    const DistributedRetainedSvdResult &retained,
    const DistributedFoldedSvdBackTransformPlan &plan,
    const DistributedOrthogonalizationResult &left_factors,
    const DistributedOrthogonalizationResult &right_factors,
    const DistributedOrthogonalizationBackend &left_backend,
    const DistributedOrthogonalizationBackend &right_backend,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_SVD_BACK_TRANSFORM_H_

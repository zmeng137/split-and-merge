#ifndef SAM_DISTRIBUTED_LOCAL_CORE_SVD_EXECUTION_H_
#define SAM_DISTRIBUTED_LOCAL_CORE_SVD_EXECUTION_H_

#include "linalg/dense_matrix.h"
#include "core/local_errors.h"
#include "linalg/memory_budget.h"
#include "mps/local/truncation_policy.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sam::local {

class ExactFactorizationBackend;

}  // namespace sam::local

namespace sam::distributed {

class CollectiveTransport;
class DistributedCoreShard;
class DistributedOrthogonalizationBackend;
class DistributedOrthogonalizationResult;
class DistributedSvdBackTransformCandidate;
class FactorizationLayout;
class FixedPartitionExecutionSchedule;
class LocalRetainedCoreSvdResult;
class LocalCoreAgreementAccess;
class OrthogonalizationPlan;

enum class LocalCoreSvdResourceFailureKind {
  kResourceRejected,
  kAllocatorFailure,
};

class LocalCoreSvdResourceFailure final : public sam::local::ResourceLimit {
 public:
  LocalCoreSvdResourceFailureKind kind() const noexcept { return kind_; }
  std::uint64_t phase_ordinal() const noexcept { return phase_ordinal_; }

 private:
  LocalCoreSvdResourceFailure(LocalCoreSvdResourceFailureKind kind,
                              std::uint64_t phase_ordinal,
                              std::string message)
      : ResourceLimit(std::move(message)),
        kind_(kind),
        phase_ordinal_(phase_ordinal) {}
  friend LocalRetainedCoreSvdResult ExecuteLocalCoreSvd(
      const DistributedCoreShard &, const FixedPartitionExecutionSchedule &,
      const FactorizationLayout &,
      const std::optional<sam::local::TruncationConfig> &,
      sam::local::ExactFactorizationBackend &, CollectiveTransport &,
      const std::shared_ptr<sam::local::MemoryLedger> &);
  friend class LocalCoreAgreementAccess;

  LocalCoreSvdResourceFailureKind kind_;
  std::uint64_t phase_ordinal_;
};

struct LocalCoreSvdRankMemory {
  /// Root-only gathered dense core bytes; zero on a non-root rank.
  std::size_t dense_input_bytes;
  /// Root-only whole-call backend peak; this already includes its inputs and
  /// factor outputs for the direct-SVD invocation.
  std::size_t backend_workspace_bytes;
  /// Bytes retained by the returned rank-local result, not temporary factors
  /// or scatter packing buffers.
  std::size_t output_resident_bytes;
  /// Largest single communication staging phase.
  std::size_t communication_staging_bytes;
  /// Largest non-resident phase allocation.  Executor reservations use this
  /// immutable plan value rather than recomputing phase arithmetic.
  std::size_t transient_workspace_bytes;
  /// Exact maximum of the explicit gather, backend, metadata/decode,
  /// output-preparation/scatter, and returned-resident phase models.
  std::size_t peak_bytes;
};

class LocalCoreSvdMemoryPlan final {
 public:
  const std::vector<LocalCoreSvdRankMemory> &rank_memory() const noexcept {
    return rank_memory_;
  }
  std::uint64_t fingerprint() const noexcept { return fingerprint_; }

 private:
  LocalCoreSvdMemoryPlan(std::vector<LocalCoreSvdRankMemory> rank_memory,
                         std::uint64_t fingerprint)
      : rank_memory_(std::move(rank_memory)), fingerprint_(fingerprint) {}
  friend LocalCoreSvdMemoryPlan PlanLocalCoreSvdMemory(
      const FixedPartitionExecutionSchedule &, const FactorizationLayout &,
      sam::local::ExactFactorizationBackend &);

  std::vector<LocalCoreSvdRankMemory> rank_memory_;
  std::uint64_t fingerprint_;
};

LocalCoreSvdMemoryPlan PlanLocalCoreSvdMemory(
    const FixedPartitionExecutionSchedule &schedule,
    const FactorizationLayout &core_layout,
    sam::local::ExactFactorizationBackend &backend);

/// Move-only rank-local result of gathering and factorizing one reduced core.
///
/// The root's dense core and full factors are temporary.  The retained object
/// owns only this rank's block-cyclic U/VH shards and the canonical spectrum.
class LocalRetainedCoreSvdResult {
 public:
  LocalRetainedCoreSvdResult(LocalRetainedCoreSvdResult &&) noexcept = default;
  LocalRetainedCoreSvdResult &operator=(
      LocalRetainedCoreSvdResult &&other) noexcept;
  LocalRetainedCoreSvdResult(const LocalRetainedCoreSvdResult &) = delete;
  LocalRetainedCoreSvdResult &operator=(
      const LocalRetainedCoreSvdResult &) = delete;

  std::uint64_t source_core_plan_fingerprint() const noexcept {
    return source_core_plan_fingerprint_;
  }
  std::uint64_t schedule_fingerprint() const noexcept {
    return schedule_fingerprint_;
  }
  std::uint64_t core_layout_fingerprint() const noexcept {
    return core_layout_fingerprint_;
  }
  const std::string &process_group_id() const noexcept {
    return process_group_id_;
  }
  std::uint64_t left_orthogonalization_plan_fingerprint() const noexcept {
    return left_orthogonalization_plan_fingerprint_;
  }
  std::uint64_t right_orthogonalization_plan_fingerprint() const noexcept {
    return right_orthogonalization_plan_fingerprint_;
  }
  std::uint64_t fingerprint() const noexcept { return fingerprint_; }
  std::size_t logical_rank() const noexcept { return logical_rank_; }
  std::array<std::size_t, 2> global_shape() const noexcept {
    return global_shape_;
  }
  std::array<std::size_t, 2> process_grid() const noexcept {
    return process_grid_;
  }
  std::array<std::size_t, 2> tile_shape() const noexcept {
    return tile_shape_;
  }
  const std::vector<std::size_t> &rank_order() const noexcept {
    return rank_order_;
  }
  const std::vector<sam::Complex> &local_u() const noexcept {
    return local_u_;
  }
  const std::vector<double> &singular_values() const noexcept {
    return singular_values_;
  }
  const std::vector<sam::Complex> &local_vh() const noexcept {
    return local_vh_;
  }
  const sam::local::TruncationDecision &decision() const noexcept {
    return decision_;
  }
  std::uint64_t local_u_checksum() const noexcept {
    return local_u_checksum_;
  }
  std::uint64_t local_vh_checksum() const noexcept {
    return local_vh_checksum_;
  }

 private:
  LocalRetainedCoreSvdResult(
      std::uint64_t source_core_plan_fingerprint,
      std::uint64_t schedule_fingerprint,
      std::uint64_t core_layout_fingerprint,
      std::string process_group_id,
      std::uint64_t left_orthogonalization_plan_fingerprint,
      std::uint64_t right_orthogonalization_plan_fingerprint,
      std::uint64_t fingerprint, std::size_t logical_rank,
      std::array<std::size_t, 2> global_shape,
      std::array<std::size_t, 2> process_grid,
      std::array<std::size_t, 2> tile_shape,
      std::vector<std::size_t> rank_order,
      std::vector<sam::Complex> local_u,
      std::vector<double> singular_values,
      std::vector<sam::Complex> local_vh,
      std::vector<sam::Complex> local_left_apply,
      std::vector<sam::Complex> local_right_apply,
      sam::local::TruncationDecision decision,
      std::uint64_t local_u_checksum,
      std::uint64_t local_vh_checksum,
      std::uint64_t local_left_apply_checksum,
      std::uint64_t local_right_apply_checksum,
      sam::local::MemoryReservation resident_reservation);
  friend LocalRetainedCoreSvdResult ExecuteLocalCoreSvd(
      const DistributedCoreShard &,
      const FixedPartitionExecutionSchedule &,
      const FactorizationLayout &,
      const std::optional<sam::local::TruncationConfig> &,
      sam::local::ExactFactorizationBackend &,
      CollectiveTransport &,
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

  // Declared first so the lease outlives every retained payload container.
  sam::local::MemoryReservation resident_reservation_;
  std::uint64_t source_core_plan_fingerprint_;
  std::uint64_t schedule_fingerprint_;
  std::uint64_t core_layout_fingerprint_;
  std::string process_group_id_;
  std::uint64_t left_orthogonalization_plan_fingerprint_;
  std::uint64_t right_orthogonalization_plan_fingerprint_;
  std::uint64_t fingerprint_;
  std::size_t logical_rank_;
  std::array<std::size_t, 2> global_shape_;
  std::array<std::size_t, 2> process_grid_;
  std::array<std::size_t, 2> tile_shape_;
  std::vector<std::size_t> rank_order_;
  std::vector<sam::Complex> local_u_;
  std::vector<double> singular_values_;
  std::vector<sam::Complex> local_vh_;
  std::vector<sam::Complex> local_left_apply_;
  std::vector<sam::Complex> local_right_apply_;
  sam::local::TruncationDecision decision_;
  std::uint64_t local_u_checksum_;
  std::uint64_t local_vh_checksum_;
  std::uint64_t local_left_apply_checksum_;
  std::uint64_t local_right_apply_checksum_;
};

/// Executes one schedule-bound local exact SVD without mutating its core shard.
LocalRetainedCoreSvdResult ExecuteLocalCoreSvd(
    const DistributedCoreShard &local_core,
    const FixedPartitionExecutionSchedule &schedule,
    const FactorizationLayout &core_layout,
    const std::optional<sam::local::TruncationConfig> &truncation,
    sam::local::ExactFactorizationBackend &backend,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger);

/// Applies the existing rank-local implicit factors to a retained local core.
DistributedSvdBackTransformCandidate ExecuteLocalCoreSvdBackTransform(
    const LocalRetainedCoreSvdResult &retained,
    const DistributedOrthogonalizationResult &left_factors,
    const DistributedOrthogonalizationResult &right_factors,
    const DistributedOrthogonalizationBackend &left_backend,
    const DistributedOrthogonalizationBackend &right_backend,
    const OrthogonalizationPlan &left_plan,
    const OrthogonalizationPlan &right_plan,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_LOCAL_CORE_SVD_EXECUTION_H_

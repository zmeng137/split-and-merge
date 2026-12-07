#ifndef SAM_DISTRIBUTED_DISTRIBUTED_SVD_RETENTION_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_SVD_RETENTION_H_

#include "parallel/distributed_svd_backend.h"
#include "linalg/memory_budget.h"
#include "mps/local/truncation_policy.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sam::distributed {

class DistributedSvdRetentionPlan;
class DistributedRetainedSvdResult;

/// Materializes one rank-local retained factorization under a resident lease.
///
/// The full-rank input remains unchanged. All scientific and shape bindings
/// are validated before the retained payload is allocated.
DistributedRetainedSvdResult RetainDistributedSvdResult(
    const DistributedSvdResult &full_rank_result,
    const DistributedSvdRetentionPlan &retention_plan,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger);

/// Scaling semantics of one rank-consistent distributed SVD retention plan.
enum class DistributedSvdRetentionMode {
  kTruncatedNormalized,
  kExactPreserveScale,
};

/// Immutable scientific decision and rank-local output footprint.
class DistributedSvdRetentionPlan {
 public:
  DistributedSvdRetentionPlan(const DistributedSvdRetentionPlan &) = default;
  DistributedSvdRetentionPlan &operator=(
      const DistributedSvdRetentionPlan &) = default;
  DistributedSvdRetentionPlan(DistributedSvdRetentionPlan &&) = delete;
  DistributedSvdRetentionPlan &operator=(DistributedSvdRetentionPlan &&) =
      delete;

  DistributedSvdRetentionMode mode() const noexcept;
  std::uint64_t source_plan_fingerprint() const noexcept;
  const sam::local::TruncationDecision &decision() const noexcept;
  const std::optional<sam::local::TruncationConfig> &config() const noexcept;
  const std::vector<std::size_t> &u_elements_per_rank() const noexcept;
  const std::vector<std::size_t> &vh_elements_per_rank() const noexcept;
  const std::vector<std::size_t> &resident_bytes_per_rank() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  DistributedSvdRetentionPlan(
      DistributedSvdRetentionMode mode,
      const DistributedSvdExecutionPlan &source_plan,
      sam::local::TruncationDecision decision,
      std::optional<sam::local::TruncationConfig> config,
      std::vector<std::size_t> u_elements_per_rank,
      std::vector<std::size_t> vh_elements_per_rank,
      std::vector<std::size_t> resident_bytes_per_rank,
      std::uint64_t fingerprint);
  friend DistributedSvdRetentionPlan PlanTruncatedDistributedSvdRetention(
      const DistributedSvdExecutionPlan &, const std::vector<double> &,
      const sam::local::TruncationConfig &);
  friend DistributedSvdRetentionPlan PlanExactDistributedSvdRetention(
      const DistributedSvdExecutionPlan &, const std::vector<double> &);
  friend DistributedRetainedSvdResult RetainDistributedSvdResult(
      const DistributedSvdResult &, const DistributedSvdRetentionPlan &,
      const std::shared_ptr<sam::local::MemoryLedger> &);

  DistributedSvdRetentionMode mode_;
  std::uint64_t source_plan_fingerprint_;
  std::array<std::size_t, 2> global_shape_;
  std::array<std::size_t, 2> process_grid_;
  std::array<std::size_t, 2> tile_shape_;
  std::vector<std::size_t> rank_order_;
  sam::local::TruncationDecision decision_;
  std::optional<sam::local::TruncationConfig> config_;
  std::vector<std::size_t> u_elements_per_rank_;
  std::vector<std::size_t> vh_elements_per_rank_;
  std::vector<std::size_t> resident_bytes_per_rank_;
  std::uint64_t fingerprint_;
};

/// Move-only rank-local retained factors and their resident-memory lease.
class DistributedRetainedSvdResult {
 public:
  DistributedRetainedSvdResult(DistributedRetainedSvdResult &&) noexcept;
  DistributedRetainedSvdResult &operator=(
      DistributedRetainedSvdResult &&) noexcept;
  DistributedRetainedSvdResult(const DistributedRetainedSvdResult &) = delete;
  DistributedRetainedSvdResult &operator=(
      const DistributedRetainedSvdResult &) = delete;

  const std::string &backend_id() const noexcept;
  std::uint64_t source_plan_fingerprint() const noexcept;
  std::uint64_t retention_plan_fingerprint() const noexcept;
  std::size_t logical_rank() const noexcept;
  const std::vector<sam::Complex> &local_u() const noexcept;
  const std::vector<double> &singular_values() const noexcept;
  const std::vector<sam::Complex> &local_vh() const noexcept;
  const sam::local::TruncationDecision &decision() const noexcept;
  std::uint64_t local_u_checksum() const noexcept;
  std::uint64_t local_vh_checksum() const noexcept;

 private:
  DistributedRetainedSvdResult(
      std::string backend_id, std::uint64_t source_plan_fingerprint,
      std::uint64_t retention_plan_fingerprint, std::size_t logical_rank,
      std::vector<sam::Complex> local_u,
      std::vector<double> singular_values,
      std::vector<sam::Complex> local_vh,
      sam::local::TruncationDecision decision,
      std::uint64_t local_u_checksum, std::uint64_t local_vh_checksum,
      sam::local::MemoryReservation resident_reservation);
  friend DistributedRetainedSvdResult RetainDistributedSvdResult(
      const DistributedSvdResult &, const DistributedSvdRetentionPlan &,
      const std::shared_ptr<sam::local::MemoryLedger> &);

  // Declared first so it is destroyed after every payload container.
  sam::local::MemoryReservation resident_reservation_;
  std::string backend_id_;
  std::uint64_t source_plan_fingerprint_;
  std::uint64_t retention_plan_fingerprint_;
  std::size_t logical_rank_;
  std::vector<sam::Complex> local_u_;
  std::vector<double> singular_values_;
  std::vector<sam::Complex> local_vh_;
  sam::local::TruncationDecision decision_;
  std::uint64_t local_u_checksum_;
  std::uint64_t local_vh_checksum_;
};

/// Plans normalized truncation using the shared local truncation policy.
DistributedSvdRetentionPlan PlanTruncatedDistributedSvdRetention(
    const DistributedSvdExecutionPlan &source_plan,
    const std::vector<double> &singular_values,
    const sam::local::TruncationConfig &config);

/// Plans full-rank retention without changing backend singular-value scale.
DistributedSvdRetentionPlan PlanExactDistributedSvdRetention(
    const DistributedSvdExecutionPlan &source_plan,
    const std::vector<double> &singular_values);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_SVD_RETENTION_H_

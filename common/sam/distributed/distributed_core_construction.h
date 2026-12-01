#ifndef SAM_DISTRIBUTED_DISTRIBUTED_CORE_CONSTRUCTION_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_CORE_CONSTRUCTION_H_

#include "distributed/distributed_orthogonalization.h"
#include "resource/cross_block_factorization_shape.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace sam::distributed {

enum class CoreConstructionReadiness { kInterfaceOnly, kPlatformVerified };

struct CoreConstructionResourceEstimate {
  std::size_t resident_bytes_per_rank;
  std::size_t temporary_bytes_per_rank;
  std::size_t communication_staging_bytes_per_rank;
  std::size_t output_bytes_per_rank;
  std::size_t safety_reserve_bytes_per_rank;
  std::size_t total_peak_bytes_per_rank;
};

struct CoreConstructionEstimateRequest {
  std::array<std::size_t, 2> core_shape;
  std::array<std::size_t, 2> process_grid;
  std::array<std::size_t, 2> tile_shape;
  std::size_t world_size;
  std::size_t chi_middle;
  std::size_t maximum_left_elements_per_rank;
  std::size_t maximum_right_elements_per_rank;
  std::size_t maximum_core_elements_per_rank;
  std::size_t per_rank_budget_bytes;
  std::vector<std::size_t> rank_order;
  std::vector<std::size_t> left_elements_per_rank;
  std::vector<std::size_t> right_elements_per_rank;
  std::vector<std::size_t> core_elements_per_rank;
};

struct CoreConstructionCapabilities {
  std::string backend_id;
  std::string provider_version;
  std::string build_manifest;
  std::string validation_manifest;
  CoreConstructionReadiness readiness;
  bool supports_block_cyclic_core;
  bool supports_exact_workspace_estimate;
};

/// Immutable binding of R, middle lambda, Matrix4, L and core layout.
class CoreConstructionPlan {
 public:
  CoreConstructionPlan(const CoreConstructionPlan &) = default;
  CoreConstructionPlan &operator=(const CoreConstructionPlan &) = default;
  CoreConstructionPlan(CoreConstructionPlan &&) = delete;
  CoreConstructionPlan &operator=(CoreConstructionPlan &&) = delete;

  const std::string &backend_id() const noexcept;
  const std::string &provider_version() const noexcept;
  const std::string &build_manifest() const noexcept;
  const std::string &validation_manifest() const noexcept;
  const std::string &process_group_id() const noexcept;
  std::uint64_t destination_layout_fingerprint() const noexcept;
  std::uint64_t left_plan_fingerprint() const noexcept;
  std::uint64_t right_plan_fingerprint() const noexcept;
  std::uint64_t middle_lambda_checksum() const noexcept;
  std::uint64_t gate_checksum() const noexcept;
  std::size_t chi_middle() const noexcept;
  std::array<std::size_t, 2> left_process_grid() const noexcept;
  std::array<std::size_t, 2> left_tile_shape() const noexcept;
  const std::vector<std::size_t> &left_rank_order() const noexcept;
  std::array<std::size_t, 2> right_process_grid() const noexcept;
  std::array<std::size_t, 2> right_tile_shape() const noexcept;
  const std::vector<std::size_t> &right_rank_order() const noexcept;
  std::array<std::size_t, 2> core_shape() const noexcept;
  std::array<std::size_t, 2> process_grid() const noexcept;
  std::array<std::size_t, 2> tile_shape() const noexcept;
  const std::vector<std::size_t> &rank_order() const noexcept;
  const std::vector<std::size_t> &core_elements_per_rank() const noexcept;
  std::size_t per_rank_budget_bytes() const noexcept;
  const CoreConstructionResourceEstimate &estimate() const noexcept;
  const std::vector<CoreConstructionResourceEstimate> &rank_estimates()
      const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  CoreConstructionPlan(
      CoreConstructionCapabilities capabilities,
      const FactorizationLayout &destination,
      const OrthogonalizationPlan &left,
      const OrthogonalizationPlan &right,
      std::uint64_t middle_lambda_checksum,
      std::uint64_t gate_checksum,
      std::size_t chi_middle,
      std::array<std::size_t, 2> core_shape,
      std::vector<std::size_t> core_elements_per_rank,
      std::size_t per_rank_budget_bytes,
      CoreConstructionResourceEstimate estimate,
      std::vector<CoreConstructionResourceEstimate> rank_estimates,
      std::uint64_t fingerprint);
  friend class DistributedCoreConstructionBackend;

  CoreConstructionCapabilities capabilities_;
  std::string process_group_id_;
  std::uint64_t destination_layout_fingerprint_;
  std::uint64_t left_plan_fingerprint_;
  std::uint64_t right_plan_fingerprint_;
  std::uint64_t middle_lambda_checksum_;
  std::uint64_t gate_checksum_;
  std::size_t chi_middle_;
  std::array<std::size_t, 2> left_process_grid_;
  std::array<std::size_t, 2> left_tile_shape_;
  std::vector<std::size_t> left_rank_order_;
  std::array<std::size_t, 2> right_process_grid_;
  std::array<std::size_t, 2> right_tile_shape_;
  std::vector<std::size_t> right_rank_order_;
  std::array<std::size_t, 2> core_shape_;
  std::array<std::size_t, 2> process_grid_;
  std::array<std::size_t, 2> tile_shape_;
  std::vector<std::size_t> rank_order_;
  std::vector<std::size_t> core_elements_per_rank_;
  std::size_t per_rank_budget_bytes_;
  CoreConstructionResourceEstimate estimate_;
  std::vector<CoreConstructionResourceEstimate> rank_estimates_;
  std::uint64_t fingerprint_;
};

/// Owning block-cyclic shard of the two-site core; never a whole core.
class DistributedCoreShard {
 public:
  DistributedCoreShard(DistributedCoreShard &&) noexcept = default;
  DistributedCoreShard &operator=(DistributedCoreShard &&) noexcept = default;
  DistributedCoreShard(const DistributedCoreShard &) = delete;
  DistributedCoreShard &operator=(const DistributedCoreShard &) = delete;

  const std::string &backend_id() const noexcept;
  std::uint64_t plan_fingerprint() const noexcept;
  std::size_t logical_rank() const noexcept;
  std::array<std::size_t, 2> global_shape() const noexcept;
  const std::vector<sam::Complex> &local_payload() const noexcept;
  /// Shares immutable ownership with a lifetime-sensitive factorization call.
  /// The vector storage is not copied.
  const std::shared_ptr<const std::vector<sam::Complex>> &
  shared_local_payload() const noexcept;
  std::uint64_t checksum() const noexcept;

 private:
  DistributedCoreShard(std::string backend_id,
                       std::uint64_t plan_fingerprint,
                       std::size_t logical_rank,
                       std::array<std::size_t, 2> global_shape,
                       std::vector<sam::Complex> local_payload,
                       std::uint64_t checksum);
  friend DistributedCoreShard BuildDistributedCoreShard(
      const CoreConstructionPlan &, std::size_t,
      std::vector<sam::Complex>);

  std::string backend_id_;
  std::uint64_t plan_fingerprint_;
  std::size_t logical_rank_;
  std::array<std::size_t, 2> global_shape_;
  std::shared_ptr<const std::vector<sam::Complex>> local_payload_;
  std::uint64_t checksum_;
};

using CoreConstructionEstimateFunction =
    std::function<CoreConstructionResourceEstimate(
        const CoreConstructionEstimateRequest &)>;
using CoreConstructionFunction = std::function<DistributedCoreShard(
    const DistributedTriangularFactor &, const std::vector<double> &,
    const sam::Matrix4 &, const DistributedTriangularFactor &,
    const CoreConstructionPlan &, std::size_t)>;
using CoreConstructionRankMemoryFunction =
    std::function<std::vector<CoreConstructionResourceEstimate>(
        const CoreConstructionEstimateRequest &)>;

struct CoreConstructionProviderFunctions {
  CoreConstructionEstimateFunction estimate;
  CoreConstructionFunction construct;
  CoreConstructionRankMemoryFunction rank_memory = {};
};

/// Common provider-neutral rank-local core-construction wrapper.
class DistributedCoreConstructionBackend {
 public:
  DistributedCoreConstructionBackend(
      DistributedCoreConstructionBackend &&) noexcept = default;
  DistributedCoreConstructionBackend &operator=(
      DistributedCoreConstructionBackend &&) noexcept = default;
  DistributedCoreConstructionBackend(
      const DistributedCoreConstructionBackend &) = delete;
  DistributedCoreConstructionBackend &operator=(
      const DistributedCoreConstructionBackend &) = delete;

  const CoreConstructionCapabilities &capabilities() const noexcept;
  CoreConstructionPlan Plan(
      const sam::resource::CrossBlockFactorizationShape &shape,
      const OrthogonalizationPlan &left,
      const OrthogonalizationPlan &right,
      const std::vector<double> &middle_lambda,
      const sam::Matrix4 &gate,
      const FactorizationLayout &destination,
      std::size_t per_rank_budget_bytes) const;
  DistributedCoreShard Construct(
      const DistributedTriangularFactor &left,
      const std::vector<double> &middle_lambda,
      const sam::Matrix4 &gate,
      const DistributedTriangularFactor &right,
      const CoreConstructionPlan &plan,
      std::size_t logical_rank) const;

 private:
  DistributedCoreConstructionBackend(
      CoreConstructionCapabilities capabilities,
      CoreConstructionProviderFunctions functions);
  friend DistributedCoreConstructionBackend
  BuildDistributedCoreConstructionBackend(
      CoreConstructionCapabilities, CoreConstructionProviderFunctions);

  CoreConstructionCapabilities capabilities_;
  CoreConstructionProviderFunctions functions_;
};

DistributedCoreShard BuildDistributedCoreShard(
    const CoreConstructionPlan &plan, std::size_t logical_rank,
    std::vector<sam::Complex> local_payload);

DistributedCoreConstructionBackend BuildDistributedCoreConstructionBackend(
    CoreConstructionCapabilities capabilities,
    CoreConstructionProviderFunctions functions);

DistributedCoreConstructionBackend
BuildInterfaceOnlyDistributedCoreConstructionBackend(
    std::string backend_id, std::string provider_version,
    std::string build_manifest);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_CORE_CONSTRUCTION_H_

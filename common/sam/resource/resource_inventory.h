#ifndef SAM_RESOURCE_RESOURCE_INVENTORY_H_
#define SAM_RESOURCE_RESOURCE_INVENTORY_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sam::resource {

/// Hard defensive limit on physical nodes accepted before canonical sorting.
///
/// Inputs above this limit fail with sam::local::ResourceLimit; this is not a
/// discovered machine capacity or a tunable planner recommendation.
inline constexpr std::size_t kMaxResourceNodes = 1'000'000;

/// Hard defensive limit on rank allocations accepted before canonical sorting.
///
/// Inputs above this limit fail with sam::local::ResourceLimit.
inline constexpr std::size_t kMaxExclusiveRanks = 1'000'000;

/// Hard defensive limit on CPU identifiers accepted per node or rank.
///
/// Inputs above this limit fail with sam::local::ResourceLimit before sorting.
inline constexpr std::size_t kMaxCpuIdsPerNode = 1'000'000;

/// Provenance of node-capacity facts.
enum class ResourceFactSource {
  /// Facts observed from the running machine.
  kObserved,
  /// Facts read from a versioned machine profile.
  kVersionedProfile,
  /// Deliberately conservative fallback facts.
  kConservativeDefault,
};

/// Raw capacity facts for one physical node.
struct NodeResourceCapacityInput {
  /// Opaque node identifier.
  std::string node_id;
  /// Physical CPU identifiers available on this node.
  std::vector<std::size_t> physical_cpu_ids;
  /// Node HBM capacity in bytes; zero means HBM is unavailable.
  std::size_t hbm_bytes;
  /// Node DDR capacity in bytes; must be positive.
  std::size_t ddr_bytes;
};

/// Immutable, canonicalized node-capacity inventory.
class ResourceInventory {
 public:
  ResourceInventory(const ResourceInventory &) = default;
  ResourceInventory &operator=(const ResourceInventory &) = default;
  ResourceInventory(ResourceInventory &&) = delete;
  ResourceInventory &operator=(ResourceInventory &&) = delete;

  /// Returns the non-empty inventory version.
  const std::string &version() const noexcept;
  /// Returns the validated fact provenance.
  ResourceFactSource source() const noexcept;
  /// Returns the deterministic FNV-1a fingerprint of canonical inventory bytes.
  std::uint64_t fingerprint() const noexcept;
  /// Returns nodes sorted by opaque node identifier.
  const std::vector<NodeResourceCapacityInput> &nodes() const noexcept;
  /// Returns the number of canonical nodes.
  std::size_t node_count() const noexcept;

 private:
  ResourceInventory(std::string version, ResourceFactSource source,
                    std::uint64_t fingerprint,
                    std::vector<NodeResourceCapacityInput> nodes);
  friend ResourceInventory BuildResourceInventory(
      std::string, ResourceFactSource,
      std::vector<NodeResourceCapacityInput>);

  std::string version_;
  ResourceFactSource source_;
  std::uint64_t fingerprint_;
  std::vector<NodeResourceCapacityInput> nodes_;
};

/// Validates, canonicalizes, and fingerprints node-capacity facts.
///
/// @throws sam::local::LocalInputError for invalid facts.
/// @throws sam::local::ResourceLimit for defensive capacity-limit violations.
ResourceInventory BuildResourceInventory(
    std::string version, ResourceFactSource source,
    std::vector<NodeResourceCapacityInput> nodes);

/// Raw scheduler-granted exclusive resources for one world rank.
struct ExclusiveRankAllocationInput {
  /// Contiguous world-rank identifier.
  std::size_t world_rank;
  /// Opaque identifier of the rank's owning node.
  std::string node_id;
  /// Opaque NUMA-domain identifier within the node.
  std::size_t numa_id;
  /// Physical CPUs exclusively granted to this rank.
  std::vector<std::size_t> exclusive_cpu_ids;
  /// HBM quota in bytes; zero means HBM is disabled for this rank.
  std::size_t hbm_quota_bytes;
  /// Positive DDR quota in bytes.
  std::size_t ddr_quota_bytes;
};

/// Immutable, canonicalized scheduler-granted rank quota.
class ExclusiveRankQuota {
 public:
  ExclusiveRankQuota(const ExclusiveRankQuota &) = default;
  ExclusiveRankQuota &operator=(const ExclusiveRankQuota &) = default;
  ExclusiveRankQuota(ExclusiveRankQuota &&) = delete;
  ExclusiveRankQuota &operator=(ExclusiveRankQuota &&) = delete;

  /// Returns the non-empty allocation version.
  const std::string &allocation_version() const noexcept;
  /// Returns the source inventory version bound at construction.
  const std::string &inventory_version() const noexcept;
  /// Returns the source inventory fingerprint bound at construction.
  std::uint64_t inventory_fingerprint() const noexcept;
  /// Returns allocations sorted by world rank.
  const std::vector<ExclusiveRankAllocationInput> &allocations() const noexcept;
  /// Returns the number of exclusive rank allocations.
  std::size_t rank_count() const noexcept;

 private:
  ExclusiveRankQuota(
      std::string allocation_version, std::string inventory_version,
      std::uint64_t inventory_fingerprint,
      std::vector<ExclusiveRankAllocationInput> allocations);
  friend ExclusiveRankQuota BuildExclusiveRankQuota(
      const ResourceInventory &, std::string,
      std::vector<ExclusiveRankAllocationInput>);

  std::string allocation_version_;
  std::string inventory_version_;
  std::uint64_t inventory_fingerprint_;
  std::vector<ExclusiveRankAllocationInput> allocations_;
};

/// Validates and canonicalizes scheduler-granted exclusive rank quotas.
///
/// @throws sam::local::LocalInputError for invalid allocations.
/// @throws sam::local::ResourceLimit for checked-sum or capacity-limit overflow.
ExclusiveRankQuota BuildExclusiveRankQuota(
    const ResourceInventory &inventory, std::string allocation_version,
    std::vector<ExclusiveRankAllocationInput> allocations);

/// Optional exact rank-count expectation for one node.
struct NodeRankExpectation {
  /// Opaque node identifier.
  std::string node_id;
  /// Expected positive number of exclusive ranks on this node.
  std::size_t ranks;
};

/// User-supplied conservative limits and exact topology assertions.
struct ResourceCaps {
  /// Optional exact number of inventory nodes.
  std::optional<std::size_t> expected_nodes;
  /// Optional exact number of exclusive world ranks.
  std::optional<std::size_t> expected_world_ranks;
  /// Optional exact, complete rank distribution over inventory nodes.
  std::vector<NodeRankExpectation> expected_ranks_by_node;
  /// Optional positive upper bound on active ranks.
  std::optional<std::size_t> max_active_ranks;
  /// Optional positive compute-thread upper bound per rank.
  std::optional<std::size_t> max_compute_threads_per_rank;
  /// Optional positive BLAS-thread upper bound per rank.
  std::optional<std::size_t> max_blas_threads;
  /// Cores reserved per rank for communication progress.
  std::size_t progress_threads;
  /// Optional HBM quota cap; zero disables HBM.
  std::optional<std::size_t> hbm_bytes_per_rank;
  /// Optional positive DDR quota cap.
  std::optional<std::size_t> ddr_bytes_per_rank;
  /// Optional positive two-dimensional process-grid override.
  std::optional<std::array<std::size_t, 2>> process_grid;
};

/// Immutable conservative scalar quota for model-feasibility planning.
///
/// This value does not select physical ranks, certify a backend mapping, or
/// prove MPI/distributed execution is possible. Later stages must match it to
/// an exact certified mapping before treating a candidate as executable.
class ResourceEnvelope {
 public:
  ResourceEnvelope(const ResourceEnvelope &) = default;
  ResourceEnvelope &operator=(const ResourceEnvelope &) = default;
  ResourceEnvelope(ResourceEnvelope &&) = delete;
  ResourceEnvelope &operator=(ResourceEnvelope &&) = delete;

  /// Returns the inventory version used during resolution.
  const std::string &inventory_version() const noexcept;
  /// Returns the inventory fingerprint used during resolution.
  std::uint64_t inventory_fingerprint() const noexcept;
  /// Returns the exclusive-allocation version used during resolution.
  const std::string &allocation_version() const noexcept;
  /// Returns the maximum number of usable active ranks.
  std::size_t active_rank_cap() const noexcept;
  /// Returns the minimum exclusive physical-core count over ranks.
  std::size_t exclusive_physical_cores_per_rank() const noexcept;
  /// Returns the conservative compute-thread cap per rank.
  std::size_t compute_thread_cap() const noexcept;
  /// Returns the conservative BLAS-thread cap per rank.
  std::size_t blas_thread_cap() const noexcept;
  /// Returns the per-rank progress-thread reservation.
  std::size_t progress_threads() const noexcept;
  /// Returns the conservative HBM bytes available per rank.
  std::size_t hbm_bytes_per_rank() const noexcept;
  /// Returns the conservative DDR bytes available per rank.
  std::size_t ddr_bytes_per_rank() const noexcept;
  /// Returns the optional exact process-grid override.
  std::optional<std::array<std::size_t, 2>> process_grid() const noexcept;

 private:
  ResourceEnvelope(
      std::string inventory_version, std::uint64_t inventory_fingerprint,
      std::string allocation_version, std::size_t active_rank_cap,
      std::size_t exclusive_physical_cores_per_rank,
      std::size_t compute_thread_cap, std::size_t blas_thread_cap,
      std::size_t progress_threads, std::size_t hbm_bytes_per_rank,
      std::size_t ddr_bytes_per_rank,
      std::optional<std::array<std::size_t, 2>> process_grid);
  friend ResourceEnvelope ResolveResourceEnvelope(
      const ResourceInventory &, const ExclusiveRankQuota &,
      const ResourceCaps &);

  std::string inventory_version_;
  std::uint64_t inventory_fingerprint_;
  std::string allocation_version_;
  std::size_t active_rank_cap_;
  std::size_t exclusive_physical_cores_per_rank_;
  std::size_t compute_thread_cap_;
  std::size_t blas_thread_cap_;
  std::size_t progress_threads_;
  std::size_t hbm_bytes_per_rank_;
  std::size_t ddr_bytes_per_rank_;
  std::optional<std::array<std::size_t, 2>> process_grid_;
};

/// Resolves exact assertions and shrinking caps into a model-feasible quota.
///
/// The result is a conservative planning bound, not an execution certificate.
///
/// @throws sam::local::LocalInputError for invalid caps, expectations, or
/// inventory/quota binding.
/// @throws sam::local::ResourceLimit for checked-product overflow.
ResourceEnvelope ResolveResourceEnvelope(
    const ResourceInventory &inventory,
    const ExclusiveRankQuota &exclusive_quota,
    const ResourceCaps &caps);

/// Returns a deterministic, locale-independent inventory description.
std::string DescribeResourceInventory(const ResourceInventory &inventory);

/// Returns a deterministic, locale-independent exclusive-quota description.
std::string DescribeExclusiveRankQuota(const ExclusiveRankQuota &quota);

}  // namespace sam::resource

#endif  // SAM_RESOURCE_RESOURCE_INVENTORY_H_

#ifndef SAM_PLATFORM_GENERIC_MPI_RUNTIME_PROFILE_H_
#define SAM_PLATFORM_GENERIC_MPI_RUNTIME_PROFILE_H_

#include "distributed/process_group_placement.h"
#include "platform/generic_mpi_hardware_identity.h"
#include "platform/thread_budget_selector.h"
#include "platform/thread_qualification_catalog.h"

#include <mpi.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sam::platform {

/// Caller-owned portable facts used to construct one rank-local profile.
struct GenericMpiRuntimeProfileInput final {
  std::size_t world_rank;
  std::size_t world_size;
  std::size_t shared_memory_local_rank_count;
  std::size_t process_group_logical_rank;
  std::vector<std::size_t> world_ranks_by_logical_rank;
  std::optional<std::vector<std::size_t>> allowed_cpu_ids;
  bool local_affinity_disjoint;
  std::size_t per_rank_memory_budget_bytes;
  std::optional<std::size_t> requested_worker_limit;
  std::string provider_identity;
  std::string validation_manifest_identity;
  std::string hardware_identity = "unknown";
};

/// User/product inputs required by portable runtime discovery.
struct GenericMpiRuntimeProfileOptions final {
  std::size_t per_rank_memory_budget_bytes;
  std::optional<std::size_t> requested_worker_limit;
  std::string provider_identity;
  std::string validation_manifest_identity;
};

/// One rank's complete CPU-thread authority.
///
/// MPI is owned by the caller thread and is not counted as a worker.  The
/// The selected BLAS count is job-wide; MPI progress remains on the caller
/// thread and no independent progress thread is created.
struct RankThreadBudget final {
  std::size_t affinity_cpu_count;
  std::size_t blas_threads;
  std::size_t panel_compute_workers;
  std::size_t fully_local_workers;
  std::size_t progress_threads;
  bool local_affinity_disjoint;
  std::uint64_t fingerprint;
};

/// Exact environment key for one offline-qualified thread record.
struct PrequalifiedThreadBudgetKey final {
  std::string provider_identity;
  std::string validation_manifest_identity;
  std::string hardware_identity;
  std::size_t shared_memory_local_rank_count;
  std::size_t affinity_cpu_count;
  std::array<std::size_t, 2> process_grid;
  ThreadKernelClass kernel_class;
};

/// One immutable, externally qualified thread choice.
struct PrequalifiedThreadBudgetRecord final {
  PrequalifiedThreadBudgetKey key;
  std::size_t blas_threads;
  std::size_t panel_compute_workers;
  std::size_t fully_local_workers;
  std::size_t progress_threads;
  std::uint64_t qualification_fingerprint;
};

/// Selected common budget plus complete job-wide decision provenance.
struct RankThreadBudgetSelection final {
  RankThreadBudget budget{};
  ThreadSelectionMode requested_mode = ThreadSelectionMode::kAuto;
  ThreadSelectionStatus status =
      ThreadSelectionStatus::kSafeAffinityFallback;
  std::string selection_identity;
  std::string reason;
  std::optional<std::string> catalog_sha256;
  std::optional<std::size_t> manual_threads;
  std::optional<std::size_t> fallback_threads;
};

/// Resolves the conservative worker budget from caller-owned affinity facts.
/// Unknown, overlapping, or single-CPU affinity disables explicit workers.
RankThreadBudget ResolveRankThreadBudget(
    const GenericMpiRuntimeProfileInput &input,
    bool local_affinity_disjoint) noexcept;

/// Returns true only when every local rank reports a nonempty, sorted, unique
/// CPU mask and the masks do not intersect.
bool LocalAffinityMasksAreDisjoint(
    const std::vector<std::vector<std::size_t>> &masks) noexcept;

/// Immutable rank-local runtime facts; it contains no hardware-brand policy.
class GenericMpiRuntimeProfile final {
 public:
  std::size_t world_rank() const noexcept;
  std::size_t world_size() const noexcept;
  std::size_t shared_memory_local_rank_count() const noexcept;
  std::size_t process_group_logical_rank() const noexcept;
  const std::vector<std::size_t> &world_ranks_by_logical_rank() const noexcept;
  const std::optional<std::vector<std::size_t>> &allowed_cpu_ids()
      const noexcept;
  std::size_t per_rank_memory_budget_bytes() const noexcept;
  std::size_t worker_limit() const noexcept;
  const RankThreadBudget &thread_budget() const noexcept;
  const std::string &provider_identity() const noexcept;
  const std::string &validation_manifest_identity() const noexcept;
  const std::string &hardware_identity() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  GenericMpiRuntimeProfile(GenericMpiRuntimeProfileInput input,
                           std::size_t worker_limit,
                           RankThreadBudget thread_budget,
                           std::uint64_t fingerprint);
  friend GenericMpiRuntimeProfile BuildGenericMpiRuntimeProfile(
      GenericMpiRuntimeProfileInput);

  GenericMpiRuntimeProfileInput input_;
  std::size_t worker_limit_;
  RankThreadBudget thread_budget_;
  std::uint64_t fingerprint_;
};

/// Validates and owns portable facts without consulting the environment.
GenericMpiRuntimeProfile BuildGenericMpiRuntimeProfile(
    GenericMpiRuntimeProfileInput input);

/// Discovers only MPI rank/shared-domain and Linux/WSL affinity facts.
///
/// The borrowed communicator remains caller-owned. MPI operations and the
/// derived shared communicator lifetime are completed before any profile
/// storage is allocated.
GenericMpiRuntimeProfile DiscoverGenericMpiRuntimeProfile(
    MPI_Comm world,
    const sam::distributed::ProcessGroupPlacement &placement,
    GenericMpiRuntimeProfileOptions options);

/// Uses only exact offline qualification matches; otherwise returns the
/// profile's existing affinity-safe fallback without benchmarking.
RankThreadBudgetSelection ResolvePrequalifiedRankThreadBudget(
    const GenericMpiRuntimeProfile &profile,
    std::array<std::size_t, 2> process_grid,
    const std::vector<ThreadKernelClass> &required_kernels,
    const std::vector<PrequalifiedThreadBudgetRecord> &catalog);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_GENERIC_MPI_RUNTIME_PROFILE_H_

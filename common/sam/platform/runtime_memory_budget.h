#ifndef SAM_PLATFORM_RUNTIME_MEMORY_BUDGET_H_
#define SAM_PLATFORM_RUNTIME_MEMORY_BUDGET_H_

#include <mpi.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>

namespace sam::platform {

constexpr std::uint32_t kRuntimeMemorySchedulerSource = 1U << 0U;
constexpr std::uint32_t kRuntimeMemoryCgroupSource = 1U << 1U;
constexpr std::uint32_t kRuntimeMemoryAvailableSource = 1U << 2U;

/// Finite node-memory facts discovered without applying a user cap.
struct RuntimeMemoryFacts final {
  std::optional<std::size_t> scheduler_limit_bytes;
  std::optional<std::size_t> cgroup_limit_bytes;
  std::optional<std::size_t> mem_available_bytes;
};

/// One collectively safe per-rank budget and its exact derivation.
struct ResolvedRuntimeMemoryBudget final {
  std::size_t node_limit_bytes;
  std::size_t reserved_bytes;
  std::size_t local_rank_count;
  std::size_t automatic_bytes_per_rank;
  std::optional<std::size_t> requested_cap_bytes_per_rank;
  std::size_t resolved_bytes_per_rank;
  std::uint32_t source_mask;
  std::uint64_t fingerprint;
};

/// Donau plans reserve five percent; other backends retain their legacy policy.
enum class RuntimeMemoryReservePolicy { kTenPercent, kFivePercent };

/// Resolves one node budget from already-authenticated finite facts.
ResolvedRuntimeMemoryBudget ResolveRuntimeMemoryBudget(
    const RuntimeMemoryFacts &facts, std::size_t local_rank_count,
    std::optional<std::size_t> requested_cap_bytes_per_rank,
    RuntimeMemoryReservePolicy reserve_policy = RuntimeMemoryReservePolicy::kTenPercent);

/// Parses the supported Slurm memory variables. Values are in MiB.
std::optional<std::size_t> ParseSchedulerMemoryLimit(
    const std::map<std::string, std::string> &environment);

/// Parses a cgroup v1/v2 byte limit; `max` and unlimited sentinels are absent.
std::optional<std::size_t> ParseCgroupMemoryLimit(const std::string &text);

/// Parses Linux `/proc/meminfo` and returns `MemAvailable` in bytes.
std::optional<std::size_t> ParseMemAvailable(const std::string &text);

/// Discovers supported scheduler, cgroup, and Linux available-memory facts.
RuntimeMemoryFacts DiscoverRuntimeMemoryFacts();

/// Collectively resolves injected node facts; used by deterministic MPI tests.
ResolvedRuntimeMemoryBudget ResolveCollectiveRuntimeMemoryBudgetFromFacts(
    MPI_Comm world, const RuntimeMemoryFacts &local_facts,
    std::optional<std::size_t> requested_cap_bytes_per_rank,
    RuntimeMemoryReservePolicy reserve_policy = RuntimeMemoryReservePolicy::kTenPercent);

/// Production collective discovery and resolution entrypoint.
ResolvedRuntimeMemoryBudget ResolveCollectiveRuntimeMemoryBudget(
    MPI_Comm world,
    std::optional<std::size_t> requested_cap_bytes_per_rank,
    RuntimeMemoryReservePolicy reserve_policy = RuntimeMemoryReservePolicy::kTenPercent);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_RUNTIME_MEMORY_BUDGET_H_

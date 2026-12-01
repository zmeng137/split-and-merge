#ifndef SAM_PLATFORM_DONAU_RESOURCE_FACTS_H_
#define SAM_PLATFORM_DONAU_RESOURCE_FACTS_H_

#include "platform/donau_memory_source.h"

#include <mpi.h>

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace sam::platform {

/// Pure Linux memory facts.  A meminfo sample is carried only to make its
/// exclusion explicit: Donau resource evidence never treats it as a limit.
struct DonauMemoryProbeInput final {
  std::optional<std::string> cgroup_v2_limit_text;
  std::optional<std::string> cgroup_v1_limit_text;
  std::optional<std::size_t> scheduler_allocation_limit_bytes;
  std::optional<std::string> meminfo_text;
};

/// One finite, reproducible per-rank memory budget for a Donau allocation.
struct DonauMemoryEvidence final {
  std::string source;
  std::size_t node_limit_bytes;
  std::size_t reserved_bytes;
  std::size_t local_rank_count;
  std::size_t budget_bytes;
  std::string normalized_evidence_sha256;
};

/// Computes the single canonical digest over every raw Donau memory field.
/// The claimed digest itself is excluded from the payload.
std::string ComputeDonauMemoryEvidenceFingerprint(
    const DonauMemoryEvidence &evidence);

/// Validates the raw memory shape and requires its claimed digest to match the
/// canonical fingerprint.
void ValidateDonauMemoryEvidence(const DonauMemoryEvidence &evidence);

/// Resource facts attached to one rank without selecting any worker threads.
struct DonauRankResourceFacts final {
  std::size_t world_rank;
  std::string node_id;
  std::size_t numa_id;
  std::vector<std::size_t> allowed_cpu_ids;
  DonauMemoryEvidence memory;
};

/// Resolves only finite cgroup v1/v2 or caller-supplied allocation limits.
/// MemAvailable is deliberately not a source of formal Donau evidence.
DonauMemoryEvidence ResolveDonauMemoryEvidence(
    const DonauMemoryProbeInput &input, std::size_t local_rank_count,
    std::optional<std::size_t> requested_cap_bytes_per_rank);

/// Requires every distinct allowed CPU to have one identical NUMA id.
std::size_t ResolveSingleNumaId(
    const std::vector<std::size_t> &allowed_cpu_ids,
    const std::map<std::size_t, std::size_t> &numa_by_cpu);

/// Nonthrowing per-rank diagnostics; never performs collectives.
using DonauDiscoveryProgress = void (*)(const char* state, const char* phase) noexcept;

/// Discovers local Linux allocation facts.  The scheduler limit is an explicit
/// caller fact; no Donau-specific environment variables are interpreted.
DonauRankResourceFacts DiscoverDonauRankResourceFacts(
    MPI_Comm world,
    std::optional<std::size_t> scheduler_allocation_limit_bytes,
    std::optional<std::size_t> requested_cap_bytes_per_rank,
    DonauDiscoveryProgress progress = nullptr);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_DONAU_RESOURCE_FACTS_H_

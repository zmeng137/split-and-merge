#include "benchmark/profiled_external_call.h"
#include "platform/donau_resource_facts.h"

#include "contracts/sha256.h"
#include "local/local_errors.h"
#include "platform/runtime_memory_budget.h"
#include "platform/rank_cpu_reservation.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <exception>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string_view>
#include <system_error>
#include <utility>

#if defined(__linux__)
#include <sched.h>
#endif

namespace sam::platform {
namespace {

// Every rank agrees local failures before the next collective phase. The
// callback cannot throw or introduce MPI calls. No timer governs acceptance.
template<class F>
void DiscoveryPhase(MPI_Comm world, DonauDiscoveryProgress progress,
                    const char* phase, F body) {
  if(progress)progress("begin",phase);
  std::exception_ptr failure;
  try { body(); } catch(...) { failure=std::current_exception(); }
  if(progress)progress(failure?"failed":"end",phase);
  if(progress)progress("begin","discovery failure agreement");
  int local=failure?1:0,any=0;
  const int status=sam::benchmark::InvokeActiveSamMpiCall(
      sam::benchmark::NativeMpiOperation::kAllreduce,
      sam::benchmark::ProfileSourceSite::kDonauResourceFacts,
      [&]() noexcept {return MPI_Allreduce(&local,&any,1,MPI_INT,MPI_MAX,world);});
  if(progress)progress(status==MPI_SUCCESS?"end":"failed","discovery failure agreement");
  if(status!=MPI_SUCCESS)throw sam::local::InternalFault("Donau discovery failure agreement failed");
  if(any) {
    if(failure)std::rethrow_exception(failure);
    throw sam::local::InternalFault("another rank rejected Donau discovery phase");
  }
}

struct MemoryCandidate final {
  const char *source;
  std::size_t limit_bytes;
  unsigned int precedence;
};

enum class CgroupLimitKind { kFinite, kKnownUnlimited, kInvalid };

struct CgroupLimitClassification final {
  CgroupLimitKind kind;
  std::size_t finite_limit_bytes;
};

constexpr std::uint64_t kCgroupUnlimitedFloor = UINT64_C(1) << 60U;

std::string_view Trim(std::string_view value) noexcept {
  while (!value.empty() &&
         (value.front() == ' ' || value.front() == '\t' ||
          value.front() == '\r' || value.front() == '\n')) {
    value.remove_prefix(1);
  }
  while (!value.empty() &&
         (value.back() == ' ' || value.back() == '\t' ||
          value.back() == '\r' || value.back() == '\n')) {
    value.remove_suffix(1);
  }
  return value;
}

CgroupLimitClassification ClassifyDonauCgroupLimit(
    const std::string &text) noexcept {
  const std::string_view trimmed = Trim(text);
  if (trimmed == "max") {
    return {CgroupLimitKind::kKnownUnlimited, 0};
  }
  std::uint64_t value = 0;
  const auto result = std::from_chars(
      trimmed.data(), trimmed.data() + trimmed.size(), value);
  if (trimmed.empty() || result.ec != std::errc{} ||
      result.ptr != trimmed.data() + trimmed.size() || value == 0) {
    return {CgroupLimitKind::kInvalid, 0};
  }
  if (value >= kCgroupUnlimitedFloor) {
    return {CgroupLimitKind::kKnownUnlimited, 0};
  }
  if (value > std::numeric_limits<std::size_t>::max()) {
    return {CgroupLimitKind::kInvalid, 0};
  }
  return {CgroupLimitKind::kFinite, static_cast<std::size_t>(value)};
}

std::optional<std::string> ReadTextFile(const std::filesystem::path &path) {
  std::ifstream input(path);
  if (!input) return std::nullopt;
  std::ostringstream text;
  text << input.rdbuf();
  if (!input.good() && !input.eof()) return std::nullopt;
  return text.str();
}

std::optional<std::size_t> ParseUnsigned(std::string_view text) noexcept {
  if (text.empty()) return std::nullopt;
  std::size_t value = 0;
  const auto result = std::from_chars(text.data(), text.data() + text.size(),
                                      value);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) {
    return std::nullopt;
  }
  return value;
}

void RequireMpi(const int status, const char *message) {
  if (status != MPI_SUCCESS) throw sam::local::InternalFault(message);
}

std::string CanonicalEvidenceJson(const DonauMemoryEvidence &evidence) {
  return std::string{"{\"source\":\""} + evidence.source +
         "\",\"node_limit_bytes\":" +
         std::to_string(evidence.node_limit_bytes) + "\",\"reserved_bytes\":" +
         std::to_string(evidence.reserved_bytes) + "\",\"local_rank_count\":" +
         std::to_string(evidence.local_rank_count) + "\",\"budget_bytes\":" +
         std::to_string(evidence.budget_bytes) + '}';
}

bool IsLowerSha256(const std::string &value) noexcept {
  if (value.size() != 64U) return false;
  return std::all_of(value.begin(), value.end(), [](const unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
  });
}

void ValidateMemoryEvidenceShape(const DonauMemoryEvidence &evidence) {
  const bool known_source = IsCanonicalDonauMemorySource(evidence.source);
  const bool arithmetic_valid =
      evidence.node_limit_bytes > evidence.reserved_bytes &&
      evidence.local_rank_count != 0 && evidence.budget_bytes != 0 &&
      evidence.budget_bytes <=
          (evidence.node_limit_bytes - evidence.reserved_bytes) /
              evidence.local_rank_count;
  if (!known_source || !arithmetic_valid) {
    throw sam::local::LocalInputError(
        "Donau memory evidence shape is invalid");
  }
}

std::optional<std::vector<std::size_t>> DiscoverAllowedCpuIds() {
  return DiscoverRankCpuReservation();
}

std::optional<std::size_t> DiscoverCpuNumaId(const std::size_t cpu) {
#if defined(__linux__)
  const std::filesystem::path cpu_path =
      std::filesystem::path("/sys/devices/system/cpu") /
      ("cpu" + std::to_string(cpu));
  std::error_code error;
  std::filesystem::directory_iterator entries(cpu_path, error);
  if (error) return std::nullopt;
  std::optional<std::size_t> numa_id;
  for (; entries != std::filesystem::directory_iterator();
       entries.increment(error)) {
    if (error) return std::nullopt;
    const auto &entry = *entries;
    const std::string name = entry.path().filename().string();
    if (name.rfind("node", 0) != 0) continue;
    const auto parsed = ParseUnsigned(std::string_view(name).substr(4));
    if (!parsed.has_value()) return std::nullopt;
    if (numa_id.has_value() && *numa_id != *parsed) return std::nullopt;
    numa_id = *parsed;
  }
  return numa_id;
#else
  static_cast<void>(cpu);
  return std::nullopt;
#endif
}

}  // namespace

std::string ComputeDonauMemoryEvidenceFingerprint(
    const DonauMemoryEvidence &evidence) {
  ValidateMemoryEvidenceShape(evidence);
  const std::string canonical = CanonicalEvidenceJson(evidence);
  return Sha256Hex(ComputeSha256(
      reinterpret_cast<const std::uint8_t *>(canonical.data()),
      canonical.size()));
}

void ValidateDonauMemoryEvidence(const DonauMemoryEvidence &evidence) {
  if (!IsLowerSha256(evidence.normalized_evidence_sha256) ||
      evidence.normalized_evidence_sha256 !=
          ComputeDonauMemoryEvidenceFingerprint(evidence)) {
    throw sam::local::LocalInputError(
        "Donau memory evidence fingerprint is detached");
  }
}

DonauMemoryEvidence ResolveDonauMemoryEvidence(
    const DonauMemoryProbeInput &input, const std::size_t local_rank_count,
    const std::optional<std::size_t> requested_cap_bytes_per_rank) {
  if (input.scheduler_allocation_limit_bytes.has_value() &&
      *input.scheduler_allocation_limit_bytes == 0) {
    throw sam::local::LocalInputError(
        "Donau scheduler allocation limit must be positive when present");
  }

  std::vector<MemoryCandidate> candidates;
  if (input.cgroup_v2_limit_text.has_value()) {
    const auto cgroup = ClassifyDonauCgroupLimit(*input.cgroup_v2_limit_text);
    if (cgroup.kind == CgroupLimitKind::kInvalid) {
      throw sam::local::LocalInputError("Donau cgroup-v2 limit is invalid");
    }
    if (cgroup.kind == CgroupLimitKind::kFinite) {
      candidates.push_back(
          {kDonauCgroupV2MemorySource.data(), cgroup.finite_limit_bytes, 0});
    }
  }
  if (input.cgroup_v1_limit_text.has_value()) {
    const auto cgroup = ClassifyDonauCgroupLimit(*input.cgroup_v1_limit_text);
    if (cgroup.kind == CgroupLimitKind::kInvalid) {
      throw sam::local::LocalInputError("Donau cgroup-v1 limit is invalid");
    }
    if (cgroup.kind == CgroupLimitKind::kFinite) {
      candidates.push_back(
          {kDonauCgroupV1MemorySource.data(), cgroup.finite_limit_bytes, 1});
    }
  }
  if (input.scheduler_allocation_limit_bytes.has_value()) {
    candidates.push_back({kDonauSchedulerMemorySource.data(),
                           *input.scheduler_allocation_limit_bytes, 2});
  }
  if (candidates.empty()) {
    throw sam::local::ResourceLimit(
        "Donau allocation has no finite cgroup or scheduler memory limit");
  }

  const auto winner = std::min_element(
      candidates.begin(), candidates.end(),
      [](const MemoryCandidate &left, const MemoryCandidate &right) {
        return left.limit_bytes != right.limit_bytes
                   ? left.limit_bytes < right.limit_bytes
                   : left.precedence < right.precedence;
      });
  std::optional<std::size_t> cgroup_limit;
  for (const auto &candidate : candidates) {
    if (candidate.precedence < 2 &&
        (!cgroup_limit.has_value() || candidate.limit_bytes < *cgroup_limit)) {
      cgroup_limit = candidate.limit_bytes;
    }
  }
  RuntimeMemoryFacts facts;
  facts.scheduler_limit_bytes = input.scheduler_allocation_limit_bytes;
  facts.cgroup_limit_bytes = cgroup_limit;
  facts.mem_available_bytes = std::nullopt;
  const auto resolved = ResolveRuntimeMemoryBudget(
      facts, local_rank_count, requested_cap_bytes_per_rank,
      RuntimeMemoryReservePolicy::kFivePercent);
  DonauMemoryEvidence evidence{winner->source,
                               resolved.node_limit_bytes,
                               resolved.reserved_bytes,
                               resolved.local_rank_count,
                               resolved.resolved_bytes_per_rank,
                               {}};
  evidence.normalized_evidence_sha256 =
      ComputeDonauMemoryEvidenceFingerprint(evidence);
  return evidence;
}

std::size_t ResolveSingleNumaId(
    const std::vector<std::size_t> &allowed_cpu_ids,
    const std::map<std::size_t, std::size_t> &numa_by_cpu) {
  if (allowed_cpu_ids.empty()) {
    throw sam::local::LocalInputError("Donau affinity mask is empty");
  }
  std::set<std::size_t> unique_cpus;
  std::optional<std::size_t> numa_id;
  for (const std::size_t cpu : allowed_cpu_ids) {
    if (!unique_cpus.insert(cpu).second) {
      throw sam::local::LocalInputError("Donau affinity mask contains a duplicate CPU");
    }
    const auto found = numa_by_cpu.find(cpu);
    if (found == numa_by_cpu.end()) {
      throw sam::local::LocalInputError("Donau CPU has no NUMA membership");
    }
    if (numa_id.has_value() && *numa_id != found->second) {
      throw sam::local::LocalInputError(
          "Donau rank affinity spans multiple NUMA nodes");
    }
    numa_id = found->second;
  }
  return *numa_id;
}

DonauRankResourceFacts DiscoverDonauRankResourceFacts(
    const MPI_Comm world,
    const std::optional<std::size_t> scheduler_allocation_limit_bytes,
    const std::optional<std::size_t> requested_cap_bytes_per_rank,
    DonauDiscoveryProgress progress) {
  if (world == MPI_COMM_NULL) {
    throw sam::local::LocalInputError(
        "Donau resource discovery requires an MPI communicator");
  }
  int world_rank = -1;
  char processor_name[MPI_MAX_PROCESSOR_NAME]{};
  int processor_name_length = 0;
  DiscoveryPhase(world,progress,"discovery local identity",[&]{
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
          sam::benchmark::NativeMpiOperation::kCommRank,
          sam::benchmark::ProfileSourceSite::kDonauResourceFacts,
          [&]() noexcept { return MPI_Comm_rank(world, &world_rank); }),
               "MPI_Comm_rank(Donau resource facts) failed");
    if (world_rank < 0) {
      throw sam::local::InternalFault("Donau MPI world rank is invalid");
    }

    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
          sam::benchmark::NativeMpiOperation::kGetProcessorName,
          sam::benchmark::ProfileSourceSite::kDonauResourceFacts,
          [&]() noexcept { return MPI_Get_processor_name(processor_name, &processor_name_length); }),
               "MPI_Get_processor_name(Donau resource facts) failed");
    if (processor_name_length <= 0 ||
        processor_name_length > MPI_MAX_PROCESSOR_NAME) {
      throw sam::local::InternalFault("Donau MPI processor name is invalid");
    }

  });
  MPI_Comm shared = MPI_COMM_NULL;
  DiscoveryPhase(world,progress,"discovery shared split",[&]{
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
          sam::benchmark::NativeMpiOperation::kCommSplitType,
          sam::benchmark::ProfileSourceSite::kDonauResourceFacts,
          [&]() noexcept { return MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, world_rank,
                                   MPI_INFO_NULL, &shared); }),
               "MPI_Comm_split_type(Donau resource facts) failed");
  });
  int local_rank_count = 0;
  DiscoveryPhase(world,progress,"discovery shared size",[&]{
    const int size_status = sam::benchmark::InvokeActiveSamMpiCall(
          sam::benchmark::NativeMpiOperation::kCommSize,
          sam::benchmark::ProfileSourceSite::kDonauResourceFacts,
          [&]() noexcept { return MPI_Comm_size(shared, &local_rank_count); });
    RequireMpi(size_status, "MPI_Comm_size(Donau shared communicator) failed");
  });
  DiscoveryPhase(world,progress,"discovery shared free",[&]{
    const int free_status = sam::benchmark::InvokeActiveSamMpiCall(
          sam::benchmark::NativeMpiOperation::kCommFree,
          sam::benchmark::ProfileSourceSite::kDonauResourceFacts,
          [&]() noexcept { return MPI_Comm_free(&shared); });
    RequireMpi(free_status, "MPI_Comm_free(Donau shared communicator) failed");
    if (local_rank_count <= 0) {
      throw sam::local::InternalFault("Donau local MPI rank count is invalid");
    }

  });
  std::optional<std::vector<std::size_t>> allowed_cpu_ids;
  DiscoveryPhase(world,progress,"discovery CPU affinity",[&]{
    allowed_cpu_ids = DiscoverAllowedCpuIds();
    if (!allowed_cpu_ids.has_value()) {
      throw sam::local::ResourceLimit(
          "Donau cannot discover a nonempty Linux CPU affinity mask");
    }
  });
  std::map<std::size_t, std::size_t> numa_by_cpu;
  std::size_t numa_id=0;
  DiscoveryPhase(world,progress,"discovery CPU NUMA",[&]{
    for (const std::size_t cpu : *allowed_cpu_ids) {
      const auto numa_id = DiscoverCpuNumaId(cpu);
      if (!numa_id.has_value()) {
        throw sam::local::ResourceLimit(
            "Donau cannot discover an unambiguous CPU NUMA membership");
      }
      numa_by_cpu.emplace(cpu, *numa_id);
    }

    numa_id=ResolveSingleNumaId(*allowed_cpu_ids,numa_by_cpu);
  });
  std::optional<DonauRankResourceFacts> result;
  DiscoveryPhase(world,progress,"discovery memory and facts",[&]{
    DonauMemoryProbeInput input;
    input.cgroup_v2_limit_text =
        ReadTextFile("/sys/fs/cgroup/memory.max");
    input.cgroup_v1_limit_text = ReadTextFile(
        "/sys/fs/cgroup/memory/memory.limit_in_bytes");
    if (!input.cgroup_v1_limit_text.has_value()) {
      input.cgroup_v1_limit_text =
          ReadTextFile("/sys/fs/cgroup/memory.limit_in_bytes");
    }
    input.scheduler_allocation_limit_bytes = scheduler_allocation_limit_bytes;
    input.meminfo_text = ReadTextFile("/proc/meminfo");

    result.emplace(DonauRankResourceFacts{static_cast<std::size_t>(world_rank),
            std::string(processor_name,
                        static_cast<std::size_t>(processor_name_length)),
            numa_id,
            *allowed_cpu_ids,
            ResolveDonauMemoryEvidence(
                input, static_cast<std::size_t>(local_rank_count),
                requested_cap_bytes_per_rank)});
  });
  return std::move(*result);
}

}  // namespace sam::platform

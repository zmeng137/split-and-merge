#include "benchmark/profiled_external_call.h"
#include "platform/runtime_memory_budget.h"

#include "local/local_errors.h"

#include <algorithm>
#include <cstdio>
#include <array>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string_view>
#include <vector>

namespace sam::platform {
namespace {

constexpr std::size_t kOneGib = std::size_t{1} << 30U;
constexpr std::size_t kMinimumReserve = 2 * kOneGib;
constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);
constexpr std::uint64_t kCgroupUnlimitedFloor = UINT64_C(1) << 60U;

void HashWord(const std::uint64_t value, std::uint64_t *hash) noexcept {
  for (unsigned int shift = 0; shift != 64; shift += 8) {
    *hash ^= static_cast<std::uint8_t>(value >> shift);
    *hash *= kFnvPrime;
  }
}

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

std::optional<std::uint64_t> ParseDecimal(std::string_view text) noexcept {
  text = Trim(text);
  if (text.empty()) return std::nullopt;
  std::uint64_t value = 0;
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
      value == 0) {
    return std::nullopt;
  }
  return value;
}

std::optional<std::size_t> CheckedSize(const std::uint64_t value) noexcept {
  if (value == 0 || value > std::numeric_limits<std::size_t>::max()) {
    return std::nullopt;
  }
  return static_cast<std::size_t>(value);
}

std::optional<std::size_t> CheckedMultiply(const std::uint64_t left,
                                           const std::uint64_t right) noexcept {
  if (left == 0 || right == 0 ||
      left > std::numeric_limits<std::uint64_t>::max() / right) {
    return std::nullopt;
  }
  return CheckedSize(left * right);
}

std::optional<std::string> ReadTextFile(const char *path) {
  std::ifstream input(path);
  if (!input) return std::nullopt;
  std::ostringstream text;
  text << input.rdbuf();
  if (!input.good() && !input.eof()) return std::nullopt;
  return text.str();
}

std::optional<std::size_t> Minimum(
    const std::optional<std::size_t> left,
    const std::optional<std::size_t> right) noexcept {
  if (!left.has_value()) return right;
  if (!right.has_value()) return left;
  return std::min(*left, *right);
}

void RequireMpi(const int status, const char *message) {
  if (status != MPI_SUCCESS) throw sam::local::InternalFault(message);
}

ResolvedRuntimeMemoryBudget ResolveCollectiveImpl(
    MPI_Comm world, const RuntimeMemoryFacts *injected_facts,
    const std::optional<std::size_t> requested_cap_bytes_per_rank,
    const RuntimeMemoryReservePolicy reserve_policy) {
  if (world == MPI_COMM_NULL) {
    throw sam::local::LocalInputError(
        "runtime memory resolution requires an MPI communicator");
  }
  int world_rank = -1;
  int world_size = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommRank,
        sam::benchmark::ProfileSourceSite::kRuntimeMemoryBudget,
        [&]() noexcept { return MPI_Comm_rank(world, &world_rank); }),
             "MPI_Comm_rank(runtime memory) failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSize,
        sam::benchmark::ProfileSourceSite::kRuntimeMemoryBudget,
        [&]() noexcept { return MPI_Comm_size(world, &world_size); }),
             "MPI_Comm_size(runtime memory) failed");
  if (world_rank < 0 || world_size <= 0) {
    throw sam::local::InternalFault("runtime memory MPI world is invalid");
  }

  MPI_Comm shared = MPI_COMM_NULL;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSplitType,
        sam::benchmark::ProfileSourceSite::kRuntimeMemoryBudget,
        [&]() noexcept { return MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, world_rank,
                                 MPI_INFO_NULL, &shared); }),
             "MPI_Comm_split_type(runtime memory) failed");
  int shared_rank = -1;
  int shared_size = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommRank,
        sam::benchmark::ProfileSourceSite::kRuntimeMemoryBudget,
        [&]() noexcept { return MPI_Comm_rank(shared, &shared_rank); }),
             "MPI_Comm_rank(shared runtime memory) failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSize,
        sam::benchmark::ProfileSourceSite::kRuntimeMemoryBudget,
        [&]() noexcept { return MPI_Comm_size(shared, &shared_size); }),
             "MPI_Comm_size(shared runtime memory) failed");

  int discovery_status = 0;
  RuntimeMemoryFacts node_facts;
  if (shared_rank == 0) {
    try {
      node_facts = injected_facts == nullptr ? DiscoverRuntimeMemoryFacts()
                                             : *injected_facts;
    } catch (const std::bad_alloc &) {
      discovery_status = 1;
    } catch (const std::exception &) {
      discovery_status = 2;
    }
  }
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kRuntimeMemoryBudget,
        [&]() noexcept { return MPI_Bcast(&discovery_status, 1, MPI_INT, 0, shared); }),
             "MPI_Bcast(runtime memory discovery status) failed");
  std::array<std::uint64_t, 4> fact_words{};
  if (shared_rank == 0 && discovery_status == 0) {
    fact_words[0] =
        (node_facts.scheduler_limit_bytes.has_value() ? 1U : 0U) |
        (node_facts.cgroup_limit_bytes.has_value() ? 2U : 0U) |
        (node_facts.mem_available_bytes.has_value() ? 4U : 0U);
    fact_words[1] = node_facts.scheduler_limit_bytes.value_or(0);
    fact_words[2] = node_facts.cgroup_limit_bytes.value_or(0);
    fact_words[3] = node_facts.mem_available_bytes.value_or(0);
  }
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kRuntimeMemoryBudget,
        [&]() noexcept { return MPI_Bcast(fact_words.data(), static_cast<int>(fact_words.size()),
                       MPI_UINT64_T, 0, shared); }),
             "MPI_Bcast(runtime memory facts) failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommFree,
        sam::benchmark::ProfileSourceSite::kRuntimeMemoryBudget,
        [&]() noexcept { return MPI_Comm_free(&shared); }),
             "MPI_Comm_free(runtime memory shared communicator) failed");

  int global_discovery_status = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kRuntimeMemoryBudget,
        [&]() noexcept { return MPI_Allreduce(&discovery_status, &global_discovery_status, 1,
                           MPI_INT, MPI_MAX, world); }),
             "MPI_Allreduce(runtime memory discovery status) failed");
  if (global_discovery_status == 1) {
    throw sam::local::ResourceLimit(
        "runtime memory discovery allocation failed");
  }
  if (global_discovery_status != 0) {
    throw sam::local::InternalFault("runtime memory discovery failed");
  }

  node_facts.scheduler_limit_bytes =
      (fact_words[0] & 1U) != 0 ? CheckedSize(fact_words[1]) : std::nullopt;
  node_facts.cgroup_limit_bytes =
      (fact_words[0] & 2U) != 0 ? CheckedSize(fact_words[2]) : std::nullopt;
  node_facts.mem_available_bytes =
      (fact_words[0] & 4U) != 0 ? CheckedSize(fact_words[3]) : std::nullopt;

  std::optional<ResolvedRuntimeMemoryBudget> local;
  int resolution_status = 0;
  try {
    local = ResolveRuntimeMemoryBudget(
        node_facts, static_cast<std::size_t>(shared_size),
        requested_cap_bytes_per_rank, reserve_policy);
  } catch (const sam::local::LocalInputError &) {
    resolution_status = 1;
  } catch (const sam::local::ResourceLimit &) {
    resolution_status = 2;
  } catch (const std::bad_alloc &) {
    resolution_status = 3;
  } catch (const std::exception &) {
    resolution_status = 4;
  }
  int global_resolution_status = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kRuntimeMemoryBudget,
        [&]() noexcept { return MPI_Allreduce(&resolution_status, &global_resolution_status, 1,
                           MPI_INT, MPI_MAX, world); }),
             "MPI_Allreduce(runtime memory resolution status) failed");
  if (global_resolution_status == 1) {
    throw sam::local::LocalInputError(
        "runtime memory inputs are invalid on at least one node");
  }
  if (global_resolution_status == 2 || global_resolution_status == 3) {
    throw sam::local::ResourceLimit(
        "runtime memory budget is unavailable on at least one node");
  }
  if (global_resolution_status != 0 || !local.has_value()) {
    throw sam::local::InternalFault(
        "runtime memory resolution failed on at least one node");
  }

  if (shared_rank == 0) {
    std::fprintf(stderr, "SAM_RUNTIME_MEMORY node_leader_rank=%d node_limit=%zu reserve=%zu local_ranks=%zu automatic_per_rank=%zu requested_per_rank=%zu resolved_per_rank=%zu source_mask=%u\n", world_rank, local->node_limit_bytes, local->reserved_bytes, local->local_rank_count, local->automatic_bytes_per_rank, local->requested_cap_bytes_per_rank.value_or(0), local->resolved_bytes_per_rank, local->source_mask);
    std::fflush(stderr);
  }
  const std::array<std::uint64_t, 9> local_words{
      local->resolved_bytes_per_rank,
      local->node_limit_bytes,
      local->reserved_bytes,
      local->local_rank_count,
      local->automatic_bytes_per_rank,
      local->requested_cap_bytes_per_rank.has_value() ? 1U : 0U,
      local->requested_cap_bytes_per_rank.value_or(0),
      local->source_mask,
      local->fingerprint};
  if (static_cast<std::size_t>(world_size) >
      static_cast<std::size_t>(std::numeric_limits<int>::max()) /
          local_words.size()) {
    throw sam::local::ResourceLimit(
        "runtime memory agreement metadata exceeds MPI count bounds");
  }
  std::vector<std::uint64_t> gathered(
      static_cast<std::size_t>(world_size) * local_words.size());
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllgather,
        sam::benchmark::ProfileSourceSite::kRuntimeMemoryBudget,
        [&]() noexcept { return MPI_Allgather(local_words.data(),
                           static_cast<int>(local_words.size()), MPI_UINT64_T,
                           gathered.data(), static_cast<int>(local_words.size()),
                           MPI_UINT64_T, world); }),
             "MPI_Allgather(runtime memory receipts) failed");

  std::size_t winner = 0;
  for (std::size_t rank = 1; rank < static_cast<std::size_t>(world_size);
       ++rank) {
    if (gathered[rank * local_words.size()] <
        gathered[winner * local_words.size()]) {
      winner = rank;
    }
  }
  const auto at = [&](const std::size_t word) {
    return gathered[winner * local_words.size() + word];
  };
  const auto size_at = [&](const std::size_t word) -> std::size_t {
    const auto value = CheckedSize(at(word));
    if (!value.has_value()) {
      throw sam::local::InternalFault(
          "runtime memory receipt is not representable");
    }
    return *value;
  };
  ResolvedRuntimeMemoryBudget resolved{
      size_at(1), size_at(2), size_at(3), size_at(4), std::nullopt,
      size_at(0), static_cast<std::uint32_t>(at(7)), at(8)};
  if (at(5) != 0) resolved.requested_cap_bytes_per_rank = size_at(6);
  std::uint64_t fingerprint = resolved.fingerprint;
  HashWord(static_cast<std::uint64_t>(world_size), &fingerprint);
  HashWord(winner, &fingerprint);
  resolved.fingerprint = fingerprint == 0 ? UINT64_C(1) : fingerprint;
  return resolved;
}

}  // namespace

ResolvedRuntimeMemoryBudget ResolveRuntimeMemoryBudget(
    const RuntimeMemoryFacts &facts, const std::size_t local_rank_count,
    const std::optional<std::size_t> requested_cap_bytes_per_rank,
    const RuntimeMemoryReservePolicy reserve_policy) {
  if (local_rank_count == 0 ||
      (requested_cap_bytes_per_rank.has_value() &&
       *requested_cap_bytes_per_rank == 0)) {
    throw sam::local::LocalInputError(
        "runtime memory rank count and optional cap must be positive");
  }
  std::size_t node_limit = std::numeric_limits<std::size_t>::max();
  std::uint32_t source_mask = 0;
  const auto consume = [&](const std::optional<std::size_t> value,
                           const std::uint32_t source) {
    if (!value.has_value()) return;
    if (*value == 0) {
      throw sam::local::LocalInputError(
          "runtime memory fact must be positive when present");
    }
    node_limit = std::min(node_limit, *value);
    source_mask |= source;
  };
  consume(facts.scheduler_limit_bytes, kRuntimeMemorySchedulerSource);
  consume(facts.cgroup_limit_bytes, kRuntimeMemoryCgroupSource);
  consume(facts.mem_available_bytes, kRuntimeMemoryAvailableSource);
  if (source_mask == 0) {
    throw sam::local::ResourceLimit("no finite runtime memory fact is available");
  }
  if (reserve_policy != RuntimeMemoryReservePolicy::kTenPercent &&
      reserve_policy != RuntimeMemoryReservePolicy::kFivePercent) {
    throw sam::local::LocalInputError("unknown runtime memory reserve policy");
  }
  const std::size_t divisor =
      reserve_policy == RuntimeMemoryReservePolicy::kFivePercent ? 20 : 10;
  const std::size_t fraction =
      node_limit / divisor + (node_limit % divisor == 0 ? 0 : 1);
  const std::size_t reserved = std::max(kMinimumReserve, fraction);
  if (node_limit <= reserved) {
    throw sam::local::ResourceLimit(
        "runtime memory node limit does not exceed the safety reserve");
  }
  const std::size_t automatic =
      (node_limit - reserved) / local_rank_count;
  if (automatic == 0) {
    throw sam::local::ResourceLimit(
        "runtime memory budget is zero after local-rank division");
  }
  const std::size_t resolved = requested_cap_bytes_per_rank.has_value()
                                   ? std::min(automatic,
                                              *requested_cap_bytes_per_rank)
                                   : automatic;
  if (resolved == 0) {
    throw sam::local::ResourceLimit("resolved runtime memory budget is zero");
  }
  std::uint64_t fingerprint = kFnvOffset;
  HashWord(node_limit, &fingerprint);
  HashWord(reserved, &fingerprint);
  HashWord(local_rank_count, &fingerprint);
  HashWord(automatic, &fingerprint);
  HashWord(requested_cap_bytes_per_rank.has_value() ? 1U : 0U,
           &fingerprint);
  HashWord(requested_cap_bytes_per_rank.value_or(0), &fingerprint);
  HashWord(resolved, &fingerprint);
  HashWord(source_mask, &fingerprint);
  return {node_limit, reserved, local_rank_count, automatic,
          requested_cap_bytes_per_rank, resolved, source_mask,
          fingerprint == 0 ? UINT64_C(1) : fingerprint};
}

std::optional<std::size_t> ParseSchedulerMemoryLimit(
    const std::map<std::string, std::string> &environment) {
  std::optional<std::size_t> node;
  const auto node_value = environment.find("SLURM_MEM_PER_NODE");
  if (node_value != environment.end()) {
    if (const auto mib = ParseDecimal(node_value->second)) {
      node = CheckedMultiply(*mib, UINT64_C(1) << 20U);
    }
  }
  std::optional<std::size_t> per_cpu;
  const auto memory_value = environment.find("SLURM_MEM_PER_CPU");
  const auto cpu_value = environment.find("SLURM_CPUS_ON_NODE");
  if (memory_value != environment.end() && cpu_value != environment.end()) {
    const auto mib = ParseDecimal(memory_value->second);
    const auto cpus = ParseDecimal(cpu_value->second);
    if (mib.has_value() && cpus.has_value()) {
      const auto total_mib = CheckedMultiply(*mib, *cpus);
      if (total_mib.has_value()) {
        per_cpu = CheckedMultiply(*total_mib, UINT64_C(1) << 20U);
      }
    }
  }
  return Minimum(node, per_cpu);
}

std::optional<std::size_t> ParseCgroupMemoryLimit(const std::string &text) {
  const auto trimmed = Trim(text);
  if (trimmed == "max") return std::nullopt;
  const auto value = ParseDecimal(trimmed);
  if (!value.has_value() || *value >= kCgroupUnlimitedFloor) {
    return std::nullopt;
  }
  return CheckedSize(*value);
}

std::optional<std::size_t> ParseMemAvailable(const std::string &text) {
  std::istringstream lines(text);
  std::string line;
  while (std::getline(lines, line)) {
    std::istringstream fields(line);
    std::string label;
    std::string value;
    std::string unit;
    if (!(fields >> label >> value >> unit) || label != "MemAvailable:" ||
        unit != "kB") {
      continue;
    }
    const auto kib = ParseDecimal(value);
    if (!kib.has_value()) return std::nullopt;
    return CheckedMultiply(*kib, UINT64_C(1024));
  }
  return std::nullopt;
}

RuntimeMemoryFacts DiscoverRuntimeMemoryFacts() {
  std::map<std::string, std::string> environment;
  for (const char *name : {"SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU",
                           "SLURM_CPUS_ON_NODE"}) {
    if (const char *value = std::getenv(name); value != nullptr) {
      environment.emplace(name, value);
    }
  }
  std::optional<std::size_t> cgroup;
  for (const char *path : {"/sys/fs/cgroup/memory.max",
                           "/sys/fs/cgroup/memory/memory.limit_in_bytes",
                           "/sys/fs/cgroup/memory.limit_in_bytes"}) {
    if (const auto text = ReadTextFile(path)) {
      cgroup = Minimum(cgroup, ParseCgroupMemoryLimit(*text));
    }
  }
  std::optional<std::size_t> available;
  if (const auto text = ReadTextFile("/proc/meminfo")) {
    available = ParseMemAvailable(*text);
  }
  return {ParseSchedulerMemoryLimit(environment), cgroup, available};
}

ResolvedRuntimeMemoryBudget ResolveCollectiveRuntimeMemoryBudgetFromFacts(
    MPI_Comm world, const RuntimeMemoryFacts &local_facts,
    const std::optional<std::size_t> requested_cap_bytes_per_rank,
    const RuntimeMemoryReservePolicy reserve_policy) {
  return ResolveCollectiveImpl(world, &local_facts,
                               requested_cap_bytes_per_rank, reserve_policy);
}

ResolvedRuntimeMemoryBudget ResolveCollectiveRuntimeMemoryBudget(
    MPI_Comm world,
    const std::optional<std::size_t> requested_cap_bytes_per_rank,
    const RuntimeMemoryReservePolicy reserve_policy) {
  return ResolveCollectiveImpl(world, nullptr, requested_cap_bytes_per_rank,
                               reserve_policy);
}

}  // namespace sam::platform

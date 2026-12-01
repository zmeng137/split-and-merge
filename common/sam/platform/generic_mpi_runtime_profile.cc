#include "benchmark/profiled_external_call.h"
#include "platform/generic_mpi_runtime_profile.h"

#include "local/local_errors.h"
#include "platform/generic_mpi_identity_hash.h"
#include "platform/rank_cpu_reservation.h"

#if defined(__linux__)
#include <sched.h>
#endif

#include <algorithm>
#include <array>
#include <iomanip>
#include <limits>
#include <sstream>
#include <unordered_set>
#include <utility>

namespace sam::platform {
namespace {

constexpr std::uint64_t kProfileIdentity = UINT64_C(0x53414d5254503031);
constexpr std::uint64_t kThreadBudgetIdentity =
    UINT64_C(0x53414d5448523031);
using internal::HashString;
using internal::HashWord;
using internal::kFnvOffset;

std::size_t ResolveWorkerLimit(
    const GenericMpiRuntimeProfileInput &input) noexcept {
  std::size_t result = input.requested_worker_limit.value_or(
      input.allowed_cpu_ids.has_value() ? input.allowed_cpu_ids->size() : 1);
  if (input.allowed_cpu_ids.has_value()) {
    result = std::min(result, input.allowed_cpu_ids->size());
  }
#if defined(SAM_PRODUCT_FIXED_WORKER_LIMIT)
  static_assert(SAM_PRODUCT_FIXED_WORKER_LIMIT > 0,
                "fixed product worker limit must be positive");
  // A fixed-thread product must keep measurement batching and numerical
  // threads within the same capacity even when affinity exposes more CPUs.
  result = std::min(result,
      static_cast<std::size_t>(SAM_PRODUCT_FIXED_WORKER_LIMIT));
#endif
  return result;
}

void ValidateInput(const GenericMpiRuntimeProfileInput &input) {
  if (input.world_size == 0 || input.world_rank >= input.world_size ||
      input.shared_memory_local_rank_count == 0 ||
      input.shared_memory_local_rank_count > input.world_size ||
      input.world_ranks_by_logical_rank.empty() ||
      input.process_group_logical_rank >=
          input.world_ranks_by_logical_rank.size() ||
      input.world_ranks_by_logical_rank[input.process_group_logical_rank] !=
          input.world_rank ||
      input.per_rank_memory_budget_bytes == 0 ||
      input.provider_identity.empty() ||
      input.validation_manifest_identity.empty() ||
      input.hardware_identity.empty()) {
    throw sam::local::LocalInputError(
        "generic MPI runtime profile input is invalid");
  }

  std::unordered_set<std::size_t> world_ranks;
  world_ranks.reserve(input.world_ranks_by_logical_rank.size());
  for (const auto rank : input.world_ranks_by_logical_rank) {
    if (rank >= input.world_size || !world_ranks.insert(rank).second) {
      throw sam::local::LocalInputError(
          "generic MPI process-group rank order is invalid");
    }
  }
  if (input.allowed_cpu_ids.has_value() &&
      (input.allowed_cpu_ids->empty() ||
       !std::is_sorted(input.allowed_cpu_ids->begin(),
                       input.allowed_cpu_ids->end()) ||
       std::adjacent_find(input.allowed_cpu_ids->begin(),
                          input.allowed_cpu_ids->end()) !=
           input.allowed_cpu_ids->end())) {
    throw sam::local::LocalInputError(
        "generic MPI allowed CPU set is invalid");
  }
}

std::uint64_t Fingerprint(const GenericMpiRuntimeProfileInput &input,
                          const std::size_t worker_limit,
                          const RankThreadBudget &thread_budget) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashWord(kProfileIdentity, &hash);
  HashWord(input.world_rank, &hash);
  HashWord(input.world_size, &hash);
  HashWord(input.shared_memory_local_rank_count, &hash);
  HashWord(input.process_group_logical_rank, &hash);
  HashWord(input.world_ranks_by_logical_rank.size(), &hash);
  for (const auto rank : input.world_ranks_by_logical_rank) {
    HashWord(rank, &hash);
  }
  HashWord(input.allowed_cpu_ids.has_value() ? 1 : 0, &hash);
  if (input.allowed_cpu_ids.has_value()) {
    HashWord(input.allowed_cpu_ids->size(), &hash);
    for (const auto cpu : *input.allowed_cpu_ids) HashWord(cpu, &hash);
  }
  HashWord(input.local_affinity_disjoint ? 1U : 0U, &hash);
  HashWord(input.per_rank_memory_budget_bytes, &hash);
  HashWord(input.requested_worker_limit.has_value() ? 1 : 0, &hash);
  if (input.requested_worker_limit.has_value()) {
    HashWord(*input.requested_worker_limit, &hash);
  }
  HashWord(worker_limit, &hash);
  HashWord(thread_budget.fingerprint, &hash);
  HashString(input.provider_identity, &hash);
  HashString(input.validation_manifest_identity, &hash);
  HashString(input.hardware_identity, &hash);
  return hash;
}

bool SameKey(const PrequalifiedThreadBudgetKey &key,
             const GenericMpiRuntimeProfile &profile,
             const std::array<std::size_t, 2> process_grid,
             const ThreadKernelClass kernel) noexcept {
  return key.provider_identity == profile.provider_identity() &&
         key.validation_manifest_identity ==
             profile.validation_manifest_identity() &&
         key.hardware_identity == profile.hardware_identity() &&
         key.shared_memory_local_rank_count ==
             profile.shared_memory_local_rank_count() &&
         key.affinity_cpu_count ==
             profile.thread_budget().affinity_cpu_count &&
         key.process_grid == process_grid && key.kernel_class == kernel;
}

void ValidateQualifiedRecord(
    const PrequalifiedThreadBudgetRecord &record,
    const GenericMpiRuntimeProfile &profile) {
  const std::size_t affinity = profile.thread_budget().affinity_cpu_count;
  if (!profile.thread_budget().local_affinity_disjoint || affinity == 0 ||
      record.blas_threads == 0 || record.progress_threads != 0 ||
      record.qualification_fingerprint == 0) {
    throw sam::local::LocalInputError(
        "prequalified thread record is incomplete or unsupported");
  }
  const std::size_t workers =
      std::max(record.panel_compute_workers, record.fully_local_workers);
  if (workers == std::numeric_limits<std::size_t>::max()) {
    throw sam::local::LocalInputError(
        "prequalified thread worker count overflows");
  }
  const std::size_t executor_threads = 1 + workers;
  if (record.blas_threads > affinity || executor_threads > affinity) {
    throw sam::local::LocalInputError(
        "prequalified thread record exceeds rank affinity");
  }
}

std::optional<std::vector<std::size_t>> DiscoverAllowedCpuIds() {
  return DiscoverRankCpuReservation();
}

bool DiscoverLocalAffinityDisjoint(
    MPI_Comm shared, const int shared_size,
    const std::optional<std::vector<std::size_t>> &local_mask,
    int *local_ok) {
  if (shared == MPI_COMM_NULL || shared_size <= 0 || local_ok == nullptr) {
    if (local_ok != nullptr) *local_ok = 0;
    return false;
  }
  const auto local_count = static_cast<std::uint64_t>(
      local_mask.has_value() ? local_mask->size() : 0);
  std::vector<std::uint64_t> counts(static_cast<std::size_t>(shared_size), 0);
  if (sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllgather,
        sam::benchmark::ProfileSourceSite::kGenericMpiRuntimeProfile,
        [&]() noexcept { return MPI_Allgather(&local_count, 1, MPI_UINT64_T, counts.data(), 1,
                    MPI_UINT64_T, shared); }) != MPI_SUCCESS) {
    *local_ok = 0;
    return false;
  }

  std::vector<int> receive_counts(counts.size(), 0);
  std::vector<int> displacements(counts.size(), 0);
  std::uint64_t total = 0;
  for (std::size_t rank = 0; rank < counts.size(); ++rank) {
    if (counts[rank] > static_cast<std::uint64_t>(
                           std::numeric_limits<int>::max()) ||
        total > static_cast<std::uint64_t>(
                    std::numeric_limits<int>::max()) -
                    counts[rank]) {
      *local_ok = 0;
      return false;
    }
    receive_counts[rank] = static_cast<int>(counts[rank]);
    displacements[rank] = static_cast<int>(total);
    total += counts[rank];
  }

  std::vector<std::uint64_t> local_values;
  if (local_mask.has_value()) {
    local_values.reserve(local_mask->size());
    for (const auto cpu : *local_mask) {
      local_values.push_back(static_cast<std::uint64_t>(cpu));
    }
  }
  std::vector<std::uint64_t> gathered(static_cast<std::size_t>(total), 0);
  if (sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllgatherv,
        sam::benchmark::ProfileSourceSite::kGenericMpiRuntimeProfile,
        [&]() noexcept { return MPI_Allgatherv(local_values.data(), static_cast<int>(local_count),
                     MPI_UINT64_T, gathered.data(), receive_counts.data(),
                     displacements.data(), MPI_UINT64_T,
                     shared); }) != MPI_SUCCESS) {
    *local_ok = 0;
    return false;
  }

  std::vector<std::vector<std::size_t>> masks(counts.size());
  for (std::size_t rank = 0; rank < counts.size(); ++rank) {
    auto &mask = masks[rank];
    mask.reserve(static_cast<std::size_t>(counts[rank]));
    const auto begin = static_cast<std::size_t>(displacements[rank]);
    for (std::size_t index = 0;
         index < static_cast<std::size_t>(counts[rank]); ++index) {
      if (gathered[begin + index] >
          static_cast<std::uint64_t>(
              std::numeric_limits<std::size_t>::max())) {
        *local_ok = 0;
        return false;
      }
      mask.push_back(static_cast<std::size_t>(gathered[begin + index]));
    }
  }
  return LocalAffinityMasksAreDisjoint(masks);
}

}  // namespace

RankThreadBudget ResolveRankThreadBudget(
    const GenericMpiRuntimeProfileInput &input,
    const bool local_affinity_disjoint) noexcept {
  const auto affinity_cpu_count =
      input.allowed_cpu_ids.has_value() ? input.allowed_cpu_ids->size() : 0;
  const bool worker_requested =
      !input.requested_worker_limit.has_value() ||
      *input.requested_worker_limit != 0;
  const bool worker_safe = local_affinity_disjoint && worker_requested &&
                           affinity_cpu_count >= 2;

  RankThreadBudget result{affinity_cpu_count,
                          1,
                          worker_safe ? 1U : 0U,
                          worker_safe ? 1U : 0U,
                          0,
                          local_affinity_disjoint,
                          0};
  std::uint64_t hash = kFnvOffset;
  HashWord(kThreadBudgetIdentity, &hash);
  HashWord(result.affinity_cpu_count, &hash);
  HashWord(result.blas_threads, &hash);
  HashWord(result.panel_compute_workers, &hash);
  HashWord(result.fully_local_workers, &hash);
  HashWord(result.progress_threads, &hash);
  HashWord(result.local_affinity_disjoint ? 1U : 0U, &hash);
  HashWord(input.requested_worker_limit.has_value() ? 1U : 0U, &hash);
  if (input.requested_worker_limit.has_value()) {
    HashWord(*input.requested_worker_limit, &hash);
  }
  result.fingerprint = hash;
  return result;
}

bool LocalAffinityMasksAreDisjoint(
    const std::vector<std::vector<std::size_t>> &masks) noexcept {
  if (masks.empty()) return false;
  std::unordered_set<std::size_t> claimed;
  for (const auto &mask : masks) {
    if (mask.empty() || !std::is_sorted(mask.begin(), mask.end()) ||
        std::adjacent_find(mask.begin(), mask.end()) != mask.end()) {
      return false;
    }
    for (const auto cpu : mask) {
      if (!claimed.insert(cpu).second) return false;
    }
  }
  return true;
}

GenericMpiRuntimeProfile::GenericMpiRuntimeProfile(
    GenericMpiRuntimeProfileInput input, const std::size_t worker_limit,
    RankThreadBudget thread_budget,
    const std::uint64_t fingerprint)
    : input_(std::move(input)),
      worker_limit_(worker_limit),
      thread_budget_(std::move(thread_budget)),
      fingerprint_(fingerprint) {}

std::size_t GenericMpiRuntimeProfile::world_rank() const noexcept {
  return input_.world_rank;
}
std::size_t GenericMpiRuntimeProfile::world_size() const noexcept {
  return input_.world_size;
}
std::size_t GenericMpiRuntimeProfile::shared_memory_local_rank_count()
    const noexcept {
  return input_.shared_memory_local_rank_count;
}
std::size_t GenericMpiRuntimeProfile::process_group_logical_rank()
    const noexcept {
  return input_.process_group_logical_rank;
}
const std::vector<std::size_t> &
GenericMpiRuntimeProfile::world_ranks_by_logical_rank() const noexcept {
  return input_.world_ranks_by_logical_rank;
}
const std::optional<std::vector<std::size_t>> &
GenericMpiRuntimeProfile::allowed_cpu_ids() const noexcept {
  return input_.allowed_cpu_ids;
}
std::size_t GenericMpiRuntimeProfile::per_rank_memory_budget_bytes()
    const noexcept {
  return input_.per_rank_memory_budget_bytes;
}
std::size_t GenericMpiRuntimeProfile::worker_limit() const noexcept {
  return worker_limit_;
}
const RankThreadBudget &GenericMpiRuntimeProfile::thread_budget()
    const noexcept {
  return thread_budget_;
}
const std::string &GenericMpiRuntimeProfile::provider_identity()
    const noexcept {
  return input_.provider_identity;
}
const std::string &GenericMpiRuntimeProfile::validation_manifest_identity()
    const noexcept {
  return input_.validation_manifest_identity;
}
const std::string &GenericMpiRuntimeProfile::hardware_identity()
    const noexcept {
  return input_.hardware_identity;
}
std::uint64_t GenericMpiRuntimeProfile::fingerprint() const noexcept {
  return fingerprint_;
}

GenericMpiRuntimeProfile BuildGenericMpiRuntimeProfile(
    GenericMpiRuntimeProfileInput input) {
  ValidateInput(input);
  const auto worker_limit = ResolveWorkerLimit(input);
  const auto thread_budget =
      ResolveRankThreadBudget(input, input.local_affinity_disjoint);
  const auto fingerprint = Fingerprint(input, worker_limit, thread_budget);
  return GenericMpiRuntimeProfile(std::move(input), worker_limit,
                                  thread_budget, fingerprint);
}

GenericMpiRuntimeProfile DiscoverGenericMpiRuntimeProfile(
    MPI_Comm world,
    const sam::distributed::ProcessGroupPlacement &placement,
    GenericMpiRuntimeProfileOptions options) {
  int world_rank = -1;
  int world_size = 0;
  int shared_size = 0;
  MPI_Comm shared = MPI_COMM_NULL;
  const auto allowed_cpu_ids = DiscoverAllowedCpuIds();
  int local_ok =
      world != MPI_COMM_NULL &&
              sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommRank,
        sam::benchmark::ProfileSourceSite::kGenericMpiRuntimeProfile,
        [&]() noexcept { return MPI_Comm_rank(world, &world_rank); }) == MPI_SUCCESS &&
              sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSize,
        sam::benchmark::ProfileSourceSite::kGenericMpiRuntimeProfile,
        [&]() noexcept { return MPI_Comm_size(world, &world_size); }) == MPI_SUCCESS &&
              world_rank >= 0 && world_size > 0 &&
              sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSplitType,
        sam::benchmark::ProfileSourceSite::kGenericMpiRuntimeProfile,
        [&]() noexcept { return MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, world_rank,
                                  MPI_INFO_NULL, &shared); }) == MPI_SUCCESS &&
              shared != MPI_COMM_NULL &&
              sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSize,
        sam::benchmark::ProfileSourceSite::kGenericMpiRuntimeProfile,
        [&]() noexcept { return MPI_Comm_size(shared, &shared_size); }) == MPI_SUCCESS &&
              shared_size > 0
          ? 1
          : 0;
  bool local_affinity_disjoint = false;
  if (local_ok == 1) {
    local_affinity_disjoint = DiscoverLocalAffinityDisjoint(
        shared, shared_size, allowed_cpu_ids, &local_ok);
  }
  if (shared != MPI_COMM_NULL && sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommFree,
        sam::benchmark::ProfileSourceSite::kGenericMpiRuntimeProfile,
        [&]() noexcept { return MPI_Comm_free(&shared); }) != MPI_SUCCESS) {
    local_ok = 0;
  }
  int global_ok = 0;
  if (world == MPI_COMM_NULL ||
      sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kGenericMpiRuntimeProfile,
        [&]() noexcept { return MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_MIN, world); }) !=
          MPI_SUCCESS ||
      global_ok != 1) {
    throw sam::local::InternalFault(
        "generic MPI runtime discovery failed");
  }

  std::vector<std::size_t> rank_order;
  rank_order.reserve(placement.ranks().size());
  std::optional<std::size_t> logical_rank;
  for (const auto &rank : placement.ranks()) {
    rank_order.push_back(rank.world_rank());
    if (rank.world_rank() == static_cast<std::size_t>(world_rank)) {
      logical_rank = rank.logical_rank();
    }
  }
  if (!logical_rank.has_value()) {
    throw sam::local::LocalInputError(
        "MPI world rank is not in the requested process group");
  }

  return BuildGenericMpiRuntimeProfile(
      {static_cast<std::size_t>(world_rank),
       static_cast<std::size_t>(world_size),
       static_cast<std::size_t>(shared_size),
       *logical_rank,
       std::move(rank_order),
       allowed_cpu_ids,
       local_affinity_disjoint,
       options.per_rank_memory_budget_bytes,
       options.requested_worker_limit,
       std::move(options.provider_identity),
       std::move(options.validation_manifest_identity),
       DiscoverGenericMpiHardwareIdentity()});
}

RankThreadBudgetSelection ResolvePrequalifiedRankThreadBudget(
    const GenericMpiRuntimeProfile &profile,
    const std::array<std::size_t, 2> process_grid,
    const std::vector<ThreadKernelClass> &required_kernels,
    const std::vector<PrequalifiedThreadBudgetRecord> &catalog) {
  if (process_grid[0] == 0 || process_grid[1] == 0 ||
      required_kernels.empty()) {
    throw sam::local::LocalInputError(
        "prequalified thread selection key is incomplete");
  }
  std::vector<ThreadKernelClass> canonical;
  canonical.reserve(required_kernels.size());
  for (const auto kernel : required_kernels) {
    if (std::find(canonical.begin(), canonical.end(), kernel) !=
        canonical.end()) {
      throw sam::local::LocalInputError(
          "prequalified thread kernel list contains duplicates");
    }
    canonical.push_back(kernel);
  }
  if (!profile.thread_budget().local_affinity_disjoint ||
      profile.thread_budget().affinity_cpu_count == 0) {
    return {profile.thread_budget(),
            ThreadSelectionMode::kAuto,
            ThreadSelectionStatus::kSafeAffinityFallback,
            "safe-affinity-fallback",
            "legacy-affinity-unavailable",
            std::nullopt,
            std::nullopt,
            std::size_t{1}};
  }

  std::vector<const PrequalifiedThreadBudgetRecord *> selected;
  selected.reserve(canonical.size());
  for (const auto kernel : canonical) {
    const PrequalifiedThreadBudgetRecord *match = nullptr;
    for (const auto &record : catalog) {
      if (!SameKey(record.key, profile, process_grid, kernel)) continue;
      if (match != nullptr) {
        throw sam::local::LocalInputError(
            "prequalified thread catalog contains an ambiguous exact key");
      }
      match = &record;
    }
    if (match == nullptr) {
      return {profile.thread_budget(),
              ThreadSelectionMode::kAuto,
              ThreadSelectionStatus::kSafeAffinityFallback,
              "safe-affinity-fallback",
              "legacy-prequalified-catalog-miss",
              std::nullopt,
              std::nullopt,
              std::size_t{1}};
    }
    selected.push_back(match);
  }

  std::size_t blas = std::numeric_limits<std::size_t>::max();
  std::size_t panel = std::numeric_limits<std::size_t>::max();
  std::size_t local = std::numeric_limits<std::size_t>::max();
  std::uint64_t fingerprint = kFnvOffset;
  for (const auto *record : selected) {
    ValidateQualifiedRecord(*record, profile);
    blas = std::min(blas, record->blas_threads);
    panel = std::min(panel, record->panel_compute_workers);
    local = std::min(local, record->fully_local_workers);
    HashWord(record->qualification_fingerprint, &fingerprint);
  }
  HashWord(blas, &fingerprint);
  HashWord(panel, &fingerprint);
  HashWord(local, &fingerprint);
  RankThreadBudget budget{profile.thread_budget().affinity_cpu_count,
                          blas,
                          panel,
                          local,
                          0,
                          true,
                          fingerprint == 0 ? UINT64_C(1) : fingerprint};
  std::ostringstream identity;
  identity << "prequalified:" << std::hex << std::setw(16)
           << std::setfill('0') << budget.fingerprint;
  return {budget,
          ThreadSelectionMode::kAuto,
          ThreadSelectionStatus::kQualified,
          identity.str(),
          "legacy-prequalified-catalog-match",
          std::nullopt,
          std::nullopt,
          std::nullopt};
}

}  // namespace sam::platform

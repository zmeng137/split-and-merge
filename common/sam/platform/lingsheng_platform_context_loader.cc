#include "benchmark/profiled_external_call.h"
#include "platform/lingsheng_platform_context_loader.h"

#include "json.hpp"
#include "local/local_errors.h"
#include "platform/thread_runtime_preflight.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <new>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sam::platform {
namespace {

using nlohmann::ordered_json;
constexpr std::size_t kMaximumContextBytes = 16U << 20U;

#if defined(SAM_LINGSHENG_PLATFORM_CONTEXT_TEST_HOOKS)
std::optional<std::size_t> g_observed_scheduler_allocation_limit_bytes;
#endif

void AppendExactField(std::string *identity, const std::string_view field) {
  identity->append(std::to_string(field.size()));
  identity->push_back(':');
  identity->append(field.data(), field.size());
}

[[noreturn]] void Unavailable(const char *message) {
  throw ProductPlatformUnavailable(message);
}

void RequireMpi(const int status, const char *message) {
  if (status != MPI_SUCCESS) throw sam::local::InternalFault(message);
}

void CollectiveRequire(const MPI_Comm world, const bool local_condition,
                       const char *message) {
  const int local_ok = local_condition ? 1 : 0;
  int all_ok = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kLingshengPlatformContextLoader,
        [&]() noexcept { return MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, world); }),
             "MPI_Allreduce(platform validation agreement) failed");
  if (all_ok == 0) throw ProductPlatformUnavailable(message);
}

std::optional<std::string> ReadBoundedExactBytes(
    const std::filesystem::path &path) {
  try {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) return std::nullopt;
    const std::streampos end = input.tellg();
    const auto end_offset = static_cast<std::streamoff>(end);
    if (end_offset < 0 ||
        static_cast<std::uintmax_t>(end_offset) > kMaximumContextBytes) {
      return std::nullopt;
    }
    const auto length = static_cast<std::size_t>(end_offset);
    std::string bytes(length, '\0');
    input.seekg(0, std::ios::beg);
    if (!input) return std::nullopt;
    if (length != 0) {
      input.read(bytes.data(), static_cast<std::streamsize>(length));
      if (input.gcount() != static_cast<std::streamsize>(length) ||
          input.bad() || input.fail()) {
        return std::nullopt;
      }
    }
    char extra = 0;
    input.read(&extra, 1);
    if (input.gcount() != 0 || input.bad()) return std::nullopt;
    return bytes;
  } catch (const std::exception &) {
    return std::nullopt;
  }
}

ssize_t ReadRetry(const int descriptor, void *buffer,
                  const std::size_t bytes) {
  ssize_t result = 0;
  do {
    result = ::read(descriptor, buffer, bytes);
  } while (result < 0 && errno == EINTR);
  return result;
}

void WriteAll(const int descriptor, const char *data, std::size_t size) {
  while (size != 0) {
    const ssize_t written = ::write(descriptor, data, size);
    if (written < 0 && errno == EINTR) continue;
    if (written <= 0) {
      throw std::system_error(errno, std::generic_category(),
                              "write product platform context");
    }
    data += written;
    size -= static_cast<std::size_t>(written);
  }
}

void CloseOnce(int *descriptor, const char *message) {
  const int owned = *descriptor;
  *descriptor = -1;
  if (owned >= 0 && ::close(owned) != 0) {
    throw std::system_error(errno, std::generic_category(), message);
  }
}

void SyncDirectory(const std::filesystem::path &directory) {
  int descriptor =
      ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (descriptor < 0) {
    throw std::system_error(errno, std::generic_category(),
                            "open product context parent directory");
  }
  try {
    if (::fsync(descriptor) != 0) {
      throw std::system_error(errno, std::generic_category(),
                              "fsync product context parent directory");
    }
    CloseOnce(&descriptor, "close product context parent directory");
  } catch (...) {
    if (descriptor >= 0) {
      const int ignored = descriptor;
      descriptor = -1;
      static_cast<void>(::close(ignored));
    }
    throw;
  }
}

#if defined(SAM_LINGSHENG_PLATFORM_CONTEXT_TEST_HOOKS)
bool InjectPublishFailure(const std::string_view phase) {
  const char *const injected = std::getenv("SAM_TEST_LINGSHENG_PUBLISH_FAILURE");
  return injected != nullptr && phase == injected;
}

bool InjectMaterializationFailure(const std::string_view phase) {
  const char *const injected =
      std::getenv("SAM_TEST_LINGSHENG_MATERIALIZATION_FAILURE");
  return injected != nullptr && phase == injected;
}
#else
bool InjectPublishFailure(std::string_view) { return false; }
bool InjectMaterializationFailure(std::string_view) { return false; }
#endif

std::vector<std::string> GatherStrings(const MPI_Comm world,
                                       const std::string &local,
                                       const char *message) {
  int world_size = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSize,
        sam::benchmark::ProfileSourceSite::kLingshengPlatformContextLoader,
        [&]() noexcept { return MPI_Comm_size(world, &world_size); }),
             "MPI_Comm_size(platform string gather) failed");
  const bool local_length_ok =
      local.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max());
  CollectiveRequire(world, local_length_ok, message);
  const int local_count = static_cast<int>(local.size());
  std::optional<std::vector<int>> counts;
  try {
    counts.emplace(static_cast<std::size_t>(world_size));
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, counts.has_value(),
                    "platform string-length allocation failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllgather,
        sam::benchmark::ProfileSourceSite::kLingshengPlatformContextLoader,
        [&]() noexcept { return MPI_Allgather(&local_count, 1, MPI_INT, counts->data(), 1, MPI_INT,
                           world); }),
             "MPI_Allgather(platform string lengths) failed");

  std::optional<std::vector<int>> displacements;
  try {
    displacements.emplace(counts->size());
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, displacements.has_value(),
                    "platform displacement allocation failed");
  std::size_t total = 0;
  bool representable = true;
  for (std::size_t index = 0; index < counts->size(); ++index) {
    if ((*counts)[index] < 0 ||
        total > static_cast<std::size_t>(std::numeric_limits<int>::max()) -
                    static_cast<std::size_t>((*counts)[index])) {
      representable = false;
      break;
    }
    (*displacements)[index] = static_cast<int>(total);
    total += static_cast<std::size_t>((*counts)[index]);
  }
  CollectiveRequire(world, representable, message);

  std::string gathered;
  bool allocated = true;
  try {
    gathered.resize(total);
  } catch (const std::exception &) {
    allocated = false;
  }
  CollectiveRequire(world, allocated,
                    "platform collective string allocation failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllgatherv,
        sam::benchmark::ProfileSourceSite::kLingshengPlatformContextLoader,
        [&]() noexcept { return MPI_Allgatherv(local.data(), local_count, MPI_CHAR,
                            gathered.data(), counts->data(),
                            displacements->data(), MPI_CHAR, world); }),
             "MPI_Allgatherv(platform strings) failed");

  std::optional<std::vector<std::string>> result;
  try {
    result.emplace();
    result->reserve(counts->size());
    for (std::size_t index = 0; index < counts->size(); ++index) {
      result->emplace_back(
          gathered.data() + (*displacements)[index],
          static_cast<std::size_t>((*counts)[index]));
    }
  } catch (const std::exception &) {
    result.reset();
  }
  CollectiveRequire(world, result.has_value(),
                    "platform gathered-string materialization failed");
  return std::move(*result);
}

std::string SerializeRankFacts(const DonauRankResourceFacts &facts) {
  ordered_json document = ordered_json::object();
  document["world_rank"] = facts.world_rank;
  document["node_id"] = facts.node_id;
  document["numa_id"] = facts.numa_id;
  document["allowed_cpu_ids"] = facts.allowed_cpu_ids;
  ordered_json memory = ordered_json::object();
  memory["source"] = facts.memory.source;
  memory["node_limit_bytes"] = facts.memory.node_limit_bytes;
  memory["reserved_bytes"] = facts.memory.reserved_bytes;
  memory["local_rank_count"] = facts.memory.local_rank_count;
  memory["budget_bytes"] = facts.memory.budget_bytes;
  memory["normalized_evidence_sha256"] =
      facts.memory.normalized_evidence_sha256;
  document["memory"] = std::move(memory);
  return document.dump();
}

DonauRankResourceFacts ParseRankFacts(const std::string &text) {
  const auto document = ordered_json::parse(text);
  const auto &memory = document.at("memory");
  return {document.at("world_rank").get<std::size_t>(),
          document.at("node_id").get<std::string>(),
          document.at("numa_id").get<std::size_t>(),
          document.at("allowed_cpu_ids").get<std::vector<std::size_t>>(),
          {memory.at("source").get<std::string>(),
           memory.at("node_limit_bytes").get<std::size_t>(),
           memory.at("reserved_bytes").get<std::size_t>(),
           memory.at("local_rank_count").get<std::size_t>(),
           memory.at("budget_bytes").get<std::size_t>(),
           memory.at("normalized_evidence_sha256").get<std::string>()}};
}

std::vector<DonauRankResourceFacts> GatherRankFacts(
    const MPI_Comm world, const DonauRankResourceFacts &local) {
  std::optional<std::string> serialized;
  try {
    serialized.emplace(SerializeRankFacts(local));
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, serialized.has_value(),
                    "Donau rank facts failed local encoding");
  const auto texts = GatherStrings(world, *serialized,
                                   "Donau rank facts are too large");
  std::optional<std::vector<DonauRankResourceFacts>> parsed;
  try {
    std::vector<DonauRankResourceFacts> result;
    result.reserve(texts.size());
    for (const auto &text : texts) result.push_back(ParseRankFacts(text));
    parsed.emplace(std::move(result));
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, parsed.has_value(),
                    "Donau rank facts failed collective decoding");
  return std::move(*parsed);
}

std::string SerializeThreadSelection(
    const RankThreadBudgetSelection &selection) {
  ordered_json document = ordered_json::object();
  document["affinity_cpu_count"] = selection.budget.affinity_cpu_count;
  document["blas_threads"] = selection.budget.blas_threads;
  document["panel_compute_workers"] =
      selection.budget.panel_compute_workers;
  document["fully_local_workers"] = selection.budget.fully_local_workers;
  document["progress_threads"] = selection.budget.progress_threads;
  document["local_affinity_disjoint"] =
      selection.budget.local_affinity_disjoint;
  document["fingerprint"] = selection.budget.fingerprint;
  document["requested_mode"] =
      selection.requested_mode == ThreadSelectionMode::kAuto ? "auto"
                                                              : "manual";
  switch (selection.status) {
    case ThreadSelectionStatus::kQualified:
      document["status"] = "qualified";
      break;
    case ThreadSelectionStatus::kManual:
      document["status"] = "manual";
      break;
    case ThreadSelectionStatus::kSafeAffinityFallback:
      document["status"] = "safe-affinity-fallback";
      break;
  }
  document["selection_identity"] = selection.selection_identity;
  document["reason"] = selection.reason;
  document["catalog_sha256"] = selection.catalog_sha256.has_value()
                                   ? ordered_json(*selection.catalog_sha256)
                                   : ordered_json(nullptr);
  document["manual_threads"] = selection.manual_threads.has_value()
                                   ? ordered_json(*selection.manual_threads)
                                   : ordered_json(nullptr);
  document["fallback_threads"] = selection.fallback_threads.has_value()
                                     ? ordered_json(*selection.fallback_threads)
                                     : ordered_json(nullptr);
  return document.dump();
}

RankThreadBudgetSelection ParseThreadSelection(const std::string &text) {
  const auto document = ordered_json::parse(text);
  const std::string mode = document.at("requested_mode").get<std::string>();
  const std::string status = document.at("status").get<std::string>();
  ThreadSelectionMode requested_mode;
  if (mode == "auto") {
    requested_mode = ThreadSelectionMode::kAuto;
  } else if (mode == "manual") {
    requested_mode = ThreadSelectionMode::kManual;
  } else {
    throw std::invalid_argument("unsupported thread selection mode");
  }
  ThreadSelectionStatus parsed_status;
  if (status == "qualified") {
    parsed_status = ThreadSelectionStatus::kQualified;
  } else if (status == "manual") {
    parsed_status = ThreadSelectionStatus::kManual;
  } else if (status == "safe-affinity-fallback") {
    parsed_status = ThreadSelectionStatus::kSafeAffinityFallback;
  } else {
    throw std::invalid_argument("unsupported thread selection status");
  }
  const auto optional_string = [&](const char *key) {
    return document.at(key).is_null()
               ? std::optional<std::string>{}
               : std::optional<std::string>{
                     document.at(key).get<std::string>()};
  };
  const auto optional_size = [&](const char *key) {
    return document.at(key).is_null()
               ? std::optional<std::size_t>{}
               : std::optional<std::size_t>{
                     document.at(key).get<std::size_t>()};
  };
  return {{document.at("affinity_cpu_count").get<std::size_t>(),
           document.at("blas_threads").get<std::size_t>(),
           document.at("panel_compute_workers").get<std::size_t>(),
           document.at("fully_local_workers").get<std::size_t>(),
           document.at("progress_threads").get<std::size_t>(),
           document.at("local_affinity_disjoint").get<bool>(),
           document.at("fingerprint").get<std::uint64_t>()},
          requested_mode,
          parsed_status,
          document.at("selection_identity").get<std::string>(),
          document.at("reason").get<std::string>(),
          optional_string("catalog_sha256"),
          optional_size("manual_threads"),
          optional_size("fallback_threads")};
}

std::vector<RankThreadBudgetSelection> GatherThreadSelections(
    const MPI_Comm world, const RankThreadBudgetSelection &local) {
  std::optional<std::string> serialized;
  try {
    serialized.emplace(SerializeThreadSelection(local));
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, serialized.has_value(),
                    "thread selection failed local encoding");
  const auto texts = GatherStrings(world, *serialized,
                                   "thread selection receipt is too large");
  std::optional<std::vector<RankThreadBudgetSelection>> parsed;
  try {
    std::vector<RankThreadBudgetSelection> result;
    result.reserve(texts.size());
    for (const auto &text : texts) result.push_back(ParseThreadSelection(text));
    parsed.emplace(std::move(result));
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, parsed.has_value(),
                    "thread selections failed collective decoding");
  return std::move(*parsed);
}

void ValidateCompiledDescriptor(
    const CompiledProductPlatformDescriptor &compiled) {
  if (compiled.identity.kind == CompiledProductPlatformKind::kLegacyGeneric) {
    if (compiled.provider.has_value() || compiled.build.has_value() ||
        !compiled.identity.provider_fingerprint.empty() ||
        !compiled.identity.build_fingerprint.empty()) {
      Unavailable("legacy compiled descriptor contains product identity data");
    }
    return;
  }
  if (compiled.identity.kind !=
          CompiledProductPlatformKind::kLingShengProviderBuild ||
      !compiled.provider.has_value() || !compiled.build.has_value()) {
    Unavailable("compiled product descriptor is incomplete");
  }
  const auto &provider_input = *compiled.provider;
  const auto &build_input = *compiled.build;
  if (compiled.identity.provider_fingerprint !=
          provider_input.provider_fingerprint ||
      compiled.identity.build_fingerprint != build_input.build_fingerprint ||
      build_input.provider_fingerprint != provider_input.provider_fingerprint) {
    Unavailable("compiled descriptor fingerprints are not byte-identical");
  }
  const auto provider = VerifyProviderIdentity(provider_input);
  const auto build = VerifyProductPlatformBuildIdentity(build_input, provider);
  if (provider.fingerprint() != compiled.identity.provider_fingerprint ||
      build.fingerprint() != compiled.identity.build_fingerprint) {
    Unavailable("compiled descriptor fingerprints failed canonical verification");
  }
}

void MatchCompiledIdentity(
    const VerifiedProviderIdentity &provider,
    const ProductPlatformBuildIdentity &build,
    const CompiledProductPlatformDescriptor &compiled) {
  if (compiled.identity.kind !=
          CompiledProductPlatformKind::kLingShengProviderBuild ||
      provider.fingerprint() != compiled.identity.provider_fingerprint ||
      build.fingerprint() != compiled.identity.build_fingerprint ||
      build.provider_fingerprint() != compiled.identity.provider_fingerprint) {
    Unavailable("product context differs from compiled LingSheng identity");
  }
}

void MatchRankFacts(
    const VerifiedCompleteProductPlatformContext &context,
    std::vector<DonauRankResourceFacts> rank_facts) {
  if (rank_facts.size() != context.quota().rank_count()) {
    Unavailable("live Donau rank count differs from complete context");
  }
  std::sort(rank_facts.begin(), rank_facts.end(),
            [](const auto &left, const auto &right) {
              return left.world_rank < right.world_rank;
            });
  std::map<std::string, std::set<std::size_t>> cpus_by_node;
  std::map<std::string, std::size_t> ranks_by_node;
  for (const auto &allocation : context.quota().allocations()) {
    ++ranks_by_node[allocation.node_id];
  }
  for (std::size_t rank = 0; rank < rank_facts.size(); ++rank) {
    const auto &facts = rank_facts[rank];
    ValidateDonauMemoryEvidence(facts.memory);
    if (facts.world_rank != rank || facts.allowed_cpu_ids.empty() ||
        facts.memory.local_rank_count != ranks_by_node[facts.node_id]) {
      Unavailable("live Donau rank shape differs from complete context");
    }
    auto &node_cpus = cpus_by_node[facts.node_id];
    for (const auto cpu : facts.allowed_cpu_ids) {
      if (!node_cpus.insert(cpu).second) {
        Unavailable("live Donau ranks overlap CPUs on one node");
      }
    }
  }

  const auto &allocations = context.quota().allocations();
  const auto &memory = context.memory_evidence();
  if (allocations.size() != rank_facts.size() ||
      memory.size() != rank_facts.size()) {
    Unavailable("complete context rank evidence is incomplete");
  }
  for (std::size_t rank = 0; rank < rank_facts.size(); ++rank) {
    const auto &facts = rank_facts[rank];
    const auto &allocation = allocations[rank];
    const auto &memory_record = memory[rank];
    const auto node = std::find_if(
        context.inventory().nodes().begin(), context.inventory().nodes().end(),
        [&](const auto &item) { return item.node_id == facts.node_id; });
    if (allocation.world_rank != rank || allocation.node_id != facts.node_id ||
        allocation.numa_id != facts.numa_id ||
        allocation.exclusive_cpu_ids != facts.allowed_cpu_ids ||
        allocation.ddr_quota_bytes != facts.memory.budget_bytes ||
        memory_record.world_rank != rank ||
        memory_record.source != facts.memory.source ||
        memory_record.budget_bytes != facts.memory.budget_bytes ||
        memory_record.normalized_evidence_sha256 !=
            facts.memory.normalized_evidence_sha256 ||
        node == context.inventory().nodes().end() ||
        node->ddr_bytes != facts.memory.node_limit_bytes) {
      Unavailable("live Donau node/rank/CPU/NUMA/memory facts drifted");
    }
  }
}

bool ThreadSelectionsMatchContext(
    const VerifiedCompleteProductPlatformContext &context,
    const std::vector<RankThreadBudgetSelection> &selections) {
  const auto &policy = context.thread_policy();
  if (selections.size() != context.placement().ranks().size() ||
      policy.rank_budgets.size() != selections.size()) {
    return false;
  }
  for (std::size_t rank = 0; rank < selections.size(); ++rank) {
    const auto &selection = selections[rank];
    const auto &record = policy.rank_budgets[rank];
    const bool manual = policy.mode == "manual";
    const bool intent_matches = manual
        ? selection.requested_mode == ThreadSelectionMode::kManual &&
              selection.status == ThreadSelectionStatus::kManual &&
              selection.manual_threads == policy.blas_threads &&
              !selection.fallback_threads.has_value() &&
              selection.selection_identity ==
                  "manual:" + std::to_string(policy.blas_threads)
        : selection.requested_mode == ThreadSelectionMode::kAuto &&
              selection.status == ThreadSelectionStatus::kSafeAffinityFallback &&
              !selection.manual_threads.has_value() &&
              selection.fallback_threads == std::size_t{1} &&
              selection.selection_identity == "safe-affinity-fallback";
    if (!intent_matches ||
        selection.reason.empty() || selection.catalog_sha256.has_value() ||
        !selection.budget.local_affinity_disjoint ||
        selection.budget.affinity_cpu_count != record.affinity_cpu_count ||
        selection.budget.blas_threads != policy.blas_threads ||
        selection.budget.panel_compute_workers !=
            record.panel_compute_workers ||
        selection.budget.fully_local_workers != record.fully_local_workers ||
        selection.budget.progress_threads != policy.progress_threads ||
        selection.budget.fingerprint != record.fingerprint ||
        record.world_rank != rank || record.qualified ||
        record.selection_identity != selection.selection_identity) {
      return false;
    }
  }
  return true;
}

bool ThreadSelectionsMatchExternalPreflight(
    const VerifiedCompleteProductPlatformContext &context,
    const std::vector<RankThreadBudgetSelection> &selections) {
  if (selections.size() != context.placement().ranks().size() ||
      selections.empty()) {
    return false;
  }
  const auto &first = selections.front();
  std::string prefix;
  switch (first.status) {
    case ThreadSelectionStatus::kQualified:
      prefix = "qualified:";
      break;
    case ThreadSelectionStatus::kManual:
      prefix = "manual:";
      break;
    case ThreadSelectionStatus::kSafeAffinityFallback:
      prefix = "safe-affinity-fallback:";
      break;
  }
  if (first.selection_identity.rfind(prefix, 0) != 0) return false;
  for (std::size_t rank = 0; rank < selections.size(); ++rank) {
    const auto &selection = selections[rank];
    const auto &allocation = context.placement().ranks()[rank];
    const std::size_t affinity = allocation.exclusive_cpu_ids().size();
    if (selection.requested_mode != first.requested_mode ||
        selection.status != first.status ||
        selection.selection_identity != first.selection_identity ||
        selection.reason != first.reason ||
        selection.catalog_sha256 != first.catalog_sha256 ||
        selection.manual_threads != first.manual_threads ||
        selection.fallback_threads != first.fallback_threads ||
        selection.budget.blas_threads != first.budget.blas_threads ||
        selection.budget.panel_compute_workers !=
            first.budget.panel_compute_workers ||
        selection.budget.fully_local_workers !=
            first.budget.fully_local_workers ||
        selection.budget.progress_threads != 0 ||
        !selection.budget.local_affinity_disjoint ||
        selection.budget.affinity_cpu_count != affinity ||
        selection.budget.blas_threads >= affinity ||
        selection.budget.panel_compute_workers >= affinity ||
        selection.budget.fully_local_workers >= affinity ||
        selection.budget.fingerprint == 0) {
      return false;
    }
  }
  return true;
}

}  // namespace

#if defined(SAM_LINGSHENG_PLATFORM_CONTEXT_TEST_HOOKS)
void ResetPlatformContextSchedulerLimitObservationForTest() noexcept {
  g_observed_scheduler_allocation_limit_bytes.reset();
}

std::optional<std::size_t>
PlatformContextSchedulerLimitObservationForTest() noexcept {
  return g_observed_scheduler_allocation_limit_bytes;
}
#endif

CollectiveProductPlatformValidationCandidate::
    CollectiveProductPlatformValidationCandidate(
        CollectiveProductPlatformValidationCandidate &&other) noexcept
    : validation_(std::move(other.validation_)) {}

CollectiveProductPlatformValidationCandidate &
CollectiveProductPlatformValidationCandidate::operator=(
    CollectiveProductPlatformValidationCandidate &&other) noexcept {
  if (this != &other) validation_ = std::move(other.validation_);
  return *this;
}

const ProductPlatformValidation &
CollectiveProductPlatformValidationCandidate::validation_value() const {
  if (!validation_) {
    throw std::logic_error(
        "moved-from platform validation candidate has no validation");
  }
  return *validation_;
}

ProductPlatformValidationKind
CollectiveProductPlatformValidationCandidate::kind() const {
  return validation_value().kind();
}

const std::string &
CollectiveProductPlatformValidationCandidate::legacy_manifest() const {
  return validation_value().legacy_manifest();
}

const VerifiedCompleteProductPlatformContext &
CollectiveProductPlatformValidationCandidate::complete_context() const {
  return validation_value().complete_context();
}

PreparedProductPlatformValidation::PreparedProductPlatformValidation(
    PreparedProductPlatformValidation &&other) noexcept
    : kind_(other.kind_),
      authorized_(other.authorized_),
      validation_(std::move(other.validation_)),
      thread_selection_(std::move(other.thread_selection_)),
      validation_identity_(std::move(other.validation_identity_)) {
  other.ResetMovedFrom();
}

PreparedProductPlatformValidation &
PreparedProductPlatformValidation::operator=(
    PreparedProductPlatformValidation &&other) noexcept {
  if (this != &other) {
    kind_ = other.kind_;
    authorized_ = other.authorized_;
    validation_ = std::move(other.validation_);
    thread_selection_ = std::move(other.thread_selection_);
    validation_identity_ = std::move(other.validation_identity_);
    other.ResetMovedFrom();
  }
  return *this;
}

void PreparedProductPlatformValidation::ResetMovedFrom() noexcept {
  kind_ = PreparedProductPlatformValidationKind::kNone;
  authorized_ = false;
  validation_.reset();
  thread_selection_ = {};
  validation_identity_.clear();
}

const VerifiedCompleteProductPlatformContext &
PreparedProductPlatformValidation::complete_context() const {
  if (!formal_product_execution_authorized() ||
      kind_ != PreparedProductPlatformValidationKind::
                   kCompleteProductPlatformContext) {
    throw std::logic_error(
        "prepared validation does not contain a complete context");
  }
  return validation_->complete_context();
}

const ProductPlatformThreadSelectionReceipt &
PreparedProductPlatformValidation::thread_selection() const {
  if (!formal_product_execution_authorized()) {
    throw std::logic_error(
        "unprepared validation does not contain a thread receipt");
  }
  return thread_selection_;
}

CollectiveProductPlatformValidationCandidate
BuildCollectiveProductPlatformValidationCandidate(
    const MPI_Comm world, const ProductPlatformValidation &validation,
    const CompiledProductPlatformDescriptor &compiled,
    const std::vector<DonauRankResourceFacts> &rank_facts) {
  if (world == MPI_COMM_NULL) {
    throw sam::local::LocalInputError(
        "platform candidate construction requires an MPI communicator");
  }
  std::optional<std::shared_ptr<const ProductPlatformValidation>> handle;
  try {
    ValidateCompiledDescriptor(compiled);
    switch (validation.kind()) {
      case ProductPlatformValidationKind::kLegacyGenericMpiQualification:
        if (compiled.identity.kind !=
            CompiledProductPlatformKind::kLegacyGeneric) {
          Unavailable("legacy validation requires the legacy compiled kind");
        }
        if (!rank_facts.empty()) {
          Unavailable("legacy validation cannot consume Donau rank facts");
        }
        break;
      case ProductPlatformValidationKind::kProductPlatformContext:
        MatchCompiledIdentity(validation.context().provider(),
                              validation.context().build(), compiled);
        if (!rank_facts.empty()) {
          Unavailable("v1 product context cannot consume Donau rank facts");
        }
        break;
      case ProductPlatformValidationKind::kCompleteProductPlatformContext:
        MatchCompiledIdentity(validation.complete_context().provider(),
                              validation.complete_context().build(), compiled);
        MatchRankFacts(validation.complete_context(), rank_facts);
        break;
    }
    if (InjectMaterializationFailure("candidate")) {
      throw std::bad_alloc();
    }
    handle.emplace(std::make_shared<const ProductPlatformValidation>(
        validation));
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, handle.has_value(),
                    "platform validation candidate materialization failed");
  return CollectiveProductPlatformValidationCandidate(
      std::move(*handle));
}

CollectiveProductPlatformValidationCandidate
LoadCollectiveProductPlatformValidationCandidate(
    const MPI_Comm world, const std::filesystem::path &path,
    const std::optional<std::size_t> scheduler_allocation_limit_bytes,
    const std::optional<std::size_t> requested_cap_bytes_per_rank,
    const ProductPlatformLiveQualificationVerifier* live_verifier) {
#if defined(SAM_LINGSHENG_PLATFORM_CONTEXT_TEST_HOOKS)
  g_observed_scheduler_allocation_limit_bytes =
      scheduler_allocation_limit_bytes;
#endif
  if (world == MPI_COMM_NULL) {
    throw sam::local::LocalInputError(
        "platform context loading requires an MPI communicator");
  }
  int rank = 0;
  int world_size = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommRank,
        sam::benchmark::ProfileSourceSite::kLingshengPlatformContextLoader,
        [&]() noexcept { return MPI_Comm_rank(world, &rank); }),
             "MPI_Comm_rank(platform context load) failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSize,
        sam::benchmark::ProfileSourceSite::kLingshengPlatformContextLoader,
        [&]() noexcept { return MPI_Comm_size(world, &world_size); }),
             "MPI_Comm_size(platform context load) failed");

  std::optional<std::string> arguments_identity;
  try {
    arguments_identity.emplace();
    AppendExactField(&*arguments_identity, path.string());
    AppendExactField(
        &*arguments_identity,
        scheduler_allocation_limit_bytes.has_value()
            ? "scheduler:" +
                  std::to_string(*scheduler_allocation_limit_bytes)
            : "scheduler:none");
    AppendExactField(
        &*arguments_identity,
        requested_cap_bytes_per_rank.has_value()
            ? "cap:" + std::to_string(*requested_cap_bytes_per_rank)
            : "cap:none");
    AppendExactField(&*arguments_identity, live_verifier
        ? "live:" + std::to_string(live_verifier->fingerprint()) : "live:none");
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, arguments_identity.has_value(),
                    "platform loader arguments could not be encoded");
  const auto argument_identities = GatherStrings(
      world, *arguments_identity, "platform loader arguments are too large");
  const bool same_arguments = std::all_of(
      argument_identities.begin(), argument_identities.end(),
      [&](const auto &identity) { return identity == *arguments_identity; });
  CollectiveRequire(world, same_arguments,
                    "platform loader arguments differ across ranks");

  std::string document;
  bool root_read = rank != 0;
  if (rank == 0) {
    auto bytes = ReadBoundedExactBytes(path);
    root_read = bytes.has_value();
    if (bytes.has_value()) document = std::move(*bytes);
  }
  CollectiveRequire(world, rank != 0 || root_read,
                    "rank 0 could not read the platform context");

  std::uint64_t length = rank == 0 ? document.size() : 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kLingshengPlatformContextLoader,
        [&]() noexcept { return MPI_Bcast(&length, 1, MPI_UINT64_T, 0, world); }),
             "MPI_Bcast(platform context length) failed");
  bool allocated = length <= kMaximumContextBytes &&
                   length <= std::string{}.max_size();
  if (rank != 0 && allocated) {
    try {
      document.resize(static_cast<std::size_t>(length));
    } catch (const std::bad_alloc &) {
      allocated = false;
    }
  }
  CollectiveRequire(world, allocated,
                    "platform context length exceeds rank capacity");
  std::size_t offset = 0;
  while (offset < document.size()) {
    const auto chunk = static_cast<int>(std::min<std::size_t>(
        document.size() - offset,
        static_cast<std::size_t>(std::numeric_limits<int>::max())));
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kLingshengPlatformContextLoader,
        [&]() noexcept { return MPI_Bcast(document.data() + offset, chunk, MPI_CHAR, 0, world); }),
               "MPI_Bcast(platform context bytes) failed");
    offset += static_cast<std::size_t>(chunk);
  }

  std::optional<CompiledProductPlatformDescriptor> compiled;
  try {
    compiled.emplace(ReadCompiledProductPlatformDescriptor());
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, compiled.has_value(),
                    "compiled product descriptor is unavailable");
  std::optional<ProductPlatformValidation> validation;
  if (live_verifier == nullptr) {
    try {
      validation.emplace(VerifyProductPlatformValidationDocument(
          document,
          {compiled->identity.provider_fingerprint,
           compiled->identity.build_fingerprint,
           static_cast<std::size_t>(world_size)}));
    } catch (const std::exception &) {
    }
    CollectiveRequire(world, validation.has_value(),
                      "platform context failed canonical verification");
  }

  std::vector<DonauRankResourceFacts> rank_facts;
  if (live_verifier != nullptr || validation->kind() ==
      ProductPlatformValidationKind::kCompleteProductPlatformContext) {
    std::optional<DonauRankResourceFacts> local_facts;
#if defined(SAM_LINGSHENG_PLATFORM_CONTEXT_TEST_HOOKS)
    const char *const injected_text =
        std::getenv("SAM_TEST_LINGSHENG_RANK_FACTS_JSON");
    const int local_injected = injected_text != nullptr ? 1 : 0;
    int minimum_injected = 0;
    int maximum_injected = 0;
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kLingshengPlatformContextLoader,
        [&]() noexcept { return MPI_Allreduce(&local_injected, &minimum_injected, 1, MPI_INT,
                             MPI_MIN, world); }),
               "MPI_Allreduce(test fact injection minimum) failed");
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kLingshengPlatformContextLoader,
        [&]() noexcept { return MPI_Allreduce(&local_injected, &maximum_injected, 1, MPI_INT,
                             MPI_MAX, world); }),
               "MPI_Allreduce(test fact injection maximum) failed");
    CollectiveRequire(world, minimum_injected == maximum_injected,
                      "test fact injection differs across ranks");
    if (local_injected != 0) {
      try {
        local_facts.emplace(ParseRankFacts(injected_text));
      } catch (const std::exception &) {
      }
    } else {
#endif
    try {
      local_facts.emplace(DiscoverDonauRankResourceFacts(
          world, scheduler_allocation_limit_bytes,
          requested_cap_bytes_per_rank));
    } catch (const std::exception &) {
    }
#if defined(SAM_LINGSHENG_PLATFORM_CONTEXT_TEST_HOOKS)
    }
#endif
    CollectiveRequire(world, local_facts.has_value(),
                      "live Donau resource discovery failed");
    rank_facts = GatherRankFacts(world, *local_facts);
  }

  if (live_verifier != nullptr) {
    std::optional<VerifiedGenericMpiQualification> authority;
    try {
      authority.emplace(live_verifier->Verify(*compiled, rank_facts));
      validation.emplace(VerifyProductPlatformValidationDocument(
          document, {compiled->identity.provider_fingerprint,
                     compiled->identity.build_fingerprint,
                     static_cast<std::size_t>(world_size), &*authority}));
    } catch (const std::exception &) {
    }
    CollectiveRequire(world, validation.has_value(),
                      "live qualification or bound platform context failed verification");
  }

  std::optional<CollectiveProductPlatformValidationCandidate> candidate;
  try {
    candidate.emplace(BuildCollectiveProductPlatformValidationCandidate(
        world, *validation, *compiled, rank_facts));
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, candidate.has_value(),
                    "platform context differs from compiled or live facts");
  return std::move(*candidate);
}

PreparedProductPlatformValidation FinalizeProductPlatformValidation(
    const MPI_Comm world,
    const CollectiveProductPlatformValidationCandidate &candidate,
    const RankThreadBudgetSelection &local_thread_selection) {
  if (world == MPI_COMM_NULL) {
    throw sam::local::LocalInputError(
        "platform validation finalization requires an MPI communicator");
  }
  const int local_kind = static_cast<int>(candidate.kind());
  int minimum_kind = 0;
  int maximum_kind = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kLingshengPlatformContextLoader,
        [&]() noexcept { return MPI_Allreduce(&local_kind, &minimum_kind, 1, MPI_INT, MPI_MIN,
                           world); }),
             "MPI_Allreduce(platform candidate minimum kind) failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kLingshengPlatformContextLoader,
        [&]() noexcept { return MPI_Allreduce(&local_kind, &maximum_kind, 1, MPI_INT, MPI_MAX,
                           world); }),
             "MPI_Allreduce(platform candidate maximum kind) failed");
  if (minimum_kind != maximum_kind) {
    throw ProductPlatformUnavailable(
        "platform candidate kind differs across ranks");
  }
  if (candidate.kind() ==
      ProductPlatformValidationKind::kProductPlatformContext) {
    CollectiveRequire(world, false,
                      "v1 product context cannot become prepared authority");
  }

  const auto selections = GatherThreadSelections(world, local_thread_selection);
  if (candidate.kind() ==
      ProductPlatformValidationKind::kLegacyGenericMpiQualification) {
    const auto identities = GatherStrings(
        world, candidate.legacy_manifest(),
        "legacy validation manifest is too large");
    const bool same_manifest = std::all_of(
        identities.begin(), identities.end(), [&](const auto &identity) {
          return identity == candidate.legacy_manifest();
        });
    CollectiveRequire(world, same_manifest,
                      "legacy validation differs across ranks");
    std::optional<PreparedProductPlatformValidation> prepared;
    try {
      if (InjectMaterializationFailure("prepared")) {
        throw std::bad_alloc();
      }
      ProductPlatformThreadSelectionReceipt receipt = local_thread_selection;
      PreparedProductPlatformValidation value(
          PreparedProductPlatformValidationKind::
              kLegacyGenericMpiQualification,
          true, candidate.validation_, std::move(receipt),
          candidate.legacy_manifest());
      prepared.emplace(std::move(value));
    } catch (const std::exception &) {
    }
    CollectiveRequire(world, prepared.has_value(),
                      "legacy prepared authority materialization failed");
    return std::move(*prepared);
  }

  int world_size = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSize,
        sam::benchmark::ProfileSourceSite::kLingshengPlatformContextLoader,
        [&]() noexcept { return MPI_Comm_size(world, &world_size); }),
             "MPI_Comm_size(platform finalization) failed");
  const auto &context = candidate.complete_context();
  const auto identities = GatherStrings(world, context.fingerprint(),
                                        "context identity is too large");
  const bool same_context = std::all_of(
      identities.begin(), identities.end(), [&](const auto &identity) {
        return identity == context.fingerprint();
      });
  const bool matches = world_size == static_cast<int>(
                                          context.placement().ranks().size()) &&
                       same_context &&
                       ThreadSelectionsMatchContext(context, selections);
  CollectiveRequire(world, matches,
                    "collective thread selection differs from v2 context");
  std::optional<PreparedProductPlatformValidation> prepared;
  try {
    if (InjectMaterializationFailure("prepared")) {
      throw std::bad_alloc();
    }
    ProductPlatformThreadSelectionReceipt receipt = local_thread_selection;
    PreparedProductPlatformValidation value(
        PreparedProductPlatformValidationKind::
            kCompleteProductPlatformContext,
        true, candidate.validation_, std::move(receipt),
        context.fingerprint());
    prepared.emplace(std::move(value));
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, prepared.has_value(),
                    "complete prepared authority materialization failed");
  return std::move(*prepared);
}

PreparedProductPlatformValidation FinalizeProductPlatformValidation(
    const MPI_Comm world,
    const CollectiveProductPlatformValidationCandidate &candidate,
    const VerifiedThreadRuntimePreflight &thread_preflight) {
  if (world == MPI_COMM_NULL) {
    throw sam::local::LocalInputError(
        "platform validation finalization requires an MPI communicator");
  }
  const bool complete =
      candidate.kind() ==
          ProductPlatformValidationKind::kCompleteProductPlatformContext &&
      thread_preflight.complete_context_fingerprint() ==
          candidate.complete_context().fingerprint();
  CollectiveRequire(world, complete,
                    "external thread preflight is detached from context");

  const std::string &authority_identity =
      thread_preflight.canonical_authority();
  const auto identities = GatherStrings(
      world, authority_identity,
      "external thread preflight identity is too large");
  const bool same_authority = std::all_of(
      identities.begin(), identities.end(), [&](const auto &value) {
        return value == authority_identity;
      });
  const auto selections =
      GatherThreadSelections(world, thread_preflight.selection());
  int world_size = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSize,
        sam::benchmark::ProfileSourceSite::kLingshengPlatformContextLoader,
        [&]() noexcept { return MPI_Comm_size(world, &world_size); }),
             "MPI_Comm_size(external thread finalization) failed");
  const bool matches =
      world_size == static_cast<int>(candidate.complete_context()
                                         .placement()
                                         .ranks()
                                         .size()) &&
      same_authority &&
      ThreadSelectionsMatchExternalPreflight(candidate.complete_context(),
                                             selections);
  CollectiveRequire(world, matches,
                    "collective external thread preflight is invalid");

  std::optional<PreparedProductPlatformValidation> prepared;
  try {
    if (InjectMaterializationFailure("prepared")) throw std::bad_alloc();
    ProductPlatformThreadSelectionReceipt receipt =
        thread_preflight.selection();
    PreparedProductPlatformValidation value(
        PreparedProductPlatformValidationKind::
            kCompleteProductPlatformContext,
        true, candidate.validation_, std::move(receipt),
        candidate.complete_context().fingerprint());
    prepared.emplace(std::move(value));
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, prepared.has_value(),
                    "external prepared authority materialization failed");
  return std::move(*prepared);
}

void PublishProductPlatformContextDocumentExclusive(
    const std::filesystem::path &path, const std::string_view document) {
  const auto parent = path.parent_path().empty()
                          ? std::filesystem::path(".")
                          : path.parent_path();
  int descriptor =
      ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
             S_IRUSR | S_IWUSR);
  if (descriptor < 0) {
    throw std::system_error(errno, std::generic_category(),
                            "exclusive create product platform context");
  }
  bool owns_path = true;
  try {
    if (InjectPublishFailure("write")) {
      const std::size_t partial = document.size() / 2U;
      WriteAll(descriptor, document.data(), partial);
      throw std::runtime_error("injected product context short write");
    }
    WriteAll(descriptor, document.data(), document.size());
    if (InjectPublishFailure("fsync")) {
      throw std::runtime_error("injected product context fsync failure");
    }
    if (::fsync(descriptor) != 0) {
      throw std::system_error(errno, std::generic_category(),
                              "fsync product platform context");
    }
    CloseOnce(&descriptor, "close product platform context");

    descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (descriptor < 0) {
      throw std::system_error(errno, std::generic_category(),
                              "open product context readback");
    }
    std::string readback(document.size(), '\0');
    std::size_t offset = 0;
    while (offset != readback.size()) {
      const ssize_t count = ReadRetry(
          descriptor, readback.data() + offset, readback.size() - offset);
      if (count <= 0) {
        throw std::system_error(errno, std::generic_category(),
                                "read product context readback");
      }
      offset += static_cast<std::size_t>(count);
    }
    char extra = 0;
    const ssize_t extra_count = ReadRetry(descriptor, &extra, 1);
    if (InjectPublishFailure("readback") || extra_count != 0 ||
        readback != document) {
      throw std::runtime_error("product context readback differs");
    }
    CloseOnce(&descriptor, "close product context readback");
    if (InjectPublishFailure("dirsync")) {
      throw std::runtime_error("injected product context directory sync failure");
    }
    SyncDirectory(parent);
    owns_path = false;
  } catch (...) {
    if (descriptor >= 0) {
      const int owned_descriptor = descriptor;
      descriptor = -1;
      static_cast<void>(::close(owned_descriptor));
    }
    if (owns_path) {
      const int unlink_status = ::unlink(path.c_str());
      const int unlink_error = errno;
      try {
        SyncDirectory(parent);
      } catch (...) {
        if (unlink_status != 0) {
          throw std::system_error(unlink_error, std::generic_category(),
                                  "cleanup owned product context");
        }
        throw;
      }
      if (unlink_status != 0) {
        throw std::system_error(unlink_error, std::generic_category(),
                                "cleanup owned product context");
      }
    }
    throw;
  }
}

}  // namespace sam::platform

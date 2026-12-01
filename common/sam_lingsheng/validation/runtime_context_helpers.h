#include "sam_lingsheng/validation/planned_filesystem.h"
#include "app/sam_job_contract.h"
#include "contracts/sha256.h"
#include "contracts/strict_json.h"
#include "json.hpp"
#include "local/local_errors.h"
#include "platform/complete_product_platform_context.h"
#include "platform/donau_resource_facts.h"
#include "platform/generic_mpi_qualification.h"
#include "platform/generic_mpi_runtime_profile.h"
#include "platform/lingsheng_platform_context_loader.h"
#include "platform/manual_rank_thread_budget.h"
#include "platform/product_platform_build_identity.h"
#include "platform/product_platform_context.h"
#include "platform/shared_filesystem_qualification.h"
#include "resource/resource_inventory.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <new>
#include <numeric>
#include <optional>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

// Actual launch metadata helpers. Fixed numerical fixtures live in sam_test.
namespace {
using nlohmann::ordered_json;
void RequireMpi(const int status, const char *message) {
  if (status != MPI_SUCCESS) throw sam::local::InternalFault(message);
}

void CollectiveRequire(const MPI_Comm world, const bool local_condition,
                       const char *message) {
  const int local_ok = local_condition ? 1 : 0;
  int all_ok = 0;
  RequireMpi(MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, world),
             "MPI_Allreduce(LingSheng context producer) failed");
  if (all_ok == 0) throw sam::local::LocalInputError(message);
}

std::string SerializeRawArguments(const int argc, char **argv) {
  std::string identity = std::to_string(argc) + ":";
  for (int index = 0; index < argc; ++index) {
    const std::string_view argument(argv[index]);
    identity += std::to_string(argument.size());
    identity.push_back(':');
    identity.append(argument.data(), argument.size());
  }
  return identity;
}

std::string Sha256(const std::string &value) {
  return sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t *>(value.data()), value.size()));
}

std::vector<std::string> GatherStrings(const MPI_Comm world,
                                       const std::string &local) {
  int world_size = 0;
  RequireMpi(MPI_Comm_size(world, &world_size),
             "MPI_Comm_size(LingSheng string gather) failed");
  CollectiveRequire(
      world,
      local.size() <=
          static_cast<std::size_t>(std::numeric_limits<int>::max()),
      "LingSheng producer evidence is too large");
  const int local_count = static_cast<int>(local.size());
  std::optional<std::vector<int>> counts;
  try {
    counts.emplace(static_cast<std::size_t>(world_size));
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, counts.has_value(),
                    "LingSheng string-length allocation failed");
  RequireMpi(MPI_Allgather(&local_count, 1, MPI_INT, counts->data(), 1, MPI_INT,
                           world),
             "MPI_Allgather(LingSheng string lengths) failed");
  std::optional<std::vector<int>> displacements;
  try {
    displacements.emplace(counts->size());
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, displacements.has_value(),
                    "LingSheng displacement allocation failed");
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
  CollectiveRequire(world, representable,
                    "LingSheng producer evidence gather is too large");
  std::string gathered;
  bool allocated = true;
  try {
    gathered.resize(total);
  } catch (const std::exception &) {
    allocated = false;
  }
  CollectiveRequire(world, allocated,
                    "LingSheng producer evidence allocation failed");
  RequireMpi(MPI_Allgatherv(local.data(), local_count, MPI_CHAR,
                            gathered.data(), counts->data(),
                            displacements->data(), MPI_CHAR, world),
             "MPI_Allgatherv(LingSheng evidence) failed");
  std::optional<std::vector<std::string>> result;
  try {
    result.emplace();
    result->reserve(counts->size());
    for (std::size_t index = 0; index < counts->size(); ++index) {
      result->emplace_back(gathered.data() + (*displacements)[index],
                           static_cast<std::size_t>((*counts)[index]));
    }
  } catch (const std::exception &) {
    result.reset();
  }
  CollectiveRequire(world, result.has_value(),
                    "LingSheng gathered-string materialization failed");
  return std::move(*result);
}

void RequireNoSymlinkComponents(const std::filesystem::path &path) {
  if (!path.is_absolute()) {
    throw sam::local::LocalInputError(
        "qualified executable path must be absolute");
  }
  std::filesystem::path current = path.root_path();
  for (const auto &part : path.relative_path()) {
    current /= part;
    std::error_code error;
    const auto status = std::filesystem::symlink_status(current, error);
    if (error || std::filesystem::is_symlink(status)) {
      throw sam::local::LocalInputError(
          "qualified executable path contains a symlink or missing component");
    }
  }
}

ordered_json ProbeExecutable(const std::filesystem::path &path,
                             const std::size_t expected_size,
                             const std::string &expected_sha256,
                             const char *role = "executable") {
  RequireNoSymlinkComponents(path);
  std::error_code error;
  const auto canonical = std::filesystem::canonical(path, error);
  if (error || canonical != path.lexically_normal()) {
    throw sam::local::LocalInputError(
        "qualified executable path is not canonical");
  }
  const auto before = std::filesystem::status(path, error);
  if (error || !std::filesystem::is_regular_file(before) ||
      ::access(path.c_str(), X_OK) != 0) {
    throw sam::local::LocalInputError(
        "qualified executable is not regular and executable");
  }
  const auto size = std::filesystem::file_size(path, error);
  if (error || size != expected_size) {
    throw sam::local::LocalInputError(
        "qualified executable size differs from launch-host preflight");
  }
  const auto sha256 = sam::Sha256Hex(sam::ComputeFileSha256(path));
  const auto after_size = std::filesystem::file_size(path, error);
  if (error || after_size != size || sha256 != expected_sha256) {
    // Both digests are local reads in the planned caller. Preserve each
    // rejection condition and the already-observed evidence without a retry.
    throw sam::local::LocalInputError(
        "qualified executable identity recheck failed: " +
        ordered_json{{"role", role}, {"path", path.generic_string()},
                     {"expected_sha256", expected_sha256}, {"observed_sha256", sha256},
                     {"size_expected", expected_size}, {"size_before", size},
                     {"size_after", error ? ordered_json(nullptr) : ordered_json(after_size)},
                     {"after_stat_error", static_cast<bool>(error)},
                     {"size_changed", !error && after_size != size},
                     {"hash_mismatch", sha256 != expected_sha256},
                     {"stat_error_category", error.category().name()},
                     {"stat_error_value", error.value()},
                     {"stat_error_message", error.message()}}.dump());
  }
  return {{"canonical_path", canonical.generic_string()},
          {"regular", true},
          {"executable", true},
          {"size", size},
          {"sha256", sha256}};
}

std::string ReadBoundedJob(const std::filesystem::path &path) {
  constexpr std::size_t kMaximumJobBytes = 16U * 1024U * 1024U;
  RequireNoSymlinkComponents(path);
  std::error_code error;
  const auto size = std::filesystem::file_size(path, error);
  if (error || size == 0 || size > kMaximumJobBytes) {
    throw sam::local::LocalInputError("qualified job size is invalid");
  }
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw sam::local::LocalInputError("qualified job could not be opened");
  }
  std::string bytes(static_cast<std::size_t>(size), '\0');
  stream.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!stream || stream.peek() != std::ifstream::traits_type::eof()) {
    throw sam::local::LocalInputError("qualified job readback differs in size");
  }
  return bytes;
}

std::string SerializeRankFacts(
    const sam::platform::DonauRankResourceFacts &facts) {
  ordered_json document = ordered_json::object();
  document["world_rank"] = facts.world_rank;
  document["node_id"] = facts.node_id;
  document["numa_id"] = facts.numa_id;
  document["allowed_cpu_ids"] = facts.allowed_cpu_ids;
  document["memory"] =
      {{"source", facts.memory.source},
       {"node_limit_bytes", facts.memory.node_limit_bytes},
       {"reserved_bytes", facts.memory.reserved_bytes},
       {"local_rank_count", facts.memory.local_rank_count},
       {"budget_bytes", facts.memory.budget_bytes},
       {"normalized_evidence_sha256",
        facts.memory.normalized_evidence_sha256}};
  return document.dump();
}

sam::platform::DonauRankResourceFacts ParseRankFacts(
    const std::string &text) {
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

std::vector<sam::platform::DonauRankResourceFacts> GatherRankFacts(
    const MPI_Comm world,
    const sam::platform::DonauRankResourceFacts &local_facts) {
  std::optional<std::string> serialized;
  try {
    serialized.emplace(SerializeRankFacts(local_facts));
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, serialized.has_value(),
                    "LingSheng rank facts failed local encoding");
  const auto texts = GatherStrings(world, *serialized);
  std::optional<std::vector<sam::platform::DonauRankResourceFacts>> facts;
  try {
    std::vector<sam::platform::DonauRankResourceFacts> result;
    result.reserve(texts.size());
    for (const auto &text : texts) result.push_back(ParseRankFacts(text));
    std::sort(result.begin(), result.end(), [](const auto &left,
                                               const auto &right) {
      return left.world_rank < right.world_rank;
    });
    facts.emplace(std::move(result));
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, facts.has_value(),
                    "LingSheng rank facts failed collective decoding");
  return std::move(*facts);
}

std::string SerializeThreadSelection(
    const sam::platform::RankThreadBudgetSelection &selection) {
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
      selection.requested_mode == sam::platform::ThreadSelectionMode::kAuto
          ? "auto"
          : "manual";
  document["status"] =
      selection.status == sam::platform::ThreadSelectionStatus::kQualified
          ? "qualified"
          : selection.status ==
                    sam::platform::ThreadSelectionStatus::kManual
                ? "manual"
                : "safe-affinity-fallback";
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

sam::platform::RankThreadBudgetSelection ParseThreadSelection(
    const std::string &text) {
  const auto document = ordered_json::parse(text);
  const std::string mode = document.at("requested_mode").get<std::string>();
  const std::string status = document.at("status").get<std::string>();
  const auto requested_mode =
      mode == "auto" ? sam::platform::ThreadSelectionMode::kAuto
                     : sam::platform::ThreadSelectionMode::kManual;
  const auto parsed_status =
      status == "qualified"
          ? sam::platform::ThreadSelectionStatus::kQualified
          : status == "manual"
                ? sam::platform::ThreadSelectionStatus::kManual
                : sam::platform::ThreadSelectionStatus::kSafeAffinityFallback;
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

std::vector<sam::platform::RankThreadBudgetSelection> GatherSelections(
    const MPI_Comm world,
    const sam::platform::RankThreadBudgetSelection &local_selection) {
  std::optional<std::string> serialized;
  try {
    serialized.emplace(SerializeThreadSelection(local_selection));
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, serialized.has_value(),
                    "LingSheng thread selection failed local encoding");
  const auto texts = GatherStrings(world, *serialized);
  std::optional<std::vector<sam::platform::RankThreadBudgetSelection>> selections;
  try {
    std::vector<sam::platform::RankThreadBudgetSelection> result;
    result.reserve(texts.size());
    for (const auto &text : texts) result.push_back(ParseThreadSelection(text));
    selections.emplace(std::move(result));
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, selections.has_value(),
                    "LingSheng thread receipts failed collective decoding");
  return std::move(*selections);
}

struct ContextResources final {
  std::vector<sam::resource::NodeResourceCapacityInput> nodes;
  std::vector<sam::resource::ExclusiveRankAllocationInput> allocations;
  std::vector<sam::platform::ProductPlatformMemoryEvidenceInput> memory;
  sam::resource::ResourceInventory inventory;
  sam::resource::ExclusiveRankQuota quota;
  sam::distributed::ProcessGroupPlacement placement;

  ContextResources(
      std::vector<sam::resource::NodeResourceCapacityInput> node_inputs,
      std::vector<sam::resource::ExclusiveRankAllocationInput> allocation_inputs,
      std::vector<sam::platform::ProductPlatformMemoryEvidenceInput>
          memory_inputs,
      const sam::resource::ResourceInventory &built_inventory,
      const sam::resource::ExclusiveRankQuota &built_quota,
      const sam::distributed::ProcessGroupPlacement &built_placement)
      : nodes(std::move(node_inputs)),
        allocations(std::move(allocation_inputs)),
        memory(std::move(memory_inputs)),
        inventory(built_inventory),
        quota(built_quota),
        placement(built_placement) {}
  ContextResources(const ContextResources &) = default;
  // Inventory, quota, and placement are immutable copy-only values. Keep this
  // transfer potentially throwing so the enclosing phase can catch and agree.
  ContextResources(ContextResources &&other)
      : nodes(std::move(other.nodes)),
        allocations(std::move(other.allocations)),
        memory(std::move(other.memory)),
        inventory(other.inventory),
        quota(other.quota),
        placement(other.placement) {}
};

ContextResources BuildContextResources(
    const std::vector<sam::platform::DonauRankResourceFacts> &facts,
    const std::size_t memory_bytes_per_rank,
    std::size_t expected_ranks, std::size_t expected_nodes) {
  if (expected_nodes == 0 || expected_ranks == 0 ||
      expected_ranks % expected_nodes != 0 || facts.size() != expected_ranks) {
    throw sam::local::LocalInputError(
        "LingSheng producer requires the planned complete uniform allocation");
  }
  const auto ranks_per_node = expected_ranks / expected_nodes;
  struct NodeAccumulator final {
    std::set<std::size_t> cpus;
    std::size_t node_limit_bytes = 0;
    std::size_t ranks = 0;
  };
  std::map<std::string, NodeAccumulator> by_node;
  std::vector<sam::resource::ExclusiveRankAllocationInput> allocations;
  std::vector<sam::platform::ProductPlatformMemoryEvidenceInput> memory;
  for (std::size_t rank = 0; rank < facts.size(); ++rank) {
    const auto &item = facts[rank];
    sam::platform::ValidateDonauMemoryEvidence(item.memory);
    if (item.world_rank != rank || item.memory.local_rank_count != ranks_per_node ||
        item.memory.budget_bytes != memory_bytes_per_rank) {
      throw sam::local::LocalInputError(
          "LingSheng live rank or memory facts are not exact");
    }
    auto &node = by_node[item.node_id];
    if (node.ranks != 0 &&
        node.node_limit_bytes != item.memory.node_limit_bytes) {
      throw sam::local::LocalInputError(
          "LingSheng node memory limit differs across local ranks");
    }
    node.node_limit_bytes = item.memory.node_limit_bytes;
    ++node.ranks;
    for (const auto cpu : item.allowed_cpu_ids) {
      if (!node.cpus.insert(cpu).second) {
        throw sam::local::LocalInputError(
            "LingSheng same-node rank CPU masks overlap");
      }
    }
    allocations.push_back({rank, item.node_id, item.numa_id,
                           item.allowed_cpu_ids, 0,
                           item.memory.budget_bytes});
    memory.push_back({rank, item.memory.source,
                      item.memory.budget_bytes,
                      item.memory.normalized_evidence_sha256});
  }
  if (by_node.size() != expected_nodes ||
      std::any_of(by_node.begin(), by_node.end(), [ranks_per_node](const auto &entry) {
        return entry.second.ranks != ranks_per_node;
      })) {
    throw sam::local::LocalInputError(
        "LingSheng producer observed node occupancy differs from the plan");
  }

  std::vector<sam::resource::NodeResourceCapacityInput> nodes;
  for (const auto &[node_id, node] : by_node) {
    nodes.push_back({node_id,
                     std::vector<std::size_t>(node.cpus.begin(),
                                              node.cpus.end()),
                     0, node.node_limit_bytes});
  }
  const auto inventory = sam::resource::BuildResourceInventory(
      "lingsheng-donau-live.inventory.v1",
      sam::resource::ResourceFactSource::kObserved, nodes);
  const auto quota = sam::resource::BuildExclusiveRankQuota(
      inventory, "lingsheng-donau-live.allocation.v1", allocations);
  std::vector<std::size_t> order(expected_ranks);
  std::iota(order.begin(), order.end(), 0);
  const auto placement = sam::distributed::BuildProcessGroupPlacement(
      inventory, quota, {expected_ranks == 4 ? "lingsheng-donau-rank4" : "lingsheng-donau-planned", order});
  return ContextResources(std::move(nodes), std::move(allocations),
                          std::move(memory), inventory, quota, placement);
}

sam::platform::RankThreadBudgetSelection SelectThreads(
    const int rank,
    const std::vector<sam::platform::DonauRankResourceFacts> &facts,
    const std::string &provider_identity,
    const std::string &qualification_identity,
    const std::size_t blas_threads,
    std::size_t expected_nodes) {
  std::vector<std::size_t> order(facts.size());
  std::iota(order.begin(), order.end(), 0);
  const auto profile = sam::platform::BuildGenericMpiRuntimeProfile(
      {static_cast<std::size_t>(rank),
       facts.size(),
       expected_nodes,
       static_cast<std::size_t>(rank),
       order,
       facts[static_cast<std::size_t>(rank)].allowed_cpu_ids,
       true,
       facts[static_cast<std::size_t>(rank)].memory.budget_bytes,
       std::nullopt,
       provider_identity,
       qualification_identity,
       facts[static_cast<std::size_t>(rank)].node_id});
  return sam::platform::SelectManualRankThreadBudget(profile.thread_budget(),
                                                     blas_threads);
}

sam::platform::CompleteProductPlatformContextInput BuildContextInput(
    const sam::platform::CompiledProductPlatformDescriptor &compiled,
    const std::string &qualification, const ContextResources &resources,
    const std::vector<sam::platform::RankThreadBudgetSelection> &selections,
    const sam::platform::CompleteProductPlatformSharedFilesystemInput
        &shared_filesystem,
    const sam::platform::VerifiedGenericMpiQualification* live_qualification = nullptr,
    std::array<std::size_t, 2> grid = {2, 2}) {
  std::vector<sam::platform::CompleteProductPlatformRankThreadInput>
      rank_budgets;
  for (std::size_t rank = 0; rank < selections.size(); ++rank) {
    const auto &selection = selections[rank];
    rank_budgets.push_back(
        {rank, selection.budget.affinity_cpu_count,
         selection.budget.panel_compute_workers,
         selection.budget.fully_local_workers,
         selection.status == sam::platform::ThreadSelectionStatus::kQualified,
         selection.selection_identity, selection.budget.fingerprint});
  }
  sam::platform::CompleteProductPlatformContextInput input{
      *compiled.provider,
      *compiled.build,
      qualification,
      {"lingsheng-donau-live.inventory.v1",
       resources.nodes,
       "lingsheng-donau-live.allocation.v1",
       resources.allocations,
       resources.memory,
       resources.inventory.fingerprint(),
       Sha256(sam::resource::DescribeExclusiveRankQuota(resources.quota))},
      sam::lingsheng::validation::BuildContextProcessGroup(
          resources.inventory, resources.quota, resources.placement, grid),
      {selections.front().requested_mode == sam::platform::ThreadSelectionMode::kManual
           ? "manual" : "safe-affinity-fallback",
       "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
       {"norm", "pzgemm", "pzgesvd", "within-block-arithmetic"},
       selections.front().budget.blas_threads,
       0,
       std::move(rank_budgets)},
      shared_filesystem,
      {}};
  input.context_fingerprint =
      sam::platform::ComputeCompleteProductPlatformContextFingerprint(input, live_qualification);
  return input;
}

}

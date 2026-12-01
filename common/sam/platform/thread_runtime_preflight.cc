#include "benchmark/profiled_external_call.h"
#include "platform/thread_runtime_preflight.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "contracts/sha256.h"
#include "contracts/strict_json.h"
#include "json.hpp"
#include "platform/complete_product_platform_context.h"
#include "platform/execution_environment_profile.h"
#include "platform/product_platform_context.h"
#include "platform/product_thread_context.h"
#include "platform/thread_budget_selector.h"
#include "platform/thread_launch_plan.h"
#include "platform/thread_qualification_catalog.h"
#include "platform/thread_qualification_platform_facts.h"

namespace sam::platform {
namespace {

using Json = nlohmann::json;
using OrderedJson = nlohmann::ordered_json;

constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

[[noreturn]] void Invalid(const std::string &message) {
  throw std::invalid_argument("thread runtime preflight: " + message);
}

void RequireCanonicalSha256(const std::string &value,
                            const std::string &label) {
  try {
    if (sam::Sha256Hex(sam::ParseSha256Hex(value)) != value) {
      Invalid(label + " is not canonical lowercase SHA-256");
    }
  } catch (const std::invalid_argument &) {
    Invalid(label + " is not canonical lowercase SHA-256");
  }
}

std::string HashBytes(const std::string_view bytes) {
  return sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t *>(bytes.data()), bytes.size()));
}

std::string ReadQualificationRunId(const std::string &document) {
  Json value;
  try {
    value = sam::ParseStrictJson(document);
    return value.at("thread_qualification")
        .at("qualification_run_id")
        .get<std::string>();
  } catch (const std::exception &error) {
    Invalid(std::string("cannot read qualification run identity: ") +
            error.what());
  }
}

std::vector<ObservedRankAffinityAssignment> CanonicalObservations(
    std::vector<ObservedRankAffinityAssignment> observations) {
  if (observations.empty()) Invalid("live affinity observations are empty");
  std::sort(observations.begin(), observations.end(),
            [](const auto &left, const auto &right) {
              return std::tie(left.scheduler_node_index, left.local_rank) <
                     std::tie(right.scheduler_node_index, right.local_rank);
            });
  return observations;
}

void MatchLiveAssignments(
    const std::vector<RankAffinityAssignment> &planned,
    const std::vector<ObservedRankAffinityAssignment> &observed) {
  const auto canonical = CanonicalObservations(observed);
  if (planned.size() != canonical.size()) {
    Invalid("launch plan rank count differs from the live allocation");
  }
  for (std::size_t index = 0; index < planned.size(); ++index) {
    const auto &plan = planned[index];
    const auto &live = canonical[index];
    if (plan.scheduler_node_index != live.scheduler_node_index ||
        plan.local_rank != live.local_rank || plan.numa_id != live.numa_id ||
        plan.cpu_ids != live.cpu_ids || plan.role != "compute") {
      Invalid("launch plan CPU/NUMA assignment differs from live facts");
    }
  }
}

std::vector<std::size_t> RanksPerNode(
    const std::vector<RankAffinityAssignment> &assignments) {
  std::vector<std::size_t> result;
  for (const auto &assignment : assignments) {
    if (assignment.scheduler_node_index >= result.size()) {
      result.resize(assignment.scheduler_node_index + 1, 0);
    }
    ++result[assignment.scheduler_node_index];
  }
  return result;
}

std::map<std::string, std::string> ExpectedEnvironment(
    const ThreadEnvironment &environment) {
  const std::string count = std::to_string(environment.omp_num_threads);
  return {{"OMP_NUM_THREADS", count},
          {"OMP_DYNAMIC", environment.omp_dynamic ? "TRUE" : "FALSE"},
          {"OMP_PROC_BIND", environment.omp_proc_bind},
          {"OMP_PLACES", environment.omp_places},
          {"OMP_MAX_ACTIVE_LEVELS",
           std::to_string(environment.omp_max_active_levels)},
          {"KML_BLAS_THREAD_TYPE", environment.kml_blas_thread_type},
          {"OPENBLAS_NUM_THREADS",
           std::to_string(environment.openblas_num_threads)},
          {"MKL_NUM_THREADS", std::to_string(environment.mkl_num_threads)}};
}

bool SameSelection(const ThreadBudgetSelection &left,
                   const ThreadBudgetSelection &right) {
  return std::tie(left.budget.blas_threads,
                  left.budget.panel_compute_workers,
                  left.budget.fully_local_workers,
                  left.budget.progress_threads, left.requested_mode,
                  left.status, left.selection_identity, left.reason,
                  left.catalog_sha256, left.manual_threads,
                  left.fallback_threads) ==
         std::tie(right.budget.blas_threads,
                  right.budget.panel_compute_workers,
                  right.budget.fully_local_workers,
                  right.budget.progress_threads, right.requested_mode,
                  right.status, right.selection_identity, right.reason,
                  right.catalog_sha256, right.manual_threads,
                  right.fallback_threads);
}

bool SameLegacyV1Selection(const ThreadBudgetSelection &selected,
                           const ThreadBudgetSelection &planned) {
  return selected.requested_mode == ThreadSelectionMode::kAuto &&
         planned.requested_mode == ThreadSelectionMode::kAuto &&
         selected.status == ThreadSelectionStatus::kQualified &&
         planned.status == ThreadSelectionStatus::kQualified &&
         selected.budget.blas_threads == planned.budget.blas_threads &&
         selected.budget.panel_compute_workers ==
             planned.budget.panel_compute_workers &&
         selected.budget.fully_local_workers ==
             planned.budget.fully_local_workers &&
         selected.budget.progress_threads ==
             planned.budget.progress_threads &&
         selected.selection_identity == planned.selection_identity &&
         selected.reason == planned.reason &&
         !planned.catalog_sha256.has_value() &&
         !planned.manual_threads.has_value() &&
         !planned.fallback_threads.has_value();
}

void HashWord(std::uint64_t *hash, const std::uint64_t value) noexcept {
  for (unsigned int shift = 0; shift != 64; shift += 8) {
    *hash ^= static_cast<std::uint8_t>(value >> shift);
    *hash *= kFnvPrime;
  }
}

void HashString(std::uint64_t *hash, const std::string &value) noexcept {
  HashWord(hash, value.size());
  for (const unsigned char byte : value) {
    *hash ^= byte;
    *hash *= kFnvPrime;
  }
}

RankThreadBudgetSelection ToRuntimeSelection(
    const ThreadBudgetSelection &selection, const std::size_t affinity) {
  std::uint64_t fingerprint = kFnvOffset;
  HashString(&fingerprint, "sam.thread-runtime-preflight.v1");
  HashString(&fingerprint, selection.selection_identity);
  HashWord(&fingerprint, affinity);
  HashWord(&fingerprint, selection.budget.blas_threads);
  HashWord(&fingerprint, selection.budget.panel_compute_workers);
  HashWord(&fingerprint, selection.budget.fully_local_workers);
  HashWord(&fingerprint, selection.budget.progress_threads);
  return {{affinity,
           selection.budget.blas_threads,
           selection.budget.panel_compute_workers,
           selection.budget.fully_local_workers,
           selection.budget.progress_threads,
           true,
           fingerprint == 0 ? UINT64_C(1) : fingerprint},
          selection.requested_mode,
          selection.status,
          selection.selection_identity,
          selection.reason,
          selection.catalog_sha256,
          selection.manual_threads,
          selection.fallback_threads};
}

const char *ModeName(const ThreadSelectionMode mode) {
  switch (mode) {
    case ThreadSelectionMode::kAuto:
      return "auto";
    case ThreadSelectionMode::kManual:
      return "manual";
  }
  Invalid("selection mode is unsupported");
}

const char *StatusName(const ThreadSelectionStatus status) {
  switch (status) {
    case ThreadSelectionStatus::kQualified:
      return "qualified";
    case ThreadSelectionStatus::kManual:
      return "manual";
    case ThreadSelectionStatus::kSafeAffinityFallback:
      return "safe-affinity-fallback";
  }
  Invalid("selection status is unsupported");
}

std::string BuildCanonicalAuthority(
    const RankThreadBudgetSelection &selection,
    const std::string &provider_identity,
    const std::string &backend_build_identity,
    const std::string &base_context_fingerprint,
    const std::string &thread_context_fingerprint,
    const std::string &catalog_sha256,
    const std::string &catalog_schema,
    const std::string &catalog_qualification_identity,
    const std::string &environment_profile_sha256,
    const std::string &affinity_layout_sha256,
    const std::array<std::size_t, 2> &process_grid,
    const std::map<std::string, std::string> &environment,
    const std::string &launch_plan_sha256,
    const std::string &complete_context_fingerprint) {
  OrderedJson value = OrderedJson::object();
  value["schema"] = "sam.thread-runtime-authority.v1";
  value["provider_identity"] = provider_identity;
  value["backend_build_identity"] = backend_build_identity;
  value["selection"] = OrderedJson::object();
  auto &selected = value["selection"];
  selected["requested_mode"] = ModeName(selection.requested_mode);
  selected["status"] = StatusName(selection.status);
  selected["budget"] =
      OrderedJson{{"affinity_cpu_count",
                   selection.budget.affinity_cpu_count},
                  {"blas_threads", selection.budget.blas_threads},
                  {"panel_compute_workers",
                   selection.budget.panel_compute_workers},
                  {"fully_local_workers",
                   selection.budget.fully_local_workers},
                  {"progress_threads", selection.budget.progress_threads},
                  {"local_affinity_disjoint",
                   selection.budget.local_affinity_disjoint},
                  {"fingerprint", selection.budget.fingerprint}};
  selected["selection_identity"] = selection.selection_identity;
  selected["reason"] = selection.reason;
  selected["catalog_sha256"] = nullptr;
  if (selection.catalog_sha256.has_value()) {
    selected["catalog_sha256"] = *selection.catalog_sha256;
  }
  selected["manual_threads"] = nullptr;
  if (selection.manual_threads.has_value()) {
    selected["manual_threads"] = *selection.manual_threads;
  }
  selected["fallback_threads"] = nullptr;
  if (selection.fallback_threads.has_value()) {
    selected["fallback_threads"] = *selection.fallback_threads;
  }
  const auto add_optional_identity = [&](const char *name,
                                         const std::string &identity) {
    value[name] = identity.empty() ? OrderedJson(nullptr)
                                   : OrderedJson(identity);
  };
  add_optional_identity("base_context_fingerprint",
                        base_context_fingerprint);
  add_optional_identity("thread_context_fingerprint",
                        thread_context_fingerprint);
  add_optional_identity("catalog_sha256", catalog_sha256);
  add_optional_identity("catalog_schema", catalog_schema);
  add_optional_identity("catalog_qualification_identity",
                        catalog_qualification_identity);
  add_optional_identity("environment_profile_sha256",
                        environment_profile_sha256);
  value["affinity_layout_sha256"] = affinity_layout_sha256;
  value["process_grid"] =
      OrderedJson::array({process_grid[0], process_grid[1]});
  value["environment"] = OrderedJson::object();
  for (const auto &[name, environment_value] : environment) {
    value["environment"][name] = environment_value;
  }
  value["launch_plan_sha256"] = launch_plan_sha256;
  value["complete_context_fingerprint"] = complete_context_fingerprint;
  return value.dump();
}

void RequireMpi(const int status, const char *message) {
  if (status != MPI_SUCCESS) Invalid(message);
}

void CollectiveRequire(const MPI_Comm world, const bool local_condition,
                       const char *message) {
  const int local = local_condition ? 1 : 0;
  int common = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kThreadRuntimePreflight,
        [&]() noexcept { return MPI_Allreduce(&local, &common, 1, MPI_INT, MPI_MIN, world); }),
             "MPI agreement failed");
  if (common == 0) Invalid(message);
}

std::string ReadBoundedFile(const std::filesystem::path &path) {
  std::error_code error;
  if (!std::filesystem::is_regular_file(path, error) || error) {
    Invalid("preflight input is not a regular file");
  }
  const auto size = std::filesystem::file_size(path, error);
  if (error || size > 64U * 1024U * 1024U) {
    Invalid("preflight input size is invalid");
  }
  std::ifstream input(path, std::ios::binary);
  if (!input) Invalid("preflight input cannot be opened");
  std::string bytes{std::istreambuf_iterator<char>(input),
                    std::istreambuf_iterator<char>()};
  if (!input.eof() && input.fail()) Invalid("preflight input read failed");
  return bytes;
}

void RequireSameBytes(const MPI_Comm world, const std::string &value,
                      const char *message) {
  int rank = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommRank,
        sam::benchmark::ProfileSourceSite::kThreadRuntimePreflight,
        [&]() noexcept { return MPI_Comm_rank(world, &rank); }), "MPI rank discovery failed");
  std::uint64_t root_size = rank == 0 ? value.size() : 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kThreadRuntimePreflight,
        [&]() noexcept { return MPI_Bcast(&root_size, 1, MPI_UINT64_T, 0, world); }),
             "MPI exact-byte size broadcast failed");
  if (root_size > static_cast<std::uint64_t>(
                      std::numeric_limits<int>::max())) {
    Invalid("collective exact-byte value is too large");
  }
  std::string root_value(static_cast<std::size_t>(root_size), '\0');
  if (rank == 0) root_value = value;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kThreadRuntimePreflight,
        [&]() noexcept { return MPI_Bcast(root_value.data(), static_cast<int>(root_size),
                       MPI_CHAR, 0, world); }),
             "MPI exact-byte broadcast failed");
  CollectiveRequire(world, value == root_value, message);
}

ThreadRuntimePreflightDocuments ReadCollectiveDocuments(
    const MPI_Comm world, const ThreadRuntimePreflightPaths &paths) {
  bool valid_paths = true;
  std::string path_identity;
  try {
    const auto append_required = [&](const std::filesystem::path &path) {
      if (path.empty() || !path.is_absolute()) Invalid("path is not absolute");
      const std::string text = path.lexically_normal().generic_string();
      path_identity += "1:" + std::to_string(text.size()) + ':' + text;
    };
    const auto append_optional =
        [&](const std::optional<std::filesystem::path> &path) {
          if (!path.has_value()) {
            path_identity += "0:";
            return;
          }
          append_required(*path);
        };
    append_required(paths.platform_context_path);
    append_required(paths.launch_plan_path);
    append_optional(paths.environment_profile_path);
    append_optional(paths.thread_context_path);
    append_optional(paths.catalog_path);
  } catch (const std::exception &) {
    valid_paths = false;
  }
  CollectiveRequire(world, valid_paths,
                    "preflight paths are incomplete or non-absolute");
  RequireSameBytes(world, path_identity,
                   "preflight paths differ across ranks");

  std::optional<ThreadRuntimePreflightDocuments> documents;
  try {
    const auto read_optional =
        [](const std::optional<std::filesystem::path> &path)
        -> std::optional<std::string> {
      return path.has_value()
                 ? std::optional<std::string>{ReadBoundedFile(*path)}
                 : std::nullopt;
    };
    documents.emplace(ThreadRuntimePreflightDocuments{
        ReadBoundedFile(paths.platform_context_path),
        ReadBoundedFile(paths.launch_plan_path),
        read_optional(paths.environment_profile_path),
        read_optional(paths.thread_context_path),
        read_optional(paths.catalog_path)});
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, documents.has_value(),
                    "one or more ranks cannot read preflight inputs");
  RequireSameBytes(world, documents->platform_context_document,
                   "platform context bytes differ across ranks");
  RequireSameBytes(world, documents->launch_plan_document,
                   "thread launch plan bytes differ across ranks");
  const auto encoded_optional = [](const std::optional<std::string> &value) {
    return value.has_value() ? "1:" + *value : std::string("0:");
  };
  RequireSameBytes(world,
                   encoded_optional(documents->environment_profile_document),
                   "environment profile bytes differ across ranks");
  RequireSameBytes(world,
                   encoded_optional(documents->thread_context_document),
                   "thread context bytes differ across ranks");
  RequireSameBytes(world, encoded_optional(documents->catalog_document),
                   "thread catalog bytes differ across ranks");
  return std::move(*documents);
}

std::vector<ObservedRankAffinityAssignment> PlacementObservations(
    const VerifiedCompleteProductPlatformContext &context) {
  std::map<std::string, std::size_t> node_indices;
  std::map<std::size_t, std::size_t> next_local_rank;
  std::vector<ObservedRankAffinityAssignment> result;
  result.reserve(context.placement().ranks().size());
  for (const auto &rank : context.placement().ranks()) {
    auto [node, inserted] =
        node_indices.emplace(rank.node_id(), node_indices.size());
    static_cast<void>(inserted);
    const std::size_t local_rank = next_local_rank[node->second]++;
    result.push_back({node->second, local_rank, rank.numa_id(),
                      rank.exclusive_cpu_ids()});
  }
  return result;
}

bool LiveProfileMatchesCompletePlacement(
    const GenericMpiRuntimeProfile &runtime_profile,
    const sam::distributed::ProcessGroupPlacement &placement) {
  const auto &ranks = placement.ranks();
  const std::size_t logical_rank =
      runtime_profile.process_group_logical_rank();
  if (runtime_profile.world_size() != ranks.size() ||
      logical_rank >= ranks.size() ||
      runtime_profile.world_ranks_by_logical_rank().size() != ranks.size()) {
    return false;
  }
  for (std::size_t index = 0; index < ranks.size(); ++index) {
    if (runtime_profile.world_ranks_by_logical_rank()[index] !=
        ranks[index].world_rank()) {
      return false;
    }
  }
  const auto &rank = ranks[logical_rank];
  const std::size_t local_rank_count = static_cast<std::size_t>(
      std::count_if(ranks.begin(), ranks.end(), [&](const auto &candidate) {
        return candidate.node_id() == rank.node_id();
      }));
  return runtime_profile.world_rank() == rank.world_rank() &&
         runtime_profile.shared_memory_local_rank_count() == local_rank_count &&
         runtime_profile.allowed_cpu_ids().has_value() &&
         *runtime_profile.allowed_cpu_ids() == rank.exclusive_cpu_ids();
}

std::map<std::string, std::string> CurrentThreadEnvironment() {
  std::map<std::string, std::string> result;
  for (const char *name :
       {"OMP_NUM_THREADS", "OMP_DYNAMIC", "OMP_PROC_BIND", "OMP_PLACES",
        "OMP_MAX_ACTIVE_LEVELS", "KML_BLAS_THREAD_TYPE",
        "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"}) {
    const char *value = std::getenv(name);
    result.emplace(name, value == nullptr ? std::string{} : value);
  }
  return result;
}

}  // namespace

VerifiedThreadRuntimePreflight::VerifiedThreadRuntimePreflight(
    RankThreadBudgetSelection selection,
    std::string expected_provider_identity,
    std::string expected_backend_build_identity,
    std::string base_context_fingerprint,
    std::string thread_context_fingerprint, std::string catalog_sha256,
    std::string catalog_schema,
    std::string catalog_qualification_identity,
    std::string environment_profile_sha256,
    std::string affinity_layout_sha256,
    std::array<std::size_t, 2> process_grid,
    std::map<std::string, std::string> environment,
    std::string launch_plan_sha256,
    std::string complete_context_fingerprint)
    : selection_(std::move(selection)),
      expected_provider_identity_(std::move(expected_provider_identity)),
      expected_backend_build_identity_(
          std::move(expected_backend_build_identity)),
      base_context_fingerprint_(std::move(base_context_fingerprint)),
      thread_context_fingerprint_(std::move(thread_context_fingerprint)),
      catalog_sha256_(std::move(catalog_sha256)),
      catalog_schema_(std::move(catalog_schema)),
      catalog_qualification_identity_(
          std::move(catalog_qualification_identity)),
      environment_profile_sha256_(std::move(environment_profile_sha256)),
      affinity_layout_sha256_(std::move(affinity_layout_sha256)),
      process_grid_(process_grid),
      environment_(std::move(environment)),
      launch_plan_sha256_(std::move(launch_plan_sha256)),
      complete_context_fingerprint_(
          std::move(complete_context_fingerprint)) {
  canonical_authority_ = BuildCanonicalAuthority(
      selection_, expected_provider_identity_,
      expected_backend_build_identity_, base_context_fingerprint_,
      thread_context_fingerprint_, catalog_sha256_, catalog_schema_,
      catalog_qualification_identity_, environment_profile_sha256_,
      affinity_layout_sha256_, process_grid_, environment_, launch_plan_sha256_,
      complete_context_fingerprint_);
}

const RankThreadBudgetSelection &VerifiedThreadRuntimePreflight::selection()
    const noexcept {
  return selection_;
}

const std::string &
VerifiedThreadRuntimePreflight::base_context_fingerprint() const noexcept {
  return base_context_fingerprint_;
}

const std::string &
VerifiedThreadRuntimePreflight::thread_context_fingerprint() const noexcept {
  return thread_context_fingerprint_;
}

const std::string &VerifiedThreadRuntimePreflight::catalog_sha256()
    const noexcept {
  return catalog_sha256_;
}

const std::string &VerifiedThreadRuntimePreflight::catalog_schema()
    const noexcept {
  return catalog_schema_;
}

const std::string &
VerifiedThreadRuntimePreflight::catalog_qualification_identity()
    const noexcept {
  return catalog_qualification_identity_;
}

const std::string &
VerifiedThreadRuntimePreflight::environment_profile_sha256() const noexcept {
  return environment_profile_sha256_;
}

const std::string &
VerifiedThreadRuntimePreflight::affinity_layout_sha256() const noexcept {
  return affinity_layout_sha256_;
}

const std::array<std::size_t, 2> &
VerifiedThreadRuntimePreflight::process_grid() const noexcept {
  return process_grid_;
}

const std::map<std::string, std::string> &
VerifiedThreadRuntimePreflight::environment() const noexcept {
  return environment_;
}

const std::string &VerifiedThreadRuntimePreflight::launch_plan_sha256()
    const noexcept {
  return launch_plan_sha256_;
}

const std::string &
VerifiedThreadRuntimePreflight::complete_context_fingerprint() const noexcept {
  return complete_context_fingerprint_;
}

const std::string &
VerifiedThreadRuntimePreflight::canonical_authority() const noexcept {
  return canonical_authority_;
}

void VerifiedThreadRuntimePreflight::RequireBackendIdentities(
    const std::string &provider_identity,
    const std::string &backend_build_identity,
    const std::string &validation_identity) const {
  if (provider_identity != expected_provider_identity_ ||
      backend_build_identity != expected_backend_build_identity_ ||
      validation_identity != complete_context_fingerprint_) {
    Invalid("constructed backend identities differ from preflight authority");
  }
}

VerifiedThreadRuntimePreflight VerifyThreadRuntimePreflightDocuments(
    const ThreadRuntimePreflightDocuments &documents,
    const ThreadRuntimePreflightExpectation &expectation) {
  if (expectation.provider_identity.empty() ||
      expectation.backend_build_identity.empty() ||
      expectation.sam_qualification_manifest.empty() ||
      expectation.hardware_identity.empty() ||
      expectation.hardware_identity == "unknown" ||
      expectation.process_grid[0] == 0 || expectation.process_grid[1] == 0) {
    Invalid("runtime expectation is incomplete");
  }
  RequireCanonicalSha256(expectation.complete_context_fingerprint,
                         "complete_context_fingerprint");
  const auto plan =
      VerifyThreadLaunchPlanDocument(documents.launch_plan_document);
  MatchLiveAssignments(plan.assignments(),
                       expectation.observed_assignments);
  const std::size_t affinity = plan.assignments().front().cpu_ids.size();
  if (std::any_of(plan.assignments().begin(), plan.assignments().end(),
                  [affinity](const auto &assignment) {
                    return assignment.cpu_ids.size() != affinity;
                  })) {
    Invalid("rank affinity sizes differ");
  }
  const auto ranks_per_node = RanksPerNode(plan.assignments());
  const auto kernels =
      std::vector<ThreadKernelClass>{
          ThreadKernelClass::kPzgesvd, ThreadKernelClass::kPzgemm,
          ThreadKernelClass::kWithinBlockArithmetic, ThreadKernelClass::kNorm};

  if (plan.schema() == ThreadLaunchPlanSchema::kV2) {
    Invalid("launch-plan v2 is parse-only and cannot authorize execution");
  }

  if (plan.schema() == ThreadLaunchPlanSchema::kV1) {
    if (documents.environment_profile_document.has_value() ||
        !expectation.environment_profile_sha256.empty() ||
        !documents.thread_context_document.has_value() ||
        !documents.catalog_document.has_value()) {
      Invalid("legacy v1 requires only thread-context and catalog evidence");
    }
    const auto base = VerifyProductPlatformContextDocument(
        documents.platform_context_document,
        {expectation.provider_identity, expectation.backend_build_identity,
         expectation.observed_assignments.size()});
    if (base.qualification().manifest() !=
        expectation.sam_qualification_manifest) {
      Invalid("base and complete platform qualifications differ");
    }
    const auto catalog =
        VerifyThreadQualificationCatalog(*documents.catalog_document);
    if (catalog.schema() != ThreadQualificationCatalogSchema::kV1) {
      Invalid("legacy v1 requires a catalog-v1 qualification");
    }
    const std::string run_id =
        ReadQualificationRunId(*documents.thread_context_document);
    const auto thread_context = VerifyProductThreadContextDocument(
        *documents.thread_context_document, base, catalog,
        plan.affinity_policy_sha256(), run_id);
    const ThreadSelectionRequest request{
        base.provider().fingerprint(), base.build().fingerprint(),
        base.fingerprint(), expectation.hardware_identity,
        ranks_per_node.size(), plan.assignments().size(), ranks_per_node,
        expectation.process_grid, affinity, plan.affinity_layout_sha256(),
        kernels};
    const auto selected = SelectThreadBudget(request, &catalog, true);
    if (!SameLegacyV1Selection(selected, plan.selection())) {
      Invalid("legacy plan selection differs from exact catalog selection");
    }
    if (expectation.environment != ExpectedEnvironment(plan.environment())) {
      Invalid("process thread environment differs from launch plan");
    }
    return VerifiedThreadRuntimePreflight(
        ToRuntimeSelection(selected, affinity), base.provider().fingerprint(),
        base.build().fingerprint(), base.fingerprint(),
        thread_context.fingerprint(), catalog.sha256(),
        "sam.thread-qualification-catalog.v1",
        catalog.payload_fingerprint(), {}, plan.affinity_layout_sha256(),
        expectation.process_grid, expectation.environment, plan.sha256(),
        expectation.complete_context_fingerprint);
  }

  if (plan.schema() != ThreadLaunchPlanSchema::kV3 ||
      !documents.environment_profile_document.has_value() ||
      documents.thread_context_document.has_value()) {
    Invalid("current preflight requires v3 profile evidence and no thread context");
  }
  const auto environment = VerifyExecutionEnvironmentProfile(
      *documents.environment_profile_document);
  if (!plan.environment_profile_sha256().has_value() ||
      *plan.environment_profile_sha256() != environment.profile_sha256() ||
      expectation.environment_profile_sha256 != environment.profile_sha256()) {
    Invalid("environment profile identity differs from current authority");
  }
  const auto facts = VerifyThreadQualificationPlatformFacts(
      documents.platform_context_document, expectation.provider_identity,
      expectation.backend_build_identity, plan.assignments().size());
  if (facts.validation_manifest_identity !=
          HashBytes(expectation.sam_qualification_manifest) ||
      facts.process_grid != expectation.process_grid) {
    Invalid("platform qualification binding differs from runtime facts");
  }
  const ThreadSelectionRequest request{
      facts.provider_identity,
      facts.backend_build_identity,
      facts.validation_manifest_identity,
      expectation.hardware_identity,
      ranks_per_node.size(),
      plan.assignments().size(),
      ranks_per_node,
      expectation.process_grid,
      affinity,
      plan.affinity_layout_sha256(),
      environment.profile_sha256(),
      kernels};

  std::optional<VerifiedThreadQualificationCatalog> catalog;
  ThreadBudgetSelection selected = SelectThreadBudget(request, nullptr, true);
  switch (plan.selection().status) {
    case ThreadSelectionStatus::kQualified:
      if (!documents.catalog_document.has_value()) {
        Invalid("qualified v3 plan lacks catalog-v2 evidence");
      }
      catalog.emplace(
          VerifyThreadQualificationCatalog(*documents.catalog_document));
      if (catalog->schema() != ThreadQualificationCatalogSchema::kV2) {
        Invalid("qualified v3 requires a catalog-v2 qualification");
      }
      selected = SelectThreadBudget(request, &*catalog, true);
      break;
    case ThreadSelectionStatus::kManual:
      if (documents.catalog_document.has_value() ||
          !plan.selection().manual_threads.has_value()) {
        Invalid("manual v3 plan must not carry qualification evidence");
      }
      selected = SelectThreadBudget(
          request,
          {ThreadSelectionMode::kManual, plan.selection().manual_threads},
          nullptr, true);
      break;
    case ThreadSelectionStatus::kSafeAffinityFallback:
      if (documents.catalog_document.has_value()) {
        Invalid("fallback v3 plan must not carry qualification evidence");
      }
      selected = SelectThreadBudget(request, nullptr, true);
      break;
  }
  if (!SameSelection(selected, plan.selection())) {
    Invalid("launch plan selection differs from current exact authority");
  }
  if (expectation.environment != ExpectedEnvironment(plan.environment())) {
    Invalid("process thread environment differs from launch plan");
  }
  return VerifiedThreadRuntimePreflight(
      ToRuntimeSelection(selected, affinity), facts.provider_identity,
      facts.backend_build_identity, facts.platform_context_sha256, {},
      catalog.has_value() ? catalog->sha256() : std::string{},
      catalog.has_value() ? "sam.thread-qualification-catalog.v2"
                          : std::string{},
      catalog.has_value()
          ? catalog->job_wide_records().front().qualification_fingerprint
          : std::string{},
      environment.profile_sha256(), plan.affinity_layout_sha256(),
      expectation.process_grid, expectation.environment, plan.sha256(),
      expectation.complete_context_fingerprint);
}

VerifiedThreadRuntimePreflight RunCollectiveThreadRuntimePreflight(
    const MPI_Comm world, const ThreadRuntimePreflightPaths &paths,
    const VerifiedCompleteProductPlatformContext &complete_context,
    const GenericMpiRuntimeProfile &runtime_profile) {
  if (world == MPI_COMM_NULL) Invalid("MPI communicator is null");
  const auto documents = ReadCollectiveDocuments(world, paths);
  const auto &placement = complete_context.placement();
  CollectiveRequire(world,
                    LiveProfileMatchesCompletePlacement(runtime_profile,
                                                        placement),
                    "runtime affinity differs from complete placement");

  std::string environment_profile_sha256;
  try {
    if (documents.environment_profile_document.has_value()) {
      environment_profile_sha256 =
          VerifyExecutionEnvironmentProfile(
              *documents.environment_profile_document)
              .profile_sha256();
    }
  } catch (const std::exception &) {
  }

  std::optional<VerifiedThreadRuntimePreflight> receipt;
  try {
    receipt.emplace(VerifyThreadRuntimePreflightDocuments(
        documents,
        {complete_context.provider().fingerprint(),
         complete_context.build().fingerprint(),
         complete_context.qualification().manifest(),
         complete_context.fingerprint(), runtime_profile.hardware_identity(),
         complete_context.process_grid(),
         PlacementObservations(complete_context),
         environment_profile_sha256, CurrentThreadEnvironment()}));
  } catch (const std::exception &) {
  }
  CollectiveRequire(world, receipt.has_value(),
                    "thread runtime preflight failed on one or more ranks");
  RequireSameBytes(world, receipt->canonical_authority(),
                   "thread runtime authority differs across ranks");
  RequireSameBytes(world, receipt->selection().selection_identity,
                   "thread selection identity differs across ranks");
  RequireSameBytes(world, receipt->thread_context_fingerprint(),
                   "thread context identity differs across ranks");
  RequireSameBytes(world, receipt->catalog_sha256(),
                   "thread catalog identity differs across ranks");
  RequireSameBytes(world, receipt->environment_profile_sha256(),
                   "environment profile identity differs across ranks");
  RequireSameBytes(world, receipt->launch_plan_sha256(),
                   "thread launch plan identity differs across ranks");
  return std::move(*receipt);
}

}  // namespace sam::platform

#include "platform/thread_launch_plan.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "contracts/sha256.h"
#include "contracts/strict_json.h"
#include "json.hpp"

namespace sam::platform {
namespace {

using Json = nlohmann::json;
using OrderedJson = nlohmann::ordered_json;

constexpr char kSchemaV1[] = "sam.thread-launch-plan.v1";
constexpr char kSchemaV2[] = "sam.thread-launch-plan.v2";
constexpr char kSchemaV3[] = "sam.thread-launch-plan.v3";

[[noreturn]] void Invalid(const std::string &message) {
  throw std::invalid_argument("thread launch plan: " + message);
}

void RequireExactKeys(const Json &value,
                      std::initializer_list<const char *> keys,
                      const std::string &label) {
  if (!value.is_object() || value.size() != keys.size()) {
    Invalid(label + " has an invalid key set");
  }
  for (const char *key : keys) {
    if (!value.contains(key)) Invalid(label + " is missing key " + key);
  }
}

const std::string &RequireString(const Json &value, const char *key,
                                 const std::string &label) {
  const auto &item = value.at(key);
  if (!item.is_string() || item.get_ref<const std::string &>().empty()) {
    Invalid(label + "." + key + " must be a nonempty string");
  }
  return item.get_ref<const std::string &>();
}

std::size_t RequireSize(const Json &value, const char *key,
                        const std::string &label) {
  const auto &item = value.at(key);
  if (!item.is_number_unsigned() ||
      item.get<std::uint64_t>() > std::numeric_limits<std::size_t>::max()) {
    Invalid(label + "." + key + " must be an unsigned size_t");
  }
  return static_cast<std::size_t>(item.get<std::uint64_t>());
}

void RequireCanonicalSha256(const std::string_view text,
                            const std::string &label) {
  try {
    if (sam::Sha256Hex(sam::ParseSha256Hex(text)) != text) {
      Invalid(label + " is not canonical lowercase SHA-256");
    }
  } catch (const std::invalid_argument &) {
    Invalid(label + " is not canonical lowercase SHA-256");
  }
}

std::string HashBytes(const std::string &bytes) {
  return sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t *>(bytes.data()), bytes.size()));
}

bool SafeRole(const std::string &role) {
  if (role.empty() || role.front() < 'a' || role.front() > 'z') return false;
  return std::all_of(role.begin(), role.end(), [](const unsigned char value) {
    return std::islower(value) || std::isdigit(value) || value == '-';
  });
}

std::vector<RankAffinityAssignment> CanonicalAssignments(
    std::vector<RankAffinityAssignment> assignments) {
  if (assignments.empty()) Invalid("assignments must not be empty");
  std::sort(assignments.begin(), assignments.end(), [](const auto &left,
                                                        const auto &right) {
    return std::tie(left.scheduler_node_index, left.local_rank) <
           std::tie(right.scheduler_node_index, right.local_rank);
  });

  std::map<std::size_t, std::string> topology_by_node;
  std::map<std::size_t, std::set<std::size_t>> cpus_by_node;
  std::map<std::size_t, std::size_t> next_local_rank;
  std::size_t next_node = 0;
  for (const auto &assignment : assignments) {
    if (assignment.node_topology_identity.empty() ||
        !SafeRole(assignment.role) || assignment.cpu_ids.empty() ||
        !std::is_sorted(assignment.cpu_ids.begin(), assignment.cpu_ids.end()) ||
        std::adjacent_find(assignment.cpu_ids.begin(),
                           assignment.cpu_ids.end()) !=
            assignment.cpu_ids.end()) {
      Invalid("assignment contains invalid topology, role, or CPU ids");
    }
    if (assignment.scheduler_node_index > next_node) {
      Invalid("scheduler node indices are not contiguous");
    }
    if (assignment.scheduler_node_index == next_node) ++next_node;
    const auto [topology, inserted] = topology_by_node.emplace(
        assignment.scheduler_node_index, assignment.node_topology_identity);
    if (!inserted && topology->second != assignment.node_topology_identity) {
      Invalid("one node has contradictory topology identities");
    }
    auto &expected_local_rank = next_local_rank[assignment.scheduler_node_index];
    if (assignment.local_rank != expected_local_rank) {
      Invalid("local ranks are not contiguous in canonical node order");
    }
    ++expected_local_rank;
    auto &claimed = cpus_by_node[assignment.scheduler_node_index];
    for (const auto cpu : assignment.cpu_ids) {
      if (!claimed.insert(cpu).second) {
        Invalid("same-node rank CPU masks overlap");
      }
    }
  }
  return assignments;
}

OrderedJson AssignmentJson(const RankAffinityAssignment &assignment) {
  OrderedJson value = OrderedJson::object();
  value["scheduler_node_index"] = assignment.scheduler_node_index;
  value["node_topology_identity"] = assignment.node_topology_identity;
  value["local_rank"] = assignment.local_rank;
  value["numa_id"] = assignment.numa_id;
  value["cpu_ids"] = assignment.cpu_ids;
  value["role"] = assignment.role;
  return value;
}

OrderedJson AssignmentsJson(
    const std::vector<RankAffinityAssignment> &assignments) {
  OrderedJson value = OrderedJson::array();
  for (const auto &assignment : assignments) {
    value.push_back(AssignmentJson(assignment));
  }
  return value;
}

ThreadEnvironment DeriveEnvironment(const QualifiedThreadBudget &budget) {
  return {budget.blas_threads, false, "close", "cores", 1, "OMP",
          budget.blas_threads, budget.blas_threads};
}

void ValidateSelection(const ThreadBudgetSelection &selection,
                       const std::size_t affinity_cpu_count,
                       const ThreadLaunchPlanSchema schema) {
  if (selection.reason.empty() || selection.selection_identity.empty() ||
      selection.budget.progress_threads != 0 ||
      selection.budget.blas_threads == 0 ||
      selection.budget.blas_threads >= affinity_cpu_count ||
      selection.budget.panel_compute_workers >= affinity_cpu_count ||
      selection.budget.fully_local_workers >= affinity_cpu_count) {
    Invalid("selection is incomplete or exceeds rank affinity");
  }
  switch (selection.status) {
    case ThreadSelectionStatus::kQualified:
      if (selection.requested_mode != ThreadSelectionMode::kAuto ||
          selection.selection_identity.rfind("qualified:", 0) != 0 ||
          selection.manual_threads.has_value() ||
          selection.fallback_threads.has_value()) {
        Invalid("qualified selection provenance is inconsistent");
      }
      if (schema != ThreadLaunchPlanSchema::kV1) {
        if (!selection.catalog_sha256.has_value()) {
          Invalid("qualified current-schema selection lacks catalog authority");
        }
        RequireCanonicalSha256(*selection.catalog_sha256,
                               "selection.catalog_sha256");
      } else if (selection.catalog_sha256.has_value()) {
        Invalid("qualified v1 selection contains v2 catalog provenance");
      }
      return;
    case ThreadSelectionStatus::kManual:
      if (schema == ThreadLaunchPlanSchema::kV1 ||
          selection.requested_mode != ThreadSelectionMode::kManual ||
          selection.catalog_sha256.has_value() ||
          selection.fallback_threads.has_value() ||
          selection.manual_threads != selection.budget.blas_threads ||
          selection.selection_identity !=
              "manual:" + std::to_string(selection.budget.blas_threads) ||
          selection.reason != "user-selected-thread-count") {
        Invalid("manual selection provenance is inconsistent");
      }
      return;
    case ThreadSelectionStatus::kSafeAffinityFallback:
      if (selection.requested_mode != ThreadSelectionMode::kAuto ||
          selection.catalog_sha256.has_value() ||
          selection.manual_threads.has_value() ||
          selection.fallback_threads != 1 ||
          selection.budget.blas_threads != 1 ||
          selection.selection_identity.rfind("safe-affinity-fallback:", 0) !=
              0) {
        Invalid("safe affinity fallback provenance is inconsistent");
      }
      return;
  }
  Invalid("selection status is unsupported");
}

OrderedJson BudgetJson(const QualifiedThreadBudget &budget) {
  OrderedJson value = OrderedJson::object();
  value["blas_threads"] = budget.blas_threads;
  value["panel_compute_workers"] = budget.panel_compute_workers;
  value["fully_local_workers"] = budget.fully_local_workers;
  value["progress_threads"] = budget.progress_threads;
  return value;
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

OrderedJson SelectionJsonV1(const ThreadBudgetSelection &selection) {
  OrderedJson value = OrderedJson::object();
  value["status"] = StatusName(selection.status);
  value["selection_identity"] = selection.selection_identity;
  value["reason"] = selection.reason;
  value["budget"] = BudgetJson(selection.budget);
  return value;
}

OrderedJson SelectionJsonV2(const ThreadBudgetSelection &selection) {
  OrderedJson value = OrderedJson::object();
  value["requested_mode"] = ModeName(selection.requested_mode);
  value["status"] = StatusName(selection.status);
  value["budget"] = BudgetJson(selection.budget);
  value["selection_identity"] = selection.selection_identity;
  value["reason"] = selection.reason;
  value["catalog_sha256"] = selection.catalog_sha256.has_value()
                                ? OrderedJson(*selection.catalog_sha256)
                                : OrderedJson(nullptr);
  value["manual_threads"] = selection.manual_threads.has_value()
                                ? OrderedJson(*selection.manual_threads)
                                : OrderedJson(nullptr);
  value["fallback_threads"] = selection.fallback_threads.has_value()
                                  ? OrderedJson(*selection.fallback_threads)
                                  : OrderedJson(nullptr);
  return value;
}

OrderedJson EnvironmentJson(const ThreadEnvironment &environment) {
  OrderedJson value = OrderedJson::object();
  value["OMP_NUM_THREADS"] = environment.omp_num_threads;
  value["OMP_DYNAMIC"] = environment.omp_dynamic ? "TRUE" : "FALSE";
  value["OMP_PROC_BIND"] = environment.omp_proc_bind;
  value["OMP_PLACES"] = environment.omp_places;
  value["OMP_MAX_ACTIVE_LEVELS"] = environment.omp_max_active_levels;
  value["KML_BLAS_THREAD_TYPE"] = environment.kml_blas_thread_type;
  value["OPENBLAS_NUM_THREADS"] = environment.openblas_num_threads;
  value["MKL_NUM_THREADS"] = environment.mkl_num_threads;
  return value;
}

RankAffinityAssignment ParseAssignment(const Json &value) {
  RequireExactKeys(value,
                   {"scheduler_node_index", "node_topology_identity",
                    "local_rank", "numa_id", "cpu_ids", "role"},
                   "assignment");
  const auto &cpu_json = value.at("cpu_ids");
  if (!cpu_json.is_array()) Invalid("assignment.cpu_ids must be an array");
  std::vector<std::size_t> cpus;
  cpus.reserve(cpu_json.size());
  for (const auto &item : cpu_json) {
    if (!item.is_number_unsigned() ||
        item.get<std::uint64_t>() > std::numeric_limits<std::size_t>::max()) {
      Invalid("assignment.cpu_ids contains an invalid id");
    }
    cpus.push_back(static_cast<std::size_t>(item.get<std::uint64_t>()));
  }
  return {RequireSize(value, "scheduler_node_index", "assignment"),
          RequireString(value, "node_topology_identity", "assignment"),
          RequireSize(value, "local_rank", "assignment"),
          RequireSize(value, "numa_id", "assignment"), std::move(cpus),
          RequireString(value, "role", "assignment")};
}

QualifiedThreadBudget ParseBudget(const Json &value) {
  RequireExactKeys(value,
                   {"blas_threads", "panel_compute_workers",
                    "fully_local_workers", "progress_threads"},
                   "selection.budget");
  return {RequireSize(value, "blas_threads", "selection.budget"),
          RequireSize(value, "panel_compute_workers", "selection.budget"),
          RequireSize(value, "fully_local_workers", "selection.budget"),
          RequireSize(value, "progress_threads", "selection.budget")};
}

ThreadSelectionStatus ParseStatus(const std::string &status,
                                  const bool allow_manual) {
  if (status == "qualified") return ThreadSelectionStatus::kQualified;
  if (allow_manual && status == "manual") {
    return ThreadSelectionStatus::kManual;
  }
  if (status == "safe-affinity-fallback") {
    return ThreadSelectionStatus::kSafeAffinityFallback;
  }
  Invalid("selection.status is unsupported");
}

std::optional<std::string> ParseOptionalString(const Json &value,
                                               const char *key,
                                               const std::string &label) {
  const auto &item = value.at(key);
  if (item.is_null()) return std::nullopt;
  if (!item.is_string() || item.get_ref<const std::string &>().empty()) {
    Invalid(label + "." + key + " must be null or a nonempty string");
  }
  return item.get<std::string>();
}

std::optional<std::size_t> ParseOptionalSize(const Json &value,
                                             const char *key,
                                             const std::string &label) {
  const auto &item = value.at(key);
  if (item.is_null()) return std::nullopt;
  if (!item.is_number_unsigned() ||
      item.get<std::uint64_t>() > std::numeric_limits<std::size_t>::max()) {
    Invalid(label + "." + key + " must be null or an unsigned size_t");
  }
  return static_cast<std::size_t>(item.get<std::uint64_t>());
}

ThreadBudgetSelection ParseSelectionV1(const Json &value) {
  RequireExactKeys(value,
                   {"status", "selection_identity", "reason", "budget"},
                   "selection");
  const std::string status = RequireString(value, "status", "selection");
  const auto parsed_status = ParseStatus(status, false);
  return {ParseBudget(value.at("budget")), ThreadSelectionMode::kAuto,
          parsed_status,
          RequireString(value, "selection_identity", "selection"),
          RequireString(value, "reason", "selection"), std::nullopt,
          std::nullopt,
          parsed_status == ThreadSelectionStatus::kSafeAffinityFallback
              ? std::optional<std::size_t>{1}
              : std::nullopt};
}

ThreadBudgetSelection ParseSelectionV2(const Json &value) {
  RequireExactKeys(value,
                   {"requested_mode", "status", "budget",
                    "selection_identity", "reason", "catalog_sha256",
                    "manual_threads", "fallback_threads"},
                   "selection");
  const std::string mode = RequireString(value, "requested_mode", "selection");
  ThreadSelectionMode parsed_mode;
  if (mode == "auto") {
    parsed_mode = ThreadSelectionMode::kAuto;
  } else if (mode == "manual") {
    parsed_mode = ThreadSelectionMode::kManual;
  } else {
    Invalid("selection.requested_mode is unsupported");
  }
  return {ParseBudget(value.at("budget")),
          parsed_mode,
          ParseStatus(RequireString(value, "status", "selection"), true),
          RequireString(value, "selection_identity", "selection"),
          RequireString(value, "reason", "selection"),
          ParseOptionalString(value, "catalog_sha256", "selection"),
          ParseOptionalSize(value, "manual_threads", "selection"),
          ParseOptionalSize(value, "fallback_threads", "selection")};
}

ThreadEnvironment ParseEnvironment(const Json &value) {
  RequireExactKeys(value,
                   {"OMP_NUM_THREADS", "OMP_DYNAMIC", "OMP_PROC_BIND",
                    "OMP_PLACES", "OMP_MAX_ACTIVE_LEVELS",
                    "KML_BLAS_THREAD_TYPE", "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS"},
                   "environment");
  const std::string dynamic =
      RequireString(value, "OMP_DYNAMIC", "environment");
  if (dynamic != "FALSE") Invalid("environment.OMP_DYNAMIC must be FALSE");
  return {RequireSize(value, "OMP_NUM_THREADS", "environment"),
          false,
          RequireString(value, "OMP_PROC_BIND", "environment"),
          RequireString(value, "OMP_PLACES", "environment"),
          RequireSize(value, "OMP_MAX_ACTIVE_LEVELS", "environment"),
          RequireString(value, "KML_BLAS_THREAD_TYPE", "environment"),
          RequireSize(value, "OPENBLAS_NUM_THREADS", "environment"),
          RequireSize(value, "MKL_NUM_THREADS", "environment")};
}

bool SameEnvironment(const ThreadEnvironment &left,
                     const ThreadEnvironment &right) {
  return std::tie(left.omp_num_threads, left.omp_dynamic, left.omp_proc_bind,
                  left.omp_places, left.omp_max_active_levels,
                  left.kml_blas_thread_type, left.openblas_num_threads,
                  left.mkl_num_threads) ==
         std::tie(right.omp_num_threads, right.omp_dynamic,
                  right.omp_proc_bind, right.omp_places,
                  right.omp_max_active_levels, right.kml_blas_thread_type,
                  right.openblas_num_threads, right.mkl_num_threads);
}

std::string BuildThreadLaunchPlanDocumentForSchema(
    const ThreadLaunchPlanInput &input, const ThreadLaunchPlanSchema schema,
    const std::optional<std::string_view> environment_profile_sha256 =
        std::nullopt) {
  RequireCanonicalSha256(input.affinity_policy_sha256,
                         "affinity_policy_sha256");
  if (schema == ThreadLaunchPlanSchema::kV3) {
    if (!environment_profile_sha256.has_value()) {
      Invalid("v3 requires environment_profile_sha256");
    }
    RequireCanonicalSha256(*environment_profile_sha256,
                           "environment_profile_sha256");
  } else if (environment_profile_sha256.has_value()) {
    Invalid("legacy schema cannot bind environment_profile_sha256");
  }
  const auto assignments = CanonicalAssignments(input.assignments);
  const std::size_t affinity = assignments.front().cpu_ids.size();
  if (std::any_of(assignments.begin(), assignments.end(),
                  [affinity](const auto &assignment) {
                    return assignment.cpu_ids.size() != affinity;
                  })) {
    Invalid("every rank must have the same affinity CPU count");
  }
  ValidateSelection(input.selection, affinity, schema);
  const auto environment = DeriveEnvironment(input.selection.budget);
  OrderedJson value = OrderedJson::object();
  switch (schema) {
    case ThreadLaunchPlanSchema::kV1:
      value["schema"] = kSchemaV1;
      break;
    case ThreadLaunchPlanSchema::kV2:
      value["schema"] = kSchemaV2;
      break;
    case ThreadLaunchPlanSchema::kV3:
      value["schema"] = kSchemaV3;
      value["environment_profile_sha256"] =
          *environment_profile_sha256;
      break;
  }
  value["affinity_policy_sha256"] = input.affinity_policy_sha256;
  value["affinity_layout_sha256"] =
      ComputeAffinityLayoutSha256(assignments, input.affinity_policy_sha256);
  value["assignments"] = AssignmentsJson(assignments);
  value["selection"] = schema == ThreadLaunchPlanSchema::kV1
                           ? SelectionJsonV1(input.selection)
                           : SelectionJsonV2(input.selection);
  value["environment"] = EnvironmentJson(environment);
  return value.dump();
}

}  // namespace

VerifiedThreadLaunchPlan::VerifiedThreadLaunchPlan(
    const ThreadLaunchPlanSchema schema,
    std::vector<RankAffinityAssignment> assignments,
    std::string affinity_policy_sha256, std::string affinity_layout_sha256,
    std::optional<std::string> environment_profile_sha256,
    ThreadBudgetSelection selection, ThreadEnvironment environment,
    std::string canonical_document, std::string sha256)
    : schema_(schema),
      assignments_(std::move(assignments)),
      affinity_policy_sha256_(std::move(affinity_policy_sha256)),
      affinity_layout_sha256_(std::move(affinity_layout_sha256)),
      environment_profile_sha256_(std::move(environment_profile_sha256)),
      selection_(std::move(selection)),
      environment_(std::move(environment)),
      canonical_document_(std::move(canonical_document)),
      sha256_(std::move(sha256)) {}

ThreadLaunchPlanSchema VerifiedThreadLaunchPlan::schema() const noexcept {
  return schema_;
}

const std::vector<RankAffinityAssignment> &
VerifiedThreadLaunchPlan::assignments() const noexcept {
  return assignments_;
}

const std::string &
VerifiedThreadLaunchPlan::affinity_policy_sha256() const noexcept {
  return affinity_policy_sha256_;
}

const std::string &
VerifiedThreadLaunchPlan::affinity_layout_sha256() const noexcept {
  return affinity_layout_sha256_;
}

const std::optional<std::string> &
VerifiedThreadLaunchPlan::environment_profile_sha256() const noexcept {
  return environment_profile_sha256_;
}

const ThreadBudgetSelection &VerifiedThreadLaunchPlan::selection()
    const noexcept {
  return selection_;
}

const ThreadEnvironment &VerifiedThreadLaunchPlan::environment()
    const noexcept {
  return environment_;
}

const std::string &VerifiedThreadLaunchPlan::canonical_document()
    const noexcept {
  return canonical_document_;
}

const std::string &VerifiedThreadLaunchPlan::sha256() const noexcept {
  return sha256_;
}

std::string ComputeAffinityLayoutSha256(
    const std::vector<RankAffinityAssignment> &assignments,
    const std::string_view affinity_policy_sha256) {
  RequireCanonicalSha256(affinity_policy_sha256, "affinity_policy_sha256");
  const auto canonical = CanonicalAssignments(assignments);
  OrderedJson value = OrderedJson::object();
  value["affinity_policy_sha256"] = affinity_policy_sha256;
  value["assignments"] = AssignmentsJson(canonical);
  return HashBytes(value.dump());
}

std::string BuildThreadLaunchPlanDocument(const ThreadLaunchPlanInput &input) {
  return BuildThreadLaunchPlanDocumentForSchema(
      input, ThreadLaunchPlanSchema::kV2);
}

std::string BuildThreadLaunchPlanV3Document(
    const ThreadLaunchPlanInput &input,
    const std::string_view environment_profile_sha256) {
  return BuildThreadLaunchPlanDocumentForSchema(
      input, ThreadLaunchPlanSchema::kV3, environment_profile_sha256);
}

std::string HumanThreadSelectionLabel(
    const ThreadBudgetSelection &selection) {
  switch (selection.status) {
    case ThreadSelectionStatus::kQualified:
      return "qualified-to-thread=" +
             std::to_string(selection.budget.blas_threads);
    case ThreadSelectionStatus::kManual:
      return "manual-to-thread=" +
             std::to_string(selection.budget.blas_threads);
    case ThreadSelectionStatus::kSafeAffinityFallback:
      if (selection.budget.blas_threads != 1) {
        Invalid("fallback label requires one BLAS thread");
      }
      return "safe-affinity-fallback-to-thread=1";
  }
  Invalid("selection status is unsupported");
}

VerifiedThreadLaunchPlan VerifyThreadLaunchPlanDocument(
    const std::string_view document) {
  Json value;
  try {
    value = sam::ParseStrictJson(document);
  } catch (const std::exception &error) {
    Invalid(std::string("JSON parse failed: ") + error.what());
  }
  if (!value.is_object() || !value.contains("schema")) {
    Invalid("document is missing key schema");
  }
  const std::string schema_text = RequireString(value, "schema", "document");
  ThreadLaunchPlanSchema schema;
  if (schema_text == kSchemaV1) {
    schema = ThreadLaunchPlanSchema::kV1;
  } else if (schema_text == kSchemaV2) {
    schema = ThreadLaunchPlanSchema::kV2;
  } else if (schema_text == kSchemaV3) {
    schema = ThreadLaunchPlanSchema::kV3;
  } else {
    Invalid("schema is unsupported");
  }
  if (schema == ThreadLaunchPlanSchema::kV3) {
    RequireExactKeys(value,
                     {"schema", "environment_profile_sha256",
                      "affinity_policy_sha256", "affinity_layout_sha256",
                      "assignments", "selection", "environment"},
                     "document");
  } else {
    RequireExactKeys(value,
                     {"schema", "affinity_policy_sha256",
                      "affinity_layout_sha256", "assignments", "selection",
                      "environment"},
                     "document");
  }
  std::optional<std::string> environment_profile_sha256;
  if (schema == ThreadLaunchPlanSchema::kV3) {
    environment_profile_sha256 =
        RequireString(value, "environment_profile_sha256", "document");
    RequireCanonicalSha256(*environment_profile_sha256,
                           "environment_profile_sha256");
  }
  const std::string policy =
      RequireString(value, "affinity_policy_sha256", "document");
  const std::string supplied_layout =
      RequireString(value, "affinity_layout_sha256", "document");
  RequireCanonicalSha256(policy, "affinity_policy_sha256");
  RequireCanonicalSha256(supplied_layout, "affinity_layout_sha256");
  const auto &assignment_json = value.at("assignments");
  if (!assignment_json.is_array() || assignment_json.empty()) {
    Invalid("assignments must be a nonempty array");
  }
  std::vector<RankAffinityAssignment> assignments;
  assignments.reserve(assignment_json.size());
  for (const auto &item : assignment_json) {
    assignments.push_back(ParseAssignment(item));
  }
  assignments = CanonicalAssignments(std::move(assignments));
  const auto selection = schema == ThreadLaunchPlanSchema::kV1
                             ? ParseSelectionV1(value.at("selection"))
                             : ParseSelectionV2(value.at("selection"));
  const auto environment = ParseEnvironment(value.at("environment"));
  const std::string expected = BuildThreadLaunchPlanDocumentForSchema(
      {assignments, policy, selection}, schema,
      environment_profile_sha256.has_value()
          ? std::optional<std::string_view>{*environment_profile_sha256}
          : std::nullopt);
  const std::string computed_layout =
      ComputeAffinityLayoutSha256(assignments, policy);
  if (computed_layout != supplied_layout) Invalid("affinity layout mismatch");
  if (!SameEnvironment(environment, DeriveEnvironment(selection.budget))) {
    Invalid("environment is not derived from the selected budget");
  }
  if (document != expected) Invalid("document is not canonical JSON");
  return VerifiedThreadLaunchPlan(
      schema, std::move(assignments), policy, computed_layout,
      std::move(environment_profile_sha256), selection, environment, expected,
      HashBytes(expected));
}

}  // namespace sam::platform

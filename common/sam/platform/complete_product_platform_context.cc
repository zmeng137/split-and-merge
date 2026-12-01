#include "platform/complete_product_platform_context.h"

#include "contracts/sha256.h"
#include "contracts/strict_json.h"
#include "json.hpp"
#include "local/local_errors.h"
#include "platform/donau_memory_source.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace sam::platform {
namespace {

using Json = nlohmann::json;
using OrderedJson = nlohmann::ordered_json;

constexpr std::string_view kCompleteContextSchema =
    "sam.product-platform-context.v2";
constexpr std::string_view kCompleteContextScope =
    "complete-product-execution";
constexpr std::string_view kProviderSchema =
    "sam.verified-provider-identity.v2";
constexpr std::string_view kBuildSchema = "sam.product-platform-build.v1";
constexpr std::string_view kEmptyCatalogSha256 =
    "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945";
constexpr std::array<std::string_view, 4> kRequiredKernels{
    "norm", "pzgemm", "pzgesvd", "within-block-arithmetic"};
constexpr std::string_view kFallbackIdentity = "safe-affinity-fallback";

/// The only resource representation used after raw evidence is accepted.
/// Resource constructors establish node, rank, and CPU canonical ordering.
struct NormalizedCompleteResources final {
  NormalizedCompleteResources(
      const sam::resource::ResourceInventory &inventory_input,
      const sam::resource::ExclusiveRankQuota &quota_input,
      const sam::distributed::ProcessGroupPlacement &placement_input,
      std::vector<ProductPlatformMemoryEvidenceInput> memory_evidence_input)
      : inventory(inventory_input),
        quota(quota_input),
        placement(placement_input),
        memory_evidence(std::move(memory_evidence_input)) {}

  sam::resource::ResourceInventory inventory;
  sam::resource::ExclusiveRankQuota quota;
  sam::distributed::ProcessGroupPlacement placement;
  std::vector<ProductPlatformMemoryEvidenceInput> memory_evidence;
};

[[noreturn]] void Invalid(const std::string &message) {
  throw sam::local::LocalInputError(message);
}

bool IsLowerSha256(const std::string &value) noexcept {
  if (value.size() != 64U) return false;
  for (const unsigned char character : value) {
    if (!((character >= '0' && character <= '9') ||
          (character >= 'a' && character <= 'f'))) {
      return false;
    }
  }
  return true;
}

void RequireExactKeys(const Json &value,
                      const std::initializer_list<const char *> expected,
                      const char *label) {
  if (!value.is_object()) Invalid(std::string(label) + " must be an object");
  std::set<std::string> expected_keys;
  for (const char *key : expected) expected_keys.emplace(key);
  std::set<std::string> actual_keys;
  for (auto iterator = value.begin(); iterator != value.end(); ++iterator) {
    actual_keys.emplace(iterator.key());
  }
  if (actual_keys != expected_keys) {
    Invalid(std::string(label) + " has missing or unexpected fields");
  }
}

const std::string &ReadString(const Json &object, const char *key,
                              const char *label) {
  const Json &value = object.at(key);
  if (!value.is_string()) Invalid(std::string(label) + " must be a string");
  return value.get_ref<const std::string &>();
}

std::optional<std::string> ReadOptionalString(
    const Json &object, const char *key, const char *label) {
  const Json &value = object.at(key);
  if (value.is_null()) return std::nullopt;
  if (!value.is_string()) {
    Invalid(std::string(label) + " must be a string or null");
  }
  return value.get<std::string>();
}

std::size_t ReadSize(const Json &object, const char *key, const char *label) {
  const Json &value = object.at(key);
  if (!value.is_number_unsigned()) {
    Invalid(std::string(label) + " must be an unsigned integer");
  }
  return value.get<std::size_t>();
}

std::uint64_t ReadU64(const Json &object, const char *key, const char *label) {
  const Json &value = object.at(key);
  if (!value.is_number_unsigned()) {
    Invalid(std::string(label) + " must be an unsigned integer");
  }
  return value.get<std::uint64_t>();
}

bool ReadBool(const Json &object, const char *key, const char *label) {
  const Json &value = object.at(key);
  if (!value.is_boolean()) Invalid(std::string(label) + " must be boolean");
  return value.get<bool>();
}

ProductToolIdentity ParseTool(const Json &value, const char *label) {
  RequireExactKeys(value, {"canonical_path", "sha256"}, label);
  return {ReadString(value, "canonical_path", label),
          ReadString(value, "sha256", label)};
}

ProviderIdentityInput ParseProvider(const Json &value) {
  RequireExactKeys(value,
                   {"schema", "family", "integer_abi", "complex128_bytes",
                    "complex128_alignment", "libraries", "capabilities",
                    "qualification_evidence_sha256", "provider_fingerprint"},
                   "complete provider identity");
  if (ReadString(value, "schema", "provider schema") != kProviderSchema) {
    Invalid("complete provider identity schema is invalid");
  }
  const Json &library_values = value.at("libraries");
  if (!library_values.is_array()) Invalid("provider libraries must be an array");
  std::vector<ProviderLibraryIdentity> libraries;
  libraries.reserve(library_values.size());
  for (const Json &library : library_values) {
    RequireExactKeys(library, {"role", "soname", "canonical_path", "sha256"},
                     "provider library");
    libraries.push_back({ReadString(library, "role", "provider library role"),
                         ReadOptionalString(library, "soname",
                                            "provider library SONAME"),
                         ReadString(library, "canonical_path", "provider library path"),
                         ReadString(library, "sha256", "provider library digest")});
  }
  const Json &capabilities = value.at("capabilities");
  RequireExactKeys(capabilities, {"pzgemm", "pzgesvd"},
                   "provider capabilities");
  return {ReadString(value, "family", "provider family"),
          ReadString(value, "integer_abi", "provider integer ABI"),
          ReadSize(value, "complex128_bytes", "provider complex128 bytes"),
          ReadSize(value, "complex128_alignment", "provider complex128 alignment"),
          std::move(libraries),
          {{"pzgemm", ReadBool(capabilities, "pzgemm", "PZGEMM")},
           {"pzgesvd", ReadBool(capabilities, "pzgesvd", "PZGESVD")}},
          ReadString(value, "qualification_evidence_sha256",
                     "provider qualification evidence"),
          ReadString(value, "provider_fingerprint", "provider fingerprint")};
}

ProductPlatformBuildIdentityInput ParseBuild(const Json &value) {
  RequireExactKeys(value,
                   {"schema", "profile", "architecture", "compiler",
                    "mpi_compiler_wrapper", "mpi_launcher", "provider_fingerprint",
                    "link_manifest_sha256", "complex128_bytes",
                    "complex128_alignment", "build_fingerprint"},
                   "complete build identity");
  if (ReadString(value, "schema", "build schema") != kBuildSchema) {
    Invalid("complete build identity schema is invalid");
  }
  return {ReadString(value, "profile", "build profile"),
          ReadString(value, "architecture", "build architecture"),
          ParseTool(value.at("compiler"), "compiler identity"),
          ParseTool(value.at("mpi_compiler_wrapper"), "MPI compiler wrapper identity"),
          ParseTool(value.at("mpi_launcher"), "MPI launcher identity"),
          ReadString(value, "provider_fingerprint", "build provider fingerprint"),
          ReadString(value, "link_manifest_sha256", "build link manifest"),
          ReadSize(value, "complex128_bytes", "build complex128 bytes"),
          ReadSize(value, "complex128_alignment", "build complex128 alignment"),
          ReadString(value, "build_fingerprint", "build fingerprint")};
}

std::vector<std::size_t> ParseSizeArray(const Json &value, const char *label) {
  if (!value.is_array()) Invalid(std::string(label) + " must be an array");
  std::vector<std::size_t> values;
  values.reserve(value.size());
  for (const Json &item : value) {
    if (!item.is_number_unsigned()) {
      Invalid(std::string(label) + " must contain unsigned integers");
    }
    values.push_back(item.get<std::size_t>());
  }
  return values;
}

std::array<std::size_t, 2> ParseGrid(const Json &value) {
  const auto values = ParseSizeArray(value, "process grid");
  if (values.size() != 2) Invalid("process grid must have two dimensions");
  return {values[0], values[1]};
}

sam::resource::NodeResourceCapacityInput ParseNode(const Json &value) {
  RequireExactKeys(value, {"node_id", "physical_cpu_ids", "hbm_bytes", "ddr_bytes"},
                   "resource node");
  return {ReadString(value, "node_id", "resource node id"),
          ParseSizeArray(value.at("physical_cpu_ids"), "resource node CPUs"),
          ReadSize(value, "hbm_bytes", "resource node HBM"),
          ReadSize(value, "ddr_bytes", "resource node DDR")};
}

sam::resource::ExclusiveRankAllocationInput ParseAllocation(const Json &value) {
  RequireExactKeys(value, {"world_rank", "node_id", "numa_id", "exclusive_cpu_ids",
                           "hbm_quota_bytes", "ddr_quota_bytes"},
                   "exclusive rank allocation");
  return {ReadSize(value, "world_rank", "allocation world rank"),
          ReadString(value, "node_id", "allocation node id"),
          ReadSize(value, "numa_id", "allocation NUMA id"),
          ParseSizeArray(value.at("exclusive_cpu_ids"), "allocation CPUs"),
          ReadSize(value, "hbm_quota_bytes", "allocation HBM"),
          ReadSize(value, "ddr_quota_bytes", "allocation DDR")};
}

ProductPlatformMemoryEvidenceInput ParseMemoryEvidence(const Json &value) {
  RequireExactKeys(value,
                   {"world_rank", "source", "budget_bytes",
                    "normalized_evidence_sha256"},
                   "memory evidence");
  return {ReadSize(value, "world_rank", "memory world rank"),
          ReadString(value, "source", "memory source"),
          ReadSize(value, "budget_bytes", "memory budget"),
          ReadString(value, "normalized_evidence_sha256", "memory evidence digest")};
}

CompleteProductPlatformResourcesInput ParseResources(const Json &value) {
  RequireExactKeys(value,
                   {"inventory_version", "nodes", "allocation_version",
                    "allocations", "memory_evidence", "inventory_fingerprint",
                    "quota_fingerprint"},
                   "complete resources");
  if (!value.at("nodes").is_array() || !value.at("allocations").is_array() ||
      !value.at("memory_evidence").is_array()) {
    Invalid("complete resources arrays are invalid");
  }
  std::vector<sam::resource::NodeResourceCapacityInput> nodes;
  for (const Json &node : value.at("nodes")) nodes.push_back(ParseNode(node));
  std::vector<sam::resource::ExclusiveRankAllocationInput> allocations;
  for (const Json &allocation : value.at("allocations")) {
    allocations.push_back(ParseAllocation(allocation));
  }
  std::vector<ProductPlatformMemoryEvidenceInput> memory_evidence;
  for (const Json &evidence : value.at("memory_evidence")) {
    memory_evidence.push_back(ParseMemoryEvidence(evidence));
  }
  return {ReadString(value, "inventory_version", "inventory version"),
          std::move(nodes),
          ReadString(value, "allocation_version", "allocation version"),
          std::move(allocations),
          std::move(memory_evidence),
          ReadU64(value, "inventory_fingerprint", "inventory fingerprint"),
          ReadString(value, "quota_fingerprint", "quota fingerprint")};
}

CompleteProductPlatformProcessGroupInput ParseProcessGroup(const Json &value) {
  RequireExactKeys(value,
                   {"process_group_id", "world_ranks_by_logical_rank",
                    "process_grid", "ranks_per_node", "placement_fingerprint"},
                   "complete process group");
  return {ReadString(value, "process_group_id", "process group id"),
          ParseSizeArray(value.at("world_ranks_by_logical_rank"),
                         "process group world ranks"),
          ParseGrid(value.at("process_grid")),
          ReadSize(value, "ranks_per_node", "ranks per node"),
          ReadU64(value, "placement_fingerprint", "placement fingerprint")};
}

CompleteProductPlatformRankThreadInput ParseRankThread(const Json &value) {
  RequireExactKeys(value,
                   {"world_rank", "affinity_cpu_count", "panel_compute_workers",
                    "fully_local_workers", "qualified", "selection_identity",
                    "fingerprint"},
                   "rank thread budget");
  return {ReadSize(value, "world_rank", "thread world rank"),
          ReadSize(value, "affinity_cpu_count", "thread affinity CPU count"),
          ReadSize(value, "panel_compute_workers", "panel workers"),
          ReadSize(value, "fully_local_workers", "local workers"),
          ReadBool(value, "qualified", "thread qualification"),
          ReadString(value, "selection_identity", "thread selection identity"),
          ReadU64(value, "fingerprint", "thread fingerprint")};
}

CompleteProductPlatformThreadPolicyInput ParseThreadPolicy(const Json &value) {
  RequireExactKeys(value,
                   {"mode", "catalog_fingerprint", "required_kernel_classes",
                    "blas_threads", "progress_threads", "rank_budgets"},
                   "complete thread policy");
  if (!value.at("required_kernel_classes").is_array() ||
      !value.at("rank_budgets").is_array()) {
    Invalid("complete thread policy arrays are invalid");
  }
  std::vector<std::string> kernels;
  for (const Json &kernel : value.at("required_kernel_classes")) {
    if (!kernel.is_string()) Invalid("required kernel class must be a string");
    kernels.push_back(kernel.get<std::string>());
  }
  std::vector<CompleteProductPlatformRankThreadInput> ranks;
  for (const Json &rank : value.at("rank_budgets")) {
    ranks.push_back(ParseRankThread(rank));
  }
  return {ReadString(value, "mode", "thread mode"),
          ReadString(value, "catalog_fingerprint", "thread catalog fingerprint"),
          std::move(kernels),
          ReadSize(value, "blas_threads", "BLAS threads"),
          ReadSize(value, "progress_threads", "progress threads"),
          std::move(ranks)};
}

CompleteProductPlatformSharedFilesystemInput ParseSharedFilesystem(
    const Json &value) {
  const bool explicit_backend = value.contains("payload_backend") ||
                                value.contains("posix_payload_fsync");
  if (explicit_backend) {
    RequireExactKeys(value,
                     {"rank_count", "node_count", "mpi_file_sync", "rename_noreplace",
                      "file_fsync", "directory_fsync", "all_rank_readback",
                      "checkpoint_publish_resume", "evidence_sha256",
                      "payload_backend", "posix_payload_fsync"},
                     "shared filesystem evidence");
  } else {
    RequireExactKeys(value,
                     {"rank_count", "node_count", "mpi_file_sync", "rename_noreplace",
                      "file_fsync", "directory_fsync", "all_rank_readback",
                      "checkpoint_publish_resume", "evidence_sha256"},
                     "shared filesystem evidence");
  }
  return {ReadSize(value, "rank_count", "shared filesystem rank count"),
          ReadSize(value, "node_count", "shared filesystem node count"),
          ReadBool(value, "mpi_file_sync", "MPI file sync"),
          ReadBool(value, "rename_noreplace", "rename noreplace"),
          ReadBool(value, "file_fsync", "file fsync"),
          ReadBool(value, "directory_fsync", "directory fsync"),
          ReadBool(value, "all_rank_readback", "all-rank readback"),
          ReadBool(value, "checkpoint_publish_resume", "checkpoint resume"),
          ReadString(value, "evidence_sha256", "shared filesystem evidence"),
          explicit_backend ? ReadString(value, "payload_backend", "payload backend") : "mpi-io",
          explicit_backend && ReadBool(value, "posix_payload_fsync", "POSIX payload fsync")};
}

CompleteProductPlatformContextInput ParseContext(std::string_view document) {
  try {
    const Json value = sam::ParseStrictJson(document);
    RequireExactKeys(value,
                     {"schema", "scope", "provider", "build",
                      "sam_qualification_manifest", "resources", "process_group",
                      "thread_policy", "shared_filesystem", "context_fingerprint"},
                     "complete product platform context");
    if (ReadString(value, "schema", "context schema") != kCompleteContextSchema ||
        ReadString(value, "scope", "context scope") != kCompleteContextScope) {
      Invalid("complete product platform context schema or scope is invalid");
    }
    return {ParseProvider(value.at("provider")),
            ParseBuild(value.at("build")),
            ReadString(value, "sam_qualification_manifest", "SAM qualification manifest"),
            ParseResources(value.at("resources")),
            ParseProcessGroup(value.at("process_group")),
            ParseThreadPolicy(value.at("thread_policy")),
            ParseSharedFilesystem(value.at("shared_filesystem")),
            ReadString(value, "context_fingerprint", "context fingerprint")};
  } catch (const sam::local::LocalInputError &) {
    throw;
  } catch (const nlohmann::json::exception &error) {
    Invalid(std::string("complete product platform context JSON type error: ") +
            error.what());
  } catch (const std::invalid_argument &error) {
    Invalid(std::string("complete product platform context JSON is invalid: ") +
            error.what());
  }
}

OrderedJson ToolDocument(const ProductToolIdentity &tool) {
  OrderedJson document = OrderedJson::object();
  document["canonical_path"] = tool.canonical_path;
  document["sha256"] = tool.sha256;
  return document;
}

OrderedJson ProviderDocument(const ProviderIdentityInput &input) {
  OrderedJson document = OrderedJson::object();
  document["schema"] = kProviderSchema;
  document["family"] = input.family;
  document["integer_abi"] = input.integer_abi;
  document["complex128_bytes"] = input.complex128_bytes;
  document["complex128_alignment"] = input.complex128_alignment;
  OrderedJson libraries = OrderedJson::array();
  for (const auto &library : input.libraries) {
    OrderedJson item = OrderedJson::object();
    item["role"] = library.role;
    if (library.soname.has_value()) {
      item["soname"] = *library.soname;
    } else {
      item["soname"] = nullptr;
    }
    item["canonical_path"] = library.canonical_path;
    item["sha256"] = library.sha256;
    libraries.push_back(std::move(item));
  }
  document["libraries"] = std::move(libraries);
  OrderedJson capabilities = OrderedJson::object();
  capabilities["pzgemm"] = input.capabilities.at("pzgemm");
  capabilities["pzgesvd"] = input.capabilities.at("pzgesvd");
  document["capabilities"] = std::move(capabilities);
  document["qualification_evidence_sha256"] = input.qualification_evidence_sha256;
  document["provider_fingerprint"] = input.provider_fingerprint;
  return document;
}

OrderedJson BuildDocument(const ProductPlatformBuildIdentityInput &input) {
  OrderedJson document = OrderedJson::object();
  document["schema"] = kBuildSchema;
  document["profile"] = input.profile;
  document["architecture"] = input.architecture;
  document["compiler"] = ToolDocument(input.compiler);
  document["mpi_compiler_wrapper"] = ToolDocument(input.mpi_compiler_wrapper);
  document["mpi_launcher"] = ToolDocument(input.mpi_launcher);
  document["provider_fingerprint"] = input.provider_fingerprint;
  document["link_manifest_sha256"] = input.link_manifest_sha256;
  document["complex128_bytes"] = input.complex128_bytes;
  document["complex128_alignment"] = input.complex128_alignment;
  document["build_fingerprint"] = input.build_fingerprint;
  return document;
}

OrderedJson SizeArray(const std::vector<std::size_t> &values) {
  OrderedJson result = OrderedJson::array();
  for (const std::size_t value : values) result.push_back(value);
  return result;
}

OrderedJson NodeDocument(const sam::resource::NodeResourceCapacityInput &node) {
  OrderedJson document = OrderedJson::object();
  document["node_id"] = node.node_id;
  document["physical_cpu_ids"] = SizeArray(node.physical_cpu_ids);
  document["hbm_bytes"] = node.hbm_bytes;
  document["ddr_bytes"] = node.ddr_bytes;
  return document;
}

OrderedJson AllocationDocument(
    const sam::resource::ExclusiveRankAllocationInput &allocation) {
  OrderedJson document = OrderedJson::object();
  document["world_rank"] = allocation.world_rank;
  document["node_id"] = allocation.node_id;
  document["numa_id"] = allocation.numa_id;
  document["exclusive_cpu_ids"] = SizeArray(allocation.exclusive_cpu_ids);
  document["hbm_quota_bytes"] = allocation.hbm_quota_bytes;
  document["ddr_quota_bytes"] = allocation.ddr_quota_bytes;
  return document;
}

OrderedJson MemoryEvidenceDocument(const ProductPlatformMemoryEvidenceInput &input) {
  OrderedJson document = OrderedJson::object();
  document["world_rank"] = input.world_rank;
  document["source"] = input.source;
  document["budget_bytes"] = input.budget_bytes;
  document["normalized_evidence_sha256"] = input.normalized_evidence_sha256;
  return document;
}

std::string QuotaSha256(const sam::resource::ExclusiveRankQuota &quota);

OrderedJson ResourcesDocument(const NormalizedCompleteResources &resources) {
  OrderedJson document = OrderedJson::object();
  document["inventory_version"] = resources.inventory.version();
  OrderedJson nodes = OrderedJson::array();
  for (const auto &node : resources.inventory.nodes()) {
    nodes.push_back(NodeDocument(node));
  }
  document["nodes"] = std::move(nodes);
  document["allocation_version"] = resources.quota.allocation_version();
  OrderedJson allocations = OrderedJson::array();
  for (const auto &allocation : resources.quota.allocations()) {
    allocations.push_back(AllocationDocument(allocation));
  }
  document["allocations"] = std::move(allocations);
  OrderedJson memory = OrderedJson::array();
  for (const auto &evidence : resources.memory_evidence) {
    memory.push_back(MemoryEvidenceDocument(evidence));
  }
  document["memory_evidence"] = std::move(memory);
  document["inventory_fingerprint"] = resources.inventory.fingerprint();
  document["quota_fingerprint"] = QuotaSha256(resources.quota);
  return document;
}

OrderedJson ProcessGroupDocument(const CompleteProductPlatformProcessGroupInput &input) {
  OrderedJson document = OrderedJson::object();
  document["process_group_id"] = input.process_group_id;
  document["world_ranks_by_logical_rank"] =
      SizeArray(input.world_ranks_by_logical_rank);
  document["process_grid"] = OrderedJson::array({input.process_grid[0],
                                                   input.process_grid[1]});
  document["ranks_per_node"] = input.ranks_per_node;
  document["placement_fingerprint"] = input.placement_fingerprint;
  return document;
}

OrderedJson ThreadPolicyDocument(const CompleteProductPlatformThreadPolicyInput &input) {
  OrderedJson document = OrderedJson::object();
  document["mode"] = input.mode;
  document["catalog_fingerprint"] = input.catalog_fingerprint;
  OrderedJson kernels = OrderedJson::array();
  for (const auto &kernel : input.required_kernel_classes) kernels.push_back(kernel);
  document["required_kernel_classes"] = std::move(kernels);
  document["blas_threads"] = input.blas_threads;
  document["progress_threads"] = input.progress_threads;
  OrderedJson ranks = OrderedJson::array();
  for (const auto &rank : input.rank_budgets) {
    OrderedJson item = OrderedJson::object();
    item["world_rank"] = rank.world_rank;
    item["affinity_cpu_count"] = rank.affinity_cpu_count;
    item["panel_compute_workers"] = rank.panel_compute_workers;
    item["fully_local_workers"] = rank.fully_local_workers;
    item["qualified"] = rank.qualified;
    item["selection_identity"] = rank.selection_identity;
    item["fingerprint"] = rank.fingerprint;
    ranks.push_back(std::move(item));
  }
  document["rank_budgets"] = std::move(ranks);
  return document;
}

OrderedJson SharedFilesystemDocument(
    const CompleteProductPlatformSharedFilesystemInput &input) {
  OrderedJson document = OrderedJson::object();
  document["rank_count"] = input.rank_count;
  document["node_count"] = input.node_count;
  document["mpi_file_sync"] = input.mpi_file_sync;
  document["rename_noreplace"] = input.rename_noreplace;
  document["file_fsync"] = input.file_fsync;
  document["directory_fsync"] = input.directory_fsync;
  document["all_rank_readback"] = input.all_rank_readback;
  document["checkpoint_publish_resume"] = input.checkpoint_publish_resume;
  document["evidence_sha256"] = input.evidence_sha256;
  // Keep the canonical bytes of legacy MPI-I/O contexts unchanged.
  if (input.payload_backend != "mpi-io" || input.posix_payload_fsync) {
    document["payload_backend"] = input.payload_backend;
    document["posix_payload_fsync"] = input.posix_payload_fsync;
  }
  return document;
}

std::string HashCanonical(const OrderedJson &document) {
  const std::string payload = document.dump();
  return sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t *>(payload.data()), payload.size()));
}

GenericMpiQualificationExpectation QualificationExpectation(
    const VerifiedProviderIdentity &provider,
    const ProductPlatformBuildIdentity &build, const std::size_t world_ranks,
    const std::array<std::size_t, 2> process_grid,
    const VerifiedGenericMpiQualification* live_qualification = nullptr) {
  return {provider.family(),
          build.fingerprint(),
          build.compiler().sha256,
          build.mpi_compiler_wrapper().sha256,
          provider.fingerprint(),
          provider.integer_abi(),
          provider.complex128_bytes(),
          provider.complex128_alignment(),
           world_ranks,
           process_grid,
          live_qualification ? live_qualification->evidence().qualification_test_digest
                             : provider.qualification_evidence_sha256(),
          live_qualification ? live_qualification->scope()
                             : GenericMpiQualificationScope::kNumericalPassed};
}

std::string QuotaSha256(const sam::resource::ExclusiveRankQuota &quota) {
  const std::string description = sam::resource::DescribeExclusiveRankQuota(quota);
  return sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t *>(description.data()), description.size()));
}

void ValidateThreadPolicy(
    const CompleteProductPlatformThreadPolicyInput &policy,
    const sam::resource::ExclusiveRankQuota &quota) {
  const bool manual = policy.mode == "manual";
  if ((!manual && policy.mode != kFallbackIdentity) ||
      policy.catalog_fingerprint != kEmptyCatalogSha256 ||
      policy.required_kernel_classes.size() != kRequiredKernels.size() ||
      (manual ? policy.blas_threads == 0
              : policy.blas_threads != 1) || policy.progress_threads != 0 ||
      policy.rank_budgets.size() != quota.rank_count()) {
    Invalid("complete thread policy requires fallback T1 or positive manual threads");
  }
  for (std::size_t index = 0; index < kRequiredKernels.size(); ++index) {
    if (policy.required_kernel_classes[index] != kRequiredKernels[index]) {
      Invalid("complete thread policy has wrong required kernel classes");
    }
  }
  // Match manual selection: each rank must reserve an affinity CPU beyond BLAS.
  for (std::size_t rank = 0; rank < policy.rank_budgets.size(); ++rank) {
    const auto &budget = policy.rank_budgets[rank];
    const auto &allocation = quota.allocations()[rank];
    const std::size_t expected_workers =
        allocation.exclusive_cpu_ids.size() > policy.blas_threads ? 1U : 0U;
    const std::string expected_identity =
        manual ? "manual:" + std::to_string(policy.blas_threads)
               : std::string(kFallbackIdentity);
    if (budget.world_rank != rank ||
        budget.affinity_cpu_count != allocation.exclusive_cpu_ids.size() ||
        budget.panel_compute_workers != expected_workers ||
        budget.fully_local_workers != expected_workers ||
        (manual && policy.blas_threads >= budget.affinity_cpu_count) ||
        budget.qualified || budget.selection_identity != expected_identity ||
        budget.fingerprint == 0) {
      Invalid("complete rank thread budget is invalid");
    }
  }
}

void ValidateMemoryEvidence(
    const std::vector<ProductPlatformMemoryEvidenceInput> &evidence,
    const sam::resource::ExclusiveRankQuota &quota) {
  if (evidence.size() != quota.rank_count()) {
    Invalid("complete memory evidence count is invalid");
  }
  for (std::size_t rank = 0; rank < evidence.size(); ++rank) {
    const auto &item = evidence[rank];
    if (item.world_rank != rank ||
        !IsCanonicalDonauMemorySource(item.source) ||
        item.budget_bytes != quota.allocations()[rank].ddr_quota_bytes ||
        !IsLowerSha256(item.normalized_evidence_sha256)) {
      Invalid("complete memory evidence is invalid");
    }
  }
}

void ValidateSharedFilesystem(
    const CompleteProductPlatformSharedFilesystemInput &filesystem,
    const NormalizedCompleteResources &resources) {
  const bool payload_sync_verified =
      (filesystem.payload_backend == "mpi-io" && filesystem.mpi_file_sync &&
       !filesystem.posix_payload_fsync) ||
      (filesystem.payload_backend == "posix" && !filesystem.mpi_file_sync &&
       filesystem.posix_payload_fsync);
  if (filesystem.rank_count != resources.quota.rank_count() ||
      filesystem.node_count != resources.inventory.node_count() ||
      !payload_sync_verified || !filesystem.rename_noreplace ||
      !filesystem.file_fsync || !filesystem.directory_fsync ||
      !filesystem.all_rank_readback || !filesystem.checkpoint_publish_resume ||
      !IsLowerSha256(filesystem.evidence_sha256)) {
    Invalid("complete shared filesystem evidence is invalid");
  }
}

NormalizedCompleteResources NormalizeResources(
    const CompleteProductPlatformContextInput &input) {
  const auto inventory = sam::resource::BuildResourceInventory(
      input.resources.inventory_version, sam::resource::ResourceFactSource::kObserved,
      input.resources.nodes);
  if (inventory.node_count() == 0 || inventory.fingerprint() !=
                                      input.resources.inventory_fingerprint) {
    Invalid("complete resource inventory does not match its evidence");
  }
  for (const auto &node : inventory.nodes()) {
    if (node.hbm_bytes != 0 || node.ddr_bytes == 0) {
      Invalid("complete resource inventory has unsupported memory capacity");
    }
  }
  const auto quota = sam::resource::BuildExclusiveRankQuota(
      inventory, input.resources.allocation_version, input.resources.allocations);
  if (quota.rank_count() == 0 || !IsLowerSha256(input.resources.quota_fingerprint) ||
      input.resources.quota_fingerprint != QuotaSha256(quota)) {
    Invalid("complete resource quota does not match its evidence");
  }
  for (const auto &allocation : quota.allocations()) {
    if (allocation.hbm_quota_bytes != 0 || allocation.ddr_quota_bytes == 0) {
      Invalid("complete allocation has unsupported memory quota");
    }
  }
  std::map<std::string, std::size_t> ranks_by_node;
  for (const auto &allocation : quota.allocations()) {
    ++ranks_by_node[allocation.node_id];
  }
  const std::size_t ranks_per_node = input.process_group.ranks_per_node;
  if (ranks_per_node == 0 ||
      inventory.node_count() >
          std::numeric_limits<std::size_t>::max() / ranks_per_node ||
      inventory.node_count() * ranks_per_node != quota.rank_count()) {
    Invalid("complete process group shape is invalid");
  }
  for (const auto &node : inventory.nodes()) {
    if (ranks_by_node[node.node_id] != ranks_per_node) {
      Invalid("complete allocation is not uniform across nodes");
    }
  }
  const auto &world_ranks = input.process_group.world_ranks_by_logical_rank;
  const auto grid = input.process_group.process_grid;
  if (world_ranks.size() != quota.rank_count() || grid[0] == 0 ||
      grid[1] == 0 ||
      grid[0] > std::numeric_limits<std::size_t>::max() / grid[1] ||
      grid[0] * grid[1] != quota.rank_count()) {
    Invalid("complete process group shape is invalid");
  }
  for (std::size_t rank = 0; rank < world_ranks.size(); ++rank) {
    if (world_ranks[rank] != rank) {
      Invalid("complete process group ranks are not canonical");
    }
  }
  const auto placement = sam::distributed::BuildProcessGroupPlacement(
      inventory, quota,
      {input.process_group.process_group_id,
       input.process_group.world_ranks_by_logical_rank});
  if (placement.fingerprint() != input.process_group.placement_fingerprint ||
      placement.ranks().size() != quota.rank_count()) {
    Invalid("complete process group placement does not match its evidence");
  }
  ValidateMemoryEvidence(input.resources.memory_evidence, quota);
  return NormalizedCompleteResources(
      inventory, quota, placement, input.resources.memory_evidence);
}

void ValidateCompleteInput(const CompleteProductPlatformContextInput &input,
                           const NormalizedCompleteResources &resources,
                           const VerifiedGenericMpiQualification* live_qualification = nullptr) {
  if (live_qualification &&
      live_qualification->manifest() != input.sam_qualification_manifest) {
    Invalid("complete context differs from independently verified live qualification");
  }
  const auto provider = VerifyProviderIdentity(input.provider);
  const auto build = VerifyProductPlatformBuildIdentity(input.build, provider);
  (void)VerifyGenericMpiQualificationManifest(
      input.sam_qualification_manifest,
      QualificationExpectation(provider, build, resources.quota.rank_count(),
                               input.process_group.process_grid, live_qualification));
  ValidateThreadPolicy(input.thread_policy, resources.quota);
  ValidateSharedFilesystem(input.shared_filesystem, resources);
}

OrderedJson ContextPayload(const CompleteProductPlatformContextInput &input,
                           const NormalizedCompleteResources &resources) {
  OrderedJson document = OrderedJson::object();
  document["schema"] = kCompleteContextSchema;
  document["scope"] = kCompleteContextScope;
  document["provider"] = ProviderDocument(input.provider);
  document["build"] = BuildDocument(input.build);
  document["sam_qualification_manifest"] = input.sam_qualification_manifest;
  document["resources"] = ResourcesDocument(resources);
  document["process_group"] = ProcessGroupDocument(input.process_group);
  document["thread_policy"] = ThreadPolicyDocument(input.thread_policy);
  document["shared_filesystem"] = SharedFilesystemDocument(input.shared_filesystem);
  return document;
}

std::string BuildDocument(const CompleteProductPlatformContextInput &input,
                          const NormalizedCompleteResources &resources) {
  OrderedJson document = ContextPayload(input, resources);
  const std::string fingerprint = HashCanonical(document);
  if (!IsLowerSha256(input.context_fingerprint) ||
      input.context_fingerprint != fingerprint) {
    Invalid("complete context fingerprint does not match canonical evidence");
  }
  document["context_fingerprint"] = input.context_fingerprint;
  return document.dump();
}

}  // namespace

std::string ComputeCompleteProductPlatformContextFingerprint(
    const CompleteProductPlatformContextInput &input,
    const VerifiedGenericMpiQualification* live_qualification) {
  auto resources = NormalizeResources(input);
  ValidateCompleteInput(input, resources, live_qualification);
  return HashCanonical(ContextPayload(input, resources));
}

std::string BuildCompleteProductPlatformContextDocument(
    const CompleteProductPlatformContextInput &input,
    const VerifiedGenericMpiQualification* live_qualification) {
  const auto resources = NormalizeResources(input);
  ValidateCompleteInput(input, resources, live_qualification);
  return BuildDocument(input, resources);
}

VerifiedCompleteProductPlatformContext VerifyCompleteProductPlatformContextDocument(
    const std::string_view document,
    const CompleteProductPlatformContextExpectation &expectation) {
  if (!IsLowerSha256(expectation.provider_fingerprint) ||
      !IsLowerSha256(expectation.build_fingerprint) ||
      expectation.expected_rank_count == 0) {
    Invalid("complete context expectation is invalid");
  }
  CompleteProductPlatformContextInput input = ParseContext(document);
  auto resources = NormalizeResources(input);
  ValidateCompleteInput(input, resources, expectation.live_qualification);
  const std::string canonical = BuildDocument(input, resources);
  if (canonical != document) {
    Invalid("complete product platform context is not canonical");
  }
  auto provider = VerifyProviderIdentity(input.provider);
  auto build = VerifyProductPlatformBuildIdentity(input.build, provider);
  if (provider.fingerprint() != expectation.provider_fingerprint ||
      build.fingerprint() != expectation.build_fingerprint ||
      resources.quota.rank_count() != expectation.expected_rank_count) {
    Invalid("complete product platform context differs from expected build");
  }
  auto qualification = VerifyGenericMpiQualificationManifest(
      input.sam_qualification_manifest,
      QualificationExpectation(provider, build, resources.quota.rank_count(),
                               input.process_group.process_grid, expectation.live_qualification));
  return VerifiedCompleteProductPlatformContext(
      std::move(provider), std::move(build), std::move(qualification),
      resources.inventory, resources.quota, resources.placement,
      std::move(resources.memory_evidence), std::move(input.thread_policy),
      std::move(input.shared_filesystem), input.process_group.process_grid,
      canonical, input.context_fingerprint);
}

}  // namespace sam::platform

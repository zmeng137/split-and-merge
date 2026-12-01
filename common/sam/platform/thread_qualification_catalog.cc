#include "platform/thread_qualification_catalog.h"

#include <algorithm>
#include <limits>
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

constexpr char kSchemaV1[] = "sam.thread-qualification-catalog.v1";
constexpr char kSchemaV2[] = "sam.thread-qualification-catalog.v2";
constexpr char kSelectionBasis[] = "pzgesvd-primary";
constexpr char kBenchmarkSuite[] =
    "lingsheng-svd8192x4096-ten-gate-v1";

[[noreturn]] void Invalid(const std::string &message) {
  throw std::invalid_argument("thread qualification catalog: " + message);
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

std::uint64_t RequireUInt64(const Json &value, const char *key,
                            const std::string &label) {
  const auto &item = value.at(key);
  if (!item.is_number_unsigned()) {
    Invalid(label + "." + key + " must be an unsigned integer");
  }
  return item.get<std::uint64_t>();
}

std::size_t RequireSize(const Json &value, const char *key,
                        const std::string &label) {
  const auto number = RequireUInt64(value, key, label);
  if (number > std::numeric_limits<std::size_t>::max()) {
    Invalid(label + "." + key + " exceeds size_t");
  }
  return static_cast<std::size_t>(number);
}

void RequireCanonicalSha256(const std::string &text,
                            const std::string &label) {
  try {
    if (sam::Sha256Hex(sam::ParseSha256Hex(text)) != text) {
      Invalid(label + " is not canonical lowercase SHA-256");
    }
  } catch (const std::invalid_argument &) {
    Invalid(label + " is not canonical lowercase SHA-256");
  }
}

const char *KernelName(const ThreadKernelClass kernel) {
  switch (kernel) {
    case ThreadKernelClass::kPzgesvd:
      return "pzgesvd";
    case ThreadKernelClass::kPzgemm:
      return "pzgemm";
    case ThreadKernelClass::kWithinBlockArithmetic:
      return "within-block-arithmetic";
    case ThreadKernelClass::kNorm:
      return "norm";
  }
  Invalid("unknown kernel class");
}

ThreadKernelClass ParseKernel(const std::string &name) {
  if (name == "pzgesvd") return ThreadKernelClass::kPzgesvd;
  if (name == "pzgemm") return ThreadKernelClass::kPzgemm;
  if (name == "within-block-arithmetic") {
    return ThreadKernelClass::kWithinBlockArithmetic;
  }
  if (name == "norm") return ThreadKernelClass::kNorm;
  Invalid("record.key.kernel_class is unsupported");
}

auto KeyTuple(const ThreadQualificationKey &key) {
  return std::tie(key.provider_identity, key.backend_build_identity,
                  key.validation_manifest_identity, key.hardware_identity,
                  key.node_count, key.world_ranks, key.ranks_per_node,
                  key.process_grid, key.affinity_cpu_count,
                  key.affinity_layout_sha256, key.kernel_class);
}

bool SameKey(const ThreadQualificationKey &left,
             const ThreadQualificationKey &right) {
  return KeyTuple(left) == KeyTuple(right);
}

void ValidateKey(const ThreadQualificationKey &key) {
  if (key.provider_identity.empty() || key.backend_build_identity.empty() ||
      key.validation_manifest_identity.empty() ||
      key.hardware_identity.empty()) {
    Invalid("record key contains an empty identity");
  }
  if (key.node_count == 0 || key.world_ranks == 0 ||
      key.ranks_per_node.size() != key.node_count ||
      key.process_grid[0] == 0 || key.process_grid[1] == 0 ||
      key.affinity_cpu_count == 0) {
    Invalid("record key contains an invalid topology");
  }
  std::size_t rank_sum = 0;
  for (const auto ranks : key.ranks_per_node) {
    if (ranks == 0 || ranks > key.world_ranks - rank_sum) {
      Invalid("record key ranks_per_node is inconsistent");
    }
    rank_sum += ranks;
  }
  if (rank_sum != key.world_ranks ||
      key.process_grid[0] > key.world_ranks / key.process_grid[1] ||
      key.process_grid[0] * key.process_grid[1] != key.world_ranks) {
    Invalid("record key rank topology is inconsistent");
  }
  RequireCanonicalSha256(key.affinity_layout_sha256,
                         "record.key.affinity_layout_sha256");
  static_cast<void>(KernelName(key.kernel_class));
}

void ValidateBudget(const ThreadQualificationRecord &record) {
  const auto &budget = record.budget;
  const std::size_t affinity = record.key.affinity_cpu_count;
  if (budget.blas_threads != 1 && budget.blas_threads != 2 &&
      budget.blas_threads != 4) {
    Invalid("record budget blas_threads is outside {1,2,4}");
  }
  if (budget.progress_threads != 0) {
    Invalid("record budget progress_threads must be zero");
  }
  if (record.qualification_fingerprint == 0) {
    Invalid("record qualification_fingerprint must be nonzero");
  }
  if (budget.blas_threads > affinity ||
      budget.panel_compute_workers >= affinity ||
      budget.fully_local_workers >= affinity) {
    Invalid("record budget exceeds rank affinity");
  }
  if (budget.panel_compute_workers != 0 &&
      budget.blas_threads > affinity - 1) {
    Invalid("record panel worker overlaps BLAS affinity");
  }
}

void ValidateRecord(const ThreadQualificationRecord &record) {
  ValidateKey(record.key);
  ValidateBudget(record);
}

OrderedJson KeyJson(const ThreadQualificationKey &key) {
  OrderedJson value = OrderedJson::object();
  value["provider_identity"] = key.provider_identity;
  value["backend_build_identity"] = key.backend_build_identity;
  value["validation_manifest_identity"] = key.validation_manifest_identity;
  value["hardware_identity"] = key.hardware_identity;
  value["node_count"] = key.node_count;
  value["world_ranks"] = key.world_ranks;
  value["ranks_per_node"] = key.ranks_per_node;
  value["process_grid"] = key.process_grid;
  value["affinity_cpu_count"] = key.affinity_cpu_count;
  value["affinity_layout_sha256"] = key.affinity_layout_sha256;
  value["kernel_class"] = KernelName(key.kernel_class);
  return value;
}

OrderedJson BudgetJson(const QualifiedThreadBudget &budget) {
  OrderedJson value = OrderedJson::object();
  value["blas_threads"] = budget.blas_threads;
  value["panel_compute_workers"] = budget.panel_compute_workers;
  value["fully_local_workers"] = budget.fully_local_workers;
  value["progress_threads"] = budget.progress_threads;
  return value;
}

OrderedJson RecordJson(const ThreadQualificationRecord &record) {
  OrderedJson value = OrderedJson::object();
  value["key"] = KeyJson(record.key);
  value["budget"] = BudgetJson(record.budget);
  value["qualification_fingerprint"] = record.qualification_fingerprint;
  return value;
}

std::string HashBytes(const std::string &bytes) {
  return sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t *>(bytes.data()), bytes.size()));
}

ThreadQualificationKey ParseKey(const Json &value) {
  RequireExactKeys(
      value,
      {"provider_identity", "backend_build_identity",
       "validation_manifest_identity", "hardware_identity", "node_count",
       "world_ranks", "ranks_per_node", "process_grid",
       "affinity_cpu_count", "affinity_layout_sha256", "kernel_class"},
      "record.key");
  const auto &ranks_json = value.at("ranks_per_node");
  const auto &grid_json = value.at("process_grid");
  if (!ranks_json.is_array() || !grid_json.is_array() ||
      grid_json.size() != 2) {
    Invalid("record.key topology arrays are invalid");
  }
  std::vector<std::size_t> ranks;
  ranks.reserve(ranks_json.size());
  for (const auto &item : ranks_json) {
    if (!item.is_number_unsigned() ||
        item.get<std::uint64_t>() > std::numeric_limits<std::size_t>::max()) {
      Invalid("record.key.ranks_per_node contains an invalid count");
    }
    ranks.push_back(static_cast<std::size_t>(item.get<std::uint64_t>()));
  }
  std::array<std::size_t, 2> grid{};
  for (std::size_t index = 0; index < grid.size(); ++index) {
    const auto &item = grid_json.at(index);
    if (!item.is_number_unsigned() ||
        item.get<std::uint64_t>() > std::numeric_limits<std::size_t>::max()) {
      Invalid("record.key.process_grid contains an invalid count");
    }
    grid[index] = static_cast<std::size_t>(item.get<std::uint64_t>());
  }
  ThreadQualificationKey key{
      RequireString(value, "provider_identity", "record.key"),
      RequireString(value, "backend_build_identity", "record.key"),
      RequireString(value, "validation_manifest_identity", "record.key"),
      RequireString(value, "hardware_identity", "record.key"),
      RequireSize(value, "node_count", "record.key"),
      RequireSize(value, "world_ranks", "record.key"),
      std::move(ranks),
      grid,
      RequireSize(value, "affinity_cpu_count", "record.key"),
      RequireString(value, "affinity_layout_sha256", "record.key"),
      ParseKernel(RequireString(value, "kernel_class", "record.key"))};
  return key;
}

QualifiedThreadBudget ParseBudget(const Json &value) {
  RequireExactKeys(value,
                   {"blas_threads", "panel_compute_workers",
                    "fully_local_workers", "progress_threads"},
                   "record.budget");
  return {RequireSize(value, "blas_threads", "record.budget"),
          RequireSize(value, "panel_compute_workers", "record.budget"),
          RequireSize(value, "fully_local_workers", "record.budget"),
          RequireSize(value, "progress_threads", "record.budget")};
}

ThreadQualificationRecord ParseRecord(const Json &value) {
  RequireExactKeys(value, {"key", "budget", "qualification_fingerprint"},
                   "record");
  return {ParseKey(value.at("key")), ParseBudget(value.at("budget")),
          RequireUInt64(value, "qualification_fingerprint", "record")};
}

void ValidateJobWideKey(const JobWideThreadQualificationKey &key) {
  if (key.provider_identity.empty() || key.backend_build_identity.empty() ||
      key.validation_manifest_identity.empty() ||
      key.hardware_identity.empty()) {
    Invalid("v2 record key contains an empty identity");
  }
  if (key.node_count == 0 || key.world_ranks == 0 ||
      key.ranks_per_node.size() != key.node_count ||
      key.process_grid[0] == 0 || key.process_grid[1] == 0 ||
      key.affinity_cpu_count == 0) {
    Invalid("v2 record key contains an invalid topology");
  }
  std::size_t rank_sum = 0;
  for (const auto ranks : key.ranks_per_node) {
    if (ranks == 0 || ranks > key.world_ranks - rank_sum) {
      Invalid("v2 record key ranks_per_node is inconsistent");
    }
    rank_sum += ranks;
  }
  if (rank_sum != key.world_ranks ||
      key.process_grid[0] > key.world_ranks / key.process_grid[1] ||
      key.process_grid[0] * key.process_grid[1] != key.world_ranks) {
    Invalid("v2 record key rank topology is inconsistent");
  }
  RequireCanonicalSha256(key.affinity_layout_sha256,
                         "v2 record.key.affinity_layout_sha256");
  RequireCanonicalSha256(key.environment_profile_sha256,
                         "v2 record.key.environment_profile_sha256");
}

OrderedJson JobWideKeyJson(const JobWideThreadQualificationKey &key) {
  OrderedJson value = OrderedJson::object();
  value["provider_identity"] = key.provider_identity;
  value["backend_build_identity"] = key.backend_build_identity;
  value["validation_manifest_identity"] = key.validation_manifest_identity;
  value["hardware_identity"] = key.hardware_identity;
  value["node_count"] = key.node_count;
  value["world_ranks"] = key.world_ranks;
  value["ranks_per_node"] = key.ranks_per_node;
  value["process_grid"] = key.process_grid;
  value["affinity_cpu_count"] = key.affinity_cpu_count;
  value["affinity_layout_sha256"] = key.affinity_layout_sha256;
  value["environment_profile_sha256"] = key.environment_profile_sha256;
  return value;
}

OrderedJson JobWideRecordPayloadJson(
    const JobWideThreadQualificationRecord &record) {
  OrderedJson value = OrderedJson::object();
  value["key"] = JobWideKeyJson(record.key);
  value["budget"] = BudgetJson(record.budget);
  value["selection_basis"] = record.selection_basis;
  value["benchmark_suite"] = record.benchmark_suite;
  value["pzgesvd_evidence_sha256"] = record.pzgesvd_evidence_sha256;
  value["ten_gate_evidence_sha256"] = record.ten_gate_evidence_sha256;
  return value;
}

OrderedJson JobWideRecordJson(
    const JobWideThreadQualificationRecord &record) {
  OrderedJson value = JobWideRecordPayloadJson(record);
  value["qualification_fingerprint"] = record.qualification_fingerprint;
  return value;
}

void ValidateJobWideRecord(
    const JobWideThreadQualificationRecord &record) {
  ValidateJobWideKey(record.key);
  if (record.budget.blas_threads == 0 ||
      record.budget.blas_threads >= record.key.affinity_cpu_count) {
    Invalid("v2 record BLAS threads must reserve one affinity CPU");
  }
  if (record.budget.panel_compute_workers != 1 ||
      record.budget.fully_local_workers != 1 ||
      record.budget.progress_threads != 0) {
    Invalid("v2 record auxiliary budget must be exactly 1,1,0");
  }
  if (record.selection_basis != kSelectionBasis) {
    Invalid("v2 record selection_basis is unsupported");
  }
  if (record.benchmark_suite != kBenchmarkSuite) {
    Invalid("v2 record benchmark_suite is unsupported");
  }
  RequireCanonicalSha256(record.pzgesvd_evidence_sha256,
                         "v2 record.pzgesvd_evidence_sha256");
  RequireCanonicalSha256(record.ten_gate_evidence_sha256,
                         "v2 record.ten_gate_evidence_sha256");
  RequireCanonicalSha256(record.qualification_fingerprint,
                         "v2 record.qualification_fingerprint");
  if (record.qualification_fingerprint !=
      HashBytes(JobWideRecordPayloadJson(record).dump())) {
    Invalid("v2 record qualification fingerprint mismatch");
  }
}

std::vector<std::size_t> ParseCountArray(const Json &value,
                                         const std::string &label) {
  if (!value.is_array() || value.empty()) {
    Invalid(label + " must be a nonempty array");
  }
  std::vector<std::size_t> result;
  result.reserve(value.size());
  for (const auto &item : value) {
    if (!item.is_number_unsigned() ||
        item.get<std::uint64_t>() > std::numeric_limits<std::size_t>::max()) {
      Invalid(label + " contains an invalid count");
    }
    result.push_back(static_cast<std::size_t>(item.get<std::uint64_t>()));
  }
  return result;
}

JobWideThreadQualificationKey ParseJobWideKey(const Json &value) {
  RequireExactKeys(
      value,
      {"provider_identity", "backend_build_identity",
       "validation_manifest_identity", "hardware_identity", "node_count",
       "world_ranks", "ranks_per_node", "process_grid",
       "affinity_cpu_count", "affinity_layout_sha256",
       "environment_profile_sha256"},
      "v2 record.key");
  const auto grid_values =
      ParseCountArray(value.at("process_grid"), "v2 record.key.process_grid");
  if (grid_values.size() != 2) {
    Invalid("v2 record.key.process_grid must contain two counts");
  }
  return {RequireString(value, "provider_identity", "v2 record.key"),
          RequireString(value, "backend_build_identity", "v2 record.key"),
          RequireString(value, "validation_manifest_identity",
                        "v2 record.key"),
          RequireString(value, "hardware_identity", "v2 record.key"),
          RequireSize(value, "node_count", "v2 record.key"),
          RequireSize(value, "world_ranks", "v2 record.key"),
          ParseCountArray(value.at("ranks_per_node"),
                          "v2 record.key.ranks_per_node"),
          {grid_values[0], grid_values[1]},
          RequireSize(value, "affinity_cpu_count", "v2 record.key"),
          RequireString(value, "affinity_layout_sha256", "v2 record.key"),
          RequireString(value, "environment_profile_sha256",
                        "v2 record.key")};
}

JobWideThreadQualificationRecord ParseJobWideRecord(const Json &value) {
  RequireExactKeys(value,
                   {"key", "budget", "selection_basis", "benchmark_suite",
                    "pzgesvd_evidence_sha256", "ten_gate_evidence_sha256",
                    "qualification_fingerprint"},
                   "v2 record");
  return {ParseJobWideKey(value.at("key")),
          ParseBudget(value.at("budget")),
          RequireString(value, "selection_basis", "v2 record"),
          RequireString(value, "benchmark_suite", "v2 record"),
          RequireString(value, "pzgesvd_evidence_sha256", "v2 record"),
          RequireString(value, "ten_gate_evidence_sha256", "v2 record"),
          RequireString(value, "qualification_fingerprint", "v2 record")};
}

}  // namespace

VerifiedThreadQualificationCatalog::VerifiedThreadQualificationCatalog(
    const ThreadQualificationCatalogSchema schema,
    std::vector<ThreadQualificationRecord> records,
    std::vector<JobWideThreadQualificationRecord> job_wide_records,
    std::string payload_fingerprint, std::string canonical_document,
    std::string sha256)
    : schema_(schema),
      records_(std::move(records)),
      job_wide_records_(std::move(job_wide_records)),
      payload_fingerprint_(std::move(payload_fingerprint)),
      canonical_document_(std::move(canonical_document)),
      sha256_(std::move(sha256)) {}

ThreadQualificationCatalogSchema
VerifiedThreadQualificationCatalog::schema() const noexcept {
  return schema_;
}

const std::vector<ThreadQualificationRecord> &
VerifiedThreadQualificationCatalog::records() const noexcept {
  return records_;
}

const std::vector<JobWideThreadQualificationRecord> &
VerifiedThreadQualificationCatalog::job_wide_records() const noexcept {
  return job_wide_records_;
}

const std::string &
VerifiedThreadQualificationCatalog::payload_fingerprint() const noexcept {
  return payload_fingerprint_;
}

const std::string &
VerifiedThreadQualificationCatalog::canonical_document() const noexcept {
  return canonical_document_;
}

const std::string &VerifiedThreadQualificationCatalog::sha256() const noexcept {
  return sha256_;
}

VerifiedThreadQualificationCatalog BuildThreadQualificationCatalog(
    std::vector<ThreadQualificationRecord> records) {
  if (records.empty()) Invalid("records must not be empty");
  for (const auto &record : records) ValidateRecord(record);
  std::sort(records.begin(), records.end(), [](const auto &left,
                                                const auto &right) {
    return KeyTuple(left.key) < KeyTuple(right.key);
  });
  for (std::size_t index = 1; index < records.size(); ++index) {
    if (SameKey(records[index - 1].key, records[index].key)) {
      Invalid("duplicate exact qualification key");
    }
  }

  OrderedJson payload = OrderedJson::object();
  payload["schema"] = kSchemaV1;
  payload["records"] = OrderedJson::array();
  for (const auto &record : records) {
    payload["records"].push_back(RecordJson(record));
  }
  const std::string payload_fingerprint = HashBytes(payload.dump());
  OrderedJson complete = payload;
  complete["payload_fingerprint"] = payload_fingerprint;
  const std::string canonical = complete.dump();
  return VerifiedThreadQualificationCatalog(
      ThreadQualificationCatalogSchema::kV1, std::move(records), {},
      payload_fingerprint, canonical,
      HashBytes(canonical));
}

std::string ComputeJobWideThreadQualificationFingerprint(
    const JobWideThreadQualificationRecord &record) {
  return HashBytes(JobWideRecordPayloadJson(record).dump());
}

VerifiedThreadQualificationCatalog BuildThreadQualificationCatalogV2(
    JobWideThreadQualificationRecord record) {
  ValidateJobWideRecord(record);
  OrderedJson payload = OrderedJson::object();
  payload["schema"] = kSchemaV2;
  payload["records"] = OrderedJson::array({JobWideRecordJson(record)});
  const std::string payload_fingerprint = HashBytes(payload.dump());
  OrderedJson complete = payload;
  complete["payload_fingerprint"] = payload_fingerprint;
  const std::string canonical = complete.dump();
  std::vector<JobWideThreadQualificationRecord> records;
  records.push_back(std::move(record));
  return VerifiedThreadQualificationCatalog(
      ThreadQualificationCatalogSchema::kV2, {}, std::move(records),
      payload_fingerprint, canonical, HashBytes(canonical));
}

VerifiedThreadQualificationCatalog VerifyThreadQualificationCatalog(
    const std::string_view document) {
  Json value;
  try {
    value = sam::ParseStrictJson(document);
  } catch (const std::exception &error) {
    Invalid(std::string("JSON parse failed: ") + error.what());
  }
  RequireExactKeys(value, {"schema", "records", "payload_fingerprint"},
                   "document");
  const std::string schema = RequireString(value, "schema", "document");
  const std::string supplied_fingerprint =
      RequireString(value, "payload_fingerprint", "document");
  RequireCanonicalSha256(supplied_fingerprint, "payload_fingerprint");
  const auto &records_json = value.at("records");
  VerifiedThreadQualificationCatalog verified = [&] {
    if (schema == kSchemaV1) {
      if (!records_json.is_array() || records_json.empty()) {
        Invalid("records must be a nonempty array");
      }
      std::vector<ThreadQualificationRecord> records;
      records.reserve(records_json.size());
      for (const auto &record : records_json) {
        records.push_back(ParseRecord(record));
      }
      return BuildThreadQualificationCatalog(std::move(records));
    }
    if (schema == kSchemaV2) {
      if (!records_json.is_array() || records_json.size() != 1) {
        Invalid("v2 leaf catalog must contain exactly one record");
      }
      return BuildThreadQualificationCatalogV2(
          ParseJobWideRecord(records_json.front()));
    }
    Invalid("schema is unsupported");
  }();
  if (verified.payload_fingerprint() != supplied_fingerprint) {
    Invalid("payload fingerprint mismatch");
  }
  if (document != verified.canonical_document()) {
    Invalid("document is not canonical JSON");
  }
  return verified;
}

}  // namespace sam::platform

#include "platform/product_thread_context.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include "contracts/sha256.h"
#include "contracts/strict_json.h"
#include "json.hpp"

namespace sam::platform {
namespace {

using Json = nlohmann::json;
using OrderedJson = nlohmann::ordered_json;

constexpr char kSchemaV1[] = "sam.product-thread-context.v1";
constexpr char kSchemaV2[] = "sam.product-thread-context.v2";
constexpr char kCatalogSchemaV1[] = "sam.thread-qualification-catalog.v1";

[[noreturn]] void Invalid(const std::string &message) {
  throw std::invalid_argument("product thread context: " + message);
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

void RequireCanonicalSha256(const std::string_view value,
                            const std::string &label) {
  try {
    if (sam::Sha256Hex(sam::ParseSha256Hex(value)) != value) {
      Invalid(label + " is not canonical lowercase SHA-256");
    }
  } catch (const std::invalid_argument &) {
    Invalid(label + " is not canonical lowercase SHA-256");
  }
}

bool SafeRunId(const std::string_view value) {
  if (value.empty() || value.size() > 128) return false;
  return std::all_of(value.begin(), value.end(), [](const unsigned char item) {
    return std::isalnum(item) || item == '.' || item == '_' || item == '-';
  });
}

std::string HashBytes(const std::string &bytes) {
  return sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t *>(bytes.data()), bytes.size()));
}

void ValidateCatalogBinding(
    const VerifiedProductPlatformContext &base_context,
    const VerifiedThreadQualificationCatalog &catalog) {
  if (catalog.records().empty()) Invalid("catalog has no records");
  for (const auto &record : catalog.records()) {
    if (record.key.provider_identity != base_context.provider().fingerprint() ||
        record.key.backend_build_identity !=
            base_context.build().fingerprint() ||
        record.key.validation_manifest_identity !=
            base_context.fingerprint()) {
      Invalid("catalog record is detached from the base platform context");
    }
  }
}

OrderedJson Payload(const VerifiedProductPlatformContext &base_context,
                    const VerifiedThreadQualificationCatalog &catalog,
                    const std::string_view affinity_policy_sha256,
                    const std::string_view qualification_run_id) {
  RequireCanonicalSha256(base_context.fingerprint(),
                         "base_context_fingerprint");
  RequireCanonicalSha256(catalog.sha256(), "catalog_sha256");
  RequireCanonicalSha256(affinity_policy_sha256,
                         "affinity_policy_sha256");
  if (!SafeRunId(qualification_run_id)) {
    Invalid("qualification_run_id is not a safe token");
  }
  ValidateCatalogBinding(base_context, catalog);

  OrderedJson qualification = OrderedJson::object();
  qualification["status"] = "PASS";
  qualification["catalog_schema"] = kCatalogSchemaV1;
  qualification["catalog_sha256"] = catalog.sha256();
  qualification["affinity_policy_sha256"] = affinity_policy_sha256;
  qualification["qualification_run_id"] = qualification_run_id;

  OrderedJson value = OrderedJson::object();
  value["schema"] = kSchemaV1;
  value["base_context_fingerprint"] = base_context.fingerprint();
  value["thread_qualification"] = std::move(qualification);
  return value;
}

OrderedJson PayloadV2(const VerifiedThreadQualificationCatalog &catalog,
                      const std::string_view environment_profile_sha256,
                      const std::string_view benchmark_evidence_sha256,
                      const std::string_view affinity_policy_sha256,
                      const std::string_view qualification_run_id) {
  if (catalog.schema() != ThreadQualificationCatalogSchema::kV2 ||
      catalog.job_wide_records().size() != 1) {
    Invalid("v2 thread context requires one catalog-v2 leaf record");
  }
  RequireCanonicalSha256(catalog.sha256(), "catalog_sha256");
  RequireCanonicalSha256(environment_profile_sha256,
                         "environment_profile_sha256");
  RequireCanonicalSha256(benchmark_evidence_sha256,
                         "benchmark_evidence_sha256");
  RequireCanonicalSha256(affinity_policy_sha256,
                         "affinity_policy_sha256");
  if (!SafeRunId(qualification_run_id)) {
    Invalid("qualification_run_id is not a safe token");
  }
  if (catalog.job_wide_records().front().key.environment_profile_sha256 !=
      environment_profile_sha256) {
    Invalid("environment profile is detached from catalog record");
  }

  OrderedJson value = OrderedJson::object();
  value["schema"] = kSchemaV2;
  value["catalog_sha256"] = catalog.sha256();
  value["environment_profile_sha256"] = environment_profile_sha256;
  value["benchmark_evidence_sha256"] = benchmark_evidence_sha256;
  value["affinity_policy_sha256"] = affinity_policy_sha256;
  value["qualification_run_id"] = qualification_run_id;
  return value;
}

}  // namespace

VerifiedProductThreadContext::VerifiedProductThreadContext(
    const ProductThreadContextSchema schema,
    std::string base_context_fingerprint, std::string catalog_sha256,
    std::string environment_profile_sha256,
    std::string benchmark_evidence_sha256,
    std::string affinity_policy_sha256, std::string qualification_run_id,
    std::string canonical_document, std::string fingerprint)
    : schema_(schema),
      base_context_fingerprint_(std::move(base_context_fingerprint)),
      catalog_sha256_(std::move(catalog_sha256)),
      environment_profile_sha256_(std::move(environment_profile_sha256)),
      benchmark_evidence_sha256_(std::move(benchmark_evidence_sha256)),
      affinity_policy_sha256_(std::move(affinity_policy_sha256)),
      qualification_run_id_(std::move(qualification_run_id)),
      canonical_document_(std::move(canonical_document)),
      fingerprint_(std::move(fingerprint)) {}

ProductThreadContextSchema VerifiedProductThreadContext::schema()
    const noexcept {
  return schema_;
}

const std::string &VerifiedProductThreadContext::base_context_fingerprint()
    const noexcept {
  return base_context_fingerprint_;
}

const std::string &VerifiedProductThreadContext::catalog_sha256()
    const noexcept {
  return catalog_sha256_;
}

const std::string &
VerifiedProductThreadContext::environment_profile_sha256() const noexcept {
  return environment_profile_sha256_;
}

const std::string &
VerifiedProductThreadContext::benchmark_evidence_sha256() const noexcept {
  return benchmark_evidence_sha256_;
}

const std::string &VerifiedProductThreadContext::affinity_policy_sha256()
    const noexcept {
  return affinity_policy_sha256_;
}

const std::string &VerifiedProductThreadContext::qualification_run_id()
    const noexcept {
  return qualification_run_id_;
}

const std::string &VerifiedProductThreadContext::canonical_document()
    const noexcept {
  return canonical_document_;
}

const std::string &VerifiedProductThreadContext::fingerprint() const noexcept {
  return fingerprint_;
}

std::string BuildProductThreadContextDocument(
    const VerifiedProductPlatformContext &base_context,
    const VerifiedThreadQualificationCatalog &catalog,
    const std::string_view affinity_policy_sha256,
    const std::string_view qualification_run_id) {
  OrderedJson value = Payload(base_context, catalog, affinity_policy_sha256,
                              qualification_run_id);
  const std::string fingerprint = HashBytes(value.dump());
  value["context_fingerprint"] = fingerprint;
  return value.dump();
}

VerifiedProductThreadContext VerifyProductThreadContextDocument(
    const std::string_view document,
    const VerifiedProductPlatformContext &base_context,
    const VerifiedThreadQualificationCatalog &catalog,
    const std::string_view expected_affinity_policy_sha256,
    const std::string_view expected_qualification_run_id) {
  Json value;
  try {
    value = sam::ParseStrictJson(document);
  } catch (const std::exception &error) {
    Invalid(std::string("JSON parse failed: ") + error.what());
  }
  RequireExactKeys(value,
                   {"schema", "base_context_fingerprint",
                    "thread_qualification", "context_fingerprint"},
                   "document");
  if (RequireString(value, "schema", "document") != kSchemaV1) {
    Invalid("schema is unsupported");
  }
  const std::string base_fingerprint =
      RequireString(value, "base_context_fingerprint", "document");
  const std::string context_fingerprint =
      RequireString(value, "context_fingerprint", "document");
  RequireCanonicalSha256(base_fingerprint, "base_context_fingerprint");
  RequireCanonicalSha256(context_fingerprint, "context_fingerprint");

  const auto &qualification = value.at("thread_qualification");
  RequireExactKeys(qualification,
                   {"status", "catalog_schema", "catalog_sha256",
                    "affinity_policy_sha256", "qualification_run_id"},
                   "thread_qualification");
  if (RequireString(qualification, "status", "thread_qualification") !=
          "PASS" ||
      RequireString(qualification, "catalog_schema",
                    "thread_qualification") != kCatalogSchemaV1) {
    Invalid("thread qualification status or catalog schema is invalid");
  }
  const std::string catalog_sha = RequireString(
      qualification, "catalog_sha256", "thread_qualification");
  const std::string affinity_policy = RequireString(
      qualification, "affinity_policy_sha256", "thread_qualification");
  const std::string run_id = RequireString(
      qualification, "qualification_run_id", "thread_qualification");
  RequireCanonicalSha256(catalog_sha, "catalog_sha256");
  RequireCanonicalSha256(affinity_policy, "affinity_policy_sha256");
  if (!SafeRunId(run_id)) Invalid("qualification_run_id is not a safe token");

  if (base_fingerprint != base_context.fingerprint() ||
      catalog_sha != catalog.sha256() ||
      affinity_policy != expected_affinity_policy_sha256 ||
      run_id != expected_qualification_run_id) {
    Invalid("context authority binding mismatch");
  }
  const std::string expected = BuildProductThreadContextDocument(
      base_context, catalog, expected_affinity_policy_sha256,
      expected_qualification_run_id);
  if (document != expected) Invalid("document is not canonical or fingerprinted");
  return VerifiedProductThreadContext(
      ProductThreadContextSchema::kV1, base_fingerprint, catalog_sha, {}, {},
      affinity_policy, run_id, expected, context_fingerprint);
}

std::string BuildProductThreadContextV2Document(
    const VerifiedThreadQualificationCatalog &catalog,
    const std::string_view environment_profile_sha256,
    const std::string_view benchmark_evidence_sha256,
    const std::string_view affinity_policy_sha256,
    const std::string_view qualification_run_id) {
  OrderedJson value =
      PayloadV2(catalog, environment_profile_sha256,
                benchmark_evidence_sha256, affinity_policy_sha256,
                qualification_run_id);
  value["fingerprint"] = HashBytes(value.dump());
  return value.dump();
}

VerifiedProductThreadContext VerifyProductThreadContextV2Document(
    const std::string_view document,
    const VerifiedThreadQualificationCatalog &catalog,
    const std::string_view expected_affinity_policy_sha256) {
  Json value;
  try {
    value = sam::ParseStrictJson(document);
  } catch (const std::exception &error) {
    Invalid(std::string("v2 JSON parse failed: ") + error.what());
  }
  RequireExactKeys(value,
                   {"schema", "catalog_sha256",
                    "environment_profile_sha256",
                    "benchmark_evidence_sha256", "affinity_policy_sha256",
                    "qualification_run_id", "fingerprint"},
                   "v2 document");
  if (RequireString(value, "schema", "v2 document") != kSchemaV2) {
    Invalid("v2 schema is unsupported");
  }
  const std::string catalog_sha =
      RequireString(value, "catalog_sha256", "v2 document");
  const std::string environment_sha =
      RequireString(value, "environment_profile_sha256", "v2 document");
  const std::string benchmark_sha =
      RequireString(value, "benchmark_evidence_sha256", "v2 document");
  const std::string affinity_policy =
      RequireString(value, "affinity_policy_sha256", "v2 document");
  const std::string run_id =
      RequireString(value, "qualification_run_id", "v2 document");
  const std::string fingerprint =
      RequireString(value, "fingerprint", "v2 document");
  RequireCanonicalSha256(catalog_sha, "catalog_sha256");
  RequireCanonicalSha256(environment_sha, "environment_profile_sha256");
  RequireCanonicalSha256(benchmark_sha, "benchmark_evidence_sha256");
  RequireCanonicalSha256(affinity_policy, "affinity_policy_sha256");
  RequireCanonicalSha256(fingerprint, "fingerprint");
  if (!SafeRunId(run_id)) Invalid("qualification_run_id is not a safe token");
  if (catalog_sha != catalog.sha256() ||
      affinity_policy != expected_affinity_policy_sha256) {
    Invalid("v2 context authority binding mismatch");
  }
  const std::string expected = BuildProductThreadContextV2Document(
      catalog, environment_sha, benchmark_sha, expected_affinity_policy_sha256,
      run_id);
  if (document != expected) {
    Invalid("v2 document is not canonical or fingerprinted");
  }
  return VerifiedProductThreadContext(
      ProductThreadContextSchema::kV2, {}, catalog_sha, environment_sha,
      benchmark_sha, affinity_policy, run_id, expected, fingerprint);
}

}  // namespace sam::platform

#include "platform/execution_environment_profile.h"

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

constexpr char kSchema[] = "sam.execution-environment-profile.v1";

[[noreturn]] void Invalid(const std::string &message) {
  throw std::invalid_argument("execution environment profile: " + message);
}

std::string HashBytes(const std::string &bytes) {
  return sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t *>(bytes.data()), bytes.size()));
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

void RequireExactKeys(const Json &value,
                      std::initializer_list<const char *> keys) {
  if (!value.is_object() || value.size() != keys.size()) {
    Invalid("document has an invalid key set");
  }
  for (const char *key : keys) {
    if (!value.contains(key)) Invalid(std::string("document is missing ") + key);
  }
}

const std::string &RequireString(const Json &value, const char *key) {
  const auto &item = value.at(key);
  if (!item.is_string() || item.get_ref<const std::string &>().empty()) {
    Invalid(std::string(key) + " must be a nonempty string");
  }
  return item.get_ref<const std::string &>();
}

void ValidateInput(const ExecutionEnvironmentProfileInput &input) {
  if (input.memory_placement != "ordinary" &&
      input.memory_placement != "hbm") {
    Invalid("memory_placement is unsupported");
  }
  if (input.hugepage_mode != "disabled" &&
      input.hugepage_mode != "transparent" &&
      input.hugepage_mode != "explicit-hugetlb") {
    Invalid("hugepage_mode is unsupported");
  }
  if (input.numa_policy.empty()) Invalid("numa_policy must be nonempty");
  RequireCanonicalSha256(input.hmpi_controls_sha256,
                         "hmpi_controls_sha256");
  RequireCanonicalSha256(input.math_runtime_sha256, "math_runtime_sha256");
  RequireCanonicalSha256(input.resource_policy_sha256,
                         "resource_policy_sha256");
}

OrderedJson PayloadJson(const ExecutionEnvironmentProfileInput &input) {
  OrderedJson payload = OrderedJson::object();
  payload["schema"] = kSchema;
  payload["memory_placement"] = input.memory_placement;
  payload["hugepage_mode"] = input.hugepage_mode;
  payload["numa_policy"] = input.numa_policy;
  payload["hmpi_controls_sha256"] = input.hmpi_controls_sha256;
  payload["math_runtime_sha256"] = input.math_runtime_sha256;
  payload["resource_policy_sha256"] = input.resource_policy_sha256;
  return payload;
}

}  // namespace

VerifiedExecutionEnvironmentProfile::VerifiedExecutionEnvironmentProfile(
    ExecutionEnvironmentProfileInput input, std::string profile_sha256,
    std::string canonical_document)
    : input_(std::move(input)),
      profile_sha256_(std::move(profile_sha256)),
      canonical_document_(std::move(canonical_document)) {}

const std::string &
VerifiedExecutionEnvironmentProfile::memory_placement() const noexcept {
  return input_.memory_placement;
}

const std::string &
VerifiedExecutionEnvironmentProfile::hugepage_mode() const noexcept {
  return input_.hugepage_mode;
}

const std::string &
VerifiedExecutionEnvironmentProfile::numa_policy() const noexcept {
  return input_.numa_policy;
}

const std::string &
VerifiedExecutionEnvironmentProfile::hmpi_controls_sha256() const noexcept {
  return input_.hmpi_controls_sha256;
}

const std::string &
VerifiedExecutionEnvironmentProfile::math_runtime_sha256() const noexcept {
  return input_.math_runtime_sha256;
}

const std::string &
VerifiedExecutionEnvironmentProfile::resource_policy_sha256() const noexcept {
  return input_.resource_policy_sha256;
}

const std::string &
VerifiedExecutionEnvironmentProfile::profile_sha256() const noexcept {
  return profile_sha256_;
}

const std::string &
VerifiedExecutionEnvironmentProfile::canonical_document() const noexcept {
  return canonical_document_;
}

VerifiedExecutionEnvironmentProfile BuildExecutionEnvironmentProfile(
    const ExecutionEnvironmentProfileInput &input) {
  ValidateInput(input);
  OrderedJson complete = PayloadJson(input);
  const std::string profile_sha256 = HashBytes(complete.dump());
  complete["profile_sha256"] = profile_sha256;
  return VerifiedExecutionEnvironmentProfile(input, profile_sha256,
                                             complete.dump());
}

VerifiedExecutionEnvironmentProfile VerifyExecutionEnvironmentProfile(
    const std::string_view document) {
  Json value;
  try {
    value = sam::ParseStrictJson(document);
  } catch (const std::exception &error) {
    Invalid(std::string("JSON parse failed: ") + error.what());
  }
  RequireExactKeys(value,
                   {"schema", "memory_placement", "hugepage_mode",
                    "numa_policy", "hmpi_controls_sha256",
                    "math_runtime_sha256", "resource_policy_sha256",
                    "profile_sha256"});
  if (RequireString(value, "schema") != kSchema) Invalid("schema is unsupported");

  const ExecutionEnvironmentProfileInput input{
      RequireString(value, "memory_placement"),
      RequireString(value, "hugepage_mode"),
      RequireString(value, "numa_policy"),
      RequireString(value, "hmpi_controls_sha256"),
      RequireString(value, "math_runtime_sha256"),
      RequireString(value, "resource_policy_sha256")};
  const std::string supplied = RequireString(value, "profile_sha256");
  RequireCanonicalSha256(supplied, "profile_sha256");

  auto verified = BuildExecutionEnvironmentProfile(input);
  if (verified.profile_sha256() != supplied) {
    Invalid("profile SHA-256 mismatch");
  }
  if (document != verified.canonical_document()) {
    Invalid("document is not canonical JSON");
  }
  return verified;
}

}  // namespace sam::platform

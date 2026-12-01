#include "platform/product_platform_context.h"

#include "contracts/sha256.h"
#include "contracts/strict_json.h"
#include "json.hpp"
#include "local/local_errors.h"

#include <cstdint>
#include <initializer_list>
#include <set>
#include <stdexcept>

namespace sam::platform {
namespace {

using Json = nlohmann::json;
using OrderedJson = nlohmann::ordered_json;

constexpr std::string_view kContextSchema =
    "sam.product-platform-context.v1";
constexpr std::string_view kCompleteContextSchema =
    "sam.product-platform-context.v2";
constexpr std::string_view kLegacySchema =
    "sam.generic-mpi-qualification.v1";
constexpr std::string_view kProviderSchema =
    "sam.verified-provider-identity.v2";
constexpr std::string_view kBuildSchema = "sam.product-platform-build.v1";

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
                   "product provider identity");
  if (ReadString(value, "schema", "provider schema") != kProviderSchema) {
    Invalid("product provider identity schema is invalid");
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
                         ReadString(library, "canonical_path",
                                    "provider library path"),
                         ReadString(library, "sha256",
                                    "provider library digest")});
  }
  const Json &capability_values = value.at("capabilities");
  RequireExactKeys(capability_values, {"pzgemm", "pzgesvd"},
                   "provider capabilities");
  return {ReadString(value, "family", "provider family"),
          ReadString(value, "integer_abi", "provider integer ABI"),
          ReadSize(value, "complex128_bytes", "provider complex128 bytes"),
          ReadSize(value, "complex128_alignment",
                   "provider complex128 alignment"),
          std::move(libraries),
          {{"pzgemm", ReadBool(capability_values, "pzgemm", "PZGEMM")},
           {"pzgesvd", ReadBool(capability_values, "pzgesvd", "PZGESVD")}},
          ReadString(value, "qualification_evidence_sha256",
                     "provider qualification evidence"),
          ReadString(value, "provider_fingerprint", "provider fingerprint")};
}

ProductPlatformBuildIdentityInput ParseBuild(const Json &value) {
  RequireExactKeys(
      value,
      {"schema", "profile", "architecture", "compiler",
       "mpi_compiler_wrapper", "mpi_launcher", "provider_fingerprint",
       "link_manifest_sha256", "complex128_bytes", "complex128_alignment",
       "build_fingerprint"},
      "product build identity");
  if (ReadString(value, "schema", "build schema") != kBuildSchema) {
    Invalid("product build identity schema is invalid");
  }
  return {ReadString(value, "profile", "build profile"),
          ReadString(value, "architecture", "build architecture"),
          ParseTool(value.at("compiler"), "compiler identity"),
          ParseTool(value.at("mpi_compiler_wrapper"),
                    "MPI compiler wrapper identity"),
          ParseTool(value.at("mpi_launcher"), "MPI launcher identity"),
          ReadString(value, "provider_fingerprint",
                     "build provider fingerprint"),
          ReadString(value, "link_manifest_sha256", "build link manifest"),
          ReadSize(value, "complex128_bytes", "build complex128 bytes"),
          ReadSize(value, "complex128_alignment",
                   "build complex128 alignment"),
          ReadString(value, "build_fingerprint", "build fingerprint")};
}

std::string ParseStatus(const Json &value, const char *label) {
  RequireExactKeys(value, {"status"}, label);
  return ReadString(value, "status", label);
}

ProductPlatformContextInput ParseContext(const std::string_view document) {
  try {
    const Json value = sam::ParseStrictJson(document);
    RequireExactKeys(
        value,
        {"schema", "scope", "provider", "build",
         "sam_qualification_manifest", "resources", "thread_qualification",
         "shared_filesystem", "context_fingerprint"},
        "product platform context");
    if (ReadString(value, "schema", "context schema") != kContextSchema ||
        ReadString(value, "scope", "context scope") !=
            "provider-build-only") {
      Invalid("product platform context schema or scope is invalid");
    }
    return {ParseProvider(value.at("provider")),
            ParseBuild(value.at("build")),
            ReadString(value, "sam_qualification_manifest",
                       "SAM qualification manifest"),
            ParseStatus(value.at("resources"), "resource qualification"),
            ParseStatus(value.at("thread_qualification"),
                        "thread qualification"),
            ParseStatus(value.at("shared_filesystem"),
                        "shared filesystem qualification"),
            ReadString(value, "context_fingerprint", "context fingerprint")};
  } catch (const sam::local::LocalInputError &) {
    throw;
  } catch (const nlohmann::json::exception &error) {
    Invalid(std::string("product platform context JSON type error: ") +
            error.what());
  } catch (const std::invalid_argument &error) {
    Invalid(std::string("product platform context JSON is invalid: ") +
            error.what());
  }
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
  document["qualification_evidence_sha256"] =
      input.qualification_evidence_sha256;
  document["provider_fingerprint"] = input.provider_fingerprint;
  return document;
}

OrderedJson ToolDocument(const ProductToolIdentity &tool) {
  OrderedJson result = OrderedJson::object();
  result["canonical_path"] = tool.canonical_path;
  result["sha256"] = tool.sha256;
  return result;
}

OrderedJson BuildDocument(const ProductPlatformBuildIdentityInput &input) {
  OrderedJson document = OrderedJson::object();
  document["schema"] = kBuildSchema;
  document["profile"] = input.profile;
  document["architecture"] = input.architecture;
  document["compiler"] = ToolDocument(input.compiler);
  document["mpi_compiler_wrapper"] =
      ToolDocument(input.mpi_compiler_wrapper);
  document["mpi_launcher"] = ToolDocument(input.mpi_launcher);
  document["provider_fingerprint"] = input.provider_fingerprint;
  document["link_manifest_sha256"] = input.link_manifest_sha256;
  document["complex128_bytes"] = input.complex128_bytes;
  document["complex128_alignment"] = input.complex128_alignment;
  document["build_fingerprint"] = input.build_fingerprint;
  return document;
}

OrderedJson StatusDocument(const std::string &status) {
  OrderedJson result = OrderedJson::object();
  result["status"] = status;
  return result;
}

void RequirePartialStatuses(const ProductPlatformContextInput &input) {
  if (input.resources_status != "UNVERIFIED" ||
      input.thread_qualification_status != "UNVERIFIED" ||
      input.shared_filesystem_status != "UNVERIFIED") {
    Invalid("provider-build-only context cannot claim later qualification");
  }
}

GenericMpiQualificationExpectation QualificationExpectation(
    const VerifiedProviderIdentity &provider,
    const ProductPlatformBuildIdentity &build,
    const std::size_t rank_count) {
  return {provider.family(),
          build.fingerprint(),
          build.compiler().sha256,
          build.mpi_compiler_wrapper().sha256,
          provider.fingerprint(),
          provider.integer_abi(),
          provider.complex128_bytes(),
          provider.complex128_alignment(),
          rank_count,
          DefaultGenericMpiQualificationGrid(rank_count),
          provider.qualification_evidence_sha256()};
}

VerifiedGenericMpiQualification VerifyNestedQualification(
    const ProductPlatformContextInput &input,
    const VerifiedProviderIdentity &provider,
    const ProductPlatformBuildIdentity &build,
    const std::size_t expected_rank_count) {
  return VerifyGenericMpiQualificationManifest(
      input.sam_qualification_manifest,
      QualificationExpectation(provider, build, expected_rank_count));
}

OrderedJson ContextPayload(const ProductPlatformContextInput &input) {
  RequirePartialStatuses(input);
  const auto provider = VerifyProviderIdentity(input.provider);
  const auto build =
      VerifyProductPlatformBuildIdentity(input.build, provider);
  const auto qualification =
      ParseGenericMpiQualificationManifest(input.sam_qualification_manifest);
  (void)VerifyNestedQualification(input, provider, build,
                                  qualification.rank_count);

  OrderedJson document = OrderedJson::object();
  document["schema"] = kContextSchema;
  document["scope"] = "provider-build-only";
  document["provider"] = ProviderDocument(input.provider);
  document["build"] = BuildDocument(input.build);
  document["sam_qualification_manifest"] =
      input.sam_qualification_manifest;
  document["resources"] = StatusDocument(input.resources_status);
  document["thread_qualification"] =
      StatusDocument(input.thread_qualification_status);
  document["shared_filesystem"] =
      StatusDocument(input.shared_filesystem_status);
  return document;
}

std::string HashCanonical(const OrderedJson &document) {
  const std::string payload = document.dump();
  return sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t *>(payload.data()), payload.size()));
}

std::string ReadValidationSchema(const std::string_view document) {
  try {
    const Json value = sam::ParseStrictJson(document);
    if (!value.is_object() || !value.contains("schema") ||
        !value.at("schema").is_string()) {
      Invalid("platform validation schema is missing or invalid");
    }
    return value.at("schema").get<std::string>();
  } catch (const sam::local::LocalInputError &) {
    throw;
  } catch (const nlohmann::json::exception &error) {
    Invalid(std::string("platform validation JSON type error: ") +
            error.what());
  } catch (const std::invalid_argument &error) {
    Invalid(std::string("platform validation JSON is invalid: ") +
            error.what());
  }
}

}  // namespace

std::string ComputeProductPlatformContextFingerprint(
    const ProductPlatformContextInput &input) {
  return HashCanonical(ContextPayload(input));
}

std::string BuildProductPlatformContextDocument(
    const ProductPlatformContextInput &input) {
  OrderedJson document = ContextPayload(input);
  const std::string fingerprint = HashCanonical(document);
  if (!IsLowerSha256(input.context_fingerprint) ||
      input.context_fingerprint != fingerprint) {
    Invalid("context fingerprint does not match canonical identity");
  }
  document["context_fingerprint"] = input.context_fingerprint;
  return document.dump();
}

VerifiedProductPlatformContext VerifyProductPlatformContextDocument(
    const std::string_view document,
    const ProductPlatformContextExpectation &expectation) {
  if (!IsLowerSha256(expectation.provider_fingerprint) ||
      !IsLowerSha256(expectation.build_fingerprint) ||
      expectation.expected_rank_count == 0) {
    Invalid("product platform context expectation is invalid");
  }
  ProductPlatformContextInput input = ParseContext(document);
  const std::string canonical = BuildProductPlatformContextDocument(input);
  if (canonical != document) {
    Invalid("product platform context is not canonical");
  }
  auto provider = VerifyProviderIdentity(input.provider);
  auto build = VerifyProductPlatformBuildIdentity(input.build, provider);
  if (provider.fingerprint() != expectation.provider_fingerprint ||
      build.fingerprint() != expectation.build_fingerprint) {
    Invalid("product platform context differs from the expected build");
  }
  auto qualification = VerifyNestedQualification(
      input, provider, build, expectation.expected_rank_count);
  return VerifiedProductPlatformContext(
      std::move(provider), std::move(build), std::move(qualification), canonical,
      input.context_fingerprint);
}

ProductPlatformValidationKind ProductPlatformValidation::kind() const
    noexcept {
  if (value_.index() == 0) {
    return ProductPlatformValidationKind::kLegacyGenericMpiQualification;
  }
  if (value_.index() == 1) {
    return ProductPlatformValidationKind::kProductPlatformContext;
  }
  return ProductPlatformValidationKind::kCompleteProductPlatformContext;
}

const std::string &ProductPlatformValidation::legacy_manifest() const {
  if (value_.index() != 0) {
    throw std::logic_error("platform validation does not contain a legacy manifest");
  }
  return std::get<0>(value_);
}

const VerifiedProductPlatformContext &ProductPlatformValidation::context()
    const {
  if (value_.index() != 1) {
    throw std::logic_error("platform validation does not contain a product context");
  }
  return std::get<1>(value_);
}

const VerifiedCompleteProductPlatformContext &
ProductPlatformValidation::complete_context() const {
  if (value_.index() != 2) {
    throw std::logic_error(
        "platform validation does not contain a complete product context");
  }
  return std::get<2>(value_);
}

std::string RequireFormalProductPlatformValidation(
    const std::string_view document,
    const CompiledProductPlatformKind compiled_kind) {
  const std::string schema = ReadValidationSchema(document);

  if (schema == kLegacySchema) {
    if (compiled_kind != CompiledProductPlatformKind::kLegacyGeneric) {
      throw ProductPlatformUnavailable(
          "LingSheng product build rejects legacy generic qualification");
    }
    const std::string legacy(document);
    (void)ParseGenericMpiQualificationManifest(legacy);
    return legacy;
  }
  if (schema == kContextSchema) {
    throw ProductPlatformUnavailable(
        "provider-build-only platform context cannot authorize formal "
        "product execution");
  }
  if (schema == kCompleteContextSchema) {
    throw ProductPlatformUnavailable(
        "complete product platform context requires a prepared API");
  }
  Invalid("platform validation schema is unsupported");
}

ProductPlatformValidation VerifyProductPlatformValidationDocument(
    const std::string_view document,
    const ProductPlatformContextExpectation &expectation) {
  const std::string schema = ReadValidationSchema(document);
  if (expectation.live_qualification && schema != kCompleteContextSchema) {
    Invalid("live qualification requires a complete platform context");
  }

  if (schema == kLegacySchema) {
    const std::string legacy(document);
    (void)ParseGenericMpiQualificationManifest(legacy);
    return ProductPlatformValidation(legacy);
  }
  if (schema == kContextSchema) {
    return ProductPlatformValidation(
        VerifyProductPlatformContextDocument(document, expectation));
  }
  if (schema == kCompleteContextSchema) {
    return ProductPlatformValidation(VerifyCompleteProductPlatformContextDocument(
        document, {expectation.provider_fingerprint,
                   expectation.build_fingerprint,
                   expectation.expected_rank_count,
                   expectation.live_qualification}));
  }
  Invalid("platform validation schema is unsupported");
}

}  // namespace sam::platform

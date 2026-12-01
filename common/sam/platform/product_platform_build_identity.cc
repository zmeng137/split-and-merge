#include "platform/product_platform_build_identity.h"

#include "contracts/sam_types.h"
#include "contracts/sha256.h"
#include "json.hpp"
#include "local/local_errors.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <new>
#include <set>
#include <string_view>

#if defined(SAM_PRODUCT_LINGSHENG_PROFILE) && !defined(__aarch64__)
#error "LingSheng product profile requires an AArch64 compiler target"
#endif

#if defined(SAM_PRODUCT_LINGSHENG_PROFILE)
#if !defined(SAM_PRODUCT_PLATFORM_PROFILE) || \
    !defined(SAM_PRODUCT_PLATFORM_ARCHITECTURE) || \
    !defined(SAM_PRODUCT_PROVIDER_FAMILY) || \
    !defined(SAM_PRODUCT_COMPILER_PATH) || \
    !defined(SAM_PRODUCT_COMPILER_SHA256) || \
    !defined(SAM_PRODUCT_MPICXX_PATH) || \
    !defined(SAM_PRODUCT_MPICXX_SHA256) || \
    !defined(SAM_PRODUCT_MPIRUN_PATH) || \
    !defined(SAM_PRODUCT_MPIRUN_SHA256) || \
    !defined(SAM_PRODUCT_KSCALAPACK_PATH) || \
    !defined(SAM_PRODUCT_KSCALAPACK_SHA256) || \
    !defined(SAM_PRODUCT_KLAPACK_PATH) || \
    !defined(SAM_PRODUCT_KLAPACK_SHA256) || \
    !defined(SAM_PRODUCT_KBLAS_PATH) || \
    !defined(SAM_PRODUCT_KBLAS_SHA256) || \
    !defined(SAM_PRODUCT_KSERVICE_PATH) || \
    !defined(SAM_PRODUCT_KSERVICE_SHA256) || \
    !defined(SAM_PRODUCT_QUALIFICATION_EVIDENCE_SHA256) || \
    !defined(SAM_PRODUCT_LINK_MANIFEST_SHA256)
#error "LingSheng product profile identity descriptor is incomplete"
#endif
#endif

namespace sam::platform {
namespace {

using nlohmann::ordered_json;

constexpr std::string_view kProviderSchema =
    "sam.verified-provider-identity.v2";
constexpr std::string_view kBuildSchema = "sam.product-platform-build.v1";
constexpr std::string_view kLingShengFamily =
    "lingsheng-hpckit-kml-complex128-lp64";
constexpr std::string_view kLingShengProfile =
    "lingsheng-hpckit-26.0-rc1-bisheng-kml";
struct LingShengLibraryContract final {
  std::string_view role;
  std::optional<std::string_view> soname;
  std::string_view filename;
};

constexpr std::array<LingShengLibraryContract, 4> kLingShengLibraryChain{{
    {"kscalapack", std::nullopt, "libkscalapack_full.so"},
    {"lapack", std::nullopt, "libklapack_full.so"},
    {"blas", "libkblas.so.1", "libkblas.so.1.26.0.RC1"},
    {"service", "libkservice.so.1", "libkservice.so.1.26.0.RC1"},
}};

[[noreturn]] void Invalid(const char *message) {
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

bool IsCanonicalAbsolutePath(const std::string &value) {
  if (value.empty() || value.find('\0') != std::string::npos) return false;
  const std::filesystem::path path(value);
  return path.is_absolute() && path.lexically_normal().generic_string() == value;
}

void ValidateProviderShape(const ProviderIdentityInput &input) {
  if (input.family != kLingShengFamily || input.integer_abi != "lp64" ||
      input.complex128_bytes != sizeof(sam::Complex) ||
      input.complex128_alignment != alignof(sam::Complex) ||
      input.libraries.size() != kLingShengLibraryChain.size() ||
      input.capabilities !=
          std::map<std::string, bool>{{"pzgemm", true},
                                      {"pzgesvd", true}} ||
      !IsLowerSha256(input.qualification_evidence_sha256)) {
    Invalid("LingSheng provider identity shape or ABI is invalid");
  }

  std::set<std::string> paths;
  for (std::size_t index = 0; index < input.libraries.size(); ++index) {
    const auto &library = input.libraries[index];
    const auto &expected = kLingShengLibraryChain[index];
    const bool soname_matches =
        library.soname.has_value() == expected.soname.has_value() &&
        (!library.soname.has_value() ||
         std::string_view(*library.soname) == *expected.soname);
    if (library.role != expected.role || !soname_matches ||
        !IsCanonicalAbsolutePath(library.canonical_path) ||
        std::filesystem::path(library.canonical_path)
                .filename()
                .generic_string() != expected.filename ||
        !IsLowerSha256(library.sha256) ||
        !paths.insert(library.canonical_path).second) {
      Invalid("LingSheng provider library chain is invalid");
    }
  }
}

ordered_json ProviderFingerprintPayload(const ProviderIdentityInput &input) {
  ValidateProviderShape(input);
  ordered_json document = ordered_json::object();
  document["schema"] = kProviderSchema;
  document["family"] = input.family;
  document["integer_abi"] = input.integer_abi;
  document["complex128_bytes"] = input.complex128_bytes;
  document["complex128_alignment"] = input.complex128_alignment;
  ordered_json libraries = ordered_json::array();
  for (const auto &library : input.libraries) {
    ordered_json item = ordered_json::object();
    item["role"] = library.role;
    if (library.soname.has_value()) {
      item["soname"] = *library.soname;
    } else {
      item["soname"] = nullptr;
    }
    item["sha256"] = library.sha256;
    libraries.push_back(std::move(item));
  }
  document["libraries"] = std::move(libraries);
  ordered_json capabilities = ordered_json::object();
  capabilities["pzgemm"] = input.capabilities.at("pzgemm");
  capabilities["pzgesvd"] = input.capabilities.at("pzgesvd");
  document["capabilities"] = std::move(capabilities);
  document["qualification_evidence_sha256"] =
      input.qualification_evidence_sha256;
  return document;
}

void ValidateTool(const ProductToolIdentity &tool,
                  const std::string_view expected_leaf) {
  if (!IsCanonicalAbsolutePath(tool.canonical_path) ||
      std::filesystem::path(tool.canonical_path).filename().generic_string() !=
          expected_leaf ||
      !IsLowerSha256(tool.sha256)) {
    Invalid("product tool identity is invalid");
  }
}

void ValidateBuildShape(const ProductPlatformBuildIdentityInput &input) {
  if (input.profile != kLingShengProfile || input.architecture != "aarch64" ||
      !IsLowerSha256(input.provider_fingerprint) ||
      !IsLowerSha256(input.link_manifest_sha256) ||
      input.complex128_bytes != sizeof(sam::Complex) ||
      input.complex128_alignment != alignof(sam::Complex)) {
    Invalid("LingSheng product build identity shape or ABI is invalid");
  }
  ValidateTool(input.compiler, "clang++");
  ValidateTool(input.mpi_compiler_wrapper, "mpicxx");
  ValidateTool(input.mpi_launcher, "mpirun");
}

ordered_json ToolPayload(const ProductToolIdentity &tool) {
  ordered_json result = ordered_json::object();
  result["canonical_path"] = tool.canonical_path;
  result["sha256"] = tool.sha256;
  return result;
}

ordered_json BuildFingerprintPayload(
    const ProductPlatformBuildIdentityInput &input) {
  ValidateBuildShape(input);
  ordered_json document = ordered_json::object();
  document["schema"] = kBuildSchema;
  document["profile"] = input.profile;
  document["architecture"] = input.architecture;
  document["compiler"] = ToolPayload(input.compiler);
  document["mpi_compiler_wrapper"] =
      ToolPayload(input.mpi_compiler_wrapper);
  document["mpi_launcher"] = ToolPayload(input.mpi_launcher);
  document["provider_fingerprint"] = input.provider_fingerprint;
  document["link_manifest_sha256"] = input.link_manifest_sha256;
  document["complex128_bytes"] = input.complex128_bytes;
  document["complex128_alignment"] = input.complex128_alignment;
  return document;
}

std::string HashCanonical(const ordered_json &document) {
  const std::string payload = document.dump();
  return sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t *>(payload.data()), payload.size()));
}

}  // namespace

std::string ComputeProviderIdentityFingerprint(
    const ProviderIdentityInput &input) {
  return HashCanonical(ProviderFingerprintPayload(input));
}

VerifiedProviderIdentity VerifyProviderIdentity(ProviderIdentityInput input) {
  if (!IsLowerSha256(input.provider_fingerprint) ||
      input.provider_fingerprint !=
          ComputeProviderIdentityFingerprint(input)) {
    Invalid("provider fingerprint does not match canonical identity");
  }
  return VerifiedProviderIdentity(std::move(input));
}

std::string ComputeProductPlatformBuildFingerprint(
    const ProductPlatformBuildIdentityInput &input) {
  return HashCanonical(BuildFingerprintPayload(input));
}

ProductPlatformBuildIdentity VerifyProductPlatformBuildIdentity(
    ProductPlatformBuildIdentityInput input,
    const VerifiedProviderIdentity &provider) {
  if (input.provider_fingerprint != provider.fingerprint() ||
      !IsLowerSha256(input.build_fingerprint) ||
      input.build_fingerprint !=
          ComputeProductPlatformBuildFingerprint(input)) {
    Invalid("product build identity is detached from its verified provider");
  }
  return ProductPlatformBuildIdentity(std::move(input));
}

CompiledProductPlatformDescriptor ReadCompiledProductPlatformDescriptor() {
#if defined(SAM_PRODUCT_LINGSHENG_PROFILE)
  static_assert(sizeof(sam::Complex) == 16,
                "LingSheng complex128 size contract changed");
  static_assert(alignof(sam::Complex) == 8,
                "LingSheng complex128 alignment contract changed");
  try {
    ProviderIdentityInput provider_input{
        SAM_PRODUCT_PROVIDER_FAMILY,
        "lp64",
        sizeof(sam::Complex),
        alignof(sam::Complex),
        {{"kscalapack", std::nullopt,
          SAM_PRODUCT_KSCALAPACK_PATH, SAM_PRODUCT_KSCALAPACK_SHA256},
         {"lapack", std::nullopt, SAM_PRODUCT_KLAPACK_PATH,
          SAM_PRODUCT_KLAPACK_SHA256},
         {"blas", "libkblas.so.1", SAM_PRODUCT_KBLAS_PATH,
          SAM_PRODUCT_KBLAS_SHA256},
         {"service", "libkservice.so.1", SAM_PRODUCT_KSERVICE_PATH,
          SAM_PRODUCT_KSERVICE_SHA256}},
        {{"pzgemm", true}, {"pzgesvd", true}},
        SAM_PRODUCT_QUALIFICATION_EVIDENCE_SHA256,
        {}};
    provider_input.provider_fingerprint =
        ComputeProviderIdentityFingerprint(provider_input);
    auto provider = VerifyProviderIdentity(provider_input);

    ProductPlatformBuildIdentityInput build_input{
        SAM_PRODUCT_PLATFORM_PROFILE,
        SAM_PRODUCT_PLATFORM_ARCHITECTURE,
        {SAM_PRODUCT_COMPILER_PATH, SAM_PRODUCT_COMPILER_SHA256},
        {SAM_PRODUCT_MPICXX_PATH, SAM_PRODUCT_MPICXX_SHA256},
        {SAM_PRODUCT_MPIRUN_PATH, SAM_PRODUCT_MPIRUN_SHA256},
        provider.fingerprint(),
        SAM_PRODUCT_LINK_MANIFEST_SHA256,
        sizeof(sam::Complex),
        alignof(sam::Complex),
        {}};
    build_input.build_fingerprint =
        ComputeProductPlatformBuildFingerprint(build_input);
    auto build = VerifyProductPlatformBuildIdentity(build_input, provider);
    return {{CompiledProductPlatformKind::kLingShengProviderBuild,
             provider.fingerprint(), build.fingerprint()},
            std::move(provider_input), std::move(build_input)};
  } catch (const sam::local::LocalInputError &) {
    throw ProductPlatformUnavailable(
        "compiled LingSheng product identity is internally inconsistent");
  } catch (const std::bad_alloc &) {
    throw sam::local::ResourceLimit(
        "compiled LingSheng product identity exceeded memory");
  }
#else
  return {{CompiledProductPlatformKind::kLegacyGeneric, {}, {}},
          std::nullopt, std::nullopt};
#endif
}

CompiledProductPlatformIdentity ReadCompiledProductPlatformIdentity() {
  return ReadCompiledProductPlatformDescriptor().identity;
}

}  // namespace sam::platform

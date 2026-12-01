#ifndef SAM_PLATFORM_PRODUCT_PLATFORM_CONTEXT_H_
#define SAM_PLATFORM_PRODUCT_PLATFORM_CONTEXT_H_

#include "platform/complete_product_platform_context.h"
#include "platform/generic_mpi_qualification.h"
#include "platform/product_platform_build_identity.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace sam::platform {

/// Untrusted provider/build-only context data. Later platform subcontracts are
/// represented only by their explicit status in this schema version.
struct ProductPlatformContextInput final {
  ProviderIdentityInput provider;
  ProductPlatformBuildIdentityInput build;
  std::string sam_qualification_manifest;
  std::string resources_status;
  std::string thread_qualification_status;
  std::string shared_filesystem_status;
  std::string context_fingerprint;
};

/// External product facts that a context must match before use.
struct ProductPlatformContextExpectation final {
  std::string provider_fingerprint;
  std::string build_fingerprint;
  std::size_t expected_rank_count;
  const VerifiedGenericMpiQualification* live_qualification = nullptr;
};

/// Opaque provider/build context. This increment intentionally cannot
/// authorize a formal product run while later subcontracts are unverified.
class VerifiedProductPlatformContext final {
 public:
  VerifiedProductPlatformContext(const VerifiedProductPlatformContext &) =
      default;
  VerifiedProductPlatformContext &operator=(
      const VerifiedProductPlatformContext &) = default;
  VerifiedProductPlatformContext(VerifiedProductPlatformContext &&) noexcept =
      default;
  VerifiedProductPlatformContext &operator=(
      VerifiedProductPlatformContext &&) noexcept = default;

  const VerifiedProviderIdentity &provider() const noexcept {
    return provider_;
  }
  const ProductPlatformBuildIdentity &build() const noexcept { return build_; }
  const VerifiedGenericMpiQualification &qualification() const noexcept {
    return qualification_;
  }
  const std::string &canonical_document() const noexcept {
    return canonical_document_;
  }
  const std::string &fingerprint() const noexcept { return fingerprint_; }

  /// Provider/build-only contexts are diagnostic inputs, never production
  /// authorization, until resource/thread/filesystem contracts are added.
  bool formal_product_execution_authorized() const noexcept { return false; }

 private:
  VerifiedProductPlatformContext(
      VerifiedProviderIdentity provider,
      ProductPlatformBuildIdentity build,
      VerifiedGenericMpiQualification qualification,
      std::string canonical_document, std::string fingerprint)
      : provider_(std::move(provider)),
        build_(std::move(build)),
        qualification_(std::move(qualification)),
        canonical_document_(std::move(canonical_document)),
        fingerprint_(std::move(fingerprint)) {}

  friend VerifiedProductPlatformContext VerifyProductPlatformContextDocument(
      std::string_view document,
      const ProductPlatformContextExpectation &expectation);

  VerifiedProviderIdentity provider_;
  ProductPlatformBuildIdentity build_;
  VerifiedGenericMpiQualification qualification_;
  std::string canonical_document_;
  std::string fingerprint_;
};

/// Computes the context fingerprint over canonical JSON with the fingerprint
/// field omitted. Nested identities and the SAM qualification are validated.
std::string ComputeProductPlatformContextFingerprint(
    const ProductPlatformContextInput &input);

/// Serializes one complete canonical context and checks its claimed digest.
std::string BuildProductPlatformContextDocument(
    const ProductPlatformContextInput &input);

/// Strictly parses, canonicalizes, verifies, and matches a product context.
VerifiedProductPlatformContext VerifyProductPlatformContextDocument(
    std::string_view document,
    const ProductPlatformContextExpectation &expectation);

enum class ProductPlatformValidationKind {
  kLegacyGenericMpiQualification,
  kProductPlatformContext,
  kCompleteProductPlatformContext,
};

/// Returns the exact legacy qualification bytes accepted by the current
/// production runtime. Provider/build-only contexts fail closed until their
/// resource, thread, and shared-filesystem subcontracts are implemented.
std::string RequireFormalProductPlatformValidation(
    std::string_view document, CompiledProductPlatformKind compiled_kind);

/// Schema-dispatched validation input. Legacy manifest bytes are retained
/// exactly so the existing generic-MPI verification path remains authoritative.
class ProductPlatformValidation final {
 public:
  ProductPlatformValidation(const ProductPlatformValidation &) = default;
  ProductPlatformValidation &operator=(const ProductPlatformValidation &) =
      default;
  ProductPlatformValidation(ProductPlatformValidation &&) = default;
  ProductPlatformValidation &operator=(ProductPlatformValidation &&) =
      default;

  ProductPlatformValidationKind kind() const noexcept;
  const std::string &legacy_manifest() const;
  const VerifiedProductPlatformContext &context() const;
  const VerifiedCompleteProductPlatformContext &complete_context() const;

 private:
  explicit ProductPlatformValidation(std::string legacy_manifest)
      : value_(std::in_place_index<0>, std::move(legacy_manifest)) {}
  explicit ProductPlatformValidation(VerifiedProductPlatformContext context)
      : value_(std::in_place_index<1>, std::move(context)) {}
  explicit ProductPlatformValidation(
      VerifiedCompleteProductPlatformContext complete_context)
      : value_(std::in_place_index<2>, std::move(complete_context)) {}

  friend ProductPlatformValidation VerifyProductPlatformValidationDocument(
      std::string_view document,
      const ProductPlatformContextExpectation &expectation);

  std::variant<std::string, VerifiedProductPlatformContext,
               VerifiedCompleteProductPlatformContext>
      value_;
};

/// Dispatches by the exact top-level schema. Unknown schemas fail closed.
ProductPlatformValidation VerifyProductPlatformValidationDocument(
    std::string_view document,
    const ProductPlatformContextExpectation &expectation);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_PRODUCT_PLATFORM_CONTEXT_H_

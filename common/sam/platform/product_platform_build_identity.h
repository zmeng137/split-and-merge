#ifndef SAM_PLATFORM_PRODUCT_PLATFORM_BUILD_IDENTITY_H_
#define SAM_PLATFORM_PRODUCT_PLATFORM_BUILD_IDENTITY_H_

#include <cstddef>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sam::platform {

/// A structurally valid platform document cannot be used by this compiled
/// product binary or is not yet a complete execution authority.
class ProductPlatformUnavailable : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

enum class CompiledProductPlatformKind {
  kLegacyGeneric,
  kLingShengProviderBuild,
};

/// Identity exported by the binary itself, never supplied by an input file.
struct CompiledProductPlatformIdentity final {
  CompiledProductPlatformKind kind;
  std::string provider_fingerprint;
  std::string build_fingerprint;
};

/// One direct provider library. The path is installation evidence; role,
/// measured optional ELF SONAME, and digest define the provider identity.
struct ProviderLibraryIdentity final {
  std::string role;
  std::optional<std::string> soname;
  std::string canonical_path;
  std::string sha256;
};

/// Untrusted declarations used to compute and verify one provider identity.
struct ProviderIdentityInput final {
  std::string family;
  std::string integer_abi;
  std::size_t complex128_bytes;
  std::size_t complex128_alignment;
  std::vector<ProviderLibraryIdentity> libraries;
  std::map<std::string, bool> capabilities;
  std::string qualification_evidence_sha256;
  std::string provider_fingerprint;
};

/// Opaque provider identity produced only after complete fingerprint checks.
class VerifiedProviderIdentity final {
 public:
  VerifiedProviderIdentity(const VerifiedProviderIdentity &) = default;
  VerifiedProviderIdentity &operator=(const VerifiedProviderIdentity &) =
      default;
  VerifiedProviderIdentity(VerifiedProviderIdentity &&) noexcept = default;
  VerifiedProviderIdentity &operator=(VerifiedProviderIdentity &&) noexcept =
      default;

  const std::string &family() const noexcept { return input_.family; }
  const std::string &integer_abi() const noexcept {
    return input_.integer_abi;
  }
  std::size_t complex128_bytes() const noexcept {
    return input_.complex128_bytes;
  }
  std::size_t complex128_alignment() const noexcept {
    return input_.complex128_alignment;
  }
  const std::vector<ProviderLibraryIdentity> &libraries() const noexcept {
    return input_.libraries;
  }
  const std::map<std::string, bool> &capabilities() const noexcept {
    return input_.capabilities;
  }
  const std::string &qualification_evidence_sha256() const noexcept {
    return input_.qualification_evidence_sha256;
  }
  const std::string &fingerprint() const noexcept {
    return input_.provider_fingerprint;
  }

 private:
  explicit VerifiedProviderIdentity(ProviderIdentityInput input)
      : input_(std::move(input)) {}

  friend VerifiedProviderIdentity VerifyProviderIdentity(
      ProviderIdentityInput input);

  ProviderIdentityInput input_;
};

/// Computes the canonical provider fingerprint after structural validation.
/// Absolute library paths are deliberately excluded from this fingerprint.
std::string ComputeProviderIdentityFingerprint(
    const ProviderIdentityInput &input);

/// Recomputes and matches the claimed fingerprint before returning an opaque
/// provider identity.
VerifiedProviderIdentity VerifyProviderIdentity(ProviderIdentityInput input);

/// One compiler or MPI executable bound into a product build identity.
struct ProductToolIdentity final {
  std::string canonical_path;
  std::string sha256;
};

/// Untrusted declarations used to compute and verify one product build.
struct ProductPlatformBuildIdentityInput final {
  std::string profile;
  std::string architecture;
  ProductToolIdentity compiler;
  ProductToolIdentity mpi_compiler_wrapper;
  ProductToolIdentity mpi_launcher;
  std::string provider_fingerprint;
  std::string link_manifest_sha256;
  std::size_t complex128_bytes;
  std::size_t complex128_alignment;
  std::string build_fingerprint;
};

/// The complete descriptor compiled into this binary. Provider and build
/// inputs are present only for the LingSheng product profile.
struct CompiledProductPlatformDescriptor final {
  CompiledProductPlatformIdentity identity;
  std::optional<ProviderIdentityInput> provider;
  std::optional<ProductPlatformBuildIdentityInput> build;
};

/// Opaque build identity bound to one already verified provider.
class ProductPlatformBuildIdentity final {
 public:
  ProductPlatformBuildIdentity(const ProductPlatformBuildIdentity &) =
      default;
  ProductPlatformBuildIdentity &operator=(
      const ProductPlatformBuildIdentity &) = default;
  ProductPlatformBuildIdentity(ProductPlatformBuildIdentity &&) noexcept =
      default;
  ProductPlatformBuildIdentity &operator=(
      ProductPlatformBuildIdentity &&) noexcept = default;

  const std::string &profile() const noexcept { return input_.profile; }
  const std::string &architecture() const noexcept {
    return input_.architecture;
  }
  const ProductToolIdentity &compiler() const noexcept {
    return input_.compiler;
  }
  const ProductToolIdentity &mpi_compiler_wrapper() const noexcept {
    return input_.mpi_compiler_wrapper;
  }
  const ProductToolIdentity &mpi_launcher() const noexcept {
    return input_.mpi_launcher;
  }
  const std::string &provider_fingerprint() const noexcept {
    return input_.provider_fingerprint;
  }
  const std::string &link_manifest_sha256() const noexcept {
    return input_.link_manifest_sha256;
  }
  std::size_t complex128_bytes() const noexcept {
    return input_.complex128_bytes;
  }
  std::size_t complex128_alignment() const noexcept {
    return input_.complex128_alignment;
  }
  const std::string &fingerprint() const noexcept {
    return input_.build_fingerprint;
  }

 private:
  explicit ProductPlatformBuildIdentity(
      ProductPlatformBuildIdentityInput input)
      : input_(std::move(input)) {}

  friend ProductPlatformBuildIdentity VerifyProductPlatformBuildIdentity(
      ProductPlatformBuildIdentityInput input,
      const VerifiedProviderIdentity &provider);

  ProductPlatformBuildIdentityInput input_;
};

/// Computes the canonical build fingerprint after structural validation.
std::string ComputeProductPlatformBuildFingerprint(
    const ProductPlatformBuildIdentityInput &input);

/// Recomputes the build fingerprint and binds it to a verified provider.
ProductPlatformBuildIdentity VerifyProductPlatformBuildIdentity(
    ProductPlatformBuildIdentityInput input,
    const VerifiedProviderIdentity &provider);

/// Verifies the fixed compile-time profile descriptor and returns the
/// fingerprints against which future complete contexts must be matched.
CompiledProductPlatformDescriptor ReadCompiledProductPlatformDescriptor();

/// Thin identity-only projection retained for existing callers.
CompiledProductPlatformIdentity ReadCompiledProductPlatformIdentity();

}  // namespace sam::platform

#endif  // SAM_PLATFORM_PRODUCT_PLATFORM_BUILD_IDENTITY_H_

#ifndef SAM_RESOURCE_CORE_SVD_BACKEND_REGISTRY_H_
#define SAM_RESOURCE_CORE_SVD_BACKEND_REGISTRY_H_

#include <string>
#include <vector>

namespace sam::resource {

/// Physical placement required by a core-SVD backend.
enum class CoreSvdPlacement {
  /// The complete core is resident on one node.
  kLocalNode,
  /// The core is distributed across an exact mapping.
  kDistributed,
};

/// Verification state of a backend capability.
enum class CoreSvdBackendReadiness {
  /// The adapter interface exists but has not passed its platform gate.
  kInterfaceOnly,
  /// The adapter has passed the platform-specific numerical gate.
  kPlatformVerified,
};

/// Raw input for one backend capability record.
struct CoreSvdBackendCapabilityInput {
  /// Opaque provider identifier used for dispatch in a later stage.
  std::string backend_id;
  /// Opaque certified mapping identifier.
  std::string mapping_id;
  /// Opaque certified layout version.
  std::string layout_version;
  /// Required local or distributed placement.
  CoreSvdPlacement placement;
  /// Platform-validation state; interface-only entries are not executable.
  CoreSvdBackendReadiness readiness;
};

class CoreSvdBackendRegistry;

/// Immutable binding between an opaque mapping/layout and one backend.
class CoreSvdBackendCapability {
 public:
  CoreSvdBackendCapability(const CoreSvdBackendCapability &) = default;
  CoreSvdBackendCapability &operator=(const CoreSvdBackendCapability &) =
      default;
  CoreSvdBackendCapability(CoreSvdBackendCapability &&) = delete;
  CoreSvdBackendCapability &operator=(CoreSvdBackendCapability &&) = delete;

  /// Returns the opaque provider identifier.
  const std::string &backend_id() const noexcept;
  /// Returns the exact certified mapping identifier.
  const std::string &mapping_id() const noexcept;
  /// Returns the exact certified layout version.
  const std::string &layout_version() const noexcept;
  /// Returns the explicitly registered placement.
  CoreSvdPlacement placement() const noexcept;
  /// Returns whether the provider has passed its platform gate.
  CoreSvdBackendReadiness readiness() const noexcept;

 private:
  CoreSvdBackendCapability(std::string backend_id, std::string mapping_id,
                           std::string layout_version,
                           CoreSvdPlacement placement,
                           CoreSvdBackendReadiness readiness);
  friend class CoreSvdBackendRegistry;
  friend CoreSvdBackendRegistry BuildCoreSvdBackendRegistry(
      std::string, std::vector<CoreSvdBackendCapabilityInput>);

  std::string backend_id_;
  std::string mapping_id_;
  std::string layout_version_;
  CoreSvdPlacement placement_;
  CoreSvdBackendReadiness readiness_;
};

/// Immutable canonical lookup table for core-SVD backend capabilities.
class CoreSvdBackendRegistry {
 public:
  CoreSvdBackendRegistry(const CoreSvdBackendRegistry &) = default;
  CoreSvdBackendRegistry &operator=(const CoreSvdBackendRegistry &) = default;
  CoreSvdBackendRegistry(CoreSvdBackendRegistry &&) = delete;
  CoreSvdBackendRegistry &operator=(CoreSvdBackendRegistry &&) = delete;

  /// Returns the non-empty registry version.
  const std::string &version() const noexcept;
  /// Returns capabilities in canonical unsigned-byte key order.
  const std::vector<CoreSvdBackendCapability> &capabilities() const noexcept;
  /// Returns the exact mapping/layout capability, or nullptr on a miss.
  const CoreSvdBackendCapability *Find(
      const std::string &mapping_id,
      const std::string &layout_version) const noexcept;

 private:
  CoreSvdBackendRegistry(
      std::string version,
      std::vector<CoreSvdBackendCapability> capabilities);
  friend CoreSvdBackendRegistry BuildCoreSvdBackendRegistry(
      std::string, std::vector<CoreSvdBackendCapabilityInput>);

  std::string version_;
  std::vector<CoreSvdBackendCapability> capabilities_;
};

/// Validates and canonicalizes backend capabilities by mapping/layout key.
///
/// @throws sam::local::LocalInputError for empty identities, unknown enums, or
/// duplicate mapping/layout keys.
CoreSvdBackendRegistry BuildCoreSvdBackendRegistry(
    std::string version,
    std::vector<CoreSvdBackendCapabilityInput> inputs);

}  // namespace sam::resource

#endif  // SAM_RESOURCE_CORE_SVD_BACKEND_REGISTRY_H_

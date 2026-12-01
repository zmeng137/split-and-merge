#include "resource/core_svd_backend_registry.h"

#include "local/local_errors.h"

#include <algorithm>
#include <utility>

namespace sam::resource {
namespace {

bool UnsignedByteLess(const std::string &left, const std::string &right) {
  return std::lexicographical_compare(
      left.begin(), left.end(), right.begin(), right.end(),
      [](char left_byte, char right_byte) {
        return static_cast<unsigned char>(left_byte) <
               static_cast<unsigned char>(right_byte);
      });
}

void ValidatePlacement(CoreSvdPlacement placement) {
  switch (placement) {
    case CoreSvdPlacement::kLocalNode:
    case CoreSvdPlacement::kDistributed:
      return;
  }
  throw sam::local::LocalInputError("unknown core SVD placement");
}

void ValidateReadiness(CoreSvdBackendReadiness readiness) {
  switch (readiness) {
    case CoreSvdBackendReadiness::kInterfaceOnly:
    case CoreSvdBackendReadiness::kPlatformVerified:
      return;
  }
  throw sam::local::LocalInputError("unknown core SVD backend readiness");
}

bool InputLess(const CoreSvdBackendCapabilityInput &left,
               const CoreSvdBackendCapabilityInput &right) {
  if (left.mapping_id != right.mapping_id) {
    return UnsignedByteLess(left.mapping_id, right.mapping_id);
  }
  if (left.layout_version != right.layout_version) {
    return UnsignedByteLess(left.layout_version, right.layout_version);
  }
  return UnsignedByteLess(left.backend_id, right.backend_id);
}

bool CapabilityKeyLess(const CoreSvdBackendCapability &capability,
                       const std::pair<const std::string *,
                                       const std::string *> &key) {
  if (capability.mapping_id() != *key.first) {
    return UnsignedByteLess(capability.mapping_id(), *key.first);
  }
  return UnsignedByteLess(capability.layout_version(), *key.second);
}

}  // namespace

CoreSvdBackendCapability::CoreSvdBackendCapability(
    std::string backend_id, std::string mapping_id, std::string layout_version,
    CoreSvdPlacement placement, CoreSvdBackendReadiness readiness)
    : backend_id_(std::move(backend_id)),
      mapping_id_(std::move(mapping_id)),
      layout_version_(std::move(layout_version)),
      placement_(placement),
      readiness_(readiness) {}

const std::string &CoreSvdBackendCapability::backend_id() const noexcept {
  return backend_id_;
}
const std::string &CoreSvdBackendCapability::mapping_id() const noexcept {
  return mapping_id_;
}
const std::string &CoreSvdBackendCapability::layout_version() const noexcept {
  return layout_version_;
}
CoreSvdPlacement CoreSvdBackendCapability::placement() const noexcept {
  return placement_;
}
CoreSvdBackendReadiness CoreSvdBackendCapability::readiness() const noexcept {
  return readiness_;
}

CoreSvdBackendRegistry::CoreSvdBackendRegistry(
    std::string version,
    std::vector<CoreSvdBackendCapability> capabilities)
    : version_(std::move(version)), capabilities_(std::move(capabilities)) {}

const std::string &CoreSvdBackendRegistry::version() const noexcept {
  return version_;
}
const std::vector<CoreSvdBackendCapability> &
CoreSvdBackendRegistry::capabilities() const noexcept {
  return capabilities_;
}
const CoreSvdBackendCapability *CoreSvdBackendRegistry::Find(
    const std::string &mapping_id,
    const std::string &layout_version) const noexcept {
  const auto key = std::make_pair(&mapping_id, &layout_version);
  const auto iterator = std::lower_bound(capabilities_.begin(),
                                         capabilities_.end(), key,
                                         CapabilityKeyLess);
  if (iterator == capabilities_.end() ||
      iterator->mapping_id() != mapping_id ||
      iterator->layout_version() != layout_version) {
    return nullptr;
  }
  return &*iterator;
}

CoreSvdBackendRegistry BuildCoreSvdBackendRegistry(
    std::string version,
    std::vector<CoreSvdBackendCapabilityInput> inputs) {
  if (version.empty()) {
    throw sam::local::LocalInputError(
        "core SVD backend registry version must be non-empty");
  }
  for (const auto &input : inputs) {
    if (input.backend_id.empty() || input.mapping_id.empty() ||
        input.layout_version.empty()) {
      throw sam::local::LocalInputError(
          "core SVD backend capability identities must be non-empty");
    }
    ValidatePlacement(input.placement);
    ValidateReadiness(input.readiness);
  }

  std::sort(inputs.begin(), inputs.end(), InputLess);
  for (std::size_t index = 1; index < inputs.size(); ++index) {
    if (inputs[index - 1].mapping_id == inputs[index].mapping_id &&
        inputs[index - 1].layout_version == inputs[index].layout_version) {
      throw sam::local::LocalInputError(
          "duplicate core SVD mapping and layout capability");
    }
  }

  std::vector<CoreSvdBackendCapability> capabilities;
  capabilities.reserve(inputs.size());
  for (auto &input : inputs) {
    const CoreSvdBackendCapability capability(
        std::move(input.backend_id), std::move(input.mapping_id),
        std::move(input.layout_version), input.placement, input.readiness);
    capabilities.push_back(capability);
  }
  return CoreSvdBackendRegistry(std::move(version), std::move(capabilities));
}

}  // namespace sam::resource

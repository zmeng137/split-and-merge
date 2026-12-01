#ifndef SAM_PLATFORM_PRODUCT_THREAD_CONTEXT_H_
#define SAM_PLATFORM_PRODUCT_THREAD_CONTEXT_H_

#include <string>
#include <string_view>

#include "platform/product_platform_context.h"
#include "platform/thread_qualification_catalog.h"

namespace sam::platform {

enum class ProductThreadContextSchema { kV1, kV2 };

/// Opaque additive authority for exact thread selection only.
class VerifiedProductThreadContext final {
 public:
  ProductThreadContextSchema schema() const noexcept;
  const std::string &base_context_fingerprint() const noexcept;
  const std::string &catalog_sha256() const noexcept;
  const std::string &environment_profile_sha256() const noexcept;
  const std::string &benchmark_evidence_sha256() const noexcept;
  const std::string &affinity_policy_sha256() const noexcept;
  const std::string &qualification_run_id() const noexcept;
  const std::string &canonical_document() const noexcept;
  const std::string &fingerprint() const noexcept;

  bool exact_thread_selection_authorized() const noexcept { return true; }

 private:
  VerifiedProductThreadContext(ProductThreadContextSchema schema,
                               std::string base_context_fingerprint,
                               std::string catalog_sha256,
                               std::string environment_profile_sha256,
                               std::string benchmark_evidence_sha256,
                               std::string affinity_policy_sha256,
                               std::string qualification_run_id,
                               std::string canonical_document,
                               std::string fingerprint);

  ProductThreadContextSchema schema_;
  std::string base_context_fingerprint_;
  std::string catalog_sha256_;
  std::string environment_profile_sha256_;
  std::string benchmark_evidence_sha256_;
  std::string affinity_policy_sha256_;
  std::string qualification_run_id_;
  std::string canonical_document_;
  std::string fingerprint_;

  friend VerifiedProductThreadContext VerifyProductThreadContextDocument(
      std::string_view document,
      const VerifiedProductPlatformContext &base_context,
      const VerifiedThreadQualificationCatalog &catalog,
      std::string_view expected_affinity_policy_sha256,
      std::string_view expected_qualification_run_id);
  friend VerifiedProductThreadContext VerifyProductThreadContextV2Document(
      std::string_view document,
      const VerifiedThreadQualificationCatalog &catalog,
      std::string_view expected_affinity_policy_sha256);
};

/// Builds canonical `sam.product-thread-context.v1` bytes.
std::string BuildProductThreadContextDocument(
    const VerifiedProductPlatformContext &base_context,
    const VerifiedThreadQualificationCatalog &catalog,
    std::string_view affinity_policy_sha256,
    std::string_view qualification_run_id);

/// Verifies exact base/catalog/policy/run bindings without authorizing SAM.
VerifiedProductThreadContext VerifyProductThreadContextDocument(
    std::string_view document,
    const VerifiedProductPlatformContext &base_context,
    const VerifiedThreadQualificationCatalog &catalog,
    std::string_view expected_affinity_policy_sha256,
    std::string_view expected_qualification_run_id);

/// Builds canonical allocation-independent catalog-v2 evidence bindings.
std::string BuildProductThreadContextV2Document(
    const VerifiedThreadQualificationCatalog &catalog,
    std::string_view environment_profile_sha256,
    std::string_view benchmark_evidence_sha256,
    std::string_view affinity_policy_sha256,
    std::string_view qualification_run_id);

/// Verifies catalog-v2 evidence without binding a later allocation identity.
VerifiedProductThreadContext VerifyProductThreadContextV2Document(
    std::string_view document,
    const VerifiedThreadQualificationCatalog &catalog,
    std::string_view expected_affinity_policy_sha256);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_PRODUCT_THREAD_CONTEXT_H_

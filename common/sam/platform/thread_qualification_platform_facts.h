#ifndef SAM_PLATFORM_THREAD_QUALIFICATION_PLATFORM_FACTS_H_
#define SAM_PLATFORM_THREAD_QUALIFICATION_PLATFORM_FACTS_H_

#include <array>
#include <cstddef>
#include <string>
#include <string_view>

namespace sam::platform {

/// Immutable platform facts projected from one strictly verified v2 context.
struct VerifiedThreadQualificationPlatformFacts final {
  std::string provider_identity;
  std::string backend_build_identity;
  std::string validation_manifest_identity;
  std::size_t world_ranks;
  std::array<std::size_t, 2> process_grid;
  std::string platform_context_sha256;
  std::string canonical_document;
};

/// Verifies an existing product platform-context v2 document and exposes only
/// the facts required by the external thread-qualification bundle importer.
/// Legacy generic-MPI manifests are deliberately rejected.
VerifiedThreadQualificationPlatformFacts
VerifyThreadQualificationPlatformFacts(
    std::string_view platform_context_document,
    std::string_view expected_provider_identity,
    std::string_view expected_backend_build_identity,
    std::size_t expected_world_ranks);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_THREAD_QUALIFICATION_PLATFORM_FACTS_H_

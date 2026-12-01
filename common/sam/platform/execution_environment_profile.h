#ifndef SAM_PLATFORM_EXECUTION_ENVIRONMENT_PROFILE_H_
#define SAM_PLATFORM_EXECUTION_ENVIRONMENT_PROFILE_H_

#include <string>
#include <string_view>

namespace sam::platform {

/// Stable effective-state fields used to identify one execution environment.
///
/// These fields describe state already activated and verified by the platform
/// layer. They never request HBM, HugePages, NUMA changes, or scheduler work.
struct ExecutionEnvironmentProfileInput final {
  std::string memory_placement;
  std::string hugepage_mode;
  std::string numa_policy;
  std::string hmpi_controls_sha256;
  std::string math_runtime_sha256;
  std::string resource_policy_sha256;
};

/// Strictly verified canonical `sam.execution-environment-profile.v1`.
class VerifiedExecutionEnvironmentProfile final {
 public:
  const std::string &memory_placement() const noexcept;
  const std::string &hugepage_mode() const noexcept;
  const std::string &numa_policy() const noexcept;
  const std::string &hmpi_controls_sha256() const noexcept;
  const std::string &math_runtime_sha256() const noexcept;
  const std::string &resource_policy_sha256() const noexcept;
  const std::string &profile_sha256() const noexcept;
  const std::string &canonical_document() const noexcept;

 private:
  VerifiedExecutionEnvironmentProfile(
      ExecutionEnvironmentProfileInput input, std::string profile_sha256,
      std::string canonical_document);

  ExecutionEnvironmentProfileInput input_;
  std::string profile_sha256_;
  std::string canonical_document_;

  friend VerifiedExecutionEnvironmentProfile BuildExecutionEnvironmentProfile(
      const ExecutionEnvironmentProfileInput &input);
};

/// Builds canonical bytes and their stable profile identity.
VerifiedExecutionEnvironmentProfile BuildExecutionEnvironmentProfile(
    const ExecutionEnvironmentProfileInput &input);

/// Strictly parses canonical bytes and recomputes the profile identity.
VerifiedExecutionEnvironmentProfile VerifyExecutionEnvironmentProfile(
    std::string_view document);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_EXECUTION_ENVIRONMENT_PROFILE_H_

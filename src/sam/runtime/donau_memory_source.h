#ifndef SAM_PLATFORM_DONAU_MEMORY_SOURCE_H_
#define SAM_PLATFORM_DONAU_MEMORY_SOURCE_H_

#include <string_view>

namespace sam::platform {

inline constexpr std::string_view kDonauCgroupV2MemorySource =
    "donau-cgroup-v2";
inline constexpr std::string_view kDonauCgroupV1MemorySource =
    "donau-cgroup-v1";
inline constexpr std::string_view kDonauSchedulerMemorySource =
    "donau-scheduler-allocation";

/// Returns whether the name is one of the three evidence sources emitted by
/// ResolveDonauMemoryEvidence. This is the canonical source vocabulary shared
/// by discovery, context verification, and live-context matching.
inline constexpr bool IsCanonicalDonauMemorySource(
    const std::string_view source) noexcept {
  return source == kDonauCgroupV2MemorySource ||
         source == kDonauCgroupV1MemorySource ||
         source == kDonauSchedulerMemorySource;
}

}  // namespace sam::platform

#endif  // SAM_PLATFORM_DONAU_MEMORY_SOURCE_H_

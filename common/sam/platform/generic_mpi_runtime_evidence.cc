#include "platform/generic_mpi_runtime_evidence.h"

#include "benchmark/profiled_external_call.h"
#include "local/local_errors.h"
#include "platform/product_platform_build_identity.h"

#include <mpi.h>

#include <vector>

namespace sam::platform {
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

#if !defined(SAM_PRODUCT_LINGSHENG_PROFILE)
std::string DigestToken(const char *prefix, std::string_view bytes) {
  return std::string(prefix) +
         std::to_string(DigestGenericQualificationBytes(bytes));
}
#endif

}  // namespace

std::uint64_t DigestGenericQualificationBytes(
    const std::string_view bytes) noexcept {
  std::uint64_t hash = kFnvOffset;
  for (const unsigned char byte : bytes) {
    hash ^= byte;
    hash *= kFnvPrime;
  }
  return hash;
}

GenericMpiRuntimeEvidence ReadGenericMpiRuntimeEvidence(
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
#if defined(SAM_PRODUCT_LINGSHENG_PROFILE)
  // The legacy discovery path is deliberately unavailable in this profile.
  static_cast<void>(performance_profile);
  (void)ReadCompiledProductPlatformIdentity();
  throw ProductPlatformUnavailable(
      "legacy generic runtime evidence is unavailable in a LingSheng build");
#else
  std::vector<char> mpi_version(
      static_cast<std::size_t>(MPI_MAX_LIBRARY_VERSION_STRING));
  int length = 0;
  if (sam::benchmark::InvokeSamMpiCall(
          performance_profile,
          sam::benchmark::NativeMpiOperation::kGetLibraryVersion,
          sam::benchmark::ProfileSourceSite::kGenericMpiRuntimeEvidence,
          {sam::benchmark::LogicalPayloadState::kUnavailable, 0, 0,
           sam::benchmark::UnavailableReason::kNotReportedByRuntime},
          [&] { return MPI_Get_library_version(mpi_version.data(), &length); }) !=
          MPI_SUCCESS ||
      length <= 0) {
    throw sam::local::InternalFault("MPI_Get_library_version failed");
  }
  const std::string compiler_version = __VERSION__;
  return {DigestToken("compiler-fnv-", compiler_version),
          DigestToken("mpi-fnv-",
                      std::string_view(mpi_version.data(),
                                       static_cast<std::size_t>(length))),
          "system-lapack",
          "netlib-scalapack-complex128-lp64",
          sizeof(sam::Complex),
          alignof(sam::Complex)};
#endif
}

}  // namespace sam::platform
